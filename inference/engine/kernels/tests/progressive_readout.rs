//! The progressive head readout (`readout.seismic`) on Metal (macOS) and CUDA
//! (elsewhere): the natives against their portable bodies (the Seismic
//! interpreter), and certified selections against the full planes readout.
//! Tests return early when no device of either backend is available.

#[path = "common/evaluate.rs"]
mod evaluate;
mod random;
use random::Rng;

use magnitude_kernels::entries::{
    readout_exact_rows, readout_planes_rows, readout_project_rows, readout_refine_rows,
    readout_top_rows,
};
use seismic::{
    kernel::{CertifiedTensor, DispatchError, F32Bits, RowRegime},
    BackendName, Device, Element, Tensor,
};
use seismic_lang::{
    registry::{bf16_round, f16_bits},
    types::DType,
};
const PROGRESSIVE_ROW_LIMIT: usize = 8;

const EPSILON: f32 = 1e-6;

/// The device under test: the first available of Metal and CUDA, or the
/// backend `SEISMIC_TEST_BACKEND` selects (`seismic_native_tests::devices`).
fn device() -> Option<Device> {
    seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda])
        .into_iter()
        .next()
}

fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * if exponent == 0 {
        mantissa * 2f32.powi(-24)
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
    }
}

/// A Q8_0 head (codes `u = c + 128`, an f16 scale per 32) in progressive
/// planes, with its exact rows and the radii of its 4- and 5-bit views.
struct Head {
    v: usize,
    d: usize,
    bits: usize,
    top: Vec<u32>,
    bit3: Vec<u32>,
    rest: Vec<u32>,
    scales: Vec<u16>,
    exact: Vec<f32>,
    radius: Vec<f32>,
}

impl Head {
    /// Rows of random codes and scales.
    fn new(v: usize, d: usize, seed: u64) -> Self {
        Self::with_bits(v, d, seed, 8)
    }
    fn with_bits(v: usize, d: usize, seed: u64, bits: usize) -> Self {
        assert!(matches!(bits, 4 | 8));
        let half = bits / 2;
        let low = half - 1;
        let per_word = 32 / half;
        let offset = (1u32 << (bits - 1)) as f32;
        let mut rng = Rng(seed);
        let groups = d / 32;
        let mut codes = vec![0u8; v * d];
        let mut scales = vec![0u16; v * groups];
        for n in 0..v {
            for g in 0..groups {
                let sign = if bits == 4 && (n + g) % 2 == 0 {
                    -1.0
                } else {
                    1.0
                };
                scales[n * groups + g] =
                    f16_bits(sign * rng.uniform(0.5, 1.5) * 0.02 / (d as f32).sqrt());
                for i in 0..32 {
                    codes[n * d + 32 * g + i] = (rng.next() % (1u32 << bits)) as u8;
                }
            }
        }
        let value = |n: usize, k: usize, code: f32| {
            f16_value(scales[n * groups + k / 32]) * (code - offset)
        };
        let mut top = vec![0u32; v * d * half / 32];
        let mut bit3 = vec![0u32; v * groups];
        let mut rest = vec![0u32; v * groups * low];
        let mut exact = vec![0f32; v * d];
        let mut views = [vec![0f32; v * d], vec![0f32; v * d]];
        for n in 0..v {
            for k in 0..d {
                let u = u32::from(codes[n * d + k]);
                let (g, within) = (k / 32, k % 32);
                let shift = 4 * (within % 8) + within / 8;
                top[n * d / per_word + k / per_word] |= (u >> half) << (half * (k % per_word));
                bit3[n * groups + g] |= ((u >> low) & 1) << shift;
                for j in 0..low {
                    rest[(n * groups + g) * low + j] |= ((u >> (low - 1 - j)) & 1) << shift;
                }
                exact[n * d + k] = value(n, k, u as f32);
                views[0][n * d + k] = value(
                    n,
                    k,
                    (u >> half) as f32 * (1u32 << half) as f32 + 0.5 * ((1u32 << half) - 1) as f32,
                );
                views[1][n * d + k] = value(
                    n,
                    k,
                    (u >> low) as f32 * (1u32 << low) as f32 + 0.5 * ((1u32 << low) - 1) as f32,
                );
            }
        }
        let norm =
            |values: &mut dyn Iterator<Item = f64>| values.map(|x| x * x).sum::<f64>().sqrt();
        let mut radius = vec![0f32; 2 * v];
        for (level, view) in views.iter().enumerate() {
            for n in 0..v {
                let row = n * d..(n + 1) * d;
                let error = norm(&mut row.clone().map(|i| f64::from(exact[i] - view[i])));
                let length = norm(&mut row.map(|i| f64::from(exact[i])));
                radius[2 * n + level] =
                    (error * (1.0 + 1e-6) + 4.0 * d as f64 * 2f64.powi(-24) * length) as f32;
            }
        }
        Self {
            v,
            d,
            bits,
            top,
            bit3,
            rest,
            scales,
            exact,
            radius,
        }
    }
    fn row(&self, n: usize) -> &[f32] {
        &self.exact[n * self.d..(n + 1) * self.d]
    }
}

/// The selection side of O rows: row o samples (temperature 0.8) when o is
/// odd, else greedy; row 2 (when present) competes only over a random half of
/// the vocabulary.
struct Selection {
    draws: Vec<u32>,
    temperature: Vec<f32>,
    mask: Vec<u32>,
    constrained: Vec<i32>,
}

impl Selection {
    fn new(o: usize, v: usize, rng: &mut Rng) -> Self {
        let words = v.div_ceil(32);
        let mut draws = vec![0u32; o * 6];
        for row in 0..o {
            if row % 2 == 1 {
                draws[row * 6] = 1;
                for word in 1..6 {
                    draws[row * 6 + word] = rng.next();
                }
            }
        }
        Self {
            draws,
            temperature: (0..o)
                .map(|row| if row % 2 == 1 { 0.8 } else { 1.0 })
                .collect(),
            mask: (0..o * words).map(|_| rng.next()).collect(),
            constrained: (0..o).map(|row| i32::from(row == 2)).collect(),
        }
    }
    fn mask_words(&self, v: usize) -> Vec<u32> {
        let mut words = self.mask.clone();
        for (mask, &flag) in words
            .chunks_exact_mut(v.div_ceil(32))
            .zip(&self.constrained)
        {
            if flag == 0 {
                mask.fill(u32::MAX);
            }
        }
        words
    }

    fn competes(&self, row: usize, token: usize, v: usize) -> bool {
        self.constrained[row] == 0
            || (self.mask[row * v.div_ceil(32) + token / 32] >> (token % 32)) & 1 != 0
    }
    /// The sampler's Gumbel noise (`gumbel_rows`).
    fn noise(&self, row: usize, token: usize) -> f32 {
        let draw = &self.draws[row * 6..row * 6 + 6];
        if draw[0] != 1 {
            return 0.0;
        }
        let (mut c0, mut c1, mut c2, mut c3) = (token as u32, draw[3], draw[4], draw[5]);
        let (mut k0, mut k1) = (draw[1], draw[2]);
        for _ in 0..10 {
            let p0 = u64::from(3528531795u32) * u64::from(c0);
            let p1 = u64::from(3449720151u32) * u64::from(c2);
            let next0 = (p1 >> 32) as u32 ^ c1 ^ k0;
            let next2 = (p0 >> 32) as u32 ^ c3 ^ k1;
            c0 = next0;
            c1 = p1 as u32;
            c2 = next2;
            c3 = p0 as u32;
            k0 = k0.wrapping_add(2654435769);
            k1 = k1.wrapping_add(3144134277);
        }
        let uniform = ((c0 >> 9) as f32 + 0.5) * 0.00000011920928955078125;
        -(-uniform.ln()).ln()
    }
    /// What the sampler selects from row `row` of `logits`: the competing
    /// finite logit with the largest `logit / temperature + noise`.
    fn select(&self, row: usize, logits: &[f32], v: usize) -> Option<usize> {
        (0..v)
            .filter(|&token| logits[row * v + token].is_finite() && self.competes(row, token, v))
            .map(|token| {
                (
                    logits[row * v + token] / self.temperature[row] + self.noise(row, token),
                    token,
                )
            })
            .fold(None, |best: Option<(f32, usize)>, candidate| match best {
                Some(best) if best.0 >= candidate.0 => Some(best),
                _ => Some(candidate),
            })
            .map(|(_, token)| token)
    }
}

struct Tensors {
    hidden: Tensor,
    norm: Tensor,
    top: Tensor,
    bit3: Tensor,
    rest: Tensor,
    scales: Tensor,
    radius: Tensor,
    out_rows: Tensor,
    draws: Tensor,
    temperature: Tensor,
    mask: Tensor,
}

fn tensor(device: &Device, element: Element, shape: &[usize], bytes: Vec<u8>) -> Tensor {
    let shape = shape.iter().map(|x| *x as u64).collect::<Vec<_>>();
    Tensor::from_host(&seismic::Charges::tally(device), element, &shape, &bytes).unwrap()
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn read_bf16(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|bytes| f32::from_bits(u32::from(u16::from_le_bytes(bytes.try_into().unwrap())) << 16))
        .collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

struct Case {
    o: usize,
    m: usize,
    hidden: Vec<f32>,
    norm: Vec<f32>,
    out_rows: Vec<u32>,
    selection: Selection,
}

impl Case {
    /// O rows gathered from M = O + 1 residual rows; `peaked` rows lean
    /// towards head row `v / 3`, so few vocabulary rows compete.
    fn new(o: usize, head: &Head, peaked: bool, rng: &mut Rng) -> Self {
        let (m, d) = (o + 1, head.d);
        let mut hidden = (0..m * d)
            .map(|_| rng.uniform(-1.0, 1.0))
            .collect::<Vec<_>>();
        if peaked {
            let lead = head.row(head.v / 3);
            let length = lead.iter().map(|x| x * x).sum::<f32>().sqrt();
            for row in 0..m {
                for k in 0..d {
                    hidden[row * d + k] = 0.05 * hidden[row * d + k] + 8.0 * lead[k] / length;
                }
            }
        }
        Self {
            o,
            m,
            hidden,
            norm: (0..d).map(|_| rng.uniform(0.75, 1.25)).collect(),
            out_rows: (0..o).map(|i| ((i * 2 + 1) % m) as u32).collect(),
            selection: Selection::new(o, head.v, rng),
        }
    }
    fn tensors(&self, device: &Device, head: &Head) -> Tensors {
        let (v, d, o) = (head.v, head.d, self.o);
        let groups = d / 32;
        let selection = &self.selection;
        Tensors {
            // The levels read the rows as `[M, PT, D]` parts (one part).
            hidden: tensor(device, Element::f32(), &[self.m, 1, d], f32s(&self.hidden)),
            norm: tensor(device, Element::bf16(), &[d], bf16_bytes(&self.norm)),
            top: tensor(
                device,
                Element::u32(),
                &[v, groups, head.bits / 2],
                words(&head.top),
            ),
            bit3: tensor(device, Element::u32(), &[v, groups], words(&head.bit3)),
            rest: tensor(
                device,
                Element::u32(),
                &[v, groups, head.bits / 2 - 1],
                words(&head.rest),
            ),
            scales: tensor(
                device,
                Element::f16(),
                &[v, groups],
                head.scales.iter().flat_map(|s| s.to_le_bytes()).collect(),
            ),
            radius: tensor(device, Element::f32(), &[v, 2], f32s(&head.radius)),
            out_rows: tensor(
                device,
                Element::u32(),
                &[o],
                self.out_rows.iter().flat_map(|r| r.to_le_bytes()).collect(),
            ),
            draws: tensor(device, Element::u32(), &[o, 6], words(&selection.draws)),
            temperature: tensor(device, Element::f32(), &[o], f32s(&selection.temperature)),
            mask: tensor(
                device,
                Element::u32(),
                &[o, v.div_ceil(32)],
                words(&selection.mask_words(v)),
            ),
        }
    }
}

struct Levels {
    coarse: Vec<f32>,
    threshold4: Vec<f32>,
    features: Tensor,
    length: Tensor,
    fine: Vec<f32>,
    threshold5: Vec<f32>,
    exact: Vec<f32>,
    planes: Vec<f32>,
}

struct Readout<'a> {
    device: &'a Device,
    t: &'a Tensors,
    regime: RowRegime,
    cap: Option<F32Bits>,
}
fn cap(value: f32) -> Option<F32Bits> {
    (value > 0.0).then(|| F32Bits::from_f32(value))
}
fn top_spec(softcap: Option<F32Bits>) -> readout_top_rows::Spec {
    readout_top_rows::Spec {
        a: Element::bf16(),
        nw: Element::bf16(),
        softcap,
        has_norm: true,
        has_mask: true,
        precision: Default::default(),
    }
}
fn refine_spec(softcap: Option<F32Bits>) -> readout_refine_rows::Spec {
    readout_refine_rows::Spec {
        a: Element::bf16(),
        softcap,
        has_mask: true,
        precision: Default::default(),
    }
}
fn exact_spec(softcap: Option<F32Bits>) -> readout_exact_rows::Spec {
    readout_exact_rows::Spec {
        a: Element::bf16(),
        softcap,
        has_mask: true,
        precision: Default::default(),
    }
}
fn planes_spec(softcap: Option<F32Bits>) -> readout_planes_rows::Spec {
    readout_planes_rows::Spec {
        a: Element::bf16(),
        nw: Element::bf16(),
        softcap,
        has_norm: true,
        precision: Default::default(),
    }
}

impl Readout<'_> {
    fn zeros(&self, element: Element, shape: &[u64]) -> Tensor {
        Tensor::zeros(&seismic::Charges::tally(self.device), element, shape).unwrap()
    }
    fn dims(&self) -> [(&'static str, u64); 1] {
        [("P", self.t.rest.extents()[2])]
    }
    fn planes(&self, rows: &Tensor) -> Vec<f32> {
        let t = self.t;
        let mut logits = self.zeros(Element::f32(), &[rows.extents()[0], t.top.extents()[0]]);
        self.device
            .prepare_kernel_with_regime::<readout_planes_rows::Entry>(
                &planes_spec(self.cap),
                self.regime,
            )
            .unwrap()
            .dispatch_with_dims(
                &readout_planes_rows::Args {
                    hidden: &t.hidden,
                    norm: Some(&t.norm),
                    top: &t.top,
                    bit3: &t.bit3,
                    rest: &t.rest,
                    scales: &t.scales,
                    out_rows: CertifiedTensor::host(rows),
                    eps: EPSILON,
                    logits: &mut logits,
                },
                &Default::default(),
                &self.dims(),
            )
            .unwrap();
        read_f32(&logits)
    }
    fn refine(
        &self,
        features: &Tensor,
        length: &Tensor,
        coarse: &Tensor,
        floor: &Tensor,
    ) -> (Tensor, Tensor) {
        let t = self.t;
        let mut finer = self.zeros(Element::f32(), coarse.extents());
        let mut threshold = self.zeros(Element::f32(), floor.extents());
        self.device
            .prepare_kernel_with_regime::<readout_refine_rows::Entry>(
                &refine_spec(self.cap),
                self.regime,
            )
            .unwrap()
            .dispatch_with_dims(
                &readout_refine_rows::Args {
                    features,
                    top: &t.top,
                    bit3: &t.bit3,
                    scales: &t.scales,
                    radius: &t.radius,
                    coarse,
                    floor,
                    length,
                    draws: &t.draws,
                    temperature: &t.temperature,
                    mask: Some(&t.mask),
                    finer: &mut finer,
                    threshold: &mut threshold,
                },
                &Default::default(),
                &self.dims(),
            )
            .unwrap();
        (finer, threshold)
    }
    fn exact(&self, features: &Tensor, length: &Tensor, fine: &Tensor, floor: &Tensor) -> Tensor {
        let t = self.t;
        let mut logits = self.zeros(Element::f32(), fine.extents());
        self.device
            .prepare_kernel_with_regime::<readout_exact_rows::Entry>(
                &exact_spec(self.cap),
                self.regime,
            )
            .unwrap()
            .dispatch_with_dims(
                &readout_exact_rows::Args {
                    features,
                    top: &t.top,
                    bit3: &t.bit3,
                    rest: &t.rest,
                    scales: &t.scales,
                    radius: &t.radius,
                    fine,
                    floor,
                    length,
                    draws: &t.draws,
                    temperature: &t.temperature,
                    mask: Some(&t.mask),
                    logits: &mut logits,
                },
                &Default::default(),
                &self.dims(),
            )
            .unwrap();
        logits
    }
    fn run(&self) -> Levels {
        let t = self.t;
        let o = t.out_rows.extents()[0];
        let mut coarse = self.zeros(Element::f32(), &[o, t.top.extents()[0]]);
        let mut threshold4 = self.zeros(Element::f32(), &[o]);
        let mut features = self.zeros(Element::bf16(), &[o, t.hidden.extents()[2]]);
        let mut length = self.zeros(Element::f32(), &[o]);
        self.device
            .prepare_kernel_with_regime::<readout_top_rows::Entry>(&top_spec(self.cap), self.regime)
            .unwrap()
            .dispatch_with_dims(
                &readout_top_rows::Args {
                    hidden: &t.hidden,
                    norm: Some(&t.norm),
                    top: &t.top,
                    scales: &t.scales,
                    radius: &t.radius,
                    out_rows: CertifiedTensor::host(&t.out_rows),
                    draws: &t.draws,
                    temperature: &t.temperature,
                    mask: Some(&t.mask),
                    eps: EPSILON,
                    logits: &mut coarse,
                    threshold: &mut threshold4,
                    features: &mut features,
                    length: &mut length,
                },
                &Default::default(),
                &self.dims(),
            )
            .unwrap();
        let (fine, threshold5) = self.refine(&features, &length, &coarse, &threshold4);
        let exact = self.exact(&features, &length, &fine, &threshold5);
        Levels {
            coarse: read_f32(&coarse),
            threshold4: read_f32(&threshold4),
            features,
            length,
            fine: read_f32(&fine),
            threshold5: read_f32(&threshold5),
            exact: read_f32(&exact),
            planes: self.planes(&t.out_rows),
        }
    }
}

#[test]
fn progressive_selection_selects_what_the_full_readout_selects() {
    let Some(device) = device() else { return };
    let head = Head::new(3001, 2048, 41);
    let mut rng = Rng(5);
    for peaked in [false, true] {
        for o in [1usize, 2, 3, 4, 5, 8] {
            let case = Case::new(o, &head, peaked, &mut rng);
            let t = case.tensors(&device, &head);
            for regime in [evaluate::row_regime(o), RowRegime::General] {
                let context = format!("peaked {peaked} O {o} {regime:?}");
                let levels = Readout {
                    device: &device,
                    t: &t,
                    regime,
                    cap: None,
                }
                .run();
                let (v, d) = (head.v, head.d);
                let x = read_bf16(&levels.features);
                let length = read_f32(&levels.length);
                for row in 0..o {
                    let features = &x[row * d..(row + 1) * d];
                    let host_length = features
                        .iter()
                        .map(|x| f64::from(*x).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    assert!(
                        (f64::from(length[row]) - host_length).abs() <= 1e-5 * host_length,
                        "{context}: row {row} length {} host {host_length}",
                        length[row]
                    );
                    let mut kept = 0;
                    for token in 0..v {
                        let i = row * v + token;
                        let planes = levels.planes[i];
                        let host = head
                            .row(token)
                            .iter()
                            .zip(features)
                            .map(|(w, x)| f64::from(*w) * f64::from(*x))
                            .sum::<f64>();
                        let magnitude = head
                            .row(token)
                            .iter()
                            .zip(features)
                            .map(|(w, x)| f64::from((w * x).abs()))
                            .sum::<f64>();
                        assert!(
                            (f64::from(planes) - host).abs() <= 1e-4 * (magnitude + 1e-6),
                            "{context}: row {row} token {token} planes {planes} host {host}"
                        );
                        let exact = levels.exact[i];
                        if exact.is_finite() {
                            kept += 1;
                            // CUDA's exact level and full pass share one routine,
                            // so they agree bit for bit; Metal's full pass is the
                            // projection library's, within its rounding.
                            if device.backend() == BackendName::Cuda {
                                assert_eq!(
                                    exact.to_bits(),
                                    planes.to_bits(),
                                    "{context}: row {row} token {token} exact {exact} planes {planes}"
                                );
                            } else {
                                assert!(
                                    (f64::from(exact) - f64::from(planes)).abs()
                                        <= 1e-5 * (magnitude + 1e-6),
                                    "{context}: row {row} token {token} exact {exact} planes {planes}"
                                );
                            }
                        } else {
                            assert_eq!(
                                exact,
                                f32::NEG_INFINITY,
                                "{context}: row {row} token {token}"
                            );
                        }
                        // Each level keeps the rows the next keeps.
                        if exact.is_finite() {
                            assert!(
                                levels.fine[i].is_finite(),
                                "{context}: row {row} token {token} skipped level two"
                            );
                        }
                    }
                    assert!(
                        levels.threshold4[row] <= levels.threshold5[row],
                        "{context}: row {row} thresholds"
                    );
                    assert_eq!(
                        case.selection.select(row, &levels.exact, v),
                        case.selection.select(row, &levels.planes, v),
                        "{context}: row {row} selects differently from the full readout"
                    );
                    // A peaked row whose mask admits the leading token.
                    if peaked && case.selection.competes(row, v / 3, v) {
                        assert!(kept * 100 < v, "{context}: row {row} keeps {kept} of {v}");
                    }
                }
                let coarse_finite = levels.coarse.iter().all(|z| z.is_finite());
                assert!(coarse_finite, "{context}: level one covers every row");
            }
        }
    }
}

/// A monotone cap can turn distinct raw logits into equal F32 scores.
/// Bounds must keep every tied competitor, including one preferred by the
/// sampler's token tie rule, while sampled/constrained rows use the same draws.
#[test]
fn progressive_softcap_preserves_full_selection_and_saturated_ties() {
    let Some(device) = device() else { return };
    for bits in [4, 8] {
        let head = Head::with_bits(67, 256, 41, bits);
        let mut rng = Rng(5);
        for rows in [1, 3] {
            let case = Case::new(rows, &head, false, &mut rng);
            let t = case.tensors(&device, &head);
            for cap in [0.0, 0.001, 0.1, 30.0] {
                let levels = Readout {
                    device: &device,
                    t: &t,
                    regime: evaluate::row_regime(rows),
                    cap: self::cap(cap),
                }
                .run();
                for (token, (&selected, &full)) in
                    levels.exact.iter().zip(&levels.planes).enumerate()
                {
                    if selected.is_finite() {
                        assert_eq!(
                            selected.to_bits(),
                            full.to_bits(),
                            "cap {cap} token {token}: survivor and full scan must publish the same dot"
                        );
                    }
                }
                for row in 0..case.o {
                    assert_eq!(
                        case.selection.select(row, &levels.exact, head.v),
                        case.selection.select(row, &levels.planes, head.v),
                        "cap {cap} row {row}: certified selection differs"
                    );
                    assert!(levels.threshold4[row] <= levels.threshold5[row]);
                }
                if cap == 0.001 {
                    let maximum = levels.planes[..head.v]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let tied = levels.planes[..head.v]
                        .iter()
                        .filter(|&&z| z == maximum)
                        .count();
                    assert!(tied > 1, "the fixture must create actual published ties");
                }
            }
        }
    }
}

/// The full planes readout projects every row class, in blocks of `PROGRESSIVE_ROW_LIMIT` rows:
/// each row's logits are its features' exact dot products with the head.
#[test]
fn planes_readout_projects_every_row_class() {
    let Some(device) = device() else { return };
    let head = Head::new(301, 1088, 43);
    let mut rng = Rng(11);
    for o in [PROGRESSIVE_ROW_LIMIT + 1, 16, 21] {
        let case = Case::new(o, &head, false, &mut rng);
        let t = case.tensors(&device, &head);
        let (v, d) = (head.v, head.d);
        let planes = Readout {
            device: &device,
            t: &t,
            regime: evaluate::row_regime(o),
            cap: None,
        }
        .planes(&t.out_rows);
        for row in 0..o {
            let source = case.out_rows[row] as usize;
            let hidden = &case.hidden[source * d..(source + 1) * d];
            let mean = hidden.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / d as f64;
            let inverse = 1.0 / (mean + f64::from(EPSILON)).sqrt();
            let features = hidden
                .iter()
                .zip(&case.norm)
                .map(|(x, w)| {
                    f64::from(bf16_round(
                        (f64::from(*x) * inverse * f64::from(bf16_round(*w))) as f32,
                    ))
                })
                .collect::<Vec<_>>();
            for token in 0..v {
                let (host, magnitude) = head.row(token).iter().zip(&features).fold(
                    (0f64, 0f64),
                    |(sum, size), (w, x)| {
                        (sum + f64::from(*w) * x, size + (f64::from(*w) * x).abs())
                    },
                );
                let device = f64::from(planes[row * v + token]);
                // The features may round to a neighbouring bf16 value.
                assert!(
                    (device - host).abs() <= 4e-3 * magnitude + 1e-6,
                    "O {o} row {row} token {token}: planes {device} host {host}"
                );
            }
        }
    }
}

/// The same prefix of rows must select the same tokens in a batched full
/// projection and a short verification call, within F32 rounding.
#[test]
fn planes_batched_full_pass_selects_what_the_scalar_pass_selects() {
    let Some(device) = device() else { return };
    if device.backend() != BackendName::Metal {
        return;
    }
    let head = Head::new(3001, 2048, 47);
    let (v, d) = (head.v, head.d);
    let mut rng = Rng(13);
    let scalar_rows = PROGRESSIVE_ROW_LIMIT;
    let project = |t: &Tensors, out_rows: &Tensor| {
        let regime = evaluate::row_regime(out_rows.extents()[0] as usize);
        Readout {
            device: &device,
            t,
            regime,
            cap: None,
        }
        .planes(out_rows)
    };
    for peaked in [false, true] {
        for o in [PROGRESSIVE_ROW_LIMIT + 1, 16, 17] {
            let case = Case::new(o, &head, peaked, &mut rng);
            let t = case.tensors(&device, &head);
            // Feed the same leading rows to both calls.
            let first = tensor(
                &device,
                Element::u32(),
                &[scalar_rows],
                case.out_rows[..scalar_rows]
                    .iter()
                    .flat_map(|r| r.to_le_bytes())
                    .collect(),
            );
            let (scalar, batched) = (project(&t, &first), project(&t, &t.out_rows));
            for row in 0..scalar_rows {
                let source = case.out_rows[row] as usize;
                let hidden = &case.hidden[source * d..(source + 1) * d];
                let mean = hidden.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / d as f64;
                let inverse = 1.0 / (mean + f64::from(EPSILON)).sqrt();
                let features = hidden
                    .iter()
                    .zip(&case.norm)
                    .map(|(x, w)| {
                        f64::from(bf16_round(
                            (f64::from(*x) * inverse * f64::from(bf16_round(*w))) as f32,
                        ))
                    })
                    .collect::<Vec<_>>();
                for token in 0..v {
                    let magnitude = head
                        .row(token)
                        .iter()
                        .zip(&features)
                        .map(|(w, x)| (f64::from(*w) * x).abs())
                        .sum::<f64>();
                    let (a, b) = (scalar[row * v + token], batched[row * v + token]);
                    assert!(
                        (f64::from(a) - f64::from(b)).abs() <= 1e-5 * (magnitude + 1e-6),
                        "peaked {peaked} O {o} row {row} token {token}: scalar {a} batched {b}"
                    );
                }
                assert_eq!(
                    case.selection.select(row, &batched, v),
                    case.selection.select(row, &scalar, v),
                    "peaked {peaked} O {o} row {row}: the batched pass selects differently"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Portable bodies.

fn assert_close(label: &str, native: &[f32], portable: &[f32], scale: f32) {
    assert_eq!(native.len(), portable.len(), "{label}: lengths");
    for (i, (a, b)) in native.iter().zip(portable).enumerate() {
        let close =
            a == b || (a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4 * (scale + b.abs()));
        assert!(close, "{label} {i}: native {a} portable {b}");
    }
}

/// Native survivors cover the portable ones (the natives' margin keeps extra
/// rows near a threshold, never fewer), with agreeing logits where both keep.
fn assert_covers(label: &str, native: &[f32], portable: &[f32], scale: f32) {
    assert_eq!(native.len(), portable.len(), "{label}: lengths");
    for (i, (a, b)) in native.iter().zip(portable).enumerate() {
        if b.is_finite() {
            assert!(
                a.is_finite() && (a - b).abs() <= 1e-4 * (scale + b.abs()),
                "{label} {i}: native {a} portable {b}"
            );
        }
    }
}

#[test]
fn progressive_portable_bodies_match_the_natives() {
    let Some(device) = device() else { return };
    use evaluate::{activation, f32_arg, floats, portable, read_floats, zeros};
    use seismic_loop_ir::{InterpArg, InterpTensor};
    let softcap = 30.0;
    // A vocabulary that is no multiple of 32 or of the scan's rows, and a
    // width with a partial 1,024-column chunk.
    for (v, d, bits) in [
        (67usize, 256usize, 4usize),
        (67, 256, 8),
        (45, 1088, 4),
        (45, 1088, 8),
    ] {
        let head = Head::with_bits(v, d, 77, bits);
        let mut rng = Rng(9);
        let case = Case::new(3, &head, false, &mut rng);
        let (o, m, groups) = (case.o, case.m, d / 32);
        let selection = &case.selection;
        let p = bits / 2 - 1;
        let dims = [("O", o), ("V", v), ("D", d), ("P", p), ("M", m), ("PT", 1)];
        let words = |shape: &[usize], v: &[u32]| {
            InterpArg::Tensor(InterpTensor::from_u32(shape.to_vec(), v))
        };
        let zeros_f32 = |shape: &[usize]| zeros(DType::F32, shape.to_vec());
        let mut inputs = vec![
            ("hidden", floats([m, 1, d], &case.hidden)),
            ("norm", activation(Element::bf16(), [d], &case.norm)),
            ("out_rows", words(&[o], &case.out_rows)),
            ("eps", f32_arg(EPSILON)),
            ("top", words(&[v, groups, p + 1], &head.top)),
            ("bit3", words(&[v, groups], &head.bit3)),
            ("rest", words(&[v, groups, p], &head.rest)),
            (
                "scales",
                activation(
                    Element::f16(),
                    [v, groups],
                    &head
                        .scales
                        .iter()
                        .map(|&bits| f16_value(bits))
                        .collect::<Vec<_>>(),
                ),
            ),
            ("radius", floats([v, 2], &head.radius)),
            ("draws", words(&[o, 6], &selection.draws)),
            ("temperature", floats([o], &selection.temperature)),
            (
                "mask",
                words(&[o, v.div_ceil(32)], &selection.mask_words(v)),
            ),
            ("logits", zeros_f32(&[o, v])),
            ("threshold", zeros_f32(&[o])),
            ("features", zeros(DType::BF16, [o, d])),
            ("length", zeros_f32(&[o])),
        ];
        let top = portable::<readout_top_rows::Entry>(
            &top_spec(cap(softcap)),
            &dims,
            inputs.clone(),
            &["logits", "threshold", "features", "length"],
        );
        let [coarse, threshold4, features, length] =
            ["logits", "threshold", "features", "length"].map(|name| read_floats(&top[name]));
        let full = read_floats(
            &portable::<readout_planes_rows::Entry>(
                &planes_spec(cap(softcap)),
                &dims,
                inputs.clone(),
                &["logits"],
            )["logits"],
        );
        inputs.retain(|(name, _)| {
            !matches!(
                *name,
                "features" | "length" | "hidden" | "norm" | "out_rows" | "eps"
            )
        });
        inputs.extend([
            ("features", InterpArg::Tensor(top["features"].clone())),
            ("length", InterpArg::Tensor(top["length"].clone())),
            ("coarse", floats([o, v], &coarse)),
            ("floor", floats([o], &threshold4)),
            ("finer", zeros_f32(&[o, v])),
        ]);
        let refine = portable::<readout_refine_rows::Entry>(
            &refine_spec(cap(softcap)),
            &dims,
            inputs.clone(),
            &["finer", "threshold"],
        );
        let [fine, threshold5] = ["finer", "threshold"].map(|name| read_floats(&refine[name]));
        inputs.retain(|(name, _)| !matches!(*name, "coarse" | "floor" | "finer" | "threshold"));
        inputs.extend([
            ("fine", floats([o, v], &fine)),
            ("floor", floats([o], &threshold5)),
        ]);
        let exact = read_floats(
            &portable::<readout_exact_rows::Entry>(
                &exact_spec(cap(softcap)),
                &dims,
                inputs,
                &["logits"],
            )["logits"],
        );
        assert!(exact.iter().any(|z| z.is_finite()) && exact.iter().any(|z| !z.is_finite()));

        let t = case.tensors(&device, &head);
        let scale = full.iter().fold(0f32, |a, b| a.max(b.abs()));
        let context = format!("V {v} D {d}");
        for regime in [RowRegime::Verify, RowRegime::General] {
            let levels = Readout {
                device: &device,
                t: &t,
                regime,
                cap: cap(softcap),
            }
            .run();
            assert_close(
                &format!("{context} top logits"),
                &levels.coarse,
                &coarse,
                scale,
            );
            assert_close(
                &format!("{context} top threshold"),
                &levels.threshold4,
                &threshold4,
                scale,
            );
            assert_close(
                &format!("{context} features"),
                &read_bf16(&levels.features),
                &features,
                1.0,
            );
            assert_close(
                &format!("{context} length"),
                &read_f32(&levels.length),
                &length,
                1.0,
            );
            assert_close(&format!("{context} planes"), &levels.planes, &full, scale);
            assert_close(
                &format!("{context} refine threshold"),
                &levels.threshold5,
                &threshold5,
                scale,
            );
        }
        // Each native level from the portable previous level.
        let readout = Readout {
            device: &device,
            t: &t,
            regime: RowRegime::Verify,
            cap: cap(softcap),
        };
        let features_tensor = tensor(&device, Element::bf16(), &[o, d], bf16_bytes(&features));
        let length_tensor = tensor(&device, Element::f32(), &[o], f32s(&length));
        let native_refine = readout.refine(
            &features_tensor,
            &length_tensor,
            &tensor(&device, Element::f32(), &[o, v], f32s(&coarse)),
            &tensor(&device, Element::f32(), &[o], f32s(&threshold4)),
        );
        assert_covers(
            &format!("{context} refine from portable"),
            &read_f32(&native_refine.0),
            &fine,
            scale,
        );
        assert_close(
            &format!("{context} refine threshold from portable"),
            &read_f32(&native_refine.1),
            &threshold5,
            scale,
        );
        let native_exact = readout.exact(
            &features_tensor,
            &length_tensor,
            &tensor(&device, Element::f32(), &[o, v], f32s(&fine)),
            &tensor(&device, Element::f32(), &[o], f32s(&threshold5)),
        );
        assert_covers(
            &format!("{context} exact from portable"),
            &read_f32(&native_exact),
            &exact,
            scale,
        );
    }
}

fn project(
    device: &Device,
    features: &Tensor,
    weight: &Tensor,
    tokens: Option<&Tensor>,
    scale: &Tensor,
    softcap: f32,
    regime: RowRegime,
) -> Result<Vec<f32>, DispatchError> {
    let columns = tokens.map_or(weight.extents()[0], |t| t.extents()[1]);
    let mut logits = Tensor::zeros(
        &seismic::Charges::tally(device),
        Element::f32(),
        &[features.extents()[0], columns],
    )
    .unwrap();
    device
        .prepare_kernel_with_regime::<readout_project_rows::Entry>(
            &readout_project_rows::Spec {
                a: Element::bf16(),
                ow: Element::bf16(),
                has_token_rows: tokens.is_some(),
                has_weight_scale: true,
                precision: Default::default(),
            },
            regime,
        )
        .unwrap()
        .dispatch_in_place(&readout_project_rows::Args {
            features,
            weight,
            token_rows: tokens.map(CertifiedTensor::host),
            weight_scale: Some(scale),
            softcap,
            logits: &mut logits,
        })?;
    Ok(read_f32(&logits))
}

/// Missing IDs produce negative infinity. Other out-of-domain values must
/// fail certification before the projection is allowed to read a weight row.
#[test]
fn prepared_full_and_indexed_share_projection_and_mask_invalid_ids() {
    let Some(device) = device() else { return };
    let (o, v, d, s) = (2usize, 9usize, 64usize, 5usize);
    let features = (0..o * d)
        .map(|i| bf16_round(((i * 13 % 31) as f32 - 15.0) / 32.0))
        .collect::<Vec<_>>();
    let weights = (0..v * d)
        .map(|i| bf16_round(((i * 7 % 43) as f32 - 21.0) / 64.0))
        .collect::<Vec<_>>();
    let features_tensor = tensor(&device, Element::bf16(), &[o, d], bf16_bytes(&features));
    let weight_tensor = tensor(&device, Element::bf16(), &[v, d], bf16_bytes(&weights));
    let ids = [8i32, 2, 2, -1, 9, 0, 7, 3, i32::MAX, -17];
    let scale_tensor = tensor(&device, Element::f32(), &[1], f32s(&[-0.75]));
    let indexed = |ids: &[i32]| {
        tensor(
            &device,
            Element::i32(),
            &[o, s],
            ids.iter().flat_map(|id| id.to_le_bytes()).collect(),
        )
    };
    let run = |tokens: Option<&Tensor>, cap| {
        project(
            &device,
            &features_tensor,
            &weight_tensor,
            tokens,
            &scale_tensor,
            cap,
            RowRegime::Verify,
        )
    };
    let valid = ids.map(|x| if x < 0 || x as usize >= v { -1 } else { x });
    for i in [4, 8, 9] {
        let mut invalid = valid;
        invalid[i] = ids[i];
        assert!(
            matches!(run(Some(&indexed(&invalid)),0.0),Err(DispatchError::CertValidation{param,..}) if param=="token_rows"),
            "invalid id {}",
            ids[i]
        );
    }
    let tokens = indexed(&valid);
    for cap in [0.0f32, 0.1, 30.0] {
        let full = run(None, cap).unwrap();
        let indexed = run(Some(&tokens), cap).unwrap();
        for row in 0..o {
            for column in 0..s {
                let id = ids[row * s + column];
                let actual = indexed[row * s + column];
                if id < 0 || id as usize >= v {
                    assert_eq!(actual, f32::NEG_INFINITY);
                    continue;
                }
                let sum = (0..d)
                    .map(|k| features[row * d + k] * weights[id as usize * d + k])
                    .sum::<f32>()
                    * -0.75;
                let expected = if cap > 0.0 {
                    cap * (sum / cap).tanh()
                } else {
                    sum
                };
                assert!(
                    (actual - expected).abs() <= 2e-5,
                    "indexed {actual} oracle {expected}"
                );
                assert!(
                    (actual - full[row * v + id as usize]).abs() <= 2e-5,
                    "canonical projection differs between Full and Indexed"
                );
            }
        }
    }
}

/// Issue #458: the shortlist tail beyond 16 or 32 lanes must be written.
#[test]
fn prepared_indexed_gather_matches_oracle_across_shortlist_tails() {
    let devices = seismic_native_tests::devices(&[
        BackendName::Vulkan,
        BackendName::Cuda,
        BackendName::Metal,
    ]);
    if devices.is_empty() {
        return;
    }
    for device in devices {
        for (o, v, d, s) in [
            (1usize, 64usize, 64usize, 37usize),
            (2, 19, 64, 5),
            (2, 64, 64, 17),
            (1, 64, 64, 33),
        ] {
            let features = (0..o * d)
                .map(|i| bf16_round(((i * 13 % 31) as f32 - 15.0) / 32.0))
                .collect::<Vec<_>>();
            let weights = (0..v * d)
                .map(|i| bf16_round(((i * 7 % 43) as f32 - 21.0) / 64.0))
                .collect::<Vec<_>>();
            let ids = (0..o * s)
                .map(|idx| {
                    if idx % 11 == 5 || idx % 13 == 9 {
                        -1i32
                    } else {
                        ((idx * 7 + 3) % v) as i32
                    }
                })
                .collect::<Vec<_>>();
            let features_tensor = tensor(&device, Element::bf16(), &[o, d], bf16_bytes(&features));
            let weight_tensor = tensor(&device, Element::bf16(), &[v, d], bf16_bytes(&weights));
            let tokens = tensor(
                &device,
                Element::i32(),
                &[o, s],
                ids.iter().flat_map(|id| id.to_le_bytes()).collect(),
            );
            let scale_tensor = tensor(&device, Element::f32(), &[1], f32s(&[-0.75]));
            for regime in [evaluate::row_regime(o), RowRegime::General] {
                let actual = project(
                    &device,
                    &features_tensor,
                    &weight_tensor,
                    Some(&tokens),
                    &scale_tensor,
                    30.0,
                    regime,
                )
                .unwrap();
                assert_eq!(actual.len(), o * s);
                for row in 0..o {
                    for col in 0..s {
                        let id = ids[row * s + col];
                        let got = actual[row * s + col];
                        if id < 0 || id as usize >= v {
                            assert_eq!(
                                got,
                                f32::NEG_INFINITY,
                                "{:?} S={s} {regime:?} ({row},{col})",
                                device.backend()
                            );
                            continue;
                        }
                        let sum = (0..d)
                            .map(|k| features[row * d + k] * weights[id as usize * d + k])
                            .sum::<f32>()
                            * -0.75;
                        let expected = 30.0 * (sum / 30.0).tanh();
                        assert!(
                            (got - expected).abs() <= 2e-5,
                            "{:?} S={s} {regime:?} ({row},{col}): got {got}, expected {expected}",
                            device.backend()
                        );
                    }
                }
            }
        }
    }
}
