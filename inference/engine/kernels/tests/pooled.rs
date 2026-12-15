// `pool_rows` (attention.seismic) against an independent host model of pooled
// rows: each row's u (LayerNorm-ed per token under a token norm, and gate
// scores) appended to the window, each complete group of RATE tokens pooled
// (softmax-gated, with a per-place gate term or none, or mean), RMS-normed
// unless its tokens were,
// rotated at its first token's coordinates, rounded by the independent
// rounding model (a rounded row from its pooled row, norm and rotation each
// held in the activation element) and stored in the row element. The typed CPU kernel
// is checked against the host model. Each available backend must agree with
// both references on the window planes (but a token-normed u, within F32
// arithmetic order), block rows written and origin coordinates exactly, the
// latents within F32 arithmetic order, the rounded
// block rows identical but where an F32 input sits on a rounding boundary.

mod common;
#[path = "common/pooling.rs"]
mod pooling;
mod rounding_model;
mod versions_common;

use common::bound::{self, Library};
use magnitude_kernels::entries::pool_rows;
use pooling::{Pool, pool};
use rounding_model::{COMPRESSED, INDEX, NONE, Rounding};
use seismic::{BackendName, Device, Element};
use versions_common::*;

const EPSILON: f32 = 1e-6;
/// Physical window rows; position p's is (7 p) mod 64, so no two pending
/// tokens are adjacent and every member is a span of its own.
const WINDOW_ROWS: usize = 64;
const WINDOW_SLAB_ROWS: usize = 8;
const BLOCK_ROWS: usize = 256;
const BLOCK_SLAB_ROWS: usize = 32;

/// One launch over the tokens at positions `first..first + rows` of one
/// sequence; the earlier tokens of the first row's group are pending in the
/// window.
#[derive(Clone)]
struct Case {
    /// The activation element `A`, which a rounded row is held in.
    element: Element,
    /// The block plane's row element `Y`.
    row: Element,
    p: usize,
    s: usize,
    adjacent: bool,
    trailing: bool,
    gated: bool,
    /// The per-place gate term `[rate, W]` (`position`), if any.
    places: Vec<Vec<f32>>,
    /// `PoolNorm::Token`'s bias: the tokens are LayerNorm-ed before pooling.
    bias: Option<Vec<f32>>,
    rate: usize,
    rounding: Rounding,
    first: usize,
    rows: usize,
    /// Per position from the first pending one: u, g (gated) and the
    /// coordinates.
    u: Vec<Vec<f32>>,
    g: Vec<Vec<f32>>,
    norm: Vec<f32>,
    components: Vec<i32>,
    frequencies: Vec<f32>,
    amplitudes: Vec<f32>,
}

fn coordinates(position: usize) -> [i32; 4] {
    [
        position as i32,
        position as i32 / 2 + 3,
        position as i32 % 5,
        0,
    ]
}

fn window_of(position: usize) -> usize {
    position * 7 % WINDOW_ROWS
}

fn block_of(group: usize) -> usize {
    (3 + group * 2) % BLOCK_ROWS
}

impl Case {
    #[allow(clippy::too_many_arguments)]
    fn new(
        element: Element,
        (p, s, adjacent, trailing): (usize, usize, bool, bool),
        gated: bool,
        rate: usize,
        rounding: Rounding,
        first: usize,
        rows: usize,
        seed: u64,
    ) -> Self {
        let w = 2 * p + s;
        let mut random = Random(seed);
        let start = first - first % rate;
        let mut draw = |scale: f32| (0..w).map(|_| random.next() * scale).collect::<Vec<_>>();
        let u = (start..first + rows).map(|_| draw(1.5)).collect();
        let g = (start..first + rows)
            .map(|_| if gated { draw(2.0) } else { Vec::new() })
            .collect();
        let norm = draw(0.5).iter().map(|x| 1.0 + x).collect();
        Self {
            element,
            row: element,
            places: Vec::new(),
            bias: None,
            p,
            s,
            adjacent,
            trailing,
            gated,
            rate,
            rounding,
            first,
            rows,
            u,
            g,
            norm,
            // Three coordinate axes, a rotary base of 1e4.
            components: (0..p).map(|pair| (pair % 3) as i32).collect(),
            frequencies: (0..p)
                .map(|pair| 1.0e4f64.powf(-((2 * pair) as f64) / (2 * p) as f64) as f32)
                .collect(),
            amplitudes: vec![1.0; p],
        }
    }

    /// This case's rotary table as a YaRN-extended layer derives it: one
    /// position axis, the high frequencies kept, the low ones divided by the
    /// extension factor 16 over a linear ramp, every pair scaled by the
    /// attention factor 0.1 ln 16 + 1.
    fn with_yarn(mut self) -> Self {
        let p = self.p;
        self.components = vec![0; p];
        self.frequencies = (0..p)
            .map(|pair| {
                let base = 1.0e4f64.powf(-((2 * pair) as f64) / (2 * p) as f64);
                let ramp = ((pair as f64 - 4.0) / 16.0).clamp(0.0, 1.0);
                (base * ((1.0 - ramp) + ramp / 16.0)) as f32
            })
            .collect();
        self.amplitudes = vec![(0.1 * 16f64.ln() + 1.0) as f32; p];
        self
    }

    /// GLM-5.3-Flash's indexer keys: each token LayerNorm-ed with a bias,
    /// gated with a per-place term, stored in an F32 key plane.
    fn with_token_keys(mut self, seed: u64) -> Self {
        let mut random = Random(seed);
        let w = self.w();
        self.row = Element::f32();
        self.places = (0..self.rate)
            .map(|_| (0..w).map(|_| random.next() * 2.0).collect())
            .collect();
        self.bias = Some((0..w).map(|_| random.next() * 0.25).collect());
        self
    }

    fn w(&self) -> usize {
        2 * self.p + self.s
    }
    /// The launch of this case's first `rows` rows alone, over the same
    /// tokens: the accepted prefix of a verify.
    fn prefix(&self, rows: usize) -> Self {
        let kept = self.first - self.start() + rows;
        let mut prefix = self.clone();
        prefix.rows = rows;
        prefix.u.truncate(kept);
        prefix.g.truncate(kept);
        prefix
    }
    /// A token's u as the window holds it: LayerNorm-ed under a token norm.
    fn token(&self, u: &[f32]) -> Vec<f32> {
        let Some(bias) = &self.bias else {
            return u.to_vec();
        };
        let w = u.len() as f32;
        let mean = u.iter().sum::<f32>() / w;
        let variance = u.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / w;
        let inverse = 1.0 / (variance + EPSILON).sqrt();
        u.iter()
            .zip(&self.norm)
            .zip(bias)
            .map(|((x, n), b)| (x - mean) * inverse * n + b)
            .collect()
    }
    /// Whether a value is held in BF16: a rounded row's model holds its
    /// pooled row, norm and rotation in the activation element (DeepSeek
    /// V4.1's BF16), an unrounded row's nothing.
    fn holds(&self) -> bool {
        self.rounding.block != 0 && self.element == Element::bf16()
    }
    fn hold(&self, x: f32) -> f32 {
        if self.holds() { bf16_round(x) } else { x }
    }
    fn gt(&self) -> usize {
        usize::from(self.gated)
    }
    /// The window plane's row width: u, then g.
    fn window_width(&self) -> usize {
        (1 + self.gt()) * self.w()
    }
    fn start(&self) -> usize {
        self.first - self.first % self.rate
    }
    fn position(&self, row: usize) -> usize {
        self.first + row
    }
    fn completes(&self, position: usize) -> bool {
        (position + 1) % self.rate == 0
    }
    /// The launch's spans per row: a completing row's earlier members.
    fn spans(&self) -> usize {
        self.rate - 1
    }

    /// Per row: window destination (a pending token's), window spans (its
    /// group's earlier members, one span each), block destination, its
    /// coordinates.
    fn controls(&self) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
        let mut window_destinations = Vec::new();
        let mut window_visible = Vec::new();
        let mut block_destinations = Vec::new();
        let mut row_coordinates = Vec::new();
        for row in 0..self.rows {
            let position = self.position(row);
            let complete = self.completes(position);
            window_destinations.push(if complete {
                -1
            } else {
                window_of(position) as i32
            });
            block_destinations.push(if complete {
                block_of(position / self.rate) as i32
            } else {
                -1
            });
            let members = position - position % self.rate..position;
            let spans =
                members.map(|member| [window_of(member) as i32, window_of(member) as i32 + 1]);
            window_visible.extend(
                spans
                    .chain(std::iter::repeat([0, 0]))
                    .take(self.spans())
                    .flatten(),
            );
            row_coordinates.extend(coordinates(position));
        }
        (
            window_destinations,
            window_visible,
            block_destinations,
            row_coordinates,
        )
    }

    /// The window planes before the launch: the pending tokens before it.
    fn window_planes(&self) -> (Vec<f32>, Vec<i32>) {
        let width = self.window_width();
        let mut rows = vec![SENTINEL; WINDOW_ROWS * width];
        let mut coordinate_rows = vec![-7; WINDOW_ROWS * 4];
        for position in self.start()..self.first {
            self.write_window(&mut rows, &mut coordinate_rows, position);
        }
        (rows, coordinate_rows)
    }

    fn write_window(&self, rows: &mut [f32], coordinate_rows: &mut [i32], position: usize) {
        let (width, at, index) = (
            self.window_width(),
            window_of(position),
            position - self.start(),
        );
        rows[at * width..][..self.w()].copy_from_slice(&self.token(&self.u[index]));
        rows[at * width + self.w()..][..self.gt() * self.w()].copy_from_slice(&self.g[index]);
        coordinate_rows[at * 4..][..4].copy_from_slice(&coordinates(position));
    }

    /// The case's rotary layout: pair `pair`'s (lo, hi) columns.
    fn columns(&self, pair: usize) -> (usize, usize) {
        let first = if self.trailing { self.s } else { 0 };
        if self.adjacent {
            (first + 2 * pair, first + 2 * pair + 1)
        } else {
            (first + pair, first + pair + self.p)
        }
    }
}

/// The outcome of a launch: its three results and the planes it wrote.
#[derive(Debug)]
struct Outcome {
    latent: Vec<f32>,
    latent_rows: Vec<i32>,
    latent_coordinates: Vec<i32>,
    window: Vec<f32>,
    window_coordinates: Vec<i32>,
    blocks: Vec<f32>,
}

/// Independent host model in the declared F32 arithmetic order.
fn model(case: &Case) -> Outcome {
    let w = case.w();
    let (mut window, mut window_coordinates) = case.window_planes();
    let mut blocks = vec![SENTINEL; BLOCK_ROWS * w];
    let mut latent = vec![0.0; case.rows * w];
    let mut latent_rows = vec![-1; case.rows];
    let mut latent_coordinates = vec![0; case.rows * 4];
    for row in 0..case.rows {
        let position = case.position(row);
        if !case.completes(position) {
            case.write_window(&mut window, &mut window_coordinates, position);
            continue;
        }
        let group = position - position % case.rate;
        let members = (group..=position)
            .map(|member| member - case.start())
            .collect::<Vec<_>>();
        let u = members
            .iter()
            .map(|&m| case.token(&case.u[m]))
            .collect::<Vec<_>>();
        // Member i's gate scores plus its place's term.
        let gate = |i: usize, c: usize| {
            case.g[members[i]][c] + case.places.get(i).map_or(0.0, |place| place[c])
        };
        let pooled = (0..w)
            .map(|c| {
                if case.gated {
                    let top = (0..case.rate).fold(f32::NEG_INFINITY, |top, i| top.max(gate(i, c)));
                    let total =
                        (0..case.rate).fold(0.0f32, |total, i| total + (gate(i, c) - top).exp());
                    (0..case.rate).fold(0.0f32, |sum, i| {
                        sum + (gate(i, c) - top).exp() / total * u[i][c]
                    })
                } else {
                    u.iter().fold(0.0f32, |sum, u| sum + u[c]) / case.rate as f32
                }
            })
            .map(|x| case.hold(x))
            .collect::<Vec<_>>();
        let normed = if case.bias.is_some() {
            pooled
        } else {
            let squares = pooled.iter().fold(0.0f32, |sum, x| sum + x * x);
            let inverse = 1.0 / (squares / w as f32 + EPSILON).sqrt();
            pooled
                .iter()
                .zip(&case.norm)
                .map(|(x, n)| case.hold(x * inverse * n))
                .collect::<Vec<_>>()
        };
        let origin = coordinates(group);
        let mut rotated = normed.clone();
        for pair in 0..case.p {
            let (lo, hi) = case.columns(pair);
            let angle = origin[case.components[pair] as usize] as f32 * case.frequencies[pair];
            let (c, s) = (
                angle.cos() * case.amplitudes[pair],
                angle.sin() * case.amplitudes[pair],
            );
            rotated[lo] = normed[lo] * c - normed[hi] * s;
            rotated[hi] = normed[hi] * c + normed[lo] * s;
        }
        let rotated = rotated
            .into_iter()
            .map(|x| case.hold(x))
            .collect::<Vec<_>>();
        let destination = block_of(position / case.rate);
        for (target, value) in blocks[destination * w..][..w]
            .iter_mut()
            .zip(rounding_model::round(case.rounding, &rotated))
        {
            *target = if case.row == Element::bf16() {
                bf16_round(value)
            } else {
                value
            };
        }
        latent[row * w..][..w].copy_from_slice(&normed);
        latent_rows[row] = destination as i32;
        latent_coordinates[row * 4..][..4].copy_from_slice(&origin);
    }
    Outcome {
        latent,
        latent_rows,
        latent_coordinates,
        window,
        window_coordinates,
        blocks,
    }
}

/// Build the arguments once per launch, including the state of pending tokens.
/// A supplied history lets a test vary physical spans without changing the sequence.
fn with_inputs<T>(case: &Case, visible: Option<&[i32]>, run: impl FnOnce(Pool<'_>) -> T) -> T {
    let (wd, spans, bd, coordinates) = case.controls();
    let (window, window_coordinates) = case.window_planes();
    let first = case.first - case.start();
    let gate = case.gated.then(|| case.g[first..].concat());
    let places = (!case.places.is_empty()).then(|| case.places.concat());
    run(Pool {
        activation: case.element,
        row: case.row,
        width: case.w(),
        adjacent: case.adjacent,
        trailing: case.trailing,
        rate: case.rate,
        rounding: case.rounding,
        u: &case.u[first..].concat(),
        g: gate.as_deref(),
        position: places.as_deref(),
        norm: &case.norm,
        bias: case.bias.as_deref(),
        components: &case.components,
        frequencies: &case.frequencies,
        amplitudes: &case.amplitudes,
        coordinates: &coordinates,
        visible: visible.unwrap_or(&spans),
        window_destinations: &wd,
        block_destinations: &bd,
        window: &window,
        window_coordinates: &window_coordinates,
        blocks: &vec![SENTINEL; BLOCK_ROWS * case.w()],
        win_slab: WINDOW_SLAB_ROWS,
        blk_slab: BLOCK_SLAB_ROWS,
        eps: EPSILON,
    })
}

fn backends(case: &Case) -> Vec<Device> {
    let spec = with_inputs(case, None, |input| input.spec());
    seismic_native_tests::setup(
        &[
            BackendName::Cpu,
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
        ],
        |setup| setup.admit::<pool_rows::Entry>(&spec),
    )
}

fn run(device: &Device, case: &Case, visible: Option<&[i32]>) -> Outcome {
    let result = with_inputs(case, visible, |input| pool(device, input));
    let words = |tensor: &seismic::Tensor| {
        tensor
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    Outcome {
        latent: read(&result.latent),
        latent_rows: words(&result.latent_rows),
        latent_coordinates: words(&result.latent_coordinates),
        window: read(&result.window),
        window_coordinates: words(&result.window_coordinates),
        blocks: read(&result.blocks),
    }
}

/// `actual` agrees with `expected` for `case`: the window planes, written
/// block rows and origins exactly; the latents within F32 arithmetic order.
/// A rounded block plane is identical but for one value in 512 and one
/// rounding run, each within one code of its element (an F32 input on a
/// rounding boundary). An unrounded one is the rotated latent in its
/// element, so it agrees as the latents do (the backends' rotary sines
/// differ in their last bits), within one code in BF16.
fn agree(label: &str, case: &Case, backend: BackendName, actual: &Outcome, expected: &Outcome) {
    if let Some(bias) = &case.bias {
        // Under a token norm the window holds each token's computed
        // LayerNorm, within the LayerNorm bound of `backend`'s library and
        // the host's; its gate scores and unwritten rows are copies, held
        // exactly.
        assert_eq!(
            actual.window.len(),
            expected.window.len(),
            "{label}: window plane"
        );
        let libraries = (&Library::of(backend), &Library::of(BackendName::Cpu));
        let mut bounds = vec![0.0; expected.window.len()];
        for (index, u) in case.u.iter().enumerate() {
            let at = window_of(case.start() + index) * case.window_width();
            bounds[at..][..case.w()].copy_from_slice(&bound::layer_norm_between(
                libraries, u, &case.norm, bias, EPSILON,
            ));
        }
        for (index, ((a, e), bound)) in actual
            .window
            .iter()
            .zip(&expected.window)
            .zip(&bounds)
            .enumerate()
        {
            let held =
                a.to_bits() == e.to_bits() || (f64::from(*a) - f64::from(*e)).abs() <= *bound;
            assert!(held, "{label}: window[{index}] {a} vs {e}, bound {bound}");
        }
    } else {
        assert!(
            same_bits(&actual.window, &expected.window),
            "{label}: window plane"
        );
    }
    assert_eq!(
        actual.window_coordinates, expected.window_coordinates,
        "{label}: window coordinates"
    );
    assert_eq!(
        actual.latent_rows, expected.latent_rows,
        "{label}: latent rows"
    );
    assert_eq!(
        actual.latent_coordinates, expected.latent_coordinates,
        "{label}: latent coordinates"
    );
    // A held latent may sit one BF16 code (2^-7 |x|) apart where its F32
    // value straddles a BF16 rounding boundary.
    let held = if case.holds() { 2f32.powi(-7) } else { 0.0 };
    for (index, (a, e)) in actual.latent.iter().zip(&expected.latent).enumerate() {
        assert!(
            (a - e).abs() <= 1e-6 + (1e-5 + held) * e.abs(),
            "{label}: latent[{index}] {a} vs {e}"
        );
    }
    assert_eq!(
        actual.blocks.len(),
        expected.blocks.len(),
        "{label}: block plane"
    );
    if case.rounding.block == 0 {
        // A stored value is a latent pair (v, w) turned, v c - w s: with v, w
        // within the latent bar b(x) = 1e-6 + 1e-5 |x| and c, s within the
        // fast sine's 2^-13 absolute error on the reduced angle (Metal Shading
        // Language, fast-math sin/cos on [-pi, pi]), it is within
        // 2 b(m) + 2^-12 m of the oracle's, m the row's largest |value|; a BF16
        // plane adds one code (2^-7 |x|) of its publication.
        let w = case.w();
        let publication = if case.row == Element::f32() {
            0.0
        } else {
            2f32.powi(-7)
        };
        for (row, (a, e)) in actual
            .blocks
            .chunks(w)
            .zip(expected.blocks.chunks(w))
            .enumerate()
        {
            let m = e.iter().fold(0f32, |m, x| m.max(x.abs()));
            let bound = 2.0 * (1e-6 + 1e-5 * m) + 2f32.powi(-12) * m;
            for (column, (a, e)) in a.iter().zip(e).enumerate() {
                let limit = bound + publication * e.abs();
                assert!(
                    (a - e).abs() <= limit,
                    "{label}: block [{row}, {column}] {a} vs {e}"
                );
            }
        }
        return;
    }
    let differing = actual
        .blocks
        .iter()
        .zip(&expected.blocks)
        .filter(|(a, e)| a.to_bits() != e.to_bits())
        .inspect(|(a, e)| {
            assert!(
                (*a - *e).abs() <= a.abs().max(e.abs()),
                "{label}: block value {a} vs {e}"
            )
        })
        .count();
    assert!(
        differing <= actual.blocks.len() / 512 + 16,
        "{label}: {differing} block values differ"
    );
}

fn check(case: &Case, label: &str) {
    let devices = backends(case);
    let expected = model(case);
    let cpu = devices.iter().find(|d| d.backend() == BackendName::Cpu);
    let oracle = match cpu {
        Some(device) => run(device, case, None),
        None => run(&seismic_native_tests::cpu(), case, None),
    };
    agree(
        &format!("{label} CPU"),
        case,
        BackendName::Cpu,
        &oracle,
        &expected,
    );
    for device in devices
        .into_iter()
        .filter(|d| d.backend() != BackendName::Cpu)
    {
        let backend = device.backend();
        let actual = run(&device, case, None);
        agree(
            &format!("{label} {} vs CPU", backend.as_str()),
            case,
            backend,
            &actual,
            &oracle,
        );
        agree(
            &format!("{label} {} vs model", backend.as_str()),
            case,
            backend,
            &actual,
            &expected,
        );
    }
}

/// DeepSeek V4.1's compressed rows: W = 512, its 32 rotary pairs adjacent
/// over the trailing 64 columns, YaRN-extended.
const V41: (usize, usize, bool, bool) = (32, 448, true, true);
/// Qwen4exp's indexer blocks: W = 128, 32 half-split pairs over the leading
/// columns, multi-axis coordinates.
const QWEN4: (usize, usize, bool, bool) = (32, 64, false, false);

#[test]
fn softmax_gated_rows_at_v41_shape() {
    // Rate 2, E2M1/16/E4M3 rounding: nine rows from an odd position, so the
    // first row completes a group its previous launch began.
    check(
        &Case::new(Element::bf16(), V41, true, 2, COMPRESSED, 101, 9, 1).with_yarn(),
        "v41 gated",
    );
    // One row: a decode step completing its group.
    check(
        &Case::new(Element::bf16(), V41, true, 2, COMPRESSED, 7, 1, 2).with_yarn(),
        "v41 gated one row",
    );
}

#[test]
fn selected_keys_keep_rounded_values_in_the_f32_index_plane() {
    let mut case = Case::new(Element::bf16(), QWEN4, false, 4, INDEX, 42, 16, 13);
    case.row = Element::f32();
    check(&case, "rounded mean keys");
    check(
        &Case::new(Element::bf16(), QWEN4, true, 4, INDEX, 47, 1, 14).with_token_keys(15),
        "rounded gated keys",
    );
}

#[test]
fn mean_rows_at_qwen4_shape() {
    // Qwen4exp's mean of four raw keys, unrounded, in an F32 block plane:
    // sixteen rows from a group's third token, finishing four groups.
    check(
        &Case::new(Element::f32(), QWEN4, false, 4, NONE, 42, 16, 4),
        "qwen4 mean",
    );
    // In the activation element.
    check(
        &Case::new(Element::bf16(), QWEN4, false, 4, NONE, 42, 16, 5),
        "qwen4 mean bf16",
    );
}

#[test]
fn large_width_m8_falls_back_from_fused_pool_rows_when_shared_exceeds_capacity() {
    // M = 8, W = 4096 requires 128 KiB fused shared memory (> 96-100 KiB SMEM
    // on CUDA GPUs) and must fall back cleanly to the 16 KiB two-launch path.
    const WIDE: (usize, usize, bool, bool) = (0, 4096, false, false);
    check(
        &Case::new(Element::f32(), WIDE, false, 4, NONE, 42, 8, 12),
        "wide m8 fallback",
    );
}

#[test]
fn groups_straddle_launches() {
    // A group's tokens over three launches: the first two rows only append,
    // then one row completes the group from three pending tokens.
    check(
        &Case::new(Element::f32(), QWEN4, false, 4, NONE, 45, 2, 6),
        "qwen4 pending rows",
    );
    check(
        &Case::new(Element::f32(), QWEN4, false, 4, NONE, 47, 1, 7),
        "qwen4 one completing row",
    );
}

/// GLM-5.3-Flash's indexer keys: W = 128 without a rotary, groups of four
/// tokens, each LayerNorm-ed with a bias, softmax-gated with a per-place
/// term, unrounded, in an F32 key plane beside a BF16 activation.
const GLM: (usize, usize, bool, bool) = (0, 128, false, false);

#[test]
fn token_normed_keys_gated_by_place_at_glm_shape() {
    check(
        &Case::new(Element::bf16(), GLM, true, 4, NONE, 42, 16, 8).with_token_keys(9),
        "glm keys",
    );
    // A decode step completing its group from three pending tokens.
    check(
        &Case::new(Element::bf16(), GLM, true, 4, NONE, 47, 1, 10).with_token_keys(11),
        "glm keys one row",
    );
}

/// A verify that accepts a prefix of its rows leaves, bit for bit on every
/// backend this host opens, the state a launch of that prefix alone leaves:
/// each accepted row's latent and origin, each group it completes' block
/// row, and each pending token's window row and coordinates. The rows after
/// it write only the window rows of their own tokens and the block rows of
/// the groups they complete, which the state releases with them; so the
/// next advance from the accepted prefix reads what a run that stopped
/// there would have, and rolling back a rejected verify is exact. Each key
/// form: V4.1's rounded gated rows, Qwen4exp's mean keys and GLM-5.3's
/// token-normed keys gated by place, each over launches whose prefixes end
/// inside a group and on its last token.
#[test]
fn an_accepted_prefix_leaves_the_state_its_own_launch_does() {
    let cases = [
        (
            Case::new(Element::bf16(), V41, true, 2, COMPRESSED, 101, 9, 1).with_yarn(),
            "v41 gated",
        ),
        (
            Case::new(Element::f32(), QWEN4, false, 4, NONE, 42, 16, 4),
            "qwen4 mean",
        ),
        (
            Case::new(Element::bf16(), GLM, true, 4, NONE, 42, 16, 8).with_token_keys(9),
            "glm keys",
        ),
    ];
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    for (case, label) in &cases {
        let (w, width) = (case.w(), case.window_width());
        for device in backends(case) {
            let whole = run(&device, case, None);
            for rows in 1..case.rows {
                let prefix = run(&device, &case.prefix(rows), None);
                for row in 0..rows {
                    let position = case.position(row);
                    let label = format!(
                        "{label} {} prefix of {rows} at {position}",
                        device.backend().as_str()
                    );
                    assert_eq!(
                        bits(&prefix.latent[row * w..][..w]),
                        bits(&whole.latent[row * w..][..w]),
                        "{label}: latent"
                    );
                    assert_eq!(
                        prefix.latent_rows[row], whole.latent_rows[row],
                        "{label}: latent row"
                    );
                    assert_eq!(
                        prefix.latent_coordinates[row * 4..][..4],
                        whole.latent_coordinates[row * 4..][..4],
                        "{label}: origin"
                    );
                    if case.completes(position) {
                        let at = block_of(position / case.rate) * w;
                        assert_eq!(
                            bits(&prefix.blocks[at..][..w]),
                            bits(&whole.blocks[at..][..w]),
                            "{label}: block row"
                        );
                    } else {
                        let at = window_of(position);
                        assert_eq!(
                            bits(&prefix.window[at * width..][..width]),
                            bits(&whole.window[at * width..][..width]),
                            "{label}: window row"
                        );
                        assert_eq!(
                            prefix.window_coordinates[at * 4..][..4],
                            whole.window_coordinates[at * 4..][..4],
                            "{label}: window coordinates"
                        );
                    }
                }
            }
        }
    }
}

/// The final three tokens sit in disjoint ranges. The first retained token
/// is inside the first range. Earlier cells are sentinels with invalid origins.
#[test]
fn completion_uses_only_the_last_group_across_window_spans() {
    let case = Case::new(Element::bf16(), GLM, true, 4, NONE, 47, 1, 13).with_token_keys(14);
    let [x, y, z] = [44, 45, 46].map(|pos| window_of(pos) as i32);
    let visible = [x - 2, x + 1, 0, 0, y, y + 1, z, z + 1];
    let expected = model(&case);
    for device in backends(&case) {
        let actual = run(&device, &case, Some(&visible));
        agree(
            "last three across spans",
            &case,
            device.backend(),
            &actual,
            &expected,
        );
        assert_eq!(actual.latent_coordinates, coordinates(44));
    }
}

/// A block destination alone cannot publish an incomplete group. The output
/// slots start with stale data so leaving a latent untouched also fails.
#[test]
fn insufficient_window_clears_latents_and_preserves_block_storage() {
    let case = Case::new(Element::f32(), QWEN4, false, 4, NONE, 47, 1, 15);
    let [y, z] = [45, 46].map(|pos| window_of(pos) as i32);
    let visible = [y, y + 1, 0, 0, z, z + 1];
    let (window, coordinates) = case.window_planes();
    for device in backends(&case) {
        let actual = run(&device, &case, Some(&visible));
        assert_eq!(actual.latent, vec![0.; case.w()]);
        assert_eq!(actual.latent_rows, [-1]);
        assert_eq!(actual.latent_coordinates, [0; 4]);
        assert_eq!(actual.blocks, vec![SENTINEL; BLOCK_ROWS * case.w()]);
        assert_eq!(actual.window, window);
        assert_eq!(actual.window_coordinates, coordinates);
    }
}

#[path = "common/evaluate.rs"]
mod evaluate;

#[test]
fn pool_identity_publishes_only_completed_rows() {
    use evaluate::{activation, f32_arg, floats, i32_arg, portable, read_floats, read_words, signed, u32_arg, unsigned, zeros};
    use magnitude_kernels::entries::pool_identity as identity;
    use seismic_lang::types::DType;
    let spec = identity::Spec {
        a: Element::bf16(),
        y: Element::bf16(),
        norm: identity::PoolNorm::Pooled,
        layout: identity::RotaryLayout::Adjacent,
        placement: identity::RotaryPlacement::Trailing,
        round_in_act: true,
        has_bias: false,
        precision: seismic::PrecisionContract::Exact,
    };
    let norm: Vec<_> = (0..32).map(|c| (c as f32 - 8.) / 7.).collect();
    let outputs = portable::<identity::Entry>(
        &spec,
        &[("M", 2), ("TB", 2), ("W", 32), ("P", 1)],
        vec![
            ("u", floats([2, 32], &[1.; 64])),
            ("norm", floats([32], &norm)),
            ("rotary_components", unsigned([1], &[0])),
            ("rotary_frequencies", floats([1], &[0.])),
            ("rotary_amplitudes", floats([1], &[2.])),
            ("coordinates", signed([2, 4], &[3, 0, 1, 2, 4, 3, 2, 1])),
            ("block_destinations", signed([2], &[1, -1])),
            ("block_rows", activation(spec.y, [2, 32], &[-9.; 64])),
            ("blk_slab", u32_arg(1)),
            ("eps", f32_arg(0.)),
            ("block", i32_arg(COMPRESSED.block)),
            ("element", i32_arg(COMPRESSED.element)),
            ("rounding_scale", i32_arg(COMPRESSED.scale)),
            ("amax_floor", f32_arg(COMPRESSED.amax_floor)),
            ("latent", floats([2, 32], &[8.; 64])),
            ("latent_rows", zeros(DType::I32, [2])),
            ("latent_coordinates", signed([2, 4], &[-1; 8])),
        ],
        &["block_rows", "latent", "latent_rows", "latent_coordinates"],
    );
    let mut held: Vec<_> = norm.into_iter().map(bf16_round).collect();
    let latent = read_floats(&outputs["latent"]);
    assert_eq!(&latent[..32], held.as_slice());
    assert_eq!(&latent[32..], &[0.; 32]);
    assert_eq!(read_words(&outputs["latent_rows"]), [1, -1]);
    assert_eq!(read_words(&outputs["latent_coordinates"]), [3, 0, 1, 2, 0, 0, 0, 0]);
    held[30] *= 2.;
    held[31] *= 2.;
    let expected: Vec<_> = rounding_model::round(COMPRESSED, &held).into_iter().map(bf16_round).collect();
    let stored = read_floats(&outputs["block_rows"]);
    assert_eq!(&stored[..32], &[-9.; 32]);
    assert_eq!(&stored[32..], expected.as_slice());
}
