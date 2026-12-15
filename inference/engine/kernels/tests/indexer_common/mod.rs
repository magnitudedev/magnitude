// What the general indexer's tests (`indexer_keys.rs`, `indexer_score.rs`,
// `indexer_topk.rs`) share: DeepSeek V4.1's indexer geometry, an F32 host
// model of a prepared head row (RMS norm, rotary, trained rounding), the
// portable bodies' interpreter and key planes in slabs.

#![allow(dead_code)]

use crate::rounding_model::{self, Rounding};
use crate::versions_common::*;
use magnitude_kernels::entries::{candidate_rows, indexer_score, rows_topk, unit_reads};
use seismic::kernel::{record_host_tensor_shadow, DispatchEncoder, KernelEntry};
use seismic::{Device, Element, Tensor};
use seismic_lang::{reference_math::ReferenceScalar, types::DType};
use seismic_loop_ir::InterpArg;
#[path = "../common/evaluate.rs"]
mod evaluate;
pub use evaluate::*;
use std::collections::BTreeMap;

/// V4.1's indexer: 32 heads of 128 columns, the trailing 64 rotated in
/// adjacent pairs (RA = RT = 1).
pub const H: usize = 32;
pub const P: usize = 32;
pub const S: usize = 64;
pub const W: usize = 2 * P + S;
pub const EPSILON: f32 = 1e-6;
/// Key-plane rows a slab holds: lists break at its edges.
pub const SLAB_ROWS: usize = 4096;

/// A rotary layout: adjacent pairs (`RA`) over the trailing 2P columns
/// (`RT`), or half-split pairs over the leading ones.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub ra: usize,
    pub rt: usize,
}

pub const DEEPSEEK: Layout = Layout { ra: 1, rt: 1 };
pub const HALF_SPLIT: Layout = Layout { ra: 0, rt: 0 };

/// The compressed rotary's frequencies (theta 160000 over 64 dims).
pub fn frequencies() -> Vec<f32> {
    (0..P)
        .map(|pair| 160_000f32.powf(-(2.0 * pair as f32) / (2.0 * P as f32)))
        .collect()
}

/// A text row's coordinates at `position`.
pub fn coordinates(position: usize) -> [i32; 4] {
    [position as i32; 4]
}

/// One head row in F32: RMS-normed with `norm` (when given), its pairs
/// rotated at `coordinates` (axis 0), then rounded; a rounded row from its
/// norm and rotation each held in the BF16 activation element (DeepSeek
/// V4.1's `k_norm` output and in-place rotations).
pub fn prepare(
    x: &[f32],
    norm: Option<&[f32]>,
    position: usize,
    layout: Layout,
    rounding: Rounding,
) -> Vec<f32> {
    let hold = |y: &mut [f32]| {
        if rounding.block != 0 {
            y.iter_mut().for_each(|v| *v = bf16_round(*v));
        }
    };
    let mut y = x.to_vec();
    if let Some(norm) = norm {
        let squares = y.iter().map(|v| v * v).sum::<f32>();
        let inverse = 1.0 / (squares / W as f32 + EPSILON).sqrt();
        for (v, n) in y.iter_mut().zip(norm) {
            *v = *v * inverse * n;
        }
        hold(&mut y);
    }
    let first = if layout.rt == 1 { S } else { 0 };
    for (pair, frequency) in frequencies().iter().enumerate() {
        let (lo, hi) = if layout.ra == 1 {
            (first + 2 * pair, first + 2 * pair + 1)
        } else {
            (first + pair, first + pair + P)
        };
        let (sin, cos) = (position as f32 * frequency).sin_cos();
        let (low, high) = (y[lo], y[hi]);
        y[lo] = low * cos - high * sin;
        y[hi] = high * cos + low * sin;
    }
    hold(&mut y);
    rounding_model::round(rounding, &y)
}

/// The largest scale of `rounding`'s runs in `row` times its element's
/// coarsest step over a run (2 for E2M1 at 4..6, 32 for E4M3 at 256..448):
/// the most one value's code can move when its unrounded value moves across
/// a decision boundary.
pub fn code_step(rounding: Rounding, row: &[f32]) -> f32 {
    if rounding.block == 0 {
        return 0.0;
    }
    let (max, step) = if rounding.element == 0 {
        (448.0, 32.0)
    } else {
        (6.0, 2.0)
    };
    row.chunks(rounding.block as usize)
        .map(|run| run.iter().fold(rounding.amax_floor, |a, v| a.max(v.abs())) / max * 2.0 * step)
        .fold(0.0, f32::max)
}

/// Whether `actual` is a rounding of a row near `expected`'s unrounded
/// values: every value equal, or within one code step of its run, with at
/// most `flips` values differing.
/// Unrounded rows agree within F32 arithmetic order: 1e-5 of the row's
/// largest magnitude.
pub fn near_codes(actual: &[f32], expected: &[f32], rounding: Rounding, flips: usize) -> bool {
    if rounding.block == 0 {
        let top = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        return actual
            .iter()
            .zip(expected)
            .all(|(x, y)| (x - y).abs() <= 1e-5 * top);
    }
    let block = rounding.block as usize;
    let mut differing = 0;
    for (a, e) in actual.chunks(block).zip(expected.chunks(block)) {
        let step = code_step(rounding, e);
        for (x, y) in a.iter().zip(e) {
            if x.to_bits() != y.to_bits() {
                differing += 1;
                if (x - y).abs() > step {
                    return false;
                }
            }
        }
    }
    differing <= flips
}

/// A key plane of `rows` rows of W columns in `element`, in slabs of
/// SLAB_ROWS rows: the slabs (kept alive by the caller) and the logical
/// plane.
pub fn plane(
    device: &Device,
    element: Element,
    rows: usize,
    values: &[f32],
) -> (seismic::SlabTensor, Tensor) {
    let (slabs, logical) = slab_arenas(
        device,
        rows,
        SLAB_ROWS as u64,
        &[Arena {
            element,
            bank_shape: vec![W as u64],
            values,
        }],
        false,
    );
    (slabs, logical.into_iter().next().unwrap())
}

/// Spans `[rows, R, 2]` of each row's list, padded with empty spans.
pub fn span_table(lists: &[Vec<[i32; 2]>]) -> (Vec<i32>, usize) {
    let r = lists.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let mut table = Vec::new();
    for list in lists {
        for span in 0..r {
            table.extend(list.get(span).copied().unwrap_or([0, 0]));
        }
    }
    (table, r)
}

/// The rows of a list of spans, in order.
pub fn list_rows(spans: &[[i32; 2]]) -> Vec<i32> {
    spans.iter().flat_map(|[lo, hi]| *lo..*hi).collect()
}

/// `count` key-plane rows as spans, in runs that cross slab edges and skip
/// rows (S4's narrowed lists, a pooled source's reused rows).
pub fn scattered_spans(count: usize, seed: u64) -> Vec<[i32; 2]> {
    let mut random = Random(seed);
    let mut spans = Vec::new();
    let mut at = (SLAB_ROWS - 37) as i32;
    let mut left = count as i32;
    while left > 0 {
        let length = ((random.next().abs() * 3000.0) as i32 + 1).min(left);
        // A run never crosses a slab edge.
        let length = length.min(SLAB_ROWS as i32 - at % SLAB_ROWS as i32);
        spans.push([at, at + length]);
        left -= length;
        at += length + (random.next().abs() * 5.0) as i32;
    }
    spans
}

pub fn plane_rows(spans: &[i32]) -> usize {
    spans
        .chunks_exact(2)
        .map(|p| p[1] as usize)
        .max()
        .unwrap_or(0)
        .max(1)
}
/// Bind the same named data twice. The interpreter takes its order from the
/// lifted program. The device takes its order and types from the compiled ABI.
pub fn evaluate<E: KernelEntry>(
    device: Option<&Device>,
    spec: &E::Spec,
    dims: &[(&'static str, usize)],
    args: Args,
    outputs: &[&'static str],
    time: bool,
) -> Results {
    let Some(device) = device else {
        return portable::<E>(spec, dims, args, outputs);
    };
    let charges = seismic::Charges::tally(device);
    let mut tensors = BTreeMap::new();
    let mut planes = Vec::new();
    for (name, arg) in &args {
        let InterpArg::Tensor(t) = arg else { continue };
        let width = t.dtype.bytes() as usize;
        let data = t
            .data
            .iter()
            .flat_map(|v| v.bits().to_le_bytes().into_iter().take(width))
            .collect::<Vec<_>>();
        let shape = t.shape.iter().map(|&x| x as u64).collect::<Vec<_>>();
        let tensor = if *name == "keys" {
            let (slabs, mut values) = slab_arenas(
                device,
                t.shape[0],
                SLAB_ROWS as u64,
                &[Arena {
                    element: Element::f32(),
                    bank_shape: shape[1..].to_vec(),
                    values: &read_floats(t),
                }],
                false,
            );
            planes.push(slabs);
            values.pop().unwrap()
        } else {
            Tensor::from_host(&charges, Element::dense(t.dtype), &shape, &data).unwrap()
        };
        if !outputs.contains(name) && matches!(t.dtype, DType::U32 | DType::I32 | DType::U64) {
            record_host_tensor_shadow(&tensor, &data)
        }
        tensors.insert(*name, tensor);
    }
    let mut encoder = DispatchEncoder::default();
    for &(name, d) in dims {
        encoder.push_dim(name, d as u64)
    }
    for (name, arg) in &args {
        match arg {
            InterpArg::Tensor(_) => {
                encoder.push_tensor(name, &tensors[name], outputs.contains(name))
            }
            InterpArg::Scalar(ReferenceScalar::I32(v)) => encoder.push_scalar_i32(name, *v),
            InterpArg::Scalar(ReferenceScalar::F32(v)) => {
                encoder.push_scalar_f32(name, f32::from_bits(*v))
            }
            InterpArg::Scalar(ReferenceScalar::U32(v)) => encoder.push_scalar_u32(name, *v),
            _ => panic!("unsupported {name}"),
        }
    }
    let kernel = device.prepare_kernel::<E>(spec).unwrap();
    let mut batch = device.batch();
    batch
        .enqueue_encoded(&kernel.bind_encoded(&encoder).unwrap(), &encoder)
        .unwrap();
    if time {
        use seismic::measure::{Pending, Work};
        let point = batch
            .into_measurement(&charges, seismic::GraphTiming::Device, 1)
            .unwrap();
        let warmup = point.submit(1).unwrap().seconds().unwrap();
        let passes = ((0.001 / warmup).ceil() as usize).clamp(1, 4096);
        let mut samples = (0..15)
            .map(|_| 1e6 * point.submit(passes).unwrap().seconds().unwrap() / passes as f64)
            .collect::<Vec<_>>();
        samples.sort_by(f64::total_cmp);
        eprintln!("{} {dims:?} median {:.2} us", E::ENTRY_NAME, samples[7]);
    } else {
        batch.submit_with_charges(&charges).unwrap().wait().unwrap();
    }
    args.into_iter()
        .filter_map(|(name, arg)| {
            if !outputs.contains(&name) {
                return None;
            }
            let InterpArg::Tensor(mut t) = arg else {
                panic!("scalar result")
            };
            let data = tensors[name].read_to_host().unwrap();
            let width = t.dtype.bytes() as usize;
            assert_eq!(data.len(), t.data.len() * width);
            for (slot, bytes) in t.data.iter_mut().zip(data.chunks_exact(width)) {
                let mut bits = [0; 8];
                bits[..width].copy_from_slice(bytes);
                *slot = ReferenceScalar::from_bits(t.dtype, u64::from_le_bytes(bits));
            }
            Some((name, t))
        })
        .collect()
}
pub fn topk(
    device: Option<&Device>,
    k: usize,
    complete: &[i32],
    scores: &[f32],
    spans: &[i32],
) -> Vec<i32> {
    let m = complete.len();
    let n = scores.len() / m;
    let r = spans.len() / 2 / m;
    let results = evaluate::<rows_topk::Entry>(
        device,
        &rows_topk::Spec {
            k: k.try_into().unwrap(),
            precision: Default::default(),
        },
        &[("M", m), ("N", n), ("R", r), ("TB", plane_rows(spans))],
        vec![
            ("scores", floats([m, n], scores)),
            ("complete", unsigned([m], complete)),
            ("spans", ranges([m, r], spans)),
            ("selected", zeros(DType::I32, [m, k])),
        ],
        &["selected"],
        false,
    );
    read_words(&results["selected"])
}
pub fn runs(
    device: Option<&Device>,
    m: usize,
    bu: usize,
    k: usize,
    blocks: &[i32],
    spans: &[i32],
    time: bool,
) -> Vec<i32> {
    let b = blocks.len() / m;
    let r = spans.len() / 2 / m;
    let nb = usize::try_from(blocks.iter().copied().max().unwrap_or(-1).max(0)).unwrap() + 1;
    let results = evaluate::<candidate_rows::Entry>(
        device,
        &candidate_rows::Spec {
            bu: bu.try_into().unwrap(),
            k: k.try_into().unwrap(),
            precision: Default::default(),
        },
        &[
            ("M", m),
            ("R", r),
            ("B", b),
            ("NB", nb),
            ("TB", plane_rows(spans)),
        ],
        vec![
            ("blocks", signed([m, b], blocks)),
            ("spans", ranges([m, r], spans)),
            ("pool", zeros(DType::U64, [m, b + r])),
        ],
        &["pool"],
        time,
    );
    read_words(&results["pool"])
}
pub fn reads(
    device: Option<&Device>,
    complete: &[i32],
    picks: &[i32],
    words: usize,
) -> (Vec<i32>, Vec<i32>) {
    let m = complete.len();
    let k = picks.len() / m;
    let u = usize::try_from(complete.iter().chain(picks).copied().max().unwrap()).unwrap() + 1;
    let mut args = vec![
        ("picks", signed([m, k], picks)),
        ("complete", unsigned([m], complete)),
        ("units", zeros(DType::I32, [m, k + 1])),
    ];
    if words > 0 {
        args.push(("bitmap", zeros(DType::U32, [m, words])))
    }
    let results = evaluate::<unit_reads::Entry>(
        device,
        &unit_reads::Spec {
            has_bitmap: words > 0,
            precision: Default::default(),
        },
        &[("M", m), ("K", k), ("B", words), ("U", u)],
        args,
        if words > 0 {
            &["units", "bitmap"]
        } else {
            &["units"]
        },
        false,
    );
    (
        results.get("bitmap").map(read_words).unwrap_or_default(),
        read_words(&results["units"]),
    )
}

pub struct Scoring<'a> {
    pub h: usize,
    pub n: usize,
    pub layout: Layout,
    pub rounding: Rounding,
    pub activation: Element,
    pub query: &'a [f32],
    pub norm: Option<&'a [f32]>,
    pub weights: Option<&'a [f32]>,
    pub keys: &'a [f32],
    pub components: &'a [i32],
    pub frequencies: &'a [f32],
    pub coordinates: &'a [i32],
    pub spans: &'a [i32],
    pub scale: f32,
    pub eps: f32,
}
pub fn score(device: Option<&Device>, s: Scoring<'_>, time: bool) -> Vec<f32> {
    use indexer_score::{RotaryLayout, RotaryPlacement};
    let m = s.coordinates.len() / 4;
    let p = s.components.len();
    let w = s.query.len() / m / s.h;
    let tb = s.keys.len() / w;
    let r = s.spans.len() / 2 / m;
    let spec = indexer_score::Spec {
        a: s.activation,
        layout: if s.layout.ra == 1 {
            RotaryLayout::Adjacent
        } else {
            RotaryLayout::HalfSplit
        },
        placement: if s.layout.rt == 1 {
            RotaryPlacement::Trailing
        } else {
            RotaryPlacement::Leading
        },
        rounding: s.rounding.block != 0,
        has_query_norm: s.norm.is_some(),
        has_head_weights: s.weights.is_some(),
        precision: Default::default(),
    };
    let mut args = vec![
        ("query", activation(s.activation, [m, s.h, w], s.query)),
        ("rotary_components", unsigned([p], s.components)),
        ("rotary_frequencies", floats([p], s.frequencies)),
        ("rotary_amplitudes", floats([p], &vec![1.; p])),
        ("coordinates", signed([m, 4], s.coordinates)),
        ("keys", floats([tb, w], s.keys)),
        ("spans", ranges([m, r], s.spans)),
        ("scale", f32_arg(s.scale)),
        ("eps", f32_arg(s.eps)),
        ("block", i32_arg(s.rounding.block)),
        ("element", i32_arg(s.rounding.element)),
        ("rounding_scale", i32_arg(s.rounding.scale)),
        ("amax_floor", f32_arg(s.rounding.amax_floor)),
        ("slab_rows", u32_arg(SLAB_ROWS as u32)),
        ("scores", zeros(DType::F32, [m, s.n])),
    ];
    if let Some(norm) = s.norm {
        args.push(("query_norm", floats([w], norm)))
    }
    if let Some(weights) = s.weights {
        args.push(("head_weights", activation(s.activation, [m, s.h], weights)))
    }
    let results = evaluate::<indexer_score::Entry>(
        device,
        &spec,
        &[
            ("M", m),
            ("H", s.h),
            ("P", p),
            ("S", w - 2 * p),
            ("TB", tb),
            ("R", r),
            ("N", s.n),
        ],
        args,
        &["scores"],
        time,
    );
    read_floats(&results["scores"])
}
