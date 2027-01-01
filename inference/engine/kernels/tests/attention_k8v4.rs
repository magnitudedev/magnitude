// `attention_decode_k8v4` and `attention_prefill_k8v4` (affine K8/V4 history)
// in Qwen's form on every accelerator present and the CPU: against their
// portable body (the reference interpreter, small shapes) and against a host
// model of that body (the dense host model over the decoded history and the
// fresh rows' decoded encodings, Qwen3.5 geometries and 512-column heads, long
// contexts).
#![allow(dead_code)]

mod common;
mod declared;

use magnitude_kernels::{attention_append_k8v4, attention_decode_k8v4, attention_prefill_k8v4};
use seismic::{
    BackendName, Device, Element, NativeSpecialization, SlabRegion, SlabTensor,
    Tensor,
};
use seismic_lang::registry::{f16_bits, f16_to_f32};

include!("attention_common/fixtures.rs");
include!("attention_common/verify.rs");

const KEY_BITS: u32 = 8;
const VALUE_BITS: u32 = 4;
/// Values per (scale, zero) pair: the codec's group (model-state
/// `AFFINE_GROUP`).
const GROUP: usize = 32;

/// Two affine groups per head vector, for the decode portable-body comparison.
const GROUPED: Geometry = Geometry {
    kv: 2,
    g: 2,
    p: 8,
    s: 48,
};

/// Flash Next's attention geometry: 12 query heads a kv head of 256 columns.
const SLICED: Geometry = Geometry {
    kv: 2,
    g: 12,
    p: 32,
    s: 192,
};

/// F16 coefficient elements of one head vector: a (scale, zero) pair per
/// group.
fn coefficient_elements(width: usize) -> usize {
    2 * width / GROUP
}

/// One vector's affine encoding: codes packed B bits each into u32 words
/// (code i at bits B * (i % (32 / B)) of word i / (32 / B)) and the F16 bits
/// of (scale, zero) per group of GROUP values, exactly as the portable body
/// defines it.
fn encode(x: &[f32], bits: u32) -> (Vec<u32>, Vec<u16>) {
    let levels = (1u32 << bits) - 1;
    let per = (32 / bits) as usize;
    let mut words = vec![0u32; x.len() / per];
    let mut coefficients = Vec::with_capacity(coefficient_elements(x.len()));
    for (group, values) in x.chunks_exact(GROUP).enumerate() {
        let low = values.iter().copied().fold(f32::INFINITY, f32::min);
        let high = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let (zero, scale) = if low.is_finite() && high.is_finite() {
            let clow = low.clamp(-65504.0, 65504.0);
            let chigh = high.clamp(-65504.0, 65504.0);
            let zero = f16_bits(clow);
            let base = f16_to_f32(zero);
            let mut scale = f16_bits((chigh - clow) / levels as f32);
            if (levels as f32).mul_add(f16_to_f32(scale), base) > 65504.0 {
                scale = f16_bits((65504.0 - base) / levels as f32);
                if (levels as f32).mul_add(f16_to_f32(scale), base) > 65504.0 {
                    scale = scale.saturating_sub(1);
                }
            }
            (zero, scale)
        } else {
            (f16_bits(low), f16_bits((high - low) / levels as f32))
        };
        let inverse = if f16_to_f32(scale) > 0.0 {
            1.0 / f16_to_f32(scale)
        } else {
            0.0
        };
        for (offset, value) in values.iter().enumerate() {
            let i = group * GROUP + offset;
            let code = ((value - f16_to_f32(zero)).mul_add(inverse, 0.5) as u32).min(levels);
            words[i / per] |= code << ((i % per) as u32 * bits);
        }
        coefficients.extend([scale, zero]);
    }
    (words, coefficients)
}

/// A fresh vector as history holds it, which every read of it attends: its
/// encoding decoded.
fn held(x: &[f32], bits: u32) -> Vec<f32> {
    let (codes, coefficients) = encode(x, bits);
    decode(&codes, &coefficients, bits, x.len())
}

fn decode(words: &[u32], coefficients: &[u16], bits: u32, width: usize) -> Vec<f32> {
    let per = (32 / bits) as usize;
    let mask = (1u32 << bits) - 1;
    (0..width)
        .map(|i| {
            let code = (words[i / per] >> ((i % per) as u32 * bits)) & mask;
            let pair = &coefficients[i / GROUP * 2..][..2];
            (code as f32).mul_add(f16_to_f32(pair[0]), f16_to_f32(pair[1]))
        })
        .collect()
}

/// Affine planes of a history: per (row, kv head) vector, its code words and
/// coefficient bits.
#[derive(Clone, PartialEq, Debug)]
struct Planes {
    key_codes: Vec<u32>,
    key_coefficients: Vec<u16>,
    value_codes: Vec<u32>,
    value_coefficients: Vec<u16>,
}

impl Planes {
    fn encode(geometry: Geometry, keys: &[f32], values: &[f32]) -> Self {
        let w = geometry.w();
        let mut planes = Planes {
            key_codes: Vec::new(),
            key_coefficients: Vec::new(),
            value_codes: Vec::new(),
            value_coefficients: Vec::new(),
        };
        for (key, value) in keys.chunks_exact(w).zip(values.chunks_exact(w)) {
            let (codes, coefficients) = encode(key, KEY_BITS);
            planes.key_codes.extend(codes);
            planes.key_coefficients.extend(coefficients);
            let (codes, coefficients) = encode(value, VALUE_BITS);
            planes.value_codes.extend(codes);
            planes.value_coefficients.extend(coefficients);
        }
        planes
    }

    /// The decoded key and value of vector `vector`.
    fn decoded(&self, geometry: Geometry, vector: usize) -> (Vec<f32>, Vec<f32>) {
        let w = geometry.w();
        let (kw, vw) = (w * KEY_BITS as usize / 32, w * VALUE_BITS as usize / 32);
        let c = coefficient_elements(w);
        (
            decode(
                &self.key_codes[vector * kw..][..kw],
                &self.key_coefficients[vector * c..][..c],
                KEY_BITS,
                w,
            ),
            decode(
                &self.value_codes[vector * vw..][..vw],
                &self.value_coefficients[vector * c..][..c],
                VALUE_BITS,
                w,
            ),
        )
    }
}

/// A case whose history is the affine encoding of its dense history.
struct Encoded {
    case: Case,
    planes: Planes,
}

impl Encoded {
    fn new(case: Case) -> Self {
        let planes = Planes::encode(case.geometry, &case.history_key, &case.history_value);
        Self { case, planes }
    }

    /// The host model: the dense host model over the decoded history, every
    /// fresh row read as its encoding decoded, and the planes after the
    /// rows' appends (encoded prepared keys and values).
    fn expected(&self) -> (Vec<f32>, Planes) {
        let geometry = self.case.geometry;
        let w = geometry.w();
        let mut decoded = self.case.clone();
        for vector in 0..self.case.history_rows * geometry.kv {
            let (key, value) = self.planes.decoded(geometry, vector);
            decoded.history_key[vector * w..][..w].copy_from_slice(&key);
            decoded.history_value[vector * w..][..w].copy_from_slice(&value);
        }
        let (gated, keys, values) = decoded.expected_holding(&|_, _| true, &|vector, key| {
            held(vector, if key { KEY_BITS } else { VALUE_BITS })
        });
        let mut planes = self.planes.clone();
        let (kw, vw) = (w * KEY_BITS as usize / 32, w * VALUE_BITS as usize / 32);
        let c = coefficient_elements(w);
        for &destination in &self.case.destinations {
            if destination < 0 {
                continue;
            }
            for head in 0..geometry.kv {
                let vector = destination as usize * geometry.kv + head;
                let (codes, coefficients) = encode(&keys[vector * w..][..w], KEY_BITS);
                planes.key_codes[vector * kw..][..kw].copy_from_slice(&codes);
                planes.key_coefficients[vector * c..][..c].copy_from_slice(&coefficients);
                let (codes, coefficients) = encode(&values[vector * w..][..w], VALUE_BITS);
                planes.value_codes[vector * vw..][..vw].copy_from_slice(&codes);
                planes.value_coefficients[vector * c..][..c].copy_from_slice(&coefficients);
            }
        }
        (gated, planes)
    }
}

fn u32_tensor(device: &Device, shape: &[usize], values: &[u32]) -> Tensor {
    let shape = shape.iter().map(|x| *x as u64).collect::<Vec<_>>();
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&seismic::Charges::tally(device), Element::u32(), &shape, &bytes).unwrap()
}

fn f16_tensor(device: &Device, shape: &[usize], bits: &[u16]) -> Tensor {
    let shape = shape.iter().map(|x| *x as u64).collect::<Vec<_>>();
    let bytes = bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&seismic::Charges::tally(device), Element::f16(), &shape, &bytes).unwrap()
}

fn words(tensor: &Tensor) -> Vec<u32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect()
}

fn halves(tensor: &Tensor) -> Vec<u16> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
        .collect()
}

/// Device tensors of one case, in the family's Qwen form: queries with their
/// interleaved gates, no separate gate, one fresh layer, q/k norms, no value
/// norm, unit rotary amplitudes.
struct Bound {
    query: Tensor,
    gate: Tensor,
    key: Tensor,
    value: Tensor,
    query_norm: Tensor,
    key_norm: Tensor,
    value_norm: Tensor,
    /// The case's sink logits (`[SK, heads]`).
    sinks: Tensor,
    components: Tensor,
    frequencies: Tensor,
    amplitudes: Tensor,
    coordinates: Tensor,
    visible: Tensor,
    fresh: Tensor,
    destinations: Tensor,
    /// The prefill's absent WorkList bitmap ([M, 0]).
    selection: Tensor,
    block_slots: Tensor,
    rotary_layout: Tensor,
    append_layout: Tensor,
    history_tiles: Tensor,
    _history_slabs: SlabTensor,
    key_codes: Tensor,
    key_coefficients: Tensor,
    value_codes: Tensor,
    value_coefficients: Tensor,
    slab_rows: u32,
    /// What the case's kernel calls allocate through.
    charges: seismic::Charges,
}

impl Bound {
    fn new(device: &Device, encoded: &Encoded) -> Self {
        Self::new_with_slab_rows(device, encoded, encoded.case.history_rows, false)
    }

    fn new_with_slab_rows(
        device: &Device,
        encoded: &Encoded,
        slab_rows: usize,
        reuse: bool,
    ) -> Self {
        let case = &encoded.case;
        let Geometry { kv, g, p, .. } = case.geometry;
        let (m, w, t) = (case.rows, case.geometry.w(), case.history_rows);
        assert_eq!(t % slab_rows, 0);
        let slabs = crate::common::slab_tensor(
            device,
            slab_rows as u64,
            t as u64,
            &vec![
                SlabRegion {
                    element: Element::u32(),
                    row_shape: vec![kv as u64, (w / 4) as u64],
                },
                SlabRegion {
                    element: Element::f16(),
                    row_shape: vec![kv as u64, coefficient_elements(w) as u64],
                },
                SlabRegion {
                    element: Element::u32(),
                    row_shape: vec![kv as u64, (w / 8) as u64],
                },
                SlabRegion {
                    element: Element::f16(),
                    row_shape: vec![kv as u64, coefficient_elements(w) as u64],
                },
            ]);
        for index in 0..t / slab_rows {
            assert_eq!(slabs.add_slab(seismic::SlabFill::Zeroed).unwrap(), index);
        }
        if reuse {
            assert!(t / slab_rows >= 3);
            slabs.free_slab(1).unwrap();
            assert_eq!(slabs.add_slab(seismic::SlabFill::Zeroed).unwrap(), 1);
        }
        for (region, bytes) in [
            encoded
                .planes
                .key_codes
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            encoded
                .planes
                .key_coefficients
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            encoded
                .planes
                .value_codes
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            encoded
                .planes
                .value_coefficients
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        ]
        .into_iter()
        .enumerate()
        {
            let row_bytes = bytes.len() / t;
            for start in (0..t).step_by(slab_rows) {
                slabs
                    .region_rows(region, start as u64, slab_rows as u64)
                    .unwrap()
                    .write_from_host(&bytes[start * row_bytes..(start + slab_rows) * row_bytes])
                    .unwrap();
            }
        }
        let key_codes = slabs.logical_region(0).unwrap();
        let key_coefficients = slabs.logical_region(1).unwrap();
        let value_codes = slabs.logical_region(2).unwrap();
        let value_coefficients = slabs.logical_region(3).unwrap();
        Self {
            query: bf16_tensor(
                device,
                &[m, kv * g, case.query_gate.len() / (m * kv * g)],
                &case.query_gate,
            ),
            gate: bf16_tensor(device, &[m, kv * g, 0], &[]),
            key: bf16_tensor(device, &[1, m, kv * w], &case.key),
            value: bf16_tensor(device, &[1, m, kv * w], &case.value),
            query_norm: f32_tensor(device, &[1, w], &case.query_norm),
            key_norm: f32_tensor(device, &[1, w], &case.key_norm),
            value_norm: f32_tensor(device, &[0, w], &[]),
            sinks: f32_tensor(device, &[case.sink_rows(), kv * g], &case.sinks),
            components: i32_tensor(device, &[p], &case.components),
            frequencies: f32_tensor(device, &[p], &case.frequencies),
            amplitudes: f32_tensor(device, &[p], &vec![1.0; p]),
            coordinates: i32_tensor(device, &[m, 4], &case.coordinates),
            visible: i32_tensor(device, &[m, case.spans, 2], &case.visible),
            fresh: i32_tensor(device, &[m, 2], &case.fresh),
            destinations: i32_tensor(device, &[m], &case.destinations),
            selection: no_selection(device, m),
            block_slots: block_slots(device, 1),
            rotary_layout: half_split_layout(device),
            append_layout: half_split_append_layout(device),
            history_tiles: {
                let tiles = history_tiles(&case.visible);
                i32_tensor(device, &[1, tiles.len()], &tiles)
            },
            _history_slabs: slabs,
            key_codes,
            key_coefficients,
            value_codes,
            value_coefficients,
            slab_rows: slab_rows as u32,
            charges: seismic::Charges::tally(device),
        }
    }

    fn planes(&self) -> Planes {
        Planes {
            key_codes: words(&self.key_codes),
            key_coefficients: halves(&self.key_coefficients),
            value_codes: words(&self.value_codes),
            value_coefficients: halves(&self.value_coefficients),
        }
    }
}

macro_rules! args {
    (attention_append_k8v4, $bound:expr, $case:expr) => {
        attention_append_k8v4::Args {
            key: &$bound.key,
            value: &$bound.value,
            key_norm: &$bound.key_norm,
            value_norm: &$bound.value_norm,
            rotary_components: &$bound.components,
            rotary_frequencies: &$bound.frequencies,
            rotary_amplitudes: &$bound.amplitudes,
            coordinates: &$bound.coordinates,
            destinations: &$bound.destinations,
            history_key_codes: &mut $bound.key_codes,
            history_key_coefficients: &mut $bound.key_coefficients,
            history_value_codes: &mut $bound.value_codes,
            history_value_coefficients: &mut $bound.value_coefficients,
            form: &$bound.append_layout,
            epsilon: $case.epsilon,
            slab_rows: $bound.slab_rows,
        }
    };
    ($module:ident, $bound:expr, $case:expr) => {
        $module::Args {
            query: &$bound.query,
            gate: &$bound.gate,
            key: &$bound.key,
            value: &$bound.value,
            query_norm: &$bound.query_norm,
            key_norm: &$bound.key_norm,
            value_norm: &$bound.value_norm,
            sinks: &$bound.sinks,
            rotary_components: &$bound.components,
            rotary_frequencies: &$bound.frequencies,
            rotary_amplitudes: &$bound.amplitudes,
            coordinates: &$bound.coordinates,
            visible: &$bound.visible,
            fresh: &$bound.fresh,
            destinations: &$bound.destinations,
            history_key_codes: &mut $bound.key_codes,
            history_key_coefficients: &mut $bound.key_coefficients,
            history_value_codes: &mut $bound.value_codes,
            history_value_coefficients: &mut $bound.value_coefficients,
            form: &$bound.rotary_layout,
            epsilon: $case.epsilon,
            scale: $case.scale,
            gate_function: 0,
            slab_rows: $bound.slab_rows,
        }
    };
}

/// The affine prefill entry's arguments: `args!`'s, and the history row tiles
/// the case's rows see.
macro_rules! prefill_args {
    ($bound:expr, $case:expr) => {
        attention_prefill_k8v4::Args {
            query: &$bound.query,
            gate: &$bound.gate,
            key: &$bound.key,
            value: &$bound.value,
            query_norm: &$bound.query_norm,
            key_norm: &$bound.key_norm,
            value_norm: &$bound.value_norm,
            sinks: &$bound.sinks,
            rotary_components: &$bound.components,
            rotary_frequencies: &$bound.frequencies,
            rotary_amplitudes: &$bound.amplitudes,
            coordinates: &$bound.coordinates,
            visible: &$bound.visible,
            fresh: &$bound.fresh,
            destinations: &$bound.destinations,
            selection: &$bound.selection,
            block_slots: &$bound.block_slots,
            history_tiles: &$bound.history_tiles,
            history_key_codes: &mut $bound.key_codes,
            history_key_coefficients: &mut $bound.key_coefficients,
            history_value_codes: &mut $bound.value_codes,
            history_value_coefficients: &mut $bound.value_coefficients,
            form: &$bound.rotary_layout,
            epsilon: $case.epsilon,
            scale: $case.scale,
            gate_function: 0,
            slab_rows: $bound.slab_rows,
        }
    };
}

/// The Metal device, where one is present: the Metal-only tests' device.
fn metal_device() -> Option<Device> {
    seismic_native_tests::devices(&[BackendName::Metal]).into_iter().next()
}

/// Whether Vulkan's vector decode form (SIMDS, SLICES, KEYWISE) is within the
/// declaration's `where`: the per-key walk needs four subgroups and the
/// keywise walk two, and the walk's shared bytes (the keywise walk's staging
/// tiles among them) fit.
fn vulkan_vector_fits(geometry: Geometry, simds: u64, slices: u64, keywise: u64) -> bool {
    let (g, w) = (geometry.g as u64, geometry.w() as u64);
    let heads = g / slices;
    let bytes = if keywise == 0 {
        simds * heads * 8 + simds.max(g.div_ceil(2)) * w * 4
    } else {
        let pitch = (w.min(128) / 16).max(w / 32 + w.div_ceil(128)) + 1;
        simds * heads * 8
            + (simds * w * 4)
                .max(32 + g * w * 4 + simds * heads * 128 + g * w / 8 + simds * 512 * pitch)
    };
    (simds >= 4 || (keywise == 1 && simds >= 2)) && bytes <= 32768
}

/// Vulkan's grouped-query matrix decode configurations (PARTS, SIMDS) of two
/// subgroups at least whose SIMDS * 16 matrix rows hold the query group,
/// within the declaration's shared bytes (the K/V tile, the subgroup
/// scratch, the query tile and its rows' factors).
fn vulkan_matrix_configs(
    geometry: Geometry,
    configs: &[(u64, u64)],
) -> Vec<Vec<(&'static str, u64)>> {
    let w = geometry.w() as u64;
    configs
        .iter()
        .filter(|(_, simds)| {
            *simds >= 2
                && geometry.g as u64 <= simds * 16
                && 64 * (w.min(256) + 8) + simds * 2048 + simds * 16 * ((w + 8) * 2 + 4) <= 32768
        })
        .map(|&(parts, simds)| {
            vec![
                ("SPAN", 32),
                ("PARTS", parts),
                ("SIMDS", simds),
                ("SLICES", 1),
                ("MATRIX", 1),
                ("KEYWISE", 0),
            ]
        })
        .collect()
}

/// CUDA's grouped-query matrix decode configurations (PARTS, WARPS) whose
/// WARPS * 16 matrix rows hold the query group, within the declaration's
/// shared bytes.
fn cuda_matrix_configs(
    geometry: Geometry,
    configs: &[(u64, u64, u64, u64)],
) -> Vec<Vec<(&'static str, u64)>> {
    configs
        .iter()
        .flat_map(|&(parts, warps, stages, columns)| {
            [0u64, 1].map(move |qreg| (parts, warps, stages, columns, qreg))
        })
        .filter(|&(_, warps, stages, columns, qreg)| {
            // The declaration's shared bound: the query tile, STAGES K-piece +
            // V-window stages (16-key tiles above W = 256), the exchange and a
            // split head's score exchange.
            let w = geometry.w() as u64;
            let keys = if w > 256 { 16 } else { 32 };
            let query = warps * 16 * w;
            let split = w > 256 && columns >= 2;
            let piece = if split { w } else { w.min(256) };
            let scores = if split { 2 * columns * warps * 1024 } else { 0 };
            let operands = stages * keys * (piece + w.min(256 * columns));
            let region = if qreg == 1 {
                query.max(operands)
            } else {
                query + operands
            };
            geometry.g as u64 <= warps * 16
                && (qreg == 0 || w <= 256 || split)
                && (w <= 256 || w % 256 == 0)
                && w.min(256 * columns) % (16 * columns) == 0
                && region * 2 + warps * columns * w * 4 + scores + 576 <= 101376
        })
        .map(|(parts, warps, stages, columns, qreg)| {
            vec![
                ("PARTS", parts),
                ("WARPS", warps),
                ("SLICES", 1),
                ("MATRIX", 1),
                ("STAGES", stages),
                ("COLUMNS", columns),
                ("QREG", qreg),
            ]
        })
        .collect()
}

/// Metal's grouped-query matrix decode form at `geometry`: its column slices
/// (a simdgroup's outputs cover at most 128 columns of every 8-row block),
/// each team being one simdgroup per slice, and whether `simds` simdgroups of `keys`-key tiles fit the declaration's
/// threadgroup bytes.
fn metal_matrix_slices(geometry: Geometry, tokens: u64) -> u64 {
    ((tokens * geometry.g as u64).div_ceil(8) * geometry.w() as u64 / 128).max(1)
}

fn metal_matrix_admits(geometry: Geometry, tokens: u64, simds: u64, keys: u64) -> bool {
    // The packed form: one simdgroup per token, K and V tiles staged apart.
    if geometry.g == 8 && matches!(geometry.w(), 128 | 256) && tokens == 4 && simds == 4 {
        let w = geometry.w() as u64;
        return (4 * 8 * w * 2).max(keys * w * 4).max(8 * w * 4) + 8 * 8 <= 32768;
    }
    let (w, rows) = (
        geometry.w() as u64,
        (tokens * geometry.g as u64).div_ceil(8) * 8,
    );
    let cols = metal_matrix_slices(geometry, tokens);
    let wc = w / cols;
    let exchange = if cols > 1 {
        2 * simds * rows * keys * 4
    } else {
        0
    };
    let tile = simds * keys * wc * 2;
    let middle = if simds == cols {
        tile.max(exchange)
    } else {
        (simds * keys * (wc + 8) * 2 + exchange).max(rows * w * 4) + simds / cols * rows * 8
    };
    w % cols == 0 && wc % 32 == 0 && simds % cols == 0 && rows * w * 2 + middle <= 32768
}

/// Metal's grouped-query matrix decode configurations admissible at
/// `geometry`, as (span, parts, simds, keys), each at one row and at four
/// rows per threadgroup; with several column slices at least one team's
/// simdgroups.
fn metal_matrix_configs(
    geometry: Geometry,
    configs: &[(u64, u64, u64, u64)],
) -> Vec<Vec<(&'static str, u64)>> {
    let mut admitted: Vec<Vec<(&'static str, u64)>> = Vec::new();
    for tokens in [1u64, 2, 4, 8] {
        let cols = metal_matrix_slices(geometry, tokens);
        for &(span, parts, simds, keys) in configs {
            let simds = simds.max(cols);
            let config = vec![
                ("SPAN", span),
                ("PARTS", parts),
                ("SIMDS", simds),
                ("SLICES", 1),
                ("MATRIX", 1),
                ("KEYS", keys),
                ("TOKENS", tokens),
            ];
            if metal_matrix_admits(geometry, tokens, simds, keys) && !admitted.contains(&config) {
                admitted.push(config);
            }
        }
    }
    // The head-band form: eight query heads of a two-row tile a
    // threadgroup.
    let w = geometry.w() as u64;
    for &(span, parts, _, keys) in configs {
        let config = vec![
            ("SPAN", span),
            ("PARTS", parts),
            ("SIMDS", 4),
            ("SLICES", 1),
            ("MATRIX", 1),
            ("KEYS", keys),
            ("TOKENS", 2),
            ("HEAD_BAND", 8),
        ];
        let fits = (2 * 8 * w * 2).max(keys * w * 4 + 2 * 4 * 8 * keys * 4) + 64 <= 32768;
        if [64, 128, 256, 512].contains(&w) && fits && !admitted.contains(&config) {
            admitted.push(config);
        }
    }
    admitted
}

/// Whether the vector form's declaration admits `slices` at `geometry`: a
/// lane holds at most `limit` elements unless the group cannot be split
/// further.
fn lane_admits(geometry: Geometry, slices: u64, limit: u64) -> bool {
    let group = geometry.g as u64;
    (group / slices) * (geometry.w() as u64 / 32) <= limit
        || slices == 8
        || group % (2 * slices) != 0
}

/// Declared decode configurations of `backend` at `geometry`.
fn decode_configs(backend: BackendName, geometry: Geometry) -> Vec<Vec<(&'static str, u64)>> {
    let group = geometry.g;
    match backend {
        // The last configuration slices the query group as finely as the
        // group and the warps admit.
        BackendName::Cuda => {
            let slices = [8u64, 4, 2, 1]
                .into_iter()
                .find(|s| group as u64 % s == 0)
                .unwrap();
            let mut configs = [(12, 4, 1), (24, 8, 1), (48, 4, 1), (48, 8, slices)]
                .into_iter()
                .filter(|&(_, _, slices)| lane_admits(geometry, slices, 64))
                .map(|(parts, warps, slices)| {
                    vec![
                        ("PARTS", parts),
                        ("WARPS", warps),
                        ("SLICES", slices),
                        ("MATRIX", 0),
                        ("STAGES", 2),
                        ("COLUMNS", 1),
                        ("QREG", 0),
                    ]
                })
                .collect::<Vec<_>>();
            configs.extend(cuda_matrix_configs(
                geometry,
                &[(12, 1, 2, 4), (24, 2, 2, 4), (48, 2, 3, 2), (24, 4, 4, 1)],
            ));
            configs
        }
        // The CPU's partitions are the pool's (`device.units`), not a setting.
        BackendName::Cpu => vec![Vec::new()],
        // The last configuration slices the query group as finely as the
        // group and the simdgroups admit.
        BackendName::Metal => {
            let slices = [8u64, 4, 2, 1]
                .into_iter()
                .find(|s| group as u64 % s == 0)
                .unwrap();
            let mut configs = [
                (32, 16, 4, 1),
                (64, 32, 8, 1),
                (256, 8, 8, 1),
                (32, 16, 8, slices),
            ]
            .into_iter()
            .filter(|&(_, _, _, slices)| lane_admits(geometry, slices, 32))
            .map(|(span, parts, simds, slices)| {
                vec![
                    ("SPAN", span),
                    ("PARTS", parts),
                    ("SIMDS", simds),
                    ("SLICES", slices),
                    ("MATRIX", 0),
                    ("KEYS", 16),
                    ("TOKENS", 1),
                ]
            })
            .collect::<Vec<_>>();
            configs.extend(metal_matrix_configs(
                geometry,
                &[
                    (32, 16, 4, 16),
                    (64, 32, 8, 8),
                    (256, 8, 4, 32),
                    (32, 16, 2, 16),
                ],
            ));
            configs
        }
        // A slice count must divide the geometry's query group. The portable
        // comparison also uses a two-query group. Each vector configuration
        // runs both walks (KEYWISE) where the declaration admits them; the
        // keywise walk's staging tiles need one or two subgroups at wide
        // heads.
        BackendName::Vulkan => [
            (32, 16, 4, 1),
            (64, 32, 8, 2),
            (256, 8, 8, 4),
            (32, 16, 8, 2),
            (32, 16, 4, 4),
            (32, 16, 8, 8),
            (32, 16, 2, 1),
            (64, 32, 2, 2),
        ]
        .into_iter()
        .filter(|(_, _, _, slices)| group.is_multiple_of(*slices as usize))
        .flat_map(|(span, parts, simds, slices)| {
            [0, 1]
                .into_iter()
                .filter(move |&keywise| vulkan_vector_fits(geometry, simds, slices, keywise))
                .map(move |keywise| {
                    vec![
                        ("SPAN", span),
                        ("PARTS", parts),
                        ("SIMDS", simds),
                        ("SLICES", slices),
                        ("MATRIX", 0),
                        ("KEYWISE", keywise),
                    ]
                })
        })
        .chain(vulkan_matrix_configs(
            geometry,
            &[(16, 2), (64, 2), (32, 4)],
        ))
        .collect(),
    }
}

/// Declared prefill configurations of `backend` admissible at `geometry`
/// (CUDA's 8-warp block fits shared memory up to 192-column heads unless the
/// queries stay in registers).
fn prefill_configs(backend: BackendName, geometry: Geometry) -> Vec<Vec<(&'static str, u64)>> {
    match backend {
        // (WARPS, SPLIT_GROUPS, STAGES, COLUMNS, QREG, PRODUCERS), or
        // `K8V4_PREFILL_CONFIGS` as `;`-separated comma sextuples.
        // PRODUCERS = 0 decodes in the MMA warps (heads of 128 to 256
        // columns, with code stages beside the operand stages).
        BackendName::Cuda => match std::env::var("K8V4_PREFILL_CONFIGS") {
            Ok(configs) => configs
                .split(';')
                .map(|config| {
                    let v = config
                        .split(',')
                        .map(|x| x.trim().parse::<usize>().unwrap())
                        .collect::<Vec<_>>();
                    (v[0], v[1] as u64, v[2], v[3], v[4], v[5])
                })
                .collect::<Vec<_>>(),
            Err(_) => vec![
                (4, 1, 2, 1, 0, 4),
                (2, 1, 2, 1, 0, 2),
                (4, 256, 2, 1, 0, 4),
                (2, 512, 2, 1, 0, 1),
                (8, 1, 2, 1, 0, 2),
                (8, 256, 2, 1, 0, 8),
                (4, 256, 2, 2, 0, 2),
                (2, 1, 2, 2, 0, 4),
                (2, 1, 3, 1, 0, 2),
                (4, 256, 2, 1, 1, 1),
                (8, 256, 2, 1, 1, 2),
                (8, 1, 2, 1, 1, 0),
                (8, 256, 2, 1, 1, 0),
                (4, 1, 3, 1, 0, 0),
                (2, 256, 2, 2, 0, 0),
                (8, 256, 2, 1, 0, 0),
            ],
        }
        .into_iter()
        .filter(|&(warps, _, stages, columns, qreg, producers)| {
            // The declaration's shared bound: the query tile and STAGES
            // K-piece + V-window stages (16-key tiles above W = 256), plus
            // code stages when the MMA warps decode, which share one region
            // when the queries stay in registers.
            let w = geometry.w();
            let keys = if w > 256 { 16 } else { 32 };
            // Split scores (two column warps above 256 columns) stage whole
            // key tiles and decode from one code stage.
            let split = columns >= 2 && w > 256;
            let piece = if split { w } else { w.min(256) };
            let codes = if producers == 0 {
                (if split { 1 } else { stages }) * keys * (9 * piece + 5 * w.min(256 * columns)) / 8
            } else {
                0
            };
            let (queries, stage_bytes) = (
                warps * 16 * w * 2,
                stages * keys * (piece + w.min(256 * columns)) * 2 + codes,
            );
            let region = if qreg == 1 {
                queries.max(stage_bytes)
            } else {
                queries + stage_bytes
            };
            // Two column warps over a 512-column head stage whole key tiles,
            // decode from one code stage and exchange their span scores through
            // PARITIES * COLUMNS * WARPS * 1024 bytes.
            let parities = if producers > 0 { 2 } else { 1 };
            let region = region
                + if columns >= 2 && w > 256 {
                    parities * columns * warps * 1024
                } else {
                    0
                };
            w.min(256 * columns) % (16 * columns) == 0
                && (qreg == 0 || w <= 256 || columns >= 2)
                && (producers > 0 || (128..=256).contains(&w) || w == 512)
                && region <= 98304
        })
        .map(|(warps, split, stages, columns, qreg, producers)| {
            vec![
                ("WARPS", warps as u64),
                ("SPLIT_GROUPS", split),
                ("STAGES", stages as u64),
                ("COLUMNS", columns as u64),
                ("QREG", qreg as u64),
                ("PRODUCERS", producers as u64),
            ]
        })
        .collect(),
        // Each declared row block, which never changes result bits.
        BackendName::Cpu => [16, 8, 32, 4].into_iter().map(|rows| vec![("ROWS", rows)]).collect(),
        // ROWS = 64 is admissible at every tested geometry (ROWS / G <= 32,
        // and the W = 256 tile fits the shared bound).
        BackendName::Vulkan => [128, 256, 512]
            .into_iter()
            .map(|split| vec![("ROWS", 64), ("SPLIT_GROUPS", split)])
            .collect(),
        // Each query tile with one head group and with groups of 4 and 2
        // heads, staged and (for whole 16-row simdgroups) in the direct
        // form. QT = 32 where its 32 HEADS rows fit the device's threadgroup
        // memory with the tensor-operation form (32 HEADS <= 128).
        _ => {
            let single = single_head_group(geometry.g);
            let mut heads = vec![single];
            heads.extend([4, 2].into_iter().filter(|&heads| heads < single));
            [(16, 1), (8, 1), (16, 256), (8, 256), (32, 1), (32, 256)]
                .into_iter()
                .flat_map(|(qt, split)| heads.iter().map(move |&heads| (qt, heads, split)))
                .filter(|&(qt, heads, _)| qt < 32 || qt * heads.min(geometry.g as u64) <= 128)
                .flat_map(|(qt, heads, split)| {
                    (0..1 + u64::from(qt >= 16)).map(move |direct| {
                        vec![
                            ("QT", qt),
                            ("HEADS", heads),
                            ("SPLIT_GROUPS", split),
                            ("DIRECT", direct),
                        ]
                    })
                })
                .collect()
        }
    }
}

/// A configuration's value of parameter `name`, where it names one.
fn param(config: &[(&'static str, u64)], name: &str) -> Option<u64> {
    config
        .iter()
        .find(|(param, _)| *param == name)
        .map(|(_, value)| *value)
}

/// The first of `decode_configs` of `backend` at `geometry` of each kernel
/// body or branch it selects, not per tuning size: Metal's vector form and
/// its matrix form at each row tile (TOKENS), Vulkan's vector walks
/// (KEYWISE) and matrix form, CUDA's vector form and matrix form with
/// queries in shared memory and in registers (QREG), over heads wider than
/// 256 columns also each column split (COLUMNS), and the CPU's one form.
fn decode_forms(backend: BackendName, geometry: Geometry) -> Vec<Vec<(&'static str, u64)>> {
    let wide = geometry.w() > 256;
    let mut forms = Vec::new();
    let mut chosen = Vec::new();
    for config in decode_configs(backend, geometry) {
        let form = [
            param(&config, "MATRIX"),
            param(&config, "TOKENS"),
            param(&config, "KEYWISE"),
            param(&config, "QREG"),
            param(&config, "COLUMNS").filter(|_| wide),
        ];
        if !forms.contains(&form) {
            forms.push(form);
            chosen.push(config);
        }
    }
    chosen
}

/// The specialization of `params` on `device`: GPU forms take the geometry's
/// statics; CPU forms have no statics.
fn specialization_on(
    device: &Device,
    geometry: Geometry,
    params: &[(&'static str, u64)],
) -> NativeSpecialization {
    // The CPU forms fix only the head width, which their codec requires to be
    // whole 32-column groups.
    let base = if is_cpu(device) {
        NativeSpecialization::new()
            .with_static("P", geometry.p as u64)
            .with_static("S", geometry.s as u64)
    } else {
        statics(geometry)
    };
    let base = qwen_form(base, geometry)
        .with_static("KC", geometry.w() as u64 * KEY_BITS as u64 / 32)
        .with_static("VC", geometry.w() as u64 * VALUE_BITS as u64 / 32)
        .with_static("KP", coefficient_elements(geometry.w()) as u64)
        .with_static("VP", coefficient_elements(geometry.w()) as u64)
        // No sinks unless a case's kernel names them.
        .with_static("SK", 0);
    let base = if device.backend() == BackendName::Metal
        && params.iter().any(|(name, _)| *name == "TOKENS")
        && !params.iter().any(|(name, _)| *name == "HEAD_BAND")
    {
        base.with_param("HEAD_BAND", 0)
    } else {
        base
    };
    let spec = params
        .iter()
        .fold(base, |spec, (name, value)| spec.with_param(*name, *value));
    // Metal's prefill splits a kv head's query heads into groups of HEADS and
    // has the DIRECT form; unless the configuration names them, a single
    // group and the staged form.
    let names = |name: &str| params.iter().any(|(param, _)| *param == name);
    if device.backend() != BackendName::Metal || !names("QT") {
        return spec;
    }
    [("HEADS", single_head_group(geometry.g)), ("DIRECT", 0)]
        .into_iter()
        .filter(|(name, _)| !names(name))
        .fold(spec, |spec, (name, value)| spec.with_param(name, value))
}

/// The smallest declared HEADS holding all of a kv head's `g` query heads.
fn single_head_group(g: usize) -> u64 {
    (g.next_power_of_two() as u64).min(16)
}

fn decode_kernel(
    device: &Device,
    geometry: Geometry,
    params: &[(&'static str, u64)],
) -> seismic::NativeKernel<attention_decode_k8v4::Entry> {
    decode_kernel_with_sinks(device, geometry, params, 0)
}

/// `decode_kernel` with `sinks` sink rows (`SK`).
fn decode_kernel_with_sinks(
    device: &Device,
    geometry: Geometry,
    params: &[(&'static str, u64)],
    sinks: usize,
) -> seismic::NativeKernel<attention_decode_k8v4::Entry> {
    declared::prepared(
        device,
        &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
        &specialization_on(device, geometry, params).with_static("SK", sinks as u64),
    )
    .unwrap()
}

fn dense_specialization(spec: &NativeSpecialization) -> NativeSpecialization {
    let mut dense = NativeSpecialization::new();
    for (name, value) in spec.statics() {
        if !matches!(name.as_str(), "KC" | "KP" | "VC" | "VP") {
            dense = dense.with_static(name, *value);
        }
    }
    for (name, value) in spec.params() {
        if matches!(name.as_str(), "HEAD_BAND" | "HISTORY_STAGE") {
            continue;
        }
        dense = dense.with_param(name, *value);
    }
    // The dense entries' key rounding, which the affine ones lack: none.
    dense.with_static("KR", 0)
}

/// The affine prefill's specialization of `params` on `device`. Metal's has
/// the COISSUE form, which a configuration takes only by naming it.
fn prefill_specialization(
    device: &Device,
    geometry: Geometry,
    params: &[(&'static str, u64)],
) -> NativeSpecialization {
    let spec = visible_prefill(device, specialization_on(device, geometry, params));
    let names = |name: &str| params.iter().any(|(param, _)| *param == name);
    if device.backend() == BackendName::Cuda {
        let spec = spec.with_static("L", 1);
        return if names("HISTORY_STAGE") {
            spec
        } else {
            spec.with_param("HISTORY_STAGE", 0)
        };
    }
    if device.backend() != BackendName::Metal {
        return spec;
    }
    // The cases list the history row tiles their rows see.
    let spec = spec.with_static("L", 1);
    if !names("QT") {
        return spec;
    }
    if names("COISSUE") {
        spec
    } else {
        spec.with_param("COISSUE", 0)
    }
}

fn prefill_kernel(
    device: &Device,
    geometry: Geometry,
    params: &[(&'static str, u64)],
) -> seismic::NativeKernel<attention_prefill_k8v4::Entry> {
    prefill_kernel_with_sinks(device, geometry, params, 0)
}

/// `prefill_kernel` with `sinks` sink rows (`SK`).
fn prefill_kernel_with_sinks(
    device: &Device,
    geometry: Geometry,
    params: &[(&'static str, u64)],
    sinks: usize,
) -> seismic::NativeKernel<attention_prefill_k8v4::Entry> {
    declared::prepared(
        device,
        &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
        &prefill_specialization(device, geometry, params).with_static("SK", sinks as u64),
    )
    .unwrap()
}

/// Metal's COISSUE configurations of a 128-, 256- or 512-column geometry: the
/// threadgroups of two to four simdgroup pairs that fit the device's
/// threadgroup memory (a 512-column head's two pairs per 8 rows, with their
/// partial scores, fit 8-row query tiles alone), unsplit and split key
/// partitions.
fn coissue_prefill_configs(geometry: Geometry) -> Vec<Vec<(&'static str, u64)>> {
    let w = geometry.w() as u64;
    if w != 128 && w != 256 && w != 512 {
        return Vec::new();
    }
    let keys = if w > 128 { 32 } else { 96 };
    let windows = (w / 256).max(1);
    let pair = 48 + 2 * (keys * 16 + 32) + 32 * w.min(256) + 2048 * (windows - 1);
    [(16, 1), (16, 2), (32, 1), (8, 1)]
        .into_iter()
        .filter(|&(qt, _)| (qt == 8) == (w == 512))
        .filter(|&(qt, heads)| {
            32 + qt * heads.min(geometry.g as u64) / 8 * windows * pair + 65 * 64 + 16 <= 32768
        })
        .flat_map(|(qt, heads)| [1, 256].into_iter().map(move |split| (qt, heads, split)))
        .map(|(qt, heads, split)| {
            vec![
                ("QT", qt),
                ("HEADS", heads),
                ("SPLIT_GROUPS", split),
                ("DIRECT", 1),
                ("COISSUE", 1),
            ]
        })
        .collect()
}

/// Metal's COISSUE form (Q K^T on the matrix pipe, P V as scalar F16 products
/// in paired simdgroups) against the host model within the entry's tolerance
/// and against the entry's default configuration on the same inputs: the form
/// accumulates each step's products in F16 where the default accumulates in
/// F32, and every gated output stays within the production tolerance of a
/// BF16 result (0.01 + 1%), the bound tuning holds a configuration to; both
/// leave the same history planes. With tensor operations COISSUE runs the
/// direct form.
#[test]
fn metal_coissue_prefill_agrees_with_the_default() {
    metal_form_agrees_with_the_default(
        "COISSUE",
        &[MINICPM5, QWEN],
        &[
            (40, 300, 512, None),
            (128, 1000, 1280, None),
            (512, 4096, 4736, None),
            (64, 4096, 4352, Some(1088)),
            (512, 16384, 17024, None),
        ],
        coissue_prefill_configs,
    );
}

/// A larger admitted row grid still needs a history window and fold state,
/// even when only a few rows are live. The eight-KV-head sliding geometry
/// exhausted that reserve at 1024 rows before any device submission.
#[test]
fn metal_direct_prefill_retains_state_at_1024_rows() {
    let Some(device) = metal_device() else {
        return;
    };
    for geometry in [GEMMA26_SLIDING, GEMMA26_FULL] {
        let mut rows = prefill_rows(4, 512);
        rows.resize_with(1024, || Row {
            spans: vec![],
            fresh: (0, 0),
            destination: -1,
            position: 0,
        });
        let encoded = Encoded::new(Case::new(geometry, 1536, 2, &rows, 7));
        let expected = encoded.expected();
        let heads = single_head_group(geometry.g);
        let default = [
            ("QT", 16),
            ("HEADS", heads),
            ("SPLIT_GROUPS", 256),
            ("DIRECT", 0),
        ];
        let mut reference_bound = Bound::new(&device, &encoded);
        let reference = bf16_values(
            &prefill_kernel(&device, geometry, &default)
                .call(&reference_bound.charges, prefill_args!(reference_bound, encoded.case))
                .unwrap()
                .value,
        );
        for coissue in [0, 1] {
            let qt = if coissue == 1 && geometry.w() == 512 {
                8
            } else {
                16
            };
            let config = [
                ("QT", qt),
                ("HEADS", if coissue == 1 { 1 } else { heads }),
                ("SPLIT_GROUPS", 256),
                ("DIRECT", 1),
                ("COISSUE", coissue),
            ];
            let mut bound = Bound::new(&device, &encoded);
            let gated = prefill_kernel(&device, geometry, &config)
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            let label = format!(
                "1024-row direct prefill kv {} g {} w {} coissue={coissue}",
                geometry.kv,
                geometry.g,
                geometry.w()
            );
            check(&label, &encoded, &gated, &bound, &expected);
            for (actual, expected) in bf16_values(&gated).iter().zip(&reference) {
                assert!(
                    (actual - expected).abs() <= 1.0e-2 + 1.0e-2 * expected.abs(),
                    "{label}: BF16 agreement with staged reference"
                );
            }
        }
    }
}

/// Metal's COISSUE form admits only configurations whose attend launch fits
/// the device's threadgroup memory at the largest segment class a graph is
/// sealed for (64), not only at the one segment tuning measures: MiniCPM5's
/// four pairs (QT 16, HEADS 2) need 33,328 bytes there, so it takes two.
#[test]
fn metal_coissue_prefill_admits_only_launches_that_fit_every_segment_class() {
    let Some(device) = metal_device() else {
        return;
    };
    for geometry in [MINICPM5, QWEN, GEMMA_E4B_FULL] {
        let w = geometry.w() as u64;
        let keys = if w > 128 { 32 } else { 96 };
        let windows = (w / 256).max(1);
        let pair = 48 + 2 * (keys * 16 + 32) + 32 * w.min(256) + 2048 * (windows - 1);
        for (qt, heads) in [(8, 1), (8, 2), (16, 1), (16, 2), (32, 1), (32, 2)] {
            let config = [
                ("QT", qt),
                ("HEADS", heads),
                ("SPLIT_GROUPS", 256),
                ("DIRECT", 1),
                ("COISSUE", 1),
            ];
            let admitted = declared::prepared(
                &device,
                &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
                &prefill_specialization(&device, geometry, &config),
            )
            .is_ok();
            let bytes = 32 + qt * heads.min(geometry.g as u64) / 8 * windows * pair + 65 * 64 + 16;
            assert!(
                !admitted || bytes <= 32768,
                "w {w} g {} {config:?} is admitted but its attend launch needs {bytes} bytes at 64 segments",
                geometry.g
            );
        }
    }
    let minicpm = [
        ("QT", 16),
        ("HEADS", 2),
        ("SPLIT_GROUPS", 128),
        ("DIRECT", 1),
        ("COISSUE", 1),
    ];
    assert!(
        declared::prepared(
            &device,
            &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
            &prefill_specialization(&device, MINICPM5, &minicpm),
        )
        .is_err()
    );
}

/// The COISSUE form of a 512-column head: a pair per 256-column window, the
/// two score simdgroups of 8 rows adding their partial scores (a score is the
/// sum of two F32 sums of 256 products where the default holds one sum of
/// 512), each product simdgroup forming its window's output columns.
#[test]
fn metal_coissue_prefill_of_two_windows_agrees_with_the_default() {
    metal_form_agrees_with_the_default(
        "COISSUE",
        &[GEMMA_E4B_FULL, GEMMA26_FULL],
        &[
            (40, 300, 512, None),
            (128, 1000, 1280, None),
            (512, 4096, 4736, None),
            (64, 4096, 4352, Some(1088)),
        ],
        coissue_prefill_configs,
    );
}

/// CUDA's prefill of a 512-column head (two 256-column key pieces), every
/// admitted configuration against the host model: one warp per row block
/// making a pass per output window (COLUMNS = 1), and column-warp pairs that
/// split the scores by key piece and add them (COLUMNS = 2), over split key
/// partitions and slab-stored history.
#[test]
fn cuda_prefill_of_two_piece_heads_matches_host_model() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == BackendName::Cuda)
    else {
        return;
    };
    for geometry in [GEMMA_E4B_FULL, GEMMA26_FULL] {
        // 44 rows end the last query tile in row blocks of padding, which meet
        // at the pair barrier: at G = 4 one of 2 (2 warps, with producers) and
        // one of 4 (4 warps, inline); at G = 8 two of 4 (4 warps, inline).
        for (rows, history, total, slab_rows) in [
            (44, 300, 512, None),
            (128, 1000, 1280, None),
            (64, 4096, 4352, Some(1088)),
        ] {
            seismic_native_tests::progress(format_args!(
                "two-piece prefill: {rows} rows, {history} history"
            ));
            let encoded = Encoded::new(Case::new(
                geometry,
                total,
                2,
                &prefill_rows(rows, history),
                7,
            ));
            let expected = encoded.expected();
            // The split-score column warps, also over key partitions.
            // and with register queries and inline decoding.
            let pairs = [
                (2, 512, 1, 4),
                (2, 256, 1, 2),
                (4, 512, 1, 0),
                (4, 1, 1, 0),
                (2, 256, 1, 0),
            ]
            .map(|(warps, split, qreg, producers)| {
                vec![
                    ("WARPS", warps),
                    ("SPLIT_GROUPS", split),
                    ("STAGES", 2),
                    ("COLUMNS", 2),
                    ("QREG", qreg),
                    ("PRODUCERS", producers),
                ]
            });
            for config in prefill_configs(BackendName::Cuda, geometry)
                .into_iter()
                .chain(pairs)
            {
                let mut bound = match slab_rows {
                    Some(slab_rows) => {
                        Bound::new_with_slab_rows(&device, &encoded, slab_rows, false)
                    }
                    None => Bound::new(&device, &encoded),
                };
                let gated = prefill_kernel(&device, geometry, &config)
                    .call(&bound.charges, prefill_args!(bound, encoded.case))
                    .unwrap()
                    .value;
                check(
                    &format!(
                        "cuda prefill width {} group {} {rows} rows after {history} {config:?}",
                        geometry.w(),
                        geometry.g
                    ),
                    &encoded,
                    &gated,
                    &bound,
                    &expected,
                );
            }
        }
    }
}

/// The configurations `configs` gives of Metal's form `form`, for each
/// geometry and each case (rows, history rows, store rows, rows per slab):
/// against the host model within the entry's tolerance, and against the
/// entry's default configuration on the same inputs within the production
/// tolerance of a BF16 result, leaving the same history planes.
fn metal_form_agrees_with_the_default(
    form: &str,
    geometries: &[Geometry],
    cases: &[(usize, i32, usize, Option<usize>)],
    configs: fn(Geometry) -> Vec<Vec<(&'static str, u64)>>,
) {
    let Some(device) = metal_device() else {
        return;
    };
    for (geometry, rows, history, total, slab_rows) in geometries.iter().flat_map(|&geometry| {
        cases.iter().map(move |&(rows, history, total, slab_rows)| {
            (geometry, rows, history, total, slab_rows)
        })
    }) {
        let encoded = Encoded::new(Case::new(
            geometry,
            total,
            2,
            &prefill_rows(rows, history),
            7,
        ));
        let expected = encoded.expected();
        let bind = |device: &Device| match slab_rows {
            Some(slab_rows) => Bound::new_with_slab_rows(device, &encoded, slab_rows, false),
            None => Bound::new(device, &encoded),
        };
        // The entry's default configuration, the reference tuning validates
        // a configuration against.
        let default = [
            ("QT", 16),
            ("HEADS", single_head_group(geometry.g)),
            ("SPLIT_GROUPS", 256),
            ("DIRECT", 0),
        ];
        let mut direct_bound = bind(&device);
        let reference = bf16_values(
            &prefill_kernel(&device, geometry, &default)
                .call(&direct_bound.charges, prefill_args!(direct_bound, encoded.case))
                .unwrap()
                .value,
        );
        for config in configs(geometry) {
            let mut bound = bind(&device);
            let gated = prefill_kernel(&device, geometry, &config)
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            let label = format!(
                "{form} prefill kv {} g {} w {} {rows} rows after {history} {config:?}",
                geometry.kv,
                geometry.g,
                geometry.w()
            );
            check(&label, &encoded, &gated, &bound, &expected);
            let actual = bf16_values(&gated);
            assert_eq!(actual.len(), reference.len());
            let (mut error, mut norm, mut peak, mut outside) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for (a, e) in actual.iter().zip(&reference) {
                assert!(a.is_finite(), "{label}: output is finite");
                let difference = f64::from(a - e);
                error += difference * difference;
                norm += f64::from(*e) * f64::from(*e);
                peak = peak.max(difference.abs());
                outside += usize::from(difference.abs() > 1.0e-2 + 1.0e-2 * f64::from(e.abs()));
            }
            let rms = (norm / reference.len() as f64).sqrt();
            let relative = (error / norm).sqrt();
            eprintln!(
                "{label}: relative RMS difference from the default {relative:.2e}, largest {:.2e} reference RMS, {outside} of {} elements outside the BF16 tolerance",
                peak / rms,
                actual.len()
            );
            assert_eq!(
                outside, 0,
                "{label}: elements outside the BF16 tolerance of the default"
            );
            let (planes, direct_planes) = (bound.planes(), direct_bound.planes());
            for vector in 0..encoded.case.history_rows * geometry.kv {
                assert_eq!(
                    planes.decoded(geometry, vector),
                    direct_planes.decoded(geometry, vector),
                    "{label}: history vector {vector}"
                );
            }
        }
    }
}

/// A COISSUE threadgroup holds its launch's span schedule beside its pairs,
/// so the memory an attend launch takes grows with the history spans of its
/// class. The declaration admits a configuration only when it fits the
/// largest span class a store seals, so one it admits (two pairs of a
/// 128-column head) is admitted at every class, which the kernel answers
/// from a call's dimensions alone.
#[test]
fn metal_coissue_prefill_admits_the_span_classes_its_threadgroup_holds() {
    let Some(device) = metal_device() else {
        return;
    };
    let kernel = prefill_kernel(
        &device,
        MINICPM5,
        &[
            ("QT", 16),
            ("HEADS", 1),
            ("SPLIT_GROUPS", 256),
            ("DIRECT", 1),
            ("COISSUE", 1),
        ],
    );
    let at = |segments: u64| {
        let dimensions = kernel
            .specialization()
            .statics()
            .iter()
            .map(|(name, value)| (name.clone(), *value))
            .chain(
                [("M", 64), ("T", 4352), ("R", segments), ("HT", 16)]
                    .map(|(name, value)| (name.to_owned(), value)),
            )
            .collect::<std::collections::BTreeMap<_, _>>();
        kernel.admits(&dimensions)
    };
    at(1).unwrap();
    at(32).unwrap();
    at(64).unwrap();
}

/// Two requests in one batch over a store much larger than what they see:
/// each history is spans in different slabs, out of address order, one
/// continuing from a slab's last row into another slab, and the second
/// request is a fork sharing rows of the first's. The query tile that holds
/// rows of both sees, per span index, two spans with thousands of rows the
/// call does not read between them. `compact` is the same call with the used
/// slabs moved, in address order, to the start of a store of just those
/// slabs.
fn scattered_history(geometry: Geometry) -> (Encoded, Encoded, usize) {
    const SLAB: i32 = 768;
    let (first, second) = ((5 * SLAB + 300, 6 * SLAB), (2 * SLAB, 2 * SLAB + 200));
    let fork = [
        (5 * SLAB + 300, 5 * SLAB + 556),
        (11 * SLAB + 512, 11 * SLAB + 700),
        (9 * SLAB, 9 * SLAB + 100),
    ];
    let rows = (0..48)
        .map(|row| match row {
            0..=23 => Row {
                spans: vec![first, second],
                fresh: (0, row + 1),
                destination: second.1 + row,
                position: 668 + row,
            },
            24..=43 => Row {
                spans: fork.to_vec(),
                fresh: (24, row + 1),
                destination: if row % 7 == 3 {
                    -1
                } else {
                    fork[2].1 + row - 24
                },
                position: 544 + row - 24,
            },
            _ => Row {
                spans: vec![],
                fresh: (0, 0),
                destination: -1,
                position: 0,
            },
        })
        .collect::<Vec<_>>();
    let scattered = Case::new(geometry, 16 * SLAB as usize, 3, &rows, 31);
    // Slabs 2, 5, 9 and 11 become slabs 0 to 3.
    let moved = |row: i32| match row / SLAB {
        2 => row - 2 * SLAB,
        5 => row - 4 * SLAB,
        9 => row - 7 * SLAB,
        11 => row - 8 * SLAB,
        _ => panic!("row {row} is in no used slab"),
    };
    let mut compact = scattered.clone();
    compact.history_rows = 4 * SLAB as usize;
    let vector = geometry.kv * geometry.w();
    let slabs = |plane: &[f32]| {
        [2, 5, 9, 11]
            .into_iter()
            .flat_map(|slab| {
                plane[slab * SLAB as usize * vector..][..SLAB as usize * vector].to_vec()
            })
            .collect::<Vec<_>>()
    };
    compact.history_key = slabs(&scattered.history_key);
    compact.history_value = slabs(&scattered.history_value);
    for span in compact.visible.chunks_exact_mut(2) {
        if span[1] > span[0] {
            (span[0], span[1]) = (moved(span[0]), moved(span[1] - 1) + 1);
        }
    }
    for destination in &mut compact.destinations {
        if *destination >= 0 {
            *destination = moved(*destination);
        }
    }
    (
        Encoded::new(scattered),
        Encoded::new(compact),
        SLAB as usize,
    )
}

/// Metal's prefill forms read only the history row tiles the call lists,
/// wherever they lie in the store: over `scattered_history` every
/// configuration matches the host model, and an unsplit configuration's
/// result is bit for bit that of the compact layout (a moved slab keeps every
/// span's place in its slab, so the call takes the same steps; a split
/// configuration counts the rows between two requests' spans into its
/// partitions).
#[test]
fn metal_prefill_reads_scattered_history_tiles() {
    let Some(device) = metal_device() else {
        return;
    };
    for geometry in [MINICPM5, QWEN] {
        let (scattered, compact, slab_rows) = scattered_history(geometry);
        let expected = scattered.expected();
        let run = |encoded: &Encoded, config: &[(&'static str, u64)]| {
            let mut bound = Bound::new_with_slab_rows(&device, encoded, slab_rows, false);
            let gated = prefill_kernel(&device, geometry, config)
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            (gated, bound)
        };
        let default = [
            ("QT", 16),
            ("HEADS", single_head_group(geometry.g)),
            ("SPLIT_GROUPS", 256),
            ("DIRECT", 0),
        ];
        let reference = bf16_values(&run(&scattered, &default).0);
        for config in prefill_configs(BackendName::Metal, geometry)
            .into_iter()
            .chain(coissue_prefill_configs(geometry))
        {
            let label = format!("scattered prefill {config:?}");
            let (gated, bound) = run(&scattered, &config);
            check(&label, &scattered, &gated, &bound, &expected);
            if config.contains(&("SPLIT_GROUPS", 1)) {
                assert!(
                    gated.read_to_host().unwrap()
                        == run(&compact, &config).0.read_to_host().unwrap(),
                    "{label}: differs from the compact layout"
                );
            }
        }
        // A call that lists no tiles (L = 0) is served by the staged form
        // alone, which reads the history in place: the default's result bit
        // for bit. The forms over decoded history are outside its domain.
        let unlisted = |direct: u64| {
            declared::prepared(
                &device,
                &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
                &visible_prefill(&device, specialization_on(
                    &device,
                    geometry,
                    &[("QT", 16), ("SPLIT_GROUPS", 256), ("DIRECT", direct)],
                )
                .with_static("L", 0)
                .with_param("COISSUE", 0)),
            )
        };
        assert!(
            unlisted(1).is_err(),
            "the direct form takes a call without a tile list"
        );
        let mut bound = Bound::new_with_slab_rows(&device, &scattered, slab_rows, false);
        bound.history_tiles = i32_tensor(&device, &[0, 1], &[]);
        let gated = unlisted(0)
            .unwrap()
            .call(&bound.charges, prefill_args!(bound, scattered.case))
            .unwrap()
            .value;
        assert!(
            bf16_values(&gated) == reference,
            "the staged form without a tile list differs from the default"
        );
    }
}

/// The forms over decoded history attend a history their window does not
/// hold in rounds, folding each round's split records into the state the
/// window keeps.
/// Sixteen rows of Qwen heads have a window of 7936 rows unsplit and of 3840
/// at 256 split groups (64 key partitions, half of the most): 40 history
/// tiles (with eight tiles between them that no row sees) take two rounds
/// and three, each round splitting its own keys.
///
/// A round is to a row what a key partition is: its probabilities are
/// rounded to F16 against its own maximum and its state merges by the merge
/// rule. With spans that start on tile boundaries in address order, where
/// the rounds take the keys in the order one round does, the result agrees
/// with the same rows in a launch of 32 (whose window holds the whole
/// history) as a split configuration agrees with an unsplit one: within two
/// bf16 steps, or 2^-11 of the output's largest magnitude where that is
/// more. Spans out of address order and off the tile grid, differing
/// between rows, match the host model like every configuration.
#[test]
fn metal_direct_prefill_resumes_across_rounds() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = QWEN;
    const STORE: usize = 12544;
    let case = |spans: &dyn Fn(i32) -> Vec<(i32, i32)>, launch: i32| {
        let rows = (0..launch)
            .map(|row| match row {
                0..=15 => Row {
                    spans: spans(row),
                    fresh: (0, row + 1),
                    destination: 12288 + row,
                    position: 10240 + row,
                },
                _ => Row {
                    spans: vec![],
                    fresh: (0, 0),
                    destination: -1,
                    position: 0,
                },
            })
            .collect::<Vec<_>>();
        Case::new(geometry, STORE, 2, &rows, 17)
    };
    // `form` names the form over the window (with its head group size);
    // `listed` pads the tile list to that many entries: the call of a class
    // that lists more tiles than its rows see.
    let run_form =
        |encoded: &Encoded, split: u64, form: &[(&'static str, u64)], listed: Option<usize>| {
            let mut bound = Bound::new(&device, encoded);
            if let Some(listed) = listed {
                let mut tiles = history_tiles(&encoded.case.visible);
                tiles.resize(listed, -1);
                bound.history_tiles = i32_tensor(&device, &[1, listed], &tiles);
            }
            let config = [("QT", 16), ("SPLIT_GROUPS", split), ("DIRECT", 1)]
                .into_iter()
                .chain(form.iter().copied())
                .collect::<Vec<_>>();
            let gated = prefill_kernel(&device, geometry, &config)
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            (gated, bound)
        };
    let direct = [("HEADS", single_head_group(geometry.g))];
    let run_listing = |encoded: &Encoded, split: u64, listed: Option<usize>| {
        run_form(encoded, split, &direct, listed)
    };
    let run = |encoded: &Encoded, split: u64| run_listing(encoded, split, None);

    // The launch of 32 is the sixteen rows and sixteen that see nothing;
    // the launch of 16 is its first half.
    let aligned = |_: i32| vec![(0, 6144), (8192, 12288)];
    let one_round = case(&aligned, 32);
    let mut rounds = one_round.clone();
    rounds.rows = 16;
    for plane in [&mut rounds.query_gate, &mut rounds.key, &mut rounds.value] {
        plane.truncate(plane.len() / 2);
    }
    for controls in [
        &mut rounds.coordinates,
        &mut rounds.visible,
        &mut rounds.fresh,
        &mut rounds.destinations,
    ] {
        controls.truncate(controls.len() / 2);
    }
    let (rounds, one_round) = (Encoded::new(rounds), Encoded::new(one_round));
    let expected = rounds.expected();
    for split in [1, 256] {
        let (gated, bound) = run(&rounds, split);
        check(
            &format!("aligned rounds, {split} split groups"),
            &rounds,
            &gated,
            &bound,
            &expected,
        );
    }
    // The co-issue form (on simdgroup matrices; two pairs a threadgroup)
    // takes the same rounds over the window, and matches the host model.
    for split in [1, 256] {
        let coissue = [("HEADS", 1), ("COISSUE", 1)];
        let (gated, bound) = run_form(&rounds, split, &coissue, None);
        check(
            &format!("aligned rounds, co-issue, {split} split groups"),
            &rounds,
            &gated,
            &bound,
            &expected,
        );
    }
    let resumed = bf16_values(&run(&rounds, 1).0);
    let whole = bf16_values(&run(&one_round, 1).0);
    assert_eq!(resumed.len() * 2, whole.len());
    let scale = whole
        .iter()
        .fold(0f32, |largest, value| largest.max(value.abs()));
    for (index, (resumed, whole)) in resumed.iter().zip(&whole).enumerate() {
        let step = bf16_step(resumed.abs().max(whole.abs()));
        assert!(
            (resumed - whole).abs() <= (2.0 * step).max(scale / 2048.0),
            "element {index}: {resumed} over rounds, {whole} in one"
        );
    }

    // A class that lists far more tiles than the call's rows see dispatches
    // rounds the call does not need: the first takes everything, the rest
    // return at once, and the result is that of the exact list bit for bit.
    for split in [1, 256] {
        assert!(
            run_listing(&one_round, split, Some(1024))
                .0
                .read_to_host()
                .unwrap()
                == run(&one_round, split).0.read_to_host().unwrap(),
            "a longer tile list changes the result at {split} split groups"
        );
    }

    let ragged = |row: i32| match row {
        0..=7 => vec![(8292, 12288), (37, 6000)],
        _ => vec![(8492, 12000), (0, 5000 + 16 * row)],
    };
    let rounds = Encoded::new(case(&ragged, 16));
    let expected = rounds.expected();
    for split in [1, 256] {
        let (gated, bound) = run(&rounds, split);
        check(
            &format!("ragged rounds, {split} split groups"),
            &rounds,
            &gated,
            &bound,
            &expected,
        );
    }
}

/// One BF16 rounding step at the magnitude of `x` (2^-7 of its binade).
fn bf16_step(x: f32) -> f32 {
    f32::from_bits((x.abs().to_bits() & 0x7f80_0000).saturating_sub(7 << 23))
}

/// Gated outputs agree with the host model within bf16 publication plus
/// reduced-precision staging. Planes: vectors nothing appends to are
/// untouched; appended vectors decode within one code step of the host
/// model's encoding (the key may differ by one bf16 step from transcendental
/// rounding, which can move a code).
fn check(
    label: &str,
    encoded: &Encoded,
    gated: &Tensor,
    bound: &Bound,
    expected: &(Vec<f32>, Planes),
) {
    let case = &encoded.case;
    let geometry = case.geometry;
    let actual = bf16_values(gated);
    assert_eq!(actual.len(), expected.0.len(), "{label}: gated shape");
    let mut worst = 0.0f32;
    for (index, (a, e)) in actual.iter().zip(&expected.0).enumerate() {
        let error = (a - e).abs();
        worst = worst.max(error);
        assert!(
            error <= 4.0e-3 + 1.6e-2 * e.abs(),
            "{label}: gated[{index}] (row {}, head {}, column {}) device {a} expected {e}",
            index / (geometry.kv * geometry.g * geometry.w()),
            index / geometry.w() % (geometry.kv * geometry.g),
            index % geometry.w()
        );
    }
    let planes = bound.planes();
    let appended = case
        .destinations
        .iter()
        .filter(|destination| **destination >= 0)
        .flat_map(|destination| {
            (0..geometry.kv).map(move |head| *destination as usize * geometry.kv + head)
        })
        .collect::<Vec<_>>();
    let w = geometry.w();
    for vector in 0..case.history_rows * geometry.kv {
        let (key, value) = planes.decoded(geometry, vector);
        let (expected_key, expected_value) = expected.1.decoded(geometry, vector);
        if appended.contains(&vector) {
            for column in 0..w {
                let step = |coefficients: &[u16]| {
                    f16_to_f32(coefficients[vector * coefficient_elements(w) + column / GROUP * 2])
                };
                let (key_step, value_step) = (
                    step(&expected.1.key_coefficients),
                    step(&expected.1.value_coefficients),
                );
                assert!(
                    (key[column] - expected_key[column]).abs()
                        <= 1.01 * key_step + 8.0e-3 * expected_key[column].abs().max(1.0),
                    "{label}: appended key vector {vector}[{column}] device {} expected {}",
                    key[column],
                    expected_key[column]
                );
                assert!(
                    (value[column] - expected_value[column]).abs() <= 1.01 * value_step,
                    "{label}: appended value vector {vector}[{column}] device {} expected {}",
                    value[column],
                    expected_value[column]
                );
            }
        } else {
            assert_eq!(
                (key, value),
                (expected_key, expected_value),
                "{label}: vector {vector} was not appended to"
            );
        }
    }
    eprintln!("{label}: max |gated error| {worst:.2e}");
}

/// The portable body (reference interpreter) agrees with the host model of
/// it, so the host model stands for the body at shapes the interpreter cannot
/// reach. Value planes agree exactly; keys within the dense tests' key
/// tolerance.
fn check_host_model_against_portable_body(entry: &str, encoded: &Encoded) {
    use seismic_lang::{
        entry::ElementBindings,
        failure::SourceTermination,
        interp::{Arg, Interpreter, OutcomeValue, TensorData},
        reference_math::ReferenceScalar,
        registry,
        types::DType,
    };
    let case = &encoded.case;
    let module = crate::common::kernels();
    let logical = module
        .entry(
            module.entry_named(entry).unwrap(),
            &ElementBindings::new().bind("A", registry::dense(DType::BF16)),
        )
        .unwrap();
    let Geometry { kv, g, p, .. } = case.geometry;
    let (m, w, t) = (case.rows, case.geometry.w(), case.history_rows);
    let mut interpreter = Interpreter::new(&logical);
    let mut tensor = |dtype, shape: Vec<usize>, values: Vec<f64>| {
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(dtype, shape, values)))
    };
    let floats = |values: &[f32]| values.iter().map(|x| f64::from(*x)).collect::<Vec<_>>();
    let ints = |values: &[i32]| values.iter().map(|x| f64::from(*x)).collect::<Vec<_>>();
    let unsigned = |values: &[u32]| values.iter().map(|x| f64::from(*x)).collect::<Vec<_>>();
    let halves = |values: &[u16]| {
        values
            .iter()
            .map(|x| f64::from(f16_to_f32(*x)))
            .collect::<Vec<_>>()
    };
    let planes = &encoded.planes;
    let mut args = vec![
        tensor(
            DType::BF16,
            vec![m, kv * g, 2 * w],
            floats(&case.query_gate),
        ),
        tensor(DType::BF16, vec![m, kv * g, 0], Vec::new()),
        tensor(DType::BF16, vec![1, m, kv * w], floats(&case.key)),
        tensor(DType::BF16, vec![1, m, kv * w], floats(&case.value)),
        tensor(DType::F32, vec![1, w], floats(&case.query_norm)),
        tensor(DType::F32, vec![1, w], floats(&case.key_norm)),
        tensor(DType::F32, vec![0, w], Vec::new()),
        tensor(DType::F32, vec![case.sink_rows(), kv * g], floats(&case.sinks)),
        tensor(DType::I32, vec![p], ints(&case.components)),
        tensor(DType::F32, vec![p], floats(&case.frequencies)),
        tensor(DType::F32, vec![p], vec![1.0; p]),
        tensor(DType::I32, vec![m, 4], ints(&case.coordinates)),
        tensor(DType::I32, vec![m, case.spans, 2], ints(&case.visible)),
        tensor(DType::I32, vec![m, 2], ints(&case.fresh)),
        tensor(DType::I32, vec![m], ints(&case.destinations)),
        tensor(DType::U32, vec![t, kv, w / 4], unsigned(&planes.key_codes)),
        tensor(
            DType::F16,
            vec![t, kv, coefficient_elements(w)],
            halves(&planes.key_coefficients),
        ),
        tensor(
            DType::U32,
            vec![t, kv, w / 8],
            unsigned(&planes.value_codes),
        ),
        tensor(
            DType::F16,
            vec![t, kv, coefficient_elements(w)],
            halves(&planes.value_coefficients),
        ),
        // Half-split leading rotary pairs, no output rotary, own values.
        tensor(DType::I32, vec![0, 0, 0, 0, 0], Vec::new()),
        Arg::Scalar(ReferenceScalar::F32(case.epsilon.to_bits())),
        Arg::Scalar(ReferenceScalar::F32(case.scale.to_bits())),
        Arg::Scalar(ReferenceScalar::I32(0)),
        Arg::Scalar(ReferenceScalar::U32(t as u32)),
    ];
    // The prefill entry also takes the history row tiles its rows see, after
    // the destinations.
    if entry == "attention_prefill_k8v4" {
        let tiles = history_tiles(&case.visible);
        args.insert(15, tensor(DType::I32, vec![1, tiles.len()], ints(&tiles)));
        // Its WorkList bitmap (none: B = 0) and block keys (BR = 1) precede
        // the tiles.
        args.insert(15, tensor(DType::I32, vec![0, 1], Vec::new()));
        args.insert(15, tensor(DType::U32, vec![m, 0], Vec::new()));
    }
    let outcome = interpreter.run(&args).unwrap();
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{entry} portable body failed: {failure}");
    }
    let expected = encoded.expected();
    let result = outcome.results().next().unwrap();
    let OutcomeValue::Tensor(gated) = result.value() else {
        panic!("{entry} returns a tensor")
    };
    for (index, e) in expected.0.iter().enumerate() {
        let a = gated.read(index).unwrap() as f32;
        assert!(
            (a - e).abs() <= 1.0e-3 + 8.0e-3 * e.abs(),
            "{entry} portable gated[{index}] {a}, host model {e}"
        );
    }
    let inputs = outcome.inputs().collect::<Vec<_>>();
    let read = |ordinal: usize| {
        let input = inputs
            .iter()
            .find(|input| input.ordinal() == ordinal)
            .unwrap();
        let tensor = input.tensor();
        (0..tensor.element_count())
            .map(|index| tensor.read(index).unwrap())
            .collect::<Vec<_>>()
    };
    // The planes follow the row tables (and the prefill entry's tiles), and
    // precede the rotary layout and the four scalars.
    let planes = args.len() - 9;
    let portable = Planes {
        key_codes: read(planes).into_iter().map(|x| x as u32).collect(),
        key_coefficients: read(planes + 1)
            .into_iter()
            .map(|x| f16_bits(x as f32))
            .collect(),
        value_codes: read(planes + 2).into_iter().map(|x| x as u32).collect(),
        value_coefficients: read(planes + 3)
            .into_iter()
            .map(|x| f16_bits(x as f32))
            .collect(),
    };
    assert_eq!(
        portable.value_codes, expected.1.value_codes,
        "{entry} portable value codes"
    );
    assert_eq!(
        portable.value_coefficients, expected.1.value_coefficients,
        "{entry} portable value coefficients"
    );
    for vector in 0..t * kv {
        let (key, _) = portable.decoded(case.geometry, vector);
        let (expected_key, _) = expected.1.decoded(case.geometry, vector);
        for column in 0..w {
            let step = f16_to_f32(
                expected.1.key_coefficients[vector * coefficient_elements(w) + column / GROUP * 2],
            );
            assert!(
                (key[column] - expected_key[column]).abs()
                    <= 1.01 * step + 8.0e-3 * expected_key[column].abs().max(1.0),
                "{entry} portable key vector {vector}[{column}] {}, host model {}",
                key[column],
                expected_key[column]
            );
        }
    }
}

#[test]
fn decode_matches_portable_body() {
    let encoded = Encoded::new(Case::new(GROUPED, 64, 2, &decode_rows(5), 11));
    check_host_model_against_portable_body("attention_decode_k8v4", &encoded);
    for device in seismic_native_tests::every_device() {
        decode_matches_portable_body_on(&device, &encoded);
    }
}

fn decode_matches_portable_body_on(device: &Device, encoded: &Encoded) {
    let backend = device.backend();
    let expected = encoded.expected();
    for config in decode_configs(backend, GROUPED) {
        let kernel = decode_kernel(device, GROUPED, &config);
        let mut bound = Bound::new(device, encoded);
        let gated = kernel
            .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
            .unwrap()
            .value;
        check(
            &format!("{backend:?} grouped decode {config:?}"),
            encoded,
            &gated,
            &bound,
            &expected,
        );
    }
}

fn cached_rows(spans: &[(i32, i32)], rows: std::ops::Range<usize>, own: bool) -> Vec<Row> {
    let mut launch = verify_rows(spans, rows);
    for (i, row) in launch.iter_mut().enumerate() {
        let (i, own) = (i as i32, i32::from(own));
        row.spans.last_mut().unwrap().1 += i + own;
        row.fresh = (i + own, i + 1);
        row.destination = -1;
    }
    launch
}

fn sliding_rows(mut launch: Vec<Row>, first: usize) -> Vec<Row> {
    for (i, row) in launch.iter_mut().enumerate() {
        row.spans[0].0 += (first + i) as i32;
    }
    launch
}

/// Every row of a verify block, at every verify width, attends its own
/// affine history within the host model's bound (`check`), under every
/// configuration the other tests sweep, on every backend: the same row over
/// the same history, its earlier block rows fresh keys in the wider
/// launches and history rows (as the widest launch appended them) in the
/// narrower (`verify_blocks`). So a fresh key and value are read as their
/// encoding, and a row reads its own keys' positions whichever rows share
/// its launch or its tile and however far its tile's other rows reach; each
/// launch appends its rows' vectors where they belong.
///
/// The histories: 8 rows (one key partition); 20 and 28 rows, whose block rows'
/// 29 to 36 keys cross the first 32-key partition and tile; and two spans
/// over 64-row slabs, whose keys run across a span edge at position 70 and a
/// slab edge at position 123 (history row 128), both inside a 4-key batch,
/// before the block's rows, so at every width some batch straddles each; and
/// 2100 rows, past every swept configuration's PARTS x SPAN keys (at most
/// 2048), so each partition holds several chunks of a row's keys; and sliding
/// windows, each block row's keys starting one after the row's before it:
/// inside one key tile, over a tile's edge, and past the end of their first
/// span.
#[test]
fn verify_rows_attend_their_history_at_every_width() {
    // (label, history spans, store rows, rows per slab)
    // Store rows are sized from each history's end + `VERIFY_ROWS` so the
    // widest verify block's destinations always fit in the backing slabs.
    let histories: [(&str, &[(i32, i32)], usize, usize, bool); 9] = [
        ("58 history rows", &[(0, 58)], 58 + VERIFY_ROWS, 58 + VERIFY_ROWS, false),
        ("8 history rows", &[(0, 8)], 8 + VERIFY_ROWS, 8 + VERIFY_ROWS, false),
        ("20 history rows", &[(0, 20)], 20 + VERIFY_ROWS, 20 + VERIFY_ROWS, false),
        ("28 history rows", &[(0, 28)], 28 + VERIFY_ROWS, 28 + VERIFY_ROWS, false),
        (
            "two spans over 64-row slabs",
            &[(0, 70), (75, 150)],
            (150 + VERIFY_ROWS).next_multiple_of(64),
            64,
            false,
        ),
        (
            "2100 history rows",
            &[(0, 2100)],
            (2100 + VERIFY_ROWS).next_multiple_of(64),
            64,
            false,
        ),
        ("a 300-row window", &[(0, 300)], 300 + VERIFY_ROWS, 300 + VERIFY_ROWS, true),
        ("a window over a tile's edge", &[(20, 300)], 300 + VERIFY_ROWS, 300 + VERIFY_ROWS, true),
        ("a window past its first span", &[(4, 12), (75, 300)], 300 + VERIFY_ROWS, 300 + VERIFY_ROWS, true),
    ];
    // Every configuration where other tests sweep them, one per form at
    // Qwen3.6 35B's geometry.
    type Configs = fn(BackendName, Geometry) -> Vec<Vec<(&'static str, u64)>>;
    let geometries: [(&str, Geometry, u64, Configs); 5] = [
        ("grouped", GROUPED, 120, decode_configs),
        ("qwen35b", QWEN35B, 121, decode_forms),
        ("sliced", SLICED, 122, decode_configs),
        ("gemma sliding", GEMMA26_SLIDING, 123, decode_configs),
        ("gemma full", GEMMA26_FULL, 124, decode_configs),
    ];
    let mut failures = Vec::new();
    for device in seismic_native_tests::every_device() {
        for (name, geometry, seed, configs) in geometries {
            let row = geometry.kv * geometry.g * geometry.w();
            for (history, spans, store, slab_rows, slides) in histories {
                let slid = |launch: Vec<Row>, first: usize| match slides {
                    true => sliding_rows(launch, first),
                    false => launch,
                };
                let widest = Encoded::new(Case::new(
                    geometry,
                    store,
                    spans.len(),
                    &slid(verify_rows(spans, 0..VERIFY_ROWS), 0),
                    seed,
                ));
                let expected = widest.expected();
                for config in configs(device.backend(), geometry) {
                    let label = format!("{name} {history} {:?} {config:?}", device.backend());
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let kernel = decode_kernel(&device, geometry, &config);
                        // Each launch against the widest block's host model
                        // (its rows `rows`), its appended vectors among the
                        // widest block's; the planes and the bits it leaves.
                        let run = |encoded: &Encoded, label: &str, rows: std::ops::Range<usize>| {
                            let mut bound =
                                Bound::new_with_slab_rows(&device, encoded, slab_rows, false);
                            let gated = kernel
                                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                                .unwrap()
                                .value;
                            let block = (
                                expected.0[rows.start * row..rows.end * row].to_vec(),
                                expected.1.clone(),
                            );
                            check(label, &widest, &gated, &bound, &block);
                            let bits = bf16_values(&gated).iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                            (bound.planes(), bits)
                        };
                        let (planes, widest_bits) =
                            run(&widest, &format!("{label} width {VERIFY_ROWS}"), 0..VERIFY_ROWS);
                        let launches = verify_blocks()
                            .into_iter()
                            .map(|block| ("fresh", verify_rows(spans, block.clone()), block))
                            .chain([2, 5, VERIFY_ROWS].into_iter().flat_map(|width| {
                                [("own fresh", false), ("own stored", true)].map(|(form, own)| {
                                    let block = VERIFY_ROWS - width..VERIFY_ROWS;
                                    (form, cached_rows(spans, block.clone(), own), block)
                                })
                            }));
                        for (form, launch, block) in launches {
                            let mut case = Case::new(
                                geometry,
                                store,
                                spans.len(),
                                &slid(launch, block.start),
                                seed,
                            );
                            let rows = |values: &[f32]| {
                                let per = values.len() / VERIFY_ROWS;
                                values[block.start * per..block.end * per].to_vec()
                            };
                            case.query_gate = rows(&widest.case.query_gate);
                            case.key = rows(&widest.case.key);
                            case.value = rows(&widest.case.value);
                            let narrow = Encoded {
                                case,
                                planes: planes.clone(),
                            };
                            let (_, bits) = run(&narrow, &format!("{label} {form} rows {block:?}"), block.clone());
                            assert!(
                                bits == widest_bits[block.start * row..block.end * row],
                                "{label} {form} rows {block:?}: bits differ from the same rows at width {VERIFY_ROWS}"
                            );
                        }
                    }));
                    if outcome.is_err() {
                        failures.push(label);
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "failed: {failures:?}");
}

/// Nemotron 3.5 Bolt's draft attention: 2 kv heads of 16 query heads, 128
/// columns.
const BOLT_DRAFT: Geometry = Geometry {
    kv: 2,
    g: 16,
    p: 32,
    s: 64,
};

/// Per-head attention sinks over affine history: the portable bodies against
/// the host model, then every decode and prefill configuration of each
/// device against it, at the small geometries and at Bolt's draft geometry.
#[test]
fn sinks_decode_and_prefill_match_host_model() {
    let decode = Encoded::new(Case::new(GROUPED, 64, 2, &decode_rows(5), 81).with_sinks(82));
    check_host_model_against_portable_body("attention_decode_k8v4", &decode);
    let prefill =
        Encoded::new(Case::new(SMALL, 400, 2, &prefill_rows(20, 300), 83).with_sinks(84));
    check_host_model_against_portable_body("attention_prefill_k8v4", &prefill);
    let bolt_decode = Encoded::new(
        Case::new(BOLT_DRAFT, 1100, 2, &decode_rows(1000), 85).with_sinks(86),
    );
    let bolt_prefill = Encoded::new(
        Case::new(BOLT_DRAFT, 1200, 2, &prefill_rows(64, 1000), 87).with_sinks(88),
    );
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        for (geometry, encoded) in [(GROUPED, &decode), (BOLT_DRAFT, &bolt_decode)] {
            let expected = encoded.expected();
            for config in decode_configs(backend, geometry) {
                let kernel = decode_kernel_with_sinks(&device, geometry, &config, 1);
                let mut bound = Bound::new(&device, encoded);
                let gated = kernel
                    .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                    .unwrap()
                    .value;
                check(
                    &format!("{backend:?} sinks decode W={} {config:?}", geometry.w()),
                    encoded,
                    &gated,
                    &bound,
                    &expected,
                );
            }
        }
        for (geometry, encoded) in [(SMALL, &prefill), (BOLT_DRAFT, &bolt_prefill)] {
            let expected = encoded.expected();
            for config in prefill_configs(backend, geometry) {
                let kernel = prefill_kernel_with_sinks(&device, geometry, &config, 1);
                let mut bound = Bound::new(&device, encoded);
                let gated = kernel
                    .call(&bound.charges, prefill_args!(bound, encoded.case))
                    .unwrap()
                    .value;
                check(
                    &format!("{backend:?} sinks prefill W={} {config:?}", geometry.w()),
                    encoded,
                    &gated,
                    &bound,
                    &expected,
                );
            }
        }
    }
}

#[test]
fn decode_reads_and_writes_across_affine_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 32), (32, 48), (64, 80)],
            fresh: (0, 1),
            destination: 81,
            position: 80,
        },
        Row {
            spans: vec![(16, 32), (48, 64), (64, 80)],
            fresh: (1, 2),
            destination: 82,
            position: 80,
        },
    ];
    let encoded = Encoded::new(Case::new(GROUPED, 96, 3, &rows, 73));
    let expected = encoded.expected();
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let config = decode_configs(backend, GROUPED).into_iter().next().unwrap();
        let kernel = decode_kernel(&device, GROUPED, &config);
        for reused in [false, true] {
            let mut bound = Bound::new_with_slab_rows(&device, &encoded, 32, reused);
            let gated = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("{backend:?} affine slab decode reused={reused}"),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

/// Visible spans crossing slab edges (one span over the whole synthetic
/// history, several slabs deep), at every decode configuration: the entry
/// walks each slab's part of a span.
#[test]
fn decode_reads_spans_crossing_affine_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 200)],
            fresh: (0, 1),
            destination: 200,
            position: 200,
        },
        Row {
            spans: vec![(7, 150), (170, 199)],
            fresh: (1, 2),
            destination: 201,
            position: 199,
        },
    ];
    let encoded = Encoded::new(Case::new(GROUPED, 224, 2, &rows, 79));
    let expected = encoded.expected();
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        for config in decode_configs(backend, GROUPED) {
            let kernel = decode_kernel(&device, GROUPED, &config);
            // A reused middle slab puts consecutive slabs at unrelated
            // addresses.
            for reused in [false, true] {
                let mut bound = Bound::new_with_slab_rows(&device, &encoded, 32, reused);
                let gated = kernel
                    .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                    .unwrap()
                    .value;
                check(
                    &format!("{backend:?} affine crossing-span decode {config:?} reused={reused}"),
                    &encoded,
                    &gated,
                    &bound,
                    &expected,
                );
            }
        }
    }
}

/// A selected read's decode rows: many short scattered runs (the indexer's
/// Segments form, 4-key blocks with gaps), a run crossing a slab edge, empty
/// spans between and after them, more spans than a simdgroup's lanes, at
/// every decode configuration: the entry finds each partition's first span
/// and the row's key count without walking the table serially.
#[test]
fn decode_reads_scattered_selected_runs() {
    scattered_selected_runs(GROUPED, false);
}

/// A selected read at Flash Next's attention geometry (12 query heads a kv
/// head, 256 columns): its matrix decode slices the columns four ways, so
/// one team and two teams of slices each gather the runs' keys into tiles.
#[test]
fn decode_reads_scattered_selected_runs_in_column_slices() {
    scattered_selected_runs(SLICED, false);
}

/// Verify rows sharing a selected read (the same scattered runs, each row its
/// own fresh rows) at Flash Next's attention geometry: the matrix form walks
/// the rows' union once, its key tiles straddling runs across several rounds
/// of 32 spans.
#[test]
fn decode_reads_shared_scattered_selected_runs() {
    scattered_selected_runs(SLICED, true);
}

/// Rows reading scattered few-key runs (QSA's selected blocks) beside one
/// long run, and a second row mixing runs of other lengths, or (`shared`)
/// reading the first row's runs.
fn scattered_selected_runs(geometry: Geometry, shared: bool) {
    let mut scattered = (0..70).map(|block| (8 * block, 8 * block + 4)).collect::<Vec<_>>();
    scattered.extend([(560, 573), (0, 0), (0, 0), (0, 0)]);
    let mut mixed = vec![(3, 9), (0, 0), (30, 34)];
    mixed.extend((0..40).map(|block| (40 + 12 * block, 44 + 12 * block)));
    mixed.extend([(0, 0)].repeat(scattered.len() - mixed.len() - 1));
    mixed.push((540, 572));
    let rows = [
        Row {
            spans: scattered.clone(),
            fresh: (0, 1),
            destination: 573,
            position: 573,
        },
        Row {
            spans: if shared { scattered.clone() } else { mixed },
            fresh: if shared { (0, 2) } else { (1, 2) },
            destination: 574,
            position: if shared { 574 } else { 572 },
        },
    ];
    let spans = rows[0].spans.len();
    let encoded = Encoded::new(Case::new(geometry, 608, spans, &rows, 83));
    let expected = encoded.expected();
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        for config in decode_configs(backend, geometry) {
            let kernel = decode_kernel(&device, geometry, &config);
            let mut bound = Bound::new_with_slab_rows(&device, &encoded, 32, false);
            let gated = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("{backend:?} affine scattered-run decode g{} {config:?}", geometry.g),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

// 300 history rows are 10 key tiles: the split configurations split the first
// sequence's history spans over two partitions and merge them. One affine
// group per vector keeps the interpreter's prefill affordable; the Qwen
// geometry test covers eight groups.
fn prefill_case() -> Encoded {
    Encoded::new(Case::new(SMALL, 400, 2, &prefill_rows(20, 300), 23))
}

#[test]
fn prefill_host_model_matches_portable_body() {
    check_host_model_against_portable_body("attention_prefill_k8v4", &prefill_case());
}

#[test]
fn prefill_natives_match_host_model() {
    let encoded = prefill_case();
    for device in seismic_native_tests::every_device() {
        seismic_native_tests::progress(format_args!("prefill on {:?}", device.backend()));
        prefill_matches_portable_body_on(&device, &encoded);
    }
}

fn prefill_matches_portable_body_on(device: &Device, encoded: &Encoded) {
    let backend = device.backend();
    let expected = encoded.expected();
    for config in prefill_configs(backend, SMALL) {
        seismic_native_tests::progress(format_args!("small prefill {config:?}"));
        let kernel = prefill_kernel(device, SMALL, &config);
        let mut bound = Bound::new(device, encoded);
        let gated = kernel
            .call(&bound.charges, prefill_args!(bound, encoded.case))
            .unwrap()
            .value;
        check(
            &format!("{backend:?} small prefill {config:?}"),
            encoded,
            &gated,
            &bound,
            &expected,
        );
    }
}

#[test]
fn prefill_reads_and_writes_across_affine_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 32), (32, 48), (64, 80)],
            fresh: (0, 1),
            destination: 81,
            position: 80,
        },
        Row {
            spans: vec![(0, 32), (32, 48), (64, 80)],
            fresh: (0, 2),
            destination: 82,
            position: 81,
        },
        Row {
            spans: vec![(16, 32), (48, 64), (64, 80)],
            fresh: (0, 3),
            destination: 83,
            position: 82,
        },
    ];
    let encoded = Encoded::new(Case::new(GROUPED, 96, 3, &rows, 79));
    let expected = encoded.expected();
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let config = prefill_configs(backend, GROUPED)
            .into_iter()
            .next()
            .unwrap();
        let kernel = prefill_kernel(&device, GROUPED, &config);
        let mut bound = Bound::new_with_slab_rows(&device, &encoded, 32, true);
        let gated = kernel
            .call(&bound.charges, prefill_args!(bound, encoded.case))
            .unwrap()
            .value;
        check(
            &format!("{backend:?} affine slab prefill reused=true"),
            &encoded,
            &gated,
            &bound,
            &expected,
        );
    }
}

#[test]
fn qwen_geometry_decode_and_prefill_match_host_model() {
    for device in seismic_native_tests::every_device() {
        qwen_geometry_decode_and_prefill_match_host_model_on(&device);
    }
}

fn qwen_geometry_decode_and_prefill_match_host_model_on(device: &Device) {
    let backend = device.backend();
    for context in [256, 4096, 16384] {
        let encoded = Encoded::new(Case::new(
            QWEN,
            context + 128,
            2,
            &decode_rows(context as i32 - 40),
            5,
        ));
        let expected = encoded.expected();
        for config in decode_configs(backend, QWEN) {
            let kernel = decode_kernel(device, QWEN, &config);
            let mut bound = Bound::new(device, &encoded);
            let gated = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("{backend:?} decode context {context} {config:?}"),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
        for rows in [1, 8] {
            let encoded = Encoded::new(Case::new(
                QWEN,
                context + rows,
                1,
                &speculative_rows(rows, context as i32),
                13,
            ));
            let expected = encoded.expected();
            // The first configuration, and on Vulkan the first of the keywise
            // walk too.
            let configs = decode_configs(backend, QWEN);
            let keywise = configs
                .iter()
                .find(|config| config.contains(&("KEYWISE", 1)));
            for config in std::iter::once(&configs[0]).chain(keywise) {
                let kernel = decode_kernel(device, QWEN, config);
                let mut bound = Bound::new(device, &encoded);
                let gated = kernel
                    .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                    .unwrap()
                    .value;
                check(
                    &format!(
                        "{backend:?} speculative decode {rows} rows context {context} {config:?}"
                    ),
                    &encoded,
                    &gated,
                    &bound,
                    &expected,
                );
            }
        }
    }
    for (rows, history) in [(40, 300), (128, 1000), (64, 4096), (48, 16384)] {
        let encoded = Encoded::new(Case::new(
            QWEN,
            history as usize + 256,
            2,
            &prefill_rows(rows, history),
            7,
        ));
        let expected = encoded.expected();
        for config in prefill_configs(backend, QWEN) {
            let kernel = prefill_kernel(device, QWEN, &config);
            let mut bound = Bound::new(device, &encoded);
            let gated = kernel
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("{backend:?} prefill {rows} rows after {history} {config:?}"),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

/// Qwen3.6-35B-A3B attention: 2 kv heads of 8 query heads each.
const QWEN35B: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 32,
    s: 192,
};

/// Qwen3.5-122B-A10B attention: 2 kv heads of 16 query heads each.
const QWEN122B: Geometry = Geometry {
    kv: 2,
    g: 16,
    p: 32,
    s: 192,
};

/// Eight query heads per kv head over 4k of affine history: decode and a
/// prefill chunk.
#[test]
fn eight_query_group_decode_and_prefill_at_4k_match_host_model() {
    large_group_decode_and_prefill_at_4k_match_host_model(QWEN35B);
}

/// Sixteen query heads per kv head over 4k of affine history: decode and a
/// prefill chunk.
#[test]
fn sixteen_query_group_decode_and_prefill_at_4k_match_host_model() {
    large_group_decode_and_prefill_at_4k_match_host_model(QWEN122B);
}

/// 512-column heads (Gemma 4 full layers: 4 kv heads of 8, 64 rotated pairs):
/// decode and a prefill chunk over 1k of affine history, on the backends
/// whose declarations take them (the others refuse by `where`).
#[test]
fn wide_head_decode_and_prefill_match_host_model() {
    let geometry = Geometry {
        kv: 2,
        g: 8,
        p: 64,
        s: 384,
    };
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let context = 1024;
        let decode = Encoded::new(Case::new(
            geometry,
            context + 128,
            2,
            &decode_rows(context as i32 - 40),
            5,
        ));
        let prefill = Encoded::new(Case::new(
            geometry,
            context + 256,
            2,
            &prefill_rows(40, context as i32),
            7,
        ));
        for (encoded, configs, is_decode) in [
            (&decode, decode_configs(backend, geometry), true),
            (&prefill, prefill_configs(backend, geometry), false),
        ] {
            let expected = encoded.expected();
            for config in configs {
                let specialization = specialization_on(&device, geometry, &config);
                let label = format!(
                    "{backend:?} wide {} {config:?}",
                    if is_decode { "decode" } else { "prefill" }
                );
                let mut bound = Bound::new(&device, encoded);
                let result = if is_decode {
                    declared::prepared(
                        &device,
                        &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
                        &specialization,
                    )
                    .map(|kernel| {
                        kernel
                            .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                            .unwrap()
                            .value
                    })
                } else {
                    declared::prepared(
                        &device,
                        &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
                        &prefill_specialization(&device, geometry, &config),
                    )
                    .map(|kernel| {
                        kernel
                            .call(&bound.charges, prefill_args!(bound, encoded.case))
                            .unwrap()
                            .value
                    })
                };
                match result {
                    Ok(gated) => check(&label, encoded, &gated, &bound, &expected),
                    Err(error) => {
                        let error = error.to_string();
                        assert!(
                            error.contains("violates the native `where` condition")
                                && matches!(backend, BackendName::Cuda | BackendName::Vulkan),
                            "{label}: {error}"
                        );
                        eprintln!("{label}: rejected by the declaration's `where`");
                    }
                }
            }
        }
    }
}

fn large_group_decode_and_prefill_at_4k_match_host_model(geometry: Geometry) {
    let group = geometry.g;
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let context = 4096;
        let encoded = Encoded::new(Case::new(
            geometry,
            context + 128,
            2,
            &decode_rows(context as i32 - 40),
            5,
        ));
        let expected = encoded.expected();
        for config in decode_configs(backend, geometry) {
            let kernel = decode_kernel(&device, geometry, &config);
            let mut bound = Bound::new(&device, &encoded);
            let gated = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("{backend:?} group-{group} decode context {context} {config:?}"),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
        let encoded = Encoded::new(Case::new(
            geometry,
            context + 256,
            2,
            &prefill_rows(64, context as i32),
            7,
        ));
        let expected = encoded.expected();
        for config in prefill_configs(backend, geometry) {
            let kernel = prefill_kernel(&device, geometry, &config);
            let mut bound = Bound::new(&device, &encoded);
            let gated = kernel
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("{backend:?} group-{group} prefill 64 rows after {context} {config:?}"),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

/// MiniCPM5-2B's attention: 2 kv heads of 8 query heads, W = 128, full
/// rotation.
const MINICPM5: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 64,
    s: 0,
};

#[test]
fn metal_packed_four_minicpm5_matches_host_model() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = MINICPM5;
    let context = 4096;
    let encoded = Encoded::new(Case::new(
        geometry,
        context + 128,
        2,
        &decode_rows(context as i32 - 40),
        5,
    ));
    let expected = encoded.expected();
    for keys in [16, 32] {
        let config = [
            ("SPAN", 32),
            ("PARTS", 16),
            ("SIMDS", 4),
            ("SLICES", 1),
            ("MATRIX", 1),
            ("KEYS", keys),
            ("TOKENS", 4),
        ];
        let kernel = decode_kernel(&device, geometry, &config);
        let mut bound = Bound::new(&device, &encoded);
        let gated = kernel
            .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
            .unwrap()
            .value;
        check(
            &format!("Metal packed-four MiniCPM5 decode KEYS={keys}"),
            &encoded,
            &gated,
            &bound,
            &expected,
        );
    }
}

#[test]
fn metal_packed_four_qwen35b_matches_host_model() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = QWEN35B;
    let context = 4096;
    for (label, rows) in [
        (
            "M2",
            decode_rows(context as i32 - 40)
                .into_iter()
                .take(2)
                .collect(),
        ),
        ("M4", decode_rows(context as i32 - 40)),
        ("M8", prefill_rows(8, context as i32)),
    ] {
        let encoded = Encoded::new(Case::new(geometry, context + 128, 2, &rows, 5));
        let expected = encoded.expected();
        // W = 256 packs one token per simdgroup; 16-key K and V tiles fit.
        for keys in [8, 16] {
            let config = [
                ("SPAN", 32),
                ("PARTS", 16),
                ("SIMDS", 4),
                ("SLICES", 1),
                ("MATRIX", 1),
                ("KEYS", keys),
                ("TOKENS", 4),
            ];
            let kernel = decode_kernel(&device, geometry, &config);
            let mut bound = Bound::new(&device, &encoded);
            let gated = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("Metal packed-four Qwen35B {label} KEYS={keys}"),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

#[test]
fn metal_qwen35b_single_row_matrix_slices_match_host_model() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = QWEN35B;
    for context in [256, 4096] {
        let rows = decode_rows(context as i32 - 40)
            .into_iter()
            .take(1)
            .collect::<Vec<_>>();
        let encoded = Encoded::new(Case::new(geometry, context + 128, 2, &rows, 5));
        let expected = encoded.expected();
        let config = [
            ("SPAN", 64),
            ("PARTS", 64),
            ("SIMDS", 2),
            ("SLICES", 1),
            ("MATRIX", 1),
            ("KEYS", 8),
            ("TOKENS", 1),
        ];
        let kernel = decode_kernel(&device, geometry, &config);
        let mut bound = Bound::new(&device, &encoded);
        let gated = kernel
            .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
            .unwrap()
            .value;
        check(
            &format!("Metal Qwen35B M1 matrix slices context={context}"),
            &encoded,
            &gated,
            &bound,
            &expected,
        );
    }
}

#[test]
fn metal_packed_four_qwen35b_long_context_matches_host_model() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = QWEN35B;
    let context = 65_536;
    let rows = decode_rows(context as i32 - 40);
    let encoded = Encoded::new(Case::new(geometry, context + 128, 2, &rows, 5));
    let expected = encoded.expected();
    let config = [
        ("SPAN", 32),
        ("PARTS", 64),
        ("SIMDS", 4),
        ("SLICES", 1),
        ("MATRIX", 1),
        ("KEYS", 16),
        ("TOKENS", 4),
    ];
    let kernel = decode_kernel(&device, geometry, &config);
    let mut bound = Bound::new(&device, &encoded);
    let gated = kernel
        .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
        .unwrap()
        .value;
    check(
        "Metal packed-four Qwen35B M4 65k P64",
        &encoded,
        &gated,
        &bound,
        &expected,
    );
}

#[test]
fn metal_packed_four_padded_heads_match_host_model() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
    else {
        return;
    };
    for (group, keys) in [(1, 8), (3, 32), (4, 32), (6, 8), (8, 8)] {
        let geometry = Geometry {
            kv: 4,
            g: group,
            p: 32,
            s: 192,
        };
        for count in [1, 3, 5] {
            let context = 4096;
            let rows = (0..count)
                .map(|j| Row {
                    spans: vec![(0, context as i32 - 1)],
                    fresh: (0, j + 1),
                    destination: context as i32 - 1 + j,
                    position: context as i32 - 1 + j,
                })
                .collect::<Vec<_>>();
            let encoded = Encoded::new(Case::new(geometry, context + 64, 1, &rows, 3));
            let expected = encoded.expected();
            let config = [
                ("SPAN", 128),
                ("PARTS", 8),
                ("SIMDS", 4),
                ("SLICES", 1),
                ("MATRIX", 1),
                ("KEYS", keys),
                ("TOKENS", 4),
            ];
            let kernel = decode_kernel(&device, geometry, &config);
            let mut bound = Bound::new(&device, &encoded);
            let gated = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("packed padded G{group} M{count}"),
                &encoded,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

/// Gemma 4 26B-A4B's sliding layers: 8 kv heads of 2 query heads, W = 256.
const GEMMA26_SLIDING: Geometry = Geometry {
    kv: 8,
    g: 2,
    p: 128,
    s: 0,
};

/// Gemma 4 26B-A4B's full-attention layers: 2 kv heads of 8 query heads,
/// W = 512.
const GEMMA26_FULL: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 256,
    s: 0,
};

/// Gemma 4 E4B's full-attention layers: 2 kv heads of 4 query heads,
/// W = 512.
const GEMMA_E4B_FULL: Geometry = Geometry {
    kv: 2,
    g: 4,
    p: 256,
    s: 0,
};

/// The incident's head geometry and four controlled configurations, using
/// synthetic Qwen-style inputs. This checks geometry coverage; it does not
/// reproduce or explain the historical Gemma output corruption.
#[test]
fn gemma_head_geometry_matches_synthetic_reference() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = Geometry {
        kv: 2,
        g: 8,
        p: 256,
        s: 0,
    };
    let rows = [Row {
        spans: vec![(3, 137), (149, 251)],
        fresh: (0, 1),
        destination: 256,
        position: 251,
    }];
    let encoded = Encoded::new(Case::new(geometry, 272, 2, &rows, 73));
    let expected = encoded.expected();
    for (simds, slices) in [(8, 4), (8, 8), (4, 4)] {
        let configuration = [
            ("PARTS", 16),
            ("SPAN", 32),
            ("SIMDS", simds),
            ("SLICES", slices),
            ("MATRIX", 0),
            ("KEYS", 16),
            ("TOKENS", 1),
        ];
        let kernel = decode_kernel(&device, geometry, &configuration);
        let mut bound = Bound::new(&device, &encoded);
        let output = kernel
            .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
            .unwrap()
            .value;
        check(
            &format!("Gemma G8 {configuration:?}"),
            &encoded,
            &output,
            &bound,
            &expected,
        );
    }
}

#[test]
#[ignore = "manual reference-preparation diagnostic: currently takes minutes in initialization-region construction"]
fn gemma_g8_tuning_uses_portable_reference() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = Geometry {
        kv: 2,
        g: 8,
        p: 256,
        s: 0,
    };
    let rows = [Row {
        spans: vec![(3, 17), (19, 25)],
        fresh: (0, 1),
        destination: 26,
        position: 25,
    }];
    let encoded = Encoded::new(Case::new(geometry, 32, 2, &rows, 73));
    let mut bound = Bound::new(&device, &encoded);
    let mut pristine = [
        &bound.key_codes,
        &bound.key_coefficients,
        &bound.value_codes,
        &bound.value_coefficients,
    ]
    .into_iter()
    .map(|tensor| (tensor.clone(), tensor.read_to_host().unwrap()))
    .collect::<Vec<_>>();
    let initialize: seismic::TuningInitializer<'_> = Box::new(move || {
        for (tensor, bytes) in &mut pristine {
            tensor.write_from_host(bytes)?;
        }
        Ok(())
    });
    let result = attention_decode_k8v4::native_tune_with(
        &bound.charges,
        attention_decode_k8v4::Elements { A: Element::bf16() },
        &specialization_on(&device, geometry, &[]),
        vec![seismic::TuningPoint {
            label: "gemma-g8".into(),
            weight: 1.,
            class: None,
            cost: 1.0,
            workload: seismic::WorkloadRotation::All,
            rotation: vec![args!(attention_decode_k8v4, bound, encoded.case)],
            initialize: Some(initialize),
            written: Default::default(),
        }],
        tuning_requirement(1.),
        seismic::Strategy::Search(seismic::SearchPlan {
            allowance: std::time::Duration::from_secs(600),

            settings: seismic::SearchSettings { error_rate: 0.05 },
            min_sample_seconds: 0.0002,
            start: vec![
                [
                    ("PARTS".into(), 16),
                    ("SIMDS".into(), 8),
                    ("SLICES".into(), 4),
                    ("SPAN".into(), 32),
                ]
                .into(),
            ],
        }),
    );
    eprintln!("Gemma portable-reference tuning: {result:?}");
    assert!(result.is_ok());
}

/// Actual Gemma form from the incident cache: ungated, normalized values,
/// BF16, KV2/G8/P256. Compare the incident choices on short and long history.
#[test]
#[ignore = "manual diagnostic: the historical Metal configuration is numerically defective without shader instrumentation"]
fn gemma_form_decode_configurations_agree() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = Geometry {
        kv: 2,
        g: 8,
        p: 256,
        s: 0,
    };
    let mut failures = 0;
    for history in [0, 1, 31, 32, 127, 256, 2048] {
        let rows = [Row {
            spans: vec![(0, history)],
            fresh: (0, 1),
            destination: history,
            position: history,
        }];
        let encoded = Encoded::new(Case::new(geometry, history as usize + 1, 1, &rows, 73));
        let mut baseline: Option<(Vec<f32>, Vec<Vec<u8>>)> = None;
        for (simds, slices) in [(4, 4), (8, 4), (8, 8)] {
            let mut bound = Bound::new(&device, &encoded);
            let w = geometry.w();
            let query: Vec<_> = encoded
                .case
                .query_gate
                .chunks_exact(2 * w)
                .flat_map(|head| head[..w].iter().copied())
                .collect();
            bound.query = bf16_tensor(&device, &[1, geometry.kv * geometry.g, w], &query);
            bound.value_norm = f32_tensor(&device, &[1, w], &vec![1.; w]);
            bound.components = i32_tensor(&device, &[geometry.p], &vec![0; geometry.p]);
            let spec = specialization_on(
                &device,
                geometry,
                &[
                    ("PARTS", 16),
                    ("SPAN", 32),
                    ("SIMDS", simds),
                    ("SLICES", slices),
                ],
            )
            .with_static("I", 0)
            .with_static("NV", 1);
            let kernel = declared::prepared(
                &device,
                &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
                &spec,
            )
            .unwrap();
            let out = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            let actual = bf16_values(&out);
            eprintln!(
                "Gemma history={history} SIMDS={simds} SLICES={slices}: first {:?}",
                &actual[..4]
            );
            let state = [
                &bound.key_codes,
                &bound.key_coefficients,
                &bound.value_codes,
                &bound.value_coefficients,
            ]
            .into_iter()
            .map(|t| t.read_to_host().unwrap())
            .collect::<Vec<_>>();
            if let Some((reference, expected_state)) = &baseline {
                assert_eq!(
                    &state, expected_state,
                    "history {history} simds {simds} slices {slices}: writable state"
                );
                let mut worst = 0f32;
                let mut required_scale = 0f32;
                for (i, (&a, &r)) in actual.iter().zip(reference).enumerate() {
                    worst = worst.max((a - r).abs());
                    required_scale = required_scale.max((a - r).abs() / (0.01 + 0.01 * r.abs()));
                    if !(a.is_finite() && (a - r).abs() <= 0.01 + 0.01 * r.abs()) {
                        failures += 1;
                        if i == 0 {
                            eprintln!(
                                "FAIL history {history} simds {simds} slices {slices}: {a} != {r}"
                            );
                        }
                    }
                }
                eprintln!(
                    "Gemma history={history} SIMDS={simds} SLICES={slices}: max_abs={worst} required_scale={required_scale}"
                );
            } else {
                baseline = Some((actual, state));
            }
        }
    }
    assert_eq!(failures, 0, "Gemma output elements outside bounded policy");
}

/// What these tests hold a tuned configuration to against its default:
/// `scale` times 8 rounding steps of the `bf16` activations, the engine's
/// standard α.
fn tuning_requirement(scale: f64) -> seismic::NumericalRequirement {
    seismic::NumericalRequirement::FidelityMargin {
        margin_bits: seismic::MARGIN_BITS - scale.log2(),
        activation: Some(seismic::DType::BF16),
        weight_noise: None,
    }
}

/// A single fresh key has a simple independent result: its normalized value as
/// history holds it, repeated for every query head. This catches the actual Gemma form defect
/// without assuming the default native implementation is mathematically correct.
#[test]
fn gemma_tuner_rejects_corrupted_fresh_only_attention() {
    for scale in [0.25, 1., 4.] {
        gemma_fresh_only_with_scale(scale);
    }
}

fn gemma_fresh_only_with_scale(scale: f64) {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = Geometry {
        kv: 2,
        g: 8,
        p: 256,
        s: 0,
    };
    let w = geometry.w();
    let rows = [Row {
        spans: vec![(0, 0)],
        fresh: (0, 1),
        destination: 0,
        position: 0,
    }];
    let encoded = Encoded::new(Case::new(geometry, 1, 1, &rows, 73));
    let mut bound = Bound::new(&device, &encoded);
    let query: Vec<_> = encoded
        .case
        .query_gate
        .chunks_exact(2 * w)
        .flat_map(|head| head[..w].iter().copied())
        .collect();
    bound.query = bf16_tensor(&device, &[1, geometry.kv * geometry.g, w], &query);
    bound.value_norm = f32_tensor(&device, &[1, w], &vec![1.; w]);
    bound.components = i32_tensor(&device, &[geometry.p], &vec![0; geometry.p]);
    // The partition is pinned; the slicing forms are surveyed over all their
    // declared values, among them the historical Gemma form (SIMDS 8, SLICES 4).
    let spec = specialization_on(&device, geometry, &[("PARTS", 16), ("SPAN", 32)])
        .with_static("I", 0)
        .with_static("NV", 1);
    let mut pristine = [
        &bound.key_codes,
        &bound.key_coefficients,
        &bound.value_codes,
        &bound.value_coefficients,
    ]
    .into_iter()
    .map(|tensor| (tensor.clone(), tensor.read_to_host().unwrap()))
    .collect::<Vec<_>>();
    let result = attention_decode_k8v4::native_tune_with(
        &bound.charges,
        attention_decode_k8v4::Elements { A: Element::bf16() },
        &spec,
        vec![seismic::TuningPoint {
            label: "gemma-fresh-only".into(),
            weight: 1.,
            class: None,
            cost: 1.0,
            workload: seismic::WorkloadRotation::All,
            rotation: vec![args!(attention_decode_k8v4, bound, encoded.case)],
            initialize: Some(Box::new(move || {
                for (tensor, bytes) in &mut pristine {
                    tensor.write_from_host(bytes)?;
                }
                Ok(())
            })),
            written: Default::default(),
        }],
        tuning_requirement(scale),
        seismic::Strategy::Survey(seismic::SurveyPlan {
            samples: 2,
            min_sample_seconds: 0.0002,
            domains: Default::default(),
        }),
    )
    .unwrap();
    let mut expected = Vec::new();
    for value in encoded.case.value.chunks_exact(w) {
        let squares = value.iter().map(|v| v * v).sum::<f32>();
        let inverse = 1. / (squares / w as f32 + encoded.case.epsilon).sqrt();
        let value = held(
            &value.iter().map(|v| bf16(v * inverse)).collect::<Vec<_>>(),
            VALUE_BITS,
        );
        for _ in 0..geometry.g {
            expected.extend(value.iter().map(|v| bf16(*v)));
        }
    }
    let seismic::TuningMethod::Survey { record, .. } = &result.method else {
        panic!("expected survey method, got {:?}", result.method);
    };
    let surveyed = &record.points[0].work;
    // A survey measures and times every distinct work at each point; the ones
    // its requirement admits are the ones a search could serve.
    let verdict = |work: &seismic::SurveyedWork| {
        work.observation.map_or(Ok(()), |observation| {
            seismic::admit(&result.observations[observation], &result.requirement)
        })
    };
    let admitted = |work: &seismic::SurveyedWork| {
        matches!(work.outcome, seismic::WorkOutcome::Measured(_)) && verdict(work).is_ok()
    };
    for work in surveyed {
        if admitted(work) {
            let kernel = declared::prepared(
                &device,
                &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
                &work.configuration.specialization(),
            )
            .unwrap();
            let actual = bf16_values(
                &kernel
                    .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                    .unwrap()
                    .value,
            );
            for (index, (&a, &r)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    a.is_finite() && (a - r).abs() <= 0.01 + 0.01 * r.abs(),
                    "admitted {:?} element {index}: {a} vs independent {r}",
                    work.configuration.params
                );
            }
        }
    }
    let historical = surveyed
        .iter()
        .find(|w| w.configuration.params["SIMDS"] == 8 && w.configuration.params["SLICES"] == 4)
        .unwrap();
    eprintln!(
        "Historical Gemma configuration at precision scale {scale}: {:?}, {:?}",
        historical.outcome,
        verdict(historical)
    );
    assert!(surveyed.iter().any(admitted));
}

/// The target's ordered append and prepared-cache visibility preserve the
/// serial computation across scalar and packed matrix forms.
#[test]
fn prepared_causal_verification_matches_committed_prefix() {
    let geometry = Geometry {
        kv: 1,
        g: 1,
        p: 0,
        s: 64,
    };
    let mut batch = Case::new(
        geometry,
        4,
        1,
        &[
            Row {
                spans: vec![],
                fresh: (0, 1),
                destination: 0,
                position: 0,
            },
            Row {
                spans: vec![],
                fresh: (0, 2),
                destination: 1,
                position: 1,
            },
        ],
        721,
    );
    // Equal attention scores isolate value-codec semantics from reductions,
    // RoPE, query/key normalization and softmax ordering.
    batch.query_gate.fill(0.0);
    batch.key.fill(0.0);
    let mut serial = batch.clone();
    serial.visible[2..4].copy_from_slice(&[0, 1]);
    serial.fresh[2..4].copy_from_slice(&[1, 2]);
    serial.history_key[..64].fill(0.0);
    serial.history_value[..64].copy_from_slice(&batch.value[..64]);
    // The committed prefix is immutable in this second launch.
    serial.destinations[0] = -1;
    let batch = Encoded::new(batch);
    let serial = Encoded::new(serial);
    for device in seismic_native_tests::every_device() {
        for config in decode_configs(device.backend(), geometry) {
            let kernel = decode_kernel(&device, geometry, &config);
            let run = |encoded: &Encoded| {
                let mut bound = Bound::new(&device, encoded);
                let result = kernel
                    .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                    .unwrap()
                    .value;
                bf16_values(&result)
            };
            let batched = run(&batch);
            let committed = run(&serial);
            // A separate preparation makes every destination available before
            // attention. Redirect only the prior fresh row through the cache;
            // the query's own row stays fresh, read as its encoding as the
            // serial launch reads it.
            let mut prepared = Bound::new(&device, &batch);
            let append = declared::prepared(
                &device,
                &attention_append_k8v4::native_entry_with(attention_append_k8v4::Elements { A: Element::bf16() }),
                &append_specialization(&specialization_on(&device, geometry, &[])),
            )
            .unwrap();
            append
                .call(&prepared.charges, args!(attention_append_k8v4, prepared, batch.case))
                .unwrap();
            let mut cached_view = Bound::new(&device, &serial);
            std::mem::swap(&mut cached_view.key_codes, &mut prepared.key_codes);
            std::mem::swap(
                &mut cached_view.key_coefficients,
                &mut prepared.key_coefficients,
            );
            std::mem::swap(&mut cached_view.value_codes, &mut prepared.value_codes);
            std::mem::swap(
                &mut cached_view.value_coefficients,
                &mut prepared.value_coefficients,
            );
            let normalized = bf16_values(
                &kernel
                    .call(&cached_view.charges, args!(attention_decode_k8v4, cached_view, serial.case))
                    .unwrap()
                    .value,
            );
            assert_eq!(
                &normalized[64..128],
                &committed[64..128],
                "prepared cache view must preserve the serial semantics"
            );
            eprintln!("prepared-cache prior + fresh self matches committed prefix exactly");
            let max = batched[64..128]
                .iter()
                .zip(&committed[64..128])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("same-prefix affine boundary {config:?} max_abs={max}");
        }
    }
}

/// The ordered phase uses exactly the same normalization, rotary preparation,
/// narrow rounding and codec as serial fused append, including absent rows.
#[test]
fn ordered_append_matches_fused_codec() {
    for device in seismic_native_tests::every_device() {
        for geometry in [
            GROUPED,
            QWEN,
            Geometry {
                kv: 1,
                g: 1,
                p: 128,
                s: 256,
            },
        ] {
            let encoded = Encoded::new(Case::new(geometry, 64, 2, &decode_rows(16), 731));
            let config = decode_configs(device.backend(), geometry).remove(0);
            let decode = decode_kernel(&device, geometry, &config);
            let append = declared::prepared(
                &device,
                &attention_append_k8v4::native_entry_with(attention_append_k8v4::Elements { A: Element::bf16() }),
                &append_specialization(&specialization_on(&device, geometry, &[])),
            )
            .unwrap();
            let mut fused = Bound::new(&device, &encoded);
            let mut ordered = Bound::new(&device, &encoded);
            decode
                .call(&fused.charges, args!(attention_decode_k8v4, fused, encoded.case))
                .unwrap();
            append
                .call(&ordered.charges, args!(attention_append_k8v4, ordered, encoded.case))
                .unwrap();
            assert_eq!(
                ordered.planes(),
                fused.planes(),
                "{:?} ordered publication differs from fused codec",
                device.backend()
            );
        }
    }
}

/// With one visible key, attention returns its normalized value as history
/// holds it. Fully
/// rotary 512-column scalar heads exposed native BF16 casts producing F16
/// bits (1.0 became 0.0078125), hidden by comparison to the native default.
#[test]
fn metal_gemma_fresh_scalar_preserves_bf16_values() {
    let Some(device) = metal_device() else {
        return;
    };
    let geometry = Geometry {
        kv: 2,
        g: 4,
        p: 256,
        s: 0,
    };
    let w = geometry.w();
    let rows = [Row {
        spans: vec![(0, 0)],
        fresh: (0, 1),
        destination: 0,
        position: 0,
    }];
    for constant in [true, false] {
        let mut encoded = Encoded::new(Case::new(geometry, 1, 1, &rows, 73));
        if constant {
            encoded.case.value.fill(1.0);
        }
        let expected: Vec<_> = encoded
            .case
            .value
            .chunks_exact(w)
            .flat_map(|value| {
                let squares = value.iter().map(|v| v * v).sum::<f32>();
                let inverse = 1.0 / (squares / w as f32 + encoded.case.epsilon).sqrt();
                let value = held(
                    &value.iter().map(|v| bf16(v * inverse)).collect::<Vec<_>>(),
                    VALUE_BITS,
                );
                (0..geometry.g).flat_map(move |_| value.clone().into_iter().map(bf16))
            })
            .collect();
        let mut bound = Bound::new(&device, &encoded);
        let query: Vec<_> = encoded
            .case
            .query_gate
            .chunks_exact(2 * w)
            .flat_map(|head| head[..w].iter().copied())
            .collect();
        bound.query = bf16_tensor(&device, &[1, geometry.kv * geometry.g, w], &query);
        bound.value_norm = f32_tensor(&device, &[1, w], &vec![1.0; w]);
        bound.components = i32_tensor(&device, &[geometry.p], &vec![0; geometry.p]);
        let spec = specialization_on(
            &device,
            geometry,
            &[
                ("PARTS", 16),
                ("SPAN", 32),
                ("SIMDS", 4),
                ("SLICES", 2),
                ("MATRIX", 0),
                ("KEYS", 16),
                ("TOKENS", 1),
            ],
        )
        .with_static("I", 0)
        .with_static("NV", 1);
        let kernel = declared::prepared(
            &device,
            &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
            &spec,
        )
        .unwrap();
        let actual = bf16_values(
            &kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value,
        );
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 0.01 + 0.01 * expected.abs(),
                "constant={constant} column={index}: {actual} != {expected}"
            );
        }
    }
}

fn append_specialization(specialization: &NativeSpecialization) -> NativeSpecialization {
    specialization
        .statics()
        .iter()
        .filter(|(name, _)| !matches!(name.as_str(), "G" | "I" | "U" | "SK" | "NQ" | "RO"))
        .fold(NativeSpecialization::new(), |spec, (name, value)| {
            spec.with_static(name, *value)
        })
}

/// Constituent codec audit: no normalization/rotary error can mask packed
/// codes or affine coefficients, and one visible key returns its value.
#[test]
fn codec_group32_storage_and_single_history_value_match_independent_recipe() {
    for device in seismic_native_tests::every_device() {
        let geometry = Geometry {
            kv: 1,
            g: 16,
            p: 0,
            s: 512,
        };
        let w = geometry.w();
        let rows = [Row {
            spans: vec![(0, 1)],
            fresh: (0, 0),
            destination: 0,
            position: 1,
        }];
        let mut encoded = Encoded::new(Case::new(geometry, 1, 1, &rows, 734));
        let values: Vec<_> = (0..w)
            .map(|i| {
                bf16(match (i / 32) % 4 {
                    0 => -1.5,
                    1 => -2.0 + (i % 32) as f32 * 0.125,
                    2 => {
                        if i % 32 == 31 {
                            8.0
                        } else {
                            ((i % 5) as f32 - 2.0) * 0.015625
                        }
                    }
                    _ => 0.000001 * (1 + i % 32) as f32,
                })
            })
            .collect();
        encoded.case.key = values.iter().rev().copied().collect();
        encoded.case.value = values.clone();
        let mut bound = Bound::new(&device, &encoded);
        bound.key_norm = f32_tensor(&device, &[0, w], &[]);
        bound.query_norm = f32_tensor(&device, &[0, w], &[]);
        let base = specialization_on(&device, geometry, &[])
            .with_static("NQ", 0)
            .with_static("N", 0)
            .with_static("I", 0);
        let append = declared::prepared(
            &device,
            &attention_append_k8v4::native_entry_with(attention_append_k8v4::Elements { A: Element::bf16() }),
            &append_specialization(&base),
        )
        .unwrap();
        append
            .call(&bound.charges, args!(attention_append_k8v4, bound, encoded.case))
            .unwrap();
        let actual = bound.planes();
        let (key_codes, key_coefficients) = encode(&encoded.case.key, 8);
        let (value_codes, value_coefficients) = encode(&values, 4);
        assert_eq!(
            actual,
            Planes {
                key_codes,
                key_coefficients,
                value_codes: value_codes.clone(),
                value_coefficients: value_coefficients.clone()
            },
            "{:?}: packed codec differs from independent group32 recipe",
            device.backend()
        );
        let decoded = decode(&value_codes, &value_coefficients, 4, w);
        bound.query = bf16_tensor(&device, &[1, geometry.g, w], &vec![0.0; geometry.g * w]);
        bound.key = bf16_tensor(&device, &[0, 1, w], &[]);
        bound.value = bf16_tensor(&device, &[0, 1, w], &[]);
        bound.destinations = i32_tensor(&device, &[1], &[-1]);
        let config = decode_configs(device.backend(), geometry).remove(0);
        let spec = specialization_on(&device, geometry, &config)
            .with_static("NQ", 0)
            .with_static("N", 0)
            .with_static("I", 0)
            .with_static("F", 0);
        let kernel = declared::prepared(
            &device,
            &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
            &spec,
        )
        .unwrap();
        let attended = bf16_values(
            &kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value,
        );
        let mut maximum = 0.0f32;
        for (i, value) in attended.iter().enumerate() {
            let expected = bf16(decoded[i % w]);
            maximum = maximum.max((value - expected).abs());
            assert_eq!(
                *value,
                expected,
                "{:?}: one-history value head {} column {}",
                device.backend(),
                i / w,
                i % w
            );
        }
        let mse = values
            .iter()
            .zip(&decoded)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / w as f32;
        eprintln!(
            "{:?} exact affine codes/coefficients; one-history max error {maximum}; constituent V4 RMS {}",
            device.backend(),
            mse.sqrt()
        );
    }
}

/// Actual Gemma raw projections, with a separately produced same-input
/// normalization/rotary reference. Kept opt-in because the model fixture is
/// an independent campaign artifact, not a kernel package dependency.
#[test]
#[ignore = "requires MAGNITUDE_GEMMA_PUBLICATION_FIXTURE independent model artifact"]
fn actual_gemma_dense_and_affine_publication_share_prepared_values() {
    let path = std::env::var("MAGNITUDE_GEMMA_PUBLICATION_FIXTURE")
        .expect("explicit independent fixture path");
    let bytes = std::fs::read(path).unwrap();
    let mut cursor = 0;
    let word = |cursor: &mut usize| {
        let value = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        value
    };
    let floats = |cursor: &mut usize, count: usize| {
        let values = bytes[*cursor..*cursor + count * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        *cursor += count * 4;
        values
    };
    let cases = word(&mut cursor);
    let mut publications_match = true;
    assert!(
        cases >= 2,
        "owned sliding and full source fixtures required"
    );
    for _ in 0..cases {
        let (m, kv, w, p, layer) = (
            word(&mut cursor) as usize,
            word(&mut cursor) as usize,
            word(&mut cursor) as usize,
            word(&mut cursor) as usize,
            word(&mut cursor),
        );
        let epsilon = f32::from_bits(word(&mut cursor));
        let norm = floats(&mut cursor, w);
        let frequencies = floats(&mut cursor, p);
        let raw_key = floats(&mut cursor, m * kv * w);
        let raw_value = floats(&mut cursor, m * kv * w);
        let expected_key = floats(&mut cursor, m * kv * w);
        let expected_value = floats(&mut cursor, m * kv * w);
        let geometry = Geometry {
            kv,
            g: 1,
            p,
            s: w - 2 * p,
        };
        let rows = (0..m)
            .map(|i| Row {
                spans: vec![],
                fresh: (0, 0),
                destination: i as i32,
                position: i as i32,
            })
            .collect::<Vec<_>>();
        for device in seismic_native_tests::every_device() {
            let mut case = Case::new(geometry, m, 1, &rows, 8107);
            case.key = raw_key.clone();
            case.value = raw_value.clone();
            case.key_norm = norm.clone();
            case.components = vec![0; p];
            case.frequencies = frequencies.clone();
            case.epsilon = epsilon;
            let encoded = Encoded::new(case);
            let mut bound = Bound::new(&device, &encoded);
            bound.value_norm = f32_tensor(&device, &[1, w], &vec![1.0; w]);
            let specialization = append_specialization(
                &specialization_on(&device, geometry, &[]).with_static("NV", 1),
            );
            let dense_slabs = crate::common::slab_tensor(
                &device,
                m as u64,
                m as u64,
                &vec![
                    SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![kv as u64, w as u64],
                    },
                    SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![kv as u64, w as u64],
                    },
                ]);
            dense_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
            let mut dense_key = dense_slabs.logical_region(0).unwrap();
            let mut dense_value = dense_slabs.logical_region(1).unwrap();
            let dense = declared::prepared(
                &device,
                &magnitude_kernels::attention_append_dense::native_entry_with(magnitude_kernels::attention_append_dense::Elements { A: Element::bf16() }),
                &dense_specialization(&specialization),
            )
            .unwrap();
            dense
                .call(&bound.charges, magnitude_kernels::attention_append_dense::Args {
                    key: &bound.key,
                    value: &bound.value,
                    key_norm: &bound.key_norm,
                    value_norm: &bound.value_norm,
                    rotary_components: &bound.components,
                    rotary_frequencies: &bound.frequencies,
                    rotary_amplitudes: &bound.amplitudes,
                    coordinates: &bound.coordinates,
                    destinations: &bound.destinations,
                    history_key: &mut dense_key,
                    history_value: &mut dense_value,
                    form: &dense_append_layout(&device),
                    epsilon,
                    slab_rows: m as u32,
                    key_block: 0,
                    key_element: 0,
                    key_scale: 0,
                    key_amax_floor: 0.0,
                })
                .unwrap();
            let dense_k = bf16_values(&dense_key);
            let dense_v = bf16_values(&dense_value);
            for (name, actual, expected) in [
                ("key", &dense_k, &expected_key),
                ("value", &dense_v, &expected_value),
            ] {
                let mut max_error = 0.0f32;
                for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                    max_error = max_error.max((a - e).abs());
                    assert!(
                        (a - e).abs() <= 0.0125 * e.abs().max(1.0),
                        "layer{layer}/{name}/{i}: {a} != independent{e}"
                    );
                }
                eprintln!(
                    "{:?} actual Gemma layer{layer} {name} publication maxabs {max_error}",
                    device.backend()
                );
            }
            let affine = declared::prepared(
                &device,
                &attention_append_k8v4::native_entry_with(attention_append_k8v4::Elements { A: Element::bf16() }),
                &specialization,
            )
            .unwrap();
            affine
                .call(&bound.charges, args!(attention_append_k8v4, bound, encoded.case))
                .unwrap();
            let actual = bound.planes();
            let expected = Planes::encode(geometry, &dense_k, &dense_v);
            for (name, a, e) in [
                (
                    "key codes",
                    actual
                        .key_codes
                        .iter()
                        .map(|x| *x as u32)
                        .collect::<Vec<_>>(),
                    expected.key_codes.clone(),
                ),
                (
                    "key coefficients",
                    actual.key_coefficients.iter().map(|x| *x as u32).collect(),
                    expected
                        .key_coefficients
                        .iter()
                        .map(|x| *x as u32)
                        .collect(),
                ),
                (
                    "value codes",
                    actual.value_codes.clone(),
                    expected.value_codes.clone(),
                ),
                (
                    "value coefficients",
                    actual
                        .value_coefficients
                        .iter()
                        .map(|x| *x as u32)
                        .collect(),
                    expected
                        .value_coefficients
                        .iter()
                        .map(|x| *x as u32)
                        .collect(),
                ),
            ] {
                let differences = a
                    .iter()
                    .zip(&e)
                    .enumerate()
                    .filter(|(_, (a, e))| a != e)
                    .collect::<Vec<_>>();
                eprintln!(
                    "{:?} layer{layer} {name}: mismatches {}/{} first {:?}",
                    device.backend(),
                    differences.len(),
                    a.len(),
                    differences
                        .iter()
                        .take(4)
                        .map(|(i, (a, e))| (*i, format!("{a:08x}"), format!("{e:08x}")))
                        .collect::<Vec<_>>()
                );
            }
            let mut representation_matches = actual.key_coefficients == expected.key_coefficients
                && actual.value_coefficients == expected.value_coefficients;
            for (name, bits, native, recipe, prepared) in [
                (
                    "key",
                    KEY_BITS,
                    &actual.key_codes,
                    &expected.key_codes,
                    &dense_k,
                ),
                (
                    "value",
                    VALUE_BITS,
                    &actual.value_codes,
                    &expected.value_codes,
                    &dense_v,
                ),
            ] {
                let coefficients = if name == "key" {
                    &expected.key_coefficients
                } else {
                    &expected.value_coefficients
                };
                let per = 32 / bits;
                let mask = (1u32 << bits) - 1;
                let mut cells = 0;
                for i in 0..prepared.len() {
                    let a = (native[i / per as usize] >> ((i % per as usize) as u32 * bits)) & mask;
                    let e = (recipe[i / per as usize] >> ((i % per as usize) as u32 * bits)) & mask;
                    if a != e {
                        cells += 1;
                        let group = (i / w) * coefficient_elements(w) + (i % w) / GROUP * 2;
                        let scale = f16_to_f32(coefficients[group]);
                        let zero = f16_to_f32(coefficients[group + 1]);
                        // These finite BF16/F16 inputs are binary rationals. A
                        // reciprocal-based recipe can land on either side of
                        // an exact mathematical half-step. Only its two
                        // adjacent codes are admitted, with no epsilon.
                        let coordinate =
                            (f64::from(prepared[i]) - f64::from(zero)) / f64::from(scale);
                        let lower = coordinate.floor();
                        let exact_tie = coordinate.is_finite()
                            && coordinate - lower == 0.5
                            && f64::from(a.min(e)) == lower
                            && f64::from(a.max(e)) == lower + 1.0;
                        representation_matches &= exact_tie;
                        if cells <= 4 {
                            eprintln!(
                                "layer{layer} {name} cell {i}: actual {a} expected {e}, prepared={} scale={scale} zero={zero} coordinate={coordinate:.9} exact-adjacent-tie={exact_tie}",
                                prepared[i]
                            );
                        }
                    }
                }
                let mut gap2 = 0.0f64;
                let mut max_gap = 0.0f32;
                let mut perturb2 = 0.0f64;
                let mut max_perturb = 0.0f32;
                for vector in 0..m * kv {
                    let (ak, av) = actual.decoded(geometry, vector);
                    let (ek, ev) = expected.decoded(geometry, vector);
                    let (a, e) = if name == "key" { (ak, ek) } else { (av, ev) };
                    for column in 0..w {
                        let gap = a[column] - e[column];
                        gap2 += f64::from(gap).powi(2);
                        max_gap = max_gap.max(gap.abs());
                        let perturb = a[column] - prepared[vector * w + column];
                        perturb2 += f64::from(perturb).powi(2);
                        max_perturb = max_perturb.max(perturb.abs());
                    }
                }
                eprintln!(
                    "{:?} layer{layer} {name}: differing cells {cells}, decoded native-vs-recipe rms={} max={max_gap}; native-vs-Dense rms={} max={max_perturb}",
                    device.backend(),
                    (gap2 / prepared.len() as f64).sqrt(),
                    (perturb2 / prepared.len() as f64).sqrt()
                );
            }
            publications_match &= representation_matches;
        }
    }
    assert_eq!(cursor, bytes.len(), "fixture layout consumed exactly");
    assert!(
        publications_match,
        "actual publication plane mismatch; see compact per-plane/cell diagnostics"
    );
}

/// Isolates actual Gemma history consumers from whole-model propagation:
/// prepared Q/K/V, the exact encoded history planes and an independent
/// softmax oracle are identical across scalar and prefill invocations.
#[test]
#[ignore = "requires actual Gemma publication and query artifacts"]
fn actual_gemma_prepared_history_consumers_match_decoded_oracle() {
    struct Reader {
        bytes: Vec<u8>,
        at: usize,
    }
    impl Reader {
        fn open(name: &str) -> Self {
            Self {
                bytes: std::fs::read(std::env::var(name).expect(name)).unwrap(),
                at: 0,
            }
        }
        fn word(&mut self) -> u32 {
            let v = u32::from_le_bytes(self.bytes[self.at..self.at + 4].try_into().unwrap());
            self.at += 4;
            v
        }
        fn floats(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| f32::from_bits(self.word())).collect()
        }
    }
    fn oracle(case: &Case, planes: Option<&Planes>) -> Vec<f32> {
        let Geometry { kv, g, .. } = case.geometry;
        let w = case.geometry.w();
        let h = kv * g;
        let mut hk = case.history_key.clone();
        let mut hv = case.history_value.clone();
        if let Some(planes) = planes {
            for v in 0..case.history_rows * kv {
                let (k, x) = planes.decoded(case.geometry, v);
                hk[v * w..][..w].copy_from_slice(&k);
                hv[v * w..][..w].copy_from_slice(&x);
            }
        }
        let mut out = vec![0.0; case.rows * h * w];
        for row in 0..case.rows {
            for head in 0..h {
                let kh = head / g;
                let q = &case.query_gate[(row * h + head) * w..][..w];
                // Over encoded history, a fresh row is read as history holds it.
                let fresh = (0..=row)
                    .map(|t| {
                        let (k, v) = (
                            &case.key[(t * kv + kh) * w..][..w],
                            &case.value[(t * kv + kh) * w..][..w],
                        );
                        if planes.is_some() {
                            (held(k, KEY_BITS), held(v, VALUE_BITS))
                        } else {
                            (k.to_vec(), v.to_vec())
                        }
                    })
                    .collect::<Vec<_>>();
                let keys = (0..case.history_rows)
                    .map(|t| (&hk[(t * kv + kh) * w..][..w], &hv[(t * kv + kh) * w..][..w]))
                    .chain(fresh.iter().map(|(k, v)| (&k[..], &v[..])))
                    .collect::<Vec<_>>();
                let scores = keys
                    .iter()
                    .map(|(k, _)| {
                        q.iter()
                            .zip(*k)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                            * f64::from(case.scale)
                    })
                    .collect::<Vec<_>>();
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let p = scores.iter().map(|s| (s - peak).exp()).collect::<Vec<_>>();
                let sum = p.iter().sum::<f64>();
                for c in 0..w {
                    out[(row * h + head) * w + c] = keys
                        .iter()
                        .zip(&p)
                        .map(|((_, v), p)| f64::from(v[c]) * p / sum)
                        .sum::<f64>() as f32;
                }
            }
        }
        out
    }
    fn errors(a: &[f32], e: &[f32]) -> (f64, f32, f64) {
        assert_eq!(a.len(), e.len());
        let mut sq = 0.0;
        let mut peak = 0.0f32;
        let mut base = 0.0;
        for (a, e) in a.iter().zip(e) {
            let d = a - e;
            sq += f64::from(d).powi(2);
            peak = peak.max(d.abs());
            base += f64::from(*e).powi(2);
        }
        (
            (sq / a.len() as f64).sqrt(),
            peak,
            (sq / base.max(1e-30)).sqrt(),
        )
    }
    let mut f = Reader::open("MAGNITUDE_GEMMA_PUBLICATION_FIXTURE");
    let mut q = Reader::open("MAGNITUDE_GEMMA_QUERY_FIXTURE");
    let mut consumers_match = true;
    let count = f.word();
    assert_eq!(count, q.word());
    for _ in 0..count {
        let m = f.word() as usize;
        let kv = f.word() as usize;
        let w = f.word() as usize;
        let p = f.word() as usize;
        let layer = f.word();
        let epsilon = f32::from_bits(f.word());
        let norm = f.floats(w);
        let frequencies = f.floats(p);
        let raw_k = f.floats(m * kv * w);
        let raw_v = f.floats(m * kv * w);
        let _expected_k = f.floats(m * kv * w);
        let _expected_v = f.floats(m * kv * w);
        assert_eq!(q.word(), layer);
        let heads = q.word() as usize;
        assert_eq!(q.word() as usize, m);
        assert_eq!(q.word() as usize, w);
        assert_eq!(q.word() as usize, kv);
        let queries = q.floats(m * heads * w);
        assert_eq!(heads % kv, 0);
        assert!(m >= 129);
        for device in seismic_native_tests::every_device() {
            // Publish the actual raw projections through Dense native prep,
            // not an independently normalized substitute.
            let prep_geometry = Geometry {
                kv,
                g: 1,
                p,
                s: w - 2 * p,
            };
            let prep_rows = (0..m)
                .map(|i| Row {
                    spans: vec![],
                    fresh: (0, 0),
                    destination: i as i32,
                    position: i as i32,
                })
                .collect::<Vec<_>>();
            let mut prep = Case::new(prep_geometry, m, 1, &prep_rows, 1);
            prep.key = raw_k.clone();
            prep.value = raw_v.clone();
            prep.key_norm = norm.clone();
            prep.components = vec![0; p];
            prep.frequencies = frequencies.clone();
            prep.epsilon = epsilon;
            let encoded_prep = Encoded::new(prep);
            let mut inputs = Bound::new(&device, &encoded_prep);
            inputs.value_norm = f32_tensor(&device, &[1, w], &vec![1.0; w]);
            let dense = crate::common::slab_tensor(
                &device,
                m as u64,
                m as u64,
                &vec![
                    SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![kv as u64, w as u64],
                    },
                    SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![kv as u64, w as u64],
                    },
                ]);
            dense.add_slab(seismic::SlabFill::Zeroed).unwrap();
            let mut dk = dense.logical_region(0).unwrap();
            let mut dv = dense.logical_region(1).unwrap();
            let spec = dense_specialization(&append_specialization(
                &specialization_on(&device, prep_geometry, &[]).with_static("NV", 1),
            ));
            let publish = declared::prepared(
                &device,
                &magnitude_kernels::attention_append_dense::native_entry_with(magnitude_kernels::attention_append_dense::Elements { A: Element::bf16() }),
                &spec,
            )
            .unwrap();
            publish
                .call(&inputs.charges, magnitude_kernels::attention_append_dense::Args {
                    key: &inputs.key,
                    value: &inputs.value,
                    key_norm: &inputs.key_norm,
                    value_norm: &inputs.value_norm,
                    rotary_components: &inputs.components,
                    rotary_frequencies: &inputs.frequencies,
                    rotary_amplitudes: &inputs.amplitudes,
                    coordinates: &inputs.coordinates,
                    destinations: &inputs.destinations,
                    history_key: &mut dk,
                    history_value: &mut dv,
                    form: &dense_append_layout(&device),
                    epsilon,
                    slab_rows: m as u32,
                    key_block: 0,
                    key_element: 0,
                    key_scale: 0,
                    key_amax_floor: 0.0,
                })
                .unwrap();
            let affine_publish = declared::prepared(
                &device,
                &attention_append_k8v4::native_entry_with(attention_append_k8v4::Elements { A: Element::bf16() }),
                &append_specialization(
                    &specialization_on(&device, prep_geometry, &[]).with_static("NV", 1),
                ),
            )
            .unwrap();
            affine_publish
                .call(&inputs.charges, args!(attention_append_k8v4, inputs, encoded_prep.case))
                .unwrap();
            let published_planes = inputs.planes();
            let dk = bf16_values(&dk);
            let dv = bf16_values(&dv);
            let prefix = 65;
            let rows = 64;
            let geometry = Geometry {
                kv,
                g: heads / kv,
                p: 0,
                s: w,
            };
            let controls = (0..rows)
                .map(|i| Row {
                    spans: vec![(0, prefix as i32)],
                    fresh: (0, i as i32 + 1),
                    destination: -1,
                    position: 0,
                })
                .collect::<Vec<_>>();
            let mut case = Case::new(geometry, prefix, 1, &controls, 2);
            case.query_gate = queries[prefix * heads * w..(prefix + rows) * heads * w].to_vec();
            case.key = dk[prefix * kv * w..(prefix + rows) * kv * w].to_vec();
            case.value = dv[prefix * kv * w..(prefix + rows) * kv * w].to_vec();
            case.history_key = dk[..prefix * kv * w].to_vec();
            case.history_value = dv[..prefix * kv * w].to_vec();
            case.scale = 1.0;
            let mut encoded = Encoded::new(case);
            encoded.planes = Planes {
                key_codes: published_planes.key_codes[..prefix * kv * w * KEY_BITS as usize / 32]
                    .to_vec(),
                key_coefficients: published_planes.key_coefficients
                    [..prefix * kv * coefficient_elements(w)]
                    .to_vec(),
                value_codes: published_planes.value_codes
                    [..prefix * kv * w * VALUE_BITS as usize / 32]
                    .to_vec(),
                value_coefficients: published_planes.value_coefficients
                    [..prefix * kv * coefficient_elements(w)]
                    .to_vec(),
            };
            let expected = oracle(&encoded.case, Some(&encoded.planes));
            let dense_expected = oracle(&encoded.case, None);
            let quant = errors(&expected, &dense_expected);
            eprintln!(
                "{:?} Gemma layer{layer} W{w} G{} scale1 history65/fresh64 oracle codec-vs-Dense rms={} max={} relative={}",
                device.backend(),
                geometry.g,
                quant.0,
                quant.1,
                quant.2
            );
            for prefill in [false, true] {
                let mut bound = Bound::new(&device, &encoded);
                bound.query = bf16_tensor(&device, &[rows, heads, w], &encoded.case.query_gate);
                bound.query_norm = f32_tensor(&device, &[0, w], &[]);
                bound.key_norm = f32_tensor(&device, &[0, w], &[]);
                let parameters = if device.backend() == BackendName::Metal {
                    if prefill {
                        vec![
                            ("QT", 16),
                            ("HEADS", geometry.g.min(16) as u64),
                            ("SPLIT_GROUPS", 256),
                            ("DIRECT", 0),
                            ("COISSUE", 0),
                        ]
                    } else {
                        vec![
                            ("SPAN", 32),
                            ("PARTS", 16),
                            ("SIMDS", 4),
                            ("SLICES", 1),
                            ("MATRIX", 0),
                            ("KEYS", 16),
                            ("TOKENS", 1),
                        ]
                    }
                } else if prefill {
                    prefill_configs(device.backend(), geometry)
                        .into_iter()
                        .next()
                        .unwrap()
                } else {
                    decode_configs(device.backend(), geometry)
                        .into_iter()
                        .next()
                        .unwrap()
                };
                let spec = if prefill {
                    prefill_specialization(&device, geometry, &parameters)
                } else {
                    specialization_on(&device, geometry, &parameters)
                }
                .with_static("I", 0)
                .with_static("NQ", 0)
                .with_static("N", 0)
                .with_static("NV", 0);
                let actual = if prefill {
                    declared::prepared(
                        &device,
                        &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
                        &spec,
                    )
                    .unwrap()
                    .call(&bound.charges, prefill_args!(bound, encoded.case))
                    .unwrap()
                    .value
                } else {
                    declared::prepared(
                        &device,
                        &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
                        &spec,
                    )
                    .unwrap()
                    .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                    .unwrap()
                    .value
                };
                let actual = bf16_values(&actual);
                let gap = errors(&actual, &expected);
                eprintln!(
                    "{:?} Gemma layer{layer} {} consumer-vs-decodedoracle rms={} max={} relative={}",
                    device.backend(),
                    if prefill { "prefill64" } else { "scalar64" },
                    gap.0,
                    gap.1,
                    gap.2
                );
                let worst = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, e)| (a - e).abs() / (4.0e-3 + 1.6e-2 * e.abs()))
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "actual Gemma layer{layer} prefill={prefill}: established consumer pointwise bound factor{worst}"
                );
                consumers_match &= worst <= 1.0;
                assert_eq!(
                    bound.planes(),
                    encoded.planes,
                    "read-only prepared history planes changed"
                );
            }
        }
    }
    assert_eq!(f.at, f.bytes.len());
    assert_eq!(q.at, q.bytes.len());
    assert!(
        consumers_match,
        "actual Gemma consumer differs beyond established pointwise bound; see diagnostics"
    );
}

/// Same actual raw tokens and absolute positions, comparing the ordered
/// batch publication with both sequential publication entry points.
#[test]
#[ignore = "requires actual Gemma publication artifact"]
fn actual_gemma_sequential_publication_matches_batch() {
    let bytes =
        std::fs::read(std::env::var("MAGNITUDE_GEMMA_PUBLICATION_FIXTURE").expect("fixture"))
            .unwrap();
    let mut at = 0;
    fn word(b: &[u8], at: &mut usize) -> u32 {
        let x = u32::from_le_bytes(b[*at..*at + 4].try_into().unwrap());
        *at += 4;
        x
    }
    fn floats(b: &[u8], at: &mut usize, n: usize) -> Vec<f32> {
        (0..n).map(|_| f32::from_bits(word(b, at))).collect()
    }
    let count = word(&bytes, &mut at);
    let mut matches = true;
    for _ in 0..count {
        let m = word(&bytes, &mut at) as usize;
        let kv = word(&bytes, &mut at) as usize;
        let w = word(&bytes, &mut at) as usize;
        let p = word(&bytes, &mut at) as usize;
        let layer = word(&bytes, &mut at);
        let epsilon = f32::from_bits(word(&bytes, &mut at));
        let norm = floats(&bytes, &mut at, w);
        let frequencies = floats(&bytes, &mut at, p);
        let k = floats(&bytes, &mut at, m * kv * w);
        let v = floats(&bytes, &mut at, m * kv * w);
        let _ek = floats(&bytes, &mut at, m * kv * w);
        let _ev = floats(&bytes, &mut at, m * kv * w);
        let geometry = Geometry {
            kv,
            g: 1,
            p,
            s: w - 2 * p,
        };
        let rows = (0..m)
            .map(|i| Row {
                spans: vec![],
                fresh: (0, 0),
                destination: i as i32,
                position: i as i32,
            })
            .collect::<Vec<_>>();
        let mut case = Case::new(geometry, m, 1, &rows, 811);
        case.key = k.clone();
        case.value = v.clone();
        case.key_norm = norm.clone();
        case.components = vec![0; p];
        case.frequencies = frequencies.clone();
        case.epsilon = epsilon;
        let encoded = Encoded::new(case);
        for device in seismic_native_tests::every_device() {
            let append_spec = append_specialization(
                &specialization_on(&device, geometry, &[]).with_static("NV", 1),
            );
            let append = declared::prepared(
                &device,
                &attention_append_k8v4::native_entry_with(attention_append_k8v4::Elements { A: Element::bf16() }),
                &append_spec,
            )
            .unwrap();
            let mut batch = Bound::new(&device, &encoded);
            batch.value_norm = f32_tensor(&device, &[1, w], &vec![1.0; w]);
            append
                .call(&batch.charges, args!(attention_append_k8v4, batch, encoded.case))
                .unwrap();
            let expected = batch.planes();
            let one = [Row {
                spans: vec![],
                fresh: (0, 0),
                destination: 0,
                position: 0,
            }];
            let mut one_case = Case::new(geometry, m, 1, &one, 811);
            one_case.key_norm = norm.clone();
            one_case.components = vec![0; p];
            one_case.frequencies = frequencies.clone();
            one_case.epsilon = epsilon;
            let one_encoded = Encoded {
                case: one_case,
                planes: encoded.planes.clone(),
            };
            let params = if device.backend() == BackendName::Metal {
                vec![
                    ("SPAN", 32),
                    ("PARTS", 16),
                    ("SIMDS", 4),
                    ("SLICES", 1),
                    ("MATRIX", 0),
                    ("KEYS", 16),
                    ("TOKENS", 1),
                ]
            } else {
                decode_configs(device.backend(), geometry)
                    .into_iter()
                    .next()
                    .unwrap()
            };
            let decode = declared::prepared(
                &device,
                &attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements { A: Element::bf16() }),
                &specialization_on(&device, geometry, &params)
                    .with_static("I", 0)
                    .with_static("NV", 1),
            )
            .unwrap();
            for fused in [false, true] {
                let mut sequential = Bound::new(&device, &one_encoded);
                sequential.value_norm = f32_tensor(&device, &[1, w], &vec![1.0; w]);
                sequential.query = bf16_tensor(&device, &[1, kv, w], &vec![0.0; kv * w]);
                for i in 0..m {
                    sequential.key =
                        bf16_tensor(&device, &[1, 1, kv * w], &k[i * kv * w..(i + 1) * kv * w]);
                    sequential.value =
                        bf16_tensor(&device, &[1, 1, kv * w], &v[i * kv * w..(i + 1) * kv * w]);
                    sequential.coordinates = i32_tensor(&device, &[1, 4], &[i as i32, 0, 0, 0]);
                    sequential.destinations = i32_tensor(&device, &[1], &[i as i32]);
                    if fused {
                        let mut args = args!(attention_decode_k8v4, sequential, one_encoded.case);
                        args.gate_function = -1;
                        decode.call(&sequential.charges, args).unwrap();
                    } else {
                        append
                            .call(&sequential.charges, args!(attention_append_k8v4, sequential, one_encoded.case))
                            .unwrap();
                    }
                }
                let actual = sequential.planes();
                let mut differences = 0;
                for (name, a, e) in [
                    (
                        "key codes",
                        actual.key_codes.clone(),
                        expected.key_codes.clone(),
                    ),
                    (
                        "key coefficients",
                        actual.key_coefficients.iter().map(|x| *x as u32).collect(),
                        expected
                            .key_coefficients
                            .iter()
                            .map(|x| *x as u32)
                            .collect(),
                    ),
                    (
                        "value codes",
                        actual.value_codes.clone(),
                        expected.value_codes.clone(),
                    ),
                    (
                        "value coefficients",
                        actual
                            .value_coefficients
                            .iter()
                            .map(|x| *x as u32)
                            .collect(),
                        expected
                            .value_coefficients
                            .iter()
                            .map(|x| *x as u32)
                            .collect(),
                    ),
                ] {
                    let d = a
                        .iter()
                        .zip(&e)
                        .enumerate()
                        .filter(|(_, (a, e))| a != e)
                        .collect::<Vec<_>>();
                    differences += d.len();
                    eprintln!(
                        "{:?} Gemma layer{layer} {} sequential vs batch {name}: mismatches {}/{} first {:?}",
                        device.backend(),
                        if fused {
                            "fused decode"
                        } else {
                            "ordered append"
                        },
                        d.len(),
                        a.len(),
                        d.iter()
                            .take(4)
                            .map(|(i, (a, e))| (*i, format!("{a:08x}"), format!("{e:08x}")))
                            .collect::<Vec<_>>()
                    );
                }
                matches &= differences == 0;
            }
        }
    }
    assert_eq!(at, bytes.len());
    assert!(
        matches,
        "actual sequential publication differs from batch; see per-plane diagnostics"
    );
}

/// LFM2.5-2.6B's attention: eight kv heads of four query heads, 64 columns.
const LFM: Geometry = Geometry { kv: 8, g: 4, p: 32, s: 0 };

/// The CPU's vector tier against its portable tier over affine history, bit
/// for bit: x86-64-v2 runs the portable body (each row decoded into scratch
/// by the portable `affine_decode`, the body every x86 tier ran before the
/// vector body), the detected tier the vector body. The pool's partitions,
/// histories of 17, 77 and 1000 keys (none a whole number of 32-key blocks)
/// across 48-row slabs, and query groups of 2, 4 and 12.
#[test]
#[cfg(target_arch = "x86_64")]
fn cpu_vector_tier_matches_portable_tier() {
    let Some(device) = seismic_native_tests::devices(&[BackendName::Cpu]).into_iter().next() else {
        return;
    };
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    for (geometry, base) in [(GROUPED, 5), (SLICED, 65), (LFM, 988)] {
        // Whole 48-row slabs past every row's destination.
        let history_rows = (base as usize + 64).next_multiple_of(48);
        let encoded = Encoded::new(Case::new(geometry, history_rows, 2, &decode_rows(base), 37));
        let run = |tier: u64| {
            let kernel = decode_kernel(&device, geometry, &[("cpu.tier", tier)]);
            let mut bound = Bound::new_with_slab_rows(&device, &encoded, 48, false);
            let gated = kernel.call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case)).unwrap().value;
            gated.read_to_host().unwrap()
        };
        // Tier 0 is the detected tier; 1 names x86-64-v2.
        assert!(
            run(0) == run(1),
            "KV {} G {} W {}: the vector tier differs from the portable tier",
            geometry.kv,
            geometry.g,
            geometry.w()
        );
    }
}

/// On the CPU, each (kv head, row) splits its keys into one partition per
/// pool participant (`device.units`), max(128, ceil(keys / units)) keys
/// each. Histories set against the pool fill one partition and leave the
/// rest empty (one partition's merge), fill about half of them, and fill
/// every one with more than 128 keys; each matches the host model, beside a
/// row that sees nothing (every partition empty).
#[test]
fn cpu_decode_matches_host_model_at_every_partition_fill() {
    use seismic::device::DeviceValues;
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cpu) else { return };
    let units = device.properties().value("units") as i32;
    for base in [5, 64 * units, 128 * units + 65] {
        let encoded = Encoded::new(Case::new(GROUPED, base as usize + 64, 2, &decode_rows(base), 43));
        let expected = encoded.expected();
        let kernel = decode_kernel(&device, GROUPED, &[]);
        let mut bound = Bound::new(&device, &encoded);
        let gated = kernel.call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case)).unwrap().value;
        check(
            &format!("Cpu decode over {} history keys on {units} participants", base + 12),
            &encoded,
            &gated,
            &bound,
            &expected,
        );
    }
}

/// Regression check for the Vulkan `attention_prefill_k8v4` WorkList shape
/// (`M = 5120, B = 2049, BR = 4`, `parts = 1`) at realistic `top = 512`
/// density: completes cleanly without tripping the GPU watchdog.
#[test]
fn vulkan_worklist_prefill_k8v4_large_context_completes() {
    let Some(device) = seismic_native_tests::devices(&[BackendName::Vulkan]).into_iter().next() else {
        return;
    };
    let geometry = Geometry { kv: 2, g: 4, p: 32, s: 64 };
    let (m, context, words, block_rows, top) = (5120usize, 262_144usize, 2049usize, 4usize, 512usize);
    let total_rows = context + m;
    let w = geometry.w();
    let kc = w * KEY_BITS as usize / 32;
    let vc = w * VALUE_BITS as usize / 32;
    let kp = coefficient_elements(w);
    let vp = coefficient_elements(w);

    let spec = specialization_on(&device, geometry, &[("ROWS", 64), ("SPLIT_GROUPS", 256)])
        .with_static("B", words as u64)
        .with_static("L", 0);
    let kernel = declared::prepared(
        &device,
        &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
        &spec,
    )
    .unwrap();

    let charges = seismic::Charges::tally(&device);
    let bf16_zero = |shape: &[usize]| -> Tensor {
        let count: usize = shape.iter().product();
        Tensor::from_host(
            &charges,
            Element::bf16(),
            &shape.iter().map(|&d| d as u64).collect::<Vec<_>>(),
            &vec![0u8; count * 2],
        )
        .unwrap()
    };
    let f32_ones = |shape: &[usize]| -> Tensor {
        let count: usize = shape.iter().product();
        let bytes = 1.0f32.to_le_bytes();
        let mut data = Vec::with_capacity(count * 4);
        for _ in 0..count {
            data.extend_from_slice(&bytes);
        }
        Tensor::from_host(
            &charges,
            Element::f32(),
            &shape.iter().map(|&d| d as u64).collect::<Vec<_>>(),
            &data,
        )
        .unwrap()
    };

    let visible: Vec<i32> = (0..m).flat_map(|_| [0i32, context as i32]).collect();
    let fresh: Vec<i32> = (0..m).flat_map(|r| [0i32, (r + 1) as i32]).collect();
    let destinations: Vec<i32> = (0..m).map(|r| (context + r) as i32).collect();
    let coordinates: Vec<i32> = (0..m).flat_map(|r| [(context + r) as i32, 0, 0, 0]).collect();
    let components: Vec<i32> = (0..geometry.p).map(|_| 0i32).collect();
    let frequencies: Vec<f32> = (0..geometry.p).map(|_| 0.0f32).collect();

    let total_units = words * 32;
    let mut selection_bits = vec![0u32; m * words];
    for (r, row_words) in selection_bits.chunks_exact_mut(words).enumerate() {
        let complete = ((context + r + 1) / block_rows).min(total_units);
        let step = complete / top;
        for pick in 0..top {
            let unit = pick * step;
            row_words[unit / 32] |= 1u32 << (unit % 32);
        }
        if complete < total_units {
            let first_word = complete / 32;
            let first_bit = (complete % 32) as u32;
            row_words[first_word] |= u32::MAX << first_bit;
            row_words[first_word + 1..].fill(u32::MAX);
        }
    }
    let selection = Tensor::from_host(
        &charges,
        Element::u32(),
        &[m as u64, words as u64],
        &selection_bits.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();

    let slab = |element: Element, cols: usize| {
        let slabs = crate::common::slab_tensor(
            &device,
            total_rows as u64,
            total_rows as u64,
            &vec![SlabRegion { element, row_shape: vec![geometry.kv as u64, cols as u64] }],
        );
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let logical = slabs.logical_region(0).unwrap();
        (slabs, logical)
    };
    let (_kc_slabs, mut key_codes) = slab(Element::u32(), kc);
    let (_kp_slabs, mut key_coefficients) = slab(Element::f16(), kp);
    let (_vc_slabs, mut value_codes) = slab(Element::u32(), vc);
    let (_vp_slabs, mut value_coefficients) = slab(Element::f16(), vp);

    let start = std::time::Instant::now();
    let gated = kernel
        .call(
            &charges,
            attention_prefill_k8v4::Args {
                query: &bf16_zero(&[m, geometry.kv * geometry.g, 2 * w]),
                gate: &bf16_zero(&[m, geometry.kv * geometry.g, 0]),
                key: &bf16_zero(&[1, m, geometry.kv * w]),
                value: &bf16_zero(&[1, m, geometry.kv * w]),
                query_norm: &f32_ones(&[1, w]),
                key_norm: &f32_ones(&[1, w]),
                value_norm: &f32_tensor(&device, &[0, w], &[]),
                sinks: &f32_tensor(&device, &[0, geometry.kv * geometry.g], &[]),
                rotary_components: &i32_tensor(&device, &[geometry.p], &components),
                rotary_frequencies: &f32_tensor(&device, &[geometry.p], &frequencies),
                rotary_amplitudes: &f32_ones(&[geometry.p]),
                coordinates: &i32_tensor(&device, &[m, 4], &coordinates),
                visible: &i32_tensor(&device, &[m, 1, 2], &visible),
                fresh: &i32_tensor(&device, &[m, 2], &fresh),
                destinations: &i32_tensor(&device, &[m], &destinations),
                selection: &selection,
                block_slots: &block_slots(&device, block_rows),
                history_tiles: &i32_tensor(&device, &[0, 1], &[]),
                history_key_codes: &mut key_codes,
                history_key_coefficients: &mut key_coefficients,
                history_value_codes: &mut value_codes,
                history_value_coefficients: &mut value_coefficients,
                form: &Tensor::from_host(&charges, Element::i32(), &[0, 0, 0, 0, 0], &[]).unwrap(),
                epsilon: 1.0e-5,
                scale: 1.0 / (w as f32).sqrt(),
                gate_function: 0,
                slab_rows: total_rows as u32,
            },
        )
        .unwrap()
        .value;
    let elapsed = start.elapsed();
    let values = bf16_values(&gated);
    assert_eq!(values.len(), m * geometry.kv * geometry.g * w);
    assert!(
        values.iter().all(|v| v.is_finite()),
        "large WorkList prefill produced non-finite values in {elapsed:?}"
    );
    eprintln!("vulkan_worklist_prefill_k8v4_large_context_completes: M={m} B={words} BR={block_rows} top={top} finished in {elapsed:?}");
}

/// Regression check for the Vulkan `attention_prefill_k8v4` Gemma 4 12B full-attention
/// shape (`KV = 1, G = 16, P = 256, S = 0, W = 512`, `M = 512, context = 262,144`):
/// multi-round dispatch stays below the 2 s GPU watchdog and folds softmax state
/// accurately across both 256-column output windows.
#[test]
fn vulkan_wide_prefill_k8v4_large_context_completes_accurately() {
    let Some(device) = seismic_native_tests::devices(&[BackendName::Vulkan]).into_iter().next() else {
        return;
    };
    let geometry = Geometry { kv: 1, g: 16, p: 256, s: 0 };
    let (m, context, split_row) = (512usize, 262_144usize, 65_536usize);
    let total_rows = context + m;
    let w = geometry.w();
    let kc = w * KEY_BITS as usize / 32;
    let vc = w * VALUE_BITS as usize / 32;
    let kp = coefficient_elements(w);
    let vp = coefficient_elements(w);

    let spec = specialization_on(&device, geometry, &[("ROWS", 64), ("SPLIT_GROUPS", 256)])
        .with_static("I", 0)
        .with_static("NV", 1)
        .with_static("B", 0)
        .with_static("L", 0);
    let kernel = declared::prepared(
        &device,
        &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements { A: Element::bf16() }),
        &spec,
    )
    .unwrap();

    let charges = seismic::Charges::tally(&device);
    let bf16_fill = |shape: &[usize], bits: u16| -> Tensor {
        let count: usize = shape.iter().product();
        let le = bits.to_le_bytes();
        let mut bytes = Vec::with_capacity(count * 2);
        for _ in 0..count {
            bytes.extend_from_slice(&le);
        }
        Tensor::from_host(
            &charges,
            Element::bf16(),
            &shape.iter().map(|&d| d as u64).collect::<Vec<_>>(),
            &bytes,
        )
        .unwrap()
    };
    let f32_ones = |shape: &[usize]| -> Tensor {
        let count: usize = shape.iter().product();
        let bytes = 1.0f32.to_le_bytes();
        let mut data = Vec::with_capacity(count * 4);
        for _ in 0..count {
            data.extend_from_slice(&bytes);
        }
        Tensor::from_host(
            &charges,
            Element::f32(),
            &shape.iter().map(|&d| d as u64).collect::<Vec<_>>(),
            &data,
        )
        .unwrap()
    };

    let visible: Vec<i32> = (0..m).flat_map(|_| [0i32, context as i32]).collect();
    let fresh: Vec<i32> = (0..m).flat_map(|r| [0i32, (r + 1) as i32]).collect();
    let destinations: Vec<i32> = (0..m).map(|r| (context + r) as i32).collect();
    let coordinates: Vec<i32> = (0..m).flat_map(|r| [(context + r) as i32, 0, 0, 0]).collect();
    let components: Vec<i32> = vec![0i32; geometry.p];
    let frequencies: Vec<f32> = vec![0.0f32; geometry.p];

    let slab = |element: Element, cols: usize| {
        let slabs = crate::common::slab_tensor(
            &device,
            total_rows as u64,
            total_rows as u64,
            &vec![SlabRegion { element, row_shape: vec![geometry.kv as u64, cols as u64] }],
        );
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let logical = slabs.logical_region(0).unwrap();
        (slabs, logical)
    };
    let (_kc_slabs, mut key_codes) = slab(Element::u32(), kc);
    let (kp_slabs, mut key_coefficients) = slab(Element::f16(), kp);
    let (_vc_slabs, mut value_codes) = slab(Element::u32(), vc);
    let (vp_slabs, mut value_coefficients) = slab(Element::f16(), vp);

    // Zero codes decode directly to each affine group's `zero` coefficient (f16).
    let f16_le = |v: f32| f16_bits(v).to_le_bytes();
    let make_coeff_row = |lo_zero: f32, hi_zero: f32| -> Vec<u8> {
        let groups = kp / 2;
        let half_groups = groups / 2;
        let mut row = Vec::with_capacity(kp * 2);
        for g in 0..groups {
            row.extend_from_slice(&f16_le(0.0));
            row.extend_from_slice(&f16_le(if g < half_groups { lo_zero } else { hi_zero }));
        }
        row
    };
    let fill_rows = |slabs: &seismic::SlabTensor, start: usize, count: usize, row: &[u8]| {
        let mut chunk = Vec::with_capacity(row.len() * 4096);
        for _ in 0..4096 {
            chunk.extend_from_slice(row);
        }
        let mut offset = 0usize;
        while offset < count {
            let take = (count - offset).min(4096);
            slabs
                .region_rows(0, (start + offset) as u64, take as u64)
                .unwrap()
                .write_from_host(&chunk[..take * row.len()])
                .unwrap();
            offset += take;
        }
    };
    // History rows [0, split_row): key = 0, value = (1.0 in cols 0..256, 2.0 in cols 256..512).
    // History rows [split_row, context): key = 1, value = (3.0 in cols 0..256, 5.0 in cols 256..512).
    fill_rows(&kp_slabs, split_row, context - split_row, &make_coeff_row(1.0, 1.0));
    fill_rows(&vp_slabs, 0, split_row, &make_coeff_row(1.0, 2.0));
    fill_rows(&vp_slabs, split_row, context - split_row, &make_coeff_row(3.0, 5.0));

    let start = std::time::Instant::now();
    let gated = kernel
        .call(
            &charges,
            attention_prefill_k8v4::Args {
                query: &bf16_fill(&[m, geometry.kv * geometry.g, w], (1.0f32.to_bits() >> 16) as u16),
                gate: &bf16_fill(&[m, geometry.kv * geometry.g, 0], 0),
                key: &bf16_fill(&[1, m, geometry.kv * w], 0),
                value: &bf16_fill(&[1, m, geometry.kv * w], 0),
                query_norm: &f32_ones(&[1, w]),
                key_norm: &f32_ones(&[1, w]),
                value_norm: &f32_ones(&[1, w]),
                sinks: &f32_tensor(&device, &[0, geometry.kv * geometry.g], &[]),
                rotary_components: &i32_tensor(&device, &[geometry.p], &components),
                rotary_frequencies: &f32_tensor(&device, &[geometry.p], &frequencies),
                rotary_amplitudes: &f32_ones(&[geometry.p]),
                coordinates: &i32_tensor(&device, &[m, 4], &coordinates),
                visible: &i32_tensor(&device, &[m, 1, 2], &visible),
                fresh: &i32_tensor(&device, &[m, 2], &fresh),
                destinations: &i32_tensor(&device, &[m], &destinations),
                selection: &Tensor::from_host(&charges, Element::u32(), &[m as u64, 0], &[]).unwrap(),
                block_slots: &block_slots(&device, 1),
                history_tiles: &i32_tensor(&device, &[0, 1], &[]),
                history_key_codes: &mut key_codes,
                history_key_coefficients: &mut key_coefficients,
                history_value_codes: &mut value_codes,
                history_value_coefficients: &mut value_coefficients,
                form: &Tensor::from_host(&charges, Element::i32(), &[0, 0, 0, 0, 0], &[]).unwrap(),
                epsilon: 1.0e-5,
                scale: 1.0 / (w as f32),
                gate_function: 0,
                slab_rows: total_rows as u32,
            },
        )
        .unwrap()
        .value;
    let elapsed = start.elapsed();
    let values = bf16_values(&gated);
    assert_eq!(values.len(), m * geometry.kv * geometry.g * w);

    for row in [0usize, m - 1] {
        let w_a = split_row as f64;
        let w_b = (context - split_row) as f64 * std::f64::consts::E;
        let w_f = (row + 1) as f64;
        let den = w_a + w_b + w_f;
        let expected_lo = ((w_a * 1.0 + w_b * 3.0) / den) as f32;
        let expected_hi = ((w_a * 2.0 + w_b * 5.0) / den) as f32;
        for head in 0..geometry.kv * geometry.g {
            let base = (row * geometry.kv * geometry.g + head) * w;
            for col in 0..w {
                let expected = if col < w / 2 { expected_lo } else { expected_hi };
                let got = values[base + col];
                assert!(
                    (got - expected).abs() <= 0.05,
                    "row={row} head={head} col={col}: got {got}, expected {expected}"
                );
            }
        }
    }
    eprintln!(
        "vulkan_wide_prefill_k8v4_large_context_completes_accurately: M={m} context={context} W={w} finished in {elapsed:?}"
    );
}

/// Regression test for Gemma 4's history-only (`F = 0, NV = 0, I = 0`)
/// attention geometries (`GEMMA26_SLIDING`, 12B's too, and `GEMMA26_FULL`).
/// Exercises every backend's canonical default for `attention_decode_k8v4` and
/// `attention_prefill_k8v4`, plus Vulkan's non-keywise (`KEYWISE = 0`) and
/// matrix (`MATRIX = 1`, when admitted) decode forms, verifying numerical
/// parity against the host model and that history planes remain untouched.
#[test]
fn gemma4_history_only_decode_and_prefill_match_host_model() {
    for geometry in [GEMMA26_SLIDING, GEMMA26_FULL] {
        history_only_decode_and_prefill_match_host_model(geometry);
    }
}

fn history_only_decode_and_prefill_match_host_model(geometry: Geometry) {
    let w = geometry.w();
    let rows = [
        Row {
            spans: vec![(3, 71), (85, 163)],
            fresh: (0, 0),
            destination: -1,
            position: 163,
        },
        Row {
            spans: vec![(0, 129)],
            fresh: (0, 0),
            destination: -1,
            position: 129,
        },
    ];
    let mut case = Case::new(geometry, 176, 2, &rows, 97);
    let m = case.rows;
    let heads = geometry.kv * geometry.g;
    // Zero the interleaved gate half so sigmoid(0) == 0.5 exactly; the ungated
    // (`I = 0`) reference output is then exactly `2.0 * expected.0`.
    let mut ungated_query = Vec::with_capacity(m * heads * w);
    for chunk in case.query_gate.chunks_exact_mut(2 * w) {
        ungated_query.extend_from_slice(&chunk[..w]);
        chunk[w..].fill(0.0);
    }
    let encoded = Encoded::new(case);
    let (gated_expected, expected_planes) = encoded.expected();
    let ungated_expected = (
        gated_expected.into_iter().map(|v| v * 2.0).collect::<Vec<_>>(),
        expected_planes,
    );

    let decode_entry = attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements {
        A: Element::bf16(),
    });
    let prefill_entry = attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements {
        A: Element::bf16(),
    });

    for device in devices() {
        let base_spec = specialization_on(&device, geometry, &[])
            .with_static("F", 0)
            .with_static("I", 0)
            .with_static("NV", 0);
        let make_bound = || {
            let mut bound = Bound::new(&device, &encoded);
            bound.query = bf16_tensor(&device, &[m, heads, w], &ungated_query);
            bound.key = bf16_tensor(&device, &[0, m, geometry.kv * w], &[]);
            bound.value = bf16_tensor(&device, &[0, m, geometry.kv * w], &[]);
            bound
        };

        let mut decode_specs: Vec<(String, NativeSpecialization)> = Vec::new();
        if let Some(default_decode) = decode_entry
            .default_specialization(&device, &base_spec)
            .unwrap()
        {
            decode_specs.push(("default".into(), default_decode));
        }
        if device.backend() == BackendName::Vulkan && lane_admits(geometry, 1, 32) {
            let vector = [
                ("PARTS", 16),
                ("SPAN", 32),
                ("SIMDS", 4),
                ("SLICES", 1),
                ("MATRIX", 0),
                ("KEYWISE", 0),
            ]
            .into_iter()
            .fold(base_spec.clone(), |s, (k, v)| s.with_param(k, v));
            decode_specs.push(("vulkan-vector".into(), vector));
        }
        assert!(
            !decode_specs.is_empty(),
            "{:?}: expected at least one admitted F=0 decode specialization",
            device.backend()
        );
        for (label, spec) in decode_specs {
            let kernel = declared::prepared(&device, &decode_entry, &spec).unwrap();
            let mut bound = make_bound();
            let output = kernel
                .call(&bound.charges, args!(attention_decode_k8v4, bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("gemma4 F=0 decode ({label}, {:?})", device.backend()),
                &encoded,
                &output,
                &bound,
                &ungated_expected,
            );
        }

        let prefill_base = prefill_specialization(&device, geometry, &[])
            .with_static("F", 0)
            .with_static("I", 0)
            .with_static("NV", 0);
        if let Some(default_prefill) = prefill_entry
            .default_specialization(&device, &prefill_base)
            .unwrap()
        {
            let kernel = declared::prepared(&device, &prefill_entry, &default_prefill).unwrap();
            let mut bound = make_bound();
            let output = kernel
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            check(
                &format!("gemma4 F=0 prefill ({:?})", device.backend()),
                &encoded,
                &output,
                &bound,
                &ungated_expected,
            );
        }
    }
}

#[test]
fn cpu_prefill_k8v4_causal_nan_isolation_and_bf16_precision() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|d| d.backend() == BackendName::Cpu)
    else {
        return;
    };
    // g = 8 (>= 8 grouped heads), w = 2*p + s = 128 (multiple of GROUP = 32)
    // with history + causal fresh tail so AMX-BF16 `take_bf16_masked` runs on Intel AMX.
    let geometry = Geometry { kv: 1, g: 8, p: 32, s: 64 };
    let m = 12usize;
    let hist = 16usize;
    let rows = (0..m as i32)
        .map(|row| Row {
            spans: vec![(0, hist as i32)],
            fresh: (0, row + 1),
            destination: hist as i32 + row,
            position: hist as i32 + row,
        })
        .collect::<Vec<_>>();
    let case = Case::new(geometry, hist + m, 1, &rows, 101);
    let encoded = Encoded::new(case.clone());
    let expected = encoded.expected();

    let mut poisoned_case = case;
    let w = geometry.w();
    let last_start = (m - 1) * geometry.kv * w;
    for i in 0..(geometry.kv * w) {
        poisoned_case.value[last_start + i] = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
    }
    let poisoned_encoded = Encoded::new(poisoned_case);

    for config in prefill_configs(BackendName::Cpu, geometry) {
        let kernel = prefill_kernel(&device, geometry, &config);
        let mut bound = Bound::new(&device, &encoded);
        let clean = kernel
            .call(&bound.charges, prefill_args!(bound, encoded.case))
            .unwrap()
            .value;
        check(
            &format!("cpu bf16 grouped-8 prefill {config:?}"),
            &encoded,
            &clean,
            &bound,
            &expected,
        );

        let mut p_bound = Bound::new(&device, &poisoned_encoded);
        let poisoned = kernel
            .call(&p_bound.charges, prefill_args!(p_bound, poisoned_encoded.case))
            .unwrap()
            .value;
        let clean_vals = bf16_values(&clean);
        let poisoned_vals = bf16_values(&poisoned);
        let prefix_elems = (m - 1) * geometry.kv * geometry.g * w;
        for i in 0..prefix_elems {
            assert_eq!(
                poisoned_vals[i].to_bits(),
                clean_vals[i].to_bits(),
                "causal NaN/Inf in future row contaminated prefix output at index {i} ({config:?})"
            );
        }
    }

    // Witness cached-causal layout (`visible = [(0, hist + row)], fresh = (row, row + 1)`,
    // `destination = hist + row`), matching `target.rs` cached causal prefill:
    // folding contiguous trailing history spans into `fresh` must produce
    // bit-for-bit identical output to the equivalent `visible = [(0, hist)], fresh = (0, row + 1)` call.
    let cached_rows = (0..m as i32)
        .map(|row| Row {
            spans: vec![(0, hist as i32 + row)],
            fresh: (row, row + 1),
            destination: hist as i32 + row,
            position: hist as i32 + row,
        })
        .collect::<Vec<_>>();
    let cached_case = Case::new(geometry, hist + m, 1, &cached_rows, 101);
    let cached_encoded = Encoded::new(cached_case);
    let kernel = prefill_kernel(&device, geometry, &[("ROWS", 32)]);
    let mut ref_bound = Bound::new(&device, &encoded);
    let ref_out = kernel
        .call(&ref_bound.charges, prefill_args!(ref_bound, encoded.case))
        .unwrap()
        .value;
    let mut c_bound = Bound::new(&device, &cached_encoded);
    let c_out = kernel
        .call(&c_bound.charges, prefill_args!(c_bound, cached_encoded.case))
        .unwrap()
        .value;
    let ref_vals = bf16_values(&ref_out);
    let c_vals = bf16_values(&c_out);
    assert_eq!(ref_vals.len(), c_vals.len());
    for (idx, (r, c)) in ref_vals.iter().zip(&c_vals).enumerate() {
        assert_eq!(
            r.to_bits(),
            c.to_bits(),
            "cached-causal folded prefill diverged from fresh prefill at {idx}: got={c} ref={r}"
        );
    }
}

#[test]
fn metal_direct_worklist_prefill_k8v4_matches_reference() {
    let Some(device) = metal_device() else {
        return;
    };
    // Qwen3.8 geometry: KV=2, G=12, P=32, S=192 (W=256), B=8 words (BR=4 -> 1024 keys),
    // noncontiguous multi-span history [(0, 320), (512, 832)] + ragged tail M=37 (not a multiple of 16).
    let geometry = Geometry { kv: 2, g: 12, p: 32, s: 192 };
    let run_case = |label_prefix: &str,
                    store: usize,
                    m: usize,
                    words: usize,
                    block_rows: usize,
                    spans: &[(i32, i32)],
                    dest_base: i32,
                    pos_base: i32,
                    seed: u64,
                    cfgs: &[(&str, Option<u64>, u64)]| {
        let rows = (0..m as i32)
            .map(|row| Row {
                spans: spans.to_vec(),
                fresh: (0, row + 1),
                destination: dest_base + row,
                position: pos_base + row,
            })
            .collect::<Vec<_>>();
        let case = Case::new(geometry, store, 2, &rows, seed);
        let encoded = Encoded::new(case);

        let hist_total: usize = spans.iter().map(|&(a, b)| (b - a) as usize).sum();
        let fresh_block_lo = hist_total / block_rows;
        let mut selection_bits = vec![0u32; m * words];
        for (r, row_words) in selection_bits.chunks_exact_mut(words).enumerate() {
            for block in 0..(words * 32) {
                if (block + r * 3) % 5 == 0
                    || (block + 2 >= fresh_block_lo && block <= fresh_block_lo + (r / block_rows))
                {
                    row_words[block / 32] |= 1u32 << (block % 32);
                }
            }
        }

        let prep = |direct: Option<u64>, listed: bool, split: u64| {
            let mut spec = qwen_form(statics(geometry), geometry)
                .with_static("KC", geometry.w() as u64 * KEY_BITS as u64 / 32)
                .with_static("VC", geometry.w() as u64 * VALUE_BITS as u64 / 32)
                .with_static("KP", coefficient_elements(geometry.w()) as u64)
                .with_static("VP", coefficient_elements(geometry.w()) as u64)
                .with_static("SK", 0)
                .with_static("B", words as u64)
                .with_static("L", u64::from(listed))
                .with_param("QT", 16)
                .with_param("HEADS", 4)
                .with_param("SPLIT_GROUPS", split)
                .with_param("COISSUE", 0);
            if let Some(d) = direct {
                spec = spec.with_param("DIRECT", d);
            }
            declared::prepared(
                &device,
                &attention_prefill_k8v4::native_entry_with(attention_prefill_k8v4::Elements {
                    A: Element::bf16(),
                }),
                &spec,
            )
        };

        let run_cfg = |direct: Option<u64>, listed: bool, split: u64| -> Vec<f32> {
            let mut bound = Bound::new(&device, &encoded);
            let tiles = if listed {
                history_tiles(&encoded.case.visible)
            } else {
                Vec::new()
            };
            let ht = tiles.len();
            bound.history_tiles = if listed {
                i32_tensor(&device, &[1, ht], &tiles)
            } else {
                i32_tensor(&device, &[0, 1], &[])
            };
            bound.selection = Tensor::from_host(
                &bound.charges,
                Element::u32(),
                &[m as u64, words as u64],
                &selection_bits
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            bound.block_slots = block_slots(&device, block_rows);
            let kernel = prep(direct, listed, split).unwrap();
            if listed {
                assert_eq!(
                    kernel.specialization().param("DIRECT"),
                    Some(1),
                    "{label_prefix}: B>0 L=1 must resolve DIRECT=1 on Metal 4 NAX"
                );
            }
            let gated = kernel
                .call(&bound.charges, prefill_args!(bound, encoded.case))
                .unwrap()
                .value;
            bf16_values(&gated)
        };

        let reference = run_cfg(Some(0), false, 1);
        let scale = reference
            .iter()
            .fold(0f32, |largest, value| largest.max(value.abs()));
        assert!(scale > 0.0, "{label_prefix}: reference output must be non-zero");

        if !device.forms_tensor_operations() {
            assert!(
                prep(Some(1), true, 1).is_err(),
                "{label_prefix}: non-NAX Metal 3 must reject B>0 L=1 DIRECT=1"
            );
            return;
        }

        for &(label, direct, split) in cfgs {
            let got_vals = run_cfg(direct, true, split);
            assert_eq!(got_vals.len(), reference.len());
            let mut worst = 0.0f32;
            for (i, (&got, &want)) in got_vals.iter().zip(&reference).enumerate() {
                let err = (got - want).abs();
                worst = worst.max(err);
                let step = bf16_step(got.abs().max(want.abs()));
                assert!(
                    err <= (2.0 * step).max(scale / 512.0),
                    "{label_prefix} ({label}) elem {i}: got {got}, want {want}, err={err}, scale={scale}"
                );
            }
            eprintln!("metal_direct_worklist_prefill_k8v4_matches_reference {label_prefix} ({label}): PASS worst_abs={worst:.6} scale={scale:.4}");
        }
    };

    // Single-round noncontiguous multi-span + ragged tail M=37.
    run_case(
        "single-round",
        960,
        37,
        8,
        4,
        &[(0, 320), (512, 832)],
        832,
        640,
        42,
        &[
            ("explicit DIRECT=1 split=1", Some(1), 1),
            ("explicit DIRECT=1 split=256", Some(1), 256),
            ("default DIRECT split=256", None, 256),
        ],
    );

    // Multi-round selected witness: 9600 decoded-history rows across two noncontiguous
    // spans (38 256-row tiles -> ROUNDS >= 2), ragged tail M=37, sparse WorkList B=80.
    run_case(
        "multi-round",
        12544,
        37,
        80,
        4,
        &[(0, 4800), (6144, 10944)],
        10944,
        9600,
        73,
        &[("default DIRECT split=256", None, 256)],
    );
}

/// Regression for Issue #606: BF16 attention with `ValueNorm::None` and
/// `AffineK8V4` history must keep prefill and decode outputs finite when
/// finite BF16 values approach or exceed the F16 maximum (65504):
/// - `low = 0, high = 65500` where `f16((high - low) / 15) = 4368` previously
///   overflowed `15 * 4368 = 65520 -> +Inf` in F16 `decode_pair` and poisoned
///   causal-masked rows via `0.0 * +Inf = NaN`.
/// - `|v| > 65504` (e.g. `-70000`, `+80000`, `+1_000_000`) previously produced
///   infinite `zero` or `scale` in `affine_encode` / `quantize` (`0 * +Inf = NaN`).
///
/// Genuine upstream `NaN` must still propagate rather than being silently masked.
#[test]
fn affine_k8v4_large_bf16_values_stay_finite_in_prefill_and_decode() {
    let geometry = Geometry { kv: 1, g: 4, p: 32, s: 64 }; // w = 128
    let w = geometry.w();
    let m = 8usize;
    let hist = 4usize;
    let rows = (0..m as i32)
        .map(|row| Row {
            spans: vec![(0, hist as i32)],
            fresh: (0, row + 1),
            destination: hist as i32 + row,
            position: hist as i32 + row,
        })
        .collect::<Vec<_>>();

    let all_devices = seismic_native_tests::devices(&[
        BackendName::Metal,
        BackendName::Cuda,
        BackendName::Vulkan,
        BackendName::Cpu,
    ]);
    for device in all_devices {
        let backend = device.backend();
        let configs: Vec<_> = prefill_configs(backend, geometry).into_iter().take(2).collect();
        for &(label, low_v, high_v) in &[
            ("f16-rounding-overshoot-65500", 0.0f32, 65500.0f32),
            ("bf16-beyond-f16-max", -70000.0f32, 80000.0f32),
            ("bf16-scale-overflow-1e6", 0.0f32, 1_000_000.0f32),
        ] {
            let mut case = Case::new(geometry, hist + m, 1, &rows, 606);
            // Place extreme finite BF16 values in the last fresh row so earlier
            // causal rows mask it with p = 0 and the last row attends to it.
            let last = (m - 1) * geometry.kv * w;
            for i in 0..GROUP {
                case.value[last + i] = if i == 0 { low_v } else if i == 1 { high_v } else { 1.0 };
            }
            let encoded = Encoded::new(case);
            for config in &configs {
                let kernel = prefill_kernel(&device, geometry, config);
                let mut bound = Bound::new(&device, &encoded);
                let out = kernel
                    .call(&bound.charges, prefill_args!(bound, encoded.case))
                    .unwrap()
                    .value;
                let vals = bf16_values(&out);
                let nonfinite = vals.iter().filter(|v| !v.is_finite()).count();
                assert_eq!(
                    nonfinite, 0,
                    "{backend:?} {label} ({config:?}): attention_prefill_k8v4 produced {nonfinite}/{} non-finite outputs",
                    vals.len()
                );
                // Also verify stored value coefficients are finite F16 values.
                let v_coeffs = halves(&bound.value_coefficients);
                for (idx, &bits) in v_coeffs.iter().enumerate() {
                    let f = f16_to_f32(bits);
                    assert!(
                        f.is_finite(),
                        "{backend:?} {label} ({config:?}): value_coefficients[{idx}] is non-finite (bits=0x{bits:04x})"
                    );
                }
            }
            // Follow with a decode step reading the appended large-value row from history.
            let decode_rows = vec![Row {
                spans: vec![(0, (hist + m) as i32)],
                fresh: (0, 1),
                destination: (hist + m) as i32,
                position: (hist + m) as i32,
            }];
            let mut dec_case = Case::new(geometry, hist + m + 1, 1, &decode_rows, 607);
            let hist_row = (hist + m - 1) * geometry.kv * w;
            for i in 0..GROUP {
                dec_case.history_value[hist_row + i] =
                    if i == 0 { low_v } else if i == 1 { high_v } else { 1.0 };
            }
            let dec_encoded = Encoded::new(dec_case);
            let dec_kernel = decode_kernel(&device, geometry, &[]);
            let mut dec_bound = Bound::new(&device, &dec_encoded);
            let dec_out = dec_kernel
                .call(
                    &dec_bound.charges,
                    args!(attention_decode_k8v4, dec_bound, dec_encoded.case),
                )
                .unwrap()
                .value;
            let dec_vals = bf16_values(&dec_out);
            let dec_nonfinite = dec_vals.iter().filter(|v| !v.is_finite()).count();
            assert_eq!(
                dec_nonfinite, 0,
                "{backend:?} {label}: attention_decode_k8v4 produced {dec_nonfinite}/{} non-finite outputs",
                dec_vals.len()
            );
        }

        // Genuine NaN group in an attended value must still propagate (never masked).
        let mut nan_case = Case::new(geometry, hist + m, 1, &rows, 608);
        for i in 0..GROUP {
            nan_case.value[i] = f32::NAN;
        }
        let nan_encoded = Encoded::new(nan_case);
        let config = prefill_configs(backend, geometry).into_iter().next().unwrap();
        let kernel = prefill_kernel(&device, geometry, &config);
        let mut bound = Bound::new(&device, &nan_encoded);
        let out = kernel
            .call(&bound.charges, prefill_args!(bound, nan_encoded.case))
            .unwrap()
            .value;
        let vals = bf16_values(&out);
        assert!(
            vals.iter().any(|v| v.is_nan()),
            "{backend:?}: genuine NaN value group must propagate rather than being clamped"
        );
    }
}

/// Regression for Issue #718 on Metal (Apple M5 Pro / Metal 4):
/// Direct `output[b][d].thread_elements()[0/1]` scattered device stores in
/// `decode_matrix` (`DIRECT = true`, `TEAMS = 1`) intermittently dropped writes
/// from the upper half-simdgroup (`lanes 16..31`, matrix rows `fm = 4..7`,
/// i.e. heads `4..7, 12..15`) when fragmented sparse attention ran with high
/// active partition counts (`active = 43..65`, such as Nano's `top_k = 2048`
/// at `SPAN = 32` or 4,096 keys at `SPAN = 64`), leaving stale scratch
/// `partials`/`statistics` untouched and leaking non-finite values into merge.
///
/// Layer 0 poisons the reused `NativeExecutionArena` scratch (`partials` with
/// `f16` NaN value coefficients, `statistics` with huge key coefficients), and
/// Layer 1 runs clean on the same arena across idle-wakeup bursts (which
/// reliably trigger the AGX P-state transition window) and checks both
/// finiteness and parity against the `MATRIX = 0` vector reference.
#[test]
fn metal_affine_k8v4_direct_publish_preserves_upper_lanes_across_idle_bursts() {
    let Some(device) = metal_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let kv = 1usize;
    let g = 16usize;
    let p = 0usize;
    let s = 256usize;
    let w = 2 * p + s;
    let history_rows = 4096usize;
    let slab_rows = 256usize;

    let nano_spec = |parts: u64, span: u64, matrix: u64| {
        let mut spec = NativeSpecialization::new()
            .with_static("KV", kv as u64)
            .with_static("G", g as u64)
            .with_static("P", p as u64)
            .with_static("S", s as u64)
            .with_static("I", 0)
            .with_static("U", 0)
            .with_static("F", 1)
            .with_static("NQ", 0)
            .with_static("N", 0)
            .with_static("NV", 0)
            .with_static("KC", (w as u64) * (KEY_BITS as u64) / 32)
            .with_static("VC", (w as u64) * (VALUE_BITS as u64) / 32)
            .with_static("KP", coefficient_elements(w) as u64)
            .with_static("VP", coefficient_elements(w) as u64)
            .with_static("SK", 0)
            .with_static("RA", 0)
            .with_static("RT", 0)
            .with_static("RO", 0)
            .with_static("VK", 0)
            .with_param("SPAN", span)
            .with_param("PARTS", parts)
            .with_param("MATRIX", matrix)
            .with_param("HEAD_BAND", 0)
            .with_param("TOKENS", 1)
            .with_param("SIMDS", 4)
            .with_param("KEYS", 16);
        spec = spec.with_param("SLICES", if matrix == 0 { 4 } else { 1 });
        spec
    };

    let entry = attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements {
        A: Element::bf16(),
    });

    let mut hist_k = vec![0.0f32; history_rows * kv * w];
    let mut hist_v = vec![0.0f32; history_rows * kv * w];
    let mut st = 718u32;
    let mut next_f = |scale: f32| -> f32 {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        (((st >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
    };
    for i in 0..hist_k.len() {
        hist_k[i] = next_f(12.0);
        hist_v[i] = next_f(8.0);
    }
    let geom = Geometry { kv, g, p, s };
    let planes = Planes::encode(geom, &hist_k, &hist_v);
    let mut nan_planes = planes.clone();
    for c in &mut nan_planes.value_coefficients {
        *c = 0x7e00u16; // f16 NaN -> poisons `partials`
    }
    for c in &mut nan_planes.key_coefficients {
        *c = 0x7bffu16; // f16 max -> poisons `statistics` with huge maxima
    }

    let make_slabs = |src: &Planes| {
        let slabs = crate::common::slab_tensor(
            &device,
            slab_rows as u64,
            history_rows as u64,
            &[
                SlabRegion {
                    element: Element::u32(),
                    row_shape: vec![kv as u64, (w / 4) as u64],
                },
                SlabRegion {
                    element: Element::f16(),
                    row_shape: vec![kv as u64, coefficient_elements(w) as u64],
                },
                SlabRegion {
                    element: Element::u32(),
                    row_shape: vec![kv as u64, (w / 8) as u64],
                },
                SlabRegion {
                    element: Element::f16(),
                    row_shape: vec![kv as u64, coefficient_elements(w) as u64],
                },
            ],
        );
        for idx in 0..history_rows / slab_rows {
            assert_eq!(slabs.add_slab(seismic::SlabFill::Zeroed).unwrap(), idx);
        }
        for (region, bytes) in [
            src.key_codes
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
            src.key_coefficients
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
            src.value_codes
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
            src.value_coefficients
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ]
        .into_iter()
        .enumerate()
        {
            let row_bytes = bytes.len() / history_rows;
            for start in (0..history_rows).step_by(slab_rows) {
                slabs
                    .region_rows(region, start as u64, slab_rows as u64)
                    .unwrap()
                    .write_from_host(&bytes[start * row_bytes..(start + slab_rows) * row_bytes])
                    .unwrap();
            }
        }
        slabs
    };

    let clean_slabs = make_slabs(&planes);
    let poison_slabs = make_slabs(&nan_planes);
    let mut kc = clean_slabs.logical_region(0).unwrap();
    let mut kp = clean_slabs.logical_region(1).unwrap();
    let mut vc = clean_slabs.logical_region(2).unwrap();
    let mut vp = clean_slabs.logical_region(3).unwrap();
    let n_kc = poison_slabs.logical_region(0).unwrap();
    let n_kp = poison_slabs.logical_region(1).unwrap();
    let n_vc = poison_slabs.logical_region(2).unwrap();
    let n_vp = poison_slabs.logical_region(3).unwrap();

    // Small queries give every active partition nonzero softmax weight so any
    // dropped write in any partition leaks NaN into the merged output.
    let q_data: Vec<f32> = (0..kv * g * w).map(|_| next_f(0.1)).collect();
    let k_data: Vec<f32> = (0..kv * w).map(|_| next_f(12.0)).collect();
    let v_data: Vec<f32> = (0..kv * w).map(|_| next_f(8.0)).collect();
    let q_t = bf16_tensor(&device, &[1, kv * g, w], &q_data);
    let gate_t = bf16_tensor(&device, &[1, kv * g, 0], &[]);
    let k_t = bf16_tensor(&device, &[1, 1, kv * w], &k_data);
    let v_t = bf16_tensor(&device, &[1, 1, kv * w], &v_data);
    let qn_t = f32_tensor(&device, &[0, w], &[]);
    let kn_t = f32_tensor(&device, &[0, w], &[]);
    let vn_t = f32_tensor(&device, &[0, w], &[]);
    let sinks_t = f32_tensor(&device, &[0, kv * g], &[]);
    let comps_t = i32_tensor(&device, &[0], &[]);
    let freqs_t = f32_tensor(&device, &[0], &[]);
    let amps_t = f32_tensor(&device, &[0], &[]);
    let coords_t = i32_tensor(&device, &[1, 4], &[2500, 0, 0, 0]);
    let fresh_t = i32_tensor(&device, &[1, 2], &[0, 1]);
    let dest_no = i32_tensor(&device, &[1], &[-1]);
    let form_t = half_split_layout(&device);

    let make_vis = |target: usize, spans_r: usize| -> Vec<i32> {
        let mut vis = vec![-1i32; spans_r * 2];
        vis[0] = 0;
        vis[1] = 49;
        let mut acc = 49usize;
        let mut cursor = 50usize;
        let mut idx = 1usize;
        while acc < target && idx < spans_r {
            let len = ((idx % 5) + 1).min(target - acc);
            if cursor + len >= history_rows {
                let rem = target - acc;
                vis[idx * 2] = (history_rows - rem) as i32;
                vis[idx * 2 + 1] = history_rows as i32;
                acc += rem;
                break;
            }
            vis[idx * 2] = cursor as i32;
            vis[idx * 2 + 1] = (cursor + len) as i32;
            acc += len;
            cursor += len + 1;
            idx += 1;
        }
        assert_eq!(acc, target);
        vis
    };

    let vis_2048_t = i32_tensor(&device, &[1, 2060, 2], &make_vis(2048, 2060));
    let vis_4096_t = i32_tensor(&device, &[1, 4120, 2], &make_vis(4096, 4120));
    let ref_kernel = declared::prepared(&device, &entry, &nano_spec(64, 64, 0)).unwrap();

    for &(label, span, parts, vis_cur) in &[
        ("2048_SPAN32_PARTS64", 32u64, 64u64, &vis_2048_t),
        ("2048_SPAN32_PARTS128", 32u64, 128u64, &vis_2048_t),
        ("4096_SPAN64_PARTS128", 64u64, 128u64, &vis_4096_t),
    ] {
        let ref_out = bf16_values(
            &ref_kernel
                .call(
                    &charges,
                    attention_decode_k8v4::Args {
                        query: &q_t,
                        gate: &gate_t,
                        key: &k_t,
                        value: &v_t,
                        query_norm: &qn_t,
                        key_norm: &kn_t,
                        value_norm: &vn_t,
                        sinks: &sinks_t,
                        rotary_components: &comps_t,
                        rotary_frequencies: &freqs_t,
                        rotary_amplitudes: &amps_t,
                        coordinates: &coords_t,
                        visible: vis_cur,
                        fresh: &fresh_t,
                        destinations: &dest_no,
                        history_key_codes: &mut kc,
                        history_key_coefficients: &mut kp,
                        history_value_codes: &mut vc,
                        history_value_coefficients: &mut vp,
                        form: &form_t,
                        epsilon: 1e-6,
                        scale: (w as f32).powf(-0.5),
                        gate_function: 0,
                        slab_rows: slab_rows as u32,
                    },
                )
                .unwrap()
                .value,
        );

        let k_inst = declared::prepared(&device, &entry, &nano_spec(parts, span, 1)).unwrap();
        let mut graph = device.native_graph();
        let mut port = |t: &Tensor| graph.port(t.element(), &t.extents()).unwrap();
        let q_p = port(&q_t);
        let gate_p = port(&gate_t);
        let k_p = port(&k_t);
        let v_p = port(&v_t);
        let qn_p = port(&qn_t);
        let kn_p = port(&kn_t);
        let vn_p = port(&vn_t);
        let sinks_p = port(&sinks_t);
        let comps_p = port(&comps_t);
        let freqs_p = port(&freqs_t);
        let amps_p = port(&amps_t);
        let coords_p = port(&coords_t);
        let vis_p = port(vis_cur);
        let fresh_p = port(&fresh_t);
        let dest_p = port(&dest_no);
        let form_p = port(&form_t);
        let mut n_kc_p = port(&n_kc);
        let mut n_kp_p = port(&n_kp);
        let mut n_vc_p = port(&n_vc);
        let mut n_vp_p = port(&n_vp);
        let mut kc_p = port(&kc);
        let mut kp_p = port(&kp);
        let mut vc_p = port(&vc);
        let mut vp_p = port(&vp);

        let out0 = graph
            .enqueue(
                &k_inst,
                attention_decode_k8v4::WorkflowArgs {
                    query: q_p.tensor().into(),
                    gate: gate_p.tensor().into(),
                    key: k_p.tensor().into(),
                    value: v_p.tensor().into(),
                    query_norm: qn_p.tensor().into(),
                    key_norm: kn_p.tensor().into(),
                    value_norm: vn_p.tensor().into(),
                    sinks: sinks_p.tensor().into(),
                    rotary_components: comps_p.tensor().into(),
                    rotary_frequencies: freqs_p.tensor().into(),
                    rotary_amplitudes: amps_p.tensor().into(),
                    coordinates: coords_p.tensor().into(),
                    visible: vis_p.tensor().into(),
                    fresh: fresh_p.tensor().into(),
                    destinations: dest_p.tensor().into(),
                    history_key_codes: n_kc_p.tensor_mut().into(),
                    history_key_coefficients: n_kp_p.tensor_mut().into(),
                    history_value_codes: n_vc_p.tensor_mut().into(),
                    history_value_coefficients: n_vp_p.tensor_mut().into(),
                    form: form_p.tensor().into(),
                    epsilon: 1e-6f32.into(),
                    scale: (w as f32).powf(-0.5).into(),
                    gate_function: 0i32.into(),
                    slab_rows: (slab_rows as u32).into(),
                },
            )
            .unwrap();
        graph.export(&out0.value).unwrap();

        let out1 = graph
            .enqueue(
                &k_inst,
                attention_decode_k8v4::WorkflowArgs {
                    query: q_p.tensor().into(),
                    gate: gate_p.tensor().into(),
                    key: k_p.tensor().into(),
                    value: v_p.tensor().into(),
                    query_norm: qn_p.tensor().into(),
                    key_norm: kn_p.tensor().into(),
                    value_norm: vn_p.tensor().into(),
                    sinks: sinks_p.tensor().into(),
                    rotary_components: comps_p.tensor().into(),
                    rotary_frequencies: freqs_p.tensor().into(),
                    rotary_amplitudes: amps_p.tensor().into(),
                    coordinates: coords_p.tensor().into(),
                    visible: vis_p.tensor().into(),
                    fresh: fresh_p.tensor().into(),
                    destinations: dest_p.tensor().into(),
                    history_key_codes: kc_p.tensor_mut().into(),
                    history_key_coefficients: kp_p.tensor_mut().into(),
                    history_value_codes: vc_p.tensor_mut().into(),
                    history_value_coefficients: vp_p.tensor_mut().into(),
                    form: form_p.tensor().into(),
                    epsilon: 1e-6f32.into(),
                    scale: (w as f32).powf(-0.5).into(),
                    gate_function: 0i32.into(),
                    slab_rows: (slab_rows as u32).into(),
                },
            )
            .unwrap();
        graph.export(&out1.value).unwrap();

        let plan = graph.seal().unwrap();
        let family = seismic::NativeGraphFamily::new(std::slice::from_ref(&plan), 1).unwrap();
        let arena = seismic::NativeExecutionArena::new(&charges, family.workspace_bytes()).unwrap();
        let mut slot = family
            .new_slot_in(&charges, &arena, &[family.upload_bytes()])
            .unwrap();

        // 15 idle-wakeup bursts of 30 iterations each.
        for iter in 0..450usize {
            if iter % 30 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            let mut bindings = plan.bindings();
            for (pp, tt) in [
                (&q_p, &q_t),
                (&gate_p, &gate_t),
                (&k_p, &k_t),
                (&v_p, &v_t),
                (&qn_p, &qn_t),
                (&kn_p, &kn_t),
                (&vn_p, &vn_t),
                (&sinks_p, &sinks_t),
                (&comps_p, &comps_t),
                (&freqs_p, &freqs_t),
                (&amps_p, &amps_t),
                (&coords_p, &coords_t),
                (&vis_p, vis_cur),
                (&fresh_p, &fresh_t),
                (&dest_p, &dest_no),
                (&form_p, &form_t),
                (&n_kc_p, &n_kc),
                (&n_kp_p, &n_kp),
                (&n_vc_p, &n_vc),
                (&n_vp_p, &n_vp),
                (&kc_p, &kc),
                (&kp_p, &kp),
                (&vc_p, &vc),
                (&vp_p, &vp),
            ] {
                bindings.set(&charges, pp, tt).unwrap();
            }
            let mut seq = device.native_sequence(seismic::NativeQueue::Compute);
            let mut active = slot.activate(&plan).unwrap();
            let outputs = active
                .attach(bindings, plan.new_outputs(&charges).unwrap())
                .unwrap()
                .queue(&mut seq)
                .unwrap();
            seq.submit().unwrap().wait().unwrap();
            let vals = bf16_values(&outputs.exported(&out1.value).unwrap());
            let nf = vals.iter().filter(|v| !v.is_finite()).count();
            let max_d = vals
                .iter()
                .zip(&ref_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                nf, 0,
                "{label} iter={iter}: {nf}/{} non-finite outputs (stale poisoned scratch leaked)",
                vals.len()
            );
            assert!(
                max_d <= 0.1,
                "{label} iter={iter}: max diff vs MATRIX=0 reference was {max_d}"
            );
        }
    }
}

/// Regression for missing `prefill_operand<KeyOperand>` F16 clamp in Metal
/// `decode_matrix` / `decode_matrix_fresh` / `decode_shared`:
/// BF16 queries with `|q| > 65504` (`NQ = 0`, `A = bf16`) must clamp to
/// `[-65504, 65504]` instead of overflowing `half` to `±Inf` (which turns
/// scores into `±Inf`/`NaN` and either produces `NaN` or silently zeros heads).
#[test]
fn affine_k8v4_decode_large_bf16_query_stays_finite() {
    let Some(device) = metal_device() else {
        return;
    };
    let kv = 1usize;
    let g = 16usize;
    let p = 0usize;
    let s = 256usize;
    let w = 2 * p + s;
    let history_rows = 64usize;
    let geom = Geometry { kv, g, p, s };
    let spec = NativeSpecialization::new()
        .with_static("KV", kv as u64)
        .with_static("G", g as u64)
        .with_static("P", p as u64)
        .with_static("S", s as u64)
        .with_static("I", 0)
        .with_static("U", 0)
        .with_static("F", 1)
        .with_static("NQ", 0)
        .with_static("N", 0)
        .with_static("NV", 0)
        .with_static("KC", (w as u64) * (KEY_BITS as u64) / 32)
        .with_static("VC", (w as u64) * (VALUE_BITS as u64) / 32)
        .with_static("KP", coefficient_elements(w) as u64)
        .with_static("VP", coefficient_elements(w) as u64)
        .with_static("SK", 0)
        .with_static("RA", 0)
        .with_static("RT", 0)
        .with_static("RO", 0)
        .with_static("VK", 0)
        .with_param("SPAN", 32)
        .with_param("PARTS", 64)
        .with_param("MATRIX", 1)
        .with_param("HEAD_BAND", 0)
        .with_param("TOKENS", 1)
        .with_param("SIMDS", 4)
        .with_param("SLICES", 1)
        .with_param("KEYS", 16);
    let entry = attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements {
        A: Element::bf16(),
    });
    let kernel = declared::prepared(&device, &entry, &spec).unwrap();
    let charges = seismic::Charges::tally(&device);
    let mut hist_k = vec![0.0f32; history_rows * kv * w];
    let mut hist_v = vec![0.1f32; history_rows * kv * w];
    for r in 0..history_rows {
        hist_k[r * w + 1] = if r % 3 == 0 {
            1.0
        } else if r % 3 == 1 {
            -1.0
        } else {
            0.0
        };
        hist_k[r * w + 2] = 0.5;
        hist_v[r * w + 2] = 0.25;
    }
    let planes = Planes::encode(geom, &hist_k, &hist_v);
    let slabs = crate::common::slab_tensor(
        &device,
        history_rows as u64,
        history_rows as u64,
        &[
            SlabRegion {
                element: Element::u32(),
                row_shape: vec![kv as u64, (w / 4) as u64],
            },
            SlabRegion {
                element: Element::f16(),
                row_shape: vec![kv as u64, coefficient_elements(w) as u64],
            },
            SlabRegion {
                element: Element::u32(),
                row_shape: vec![kv as u64, (w / 8) as u64],
            },
            SlabRegion {
                element: Element::f16(),
                row_shape: vec![kv as u64, coefficient_elements(w) as u64],
            },
        ],
    );
    slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
    for (region, bytes) in [
        planes
            .key_codes
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        planes
            .key_coefficients
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        planes
            .value_codes
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        planes
            .value_coefficients
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    ]
    .into_iter()
    .enumerate()
    {
        slabs
            .region_rows(region, 0, history_rows as u64)
            .unwrap()
            .write_from_host(&bytes)
            .unwrap();
    }
    let mut kc = slabs.logical_region(0).unwrap();
    let mut kp = slabs.logical_region(1).unwrap();
    let mut vc = slabs.logical_region(2).unwrap();
    let mut vp = slabs.logical_region(3).unwrap();

    let mut q_data = vec![0.1f32; kv * g * w];
    q_data[1] = 80_000.0;
    q_data[w + 1] = -90_000.0;
    let q = bf16_tensor(&device, &[1, kv * g, w], &q_data);
    let gate = bf16_tensor(&device, &[1, kv * g, 0], &[]);
    let k = bf16_tensor(&device, &[1, 1, kv * w], &vec![0.0f32; kv * w]);
    let v = bf16_tensor(&device, &[1, 1, kv * w], &vec![0.1f32; kv * w]);
    let qn = f32_tensor(&device, &[0, w], &[]);
    let kn = f32_tensor(&device, &[0, w], &[]);
    let vn = f32_tensor(&device, &[0, w], &[]);
    let sinks = f32_tensor(&device, &[0, kv * g], &[]);
    let comps = i32_tensor(&device, &[0], &[]);
    let freqs = f32_tensor(&device, &[0], &[]);
    let amps = f32_tensor(&device, &[0], &[]);
    let coords = i32_tensor(&device, &[1, 4], &[32, 0, 0, 0]);
    let vis = i32_tensor(&device, &[1, 1, 2], &[0, 32]);
    let fresh = i32_tensor(&device, &[1, 2], &[0, 1]);
    let dest = i32_tensor(&device, &[1], &[32]);
    let form = half_split_layout(&device);

    let out = kernel
        .call(
            &charges,
            attention_decode_k8v4::Args {
                query: &q,
                gate: &gate,
                key: &k,
                value: &v,
                query_norm: &qn,
                key_norm: &kn,
                value_norm: &vn,
                sinks: &sinks,
                rotary_components: &comps,
                rotary_frequencies: &freqs,
                rotary_amplitudes: &amps,
                coordinates: &coords,
                visible: &vis,
                fresh: &fresh,
                destinations: &dest,
                history_key_codes: &mut kc,
                history_key_coefficients: &mut kp,
                history_value_codes: &mut vc,
                history_value_coefficients: &mut vp,
                form: &form,
                epsilon: 1e-6,
                scale: (w as f32).powf(-0.5),
                gate_function: 0,
                slab_rows: history_rows as u32,
            },
        )
        .unwrap()
        .value;
    let vals = bf16_values(&out);
    let nf = vals.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(
        nf,
        0,
        "BF16 query |q| > 65504 produced {nf}/{} nonfinite outputs",
        vals.len()
    );
    assert!(
        (vals[2] - 0.25).abs() < 0.05 && (vals[w + 2] - 0.25).abs() < 0.05,
        "BF16 query |q| > 65504 corrupted head output (expected ~0.25, got head0={} head1={})",
        vals[2],
        vals[w + 2]
    );
}

/// Static regression guard: Metal attention, vision, and recurrent chunk
/// kernels stage `simdgroup_matrix` outputs through threadgroup scratch via
/// `simdgroup_store` instead of scattered direct `thread_elements()` device
/// stores (which intermittently dropped upper-half-simdgroup writes on Metal 4).
#[test]
fn metal_prefill_and_sibling_kernels_stage_simdgroup_outputs() {
    let strip_line_comments = |src: &str| -> String {
        src.lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let attention = strip_line_comments(include_str!("../kernels/metal/lib/attention/attention.h"));
    assert!(
        !attention.contains("partials[slot * W + window_first + d * 8 + self.fn + e] = self.output[d].thread_elements()[e]"),
        "prefill_fragments::store must stage output fragments via simdgroup_store, not direct thread_elements() device stores"
    );
    assert!(
        !attention.contains("self.output[d].thread_elements()[e] * inverse"),
        "prefill_fragments::store direct path must stage output fragments via simdgroup_store"
    );
    let rel_bias = strip_line_comments(include_str!("../kernels/metal/attention_rel_bias.metal"));
    assert!(
        !rel_bias.contains("out_frag[d].thread_elements()[e] * inv_denom")
            && !rel_bias.contains("out_frag[d].thread_elements()[0],"),
        "attention_rel_bias.metal must stage out_frag via simdgroup_store, not direct thread_elements() device stores"
    );
    let vision = strip_line_comments(include_str!("../kernels/metal/lib/vision/vision.h"));
    assert!(
        !vision.contains("output[d].thread_elements()[e] * inverse"),
        "vision::attend must stage output fragments via simdgroup_store, not direct thread_elements() device stores"
    );
    let dp_chunk = strip_line_comments(include_str!("../kernels/metal/delta_product_chunk.metal"));
    assert!(
        !dp_chunk.contains("float2(output[p][h].thread_elements()[0], output[p][h].thread_elements()[1])"),
        "delta_product_chunk.metal must stage output fragments via simdgroup_store"
    );
    let rec_chunk = strip_line_comments(include_str!("../kernels/metal/lib/recurrent/chunk.h"));
    assert!(
        !rec_chunk.contains("float2(output[p][h].thread_elements()[0], output[p][h].thread_elements()[1])"),
        "lib/recurrent/chunk.h must stage output fragments via simdgroup_store"
    );
}

/// Static regression guard for Issue #606 on Metal 3 & Metal 4 (`PREFILL_DIRECT == 1`
/// and `PREFILL_COISSUE == 1`):
/// - `prefill_direct::windows` must bound partial/gapped boundary tiles so
///   unwritten or recycled historical KV slab rows never enter
///   `product.run(p, v, output)` (`0.0 * NaN/Inf = NaN`), and must guard
///   `statistics[slot_index * 2]` writes to a single lane per row on window 0.
/// - `prefill_coissue::products` must respect `(masked, start, first, next)`
///   and skip zero-probability/out-of-range value rows on masked steps.
/// - `prefill_coissue::recompute` must use `accumulate_masked` on non-common
///   steps.
/// - `prefill_coissue::publish` / `await` must fence cross-simdgroup
///   threadgroup memory visibility with `atomic_thread_fence`.
#[test]
fn metal_prefill_direct_guards_slab_tail_and_statistics_race() {
    let strip_line_comments = |src: &str| -> String {
        src.lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let attention = strip_line_comments(include_str!("../kernels/metal/lib/attention/attention.h"));
    let start = attention
        .find("struct prefill_direct {")
        .expect("prefill_direct must exist in attention.h");
    let end = attention[start..]
        .find("#define PREFILL_EXCHANGE")
        .expect("PREFILL_EXCHANGE follows prefill_direct");
    let direct = &attention[start..start + end];
    assert!(
        direct.contains("int valid_lo, int valid_hi, uint seen_mask")
            && direct.contains("if (valid_lo == 0 && valid_hi == int(KEYS) && seen_mask == 0xffffu)")
            && direct.matches("first - start, next - start").count() >= 2,
        "prefill_direct::windows must pass valid_lo/valid_hi/seen_mask to absorb and skip v_tensor matmul on partial or gapped KV slab tiles"
    );
    assert!(
        direct.contains("if ((lane & 9u) == 0u && window == 0u)"),
        "prefill_direct::windows must guard statistics stores to one lane per row on window 0"
    );

    let coissue_start = attention
        .find("struct prefill_coissue {")
        .expect("prefill_coissue must exist in attention.h");
    let coissue_end = attention[coissue_start..]
        .find("#ifndef PREFILL_SELECTED")
        .expect("PREFILL_SELECTED follows prefill_coissue");
    let coissue = &attention[coissue_start..coissue_start + coissue_end];
    assert!(
        coissue.contains("const int valid_lo = first - start;")
            && coissue.contains("const int valid_hi = next - start;")
            && coissue.contains("(probs.x | probs.y | probs.z | probs.w) != 0u"),
        "prefill_coissue::products must guard masked steps against out-of-range and zero-probability value rows"
    );
    assert!(
        coissue.contains("Form::accumulate_masked("),
        "prefill_coissue::recompute must use accumulate_masked on non-common steps"
    );
    assert!(
        coissue
            .matches("metal::atomic_thread_fence(metal::mem_flags::mem_threadgroup, metal::memory_order_seq_cst,")
            .count()
            >= 2,
        "prefill_coissue::publish and await must fence threadgroup memory across simdgroups"
    );
}

/// Regression test for Issue #606: Metal `attention_prefill_k8v4` under
/// `DIRECT = 1, COISSUE = 1` and `DIRECT = 1, COISSUE = 0` (as well as staged
/// `DIRECT = 0`) on Gemma 4 26B A4B geometries (`W = 256` SWA `KV=8, G=2` and
/// `W = 512` full `KV=2, G=8`) must never produce NaN/Inf when unwritten or
/// recycled KV slab tail/head/gap rows hold NaN/Inf F16 coefficients.
#[test]
fn metal_coissue_and_direct_prefill_isolate_poisoned_kv_slab_tails_and_gaps() {
    let Some(device) = metal_device() else {
        return;
    };
    let poison_unseen_history = |encoded: &mut Encoded| {
        let geometry = encoded.case.geometry;
        let t = encoded.case.history_rows;
        let mut live = vec![false; t];
        for pair in encoded.case.visible.chunks_exact(2) {
            let lo = pair[0].max(0) as usize;
            let hi = (pair[1].max(0) as usize).min(t);
            if lo < hi {
                live[lo..hi].fill(true);
            }
        }
        for &dst in &encoded.case.destinations {
            if dst >= 0 && (dst as usize) < t {
                live[dst as usize] = true;
            }
        }
        let w = geometry.w();
        let kw = w * KEY_BITS as usize / 32;
        let vw = w * VALUE_BITS as usize / 32;
        let coeff = coefficient_elements(w);
        let poisons = [0x7e00u16, 0x7c00u16, 0xfc00u16]; // f16 NaN, +Inf, -Inf
        for row in 0..t {
            if live[row] {
                continue;
            }
            for head in 0..geometry.kv {
                let vector = row * geometry.kv + head;
                for i in 0..kw {
                    encoded.planes.key_codes[vector * kw + i] = 0xa5a5_5a5a;
                }
                for i in 0..vw {
                    encoded.planes.value_codes[vector * vw + i] = 0x5a5a_a5a5;
                }
                for i in 0..coeff {
                    let bits = poisons[(row + head + i) % poisons.len()];
                    encoded.planes.key_coefficients[vector * coeff + i] = bits;
                    encoded.planes.value_coefficients[vector * coeff + i] = bits;
                }
            }
        }
    };

    for geometry in [GEMMA26_SLIDING, GEMMA26_FULL] {
        let mut cases: Vec<(&'static str, Case)> = Vec::new();
        // 1. Non-multiple-of-32 M and unaligned history tails (single-round, HT <= 3).
        for &(m, hist_lo, hist_hi, seed) in &[
            (17usize, 0i32, 53i32, 6061u64),
            (19, 13, 275, 6062),
            (25, 0, 307, 6063),
            (35, 19, 531, 6064),
            (67, 0, 509, 6065),
        ] {
            let rows = (0..m)
                .map(|r| Row {
                    spans: vec![(hist_lo, hist_hi)],
                    fresh: (0, r as i32 + 1),
                    destination: -1,
                    position: hist_hi + r as i32,
                })
                .collect::<Vec<_>>();
            cases.push((
                "unaligned-tail",
                Case::new(geometry, 768, 1, &rows, seed),
            ));
        }

        // 2. Wrapped sliding window across 2 spans (HT = 5 tiles, unaligned bounds).
        {
            let m = 25usize;
            let rows = (0..m)
                .map(|r| Row {
                    spans: vec![(533 + r as i32, 1024), (0, 147 + r as i32)],
                    fresh: (0, r as i32 + 1),
                    destination: -1,
                    position: 1171 + r as i32,
                })
                .collect::<Vec<_>>();
            cases.push((
                "wrapped-swa-2span",
                Case::new(geometry, 1280, 2, &rows, 6066),
            ));
        }

        // 3. Multi-request gap inside a single query tile (poisoned gap [41, 83) + tail [129, 256)).
        {
            let m = 19usize;
            let rows = (0..m)
                .map(|r| {
                    if r < 8 {
                        Row {
                            spans: vec![(0, 41)],
                            fresh: (0, r as i32 + 1),
                            destination: -1,
                            position: 41 + r as i32,
                        }
                    } else {
                        Row {
                            spans: vec![(83, 129)],
                            fresh: (8, r as i32 + 1),
                            destination: -1,
                            position: 46 + (r - 8) as i32,
                        }
                    }
                })
                .collect::<Vec<_>>();
            cases.push((
                "intra-tile-gap",
                Case::new(geometry, 512, 1, &rows, 6067),
            ));
        }

        // 4. Multi-round DIRECT (HT = 5 tiles > WINDOW at M = 7 for W=256 or HT = 12 for W=512).
        {
            let (m, store, hi) = if geometry.w() == 256 {
                (7usize, 1536usize, 1261i32)
            } else {
                (17usize, 4096usize, 3053i32)
            };
            let rows = (0..m)
                .map(|r| Row {
                    spans: vec![(19, hi)],
                    fresh: (0, r as i32 + 1),
                    destination: -1,
                    position: hi + r as i32,
                })
                .collect::<Vec<_>>();
            cases.push((
                "multi-round-poisoned",
                Case::new(geometry, store, 1, &rows, 6068),
            ));
        }

        let heads = single_head_group(geometry.g);
        let coissue_qt = if geometry.w() == 512 { 8 } else { 16 };
        let configs = [
            vec![
                ("QT", coissue_qt),
                ("HEADS", 1),
                ("SPLIT_GROUPS", 256),
                ("DIRECT", 1),
                ("COISSUE", 1),
            ],
            vec![
                ("QT", coissue_qt),
                ("HEADS", 1),
                ("SPLIT_GROUPS", 1),
                ("DIRECT", 1),
                ("COISSUE", 1),
            ],
            vec![
                ("QT", 16),
                ("HEADS", heads),
                ("SPLIT_GROUPS", 256),
                ("DIRECT", 1),
                ("COISSUE", 0),
            ],
            vec![
                ("QT", 16),
                ("HEADS", heads),
                ("SPLIT_GROUPS", 256),
                ("DIRECT", 0),
                ("COISSUE", 0),
            ],
        ];

        for (tag, case) in cases {
            let mut encoded = Encoded::new(case);
            let (expected_gated, _) = encoded.expected();
            poison_unseen_history(&mut encoded);
            for config in &configs {
                let mut bound = Bound::new(&device, &encoded);
                let gated = prefill_kernel(&device, geometry, config)
                    .call(&bound.charges, prefill_args!(bound, encoded.case))
                    .unwrap()
                    .value;
                let actual = bf16_values(&gated);
                let label = format!(
                    "issue606 {tag} kv={} g={} w={} M={} {config:?}",
                    geometry.kv,
                    geometry.g,
                    geometry.w(),
                    encoded.case.rows
                );
                assert!(
                    actual.iter().all(|v| v.is_finite()),
                    "{label}: poisoned KV slab produced non-finite output!"
                );
                for (idx, (&a, &e)) in actual.iter().zip(&expected_gated).enumerate() {
                    let tol = 1.0e-2 + 1.0e-2 * e.abs();
                    assert!(
                        (a - e).abs() <= tol,
                        "{label}: idx {idx} got {a} expected {e} (tol {tol})"
                    );
                }
            }
        }
    }
}

/// Regression test for small-M DIRECT underflow / division-by-zero in
/// `attention.seismic` (`SPARE`/`WINDOW`/`ROUND`) and `history_window::in`:
/// verifies `M = 1..=5` executes cleanly with both `COISSUE = 1` and
/// `COISSUE = 0` on Gemma 4 26B A4B geometries across single-round and
/// multi-round histories.
#[test]
fn metal_direct_prefill_small_m_never_underflows_window_or_round() {
    let Some(device) = metal_device() else {
        return;
    };
    for geometry in [GEMMA26_SLIDING, GEMMA26_FULL] {
        let heads = single_head_group(geometry.g);
        let coissue_qt = if geometry.w() == 512 { 8 } else { 16 };
        let configs = [
            vec![
                ("QT", coissue_qt),
                ("HEADS", 1),
                ("SPLIT_GROUPS", 256),
                ("DIRECT", 1),
                ("COISSUE", 1),
            ],
            vec![
                ("QT", coissue_qt),
                ("HEADS", 1),
                ("SPLIT_GROUPS", 512),
                ("DIRECT", 1),
                ("COISSUE", 1),
            ],
            vec![
                ("QT", 16),
                ("HEADS", heads),
                ("SPLIT_GROUPS", 256),
                ("DIRECT", 1),
                ("COISSUE", 0),
            ],
            vec![
                ("QT", 16),
                ("HEADS", heads),
                ("SPLIT_GROUPS", 512),
                ("DIRECT", 1),
                ("COISSUE", 0),
            ],
        ];
        for m in 1..=5usize {
            for &(store, hi, seed) in &[(512usize, 307i32, 6100u64 + m as u64), (1280, 1083, 6200 + m as u64)] {
                let rows = (0..m)
                    .map(|r| Row {
                        spans: vec![(0, hi)],
                        fresh: (0, r as i32 + 1),
                        destination: -1,
                        position: hi + r as i32,
                    })
                    .collect::<Vec<_>>();
                let encoded = Encoded::new(Case::new(geometry, store, 1, &rows, seed));
                let (expected_gated, _) = encoded.expected();
                for config in &configs {
                    let mut bound = Bound::new(&device, &encoded);
                    let gated = prefill_kernel(&device, geometry, config)
                        .call(&bound.charges, prefill_args!(bound, encoded.case))
                        .unwrap()
                        .value;
                    let actual = bf16_values(&gated);
                    let label = format!(
                        "small-M direct kv={} g={} w={} M={m} hi={hi} {config:?}",
                        geometry.kv,
                        geometry.g,
                        geometry.w()
                    );
                    assert!(
                        actual.iter().all(|v| v.is_finite()),
                        "{label}: non-finite output!"
                    );
                    for (idx, (&a, &e)) in actual.iter().zip(&expected_gated).enumerate() {
                        let tol = 1.0e-2 + 1.0e-2 * e.abs();
                        assert!(
                            (a - e).abs() <= tol,
                            "{label}: idx {idx} got {a} expected {e} (tol {tol})"
                        );
                    }
                }
            }
        }
    }
}
