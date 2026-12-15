use seismic_lang::registry::{f16_bits, f16_to_f32};
const KEY_BITS: u32 = 8;
const VALUE_BITS: u32 = 4;
/// Values per (scale, zero) pair: the codec's group (model-state
/// `AFFINE_GROUP`).
const GROUP: usize = 32;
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
        let zero = f16_bits(low);
        let scale = f16_bits((high - low) / levels as f32);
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

impl Planes {
    fn new(case: &Case) -> Self {
        Self::encode(case.geometry, &case.history_key, &case.history_value)
    }
    fn planes(&self, w: usize) -> Vec<run::Plane> {
        let codes = |bits: u32, v: &[u32]| run::Plane {
            element: seismic::Element::u32(),
            width: w * bits as usize / 32,
            bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let coeff = |v: &[u16]| run::Plane {
            element: seismic::Element::f16(),
            width: coefficient_elements(w),
            bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        vec![
            codes(KEY_BITS, &self.key_codes),
            coeff(&self.key_coefficients),
            codes(VALUE_BITS, &self.value_codes),
            coeff(&self.value_coefficients),
        ]
    }
    fn from_observed(o: &run::Observed) -> Self {
        let words = |i: usize| {
            o.history[i]
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        let halves = |i: usize| {
            o.history[i]
                .chunks_exact(2)
                .map(|x| u16::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        Self {
            key_codes: words(0),
            key_coefficients: halves(1),
            value_codes: words(2),
            value_coefficients: halves(3),
        }
    }
}
