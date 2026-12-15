//! Generate independent code planes, then check the registry's offsets and decoder.
use super::Rng;
use seismic_lang::registry::{self, f16_bits, RepresentationKind};
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits >> 15 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * if exponent == 0 {
        mantissa * 2f32.powi(-24)
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
    }
}
impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Repr {
    Q4k,
    Q5k,
    Q6k,
    Q8,
}
impl Repr {
    fn storage(self) -> seismic_lang::ids::RepresentationId {
        let name = match self {
            Self::Q4k => "q4k",
            Self::Q5k => "q5k",
            Self::Q6k => "q6k",
            Self::Q8 => "q8g32s",
        };
        registry::storage(name, registry::Layout::Rows16).unwrap()
    }
}
/// Plane byte offsets of one row, in the frozen rows16 order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Planes {
    stride: usize,
    codes: usize,
    high: usize,
    scales: usize,
    supers: usize,
}

fn planes(repr: Repr, k: usize) -> Planes {
    let blocks = k.div_ceil(256);
    let mut planes = Planes::default();
    let mut at = 0;
    let mut place = |bytes: usize| {
        let offset = at;
        at += bytes.div_ceil(16) * 16;
        offset
    };
    match repr {
        Repr::Q4k => {
            planes.codes = place(128 * blocks);
            planes.scales = place(12 * blocks);
            planes.supers = place(4 * blocks);
        }
        Repr::Q5k => {
            planes.codes = place(128 * blocks);
            planes.high = place(32 * blocks);
            planes.scales = place(12 * blocks);
            planes.supers = place(4 * blocks);
        }
        Repr::Q6k => {
            planes.codes = place(128 * blocks);
            planes.high = place(64 * blocks);
            planes.scales = place(16 * blocks);
            planes.supers = place(2 * blocks);
        }
        Repr::Q8 => {
            let groups = k.div_ceil(32);
            planes.codes = place(32 * groups);
            planes.supers = place(2 * groups);
        }
    }
    planes.stride = at;
    planes
}

fn put_bits(bytes: &mut [u8], bit: usize, width: usize, value: u32) {
    for i in 0..width {
        if (value >> i) & 1 != 0 {
            bytes[(bit + i) / 8] |= 1 << ((bit + i) % 8);
        }
    }
}
/// A random weight built in rows16 directly, in the frozen plane order
/// (`planes`).
fn rows16_weight(repr: Repr, rows: usize, k: usize, rng: &mut Rng, scale: f32) -> (Vec<u8>, Vec<f32>) {
    let p = planes(repr, k);
    let mut bytes = vec![0u8; p.stride * rows];
    let mut values = vec![0f32; rows * k];
    for r in 0..rows {
        let row = &mut bytes[r * p.stride..(r + 1) * p.stride];
        let out = &mut values[r * k..(r + 1) * k];
        match repr {
            Repr::Q4k | Repr::Q5k => {
                let bits = if repr == Repr::Q4k { 4 } else { 5 };
                let center = if bits == 5 { 15.5 } else { 7.5 };
                for block in 0..k.div_ceil(256) {
                    let d_value = scale / (center * 32.0) * (0.5 + rng.fraction());
                    let d = f16_bits(d_value);
                    let dmin = f16_bits(d_value * center * (0.75 + 0.5 * rng.fraction()));
                    row[p.supers + 4 * block..p.supers + 4 * block + 2].copy_from_slice(&d.to_le_bytes());
                    row[p.supers + 4 * block + 2..p.supers + 4 * block + 4]
                        .copy_from_slice(&dmin.to_le_bytes());
                    for group in 0..8 {
                        let local = rng.below(64);
                        let minimum = rng.below(64);
                        let fields = &mut row[p.scales + 12 * block..p.scales + 12 * block + 12];
                        put_bits(fields, 12 * group, 6, local);
                        put_bits(fields, 12 * group + 6, 6, minimum);
                        let group_scale = f16_to_f32(d) * local as f32;
                        let group_bias = -(f16_to_f32(dmin) * minimum as f32);
                        for i in 0..32 {
                            let column = 256 * block + 32 * group + i;
                            let code = rng.below(1 << bits);
                            put_bits(&mut row[p.codes..], 4 * column, 4, code & 15);
                            if bits == 5 {
                                put_bits(&mut row[p.high..], column, 1, code >> 4);
                            }
                            if column < k {
                                out[column] = group_scale.mul_add(code as f32, group_bias);
                            }
                        }
                    }
                }
            }
            Repr::Q6k => {
                for block in 0..k.div_ceil(256) {
                    let d = f16_bits(scale / 32.0 / 48.0 * (0.5 + rng.fraction()));
                    row[p.supers + 2 * block..p.supers + 2 * block + 2].copy_from_slice(&d.to_le_bytes());
                    for group in 0..16 {
                        let local = (rng.below(255) as i32 - 127) as i8;
                        row[p.scales + 16 * block + group] = local as u8;
                        let group_scale = f16_to_f32(d) * f32::from(local);
                        for i in 0..16 {
                            let column = 256 * block + 16 * group + i;
                            let code = rng.below(64);
                            put_bits(&mut row[p.codes..], 4 * column, 4, code & 15);
                            put_bits(&mut row[p.high..], 2 * column, 2, code >> 4);
                            if column < k {
                                out[column] = group_scale * (code as i32 - 32) as f32;
                            }
                        }
                    }
                }
            }
            Repr::Q8 => {
                for group in 0..k / 32 {
                    let factor = f16_bits(scale / 96.0 * (0.5 + rng.fraction()));
                    row[p.supers + 2 * group..p.supers + 2 * group + 2]
                        .copy_from_slice(&factor.to_le_bytes());
                    for i in 0..32 {
                        let column = 32 * group + i;
                        let code = (rng.below(255) as i32 - 127) as i8;
                        row[p.codes + column] = code as u8;
                        out[column] = f16_to_f32(factor) * f32::from(code);
                    }
                }
            }
        }
    }
    (bytes, values)
}
#[test]
fn rows16_builder_matches_the_registry_layout_and_decode() {
    for repr in [Repr::Q4k, Repr::Q5k, Repr::Q6k, Repr::Q8] {
        let k = 512;
        let (bytes, values) = rows16_weight(repr, 3, k, &mut Rng::new(1), 1.);
        let info = registry::representation_info(repr.storage());
        let RepresentationKind::PackedRows(layout) = &info.kind else {
            panic!("{repr:?} rows16")
        };
        let expected = planes(repr, k);
        assert_eq!(
            layout.row_stride_bytes(k as u64).unwrap() as usize,
            expected.stride,
            "{repr:?} stride"
        );
        for (ordinal, plane) in layout.planes.iter().enumerate() {
            let offset = layout.plane_row_offset(ordinal, k as u64).unwrap() as usize;
            let mine = match plane.name {
                "codes_lo" | "codes" => expected.codes,
                "codes_hi" => expected.high,
                "scales" => expected.scales,
                "supers" => expected.supers,
                other => panic!("unexpected plane {other}"),
            };
            assert_eq!(offset, mine, "{repr:?} plane {}", plane.name);
        }
        let decoded = seismic_lang::interp::TensorData::encoded(repr.storage(), vec![3, k], bytes)
            .unwrap()
            .values()
            .unwrap();
        for (i, (oracle, host)) in decoded.iter().zip(&values).enumerate() {
            assert_eq!(*oracle as f32, *host, "{repr:?} value {i}");
        }
    }
}
