//! E4M3 decode on every device against the format's reference decode, bit
//! for bit (`mxfp8g32`: E4M3 codes under one E8M0 scale per 32; `fp8g128`:
//! under one F32 scale per 128): every byte code (NaN, ±0, subnormals,
//! ±448) under every E8M0 exponent, and under F32 scales across the range
//! the importer admits and below it (subnormal scales, and normal ones
//! whose 2^-9 multiple is subnormal), as a gather decodes each value alone
//! (`embedding_rows`) and as the GEMV's products take the codes
//! (`project_rows`, under BF16 and F16 activations).
//!
//! Under an F32 scale the reference value is the code's value times the
//! scale, one correctly rounded F32 product, as every device decodes it
//! (an E4M3 code is its exact value, `registry::ValueCodes::E4m3`, so no
//! scale carries a code exponent). Both NaN codes are the registry's one
//! NaN, of positive sign.
//!
//! The reference restores a weight as its E4M3 codes' values
//! (`e4m3::value`, the `float8_e4m3fn` format) times their UE8M0 scales,
//! each byte `b` read as 2^(b - 127) in F32: an F32 product, exact. The
//! host decode (`Element::decode_host`) agrees with it at every case the
//! tests take. They differ at scale byte 255 alone, which that reading
//! makes 2^128 (F32 inf) and the registry, as OCP MX's E8M0, NaN; no test
//! takes it.

mod declared;

use magnitude_ggml::Encoding;
use magnitude_kernels::{embedding_rows, project_rows};
use seismic::{BackendName, Device, Element, GgufScales, Grid, GridScale, Layout, NativeSpecialization, Tensor};
use seismic_lang::reference_math::conversion::canonical_nan;
use seismic_lang::registry::bf16_round;
use seismic_lang::types::DType;

mod e4m3;

/// A row's values: eight blocks of 32, so every byte code once.
const K: usize = 256;

/// The reference's UE8M0 scale: `ldexp(1.0, bits - 127)` in
/// F32, the subnormal 2^-127 at 0 and inf at 255.
fn ue8m0(bits: u8) -> f32 {
    let exponent = i32::from(bits) - 127;
    (2f64.powi(exponent)) as f32
}

/// Whether `device` keeps F32 subnormals, as operands and results. CUDA's
/// natives compile with `--ftz=false`; Metal's F32 arithmetic flushes them,
/// and NVIDIA's Vulkan without `DenormPreserve` does.
fn keeps_subnormals(device: &Device) -> bool {
    device.backend() == BackendName::Cuda
}

/// The E8M0 exponents up to `last` (at most 254, where the reference and the
/// registry agree) a device decodes every code under exactly. From 10
/// every finite code's value, at least 2^-9 2^(e - 127), is an F32 normal;
/// below it some are subnormal, which only a device that keeps subnormals
/// takes.
fn exponents(device: &Device, last: u8) -> Vec<u8> {
    assert!(last <= 254, "scale byte 255 is inf to the reference and NaN to the registry");
    let first = if keeps_subnormals(device) { 0 } else { 10 };
    (first..=last).collect()
}

/// A row's scale: an E8M0 exponent byte (`mxfp8g32`, a scale per 32
/// codes) or an F32 value (`fp8g128`, a scale per 128).
#[derive(Clone, Copy, Debug)]
enum Scale {
    E8m0(u8),
    F32(f32),
}

impl Scale {
    /// The registered grid of its kind a table is stored under: E8M0 scales
    /// per row of 32 (`gguf_f8_e4m3_e8m0_1x32`), F32 ones per 128×128 tile
    /// (`gguf_f8_e4m3_f32_128x128`).
    fn grid(self) -> Grid {
        match self {
            Self::E8m0(_) => Grid { scale: GridScale::E8m0, tile: [1, 32] },
            Self::F32(_) => Grid { scale: GridScale::F32, tile: [128, 128] },
        }
    }

    /// The rows of a tile of its grid, which share their scales.
    fn tile_rows(self) -> usize {
        self.grid().tile[0] as usize
    }

    /// Its bytes in the grid.
    fn bytes(self) -> Vec<u8> {
        match self {
            Self::E8m0(exponent) => vec![exponent],
            Self::F32(scale) => scale.to_le_bytes().to_vec(),
        }
    }

    /// The reference's value of it.
    fn value(self) -> f32 {
        match self {
            Self::E8m0(exponent) => ue8m0(exponent),
            Self::F32(scale) => scale,
        }
    }
}

/// A table of one tile of rows of its scales' grid ([`Scale::grid`]) per
/// `(scale, codes)`, every scale of one kind: each of the tile's rows the
/// codes, its every scale the scale. Its source is planar, as a file
/// stores it: every row's codes, then the grid.
struct Table {
    /// Every row of the table, with its scale.
    rows: Vec<(Scale, [u8; K])>,
    source: Vec<u8>,
}

impl Table {
    fn new(tiles: Vec<(Scale, [u8; K])>) -> Self {
        let grid = tiles[0].0.grid();
        let mut rows = Vec::new();
        let mut scales = Vec::new();
        for (scale, codes) in tiles {
            assert_eq!(scale.grid(), grid, "a table's scales are of one kind");
            rows.extend(std::iter::repeat((scale, codes)).take(scale.tile_rows()));
            for _ in 0..K / grid.tile[1] as usize {
                scales.extend(scale.bytes());
            }
        }
        let source = rows.iter().flat_map(|(_, codes)| *codes).chain(scales).collect();
        Self { rows, source }
    }

    fn shape(&self) -> [u64; 2] {
        [self.rows.len() as u64, K as u64]
    }

    /// The reference values of the table, row-major: each code's value
    /// times its row's scale, one F32 product.
    fn values(&self) -> Vec<f32> {
        self.rows
            .iter()
            .flat_map(|(scale, codes)| codes.map(|code| e4m3::value(code) * scale.value()))
            .collect()
    }

    /// Which of `values` `device` decodes exactly, row-major: every value
    /// on a device that keeps subnormals; elsewhere a value whose scale is
    /// not subnormal and whose exact product is not tiny (nonzero and below
    /// 2^-126 before rounding, which a flushing device's declared arithmetic
    /// takes to zero even where it rounds up to 2^-126).
    fn kept(&self, device: &Device) -> Vec<bool> {
        let keeps = keeps_subnormals(device);
        self.rows
            .iter()
            .flat_map(|(scale, codes)| {
                codes.map(|code| {
                    let exact = (f64::from(e4m3::value(code)) * f64::from(scale.value())).abs();
                    let tiny = exact != 0.0 && exact < f64::from(f32::MIN_POSITIVE);
                    keeps || !(scale.value().is_subnormal() || tiny)
                })
            })
            .collect()
    }

    /// The table's bytes in `layout`, whose host decode is the reference
    /// values.
    fn resident(&self, layout: Layout) -> (Element, Vec<u8>) {
        let grid = self.rows[0].0.grid();
        let source = Element::gguf_packet_source(Encoding::F8E4M3, GgufScales::Grid(grid)).unwrap();
        let element = source.converted(layout, seismic::OperandRecipe::Rounded).unwrap();
        let bytes = element.repack_host(source, &self.shape(), &self.source).unwrap();
        let host = element
            .decode_host(&self.shape(), &bytes)
            .unwrap()
            .into_iter()
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let every = vec![true; host.len()];
        assert_same(&format!("host decode of {} in {layout:?}", element.name()), &host, &self.values(), &every);
        (element, bytes)
    }
}

/// F32 scales whose products with every finite code stay finite
/// (`448 |s| < 2^128` for `|s| < 2^119`): zero; the least and greatest
/// subnormal, the least normal exponent under a full mantissa and
/// `(1 + 2^-23) 2^-118`, below the range the importer admits, where a
/// scale's 2^-9 multiple is no longer exact; and for each binary exponent
/// from -117 (the least admitted) to 118 a scale of a pseudo-random 23-bit
/// mantissa (all zeros and all ones at the two least), of alternating sign,
/// so products with most codes round.
fn f32_scales() -> Vec<Scale> {
    let mut state = 0x9e37_79b9_u32;
    let mut mantissa = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state & 0x7f_ffff
    };
    let mut scales = vec![Scale::F32(0.0)];
    for bits in [0x0000_0001, 0x807f_ffff, 0x00ff_ffff, 0x8480_0001_u32] {
        scales.push(Scale::F32(f32::from_bits(bits)));
    }
    for exponent in -117..=118i32 {
        let bits = match exponent {
            -117 => 0,
            -116 => 0x7f_ffff,
            _ => mantissa(),
        };
        let sign = if exponent % 2 == 0 { 0 } else { 1 << 31 };
        scales.push(Scale::F32(f32::from_bits(sign | (((127 + exponent) as u32) << 23) | bits)));
    }
    scales
}

/// Row `r`'s codes: `codes` rotated by 7 r, so a code meets every column
/// (and lane) across the rows.
fn rotated(codes: &[u8; K], r: usize) -> [u8; K] {
    std::array::from_fn(|k| codes[(k + 7 * r) % K])
}

/// Bit equality, where a NaN reads out of the engine as the registry's one
/// NaN whatever sign and payload the device's arithmetic gave it.
fn same(actual: f32, expected: f32) -> bool {
    if expected.is_nan() {
        actual.to_bits() == canonical_nan(DType::F32)
    } else {
        actual.to_bits() == expected.to_bits()
    }
}

/// `actual` is `expected` at each index `kept` marks.
fn assert_same(label: &str, actual: &[f32], expected: &[f32], kept: &[bool]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    assert_eq!(kept.len(), expected.len(), "{label}: kept length");
    let failures = (0..expected.len())
        .filter(|i| kept[*i] && !same(actual[*i], expected[*i]))
        .collect::<Vec<_>>();
    assert!(
        failures.is_empty(),
        "{label}: {} of {} differ; first {:?}",
        failures.len(),
        expected.len(),
        failures
            .iter()
            .take(4)
            .map(|i| (*i, format!("{:#010x}", actual[*i].to_bits()), format!("{:#010x}", expected[*i].to_bits())))
            .collect::<Vec<_>>()
    );
}

fn i32_tensor(device: &Device, shape: &[u64], values: &[i32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    Tensor::from_host(&charges, Element::i32(), shape, &bytes).unwrap()
}

fn f32_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    Tensor::from_host(&charges, Element::f32(), shape, &bytes).unwrap()
}

fn read_f32(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

/// The default specialization of an entry's native on `device` at
/// `extents` (each of its statics').
fn defaults<E: seismic::Entry>(
    device: &Device,
    entry: &seismic::BoundEntry<E>,
    statics: &[String],
    extents: &[(&str, u64)],
) -> NativeSpecialization {
    let fixed = statics.iter().fold(NativeSpecialization::new(), |fixed, name| {
        let (_, value) = extents
            .iter()
            .find(|(extent, _)| extent == name)
            .unwrap_or_else(|| panic!("static {name} has no extent"));
        fixed.with_static(name.clone(), *value)
    });
    entry.default_specialization(device, &fixed).unwrap().unwrap()
}

/// Every code under every exponent, gathered: each row's F32 values are
/// the reference's rounded to the gather's BF16 (its F32 result is the A row
/// widened), bit for bit (inf where 448 2^(e - 127) passes F32's range, NaN
/// for a NaN code, and a value below BF16's subnormals rounded as BF16
/// rounds it), in every layout a device gathers from (CUDA's streamed slots
/// too, `rows16`).
#[test]
fn e4m3_gathers_match_the_reference_at_every_code_and_exponent() {
    for device in seismic_native_tests::every_device() {
        let scales = exponents(&device, 254).into_iter().map(Scale::E8m0).collect();
        e4m3_gathers_match_the_reference_on(&device, scales);
    }
}

/// Every code under F32 scales across the admitted range (`f32_scales`),
/// gathered, as `e4m3_gathers_match_the_reference_at_every_code_and_exponent`.
#[test]
fn e4m3_gathers_match_the_reference_under_f32_scales() {
    for device in seismic_native_tests::every_device() {
        e4m3_gathers_match_the_reference_on(&device, f32_scales());
    }
}

fn e4m3_gathers_match_the_reference_on(device: &Device, scales: Vec<Scale>) {
    let charges = seismic::Charges::tally(device);
    let codes: [u8; K] = std::array::from_fn(|k| k as u8);
    let table = Table::new(
        scales
            .into_iter()
            .enumerate()
            .map(|(r, scale)| (scale, rotated(&codes, r)))
            .collect(),
    );
    let expected = table.values().into_iter().map(bf16_round).collect::<Vec<_>>();
    let kept = table.kept(device);
    let rows = table.rows.len();
    let pairs = (0..rows as i32).flat_map(|row| [row, 0]).collect::<Vec<_>>();
    let tokens = i32_tensor(device, &[rows as u64, 2], &pairs);
    let directory = i32_tensor(device, &[0, 1], &[]);
    let mut layouts = vec![device.backend().resident_layout()];
    if device.backend() == BackendName::Cuda {
        layouts.push(Layout::Rows16);
    }
    for layout in layouts {
        let (element, bytes) = table.resident(layout);
        let elements = || embedding_rows::Elements {
            EW: element,
            A: Element::bf16(),
        };
        let statics = embedding_rows::native_implementation(device)
            .unwrap()
            .unwrap()
            .statics
            .clone();
        let specialization = defaults(
            device,
            &embedding_rows::native_entry_with(elements()),
            &statics,
            &[("D", K as u64), ("RHT", 0)],
        );
        let empty_scale = Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
        let zero_rht = Tensor::from_host(&charges, Element::i32(), &[0, 0], &[]).unwrap();
        let out = declared::prepared(device, &embedding_rows::native_entry_with(elements()), &specialization)
            .unwrap()
            .call(&charges, embedding_rows::Args {
                table: &Tensor::from_host(&charges, element, &table.shape(), &bytes).unwrap(),
                tokens: &tokens,
                directory: &directory,
                table_scale: &empty_scale,
                rht: &zero_rht,
                scale: 1.0,
                normalize: 0,
                epsilon: 0.0,
            })
            .unwrap();
        assert_same(
            &format!("{:?} gather of {} from {layout:?}", device.backend(), element.name()),
            &read_f32(&out.r1),
            &expected,
            &kept,
        );
    }
}

/// Every finite code under every exponent whose values stay finite, as the
/// GEMV's products take them: a one-hot row reads one column of the weight,
/// so each output is its code's reference value exactly (+0 for either
/// zero, the sum of the row's products). A NaN code anywhere in a row makes
/// its every output NaN.
#[test]
fn e4m3_gemv_products_match_the_reference_at_every_code_and_exponent() {
    for device in seismic_native_tests::every_device() {
        // 448 2^(e - 127) is finite up to e = 245.
        let scales = exponents(&device, 245).into_iter().map(Scale::E8m0).collect();
        e4m3_gemv_products_match_the_reference_on(&device, scales, Scale::E8m0(127));
    }
}

/// Every finite code under F32 scales across the admitted range
/// (`f32_scales`), as the GEMV's products take them, as
/// `e4m3_gemv_products_match_the_reference_at_every_code_and_exponent`.
#[test]
fn e4m3_gemv_products_match_the_reference_under_f32_scales() {
    for device in seismic_native_tests::every_device() {
        e4m3_gemv_products_match_the_reference_on(&device, f32_scales(), Scale::F32(1.0));
    }
}

/// The GEMV of a table of every finite code under each of `scales`, then a
/// tile of rows of one NaN code of each sign under `one` (a scale of 1).
fn e4m3_gemv_products_match_the_reference_on(device: &Device, scales: Vec<Scale>, one: Scale) {
    let charges = seismic::Charges::tally(device);
    let finite = (0..=u8::MAX)
        .filter(|code| code & 0x7f != 0x7f)
        .chain([0x00, 0x80])
        .collect::<Vec<_>>();
    let finite: [u8; K] = finite.try_into().unwrap();
    let mut rows = scales
        .into_iter()
        .enumerate()
        .map(|(r, scale)| (scale, rotated(&finite, r)))
        .collect::<Vec<_>>();
    let nan_rows = rows.len();
    // One NaN code of each sign, among zeros.
    let mut positive = [0x00; K];
    positive[5] = 0x7f;
    let mut negative = [0x80; K];
    negative[200] = 0xff;
    rows.extend([(one, positive), (one, negative)]);
    let table = Table::new(rows);
    let nan_rows = nan_rows * one.tile_rows();
    let n = table.rows.len();
    let values = table.values();
    let kept = table.kept(device);
    let (element, bytes) = table.resident(device.backend().resident_layout());
    let weight = Tensor::from_host(&charges, element, &table.shape(), &bytes).unwrap();
    for act in [Element::bf16(), Element::f16()] {
        let elements = || project_rows::Elements {
            A: act,
            W: element,
            Y: Element::f32(),
        };
        let statics = project_rows::native_implementation(device)
            .unwrap()
            .unwrap()
            .statics
            .clone();
        let specialization = defaults(
            device,
            &project_rows::native_entry_with(elements()),
            &statics,
            &[("G", 1), ("K", K as u64), ("N", n as u64), ("WS", 0), ("WB", 0), ("RHT", 0)],
        );
        let kernel =
            declared::prepared(device, &project_rows::native_entry_with(elements()), &specialization).unwrap();
        let no_rht = Tensor::from_host(&charges, Element::i32(), &[0, 0], &[]).unwrap();
        // 1.0 in BF16 and F16.
        let one = if act == Element::bf16() { 0x3f80u16 } else { 0x3c00u16 };
        let mut actual = Vec::with_capacity(K * n);
        for column in 0..K {
            let source = (0..K)
                .flat_map(|k| (if k == column { one } else { 0 }).to_le_bytes())
                .collect::<Vec<_>>();
            let out = kernel
                .call(&charges, project_rows::Args {
                    source: &Tensor::from_host(&charges, act, &[1, K as u64], &source).unwrap(),
                    weight: &weight,
                    weight_scale: &f32_tensor(device, &[0], &[]),
                    weight_bound: &f32_tensor(device, &[0], &[]),
                    rht: &no_rht,
                })
                .unwrap()
                .value;
            actual.extend(read_f32(&out));
        }
        let expected = (0..K)
            .flat_map(|column| {
                let values = &values;
                (0..n).map(move |row| {
                    if row >= nan_rows {
                        f32::NAN
                    } else {
                        values[row * K + column] + 0.0
                    }
                })
            })
            .collect::<Vec<_>>();
        // Column-major, as `actual`.
        let kept = (0..K)
            .flat_map(|column| (0..n).map(move |row| (row, column)))
            .map(|(row, column)| row >= nan_rows || kept[row * K + column])
            .collect::<Vec<_>>();
        assert_same(
            &format!("{:?} GEMV under {act:?}", device.backend()),
            &actual,
            &expected,
            &kept,
        );
    }
}

/// MXFP8 (`mxfp8g32`) GEMM and Tall-GEMM weight staging (`HalfPacket<E8M0>`)
/// from raw bytes: preserves the full E8M0 exponent through multiplication and
/// rounds once to `half`, avoiding premature `half(scale)` overflow/underflow.
#[test]
fn e4m3_half_packet_gemm_preserves_full_e8m0_exponent() {
    use seismic_lang::registry::f16_bits;

    let f16_round = |v: f32| -> f32 {
        let bits = f16_bits(v);
        let sign = if bits >> 15 != 0 { -1.0f32 } else { 1.0f32 };
        let exp = i32::from((bits >> 10) & 0x1f);
        let mant = f32::from(bits & 0x3ff);
        if exp == 31 {
            if mant == 0.0 { sign * f32::INFINITY } else { f32::NAN }
        } else if exp == 0 {
            sign * mant * 2f32.powi(-24)
        } else {
            sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
        }
    };

    // (scale_byte, e4m3_code_byte, expected_half_as_f32)
    let cases: &[(u8, u8, f32)] = &[
        // Scale 143 = 2^16 overflows half(scale) -> inf, but 2^16 * 2^-9 = 128 fits in half.
        (143, 0x01, 128.0),
        (143, 0x81, -128.0),
        // Scale 102 = 2^-25 underflows half(scale) -> 0, but 2^-25 * 448 is a half subnormal.
        (102, 0x7e, f16_round(448.0 * 2f32.powi(-25))),
        (102, 0xfe, f16_round(-448.0 * 2f32.powi(-25))),
        // Scale 151 = 2^24 with min subnormal 2^-9 -> 32768.
        (151, 0x01, 32768.0),
        // Standard normal & negative codes at scale 127 = 2^0.
        (127, 0x38, 1.0),
        (127, 0xb8, -1.0),
        (127, 0x42, 2.5),
        (127, 0xc2, -2.5),
        (127, 0x08, 2f32.powi(-6)),
        // Scale 254 = 2^127 with +/-0 must yield 0, not NaN.
        (254, 0x00, 0.0),
        (254, 0x80, 0.0),
        // Scale 143 * 448 overflows half to +/-inf.
        (143, 0x7e, f32::INFINITY),
        (143, 0xfe, f32::NEG_INFINITY),
    ];

    let rows: Vec<(Scale, [u8; K])> = cases
        .iter()
        .enumerate()
        .map(|(idx, &(scale, code, _))| {
            let mut codes = [0x00u8; K];
            codes[idx] = code;
            (Scale::E8m0(scale), codes)
        })
        .collect();
    let n = rows.len();
    let table = Table::new(rows);

    for device in seismic_native_tests::every_device() {
        if device.backend() != BackendName::Metal {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let (element, bytes) = table.resident(device.backend().resident_layout());
        let weight = Tensor::from_host(&charges, element, &table.shape(), &bytes).unwrap();
        let entries = || project_rows::Elements {
            A: Element::f16(),
            W: element,
            Y: Element::f32(),
        };
        let entry = project_rows::native_entry_with(entries());
        let statics = project_rows::native_implementation(&device)
            .unwrap()
            .unwrap()
            .statics
            .clone();

        // M=17 with TALL=0, SMALL=0 tests gemm_accumulate -> gemm_store_b -> HalfPacket::values_half4.
        // M=65 with TALL=1 on Metal 3 also tests gemm_tall_stage_item -> HalfPacket::values_half4.
        let mut modes: Vec<(usize, u64)> = vec![(17, 0)];
        let tall_spec = defaults(&device, &entry, &statics, &[("G", 1), ("K", K as u64), ("N", n as u64), ("WS", 0), ("WB", 0), ("RHT", 0)])
            .with_param("TALL", 1);
        if entry.prepare(&device, &tall_spec).is_ok() {
            modes.push((65, 1));
        }
        let no_rht = Tensor::from_host(&charges, Element::i32(), &[0, 0], &[]).unwrap();

        for (m, tall) in modes {
            let spec = defaults(&device, &entry, &statics, &[("G", 1), ("K", K as u64), ("N", n as u64), ("WS", 0), ("WB", 0), ("RHT", 0)])
                .with_param("TALL", tall)
                .with_param("SMALL", 0)
                .with_param("INT8", 0)
                .with_param("PACK", 0);
            let kernel = declared::prepared(&device, &entry, &spec).unwrap();
            let one_f16 = 0x3c00u16;
            let mut source_bytes = vec![0u8; m * K * 2];
            for r in 0..cases.len() {
                let off = (r * K + r) * 2;
                source_bytes[off..off + 2].copy_from_slice(&one_f16.to_le_bytes());
            }
            let out = kernel
                .call(&charges, project_rows::Args {
                    source: &Tensor::from_host(&charges, Element::f16(), &[m as u64, K as u64], &source_bytes).unwrap(),
                    weight: &weight,
                    weight_scale: &f32_tensor(&device, &[0], &[]),
                    weight_bound: &f32_tensor(&device, &[0], &[]),
                    rht: &no_rht,
                })
                .unwrap()
                .value;
            let actual = read_f32(&out);
            for (idx, &(_, _, expected)) in cases.iter().enumerate() {
                let got = actual[idx * n + idx];
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "Metal TALL={tall} M={m} case {idx} (scale={}, code=0x{:02x}): got {got} ({:#010x}), expected {expected} ({:#010x})",
                    cases[idx].0,
                    cases[idx].1,
                    got.to_bits(),
                    expected.to_bits(),
                );
            }
        }
    }
}
