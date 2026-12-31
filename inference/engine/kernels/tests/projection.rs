//! K1/K2 projection entries on Metal (macOS) and Vulkan (elsewhere). Weights
//! are built host-side in the registry's `rows16` layout; every entry is
//! checked against its portable body (the Seismic interpreter) on small
//! shapes, and against a host reference over the row classes M in {1, 2, 3,
//! 8, 16, 64, 128}, across weight representations and mapping parameters.

mod common;

use common::bound::{Float, Form, Library, Products, assert_within, silu_f64, silu_product_from_exact};
use magnitude_kernels::constants::VERIFY_ROWS;
use magnitude_kernels::{
    attention_output, attention_project, dense_expand, dense_output, dense_up, embedding_rows,
    gated_delta_project, packing_bound, project_rows, readout_features_rows, readout_head_rows,
    readout_project_rows, readout_selected_rows, widen_rows,
};
use seismic::{BackendName, Device, Element, NativeSpecialization, Tensor};
use seismic_lang::{
    checked::CheckedModule,
    entry::ElementBindings,
    failure::SourceTermination,
    ids::RepresentationId,
    interp::{Arg, Interpreter, OracleOutcome, OutcomeValue, TensorData},
    reference_math::ReferenceScalar,
    registry::{self, RepresentationKind},
    types::DType,
};

mod declared;
mod gguf_formats;
mod int8_rule;
mod operands;
mod packed;

use gguf_formats::{Format, Rng, gguf_format_tests};
use magnitude_ggml::Encoding;

// ---------------------------------------------------------------------------
// Host values.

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

fn f16_bits(value: f32) -> u16 {
    registry::f16_bits(value)
}

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Bf16,
    F16,
}

impl Act {
    fn round(self, value: f32) -> f32 {
        match self {
            Act::Bf16 => bf16_round(value),
            Act::F16 => f16_to_f32(f16_bits(value)),
        }
    }
    fn element(self) -> Element {
        match self {
            Act::Bf16 => Element::bf16(),
            Act::F16 => Element::f16(),
        }
    }
    fn dtype(self) -> DType {
        match self {
            Act::Bf16 => DType::BF16,
            Act::F16 => DType::F16,
        }
    }
    fn bytes(self, values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| match self {
                Act::Bf16 => ((bf16_round(*value).to_bits() >> 16) as u16).to_le_bytes(),
                Act::F16 => f16_bits(*value).to_le_bytes(),
            })
            .collect()
    }
    fn decode(self, bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|pair| {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                match self {
                    Act::Bf16 => f32::from_bits(u32::from(bits) << 16),
                    Act::F16 => f16_to_f32(bits),
                }
            })
            .collect()
    }
    fn float(self) -> Float {
        match self {
            Act::Bf16 => Float::Bf16,
            Act::F16 => Float::F16,
        }
    }
}

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

// ---------------------------------------------------------------------------
// rows16 weights.

/// A rows16 weight's representation: built host-side in rows16 directly
/// (`rows16_weight`), or a GGUF format imported through the registry's
/// conversion (`gguf_weight`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Repr {
    Q4k,
    Q5k,
    Q6k,
    Q8,
    Bf16,
    Gguf(Format),
}

impl Repr {
    const HOST: [Repr; 5] = [Repr::Q4k, Repr::Q5k, Repr::Q6k, Repr::Q8, Repr::Bf16];
    /// `encoding` imported for rounded activations.
    const fn gguf(encoding: Encoding) -> Repr {
        Repr::Gguf(Format::rounded(encoding))
    }
    const fn is_elastic(self) -> bool {
        matches!(self, Repr::Gguf(format) if format.encoding.is_elastic())
    }
    /// The weight of `format`: host-built where a host builder writes its
    /// storage, else imported.
    fn of(format: Format) -> Repr {
        let name = format.name();
        Repr::HOST
            .into_iter()
            .find(|repr| repr.name() == name)
            .unwrap_or(Repr::Gguf(format))
    }
    fn name(self) -> String {
        match self {
            Repr::Q4k => "q4k".into(),
            Repr::Q5k => "q5k".into(),
            Repr::Q6k => "q6k".into(),
            Repr::Q8 => "q8g32s".into(),
            Repr::Bf16 => "bf16".into(),
            Repr::Gguf(format) => format.name(),
        }
    }
    fn storage(self) -> RepresentationId {
        match self {
            Repr::Bf16 => registry::dense(DType::BF16),
            _ => registry::storage(&self.name(), registry::Layout::Rows16).expect("rows16 storage"),
        }
    }
    /// The element of the host-built bytes (`rows16`).
    fn element(self) -> Element {
        self.element_in(registry::Layout::Rows16)
    }
    fn element_in(self, layout: registry::Layout) -> Element {
        match self {
            Repr::Bf16 => Element::bf16(),
            _ => Element::stored(&self.name(), layout).expect("row layout element"),
        }
    }
    /// The element `device`'s native kernels read this weight as.
    fn resident(self, device: &Device) -> Element {
        self.element_in(resident_layout(device))
    }
    /// Whether this format's packed forms take two residue bits (codes of
    /// 8-bit values, as its token packing admits it, `form(W, PACK_RESIDUE)`).
    fn takes_residue(self, device: &Device) -> bool {
        self.resident(device)
            .metal_packing()
            .is_some_and(|packing| packing.residue)
    }
}

/// The row layout `device`'s native kernels read packed weights in.
fn resident_layout(device: &Device) -> registry::Layout {
    device.backend().resident_layout()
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
        Repr::Bf16 => at = 2 * k,
        Repr::Gguf(_) => unreachable!("{repr:?} takes the registry's geometry (`gguf_weight`)"),
    }
    planes.stride = at;
    planes
}

struct Weight {
    repr: Repr,
    rows: usize,
    k: usize,
    bytes: Vec<u8>,
    /// Decoded logical values [rows, k].
    values: Vec<f32>,
}

/// An absent packing bound (`<weight>_bound`, extent 0).
fn absent_bound(device: &Device) -> Tensor {
    f32_tensor(device, &[0], &[])
}

/// An absent accumulator-scale port (static extent 0).
fn no_scale(device: &Device) -> Tensor {
    f32_tensor(device, &[0], &[])
}

/// A static-RHT tag port (`[0, RHT]` i32).
fn rht_tag(device: &Device, mode: usize) -> Tensor {
    i32_tensor(device, &[0, mode], &[])
}

/// A masked static-RHT tag port (`[0, RHT, RHT_MASK]` i32).
fn rht_masked_tag(device: &Device, mode: usize, mask: usize) -> Tensor {
    i32_tensor(device, &[0, mode, mask], &[])
}

/// An absent static-RHT tag (`RHT = 0`).
fn no_rht(device: &Device) -> Tensor {
    rht_tag(device, 0)
}

/// An absent masked static-RHT tag (`RHT = 0, RHT_MASK = 0`).
fn no_rht_masked(device: &Device) -> Tensor {
    rht_masked_tag(device, 0, 0)
}

impl Weight {
    /// The form `backend`'s projections multiply this weight in at `rows`
    /// activation rows of `act`, over the weight as `backend` holds it.
    fn form(&self, backend: BackendName, act: Act, rows: usize) -> Form {
        let resident = self.repr.element_in(backend.resident_layout());
        Form::projection(backend, rows, act.float(), resident)
    }

    /// Rows `x` of `k` as products over this weight take them: transformed by
    /// the registry's operand recipe of its representation (`Rounded`,
    /// `Nvfp4Rows`, `Nvfp4FourOverSixMae`, or `Mxfp8Rows`).
    fn operand_rows(&self, x: &[f32]) -> Vec<f32> {
        let representation = registry::representation(&self.repr.name()).unwrap();
        let recipe = registry::representation_info(representation).operands;
        operands::recipe_rows(x, self.k, recipe)
    }

    /// [`Self::operand_rows`] together with exact output slack propagated
    /// through the weight's operand recipe from `rms_row`'s per-element `slack`.
    fn operand_rows_with_slack(&self, x: &[f32], slack: &[f64]) -> (Vec<f32>, Vec<f64>) {
        let representation = registry::representation(&self.repr.name()).unwrap();
        let recipe = registry::representation_info(representation).operands;
        operands::recipe_rows_with_slack(x, slack, self.k, recipe)
    }

    /// The packing bound operand of this weight on `device` and its extent,
    /// as loading makes it: on Metal, `packing_bound` of a resident weight
    /// with a token packing (one bound per run of its columns sharing a
    /// scale); an absent bound elsewhere.
    fn bound(&self, device: &Device) -> (Tensor, usize) {
        let resident = self.repr.resident(device);
        let Some(packing) = resident.metal_packing() else {
            return (absent_bound(device), 0);
        };
        if device.backend() != BackendName::Metal {
            return (absent_bound(device), 0);
        }
        let runs = self.k / packing.run() as usize;
        let mut bound = f32_tensor(device, &[runs], &vec![0.0; runs]);
        declared::prepared(
            device,
            &packing_bound::native_entry_with(packing_bound::Elements { W: resident }),
            &NativeSpecialization::new(),
        )
        .unwrap()
        .call(&seismic::Charges::tally(device), packing_bound::Args {
            weight: &self.tensor(device),
            bound: &mut bound,
        })
        .unwrap();
        (bound, runs)
    }

    /// This weight in `device`'s resident layout.
    fn tensor(&self, device: &Device) -> Tensor {
        self.tensor_in(device, resident_layout(device))
    }
    /// The host-built `rows16` bytes placed in `layout` through the
    /// registry's packet form.
    fn tensor_in(&self, device: &Device, layout: registry::Layout) -> Tensor {
        let shape = [self.rows as u64, self.k as u64];
        Tensor::from_host(&seismic::Charges::tally(device), self.repr.element_in(layout), &shape, &self.bytes_in(layout)).unwrap()
    }
    /// The host-built `rows16` bytes in `layout`.
    fn bytes_in(&self, layout: registry::Layout) -> std::borrow::Cow<'_, [u8]> {
        if self.repr == Repr::Bf16 || layout == registry::Layout::Rows16 {
            return std::borrow::Cow::Borrowed(&self.bytes);
        }
        let shape = [self.rows as u64, self.k as u64];
        let registry::RepresentationKind::PackedRows(source) =
            &registry::representation_info(self.repr.storage()).kind
        else {
            unreachable!()
        };
        let resident =
            registry::representation_info(registry::storage(&self.repr.name(), layout).unwrap());
        let registry::RepresentationKind::PackedRows(destination) = &resident.kind else {
            unreachable!()
        };
        let packets = source.packets(&shape, &self.bytes);
        std::borrow::Cow::Owned(destination.place(&shape, &packets))
    }
    fn oracle(&self) -> TensorData {
        match self.repr {
            Repr::Bf16 => TensorData::dense(
                DType::BF16,
                vec![self.rows, self.k],
                self.values.iter().map(|value| f64::from(*value)).collect(),
            ),
            _ => TensorData::encoded(
                self.repr.storage(),
                vec![self.rows, self.k],
                self.bytes.clone(),
            )
            .unwrap(),
        }
    }
    fn row(&self, n: usize) -> &[f32] {
        &self.values[n * self.k..(n + 1) * self.k]
    }
}

fn put_bits(bytes: &mut [u8], bit: usize, width: usize, value: u32) {
    for i in 0..width {
        if (value >> i) & 1 != 0 {
            bytes[(bit + i) / 8] |= 1 << ((bit + i) % 8);
        }
    }
}

/// A random weight whose rows have dot products of order `scale` with unit
/// activations.
fn weight(repr: Repr, rows: usize, k: usize, seed: u64, scale: f32) -> Weight {
    let scale = scale * 2.0 / (k as f32).sqrt();
    let mut rng = Rng::new(seed);
    match repr {
        Repr::Gguf(format) => gguf_weight(format, rows, k, &mut rng, scale),
        _ => rows16_weight(repr, rows, k, &mut rng, scale),
    }
}

/// A random weight built in rows16 directly, in the frozen plane order
/// (`planes`).
fn rows16_weight(repr: Repr, rows: usize, k: usize, rng: &mut Rng, scale: f32) -> Weight {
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
                    row[p.supers + 4 * block..p.supers + 4 * block + 2]
                        .copy_from_slice(&d.to_le_bytes());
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
                    row[p.supers + 2 * block..p.supers + 2 * block + 2]
                        .copy_from_slice(&d.to_le_bytes());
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
            Repr::Bf16 => {
                for column in 0..k {
                    let value = bf16_round(rng.symmetric() * scale);
                    row[2 * column..2 * column + 2]
                        .copy_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                    out[column] = value;
                }
            }
            Repr::Gguf(_) => unreachable!("{repr:?} is built by `gguf_weight`"),
        }
    }
    Weight {
        repr,
        rows,
        k,
        bytes,
        values,
    }
}

/// A random weight of a GGUF format: random blocks of it (`Format::block`,
/// values reaching about `scale`) through the registry's conversion, so the
/// rows16 bytes are the ones the device repack produces.
fn gguf_weight(format: Format, rows: usize, k: usize, rng: &mut Rng, scale: f32) -> Weight {
    let repr = Repr::Gguf(format);
    assert_eq!(
        k % format.block_values(),
        0,
        "{repr:?} rows of whole GGUF blocks"
    );
    let external = format.external(rng, &[rows as u64, k as u64], scale);
    gguf_weight_of(format, rows, k, &external)
}

/// The weight of `rows` rows over `k` columns of GGUF `external` blocks of
/// `format`, through the registry's conversion.
fn gguf_weight_of(format: Format, rows: usize, k: usize, external: &[u8]) -> Weight {
    let repr = Repr::Gguf(format);
    let shape = [rows as u64, k as u64];
    let element = repr.element();
    let bytes = element
        .repack_host(format.source(), &shape, external)
        .unwrap();
    let values = element
        .decode_host(&shape, &bytes)
        .unwrap()
        .into_iter()
        .map(|value| value as f32)
        .collect();
    Weight {
        repr,
        rows,
        k,
        bytes,
        values,
    }
}

// ---------------------------------------------------------------------------
// References.

/// Ordered F32 FMA dot, and its products as the bound reads them.
fn dot(x: &[f32], w: &[f32]) -> (f32, Products) {
    (x.iter().zip(w).fold(0f32, |acc, (a, b)| a.mul_add(*b, acc)), Products::of(x, w))
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// RMS normalization of one row rounded to the activation, with, per element,
/// the rounding flip `backend`'s native prologue may take from it: the
/// native's and this F32 host's normalized values are each within
/// [`Library::rms`] of the exact one (zero away from rounding boundaries).
fn rms_row(
    backend: BackendName,
    act: Act,
    x: &[f32],
    norm: &[f32],
    epsilon: f32,
) -> (Vec<f32>, Vec<f64>) {
    let squares = x.iter().fold(0f32, |sum, value| value.mul_add(*value, sum));
    let inverse = 1.0 / (squares / x.len() as f32 + epsilon).sqrt();
    let native = Library::of(backend).rms(x.len());
    let host = Library::of(BackendName::Cpu).rms(x.len());
    let window = (native + host) / (1.0 - host);
    x.iter()
        .zip(norm)
        .map(|(v, w)| {
            let value = v * inverse * w;
            (act.round(value), act.float().flip(f64::from(value), window))
        })
        .unzip()
}

fn slack_dot(slack: &[f64], w: &[f32]) -> f64 {
    slack.iter().zip(w).map(|(s, w)| s * f64::from(w.abs())).sum()
}

// ---------------------------------------------------------------------------
// Device helpers.

/// Metal on macOS, elsewhere Vulkan when present (rows16 is the resident
/// layout of both), and the CPU device; a requested backend among them alone
/// ([`seismic_native_tests::first_and_cpu`]).
fn devices() -> Vec<Device> {
    use seismic::BackendName::{Cpu, Metal, Vulkan};
    let gpu = if cfg!(target_os = "macos") { Metal } else { Vulkan };
    seismic_native_tests::first_and_cpu(&[gpu], &[gpu, Cpu])
}

/// `specialization` with the clamp's static LB at `word`, on the GPU
/// backends (the CPU reads LB at run time).
fn with_glu_limit(device: &Device, specialization: NativeSpecialization, word: u64) -> NativeSpecialization {
    match is_cpu(device) {
        true => specialization,
        false => specialization.with_static("LB", word),
    }
}

fn is_cpu(device: &Device) -> bool {
    device.backend() == seismic::BackendName::Cpu
}

fn f32_tensor(device: &Device, shape: &[usize], values: &[f32]) -> Tensor {
    let shape = shape.iter().map(|x| *x as u64).collect::<Vec<_>>();
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&seismic::Charges::tally(device), Element::f32(), &shape, &bytes).unwrap()
}

fn i32_tensor(device: &Device, shape: &[usize], values: &[i32]) -> Tensor {
    let shape = shape.iter().map(|x| *x as u64).collect::<Vec<_>>();
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&seismic::Charges::tally(device), Element::i32(), &shape, &bytes).unwrap()
}

fn act_tensor(device: &Device, act: Act, shape: &[usize], values: &[f32]) -> Tensor {
    let shape = shape.iter().map(|x| *x as u64).collect::<Vec<_>>();
    Tensor::from_host(&seismic::Charges::tally(device), act.element(), &shape, &act.bytes(values)).unwrap()
}

fn read_f32(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn read_act(act: Act, tensor: &Tensor) -> Vec<f32> {
    act.decode(&tensor.read_to_host().unwrap())
}

/// A K1 mapping: the GEMV threadgroup (SIMDGROUPS x ROWS lane groups of
/// LANES lanes, up to `VERIFY_ROWS` rows), the batched threadgroup
/// (BATCH_SIMDGROUPS x BATCH_ROWS blocks of 8 weight rows), the GEMM tile
/// (TILE_M x TILE_N; on
/// Vulkan over subgroups of SUB_M x SUB_N), for the small-N output
/// projections the split-K factor, and for the Metal dense entries the tall
/// GEMM when they take that form.
#[derive(Clone, Copy, Debug)]
struct Mapping {
    simdgroups: u64,
    rows: u64,
    lanes: u64,
    batch_simdgroups: u64,
    batch_rows: u64,
    tile_m: u64,
    tile_n: u64,
    sub_m: u64,
    sub_n: u64,
    split: u64,
    tall: Option<Tall>,
    /// The Metal dense entries' GEMV form over row tiles (TILED), for every
    /// GEMV row class over `rows32` weights.
    tiled: u64,
    /// Simdgroups sharing a weight fragment in `dense_output`'s matrix GEMV
    /// (BATCH_PARTS).
    batch_parts: u64,
    /// `dense_output`'s INT8 tile rows on Metal (INT8_TILE).
    int8_tile: u64,
    /// The GEMV launches' activation staging (STAGE) on Metal and Vulkan:
    /// Metal takes it under TILED 0 and LANES below 32, Vulkan at LANES
    /// below 32.
    stage: u64,
    /// The Vulkan dense GEMV's codes decoded by logic and adds (DECODE).
    decode: u64,
}

/// A tall GEMM threadgroup: TALL_M rows, TALL_K columns per stage, STAGERS
/// staging simdgroups.
#[derive(Clone, Copy, Debug)]
struct Tall {
    rows: u64,
    columns: u64,
    stagers: u64,
}

/// The tall launch's declaration defaults.
const TALL_DEFAULT: Tall = Tall {
    rows: 128,
    columns: 64,
    stagers: 2,
};

/// Decode defaults with the given GEMM tile and split.
const fn gemm_mapping(tile_m: u64, tile_n: u64, split: u64) -> Mapping {
    Mapping {
        simdgroups: 16,
        rows: 1,
        lanes: 16,
        batch_simdgroups: 8,
        batch_rows: 1,
        tile_m,
        tile_n,
        sub_m: 32,
        sub_n: 32,
        split,
        tall: None,
        tiled: 0,
        batch_parts: 2,
        int8_tile: 128,
        stage: 0,
        decode: 0,
    }
}

const MAPPINGS: [Mapping; 4] = [
    Mapping {
        simdgroups: 4,
        rows: 1,
        lanes: 32,
        batch_simdgroups: 4,
        batch_rows: 1,
        tile_m: 64,
        tile_n: 64,
        sub_m: 64,
        sub_n: 32,
        split: 1,
        tall: None,
        tiled: 0,
        batch_parts: 2,
        int8_tile: 128,
        stage: 0,
        decode: 1,
    },
    Mapping {
        simdgroups: 2,
        rows: 4,
        lanes: 16,
        batch_simdgroups: 16,
        batch_rows: 2,
        tile_m: 128,
        tile_n: 64,
        sub_m: 64,
        sub_n: 32,
        split: 2,
        tall: None,
        tiled: 1,
        batch_parts: 1,
        int8_tile: 128,
        stage: 1,
        decode: 0,
    },
    Mapping {
        simdgroups: 32,
        rows: 2,
        lanes: 32,
        batch_simdgroups: 8,
        batch_rows: 4,
        tile_m: 32,
        tile_n: 128,
        sub_m: 32,
        sub_n: 64,
        split: 4,
        tall: None,
        tiled: 1,
        batch_parts: 4,
        int8_tile: 128,
        stage: 0,
        decode: 0,
    },
    Mapping {
        simdgroups: 16,
        rows: 2,
        lanes: 16,
        batch_simdgroups: 32,
        batch_rows: 1,
        tile_m: 64,
        tile_n: 128,
        sub_m: 32,
        sub_n: 32,
        split: 2,
        tall: None,
        tiled: 0,
        batch_parts: 2,
        int8_tile: 128,
        stage: 1,
        decode: 1,
    },
];

/// Whether `mapping`'s workgroup sizes fit within `device.max_group_threads`
/// (e.g. skipping `SIMDGROUPS = 32` / 1,024-thread GEMV mappings on
/// 512-thread-capped Vulkan devices like Qualcomm Adreno X2-90, Issue #688).
fn mapping_fits(device: &Device, mapping: Mapping) -> bool {
    use seismic::device::DeviceValues;
    if is_cpu(device) {
        return true;
    }
    let max_threads = device.properties().value("max_group_threads");
    let gemv_ok = mapping.simdgroups * 32 <= max_threads;
    let secondary_ok = if device.backend() == BackendName::Vulkan {
        mapping.tile_m * mapping.tile_n * 32 / (mapping.sub_m * mapping.sub_n) <= max_threads
    } else {
        mapping.batch_simdgroups * 32 <= max_threads
    };
    gemv_ok && secondary_ok
}

fn mappings_for(device: &Device, mappings: &[Mapping]) -> Vec<Mapping> {
    mappings
        .iter()
        .copied()
        .filter(|&mapping| mapping_fits(device, mapping))
        .collect()
}

/// [`mappings_for`] filtering out Vulkan `ROWS == 4` for Elastic trellis weights
/// (`el4p*`/`el6`/`el8`), which `dense.seismic` rejects (`axis(W, CODES) == 8`).
fn mappings_for_repr(device: &Device, mappings: &[Mapping], repr: Repr) -> Vec<Mapping> {
    mappings_for(device, mappings)
        .into_iter()
        .filter(|m| !(device.backend() == BackendName::Vulkan && repr.is_elastic() && m.rows == 4))
        .collect()
}

/// The static dimensions of an entry on `device`: CPU implementations have
/// none.
fn statics_on(device: &Device, statics: &[(&str, usize)]) -> NativeSpecialization {
    if is_cpu(device) {
        return NativeSpecialization::new();
    }
    statics
        .iter()
        .fold(NativeSpecialization::new(), |spec, (name, value)| {
            spec.with_static(*name, *value as u64)
        })
}

/// An output entry's statics over the single residual stream: one stream
/// (`SN` 1) joined without inject (`IN` 0). The CPU form has no statics.
fn joined(device: &Device, spec: NativeSpecialization) -> NativeSpecialization {
    if is_cpu(device) {
        return spec;
    }
    spec.with_static("SN", 1).with_static("IN", 0)
}

/// Rows `[M, D]` as the `[M, 1, D]` parts the features entry reads.
fn one_part(rows: &Tensor) -> Tensor {
    let extents = rows.extents();
    rows.reshape(&[extents[0], 1, extents[1]]).unwrap()
}

/// The row width a consumer entry's statics name: `D`, else `H`.
fn row_width(statics: &[(&str, usize)]) -> usize {
    ["D", "H"]
        .iter()
        .find_map(|name| statics.iter().find(|(static_name, _)| static_name == name))
        .map(|(_, value)| *value)
        .expect("a consumer entry's statics name its row width")
}

/// A consumer entry's statics over the single residual stream: its input
/// read as one part (`PT` 1) normalized at the row width `width` (`NM`). The
/// CPU form has no statics.
fn formed(device: &Device, spec: NativeSpecialization, width: usize) -> NativeSpecialization {
    if is_cpu(device) {
        return spec;
    }
    spec.with_static("PT", 1).with_static("NM", width as u64)
}

/// The specialization of a projection entry on `device` under `mapping`. CPU
/// implementations have no static dimensions and one mapping parameter, the
/// weight rows per work item.
fn specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    if is_cpu(device) {
        return NativeSpecialization::new()
            .with_param("ROWS", mapping.rows)
            .with_param("INT8", 0);
    }
    let specialization = statics_on(device, statics)
        .with_param("SIMDGROUPS", mapping.simdgroups)
        .with_param("ROWS", mapping.rows)
        .with_param("LANES", mapping.lanes)
        .with_param("TILE_M", mapping.tile_m)
        .with_param("TILE_N", mapping.tile_n);
    // Vulkan has no batched GEMV class (its GEMV serves M <= 8) and maps the
    // GEMM tile onto subgroup tiles.
    if cfg!(target_os = "macos") {
        specialization
            .with_param("BATCH_SIMDGROUPS", mapping.batch_simdgroups)
            .with_param("BATCH_ROWS", mapping.batch_rows)
    } else if device.backend() == BackendName::Vulkan {
        specialization
            .with_param("SUB_M", mapping.sub_m)
            .with_param("SUB_N", mapping.sub_n)
            .with_param("STAGE", mapping.stage)
            .with_param("DECODE", mapping.decode)
    } else {
        specialization
            .with_param("SUB_M", mapping.sub_m)
            .with_param("SUB_N", mapping.sub_n)
    }
}

/// The specialization of an output projection with split-K on `device`.
fn split_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    if is_cpu(device) {
        return specialization_on(device, statics, mapping);
    }
    specialization_on(device, statics, mapping).with_param("SPLIT", mapping.split)
}

fn scoped_projection_specialization_on<E: seismic::Entry>(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
    split: bool,
) -> NativeSpecialization {
    if device.backend() != BackendName::Metal {
        return if split {
            split_specialization_on(device, statics, mapping)
        } else {
            specialization_on(device, statics, mapping)
        };
    }
    let (gemv, batch, gemm) = (common::metal_launch::<E>("gemv"), common::metal_launch::<E>("batch"), common::metal_launch::<E>("gemm"));
    let choice = statics
        .iter()
        .fold(NativeSpecialization::new(), |choice, (name, value)| {
            choice.with_static(*name, *value as u64)
        })
        .with_param("LANES", mapping.lanes)
        .with_launch_param(gemv, "SIMDGROUPS", mapping.simdgroups)
        .with_launch_param(gemv, "ROWS", mapping.rows)
        .with_launch_param(batch, "BATCH_SIMDGROUPS", mapping.batch_simdgroups)
        .with_launch_param(batch, "BATCH_ROWS", mapping.batch_rows)
        .with_launch_param(gemm, "TILE_M", mapping.tile_m)
        .with_launch_param(gemm, "TILE_N", mapping.tile_n);
    if split {
        choice.with_param("SPLIT", mapping.split)
    } else {
        choice
    }
}

/// `mapping`'s GEMV threadgroup on the Metal launches for three rows up to
/// VERIFY_ROWS and for two rows of an entry that launches its GEMV per row
/// count.
fn with_gemv_rows<E: seismic::Entry>(
    device: &Device,
    specialization: NativeSpecialization,
    mapping: Mapping,
) -> NativeSpecialization {
    if device.backend() != BackendName::Metal {
        return specialization;
    }
    ["gemv_rows", "gemv_pair"].into_iter().fold(specialization, |specialization, launch| {
        let launch = common::metal_launch::<E>(launch);
        specialization
            .with_launch_param(launch, "SIMDGROUPS", mapping.simdgroups)
            .with_launch_param(launch, "ROWS", mapping.rows)
    })
}

/// The TALL form of a Metal dense entry and the tile of its tall launch
/// (`launch`), which takes the declaration defaults under the staged form.
fn with_tall<E: seismic::Entry>(
    device: &Device,
    specialization: NativeSpecialization,
    tall: Option<Tall>,
) -> NativeSpecialization {
    if device.backend() != BackendName::Metal {
        return specialization;
    }
    let launch = common::metal_launch::<E>("tall");
    let tile = tall.unwrap_or(TALL_DEFAULT);
    specialization
        .with_param("TALL", u64::from(tall.is_some()))
        .with_launch_param(launch, "TALL_M", tile.rows)
        .with_launch_param(launch, "TALL_K", tile.columns)
        .with_launch_param(launch, "STAGERS", tile.stagers)
}

/// The packing bound statics `names` of a Metal projection entry (static
/// there only), absent; a test binding a bound sets its own.
fn with_absent_bounds(
    device: &Device,
    specialization: NativeSpecialization,
    names: &[&str],
) -> NativeSpecialization {
    if device.backend() != BackendName::Metal {
        return specialization;
    }
    names
        .iter()
        .fold(specialization, |specialization, name| specialization.with_static(*name, 0))
}

/// `specialization` with `mapping` on the Metal launches of `E`, an entry
/// projecting through `dense`: the staged forms (PACK off), TALL as `mapping`
/// gives it, the GEMV threadgroups and tile forms, and the batched launch's
/// parts.
fn with_projection_forms<E: seismic::Entry>(
    device: &Device,
    specialization: NativeSpecialization,
    mapping: Mapping,
) -> NativeSpecialization {
    if device.backend() != BackendName::Metal {
        return specialization;
    }
    let specialization = with_tall::<E>(device, specialization, mapping.tall);
    let specialization = with_gemv_rows::<E>(device, specialization, mapping);
    with_pack::<E>(specialization, PACK_DEFAULT)
        .with_param("INT8", 0)
        .with_param("TILED", mapping.tiled)
        .with_param("SMALL", 1)
        .with_param("PACK", 0)
        // Metal stages F32 activations only in its row-mapping GEMV (TILED 0).
        .with_param("STAGE", if mapping.tiled == 0 { mapping.stage } else { 0 })
        .with_launch_param(common::metal_launch::<E>("batch"), "BATCH_PARTS", mapping.batch_parts)
}

/// `with_projection_forms` for an entry projecting `paired` or `single`
/// (INT8 off).
fn with_dense_projection<E: seismic::Entry>(
    device: &Device,
    specialization: NativeSpecialization,
    mapping: Mapping,
) -> NativeSpecialization {
    with_projection_forms::<E>(device, specialization, mapping)
}

/// `with_dense_projection` for an entry projecting `single`, with its INT8
/// tile.
fn with_single_projection<E: seismic::Entry>(
    device: &Device,
    specialization: NativeSpecialization,
    mapping: Mapping,
) -> NativeSpecialization {
    let specialization = with_dense_projection::<E>(device, specialization, mapping);
    if device.backend() != BackendName::Metal {
        return specialization;
    }
    specialization.with_launch_param(common::metal_launch::<E>("int8"), "INT8_TILE", mapping.int8_tile)
}

fn dense_output_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    let specialization =
        scoped_projection_specialization_on::<dense_output::Entry>(device, statics, mapping, true)
            .with_static("DS", 0);
    let specialization = with_absent_bounds(device, specialization, &["DB"]);
    let specialization = joined(device, specialization);
    with_single_projection::<dense_output::Entry>(device, specialization, mapping)
}

fn attention_output_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    // The weight's scale port and static RHT mode: absent unless `statics` names them.
    let scale = static_or_absent(statics, "OS");
    let rht = static_or_absent(statics, "RHT");
    // The CPU form's statics: the gated heads and width.
    if is_cpu(device) {
        return statics
            .iter()
            .filter(|(name, _)| matches!(*name, "Q" | "W"))
            .fold(specialization_on(device, statics, mapping), |spec, (name, value)| {
                spec.with_static(*name, *value as u64)
            })
            .with_static("OS", scale)
            .with_static("RHT", rht);
    }
    let specialization =
        scoped_projection_specialization_on::<attention_output::Entry>(device, statics, mapping, true)
            .with_static("OS", scale)
            .with_static("RHT", rht);
    let specialization = with_absent_bounds(device, specialization, &["OB"]);
    let specialization = joined(device, specialization);
    with_single_projection::<attention_output::Entry>(device, specialization, mapping)
}

/// The specialization of a segmented projection `E` (`attention_project`,
/// `gated_delta_project`) on `device`, its segments' packing bounds `bounds`
/// absent, its batched launch the batched rows (`with_matrix` takes the
/// matrix GEMV).
fn segmented_projection_specialization_on<E: seismic::Entry>(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
    bounds: &[&str],
) -> NativeSpecialization {
    let specialization = scoped_projection_specialization_on::<E>(
        device,
        statics,
        mapping,
        false,
    )
    .with_static("RHT", static_or_absent(statics, "RHT"));
    let specialization = with_absent_bounds(device, specialization, bounds);
    let specialization = formed(device, specialization, row_width(statics));
    let specialization = with_projection_forms::<E>(device, specialization, mapping);
    if device.backend() == BackendName::Metal {
        specialization
            .with_param("MATRIX_FROM", 9)
            .with_launch_param(common::metal_launch::<E>("batch"), "BATCH_PARTS", 2)
    } else {
        specialization
    }
}

/// The specialization of `gated_delta_project` on `device`: the segmented
/// projection's plus `QS`, `ZS`, and `RHT_MASK`.
fn gated_delta_project_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    segmented_projection_specialization_on::<gated_delta_project::Entry>(
        device,
        statics,
        mapping,
        RECURRENT_PROJECT_BOUNDS,
    )
    .with_static("QS", static_or_absent(statics, "QS"))
    .with_static("ZS", static_or_absent(statics, "ZS"))
    .with_static("RHT_MASK", static_or_absent(statics, "RHT_MASK"))
}

/// The specialization of `attention_project` on `device`: the segmented
/// projection's, with the GEMV launch for two rows up to VERIFY_ROWS.
fn attention_project_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    // The segments' scale ports: absent unless `statics` names them.
    let scaled = |specialization: NativeSpecialization| {
        ["QS", "GS", "KS", "VS"]
            .into_iter()
            .fold(specialization, |specialization, name| {
                specialization.with_static(name, static_or_absent(statics, name))
            })
    };
    // The CPU form's other static: the row width its `[M, PT * D]` input
    // does not name alone.
    if is_cpu(device) {
        return scaled(
            specialization_on(device, statics, mapping)
                .with_static("D", row_width(statics) as u64)
                .with_static("RHT", static_or_absent(statics, "RHT")),
        );
    }
    scaled(segmented_projection_specialization_on::<attention_project::Entry>(
        device,
        statics,
        mapping,
        ATTENTION_PROJECT_BOUNDS,
    ))
}

/// The segments' packing bounds of `attention_project` and
/// `gated_delta_project`.
const ATTENTION_PROJECT_BOUNDS: &[&str] = &["QB", "GB", "KB", "VB", "IQB", "IKB"];
const RECURRENT_PROJECT_BOUNDS: &[&str] = &["QS", "ZS", "QB", "ZB"];

/// The value `statics` gives the scale port static `name`, else 0 (absent).
fn static_or_absent(statics: &[(&str, usize)], name: &str) -> u64 {
    statics
        .iter()
        .find(|(static_name, _)| *static_name == name)
        .map_or(0, |(_, value)| *value as u64)
}

fn dense_expand_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    let specialization =
        scoped_projection_specialization_on::<dense_expand::Entry>(device, statics, mapping, false)
            .with_static("GS", 0)
            .with_static("US", 0)
            .with_static("RHT", static_or_absent(statics, "RHT"));
    let specialization = with_glu_limit(device, specialization, 0);
    let specialization = with_absent_bounds(device, specialization, &["GB", "UB"]);
    let specialization = formed(device, specialization, row_width(statics));
    with_dense_projection::<dense_expand::Entry>(device, specialization, mapping)
}

/// A PACK tile launch of the Metal projection entries: operand fragments per
/// simdgroup (4 x 2 or 2 x 4 fragments), whether the weight words are
/// loaded one block ahead, and the form's residue width (`RESIDUE`: 2 only
/// for weights with a packing bound, whose values are 8 bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pack {
    tokens: u64,
    weights_ahead: u64,
    residue: u64,
}

const PACK_DEFAULT: Pack = Pack {
    tokens: 4,
    weights_ahead: 0,
    residue: 1,
};

/// The default tile launch with two residue bits.
const PACK_WIDE: Pack = Pack {
    residue: 2,
    ..PACK_DEFAULT
};

/// The exact forms' launches at their defaults, where a PACK configuration
/// holds them.
fn pack_mapping() -> Mapping {
    Mapping {
        tall: Some(TALL_DEFAULT),
        ..gemm_mapping(64, 64, 1)
    }
}

/// Every PACK tile launch; the first is the default tile.
fn pack_tiles() -> Vec<Pack> {
    let mut all = Vec::new();
    for tokens in [4, 2] {
        for weights_ahead in [0, 1] {
            all.push(Pack {
                tokens,
                weights_ahead,
                residue: 1,
            });
        }
    }
    all
}

/// `specialization` under the PACK form with the tile launch `pack`.
fn with_pack<E: seismic::Entry>(specialization: NativeSpecialization, pack: Pack) -> NativeSpecialization {
    let launch = common::metal_launch::<E>("packed");
    specialization
        .with_param("PACK", 1)
        .with_param("RESIDUE", pack.residue)
        .with_launch_param(launch, "PACK_TOKENS", pack.tokens)
        .with_launch_param(launch, "WEIGHTS_AHEAD", pack.weights_ahead)
}

fn readout_projection_specialization_on<E: seismic::Entry>(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
    split: bool,
) -> NativeSpecialization {
    let specialization = scoped_projection_specialization_on::<E>(device, statics, mapping, split);
    formed(device, specialization, row_width(statics))
}

/// `specialization` with Metal's batched launch taking the matrix GEMV
/// (`MATRIX`) where the declaration admits it for `elements`, as the declared
/// default does, else the batched rows; other backends have no such choice.
/// The batched rows' BATCH_ROWS, and the matrix GEMV's BATCH_PARTS, are the
/// declaration's default where the other form runs.
fn with_matrix<E: seismic::Entry>(
    device: &Device,
    specialization: NativeSpecialization,
    elements: &[(&'static str, Element)],
) -> NativeSpecialization {
    if device.backend() != BackendName::Metal {
        return specialization;
    }
    let batch = common::metal_launch::<E>("batch");
    let matrix = specialization.clone().with_param("MATRIX_FROM", 2).with_launch_param(batch, "BATCH_ROWS", 1);
    if declared::declared_at(device, &seismic::generated::bound_entry::<E>(elements, None), &matrix).is_ok() {
        matrix
    } else {
        specialization.with_param("MATRIX_FROM", 9).with_launch_param(batch, "BATCH_PARTS", 2)
    }
}

/// The specialization of `readout_selected_rows` on `device`: through `dense` on
/// Metal, whose gathered weights offer neither the tall, INT8, PACK nor the
/// matrix forms and no tile form of the weight rows.
fn readout_selected_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    let metal = device.backend() == BackendName::Metal;
    let specialization = readout_projection_specialization_on::<readout_selected_rows::Entry>(device, statics, mapping, metal);
    if !metal {
        return specialization;
    }
    with_single_projection::<readout_selected_rows::Entry>(
        device,
        specialization,
        Mapping { tall: None, tiled: 0, int8_tile: 128, ..mapping },
    )
    .with_param("MATRIX_FROM", 9)
    .with_launch_param(common::metal_launch::<readout_selected_rows::Entry>("batch"), "BATCH_PARTS", 2)
}

/// The specialization of `readout_head_rows` on `device`: the readout
/// projection's, through `dense` on Metal.
fn readout_head_specialization_on(
    device: &Device,
    statics: &[(&str, usize)],
    mapping: Mapping,
) -> NativeSpecialization {
    with_single_projection::<readout_head_rows::Entry>(
        device,
        readout_projection_specialization_on::<readout_head_rows::Entry>(device, statics, mapping, true)
            .with_static("RHT", static_or_absent(statics, "RHT")),
        mapping,
    )
}

/// The parameters `readout_project_rows` exercises reading every row of a
/// `[v, d]` head in order (no token rows, no weight scale) on `device`: on
/// the GPUs the readout projection's launches at `mapping`, on the CPU its
/// exact F32 path (`INT8` 0). Every parameter it leaves unset takes its
/// declared default where it is prepared ([`declared::prepared`]).
fn readout_project_specialization_on(
    device: &Device,
    (v, d): (usize, usize),
    mapping: Mapping,
) -> NativeSpecialization {
    let statics = [("V", v), ("D", d), ("S", v), ("I", 0), ("WS", 0), ("RHT", 0), ("COARSE", 0)];
    if is_cpu(device) {
        return statics
            .iter()
            .filter(|(name, _)| matches!(*name, "I" | "WS" | "RHT" | "COARSE"))
            .fold(NativeSpecialization::new(), |spec, (name, value)| spec.with_static(*name, *value as u64))
            .with_param("INT8", 0);
    }
    scoped_projection_specialization_on::<readout_project_rows::Entry>(device, &statics, mapping, false)
}

const ROW_CLASSES: [usize; 9] = [1, 2, 3, VERIFY_ROWS as usize, VERIFY_ROWS as usize + 1, 16, 17, 64, 128];

/// The decode and verify rows checked at the pinned Qwen3.5 4B geometry: the
/// GEMV (1, 2, 4, `VERIFY_ROWS`), the batched class (`VERIFY_ROWS + 1`, 16) and
/// the first GEMM class (17).
const FOUR_B_ROWS: [usize; 7] = [1, 2, 4, VERIFY_ROWS as usize, VERIFY_ROWS as usize + 1, 16, 17];

/// The row classes and mappings a geometry is checked over: every mapping at
/// the small geometry, the decode mapping over the decode and verify rows at
/// the 4B geometry.
fn checked_classes(four_b: bool) -> (Vec<usize>, Vec<Mapping>) {
    if four_b {
        (FOUR_B_ROWS.to_vec(), vec![gemm_mapping(64, 64, 1)])
    } else {
        (ROW_CLASSES.to_vec(), MAPPINGS.to_vec())
    }
}

// ---------------------------------------------------------------------------
// Portable bodies.

/// The `dense` projection's launches (`dense.seismic`) for each
/// variant, in its order.
const PAIRED_LAUNCHES: [&str; 14] = [
    "gemv", "batch", "gemm_small", "gemm", "tall", "quantize", "coefficients", "int8", "gemv_rows",
    "gemv_pair", "pack", "pack_coefficients", "packed", "unpacked",
];
const SINGLE_LAUNCHES: [&str; 17] = [
    "gemv", "batch", "gemm_small", "reduce_small", "gemm", "reduce", "relayout", "tall", "quantize",
    "coefficients", "int8", "gemv_rows", "gemv_pair", "pack", "pack_coefficients", "packed", "unpacked",
];
const SEGMENTED_LAUNCHES: [&str; 15] = [
    "gemv", "batch", "gemm_small", "gemm", "tall", "gemv_rows", "gemv_pair", "pack",
    "pack_coefficients", "packed", "unpacked", "quantize", "coefficients", "int8", "unserved",
];
/// A segmented projection whose contract bounds its rows at 16 keeps the
/// launches of up to 16 rows.
const DECODE_SEGMENTED_LAUNCHES: [&str; 4] = ["gemv", "batch", "gemv_rows", "gemv_pair"];

/// Every Metal entry that projects through `dense` checks to the
/// projection's launches for its variant, each named for the entry, with
/// the entry's own launches (`own`: each before the projection launch it
/// names) in place.
#[test]
fn metal_projecting_entries_check_to_their_projections_launches() {
    let module = crate::common::kernels();
    let cases: [(&str, &[&str], &[(&str, &str)]); 8] = [
        (
            "dense_expand",
            &PAIRED_LAUNCHES,
            &[("normalize", "gemv"), ("normalize_tall", "tall")],
        ),
        ("dense_output", &SINGLE_LAUNCHES, &[("stage", "batch")]),
        ("attention_output", &SINGLE_LAUNCHES, &[("stage", "batch")]),
        ("readout_head_rows", &SINGLE_LAUNCHES, &[("stage", "batch")]),
        ("project_rows", &SINGLE_LAUNCHES, &[("stage", "batch")]),
        ("attention_project", &SEGMENTED_LAUNCHES, &[("stage", "batch"), ("stage_tall", "tall")]),
        ("gated_delta_project", &SEGMENTED_LAUNCHES, &[("stage", "batch"), ("stage_tall", "tall")]),
        ("gated_delta_project_convolved", &DECODE_SEGMENTED_LAUNCHES, &[("normalize", "batch")]),
    ];
    for (entry, projected, own) in cases {
        let mut expected = Vec::new();
        for launch in projected {
            for (name, _) in own.iter().filter(|(_, before)| before == launch) {
                expected.push(format!("{entry}_{name}"));
            }
            expected.push(format!("{entry}_{launch}"));
        }
        let id = module.entry_named(entry).unwrap_or_else(|| panic!("`{entry}` is declared"));
        let native = module
            .native_implementation(id, BackendName::Metal)
            .unwrap_or_else(|| panic!("`{entry}` has a Metal implementation"));
        let launches = native.launches.iter().map(|launch| launch.kernel.clone()).collect::<Vec<_>>();
        assert_eq!(launches, expected, "`{entry}`'s Metal launches");
    }
}

/// The `dense` projection's F32 activation staging (STAGE) is declared only
/// where the row-mapping GEMV reads it: an entry over weights takes both
/// values, a plane set (the exact view's recipe, the 4-bit view) only 0.
#[test]
fn metal_activation_staging_is_declared_only_over_the_row_mapping() {
    let module = crate::common::kernels();
    for (entry, values) in [
        ("dense_output", vec![0, 1]),
        ("dense_expand", vec![0, 1]),
        ("readout_top_rows", vec![0]),
        ("readout_planes_rows", vec![0]),
    ] {
        let id = module.entry_named(entry).unwrap_or_else(|| panic!("`{entry}` is declared"));
        let native = module
            .native_implementation(id, BackendName::Metal)
            .unwrap_or_else(|| panic!("`{entry}` has a Metal implementation"));
        let stage = native
            .declared_params()
            .find(|parameter| parameter.name == "STAGE")
            .unwrap_or_else(|| panic!("`{entry}` declares STAGE"));
        assert_eq!(stage.values, values, "`{entry}`'s STAGE");
    }
}

/// Every CUDA entry that projects through `dense` checks to the projection's
/// launches for its variant, each named for the entry.
#[test]
fn cuda_projecting_entries_check_to_their_projections_launches() {
    /// The paired and segmented variants do not split.
    const WHOLE: [&str; 5] = ["stage", "gemv", "gemv16", "gemm_small", "gemm"];
    const SINGLE: [&str; 6] = ["stage", "gemv", "gemv16", "gemm_small", "gemm", "finalize"];
    const SINGLE_RHT: [&str; 7] = ["stage", "rht_stage", "gemv", "gemv16", "gemm_small", "gemm", "finalize"];
    let module = crate::common::kernels();
    let cases: [(&str, &[&str]); 10] = [
        ("dense_expand", &WHOLE),
        ("dense_output", &SINGLE),
        ("dense_up", &SINGLE),
        ("attention_output", &SINGLE_RHT),
        ("project_rows", &SINGLE_RHT),
        ("readout_head_rows", &SINGLE),
        ("per_layer_gate", &SINGLE),
        ("attention_project", &WHOLE),
        ("gated_delta_project", &WHOLE),
        ("short_conv_project", &WHOLE),
    ];
    for (entry, launches) in cases {
        let id = module.entry_named(entry).unwrap_or_else(|| panic!("`{entry}` is declared"));
        let native = module
            .native_implementation(id, BackendName::Cuda)
            .unwrap_or_else(|| panic!("`{entry}` has a CUDA implementation"));
        let kernels = native.launches.iter().map(|launch| launch.kernel.clone()).collect::<Vec<_>>();
        let expected = launches.iter().map(|launch| format!("{entry}_{launch}")).collect::<Vec<_>>();
        assert_eq!(kernels, expected, "`{entry}`'s CUDA launches");
    }
}

enum Input {
    Data(TensorData),
    F32(f32),
    I32(i32),
}

fn floats(shape: &[usize], values: &[f32]) -> Input {
    Input::Data(TensorData::dense(
        DType::F32,
        shape.to_vec(),
        values.iter().map(|v| f64::from(*v)).collect(),
    ))
}

fn ints(shape: &[usize], values: &[i32]) -> Input {
    Input::Data(TensorData::dense(
        DType::I32,
        shape.to_vec(),
        values.iter().map(|v| f64::from(*v)).collect(),
    ))
}

fn activations(act: Act, shape: &[usize], values: &[f32]) -> Input {
    Input::Data(TensorData::dense(
        act.dtype(),
        shape.to_vec(),
        values.iter().map(|v| f64::from(*v)).collect(),
    ))
}

fn interpret(
    module: &CheckedModule,
    name: &str,
    bindings: &[(&str, RepresentationId)],
    inputs: Vec<Input>,
) -> OracleOutcome {
    let elements = bindings
        .iter()
        .fold(ElementBindings::new(), |elements, (name, id)| {
            elements.bind(name, *id)
        });
    let logical = module
        .entry(module.entry_named(name).unwrap(), &elements)
        .unwrap();
    let mut interpreter = Interpreter::new(&logical);
    let arguments = inputs
        .into_iter()
        .map(|input| match input {
            Input::Data(data) => Arg::Tensor(interpreter.add_tensor(data)),
            Input::F32(value) => Arg::Scalar(ReferenceScalar::F32(value.to_bits())),
            Input::I32(value) => Arg::Scalar(ReferenceScalar::I32(value)),
        })
        .collect::<Vec<_>>();
    let outcome = interpreter
        .run(&arguments)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{name} failed: {failure}");
    }
    outcome
}

fn result(outcome: &OracleOutcome, index: usize) -> Vec<f32> {
    let result = outcome.results().nth(index).unwrap();
    let OutcomeValue::Tensor(tensor) = result.value() else {
        panic!("tensor result")
    };
    (0..tensor.element_count())
        .map(|i| tensor.read(i).unwrap() as f32)
        .collect()
}

fn norm_values(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| bf16_round(0.5 + rng.fraction())).collect()
}

fn bf16_norm(device: &Device, values: &[f32]) -> Tensor {
    act_tensor(device, Act::Bf16, &[values.len()], values)
}

/// `attention_project`'s statics in Qwen's form: the query segment holds the
/// interleaved query and gate rows, no separate gate segment.
fn attention_project_statics(
    d: usize,
    kv: usize,
    g: usize,
    w: usize,
) -> [(&'static str, usize); 7] {
    [
        ("D", d),
        ("Q", kv * g * 2 * w),
        ("GR", 0),
        ("K", kv * w),
        ("V", kv * w),
        ("IQ", 0),
        ("IK", 0),
    ]
}

// ---------------------------------------------------------------------------
// Tests.

#[test]
fn rows16_builder_matches_the_registry_layout_and_decode() {
    for repr in [Repr::Q4k, Repr::Q5k, Repr::Q6k, Repr::Q8] {
        let k = 512;
        let w = weight(repr, 3, k, 1, 1.0);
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
        let decoded = w.oracle().values().unwrap();
        for (i, (oracle, host)) in decoded.iter().zip(&w.values).enumerate() {
            assert_eq!(*oracle as f32, *host, "{repr:?} value {i}");
        }
    }
}

fn dense_expand_native(
    device: &Device,
    act: Act,
    gate: &Weight,
    up: &Weight,
    residual: &[f32],
    rows: usize,
    norm: &[f32],
    out_rows: &[i32],
    eps: f32,
    mapping: Mapping,
) -> Vec<f32> {
    dense_expand_native_arithmetic(
        device, act, gate, up, residual, rows, norm, out_rows, eps, None, mapping, false,
    )
}

/// `dense_expand` on `device`, its `glu` clamped at `limit` where there is
/// one (LB the limit's bits); `int8` selects Metal's INT8 form.
#[allow(clippy::too_many_arguments)]
fn dense_expand_native_arithmetic(
    device: &Device,
    act: Act,
    gate: &Weight,
    up: &Weight,
    residual: &[f32],
    rows: usize,
    norm: &[f32],
    out_rows: &[i32],
    eps: f32,
    limit: Option<f32>,
    mapping: Mapping,
    int8: bool,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let (h, f) = (gate.k, gate.rows);
    let word = limit.map_or(0, |limit| u64::from(limit.to_bits()));
    let mut specialization =
        with_glu_limit(device, dense_expand_specialization_on(device, &[("H", h), ("F", f)], mapping), word);
    if device.backend() == BackendName::Metal {
        specialization = specialization.with_param("INT8", u64::from(int8));
    }
    let specialization = with_matrix::<dense_expand::Entry>(
        device,
        specialization,
        &[
            ("NW", Element::bf16()),
            ("GW", gate.repr.resident(&device)),
            ("UW", up.repr.resident(&device)),
            ("A", act.element()),
        ],
    );
    let kernel = declared::prepared(
        device,
        &dense_expand::native_entry_with(dense_expand::Elements {
            NW: Element::bf16(),
            GW: gate.repr.resident(&device),
            UW: up.repr.resident(&device),
            A: act.element(),
        }),
        &specialization,
    )
    .unwrap();
    let out = kernel
        .call(&charges, dense_expand::Args {
            residual: &f32_tensor(device, &[rows, h], residual),
            norm: &bf16_norm(device, norm),
            gate_weight: &gate.tensor(device),
            up_weight: &up.tensor(device),
            out_rows: &i32_tensor(device, &[out_rows.len()], out_rows),
            eps,
            activation: 0,
            glu_limit: &i32_tensor(device, &[0, word as usize], &[]),
            gate_scale: &f32_tensor(device, &[0], &[]),
            up_scale: &f32_tensor(device, &[0], &[]),
            gate_bound: &absent_bound(device),
            up_bound: &absent_bound(device),
            rht: &no_rht(device),
        })
        .unwrap()
        .value;
    read_act(act, &out)
}

fn dense_expand_reference(
    backend: BackendName,
    act: Act,
    gate: &Weight,
    up: &Weight,
    residual: &[f32],
    norm: &[f32],
    out_rows: &[i32],
    eps: f32,
    limit: f32,
) -> (Vec<f32>, Vec<f64>) {
    let (h, f) = (gate.k, gate.rows);
    let (gate_form, up_form) = (gate.form(backend, act, out_rows.len()), up.form(backend, act, out_rows.len()));
    let mut expected = Vec::new();
    let mut bound = Vec::new();
    for row in out_rows {
        let source = *row as usize;
        let (x, slack) = rms_row(backend, act, &residual[source * h..(source + 1) * h], norm, eps);
        let ((xg, sg), (xu, su)) = (
            gate.operand_rows_with_slack(&x, &slack),
            up.operand_rows_with_slack(&x, &slack),
        );
        for n in 0..f {
            let (g, gp) = dot(&xg, gate.row(n));
            let (u, up_products) = dot(&xu, up.row(n));
            let (g, u) = (act.round(g), act.round(u));
            let gate_error = gate_form.rounded(&gp, act.float(), g) + slack_dot(&sg, gate.row(n));
            let up_error = up_form.rounded(&up_products, act.float(), u) + slack_dot(&su, up.row(n));
            // DeepSeek V4.1's clamp: the gate to (-inf, L], up to [-L, L],
            // before the activation.
            let (g, u) = (g.min(limit), u.clamp(-limit, limit));
            let a = act.round(silu(g));
            let value = act.round(a * u);
            expected.push(value);
            let product = 1.2 * (gate_error * f64::from(u.abs()) + up_error * f64::from(a.abs()));
            bound.push(act.float().rounded(product, value) + 1e-6);
        }
    }
    (expected, bound)
}

#[test]
fn dense_expand_matches_its_portable_body() {
    for device in devices() {
        dense_expand_matches_its_portable_body_on(
            &device,
            &[(Repr::Q4k, Repr::Q6k), (Repr::Q5k, Repr::Q8)],
        );
    }
}

/// IQ4_XS weights (iq4xs, the table decode).
#[test]
fn dense_expand_iq4_matches_its_portable_body() {
    for device in devices() {
        dense_expand_matches_its_portable_body_on(
            &device,
            &[(Repr::gguf(Encoding::Iq4Xs), Repr::gguf(Encoding::Iq4Xs))],
        );
    }
}

fn dense_expand_matches_its_portable_body_on(device: &Device, pairs: &[(Repr, Repr)]) {
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (h, f) = (256, 40);
    for &(gate_repr, up_repr) in pairs {
        let gate = weight(gate_repr, f, h, 11, 1.0);
        let up = weight(up_repr, f, h, 12, 1.0);
        let norm = norm_values(h, 3);
        for (rows, out_rows) in [
            (3usize, vec![2, 0]),
            (18, (0..16).map(|i| (i * 5 + 1) % 18).collect::<Vec<i32>>()),
        ] {
            let mut rng = Rng::new(rows as u64);
            let residual = (0..rows * h)
                .map(|_| rng.symmetric() * 3.0)
                .collect::<Vec<_>>();
            let outcome = interpret(
                &module,
                "dense_expand",
                &[
                    ("NW", registry::dense(DType::BF16)),
                    ("GW", gate_repr.storage()),
                    ("UW", up_repr.storage()),
                    ("A", registry::dense(DType::BF16)),
                ],
                vec![
                    floats(&[rows, h], &residual),
                    activations(Act::Bf16, &[h], &norm),
                    Input::Data(gate.oracle()),
                    Input::Data(up.oracle()),
                    ints(&[out_rows.len()], &out_rows),
                    Input::F32(1e-6),
                    Input::I32(0),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    // No packing bounds.
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    // No clamp, no RHT.
                    ints(&[0, 0], &[]),
                    ints(&[0, 0], &[]),
                ],
            );
            let oracle = result(&outcome, 0);
            for mapping in mappings_for(&device, &MAPPINGS) {
                let (_, bound) = dense_expand_reference(
                    device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
                );
                let native = dense_expand_native(
                    &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6, mapping,
                );
                assert_within(
                    &format!("dense_expand {gate_repr:?}/{up_repr:?} rows {rows} {mapping:?}"),
                    &native,
                    &oracle,
                    &bound,
                );
            }
        }
    }
}

#[test]
fn dense_expand_matches_the_host_reference_across_row_classes() {
    for device in devices() {
        dense_expand_matches_the_host_reference_across_row_classes_on(&device);
    }
}

fn dense_expand_matches_the_host_reference_across_row_classes_on(device: &Device) {
    let (h, f) = (512, 1000);
    for (act, gate_repr, up_repr) in [
        (Act::Bf16, Repr::Q4k, Repr::Q4k),
        (Act::Bf16, Repr::Q5k, Repr::Q6k),
        (Act::Bf16, Repr::Q8, Repr::Bf16),
        (Act::Bf16, Repr::gguf(Encoding::Iq4Xs), Repr::Q4k),
        (Act::F16, Repr::Q4k, Repr::Q4k),
    ] {
        let gate = weight(gate_repr, f, h, 21, 1.0);
        let up = weight(up_repr, f, h, 22, 1.0);
        let norm = norm_values(h, 4);
        for rows in ROW_CLASSES {
            let mut rng = Rng::new(rows as u64 + 7);
            let residual = (0..rows * h)
                .map(|_| rng.symmetric() * 3.0)
                .collect::<Vec<_>>();
            let out_rows = (0..rows)
                .map(|i| ((i * 7 + 3) % rows) as i32)
                .collect::<Vec<_>>();
            for mapping in mappings_for(device, &MAPPINGS) {
                let (expected, bound) = dense_expand_reference(
                    device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
                );
                let native = dense_expand_native(
                    &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6, mapping,
                );
                assert_within(
                    &format!("dense_expand {act:?} {gate_repr:?}/{up_repr:?} M {rows} {mapping:?}"),
                    &native,
                    &expected,
                    &bound,
                );
            }
        }
    }
}

#[test]
fn metal_dense_expand_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let (h, f) = (256, 128);
    let gate = weight(Repr::Q4k, f, h, 61, 1.0);
    let up = weight(Repr::Q4k, f, h, 62, 1.0);
    let norm = norm_values(h, 63);
    for rows in [1usize, 8, 32, 128] {
        let mut rng = Rng::new(rows as u64);
        let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        let (expected, bound) = dense_expand_reference(
            device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
        );
        for mapping in [MAPPINGS[0], MAPPINGS[2]] {
            let actual = dense_expand_native(
                &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6, mapping,
            );
            assert_within(
                &format!("scoped dense_expand rows {rows} {mapping:?}"),
                &actual,
                &expected,
                &bound,
            );
        }
    }
}

/// DeepSeek V4.1's shared expert (hidden 5120, intermediate 2304) under its
/// `swiglu_limit` 10: `dense_expand` on every device matches the f32
/// reference of the clamp (the gate to (-inf, 10], up to [-10, 10], before
/// SiLU) at a decode row and a prefill block, over gate sums past +10 and
/// up sums past both sides, and departs from the unclamped expansion.
#[test]
fn dense_expand_clamps_deepseek41s_shared_expert() {
    const LIMIT: f32 = 10.0;
    let act = Act::Bf16;
    let (h, f) = (5120, 2304);
    let gate = weight(Repr::Bf16, f, h, 71, 16.0);
    let up = weight(Repr::Bf16, f, h, 72, 16.0);
    let norm = norm_values(h, 73);
    for rows in [1usize, 32] {
        // `Rng::symmetric` draws from [-1, 0) (`fraction` spans [0, 1/2)),
        // as the weights do; alternating the residual's signs centers the
        // normalized row, so the sums pass the limit on both sides.
        let mut rng = Rng::new(rows as u64 + 74);
        let residual = (0..rows * h)
            .map(|at| if at % 2 == 0 { rng.symmetric() } else { -rng.symmetric() })
            .collect::<Vec<_>>();
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        let (x, _) = rms_row(BackendName::Cpu, act, &residual[..h], &norm, 1e-6);
        let sums = |weight: &Weight| {
            let x = weight.operand_rows(&x);
            (0..f).map(|n| act.round(dot(&x, weight.row(n)).0)).collect::<Vec<_>>()
        };
        let (gates, ups) = (sums(&gate), sums(&up));
        assert!(gates.iter().any(|gate| *gate > LIMIT), "a gate sum passes +{LIMIT}");
        assert!(
            ups.iter().any(|up| *up > LIMIT) && ups.iter().any(|up| *up < -LIMIT),
            "up sums pass ±{LIMIT}"
        );
        for device in devices() {
            let (expected, bound) =
                dense_expand_reference(device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, LIMIT);
            let (unclamped, _) =
                dense_expand_reference(
                    device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
                );
            assert!(
                expected
                    .iter()
                    .zip(&unclamped)
                    .zip(&bound)
                    .any(|((clamped, plain), bound)| f64::from((clamped - plain).abs()) > *bound),
                "{:?}: the clamp moves the expansion past its bound",
                device.backend()
            );
            let actual = dense_expand_native_arithmetic(
                &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6, Some(LIMIT), MAPPINGS[0], false,
            );
            assert_within(
                &format!("{:?} DeepSeek V4.1 shared expert rows {rows}", device.backend()),
                &actual,
                &expected,
                &bound,
            );
        }
    }
}

/// The paired compressed-code matrix path keeps both projection sums in
/// F32 until the original GLU epilogue. Cover its two activation fragments,
/// split-K exchange, distinct gate/up formats, and generic batch fallback.
#[test]
fn metal_dense_expand_matrix_pair_matches_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
    else {
        return;
    };
    for act in [Act::Bf16, Act::F16] {
        for (h, f) in [(256usize, 131usize), (2560, 67)] {
            let norm = norm_values(h, 63);
            for (gate_repr, up_repr) in [
                (Repr::gguf(Encoding::Q4_0), Repr::gguf(Encoding::Q4_0)),
                (Repr::gguf(Encoding::Q4_0), Repr::Q4k),
                (Repr::Q4k, Repr::Q4k),
                (Repr::Q5k, Repr::Q4k),
                (Repr::Q6k, Repr::Q5k),
                (Repr::Q5k, Repr::Q6k),
                (Repr::Q8, Repr::Q8),
            ] {
                let gate = weight(gate_repr, f, h, 61, 1.0);
                let up = weight(up_repr, f, h, 62, 1.0);
                for rows in [VERIFY_ROWS as usize + 1, 13, 16] {
                    let residual = uniform_values(rows * h, rows as u64, 1.0);
                    let out_rows = (0..rows as i32).rev().collect::<Vec<_>>();
                    let (expected, bound) = dense_expand_reference(
                        device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
                    );
                    for parts in [1, 2, 4] {
                        let mapping = Mapping {
                            batch_parts: parts,
                            ..gemm_mapping(64, 64, 1)
                        };
                        let actual = dense_expand_native(
                            &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6,
                            mapping,
                        );
                        assert_within(
                            &format!("matrix pair {gate_repr:?}/{up_repr:?} M{rows} parts{parts}"),
                            &actual,
                            &expected,
                            &bound,
                        );
                    }
                }
            }
        }
    }
}

/// The class walk (TILED 2) adds the row mapping's partial sums in the row
/// mapping's order, so it reproduces TILED 0 bit for bit under the same
/// LANES: `dense_expand` (paired) and `dense_output` (plain) over Q8_0 and
/// Q4_K, at every row count the GEMV serves (one to eight, all three
/// row-class launches), with weight rows that fill the last tile and that do
/// not, in mappings the walk serves (whole lane blocks a simdgroup, one and
/// two rows a lane).
#[test]
fn metal_class_walk_is_bit_identical_to_the_row_mapping() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let mappings = [
        (8, 1, 16),
        (8, 1, 8),
        (4, 1, 16),
        (4, 1, 8),
        (4, 2, 16),
        (16, 1, 16),
    ]
    .map(|(simdgroups, rows, lanes)| Mapping {
        simdgroups,
        rows,
        lanes,
        ..gemm_mapping(64, 64, 1)
    });
    for repr in [Repr::Q8, Repr::Q4k] {
        for (h, f) in [(2048usize, 96usize), (2048, 72)] {
            let gate = weight(repr, f, h, 71, 1.0);
            let up = weight(repr, f, h, 72, 1.0);
            let down = weight(repr, f, h, 73, 1.0);
            let norm = norm_values(h, 74);
            for rows in 1..=VERIFY_ROWS as usize {
                let mut rng = Rng::new(rows as u64 + 75);
                let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
                let narrow = (0..rows * f).map(|_| rng.symmetric()).collect::<Vec<_>>();
                let product = (0..rows * h)
                    .map(|_| act.round(rng.symmetric()))
                    .collect::<Vec<_>>();
                let out_rows = (0..rows as i32).collect::<Vec<_>>();
                for mapping in mappings {
                    let walked = Mapping {
                        tiled: 2,
                        ..mapping
                    };
                    let expand = |mapping| {
                        dense_expand_native(
                            &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6,
                            mapping,
                        )
                    };
                    assert!(
                        same(&expand(walked), &expand(mapping)),
                        "dense_expand {repr:?} {f}x{h} rows {rows} {mapping:?}"
                    );
                    let output = |mapping| {
                        dense_output_native(
                            &device, act, &down, &narrow, rows, &product, &out_rows, mapping,
                        )
                    };
                    assert!(
                        same(&output(walked), &output(mapping)),
                        "dense_output {repr:?} {f}x{h} rows {rows} {mapping:?}"
                    );
                }
            }
        }
    }
}

/// Every tall tile of the Metal dense entries.
const TALL_TILES: [Tall; 6] = [
    TALL_DEFAULT,
    Tall {
        rows: 256,
        columns: 128,
        stagers: 1,
    },
    Tall {
        rows: 512,
        columns: 64,
        stagers: 1,
    },
    Tall {
        rows: 256,
        columns: 64,
        stagers: 2,
    },
    Tall {
        rows: 128,
        columns: 128,
        stagers: 1,
    },
    Tall {
        rows: 512,
        columns: 128,
        stagers: 2,
    },
];

/// The tall GEMM multiplies the staged tile's operand values in its K order
/// per output, so TALL 1 reproduces TALL 0 bit for bit: paired and plain, in
/// every packed format and tall tile, over whole row tiles (128, 192), a row
/// count past its last 64-row and 16-row groups (200), and weight rows past
/// the last tile (200 features, 72 outputs).
#[test]
fn metal_tall_gemm_is_bit_identical_to_the_staged_tiles() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let staged = gemm_mapping(64, 64, 1);
    for repr in [
        Repr::Q4k,
        Repr::Q5k,
        Repr::Q6k,
        Repr::Q8,
        Repr::gguf(Encoding::Iq4Xs),
        Repr::Bf16,
    ] {
        let (h, f) = (256, 200);
        let gate = weight(repr, f, h, 71, 1.0);
        let up = weight(repr, f, h, 72, 1.0);
        let norm = norm_values(h, 73);
        let (outputs, k) = (72, 512);
        let down = weight(repr, outputs, k, 74, 1.0);
        for rows in [128usize, 192, 200] {
            let mut rng = Rng::new(rows as u64 + 75);
            let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let narrow = (0..rows * outputs)
                .map(|_| rng.symmetric())
                .collect::<Vec<_>>();
            // The products as the native reads them: `dense_output_native`
            // publishes them as A rows, so the host model takes them rounded
            // to A too.
            let product = (0..rows * k).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>();
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            let expand = |mapping| {
                dense_expand_native(
                    &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6, mapping,
                )
            };
            let output = |mapping| {
                dense_output_native(
                    &device, act, &down, &narrow, rows, &product, &out_rows, mapping,
                )
            };
            let (expand_staged, output_staged) = (expand(staged), output(staged));
            let (expand_expected, expand_bound) = dense_expand_reference(
                device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
            );
            let (output_expected, output_bound) = dense_output_reference(
                device.backend(), act, &down, &narrow, &product, &out_rows,
            );
            for tile in TALL_TILES {
                let mapping = Mapping {
                    tall: Some(tile),
                    ..staged
                };
                let (expand_tall, output_tall) = (expand(mapping), output(mapping));
                assert_within(
                    &format!("tall dense_expand {repr:?} rows {rows} {tile:?}"),
                    &expand_tall,
                    &expand_expected,
                    &expand_bound,
                );
                assert_within(
                    &format!("tall dense_output {repr:?} rows {rows} {tile:?}"),
                    &output_tall,
                    &output_expected,
                    &output_bound,
                );
                assert!(
                    same(&expand_tall, &expand_staged),
                    "dense_expand {repr:?} rows {rows} {tile:?}"
                );
                assert!(
                    same(&output_tall, &output_staged),
                    "dense_output {repr:?} rows {rows} {tile:?}"
                );
            }
        }
    }
}

/// `attention_project`'s batched launch (VERIFY_ROWS + 1..16 rows) takes the matrix GEMV
/// where every segment's weights admit it at the width, else the batched rows;
/// at widths that fill whole 32-value groups of a symmetric product but not
/// whole 256-value blocks (288) and whole blocks (512), in both project modes
/// (mode 1 skips the query segment's rows), its results are the batched
/// rows' within a reassociation of the same sums.
#[test]
fn metal_attention_project_matrix_gemv_matches_the_batched_rows() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let mapping = gemm_mapping(64, 64, 1);
    let (kv, g, w) = (1, 3, 40);
    let rows_of = [kv * g * 2 * w, kv * w, kv * w];
    for (repr, d) in [(Repr::Q8, 288usize), (Repr::Q8, 512), (Repr::Q4k, 512)] {
        let weights = (0..3).map(|i| weight(repr, rows_of[i], d, 71 + i as u64, 1.0)).collect::<Vec<_>>();
        let norm = norm_values(d, 74);
        for rows in [9usize, 12, 16] {
            let mut rng = Rng::new(rows as u64 + 75);
            let hidden = (0..rows * d).map(|_| rng.symmetric()).collect::<Vec<_>>();
            for project_mode in [0, 1] {
                let project = |matrix: bool| {
                    let element = repr.resident(&device);
                    let elements = [
                        ("NW", Element::bf16()),
                        ("QW", element),
                        ("GW", Element::bf16()),
                        ("KW", element),
                        ("VW", element),
                        ("IQW", Element::bf16()),
                        ("IKW", Element::bf16()),
                        ("A", act.element()),
                        ("Y", act.element()),
                        ("IY", act.element()),
                    ];
                    let specialization =
                        attention_project_specialization_on(&device, &attention_project_statics(d, kv, g, w), mapping);
                    let specialization = if matrix {
                        let admitted = with_matrix::<attention_project::Entry>(&device, specialization.clone(), &elements);
                        assert!(
                            declared::declared_at(
                                &device,
                                &seismic::generated::bound_entry::<attention_project::Entry>(&elements, None),
                                &specialization
                                    .with_param("MATRIX_FROM", 2)
                                    .with_launch_param(common::metal_launch::<attention_project::Entry>("batch"), "BATCH_ROWS", 1),
                            )
                            .is_ok(),
                            "attention_project {repr:?} D {d}: the matrix GEMV is not admitted, so the comparison would be vacuous"
                        );
                        admitted
                    } else {
                        specialization
                    };
                    let out = declared::prepared(
                        &device,
                        &attention_project::native_entry_with(attention_project::Elements {
                            NW: Element::bf16(),
                            QW: element,
                            GW: Element::bf16(),
                            KW: element,
                            VW: element,
                            IQW: Element::bf16(),
                            IKW: Element::bf16(),
                            A: act.element(),
                            Y: act.element(),
                            IY: act.element(),
                        }),
                        &specialization,
                    )
                    .unwrap()
                    .call(&charges, attention_project::Args {
                        hidden: &f32_tensor(&device, &[rows, d], &hidden),
                        input_norm: &bf16_norm(&device, &norm),
                        query_weight: &weights[0].tensor(&device),
                        gate_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                        key_weight: &weights[1].tensor(&device),
                        value_weight: &weights[2].tensor(&device),
                        indexer_query_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                        indexer_key_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                        epsilon: 1e-6,
                        project_mode,
                        query_scale: &no_scale(&device),
                        gate_scale: &no_scale(&device),
                        key_scale: &no_scale(&device),
                        value_scale: &no_scale(&device),
                        query_bound: &absent_bound(&device),
                        gate_bound: &absent_bound(&device),
                        key_bound: &absent_bound(&device),
                        value_bound: &absent_bound(&device),
                        indexer_query_bound: &absent_bound(&device),
                        indexer_key_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    })
                    .unwrap();
                    [read_act(act, &out.r0), read_act(act, &out.r2), read_act(act, &out.r3)]
                };
                let (matrix, batched) = (project(true), project(false));
                for (segment, (matrix, batched)) in matrix.iter().zip(&batched).enumerate() {
                    if project_mode == 1 && segment == 0 {
                        assert!(
                            matrix.iter().chain(batched).all(|value| *value == 0.0),
                            "attention_project {repr:?} D {d} M {rows}: mode 1 leaves the query segment nonzero"
                        );
                        continue;
                    }
                    let (relative, worst) = relative_difference(
                        &batched.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
                        &matrix.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
                    );
                    assert!(
                        relative <= 1e-2,
                        "attention_project {repr:?} D {d} M {rows} mode {project_mode} segment {segment}: {relative:.2e}, {worst:.2e}"
                    );
                }
            }
        }
    }
}

/// The attention and recurrent projections under TALL 1 reproduce TALL 0 bit
/// for bit, as the dense entries do: the segmented projections (query | key |
/// value, with and without the zeroed query; qkv | z | alpha | beta), and the
/// output projection, over whole row tiles and a row count past its last
/// 64-row and 16-row groups.
#[test]
fn metal_tall_segmented_projections_are_bit_identical_to_the_staged_tiles() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let staged = gemm_mapping(64, 64, 1);
    let (d, kv, g, w) = (256, 1, 3, 40);
    let rows_of = [kv * g * 2 * w, kv * w, kv * w];
    let reprs = [Repr::Q4k, Repr::Q8, Repr::Q6k];
    let weights = (0..3)
        .map(|i| weight(reprs[i], rows_of[i], d, 81 + i as u64, 1.0))
        .collect::<Vec<_>>();
    let norm = norm_values(d, 84);
    let (outputs, heads, width) = (72, 8, 64);
    let out_weight = weight(Repr::Q5k, outputs, heads * width, 85, 1.0);
    let (nk, nv, head_width) = (1, 3, 24);
    let recurrent_reprs = [Repr::Q5k, Repr::Q4k, Repr::Q8, Repr::Bf16];
    let recurrent_rows = [(2 * nk + nv) * head_width, nv * head_width, nv, nv];
    let recurrent_weights = (0..4)
        .map(|i| weight(recurrent_reprs[i], recurrent_rows[i], d, 90 + i as u64, 1.0))
        .collect::<Vec<_>>();
    for rows in [128usize, 200] {
        let mut rng = Rng::new(rows as u64 + 86);
        let hidden = (0..rows * d).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let narrow = (0..rows * outputs)
            .map(|_| rng.symmetric())
            .collect::<Vec<_>>();
        let gated = (0..rows * heads * width)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        let project = |mapping, project_mode| {
            let out = declared::prepared(
                &device,
                &attention_project::native_entry_with(attention_project::Elements {
                    NW: Element::bf16(),
                    QW: reprs[0].resident(&device),
                    GW: Element::bf16(),
                    KW: reprs[1].resident(&device),
                    VW: reprs[2].resident(&device),
                    IQW: Element::bf16(),
                    IKW: Element::bf16(),
                    A: act.element(),
                    Y: act.element(),
                    IY: act.element(),
                }),
                &attention_project_specialization_on(
                    &device,
                    &attention_project_statics(d, kv, g, w),
                    mapping,
                ),
            )
            .unwrap()
            .call(&charges, attention_project::Args {
                hidden: &f32_tensor(&device, &[rows, d], &hidden),
                input_norm: &bf16_norm(&device, &norm),
                query_weight: &weights[0].tensor(&device),
                gate_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                key_weight: &weights[1].tensor(&device),
                value_weight: &weights[2].tensor(&device),
                indexer_query_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                indexer_key_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                epsilon: 1e-6,
                project_mode,
                query_scale: &no_scale(&device),
                gate_scale: &no_scale(&device),
                key_scale: &no_scale(&device),
                value_scale: &no_scale(&device),
                query_bound: &absent_bound(&device),
                gate_bound: &absent_bound(&device),
                key_bound: &absent_bound(&device),
                value_bound: &absent_bound(&device),
                indexer_query_bound: &absent_bound(&device),
                indexer_key_bound: &absent_bound(&device),
                rht: &no_rht(&device),
            })
            .unwrap();
            [
                read_act(act, &out.r0),
                read_act(act, &out.r2),
                read_act(act, &out.r3),
            ]
        };
        let output = |mapping| {
            let out = declared::prepared(
                &device,
                &attention_output::native_entry_with(attention_output::Elements {
                    OW: out_weight.repr.resident(&device),
                    A: act.element(),
                }),
                &with_matrix::<attention_output::Entry>(
                    &device,
                    attention_output_specialization_on(
                        &device,
                        &[("D", outputs), ("Q", heads), ("W", width)],
                        mapping,
                    ),
                    &[("OW", out_weight.repr.resident(&device)), ("A", act.element())],
                ),
            )
            .unwrap()
            .call(&charges, attention_output::Args {
                hidden: &f32_tensor(&device, &[rows, outputs], &narrow),
                inject: &no_inject(&device, rows as u64),
                gated: &act_tensor(&device, act, &[rows, heads, width], &gated),
                output_weight: &out_weight.tensor(&device),
                unrounded: 0,
                output_scale: &no_scale(&device),
                output_bound: &absent_bound(&device),
                rht: &no_rht(&device),
            })
            .unwrap()
            .value;
            read_f32(&out)
        };
        let recurrent = |mapping| {
            let out = declared::prepared(
                &device,
                &gated_delta_project::native_entry_with(gated_delta_project::Elements {
                    NW: Element::bf16(),
                    QW: recurrent_reprs[0].resident(&device),
                    GW: recurrent_reprs[1].resident(&device),
                    AW: recurrent_reprs[2].resident(&device),
                    BW: recurrent_reprs[3].resident(&device),
                    A: act.element(),
                }),
                &gated_delta_project_specialization_on(
                    &device,
                    &[("H", d), ("NK", nk), ("NV", nv), ("W", head_width)],
                    mapping,
                ),
            )
            .unwrap()
            .call(&charges, gated_delta_project::Args {
                hidden: &f32_tensor(&device, &[rows, d], &hidden),
                input_norm: &bf16_norm(&device, &norm),
                qkv_weight: &recurrent_weights[0].tensor(&device),
                gate_weight: &recurrent_weights[1].tensor(&device),
                alpha_weight: &recurrent_weights[2].tensor(&device),
                beta_weight: &recurrent_weights[3].tensor(&device),
                epsilon: 1e-6,
                qkv_scale: &no_scale(&device),
                gate_scale: &no_scale(&device),
                qkv_bound: &absent_bound(&device),
                gate_bound: &absent_bound(&device),
                rht: &no_rht_masked(&device),
            })
            .unwrap()
            .value;
            read_act(act, &out)
        };
        let project_staged = [project(staged, 0), project(staged, 1)];
        let output_staged = output(staged);
        let recurrent_staged = recurrent(staged);
        for tile in TALL_TILES {
            let mapping = Mapping {
                tall: Some(tile),
                ..staged
            };
            assert!(
                same(&recurrent(mapping), &recurrent_staged),
                "gated_delta_project rows {rows} {tile:?}"
            );
            for (mode, expected) in project_staged.iter().enumerate() {
                let actual = project(mapping, mode as i32);
                for (segment, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        same(actual, expected),
                        "attention_project segment {segment} mode {mode} rows {rows} {tile:?}"
                    );
                }
            }
            assert!(
                same(&output(mapping), &output_staged),
                "attention_output rows {rows} {tile:?}"
            );
        }
    }
}

fn dense_output_native(
    device: &Device,
    act: Act,
    down: &Weight,
    residual: &[f32],
    rows: usize,
    product: &[f32],
    out_rows: &[i32],
    mapping: Mapping,
) -> Vec<f32> {
    dense_output_native_arithmetic(
        device, act, down, residual, rows, product, out_rows, mapping, false,
    )
}

fn dense_output_native_arithmetic(
    device: &Device,
    act: Act,
    down: &Weight,
    residual: &[f32],
    rows: usize,
    product: &[f32],
    out_rows: &[i32],
    mapping: Mapping,
    int8: bool,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let (h, f) = (down.rows, down.k);
    let mut specialization = dense_output_specialization_on(device, &[("H", h), ("F", f)], mapping);
    if is_cpu(device) || device.backend() == BackendName::Metal {
        specialization = specialization.with_param("INT8", u64::from(int8));
    }
    let specialization = with_matrix::<dense_output::Entry>(
        device,
        specialization,
        &[("A", act.element()), ("DW", down.repr.resident(&device))],
    );
    dense_output_call(device, act, down, residual, rows, product, out_rows, &specialization, &absent_bound(device))
}

/// `dense_output` under `specialization`, its bound port `bound`.
fn dense_output_call(
    device: &Device,
    act: Act,
    down: &Weight,
    residual: &[f32],
    rows: usize,
    product: &[f32],
    out_rows: &[i32],
    specialization: &NativeSpecialization,
    bound: &Tensor,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let (h, f) = (down.rows, down.k);
    let kernel = declared::prepared(
        device,
        &dense_output::native_entry_with(dense_output::Elements {
            A: act.element(),
            DW: down.repr.resident(device),
        }),
        specialization,
    )
    .unwrap();
    let out = kernel
        .call(&charges, dense_output::Args {
            residual: &f32_tensor(device, &[rows, h], residual),
            inject: &f32_tensor(device, &[out_rows.len(), 0], &[]),
            product: &act_tensor(device, act, &[out_rows.len(), f], product),
            down_weight: &down.tensor(device),
            out_rows: &i32_tensor(device, &[out_rows.len()], out_rows),
            down_scale: &f32_tensor(device, &[0], &[]),
            down_bound: bound,
        })
        .unwrap()
        .value;
    read_f32(&out)
}

#[test]
fn cpu_int8_dense_output_agrees_with_exact_projection() {
    let device = seismic_native_tests::cpu();
    let (h, f, rows) = (37, 512, 9);
    let down = weight(Repr::Q4k, h, f, 313, 1.0);
    let mut random = Rng::new(314);
    let product = (0..rows * f)
        .map(|_| random.symmetric())
        .collect::<Vec<_>>();
    let residual = vec![0.0; rows * h];
    let out_rows = (0..rows as i32).collect::<Vec<_>>();
    let exact = dense_output_native_arithmetic(
        &device,
        Act::Bf16,
        &down,
        &residual,
        rows,
        &product,
        &out_rows,
        Mapping {
            rows: 8,
            ..MAPPINGS[0]
        },
        false,
    );
    let int8 = dense_output_native_arithmetic(
        &device,
        Act::Bf16,
        &down,
        &residual,
        rows,
        &product,
        &out_rows,
        Mapping {
            rows: 8,
            ..MAPPINGS[0]
        },
        true,
    );
    let error = exact
        .iter()
        .zip(&int8)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>();
    let scale = exact.iter().map(|value| value.powi(2)).sum::<f32>();
    assert!(
        error <= 0.05f32.powi(2) * scale,
        "relative CPU INT8 error {}",
        (error / scale).sqrt()
    );
}

/// Metal's INT8 form codes every activation group by the CPU's rule on F16's
/// grid, which its scales are stored in (`int8_rule`): weights that read one
/// column each (`int8_rule::probe_blocks`) make each output its column's
/// `d * code` (rounded to BF16 by the projection's store), which matches the
/// rule's on ties, their BF16 neighbours, subnormal scales, zero groups and
/// groups with a NaN or ±Inf (every output NaN). Groups with F32 subnormal values are left out: Metal's F32
/// arithmetic flushes them. Devices without tensor operations run no INT8
/// quantization.
#[test]
fn metal_int8_activations_follow_the_cpu_rule() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    if !device.forms_tensor_operations() {
        eprintln!("no tensor operations: Metal runs no INT8 quantization here");
        return;
    }
    let (h, f) = (64, 512);
    let down = gguf_weight_of(Format::Q8, h, f, &int8_rule::probe_blocks(h, f));
    let mapping = Mapping {
        tall: Some(TALL_DEFAULT),
        ..gemm_mapping(64, 64, 1)
    };
    let groups = int8_rule::blocks()
        .into_iter()
        .filter(|group| !int8_rule::has_subnormal(group))
        .collect::<Vec<_>>();
    // INT8 runs past 64 rows.
    for (at, groups) in groups.chunks(128).enumerate() {
        let rows = groups.len().max(65);
        let mut product = vec![0.0f32; rows * f];
        for (row, group) in groups.iter().enumerate() {
            product[row * f..row * f + int8_rule::GROUP].copy_from_slice(group);
        }
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        let out = dense_output_native_arithmetic(
            &device,
            Act::Bf16,
            &down,
            &vec![0.0; rows * h],
            rows,
            &product,
            &out_rows,
            mapping,
            true,
        );
        int8_rule::assert_codes(
            &format!("Metal INT8 groups {at}"),
            groups,
            &out[..groups.len() * h],
            h,
            int8_rule::Grid::F16,
            // The store rounds `d * code` to BF16 (2^-9 relative), under half
            // of a code step (1 / 127) at every code.
            2f64.powi(-8),
        );
    }
}

/// Metal's INT8 form of the down projection: int8 activations per (row, 32
/// columns) against the exact weights. On tensor operations with admitted
/// weights its results differ from the tall form's by the activation
/// quantization alone. Weights not admitted to the int8 GEMM (Q6_K) have no
/// INT8 configuration.
#[test]
fn metal_int8_dense_output_agrees_with_the_tall_form() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    if !device.forms_tensor_operations() {
        return;
    }
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let tall = Mapping {
        tall: Some(TALL_DEFAULT),
        ..staged
    };
    let refused = declared::prepared(
        &device,
        &dense_output::native_entry_with(dense_output::Elements {
            A: act.element(),
            DW: Repr::Q6k.resident(&device),
        }),
        &with_matrix::<dense_output::Entry>(
            &device,
            dense_output_specialization_on(&device, &[("H", 192), ("F", 1024)], tall).with_param("INT8", 1),
            &[("A", act.element()), ("DW", Repr::Q6k.resident(&device))],
        ),
    );
    assert!(refused.is_err(), "Q6_K has no INT8 configuration");
    for repr in [
        Repr::Q4k,
        Repr::Q5k,
        Repr::gguf(Encoding::Iq4Xs),
        Repr::gguf(Encoding::Q3K),
        Repr::Q8,
    ] {
        let (outputs, k) = (192, 1024);
        let down = weight(repr, outputs, k, 91, 1.0);
        for rows in [128usize, 200, 512] {
            let mut rng = Rng::new(rows as u64 + 92);
            let residual = (0..rows * outputs)
                .map(|_| rng.symmetric())
                .collect::<Vec<_>>();
            let product = (0..rows * k).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            let run = |mapping, int8| {
                dense_output_native_arithmetic(
                    &device, act, &down, &residual, rows, &product, &out_rows, mapping, int8,
                )
            };
            let exact = run(staged, false);
            let int8 = run(tall, true);
            // The projection alone (the residual rows are exact in both).
            let projected = |values: &[f32]| {
                values
                    .iter()
                    .zip(&residual)
                    .map(|(value, residual)| f64::from(value - residual))
                    .collect::<Vec<_>>()
            };
            let (reference, actual) = (projected(&exact), projected(&int8));
            let scale = reference.iter().map(|value| value * value).sum::<f64>();
            let error = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>();
            let relative = (error / scale).sqrt();
            let worst = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
                / (scale / reference.len() as f64).sqrt();
            eprintln!(
                "int8 dense_output {repr:?} rows {rows}: relative RMS error {relative:.2e}, largest {worst:.2e} reference RMS"
            );
            assert!(
                relative <= 1.5e-2 && worst <= 0.1,
                "int8 dense_output {repr:?} rows {rows}: relative RMS error {relative:.2e}, largest {worst:.2e}"
            );
        }
    }
}

/// Metal's INT8 form at partial 256/512-column shapes (`K = 320` and `K = 640`,
/// multiples of 32 but not 256 or 512): both Q4_K (factored + biased) and Q8_0
/// (direct per-32 scales) are admitted and agree with the staged GEMM within
/// activation quantization error.
#[test]
fn metal_int8_partial_k_block_agrees_with_the_tall_form() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    if !device.forms_tensor_operations() {
        return;
    }
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let tall = Mapping {
        tall: Some(TALL_DEFAULT),
        ..staged
    };
    let (outputs, rows) = (192usize, 128usize);
    for repr in [Repr::Q4k, Repr::Q8] {
        for k in [320usize, 640usize] {
            let admitted = declared::prepared(
                &device,
                &dense_output::native_entry_with(dense_output::Elements {
                    A: act.element(),
                    DW: repr.resident(&device),
                }),
                &with_matrix::<dense_output::Entry>(
                    &device,
                    dense_output_specialization_on(
                        &device,
                        &[("H", outputs), ("F", k)],
                        tall,
                    )
                    .with_param("INT8", 1),
                    &[("A", act.element()), ("DW", repr.resident(&device))],
                ),
            );
            assert!(
                admitted.is_ok(),
                "INT8 must admit {repr:?} at K = {k}: {:?}",
                admitted.err()
            );
            let down = weight(repr, outputs, k, 131 + k as u64, 1.0);
            let mut rng = Rng::new(k as u64 + 132);
            let residual = (0..rows * outputs)
                .map(|_| rng.symmetric())
                .collect::<Vec<_>>();
            let product = (0..rows * k).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            let exact = dense_output_native_arithmetic(
                &device, act, &down, &residual, rows, &product, &out_rows, staged, false,
            );
            let int8 = dense_output_native_arithmetic(
                &device, act, &down, &residual, rows, &product, &out_rows, tall, true,
            );
            let projected = |values: &[f32]| {
                values
                    .iter()
                    .zip(&residual)
                    .map(|(value, residual)| f64::from(value - residual))
                    .collect::<Vec<_>>()
            };
            let (reference, actual) = (projected(&exact), projected(&int8));
            let (relative, worst) = relative_difference(&reference, &actual);
            eprintln!(
                "int8 dense_output partial-k {repr:?} K={k} rows {rows}: relative RMS error {relative:.2e}, largest {worst:.2e} reference RMS"
            );
            assert!(
                relative <= 1.5e-2 && worst <= 0.1,
                "int8 dense_output partial-k {repr:?} K={k} rows {rows}: relative RMS error {relative:.2e}, largest {worst:.2e}"
            );
        }
    }
}

/// The relative RMS difference of `actual` from `reference` and the largest
/// element difference in units of the reference RMS.
fn relative_difference(reference: &[f64], actual: &[f64]) -> (f64, f64) {
    let scale = reference.iter().map(|value| value * value).sum::<f64>();
    let error = reference
        .iter()
        .zip(actual)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>();
    let worst = reference
        .iter()
        .zip(actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    (
        (error / scale).sqrt(),
        worst / (scale / reference.len() as f64).sqrt(),
    )
}

/// `project_rows`' launches on Metal: the tall tile and the PACK tile.

/// `project_rows` (activation rows in, F32 rows out, no scale port) on Metal
/// under `mapping`, with the PACK tile launch `pack` or in an exact form.
fn project_rows_native(
    device: &Device,
    act: Act,
    weight: &Weight,
    source: &[f32],
    mapping: Mapping,
    pack: Option<Pack>,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let (n, k) = (weight.rows, weight.k);
    let rows = source.len() / k;
    let (bound, bound_extent) = weight.bound(device);
    let specialization = with_single_projection::<project_rows::Entry>(
        device,
        scoped_projection_specialization_on::<project_rows::Entry>(
            device,
            &[("G", 1), ("K", k), ("N", n)],
            mapping,
            true,
        )
        .with_static("WS", 0)
        .with_static("RHT", 0),
        mapping,
    );
    let specialization = with_absent_bounds(device, specialization, &["WB"]);
    let specialization = if bound_extent != 0 {
        specialization.with_static("WB", bound_extent as u64)
    } else {
        specialization
    };
    let specialization = with_pack::<project_rows::Entry>(
        specialization,
        pack.unwrap_or(PACK_DEFAULT),
    )
    .with_param("PACK", u64::from(pack.is_some()))
    .with_launch_param(common::metal_launch::<project_rows::Entry>("batch"), "BATCH_PARTS", mapping.batch_parts);
    let specialization = with_matrix::<project_rows::Entry>(
        device,
        specialization,
        &[("A", act.element()), ("W", weight.repr.resident(device)), ("Y", Element::f32())],
    );
    let kernel = declared::prepared(
        device,
        &project_rows::native_entry_with(project_rows::Elements {
            A: act.element(),
            W: weight.repr.resident(device),
            Y: Element::f32(),
        }),
        &specialization,
    )
    .unwrap();
    let out = kernel
        .call(&charges, project_rows::Args {
            source: &act_tensor(device, act, &[rows, k], source),
            weight: &weight.tensor(device),
            weight_scale: &f32_tensor(device, &[0], &[]),
            weight_bound: &bound,
            rht: &no_rht(device),
        })
        .unwrap()
        .value;
    read_f32(&out)
}

/// The packed operand (`packed::Packed`) of the PACK tile launch `pack` over
/// one weight of `repr` on `device`, a weight the form admits.
fn packed_operand(device: &Device, repr: Repr, pack: Pack) -> packed::Packed {
    let packing = repr.resident(device).metal_packing().expect("a weight the PACK form admits");
    packed::Packed::of(packing, pack.residue)
}

/// The inputs a packed form is judged on: the rows as drawn, then silenced
/// so that every run accumulator is exact (`packed::Silence`), which leaves
/// the reference's budget at the F16 fold's rounding.
fn packed_inputs(x: &[f32], k: usize) -> [(&'static str, Vec<f32>); 3] {
    [
        ("drawn", x.to_vec()),
        ("bottom lane silent", packed::silenced(x, k, packed::Silence::Bottom)),
        ("bottom lane alone", packed::silenced(x, k, packed::Silence::Others)),
    ]
}

/// The PACK tile launches a packed agreement test runs: every tile, and
/// with residue bits beside, the wide residue.
fn packed_launches(device: &Device, repr: Repr) -> Vec<Pack> {
    let mut all = pack_tiles();
    if repr.takes_residue(device) {
        all.push(PACK_WIDE);
    }
    all
}

/// Metal's tall and PACK forms of the plain projection over a format the
/// PACK form admits (`Element::metal_packing`; a generated test a format):
/// the tall tile gives the staged tile's bits; the PACK form, at each
/// residue width, is its packed reference's (`packed`) within its budget,
/// on drawn rows and on rows silenced for an exact accumulator, and every
/// tile launch gives the same bits.
fn metal_tall_and_packed_project_rows_agree_with_the_staged_form(format: Format) {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let repr = Repr::of(format);
    if repr.resident(&device).metal_packing().is_none() {
        return;
    }
    let (outputs, k) = (192, 1024);
    let weight = weight(repr, outputs, k, 97, 1.0);
    let (bound, bound_extent) = weight.bound(&device);
    let squares = (bound_extent > 0).then(|| read_f32(&bound));
    let wide = |values: &[f32]| values.iter().map(|value| f64::from(*value)).collect::<Vec<_>>();
    for rows in [128usize, 200, 512] {
        let mut rng = Rng::new(rows as u64 + 98);
        let source = (0..rows * k).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>();
        let exact = project_rows_native(&device, act, &weight, &source, staged, None);
        let tall = project_rows_native(&device, act, &weight, &source, pack_mapping(), None);
        assert!(
            exact.iter().zip(&tall).all(|(a, b)| a.to_bits() == b.to_bits()),
            "tall project_rows {repr:?} rows {rows} differs from the staged tile"
        );
        let mut first: Option<Vec<f32>> = None;
        for pack in packed_launches(&device, repr) {
            let operand = packed_operand(&device, repr, pack);
            // Tiles past the default give the same bits, on drawn rows.
            let judged = pack == PACK_DEFAULT || pack.residue != 1;
            for (input, x) in packed_inputs(&source, k).into_iter().filter(|(input, _)| judged || *input == "drawn") {
                let packed = project_rows_native(&device, act, &weight, &x, pack_mapping(), Some(pack));
                if input == "drawn" && pack.residue == 1 {
                    // Every tile launch gives the same bits.
                    let first = first.get_or_insert_with(|| packed.clone());
                    assert!(
                        first.iter().zip(&packed).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "packed project_rows {repr:?} rows {rows} {pack:?} differs from the default tile"
                    );
                }
                if !judged {
                    continue;
                }
                let reference = packed::reference(operand, k, &x, &[], &weight.values, squares.as_deref());
                let label = format!("packed project_rows {repr:?} rows {rows} {pack:?} {input}");
                let worst = packed::assert_within(&label, &reference, &wide(&packed), |_, expected, budget| {
                    Float::F32.rounded_from_exact(budget, expected)
                });
                eprintln!("{label}: largest difference {worst:.2} of its budget");
                if input == "drawn" {
                    let (relative, _) = relative_difference(&wide(&exact), &wide(&packed));
                    eprintln!("{label}: relative RMS difference from the staged form {relative:.2e}");
                }
            }
        }
    }
}

/// `dense_output` under Metal's PACK form with the tile launch `pack`.
#[allow(clippy::too_many_arguments)]
fn dense_output_packed(
    device: &Device,
    act: Act,
    down: &Weight,
    residual: &[f32],
    rows: usize,
    product: &[f32],
    out_rows: &[i32],
    pack: Pack,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let (h, f) = (down.rows, down.k);
    let (bound, bound_extent) = down.bound(device);
    let specialization = with_pack::<dense_output::Entry>(
        dense_output_specialization_on(device, &[("H", h), ("F", f)], pack_mapping()),
        pack,
    )
    .with_static("DB", bound_extent as u64);
    let specialization = with_matrix::<dense_output::Entry>(
        device,
        specialization,
        &[("A", act.element()), ("DW", down.repr.resident(device))],
    );
    dense_output_call(device, act, down, residual, rows, product, out_rows, &specialization, &bound)
}

/// Metal's PACK form of the down projection over a format the form admits
/// (a generated test a format), as for the plain projection
/// (`metal_tall_and_packed_project_rows_agree_with_the_staged_form`): at
/// each residue width its projection (less the exact residual) is the
/// packed reference's within its budget and the F32 sum with the residual,
/// on drawn and silenced rows, and every tile launch gives the same bits.
fn metal_packed_dense_output_agrees_with_the_staged_form(format: Format) {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let repr = Repr::of(format);
    if repr.resident(&device).metal_packing().is_none() {
        return;
    }
    let (outputs, k) = (192, 1024);
    let down = weight(repr, outputs, k, 91, 1.0);
    let (bound, bound_extent) = down.bound(&device);
    let squares = (bound_extent > 0).then(|| read_f32(&bound));
    for rows in [128usize, 200, 512] {
        let mut rng = Rng::new(rows as u64 + 92);
        let residual = (0..rows * outputs).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let product = (0..rows * k).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>();
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        // The projection alone (the residual rows are exact in both).
        let projected = |values: &[f32]| {
            values.iter().zip(&residual).map(|(value, residual)| f64::from(value - residual)).collect::<Vec<_>>()
        };
        let exact = projected(&dense_output_native_arithmetic(
            &device, act, &down, &residual, rows, &product, &out_rows, staged, false,
        ));
        let mut first: Option<Vec<f32>> = None;
        for pack in packed_launches(&device, repr) {
            let operand = packed_operand(&device, repr, pack);
            // Tiles past the default give the same bits, on drawn rows.
            let judged = pack == PACK_DEFAULT || pack.residue != 1;
            for (input, x) in packed_inputs(&product, k).into_iter().filter(|(input, _)| judged || *input == "drawn") {
                let packed = dense_output_packed(&device, act, &down, &residual, rows, &x, &out_rows, pack);
                if input == "drawn" && pack.residue == 1 {
                    // A sum is its element's tokens' and weight row's
                    // alone: every tile launch gives the same bits.
                    let first = first.get_or_insert_with(|| packed.clone());
                    assert!(
                        first.iter().zip(&packed).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "packed dense_output {repr:?} rows {rows} {pack:?} differs from the default tile"
                    );
                }
                if !judged {
                    continue;
                }
                let reference = packed::reference(operand, k, &x, &[], &down.values, squares.as_deref());
                let label = format!("packed dense_output {repr:?} rows {rows} {pack:?} {input}");
                let worst = packed::assert_within(&label, &reference, &projected(&packed), |i, expected, budget| {
                    Float::F32.rounded_from_exact(budget, f64::from(residual[i]) + expected)
                });
                eprintln!("{label}: largest difference {worst:.2} of its budget");
                if input == "drawn" {
                    let (relative, _) = relative_difference(&exact, &projected(&packed));
                    eprintln!("{label}: relative RMS difference from the staged form {relative:.2e}");
                }
            }
        }
    }
}

/// Metal's PACK form of the plain projection over a format the form admits
/// (a generated test a format), on rows where some tokens' runs hold a NaN,
/// +Inf or -Inf, alone among zeros or among values, beside finite partners
/// and beside each other: each such token's products are all NaN, and every
/// other token's are bit for bit those of the same rows with each such run
/// zero, so a non-finite run touches no token it shares elements with.
fn metal_packed_non_finite_runs_make_only_their_tokens_nan(format: Format) {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let repr = Repr::of(format);
    if repr.resident(&device).metal_packing().is_none() {
        return;
    }
    let (outputs, k, rows) = (192, 1024, 128);
    let weight = weight(repr, outputs, k, 93, 1.0);
    let run = packed_operand(&device, repr, PACK_DEFAULT).run();
    let mut rng = Rng::new(94);
    let drawn = (0..rows * k).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>();
    // (token, column, value, alone): tokens 2 e and 2 e + 1 share element e;
    // 20 and 21 share their run's elements.
    let cases = [
        (5, 3, f32::NAN, false),
        (6, 40, f32::INFINITY, true),
        (9, 1000, f32::NEG_INFINITY, false),
        (12, 517, f32::NAN, true),
        (20, 64, f32::INFINITY, false),
        (21, 70, f32::NAN, false),
        (127, 1023, f32::NAN, false),
    ];
    let (mut x, mut zeroed) = (drawn.clone(), drawn);
    for &(token, column, value, alone) in &cases {
        let first = token * k + column / run * run;
        zeroed[first..first + run].fill(0.0);
        if alone {
            x[first..first + run].fill(0.0);
        }
        x[token * k + column] = value;
    }
    let packed = project_rows_native(&device, act, &weight, &x, pack_mapping(), Some(PACK_DEFAULT));
    let reference = project_rows_native(&device, act, &weight, &zeroed, pack_mapping(), Some(PACK_DEFAULT));
    for token in 0..rows {
        let (got, want) = (&packed[token * outputs..][..outputs], &reference[token * outputs..][..outputs]);
        if cases.iter().any(|case| case.0 == token) {
            assert!(got.iter().all(|value| value.is_nan()), "{repr:?}: token {token}'s products are not all NaN");
        } else {
            assert!(
                got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{repr:?}: token {token} differs from its rows with the non-finite runs zero"
            );
        }
    }
}

/// The packed operand one PACK tile launch `pack` shares between weights of
/// `reprs` (one layout): coded for the largest centre among them.
fn shared_operand(device: &Device, reprs: &[Repr], pack: Pack) -> packed::Packed {
    let operands = reprs.iter().map(|&repr| packed_operand(device, repr, pack)).collect::<Vec<_>>();
    assert!(
        operands.iter().all(|o| (o.folds, o.residue) == (operands[0].folds, operands[0].residue)),
        "one operand serves weights of one layout: {reprs:?}"
    );
    packed::Packed { centre: operands.iter().map(|o| o.centre).max().unwrap(), ..operands[0] }
}

/// Metal's PACK form of the paired gate/up projection, as for the down
/// projection, with gate and up weights one packed operand serves (Q4_K,
/// Q5_K and q4g32s together, both Q6_K, or Q8_0 and iq4xs together; the
/// 2-bit, ternary and +-1 weights q2k, q2g64, q2g256, q1g128 and iq1s): at
/// each residue width, its gate and up sums are the packed reference's over
/// the host's normed rows, and the GLU output the activation's of them
/// within their budgets, on drawn rows and rows silenced for an exact
/// accumulator; every tile launch gives the same bits. Other pairs have no PACK configuration.
#[test]
fn metal_packed_dense_expand_agrees_with_the_staged_form() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let library = Library::of(BackendName::Metal);
    for (gate_repr, up_repr, served) in [
        (Repr::Q4k, Repr::Q4k, true),
        (Repr::Q5k, Repr::Q4k, true),
        (Repr::Q6k, Repr::Q6k, true),
        (Repr::gguf(Encoding::Q4_0), Repr::gguf(Encoding::Q4_0), true),
        (Repr::gguf(Encoding::Q4_0), Repr::Q4k, true),
        (Repr::Q8, Repr::Q8, true),
        (Repr::gguf(Encoding::Iq4Xs), Repr::gguf(Encoding::Iq4Xs), true),
        (Repr::gguf(Encoding::Iq4Xs), Repr::Q8, true),
        (Repr::gguf(Encoding::Iq4Nl), Repr::gguf(Encoding::Iq4Nl), true),
        (Repr::gguf(Encoding::Q2K), Repr::gguf(Encoding::Q2K), true),
        (Repr::gguf(Encoding::Q2_0), Repr::gguf(Encoding::Q2_0), true),
        (Repr::gguf(Encoding::Tq2_0), Repr::gguf(Encoding::Tq2_0), true),
        (Repr::gguf(Encoding::Q1_0), Repr::gguf(Encoding::Q1_0), true),
        (Repr::gguf(Encoding::Iq1S), Repr::gguf(Encoding::Iq1S), true),
        (Repr::Q4k, Repr::Q6k, false),
        (Repr::Q8, Repr::Q4k, false),
    ] {
        let (h, f) = (512, 192);
        let gate = weight(gate_repr, f, h, 93, 1.0);
        let up = weight(up_repr, f, h, 94, 1.0);
        let norm = norm_values(h, 95);
        let (gate_bound, gate_bound_extent) = gate.bound(&device);
        let (up_bound, up_bound_extent) = up.bound(&device);
        let bound = (gate_bound_extent > 0 && up_bound_extent > 0)
            .then(|| packed::served_bound(&[&read_f32(&gate_bound), &read_f32(&up_bound)]));
        let run = |pack: Pack, residual: &[f32], rows: usize| {
            let specialization = with_pack::<dense_expand::Entry>(
                dense_expand_specialization_on(&device, &[("H", h), ("F", f)], pack_mapping()),
                pack,
            )
            .with_static("GB", gate_bound_extent as u64)
            .with_static("UB", up_bound_extent as u64);
            let specialization = with_matrix::<dense_expand::Entry>(
                &device,
                specialization,
                &[
                    ("NW", Element::bf16()),
                    ("GW", gate.repr.resident(&device)),
                    ("UW", up.repr.resident(&device)),
                    ("A", act.element()),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &dense_expand::native_entry_with(dense_expand::Elements {
                    NW: Element::bf16(),
                    GW: gate.repr.resident(&device),
                    UW: up.repr.resident(&device),
                    A: act.element(),
                }),
                &specialization,
            )
            .ok()?;
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            Some(read_act(
                act,
                &kernel
                    .call(&charges, dense_expand::Args {
                        residual: &f32_tensor(&device, &[rows, h], residual),
                        norm: &bf16_norm(&device, &norm),
                        gate_weight: &gate.tensor(&device),
                        up_weight: &up.tensor(&device),
                        out_rows: &i32_tensor(&device, &[rows], &out_rows),
                        eps: 1e-6,
                        activation: 0,
                        glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                        gate_scale: &f32_tensor(&device, &[0], &[]),
                        up_scale: &f32_tensor(&device, &[0], &[]),
                        gate_bound: &gate_bound,
                        up_bound: &up_bound,
                        rht: &no_rht(&device),
                    })
                    .unwrap()
                    .value,
            ))
        };
        if !served {
            assert!(run(PACK_DEFAULT, &[], 0).is_none(), "{gate_repr:?} {up_repr:?} have no PACK configuration");
            continue;
        }
        let launches = packed_launches(&device, gate_repr)
            .into_iter()
            .filter(|pack| pack.residue == 1 || up.repr.takes_residue(&device))
            .collect::<Vec<_>>();
        for rows in [128usize, 200, 512] {
            let mut rng = Rng::new(rows as u64 + 96);
            let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            let exact = dense_expand_native_arithmetic(
                &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6, None, staged, false,
            );
            let wide = |values: &[f32]| values.iter().map(|value| f64::from(*value)).collect::<Vec<_>>();
            let mut first: Option<Vec<f32>> = None;
            for pack in launches.iter().copied() {
                let judged = pack == PACK_DEFAULT || pack.residue != 1;
                if pack.residue == 1 {
                    // Every tile launch gives the same bits.
                    let packed = run(pack, &residual, rows).unwrap();
                    if pack == PACK_DEFAULT {
                        let (relative, _) = relative_difference(&wide(&exact), &wide(&packed));
                        eprintln!(
                            "packed dense_expand {gate_repr:?} {up_repr:?} rows {rows}: relative RMS difference from the staged form {relative:.2e}"
                        );
                    }
                    let first = first.get_or_insert_with(|| packed.clone());
                    assert!(
                        first.iter().zip(&packed).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "packed dense_expand {gate_repr:?} {up_repr:?} rows {rows} {pack:?} differs from the default tile"
                    );
                }
                if !judged {
                    continue;
                }
                let operand = shared_operand(&device, &[gate_repr, up_repr], pack);
                for (input, residual) in packed_inputs(&residual, h) {
                    let packed = run(pack, &residual, rows).unwrap();
                    let (normed, slack): (Vec<_>, Vec<_>) = (0..rows)
                        .map(|r| rms_row(BackendName::Metal, act, &residual[r * h..(r + 1) * h], &norm, 1e-6))
                        .unzip();
                    let (normed, slack) = (normed.concat(), slack.concat());
                    let sums = [&gate, &up]
                        .map(|weight| packed::reference(operand, h, &normed, &slack, &weight.values, bound.as_deref()));
                    let [g, u] = &sums;
                    let glu = packed::Reference {
                        expected: g.expected.iter().zip(&u.expected).map(|(&g, &u)| silu_f64(g) * u).collect(),
                        budget: (0..g.expected.len())
                            .map(|i| {
                                silu_product_from_exact(
                                    act.float(),
                                    &library,
                                    (g.expected[i], g.budget[i]),
                                    (u.expected[i], u.budget[i]),
                                )
                            })
                            .collect(),
                    };
                    let label = format!("packed dense_expand {gate_repr:?} {up_repr:?} rows {rows} {pack:?} {input}");
                    let worst = packed::assert_within(&label, &glu, &wide(&packed), |_, _, budget| budget);
                    eprintln!("{label}: largest difference {worst:.2} of its budget");
                }
            }
        }
    }
}

fn recurrent_project_elements(
    device: &Device,
    reprs: [Repr; 4],
    act: Act,
) -> gated_delta_project::Elements {
    gated_delta_project::Elements {
        NW: Element::bf16(),
        QW: reprs[0].resident(device),
        GW: reprs[1].resident(device),
        AW: reprs[2].resident(device),
        BW: reprs[3].resident(device),
        A: act.element(),
    }
}

/// Metal's PACK form of the recurrent projection (qkv | z | alpha | beta), the
/// attention projection (query | key | value, with and without the zeroed
/// query) and the output projection past 64 rows. A segment whose weights the
/// packed operand serves on the device is the packed reference's over that
/// operand (`shared_operand`; the normed rows' rounding flips and the
/// activation rounding, or the F32 residual sum, beside), at each tile
/// launch and residue width, on drawn rows and rows silenced for an exact
/// accumulator; every other segment, and every segment on a device without
/// the form, is the staged tiles' bit for bit.
#[test]
fn metal_packed_recurrent_and_attention_projections_agree_with_the_staged_tiles() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let d = 512;
    let norm = norm_values(d, 84);
    let (kv, g, w) = (1, 1, 64);
    let project_rows = [kv * g * 2 * w, kv * w, kv * w];
    let project_reprs = [Repr::Q4k, Repr::Q5k, Repr::Q6k];
    let project_weights = (0..3)
        .map(|i| weight(project_reprs[i], project_rows[i], d, 181 + i as u64, 1.0))
        .collect::<Vec<_>>();
    let (outputs, heads, width) = (128, 8, 64);
    let out_weights = [
        Repr::Q5k,
        Repr::Q4k,
        Repr::Q6k,
        Repr::Q8,
        Repr::gguf(Encoding::Iq4Xs),
    ]
    .map(|repr| weight(repr, outputs, heads * width, 185, 1.0));
    let (nk, nv, head_width) = (1, 2, 32);
    let recurrent_reprs = [Repr::Q5k, Repr::Q4k, Repr::Q8, Repr::Bf16];
    let recurrent_rows = [(2 * nk + nv) * head_width, nv * head_width, nv, nv];
    let recurrent_weights = (0..4)
        .map(|i| {
            weight(
                recurrent_reprs[i],
                recurrent_rows[i],
                d,
                190 + i as u64,
                1.0,
            )
        })
        .collect::<Vec<_>>();
    let recurrent_columns = recurrent_rows.iter().sum::<usize>();
    let tiles = [
        PACK_DEFAULT,
        Pack {
            tokens: 2,
            weights_ahead: 1,
            ..PACK_DEFAULT
        },
    ];
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let wide = |values: &[f32]| values.iter().map(|value| f64::from(*value)).collect::<Vec<_>>();
    // The packed reference of `weight` under `operand` over `x` (`slack` its
    // flips), `actual` within it as `within` makes it.
    let judge = |label: String,
                 operand: packed::Packed,
                 (x, slack): (&[f32], &[f64]),
                 weight: &Weight,
                 bound: Option<&[f32]>,
                 actual: &[f64],
                 within: &dyn Fn(usize, f64, f64) -> f64| {
        let reference = packed::reference(operand, weight.k, x, slack, &weight.values, bound);
        let worst = packed::assert_within(&label, &reference, actual, within);
        eprintln!("packed {label}: largest difference {worst:.2} of its budget");
    };
    for rows in [128usize, 200, 512] {
        let mut rng = Rng::new(rows as u64 + 186);
        let hidden = (0..rows * d).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let narrow = (0..rows * outputs)
            .map(|_| rng.symmetric())
            .collect::<Vec<_>>();
        let gated = (0..rows * heads * width)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        // Drawn rows, then rows silenced for an exact accumulator.
        let silenced_hidden = packed_inputs(&hidden, d);
        let silenced_gated = packed_inputs(&gated, heads * width);
        for ((input, hidden), (_, gated)) in silenced_hidden.into_iter().zip(silenced_gated) {
            let (normed, flips): (Vec<_>, Vec<_>) = (0..rows)
                .map(|r| rms_row(BackendName::Metal, act, &hidden[r * d..(r + 1) * d], &norm, 1e-6))
                .unzip();
            let (normed, flips) = (normed.concat(), flips.concat());
            let activation = |_: usize, expected: f64, budget: f64| act.float().rounded_from_exact(budget, expected);
            let summed = |i: usize, expected: f64, budget: f64| {
                Float::F32.rounded_from_exact(budget, f64::from(narrow[i]) + expected)
            };
            let project = |pack: Option<Pack>, project_mode| {
                let specialization = attention_project_specialization_on(
                    &device,
                    &attention_project_statics(d, kv, g, w),
                    if pack.is_some() {
                        pack_mapping()
                    } else {
                        staged
                    },
                );
                let out = declared::prepared(
                    &device,
                    &attention_project::native_entry_with(attention_project::Elements {
                        NW: Element::bf16(),
                        QW: project_reprs[0].resident(&device),
                        GW: Element::bf16(),
                        KW: project_reprs[1].resident(&device),
                        VW: project_reprs[2].resident(&device),
                        IQW: Element::bf16(),
                        IKW: Element::bf16(),
                        A: act.element(),
                        Y: act.element(),
                        IY: act.element(),
                    }),
                    &match pack {
                        Some(pack) => with_pack::<attention_project::Entry>(specialization, pack),
                        None => specialization,
                    },
                )
                .unwrap()
                .call(&charges, attention_project::Args {
                    hidden: &f32_tensor(&device, &[rows, d], &hidden),
                    input_norm: &bf16_norm(&device, &norm),
                    query_weight: &project_weights[0].tensor(&device),
                    gate_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                    key_weight: &project_weights[1].tensor(&device),
                    value_weight: &project_weights[2].tensor(&device),
                    indexer_query_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                    indexer_key_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                    epsilon: 1e-6,
                    project_mode,
                    query_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    key_scale: &no_scale(&device),
                    value_scale: &no_scale(&device),
                    query_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    key_bound: &absent_bound(&device),
                    value_bound: &absent_bound(&device),
                    indexer_query_bound: &absent_bound(&device),
                    indexer_key_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap();
                [
                    read_act(act, &out.r0),
                    read_act(act, &out.r2),
                    read_act(act, &out.r3),
                ]
            };
            let output = |pack: Option<Pack>, weight: &Weight| {
                let (bound, bound_extent) = weight.bound(&device);
                let specialization = attention_output_specialization_on(
                    &device,
                    &[("D", outputs), ("Q", heads), ("W", width)],
                    if pack.is_some() {
                        pack_mapping()
                    } else {
                        staged
                    },
                )
                .with_static("OB", bound_extent as u64);
                let specialization = with_matrix::<attention_output::Entry>(
                    &device,
                    specialization,
                    &[("OW", weight.repr.resident(&device)), ("A", act.element())],
                );
                let out = declared::prepared(
                    &device,
                    &attention_output::native_entry_with(attention_output::Elements {
                        OW: weight.repr.resident(&device),
                        A: act.element(),
                    }),
                    &match pack {
                        Some(pack) => with_pack::<attention_output::Entry>(specialization, pack),
                        None => specialization,
                    },
                )
                .unwrap()
                .call(&charges, attention_output::Args {
                    hidden: &f32_tensor(&device, &[rows, outputs], &narrow),
                    inject: &no_inject(&device, rows as u64),
                    gated: &act_tensor(&device, act, &[rows, heads, width], &gated),
                    output_weight: &weight.tensor(&device),
                    unrounded: 0,
                    output_scale: &no_scale(&device),
                    output_bound: &bound,
                    rht: &no_rht(&device),
                })
                .unwrap()
                .value;
                // The projection alone (the residual rows are exact in every
                // form), each output's F32 sum less its residual.
                read_f32(&out)
                    .iter()
                    .zip(&narrow)
                    .map(|(value, residual)| f64::from(*value) - f64::from(*residual))
                    .collect::<Vec<_>>()
            };
            let recurrent = |pack: Option<Pack>| {
                let specialization = gated_delta_project_specialization_on(
                    &device,
                    &[("H", d), ("NK", nk), ("NV", nv), ("W", head_width)],
                    if pack.is_some() {
                        pack_mapping()
                    } else {
                        staged
                    },
                );
                let out = declared::prepared(
                    &device,
                    &gated_delta_project::native_entry_with(recurrent_project_elements(&device, recurrent_reprs, act)),
                    &match pack {
                        Some(pack) => with_pack::<gated_delta_project::Entry>(specialization, pack),
                        None => specialization,
                    },
                )
                .unwrap()
                .call(&charges, gated_delta_project::Args {
                    hidden: &f32_tensor(&device, &[rows, d], &hidden),
                    input_norm: &bf16_norm(&device, &norm),
                    qkv_weight: &recurrent_weights[0].tensor(&device),
                    gate_weight: &recurrent_weights[1].tensor(&device),
                    alpha_weight: &recurrent_weights[2].tensor(&device),
                    beta_weight: &recurrent_weights[3].tensor(&device),
                    epsilon: 1e-6,
                    qkv_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    qkv_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    rht: &no_rht_masked(&device),
                })
                .unwrap()
                .value;
                // The row-major projection as its segments' columns.
                let values = read_act(act, &out);
                let mut first = 0;
                recurrent_rows.map(|columns| {
                    let segment = values
                        .chunks(recurrent_columns)
                        .flat_map(|row| row[first..first + columns].iter().copied())
                        .collect::<Vec<_>>();
                    first += columns;
                    segment
                })
            };
            let project_staged = [project(None, 0), project(None, 1)];
            let recurrent_staged = recurrent(None);
            for pack in tiles {
                let actual = recurrent(Some(pack));
                let operand = shared_operand(&device, &recurrent_reprs[..2], pack);
                for (segment, name) in ["qkv", "z"].into_iter().enumerate() {
                    judge(
                        format!("gated_delta_project {name} rows {rows} {pack:?} {input}"),
                        operand,
                        (normed.as_slice(), flips.as_slice()),
                        &recurrent_weights[segment],
                        None,
                        &wide(&actual[segment]),
                        &activation,
                    );
                }
                for segment in 2..4 {
                    assert!(
                        same(&actual[segment], &recurrent_staged[segment]),
                        "gated_delta_project segment {segment} rows {rows} {pack:?}"
                    );
                }
                let operand = shared_operand(&device, &project_reprs[..2], pack);
                for (mode, expected) in project_staged.iter().enumerate() {
                    let actual = project(Some(pack), mode as i32);
                    for (segment, name) in ["query", "key"].into_iter().enumerate() {
                        if segment == 0 && mode == 1 {
                            assert!(
                                same(&actual[0], &expected[0]),
                                "attention_project zeroed query rows {rows} {pack:?}"
                            );
                            continue;
                        }
                        judge(
                            format!("attention_project {name} mode {mode} rows {rows} {pack:?} {input}"),
                            operand,
                            (normed.as_slice(), flips.as_slice()),
                            &project_weights[segment],
                            None,
                            &wide(&actual[segment]),
                            &activation,
                        );
                    }
                    // Multi-class segmented packing emits a dedicated operand
                    // for the Q6_K value weights too, so value runs packed.
                    judge(
                        format!("attention_project value mode {mode} rows {rows} {pack:?} {input}"),
                        packed_operand(&device, project_reprs[2], pack),
                        (normed.as_slice(), flips.as_slice()),
                        &project_weights[2],
                        None,
                        &wide(&actual[2]),
                        &activation,
                    );
                }
            }
            // Each output weight at each tile launch, and with residue bits at
            // the wide residue too.
            for weight in &out_weights {
                let (bound, bound_extent) = weight.bound(&device);
                let squares = (bound_extent > 0).then(|| read_f32(&bound));
                let wide_residue = weight.repr.takes_residue(&device).then_some(PACK_WIDE);
                for pack in tiles.into_iter().chain(wide_residue) {
                    judge(
                        format!("attention_output {:?} rows {rows} {pack:?} {input}", weight.repr),
                        packed_operand(&device, weight.repr, pack),
                        (gated.as_slice(), &[][..]),
                        weight,
                        squares.as_deref(),
                        &output(Some(pack), weight),
                        &summed,
                    );
                }
            }
        }
    }
}

/// Metal's PACK form of a segmented projection over 2-bit, ternary and +-1
/// weights (q2k, q2g64, q2g256, q1g128 and iq1s): the attention projection's
/// query, key and value of one such format, without its gate (an absent
/// segment, which the form leaves to the staged tiles). Each segment, one
/// operand serving all three, is the packed reference's over the host's
/// normed rows (their rounding flips in its budget) and the activation
/// rounding, on drawn rows and rows silenced for an exact accumulator, and
/// every tile launch gives the same bits.
#[test]
fn metal_packed_attention_project_agrees_with_the_staged_tiles_over_low_bit_weights() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let d = 512;
    let norm = norm_values(d, 87);
    let (kv, g, w) = (1, 1, 64);
    let segment_rows = [kv * g * 2 * w, kv * w, kv * w];
    for encoding in [Encoding::Q2K, Encoding::Q2_0, Encoding::Tq2_0, Encoding::Q1_0, Encoding::Iq1S] {
        let repr = Repr::gguf(encoding);
        if repr.resident(&device).metal_packing().is_none() {
            continue;
        }
        let weights = segment_rows
            .iter()
            .enumerate()
            .map(|(i, &rows)| weight(repr, rows, d, 201 + i as u64, 1.0))
            .collect::<Vec<_>>();
            for rows in [128usize, 200, 512] {
            let mut rng = Rng::new(rows as u64 + 202);
            let hidden = (0..rows * d).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let project = |pack: Option<Pack>, hidden: &[f32]| {
                let specialization = attention_project_specialization_on(
                    &device,
                    &attention_project_statics(d, kv, g, w),
                    if pack.is_some() { pack_mapping() } else { staged },
                );
                let out = declared::prepared(
                    &device,
                    &attention_project::native_entry_with(attention_project::Elements {
                        NW: Element::bf16(),
                        QW: repr.resident(&device),
                        GW: Element::bf16(),
                        KW: repr.resident(&device),
                        VW: repr.resident(&device),
                        IQW: Element::bf16(),
                        IKW: Element::bf16(),
                        A: act.element(),
                        Y: act.element(),
                        IY: act.element(),
                    }),
                    &match pack {
                        Some(pack) => with_pack::<attention_project::Entry>(specialization, pack),
                        None => specialization,
                    },
                )
                .unwrap()
                .call(&charges, attention_project::Args {
                    hidden: &f32_tensor(&device, &[rows, d], hidden),
                    input_norm: &bf16_norm(&device, &norm),
                    query_weight: &weights[0].tensor(&device),
                    gate_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                    key_weight: &weights[1].tensor(&device),
                    value_weight: &weights[2].tensor(&device),
                    indexer_query_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                    indexer_key_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                    epsilon: 1e-6,
                    project_mode: 0,
                    query_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    key_scale: &no_scale(&device),
                    value_scale: &no_scale(&device),
                    query_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    key_bound: &absent_bound(&device),
                    value_bound: &absent_bound(&device),
                    indexer_query_bound: &absent_bound(&device),
                    indexer_key_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap();
                [read_act(act, &out.r0), read_act(act, &out.r2), read_act(act, &out.r3)]
            };
            let wide = |values: &[f32]| values.iter().map(|value| f64::from(*value)).collect::<Vec<_>>();
            let expected = project(None, &hidden);
            let tiles = [
                PACK_DEFAULT,
                Pack { tokens: 2, weights_ahead: 1, ..PACK_DEFAULT },
            ];
            let actual = project(Some(tiles[0]), &hidden);
            let other = project(Some(tiles[1]), &hidden);
            for (segment, name) in ["query", "key", "value"].into_iter().enumerate() {
                assert!(
                    actual[segment].iter().zip(&other[segment]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "packed attention_project {repr:?} {name} rows {rows} {:?} differs from the default tile",
                    tiles[1]
                );
                let (relative, _) = relative_difference(&wide(&expected[segment]), &wide(&actual[segment]));
                eprintln!(
                    "packed attention_project {repr:?} {name} rows {rows}: relative RMS difference from the staged tiles {relative:.2e}"
                );
            }
            let operand = packed_operand(&device, repr, tiles[0]);
            for (input, hidden) in packed_inputs(&hidden, d) {
                let actual = project(Some(tiles[0]), &hidden);
                let (normed, slack): (Vec<_>, Vec<_>) = (0..rows)
                    .map(|r| rms_row(BackendName::Metal, act, &hidden[r * d..(r + 1) * d], &norm, 1e-6))
                    .unzip();
                let (normed, slack) = (normed.concat(), slack.concat());
                for (segment, name) in ["query", "key", "value"].into_iter().enumerate() {
                    let reference = packed::reference(operand, d, &normed, &slack, &weights[segment].values, None);
                    let label = format!("packed attention_project {repr:?} {name} rows {rows} {input}");
                    let worst = packed::assert_within(&label, &reference, &wide(&actual[segment]), |_, expected, budget| {
                        act.float().rounded_from_exact(budget, expected)
                    });
                    eprintln!("{label}: largest difference {worst:.2} of its budget");
                }
            }
        }
    }
}

/// Metal's INT8 form of the paired gate/up projection, as for the down
/// projection: on tensor operations with INT8-admitted weights (including
/// mixed formats sharing one sequential quantized operand), the GLU outputs
/// differ from the tall form's by the activation quantization. A pair with
/// Q6_K, which is not admitted to the int8 GEMM, has no INT8 configuration.
#[test]
fn metal_int8_dense_expand_agrees_with_the_tall_form() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    if !device.forms_tensor_operations() {
        return;
    }
    let act = Act::Bf16;
    let staged = gemm_mapping(64, 64, 1);
    let tall = Mapping {
        tall: Some(TALL_DEFAULT),
        ..staged
    };
    let refused = declared::prepared(
        &device,
        &dense_expand::native_entry_with(dense_expand::Elements {
            NW: Element::bf16(),
            GW: Repr::Q4k.resident(&device),
            UW: Repr::Q6k.resident(&device),
            A: act.element(),
        }),
        &with_matrix::<dense_expand::Entry>(
            &device,
            dense_expand_specialization_on(&device, &[("H", 512), ("F", 192)], tall).with_param("INT8", 1),
            &[
                ("NW", Element::bf16()),
                ("GW", Repr::Q4k.resident(&device)),
                ("UW", Repr::Q6k.resident(&device)),
                ("A", act.element()),
            ],
        ),
    );
    assert!(refused.is_err(), "Q4_K and Q6_K have no paired INT8 configuration");
    for (gate_repr, up_repr) in [
        (Repr::Q4k, Repr::Q4k),
        (Repr::Q8, Repr::Q8),
        (Repr::Q4k, Repr::Q8),
        (Repr::gguf(Encoding::Q3K), Repr::gguf(Encoding::Iq4Xs)),
    ] {
        let (h, f) = (512, 192);
        let gate = weight(gate_repr, f, h, 93, 1.0);
        let up = weight(up_repr, f, h, 94, 1.0);
        let norm = norm_values(h, 95);
        for rows in [128usize, 200, 512] {
            let mut rng = Rng::new(rows as u64 + 96);
            let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            let run = |mapping, int8| {
                dense_expand_native_arithmetic(
                    &device, act, &gate, &up, &residual, rows, &norm, &out_rows, 1e-6, None,
                    mapping, int8,
                )
            };
            let exact = run(staged, false);
            let int8 = run(tall, true);
            let scale = exact
                .iter()
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum::<f64>();
            let error = exact
                .iter()
                .zip(&int8)
                .map(|(a, b)| f64::from(a - b) * f64::from(a - b))
                .sum::<f64>();
            let relative = (error / scale).sqrt();
            eprintln!("int8 dense_expand ({gate_repr:?}, {up_repr:?}) rows {rows}: relative RMS error {relative:.2e}");
            assert!(
                relative <= 3e-2,
                "int8 dense_expand ({gate_repr:?}, {up_repr:?}) rows {rows}: relative RMS error {relative:.2e}"
            );
        }
    }
}

fn dense_output_reference(
    backend: BackendName,
    act: Act,
    down: &Weight,
    residual: &[f32],
    product: &[f32],
    out_rows: &[i32],
) -> (Vec<f32>, Vec<f64>) {
    let (h, f) = (down.rows, down.k);
    let form = down.form(backend, act, out_rows.len());
    let mut expected = Vec::new();
    let mut bound = Vec::new();
    for (r, row) in out_rows.iter().enumerate() {
        let x = down.operand_rows(&product[r * f..(r + 1) * f]);
        for n in 0..h {
            let (acc, products) = dot(&x, down.row(n));
            let (projected, value) = residual_output(act, acc, residual[*row as usize * h + n]);
            expected.push(value);
            bound.push(Float::F32.rounded(form.rounded(&products, act.float(), projected), value));
        }
    }
    (expected, bound)
}

/// A residual output: the sum `acc` rounded to A, and added to `residual`
/// in F32.
fn residual_output(act: Act, acc: f32, residual: f32) -> (f32, f32) {
    let projected = act.round(acc);
    (projected, residual + projected)
}

/// `packing_bound` on Metal equals its portable body over a format the PACK
/// form admits (a generated test a format), at a row count that leaves padding rows in a tile, with
/// the runs the registry gives the format.
fn packing_bound_matches_its_portable_body(format: Format) {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        if device.backend() != BackendName::Metal {
            continue;
        }
        let repr = Repr::of(format);
        if repr.resident(&device).metal_packing().is_none() {
            continue;
        }
        {
            let (rows, k) = (40, 512);
            let w = weight(repr, rows, k, 17, 1.0);
            let resident = repr.resident(&device);
            let runs = k / resident.metal_packing().unwrap().run() as usize;
            let outcome = interpret(
                &module,
                "packing_bound",
                &[("W", repr.storage())],
                vec![Input::Data(w.oracle()), floats(&[runs], &vec![0.0; runs])],
            );
            let input = outcome.inputs().nth(1).unwrap();
            let tensor = input.tensor();
            let expected = (0..tensor.element_count())
                .map(|i| tensor.read(i).unwrap() as f32)
                .collect::<Vec<_>>();
            let mut bound = f32_tensor(&device, &[runs], &vec![0.0; runs]);
            declared::prepared(
                &device,
                &packing_bound::native_entry_with(packing_bound::Elements { W: resident }),
                &NativeSpecialization::new(),
            )
            .unwrap()
            .call(&charges, packing_bound::Args {
                weight: &w.tensor(&device),
                bound: &mut bound,
            })
            .unwrap();
            let actual = bound.read_to_host().unwrap();
            let actual = actual
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{:?} {repr:?}", device.backend());
        }
    }
}

/// Dense bf16 weights (the GGUF formats: `gguf::<format>::`).
#[test]
fn bf16_dense_output_matches_its_portable_body_and_the_host_reference() {
    for device in devices() {
        dense_output_matches_its_portable_body_and_the_host_reference_on(&device, Repr::Bf16);
    }
}

#[test]
fn dense_expand_grid_formats_match_their_portable_body() {
    for device in devices() {
        dense_expand_matches_its_portable_body_on(
            &device,
            &[
                (Repr::gguf(Encoding::Iq2Xs), Repr::gguf(Encoding::Iq3Xxs)),
                (Repr::gguf(Encoding::Iq2Xxs), Repr::gguf(Encoding::Iq2Xxs)),
            ],
        );
    }
}

#[test]
fn dense_expand_gguf_formats_match_their_portable_body() {
    for device in devices() {
        dense_expand_matches_its_portable_body_on(
            &device,
            &[
                (Repr::gguf(Encoding::Q4_0), Repr::gguf(Encoding::Q4_0)),
                (Repr::gguf(Encoding::Iq4Nl), Repr::gguf(Encoding::Q4_0)),
                (Repr::gguf(Encoding::Mxfp4), Repr::gguf(Encoding::Q4_0)),
                // Weights that share their rows share an operand recipe.
                (Repr::Gguf(Format::NVFP4), Repr::Gguf(Format::NVFP4)),
                (Repr::Gguf(Format::NVFP4_A4), Repr::Gguf(Format::NVFP4_A4)),
                (Repr::gguf(Encoding::Q5_0), Repr::gguf(Encoding::Q5_1)),
                (Repr::gguf(Encoding::Q1_0), Repr::gguf(Encoding::Tq1_0)),
                (Repr::gguf(Encoding::Iq2S), Repr::gguf(Encoding::Iq1M)),
                (Repr::gguf(Encoding::Iq1S), Repr::gguf(Encoding::Iq1S)),
            ],
        );
    }
}

/// `dense_up` (Nemotron-H's ReLU² shared expert) over NVFP4 and Q4_0 weights
/// at every row class, at each backend's declared default configuration in
/// its exact form (INT8 = 0 where declared), against its portable body.
#[test]
fn dense_up_gguf_formats_match_their_portable_body() {
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (h, f) = (256, 40);
    for repr in [
        Repr::Gguf(Format::NVFP4),
        Repr::Gguf(Format::NVFP4_A4),
        Repr::gguf(Encoding::Q4_0),
    ] {
        let up = weight(repr, f, h, 21, 1.0);
        let norm = norm_values(h, 5);
        for outputs in [1usize, 2, 3, 6, 12, 18, 70] {
            let rows = outputs + 2;
            let out_rows = (0..outputs).map(|i| ((i * 5 + 1) % rows) as i32).collect::<Vec<_>>();
            let mut rng = Rng::new(rows as u64 + 7);
            let residual = (0..rows * h).map(|_| rng.symmetric() * 3.0).collect::<Vec<_>>();
            let outcome = interpret(
                &module,
                "dense_up",
                &[
                    ("NW", registry::dense(DType::BF16)),
                    ("UW", repr.storage()),
                    ("A", registry::dense(DType::BF16)),
                ],
                vec![
                    floats(&[rows, h], &residual),
                    activations(Act::Bf16, &[h], &norm),
                    Input::Data(up.oracle()),
                    ints(&[outputs], &out_rows),
                    Input::F32(1e-6),
                    Input::I32(2),
                    floats(&[0], &[]),
                ],
            );
            let oracle = result(&outcome, 0);
            // The host model's bound on `backend`: its form's, the rounding
            // flips of the normalized rows, and one rounding of the product.
            let bound = |backend: BackendName| {
                let form = up.form(backend, act, outputs);
                let mut bound = Vec::new();
                for row in &out_rows {
                    let source = *row as usize;
                    let (x, slack) = rms_row(
                        backend, act, &residual[source * h..(source + 1) * h], &norm, 1e-6,
                    );
                    let (x, slack) = up.operand_rows_with_slack(&x, &slack);
                    for n in 0..f {
                        let (u, products) = dot(&x, up.row(n));
                        let u = act.round(u);
                        let error = form.rounded(&products, act.float(), u) + slack_dot(&slack, up.row(n));
                        let value = act.round(u.max(0.0) * u.max(0.0));
                        bound.push(act.float().rounded(1.2 * 2.0 * f64::from(u.abs()) * error, value) + 1e-6);
                    }
                }
                bound
            };
            for device in devices() {
                let charges = seismic::Charges::tally(&device);
                let entry = dense_up::native_entry_with(dense_up::Elements {
                    NW: Element::bf16(),
                    UW: repr.resident(&device),
                    A: act.element(),
                });
                // The bound models the exact F32 path, so bind INT8 = 0
                // where the backend declares the Q8-activation form,
                // whatever the device's default.
                let exact: &[(&str, u64)] = match device.backend() {
                    BackendName::Cpu | BackendName::Cuda => &[("INT8", 0)],
                    _ => &[],
                };
                let specialization = declared::declared(&device, &entry, |name| match name {
                    "H" => h as u64,
                    "F" => f as u64,
                    "US" => 0,
                    _ => panic!("unexpected static {name}"),
                }, exact).unwrap();
                let native = entry.prepare(&device, &specialization).unwrap()
                .call(&charges, dense_up::Args {
                    residual: &f32_tensor(&device, &[rows, h], &residual),
                    norm: &bf16_norm(&device, &norm),
                    up_weight: &up.tensor(&device),
                    out_rows: &i32_tensor(&device, &[outputs], &out_rows),
                    eps: 1e-6,
                    activation: 2,
                    up_scale: &f32_tensor(&device, &[0], &[]),
                })
                .unwrap()
                .value;
                assert_within(
                    &format!("dense_up {repr:?} {:?} rows {outputs}", device.backend()),
                    &read_act(act, &native),
                    &oracle,
                    &bound(device.backend()),
                );
            }
        }
    }
}

/// Rows of `format` whose K is not a multiple of 256 (a partial last
/// 256-value block), at each model width whole blocks of it fill
/// (`Format::partial_block_widths`): on the portable body at the first and
/// on the host reference over the row classes at each.
fn dense_output_at_partial_block_widths_on(device: &Device, format: Format) {
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let repr = Repr::of(format);
    let widths = format.partial_block_widths();
    {
        // The portable body at the first width (the generated tests exist
        // only for formats with one).
        let f = widths[0];
        let h = 16;
        let down = weight(repr, h, f, 41, 1.0);
        let (rows, out_rows) = (3usize, vec![2, 0]);
        let mut rng = Rng::new(43);
        let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let product = (0..out_rows.len() * f)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        let outcome = interpret(
            &module,
            "dense_output",
            &[("A", registry::dense(DType::BF16)), ("DW", repr.storage())],
            vec![
                floats(&[rows, h], &residual),
                floats(&[out_rows.len(), 0], &[]),
                activations(act, &[out_rows.len(), f], &product),
                Input::Data(down.oracle()),
                ints(&[out_rows.len()], &out_rows),
                floats(&[0], &[]),
                // No packing bound.
                floats(&[0], &[]),
            ],
        );
        let oracle = result(&outcome, 0);
        let (_, bound) = dense_output_reference(device.backend(), act, &down, &residual, &product, &out_rows);
        for mapping in mappings_for(&device, &MAPPINGS) {
            let native = dense_output_native(
                &device, act, &down, &residual, rows, &product, &out_rows, mapping,
            );
            assert_within(
                &format!("dense_output portable {repr:?} K {f} {mapping:?}"),
                &native,
                &oracle,
                &bound,
            );
        }
    }
    for f in widths {
        let h = 72;
        let down = weight(repr, h, f, 42 + f as u64, 1.0);
        for rows in ROW_CLASSES {
            let mut rng = Rng::new(rows as u64 + f as u64);
            let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let out_rows = (0..rows)
                .map(|i| ((i * 5 + 1) % rows) as i32)
                .collect::<Vec<_>>();
            let product = (0..rows * f)
                .map(|_| act.round(rng.symmetric()))
                .collect::<Vec<_>>();
            let (expected, bound) = dense_output_reference(
                device.backend(), act, &down, &residual, &product, &out_rows,
            );
            for mapping in mappings_for(&device, &MAPPINGS) {
                let native = dense_output_native(
                    &device, act, &down, &residual, rows, &product, &out_rows, mapping,
                );
                assert_within(
                    &format!("dense_output {repr:?} K {f} M {rows} {mapping:?}"),
                    &native,
                    &expected,
                    &bound,
                );
            }
        }
    }
}

#[test]
fn metal_dense_output_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let (h, f) = (40, 256);
    let down = weight(Repr::Q4k, h, f, 31, 1.0);
    for rows in [1usize, 8, 32, 128] {
        let mut rng = Rng::new(rows as u64);
        let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let product = (0..rows * f)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        let (expected, bound) = dense_output_reference(device.backend(), act, &down, &residual, &product, &out_rows);
        let splits: &[u64] = if rows == 128 { &[1, 2, 4] } else { &[1] };
        for &split in splits {
            let actual = dense_output_native(
                &device,
                act,
                &down,
                &residual,
                rows,
                &product,
                &out_rows,
                gemm_mapping(64, 64, split),
            );
            assert_within(
                &format!("scoped dense_output rows {rows} split {split}"),
                &actual,
                &expected,
                &bound,
            );
        }
    }
}

/// `dense_output`'s matrix GEMV (the batched launch over Q4_K, Q5_K and Q6_K
/// weights), from nine rows (above `VERIFY_ROWS`) to sixteen, with every
/// BATCH_PARTS and weight rows that do not fill a fragment, against the host
/// reference; the GEMV below it (2 and 8 rows) alongside.
#[test]
fn metal_dense_output_matrix_gemv_matches_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    for repr in [Repr::Q4k, Repr::Q5k, Repr::Q6k] {
        for (h, f) in [(40usize, 256usize), (67, 512)] {
            let down = weight(repr, h, f, 37, 1.0);
            for rows in [2, VERIFY_ROWS as usize, VERIFY_ROWS as usize + 1, 13, 16] {
                let mut rng = Rng::new(rows as u64 + 11);
                let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
                let product = (0..rows * f)
                    .map(|_| act.round(rng.symmetric()))
                    .collect::<Vec<_>>();
                let out_rows = (0..rows as i32).collect::<Vec<_>>();
                let (expected, bound) = dense_output_reference(
                    device.backend(), act, &down, &residual, &product, &out_rows,
                );
                for (batch_simdgroups, batch_parts) in [(8, 2), (4, 1), (16, 4), (4, 4), (32, 2)] {
                    let actual = dense_output_native(
                        &device,
                        act,
                        &down,
                        &residual,
                        rows,
                        &product,
                        &out_rows,
                        Mapping {
                            batch_simdgroups,
                            batch_parts,
                            ..gemm_mapping(64, 64, 1)
                        },
                    );
                    assert_within(
                        &format!(
                            "matrix dense_output {repr:?} {h}x{f} rows {rows} simdgroups {batch_simdgroups} parts {batch_parts}"
                        ),
                        &actual,
                        &expected,
                        &bound,
                    );
                }
            }
        }
    }
}

/// Metal's MATRIX GEMV at partial 256-column shapes (`K = 320` and `K = 640`):
/// Q4_K (`MATRIX_CODES`), Q6_K (`MATRIX_RUNS`), and Q8_0 (`MATRIX_SYMMETRIC`)
/// are all admitted for `MATRIX = 1` and agree with the host reference across
/// `BATCH_PARTS` for both single (`dense_output`) and paired (`dense_expand`).
#[test]
fn metal_matrix_gemv_partial_k_block_matches_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let rows = 13usize;
    let h = 67usize;
    for k in [320usize, 640usize] {
        for repr in [Repr::Q4k, Repr::Q6k, Repr::Q8] {
            let admitted = declared::prepared(
                &device,
                &dense_output::native_entry_with(dense_output::Elements {
                    A: act.element(),
                    DW: repr.resident(&device),
                }),
                &dense_output_specialization_on(
                    &device,
                    &[("H", h), ("F", k)],
                    gemm_mapping(64, 64, 1),
                )
                .with_param("MATRIX_FROM", 2)
                .with_launch_param(common::metal_launch::<dense_output::Entry>("batch"), "BATCH_ROWS", 1),
            );
            assert!(
                admitted.is_ok(),
                "MATRIX must admit dense_output {repr:?} at K = {k}: {:?}",
                admitted.err()
            );
            let down = weight(repr, h, k, 141 + k as u64, 1.0);
            let mut rng = Rng::new(k as u64 + 142);
            let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let product = (0..rows * k)
                .map(|_| act.round(rng.symmetric()))
                .collect::<Vec<_>>();
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            let (expected, bound) = dense_output_reference(
                device.backend(), act, &down, &residual, &product, &out_rows,
            );
            for batch_parts in [1u64, 2, 4] {
                let actual = dense_output_native(
                    &device,
                    act,
                    &down,
                    &residual,
                    rows,
                    &product,
                    &out_rows,
                    Mapping {
                        batch_parts,
                        ..gemm_mapping(64, 64, 1)
                    },
                );
                assert_within(
                    &format!(
                        "matrix dense_output partial-k {repr:?} {h}x{k} rows {rows} parts {batch_parts}"
                    ),
                    &actual,
                    &expected,
                    &bound,
                );
            }
        }
        // Paired MATRIX (`dense_expand`) for both MATRIX_CODES (Q4_K) and MATRIX_RUNS (Q6_K).
        let norm = norm_values(k, 143 + k as u64);
        let residual = uniform_values(rows * k, 144 + k as u64, 1.0);
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        for repr in [Repr::Q4k, Repr::Q6k] {
            let gate = weight(repr, h, k, 145 + k as u64, 1.0);
            let up = weight(repr, h, k, 146 + k as u64, 1.0);
            let (expected, bound) = dense_expand_reference(
                device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
            );
            for batch_parts in [1u64, 2, 4] {
                let actual = dense_expand_native(
                    &device,
                    act,
                    &gate,
                    &up,
                    &residual,
                    rows,
                    &norm,
                    &out_rows,
                    1e-6,
                    Mapping {
                        batch_parts,
                        ..gemm_mapping(64, 64, 1)
                    },
                );
                assert_within(
                    &format!(
                        "matrix dense_expand partial-k {repr:?} {h}x{k} rows {rows} parts {batch_parts}"
                    ),
                    &actual,
                    &expected,
                    &bound,
                );
            }
        }
    }
}

/// Metal's MATRIX_RUNS GEMV for IQ grid weights: both carried local scales
/// (`iq2xxs@rows32`, via `simd_shuffle_xor` carry collection) and plane local
/// scales (`iq3xxs@rows32`, via direct bit-15 sign XOR) are admitted to
/// `MATRIX_FROM = 2` and agree with the host reference for single
/// (`dense_output`) and fused paired (`dense_expand`) across sub-tile, exact
/// tile, tail, and 2-tile row counts (`M = 4, 8, 13, 16`), multi-block and
/// split-superblock widths (`K = 256, 512, 768`), and `BATCH_PARTS = 1, 2, 4`.
#[test]
fn metal_matrix_runs_iq_grids_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let h = 67usize;
    let grid_reprs = [
        Repr::gguf(Encoding::Iq2Xxs),
        Repr::gguf(Encoding::Iq3Xxs),
    ];
    for k in [256usize, 512usize, 768usize] {
        for repr in grid_reprs {
            let single_admitted = declared::prepared(
                &device,
                &dense_output::native_entry_with(dense_output::Elements {
                    A: act.element(),
                    DW: repr.resident(&device),
                }),
                &dense_output_specialization_on(
                    &device,
                    &[("H", h), ("F", k)],
                    gemm_mapping(64, 64, 1),
                )
                .with_param("MATRIX_FROM", 2)
                .with_param("SMALL", 0)
                .with_launch_param(common::metal_launch::<dense_output::Entry>("batch"), "BATCH_ROWS", 1),
            );
            assert!(
                single_admitted.is_ok(),
                "MATRIX_RUNS must admit dense_output {repr:?} at K = {k}: {:?}",
                single_admitted.err()
            );
            let paired_admitted = declared::prepared(
                &device,
                &dense_expand::native_entry_with(dense_expand::Elements {
                    NW: Element::f32(),
                    GW: repr.resident(&device),
                    UW: repr.resident(&device),
                    A: act.element(),
                }),
                &dense_expand_specialization_on(
                    &device,
                    &[("H", k), ("F", h)],
                    gemm_mapping(64, 64, 1),
                )
                .with_param("MATRIX_FROM", 2)
                .with_param("SMALL", 0)
                .with_launch_param(common::metal_launch::<dense_expand::Entry>("batch"), "BATCH_ROWS", 1),
            );
            assert!(
                paired_admitted.is_ok(),
                "MATRIX_RUNS must admit paired dense_expand {repr:?} at K = {k}: {:?}",
                paired_admitted.err()
            );

            let down = weight(repr, h, k, 211 + k as u64, 1.0);
            let gate = weight(repr, h, k, 212 + k as u64, 1.0);
            let up = weight(repr, h, k, 213 + k as u64, 1.0);
            let norm = norm_values(k, 214 + k as u64);

            // Prepare once per (k, repr, batch_parts) so we do not recompile
            // identical Metal pipelines across every row count.
            let prepared_parts: Vec<_> = [1u64, 2, 4]
                .into_iter()
                .map(|batch_parts| {
                    let mapping = Mapping {
                        batch_parts,
                        ..gemm_mapping(64, 64, 1)
                    };
                    let out_spec = dense_output_specialization_on(
                        &device,
                        &[("H", h), ("F", k)],
                        mapping,
                    )
                    .with_param("MATRIX_FROM", 2)
                    .with_param("SMALL", 0);
                    let out_kernel = declared::prepared(
                        &device,
                        &dense_output::native_entry_with(dense_output::Elements {
                            A: act.element(),
                            DW: repr.resident(&device),
                        }),
                        &out_spec,
                    )
                    .unwrap();
                    let exp_spec = with_glu_limit(
                        &device,
                        dense_expand_specialization_on(&device, &[("H", k), ("F", h)], mapping),
                        0,
                    )
                    .with_param("MATRIX_FROM", 2)
                    .with_param("SMALL", 0);
                    let exp_kernel = declared::prepared(
                        &device,
                        &dense_expand::native_entry_with(dense_expand::Elements {
                            NW: Element::bf16(),
                            GW: repr.resident(&device),
                            UW: repr.resident(&device),
                            A: act.element(),
                        }),
                        &exp_spec,
                    )
                    .unwrap();
                    (batch_parts, out_kernel, exp_kernel)
                })
                .collect();

            for rows in [1usize, 4, 8, 9, 13, 16] {
                let mut rng = Rng::new(k as u64 + rows as u64 * 17 + 215);
                let residual_out = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
                let product = (0..rows * k)
                    .map(|_| act.round(rng.symmetric()))
                    .collect::<Vec<_>>();
                let residual_exp = uniform_values(rows * k, 216 + k as u64 + rows as u64, 1.0);
                let out_rows = (0..rows as i32).collect::<Vec<_>>();

                let (out_expected, out_bound) = dense_output_reference(
                    device.backend(), act, &down, &residual_out, &product, &out_rows,
                );
                let (exp_expected, exp_bound) = dense_expand_reference(
                    device.backend(), act, &gate, &up, &residual_exp, &norm, &out_rows, 1e-6, f32::INFINITY,
                );

                for (batch_parts, out_kernel, exp_kernel) in &prepared_parts {
                    let out_charges = seismic::Charges::tally(&device);
                    let out_actual = read_f32(
                        &out_kernel
                            .call(
                                &out_charges,
                                dense_output::Args {
                                    residual: &f32_tensor(&device, &[rows, h], &residual_out),
                                    inject: &f32_tensor(&device, &[out_rows.len(), 0], &[]),
                                    product: &act_tensor(&device, act, &[rows, k], &product),
                                    down_weight: &down.tensor(&device),
                                    out_rows: &i32_tensor(&device, &[out_rows.len()], &out_rows),
                                    down_scale: &f32_tensor(&device, &[0], &[]),
                                    down_bound: &absent_bound(&device),
                                },
                            )
                            .expect("matrix_runs dense_output failed")
                            .value,
                    );
                    assert_within(
                        &format!(
                            "matrix_runs dense_output {repr:?} {h}x{k} rows {rows} parts {batch_parts}"
                        ),
                        &out_actual,
                        &out_expected,
                        &out_bound,
                    );
                    let exp_charges = seismic::Charges::tally(&device);
                    let exp_actual = read_act(
                        act,
                        &exp_kernel
                            .call(
                                &exp_charges,
                                dense_expand::Args {
                                    residual: &f32_tensor(&device, &[rows, k], &residual_exp),
                                    norm: &bf16_norm(&device, &norm),
                                    gate_weight: &gate.tensor(&device),
                                    up_weight: &up.tensor(&device),
                                    out_rows: &i32_tensor(&device, &[out_rows.len()], &out_rows),
                                    eps: 1e-6,
                                    activation: 0,
                                    glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                                    gate_scale: &f32_tensor(&device, &[0], &[]),
                                    up_scale: &f32_tensor(&device, &[0], &[]),
                                    gate_bound: &absent_bound(&device),
                                    up_bound: &absent_bound(&device),
                                    rht: &no_rht(&device),
                                },
                            )
                            .expect("matrix_runs dense_expand failed")
                            .value,
                    );
                    assert_within(
                        &format!(
                            "matrix_runs dense_expand {repr:?} {h}x{k} rows {rows} parts {batch_parts}"
                        ),
                        &exp_actual,
                        &exp_expected,
                        &exp_bound,
                    );
                }
            }
        }
    }

    // Full-wave verify-GEMM (`SMALL = 1, SMALL_VERIFY = 1`) on Metal 4 tensor
    // ops across M = 9, 13, 16 (TM=16, 64 threads, exact-scale F32) and M = 17
    // (TM=32, 128 threads), derived from `device.units()`, plus explicit
    // rejection on narrow shapes and on non-tensor-op GPUs.
    let units = match device.properties() {
        seismic::device::DeviceProperties::Metal(p) => p.units.get() as usize,
        _ => unreachable!("metal_matrix_runs_iq_grids_match_the_host runs on Metal"),
    };
    let wide_h = ((units * 32).max(256) + 63) & !63;
    let narrow_h = if units > 4 { 64usize } else { 0usize };
    let wide_k = 256usize;
    let tensor_ops = device.forms_tensor_operations();
    for repr in [
        Repr::gguf(Encoding::Iq2Xxs),
        Repr::gguf(Encoding::Iq3Xxs),
        Repr::gguf(Encoding::Q4K),
    ] {
        if narrow_h > 0 {
            let narrow_spec = dense_output_specialization_on(
                &device,
                &[("H", narrow_h), ("F", wide_k)],
                gemm_mapping(64, 64, 1),
            )
            .with_param("SMALL", 1)
            .with_param("SMALL_VERIFY", 1);
            assert!(
                declared::prepared(
                    &device,
                    &dense_output::native_entry_with(dense_output::Elements {
                        A: act.element(),
                        DW: repr.resident(&device),
                    }),
                    &narrow_spec,
                )
                .is_err(),
                "narrow N={narrow_h} (units={units}) must reject SMALL_VERIFY=1 for {repr:?}"
            );
        }

        let vg_out_spec = dense_output_specialization_on(
            &device,
            &[("H", wide_h), ("F", wide_k)],
            gemm_mapping(64, 64, 1),
        )
        .with_param("SMALL", 1)
        .with_param("SMALL_VERIFY", 1);
        let vg_out_prep = declared::prepared(
            &device,
            &dense_output::native_entry_with(dense_output::Elements {
                A: act.element(),
                DW: repr.resident(&device),
            }),
            &vg_out_spec,
        );
        if !tensor_ops {
            assert!(
                vg_out_prep.is_err(),
                "non-tensor-op Metal GPU must reject SMALL_VERIFY=1 for {repr:?}"
            );
            continue;
        }
        let vg_out_kernel = vg_out_prep
            .expect("tensor-op Metal GPU must admit full-wave SMALL_VERIFY=1 dense_output");

        let vg_exp_spec = with_glu_limit(
            &device,
            dense_expand_specialization_on(
                &device,
                &[("H", wide_k), ("F", wide_h)],
                gemm_mapping(64, 64, 1),
            ),
            0,
        )
        .with_param("SMALL", 1)
        .with_param("SMALL_VERIFY", 1);
        let vg_exp_kernel = declared::prepared(
            &device,
            &dense_expand::native_entry_with(dense_expand::Elements {
                NW: Element::bf16(),
                GW: repr.resident(&device),
                UW: repr.resident(&device),
                A: act.element(),
            }),
            &vg_exp_spec,
        )
        .expect("tensor-op Metal GPU must admit full-wave SMALL_VERIFY=1 dense_expand");

        let down = weight(repr, wide_h, wide_k, 311, 1.0);
        let gate = weight(repr, wide_h, wide_k, 312, 1.0);
        let up = weight(repr, wide_h, wide_k, 313, 1.0);
        let norm = norm_values(wide_k, 314);
        for rows in [9usize, 13, 16, 17] {
            let mut rng = Rng::new(rows as u64 * 23 + 315);
            let residual_out = (0..rows * wide_h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let product = (0..rows * wide_k)
                .map(|_| act.round(rng.symmetric()))
                .collect::<Vec<_>>();
            let residual_exp = uniform_values(rows * wide_k, 316 + rows as u64, 1.0);
            let out_rows = (0..rows as i32).collect::<Vec<_>>();

            let (out_expected, out_bound) = dense_output_reference(
                device.backend(), act, &down, &residual_out, &product, &out_rows,
            );
            let out_charges = seismic::Charges::tally(&device);
            let vg_out = read_f32(
                &vg_out_kernel
                    .call(
                        &out_charges,
                        dense_output::Args {
                            residual: &f32_tensor(&device, &[rows, wide_h], &residual_out),
                            inject: &f32_tensor(&device, &[out_rows.len(), 0], &[]),
                            product: &act_tensor(&device, act, &[rows, wide_k], &product),
                            down_weight: &down.tensor(&device),
                            out_rows: &i32_tensor(&device, &[out_rows.len()], &out_rows),
                            down_scale: &f32_tensor(&device, &[0], &[]),
                            down_bound: &absent_bound(&device),
                        },
                    )
                    .expect("small_verify dense_output failed")
                    .value,
            );
            assert_within(
                &format!("small_verify dense_output {repr:?} {wide_h}x{wide_k} rows {rows}"),
                &vg_out,
                &out_expected,
                &out_bound,
            );

            let (exp_expected, exp_bound) = dense_expand_reference(
                device.backend(), act, &gate, &up, &residual_exp, &norm, &out_rows, 1e-6, f32::INFINITY,
            );
            let vg_charges = seismic::Charges::tally(&device);
            let vg_exp = vg_exp_kernel
                .call(
                    &vg_charges,
                    dense_expand::Args {
                        residual: &f32_tensor(&device, &[rows, wide_k], &residual_exp),
                        norm: &bf16_norm(&device, &norm),
                        gate_weight: &gate.tensor(&device),
                        up_weight: &up.tensor(&device),
                        out_rows: &i32_tensor(&device, &[out_rows.len()], &out_rows),
                        eps: 1e-6,
                        activation: 0,
                        glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                        gate_scale: &f32_tensor(&device, &[0], &[]),
                        up_scale: &f32_tensor(&device, &[0], &[]),
                        gate_bound: &absent_bound(&device),
                        up_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    },
                )
                .expect("small_verify dense_expand failed")
                .value;
            let vg_exp_actual = read_act(act, &vg_exp);
            assert_within(
                &format!("small_verify dense_expand {repr:?} {wide_h}x{wide_k} rows {rows}"),
                &vg_exp_actual,
                &exp_expected,
                &exp_bound,
            );
        }
    }

    // Non-aligned split-K (`SMALL_SPLITS = 4` on `K = 512` and `K = 768`
    // crossing 256-column superblock boundaries) for superblock-folded
    // `gemm_accumulate_exact` on Metal 4 (`IQ2_XXS` & `IQ3_XXS`, `M = 9, 16`).
    if tensor_ops {
        for repr in [Repr::gguf(Encoding::Iq2Xxs), Repr::gguf(Encoding::Iq3Xxs)] {
            for sb_k in [512usize, 768] {
                let sb_spec = dense_output_specialization_on(
                    &device,
                    &[("H", wide_h), ("F", sb_k)],
                    gemm_mapping(64, 64, 1),
                )
                .with_param("SMALL", 1)
                .with_param("SMALL_VERIFY", 1);
                let sb_kernel = declared::prepared(
                    &device,
                    &dense_output::native_entry_with(dense_output::Elements {
                        A: act.element(),
                        DW: repr.resident(&device),
                    }),
                    &sb_spec,
                )
                .expect("tensor-op Metal GPU must admit split-K superblock SMALL_VERIFY=1");
                let down = weight(repr, wide_h, sb_k, 401 + sb_k as u64, 1.0);
                for rows in [9usize, 16] {
                    let mut rng = Rng::new(rows as u64 * 31 + sb_k as u64);
                    let residual_out = (0..rows * wide_h).map(|_| rng.symmetric()).collect::<Vec<_>>();
                    let product = (0..rows * sb_k)
                        .map(|_| act.round(rng.symmetric()))
                        .collect::<Vec<_>>();
                    let out_rows = (0..rows as i32).collect::<Vec<_>>();
                    let (out_expected, out_bound) = dense_output_reference(
                        device.backend(), act, &down, &residual_out, &product, &out_rows,
                    );
                    let charges = seismic::Charges::tally(&device);
                    let actual = read_f32(
                        &sb_kernel
                            .call(
                                &charges,
                                dense_output::Args {
                                    residual: &f32_tensor(&device, &[rows, wide_h], &residual_out),
                                    inject: &f32_tensor(&device, &[out_rows.len(), 0], &[]),
                                    product: &act_tensor(&device, act, &[rows, sb_k], &product),
                                    down_weight: &down.tensor(&device),
                                    out_rows: &i32_tensor(&device, &[out_rows.len()], &out_rows),
                                    down_scale: &f32_tensor(&device, &[0], &[]),
                                    down_bound: &absent_bound(&device),
                                },
                            )
                            .expect("split-K superblock SMALL_VERIFY=1 dense_output failed")
                            .value,
                    );
                    assert_within(
                        &format!("small_verify superblock split-K {repr:?} {wide_h}x{sb_k} rows {rows}"),
                        &actual,
                        &out_expected,
                        &out_bound,
                    );
                }
            }
        }
    }

    // Subnormal binary16 execution + large-BF16-activation / small-d range test
    // for `matrix_runs` (`IQ2_XXS` & `IQ3_XXS`, Metal 3 and Metal 4): ensures
    // hardware does not flush binary16 subnormals (`mag * local_scale < 1024`)
    // and `matrix_runs_restore` never overflows `acc * 2^24` when `X` is huge
    // (~2^110) and `d` is small (~2^-10).
    for repr in [Repr::gguf(Encoding::Iq2Xxs), Repr::gguf(Encoding::Iq3Xxs)] {
        let rows = 8usize;
        let k = 256usize;
        let h = 64usize;
        let down = weight(repr, h, k, 507, 1e-3);
        let mut rng = Rng::new(509);
        let residual = vec![0.0f32; rows * h];
        let product = (0..rows * k)
            .map(|_| act.round(rng.symmetric() * 1.0e32f32))
            .collect::<Vec<_>>();
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        let (expected, bound) = dense_output_reference(
            device.backend(), act, &down, &residual, &product, &out_rows,
        );
        let spec = dense_output_specialization_on(
            &device,
            &[("H", h), ("F", k)],
            gemm_mapping(64, 64, 1),
        )
        .with_param("MATRIX_FROM", 3)
        .with_launch_param(
            common::metal_launch::<dense_output::Entry>("batch"),
            "BATCH_PARTS",
            2,
        );
        let kernel = declared::prepared(
            &device,
            &dense_output::native_entry_with(dense_output::Elements {
                A: act.element(),
                DW: repr.resident(&device),
            }),
            &spec,
        )
        .expect("matrix_runs large-X small-d dense_output prepare failed");
        let charges = seismic::Charges::tally(&device);
        let actual = read_f32(
            &kernel
                .call(
                    &charges,
                    dense_output::Args {
                        residual: &f32_tensor(&device, &[rows, h], &residual),
                        inject: &f32_tensor(&device, &[out_rows.len(), 0], &[]),
                        product: &act_tensor(&device, act, &[rows, k], &product),
                        down_weight: &down.tensor(&device),
                        out_rows: &i32_tensor(&device, &[out_rows.len()], &out_rows),
                        down_scale: &f32_tensor(&device, &[0], &[]),
                        down_bound: &absent_bound(&device),
                    },
                )
                .expect("matrix_runs large-X small-d dense_output failed")
                .value,
        );
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "matrix_runs large-X small-d {repr:?} overflowed to non-finite!"
        );
        assert_within(
            &format!("matrix_runs large-X small-d {repr:?} {h}x{k}"),
            &actual,
            &expected,
            &bound,
        );
    }

    // Verify custom adapter `readout::ProgressiveExact` (`readout_planes_rows`)
    // still forms cleanly on Metal 3 and Metal 4 (regression guard for
    // `exact_step_traits` / `exact_superblock_traits` default-false traits).
    {
        let rp_entry = magnitude_kernels::readout_planes_rows::native_entry_with(
            magnitude_kernels::readout_planes_rows::Elements {
                NW: Element::bf16(),
                A: Element::bf16(),
            },
        );
        let rp_spec = declared::declared(
            &device,
            &rp_entry,
            |dim| match dim {
                "V" | "D" | "NM" => 256,
                "PT" | "P" => 1,
                other => panic!("unexpected readout_planes_rows static {other}"),
            },
            &[],
        )
        .expect("readout_planes_rows declaration must succeed");
        declared::prepared(&device, &rp_entry, &rp_spec)
            .expect("readout_planes_rows (ProgressiveExact) must compile cleanly on Metal");
    }

    // FP16-overflow-proof range test on Metal 4 tensor ops (`M = 9`, `Y = f32`):
    // explicit raw GGUF blocks whose decoded weights exceed FP16 max (65504):
    //   - Q8_0: d = 1024.0 (0x6400), code = 127 -> 130,048.0
    //   - Q4_K: d = 128.0 (0x5800), dmin = 0, sc = 63, m = 0, q = 15 -> 120,960.0
    // Must stay finite, exceed 65504 in expected output, and match `Form::F32`
    // explicitly. Also verifies that mixed `(Q8_0, BF16)` paired segments in
    // `short_conv_project` reject `SMALL_VERIFY = 1`.
    if tensor_ops {
        let rows = 9usize;
        let k = 256usize;
        let n = wide_h;
        let mut x = vec![0.0f32; rows * k];
        for r in 0..rows {
            x[r * k + (r * 7) % k] = 1.0;
        }
        let mut q8_ext = Vec::with_capacity(n * (k / 32) * 34);
        for _ in 0..n * (k / 32) {
            q8_ext.extend_from_slice(&0x6400u16.to_le_bytes()); // f16(1024.0)
            q8_ext.extend_from_slice(&[127u8; 32]);
        }
        let mut q4k_ext = Vec::with_capacity(n * (k / 256) * 144);
        for _ in 0..n * (k / 256) {
            q4k_ext.extend_from_slice(&0x5800u16.to_le_bytes()); // d = f16(128.0)
            q4k_ext.extend_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0.0
            // sc = 63, m = 0 for all 8 sub-blocks
            q4k_ext.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x0F, 0x0F, 0x0F]);
            q4k_ext.extend_from_slice(&[0xFFu8; 128]); // q = 15
        }
        for (format, ext, expected_weight) in [
            (Format::rounded(Encoding::Q8_0), q8_ext, 130_048.0f32),
            (Format::rounded(Encoding::Q4K), q4k_ext, 120_960.0f32),
        ] {
            let repr = Repr::Gguf(format);
            let w = gguf_weight_of(format, n, k, &ext);
            assert!(
                w.row(0).iter().all(|&v| (v - expected_weight).abs() < 1.0),
                "extreme {repr:?} decoded weight must equal {expected_weight}, got {}",
                w.row(0)[0]
            );
            let mapping = gemm_mapping(64, 64, 1);
            let spec = with_single_projection::<project_rows::Entry>(
                &device,
                scoped_projection_specialization_on::<project_rows::Entry>(
                    &device,
                    &[("G", 1), ("K", k), ("N", n)],
                    mapping,
                    true,
                )
                .with_static("WS", 0)
                .with_static("RHT", 0),
                mapping,
            );
            let spec = with_absent_bounds(&device, spec, &["WB"]);
            let spec = with_pack::<project_rows::Entry>(spec, PACK_DEFAULT)
                .with_param("PACK", 0)
                .with_param("SMALL", 1)
                .with_param("SMALL_VERIFY", 1)
                .with_launch_param(
                    common::metal_launch::<project_rows::Entry>("batch"),
                    "BATCH_PARTS",
                    mapping.batch_parts,
                );
            let spec = with_matrix::<project_rows::Entry>(
                &device,
                spec,
                &[
                    ("A", act.element()),
                    ("W", repr.resident(&device)),
                    ("Y", Element::f32()),
                ],
            );
            let kernel = declared::prepared(
                &device,
                &project_rows::native_entry_with(project_rows::Elements {
                    A: act.element(),
                    W: repr.resident(&device),
                    Y: Element::f32(),
                }),
                &spec,
            )
            .expect("tensor-op Metal GPU must admit extreme-scale SMALL_VERIFY=1 project_rows");
            let charges = seismic::Charges::tally(&device);
            let out = read_f32(
                &kernel
                    .call(
                        &charges,
                        project_rows::Args {
                            source: &act_tensor(&device, act, &[rows, k], &x),
                            weight: &w.tensor(&device),
                            weight_scale: &f32_tensor(&device, &[0], &[]),
                            weight_bound: &absent_bound(&device),
                            rht: &no_rht(&device),
                        },
                    )
                    .expect("extreme-scale SMALL_VERIFY=1 project_rows failed")
                    .value,
            );
            assert!(
                out.iter().all(|v| v.is_finite()),
                "extreme-scale SMALL_VERIFY=1 {repr:?} overflowed to non-finite!"
            );
            let mut expected = Vec::with_capacity(rows * n);
            let mut bound = Vec::with_capacity(rows * n);
            for r in 0..rows {
                let row_x = w.operand_rows(&x[r * k..(r + 1) * k]);
                for col in 0..n {
                    let (acc, products) = dot(&row_x, w.row(col));
                    expected.push(acc as f32);
                    bound.push(Float::F32.rounded(Form::F32.exact(&products), acc as f32));
                }
            }
            assert!(
                expected.iter().all(|v| v.abs() > 65_504.0),
                "extreme-scale test must exceed FP16 max 65504"
            );
            assert_within(
                &format!("extreme-scale SMALL_VERIFY=1 project_rows {repr:?} weight={expected_weight}"),
                &out,
                &expected,
                &bound,
            );
        }

        // Mixed paired segment in `short_conv_project` (B = Q8_0, X = BF16,
        // C = Q8_0) must reject `SMALL_VERIFY = 1` so `gemm_paired` cannot fall
        // back to `B = half`.
        let sc_entry = magnitude_kernels::short_conv_project::native_entry_with(
            magnitude_kernels::short_conv_project::Elements {
            NW: Element::bf16(),
            BW: Repr::gguf(Encoding::Q8_0).resident(&device),
            CW: Repr::gguf(Encoding::Q8_0).resident(&device),
            XW: Element::bf16(),
            A: Element::bf16(),
        });
        assert!(
            declared::declared(
                &device,
                &sc_entry,
                |dim| match dim {
                    "H" => 256,
                    "CH" => (units * 64) as u64,
                    "BS" | "CS" | "XS" => 0,
                    other => panic!("unexpected short_conv_project static {other}"),
                },
                &[("SMALL", 1), ("SMALL_VERIFY", 1)],
            )
            .is_err(),
            "mixed paired segment short_conv_project (B=Q8_0, X=BF16, C=Q8_0) must reject SMALL_VERIFY=1"
        );
    }
}

fn dense_output_matches_its_portable_body_and_the_host_reference_on(device: &Device, repr: Repr) {
    let module = crate::common::kernels();
    let act = Act::Bf16;
    // Portable body at small shapes.
    let (h, f) = (40, 256);
    let down = weight(repr, h, f, 31, 1.0);
    for (rows, out_rows) in [
        (3usize, vec![1, 2]),
        (20, (0..16).map(|i| (i * 3 + 2) % 20).collect::<Vec<i32>>()),
    ] {
        let mut rng = Rng::new(rows as u64);
        let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let product = (0..out_rows.len() * f)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        let outcome = interpret(
            &module,
            "dense_output",
            &[("A", registry::dense(DType::BF16)), ("DW", repr.storage())],
            vec![
                floats(&[rows, h], &residual),
                floats(&[out_rows.len(), 0], &[]),
                activations(act, &[out_rows.len(), f], &product),
                Input::Data(down.oracle()),
                ints(&[out_rows.len()], &out_rows),
                floats(&[0], &[]),
                // No packing bound.
                floats(&[0], &[]),
            ],
        );
        let oracle = result(&outcome, 0);
        for mapping in mappings_for_repr(device, &MAPPINGS, repr) {
            let (_, bound) = dense_output_reference(device.backend(), act, &down, &residual, &product, &out_rows);
            let native = dense_output_native(
                &device, act, &down, &residual, rows, &product, &out_rows, mapping,
            );
            assert_within(
                &format!("dense_output portable {repr:?} rows {rows} {mapping:?}"),
                &native,
                &oracle,
                &bound,
            );
        }
    }
    // Host reference over the row classes, with a row tail (H = 300).
    let (h, f) = (300, 1024);
    let down = weight(repr, h, f, 32, 1.0);
    for rows in ROW_CLASSES {
        let mut rng = Rng::new(rows as u64 + 100);
        let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let out_rows = (0..rows)
            .map(|i| ((i * 5 + 1) % rows) as i32)
            .collect::<Vec<_>>();
        let product = (0..rows * f)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        for mapping in mappings_for_repr(device, &MAPPINGS, repr) {
            let (expected, bound) = dense_output_reference(
                device.backend(), act, &down, &residual, &product, &out_rows,
            );
            let native = dense_output_native(
                &device, act, &down, &residual, rows, &product, &out_rows, mapping,
            );
            assert_within(
                &format!("dense_output {repr:?} M {rows} {mapping:?}"),
                &native,
                &expected,
                &bound,
            );
        }
    }
}

/// CPU `dense_output` partitions `0..H` across `cx.groups()[0]` at the `O = 15`
/// vs `O = 16` non-AMX/AMX grid boundary even when `H` is not divisible by `ROWS`.
#[test]
fn cpu_dense_output_o15_o16_partial_h_matches_reference() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        let repr = Repr::of(Format::Q4K);
        let act = Act::Bf16;
        let (h, f) = (300, 256);
        let down = weight(repr, h, f, 41, 1.0);
        for o in [15usize, 16usize] {
            let mut rng = Rng::new(o as u64 + 700);
            let residual = (0..o * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let out_rows = (0..o).map(|i| ((i * 5 + 1) % o) as i32).collect::<Vec<_>>();
            let product = (0..o * f).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>();
            let (expected, bound) = dense_output_reference(
                device.backend(), act, &down, &residual, &product, &out_rows,
            );
            let native = dense_output_native(
                &device, act, &down, &residual, o, &product, &out_rows, MAPPINGS[0],
            );
            assert_within(
                &format!("cpu dense_output Q4K H={h} O={o}"),
                &native,
                &expected,
                &bound,
            );
        }
    }
}

/// CPU `dense_output` at `H = 264, O = 1` (9 groups at `step = 32`) keeps every
/// work item aligned to an 8-row `rows8` panel start while covering `0..264`
/// exhaustively, and matches the reference output.
#[test]
fn cpu_dense_output_h264_panel_aligned_and_exhaustive() {
    for device in seismic_native_tests::devices(&[BackendName::Cpu]) {
        let repr = Repr::of(Format::Q4K);
        let act = Act::Bf16;
        let (h, f, o) = (264, 256, 1);
        let down = weight(repr, h, f, 43, 1.0);
        let mut rng = Rng::new(743);
        let residual = (0..o * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let out_rows = vec![0i32];
        let product = (0..o * f).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>();
        let (expected, bound) = dense_output_reference(
            device.backend(), act, &down, &residual, &product, &out_rows,
        );
        let native = dense_output_native(
            &device, act, &down, &residual, o, &product, &out_rows, MAPPINGS[0],
        );
        assert_within("cpu dense_output Q4K H=264 O=1", &native, &expected, &bound);
    }
}

/// The Vulkan dense GEMV's F32 staging (STAGE) and its decode by logic and
/// adds (DECODE) keep every value: `dense_output` at one and three rows, over
/// sign, offset, two's complement, k-quant and grid codes, is bit for bit
/// the same under each as under neither.
#[test]
fn vulkan_gemv_stage_and_decode_keep_every_bit() {
    let encodings = [
        Encoding::Q1_0,
        Encoding::Tq2_0,
        Encoding::Q4_0,
        Encoding::Q8_0,
        Encoding::Q2K,
        Encoding::Q3K,
        Encoding::Iq2Xxs,
        Encoding::Iq3S,
        Encoding::Iq1S,
    ];
    let act = Act::Bf16;
    let (h, f) = (300, 1024);
    for device in devices().into_iter().filter(|device| device.backend() == BackendName::Vulkan) {
        for encoding in encodings {
            let down = weight(Repr::gguf(encoding), h, f, 35, 1.0);
            for rows in [1usize, 3] {
                let mut rng = Rng::new(rows as u64 + 200);
                let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
                let out_rows = (0..rows as i32).collect::<Vec<_>>();
                let product = (0..rows * f).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>();
                let run = |stage, decode| {
                    let mapping = Mapping { stage, decode, ..MAPPINGS[3] };
                    dense_output_native(&device, act, &down, &residual, rows, &product, &out_rows, mapping)
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                };
                let neither = run(0, 0);
                for (stage, decode) in [(1, 0), (0, 1), (1, 1)] {
                    assert_eq!(
                        run(stage, decode),
                        neither,
                        "{encoding:?} M {rows} STAGE {stage} DECODE {decode}"
                    );
                }
            }
        }
    }
}

/// The decode and verify row classes at the pinned Qwen3.5 4B geometry
/// (H 2560, F 9216) with the decode mapping: every M from 1 to 16 and the
/// first GEMM class 17, against the host reference.
#[test]
fn dense_entries_at_4b_geometry_match_the_host_reference() {
    for device in devices() {
        dense_entries_at_4b_geometry_match_the_host_reference_on(&device);
    }
}

fn dense_entries_at_4b_geometry_match_the_host_reference_on(device: &Device) {
    let act = Act::Bf16;
    let (h, f) = (2560, 9216);
    let mapping = gemm_mapping(64, 64, 1);
    let gate = weight(Repr::Q4k, f, h, 71, 1.0);
    let up = weight(Repr::Q4k, f, h, 72, 1.0);
    let norm = norm_values(h, 8);
    let down6 = weight(Repr::Q6k, h, f, 73, 1.0);
    let down4 = weight(Repr::Q4k, h, f, 74, 1.0);
    let rows_max = 17usize;
    let mut rng = Rng::new(75);
    let residual = (0..rows_max * h)
        .map(|_| rng.symmetric() * 3.0)
        .collect::<Vec<_>>();
    let product = (0..rows_max * f)
        .map(|_| act.round(rng.symmetric()))
        .collect::<Vec<_>>();
    for rows in 1..=rows_max {
        let out_rows = (0..rows as i32).collect::<Vec<_>>();
        let (expected, bound) = dense_expand_reference(
            device.backend(), act, &gate, &up, &residual, &norm, &out_rows, 1e-6, f32::INFINITY,
        );
        let native = dense_expand_native(
            &device, act, &gate, &up, &residual, rows_max, &norm, &out_rows, 1e-6, mapping,
        );
        assert_within(
            &format!("dense_expand 4B M {rows}"),
            &native,
            &expected,
            &bound,
        );
        for (label, down) in [("q6k", &down6), ("q4k", &down4)] {
            let (expected, bound) = dense_output_reference(
                device.backend(), act, down, &residual, &product[..rows * f], &out_rows,
            );
            let output = dense_output_native(
                &device,
                act,
                down,
                &residual,
                rows_max,
                &product[..rows * f],
                &out_rows,
                mapping,
            );
            assert_within(
                &format!("dense_output {label} 4B M {rows}"),
                &output,
                &expected,
                &bound,
            );
        }
    }
}

/// Which cases a segmented projection check runs: the small and 4B
/// geometries over every mapping, the scoped launches, or the IQ4_NL
/// single-block weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cases {
    Checked,
    Scoped,
    Iq4Blocks,
    Tables,
}

#[test]
fn recurrent_project_matches_its_portable_body_and_the_host_reference() {
    for device in devices() {
        recurrent_project_matches_its_portable_body_and_the_host_reference_on(&device);
    }
}

/// QKV and alpha weights in the IQ4_NL single-block form (iq4g32s) beside
/// weights of other kinds in one segmented launch.
#[test]
fn recurrent_project_over_iq4_blocks_matches_its_portable_body_and_the_host_reference() {
    for device in devices() {
        recurrent_project_cases_on(&device, Cases::Iq4Blocks);
    }
}

/// Four weights that read four different tables (three grids and a
/// codebook) in one segmented launch, which a decoder that stages its tables
/// places one after another (`packets_stage_tables`).
#[test]
fn recurrent_project_over_four_tables_matches_its_portable_body_and_the_host_reference() {
    for device in devices() {
        recurrent_project_cases_on(&device, Cases::Tables);
    }
}

#[test]
fn metal_gated_delta_project_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    recurrent_project_cases_on(&device, Cases::Scoped);
}

fn recurrent_project_matches_its_portable_body_and_the_host_reference_on(device: &Device) {
    recurrent_project_cases_on(device, Cases::Checked);
}

fn recurrent_project_cases_on(device: &Device, cases: Cases) {
    let charges = seismic::Charges::tally(device);
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let scoped = cases == Cases::Scoped;
    // The smallest geometry that reaches every path, over every mapping and
    // row class, each with its qkv, gate, alpha and beta representations:
    // H 512 is two Q5_K/Q4_K superblocks and sixteen 32-column steps (the
    // GEMVs' and the batched GEMV's K split over its 2 and 4 parts, the
    // GEMM's SPLIT 2 and 4), and qkv's 256 rows are four 64-row and two
    // 128-row weight tiles; the row classes reach every launch band.
    let k_quants = [Repr::Q5k, Repr::Q4k, Repr::Q8, Repr::Q8];
    let iq4_blocks = [
        Repr::gguf(Encoding::Iq4Nl),
        Repr::gguf(Encoding::Q4_0),
        Repr::gguf(Encoding::Iq4Nl),
        Repr::Q8,
    ];
    let geometries = match cases {
        Cases::Scoped => vec![(256usize, 1usize, 1usize, 64usize, k_quants)],
        Cases::Checked => vec![(512, 2, 4, 32, k_quants)],
        Cases::Iq4Blocks => vec![(640, 2, 4, 32, iq4_blocks)],
        Cases::Tables => vec![(
            512,
            2,
            4,
            32,
            [
                Repr::gguf(Encoding::Iq2Xxs),
                Repr::gguf(Encoding::Iq4Xs),
                Repr::gguf(Encoding::Iq3Xxs),
                Repr::gguf(Encoding::Iq1S),
            ],
        )],
    };
    for (h, nk, nv, w, reprs) in geometries {
        let rows_of = [(2 * nk + nv) * w, nv * w, nv, nv];
        let total: usize = rows_of.iter().sum();
        let weights = (0..4)
            .map(|i| weight(reprs[i], rows_of[i], h, 40 + i as u64, 1.0))
            .collect::<Vec<_>>();
        let norm = norm_values(h, 5);
        let reference = |hidden: &[f32], rows: usize| {
            let mut expected = Vec::new();
            let mut bound = Vec::new();
            for r in 0..rows {
                let (x, slack) = rms_row(device.backend(), act, &hidden[r * h..(r + 1) * h], &norm, 1e-6);
                for wt in &weights {
                    let (x, slack) = wt.operand_rows_with_slack(&x, &slack);
                    for n in 0..wt.rows {
                        let (acc, products) = dot(&x, wt.row(n));
                        let value = act.round(acc);
                        expected.push(value);
                        bound.push(
                            wt.form(device.backend(), act, rows).rounded(&products, act.float(), value)
                                + slack_dot(&slack, wt.row(n)),
                        );
                    }
                }
            }
            (expected, bound)
        };
        let native = |hidden: &[f32], rows: usize, mapping: Mapping| {
            let specialization = gated_delta_project_specialization_on(
                device,
                &[("H", h), ("NK", nk), ("NV", nv), ("W", w)],
                mapping,
            );
            // A mapping that names the matrix GEMV's parts takes it where
            // a segment admits it (the others' batched rows beside it).
            let specialization = if mapping.batch_parts == 2 {
                specialization
            } else {
                with_matrix::<gated_delta_project::Entry>(
                    device,
                    specialization,
                    &[
                        ("NW", Element::bf16()),
                        ("QW", reprs[0].resident(&device)),
                        ("GW", reprs[1].resident(&device)),
                        ("AW", reprs[2].resident(&device)),
                        ("BW", reprs[3].resident(&device)),
                        ("A", act.element()),
                    ],
                )
            };
            let kernel = declared::prepared(
                &device,
                &gated_delta_project::native_entry_with(gated_delta_project::Elements {
                    NW: Element::bf16(),
                    QW: reprs[0].resident(&device),
                    GW: reprs[1].resident(&device),
                    AW: reprs[2].resident(&device),
                    BW: reprs[3].resident(&device),
                    A: act.element(),
                }),
                &specialization,
            )
            .unwrap();
            let out = kernel
                .call(&charges, gated_delta_project::Args {
                    hidden: &f32_tensor(&device, &[rows, h], hidden),
                    input_norm: &bf16_norm(&device, &norm),
                    qkv_weight: &weights[0].tensor(&device),
                    gate_weight: &weights[1].tensor(&device),
                    alpha_weight: &weights[2].tensor(&device),
                    beta_weight: &weights[3].tensor(&device),
                    epsilon: 1e-6,
                    qkv_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    qkv_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    rht: &no_rht_masked(&device),
                })
                .unwrap()
                .value;
            read_act(act, &out)
        };
        let (row_classes, mappings) = if scoped {
            (vec![1, VERIFY_ROWS as usize, VERIFY_ROWS as usize + 1, 32, 128], vec![MAPPINGS[0], MAPPINGS[2]])
        } else {
            checked_classes(false)
        };
        // The portable body has no row classes: one multi-row count decides
        // it against every mapping's native.
        let portable_rows: &[usize] = if scoped { &[] } else { &[3] };
        for &rows in portable_rows {
            let mut rng = Rng::new(rows as u64 + 3);
            let hidden = (0..rows * h)
                .map(|_| rng.symmetric() * 2.0)
                .collect::<Vec<_>>();
            let outcome = interpret(
                &module,
                "gated_delta_project",
                &[
                    ("NW", registry::dense(DType::BF16)),
                    ("QW", reprs[0].storage()),
                    ("GW", reprs[1].storage()),
                    ("AW", reprs[2].storage()),
                    ("BW", reprs[3].storage()),
                    ("A", registry::dense(DType::BF16)),
                ],
                vec![
                    floats(&[rows, h], &hidden),
                    activations(Act::Bf16, &[h], &norm),
                    Input::Data(weights[0].oracle()),
                    Input::Data(weights[1].oracle()),
                    Input::Data(weights[2].oracle()),
                    Input::Data(weights[3].oracle()),
                    Input::F32(1e-6),
                    // No scales, no packing bounds, no RHT.
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    ints(&[0, 0, 0], &[]),
                ],
            );
            let oracle = result(&outcome, 0);
            assert_eq!(oracle.len(), rows * total);
            let (_, bound) = reference(&hidden, rows);
            for mapping in mappings_for(device, &MAPPINGS) {
                assert_within(
                    &format!("recurrent_project portable rows {rows} {mapping:?}"),
                    &native(&hidden, rows, mapping),
                    &oracle,
                    &bound,
                );
            }
        }
        for &rows in &row_classes {
            let mut rng = Rng::new(rows as u64 + 9);
            let hidden = (0..rows * h)
                .map(|_| rng.symmetric() * 2.0)
                .collect::<Vec<_>>();
            let (expected, bound) = reference(&hidden, rows);
            for mapping in mappings_for(device, &mappings) {
                assert_within(
                    &format!("recurrent_project H {h} M {rows} {mapping:?}"),
                    &native(&hidden, rows, mapping),
                    &expected,
                    &bound,
                );
            }
        }
    }
}

/// The recurrent output projection: `attention_output` over the gated rows
/// [M, NV, W] the recurrent state entries publish.
#[test]
fn recurrent_output_matches_its_portable_body_and_the_host_reference() {
    for device in devices() {
        recurrent_output_matches_its_portable_body_and_the_host_reference_on(&device);
    }
}

#[test]
fn metal_recurrent_output_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    recurrent_output_cases_on(&device, true);
}

fn recurrent_output_matches_its_portable_body_and_the_host_reference_on(device: &Device) {
    recurrent_output_cases_on(device, false);
}

fn recurrent_output_cases_on(device: &Device, scoped: bool) {
    let charges = seismic::Charges::tally(device);
    let module = crate::common::kernels();
    let act = Act::Bf16;
    // A small geometry over every representation and mapping, then the pinned
    // 4B geometry (q5k) over the decode and verify rows.
    let geometries = if scoped {
        vec![(300usize, 2usize, 128usize, false)]
    } else {
        vec![(300usize, 2usize, 128usize, false), (2560, 32, 128, true)]
    };
    for (h, nv, w, four_b) in geometries {
        let k = nv * w;
        let (row_classes, mappings) = if scoped {
            (vec![1, VERIFY_ROWS as usize, VERIFY_ROWS as usize + 1, 32, 128], vec![MAPPINGS[0], MAPPINGS[2]])
        } else {
            checked_classes(four_b)
        };
        let reprs: &[Repr] = if four_b || scoped {
            &[Repr::Q5k]
        } else {
            &[Repr::Q5k, Repr::Q6k, Repr::Bf16]
        };
        for &repr in reprs {
            let out_weight = weight(repr, h, k, 50, 1.0);
            let case = |rows: usize| {
                let mut rng = Rng::new(rows as u64 + 11);
                let hidden = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
                let gated = (0..rows * k)
                    .map(|_| act.round(rng.symmetric()))
                    .collect::<Vec<_>>();
                (hidden, gated)
            };
            let reference = |hidden: &[f32], gated: &[f32], rows: usize| {
                let mut expected = Vec::new();
                let mut bound = Vec::new();
                for r in 0..rows {
                    for n in 0..h {
                        let (acc, products) = dot(&out_weight.operand_rows(&gated[r * k..(r + 1) * k]), out_weight.row(n));
                        let (projected, value) = residual_output(act, acc, hidden[r * h + n]);
                        expected.push(value);
                        let form = out_weight.form(device.backend(), act, rows);
                        bound.push(Float::F32.rounded(form.rounded(&products, act.float(), projected), value));
                    }
                }
                (expected, bound)
            };
            let native = |hidden: &[f32], gated: &[f32], rows: usize, mapping: Mapping| {
                let kernel = declared::prepared(
                    &device,
                    &attention_output::native_entry_with(attention_output::Elements {
                        OW: repr.resident(&device),
                        A: act.element(),
                    }),
                    &with_matrix::<attention_output::Entry>(
                        device,
                        attention_output_specialization_on(device, &[("D", h), ("Q", nv), ("W", w)], mapping),
                        &[("OW", repr.resident(&device)), ("A", act.element())],
                    ),
                )
                .unwrap();
                let out = kernel
                    .call(&charges, attention_output::Args {
                        hidden: &f32_tensor(&device, &[rows, h], hidden),
                        inject: &no_inject(&device, rows as u64),
                        gated: &act_tensor(&device, act, &[rows, nv, w], gated),
                        output_weight: &out_weight.tensor(&device),
                        unrounded: 0,
                        output_scale: &no_scale(&device),
                        output_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    })
                    .unwrap()
                    .value;
                read_f32(&out)
            };
            let portable_rows: &[usize] = if four_b || scoped { &[] } else { &[2, 12] };
            for &rows in portable_rows {
                let (hidden, gated) = case(rows);
                let outcome = interpret(
                    &module,
                    "attention_output",
                    &[("OW", repr.storage()), ("A", registry::dense(DType::BF16))],
                    vec![
                        floats(&[rows, h], &hidden),
                        floats(&[rows, 0], &[]),
                        activations(act, &[rows, nv, w], &gated),
                        Input::Data(out_weight.oracle()),
                        Input::I32(0),
                        // No scale, no packing bound, no RHT.
                        floats(&[0], &[]),
                        floats(&[0], &[]),
                        ints(&[0, 0], &[]),
                    ],
                );
                let oracle = result(&outcome, 0);
                for mapping in mappings_for(device, &MAPPINGS) {
                    let (_, bound) = reference(&hidden, &gated, rows);
                    assert_within(
                        &format!("recurrent_output portable {repr:?} rows {rows} {mapping:?}"),
                        &native(&hidden, &gated, rows, mapping),
                        &oracle,
                        &bound,
                    );
                }
            }
            for &rows in &row_classes {
                let (hidden, gated) = case(rows);
                for mapping in mappings_for(device, &mappings) {
                    let (expected, bound) = reference(&hidden, &gated, rows);
                    assert_within(
                        &format!("recurrent_output {repr:?} H {h} M {rows} {mapping:?}"),
                        &native(&hidden, &gated, rows, mapping),
                        &expected,
                        &bound,
                    );
                }
            }
        }
    }
}

#[test]
fn attention_projections_match_their_portable_bodies_and_the_host_reference() {
    for device in devices() {
        attention_projections_match_their_portable_bodies_and_the_host_reference_on(
            &device,
            Cases::Checked,
        );
    }
}

/// Query and value weights in the IQ4_NL single-block form (iq4g32s, rows
/// whose width is not a multiple of 256) beside a key weight of another
/// kind in one segmented launch, and an iq4g32s output projection.
#[test]
fn attention_projections_over_iq4_blocks_match_their_portable_bodies_and_the_host_reference() {
    for device in devices() {
        attention_projections_match_their_portable_bodies_and_the_host_reference_on(
            &device,
            Cases::Iq4Blocks,
        );
    }
}

/// Query, key and value weights that read three different tables (two grids
/// and a codebook) in one segmented launch, which a decoder that stages its
/// tables places one after another (`packets_stage_tables`).
#[test]
fn attention_projections_over_three_tables_match_their_portable_bodies_and_the_host_reference() {
    for device in devices() {
        attention_projections_match_their_portable_bodies_and_the_host_reference_on(&device, Cases::Tables);
    }
}

#[test]
fn metal_attention_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    attention_projections_match_their_portable_bodies_and_the_host_reference_on(
        &device,
        Cases::Scoped,
    );
}

#[test]
fn cuda_attention_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Cuda)
    else {
        return;
    };
    attention_projections_match_their_portable_bodies_and_the_host_reference_on(
        &device,
        Cases::Scoped,
    );
}

#[test]
fn vulkan_attention_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Vulkan)
    else {
        return;
    };
    attention_projections_match_their_portable_bodies_and_the_host_reference_on(
        &device,
        Cases::Scoped,
    );
}

#[test]
fn cpu_attention_scoped_launches_match_the_host() {
    let device = seismic_native_tests::cpu();
    attention_projections_match_their_portable_bodies_and_the_host_reference_on(
        &device,
        Cases::Scoped,
    );
}

fn attention_projections_match_their_portable_bodies_and_the_host_reference_on(
    device: &Device,
    cases: Cases,
) {
    let charges = seismic::Charges::tally(device);
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let scoped = cases == Cases::Scoped;
    // A small geometry over every mapping, then the pinned 4B geometry over
    // the decode and verify rows with the decode mapping; each with its
    // query, key and value representations.
    let k_quants = [Repr::Q4k, Repr::Q4k, Repr::Q6k];
    let iq4_blocks = [
        Repr::gguf(Encoding::Iq4Nl),
        Repr::Q8,
        Repr::gguf(Encoding::Iq4Nl),
    ];
    let geometries = match cases {
        Cases::Scoped => vec![(256usize, 1usize, 4usize, 64usize, false, k_quants)],
        Cases::Checked => vec![
            (512, 2, 2, 64, false, k_quants),
            (2560, 4, 4, 256, true, k_quants),
        ],
        Cases::Iq4Blocks => vec![(640, 2, 2, 64, false, iq4_blocks)],
        Cases::Tables => vec![(
            512,
            2,
            2,
            64,
            false,
            [Repr::gguf(Encoding::Iq2Xxs), Repr::gguf(Encoding::Iq4Xs), Repr::gguf(Encoding::Iq3Xxs)],
        )],
    };
    for (d, kv, g, w, four_b, reprs) in geometries {
        let (row_classes, mappings) = if scoped {
            (vec![1, VERIFY_ROWS as usize, VERIFY_ROWS as usize + 1, 32, 128], vec![MAPPINGS[0], MAPPINGS[2]])
        } else {
            checked_classes(four_b)
        };
        let rows_of = [kv * g * 2 * w, kv * w, kv * w];
        let weights = (0..3)
            .map(|i| weight(reprs[i], rows_of[i], d, 60 + i as u64, 1.0))
            .collect::<Vec<_>>();
        let norm = norm_values(d, 7);
        let project = |hidden: &[f32], rows: usize, mapping: Mapping, project_mode: i32| {
            let kernel = declared::prepared(
                &device,
                &attention_project::native_entry_with(attention_project::Elements {
                    NW: Element::bf16(),
                    QW: reprs[0].resident(&device),
                    GW: Element::bf16(),
                    KW: reprs[1].resident(&device),
                    VW: reprs[2].resident(&device),
                    IQW: Element::bf16(),
                    IKW: Element::bf16(),
                    A: act.element(),
                    Y: act.element(),
                    IY: act.element(),
                }),
                &attention_project_specialization_on(
                    device,
                    &attention_project_statics(d, kv, g, w),
                    mapping,
                ),
            )
            .unwrap();
            let out = kernel
                .call(&charges, attention_project::Args {
                    hidden: &f32_tensor(&device, &[rows, d], hidden),
                    input_norm: &bf16_norm(&device, &norm),
                    query_weight: &weights[0].tensor(&device),
                    gate_weight: &act_tensor(&device, Act::Bf16, &[0, d], &[]),
                    key_weight: &weights[1].tensor(&device),
                    value_weight: &weights[2].tensor(&device),
                    indexer_query_weight: &act_tensor(device, Act::Bf16, &[0, d], &[]),
                    indexer_key_weight: &act_tensor(device, Act::Bf16, &[0, d], &[]),
                    epsilon: 1e-6,
                    project_mode,
                    query_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    key_scale: &no_scale(&device),
                    value_scale: &no_scale(&device),
                    query_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    key_bound: &absent_bound(&device),
                    value_bound: &absent_bound(&device),
                    indexer_query_bound: &absent_bound(device),
                    indexer_key_bound: &absent_bound(device),
                    rht: &no_rht(device),
                })
                .unwrap();
            [
                read_act(act, &out.r0),
                read_act(act, &out.r2),
                read_act(act, &out.r3),
            ]
        };
        let reference = |hidden: &[f32], rows: usize| {
            let mut out = [
                (Vec::new(), Vec::new()),
                (Vec::new(), Vec::new()),
                (Vec::new(), Vec::new()),
            ];
            for r in 0..rows {
                let (x, slack) = rms_row(device.backend(), act, &hidden[r * d..(r + 1) * d], &norm, 1e-6);
                for (i, wt) in weights.iter().enumerate() {
                    let (x, slack) = wt.operand_rows_with_slack(&x, &slack);
                    for n in 0..wt.rows {
                        let (acc, products) = dot(&x, wt.row(n));
                        let value = act.round(acc);
                        out[i].0.push(value);
                        out[i].1.push(
                            wt.form(device.backend(), act, rows).rounded(&products, act.float(), value)
                                + slack_dot(&slack, wt.row(n)),
                        );
                    }
                }
            }
            out
        };
        let portable_rows: &[usize] = if four_b || scoped { &[] } else { &[2, 16] };
        for &rows in portable_rows {
            let mut rng = Rng::new(rows as u64 + 5);
            let hidden = (0..rows * d)
                .map(|_| rng.symmetric() * 2.0)
                .collect::<Vec<_>>();
            let outcome = interpret(
                &module,
                "attention_project",
                &[
                    ("NW", registry::dense(DType::BF16)),
                    ("QW", reprs[0].storage()),
                    ("GW", registry::dense(DType::BF16)),
                    ("KW", reprs[1].storage()),
                    ("VW", reprs[2].storage()),
                    ("IQW", registry::dense(DType::BF16)),
                    ("IKW", registry::dense(DType::BF16)),
                    ("A", registry::dense(DType::BF16)),
                    ("Y", registry::dense(DType::BF16)),
                    ("IY", registry::dense(DType::BF16)),
                ],
                vec![
                    floats(&[rows, d], &hidden),
                    activations(Act::Bf16, &[d], &norm),
                    Input::Data(weights[0].oracle()),
                    activations(Act::Bf16, &[0, d], &[]),
                    Input::Data(weights[1].oracle()),
                    Input::Data(weights[2].oracle()),
                    activations(Act::Bf16, &[0, d], &[]),
                    activations(Act::Bf16, &[0, d], &[]),
                    Input::F32(1e-6),
                    Input::I32(0),
                    // No scales, no packing bounds, no RHT.
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    floats(&[0], &[]),
                    ints(&[0, 0], &[]),
                ],
            );
            for mapping in mappings_for(device, &MAPPINGS) {
                let expected = reference(&hidden, rows);
                let native = project(&hidden, rows, mapping, 0);
                for i in 0..3 {
                    assert_within(
                        &format!("attention_project[{i}] portable rows {rows} {mapping:?}"),
                        &native[i],
                        // The results after the empty gate segment.
                        &result(&outcome, [0, 2, 3][i]),
                        &expected[i].1,
                    );
                }
            }
        }
        for &rows in &row_classes {
            let mut rng = Rng::new(rows as u64 + 55);
            let hidden = (0..rows * d)
                .map(|_| rng.symmetric() * 2.0)
                .collect::<Vec<_>>();
            for mapping in mappings_for(device, &mappings) {
                let expected = reference(&hidden, rows);
                let native = project(&hidden, rows, mapping, 0);
                for i in 0..3 {
                    assert_within(
                        &format!("attention_project[{i}] D {d} M {rows} {mapping:?}"),
                        &native[i],
                        &expected[i].0,
                        &expected[i].1,
                    );
                }
            }
        }
        if scoped {
            for rows in [1, 8, 128] {
                let mut rng = Rng::new(rows as u64 + 155);
                let hidden = (0..rows * d)
                    .map(|_| rng.symmetric() * 2.0)
                    .collect::<Vec<_>>();
                let expected = reference(&hidden, rows);
                let native = project(&hidden, rows, MAPPINGS[0], 1);
                assert!(native[0].iter().all(|&value| value == 0.0));
                for i in 1..3 {
                    assert_within(
                        &format!("attention_project injection[{i}] M {rows}"),
                        &native[i],
                        &expected[i].0,
                        &expected[i].1,
                    );
                }
            }
        }
        // Output projection over Q = KV * G gated heads.
        let q = kv * g;
        let reprs: &[Repr] = if four_b || scoped {
            &[Repr::Q4k]
        } else if cases == Cases::Iq4Blocks {
            &[Repr::gguf(Encoding::Iq4Nl)]
        } else if cases == Cases::Tables {
            &[Repr::gguf(Encoding::Iq2Xs)]
        } else {
            &[Repr::Q4k, Repr::Q8, Repr::Bf16]
        };
        for &repr in reprs {
            let (d_out, k) = (if four_b { d } else { 300usize }, q * w);
            let out_weight = weight(repr, d_out, k, 70, 1.0);
            let native = |hidden: &[f32], gated: &[f32], rows: usize, mapping: Mapping| {
                let kernel = declared::prepared(
                    &device,
                    &attention_output::native_entry_with(attention_output::Elements {
                        A: act.element(),
                        OW: repr.resident(&device),
                    }),
                    &with_matrix::<attention_output::Entry>(
                        device,
                        attention_output_specialization_on(device, &[("D", d_out), ("Q", q), ("W", w)], mapping),
                        &[("A", act.element()), ("OW", repr.resident(&device))],
                    ),
                )
                .unwrap();
                let out = kernel
                    .call(&charges, attention_output::Args {
                        hidden: &f32_tensor(&device, &[rows, d_out], hidden),
                        inject: &no_inject(&device, rows as u64),
                        gated: &act_tensor(&device, act, &[rows, q, w], gated),
                        output_weight: &out_weight.tensor(&device),
                        unrounded: 0,
                        output_scale: &no_scale(&device),
                        output_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    })
                    .unwrap()
                    .value;
                read_f32(&out)
            };
            let reference = |hidden: &[f32], gated: &[f32], rows: usize| {
                let mut expected = Vec::new();
                let mut bound = Vec::new();
                for r in 0..rows {
                    for n in 0..d_out {
                        let (acc, products) = dot(&out_weight.operand_rows(&gated[r * k..(r + 1) * k]), out_weight.row(n));
                        let (projected, value) = residual_output(act, acc, hidden[r * d_out + n]);
                        expected.push(value);
                        let form = out_weight.form(device.backend(), act, rows);
                        bound.push(Float::F32.rounded(form.rounded(&products, act.float(), projected), value));
                    }
                }
                (expected, bound)
            };
            for &rows in &row_classes {
                let mut rng = Rng::new(rows as u64 + 77);
                let hidden = (0..rows * d_out)
                    .map(|_| rng.symmetric())
                    .collect::<Vec<_>>();
                let gated = (0..rows * k)
                    .map(|_| act.round(rng.symmetric()))
                    .collect::<Vec<_>>();
                if !four_b && !scoped && (rows == 3 || rows == 16) {
                    let (_, bound) = reference(&hidden, &gated, rows);
                    let outcome = interpret(
                        &module,
                        "attention_output",
                        &[("A", registry::dense(DType::BF16)), ("OW", repr.storage())],
                        vec![
                            floats(&[rows, d_out], &hidden),
                            floats(&[rows, 0], &[]),
                            activations(act, &[rows, q, w], &gated),
                            Input::Data(out_weight.oracle()),
                            Input::I32(0),
                            // No scale, no packing bound, no RHT.
                            floats(&[0], &[]),
                            floats(&[0], &[]),
                            ints(&[0, 0], &[]),
                        ],
                    );
                    let oracle = result(&outcome, 0);
                    assert_within(
                        &format!("attention_output portable {repr:?} rows {rows}"),
                        &native(&hidden, &gated, rows, MAPPINGS[0]),
                        &oracle,
                        &bound,
                    );
                }
                for mapping in mappings_for(device, &mappings) {
                    let (expected, bound) = reference(&hidden, &gated, rows);
                    assert_within(
                        &format!("attention_output {repr:?} D {d_out} M {rows} {mapping:?}"),
                        &native(&hidden, &gated, rows, mapping),
                        &expected,
                        &bound,
                    );
                }
            }
        }
    }
}

/// Projections under their weights' second-level scales (Nemotron's NVFP4
/// `.scale`s): every segment of `attention_project` (QS = GS = KS = VS = 1,
/// one scale each) and `attention_output` (OS = 1) multiply their F32
/// accumulators by their scale before rounding, against the portable bodies
/// and the host reference at every launch class, and on Metal in the PACK
/// form too. One test per backend; CUDA's is `cuda_projection_blocks.rs`'.
#[test]
fn cpu_scaled_projections_match_the_host() {
    scaled_projections_on_backend(BackendName::Cpu);
}

#[test]
fn metal_scaled_projections_match_the_host() {
    scaled_projections_on_backend(BackendName::Metal);
}

#[test]
fn vulkan_scaled_projections_match_the_host() {
    scaled_projections_on_backend(BackendName::Vulkan);
}

fn scaled_projections_on_backend(backend: BackendName) {
    if let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == backend)
    {
        scaled_projections_on(&device);
    }
}

fn scaled_projections_on(device: &Device) {
    let charges = seismic::Charges::tally(device);
    /// The segments' second-level scales, query, gate, key, value: none a
    /// power of two, each distinct, so a scale bound to the wrong segment
    /// fails.
    const SCALES: [f32; 4] = [0.412_5, 0.731_2, 1.368_8, 0.207_5];
    /// The output projection's.
    const SCALE: f32 = 0.412_5;
    let module = crate::common::kernels();
    let act = Act::Bf16;
    // Query, gate, key and value segments of 128, 64, 64 and 64 rows over a
    // 256-wide residual; an output projection of 4 heads of 64 channels
    // back to it.
    let (d, heads, width) = (256usize, 4usize, 64usize);
    let segments = [128usize, 64, 64, 64];
    let k = heads * width;
    let norm = norm_values(d, 17);
    let rows_classes = [1usize, 2, 8, 17, 64, 128];
    let mappings = [MAPPINGS[0], MAPPINGS[2]];
    let metal = device.backend() == BackendName::Metal;
    for repr in [
        Repr::Gguf(Format::NVFP4),
        Repr::Gguf(Format::NVFP4_A4),
        Repr::Q4k,
    ] {
        let projections = [301, 311, 312, 313]
            .into_iter()
            .zip(segments)
            .map(|(seed, rows)| weight(repr, rows, d, seed, 1.0))
            .collect::<Vec<_>>();
        let output = weight(repr, d, k, 302, 1.0);
        let project = |hidden: &[f32], rows: usize, mapping: Mapping, pack: Option<Pack>| {
            let specialization = attention_project_specialization_on(
                device,
                &[
                    ("D", d),
                    ("Q", segments[0]),
                    ("GR", segments[1]),
                    ("K", segments[2]),
                    ("V", segments[3]),
                    ("IQ", 0),
                    ("IK", 0),
                    ("QS", 1),
                    ("GS", 1),
                    ("KS", 1),
                    ("VS", 1),
                ],
                mapping,
            );
            let weights = projections
                .iter()
                .map(|projection| projection.tensor(device))
                .collect::<Vec<_>>();
            let empty = weights[0].slice_leading(0, 0).unwrap();
            let scales = SCALES.map(|scale| f32_tensor(device, &[1], &[scale]));
            let out = declared::prepared(
                device,
                &attention_project::native_entry_with(attention_project::Elements {
                    NW: Element::bf16(),
                    QW: repr.resident(device),
                    GW: repr.resident(device),
                    KW: repr.resident(device),
                    VW: repr.resident(device),
                    IQW: repr.resident(device),
                    IKW: repr.resident(device),
                    A: act.element(),
                    Y: act.element(),
                    IY: act.element(),
                }),
                &match pack {
                    Some(pack) => with_pack::<attention_project::Entry>(specialization, pack),
                    None => specialization,
                },
            )
            .unwrap()
            .call(&charges, attention_project::Args {
                hidden: &f32_tensor(device, &[rows, d], hidden),
                input_norm: &bf16_norm(device, &norm),
                query_weight: &weights[0],
                gate_weight: &weights[1],
                key_weight: &weights[2],
                value_weight: &weights[3],
                indexer_query_weight: &empty,
                indexer_key_weight: &empty,
                epsilon: 1e-6,
                project_mode: 0,
                query_scale: &scales[0],
                gate_scale: &scales[1],
                key_scale: &scales[2],
                value_scale: &scales[3],
                query_bound: &absent_bound(device),
                gate_bound: &absent_bound(device),
                key_bound: &absent_bound(device),
                value_bound: &absent_bound(device),
                indexer_query_bound: &absent_bound(device),
                indexer_key_bound: &absent_bound(device),
                rht: &no_rht(device),
            })
            .unwrap();
            [&out.r0, &out.r1, &out.r2, &out.r3].map(|segment| read_act(act, segment))
        };
        let output_native =
            |hidden: &[f32], gated: &[f32], rows: usize, mapping: Mapping, pack: Option<Pack>| {
                let specialization = attention_output_specialization_on(
                    device,
                    &[("D", d), ("Q", heads), ("W", width), ("OS", 1)],
                    mapping,
                );
                let specialization = with_matrix::<attention_output::Entry>(
                    device,
                    specialization,
                    &[("OW", repr.resident(device)), ("A", act.element())],
                );
                let out = declared::prepared(
                    device,
                    &attention_output::native_entry_with(attention_output::Elements {
                        OW: repr.resident(device),
                        A: act.element(),
                    }),
                    &match pack {
                        Some(pack) => {
                            with_pack::<attention_output::Entry>(specialization, pack)
                        }
                        None => specialization,
                    },
                )
                .unwrap()
                .call(&charges, attention_output::Args {
                    hidden: &f32_tensor(device, &[rows, d], hidden),
                    inject: &no_inject(device, rows as u64),
                    gated: &act_tensor(device, act, &[rows, heads, width], gated),
                    output_weight: &output.tensor(device),
                    unrounded: 0,
                    output_scale: &f32_tensor(device, &[1], &[SCALE]),
                    output_bound: &absent_bound(device),
                    rht: &no_rht(device),
                })
                .unwrap()
                .value;
                read_f32(&out)
            };
        // Each segment's scaled accumulators rounded to A, and their bounds.
        let project_reference = |hidden: &[f32], rows: usize| {
            std::array::from_fn::<_, 4, _>(|segment| {
                let (projection, scale) = (&projections[segment], SCALES[segment]);
                let (mut expected, mut bound) = (Vec::new(), Vec::new());
                for r in 0..rows {
                    let (x, slack) = rms_row(device.backend(), act, &hidden[r * d..(r + 1) * d], &norm, 1e-6);
                    let (x, slack) = projection.operand_rows_with_slack(&x, &slack);
                    for n in 0..segments[segment] {
                        let (acc, products) = dot(&x, projection.row(n));
                        let value = act.round(scale * acc);
                        expected.push(value);
                        let sums = projection.form(device.backend(), act, rows).sums(&products)
                            + slack_dot(&slack, projection.row(n));
                        let scaled = Float::F32.rounded(f64::from(scale.abs()) * sums, scale * acc);
                        bound.push(act.float().rounded(scaled, value));
                    }
                }
                (expected, bound)
            })
        };
        let output_reference = |hidden: &[f32], gated: &[f32], rows: usize| {
            let (mut expected, mut bound) = (Vec::new(), Vec::new());
            for r in 0..rows {
                for n in 0..d {
                    let (acc, products) = dot(&output.operand_rows(&gated[r * k..(r + 1) * k]), output.row(n));
                    let (projected, value) = residual_output(act, SCALE * acc, hidden[r * d + n]);
                    expected.push(value);
                    let sums = output.form(device.backend(), act, rows).sums(&products);
                    let scaled = Float::F32.rounded(f64::from(SCALE.abs()) * sums, SCALE * acc);
                    bound.push(Float::F32.rounded(act.float().rounded(scaled, projected), value));
                }
            }
            (expected, bound)
        };
        let case = |rows: usize| {
            let mut rng = Rng::new(rows as u64 + 303);
            let hidden = (0..rows * d)
                .map(|_| rng.symmetric() * 2.0)
                .collect::<Vec<_>>();
            let gated = (0..rows * k)
                .map(|_| act.round(rng.symmetric()))
                .collect::<Vec<_>>();
            (hidden, gated)
        };

        // The portable bodies scale as the natives do.
        let rows = 2;
        let (hidden, gated) = case(rows);
        let projected = interpret(
            &module,
            "attention_project",
            &[
                ("NW", registry::dense(DType::BF16)),
                ("QW", repr.storage()),
                ("GW", repr.storage()),
                ("KW", repr.storage()),
                ("VW", repr.storage()),
                ("IQW", repr.storage()),
                ("IKW", repr.storage()),
                ("A", registry::dense(DType::BF16)),
                ("Y", registry::dense(DType::BF16)),
                ("IY", registry::dense(DType::BF16)),
            ],
            [
                floats(&[rows, d], &hidden),
                activations(Act::Bf16, &[d], &norm),
            ]
            .into_iter()
            .chain(projections.iter().map(|projection| Input::Data(projection.oracle())))
            .chain([
                Input::Data(weight(repr, 0, d, 0, 1.0).oracle()),
                Input::Data(weight(repr, 0, d, 0, 1.0).oracle()),
            ])
            .chain([Input::F32(1e-6), Input::I32(0)])
            // Every segment's scale; no bound, no RHT.
            .chain(SCALES.map(|scale| floats(&[1], &[scale])))
            .chain((0..6).map(|_| floats(&[0], &[])))
            .chain([ints(&[0, 0], &[])])
            .collect(),
        );
        let outputted = interpret(
            &module,
            "attention_output",
            &[("OW", repr.storage()), ("A", registry::dense(DType::BF16))],
            vec![
                floats(&[rows, d], &hidden),
                floats(&[rows, 0], &[]),
                activations(act, &[rows, heads, width], &gated),
                Input::Data(output.oracle()),
                Input::I32(0),
                floats(&[1], &[SCALE]),
                // No packing bound, no RHT.
                floats(&[0], &[]),
                ints(&[0, 0], &[]),
            ],
        );
        let project_reference_at = project_reference(&hidden, rows);
        let (_, output_bound) = output_reference(&hidden, &gated, rows);
        let projected_native = project(&hidden, rows, MAPPINGS[0], None);
        for (segment, (_, project_bound)) in project_reference_at.iter().enumerate() {
            assert_within(
                &format!("scaled attention_project portable {repr:?} segment {segment}"),
                &projected_native[segment],
                &result(&projected, segment),
                project_bound,
            );
        }
        assert_within(
            &format!("scaled attention_output portable {repr:?}"),
            &output_native(&hidden, &gated, rows, MAPPINGS[0], None),
            &result(&outputted, 0),
            &output_bound,
        );

        // Every launch class against the host reference.
        for rows in rows_classes {
            let (hidden, gated) = case(rows);
            let project_expected = project_reference(&hidden, rows);
            let (output_expected, output_bound) =
                output_reference(&hidden, &gated, rows);
            for mapping in mappings_for(device, &mappings) {
                let projected = project(&hidden, rows, mapping, None);
                for (segment, (expected, bound)) in project_expected.iter().enumerate() {
                    assert_within(
                        &format!(
                            "scaled attention_project {repr:?} M {rows} {mapping:?} segment {segment}"
                        ),
                        &projected[segment],
                        expected,
                        bound,
                    );
                }
                assert_within(
                    &format!("scaled attention_output {repr:?} M {rows} {mapping:?}"),
                    &output_native(&hidden, &gated, rows, mapping, None),
                    &output_expected,
                    &output_bound,
                );
            }
            // The PACK form, of weights admitted to it, rounds its operand:
            // within the packed error of the scaled projection.
            if metal && rows > 64 && repr.resident(device).metal_packing().is_some() {
                let wide = |values: &[f32]| values.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
                let packed = project(&hidden, rows, pack_mapping(), Some(PACK_DEFAULT));
                for (segment, (expected, _)) in project_expected.iter().enumerate() {
                    let (relative, worst) =
                        relative_difference(&wide(expected), &wide(&packed[segment]));
                    assert!(
                        relative <= 2e-2 && worst <= 0.2,
                        "packed scaled attention_project {repr:?} M {rows} segment {segment}: \
                         {relative:.2e}, {worst:.2e}"
                    );
                }
                let projection_only = |values: &[f32]| {
                    values
                        .iter()
                        .zip(&hidden)
                        .map(|(value, hidden)| f64::from(value - hidden))
                        .collect::<Vec<_>>()
                };
                let packed = output_native(&hidden, &gated, rows, pack_mapping(), Some(PACK_DEFAULT));
                let (relative, worst) = relative_difference(
                    &projection_only(&output_expected),
                    &projection_only(&packed),
                );
                assert!(
                    relative <= 2e-2 && worst <= 0.2,
                    "packed scaled attention_output {repr:?} M {rows}: {relative:.2e}, {worst:.2e}"
                );
            }
        }
    }
}

/// One readout check: vocabulary V and width D, head representations, output
/// row classes, mappings, the softcap (0 = none), and whether the portable
/// bodies are interpreted at 2 output rows (Q6K).
struct ReadoutCheck {
    v: usize,
    d: usize,
    reprs: &'static [Repr],
    output_classes: &'static [usize],
    mappings: &'static [Mapping],
    softcap: f32,
    /// The head's second-level weight scale (`weight_scale`, WS = 1).
    weight_scale: Option<f32>,
    portable: bool,
}

#[test]
fn readout_entries_match_their_portable_bodies_and_the_host_reference() {
    let check = ReadoutCheck {
        v: 1000,
        d: 512,
        reprs: &[Repr::Q6k, Repr::Q4k, Repr::Q8],
        output_classes: &ROW_CLASSES,
        mappings: &MAPPINGS,
        softcap: 0.0,
        weight_scale: None,
        portable: true,
    };
    for device in devices() {
        readout_entries_match_their_portable_bodies_and_the_host_reference_on(&device, &check);
    }
}

/// Gemma's softcap 30: 2 rows (GEMV) and 12 (Metal's batched GEMV, Vulkan's
/// GEMM); every class publishes through the same logits epilogue.
#[test]
fn readout_softcap_matches_the_portable_bodies_and_the_host_reference() {
    const MAPPING: [Mapping; 1] = [MAPPINGS[0]];
    let check = ReadoutCheck {
        v: 256,
        d: 256,
        reprs: &[Repr::Q6k],
        output_classes: &[2, 12],
        mappings: &MAPPING,
        softcap: 30.0,
        weight_scale: None,
        portable: true,
    };
    for device in devices() {
        readout_entries_match_their_portable_bodies_and_the_host_reference_on(&device, &check);
    }
}

/// An NVFP4 vocabulary projection's second-level scale (Nemotron's
/// `output.scale` magnitude) on the F32 projection, before the softcap: the
/// portable body and every native against the host reference, on the GEMV,
/// batched and GEMM classes.
#[test]
fn readout_weight_scale_matches_the_portable_bodies_and_the_host_reference() {
    const MAPPING: [Mapping; 1] = [MAPPINGS[0]];
    for softcap in [0.0, 30.0] {
        let check = ReadoutCheck {
            v: 256,
            d: 256,
            reprs: &[Repr::Q6k],
            output_classes: &[1, 12, 40],
            mappings: &MAPPING,
            softcap,
            weight_scale: Some(3.0517578e-4),
            portable: true,
        };
        for device in devices() {
            readout_entries_match_their_portable_bodies_and_the_host_reference_on(&device, &check);
        }
    }
}

#[test]
fn metal_readout_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    const SCOPED: [Mapping; 2] = [MAPPINGS[0], MAPPINGS[2]];
    const CLASSES: [usize; 5] = [1, VERIFY_ROWS as usize, VERIFY_ROWS as usize + 1, 32, 128];
    let check = ReadoutCheck {
        v: 256,
        d: 256,
        reprs: &[Repr::Q6k],
        output_classes: &CLASSES,
        mappings: &SCOPED,
        softcap: 0.0,
        weight_scale: None,
        portable: false,
    };
    readout_entries_match_their_portable_bodies_and_the_host_reference_on(&device, &check);
}

#[test]
fn metal_head_logits_scoped_launches_match_the_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    head_logits_match_the_host(
        &device,
        Repr::Q6k,
        (256, 256),
        &[1, 8, 32, 128],
        &[MAPPINGS[0], MAPPINGS[2]],
    );
}

/// The draft head readout (`readout_project_rows`) at the widths of real
/// draft heads (Qwen3.5 0.8B: 1024, Gemma 4 E2B: 1536, and a width whose
/// staging spans two GEMV chunks) over every weight form a tied embedding
/// table takes. The decode rows of a head's slots stage one activation row
/// per workgroup, with the per-16 sums of the biased kinds (q4g32s, q4k,
/// q6k) after the staged values.
#[test]
fn draft_head_logits_match_the_host_at_head_widths() {
    for device in devices() {
        for repr in [
            Repr::gguf(Encoding::Q4_0),
            Repr::Q4k,
            Repr::Q6k,
            Repr::Q8,
            Repr::Bf16,
        ] {
            for d in [1024, 1536, 9472] {
                head_logits_match_the_host(&device, repr, (40, d), &[1, 3], &MAPPINGS[..2]);
            }
        }
    }
}

fn head_logits_match_the_host(
    device: &Device,
    repr: Repr,
    (v, d): (usize, usize),
    row_classes: &[usize],
    mappings: &[Mapping],
) {
    let charges = seismic::Charges::tally(device);
    let act = Act::Bf16;
    let head = weight(repr, v, d, 81, 1.0);
    for &rows in row_classes {
        let mut rng = Rng::new(rows as u64 + 31);
        let features = (0..rows * d)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        let mut expected = Vec::with_capacity(rows * v);
        for row in 0..rows {
            for column in 0..v {
                expected.push(dot(&head.operand_rows(&features[row * d..(row + 1) * d]), head.row(column)));
            }
        }
        let values = expected.iter().map(|(value, _)| *value).collect::<Vec<_>>();
        let form = head.form(device.backend(), act, rows);
        let bounds = expected
            .iter()
            .map(|(_, products)| form.sums(products))
            .collect::<Vec<_>>();
        let mappings = if is_cpu(device) {
            &mappings[..1]
        } else {
            mappings
        };
        for mapping in mappings_for(device, mappings) {
            let entry = readout_project_rows::native_entry_with(readout_project_rows::Elements {
                A: act.element(),
                OW: repr.resident(device),
            });
            let kernel = declared::prepared(
                device,
                &entry,
                &readout_project_specialization_on(device, (v, d), mapping),
            )
            .unwrap();
            let logits = kernel
                .call(&charges, readout_project_rows::Args {
                    features: &act_tensor(device, act, &[rows, d], &features),
                    weight: &head.tensor(device),
                    token_rows: &Tensor::zeros(&charges, Element::i32(), &[rows as u64, 0, v as u64])
                        .unwrap(),
                    weight_scale: &Tensor::zeros(&charges, Element::f32(), &[0]).unwrap(),
                    softcap: 0.0,
                    rht: &no_rht(device),
                    coarse: &no_rht(device),
                })
                .unwrap()
                .value;
            assert_within(
                &format!(
                    "{:?} head_logits {repr:?} V {v} D {d} O {rows} {mapping:?}",
                    device.backend()
                ),
                &read_f32(&logits),
                &values,
                &bounds,
            );
        }
    }
}

fn readout_entries_match_their_portable_bodies_and_the_host_reference_on(
    device: &Device,
    check: &ReadoutCheck,
) {
    let charges = seismic::Charges::tally(device);
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (v, d, cap) = (check.v, check.d, check.softcap);
    for &repr in check.reprs {
        let head = weight(repr, v, d, 80, 1.0);
        let norm = norm_values(d, 8);
        let selected = (0..37)
            .map(|i| ((i * 37 + 11) % v) as i32)
            .collect::<Vec<_>>();
        for &outputs in check.output_classes {
            let rows = outputs.max(2) + 1;
            let mut rng = Rng::new(outputs as u64 + 13);
            let hidden = (0..rows * d)
                .map(|_| rng.symmetric() * 2.0)
                .collect::<Vec<_>>();
            let out_rows = (0..outputs)
                .map(|i| ((i * 3 + 2) % rows) as i32)
                .collect::<Vec<_>>();
            let mut features = Vec::new();
            let mut feature_bound = Vec::new();
            let mut logits = Vec::new();
            let mut logit_bound = Vec::new();
            let mut chosen = Vec::new();
            let mut chosen_bound = Vec::new();
            let form = head.form(device.backend(), act, outputs);
            for row in &out_rows {
                let source = *row as usize;
                let (x, slack) = rms_row(
                    device.backend(), act, &hidden[source * d..(source + 1) * d], &norm, 1e-6,
                );
                features.extend_from_slice(&x);
                feature_bound.extend_from_slice(&slack);
                let (x, slack) = head.operand_rows_with_slack(&x, &slack);
                for n in 0..v {
                    let (acc, products) = dot(&x, head.row(n));
                    logits.push(acc);
                    logit_bound.push(form.sums(&products) + slack_dot(&slack, head.row(n)));
                }
                for n in &selected {
                    let (acc, products) = dot(&x, head.row(*n as usize));
                    chosen.push(acc);
                    chosen_bound.push(form.sums(&products) + slack_dot(&slack, head.row(*n as usize)));
                }
            }
            let hidden_tensor = f32_tensor(&device, &[rows, d], &hidden);
            let rows_tensor = i32_tensor(&device, &[outputs], &out_rows);
            let features_native = declared::prepared(
                &device,
                &readout_features_rows::native_entry_with(readout_features_rows::Elements {
                    NW: Element::bf16(),
                    A: act.element(),
                }),
                &formed(device, statics_on(device, &[("D", d)]), d),
            )
            .unwrap()
            .call(&charges, readout_features_rows::Args {
                hidden: &one_part(&hidden_tensor),
                norm: &bf16_norm(&device, &norm),
                out_rows: &rows_tensor,
                epsilon: 1e-6,
            })
            .unwrap()
            .value;
            assert_within(
                &format!("features_rows O {outputs}"),
                &read_act(act, &features_native),
                &features,
                &feature_bound,
            );
            // The head's weight scale multiplies each exact logit and its
            // bound.
            let factor = check.weight_scale.unwrap_or(1.0);
            let scale_extent = usize::from(check.weight_scale.is_some());
            let scale_values = check.weight_scale.into_iter().collect::<Vec<_>>();
            let scaled_logits = logits.iter().map(|z| z * factor).collect::<Vec<_>>();
            let scaled_logit_bound = logit_bound
                .iter()
                .zip(&scaled_logits)
                .map(|(sums, z)| match check.weight_scale {
                    Some(scale) => Float::F32.rounded(f64::from(scale.abs()) * sums, *z),
                    None => *sums,
                })
                .collect::<Vec<_>>();
            // The softcap c * tanh(z / c) has slope at most 1, so a logit's
            // bound carries over; its exp form adds a few ulp of c.
            let bounds = |logits: &[f64]| logits.iter().map(|bound| bound + 1e-6 * f64::from(cap)).collect::<Vec<_>>();
            let capped = |values: &[f32]| {
                values
                    .iter()
                    .map(|z| {
                        if cap > 0.0 {
                            (f64::from(cap) * (f64::from(*z) / f64::from(cap)).tanh()) as f32
                        } else {
                            *z
                        }
                    })
                    .collect::<Vec<_>>()
            };
            for mapping in mappings_for(device, check.mappings) {
                let specialization = readout_head_specialization_on(
                    device,
                    &[("V", v), ("D", d), ("WS", scale_extent)],
                    mapping,
                );
                // The CPU native's one static is the scale port's extent.
                let specialization = if is_cpu(device) {
                    specialization.with_static("WS", scale_extent as u64)
                } else {
                    specialization
                };
                let specialization = with_matrix::<readout_head_rows::Entry>(
                    &device,
                    specialization,
                    &[("NW", Element::bf16()), ("OW", repr.resident(&device)), ("A", act.element())],
                );
                let head_native = declared::prepared(
                    &device,
                    &readout_head_rows::native_entry_with(readout_head_rows::Elements {
                        NW: Element::bf16(),
                        OW: repr.resident(&device),
                        A: act.element(),
                    }),
                    &specialization,
                )
                .unwrap()
                .call(&charges, readout_head_rows::Args {
                    hidden: &hidden_tensor,
                    norm: &bf16_norm(&device, &norm),
                    weight: &head.tensor(&device),
                    out_rows: &rows_tensor,
                    epsilon: 1e-6,
                    softcap: cap,
                    weight_scale: &f32_tensor(device, &[scale_extent], &scale_values),
                    rht: &no_rht(device),
                })
                .unwrap()
                .value;
                assert_within(
                    &format!(
                        "head_rows {repr:?} O {outputs} {mapping:?} softcap {cap} scale {:?}",
                        check.weight_scale
                    ),
                    &read_f32(&head_native),
                    &capped(&scaled_logits),
                    &bounds(&scaled_logit_bound),
                );
                let selected_native = declared::prepared(
                    &device,
                    &readout_selected_rows::native_entry_with(readout_selected_rows::Elements {
                        NW: Element::bf16(),
                        OW: repr.resident(&device),
                        A: act.element(),
                    }),
                    &readout_selected_specialization_on(device, &[("V", v), ("D", d)], mapping),
                )
                .unwrap()
                .call(&charges, readout_selected_rows::Args {
                    hidden: &hidden_tensor,
                    norm: &bf16_norm(&device, &norm),
                    weight: &head.tensor(&device),
                    out_rows: &rows_tensor,
                    selected: &i32_tensor(&device, &[selected.len()], &selected),
                    epsilon: 1e-6,
                    softcap: cap,
                })
                .unwrap()
                .value;
                assert_within(
                    &format!("selected_rows {repr:?} O {outputs} {mapping:?} softcap {cap}"),
                    &read_f32(&selected_native),
                    &capped(&chosen),
                    &bounds(&chosen_bound),
                );
            }
            if check.portable
                && (outputs == 2 || check.weight_scale.is_some() && outputs == 1)
                && repr == Repr::Q6k
            {
                let bindings = [
                    ("NW", registry::dense(DType::BF16)),
                    ("OW", repr.storage()),
                    ("A", registry::dense(DType::BF16)),
                ];
                let inputs = || {
                    vec![
                        floats(&[rows, d], &hidden),
                        activations(Act::Bf16, &[d], &norm),
                        Input::Data(head.oracle()),
                        ints(&[outputs], &out_rows),
                    ]
                };
                let mut head_inputs = inputs();
                head_inputs.push(Input::F32(1e-6));
                head_inputs.push(Input::F32(cap));
                head_inputs.push(floats(&[scale_extent], &scale_values));
                head_inputs.push(ints(&[0, 0], &[]));
                let oracle = result(
                    &interpret(&module, "readout_head_rows", &bindings, head_inputs),
                    0,
                );
                assert_within(
                    &format!(
                        "head_rows portable softcap {cap} scale {:?}",
                        check.weight_scale
                    ),
                    &oracle,
                    &capped(&scaled_logits),
                    &bounds(&scaled_logit_bound),
                );
                let mut selected_inputs = inputs();
                selected_inputs.push(ints(&[selected.len()], &selected));
                selected_inputs.push(Input::F32(1e-6));
                selected_inputs.push(Input::F32(cap));
                let oracle = result(
                    &interpret(&module, "readout_selected_rows", &bindings, selected_inputs),
                    0,
                );
                assert_within(
                    &format!("selected_rows portable softcap {cap}"),
                    &oracle,
                    &capped(&chosen),
                    &bounds(&chosen_bound),
                );
                let oracle = result(
                    &interpret(
                        &module,
                        "readout_features_rows",
                        &[
                            ("NW", registry::dense(DType::BF16)),
                            ("A", registry::dense(DType::BF16)),
                        ],
                        vec![
                            floats(&[rows, 1, d], &hidden),
                            activations(Act::Bf16, &[d], &norm),
                            ints(&[outputs], &out_rows),
                            Input::F32(1e-6),
                        ],
                    ),
                    0,
                );
                assert_within("features_rows portable", &oracle, &features, &feature_bound);
            }
        }
    }
}

fn uniform_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..count).map(|_| rng.symmetric() * scale).collect()
}

/// A read of a gathered table through a directory reads, for each selected
/// row, its slot (zeros for a row without one and for a failed selection,
/// as a direct read of no row), exactly as a direct read of that slot does,
/// on every rows16 backend the
/// host has, over packed and dense tables; the portable body reads the same
/// rows. (CUDA's mma16 tables: `cuda_projection.rs`.)
#[test]
fn embedding_rows_read_the_slots_their_directory_names() {
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (v, d) = (300usize, 512usize);
    // Logical rows past the table's slots; every third has a slot.
    let logical = 1000usize;
    let directory_values = (0..logical)
        .map(|row| {
            if row % 3 == 0 {
                ((7 * row + 3) % v) as i32
            } else {
                -1
            }
        })
        .collect::<Vec<_>>();
    for device in seismic_native_tests::devices(&[BackendName::Metal, BackendName::Vulkan, BackendName::Cpu]) {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        eprintln!("gathered rows: testing {backend:?}");
        let directory = i32_tensor(&device, &[logical, 1], &directory_values);
        let direct = i32_tensor(&device, &[0, 1], &[]);
        for repr in [Repr::Q4k, Repr::Q6k, Repr::Bf16] {
            let table = weight(repr, v, d, 91, 8.0);
            let resident = table.tensor(&device);
            let kernel = declared::prepared(
                &device,
                &embedding_rows::native_entry_with(embedding_rows::Elements {
                    EW: repr.resident(&device),
                    A: act.element(),
                }),
                &statics_on(&device, &[("D", d), ("RHT", 0)]),
            )
            .unwrap();
            let empty_scale = Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
            let zero_rht = i32_tensor(&device, &[0, 0], &[]);
            for rows in [1usize, 3, 8, 64, 513] {
                // The second pair is a failed selection; statuses vary.
                let selected = (0..rows)
                    .flat_map(|i| match i {
                        1 => [-1, 7],
                        _ => [((i * 97 + 6) % logical) as i32, (i % 2) as i32],
                    })
                    .collect::<Vec<_>>();
                let slots = selected
                    .chunks_exact(2)
                    .flat_map(|pair| {
                        let slot = usize::try_from(pair[0]).map_or(-1, |row| directory_values[row]);
                        [slot, pair[1]]
                    })
                    .collect::<Vec<_>>();
                let read = |pairs: &[i32], directory: &Tensor| {
                    let out = kernel
                        .call(&charges, embedding_rows::Args {
                            table: &resident,
                            tokens: &i32_tensor(&device, &[rows, 2], pairs),
                            directory,
                            table_scale: &empty_scale,
                            rht: &zero_rht,
                            scale: 1.0,
                            normalize: 0,
                            epsilon: 0.0,
                        })
                        .unwrap();
                    (
                        out.r0.read_to_host().unwrap(),
                        out.r1.read_to_host().unwrap(),
                    )
                };
                assert_eq!(
                    read(&selected, &directory),
                    read(&slots, &direct),
                    "{backend:?} {repr:?} rows {rows}: a read through the directory"
                );
                if rows == 3 && backend == BackendName::Cpu {
                    let expected = slots
                        .chunks_exact(2)
                        .flat_map(|pair| match usize::try_from(pair[0]) {
                            Ok(slot) => table
                                .row(slot)
                                .iter()
                                .map(|value| act.round(*value))
                                .collect::<Vec<_>>(),
                            Err(_) => vec![0.0; d],
                        })
                        .collect::<Vec<_>>();
                    let outcome = interpret(
                        &module,
                        "embedding_rows",
                        &[("EW", repr.storage()), ("A", registry::dense(DType::BF16))],
                        vec![
                            Input::Data(table.oracle()),
                            ints(&[rows, 2], &selected),
                            ints(&[logical, 1], &directory_values),
                            floats(&[0], &[]),
                            ints(&[0, 0], &[]),
                            Input::F32(1.0),
                            Input::I32(0),
                            Input::F32(0.0),
                        ],
                    );
                    assert_within(
                        &format!("gathered {repr:?} portable"),
                        &result(&outcome, 1),
                        &expected,
                        &vec![0.0; expected.len()],
                    );
                }
            }
        }
    }
}

/// Dense bf16 tables (the GGUF formats: `gguf::<format>::`).
#[test]
fn bf16_embedding_rows_decode_exactly_as_the_portable_body() {
    for device in devices() {
        embedding_rows_decode_exactly_as_the_portable_body_on(&device, Repr::Bf16);
    }
}

/// Pure Elastic (`ELASTIC_1..8` + legacy `EQ6`/`EQ8`) `token_embd.weight` with universal fixed
/// `RHT256^{-1}` (`RHT = 1`), `WHT256` (`RHT = 2`), unrotated (`RHT = 0`),
/// per-tensor (`WS = 1`) and per-row (`WS = V`) second-level scales, entry
/// `scale` (`1.0`, `sqrt(D)`), and Muse `UnweightedRms` (`normalize = 1`) must
/// match the exact unrotated F32 reference AND the Seismic portable body across
/// every backend. Also verifies `RHT256` is NOT involutory (`R @ R != I`) while
/// `RHT256^{-1}(RHT256(x)) == x` is exact.
#[test]
fn elastic_rht256_embedding_rows_decode_exactly_across_backends() {
    const RHT256_NEG_MASK: [u32; 8] = magnitude_ggml::RHT256_NEG_MASK;
    fn fwht_256_inplace(blk: &mut [f32]) {
        let mut step = 1usize;
        while step < 256 {
            let stride = step * 2;
            for base in (0..256).step_by(stride) {
                for j in 0..step {
                    let a = blk[base + j];
                    let b = blk[base + j + step];
                    blk[base + j] = a + b;
                    blk[base + j + step] = a - b;
                }
            }
            step = stride;
        }
        for v in blk.iter_mut() {
            *v *= 1.0f32 / 16.0f32;
        }
    }
    fn rht256_sign(lane: usize) -> f32 {
        if ((RHT256_NEG_MASK[lane >> 5] >> (lane & 31)) & 1) != 0 { -1.0 } else { 1.0 }
    }
    fn fwd_rht256(row: &[f32]) -> Vec<f32> {
        let mut out = row.to_vec();
        for blk in out.chunks_exact_mut(256) {
            for (lane, v) in blk.iter_mut().enumerate() {
                *v *= rht256_sign(lane);
            }
            fwht_256_inplace(blk);
        }
        out
    }
    fn inv_basis(row: &[f32], mode: u64) -> Vec<f32> {
        let mut out = row.to_vec();
        if mode == 0 {
            return out;
        }
        for blk in out.chunks_exact_mut(256) {
            fwht_256_inplace(blk);
            if mode == 1 {
                for (lane, v) in blk.iter_mut().enumerate() {
                    *v *= rht256_sign(lane);
                }
            }
        }
        out
    }

    // Algebraic sanity check: RHT256 is NOT involutory (R @ R != I), whereas
    // inverse RHT256 ((y @ H) / 16 * D) recovers x exactly!
    let probe: Vec<f32> = (0..512).map(|i| ((i * 37 + 11) % 199) as f32 - 99.0).collect();
    let probe_fwd = fwd_rht256(&probe);
    let probe_fwd_twice = fwd_rht256(&probe_fwd);
    let probe_roundtrip = inv_basis(&probe_fwd, 1);
    let diff_twice = probe
        .iter()
        .zip(&probe_fwd_twice)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let diff_roundtrip = probe
        .iter()
        .zip(&probe_roundtrip)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_twice > 1.0, "RHT256 must not be involutory, got max diff {diff_twice}");
    assert!(diff_roundtrip < 1e-4, "RHT256^-1(RHT256(x)) must recover x, got {diff_roundtrip}");

    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (v, d) = (64usize, 512usize);
    let per_tensor_scale = vec![0.375f32];
    let per_row_scale: Vec<f32> = (0..v)
        .map(|r| 0.375f32 * (0.5 + ((r * 13 + 7) % 29) as f32 / 29.0))
        .collect();
    // Mix valid rows and a -1 (failed selection -> all zeros) row.
    let tokens = [0i32, 17, -1, 63, 31];
    let pairs: Vec<i32> = tokens.iter().flat_map(|&t| [t, 0]).collect();

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for encoding in [
            Encoding::Elastic1,
            Encoding::Elastic2,
            Encoding::Elastic3,
            Encoding::Elastic4,
            Encoding::Elastic5,
            Encoding::Elastic6,
            Encoding::Elastic7,
            Encoding::Elastic8,
            Encoding::Elastic6Legacy,
            Encoding::Elastic8Legacy,
        ] {
            let repr = Repr::gguf(encoding);
            let table = weight(repr, v, d, 101 + encoding as u64, 1.0);
            let resident = table.tensor(&device);
            let direct = i32_tensor(&device, &[0, 1], &[]);
            let tok_tensor = i32_tensor(&device, &[tokens.len(), 2], &pairs);

            for rht_mode in [0u64, 1, 2] {
                let kernel = declared::prepared(
                    &device,
                    &embedding_rows::native_entry_with(embedding_rows::Elements {
                        EW: repr.resident(&device),
                        A: act.element(),
                    }),
                    &statics_on(&device, &[("D", d), ("RHT", rht_mode as usize)]),
                )
                .unwrap();
                let rht_tag = i32_tensor(&device, &[0, rht_mode as usize], &[]);

                for (ws_label, ws_vals) in [
                    ("ws0", &[][..]),
                    ("ws1", &per_tensor_scale[..]),
                    ("wsV", &per_row_scale[..]),
                ] {
                    let scale_tensor = f32_tensor(&device, &[ws_vals.len()], ws_vals);
                    for (entry_scale, normalize) in [
                        (1.0f32, 0i32),
                        ((d as f32).sqrt(), 0i32),
                        (1.0f32, 1i32),
                    ] {
                        let out = kernel
                            .call(&charges, embedding_rows::Args {
                                table: &resident,
                                tokens: &tok_tensor,
                                directory: &direct,
                                table_scale: &scale_tensor,
                                rht: &rht_tag,
                                scale: entry_scale,
                                normalize,
                                epsilon: 1e-6,
                            })
                            .unwrap();
                        let got_r0 = read_act(act, &out.r0);
                        let got_r1 = read_f32(&out.r1);
                        assert_eq!(got_r0, got_r1, "r0 and r1 must match bit-for-bit");

                        let (expected, bound): (Vec<f32>, Vec<f64>) = tokens
                            .iter()
                            .flat_map(|&t| {
                                if t < 0 {
                                    return vec![(0.0f32, 0.0f64); d];
                                }
                                let t_idx = t as usize;
                                let unrot = inv_basis(table.row(t_idx), rht_mode);
                                let table_factor = match ws_vals.len() {
                                    0 => 1.0f32,
                                    1 => ws_vals[0],
                                    _ => ws_vals[t_idx],
                                };
                                let eff = entry_scale * table_factor;
                                let scaled: Vec<f32> = unrot.into_iter().map(|x| x * eff).collect();
                                let inv = if normalize != 0 {
                                    let sq: f64 = scaled.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                                    (1.0 / (sq / d as f64 + 1e-6).sqrt()) as f32
                                } else {
                                    1.0f32
                                };
                                scaled
                                    .into_iter()
                                    .map(|x| {
                                        let y = x * inv;
                                        // Allow 1 BF16 ULP for F32 reduction/butterfly reassociation.
                                        (act.round(y), f64::from(y.abs()) / 128.0 + 1e-6)
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unzip();
                        assert_within(
                            &format!(
                                "{:?} {encoding:?} rht={rht_mode} {ws_label} scale={entry_scale} norm={normalize}",
                                device.backend()
                            ),
                            &got_r0,
                            &expected,
                            &bound,
                        );

                        // Cross-check Seismic portable interpreter on CPU for Elastic4 & Dual-Bank Elastic6 + RHT256 + wsV + normalize.
                        if device.backend() == BackendName::Cpu
                            && matches!(encoding, Encoding::Elastic4 | Encoding::Elastic6)
                            && rht_mode == 1
                            && ws_vals.len() == v
                            && normalize == 1
                        {
                            let outcome = interpret(
                                &module,
                                "embedding_rows",
                                &[("EW", repr.storage()), ("A", registry::dense(DType::BF16))],
                                vec![
                                    Input::Data(table.oracle()),
                                    ints(&[tokens.len(), 2], &pairs),
                                    ints(&[0, 1], &[]),
                                    floats(&[ws_vals.len()], ws_vals),
                                    ints(&[0, rht_mode as usize], &[]),
                                    Input::F32(entry_scale),
                                    Input::I32(normalize),
                                    Input::F32(1e-6),
                                ],
                            );
                            assert_within(
                                "portable elastic4 rht256 wsV normalize",
                                &result(&outcome, 1),
                                &got_r1,
                                &bound,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// A gather of `repr` rows decodes them exactly as the portable body.
fn embedding_rows_decode_exactly_as_the_portable_body_on(device: &Device, repr: Repr) {
    let charges = seismic::Charges::tally(device);
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (v, d) = (300usize, 2560usize);
    let table = weight(repr, v, d, 90, 8.0);
    for rows in [1usize, 3, 8, 64] {
        let tokens = (0..rows)
            .map(|i| ((i * 97 + 5) % v) as i32)
            .collect::<Vec<_>>();
        // (token, status) rows, the `sample_rows` result layout.
        let pairs = tokens
            .iter()
            .flat_map(|token| [*token, 0])
            .collect::<Vec<_>>();
        let empty_scale = Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
        let zero_rht = i32_tensor(&device, &[0, 0], &[]);
        let out = declared::prepared(
            &device,
            &embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: repr.resident(&device),
                A: act.element(),
            }),
            &statics_on(device, &[("D", d), ("RHT", 0)]),
        )
        .unwrap()
        .call(&charges, embedding_rows::Args {
            table: &table.tensor(&device),
            tokens: &i32_tensor(&device, &[rows, 2], &pairs),
            directory: &i32_tensor(&device, &[0, 1], &[]),
            table_scale: &empty_scale,
            rht: &zero_rht,
            scale: 1.0,
            normalize: 0,
            epsilon: 0.0,
        })
        .unwrap();
        let expected = tokens
            .iter()
            .flat_map(|t| table.row(*t as usize).iter().map(|value| act.round(*value)))
            .collect::<Vec<_>>();
        // The scaled (Gemma, √D) and normalized (Muse, weightless RMS)
        // forms: the square sum reassociates, so within an A rounding.
        for (scale, normalize) in [(39.191835f32, 0), (1.0, 1)] {
            let transformed = declared::prepared(
                &device,
                &embedding_rows::native_entry_with(embedding_rows::Elements {
                    EW: repr.resident(&device),
                    A: act.element(),
                }),
                &statics_on(device, &[("D", d), ("RHT", 0)]),
            )
            .unwrap()
            .call(&charges, embedding_rows::Args {
                table: &table.tensor(&device),
                tokens: &i32_tensor(&device, &[rows, 2], &pairs),
                directory: &i32_tensor(&device, &[0, 1], &[]),
                table_scale: &empty_scale,
                rht: &zero_rht,
                scale,
                normalize,
                epsilon: 1e-5,
            })
            .unwrap();
            let (values, bound): (Vec<f32>, Vec<f64>) = tokens
                .iter()
                .flat_map(|t| {
                    let row = table
                        .row(*t as usize)
                        .iter()
                        .map(|v| v * scale)
                        .collect::<Vec<_>>();
                    let inverse = if normalize != 0 {
                        let squares = row
                            .iter()
                            .map(|v| f64::from(*v) * f64::from(*v))
                            .sum::<f64>();
                        (1.0 / (squares / d as f64 + 1e-5).sqrt()) as f32
                    } else {
                        1.0
                    };
                    row.into_iter()
                        .map(move |v| (act.round(v * inverse), f64::from((v * inverse).abs()) / 128.0))
                        .collect::<Vec<_>>()
                })
                .unzip();
            assert_within(
                &format!("embedding {repr:?} rows {rows} scale {scale} normalize {normalize}"),
                &read_act(act, &transformed.r0),
                &values,
                &bound,
            );
        }
        let exact = vec![0.0; expected.len()];
        assert_within(
            &format!("embedding {repr:?} rows {rows} (A)"),
            &read_act(act, &out.r0),
            &expected,
            &exact,
        );
        assert_within(
            &format!("embedding {repr:?} rows {rows} (F32)"),
            &read_f32(&out.r1),
            &expected,
            &exact,
        );
        if rows == 3 {
            let outcome = interpret(
                &module,
                "embedding_rows",
                &[("EW", repr.storage()), ("A", registry::dense(DType::BF16))],
                vec![
                    Input::Data(table.oracle()),
                    ints(&[rows, 2], &pairs),
                    ints(&[0, 1], &[]),
                    floats(&[0], &[]),
                    ints(&[0, 0], &[]),
                    Input::F32(1.0),
                    Input::I32(0),
                    Input::F32(0.0),
                ],
            );
            assert_within(
                &format!("embedding {repr:?} portable"),
                &result(&outcome, 1),
                &expected,
                &exact,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// GGUF formats: a module of tests a format (`gguf::<format>::`), generated
// from the registry.

fn dense_output_matches_its_portable_body_and_the_host_reference(format: Format) {
    for device in devices() {
        dense_output_matches_its_portable_body_and_the_host_reference_on(&device, Repr::of(format));
    }
}

fn dense_output_at_partial_block_widths(format: Format) {
    for device in devices() {
        dense_output_at_partial_block_widths_on(&device, format);
    }
}

/// The readout head over rows of `format` whose K is not a multiple of 256, at
/// each model width whole blocks of it fill: the matrix GEMV is admitted only
/// where its blocks are whole, so the head still matches the host reference.
fn readout_head_at_partial_block_widths(format: Format) {
    let reprs: &'static [Repr] = Box::leak(Box::new([Repr::of(format)]));
    for device in devices() {
        for d in format.partial_block_widths() {
            let check = ReadoutCheck {
                v: 40,
                d,
                reprs,
                output_classes: &ROW_CLASSES,
                mappings: &MAPPINGS[..1],
                softcap: 0.0,
                weight_scale: None,
                portable: false,
            };
            readout_entries_match_their_portable_bodies_and_the_host_reference_on(&device, &check);
        }
    }
}

fn embedding_rows_decode_exactly_as_the_portable_body(format: Format) {
    for device in devices() {
        embedding_rows_decode_exactly_as_the_portable_body_on(&device, Repr::of(format));
    }
}

gguf_format_tests! {
    rows16;
    every: [dense_output_matches_its_portable_body_and_the_host_reference];
    partial_block: [dense_output_at_partial_block_widths readout_head_at_partial_block_widths];
    own_storage: [
        embedding_rows_decode_exactly_as_the_portable_body
        metal_tall_and_packed_project_rows_agree_with_the_staged_form
        metal_packed_dense_output_agrees_with_the_staged_form
        metal_packed_non_finite_runs_make_only_their_tokens_nan
        packing_bound_matches_its_portable_body
    ];
}

/// An F8_E4M3 weight under its UE8M0 grid (mxfp8g32) at DeepSeek V4.1
/// Flash's attention shapes, `wq_b` `[32768, 1280]` and `wo_b` `[5120,
/// 8192]`, projects a decode row (GEMV) and a verify block (GEMM) within
/// the bound of its form against the F32 host reference
/// (`fp8_projections_match_the_host_reference`).
#[test]
fn mxfp8_projections_at_deepseek_v41_shapes_match_the_host_reference() {
    fp8_projections_match_the_host_reference(Format::F8_E4M3, &[(32768, 1280, 81), (5120, 8192, 82)], &[1, 17]);
}

/// An F8_E4M3 weight under its F32 tile grid (fp8g128) at GLM-5.3-Flash's
/// shapes, a routed expert's down `[4096, 2048]`, the dense FFN's down
/// `[4096, 12288]` and MLA's `q_b` `[16384, 1536]`, projects a decode row
/// (GEMV), a verify block and a prefill block (GEMMs) within the
/// bound of its form against the F32 host reference
/// (`fp8_projections_match_the_host_reference`).
#[test]
fn fp8g128_projections_at_glm_shapes_match_the_host_reference() {
    fp8_projections_match_the_host_reference(
        Format::F8_E4M3_F32,
        &[(4096, 2048, 83), (4096, 12288, 84), (16384, 1536, 85)],
        &[1, 17, 128],
    );
}

/// `format`'s `[h, f]` weights of `shapes` (each with its seed) project
/// blocks of each of `rows` rows on every device within the
/// bound of its form against the F32 host reference. The weight's rows repeat
/// a host-built 509 (prime, so no tile or row block repeats with them),
/// which the host decodes in seconds rather than the whole matrix's tens of
/// minutes.
fn fp8_projections_match_the_host_reference(format: Format, shapes: &[(usize, usize, u64)], rows: &[usize]) {
    let act = Act::Bf16;
    let repr = Repr::Gguf(format);
    let mapping = gemm_mapping(64, 64, 1);
    for &(h, f, seed) in shapes {
        let down = periodic_weight(repr, h, f, seed);
        for &rows in rows {
            let mut rng = Rng::new(seed + rows as u64);
            let residual = (0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>();
            let out_rows = (0..rows as i32).collect::<Vec<_>>();
            let product = (0..rows * f)
                .map(|_| act.round(rng.symmetric()))
                .collect::<Vec<_>>();
            for device in devices() {
                let (expected, bound) =
                    dense_output_reference(device.backend(), act, &down, &residual, &product, &out_rows);
                let native = dense_output_native(
                    &device, act, &down, &residual, rows, &product, &out_rows, mapping,
                );
                assert_within(
                    &format!("{format:?} [{h}, {f}] M {rows} on {:?}", device.backend()),
                    &native,
                    &expected,
                    &bound,
                );
            }
        }
    }
}

/// The time of `attention_output`'s decode row on Metal at DeepSeek V4.1
/// Flash's `wo_b` (`[5120, 8192]` of F8_E4M3 under its UE8M0 grid,
/// mxfp8g32), at its default configuration: one point, M = 1, so a survey
/// walks only the launch that row runs, the other launches' parameters at
/// their defaults. It prints the default's median device seconds a call and
/// the rate it reads the weight at.
#[test]
#[ignore = "times attention_output's decode row on V4.1's wo_b on Metal; run it by name under a timed hold"]
fn mxfp8_attention_output_decode_row_at_deepseek_v41_wo_b_times() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let (d, q, w) = (5120usize, 8usize, 1024usize);
    let weight = periodic_weight(Repr::Gguf(Format::F8_E4M3), d, q * w, 82);
    let mut rng = Rng::new(83);
    let hidden = (0..d).map(|_| rng.symmetric()).collect::<Vec<_>>();
    let gated = (0..q * w)
        .map(|_| act.round(rng.symmetric()))
        .collect::<Vec<_>>();
    let hidden = f32_tensor(&device, &[1, d], &hidden);
    let inject = no_inject(&device, 1);
    let gated = act_tensor(&device, act, &[1, q, w], &gated);
    let output_weight = weight.tensor(&device);
    let scale = no_scale(&device);
    let bound = absent_bound(&device);
    let rht = no_rht(&device);
    let point = seismic::TuningPoint {
        label: "m1".into(),
        weight: 1.0,
        class: None,
        cost: 1.0,
        workload: seismic::WorkloadRotation::All,
        rotation: vec![attention_output::Args {
            hidden: &hidden,
            inject: &inject,
            gated: &gated,
            output_weight: &output_weight,
            unrounded: 0,
            output_scale: &scale,
            output_bound: &bound,
            rht: &rht,
        }],
        initialize: None,
        written: Default::default(),
    };
    let statics = [("D", d), ("SN", 1), ("IN", 0), ("Q", q), ("W", w), ("OS", 0), ("OB", 0), ("RHT", 0)]
        .into_iter()
        .fold(NativeSpecialization::new(), |spec, (name, value)| {
            spec.with_static(name, value as u64)
        });
    let result = attention_output::native_tune_with(
        &charges,
        attention_output::Elements {
            OW: weight.repr.resident(&device),
            A: act.element(),
        },
        &statics,
        vec![point],
        seismic::NumericalRequirement::FidelityMargin {
            margin_bits: seismic::MARGIN_BITS,
            activation: Some(seismic::DType::BF16),
            weight_noise: None,
        },
        seismic::Strategy::Survey(seismic::SurveyPlan {
            samples: 15,
            min_sample_seconds: 0.001,
            domains: Default::default(),
        }),
    )
    .unwrap();
    let default = result
        .configurations
        .iter()
        .filter(|record| record.observations.is_empty())
        .find_map(|record| match &record.outcome {
            seismic::Outcome::Measured { points, .. } => Some(points[0].median_seconds),
            seismic::Outcome::Excluded(_) => None,
        })
        .expect("the default is measured");
    println!(
        "attention_output m1 wo_b mxfp8g32 [{d}, {}]: default {:.1} us a call, the weight at {:.1} GB/s",
        q * w,
        default * 1e6,
        weight.bytes.len() as f64 / default / 1e9
    );
}

/// The rows of a periodic real-shape weight repeat every `PERIOD` rows
/// (prime, so no tile or row block repeats with them): the host builds and
/// decodes `PERIOD` rows in seconds, not the whole matrix's minutes.
const PERIOD: usize = 509;

/// A `[rows, k]` weight of `repr` whose rows repeat a host-built `PERIOD`.
fn periodic_weight(repr: Repr, rows: usize, k: usize, seed: u64) -> Weight {
    let base = weight(repr, PERIOD, k, seed, 1.0);
    let stride = base.bytes.len() / PERIOD;
    assert_eq!(stride * PERIOD, base.bytes.len(), "rows16 rows are whole strides");
    Weight {
        repr,
        rows,
        k,
        bytes: (0..rows)
            .flat_map(|row| &base.bytes[row % PERIOD * stride..][..stride])
            .copied()
            .collect(),
        values: (0..rows).flat_map(|row| base.row(row % PERIOD)).copied().collect(),
    }
}

/// `attention_project` over `hidden` (`[rows, d]`, F32) normed by `norm`:
/// a query segment `query`, an optional key segment, no gate or value. The
/// query rows and the key rows.
#[allow(clippy::too_many_arguments)]
fn query_key_project(
    device: &Device,
    act: Act,
    hidden: &Tensor,
    norm: &[f32],
    query: &Weight,
    key: Option<&Weight>,
    epsilon: f32,
    mapping: Mapping,
) -> (Tensor, Vec<f32>) {
    let charges = seismic::Charges::tally(device);
    let d = query.k;
    let element = query.repr.resident(device);
    let kernel = declared::prepared(
        device,
        &attention_project::native_entry_with(attention_project::Elements {
            NW: Element::bf16(),
            QW: element,
            GW: element,
            KW: element,
            VW: element,
            IQW: element,
            IKW: element,
            A: act.element(),
            Y: act.element(),
            IY: act.element(),
        }),
        &attention_project_specialization_on(
            device,
            &[
                ("D", d),
                ("Q", query.rows),
                ("GR", 0),
                ("K", key.map_or(0, |key| key.rows)),
                ("V", 0),
                ("IQ", 0),
                ("IK", 0),
            ],
            mapping,
        ),
    )
    .unwrap();
    let empty = Tensor::from_host(&charges, element, &[0, d as u64], &[]).unwrap();
    let key_weight = key.map_or_else(|| empty.clone(), |key| key.tensor(device));
    let out = kernel
        .call(&charges, attention_project::Args {
            hidden,
            input_norm: &bf16_norm(device, norm),
            query_weight: &query.tensor(device),
            gate_weight: &empty,
            key_weight: &key_weight,
            value_weight: &empty,
            indexer_query_weight: &empty,
            indexer_key_weight: &empty,
            epsilon,
            project_mode: 0,
            query_scale: &no_scale(device),
            gate_scale: &no_scale(device),
            key_scale: &no_scale(device),
            value_scale: &no_scale(device),
            query_bound: &absent_bound(device),
            gate_bound: &absent_bound(device),
            key_bound: &absent_bound(device),
            value_bound: &absent_bound(device),
            indexer_query_bound: &absent_bound(device),
            indexer_key_bound: &absent_bound(device),
            rht: &no_rht(device),
        })
        .unwrap();
    (out.r0, read_act(act, &out.r2))
}

/// One normed projection's host reference over `rows` rows of `x`
/// (`[rows, weight.k]`): each row's RMS under `norm` rounded to the
/// activation, then its F32 dot with each of the weight's periodic rows,
/// rounded; with each output's bound on `backend` (its form's and the
/// normed row's rounding flips).
fn normed_projection_reference(
    backend: BackendName,
    act: Act,
    x: &[f32],
    rows: usize,
    norm: &[f32],
    epsilon: f32,
    weight: &Weight,
) -> (Vec<f32>, Vec<f64>) {
    let k = weight.k;
    let form = weight.form(backend, act, rows);
    let (mut expected, mut bound) = (Vec::new(), Vec::new());
    for r in 0..rows {
        let (normed, slack) = rms_row(backend, act, &x[r * k..(r + 1) * k], norm, epsilon);
        let (normed, slack) = weight.operand_rows_with_slack(&normed, &slack);
        let period = (0..weight.rows.min(PERIOD))
            .map(|n| {
                let (acc, products) = dot(&normed, weight.row(n));
                let value = act.round(acc);
                (value, form.rounded(&products, act.float(), value) + slack_dot(&slack, weight.row(n)))
            })
            .collect::<Vec<_>>();
        for n in 0..weight.rows {
            let (value, within) = period[n % PERIOD];
            expected.push(value);
            bound.push(within);
        }
    }
    (expected, bound)
}

/// The devices whose `project_rows` natives take these groups: CUDA's takes
/// only groups of N % 16 == 0 (its grouped tests are `cuda_projection.rs`'s).
fn grouped_devices() -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|device| matches!(device.backend(), BackendName::Cpu | BackendName::Metal | BackendName::Vulkan))
        .collect()
}

/// `project_rows` over a `groups`-group weight at its default
/// specialization (activation rows in, F32 rows out, no scale or bound),
/// with Metal's GEMM past 64 rows and Vulkan's past 8 split `split` ways,
/// and Metal's TALL form `tall` where given.
fn grouped_project_rows_native(
    device: &Device,
    act: Act,
    weight: &Weight,
    groups: usize,
    source: &[f32],
    split: u64,
    tall: Option<u64>,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let (k, n) = (weight.k, weight.rows / groups);
    let rows = source.len() / (groups * k);
    let elements = || project_rows::Elements {
        A: act.element(),
        W: weight.repr.resident(device),
        Y: Element::f32(),
    };
    let implementation = seismic::generated::native_offered::<project_rows::Entry>(
        device,
        project_rows::native_entry_with(elements()).elements(),
    )
    .unwrap()
    .unwrap();
    let statics = [("G", groups), ("K", k), ("N", n), ("WS", 0), ("WB", 0), ("RHT", 0)]
        .into_iter()
        .filter(|(name, _)| implementation.implementation().statics.iter().any(|declared| declared == name))
        .fold(NativeSpecialization::new(), |spec, (name, value)| spec.with_static(name, value as u64));
    let statics = match device.backend() {
        BackendName::Metal | BackendName::Vulkan => statics.with_param("SPLIT", split),
        _ => statics,
    };
    let statics = match tall {
        Some(tall) => statics.with_param("TALL", tall),
        None => statics,
    };
    // Exact reference form (`INT8 = 0`, `PACK = 0`) matching `Form::projection`'s
    // exact-operand bound; CPU's default specialization enables `INT8 = 1`
    // (quantized activations) for `Bf16` weights.
    let specialization = implementation
        .reference_specialization(&statics)
        .unwrap_or_else(|error| panic!("{:?} grouped reference: {error:?}", device.backend()));
    let kernel = declared::prepared(device, &project_rows::native_entry_with(elements()), &specialization).unwrap();
    let out = kernel
        .call(&charges, project_rows::Args {
            source: &act_tensor(device, act, &[rows, groups * k], source),
            weight: &weight.tensor(device),
            weight_scale: &no_scale(device),
            weight_bound: &absent_bound(device),
            rht: &no_rht(device),
        })
        .unwrap()
        .value;
    read_f32(&out)
}

/// The independent host reference of a grouped projection: output column
/// g * N + j of row r is the ordered F32 dot of the row's run g (columns
/// g * K ..) with weight row g * N + j, under the bound of `form`.
fn grouped_reference(weight: &Weight, groups: usize, source: &[f32], form: Form) -> (Vec<f32>, Vec<f64>) {
    let (k, n) = (weight.k, weight.rows / groups);
    let mut expected = Vec::new();
    let mut bound = Vec::new();
    for run in source.chunks_exact(k).map(|run| weight.operand_rows(run)) {
        let group = expected.len() / n % groups;
        for j in 0..n {
            let (acc, products) = dot(&run, weight.row(group * n + j));
            expected.push(acc);
            bound.push(form.sums(&products));
        }
    }
    (expected, bound)
}

/// DeepSeek V4.1 Flash's low-rank query (hidden 5120, rank 1280, 64 heads
/// of 512, `norm_eps` 1e-20) composed of the existing entries as the
/// attention graph composes it: `attention_project` with `wq_a` as the
/// query and `wkv` as the key over the normed input, `widen_rows` of its
/// `qr` rows, and `attention_project` normalizing them by `q_norm` and
/// projecting them through `wq_b`. Each stage equals its F32 host reference
/// (`qr` from the input, the query from the device's `qr`), and the
/// widening is exact, for decode, verify and prefill rows on every device,
/// with BF16 and mxfp8g32 weights.
#[test]
fn low_rank_query_at_deepseek_v41_shapes_matches_the_host_reference() {
    const HIDDEN: usize = 5120;
    const RANK: usize = 1280;
    const QUERY: usize = 64 * 512;
    const KEY: usize = 512;
    const EPSILON: f32 = 1e-20;
    let act = Act::Bf16;
    let input_norm = norm_values(HIDDEN, 91);
    let query_norm = norm_values(RANK, 92);
    for repr in [Repr::Bf16, Repr::Gguf(Format::F8_E4M3)] {
        let down = periodic_weight(repr, RANK, HIDDEN, 93);
        let key = periodic_weight(repr, KEY, HIDDEN, 94);
        let up = periodic_weight(repr, QUERY, RANK, 95);
        for rows in [1usize, 17, 128] {
            let mut rng = Rng::new(rows as u64 + 96);
            let x = (0..rows * HIDDEN)
                .map(|_| rng.symmetric() * 2.0)
                .collect::<Vec<_>>();
            for device in devices() {
                let charges = seismic::Charges::tally(&device);
                let (qr_expected, qr_bound) =
                    normed_projection_reference(device.backend(), act, &x, rows, &input_norm, EPSILON, &down);
                let (key_expected, key_bound) =
                    normed_projection_reference(device.backend(), act, &x, rows, &input_norm, EPSILON, &key);
                let label = format!("{} M {rows} on {:?}", repr.name(), device.backend());
                let hidden = f32_tensor(&device, &[rows, HIDDEN], &x);
                let (qr, keys) = query_key_project(
                    &device, act, &hidden, &input_norm, &down, Some(&key), EPSILON, MAPPINGS[0],
                );
                let qr_values = read_act(act, &qr);
                assert_within(&format!("qr {label}"), &qr_values, &qr_expected, &qr_bound);
                assert_within(&format!("key {label}"), &keys, &key_expected, &key_bound);
                // The widening's declared statics at the qr rows' extents,
                // its parameters at their defaults.
                let implementation = widen_rows::native_implementation(&device)
                    .unwrap()
                    .expect("widen_rows has a native implementation on every device");
                let extents = [("M", rows as u64), ("D", RANK as u64)];
                let fixed = implementation.statics.iter().fold(
                    NativeSpecialization::new(),
                    |fixed, name| {
                        let (_, extent) = extents
                            .iter()
                            .find(|(extent, _)| extent == name)
                            .unwrap_or_else(|| panic!("widen_rows static {name} has no extent"));
                        fixed.with_static(name.clone(), *extent)
                    },
                );
                let widen = declared::prepared(
                    &device,
                    &widen_rows::native_entry_with(widen_rows::Elements { A: act.element() }),
                    &implementation.default_specialization(&fixed).unwrap(),
                )
                .unwrap();
                let widened = widen.call(&charges, widen_rows::Args { rows: &qr }).unwrap().value;
                assert_eq!(read_f32(&widened), qr_values, "widened qr {label}");
                let (query, _) = query_key_project(
                    &device, act, &widened, &query_norm, &up, None, EPSILON, MAPPINGS[0],
                );
                let (expected, bound) = normed_projection_reference(
                    device.backend(), act, &qr_values, rows, &query_norm, EPSILON, &up,
                );
                assert_within(&format!("query {label}"), &read_act(act, &query), &expected, &bound);
            }
        }
    }
}

/// A grouped `project_rows` (three groups of 40 weight rows over 256
/// columns each) equals the per-group host products in the GEMV, small GEMM
/// and split GEMM row classes on the devices whose natives take groups, and
/// its portable body (which has no row classes, so one multi-row count
/// decides it) equals them too.
#[test]
fn grouped_project_rows_matches_its_portable_body_and_the_per_group_products() {
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (groups, n, k) = (3usize, 40usize, 256usize);
    for repr in [Repr::Bf16, Repr::Gguf(Format::F8_E4M3)] {
        let weight = weight(repr, groups * n, k, 91, 1.0);
        for rows in [1usize, 3, 7, 20, 70] {
            let mut rng = Rng::new(rows as u64 + 90);
            let source = (0..rows * groups * k)
                .map(|_| act.round(rng.symmetric()))
                .collect::<Vec<_>>();
            let (expected, bound) = grouped_reference(&weight, groups, &source, Form::F32);
            if rows == 3 {
                let outcome = interpret(
                    &module,
                    "project_rows",
                    &[
                        ("A", registry::dense(DType::BF16)),
                        ("W", repr.storage()),
                        ("Y", registry::dense(DType::F32)),
                    ],
                    vec![
                        activations(act, &[rows, groups * k], &source),
                        Input::Data(weight.oracle()),
                        floats(&[0], &[]),
                        floats(&[0], &[]),
                        ints(&[0, 0], &[]),
                    ],
                );
                let oracle = result(&outcome, 0);
                assert_within(&format!("grouped portable body {repr:?} M {rows}"), &oracle, &expected, &bound);
            }
            for device in grouped_devices() {
                let (expected, bound) = grouped_reference(
                    &weight, groups, &source, weight.form(device.backend(), act, rows),
                );
                // Each split of the GEMM (Metal's and Vulkan's SPLIT; the
                // CPU native has none).
                let splits: &[u64] = match device.backend() {
                    BackendName::Cpu => &[1],
                    _ => &[1, 2, 4],
                };
                for &split in splits {
                    let native = grouped_project_rows_native(&device, act, &weight, groups, &source, split, None);
                    assert_within(
                        &format!(
                            "grouped project_rows {repr:?} M {rows} split {split} on {:?}",
                            device.backend()
                        ),
                        &native,
                        &expected,
                        &bound,
                    );
                }
                // Also verify CPU's default specialization (`INT8 = 1` where
                // admitted, exercising Q8 / AMX-BF16 / AMX-INT8 grouped paths).
                if device.backend() == BackendName::Cpu {
                    let charges = seismic::Charges::tally(&device);
                    let elements = || project_rows::Elements {
                        A: act.element(),
                        W: weight.repr.resident(&device),
                        Y: Element::f32(),
                    };
                    let implementation = seismic::generated::native_offered::<project_rows::Entry>(
                        &device,
                        project_rows::native_entry_with(elements()).elements(),
                    )
                    .unwrap()
                    .unwrap();
                    let statics = [("G", groups), ("K", k), ("N", n), ("WS", 0), ("WB", 0), ("RHT", 0)]
                        .into_iter()
                        .filter(|(name, _)| implementation.implementation().statics.iter().any(|declared| declared == name))
                        .fold(NativeSpecialization::new(), |spec, (name, value)| spec.with_static(name, value as u64));
                    let default_spec = implementation
                        .default_specialization(&statics)
                        .expect("CPU grouped default");
                    let out = declared::prepared(&device, &project_rows::native_entry_with(elements()), &default_spec)
                        .unwrap()
                        .call(&charges, project_rows::Args {
                            source: &act_tensor(&device, act, &[rows, groups * k], &source),
                            weight: &weight.tensor(&device),
                            weight_scale: &no_scale(&device),
                            weight_bound: &absent_bound(&device),
                            rht: &no_rht(&device),
                        })
                        .unwrap()
                        .value;
                    let approx = read_f32(&out);
                    let err_sq: f32 = expected.iter().zip(&approx).map(|(a, b)| (a - b).powi(2)).sum();
                    let ref_sq: f32 = expected.iter().map(|v| v.powi(2)).sum();
                    assert!(
                        err_sq <= 0.05f32.powi(2) * ref_sq,
                        "grouped project_rows default {repr:?} M {rows} on Cpu relative error {}",
                        (err_sq / ref_sq).sqrt()
                    );
                }
            }
        }
    }
}

/// Metal's grouped `project_rows` past 64 rows on the tall GEMM equals its
/// staged tiles bit for bit (they sum each output in the same K order),
/// where a group's addressing could break it: three groups of 40 weight rows
/// (a partial 32-row tall tile) over 256 columns at 70 rows (a partial
/// 64-row fragment tile), so each group's relaid rows and outputs lie at
/// its own offsets.
#[test]
fn metal_grouped_tall_project_rows_equals_its_staged_tiles() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let (groups, n, k, rows) = (3usize, 40usize, 256usize, 70usize);
    for repr in [Repr::Bf16, Repr::Gguf(Format::F8_E4M3)] {
        let weight = weight(repr, groups * n, k, 91, 1.0);
        let mut rng = Rng::new(170);
        let source = (0..rows * groups * k)
            .map(|_| act.round(rng.symmetric()))
            .collect::<Vec<_>>();
        let tiled = |tall| grouped_project_rows_native(&device, act, &weight, groups, &source, 1, Some(tall));
        let (tall, staged) = (tiled(1), tiled(0));
        assert!(
            tall.iter().zip(&staged).all(|(a, b)| a.to_bits() == b.to_bits()),
            "grouped project_rows {repr:?} M {rows}: the tall GEMM differs from the staged tiles"
        );
    }
}

/// DeepSeek V4.1 Flash's grouped attention output `wo_a` (8 groups, each
/// `[1024, 4096]`, over a `[rows, 32768]` input) projects a decode row and a
/// 17-row prefill within the bound of its form against the per-group F32 host
/// products, over F8_E4M3 under its grid (mxfp8g32) and BF16. The weight is
/// periodic (`periodic_weight`): N = 1024 is no multiple of the period, so
/// every group's block differs. Only the GPU devices run this shape: the
/// CPU native and the portable body are checked at the small grouped shape.
#[test]
fn grouped_projection_at_deepseek_v41_wo_a_matches_the_per_group_products() {
    let act = Act::Bf16;
    let (groups, n, k) = (8usize, 1024usize, 4096usize);
    let devices = grouped_devices()
        .into_iter()
        .filter(|device| device.backend() != BackendName::Cpu)
        .collect::<Vec<_>>();
    if devices.is_empty() {
        return;
    }
    for (repr, seed) in [(Repr::Gguf(Format::F8_E4M3), 93), (Repr::Bf16, 94)] {
        let weight = periodic_weight(repr, groups * n, k, seed);
        for rows in [1usize, 17] {
            let mut rng = Rng::new(seed + rows as u64);
            let source = (0..rows * groups * k)
                .map(|_| act.round(rng.symmetric()))
                .collect::<Vec<_>>();
            for device in &devices {
                let (expected, bound) = grouped_reference(
                    &weight, groups, &source, weight.form(device.backend(), act, rows),
                );
                let native = grouped_project_rows_native(device, act, &weight, groups, &source, 1, None);
                assert_within(
                    &format!("wo_a {repr:?} M {rows} on {:?}", device.backend()),
                    &native,
                    &expected,
                    &bound,
                );
            }
        }
    }
}

/// Matrix column gathering preserves the rounded projection, convolution,
/// and every window bank for partial fragments and taped, split slots.
#[test]
fn metal_convolved_matrix_columns_match_host() {
    use magnitude_kernels::gated_delta_project_convolved;
    use seismic::SlabRegion;
    let launch = common::metal_launch::<gated_delta_project_convolved::Entry>;
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let (h, nk, nv, w, c, banks, tape) =
        (512usize, 1usize, 2usize, 33usize, 4usize, 5usize, 3usize);
    let channels = (2 * nk + nv) * w;
    let segment_rows = [channels, nv * w, nv, nv];
    let total: usize = segment_rows.iter().sum();
    let norm = norm_values(h, 73);
    let window_rows = c - 1 + tape;
    let initial = uniform_values(banks * window_rows * channels, 74, 0.5)
        .into_iter()
        .map(|v| act.round(v))
        .collect::<Vec<_>>();
    let convolution = uniform_values(channels * c, 75, 0.25);
    for (q, z) in [
        (Repr::Q4k, Repr::Q6k),
        (Repr::Q5k, Repr::Q4k),
        (Repr::Q6k, Repr::Q5k),
        (Repr::Q8, Repr::Bf16),
    ] {
        let reprs = [q, z, Repr::Q8, Repr::Q8];
        let weights = (0..4)
            .map(|i| weight(reprs[i], segment_rows[i], h, 76 + i as u64, 1.0))
            .collect::<Vec<_>>();
        let tensors = weights
            .iter()
            .map(|v| v.tensor(&device))
            .collect::<Vec<_>>();
        for rows in [VERIFY_ROWS as usize + 1, 16] {
            let hidden = uniform_values(rows * h, rows as u64, 1.0);
            let (expected, bound) = {
                let mut expected = Vec::new();
                let mut bound = Vec::new();
                for row in hidden.chunks_exact(h) {
                    let (x, slack) = rms_row(device.backend(), act, row, &norm, 1e-6);
                    for wt in &weights {
                        let x = wt.operand_rows(&x);
                        for n in 0..wt.rows {
                            let (acc, products) = dot(&x, wt.row(n));
                            let value = act.round(acc);
                            expected.push(value);
                            bound.push(
                                wt.form(device.backend(), act, rows).rounded(&products, act.float(), value)
                                    + slack_dot(&slack, wt.row(n)),
                            );
                        }
                    }
                }
                (expected, bound)
            };
            // (lo, count, stop, source bank, source tape, target bank).
            // The final row is padding and must publish a zero convolution.
            let slots = [
                (0usize, 2usize, 1usize, 1usize, 2usize, 3usize),
                (2, rows - 3, rows - 5, 2, 1, 4),
            ];
            let segments = i32_tensor(
                &device,
                &[3, 2],
                &[0, 2, 2, (rows - 1) as i32, rows as i32, rows as i32],
            );
            let stop = i32_tensor(&device, &[2], &[1, (rows - 5) as i32]);
            let previous = i32_tensor(&device, &[2], &[1, 2]);
            let previous_tape = i32_tensor(&device, &[2], &[2, 1]);
            let following = i32_tensor(&device, &[2], &[3, 4]);
            for parts in [1u64, 2, 4] {
                let slabs = crate::common::slab_tensor(
                    &device,
                    2,
                    banks as u64,
                    &vec![SlabRegion {
                        element: act.element(),
                        row_shape: vec![window_rows as u64, channels as u64],
                    }]);
                for slab in 0..banks.div_ceil(2) {
                    slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
                    let start = slab * 2;
                    let count = 2.min(banks - start);
                    slabs
                        .region_rows(0, start as u64, count as u64)
                        .unwrap()
                        .write_from_host(&act.bytes(
                            &initial[start * window_rows * channels
                                ..(start + count) * window_rows * channels],
                        ))
                        .unwrap();
                }
                let mut window = slabs.logical_region(0).unwrap();
                let mut spec = formed(
                    &device,
                    statics_on(
                        &device,
                        &[("H", h), ("NK", nk), ("NV", nv), ("W", w), ("C", c), ("QS", 0), ("ZS", 0), ("RHT", 0), ("RHT_MASK", 0)],
                    ),
                    h,
                )
                .with_param("LANES", 16)
                .with_param("TILED", 0)
                .with_launch_param(launch("batch"), "BATCH_SIMDGROUPS", 8)
                .with_launch_param(launch("batch"), "BATCH_ROWS", 2)
                .with_launch_param(launch("batch"), "BATCH_PARTS", parts);
                for gemv in ["gemv", "gemv_rows", "gemv_pair"] {
                    spec = spec
                        .with_launch_param(launch(gemv), "SIMDGROUPS", 8)
                        .with_launch_param(launch(gemv), "ROWS", 2);
                }
                let spec = with_matrix::<gated_delta_project_convolved::Entry>(
                    &device,
                    spec,
                    &[
                        ("NW", act.element()),
                        ("QW", reprs[0].resident(&device)),
                        ("GW", reprs[1].resident(&device)),
                        ("AW", reprs[2].resident(&device)),
                        ("BW", reprs[3].resident(&device)),
                        ("A", act.element()),
                    ],
                );
                let output = declared::prepared(
                    &device,
                    &gated_delta_project_convolved::native_entry_with(gated_delta_project_convolved::Elements {
                        NW: act.element(),
                        QW: reprs[0].resident(&device),
                        GW: reprs[1].resident(&device),
                        AW: reprs[2].resident(&device),
                        BW: reprs[3].resident(&device),
                        A: act.element(),
                    }),
                    &spec,
                )
                .unwrap()
                .call(&charges, gated_delta_project_convolved::Args {
                    hidden: &f32_tensor(&device, &[rows, h], &hidden),
                    input_norm: &bf16_norm(&device, &norm),
                    qkv_weight: &tensors[0],
                    gate_weight: &tensors[1],
                    alpha_weight: &tensors[2],
                    beta_weight: &tensors[3],
                    convolution: &f32_tensor(&device, &[channels, c], &convolution),
                    segments: &segments,
                    stop: &stop,
                    previous_bank: &previous,
                    previous_tape: &previous_tape,
                    following_bank: &following,
                    window: &mut window,
                    epsilon: 1e-6,
                    qkv_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    rht: &no_rht_masked(&device),
                    slab_banks: 2,
                })
                .unwrap();
                let projection = read_act(act, &output.r0);
                let label = format!("convolved {q:?}/{z:?} M{rows} parts{parts}");
                assert_within(&label, &projection, &expected, &bound);
                let mut expected_window = initial.clone();
                let mut expected_convolved = vec![0.0f32; rows * channels];
                for (lo, count, stop, source, taped, target) in slots {
                    for local in 0..count {
                        for n in 0..channels {
                            let mut sum = 0.0f32;
                            for tap in 0..c {
                                let position = local as isize + tap as isize - (c - 1) as isize;
                                let input = if position < 0 {
                                    initial[(source * window_rows + (taped + c - 1)
                                        - position.unsigned_abs())
                                        * channels
                                        + n]
                                } else {
                                    projection[(lo + position as usize) * total + n]
                                };
                                sum = convolution[n * c + tap].mul_add(input, sum);
                            }
                            expected_convolved[(lo + local) * channels + n] =
                                sum / (1.0 + (-sum).exp());
                        }
                    }
                    for kept in 0..c - 1 + count - stop {
                        let position = stop as isize + kept as isize - (c - 1) as isize;
                        for n in 0..channels {
                            expected_window[(target * window_rows + kept) * channels + n] =
                                if position < 0 {
                                    initial[(source * window_rows + taped + c
                                        - 1
                                        - position.unsigned_abs())
                                        * channels
                                        + n]
                                } else {
                                    projection[(lo + position as usize) * total + n]
                                };
                        }
                    }
                }
                assert_eq!(
                    read_act(act, &window),
                    expected_window,
                    "{label}: all window banks"
                );
                // Same F32 tap chain; allow the host/Metal exponential's final rounding.
                let convolution_bound = expected_convolved
                    .iter()
                    .map(|v| 2e-6 * f64::from(v.abs()) + 1e-7)
                    .collect::<Vec<_>>();
                assert_within(
                    &format!("{label}: convolution"),
                    &read_f32(&output.r1),
                    &expected_convolved,
                    &convolution_bound,
                );
            }
        }
    }
}

#[test]
fn metal_absent_query_projection_preserves_key_value() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (d, q, kv) = (256usize, 256usize, 64usize);
    for rows in [1usize, 2, 7, 128] {
        let mut rng = Rng::new(776);
        let values = (0..rows * d).map(|_| rng.symmetric()).collect::<Vec<_>>();
        let hidden = f32_tensor(&device, &[rows, d], &values);
        let norm = bf16_norm(&device, &norm_values(d, 13));
        let query = weight(Repr::Bf16, q, d, 777, 1.0).tensor(&device);
        let key = weight(Repr::Bf16, kv, d, 778, 1.0).tensor(&device);
        let value = weight(Repr::Bf16, kv, d, 779, 1.0).tensor(&device);
        let empty = query.slice_leading(0, 0).unwrap();
        let run = |absent: bool| {
            let spec = attention_project_specialization_on(
                &device,
                &[
                    ("D", d),
                    ("Q", if absent { 0 } else { q }),
                    ("GR", 0),
                    ("K", kv),
                    ("V", kv),
                    ("IQ", 0),
                    ("IK", 0),
                ],
                gemm_mapping(64, 64, 1),
            );
            let kernel = declared::prepared(
                &device,
                &attention_project::native_entry_with(attention_project::Elements {
                    NW: Element::bf16(),
                    QW: Element::bf16(),
                    GW: Element::bf16(),
                    KW: Element::bf16(),
                    VW: Element::bf16(),
                    IQW: Element::bf16(),
                    IKW: Element::bf16(),
                    A: Element::bf16(),
                    Y: Element::bf16(),
                    IY: Element::bf16(),
                }),
                &spec,
            )
            .unwrap();
            let out = kernel
                .call(&charges, attention_project::Args {
                    hidden: &hidden,
                    input_norm: &norm,
                    query_weight: if absent { &empty } else { &query },
                    gate_weight: &empty,
                    key_weight: &key,
                    value_weight: &value,
                    indexer_query_weight: &empty,
                    indexer_key_weight: &empty,
                    epsilon: 1e-6,
                    project_mode: if absent { 0 } else { 1 },
                    query_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    key_scale: &no_scale(&device),
                    value_scale: &no_scale(&device),
                    query_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    key_bound: &absent_bound(&device),
                    value_bound: &absent_bound(&device),
                    indexer_query_bound: &absent_bound(&device),
                    indexer_key_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap();
            (
                out.r2.read_to_host().unwrap(),
                out.r3.read_to_host().unwrap(),
            )
        };
        let full = run(false);
        let absent = run(true);
        assert_eq!(full, absent, "K/V changed at {rows} rows");
    }
}

#[test]
fn metal_attention_output_matrix_matches_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (d, q, w) = (131usize, 4usize, 128usize);
    let k = q * w;
    for act in [Act::Bf16, Act::F16] {
        for repr in [Repr::Q4k, Repr::Q5k, Repr::Q6k, Repr::Q8] {
            let weights = weight(repr, d, k, 714, 1.0);
            for rows in [VERIFY_ROWS as usize + 1, 16] {
                let hidden = uniform_values(rows * d, 715, 1.0);
                let gated = uniform_values(rows * k, 716, 1.0)
                    .into_iter()
                    .map(|v| act.round(v))
                    .collect::<Vec<_>>();
                let (expected, bound) = {
                    let form = weights.form(device.backend(), act, rows);
                    let mut expected = Vec::new();
                    let mut bound = Vec::new();
                    for r in 0..rows {
                        for n in 0..d {
                            let (acc, products) = dot(&weights.operand_rows(&gated[r * k..(r + 1) * k]), weights.row(n));
                            let (projected, value) = residual_output(act, acc, hidden[r * d + n]);
                            expected.push(value);
                            bound.push(Float::F32.rounded(form.rounded(&products, act.float(), projected), value));
                        }
                    }
                    (expected, bound)
                };
                for parts in [1, 2, 4] {
                    let mapping = Mapping {
                        batch_parts: parts,
                        ..gemm_mapping(64, 64, 1)
                    };
                    let kernel = declared::prepared(
                        &device,
                        &attention_output::native_entry_with(attention_output::Elements {
                            A: act.element(),
                            OW: repr.resident(&device),
                        }),
                        &with_matrix::<attention_output::Entry>(
                            &device,
                            attention_output_specialization_on(&device, &[("D", d), ("Q", q), ("W", w)], mapping),
                            &[("A", act.element()), ("OW", repr.resident(&device))],
                        ),
                    )
                    .unwrap();
                    let output = kernel
                        .call(&charges, attention_output::Args {
                            hidden: &f32_tensor(&device, &[rows, d], &hidden),
                            inject: &no_inject(&device, rows as u64),
                            gated: &act_tensor(&device, act, &[rows, q, w], &gated),
                            output_weight: &weights.tensor(&device),
                            unrounded: 0,
                            output_scale: &no_scale(&device),
                            output_bound: &absent_bound(&device),
                            rht: &no_rht(&device),
                        })
                        .unwrap()
                        .value;
                    assert_within(
                        &format!("attention output {act:?} {repr:?} M{rows} parts{parts}"),
                        &read_f32(&output),
                        &expected,
                        &bound,
                    );
                }
            }
        }
    }
}

/// Q4 verification: exact integer code operands, partial weight fragments,
/// gathered RMS inputs, both activation fragments, and split-K reduction.
#[test]
fn metal_q4_verify_rows_match_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
    else {
        return;
    };
    let act = Act::Bf16;
    let (h, f) = (2560, 131);
    let gate = weight(Repr::gguf(Encoding::Q4_0), f, h, 61, 1.0);
    let up = weight(Repr::gguf(Encoding::Q4_0), f, h, 62, 1.0);
    let norm = norm_values(h, 63);
    for rows in [2, VERIFY_ROWS as usize + 1, 13, 16] {
        let source = uniform_values(rows * h, rows as u64, 1.0)
            .into_iter()
            .map(|x| act.round(x))
            .collect::<Vec<_>>();
        let out_rows = (0..rows as i32).rev().collect::<Vec<_>>();
        let (expected, bounds) = dense_expand_reference(
            device.backend(), act, &gate, &up, &source, &norm, &out_rows, 1e-6, f32::INFINITY,
        );
        for parts in [1, 4] {
            let mapping = Mapping {
                batch_parts: parts,
                ..gemm_mapping(64, 64, 1)
            };
            let actual = dense_expand_native(
                &device, act, &gate, &up, &source, rows, &norm, &out_rows, 1e-6, mapping,
            );
            assert_within("Q4 paired verify", &actual, &expected, &bounds);
            let actual = project_rows_native(&device, act, &gate, &source, mapping, None);
            let (expected, bounds) = {
                let form = gate.form(device.backend(), act, rows);
                let mut expected = Vec::new();
                let mut bounds = Vec::new();
                for m in 0..rows {
                    for n in 0..f {
                        let (sum, products) = dot(&gate.operand_rows(&source[m * h..(m + 1) * h]), gate.row(n));
                        expected.push(sum);
                        bounds.push(form.sums(&products));
                    }
                }
                (expected, bounds)
            };
            assert_within("Q4 plain verify", &actual, &expected, &bounds);
            // Changing a peer row cannot change this row's result.
            let mut changed = source.clone();
            changed[h..2 * h].fill(0.0);
            let peer = project_rows_native(&device, act, &gate, &changed, mapping, None);
            assert_eq!(&actual[..f], &peer[..f]);
        }
    }
}


/// Identity weights isolate the RMS prologue: each dot product has one
/// nonzero term, so accumulation reassociation cannot explain a difference.
#[test]
fn metal_normalize_prepass_matches_small_row_tree() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let h = 3840usize;
    let mut identity = Weight {
        repr: Repr::Bf16,
        rows: h,
        k: h,
        bytes: vec![0; h * h * 2],
        values: vec![0.0; h * h],
    };
    for i in 0..h {
        identity.values[i * h + i] = 1.0;
        identity.bytes[(i * h + i) * 2..(i * h + i) * 2 + 2]
            .copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    let norm = vec![1.0; h];
    // Rows cycling the four probes: the GEMV projects the first
    // `VERIFY_ROWS`, the staged batched pass one more.
    let gemv = VERIFY_ROWS as usize;
    let count = gemv + 1;
    let rows = (0..count as i32).collect::<Vec<_>>();
    let mut differences = 0;
    for seed in 1..=16 {
        let mut source = vec![0.001f32; count * h];
        for m in 0..count {
            let target = [1.00390625f64, 2.0078125, 3.0078125, 3.8671875][m % 4];
            let rest = 240.0f64 + (h - 256) as f64 * 0.001f64.powi(2);
            let probe = (target * target * (rest + h as f64 * 1e-6)
                / (h as f64 - 16.0 * target * target))
                .sqrt() as f32;
            for k in 0..256 {
                source[m * h + k] = 1.0;
            }
            for k in 0..16 {
                source[m * h + k] =
                    f32::from_bits(probe.to_bits().wrapping_add(seed as u32).wrapping_sub(8));
            }
        }
        let hidden = f32_tensor(&device, &[count, h], &source);
        let nt = bf16_norm(&device, &norm);
        let selected = i32_tensor(&device, &[gemv], &rows[..gemv]);
        let features = declared::prepared(
            &device,
            &readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: Element::bf16(),
                A: Element::bf16(),
            }),
            &formed(
                &device,
                NativeSpecialization::new().with_static("D", h as u64),
                h,
            ),
        )
        .unwrap()
        .call(&charges, readout_features_rows::Args {
            hidden: &one_part(&hidden),
            norm: &nt,
            out_rows: &selected,
            epsilon: 1e-6,
        })
        .unwrap()
        .value;
        let reference = declared::prepared(
            &device,
            &readout_head_rows::native_entry_with(readout_head_rows::Elements {
                NW: Element::bf16(),
                OW: Element::bf16(),
                A: Element::bf16(),
            }),
            &with_matrix::<readout_head_rows::Entry>(
                &device,
                readout_head_specialization_on(
                    &device,
                    &[("D", h), ("V", h), ("WS", 0)],
                    gemm_mapping(64, 64, 1),
                ),
                &[("NW", Element::bf16()), ("OW", Element::bf16()), ("A", Element::bf16())],
            ),
        )
        .unwrap()
        .call(&charges, readout_head_rows::Args {
            hidden: &hidden,
            norm: &nt,
            weight: &identity.tensor(&device),
            out_rows: &selected,
            epsilon: 1e-6,
            softcap: 0.0,
            weight_scale: &f32_tensor(&device, &[0], &[]),
            rht: &no_rht(&device),
        })
        .unwrap()
        .value;
        assert_eq!(
            read_act(Act::Bf16, &features),
            read_f32(&reference),
            "feature publication and scalar identity projection must normalize identically"
        );
        let scalar = dense_expand_native(
            &device,
            Act::Bf16,
            &identity,
            &identity,
            &source,
            count,
            &norm,
            &rows[..gemv],
            1e-6,
            gemm_mapping(64, 64, 1),
        );
        let staged = dense_expand_native(
            &device,
            Act::Bf16,
            &identity,
            &identity,
            &source,
            count,
            &norm,
            &rows,
            1e-6,
            gemm_mapping(64, 64, 1),
        );
        differences += scalar
            .iter()
            .zip(&staged[..gemv * h])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    assert_eq!(
        differences, 0,
        "identity projection must preserve each rounded RMS activation across the staging boundary"
    );
}

/// The inject port of a single residual stream: no columns.
fn no_inject(device: &seismic::Device, rows: u64) -> seismic::Tensor {
    seismic::Tensor::zeros(&seismic::Charges::tally(device), seismic::Element::f32(), &[rows, 0]).unwrap()
}

/// The time of `project_rows` on Metal at DeepSeek V4.1 Flash's prefill
/// `wo_a`: 8 groups of `[1024, 4096]` F8_E4M3 under its UE8M0 grid
/// (mxfp8g32) over a 2048-token prompt's `[2048, 32768]` BF16 rows, in the
/// tall GEMM (TALL 1: relayout, then 128 x 32 tiles) and the staged tiles
/// (TALL 0: 64 x 64). Each configuration is timed as the default of its own
/// survey with every parameter fixed, so the survey's domain is that one
/// configuration. It prints the median device seconds a call and the rate
/// of its arithmetic (2 · 2048 · 8 · 1024 · 4096 FLOP).
#[test]
#[ignore = "times project_rows at V4.1's prefill wo_a on Metal; run it by name under a timed hold"]
fn mxfp8_grouped_project_rows_at_deepseek_v41_prefill_wo_a_times() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let (m, groups, n, k) = (2048usize, 8usize, 1024usize, 4096usize);
    let weight = periodic_weight(Repr::Gguf(Format::F8_E4M3), groups * n, k, 84);
    let mut rng = Rng::new(85);
    let source = (0..m * groups * k)
        .map(|_| act.round(rng.symmetric()))
        .collect::<Vec<_>>();
    let source = act_tensor(&device, act, &[m, groups * k], &source);
    let weight_tensor = weight.tensor(&device);
    let scale = no_scale(&device);
    let bound = absent_bound(&device);
    let rht = no_rht(&device);
    let elements = || project_rows::Elements {
        A: act.element(),
        W: weight.repr.resident(&device),
        Y: Element::f32(),
    };
    let entry = project_rows::native_entry_with(elements());
    let statics = [("G", groups), ("K", k), ("N", n), ("WS", 0), ("WB", 0), ("RHT", 0)]
        .into_iter()
        .fold(NativeSpecialization::new(), |spec, (name, value)| spec.with_static(name, value as u64));
    let fixed = [
        ("SPLIT", 1),
        ("PACK", 0),
        ("RESIDUE", 1),
        ("SIMDGROUPS", 16),
        ("ROWS", 1),
        ("LANES", 16),
        ("BATCH_SIMDGROUPS", 8),
        ("BATCH_ROWS", 2),
        ("BATCH_PARTS", 2),
        ("MATRIX_FROM", 9),
        ("TILE_M", 64),
        ("TILE_N", 64),
        ("TALL_M", 128),
        ("TALL_K", 64),
        ("STAGERS", 2),
        ("PACK_TOKENS", 4),
        ("WEIGHTS_AHEAD", 0),
    ]
    .into_iter()
    .fold(statics, |spec, (name, value)| spec.with_param(name, value));
    for (name, tall) in [("tall 128x32", 1u64), ("staged 64x64", 0)] {
        let configuration = fixed.clone().with_param("TALL", tall);
        if declared::declared_at(&device, &entry, &configuration).is_err() {
            println!("project_rows v41 wo_a m{m} {name}: inadmissible");
            continue;
        }
        let point = seismic::TuningPoint {
            label: "m2048".into(),
            weight: 1.0,
            class: None,
            cost: 1.0,
            workload: seismic::WorkloadRotation::All,
            rotation: vec![project_rows::Args {
                source: &source,
                weight: &weight_tensor,
                weight_scale: &scale,
                weight_bound: &bound,
                rht: &rht,
            }],
            initialize: None,
            written: Default::default(),
        };
        let result = project_rows::native_tune_with(
            &charges,
            elements(),
            &configuration,
            vec![point],
            seismic::NumericalRequirement::FidelityMargin {
                margin_bits: seismic::MARGIN_BITS,
                activation: Some(seismic::DType::BF16),
                weight_noise: None,
            },
            seismic::Strategy::Survey(seismic::SurveyPlan {
                samples: 15,
                min_sample_seconds: 0.001,
                domains: Default::default(),
            }),
        )
        .unwrap();
        let [record] = &result.configurations[..] else {
            panic!("{name}: a fixed configuration surveys itself alone");
        };
        let seismic::Outcome::Measured { points, .. } = &record.outcome else {
            panic!("{name}: the default is measured");
        };
        let median = points[0].median_seconds;
        let flops = (2 * m * groups * n * k) as f64;
        println!(
            "project_rows v41 wo_a m{m} {name}: {:.3} ms a call, {:.2} TFLOPS",
            median * 1e3,
            flops / median / 1e12
        );
    }
}

/// One timed `dense_output` call at H x F over `rows` activation rows of
/// `weight` (`format`), under `mapping`: the median device time of a call
/// over 15 samples, and what the compiler made of each launch (its registers
/// and local memory, where the driver reports them), or None where `mapping`
/// is not admitted.
fn time_dense_output(
    device: &Device,
    format: Format,
    weight: &Tensor,
    (h, f, rows): (usize, usize, usize),
    mapping: Mapping,
) -> Option<(f64, String)> {
    let repr = Repr::of(format);
    let act = Act::Bf16;
    let mut rng = Rng::new(rows as u64);
    let residual = f32_tensor(device, &[rows, h], &(0..rows * h).map(|_| rng.symmetric()).collect::<Vec<_>>());
    let product = act_tensor(
        device,
        act,
        &[rows, f],
        &(0..rows * f).map(|_| act.round(rng.symmetric())).collect::<Vec<_>>(),
    );
    let out_rows = i32_tensor(device, &[rows], &(0..rows as i32).collect::<Vec<_>>());
    let (scale, bound) = (f32_tensor(device, &[0], &[]), absent_bound(device));
    let elements = [("A", act.element()), ("DW", repr.resident(device))];
    let specialization = dense_output_specialization_on(device, &[("H", h), ("F", f)], mapping);
    let specialization = with_matrix::<dense_output::Entry>(device, specialization, &elements);
    if !seismic::generated::native_specialization_valid::<dense_output::Entry>(device, &specialization, &elements)
        .unwrap()
    {
        return None;
    }
    let inject = f32_tensor(device, &[rows, 0], &[]);
    let point = seismic::TuningPoint {
        label: format!("m{rows}"),
        weight: 1.0,
        class: None,
        cost: 1.0,
        workload: seismic::WorkloadRotation::All,
        rotation: vec![dense_output::Args {
            residual: &residual,
            inject: &inject,
            product: &product,
            down_weight: weight,
            out_rows: &out_rows,
            down_scale: &scale,
            down_bound: &bound,
        }],
        initialize: None,
        written: Default::default(),
    };
    let result = dense_output::native_tune_with(
        &seismic::Charges::tally(device),
        dense_output::Elements { A: act.element(), DW: repr.resident(device) },
        &specialization,
        vec![point],
        seismic::NumericalRequirement::FidelityMargin {
            margin_bits: seismic::MARGIN_BITS,
            activation: act.element().dtype(),
            weight_noise: repr.resident(device).relative_rounding_noise(),
        },
        seismic::Strategy::Survey(seismic::SurveyPlan {
            samples: 15,
            min_sample_seconds: 0.05,
            domains: Default::default(),
        }),
    )
    .unwrap();
    let (median, launches) = result
        .configurations
        .iter()
        .find_map(|record| match &record.outcome {
            seismic::Outcome::Measured { points, .. } => Some((points[0].median_seconds, &record.launches)),
            seismic::Outcome::Excluded(_) => None,
        })
        .expect("the fixed configuration is measured");
    let programs = launches
        .iter()
        .flatten()
        .map(|program| {
            program
                .statistics
                .iter()
                .filter(|statistic| {
                    ["register", "spill", "local", "scratch", "private"]
                        .iter()
                        .any(|word| statistic.name.to_lowercase().contains(word))
                })
                .map(|statistic| format!("{} {:?}", statistic.name, statistic.value))
                .collect::<Vec<_>>()
                .join(", ")
        })
        .collect::<Vec<_>>()
        .join(" | ");
    Some((median, programs))
}

/// A weight of `format` at H x F, its bytes alone (its host values, an
/// interpreted decode of 50M values, are no part of a timing); `uniform`
/// sets every code 0, so every grid lookup reads one table entry.
fn timing_weight(device: &Device, format: Format, (h, f): (usize, usize), uniform: bool) -> Tensor {
    let repr = Repr::of(format);
    let shape = [h as u64, f as u64];
    let external = format.external(&mut Rng::new(91), &shape, 2.0 / (f as f32).sqrt());
    let external = if uniform { vec![0; external.len()] } else { external };
    let bytes = repr.element().repack_host(format.source(), &shape, &external).unwrap();
    Tensor::from_host(&seismic::Charges::tally(device), repr.resident(device), &shape, &bytes).unwrap()
}

/// `dense_output` at Qwen3.5-9B's feed-forward down shape (H 4096, F 12288)
/// over a format of every decode class (the grid and codebook formats, the
/// direct linear, k-quant and odd-width ones, q4_K and F8_E4M3), at a decode row and
/// a 512-row prefill chunk, under the declaration's default GEMV and GEMM
/// configuration: the median device time of a call over 15 samples. The grid
/// formats are timed again over uniform weights (every code 0, so every
/// lookup reads one table entry): what time their lookups take. A shape
/// timing for before/after comparisons of the decoders.
#[test]
#[ignore = "timing at shape"]
fn dense_output_timing_at_shape() {
    let (h, f) = (4096usize, 12288usize);
    let formats = [
        Encoding::Q8_0,
        Encoding::Q4_0,
        Encoding::Q4_1,
        Encoding::Q2K,
        Encoding::Q6K,
        Encoding::Q1_0,
        Encoding::Tq2_0,
        Encoding::Iq1S,
        Encoding::Iq1M,
        Encoding::Iq2Xxs,
        Encoding::Iq2Xs,
        Encoding::Iq2S,
        Encoding::Iq3Xxs,
        Encoding::Iq3S,
        Encoding::Iq4Nl,
        Encoding::Iq4Xs,
        Encoding::Mxfp4,
        Encoding::Q4K,
    ]
    .map(Format::rounded)
    .into_iter()
    .chain([Format::F8_E4M3])
    .map(|format| (format, false))
    .chain([Encoding::Iq1S, Encoding::Iq2Xxs, Encoding::Iq3Xxs].map(|encoding| (Format::rounded(encoding), true)));
    for device in devices().into_iter().filter(|device| !is_cpu(device)) {
        let charges = seismic::Charges::tally(&device);
        for (format, uniform) in formats.clone() {
            let weight = timing_weight(&device, format, (h, f), uniform);
            for rows in [1usize, 512] {
                let (median, programs) =
                    time_dense_output(&device, format, &weight, (h, f, rows), gemm_mapping(64, 128, 1))
                        .expect("the default configuration is admitted");
                eprintln!(
                    "timing {:?} dense_output {format:?}{} H {h} F {f} M {rows}: {:.1} us per call, {:.0} G values/s, {:.2} TFLOPS [{programs}]",
                    device.backend(),
                    if uniform { " uniform" } else { "" },
                    1e6 * median,
                    (h * f) as f64 / median / 1e9,
                    2.0 * (h * f * rows) as f64 / median / 1e12
                );
            }
        }
    }
}

/// `dense_output`'s 512-row GEMM alone at the same shape, per admitted tile
/// (TM x TN of WM x WN sub-tiles), for a direct and a grid weight: the GEMM
/// core is the same for every format and only their B staging differs. A
/// timing for before/after comparisons and tile choices of the GEMM.
#[test]
#[ignore = "timing at shape"]
fn dense_output_gemm_timing_at_shape() {
    let (h, f, rows) = (4096usize, 12288usize, 512usize);
    for device in devices().into_iter().filter(|device| !is_cpu(device)) {
        for format in [Encoding::Q4_0, Encoding::Iq2Xxs].map(Format::rounded) {
            let weight = timing_weight(&device, format, (h, f), false);
            for (tile_m, tile_n) in [(64, 64), (64, 128), (128, 64), (128, 128)] {
                for (sub_m, sub_n) in [(32, 32), (32, 64), (64, 32), (64, 64)] {
                    if sub_m > tile_m || sub_n > tile_n {
                        continue;
                    }
                    let mapping = Mapping { sub_m, sub_n, ..gemm_mapping(tile_m, tile_n, 1) };
                    let Some((median, programs)) = time_dense_output(&device, format, &weight, (h, f, rows), mapping)
                    else {
                        continue;
                    };
                    eprintln!(
                        "timing {:?} dense_output {format:?} H {h} F {f} M {rows} tile {tile_m}x{tile_n}/{sub_m}x{sub_n}: {:.1} us per call, {:.2} TFLOPS [{programs}]",
                        device.backend(),
                        1e6 * median,
                        2.0 * (h * f * rows) as f64 / median / 1e12
                    );
                }
            }
        }
    }
}

/// 6-segment `attention_project` (Q | GR=0 | K | V | IQ(BF16) | IK(F32)) over
/// mixed quantized + dense BF16 weights at M = 1, 2, 12 matches the portable
/// body on every backend (Metal, CUDA, Vulkan, CPU).
#[test]
fn attention_project_six_segments_matches_portable_body() {
    let module = crate::common::kernels();
    let act = Act::Bf16;
    let (d, q, k, v, iq, ik) = (256usize, 128usize, 64usize, 64usize, 96usize, 32usize);
    let q_wt = weight(Repr::Q4k, q, d, 901, 1.0);
    let k_wt = weight(Repr::Q8, k, d, 902, 1.0);
    let v_wt = weight(Repr::Q8, v, d, 903, 1.0);
    let iq_wt = weight(Repr::Bf16, iq, d, 904, 1.0);
    let ik_wt = weight(Repr::Bf16, ik, d, 905, 1.0);
    let norm = norm_values(d, 906);
    let statics = [
        ("D", d),
        ("Q", q),
        ("GR", 0),
        ("K", k),
        ("V", v),
        ("IQ", iq),
        ("IK", ik),
    ];
    let host_matmul = |x: &[f32], rows: usize, wt: &Weight| -> Vec<f32> {
        let mut out = vec![0.0f32; rows * wt.rows];
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            for n in 0..wt.rows {
                let wr = &wt.values[n * d..(n + 1) * d];
                out[r * wt.rows + n] = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
            }
        }
        out
    };
    let check = |label: &str, backend: BackendName, rows: usize, got: &[f32], want: &[f32], tol: f64| {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let (rel, worst) = relative_difference(
            &want.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            &got.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        );
        assert!(
            rel <= tol,
            "{label} on {backend:?} M={rows}: rel={rel:.2e}, worst={worst:.2e}",
        );
    };
    let cases: Vec<(usize, Vec<f32>, [Vec<f32>; 5])> = [1usize, 2, 12]
        .into_iter()
        .map(|rows| {
            let mut rng = Rng::new(910 + rows as u64);
            let hidden: Vec<f32> = (0..rows * d).map(|_| rng.symmetric() * 2.0).collect();
            let mut normed = Vec::with_capacity(rows * d);
            for r in 0..rows {
                let (row, _) = rms_row(BackendName::Cpu, act, &hidden[r * d..(r + 1) * d], &norm, 1e-6);
                normed.extend(row);
            }
            let refs = [
                host_matmul(&normed, rows, &q_wt),
                host_matmul(&normed, rows, &k_wt),
                host_matmul(&normed, rows, &v_wt),
                host_matmul(&normed, rows, &iq_wt),
                host_matmul(&normed, rows, &ik_wt),
            ];
            (rows, hidden, refs)
        })
        .collect();
    // Verify the portable Seismic body against the host reference at M = 1.
    {
        let (rows, hidden, refs) = &cases[0];
        let portable = interpret(
            module,
            "attention_project",
            &[
                ("NW", registry::dense(DType::BF16)),
                ("QW", Repr::Q4k.storage()),
                ("GW", Repr::Q4k.storage()),
                ("KW", Repr::Q8.storage()),
                ("VW", Repr::Q8.storage()),
                ("IQW", registry::dense(DType::BF16)),
                ("IKW", registry::dense(DType::BF16)),
                ("A", registry::dense(DType::BF16)),
                ("Y", registry::dense(DType::BF16)),
                ("IY", registry::dense(DType::F32)),
            ],
            vec![
                floats(&[*rows, d], hidden),
                activations(Act::Bf16, &[d], &norm),
                Input::Data(q_wt.oracle()),
                Input::Data(weight(Repr::Q4k, 0, d, 0, 1.0).oracle()),
                Input::Data(k_wt.oracle()),
                Input::Data(v_wt.oracle()),
                Input::Data(iq_wt.oracle()),
                Input::Data(ik_wt.oracle()),
                Input::F32(1e-6),
                Input::I32(0),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                floats(&[0], &[]),
                ints(&[0, 0], &[]),
            ],
        );
        check("portable Q", BackendName::Cpu, *rows, &result(&portable, 0), &refs[0], 2e-2);
        check("portable K", BackendName::Cpu, *rows, &result(&portable, 2), &refs[1], 2e-2);
        check("portable V", BackendName::Cpu, *rows, &result(&portable, 3), &refs[2], 2e-2);
        check("portable IQ", BackendName::Cpu, *rows, &result(&portable, 4), &refs[3], 2e-2);
        check("portable IK(f32)", BackendName::Cpu, *rows, &result(&portable, 5), &refs[4], 1e-3);
    }
    let test_devices = seismic_native_tests::first_and_cpu(
        &[BackendName::Cuda, BackendName::Metal, BackendName::Vulkan],
        &[BackendName::Cuda, BackendName::Metal, BackendName::Vulkan, BackendName::Cpu],
    );
    for device in test_devices {
        let charges = seismic::Charges::tally(&device);
        let spec = if device.backend() == BackendName::Cuda {
            let mut s = NativeSpecialization::new();
            for &(name, value) in &statics {
                s = s.with_static(name, value as u64);
            }
            for &(name, value) in &[
                ("PT", 1u64),
                ("NM", d as u64),
                ("QS", 0),
                ("GS", 0),
                ("KS", 0),
                ("VS", 0),
                ("QB", 0),
                ("GB", 0),
                ("KB", 0),
                ("VB", 0),
                ("IQB", 0),
                ("IKB", 0),
                ("RHT", 0),
            ] {
                s = s.with_static(name, value);
            }
            s
        } else {
            attention_project_specialization_on(&device, &statics, gemm_mapping(64, 64, 1))
        };
        let kernel = declared::prepared(
            &device,
            &attention_project::native_entry_with(attention_project::Elements {
                NW: Element::bf16(),
                QW: Repr::Q4k.resident(&device),
                GW: Repr::Q4k.resident(&device),
                KW: Repr::Q8.resident(&device),
                VW: Repr::Q8.resident(&device),
                IQW: Element::bf16(),
                IKW: Element::bf16(),
                A: act.element(),
                Y: act.element(),
                IY: Element::f32(),
            }),
            &spec,
        )
        .unwrap();
        let q_t = q_wt.tensor(&device);
        let empty_q = q_t.slice_leading(0, 0).unwrap();
        let k_t = k_wt.tensor(&device);
        let v_t = v_wt.tensor(&device);
        let iq_t = iq_wt.tensor(&device);
        let ik_t = ik_wt.tensor(&device);
        let norm_t = bf16_norm(&device, &norm);
        for (rows, hidden, refs) in &cases {
            let rows = *rows;
            let out = kernel
                .call(&charges, attention_project::Args {
                    hidden: &f32_tensor(&device, &[rows, d], hidden),
                    input_norm: &norm_t,
                    query_weight: &q_t,
                    gate_weight: &empty_q,
                    key_weight: &k_t,
                    value_weight: &v_t,
                    indexer_query_weight: &iq_t,
                    indexer_key_weight: &ik_t,
                    epsilon: 1e-6,
                    project_mode: 0,
                    query_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    key_scale: &no_scale(&device),
                    value_scale: &no_scale(&device),
                    query_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    key_bound: &absent_bound(&device),
                    value_bound: &absent_bound(&device),
                    indexer_query_bound: &absent_bound(&device),
                    indexer_key_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap();
            let b = device.backend();
            check("Q", b, rows, &read_act(act, &out.r0), &refs[0], 2e-2);
            check("K", b, rows, &read_act(act, &out.r2), &refs[1], 2e-2);
            check("V", b, rows, &read_act(act, &out.r3), &refs[2], 2e-2);
            check("IQ", b, rows, &read_act(act, &out.r4), &refs[3], 2e-2);
            check("IK(f32)", b, rows, &read_f32(&out.r5), &refs[4], 1e-3);
        }
    }
}

/// 6-segment Metal `attention_project` over `Q8` weights with real per-segment
/// packing bounds (`QB`, `KB`, `VB`, `IQB`, `IKB > 0`) compiles and agrees
/// between `PACK = 1` and staged tiles on all active segments including
/// `indexer_query` (segment 4) and `indexer_key` (segment 5, F32).
#[test]
fn metal_packed_attention_project_six_segments_with_indexer_bounds() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let act = Act::Bf16;
    let (d, q, k, v, iq, ik) = (256usize, 128usize, 64usize, 64usize, 128usize, 64usize);
    let q_wt = weight(Repr::Q8, q, d, 941, 1.0);
    let k_wt = weight(Repr::Q8, k, d, 942, 1.0);
    let v_wt = weight(Repr::Q8, v, d, 943, 1.0);
    let iq_wt = weight(Repr::Q8, iq, d, 944, 1.0);
    let ik_wt = weight(Repr::Q8, ik, d, 945, 1.0);
    let norm = norm_values(d, 946);
    let (qb_t, qb) = q_wt.bound(&device);
    let (kb_t, kb) = k_wt.bound(&device);
    let (vb_t, vb) = v_wt.bound(&device);
    let (iqb_t, iqb) = iq_wt.bound(&device);
    let (ikb_t, ikb) = ik_wt.bound(&device);
    assert!(qb > 0 && kb > 0 && vb > 0 && iqb > 0 && ikb > 0, "Metal Q8 weights must produce packing bounds");
    let statics = [
        ("D", d),
        ("Q", q),
        ("GR", 0),
        ("K", k),
        ("V", v),
        ("IQ", iq),
        ("IK", ik),
    ];
    let q_t = q_wt.tensor(&device);
    let empty_q = q_t.slice_leading(0, 0).unwrap();
    let k_t = k_wt.tensor(&device);
    let v_t = v_wt.tensor(&device);
    let iq_t = iq_wt.tensor(&device);
    let ik_t = ik_wt.tensor(&device);
    let norm_t = bf16_norm(&device, &norm);
    let rows = 96usize;
    let mut rng = Rng::new(950);
    let hidden: Vec<f32> = (0..rows * d).map(|_| rng.symmetric() * 2.0).collect();
    let hidden_t = f32_tensor(&device, &[rows, d], &hidden);
    let q8_el = Repr::Q8.resident(&device);
    let entry = attention_project::native_entry_with(attention_project::Elements {
        NW: Element::bf16(),
        QW: q8_el,
        GW: q8_el,
        KW: q8_el,
        VW: q8_el,
        IQW: q8_el,
        IKW: q8_el,
        A: act.element(),
        Y: act.element(),
        IY: Element::f32(),
    });
    let run = |pack: Option<Pack>| {
        let spec = attention_project_specialization_on(
            &device,
            &statics,
            if pack.is_some() { pack_mapping() } else { gemm_mapping(64, 64, 1) },
        )
        .with_static("QB", qb as u64)
        .with_static("GB", 0)
        .with_static("KB", kb as u64)
        .with_static("VB", vb as u64)
        .with_static("IQB", iqb as u64)
        .with_static("IKB", ikb as u64)
        .with_static("RHT", 0);
        let spec = match pack {
            Some(pack) => with_pack::<attention_project::Entry>(spec, pack),
            None => spec,
        };
        let out = declared::prepared(&device, &entry, &spec)
            .unwrap()
            .call(&charges, attention_project::Args {
                hidden: &hidden_t,
                input_norm: &norm_t,
                query_weight: &q_t,
                gate_weight: &empty_q,
                key_weight: &k_t,
                value_weight: &v_t,
                indexer_query_weight: &iq_t,
                indexer_key_weight: &ik_t,
                epsilon: 1e-6,
                project_mode: 0,
                query_scale: &no_scale(&device),
                gate_scale: &no_scale(&device),
                key_scale: &no_scale(&device),
                value_scale: &no_scale(&device),
                query_bound: &qb_t,
                gate_bound: &absent_bound(&device),
                key_bound: &kb_t,
                value_bound: &vb_t,
                indexer_query_bound: &iqb_t,
                indexer_key_bound: &ikb_t,
                rht: &no_rht(&device),
            })
            .unwrap();
        [
            read_act(act, &out.r0),
            read_act(act, &out.r2),
            read_act(act, &out.r3),
            read_act(act, &out.r4),
            read_f32(&out.r5),
        ]
    };
    let staged = run(None);
    let packed = run(Some(PACK_DEFAULT));
    for (name, (want, got)) in ["Q", "K", "V", "IQ", "IK(f32)"]
        .into_iter()
        .zip(staged.iter().zip(packed.iter()))
    {
        let (rel, worst) = relative_difference(
            &want.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            &got.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        );
        assert!(
            rel <= 2e-2,
            "packed 6-segment attention_project {name} differs from staged: rel={rel:.2e}, worst={worst:.2e}"
        );
    }
}

/// F32 weights and mixed BF16 weights with F16 activations must never narrow
/// to `half` in Metal's batched GEMV (`W = 65536, x = 0.5` -> `32768`, not
/// `+Inf`). Native BF16 x BF16 must also preserve the full BF16 exponent range.
#[test]
fn metal_gemv_batch_f32_and_mixed_bf16_weights_do_not_narrow_overflow() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (rows, n, k) = (10usize, 32usize, 64usize);
    let mut source = vec![0.0f32; rows * k];
    for m in 0..rows {
        source[m * k] = 0.5;
    }
    let mut weight_vals = vec![0.0f32; n * k];
    for r in 0..n {
        weight_vals[r * k] = 65536.0;
    }

    for (label, act, weight_elem) in [
        ("f16_act_f32_weight", Act::F16, Element::f32()),
        ("f16_act_bf16_weight", Act::F16, Element::bf16()),
        ("bf16_act_bf16_weight", Act::Bf16, Element::bf16()),
    ] {
        let weight_tensor = if weight_elem == Element::f32() {
            f32_tensor(&device, &[n, k], &weight_vals)
        } else {
            act_tensor(&device, Act::Bf16, &[n, k], &weight_vals)
        };
        let mut spec = NativeSpecialization::new()
            .with_static("N", n as u64)
            .with_static("K", k as u64)
            .with_static("G", 1)
            .with_static("WS", 0)
            .with_static("WB", 0)
            .with_static("RHT", 0);
        spec = spec.with_param("MATRIX_FROM", 5);
        let kernel = declared::prepared(
            &device,
            &project_rows::native_entry_with(project_rows::Elements {
                A: act.element(),
                W: weight_elem,
                Y: Element::f32(),
            }),
            &spec,
        )
        .unwrap_or_else(|e| panic!("{label}: prepare failed: {e:?}"));
        let out = kernel
            .call(&charges, project_rows::Args {
                source: &act_tensor(&device, act, &[rows, k], &source),
                weight: &weight_tensor,
                weight_scale: &no_scale(&device),
                weight_bound: &absent_bound(&device),
                rht: &no_rht(&device),
            })
            .unwrap_or_else(|e| panic!("{label}: call failed: {e:?}"))
            .value;
        let got = read_f32(&out);
        for (i, &v) in got.iter().enumerate() {
            assert!(
                v.is_finite() && (v - 32768.0).abs() <= 1e-2,
                "{label}: output[{i}] = {v}, expected finite 32768.0"
            );
        }
    }
}

/// Vulkan GEMM zero-scan BF16 staging (`PROJECTION_GEMM_WIDE_K` = 64) must
/// match the host F64 reference across:
/// - finite BF16 activations above FP16 max (`>= 65504.0`) with opposing terms
///   cancelling to a small final output (triggers the power-of-two rescale
///   fallback; any F16 overflow would produce `NaN` or `±Inf`),
/// - mixed tiles where a single row overflows while sibling rows stay normal,
/// - large sub-threshold activations (`32640.0 < 32768.0`, fast unscaled path),
/// - odd `K` (`96`, `K % 64 == 32`, partial second packet zero-fill).
#[test]
fn vulkan_gemm_bf16_overflow_cancellation_and_odd_k_match_reference() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Vulkan)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let rows = 64usize;
    let n = 128usize;

    for (label, k, split, mode) in [
        ("overflow_cancel_k128", 128usize, 1u64, 0u8),
        ("overflow_cancel_k128_split2", 128usize, 2u64, 0u8),
        ("mixed_single_row_overflow_k128", 128usize, 1u64, 1u8),
        ("sub_threshold_fast_path_k128", 128usize, 1u64, 2u8),
        ("overflow_cancel_odd_k96", 96usize, 1u64, 0u8),
        ("nan_adjacent_to_large_finite_k128", 128usize, 1u64, 3u8),
    ] {
        // Use BF16 weights with equal weights on the cancellation pairs so the
        // opposing huge BF16 terms cancel to exact 0, leaving the small signal.
        let mut wt_vals = vec![0.0f32; n * k];
        for r in 0..n {
            let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
            let base = 0.25 + (r % 7) as f32 * 0.125;
            wt_vals[r * k] = base;
            wt_vals[r * k + 1] = base;
            wt_vals[r * k + 2] = 0.5 * sign;
            wt_vals[r * k + 3] = 0.5 * sign;
            wt_vals[r * k + 32] = 0.25 * sign;
            wt_vals[r * k + k - 1] = 0.125 * sign;
        }
        let wt_tensor = act_tensor(&device, Act::Bf16, &[n, k], &wt_vals);

        let mut src_vals = vec![0.0f32; rows * k];
        for m in 0..rows {
            let small = ((m as f32) - 31.5) * 0.25;
            match mode {
                0 => {
                    // Above FP16 max (65504): +131072 and -131072 cancel
                    // identically; +65536 and -65536 also cancel identically.
                    src_vals[m * k] = 131072.0;
                    src_vals[m * k + 1] = -131072.0;
                    src_vals[m * k + 2] = 65536.0;
                    src_vals[m * k + 3] = -65536.0;
                    src_vals[m * k + 32] = small;
                    src_vals[m * k + k - 1] = 2.0;
                }
                1 => {
                    // Only row 37 overflows; all other 63 rows stay small.
                    if m == 37 {
                        src_vals[m * k] = 262144.0;
                        src_vals[m * k + 1] = -262144.0;
                    } else {
                        src_vals[m * k] = 1.5;
                        src_vals[m * k + 1] = -0.5;
                    }
                    src_vals[m * k + 32] = small;
                    src_vals[m * k + k - 1] = 1.0;
                }
                2 => {
                    // Below 32768.0: stays on the fast unscaled path.
                    src_vals[m * k] = 32640.0;
                    src_vals[m * k + 1] = -32640.0;
                    src_vals[m * k + 32] = small;
                    src_vals[m * k + k - 1] = 1.5;
                }
                _ => {
                    // Row 5 carries a NaN in an earlier column adjacent to a
                    // large finite lane, while row 6 has finite >65504
                    // cancellation in the same tile: sticky bit tracking must
                    // preserve the NaN on row 5 without masking rescaling on
                    // row 6.
                    if m == 5 {
                        src_vals[m * k] = f32::NAN;
                        src_vals[m * k + 1] = 1.0;
                        src_vals[m * k + 2] = 65536.0;
                        src_vals[m * k + 3] = -65536.0;
                    } else if m == 6 {
                        src_vals[m * k] = 131072.0;
                        src_vals[m * k + 1] = -131072.0;
                    } else {
                        src_vals[m * k] = 1.0;
                        src_vals[m * k + 1] = -0.5;
                    }
                    src_vals[m * k + 32] = small;
                    src_vals[m * k + k - 1] = 1.0;
                }
            }
        }
        // Round host reference inputs through BF16 just as device sees them.
        let src_bf16: Vec<f32> = src_vals
            .iter()
            .map(|&v| if v.is_nan() { v } else { bf16_round(v) })
            .collect();
        let wt_bf16: Vec<f32> = wt_vals.iter().map(|&v| bf16_round(v)).collect();

        let entry = project_rows::native_entry_with(project_rows::Elements {
            A: Act::Bf16.element(),
            W: Element::bf16(),
            Y: Element::f32(),
        });
        let spec = NativeSpecialization::new()
            .with_static("N", n as u64)
            .with_static("K", k as u64)
            .with_static("G", 1)
            .with_static("WS", 0)
            .with_static("WB", 0)
            .with_static("RHT", 0)
            .with_param("SPLIT", split);
        let kernel = declared::prepared(&device, &entry, &spec)
            .unwrap_or_else(|e| panic!("{label}: prepare failed: {e:?}"));
        let got = read_f32(
            &kernel
                .call(&charges, project_rows::Args {
                    source: &act_tensor(&device, Act::Bf16, &[rows, k], &src_vals),
                    weight: &wt_tensor,
                    weight_scale: &no_scale(&device),
                    weight_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap_or_else(|e| panic!("{label}: call failed: {e:?}"))
                .value,
        );
        for m in 0..rows {
            for r in 0..n {
                let mut exact = 0.0f64;
                let mut abs_dot = 0.0f64;
                let mut has_nan = false;
                for c in 0..k {
                    if src_bf16[m * k + c].is_nan() {
                        has_nan = true;
                        continue;
                    }
                    let prod = f64::from(src_bf16[m * k + c]) * f64::from(wt_bf16[r * k + c]);
                    exact += prod;
                    abs_dot += prod.abs();
                }
                let actual = got[m * n + r];
                if has_nan {
                    assert!(
                        actual.is_nan(),
                        "{label}: expected NaN at ({m}, {r}), got {actual}"
                    );
                    continue;
                }
                assert!(
                    actual.is_finite(),
                    "{label}: non-finite output at ({m}, {r}): got {actual}, expected {exact}"
                );
                // F32 accumulation of opposing huge terms has hardware rounding
                // proportional to `abs_dot * 2^-24` (RDNA3 WMMA); normal rows
                // stay within 1e-4 while wrong scaling or F16 overflow fails by
                // orders of magnitude (or produces NaN).
                let tol = 1e-4 + 1e-7 * abs_dot;
                let err = (f64::from(actual) - exact).abs();
                assert!(
                    err <= tol,
                    "{label}: mismatch at ({m}, {r}): got {actual}, expected {exact} (err {err}, tol {tol})"
                );
            }
        }
    }

    // Discriminating SPLIT=2 witness: whole-row pre-scan vs part-local scan.
    // A[0] = 2^40 (W[0] = 0) and A[64] = 1.0 (W[64] = 1.0), all else zero.
    // With whole-row scaling (e = 26), part 1 stages A[64] * 2^-26 =
    // half(2^-26) = 0.0 (even without FTZ), matching SPLIT=1; part-local
    // scaling on part 1 would use e = 0 and return 1.0.
    {
        let k = 128usize;
        let mut wt_vals = vec![0.0f32; n * k];
        for r in 0..n {
            wt_vals[r * k + 64] = 1.0;
        }
        let wt_tensor = act_tensor(&device, Act::Bf16, &[n, k], &wt_vals);
        let mut src_vals = vec![0.0f32; rows * k];
        for m in 0..rows {
            src_vals[m * k] = 1099511627776.0; // 2^40
            src_vals[m * k + 64] = 1.0;
        }
        let src_tensor = act_tensor(&device, Act::Bf16, &[rows, k], &src_vals);
        let entry = project_rows::native_entry_with(project_rows::Elements {
            A: Act::Bf16.element(),
            W: Element::bf16(),
            Y: Element::f32(),
        });
        let run_split = |split: u64| -> Vec<f32> {
            let spec = NativeSpecialization::new()
                .with_static("N", n as u64)
                .with_static("K", k as u64)
                .with_static("G", 1)
                .with_static("WS", 0)
                .with_static("WB", 0)
                .with_static("RHT", 0)
                .with_param("SPLIT", split);
            let kernel = declared::prepared(&device, &entry, &spec)
                .unwrap_or_else(|e| panic!("split{split}: prepare failed: {e:?}"));
            read_f32(
                &kernel
                    .call(&charges, project_rows::Args {
                        source: &src_tensor,
                        weight: &wt_tensor,
                        weight_scale: &no_scale(&device),
                        weight_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    })
                    .unwrap_or_else(|e| panic!("split{split}: call failed: {e:?}"))
                    .value,
            )
        };
        let split1 = run_split(1);
        let split2 = run_split(2);
        for (i, (&s1, &s2)) in split1.iter().zip(&split2).enumerate() {
            assert_eq!(s1, 0.0, "split1[{i}] = {s1}, expected 0.0 under whole-row e=26 scaling");
            assert_eq!(s2, 0.0, "split2[{i}] = {s2}, expected 0.0 (matching split1) under whole-row e=26 scaling");
        }
    }
}

/// Precision admission yardstick (`precision.md` §2.1): activation-resolution
/// BF16 rounding cell `w_bf16(d)^2 / 12` over the canonical reference output,
/// checking `r = eps / b <= alpha` (`alpha = 8.0`).
fn assert_bf16_yardstick_precision(label: &str, expected_int8: u64, reference: &[f32], got: &[f32]) {
    let mut ref_sq = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut yard_sq = 0.0f64;
    for (&want, &actual) in reference.iter().zip(got) {
        assert!(actual.is_finite(), "{label}: non-finite output");
        let w = f64::from(want);
        let d = f64::from(actual) - w;
        ref_sq += w * w;
        err_sq += d * d;
        // BF16 ulp at |want| (subnormal floor 2^-133).
        let exp = ((want.abs().to_bits() >> 23) & 0xff) as i32;
        let ulp = if exp == 0 {
            2.0f64.powi(-133)
        } else {
            2.0f64.powi((exp - 127 - 7).max(-133))
        };
        yard_sq += (ulp * ulp) / 12.0;
    }
    let eps = (err_sq / ref_sq).sqrt();
    let b = (yard_sq / ref_sq).sqrt();
    let ratio = eps / b;
    eprintln!("{label} (INT8={expected_int8}): eps={eps:.4e} b={b:.4e} r={ratio:.2}");
    assert!(
        ratio <= 8.0,
        "{label} default INT8={expected_int8} r={ratio:.2} (eps={eps:.4e}, b={b:.4e}) exceeded alpha=8.0"
    );
}

/// Dense Metal 4 NAX projections (`single`, `paired`, and `segmented`)
/// default `INT8` to 1 when `dense_kind(A) == 2` (BF16), `TALL == 1`,
/// `K % 32 == 0`, and all weights (or active `N % 32 == 0` segments for
/// unpaired `segmented`) admit `form(W, INT8) == 1` or are floating dense
/// weights (`F16`, `BF16`, `F32`); non-NAX Metal 3, F16 activations, non-INT8
/// quantized weights (`Q6_K`), and unaligned shapes stay at `INT8 = 0`.
#[test]
fn metal_dense_int8_default_resolves_and_matches_reference() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let tensor_ops = device.forms_tensor_operations();
    let expected_int8 = u64::from(tensor_ops);
    let rows = 160usize;
    let k = 256usize;
    let n = 256usize;
    let mut rng = Rng::new(0x5a17_d8e1);
    let src_vals: Vec<f32> = (0..rows * k)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.5)
        .collect();
    let src = act_tensor(&device, Act::Bf16, &[rows, k], &src_vals);

    // Single dense projection (`project_rows`): admitted formats (including
    // floating dense BF16/F16/F32) at BF16 activations default to INT8=1 on
    // Metal 4 NAX and INT8=0 on Metal 3.
    for (idx, repr) in [
        Repr::Q8,
        Repr::Q4k,
        Repr::Q5k,
        Repr::Bf16,
        Repr::gguf(Encoding::Iq4Xs),
        Repr::gguf(Encoding::Q3K),
    ]
    .into_iter()
    .enumerate()
    {
        let wt = weight(repr, n, k, 100 + idx as u64, 0.25);
        let wt_t = wt.tensor(&device);
        let entry = project_rows::native_entry_with(project_rows::Elements {
            A: Act::Bf16.element(),
            W: repr.resident(&device),
            Y: Element::f32(),
        });
        let base = NativeSpecialization::new()
            .with_static("N", n as u64)
            .with_static("K", k as u64)
            .with_static("G", 1)
            .with_static("WS", 0)
            .with_static("WB", 0)
            .with_static("RHT", 0);
        let default_kernel = declared::prepared(&device, &entry, &base).unwrap();
        let resolved = default_kernel.specialization();
        assert_eq!(resolved.param("TALL"), Some(1), "project_rows {repr:?}: TALL");
        assert_eq!(
            resolved.param("INT8"),
            Some(expected_int8),
            "project_rows {repr:?}: INT8 default (tensor_ops={tensor_ops})"
        );
        let ref_kernel = declared::prepared(&device, &entry, &base.clone().with_param("INT8", 0)).unwrap();
        let call = |kernel: &seismic::NativeKernel<project_rows::Entry>| -> Vec<f32> {
            read_f32(
                &kernel
                    .call(&charges, project_rows::Args {
                        source: &src,
                        weight: &wt_t,
                        weight_scale: &no_scale(&device),
                        weight_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    })
                    .unwrap()
                    .value,
            )
        };
        let got = call(&default_kernel);
        let reference = call(&ref_kernel);
        assert_bf16_yardstick_precision(&format!("project_rows {repr:?} bf16"), expected_int8, &reference, &got);
    }

    // Dense F16, F32, and Bf16 weights with K = 320 (two coefficient blocks:
    // count = 8 then partial count = 2) default to INT8=1 on Metal 4 NAX and
    // match INT8=0 within alpha=8.0, plus non-finite dense weight parity.
    let k_dense = 320usize;
    let src_dense_vals: Vec<f32> = (0..rows * k_dense)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.5)
        .collect();
    let src_dense = act_tensor(&device, Act::Bf16, &[rows, k_dense], &src_dense_vals);
    let dense_vals: Vec<f32> = (0..n * k_dense)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.25)
        .collect();
    for (label, w_el, wt_t) in [
        ("dense_f16", Element::f16(), act_tensor(&device, Act::F16, &[n, k_dense], &dense_vals)),
        ("dense_f32", Element::f32(), f32_tensor(&device, &[n, k_dense], &dense_vals)),
    ] {
        let entry = project_rows::native_entry_with(project_rows::Elements {
            A: Act::Bf16.element(),
            W: w_el,
            Y: Element::f32(),
        });
        let base = NativeSpecialization::new()
            .with_static("N", n as u64)
            .with_static("K", k_dense as u64)
            .with_static("G", 1)
            .with_static("WS", 0)
            .with_static("WB", 0)
            .with_static("RHT", 0);
        let default_kernel = declared::prepared(&device, &entry, &base).unwrap();
        assert_eq!(
            default_kernel.specialization().param("INT8"),
            Some(expected_int8),
            "project_rows {label}: INT8 default (tensor_ops={tensor_ops})"
        );
        let ref_kernel = declared::prepared(&device, &entry, &base.clone().with_param("INT8", 0)).unwrap();
        let call = |kernel: &seismic::NativeKernel<project_rows::Entry>| -> Vec<f32> {
            read_f32(
                &kernel
                    .call(&charges, project_rows::Args {
                        source: &src_dense,
                        weight: &wt_t,
                        weight_scale: &no_scale(&device),
                        weight_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    })
                    .unwrap()
                    .value,
            )
        };
        assert_bf16_yardstick_precision(&format!("project_rows {label} bf16"), expected_int8, &call(&ref_kernel), &call(&default_kernel));
    }

    // Exceptional weight and activation groups (NaN, +Inf, -Inf, and 0 * Inf):
    // must preserve exact IEEE reference dot semantics (sign of Inf and NaN)
    // while keeping all unaffected rows finite and within alpha=8.0 of INT8=0.
    let mut nf_src_vals = src_dense_vals.clone();
    // Row 0: all +1.0; Row 1: all -1.0; Row 2: +1.0 except 0.0 at col 260 (tests 0 * +Inf = NaN).
    nf_src_vals[..k_dense].fill(1.0);
    nf_src_vals[k_dense..2 * k_dense].fill(-1.0);
    nf_src_vals[2 * k_dense..3 * k_dense].fill(1.0);
    nf_src_vals[2 * k_dense + 260] = 0.0;
    // Row 3: +1.0 with +Inf at col 40; Row 4: +1.0 with -Inf at col 40; Row 5: +1.0 with NaN at col 40.
    nf_src_vals[3 * k_dense..4 * k_dense].fill(1.0);
    nf_src_vals[3 * k_dense + 40] = f32::INFINITY;
    nf_src_vals[4 * k_dense..5 * k_dense].fill(1.0);
    nf_src_vals[4 * k_dense + 40] = f32::NEG_INFINITY;
    nf_src_vals[5 * k_dense..6 * k_dense].fill(1.0);
    nf_src_vals[5 * k_dense + 40] = f32::NAN;
    let nf_src = act_tensor(&device, Act::Bf16, &[rows, k_dense], &nf_src_vals);

    let mut nf_vals = dense_vals.clone();
    // Weight row 0: NaN at col 17; row 1: +Inf at col 260 among finite weights; row 2: -Inf at col 5.
    nf_vals[17] = f32::NAN;
    nf_vals[k_dense + 260] = f32::INFINITY;
    nf_vals[2 * k_dense + 5] = f32::NEG_INFINITY;
    // Weight row 3: finite +0.5 at col 40; weight row 4: finite 0.0 at col 40 (tests +-Inf * 0 = NaN).
    nf_vals[3 * k_dense + 40] = 0.5;
    nf_vals[4 * k_dense + 40] = 0.0;
    let nf_wt = act_tensor(&device, Act::Bf16, &[n, k_dense], &nf_vals);
    let nf_entry = project_rows::native_entry_with(project_rows::Elements {
        A: Act::Bf16.element(),
        W: Element::bf16(),
        Y: Element::f32(),
    });
    let nf_base = NativeSpecialization::new()
        .with_static("N", n as u64)
        .with_static("K", k_dense as u64)
        .with_static("G", 1)
        .with_static("WS", 0)
        .with_static("WB", 0)
        .with_static("RHT", 0);
    let nf_default = declared::prepared(&device, &nf_entry, &nf_base).unwrap();
    let nf_ref = declared::prepared(&device, &nf_entry, &nf_base.clone().with_param("INT8", 0)).unwrap();
    let call_nf = |kernel: &seismic::NativeKernel<project_rows::Entry>| -> Vec<f32> {
        read_f32(
            &kernel
                .call(&charges, project_rows::Args {
                    source: &nf_src,
                    weight: &nf_wt,
                    weight_scale: &no_scale(&device),
                    weight_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap()
                .value,
        )
    };
    let nf_got = call_nf(&nf_default);
    let nf_ref_out = call_nf(&nf_ref);
    let assert_pos_inf = |v: f32, tag: &str| {
        assert!(v.is_infinite() && v.is_sign_positive(), "{tag}: expected +Inf, got {v}");
    };
    let assert_neg_inf = |v: f32, tag: &str| {
        assert!(v.is_infinite() && v.is_sign_negative(), "{tag}: expected -Inf, got {v}");
    };
    let assert_nan = |v: f32, tag: &str| {
        assert!(v.is_nan(), "{tag}: expected NaN, got {v}");
    };
    // Weight row 0 (NaN weight): NaN on every token.
    for t in 0..rows {
        assert_nan(nf_got[t * n], &format!("NaN weight token {t}"));
    }
    // Weight row 1 (+Inf weight at col 260): +1 -> +Inf, -1 -> -Inf, 0 * +Inf -> NaN.
    assert_pos_inf(nf_got[1], "token 0 (+1) x row 1 (+Inf)");
    assert_neg_inf(nf_got[n + 1], "token 1 (-1) x row 1 (+Inf)");
    assert_nan(nf_got[2 * n + 1], "token 2 (0 * +Inf) x row 1");
    // Weight row 2 (-Inf weight at col 5): +1 -> -Inf, -1 -> +Inf.
    assert_neg_inf(nf_got[2], "token 0 (+1) x row 2 (-Inf)");
    assert_pos_inf(nf_got[n + 2], "token 1 (-1) x row 2 (-Inf)");
    // Non-finite activations (+Inf / -Inf / NaN at col 40) against +0.5 (row 3) and 0.0 (row 4).
    assert_pos_inf(nf_got[3 * n + 3], "token 3 (+Inf) x row 3 (+0.5)");
    assert_nan(nf_got[3 * n + 4], "token 3 (+Inf) x row 4 (0.0)");
    assert_neg_inf(nf_got[4 * n + 3], "token 4 (-Inf) x row 3 (+0.5)");
    assert_nan(nf_got[4 * n + 4], "token 4 (-Inf) x row 4 (0.0)");
    assert_nan(nf_got[5 * n + 3], "token 5 (NaN) x row 3 (+0.5)");
    assert_nan(nf_got[5 * n + 4], "token 5 (NaN) x row 4 (0.0)");
    // Match reference INT8=0 inf/NaN classes across all non-finite entries.
    for r in 0..rows {
        for c in 0..3 {
            let g = nf_got[r * n + c];
            let w = nf_ref_out[r * n + c];
            assert_eq!(g.is_nan(), w.is_nan(), "non-finite NaN mismatch at ({r}, {c}): got {g} ref {w}");
            if w.is_infinite() {
                assert!(
                    g.is_infinite() && g.is_sign_positive() == w.is_sign_positive(),
                    "non-finite Inf mismatch at ({r}, {c}): got {g} ref {w}"
                );
            }
        }
    }
    let mut fin_got = Vec::with_capacity((rows - 6) * (n - 5));
    let mut fin_ref = Vec::with_capacity((rows - 6) * (n - 5));
    for r in 6..rows {
        fin_got.extend_from_slice(&nf_got[r * n + 5..(r + 1) * n]);
        fin_ref.extend_from_slice(&nf_ref_out[r * n + 5..(r + 1) * n]);
    }
    assert_bf16_yardstick_precision("project_rows dense_bf16 non_finite finite_rows", expected_int8, &fin_ref, &fin_got);

    // F16 activations (dense_kind(A) == 1), non-INT8 quantized weight (Q6_K),
    // and unaligned N (N=32, N % 64 != 0 for WEIGHTS=1) must keep INT8=0 on
    // Metal 4 and Metal 3 alike.
    for (label, act, repr, bad_n) in [
        ("f16_activations", Act::F16, Repr::Q8, n),
        ("f16_activations_bf16_weight", Act::F16, Repr::Bf16, n),
        ("q6k_weight", Act::Bf16, Repr::Q6k, n),
        ("unaligned_n32", Act::Bf16, Repr::Q8, 32),
        ("unaligned_bf16_n32", Act::Bf16, Repr::Bf16, 32),
    ] {
        let entry = project_rows::native_entry_with(project_rows::Elements {
            A: act.element(),
            W: repr.resident(&device),
            Y: Element::f32(),
        });
        let spec = NativeSpecialization::new()
            .with_static("N", bad_n as u64)
            .with_static("K", k as u64)
            .with_static("G", 1)
            .with_static("WS", 0)
            .with_static("WB", 0)
            .with_static("RHT", 0);
        let kernel = declared::prepared(&device, &entry, &spec).unwrap();
        assert_eq!(
            kernel.specialization().param("INT8"),
            Some(0),
            "project_rows {label}: must stay INT8=0"
        );
    }

    // Paired dense projection (`dense_expand`, gate + up): mixed Q4_K + Q8_0
    // at BF16 resolves INT8=1 on Metal 4 NAX and INT8=0 on Metal 3.
    let gate = weight(Repr::Q4k, n, k, 201, 0.25);
    let up = weight(Repr::Q8, n, k, 202, 0.25);
    let gate_t = gate.tensor(&device);
    let up_t = up.tensor(&device);
    let residual: Vec<f32> = (0..rows * k)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.5)
        .collect();
    let norm: Vec<f32> = (0..k).map(|i| 0.75 + (i % 7) as f32 * 0.05).collect();
    let out_rows: Vec<i32> = (0..rows as i32).collect();
    let expand_entry = dense_expand::native_entry_with(dense_expand::Elements {
        NW: Element::bf16(),
        GW: Repr::Q4k.resident(&device),
        UW: Repr::Q8.resident(&device),
        A: Act::Bf16.element(),
    });
    let expand_base = NativeSpecialization::new()
        .with_static("H", k as u64)
        .with_static("F", n as u64)
        .with_static("PT", 1)
        .with_static("NM", k as u64)
        .with_static("GS", 0)
        .with_static("US", 0)
        .with_static("GB", 0)
        .with_static("UB", 0)
        .with_static("LB", 0)
        .with_static("RHT", 0);
    let expand_default = declared::prepared(&device, &expand_entry, &expand_base).unwrap();
    assert_eq!(
        expand_default.specialization().param("INT8"),
        Some(expected_int8),
        "dense_expand (Q4k, Q8): INT8 default (tensor_ops={tensor_ops})"
    );
    let expand_ref = declared::prepared(&device, &expand_entry, &expand_base.clone().with_param("INT8", 0)).unwrap();
    let res_t = f32_tensor(&device, &[rows, k], &residual);
    let norm_t = bf16_norm(&device, &norm);
    let out_rows_t = i32_tensor(&device, &[rows], &out_rows);
    let call_expand = |kernel: &seismic::NativeKernel<dense_expand::Entry>| -> Vec<f32> {
        read_act(
            Act::Bf16,
            &kernel
                .call(&charges, dense_expand::Args {
                    residual: &res_t,
                    norm: &norm_t,
                    gate_weight: &gate_t,
                    up_weight: &up_t,
                    out_rows: &out_rows_t,
                    eps: 1e-6,
                    activation: 0,
                    glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                    gate_scale: &no_scale(&device),
                    up_scale: &no_scale(&device),
                    gate_bound: &absent_bound(&device),
                    up_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap()
                .value,
        )
    };
    let got = call_expand(&expand_default);
    let reference = call_expand(&expand_ref);
    assert_bf16_yardstick_precision("dense_expand (Q4k, Q8) bf16", expected_int8, &reference, &got);

    // Paired floating dense projection (`dense_expand` over Bf16 + F16, F=96,
    // H=320: N % 32 == 0, N % 64 != 0) resolves INT8=1 on Metal 4 NAX.
    let f_dense = 96usize;
    let expand_dense_vals_g: Vec<f32> = (0..f_dense * k_dense)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.25)
        .collect();
    let expand_dense_vals_u: Vec<f32> = (0..f_dense * k_dense)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.25)
        .collect();
    let dgate_t = act_tensor(&device, Act::Bf16, &[f_dense, k_dense], &expand_dense_vals_g);
    let dup_t = act_tensor(&device, Act::F16, &[f_dense, k_dense], &expand_dense_vals_u);
    let dnorm: Vec<f32> = (0..k_dense).map(|i| 0.75 + (i % 7) as f32 * 0.05).collect();
    let dnorm_t = bf16_norm(&device, &dnorm);
    let dres_t = f32_tensor(&device, &[rows, k_dense], &src_dense_vals);
    let dexpand_entry = dense_expand::native_entry_with(dense_expand::Elements {
        NW: Element::bf16(),
        GW: Element::bf16(),
        UW: Element::f16(),
        A: Act::Bf16.element(),
    });
    let dexpand_base = NativeSpecialization::new()
        .with_static("H", k_dense as u64)
        .with_static("F", f_dense as u64)
        .with_static("PT", 1)
        .with_static("NM", k_dense as u64)
        .with_static("GS", 0)
        .with_static("US", 0)
        .with_static("GB", 0)
        .with_static("UB", 0)
        .with_static("LB", 0)
        .with_static("RHT", 0);
    let dexpand_default = declared::prepared(&device, &dexpand_entry, &dexpand_base).unwrap();
    assert_eq!(
        dexpand_default.specialization().param("INT8"),
        Some(expected_int8),
        "dense_expand (Bf16, F16, F=96): INT8 default (tensor_ops={tensor_ops})"
    );
    let dexpand_ref = declared::prepared(&device, &dexpand_entry, &dexpand_base.clone().with_param("INT8", 0)).unwrap();
    let call_dexpand = |kernel: &seismic::NativeKernel<dense_expand::Entry>| -> Vec<f32> {
        read_act(
            Act::Bf16,
            &kernel
                .call(&charges, dense_expand::Args {
                    residual: &dres_t,
                    norm: &dnorm_t,
                    gate_weight: &dgate_t,
                    up_weight: &dup_t,
                    out_rows: &out_rows_t,
                    eps: 1e-6,
                    activation: 0,
                    glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                    gate_scale: &no_scale(&device),
                    up_scale: &no_scale(&device),
                    gate_bound: &absent_bound(&device),
                    up_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap()
                .value,
        )
    };
    assert_bf16_yardstick_precision("dense_expand (Bf16, F16, F=96) bf16", expected_int8, &call_dexpand(&dexpand_ref), &call_dexpand(&dexpand_default));
}

/// Segmented Metal projections (`gated_delta_project`, `attention_project`,
/// `short_conv_project`, `project_segments`) resolve `INT8 = 1` on Metal 4 NAX
/// (including mixed served/unserved segments like `alpha`/`beta` `bf16` and
/// non-64-aligned `N % 32 == 0` segments like `V = 96`), and match `INT8 = 0`
/// within the BF16 activation yardstick across both `device.tensor_ops` values.
#[test]
fn metal_segmented_int8_default_resolves_and_matches_reference() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let tensor_ops = device.forms_tensor_operations();
    let expected_int8 = u64::from(tensor_ops);

    let d = 256usize;
    let rows = 160usize;
    let mut rng = Rng::new(0x5e6a_17b8);
    let hidden_vals: Vec<f32> = (0..rows * d)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.5)
        .collect();
    let norm_vals: Vec<f32> = (0..d).map(|i| 0.75 + (i % 7) as f32 * 0.05).collect();
    let hidden_t = f32_tensor(&device, &[rows, d], &hidden_vals);
    let norm_t = bf16_norm(&device, &norm_vals);

    // 1. `gated_delta_project`: served INT8 segments (qkv=Q4k, gate=Q5k) plus
    // unserved BF16 segments (alpha, beta, N=32).
    let (nk, nv, w_dim) = (2usize, 2usize, 32usize);
    let qkv_n = (2 * nk + nv) * w_dim;
    let gate_n = nv * w_dim;
    let qkv_w = weight(Repr::Q4k, qkv_n, d, 301, 0.25);
    let gate_w = weight(Repr::Q5k, gate_n, d, 302, 0.25);
    let alpha_w = weight(Repr::Bf16, nv, d, 303, 0.25);
    let beta_w = weight(Repr::Bf16, nv, d, 304, 0.25);
    let gdp_entry = gated_delta_project::native_entry_with(gated_delta_project::Elements {
        NW: Element::bf16(),
        QW: Repr::Q4k.resident(&device),
        GW: Repr::Q5k.resident(&device),
        AW: Repr::Bf16.resident(&device),
        BW: Repr::Bf16.resident(&device),
        A: Act::Bf16.element(),
    });
    let gdp_base = NativeSpecialization::new()
        .with_static("H", d as u64)
        .with_static("PT", 1)
        .with_static("NM", d as u64)
        .with_static("NK", nk as u64)
        .with_static("NV", nv as u64)
        .with_static("W", w_dim as u64)
        .with_static("QS", 0)
        .with_static("ZS", 0)
        .with_static("QB", 0)
        .with_static("ZB", 0)
        .with_static("RHT", 0)
        .with_static("RHT_MASK", 0);
    let gdp_default = declared::prepared(&device, &gdp_entry, &gdp_base).unwrap();
    assert_eq!(gdp_default.specialization().param("INT8"), Some(expected_int8), "gated_delta_project INT8 default");
    let gdp_ref = declared::prepared(&device, &gdp_entry, &gdp_base.clone().with_param("INT8", 0)).unwrap();
    let qkv_t = qkv_w.tensor(&device);
    let gate_t = gate_w.tensor(&device);
    let alpha_t = alpha_w.tensor(&device);
    let beta_t = beta_w.tensor(&device);
    let call_gdp = |kernel: &seismic::NativeKernel<gated_delta_project::Entry>| -> Vec<f32> {
        read_act(
            Act::Bf16,
            &kernel
                .call(&charges, gated_delta_project::Args {
                    hidden: &hidden_t,
                    input_norm: &norm_t,
                    qkv_weight: &qkv_t,
                    gate_weight: &gate_t,
                    alpha_weight: &alpha_t,
                    beta_weight: &beta_t,
                    epsilon: 1e-6,
                    qkv_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    qkv_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    rht: &no_rht_masked(&device),
                })
                .unwrap()
                .value,
        )
    };
    assert_bf16_yardstick_precision("gated_delta_project mixed INT8+Bf16", expected_int8, &call_gdp(&gdp_ref), &call_gdp(&gdp_default));

    // 2. `attention_project`: mixed Q5k / Q4k / Q3K / Iq4Xs (including V=96
    // not divisible by 64, IQ=IK=0), both mode 0 and mode 1 (zeroed query/gate).
    let (q_n, gr_n, k_n, v_n) = (256usize, 128usize, 64usize, 96usize);
    let q_repr = Repr::Q5k;
    let gr_repr = Repr::Q4k;
    let k_repr = Repr::gguf(Encoding::Q3K);
    let v_repr = Repr::gguf(Encoding::Iq4Xs);
    let qw_t = weight(q_repr, q_n, d, 311, 0.25).tensor(&device);
    let grw_t = weight(gr_repr, gr_n, d, 312, 0.25).tensor(&device);
    let kw_t = weight(k_repr, k_n, d, 313, 0.25).tensor(&device);
    let vw_t = weight(v_repr, v_n, d, 314, 0.25).tensor(&device);
    let empty_bf16 = act_tensor(&device, Act::Bf16, &[0, d], &[]);
    let ap_entry = attention_project::native_entry_with(attention_project::Elements {
        NW: Element::bf16(),
        QW: q_repr.resident(&device),
        GW: gr_repr.resident(&device),
        KW: k_repr.resident(&device),
        VW: v_repr.resident(&device),
        IQW: Element::bf16(),
        IKW: Element::bf16(),
        A: Act::Bf16.element(),
        Y: Act::Bf16.element(),
        IY: Act::Bf16.element(),
    });
    let ap_base = NativeSpecialization::new()
        .with_static("D", d as u64)
        .with_static("PT", 1)
        .with_static("NM", d as u64)
        .with_static("Q", q_n as u64)
        .with_static("GR", gr_n as u64)
        .with_static("K", k_n as u64)
        .with_static("V", v_n as u64)
        .with_static("IQ", 0)
        .with_static("IK", 0)
        .with_static("QS", 0)
        .with_static("GS", 0)
        .with_static("KS", 0)
        .with_static("VS", 0)
        .with_static("QB", 0)
        .with_static("GB", 0)
        .with_static("KB", 0)
        .with_static("VB", 0)
        .with_static("IQB", 0)
        .with_static("IKB", 0)
        .with_static("RHT", 0);
    let ap_default = declared::prepared(&device, &ap_entry, &ap_base).unwrap();
    assert_eq!(ap_default.specialization().param("INT8"), Some(expected_int8), "attention_project INT8 default");
    let ap_ref = declared::prepared(&device, &ap_entry, &ap_base.clone().with_param("INT8", 0)).unwrap();
    for mode in [0i32, 1] {
        let call_ap = |kernel: &seismic::NativeKernel<attention_project::Entry>| {
            let out = kernel
                .call(&charges, attention_project::Args {
                    hidden: &hidden_t,
                    input_norm: &norm_t,
                    query_weight: &qw_t,
                    gate_weight: &grw_t,
                    key_weight: &kw_t,
                    value_weight: &vw_t,
                    indexer_query_weight: &empty_bf16,
                    indexer_key_weight: &empty_bf16,
                    epsilon: 1e-6,
                    project_mode: mode,
                    query_scale: &no_scale(&device),
                    gate_scale: &no_scale(&device),
                    key_scale: &no_scale(&device),
                    value_scale: &no_scale(&device),
                    query_bound: &absent_bound(&device),
                    gate_bound: &absent_bound(&device),
                    key_bound: &absent_bound(&device),
                    value_bound: &absent_bound(&device),
                    indexer_query_bound: &absent_bound(&device),
                    indexer_key_bound: &absent_bound(&device),
                    rht: &no_rht(&device),
                })
                .unwrap();
            [read_act(Act::Bf16, &out.r0), read_act(Act::Bf16, &out.r1), read_act(Act::Bf16, &out.r2), read_act(Act::Bf16, &out.r3)]
        };
        let got = call_ap(&ap_default);
        let reference = call_ap(&ap_ref);
        for seg in 0..4 {
            if mode == 1 && seg < 2 {
                assert!(got[seg].iter().all(|v| *v == 0.0), "attention_project mode 1 seg {seg} must be zero");
            } else {
                assert_bf16_yardstick_precision(&format!("attention_project mode {mode} seg {seg}"), expected_int8, &reference[seg], &got[seg]);
            }
        }
    }

    // 3. `short_conv_project`: paired (B=Q4k, X=Q8) + unpaired C=Q5k across
    // `M = 160` (> 128 boundary), plus non-INT8 partner staying `INT8 = 0`.
    let ch = 64usize;
    let sc_entry = magnitude_kernels::short_conv_project::native_entry_with(
        magnitude_kernels::short_conv_project::Elements {
            NW: Element::bf16(),
            BW: Repr::Q4k.resident(&device),
            CW: Repr::Q5k.resident(&device),
            XW: Repr::Q8.resident(&device),
            A: Act::Bf16.element(),
        },
    );
    let sc_base = NativeSpecialization::new()
        .with_static("H", d as u64)
        .with_static("CH", ch as u64)
        .with_static("BS", 0)
        .with_static("CS", 0)
        .with_static("XS", 0);
    let sc_default = declared::prepared(&device, &sc_entry, &sc_base).unwrap();
    assert_eq!(sc_default.specialization().param("INT8"), Some(expected_int8), "short_conv_project INT8 default");
    let sc_ref = declared::prepared(&device, &sc_entry, &sc_base.clone().with_param("INT8", 0)).unwrap();
    let bw_t = weight(Repr::Q4k, ch, d, 321, 0.25).tensor(&device);
    let cw_t = weight(Repr::Q5k, ch, d, 322, 0.25).tensor(&device);
    let xw_t = weight(Repr::Q8, ch, d, 323, 0.25).tensor(&device);
    let call_sc = |kernel: &seismic::NativeKernel<magnitude_kernels::short_conv_project::Entry>| -> Vec<f32> {
        read_f32(
            &kernel
                .call(&charges, magnitude_kernels::short_conv_project::Args {
                    residual: &hidden_t,
                    norm: &norm_t,
                    b_weight: &bw_t,
                    c_weight: &cw_t,
                    x_weight: &xw_t,
                    eps: 1e-6,
                    b_scale: &no_scale(&device),
                    c_scale: &no_scale(&device),
                    x_scale: &no_scale(&device),
                })
                .unwrap()
                .value,
        )
    };
    assert_bf16_yardstick_precision("short_conv_project (Q4k*Q8 | Q5k)", expected_int8, &call_sc(&sc_ref), &call_sc(&sc_default));
    let sc_mixed_bad = declared::prepared(
        &device,
        &magnitude_kernels::short_conv_project::native_entry_with(
            magnitude_kernels::short_conv_project::Elements {
                NW: Element::bf16(),
                BW: Repr::Q4k.resident(&device),
                CW: Repr::Q4k.resident(&device),
                XW: Repr::Q6k.resident(&device),
                A: Act::Bf16.element(),
            },
        ),
        &sc_base,
    )
    .unwrap();
    assert_eq!(sc_mixed_bad.specialization().param("INT8"), Some(0), "short_conv_project with Q6_K partner must stay INT8=0");

    // 4. `project_segments`: plain BF16 source with served Bf16 segment
    // between two INT8 quantized segments (Q4k, Bf16, Q5k, N3=0), AND mixed
    // served/unserved segments (Q4k, Q6k, Bf16, F16) across M = 160 rows.
    let src_vals: Vec<f32> = (0..rows * d)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.5)
        .collect();
    let src_t = act_tensor(&device, Act::Bf16, &[rows, d], &src_vals);
    let ps_entry = magnitude_kernels::project_segments::native_entry_with(
        magnitude_kernels::project_segments::Elements {
            A: Act::Bf16.element(),
            W0: Repr::Q4k.resident(&device),
            W1: Repr::Bf16.resident(&device),
            W2: Repr::Q5k.resident(&device),
            W3: Repr::Bf16.resident(&device),
            Y: Element::f32(),
        },
    );
    let ps_base = NativeSpecialization::new()
        .with_static("K", d as u64)
        .with_static("N0", 64)
        .with_static("N1", 32)
        .with_static("N2", 96)
        .with_static("N3", 0)
        .with_static("WS0", 0)
        .with_static("WS1", 0)
        .with_static("WS2", 0)
        .with_static("WS3", 0)
        .with_static("WB0", 0)
        .with_static("WB1", 0)
        .with_static("WB2", 0)
        .with_static("WB3", 0);
    let ps_default = declared::prepared(&device, &ps_entry, &ps_base).unwrap();
    assert_eq!(ps_default.specialization().param("INT8"), Some(expected_int8), "project_segments INT8 default");
    let ps_ref = declared::prepared(&device, &ps_entry, &ps_base.clone().with_param("INT8", 0)).unwrap();
    let w0_t = weight(Repr::Q4k, 64, d, 331, 0.25).tensor(&device);
    let w1_t = weight(Repr::Bf16, 32, d, 332, 0.25).tensor(&device);
    let w2_t = weight(Repr::Q5k, 96, d, 333, 0.25).tensor(&device);
    let call_ps = |kernel: &seismic::NativeKernel<magnitude_kernels::project_segments::Entry>| {
        let out = kernel
            .call(&charges, magnitude_kernels::project_segments::Args {
                source: &src_t,
                w0: &w0_t,
                w1: &w1_t,
                w2: &w2_t,
                w3: &empty_bf16,
                w0_scale: &no_scale(&device),
                w1_scale: &no_scale(&device),
                w2_scale: &no_scale(&device),
                w3_scale: &no_scale(&device),
                w0_bound: &absent_bound(&device),
                w1_bound: &absent_bound(&device),
                w2_bound: &absent_bound(&device),
                w3_bound: &absent_bound(&device),
            })
            .unwrap();
        [read_f32(&out.r0), read_f32(&out.r1), read_f32(&out.r2)]
    };
    let ps_got = call_ps(&ps_default);
    let ps_expected = call_ps(&ps_ref);
    for seg in 0..3 {
        assert_bf16_yardstick_precision(&format!("project_segments seg {seg}"), expected_int8, &ps_expected[seg], &ps_got[seg]);
    }

    // Mixed INT8-served and unserved segments with multiple dense weights:
    // (Q4k, Q6k, Bf16, F16) where W1=Q6k runs unserved and W2=Bf16, W3=F16
    // run INT8 with contiguous dense code slices in `tables`.
    let f16_w3_vals: Vec<f32> = (0..64 * d)
        .map(|_| ((rng.next() & 0xffff) as f32 / 32768.0 - 1.0) * 0.25)
        .collect();
    let ps_mixed_entry = magnitude_kernels::project_segments::native_entry_with(
        magnitude_kernels::project_segments::Elements {
            A: Act::Bf16.element(),
            W0: Repr::Q4k.resident(&device),
            W1: Repr::Q6k.resident(&device),
            W2: Repr::Bf16.resident(&device),
            W3: Element::f16(),
            Y: Element::f32(),
        },
    );
    let ps_mixed_base = ps_base.with_static("N3", 64);
    let ps_mixed_default = declared::prepared(&device, &ps_mixed_entry, &ps_mixed_base).unwrap();
    assert_eq!(
        ps_mixed_default.specialization().param("INT8"),
        Some(expected_int8),
        "project_segments mixed Q4k/Q6k/Bf16/F16 INT8 default"
    );
    let ps_mixed_ref = declared::prepared(&device, &ps_mixed_entry, &ps_mixed_base.clone().with_param("INT8", 0)).unwrap();
    let w1_q6k_t = weight(Repr::Q6k, 32, d, 334, 0.25).tensor(&device);
    let w2_bf16_t = weight(Repr::Bf16, 96, d, 335, 0.25).tensor(&device);
    let w3_f16_t = act_tensor(&device, Act::F16, &[64, d], &f16_w3_vals);
    let call_ps_mixed = |kernel: &seismic::NativeKernel<magnitude_kernels::project_segments::Entry>| {
        let out = kernel
            .call(&charges, magnitude_kernels::project_segments::Args {
                source: &src_t,
                w0: &w0_t,
                w1: &w1_q6k_t,
                w2: &w2_bf16_t,
                w3: &w3_f16_t,
                w0_scale: &no_scale(&device),
                w1_scale: &no_scale(&device),
                w2_scale: &no_scale(&device),
                w3_scale: &no_scale(&device),
                w0_bound: &absent_bound(&device),
                w1_bound: &absent_bound(&device),
                w2_bound: &absent_bound(&device),
                w3_bound: &absent_bound(&device),
            })
            .unwrap();
        [read_f32(&out.r0), read_f32(&out.r1), read_f32(&out.r2), read_f32(&out.r3)]
    };
    let ps_m_got = call_ps_mixed(&ps_mixed_default);
    let ps_m_ref = call_ps_mixed(&ps_mixed_ref);
    for seg in 0..4 {
        assert_bf16_yardstick_precision(&format!("project_segments mixed seg {seg}"), expected_int8, &ps_m_ref[seg], &ps_m_got[seg]);
    }
}

/// Issue #606 regression test: `gemm_tall_*` (both Metal 3 and Metal 4 paths)
/// and `gemm_row_run` must stage `bf16_exact` weights (such as MXFP4 with E8M0
/// scale >= 143, values > 65504) using `gemm_b_element` (`bfloat`) instead of
/// `half`, which previously overflowed `> 65504 -> ±Inf` and turned `0.0 * Inf`
/// into `NaN`.
#[test]
fn metal_gemm_tall_mxfp4_above_f16_range_stays_finite() {
    let proj_src = include_str!("../kernels/metal/lib/projection/projection.h");
    for forbidden in [
        "typedef metal::tensor<threadgroup half, b_extents, metal::tensor_inline> b_tensor;",
        "gemm_tall_stage<KS> stage{reinterpret_cast<threadgroup half *>(shared)};",
        "gemm_tall_stage<KS> stage{reinterpret_cast<threadgroup half2 *>(shared)};",
        "simdgroup_half8x8 b[TJ];",
        "threadgroup half *tile = reinterpret_cast<threadgroup half *>(staged + gemm_row_rows * pitch)",
    ] {
        assert!(
            !proj_src.contains(forbidden),
            "projection.h must stage via gemm_b_element instead of hardcoded half: found `{forbidden}`"
        );
    }

    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let n = 64usize;
    let k = 256usize;
    // Raw GGUF MXFP4 blocks (17 bytes = 1 E8M0 scale + 16 packed E2M1 bytes):
    // e8m0 = 144 -> scale = 2^(144 - 127) = 131072.0 (> FP16 max 65504).
    // Nibble 0x2 decodes to +1.0 -> every weight equals +131072.0.
    // Mixing active (1.0) and zero (0.0) activation columns catches both
    // `half` overflow to `+Inf` AND `0.0 * Inf = NaN`.
    let mut ext = Vec::with_capacity(n * (k / 32) * 17);
    for _ in 0..n * (k / 32) {
        ext.push(144u8);
        ext.extend_from_slice(&[0x22u8; 16]);
    }
    let format = Format::rounded(Encoding::Mxfp4);
    let repr = Repr::Gguf(format);
    let w = gguf_weight_of(format, n, k, &ext);
    let expected_weight = 131_072.0f32;
    assert!(
        w.row(0).iter().all(|&v| (v - expected_weight).abs() < 1.0),
        "MXFP4 e8m0=144 nibble=0x2 decoded weight must equal {expected_weight}, got {}",
        w.row(0)[0]
    );
    let w_tensor = w.tensor(&device);
    let entry = project_rows::native_entry_with(project_rows::Elements {
        A: Act::Bf16.element(),
        W: repr.resident(&device),
        Y: Element::f32(),
    });
    let mapping = gemm_mapping(64, 64, 1);
    let make_spec = |tall: u64, small: u64| {
        let spec = with_single_projection::<project_rows::Entry>(
            &device,
            scoped_projection_specialization_on::<project_rows::Entry>(
                &device,
                &[("G", 1), ("K", k), ("N", n)],
                mapping,
                true,
            )
            .with_static("WS", 0)
            .with_static("RHT", 0),
            mapping,
        );
        let spec = with_absent_bounds(&device, spec, &["WB"]);
        let spec = with_pack::<project_rows::Entry>(spec, PACK_DEFAULT)
            .with_param("PACK", 0)
            .with_param("TALL", tall)
            .with_param("SMALL", small)
            .with_param("INT8", 0)
            .with_launch_param(
                common::metal_launch::<project_rows::Entry>("batch"),
                "BATCH_PARTS",
                mapping.batch_parts,
            );
        with_matrix::<project_rows::Entry>(
            &device,
            spec,
            &[
                ("A", Act::Bf16.element()),
                ("W", repr.resident(&device)),
                ("Y", Element::f32()),
            ],
        )
    };
    let charges = seismic::Charges::tally(&device);
    let mut ran_tall = false;
    for (label, rows, tall, small) in [
        ("gemm_tall", 65usize, 1u64, 0u64),
        ("gemm_accumulate", 17usize, 0u64, 0u64),
        ("gemm_row_run", 4usize, 0u64, 1u64),
    ] {
        let spec = make_spec(tall, small);
        let Ok(kernel) = declared::prepared(&device, &entry, &spec) else {
            assert_ne!(tall, 1, "Metal must admit TALL=1 MXFP4 project_rows");
            continue;
        };
        if tall == 1 {
            ran_tall = true;
        }
        let mut x = vec![0.0f32; rows * k];
        for r in 0..rows {
            // Put 1.0 in a single column per row; all other 255 columns are 0.0
            // (so any `half` overflow to +Inf produces `0.0 * Inf = NaN`).
            x[r * k + (r * 7) % k] = 1.0;
        }
        let out = read_f32(
            &kernel
                .call(
                    &charges,
                    project_rows::Args {
                        source: &act_tensor(&device, Act::Bf16, &[rows, k], &x),
                        weight: &w_tensor,
                        weight_scale: &f32_tensor(&device, &[0], &[]),
                        weight_bound: &absent_bound(&device),
                        rht: &no_rht(&device),
                    },
                )
                .unwrap_or_else(|e| panic!("{label} call failed: {e:?}"))
                .value,
        );
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{label} MXFP4 (e8m0=144, >65504) produced non-finite output: first bad = {:?}",
            out.iter().enumerate().find(|(_, v)| !v.is_finite())
        );
        for (idx, &v) in out.iter().enumerate() {
            assert!(
                (v - expected_weight).abs() <= 1024.0,
                "{label} MXFP4 output[{idx}] = {v}, expected {expected_weight}"
            );
        }
    }
    assert!(ran_tall, "must execute TALL=1 MXFP4 path on Metal GPU");
}

/// Static block-256 Walsh-Hadamard transform on a single row (`mode = 1` applies
/// `RHT256_NEG_MASK`, `mode = 2` is pure `WHT256`), rounding each transformed
/// element back to `act`.
fn static_rht_row(act: Act, input: &[f32], mode: usize) -> Vec<f32> {
    if mode == 0 {
        return input.to_vec();
    }
    let mut out = vec![0.0f32; input.len()];
    for (blk, chunk) in input.chunks_exact(256).enumerate() {
        let mut buf = [0.0f32; 256];
        for l in 0..256 {
            let neg = mode == 1 && ((magnitude_ggml::RHT256_NEG_MASK[l >> 5] >> (l & 31)) & 1) != 0;
            buf[l] = if neg { -chunk[l] } else { chunk[l] };
        }
        let mut stride = 1usize;
        while stride < 256 {
            let mut base = 0usize;
            while base < 256 {
                for j in 0..stride {
                    let a = buf[base + j];
                    let b = buf[base + j + stride];
                    buf[base + j] = a + b;
                    buf[base + j + stride] = a - b;
                }
                base += stride * 2;
            }
            stride *= 2;
        }
        for l in 0..256 {
            out[blk * 256 + l] = act.round(buf[l] * 0.0625);
        }
    }
    out
}

/// Fused static `RHT` (`1`: universal fixed `RHT256_NEG_MASK`, `2`: pure `WHT256`)
/// across all six dense projection entries (`gated_delta_project`,
/// `gated_delta_project_convolved`, `attention_output`, `attention_project`,
/// `readout_head_rows`, `readout_project_rows`) matches the portable Seismic
/// oracle and host reference across decode and prefill row classes (`1, 2, 5, 17, 70`)
/// on every available backend (GPU + CPU).
#[test]
fn dense_projections_fused_static_rht_parity() {
    use magnitude_kernels::gated_delta_project_convolved;

    let module = crate::common::kernels();
    let act = Act::Bf16;
    let d = 256usize;
    let norm = norm_values(d, 401);
    let mapping = gemm_mapping(64, 64, 1);

    let check_close = |label: &str, got: &[f32], want: &[f32], rel_tol: f64, abs_tol: f64| {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let (rel, worst) = relative_difference(
            &want.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            &got.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        assert!(
            rel <= rel_tol || worst <= abs_tol,
            "{label}: rel={rel:.3e} (tol {rel_tol:.1e}), worst={worst:.3e} (tol {abs_tol:.1e})"
        );
    };

    // Shared weights (K = 256, divisible by 256 for RHT256).
    let (nk, nv, gw) = (1usize, 2usize, 32usize);
    let gdp_rows = [(2 * nk + nv) * gw, nv * gw, nv, nv];
    let gdp_reprs = [Repr::Q4k, Repr::Q6k, Repr::Bf16, Repr::Bf16];
    let gdp_weights: [Weight; 4] = std::array::from_fn(|i| {
        weight(gdp_reprs[i], gdp_rows[i], d, 410 + i as u64, 0.5)
    });
    let gdp_total: usize = gdp_rows.iter().sum();

    let (aq, ag, ak, av, aiq, aik) = (64usize, 64usize, 32usize, 32usize, 32usize, 32usize);
    let ap_rows = [aq, ag, ak, av, aiq, aik];
    let ap_reprs = [Repr::Q4k, Repr::Q6k, Repr::Q8, Repr::Q8, Repr::Bf16, Repr::Bf16];
    let ap_weights: [Weight; 6] = std::array::from_fn(|i| {
        weight(ap_reprs[i], ap_rows[i], d, 420 + i as u64, 0.5)
    });

    let (ao_d, ao_q, ao_w) = (128usize, 4usize, 64usize);
    let ao_k = ao_q * ao_w;
    let ao_weight = weight(Repr::Q4k, ao_d, ao_k, 430, 0.5);

    let vocab = 128usize;
    let head_weight = weight(Repr::Q6k, vocab, d, 440, 0.5);

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let norm_t = bf16_norm(&device, &norm);

        let gdp_t: [Tensor; 4] = std::array::from_fn(|i| gdp_weights[i].tensor(&device));
        let ap_t: [Tensor; 6] = std::array::from_fn(|i| ap_weights[i].tensor(&device));
        let ao_t = ao_weight.tensor(&device);
        let head_t = head_weight.tensor(&device);

        for rht_mode in [1usize, 2usize] {
            let rht_t = rht_tag(&device, rht_mode);

            // 1. gated_delta_project (mixed mask = 3: qkv+gate rotated, alpha+beta unrotated;
            //    and full mask = 15: all four rotated).
            for rht_mask in [3usize, 15usize] {
                let rht_m_t = rht_masked_tag(&device, rht_mode, rht_mask);
                let spec = gated_delta_project_specialization_on(
                    &device,
                    &[
                        ("H", d),
                        ("NK", nk),
                        ("NV", nv),
                        ("W", gw),
                        ("RHT", rht_mode),
                        ("RHT_MASK", rht_mask),
                    ],
                    mapping,
                );
                let spec = with_matrix::<gated_delta_project::Entry>(
                    &device,
                    spec,
                    &[
                        ("NW", Element::bf16()),
                        ("QW", gdp_reprs[0].resident(&device)),
                        ("GW", gdp_reprs[1].resident(&device)),
                        ("AW", gdp_reprs[2].resident(&device)),
                        ("BW", gdp_reprs[3].resident(&device)),
                        ("A", act.element()),
                    ],
                );
                let kernel = declared::prepared(
                    &device,
                    &gated_delta_project::native_entry_with(gated_delta_project::Elements {
                        NW: Element::bf16(),
                        QW: gdp_reprs[0].resident(&device),
                        GW: gdp_reprs[1].resident(&device),
                        AW: gdp_reprs[2].resident(&device),
                        BW: gdp_reprs[3].resident(&device),
                        A: act.element(),
                    }),
                    &spec,
                )
                .unwrap();

                for &rows in &[1usize, 2, 5, 17, 70] {
                    let mut rng = Rng::new(450 + rows as u64 + rht_mode as u64 * 10 + rht_mask as u64);
                    let hidden: Vec<f32> = (0..rows * d).map(|_| rng.symmetric() * 2.0).collect();
                    let out = kernel
                        .call(&charges, gated_delta_project::Args {
                            hidden: &f32_tensor(&device, &[rows, d], &hidden),
                            input_norm: &norm_t,
                            qkv_weight: &gdp_t[0],
                            gate_weight: &gdp_t[1],
                            alpha_weight: &gdp_t[2],
                            beta_weight: &gdp_t[3],
                            epsilon: 1e-6,
                            qkv_scale: &no_scale(&device),
                            gate_scale: &no_scale(&device),
                            qkv_bound: &absent_bound(&device),
                            gate_bound: &absent_bound(&device),
                            rht: &rht_m_t,
                        })
                        .unwrap()
                        .value;
                    let got = read_act(act, &out);

                    let mut expected = Vec::with_capacity(rows * gdp_total);
                    for r in 0..rows {
                        let (normed, _) = rms_row(device.backend(), act, &hidden[r * d..(r + 1) * d], &norm, 1e-6);
                        let rotated = static_rht_row(act, &normed, rht_mode);
                        for seg in 0..4 {
                            let x = if ((rht_mask >> seg) & 1) != 0 { &rotated } else { &normed };
                            let x_op = gdp_weights[seg].operand_rows(x);
                            for n in 0..gdp_rows[seg] {
                                let (acc, _) = dot(&x_op, gdp_weights[seg].row(n));
                                expected.push(act.round(acc));
                            }
                        }
                    }
                    let label = format!("{:?} gated_delta_project RHT={rht_mode} MASK={rht_mask} M={rows}", device.backend());
                    check_close(&label, &got, &expected, 2e-2, 2e-2);

                    if rows == 1 && is_cpu(&device) {
                        let outcome = interpret(
                            &module,
                            "gated_delta_project",
                            &[
                                ("NW", registry::dense(DType::BF16)),
                                ("QW", gdp_reprs[0].storage()),
                                ("GW", gdp_reprs[1].storage()),
                                ("AW", gdp_reprs[2].storage()),
                                ("BW", gdp_reprs[3].storage()),
                                ("A", registry::dense(DType::BF16)),
                            ],
                            vec![
                                floats(&[rows, d], &hidden),
                                activations(Act::Bf16, &[d], &norm),
                                Input::Data(gdp_weights[0].oracle()),
                                Input::Data(gdp_weights[1].oracle()),
                                Input::Data(gdp_weights[2].oracle()),
                                Input::Data(gdp_weights[3].oracle()),
                                Input::F32(1e-6),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                ints(&[0, rht_mode, rht_mask], &[]),
                            ],
                        );
                        check_close(&format!("{label} portable"), &got, &result(&outcome, 0), 2e-2, 2e-2);
                    }
                }
            }

            // 2. gated_delta_project_convolved (Metal decode, RHT_MASK = 3).
            if device.backend() == BackendName::Metal {
                let c = 4usize;
                let channels = gdp_rows[0];
                let window_rows = c - 1 + 5;
                let banks = 2usize;
                let conv = uniform_values(channels * c, 460, 0.5);
                let launch = common::metal_launch::<gated_delta_project_convolved::Entry>;
                let mut spec = formed(
                    &device,
                    statics_on(
                        &device,
                        &[
                            ("H", d),
                            ("NK", nk),
                            ("NV", nv),
                            ("W", gw),
                            ("C", c),
                            ("QS", 0),
                            ("ZS", 0),
                            ("RHT", rht_mode),
                            ("RHT_MASK", 3),
                        ],
                    ),
                    d,
                )
                .with_param("LANES", 16)
                .with_param("TILED", 0)
                .with_launch_param(launch("batch"), "BATCH_SIMDGROUPS", 8)
                .with_launch_param(launch("batch"), "BATCH_ROWS", 2)
                .with_launch_param(launch("batch"), "BATCH_PARTS", 2);
                for gemv in ["gemv", "gemv_rows", "gemv_pair"] {
                    spec = spec
                        .with_launch_param(launch(gemv), "SIMDGROUPS", 8)
                        .with_launch_param(launch(gemv), "ROWS", 2);
                }
                let spec = with_matrix::<gated_delta_project_convolved::Entry>(
                    &device,
                    spec,
                    &[
                        ("NW", act.element()),
                        ("QW", gdp_reprs[0].resident(&device)),
                        ("GW", gdp_reprs[1].resident(&device)),
                        ("AW", gdp_reprs[2].resident(&device)),
                        ("BW", gdp_reprs[3].resident(&device)),
                        ("A", act.element()),
                    ],
                );
                let kernel = declared::prepared(
                    &device,
                    &gated_delta_project_convolved::native_entry_with(gated_delta_project_convolved::Elements {
                        NW: act.element(),
                        QW: gdp_reprs[0].resident(&device),
                        GW: gdp_reprs[1].resident(&device),
                        AW: gdp_reprs[2].resident(&device),
                        BW: gdp_reprs[3].resident(&device),
                        A: act.element(),
                    }),
                    &spec,
                )
                .unwrap();
                let rht_m_t = rht_masked_tag(&device, rht_mode, 3);
                for &rows in &[1usize, 2, 5] {
                    let mut rng = Rng::new(470 + rows as u64 + rht_mode as u64 * 10);
                    let hidden: Vec<f32> = (0..rows * d).map(|_| rng.symmetric() * 2.0).collect();
                    let slabs = crate::common::slab_tensor(
                        &device,
                        2,
                        banks as u64,
                        &[seismic::SlabRegion {
                            element: act.element(),
                            row_shape: vec![window_rows as u64, channels as u64],
                        }],
                    );
                    slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
                    let mut window = slabs.logical_region(0).unwrap();
                    let out = kernel
                        .call(&charges, gated_delta_project_convolved::Args {
                            hidden: &f32_tensor(&device, &[rows, d], &hidden),
                            input_norm: &norm_t,
                            qkv_weight: &gdp_t[0],
                            gate_weight: &gdp_t[1],
                            alpha_weight: &gdp_t[2],
                            beta_weight: &gdp_t[3],
                            convolution: &f32_tensor(&device, &[channels, c], &conv),
                            segments: &i32_tensor(&device, &[2, 2], &[0, rows as i32, rows as i32, rows as i32]),
                            stop: &i32_tensor(&device, &[1], &[0]),
                            previous_bank: &i32_tensor(&device, &[1], &[0]),
                            previous_tape: &i32_tensor(&device, &[1], &[0]),
                            following_bank: &i32_tensor(&device, &[1], &[1]),
                            window: &mut window,
                            epsilon: 1e-6,
                            qkv_scale: &no_scale(&device),
                            gate_scale: &no_scale(&device),
                            rht: &rht_m_t,
                            slab_banks: 2,
                        })
                        .unwrap();
                    let got = read_act(act, &out.r0);
                    let mut expected = Vec::with_capacity(rows * gdp_total);
                    for r in 0..rows {
                        let (normed, _) = rms_row(device.backend(), act, &hidden[r * d..(r + 1) * d], &norm, 1e-6);
                        let rotated = static_rht_row(act, &normed, rht_mode);
                        for seg in 0..4 {
                            let x = if seg < 2 { &rotated } else { &normed };
                            let x_op = gdp_weights[seg].operand_rows(x);
                            for n in 0..gdp_rows[seg] {
                                let (acc, _) = dot(&x_op, gdp_weights[seg].row(n));
                                expected.push(act.round(acc));
                            }
                        }
                    }
                    check_close(
                        &format!("Metal gated_delta_project_convolved RHT={rht_mode} M={rows}"),
                        &got,
                        &expected,
                        2e-2,
                        2e-2,
                    );
                }
            }

            // 3. attention_output.
            {
                let spec = with_matrix::<attention_output::Entry>(
                    &device,
                    attention_output_specialization_on(
                        &device,
                        &[("D", ao_d), ("Q", ao_q), ("W", ao_w), ("RHT", rht_mode)],
                        mapping,
                    ),
                    &[("OW", ao_weight.repr.resident(&device)), ("A", act.element())],
                );
                let kernel = declared::prepared(
                    &device,
                    &attention_output::native_entry_with(attention_output::Elements {
                        OW: ao_weight.repr.resident(&device),
                        A: act.element(),
                    }),
                    &spec,
                )
                .unwrap();
                for &rows in &[1usize, 2, 5, 17, 70] {
                    let mut rng = Rng::new(480 + rows as u64 + rht_mode as u64 * 10);
                    let hidden: Vec<f32> = (0..rows * ao_d).map(|_| rng.symmetric()).collect();
                    let gated: Vec<f32> = (0..rows * ao_k).map(|_| act.round(rng.symmetric())).collect();
                    let out = kernel
                        .call(&charges, attention_output::Args {
                            hidden: &f32_tensor(&device, &[rows, ao_d], &hidden),
                            inject: &no_inject(&device, rows as u64),
                            gated: &act_tensor(&device, act, &[rows, ao_q, ao_w], &gated),
                            output_weight: &ao_t,
                            unrounded: 0,
                            output_scale: &no_scale(&device),
                            output_bound: &absent_bound(&device),
                            rht: &rht_t,
                        })
                        .unwrap()
                        .value;
                    let got = read_f32(&out);
                    let mut expected = Vec::with_capacity(rows * ao_d);
                    for r in 0..rows {
                        let rotated = static_rht_row(act, &gated[r * ao_k..(r + 1) * ao_k], rht_mode);
                        let x_op = ao_weight.operand_rows(&rotated);
                        for n in 0..ao_d {
                            let (acc, _) = dot(&x_op, ao_weight.row(n));
                            let (_, value) = residual_output(act, acc, hidden[r * ao_d + n]);
                            expected.push(value);
                        }
                    }
                    let label = format!("{:?} attention_output RHT={rht_mode} M={rows}", device.backend());
                    check_close(&label, &got, &expected, 2e-2, 2e-2);
                    if rows == 1 && is_cpu(&device) {
                        let outcome = interpret(
                            &module,
                            "attention_output",
                            &[("OW", ao_weight.repr.storage()), ("A", registry::dense(DType::BF16))],
                            vec![
                                floats(&[rows, ao_d], &hidden),
                                floats(&[rows, 0], &[]),
                                activations(act, &[rows, ao_q, ao_w], &gated),
                                Input::Data(ao_weight.oracle()),
                                Input::I32(0),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                ints(&[0, rht_mode], &[]),
                            ],
                        );
                        check_close(&format!("{label} portable"), &got, &result(&outcome, 0), 2e-2, 2e-2);
                    }
                }
            }

            // 4. attention_project (6 segments, project_mode = 0 and 1).
            {
                let spec = attention_project_specialization_on(
                    &device,
                    &[
                        ("D", d),
                        ("Q", aq),
                        ("GR", ag),
                        ("K", ak),
                        ("V", av),
                        ("IQ", aiq),
                        ("IK", aik),
                        ("RHT", rht_mode),
                    ],
                    mapping,
                );
                let spec = with_matrix::<attention_project::Entry>(
                    &device,
                    spec,
                    &[
                        ("NW", Element::bf16()),
                        ("QW", ap_reprs[0].resident(&device)),
                        ("GW", ap_reprs[1].resident(&device)),
                        ("KW", ap_reprs[2].resident(&device)),
                        ("VW", ap_reprs[3].resident(&device)),
                        ("IQW", ap_reprs[4].resident(&device)),
                        ("IKW", ap_reprs[5].resident(&device)),
                        ("A", act.element()),
                        ("Y", act.element()),
                        ("IY", Element::f32()),
                    ],
                );
                let kernel = declared::prepared(
                    &device,
                    &attention_project::native_entry_with(attention_project::Elements {
                        NW: Element::bf16(),
                        QW: ap_reprs[0].resident(&device),
                        GW: ap_reprs[1].resident(&device),
                        KW: ap_reprs[2].resident(&device),
                        VW: ap_reprs[3].resident(&device),
                        IQW: ap_reprs[4].resident(&device),
                        IKW: ap_reprs[5].resident(&device),
                        A: act.element(),
                        Y: act.element(),
                        IY: Element::f32(),
                    }),
                    &spec,
                )
                .unwrap();
                for &rows in &[1usize, 2, 5, 17, 70] {
                    let mut rng = Rng::new(490 + rows as u64 + rht_mode as u64 * 10);
                    let hidden: Vec<f32> = (0..rows * d).map(|_| rng.symmetric() * 2.0).collect();
                    let out = kernel
                        .call(&charges, attention_project::Args {
                            hidden: &f32_tensor(&device, &[rows, d], &hidden),
                            input_norm: &norm_t,
                            query_weight: &ap_t[0],
                            gate_weight: &ap_t[1],
                            key_weight: &ap_t[2],
                            value_weight: &ap_t[3],
                            indexer_query_weight: &ap_t[4],
                            indexer_key_weight: &ap_t[5],
                            epsilon: 1e-6,
                            project_mode: 0,
                            query_scale: &no_scale(&device),
                            gate_scale: &no_scale(&device),
                            key_scale: &no_scale(&device),
                            value_scale: &no_scale(&device),
                            query_bound: &absent_bound(&device),
                            gate_bound: &absent_bound(&device),
                            key_bound: &absent_bound(&device),
                            value_bound: &absent_bound(&device),
                            indexer_query_bound: &absent_bound(&device),
                            indexer_key_bound: &absent_bound(&device),
                            rht: &rht_t,
                        })
                        .unwrap();
                    let got_segs = [
                        read_act(act, &out.r0),
                        read_act(act, &out.r1),
                        read_act(act, &out.r2),
                        read_act(act, &out.r3),
                        read_act(act, &out.r4),
                        read_f32(&out.r5),
                    ];
                    let mut expected: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::new());
                    for r in 0..rows {
                        let (normed, _) = rms_row(device.backend(), act, &hidden[r * d..(r + 1) * d], &norm, 1e-6);
                        let rotated = static_rht_row(act, &normed, rht_mode);
                        for seg in 0..6 {
                            let x_op = ap_weights[seg].operand_rows(&rotated);
                            for n in 0..ap_rows[seg] {
                                let (acc, _) = dot(&x_op, ap_weights[seg].row(n));
                                expected[seg].push(if seg == 5 { acc } else { act.round(acc) });
                            }
                        }
                    }
                    for seg in 0..6 {
                        let label = format!("{:?} attention_project seg {seg} RHT={rht_mode} M={rows}", device.backend());
                        check_close(&label, &got_segs[seg], &expected[seg], 2e-2, 2e-2);
                    }
                    if rows == 1 && is_cpu(&device) {
                        let outcome = interpret(
                            &module,
                            "attention_project",
                            &[
                                ("NW", registry::dense(DType::BF16)),
                                ("QW", ap_reprs[0].storage()),
                                ("GW", ap_reprs[1].storage()),
                                ("KW", ap_reprs[2].storage()),
                                ("VW", ap_reprs[3].storage()),
                                ("IQW", ap_reprs[4].storage()),
                                ("IKW", ap_reprs[5].storage()),
                                ("A", registry::dense(DType::BF16)),
                                ("Y", registry::dense(DType::BF16)),
                                ("IY", registry::dense(DType::F32)),
                            ],
                            vec![
                                floats(&[rows, d], &hidden),
                                activations(Act::Bf16, &[d], &norm),
                                Input::Data(ap_weights[0].oracle()),
                                Input::Data(ap_weights[1].oracle()),
                                Input::Data(ap_weights[2].oracle()),
                                Input::Data(ap_weights[3].oracle()),
                                Input::Data(ap_weights[4].oracle()),
                                Input::Data(ap_weights[5].oracle()),
                                Input::F32(1e-6),
                                Input::I32(0),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                ints(&[0, rht_mode], &[]),
                            ],
                        );
                        for seg in 0..6 {
                            check_close(
                                &format!("portable attention_project seg {seg} RHT={rht_mode}"),
                                &got_segs[seg],
                                &result(&outcome, seg),
                                2e-2,
                                2e-2,
                            );
                        }
                    }
                }
            }

            // 5. readout_head_rows.
            {
                let spec = readout_head_specialization_on(
                    &device,
                    &[("V", vocab), ("D", d), ("WS", 0), ("RHT", rht_mode)],
                    mapping,
                );
                let spec = if is_cpu(&device) {
                    spec.with_static("WS", 0)
                } else {
                    spec
                };
                let spec = with_matrix::<readout_head_rows::Entry>(
                    &device,
                    spec,
                    &[("NW", Element::bf16()), ("OW", head_weight.repr.resident(&device)), ("A", act.element())],
                );
                let kernel = declared::prepared(
                    &device,
                    &readout_head_rows::native_entry_with(readout_head_rows::Elements {
                        NW: Element::bf16(),
                        OW: head_weight.repr.resident(&device),
                        A: act.element(),
                    }),
                    &spec,
                )
                .unwrap();
                for &outputs in &[1usize, 2, 5, 17, 70] {
                    let rows = outputs + 1;
                    let mut rng = Rng::new(500 + outputs as u64 + rht_mode as u64 * 10);
                    let hidden: Vec<f32> = (0..rows * d).map(|_| rng.symmetric() * 2.0).collect();
                    let out_rows: Vec<i32> = (0..outputs).map(|i| ((i * 3 + 1) % rows) as i32).collect();
                    let out = kernel
                        .call(&charges, readout_head_rows::Args {
                            hidden: &f32_tensor(&device, &[rows, d], &hidden),
                            norm: &norm_t,
                            weight: &head_t,
                            out_rows: &i32_tensor(&device, &[outputs], &out_rows),
                            epsilon: 1e-6,
                            softcap: 0.0,
                            weight_scale: &no_scale(&device),
                            rht: &rht_t,
                        })
                        .unwrap()
                        .value;
                    let got = read_f32(&out);
                    let mut expected = Vec::with_capacity(outputs * vocab);
                    for &src in &out_rows {
                        let s = src as usize;
                        let (normed, _) = rms_row(device.backend(), act, &hidden[s * d..(s + 1) * d], &norm, 1e-6);
                        let rotated = static_rht_row(act, &normed, rht_mode);
                        let x_op = head_weight.operand_rows(&rotated);
                        for n in 0..vocab {
                            let (acc, _) = dot(&x_op, head_weight.row(n));
                            expected.push(acc);
                        }
                    }
                    let label = format!("{:?} readout_head_rows RHT={rht_mode} O={outputs}", device.backend());
                    check_close(&label, &got, &expected, 2e-2, 2e-2);
                    if outputs == 1 && is_cpu(&device) {
                        let outcome = interpret(
                            &module,
                            "readout_head_rows",
                            &[
                                ("NW", registry::dense(DType::BF16)),
                                ("OW", head_weight.repr.storage()),
                                ("A", registry::dense(DType::BF16)),
                            ],
                            vec![
                                floats(&[rows, d], &hidden),
                                activations(Act::Bf16, &[d], &norm),
                                Input::Data(head_weight.oracle()),
                                ints(&[outputs], &out_rows),
                                Input::F32(1e-6),
                                Input::F32(0.0),
                                floats(&[0], &[]),
                                ints(&[0, rht_mode], &[]),
                            ],
                        );
                        check_close(&format!("{label} portable"), &got, &result(&outcome, 0), 2e-2, 2e-2);
                    }
                }
            }

            // 6. readout_project_rows (I = 0 full vocab AND I = 1 shortlist).
            for &(indexed, s_cols) in &[(0usize, vocab), (1usize, 32usize)] {
                let statics = [
                    ("V", vocab),
                    ("D", d),
                    ("S", s_cols),
                    ("I", indexed),
                    ("WS", 0),
                    ("RHT", rht_mode),
                    ("COARSE", 0),
                ];
                let spec = if is_cpu(&device) {
                    statics
                        .iter()
                        .filter(|(name, _)| matches!(*name, "I" | "WS" | "RHT" | "COARSE"))
                        .fold(NativeSpecialization::new(), |spec, (name, value)| spec.with_static(*name, *value as u64))
                        .with_param("INT8", 0)
                } else {
                    scoped_projection_specialization_on::<readout_project_rows::Entry>(
                        &device,
                        &statics,
                        mapping,
                        false,
                    )
                };
                let kernel = declared::prepared(
                    &device,
                    &readout_project_rows::native_entry_with(readout_project_rows::Elements {
                        A: act.element(),
                        OW: head_weight.repr.resident(&device),
                    }),
                    &spec,
                )
                .unwrap();
                for &rows in &[1usize, 2, 5, 17, 70] {
                    let mut rng = Rng::new(510 + rows as u64 + rht_mode as u64 * 10 + indexed as u64);
                    let features: Vec<f32> = (0..rows * d).map(|_| act.round(rng.symmetric())).collect();
                    let token_rows_vals: Vec<i32> = if indexed == 1 {
                        (0..rows * s_cols).map(|i| ((i * 19 + 7) % vocab) as i32).collect()
                    } else {
                        Vec::new()
                    };
                    let token_rows = i32_tensor(&device, &[rows, indexed, s_cols], &token_rows_vals);
                    let out = kernel
                        .call(&charges, readout_project_rows::Args {
                            features: &act_tensor(&device, act, &[rows, d], &features),
                            weight: &head_t,
                            token_rows: &token_rows,
                            weight_scale: &no_scale(&device),
                            softcap: 0.0,
                            rht: &rht_t,
                            coarse: &no_rht(&device),
                        })
                        .unwrap()
                        .value;
                    let got = read_f32(&out);
                    let mut expected = Vec::with_capacity(rows * s_cols);
                    for r in 0..rows {
                        let rotated = static_rht_row(act, &features[r * d..(r + 1) * d], rht_mode);
                        let x_op = head_weight.operand_rows(&rotated);
                        for col in 0..s_cols {
                            let row_idx = if indexed == 1 {
                                token_rows_vals[r * s_cols + col] as usize
                            } else {
                                col
                            };
                            let (acc, _) = dot(&x_op, head_weight.row(row_idx));
                            expected.push(acc);
                        }
                    }
                    check_close(
                        &format!("{:?} readout_project_rows I={indexed} RHT={rht_mode} M={rows}", device.backend()),
                        &got,
                        &expected,
                        2e-2,
                        2e-2,
                    );
                }
            }
        }
    }
}

/// Fused static `RHT` (`0`: identity, `1`: universal fixed `RHT256_NEG_MASK`,
/// `2`: pure `WHT256`) in `dense_expand` and `project_rows` across BF16,
/// `Q4_K`, and Elastic trellis (`el4`, `el6`) weights matches:
/// 1. the host reference (`rms_row -> static_rht_row -> dot`),
/// 2. unfused device `block_fwht_256` + `project_rows(RHT=0)` (for `project_rows`)
///    and `readout_features_rows -> block_fwht_256 -> project_rows(RHT=0) -> glu`
///    (for `dense_expand`), and
/// 3. the portable Seismic interpreter body,
/// across decode and prefill row classes (`1, 2, 5, 17, 70`) on every available
/// backend (GPU + CPU).
#[test]
fn dense_expand_and_project_rows_fused_static_rht_parity() {
    use magnitude_kernels::block_fwht_256;

    let module = crate::common::kernels();
    let act = Act::Bf16;
    let h = 256usize;
    let f = 128usize;
    let norm = norm_values(h, 601);
    let mapping = gemm_mapping(64, 64, 1);

    let check_close = |label: &str, got: &[f32], want: &[f32], rel_tol: f64, abs_tol: f64| {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let (rel, worst) = relative_difference(
            &want.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            &got.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        assert!(
            rel <= rel_tol || worst <= abs_tol,
            "{label}: rel={rel:.3e} (tol {rel_tol:.1e}), worst={worst:.3e} (tol {abs_tol:.1e})"
        );
    };

    let reprs = [
        Repr::Bf16,
        Repr::Q4k,
        Repr::gguf(Encoding::Elastic4),
        Repr::gguf(Encoding::Elastic6),
    ];

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let norm_t = bf16_norm(&device, &norm);
        let fwht_k = declared::prepared(
            &device,
            &block_fwht_256::native_entry_with(block_fwht_256::Elements { A: act.element() }),
            &NativeSpecialization::default(),
        )
        .unwrap();
        let pre_norm_statics = if is_cpu(&device) {
            NativeSpecialization::new()
        } else {
            NativeSpecialization::new()
                .with_static("D", h as u64)
                .with_static("PT", 1)
                .with_static("NM", h as u64)
        };
        let pre_norm_k = declared::prepared(
            &device,
            &readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: Element::bf16(),
                A: act.element(),
            }),
            &pre_norm_statics,
        )
        .unwrap();

        let fwht_args_for = |mode: usize| -> (u64, u32, u32) {
            match mode {
                1 => (0x5248_5432u64, 0u32, 0u32),
                2 => (0u64, 0u32, 2u32),
                _ => unreachable!(),
            }
        };

        for (idx, &repr) in reprs.iter().enumerate() {
            let gate_w = weight(repr, f, h, 610 + idx as u64 * 3, 0.5);
            let up_w = weight(repr, f, h, 611 + idx as u64 * 3, 0.5);
            let proj_w = weight(repr, f, h, 612 + idx as u64 * 3, 0.5);
            let gate_t = gate_w.tensor(&device);
            let up_t = up_w.tensor(&device);
            let proj_t = proj_w.tensor(&device);

            // Unfused RHT=0 `project_rows` kernel (Y = f32) for direct device-to-device parity.
            let unfused_proj_kernel = |w_t_elem: Element, y_elem: Element| {
                let elements = || project_rows::Elements {
                    A: act.element(),
                    W: w_t_elem,
                    Y: y_elem,
                };
                let implementation = seismic::generated::native_offered::<project_rows::Entry>(
                    &device,
                    project_rows::native_entry_with(elements()).elements(),
                )
                .unwrap()
                .unwrap();
                let statics = [("G", 1usize), ("K", h), ("N", f), ("WS", 0), ("WB", 0), ("RHT", 0)]
                    .into_iter()
                    .filter(|(name, _)| {
                        implementation
                            .implementation()
                            .statics
                            .iter()
                            .any(|declared| declared == name)
                    })
                    .fold(NativeSpecialization::new(), |spec, (name, value)| {
                        spec.with_static(name, value as u64)
                    });
                let spec = implementation.reference_specialization(&statics).unwrap();
                declared::prepared(&device, &project_rows::native_entry_with(elements()), &spec)
                    .unwrap()
            };
            let proj_rht0_f32 = unfused_proj_kernel(repr.resident(&device), Element::f32());
            let proj_rht0_bf16 = unfused_proj_kernel(repr.resident(&device), Element::bf16());

            for rht_mode in [0usize, 1usize, 2usize] {
                let rht_t = rht_tag(&device, rht_mode);

                // 1. `dense_expand` with static `RHT` in {0, 1, 2}.
                let expand_spec = dense_expand_specialization_on(
                    &device,
                    &[("H", h), ("F", f), ("RHT", rht_mode)],
                    mapping,
                );
                let expand_spec = with_matrix::<dense_expand::Entry>(
                    &device,
                    expand_spec,
                    &[
                        ("NW", Element::bf16()),
                        ("GW", repr.resident(&device)),
                        ("UW", repr.resident(&device)),
                        ("A", act.element()),
                    ],
                );
                let expand_kernel = declared::prepared(
                    &device,
                    &dense_expand::native_entry_with(dense_expand::Elements {
                        NW: Element::bf16(),
                        GW: repr.resident(&device),
                        UW: repr.resident(&device),
                        A: act.element(),
                    }),
                    &expand_spec,
                )
                .unwrap();

                for &outputs in &[1usize, 2, 5, 17, 70] {
                    let rows = outputs + 1;
                    let mut rng = Rng::new(700 + outputs as u64 + rht_mode as u64 * 17 + idx as u64 * 31);
                    let residual: Vec<f32> = (0..rows * h).map(|_| rng.symmetric() * 2.0).collect();
                    let out_rows: Vec<i32> = (0..outputs).map(|i| ((i * 3 + 1) % rows) as i32).collect();
                    let res_t = f32_tensor(&device, &[rows, h], &residual);
                    let out_rows_t = i32_tensor(&device, &[outputs], &out_rows);
                    let out = expand_kernel
                        .call(
                            &charges,
                            dense_expand::Args {
                                residual: &res_t,
                                norm: &norm_t,
                                gate_weight: &gate_t,
                                up_weight: &up_t,
                                out_rows: &out_rows_t,
                                eps: 1e-6,
                                activation: 0,
                                glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                                gate_scale: &no_scale(&device),
                                up_scale: &no_scale(&device),
                                gate_bound: &absent_bound(&device),
                                up_bound: &absent_bound(&device),
                                rht: &rht_t,
                            },
                        )
                        .unwrap()
                        .value;
                    let got = read_act(act, &out);

                    // Host reference: RMSNorm -> static RHT -> gate & up dots -> SiLU(gate) * up.
                    let mut expected = Vec::with_capacity(outputs * f);
                    for &src in &out_rows {
                        let s = src as usize;
                        let (normed, _) = rms_row(device.backend(), act, &residual[s * h..(s + 1) * h], &norm, 1e-6);
                        let rotated = static_rht_row(act, &normed, rht_mode);
                        let xg = gate_w.operand_rows(&rotated);
                        let xu = up_w.operand_rows(&rotated);
                        for col in 0..f {
                            let (g, _) = dot(&xg, gate_w.row(col));
                            let (u, _) = dot(&xu, up_w.row(col));
                            let g = act.round(g);
                            let u = act.round(u);
                            expected.push(act.round(act.round(silu(g)) * u));
                        }
                    }
                    let label = format!("{:?} dense_expand {repr:?} RHT={rht_mode} O={outputs}", device.backend());
                    check_close(&label, &got, &expected, 2e-2, 2e-2);

                    // Direct unfused device parity (`readout_features_rows -> block_fwht_256 -> project_rows(RHT=0) -> SiLU*mul`).
                    if rht_mode != 0 && matches!(outputs, 1 | 17) {
                        let res_3d = f32_tensor(&device, &[rows, 1, h], &residual);
                        let normed_t = pre_norm_k
                            .call(
                                &charges,
                                readout_features_rows::Args {
                                    hidden: &res_3d,
                                    norm: &norm_t,
                                    out_rows: &out_rows_t,
                                    epsilon: 1e-6,
                                },
                            )
                            .unwrap()
                            .value;
                        let (seed, layer, role) = fwht_args_for(rht_mode);
                        let mut rot_t = act_tensor(&device, act, &[outputs, h], &vec![0.0f32; outputs * h]);
                        fwht_k
                            .call(
                                &charges,
                                block_fwht_256::Args {
                                    input: &normed_t,
                                    seed,
                                    layer,
                                    role,
                                    block_offset: 0,
                                    result: &mut rot_t,
                                },
                            )
                            .unwrap();
                        let g_unfused = read_act(
                            act,
                            &proj_rht0_bf16
                                .call(
                                    &charges,
                                    project_rows::Args {
                                        source: &rot_t,
                                        weight: &gate_t,
                                        weight_scale: &no_scale(&device),
                                        weight_bound: &absent_bound(&device),
                                        rht: &no_rht(&device),
                                    },
                                )
                                .unwrap()
                                .value,
                        );
                        let u_unfused = read_act(
                            act,
                            &proj_rht0_bf16
                                .call(
                                    &charges,
                                    project_rows::Args {
                                        source: &rot_t,
                                        weight: &up_t,
                                        weight_scale: &no_scale(&device),
                                        weight_bound: &absent_bound(&device),
                                        rht: &no_rht(&device),
                                    },
                                )
                                .unwrap()
                                .value,
                        );
                        let unfused_glu: Vec<f32> = g_unfused
                            .iter()
                            .zip(&u_unfused)
                            .map(|(&g, &u)| act.round(act.round(silu(g)) * u))
                            .collect();
                        check_close(&format!("{label} vs unfused"), &got, &unfused_glu, 2e-2, 2e-2);
                    }

                    // Cross-check portable Seismic body on CPU for M=1 (BF16 keeps debug interpreter fast).
                    if outputs == 1 && is_cpu(&device) && repr == Repr::Bf16 {
                        let outcome = interpret(
                            &module,
                            "dense_expand",
                            &[
                                ("NW", registry::dense(DType::BF16)),
                                ("GW", repr.storage()),
                                ("UW", repr.storage()),
                                ("A", registry::dense(DType::BF16)),
                            ],
                            vec![
                                floats(&[rows, h], &residual),
                                activations(Act::Bf16, &[h], &norm),
                                Input::Data(gate_w.oracle()),
                                Input::Data(up_w.oracle()),
                                ints(&[outputs], &out_rows),
                                Input::F32(1e-6),
                                Input::I32(0),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                floats(&[0], &[]),
                                ints(&[0, 0], &[]),
                                ints(&[0, rht_mode], &[]),
                            ],
                        );
                        check_close(&format!("{label} portable"), &got, &result(&outcome, 0), 2e-2, 2e-2);
                    }
                }

                // 2. `project_rows` with static `RHT` in {0, 1, 2} (Y = f32 for all reprs, plus Y = bf16 for Bf16 & Elastic4).
                let y_elems: &[Element] = if repr == Repr::Bf16 || repr == Repr::gguf(Encoding::Elastic4) {
                    &[Element::f32(), Element::bf16()]
                } else {
                    &[Element::f32()]
                };
                for &y_elem in y_elems {
                    let elements = || project_rows::Elements {
                        A: act.element(),
                        W: repr.resident(&device),
                        Y: y_elem,
                    };
                    let implementation = seismic::generated::native_offered::<project_rows::Entry>(
                        &device,
                        project_rows::native_entry_with(elements()).elements(),
                    )
                    .unwrap()
                    .unwrap();
                    let statics = [("G", 1usize), ("K", h), ("N", f), ("WS", 0), ("WB", 0), ("RHT", rht_mode)]
                        .into_iter()
                        .filter(|(name, _)| {
                            implementation
                                .implementation()
                                .statics
                                .iter()
                                .any(|declared| declared == name)
                        })
                        .fold(NativeSpecialization::new(), |spec, (name, value)| {
                            spec.with_static(name, value as u64)
                        });
                    let spec = implementation.reference_specialization(&statics).unwrap();
                    let proj_kernel = declared::prepared(
                        &device,
                        &project_rows::native_entry_with(elements()),
                        &spec,
                    )
                    .unwrap();

                    for &rows in &[1usize, 2, 5, 17, 70] {
                        let mut rng = Rng::new(800 + rows as u64 + rht_mode as u64 * 19 + idx as u64 * 37);
                        let source: Vec<f32> = (0..rows * h).map(|_| act.round(rng.symmetric())).collect();
                        let src_t = act_tensor(&device, act, &[rows, h], &source);
                        let out = proj_kernel
                            .call(
                                &charges,
                                project_rows::Args {
                                    source: &src_t,
                                    weight: &proj_t,
                                    weight_scale: &no_scale(&device),
                                    weight_bound: &absent_bound(&device),
                                    rht: &rht_t,
                                },
                            )
                            .unwrap()
                            .value;
                        let got = if y_elem == Element::f32() {
                            read_f32(&out)
                        } else {
                            read_act(act, &out)
                        };

                        let mut expected = Vec::with_capacity(rows * f);
                        for r in 0..rows {
                            let rotated = static_rht_row(act, &source[r * h..(r + 1) * h], rht_mode);
                            let x_op = proj_w.operand_rows(&rotated);
                            for col in 0..f {
                                let (acc, _) = dot(&x_op, proj_w.row(col));
                                expected.push(if y_elem == Element::f32() { acc } else { act.round(acc) });
                            }
                        }
                        let label = format!(
                            "{:?} project_rows {repr:?} Y={} RHT={rht_mode} M={rows}",
                            device.backend(),
                            y_elem.name()
                        );
                        check_close(&label, &got, &expected, 2e-2, 2e-2);

                        // Direct unfused device parity: `block_fwht_256 -> project_rows(RHT=0)`.
                        if rht_mode != 0 {
                            let (seed, layer, role) = fwht_args_for(rht_mode);
                            let mut rot_t = act_tensor(&device, act, &[rows, h], &vec![0.0f32; rows * h]);
                            fwht_k
                                .call(
                                    &charges,
                                    block_fwht_256::Args {
                                        input: &src_t,
                                        seed,
                                        layer,
                                        role,
                                        block_offset: 0,
                                        result: &mut rot_t,
                                    },
                                )
                                .unwrap();
                            let ref_k = if y_elem == Element::f32() {
                                &proj_rht0_f32
                            } else {
                                &proj_rht0_bf16
                            };
                            let unfused_t = ref_k
                                .call(
                                    &charges,
                                    project_rows::Args {
                                        source: &rot_t,
                                        weight: &proj_t,
                                        weight_scale: &no_scale(&device),
                                        weight_bound: &absent_bound(&device),
                                        rht: &no_rht(&device),
                                    },
                                )
                                .unwrap()
                                .value;
                            let unfused = if y_elem == Element::f32() {
                                read_f32(&unfused_t)
                            } else {
                                read_act(act, &unfused_t)
                            };
                            check_close(&format!("{label} vs unfused"), &got, &unfused, 1e-2, 1e-2);
                        }

                        // Cross-check portable Seismic body on CPU for M=1, Y=f32 (BF16 keeps debug interpreter fast).
                        if rows == 1
                            && y_elem == Element::f32()
                            && is_cpu(&device)
                            && repr == Repr::Bf16
                        {
                            let outcome = interpret(
                                &module,
                                "project_rows",
                                &[
                                    ("A", registry::dense(DType::BF16)),
                                    ("W", repr.storage()),
                                    ("Y", registry::dense(DType::F32)),
                                ],
                                vec![
                                    activations(act, &[rows, h], &source),
                                    Input::Data(proj_w.oracle()),
                                    floats(&[0], &[]),
                                    floats(&[0], &[]),
                                    ints(&[0, rht_mode], &[]),
                                ],
                            );
                            check_close(&format!("{label} portable"), &got, &result(&outcome, 0), 2e-2, 2e-2);
                        }
                    }
                }
            }
        }
    }
}
