//! Kernel-level golden harness for bit-exact refactoring of the native kernels.
//!
//! For every entry of the selected families it forms the native
//! implementation of the opened device's backend at a covering sample of the
//! declared parameter configurations (every configuration when the domain is
//! small; otherwise the defaults, each single-parameter variation and a fixed
//! pseudo-random sample, all filtered by `where`), runs representative shapes
//! at the real Qwen3.5 geometry (real 4B GGUF weights where the model has
//! them), and hashes every result and every `&mut` argument after the call.
//! `record` writes the hashes (running each call twice to reject
//! nondeterministic outputs); `compare` requires identical hashes for the
//! same key set.
//!
//! Sources are read from `kernels/` under the run-time `CARGO_MANIFEST_DIR`
//! through the dynamic API, so a record, an edit of the kernel sources and a
//! compare run use one test binary.
//!
//! ```text
//! GOLDEN_MODE=record|compare GOLDEN_DIR=<dir> GOLDEN_FAMILIES=projection,readout \
//!   [GOLDEN_ENTRIES=dense_expand,...] [GOLDEN_GGUF=<Qwen3.5-4B-Q4_K_M.gguf>] \
//!   cargo test --release -p magnitude-kernels --test golden -- --ignored --nocapture
//! ```
//!
//! Families: projection, attention, recurrent, readout, routed, sampling,
//! import, state, vision, plus `library` (every entry built on the projection
//! library) and `all`.

use magnitude_ggml::Encoding;
use seismic::dynamic::{
    Error, Function, Module, Scalar, SignatureType, Tensor, TensorAccess, Value,
};
use seismic::{
    BackendName, Device, Element, Layout, NativeSpecialization, SlabFill, SlabRegion, SlabTensor,
};
use seismic_lang::checked::{CheckedModule, NativeImplementation, NativeSpecializationError};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::{bf16_round, f16_bits};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::rc::Rc;

mod common;
mod gguf_formats;

use gguf_formats::{Format, Rng};

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

impl Rng {
    /// The generator for `seed` as golden's records were drawn: the seed
    /// keyed straight into the state, without `new`'s step.
    fn keyed(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn below(&mut self, bound: usize) -> usize {
        self.next() as usize % bound
    }
}

/// Activation-like values: uniform spread plus a few large channels, as real
/// hidden states carry.
fn activations(rng: &mut Rng, rows: usize, width: usize, scale: f32) -> Vec<f32> {
    let outliers = [width / 7, width / 3, width / 2 + 1, width - 5];
    (0..rows * width)
        .map(|index| {
            let value = rng.uniform(-1.0, 1.0) * scale;
            if width > 64 && outliers.contains(&(index % width)) {
                value * 40.0
            } else {
                value
            }
        })
        .collect()
}

fn uniform(rng: &mut Rng, count: usize, low: f32, high: f32) -> Vec<f32> {
    (0..count)
        .map(|_| low + (high - low) * (rng.uniform(-1.0, 1.0) + 1.0) * 0.5)
        .collect()
}

fn dense_bytes(element: Element, values: &[f32]) -> Vec<u8> {
    match element.name() {
        "f32" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        "bf16" => values
            .iter()
            .flat_map(|v| ((bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        "f16" => values
            .iter()
            .flat_map(|v| f16_bits(*v).to_le_bytes())
            .collect(),
        other => panic!("no dense encoding for {other}"),
    }
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A 128-bit content hash (two independent multiply-xorshift lanes over
/// 8-byte words, then the length).
fn hash(bytes: &[u8]) -> String {
    let mix = |mut x: u64| {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
        x ^ (x >> 33)
    };
    let (mut a, mut b) = (0x243f_6a88_85a3_08d3u64, 0x1319_8a2e_0370_7344u64);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        a = mix(a ^ word).wrapping_add(0x9e37_79b9_7f4a_7c15);
        b = mix(b.rotate_left(29) ^ word.wrapping_mul(0x2545_f491_4f6c_dd1d));
    }
    let mut tail = [0u8; 8];
    tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    let word = u64::from_le_bytes(tail);
    a = mix(a ^ word ^ bytes.len() as u64);
    b = mix(b ^ word.rotate_left(17) ^ (bytes.len() as u64).wrapping_mul(3));
    format!("{a:016x}{b:016x}")
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// The magnitude of synthetic weights' values, packed and dense.
const WEIGHT_SCALE: f32 = 0.04;

/// The formats `repack_weight` covers.
const REPACKED: [Format; 5] = [
    Format::Q4K,
    Format::Q5K,
    Format::Q6K,
    Format::Q8,
    Format::IQ4_XS,
];

impl Format {
    /// The format of GGUF tensor type `kind`.
    fn from_gguf(kind: u32) -> Self {
        Format::rounded(Encoding::from_id(kind).unwrap_or_else(|| panic!("GGUF type {kind}")))
    }
}

/// The tensors of a GGUF file, read on demand.
struct Gguf {
    path: PathBuf,
    data: u64,
    tensors: HashMap<String, (u32, Vec<u64>, u64)>,
}

impl Gguf {
    fn open(path: &Path) -> Self {
        let mut file = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        // The header of the pinned file (metadata incl. the tokenizer) is ~10 MB.
        let mut bytes = vec![0u8; 32 << 20];
        let read = file.read(&mut bytes).unwrap();
        let mut at = 0usize;
        let take = |n: usize, at: &mut usize| {
            let slice = bytes[*at..*at + n].to_vec();
            *at += n;
            slice
        };
        let u32_at = |b: Vec<u8>| u32::from_le_bytes(b.try_into().unwrap());
        let u64_at = |b: Vec<u8>| u64::from_le_bytes(b.try_into().unwrap());
        assert_eq!(take(4, &mut at), b"GGUF");
        take(4, &mut at);
        let count = u64_at(take(8, &mut at));
        let metadata = u64_at(take(8, &mut at));
        fn skip(kind: u32, at: &mut usize, bytes: &[u8]) -> Option<u64> {
            let u32v = |at: &mut usize| {
                let v = u32::from_le_bytes(bytes[*at..*at + 4].try_into().unwrap());
                *at += 4;
                v
            };
            let u64v = |at: &mut usize| {
                let v = u64::from_le_bytes(bytes[*at..*at + 8].try_into().unwrap());
                *at += 8;
                v
            };
            match kind {
                0 | 1 | 7 => {
                    *at += 1;
                    Some(u64::from(bytes[*at - 1]))
                }
                2 | 3 => {
                    *at += 2;
                    None
                }
                4 | 5 | 6 => Some(u64::from(u32v(at))),
                8 => {
                    let n = u64v(at) as usize;
                    *at += n;
                    None
                }
                9 => {
                    let inner = u32v(at);
                    let n = u64v(at);
                    for _ in 0..n {
                        skip(inner, at, bytes);
                    }
                    None
                }
                10 | 11 | 12 => Some(u64v(at)),
                other => panic!("GGUF metadata type {other}"),
            }
        }
        let string = |at: &mut usize, bytes: &[u8]| {
            let n = u64::from_le_bytes(bytes[*at..*at + 8].try_into().unwrap()) as usize;
            *at += 8;
            let s = String::from_utf8(bytes[*at..*at + n].to_vec()).unwrap();
            *at += n;
            s
        };
        let mut alignment = 32u64;
        for _ in 0..metadata {
            let key = string(&mut at, &bytes);
            let kind = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            at += 4;
            let value = skip(kind, &mut at, &bytes);
            if key == "general.alignment" {
                alignment = value.unwrap();
            }
        }
        let mut tensors = HashMap::new();
        for _ in 0..count {
            let name = string(&mut at, &bytes);
            let rank = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            at += 4;
            let dims = (0..rank)
                .map(|_| {
                    let v = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                    at += 8;
                    v
                })
                .collect::<Vec<_>>();
            let kind = u32_at(bytes[at..at + 4].to_vec());
            at += 4;
            let offset = u64_at(bytes[at..at + 8].to_vec());
            at += 8;
            tensors.insert(name, (kind, dims, offset));
        }
        assert!(at <= read, "GGUF header exceeds the read window");
        let data = (at as u64).div_ceil(alignment) * alignment;
        Self {
            path: path.to_path_buf(),
            data,
            tensors,
        }
    }

    fn read(&self, offset: u64, len: usize) -> Vec<u8> {
        let mut file = File::open(&self.path).unwrap();
        file.seek(SeekFrom::Start(self.data + offset)).unwrap();
        let mut bytes = vec![0u8; len];
        file.read_exact(&mut bytes).unwrap();
        bytes
    }

    /// Rows [first, first + rows) of a quantized matrix (GGUF dims [K, N]):
    /// (format, K, external bytes).
    fn rows(&self, name: &str, first: usize, rows: usize) -> (Format, usize, Vec<u8>) {
        let (kind, dims, offset) = &self.tensors[name];
        let format = Format::from_gguf(*kind);
        let k = dims[0] as usize;
        let row_bytes = k / format.block_values() * format.block_bytes();
        (
            format,
            k,
            self.read(offset + (first * row_bytes) as u64, rows * row_bytes),
        )
    }

    fn f32s(&self, name: &str) -> Vec<f32> {
        let (kind, dims, offset) = &self.tensors[name];
        assert_eq!(*kind, 0, "{name} is not F32");
        let n = dims.iter().product::<u64>() as usize;
        self.read(*offset, 4 * n)
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

/// One argument. Shared tensors are uploaded once per case; mutable ones
/// are recreated from their bytes for every run.
#[derive(Clone)]
enum Arg {
    Shared(Tensor),
    Mutable {
        element: Element,
        shape: Vec<u64>,
        bytes: Vec<u8>,
    },
    Region {
        banks: Rc<Banks>,
        region: usize,
    },
    Scalar(Scalar),
}

const SLAB_BANKS: u64 = 2;

struct Banks {
    count: u64,
    regions: Vec<(SlabRegion, Vec<u8>)>,
}

/// One call shape.
struct Case {
    label: String,
    args: Vec<Arg>,
}

/// Element bindings and static dimensions shared by a list of cases.
struct Variant {
    label: String,
    elements: Vec<(&'static str, Element)>,
    statics: Vec<(&'static str, u64)>,
    /// Configurations to run: every sampled one (true) or the first three.
    every_configuration: bool,
    cases: Vec<Case>,
}

struct Ctx {
    device: Device,
    /// What its tensors and kernels allocate through: the device's tallies.
    charges: seismic::Charges,
    backend: BackendName,
    gguf: Option<Gguf>,
    /// Resident real weights by (tensor name, rows).
    weights: std::cell::RefCell<HashMap<(String, usize), (Tensor, Format)>>,
}

impl Ctx {
    fn layout(&self) -> Layout {
        self.backend.resident_layout()
    }
    fn tensor(&self, element: Element, shape: &[u64], bytes: &[u8]) -> Tensor {
        Tensor::from_host(&self.charges, element, shape, bytes)
            .unwrap_or_else(|e| panic!("upload {} {shape:?}: {e}", element.name()))
    }
    fn dense(&self, element: Element, shape: &[u64], values: &[f32]) -> Arg {
        Arg::Shared(self.tensor(element, shape, &dense_bytes(element, values)))
    }
    fn dense_mut(&self, element: Element, shape: &[u64], values: &[f32]) -> Arg {
        Arg::Mutable {
            element,
            shape: shape.to_vec(),
            bytes: dense_bytes(element, values),
        }
    }
    fn slabs(&self, banks: &Banks) -> SlabTensor {
        let regions = banks
            .regions
            .iter()
            .map(|(region, _)| region.clone())
            .collect::<Vec<_>>();
        let slabs = common::slab_tensor(&self.device, SLAB_BANKS, banks.count, &regions);
        for start in (0..banks.count).step_by(SLAB_BANKS as usize) {
            slabs.add_slab(SlabFill::Zeroed).unwrap();
            let end = banks.count.min(start + SLAB_BANKS);
            for (region, (_, bytes)) in banks.regions.iter().enumerate() {
                let bank_bytes = bytes.len() / banks.count as usize;
                slabs
                    .region_rows(region, start, end - start)
                    .unwrap()
                    .write_from_host(&bytes[start as usize * bank_bytes..end as usize * bank_bytes])
                    .unwrap();
            }
        }
        slabs
    }
    fn ints(&self, shape: &[u64], values: &[i32]) -> Arg {
        Arg::Shared(self.tensor(Element::i32(), shape, &i32_bytes(values)))
    }
    fn absent<const RANK: usize>(&self) -> Arg {
        self.dense(f32e(), &[0; RANK], &[])
    }
    fn no_port(&self) -> Arg {
        self.ints(&[0, 0], &[])
    }
    fn no_inject(&self, rows: usize) -> Arg {
        self.dense(f32e(), &[rows as u64, 0], &[])
    }
    fn resident(&self, format: Format) -> Element {
        format.element(self.layout())
    }
    /// A resident packed weight of `shape` from external GGUF bytes.
    fn packed(&self, format: Format, shape: &[u64], external: &[u8]) -> Tensor {
        let resident = self.resident(format);
        let bytes = resident
            .repack_host(format.source(), shape, external)
            .unwrap_or_else(|| panic!("{format:?} {shape:?} repack"));
        self.tensor(resident, shape, &bytes)
    }
    /// A dense weight of `shape` holding the decoded values of a packed one.
    /// A dense weight of `shape` with GGUF-like magnitudes (the host decode
    /// of a packed weight is far too slow at model widths).
    fn dense_weight(&self, shape: &[u64], seed: u64, element: Element) -> Tensor {
        let mut rng = Rng::keyed(seed);
        let values = uniform(
            &mut rng,
            shape.iter().product::<u64>() as usize,
            -WEIGHT_SCALE,
            WEIGHT_SCALE,
        );
        self.tensor(element, shape, &dense_bytes(element, &values))
    }
    fn gguf(&self) -> &Gguf {
        self.gguf
            .as_ref()
            .expect("GOLDEN_GGUF names the pinned Qwen3.5-4B Q4_K_M file")
    }
    /// Rows of a real GGUF matrix, resident; or a dense weight of its shape.
    fn real(&self, name: &str, rows: usize, dense: Option<Element>) -> (Tensor, Format) {
        let (kind, dims, _) = &self.gguf().tensors[name];
        let (format, k) = (Format::from_gguf(*kind), dims[0]);
        if let Some(element) = dense {
            let shape = [rows as u64, k];
            return (
                self.dense_weight(&shape, name.len() as u64 * 131 + rows as u64, element),
                format,
            );
        }
        let key = (name.to_string(), rows);
        if let Some(cached) = self.weights.borrow().get(&key) {
            return cached.clone();
        }
        let (format, k, external) = self.gguf().rows(name, 0, rows);
        let weight = (
            self.packed(format, &[rows as u64, k as u64], &external),
            format,
        );
        self.weights.borrow_mut().insert(key, weight.clone());
        weight
    }
    /// A synthetic packed weight (rank 2 or 3), or a dense one.
    fn synthetic(
        &self,
        format: Format,
        shape: &[u64],
        seed: u64,
        dense: Option<Element>,
    ) -> Tensor {
        if let Some(element) = dense {
            return self.dense_weight(shape, seed, element);
        }
        let mut rng = Rng::keyed(seed);
        let external = format.external(&mut rng, shape, WEIGHT_SCALE);
        self.packed(format, shape, &external)
    }
    fn norm(&self, name: &str, element: Element) -> Arg {
        let values = self.gguf().f32s(name);
        self.dense(element, &[values.len() as u64], &values)
    }
}

fn f32s(value: f32) -> Arg {
    Arg::Scalar(Scalar::F32(value.to_bits()))
}

fn i32s(value: i32) -> Arg {
    Arg::Scalar(Scalar::I32(value))
}

/// `out_rows` for O of M rows: the identity when O == M, else a scattered
/// ascending selection that ends at the last row.
fn out_rows(m: usize, o: usize) -> Vec<i32> {
    if o == m {
        return (0..m as i32).collect();
    }
    (0..o)
        .map(|i| if i + 1 == o { m - 1 } else { i * m / o } as i32)
        .collect()
}

const PROJECTION_ROWS: [(usize, usize); 12] = [
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (8, 8),
    (9, 9),
    (12, 4),
    (33, 33),
    (40, 17),
    (64, 64),
    (130, 130),
];

fn bf16() -> Element {
    Element::bf16()
}
fn f16() -> Element {
    Element::f16()
}
fn f32e() -> Element {
    Element::f32()
}

// The Qwen3.5-4B geometry.
const HIDDEN: usize = 2560;
const FFN: usize = 9216;
const KV: usize = 4;
const GROUP: usize = 4;
const HEAD: usize = 256;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 32;
const STATE: usize = 128;
const CONVOLUTION: usize = 4;
const VOCABULARY_SLICE: usize = 8200;

/// Activation element variants of a projection entry: (label, A, norm
/// element, dense weights, every configuration).
fn projection_variants() -> Vec<(&'static str, Element, Element, Option<Element>, bool)> {
    vec![
        ("bf16", bf16(), f32e(), None, true),
        ("f16", f16(), bf16(), None, false),
        ("f32", f32e(), f32e(), None, false),
        ("dense-bf16", bf16(), f32e(), Some(bf16()), false),
        ("dense-f16", f16(), f32e(), Some(f16()), false),
    ]
}

fn dense_expand(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense, every)| {
            let (gate, gf) = ctx.real("blk.0.ffn_gate.weight", FFN, dense);
            let (up, uf) = ctx.real("blk.0.ffn_up.weight", FFN, dense);
            let norm = ctx.norm("blk.0.post_attention_norm.weight", nw);
            let weight_element = |f: Format| dense.unwrap_or_else(|| ctx.resident(f));
            let mut rng = Rng::keyed(1);
            let cases = PROJECTION_ROWS
                .iter()
                .map(|&(m, o)| Case {
                    label: format!("m{m}o{o}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        ),
                        norm.clone(),
                        Arg::Shared(gate.clone()),
                        Arg::Shared(up.clone()),
                        ctx.ints(&[o as u64], &out_rows(m, o)),
                        f32s(1e-6),
                        // SiLU: the Qwen feed-forward.
                        i32s(0),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.no_port(),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![
                    ("NW", nw),
                    ("GW", weight_element(gf)),
                    ("UW", weight_element(uf)),
                    ("A", a),
                ],
                statics: vec![("H", HIDDEN as u64), ("F", FFN as u64)],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn dense_output(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, _, dense, every)| {
            let (down, df) = ctx.real("blk.0.ffn_down.weight", HIDDEN, dense);
            let mut rng = Rng::keyed(2);
            let cases = PROJECTION_ROWS
                .iter()
                .map(|&(m, o)| Case {
                    label: format!("m{m}o{o}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        ),
                        ctx.no_inject(o),
                        ctx.dense(
                            a,
                            &[o as u64, FFN as u64],
                            &activations(&mut rng, o, FFN, 0.3),
                        ),
                        Arg::Shared(down.clone()),
                        ctx.ints(&[o as u64], &out_rows(m, o)),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![("DW", dense.unwrap_or_else(|| ctx.resident(df))), ("A", a)],
                statics: vec![("H", HIDDEN as u64), ("F", FFN as u64)],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn rows_only() -> Vec<usize> {
    PROJECTION_ROWS
        .iter()
        .filter(|(m, o)| m == o)
        .map(|(m, _)| *m)
        .collect()
}

fn attention_project(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense, every)| {
            let (q, qf) = ctx.real("blk.3.attn_q.weight", KV * GROUP * 2 * HEAD, dense);
            let (k, kf) = ctx.real("blk.3.attn_k.weight", KV * HEAD, dense);
            let (v, vf) = ctx.real("blk.3.attn_v.weight", KV * HEAD, dense);
            let norm = ctx.norm("blk.3.attn_norm.weight", nw);
            let element = |f: Format| dense.unwrap_or_else(|| ctx.resident(f));
            // Qwen's form: the gate is interleaved in the query segment, so
            // the gate segment is zero rows of the query's element.
            let gate = ctx.tensor(element(qf), &[0, HIDDEN as u64], &[]);
            let mut rng = Rng::keyed(3);
            let cases = rows_only()
                .into_iter()
                .map(|m| Case {
                    label: format!("m{m}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        ),
                        norm.clone(),
                        Arg::Shared(q.clone()),
                        Arg::Shared(gate.clone()),
                        Arg::Shared(k.clone()),
                        Arg::Shared(v.clone()),
                        Arg::Shared(gate.clone()),
                        Arg::Shared(gate.clone()),
                        f32s(1e-6),
                        i32s(0),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.no_port(),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![
                    ("NW", nw),
                    ("QW", element(qf)),
                    ("GW", element(qf)),
                    ("KW", element(kf)),
                    ("VW", element(vf)),
                    ("IQW", element(qf)),
                    ("IKW", element(qf)),
                    ("A", a),
                    ("Y", a),
                    ("IY", a),
                ],
                statics: vec![
                    ("D", HIDDEN as u64),
                    ("Q", (KV * GROUP * 2 * HEAD) as u64),
                    ("GR", 0),
                    ("K", (KV * HEAD) as u64),
                    ("V", (KV * HEAD) as u64),
                    ("IQ", 0),
                    ("IK", 0),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn attention_output(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, _, dense, every)| {
            let (weight, wf) = ctx.real("blk.3.attn_output.weight", HIDDEN, dense);
            let mut rng = Rng::keyed(4);
            let q = KV * GROUP;
            let cases = rows_only()
                .into_iter()
                .map(|m| Case {
                    label: format!("m{m}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        ),
                        ctx.no_inject(m),
                        ctx.dense(
                            a,
                            &[m as u64, q as u64, HEAD as u64],
                            &activations(&mut rng, m, q * HEAD, 0.5),
                        ),
                        Arg::Shared(weight.clone()),
                        i32s(0),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.no_port(),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![("OW", dense.unwrap_or_else(|| ctx.resident(wf))), ("A", a)],
                statics: vec![("D", HIDDEN as u64), ("Q", q as u64), ("W", HEAD as u64)],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn recurrent_channels() -> usize {
    (2 * KEY_HEADS + VALUE_HEADS) * STATE
}

fn recurrent_width() -> usize {
    recurrent_channels() + VALUE_HEADS * STATE + 2 * VALUE_HEADS
}

fn recurrent_statics_projection() -> Vec<(&'static str, u64)> {
    vec![
        ("H", HIDDEN as u64),
        ("NK", KEY_HEADS as u64),
        ("NV", VALUE_HEADS as u64),
        ("W", STATE as u64),
    ]
}

fn recurrent_project(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense, every)| {
            let (qkv, qf) = ctx.real("blk.0.attn_qkv.weight", recurrent_channels(), dense);
            let (gate, gf) = ctx.real("blk.0.attn_gate.weight", VALUE_HEADS * STATE, dense);
            let (alpha, af) = ctx.real("blk.0.ssm_alpha.weight", VALUE_HEADS, dense);
            let (beta, bf) = ctx.real("blk.0.ssm_beta.weight", VALUE_HEADS, dense);
            let norm = ctx.norm("blk.0.attn_norm.weight", nw);
            let element = |f: Format| dense.unwrap_or_else(|| ctx.resident(f));
            let mut rng = Rng::keyed(5);
            let cases = rows_only()
                .into_iter()
                .map(|m| Case {
                    label: format!("m{m}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        ),
                        norm.clone(),
                        Arg::Shared(qkv.clone()),
                        Arg::Shared(gate.clone()),
                        Arg::Shared(alpha.clone()),
                        Arg::Shared(beta.clone()),
                        f32s(1e-6),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.ints(&[0, 0, 0], &[]),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![
                    ("NW", nw),
                    ("QW", element(qf)),
                    ("GW", element(gf)),
                    ("AW", element(af)),
                    ("BW", element(bf)),
                    ("A", a),
                ],
                statics: recurrent_statics_projection(),
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

/// The recurrent output projection: `attention_output` over the gated rows
/// [M, NV, W] the recurrent state entries publish.
fn recurrent_output(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, _, dense, every)| {
            let (weight, wf) = ctx.real("blk.0.ssm_out.weight", HIDDEN, dense);
            let mut rng = Rng::keyed(6);
            let cases = rows_only()
                .into_iter()
                .map(|m| Case {
                    label: format!("m{m}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        ),
                        ctx.no_inject(m),
                        ctx.dense(
                            a,
                            &[m as u64, VALUE_HEADS as u64, STATE as u64],
                            &activations(&mut rng, m, VALUE_HEADS * STATE, 1.0),
                        ),
                        Arg::Shared(weight.clone()),
                        i32s(0),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.no_port(),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![("OW", dense.unwrap_or_else(|| ctx.resident(wf))), ("A", a)],
                statics: vec![
                    ("D", HIDDEN as u64),
                    ("Q", VALUE_HEADS as u64),
                    ("W", STATE as u64),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

/// One recurrent slot: rows, published prefix, accepted and successor bank.
struct Slot {
    rows: usize,
    stop: usize,
    previous: usize,
    following: usize,
}

fn recurrent_case(
    ctx: &Ctx,
    a: Element,
    label: &str,
    rows: usize,
    slots: &[Slot],
    banks: usize,
    grouped: bool,
    seed: u64,
) -> Case {
    let mut rng = Rng::keyed(seed);
    let channels = recurrent_channels();
    let width = recurrent_width();
    let gates = channels + VALUE_HEADS * STATE;
    let mut projection = (0..rows * width).map(|_| rng.uniform(-1.0, 1.0)).collect::<Vec<_>>();
    for row in 0..rows {
        for head in 0..VALUE_HEADS {
            projection[row * width + gates + head] = rng.uniform(-1.0, 1.0) * 3.0;
            projection[row * width + gates + VALUE_HEADS + head] = rng.uniform(-1.0, 1.0) * 4.0;
        }
    }
    // Two tape rows per bank: slots that stop early record them. Every slot
    // reads its bank's own state (previous_tape = 0).
    const TAPE: usize = 2;
    let window_bank = (CONVOLUTION - 1 + TAPE) * channels;
    let delta_bank = VALUE_HEADS * STATE * STATE;
    let tape_row = (VALUE_HEADS + KEY_HEADS) * STATE + VALUE_HEADS;
    let mut window = vec![7.25f32; banks * window_bank];
    let mut delta = vec![7.25f32; banks * delta_bank];
    let mut tape = vec![7.25f32; banks * TAPE * tape_row];
    window[..window_bank].fill(0.0);
    delta[..delta_bank].fill(0.0);
    tape[..TAPE * tape_row].fill(0.0);
    for slot in slots {
        if slot.previous > 0 {
            for value in &mut window[slot.previous * window_bank..][..window_bank] {
                *value = rng.uniform(-1.0, 1.0);
            }
            for value in &mut delta[slot.previous * delta_bank..][..delta_bank] {
                *value = rng.uniform(-1.0, 1.0) * 0.3;
            }
        }
    }
    let mut segments = Vec::new();
    let mut row = 0;
    for slot in slots {
        segments.extend([row as i32, (row + slot.rows) as i32]);
        row += slot.rows;
    }
    segments.extend([rows as i32, rows as i32]);
    let b = slots.len() as u64;
    let region = |element, row_shape: &[usize], values: &[f32]| {
        (
            SlabRegion {
                element,
                row_shape: row_shape.iter().map(|&extent| extent as u64).collect(),
            },
            dense_bytes(element, values),
        )
    };
    let banks = Rc::new(Banks {
        count: banks as u64,
        regions: vec![
            region(a, &[CONVOLUTION - 1 + TAPE, channels], &window),
            region(f32e(), &[VALUE_HEADS, STATE, STATE], &delta),
            region(f32e(), &[TAPE, tape_row], &tape),
        ],
    });
    let bank_region = |region| Arg::Region {
        banks: banks.clone(),
        region,
    };
    let gguf = ctx.gguf();
    let convolution = gguf.f32s("blk.0.ssm_conv1d.weight");
    Case {
        label: label.into(),
        args: vec![
            ctx.dense(a, &[rows as u64, width as u64], &projection),
            ctx.dense(f32e(), &[channels as u64, CONVOLUTION as u64], &convolution),
            ctx.dense(f32e(), &[VALUE_HEADS as u64], &gguf.f32s("blk.0.ssm_a")),
            ctx.dense(
                f32e(),
                &[VALUE_HEADS as u64],
                &gguf.f32s("blk.0.ssm_dt.bias"),
            ),
            ctx.norm("blk.0.ssm_norm.weight", f32e()),
            ctx.ints(&[b + 1, 2], &segments),
            ctx.ints(
                &[b],
                &slots.iter().map(|s| s.stop as i32).collect::<Vec<_>>(),
            ),
            ctx.ints(
                &[b],
                &slots.iter().map(|s| s.previous as i32).collect::<Vec<_>>(),
            ),
            ctx.ints(&[b], &vec![0; slots.len()]),
            ctx.ints(
                &[b],
                &slots.iter().map(|s| s.following as i32).collect::<Vec<_>>(),
            ),
            bank_region(0),
            bank_region(1),
            bank_region(2),
            f32s(1e-6 * STATE as f32),
            f32s(1e-6),
            Arg::Scalar(Scalar::Bool(grouped)),
            i32s(0),
            Arg::Scalar(Scalar::U32(SLAB_BANKS as u32)),
        ],
    }
}

fn recurrent_state(ctx: &Ctx) -> Vec<Variant> {
    let slot = |rows, stop, previous, following| Slot {
        rows,
        stop,
        previous,
        following,
    };
    [("bf16", bf16(), true), ("f32", f32e(), false)]
        .into_iter()
        .map(|(label, a, every)| {
            let mut cases = vec![
                recurrent_case(ctx, a, "m1", 1, &[slot(1, 1, 1, 3)], 5, false, 31),
                recurrent_case(
                    ctx,
                    a,
                    "m8x2",
                    8,
                    &[slot(4, 2, 1, 3), slot(3, 3, 0, 4)],
                    5,
                    false,
                    32,
                ),
                recurrent_case(
                    ctx,
                    a,
                    "m8x8",
                    8,
                    &(0..8).map(|i| slot(1, 1, i % 3, 8 + i)).collect::<Vec<_>>(),
                    16,
                    true,
                    33,
                ),
                recurrent_case(ctx, a, "m16g", 16, &[slot(16, 16, 2, 3)], 5, true, 34),
                recurrent_case(ctx, a, "m128", 128, &[slot(128, 128, 1, 3)], 5, false, 35),
                recurrent_case(
                    ctx,
                    a,
                    "m300x2",
                    300,
                    &[slot(170, 101, 1, 3), slot(130, 0, 2, 4)],
                    5,
                    false,
                    36,
                ),
            ];
            cases.push(recurrent_case(
                ctx,
                a,
                "m20stop0",
                20,
                &[slot(19, 0, 0, 1)],
                3,
                false,
                37,
            ));
            Variant {
                label: label.into(),
                elements: vec![("RN", f32e()), ("A", a)],
                statics: vec![
                    ("NK", KEY_HEADS as u64),
                    ("NV", VALUE_HEADS as u64),
                    ("W", STATE as u64),
                    ("C", CONVOLUTION as u64),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn readout_rows() -> Vec<(usize, usize)> {
    vec![
        (1, 1),
        (2, 2),
        (3, 3),
        (5, 4),
        (8, 8),
        (9, 9),
        (40, 17),
        (64, 64),
    ]
}

fn features_rows(ctx: &Ctx) -> Vec<Variant> {
    [
        ("bf16", bf16(), f32e()),
        ("f16", f16(), bf16()),
        ("f32", f32e(), f16()),
    ]
    .into_iter()
    .map(|(label, a, nw)| {
        let norm = ctx.norm("output_norm.weight", nw);
        let mut rng = Rng::keyed(7);
        let cases = readout_rows()
            .into_iter()
            .map(|(m, o)| Case {
                label: format!("m{m}o{o}"),
                args: vec![
                    // The rows as their `[M, PT, D]` parts (one part).
                    ctx.dense(
                        f32e(),
                        &[m as u64, 1, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    ),
                    norm.clone(),
                    ctx.ints(&[o as u64], &out_rows(m, o)),
                    f32s(1e-6),
                ],
            })
            .collect();
        Variant {
            label: label.into(),
            elements: vec![("NW", nw), ("A", a)],
            statics: vec![("D", HIDDEN as u64)],
            every_configuration: true,
            cases,
        }
    })
    .collect()
}

fn head_rows(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense, every)| {
            let (weight, wf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
            let norm = ctx.norm("output_norm.weight", nw);
            let mut rng = Rng::keyed(8);
            let cases = PROJECTION_ROWS
                .iter()
                .map(|&(m, o)| Case {
                    label: format!("m{m}o{o}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        ),
                        norm.clone(),
                        Arg::Shared(weight.clone()),
                        ctx.ints(&[o as u64], &out_rows(m, o)),
                        f32s(1e-6),
                        // No softcap: the Qwen head.
                        f32s(0.0),
                        ctx.absent::<1>(),
                        ctx.no_port(),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![
                    ("NW", nw),
                    ("OW", dense.unwrap_or_else(|| ctx.resident(wf))),
                    ("A", a),
                ],
                statics: vec![("V", VOCABULARY_SLICE as u64), ("D", HIDDEN as u64)],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn selected_rows(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense, every)| {
            let (weight, wf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
            let norm = ctx.norm("output_norm.weight", nw);
            let mut rng = Rng::keyed(9);
            let cases = PROJECTION_ROWS
                .iter()
                .flat_map(|&(m, o)| [(m, o, 37usize), (m, o, 300)])
                .map(|(m, o, sv)| {
                    let selected = (0..sv)
                        .map(|_| rng.below(VOCABULARY_SLICE) as i32)
                        .collect::<Vec<_>>();
                    Case {
                        label: format!("m{m}o{o}s{sv}"),
                        args: vec![
                            ctx.dense(
                                f32e(),
                                &[m as u64, HIDDEN as u64],
                                &activations(&mut rng, m, HIDDEN, 1.0),
                            ),
                            norm.clone(),
                            Arg::Shared(weight.clone()),
                            ctx.ints(&[o as u64], &out_rows(m, o)),
                            ctx.ints(&[sv as u64], &selected),
                            f32s(1e-6),
                            f32s(0.0),
                        ],
                    }
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![
                    ("NW", nw),
                    ("OW", dense.unwrap_or_else(|| ctx.resident(wf))),
                    ("A", a),
                ],
                statics: vec![("V", VOCABULARY_SLICE as u64), ("D", HIDDEN as u64)],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn readout_project_rows(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, _, dense, every)| {
            let (weight, wf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
            let mut rng = Rng::keyed(10);
            let cases = rows_only()
                .into_iter()
                .map(|o| Case {
                    label: format!("o{o}"),
                    args: vec![
                        ctx.dense(
                            a,
                            &[o as u64, HIDDEN as u64],
                            &activations(&mut rng, o, HIDDEN, 1.0),
                        ),
                        Arg::Shared(weight.clone()),
                        ctx.ints(&[o as u64, 0, VOCABULARY_SLICE as u64], &[]),
                        ctx.absent::<1>(),
                        f32s(0.0),
                        ctx.no_port(),
                        ctx.no_port(),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![("OW", dense.unwrap_or_else(|| ctx.resident(wf))), ("A", a)],
                statics: vec![
                    ("V", VOCABULARY_SLICE as u64),
                    ("D", HIDDEN as u64),
                    ("S", VOCABULARY_SLICE as u64),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn draft_rows(ctx: &Ctx) -> Vec<Variant> {
    [
        ("bf16", bf16(), f32e(), None, None),
        ("f16", f16(), bf16(), None, Some(Format::Q8)),
        ("dense", bf16(), f32e(), Some(bf16()), None),
        ("f32", f32e(), f32e(), Some(f32e()), Some(Format::Q6K)),
    ]
    .into_iter()
    .map(|(label, a, norm_element, dense, combine_format)| {
        let (table, tf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
        let combine_format = combine_format.unwrap_or(Format::Q4K);
        let combine = ctx.synthetic(
            combine_format,
            &[HIDDEN as u64, 2 * HIDDEN as u64],
            41,
            dense,
        );
        let element = |f: Format| dense.unwrap_or_else(|| ctx.resident(f));
        let mut rng = Rng::keyed(11);
        let cases = [1usize, 2, 4, 8, 16]
            .into_iter()
            .map(|m| Case {
                label: format!("m{m}"),
                args: vec![
                    // (token, status) rows, the `sample_rows` result layout.
                    ctx.ints(
                        &[m as u64, 2],
                        &(0..m)
                            .flat_map(|_| [rng.below(VOCABULARY_SLICE) as i32, 0])
                            .collect::<Vec<_>>(),
                    ),
                    // An empty directory: the tokens are the table's rows.
                    ctx.ints(&[0, 1], &[]),
                    Arg::Shared(table.clone()),
                    ctx.dense(
                        a,
                        &[m as u64, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    ),
                    ctx.norm("output_norm.weight", norm_element),
                    ctx.norm("blk.0.attn_norm.weight", norm_element),
                    Arg::Shared(combine.clone()),
                    f32s(1e-6),
                ],
            })
            .collect();
        Variant {
            label: label.into(),
            elements: vec![
                ("EW", element(tf)),
                ("A", a),
                ("C", a),
                ("EN", norm_element),
                ("HN", norm_element),
                ("CW", element(combine_format)),
            ],
            statics: vec![("D", HIDDEN as u64)],
            every_configuration: true,
            cases,
        }
    })
    .collect()
}

fn embedding_rows(ctx: &Ctx) -> Vec<Variant> {
    [
        ("q6k-bf16", bf16(), None),
        ("q6k-f16", f16(), None),
        ("q6k-f32", f32e(), None),
        ("bf16-bf16", bf16(), Some(bf16())),
        ("f16-f32", f32e(), Some(f16())),
        ("f32-bf16", bf16(), Some(f32e())),
    ]
    .into_iter()
    .map(|(label, a, dense)| {
        let (table, tf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
        let mut rng = Rng::keyed(12);
        let cases = [1usize, 3, 8, 64]
            .into_iter()
            .map(|m| Case {
                label: format!("m{m}"),
                args: vec![
                    Arg::Shared(table.clone()),
                    // (token, status) rows, the `sample_rows` result layout.
                    ctx.ints(
                        &[m as u64, 2],
                        &(0..m)
                            .flat_map(|_| [rng.below(VOCABULARY_SLICE) as i32, 0])
                            .collect::<Vec<_>>(),
                    ),
                    // An empty directory: the tokens are the table's rows.
                    ctx.ints(&[0, 1], &[]),
                    // No table second-level scale or static RHT.
                    ctx.dense(f32e(), &[0], &[]),
                    ctx.ints(&[0, 0], &[]),
                    // The Qwen entry: unscaled, not normalized.
                    f32s(1.0),
                    i32s(0),
                    f32s(0.0),
                ],
            })
            .collect();
        Variant {
            label: label.into(),
            elements: vec![("EW", dense.unwrap_or_else(|| ctx.resident(tf))), ("A", a)],
            statics: vec![("D", HIDDEN as u64), ("RHT", 0)],
            every_configuration: true,
            cases,
        }
    })
    .collect()
}

// The routed geometry: Qwen3.5-35B-A3B widths with a reduced expert count
// for the expert entries (routing uses all 256 experts).
const ROUTED_HIDDEN: usize = 2048;
const ROUTED_EXPERTS: usize = 256;
const ROUTED_EXPERTS_SMALL: usize = 64;
const ROUTED_CHOICES: usize = 8;
const ROUTED_FFN: usize = 512;
const ROUTED_SHARED: usize = 512;
const ROUTED_TILE: usize = 32;
const MAP_WORDS: u64 = 6;

/// Distinct experts per row, skewed so some experts fill several tiles.
fn routes(rows: usize, experts: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng::keyed(seed);
    let mut routes = Vec::with_capacity(rows * ROUTED_CHOICES);
    for row in 0..rows {
        let mut chosen = Vec::new();
        while chosen.len() < ROUTED_CHOICES {
            let candidate = if row % 3 == 0 {
                rng.below(ROUTED_CHOICES + 3)
            } else {
                rng.below(experts)
            } as i32;
            if !chosen.contains(&candidate) {
                chosen.push(candidate);
            }
        }
        routes.extend(chosen);
    }
    routes
}

fn group_blocks(rows: usize, experts: usize) -> usize {
    (rows * ROUTED_CHOICES + experts * (ROUTED_TILE - 1)).div_ceil(ROUTED_TILE)
}

fn host_group(routes: &[i32], experts: usize, blocks: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut order = vec![-1; blocks * ROUTED_TILE];
    let mut inverse = vec![0; routes.len()];
    let mut table = vec![-1; blocks];
    let mut block = 0;
    for expert in 0..experts as i32 {
        let mut lane = 0;
        for (flat, route) in routes.iter().enumerate() {
            if *route == expert {
                table[block] = expert;
                order[block * ROUTED_TILE + lane] = (flat / ROUTED_CHOICES) as i32;
                inverse[flat] = (block * ROUTED_TILE + lane) as i32;
                lane += 1;
                if lane == ROUTED_TILE {
                    lane = 0;
                    block += 1;
                }
            }
        }
        if lane > 0 {
            block += 1;
        }
    }
    (order, inverse, table)
}

fn routed_route(ctx: &Ctx) -> Vec<Variant> {
    [
        ("bf16", bf16(), f32e(), bf16(), true),
        ("f32", f32e(), bf16(), f32e(), false),
        ("f16", f16(), f32e(), f16(), false),
    ]
    .into_iter()
    .filter(|(_, a, ..)| ctx.device.backend() == BackendName::Cpu || *a != f32e())
    .map(|(label, a, nw, rw, every)| {
        let mut rng = Rng::keyed(13);
        let router = ctx.dense(
            rw,
            &[ROUTED_EXPERTS as u64, ROUTED_HIDDEN as u64],
            &uniform(&mut rng, ROUTED_EXPERTS * ROUTED_HIDDEN, -0.05, 0.05),
        );
        let norm = ctx.dense(
            nw,
            &[ROUTED_HIDDEN as u64],
            &uniform(&mut rng, ROUTED_HIDDEN, 0.5, 1.5),
        );
        let shared = ctx.dense(
            f32e(),
            &[ROUTED_HIDDEN as u64],
            &uniform(&mut rng, ROUTED_HIDDEN, -0.05, 0.05),
        );
        let cases = [1usize, 3, 8, 9, 64]
            .into_iter()
            .flat_map(|m| [(m, 1), (m, 0)])
            .map(|(m, normalize)| {
                let mut residual = activations(&mut rng, m, ROUTED_HIDDEN, 1.0);
                if m > 1 {
                    // Two identical rows exercise routing ties identically.
                    let (first, rest) = residual.split_at_mut(ROUTED_HIDDEN);
                    rest[..ROUTED_HIDDEN].copy_from_slice(first);
                }
                Case {
                    label: format!("m{m}n{normalize}"),
                    args: vec![
                        ctx.dense(f32e(), &[m as u64, ROUTED_HIDDEN as u64], &residual),
                        norm.clone(),
                        router.clone(),
                        shared.clone(),
                        Arg::Mutable {
                            element: Element::i32(),
                            shape: vec![m as u64, ROUTED_CHOICES as u64],
                            bytes: i32_bytes(&vec![-7; m * ROUTED_CHOICES]),
                        },
                        ctx.dense_mut(
                            f32e(),
                            &[m as u64, ROUTED_CHOICES as u64],
                            &vec![-3.0; m * ROUTED_CHOICES],
                        ),
                        f32s(1e-6),
                        i32s(normalize),
                        ctx.absent::<1>(),
                    ],
                }
            })
            .collect();
        Variant {
            label: label.into(),
            elements: vec![("NW", nw), ("RW", rw), ("SRW", f32e()), ("A", a)],
            statics: vec![
                ("H", ROUTED_HIDDEN as u64),
                ("E", ROUTED_EXPERTS as u64),
                ("K", ROUTED_CHOICES as u64),
            ],
            every_configuration: every,
            cases,
        }
    })
    .collect()
}

/// The routed expert weights: (gate, up, down, shared gate, shared up,
/// shared down) with their elements.
struct RoutedWeights {
    tensors: [Tensor; 6],
    elements: [Element; 6],
}

fn routed_weights(ctx: &Ctx, formats: [Format; 6], dense: Option<Element>) -> RoutedWeights {
    let (e, h, f, s) = (
        ROUTED_EXPERTS_SMALL as u64,
        ROUTED_HIDDEN as u64,
        ROUTED_FFN as u64,
        ROUTED_SHARED as u64,
    );
    let shapes: [Vec<u64>; 6] = [
        vec![e, f, h],
        vec![e, f, h],
        vec![e, h, f],
        vec![s, h],
        vec![s, h],
        vec![h, s],
    ];
    let tensors =
        std::array::from_fn(|i| ctx.synthetic(formats[i], &shapes[i], 50 + i as u64, dense));
    let elements = std::array::from_fn(|i| dense.unwrap_or_else(|| ctx.resident(formats[i])));
    RoutedWeights { tensors, elements }
}

fn routed_weight_variants() -> Vec<(&'static str, Element, [Format; 6], Option<Element>, bool)> {
    let (q4k, q5k, q6k, q8) = (Format::Q4K, Format::Q5K, Format::Q6K, Format::Q8);
    vec![
        ("35b-mix", bf16(), [q4k, q4k, q5k, q8, q8, q8], None, true),
        ("k-mix", bf16(), [q5k, q6k, q4k, q4k, q6k, q5k], None, false),
        ("f16", f16(), [q4k, q4k, q5k, q8, q8, q8], None, false),
        ("dense-bf16", bf16(), [q4k; 6], Some(bf16()), false),
    ]
}

fn routed_expand(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense, every)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(14);
            let cases = [1usize, 2, 3, 8]
                .into_iter()
                .map(|m| Case {
                    label: format!("m{m}"),
                    args: vec![
                        ctx.dense(
                            a,
                            &[m as u64, ROUTED_HIDDEN as u64],
                            &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                        ),
                        ctx.ints(
                            &[m as u64, ROUTED_CHOICES as u64],
                            &routes(m, ROUTED_EXPERTS_SMALL, 60 + m as u64),
                        ),
                        Arg::Shared(weights.tensors[0].clone()),
                        Arg::Shared(weights.tensors[1].clone()),
                        Arg::Shared(weights.tensors[3].clone()),
                        Arg::Shared(weights.tensors[4].clone()),
                        ctx.absent::<2>(),
                        ctx.absent::<2>(),
                        ctx.absent::<1>(),
                        ctx.absent::<1>(),
                        ctx.no_port(),
                        ctx.no_port(),
                    ],
                })
                .collect();
            let el = weights.elements;
            Variant {
                label: label.into(),
                elements: vec![
                    ("EGW", el[0]),
                    ("EUW", el[1]),
                    ("SGW", el[3]),
                    ("SUW", el[4]),
                    ("A", a),
                ],
                statics: vec![
                    ("H", ROUTED_HIDDEN as u64),
                    ("K", ROUTED_CHOICES as u64),
                    ("F", ROUTED_FFN as u64),
                    ("S", ROUTED_SHARED as u64),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn routed_output(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense, every)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(15);
            let cases = [1usize, 2, 3, 8]
                .into_iter()
                .map(|m| {
                    let k = ROUTED_CHOICES;
                    Case {
                        label: format!("m{m}"),
                        args: vec![
                            ctx.dense(
                                f32e(),
                                &[m as u64, ROUTED_HIDDEN as u64],
                                &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                            ),
                            ctx.no_inject(m),
                            ctx.dense(
                                a,
                                &[m as u64, k as u64, ROUTED_FFN as u64],
                                &activations(&mut rng, m * k, ROUTED_FFN, 0.3),
                            ),
                            ctx.dense(
                                a,
                                &[m as u64, ROUTED_SHARED as u64],
                                &activations(&mut rng, m, ROUTED_SHARED, 0.3),
                            ),
                            ctx.ints(
                                &[m as u64, k as u64],
                                &routes(m, ROUTED_EXPERTS_SMALL, 70 + m as u64),
                            ),
                            // No sources (`XS` 0): each choice reads its expert's stack row.
                            ctx.ints(&[0, m as u64, k as u64], &[]),
                            ctx.dense(
                                f32e(),
                                &[m as u64, k as u64],
                                &uniform(&mut rng, m * k, 0.0, 0.3),
                            ),
                            ctx.dense(f32e(), &[m as u64], &uniform(&mut rng, m, 0.1, 0.9)),
                            Arg::Shared(weights.tensors[2].clone()),
                            // No host tier (`TR` 0): a view of none of the down records.
                            Arg::Shared(ctx.tensor(weights.elements[2], &[0, ROUTED_HIDDEN as u64, ROUTED_FFN as u64], &[])),
                            Arg::Shared(weights.tensors[5].clone()),
                            ctx.absent::<2>(),
                            ctx.absent::<1>(),
                            f32s(0.0),
                            ctx.absent::<1>(),
                            ctx.no_port(),
                            ctx.no_port(),
                        ],
                    }
                })
                .collect();
            let el = weights.elements;
            Variant {
                label: label.into(),
                elements: vec![("EDW", el[2]), ("SDW", el[5]), ("NW", f32e()), ("A", a)],
                statics: vec![
                    ("H", ROUTED_HIDDEN as u64),
                    ("K", ROUTED_CHOICES as u64),
                    ("F", ROUTED_FFN as u64),
                    ("S", ROUTED_SHARED as u64),
                    ("TR", 0),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn routed_group(ctx: &Ctx) -> Vec<Variant> {
    let cases = [(1usize, 64usize), (9, 64), (64, 64), (300, 256), (512, 64)]
        .into_iter()
        .map(|(m, e)| {
            let b = group_blocks(m, e);
            let k = ROUTED_CHOICES;
            Case {
                label: format!("m{m}e{e}"),
                args: vec![
                    ctx.ints(&[1], &[0]),
                    ctx.ints(&[1], &[m as i32]),
                    ctx.ints(&[m as u64, k as u64], &routes(m, e, 80 + m as u64)),
                    Arg::Mutable {
                        element: Element::i32(),
                        shape: vec![e as u64],
                        bytes: i32_bytes(&vec![-5; e]),
                    },
                    Arg::Mutable {
                        element: Element::i32(),
                        shape: vec![b as u64, ROUTED_TILE as u64],
                        bytes: i32_bytes(&vec![-5; b * ROUTED_TILE]),
                    },
                    Arg::Mutable {
                        element: Element::i32(),
                        shape: vec![m as u64, k as u64],
                        bytes: i32_bytes(&vec![-5; m * k]),
                    },
                    Arg::Mutable {
                        element: Element::i32(),
                        shape: vec![b as u64],
                        bytes: i32_bytes(&vec![-5; b]),
                    },
                    Arg::Mutable {
                        element: Element::i32(),
                        shape: vec![1],
                        bytes: i32_bytes(&[-5]),
                    },
                ],
            }
        })
        .collect::<Vec<_>>();
    // E is static: one variant per expert count.
    let mut variants = Vec::new();
    for e in [64usize, 256] {
        variants.push(Variant {
            label: format!("e{e}"),
            elements: vec![],
            statics: vec![("E", e as u64), ("K", ROUTED_CHOICES as u64)],
            every_configuration: true,
            cases: vec![],
        });
    }
    for case in cases {
        let e = if case.label.ends_with("e256") { 1 } else { 0 };
        variants[e].cases.push(case);
    }
    variants
}

fn routed_experts(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense, every)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(16);
            let e = ROUTED_EXPERTS_SMALL;
            let cases = [9usize, 64, 300]
                .into_iter()
                .map(|m| {
                    let b = group_blocks(m, e);
                    let routes = routes(m, e, 90 + m as u64);
                    let (order, _, blocks) = host_group(&routes, e, b);
                    let used = blocks.iter().filter(|expert| **expert >= 0).count() as i32;
                    Case {
                        label: format!("m{m}"),
                        args: vec![
                            ctx.ints(&[1], &[0]),
                            ctx.ints(&[1], &[m as i32]),
                            ctx.dense(
                                a,
                                &[m as u64, ROUTED_HIDDEN as u64],
                                &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                            ),
                            ctx.ints(&[b as u64, ROUTED_TILE as u64], &order),
                            ctx.ints(&[b as u64], &blocks),
                            ctx.ints(&[1], &[used]),
                            Arg::Shared(weights.tensors[0].clone()),
                            Arg::Shared(weights.tensors[1].clone()),
                            Arg::Shared(weights.tensors[2].clone()),
                            // No slot map and no step: the stacks also bind
                            // as the records, never read.
                            ctx.ints(&[0, MAP_WORDS], &[]),
                            ctx.ints(&[0], &[]),
                            Arg::Shared(weights.tensors[0].clone()),
                            Arg::Shared(weights.tensors[1].clone()),
                            Arg::Shared(weights.tensors[2].clone()),
                            // SiLU: the Qwen experts.
                            i32s(0),
                            ctx.absent::<2>(),
                            ctx.absent::<2>(),
                            ctx.absent::<2>(),
                            ctx.no_port(),
                            ctx.ints(&[0, 1], &[]),
                            ctx.no_port(),
                            Arg::Scalar(Scalar::U64(0)),
                            Arg::Scalar(Scalar::U32(0)),
                        ],
                    }
                })
                .collect();
            let el = weights.elements;
            Variant {
                label: label.into(),
                elements: vec![("EGW", el[0]), ("EUW", el[1]), ("EDW", el[2]), ("A", a)],
                statics: vec![
                    ("H", ROUTED_HIDDEN as u64),
                    ("F", ROUTED_FFN as u64),
                    ("T", ROUTED_TILE as u64),
                    ("CD", 1),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

fn routed_combine(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense, every)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(17);
            let e = ROUTED_EXPERTS_SMALL;
            let k = ROUTED_CHOICES;
            let cases = [9usize, 64, 300]
                .into_iter()
                .map(|m| {
                    let b = group_blocks(m, e);
                    let routes = routes(m, e, 100 + m as u64);
                    let (_, inverse, _) = host_group(&routes, e, b);
                    Case {
                        label: format!("m{m}"),
                        args: vec![
                            ctx.dense(
                                f32e(),
                                &[m as u64, ROUTED_HIDDEN as u64],
                                &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                            ),
                            ctx.no_inject(m),
                            ctx.dense(
                                a,
                                &[b as u64, ROUTED_TILE as u64, ROUTED_HIDDEN as u64],
                                &activations(&mut rng, b * ROUTED_TILE, ROUTED_HIDDEN, 0.2),
                            ),
                            ctx.ints(&[m as u64, k as u64], &inverse),
                            ctx.dense(
                                f32e(),
                                &[m as u64, k as u64],
                                &uniform(&mut rng, m * k, 0.0, 0.3),
                            ),
                            ctx.dense(
                                a,
                                &[m as u64, ROUTED_HIDDEN as u64],
                                &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                            ),
                            ctx.dense(f32e(), &[m as u64], &uniform(&mut rng, m, 0.1, 0.9)),
                            Arg::Shared(weights.tensors[3].clone()),
                            Arg::Shared(weights.tensors[4].clone()),
                            Arg::Shared(weights.tensors[5].clone()),
                            ctx.absent::<1>(),
                            ctx.absent::<1>(),
                            ctx.absent::<1>(),
                            ctx.no_port(),
                            ctx.no_port(),
                        ],
                    }
                })
                .collect();
            let el = weights.elements;
            Variant {
                label: label.into(),
                elements: vec![("SGW", el[3]), ("SUW", el[4]), ("SDW", el[5]), ("A", a)],
                statics: vec![
                    ("H", ROUTED_HIDDEN as u64),
                    ("K", k as u64),
                    ("S", ROUTED_SHARED as u64),
                ],
                every_configuration: every,
                cases,
            }
        })
        .collect()
}

/// Logits with ties, -inf and a NaN-free spread.
fn logits(rng: &mut Rng, rows: usize, vocabulary: usize) -> Vec<f32> {
    (0..rows * vocabulary)
        .map(|i| match i % 97 {
            0 => f32::NEG_INFINITY,
            1 | 2 => 3.5,
            _ => (rng.uniform(-1.0, 1.0) * 8.0 * 64.0).round() / 64.0,
        })
        .collect()
}

fn shape_rows(ctx: &Ctx) -> Vec<Variant> {
    // Rows of params: temperature, top_k, top_p, min_p, repetition,
    // presence, frequency, unused.
    let params: [[f32; 8]; 6] = [
        [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.7, 40.0, 0.9, 0.05, 1.1, 0.2, 0.1, 0.0],
        [1.0, 0.0, 0.8, 0.0, 1.0, 0.0, 0.0, 0.0],
        [1.3, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.6, 500.0, 0.95, 0.1, 1.3, 0.0, 0.5, 0.0],
        [1.0, 3.0, 0.5, 0.2, 0.9, 1.0, 0.0, 0.0],
    ];
    [1000usize, 248320]
        .into_iter()
        .map(|v| {
            let mut rng = Rng::keyed(18 + v as u64);
            let cases = [1usize, 6]
                .into_iter()
                .map(|sx| {
                    let hn = 24;
                    let history = (0..sx * hn)
                        .map(|i| {
                            if i % 5 == 4 {
                                -1
                            } else {
                                rng.below(v.min(300)) as i32
                            }
                        })
                        .collect::<Vec<_>>();
                    let rows = (0..sx)
                        .flat_map(|r| params[(r + 1) % 6])
                        .collect::<Vec<_>>();
                    let words = v.div_ceil(32);
                    let mask = (0..sx * words)
                        .map(|_| rng.next() | 0x0101_0101)
                        .collect::<Vec<u32>>();
                    let constrained = (0..sx).map(|r| (r % 2) as i32).collect::<Vec<_>>();
                    Case {
                        label: format!("s{sx}"),
                        args: vec![
                            // Shaped in place.
                            ctx.dense_mut(f32e(), &[sx as u64, v as u64], &logits(&mut rng, sx, v)),
                            Arg::Shared(ctx.tensor(
                                Element::u32(),
                                &[sx as u64, words as u64],
                                &u32_bytes(&mask),
                            )),
                            ctx.ints(&[sx as u64], &constrained),
                            ctx.dense(f32e(), &[sx as u64, 8], &rows),
                            ctx.ints(&[sx as u64, hn as u64], &history),
                        ],
                    }
                })
                .collect();
            Variant {
                label: format!("v{v}"),
                elements: vec![],
                statics: vec![("V", v as u64), ("Hn", 24)],
                every_configuration: true,
                cases,
            }
        })
        .collect()
}

fn sample_rows(ctx: &Ctx) -> Vec<Variant> {
    [1000usize, 248320]
        .into_iter()
        .map(|v| {
            let mut rng = Rng::keyed(19 + v as u64);
            let words = v.div_ceil(32);
            let cases = [1usize, 5]
                .into_iter()
                .map(|m| {
                    let mask = (0..m * words)
                        .map(|_| rng.next() | 0x0101_0101)
                        .collect::<Vec<u32>>();
                    let constrained = (0..m).map(|r| (r % 2) as i32).collect::<Vec<_>>();
                    let draws = (0..m)
                        .flat_map(|r| {
                            [
                                if r % 3 == 0 { 0 } else { 1 },
                                1234 + r as u32,
                                99,
                                r as u32,
                                7,
                                0,
                            ]
                        })
                        .collect::<Vec<u32>>();
                    Case {
                        label: format!("m{m}"),
                        args: vec![
                            ctx.dense(f32e(), &[m as u64, v as u64], &logits(&mut rng, m, v)),
                            Arg::Shared(ctx.tensor(
                                Element::u32(),
                                &[m as u64, words as u64],
                                &u32_bytes(&mask),
                            )),
                            ctx.ints(&[m as u64], &constrained),
                            Arg::Shared(ctx.tensor(
                                Element::u32(),
                                &[m as u64, 6],
                                &u32_bytes(&draws),
                            )),
                            Arg::Mutable {
                                element: Element::i32(),
                                shape: vec![m as u64, 2],
                                bytes: i32_bytes(&vec![-9; 2 * m]),
                            },
                        ],
                    }
                })
                .collect();
            Variant {
                label: format!("v{v}"),
                elements: vec![],
                statics: vec![("V", v as u64)],
                every_configuration: true,
                cases,
            }
        })
        .collect()
}

fn import_dense(ctx: &Ctx) -> Vec<Variant> {
    [
        (f32e(), bf16()),
        (f32e(), f16()),
        (bf16(), f32e()),
        (f16(), f32e()),
        (bf16(), bf16()),
        (f32e(), f32e()),
        (f16(), bf16()),
    ]
    .into_iter()
    .map(|(e, u)| {
        let mut rng = Rng::keyed(20);
        let cases = [[1u64, 1, 2560], [1, 37, 768], [3, 16, 512]]
            .into_iter()
            .map(|shape| {
                let n = shape.iter().product::<u64>() as usize;
                let mut values = activations(&mut rng, 1, n, 3.0);
                values[0] = 1.0e30;
                values[1] = -0.0;
                values[2] = 7.0e-41;
                Case {
                    label: format!("{shape:?}"),
                    args: vec![ctx.dense(e, &shape, &values)],
                }
            })
            .collect();
        Variant {
            label: format!("{}-{}", e.name(), u.name()),
            elements: vec![("E", e), ("U", u)],
            statics: vec![],
            every_configuration: true,
            cases,
        }
    })
    .collect()
}

fn repack_weight(ctx: &Ctx) -> Vec<Variant> {
    REPACKED
        .into_iter()
        .map(|format| {
            let mut rng = Rng::keyed(21);
            let cases = [[1u64, 48, 512], [1, 37, 768], [3, 16, 256], [1, 1, 2560]]
                .into_iter()
                .map(|shape| {
                    let external = format.external(&mut rng, &shape, WEIGHT_SCALE);
                    Case {
                        label: format!("{shape:?}"),
                        args: vec![Arg::Shared(ctx.tensor(format.source(), &shape, &external))],
                    }
                })
                .collect();
            Variant {
                label: format.name(),
                elements: vec![("E", format.source()), ("U", ctx.resident(format))],
                statics: vec![],
                every_configuration: true,
                cases,
            }
        })
        .collect()
}

fn copy_rows(ctx: &Ctx) -> Vec<Variant> {
    [Element::u32(), bf16(), f16(), f32e(), Element::i32()]
        .into_iter()
        .map(|element| {
            let mut rng = Rng::keyed(22);
            let cases = [
                (2usize, 6usize, 4usize, 64usize),
                (5, 40, 4, 256),
                (1, 9, 1, 12),
            ]
            .into_iter()
            .map(|(n, t, kv, w)| {
                let bytes_per = if element.name() == "bf16" || element.name() == "f16" {
                    2
                } else {
                    4
                };
                let rows = (0..t * kv * w * bytes_per)
                    .map(|_| rng.byte())
                    .collect::<Vec<_>>();
                let from = (0..n).map(|i| i as i32).collect::<Vec<_>>();
                let to = (0..n).map(|i| (t - n + i) as i32).collect::<Vec<_>>();
                Case {
                    label: format!("n{n}t{t}kv{kv}w{w}"),
                    args: vec![
                        Arg::Mutable {
                            element,
                            shape: vec![t as u64, kv as u64, w as u64],
                            bytes: rows,
                        },
                        ctx.ints(&[n as u64], &from),
                        ctx.ints(&[n as u64], &to),
                        Arg::Scalar(Scalar::U32(t as u32)),
                    ],
                }
            })
            .collect();
            Variant {
                label: element.name().into(),
                elements: vec![("A", element)],
                statics: vec![],
                every_configuration: true,
                cases,
            }
        })
        .collect()
}

fn conditioning_overlay(ctx: &Ctx) -> Vec<Variant> {
    let mut rng = Rng::keyed(23);
    let cases = [(1usize, 2560usize), (7, 2560), (3, 100)]
        .into_iter()
        .map(|(m, d)| Case {
            label: format!("m{m}d{d}"),
            args: vec![
                ctx.dense(
                    f32e(),
                    &[m as u64, d as u64],
                    &activations(&mut rng, m, d, 2.0),
                ),
                ctx.dense_mut(f32e(), &[m as u64, d as u64], &vec![5.0; m * d]),
            ],
        })
        .collect();
    vec![Variant {
        label: "f32".into(),
        elements: vec![],
        statics: vec![],
        every_configuration: true,
        cases,
    }]
}

fn vision_stem(ctx: &Ctx) -> Vec<Variant> {
    // The Qwen3.5 vision stem (two frames, a bias) at a reduced width: C 3,
    // P 16.
    let (c, p, h, l) = (3usize, 16usize, 64usize, 49usize);
    [("f16", f16(), f32e()), ("bf16", bf16(), bf16())]
        .into_iter()
        .map(|(label, w, b)| {
            let mut rng = Rng::keyed(24);
            let cases = [1usize, 5]
                .into_iter()
                .map(|m| Case {
                    label: format!("m{m}"),
                    args: vec![
                        ctx.dense(
                            f32e(),
                            &[m as u64, c as u64, 2, p as u64, p as u64],
                            &uniform(&mut rng, m * c * 2 * p * p, -1.0, 1.0),
                        ),
                        ctx.dense(
                            w,
                            &[h as u64, c as u64, p as u64, p as u64],
                            &uniform(&mut rng, p * p * c * h, -0.05, 0.05),
                        ),
                        ctx.dense(
                            w,
                            &[1, h as u64, c as u64, p as u64, p as u64],
                            &uniform(&mut rng, p * p * c * h, -0.05, 0.05),
                        ),
                        ctx.dense(b, &[1, h as u64], &uniform(&mut rng, h, -0.1, 0.1)),
                        ctx.dense(
                            b,
                            &[l as u64, h as u64],
                            &uniform(&mut rng, h * l, -0.5, 0.5),
                        ),
                        ctx.ints(
                            &[1, m as u64, 4],
                            &(0..m * 4).map(|i| (i * 5 % l) as i32).collect::<Vec<_>>(),
                        ),
                        ctx.dense(
                            f32e(),
                            &[1, m as u64, 4],
                            &uniform(&mut rng, m * 4, 0.0, 0.5),
                        ),
                    ],
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![("W0", w), ("W1", w), ("B", b), ("PE", b)],
                statics: vec![
                    ("C", c as u64),
                    ("S", 1),
                    ("P", p as u64),
                    ("H", h as u64),
                    ("L", l as u64),
                    ("NB", 1),
                    ("NT", 1),
                ],
                every_configuration: true,
                cases,
            }
        })
        .collect()
}

/// The Qwen forms of the vision norm: a layer norm of single rows to A, and
/// of cells of four rows side by side.
fn vision_norm(ctx: &Ctx) -> Vec<Variant> {
    let h = 128usize;
    [("f16", f16(), f32e()), ("bf16", bf16(), bf16())]
        .into_iter()
        .flat_map(|(label, a, n)| {
            [1usize, 4].into_iter().map(move |g| {
                let mut rng = Rng::keyed(25);
                let cases = [2usize, 70]
                    .into_iter()
                    .map(|cells| Case {
                        label: format!("c{cells}"),
                        args: vec![
                            ctx.dense(
                                f32e(),
                                &[cells as u64, g as u64, h as u64],
                                &uniform(&mut rng, cells * g * h, -1.0, 1.0),
                            ),
                            ctx.dense(n, &[1, h as u64], &uniform(&mut rng, h, 0.5, 1.5)),
                            ctx.dense(n, &[1, h as u64], &uniform(&mut rng, h, -0.1, 0.1)),
                            ctx.ints(&[0, (cells * g) as u64], &[]),
                            f32s(1e-6),
                            i32s(1),
                            i32s(0),
                            i32s(0),
                        ],
                    })
                    .collect();
                Variant {
                    label: format!("{label}_g{g}"),
                    elements: vec![("NWE", n), ("NBE", n), ("Y", a)],
                    statics: vec![
                        ("G", g as u64),
                        ("H", h as u64),
                        ("NW", 1),
                        ("NB", 1),
                        ("NO", 0),
                    ],
                    every_configuration: true,
                    cases,
                }
            })
        })
        .collect()
}

/// The Qwen forms of the vision linear: a projection to A, the tanh and erf
/// GELU forms, and the F32 forms with and without a residual.
fn vision_linear(ctx: &Ctx) -> Vec<Variant> {
    let (n, k) = (192usize, 128usize);
    // (label, activation, residual, output in F32)
    let forms = [
        ("plain", 0, false, false),
        ("tanh", 1, false, false),
        ("erf", 2, false, false),
        ("residual", 0, true, true),
        ("f32", 0, false, true),
    ];
    [
        ("f16", f16(), f16(), f32e()),
        ("bf16", bf16(), bf16(), bf16()),
    ]
    .into_iter()
    .flat_map(|(label, a, w, b)| {
        forms
            .into_iter()
            .map(move |(form, activation, residual, f32_output)| {
                let mut rng = Rng::keyed(26);
                let nr = u64::from(residual);
                let cases = [2usize, 70]
                    .into_iter()
                    .map(|m| Case {
                        label: format!("m{m}"),
                        args: vec![
                            ctx.dense(
                                a,
                                &[m as u64, k as u64],
                                &uniform(&mut rng, m * k, -1.0, 1.0),
                            ),
                            ctx.dense(
                                w,
                                &[n as u64, k as u64],
                                &uniform(&mut rng, n * k, -0.1, 0.1),
                            ),
                            ctx.dense(b, &[1, n as u64], &uniform(&mut rng, n, -0.1, 0.1)),
                            ctx.dense(
                                f32e(),
                                &[nr, m as u64, n as u64],
                                &uniform(&mut rng, nr as usize * m * n, -1.0, 1.0),
                            ),
                            ctx.dense(a, &[0, m as u64, n as u64], &[]),
                            ctx.dense(f32e(), &[0], &[]),
                            ctx.dense(f32e(), &[0], &[]),
                            i32s(activation),
                        ],
                    })
                    .collect();
                Variant {
                    label: format!("{label}_{form}"),
                    elements: vec![
                        ("A", a),
                        ("W", w),
                        ("B", b),
                        ("Y", if f32_output { f32e() } else { a }),
                    ],
                    statics: vec![
                        ("N", n as u64),
                        ("K", k as u64),
                        ("NB", 1),
                        ("NR", nr),
                        ("NG", 0),
                        ("NC", 0),
                    ],
                    every_configuration: true,
                    cases,
                }
            })
    })
    .collect()
}

/// The Qwen form of the vision attention: two heads of 64, full spans.
fn vision_attention(ctx: &Ctx) -> Vec<Variant> {
    let (heads, p) = (2usize, 16usize);
    let width = 4 * p;
    [("f16", f16()), ("bf16", bf16())]
        .into_iter()
        .map(|(label, a)| {
            let mut rng = Rng::keyed(27);
            let cases = [2usize, 70]
                .into_iter()
                .map(|m| {
                    let shape = [m as u64, heads as u64, width as u64];
                    let count = m * heads * width;
                    Case {
                        label: format!("m{m}"),
                        args: vec![
                            ctx.dense(a, &shape, &uniform(&mut rng, count, -1.0, 1.0)),
                            ctx.dense(a, &shape, &uniform(&mut rng, count, -1.0, 1.0)),
                            ctx.dense(a, &shape, &uniform(&mut rng, count, -1.0, 1.0)),
                            ctx.dense(f32e(), &[0, width as u64], &[]),
                            ctx.dense(f32e(), &[0, width as u64], &[]),
                            ctx.dense(f32e(), &[0, width as u64], &[]),
                            ctx.ints(
                                &[m as u64, 2],
                                &(0..m * 2).map(|i| (i % 9) as i32).collect::<Vec<_>>(),
                            ),
                            ctx.ints(&[0, m as u64, 2], &[]),
                            f32s(10000f32.ln()),
                            f32s(1e-6),
                            i32s(0),
                        ],
                    }
                })
                .collect();
            Variant {
                label: label.into(),
                elements: vec![("A", a)],
                statics: vec![
                    ("KV", heads as u64),
                    ("G", 1),
                    ("P", p as u64),
                    ("NQ", 0),
                    ("NV", 0),
                    ("WS", 0),
                ],
                every_configuration: true,
                cases,
            }
        })
        .collect()
}

/// A harness entry: a stable id (golden file name), the function names it
/// may carry (current first, then names before a rename), its family, and
/// its case builder.
struct EntrySpec {
    id: &'static str,
    names: &'static [&'static str],
    family: &'static str,
    /// Built on the projection library (`packets`/`projection` headers).
    library: bool,
    build: fn(&Ctx) -> Vec<Variant>,
}

const ENTRIES: &[EntrySpec] = &[
    EntrySpec {
        id: "dense_expand",
        names: &["dense_expand"],
        family: "projection",
        library: true,
        build: dense_expand,
    },
    EntrySpec {
        id: "dense_output",
        names: &["dense_output"],
        family: "projection",
        library: true,
        build: dense_output,
    },
    EntrySpec {
        id: "attention_project",
        names: &["attention_project"],
        family: "attention",
        library: true,
        build: attention_project,
    },
    EntrySpec {
        id: "attention_output",
        names: &["attention_output"],
        family: "attention",
        library: true,
        build: attention_output,
    },
    EntrySpec {
        id: "recurrent_project",
        names: &["gated_delta_project"],
        family: "recurrent",
        library: true,
        build: recurrent_project,
    },
    EntrySpec {
        id: "recurrent_output",
        names: &["attention_output"],
        family: "recurrent",
        library: true,
        build: recurrent_output,
    },
    EntrySpec {
        id: "recurrent_step",
        names: &["gated_delta_step"],
        family: "recurrent",
        library: false,
        build: recurrent_state,
    },
    EntrySpec {
        id: "recurrent_chunk",
        names: &["gated_delta_chunk"],
        family: "recurrent",
        library: false,
        build: recurrent_state,
    },
    EntrySpec {
        id: "features_rows",
        names: &["readout_features_rows", "qwen_features_rows"],
        family: "readout",
        library: true,
        build: features_rows,
    },
    EntrySpec {
        id: "head_rows",
        names: &["readout_head_rows", "qwen_head_rows"],
        family: "readout",
        library: true,
        build: head_rows,
    },
    EntrySpec {
        id: "selected_rows",
        names: &["readout_selected_rows", "qwen_selected_rows"],
        family: "readout",
        library: true,
        build: selected_rows,
    },
    EntrySpec {
        id: "readout_project_rows",
        names: &["readout_project_rows"],
        family: "readout",
        library: true,
        build: readout_project_rows,
    },
    EntrySpec {
        id: "draft_rows",
        names: &["draft_rows"],
        family: "readout",
        library: true,
        build: draft_rows,
    },
    EntrySpec {
        id: "embedding_rows",
        names: &["embedding_rows", "qwen_embedding_rows"],
        family: "readout",
        library: true,
        build: embedding_rows,
    },
    EntrySpec {
        id: "routed_route",
        names: &["routed_route"],
        family: "routed",
        library: false,
        build: routed_route,
    },
    EntrySpec {
        id: "routed_expand",
        names: &["routed_expand"],
        family: "routed",
        library: true,
        build: routed_expand,
    },
    EntrySpec {
        id: "routed_output",
        names: &["routed_output"],
        family: "routed",
        library: true,
        build: routed_output,
    },
    EntrySpec {
        id: "routed_group",
        names: &["routed_group"],
        family: "routed",
        library: false,
        build: routed_group,
    },
    EntrySpec {
        id: "routed_experts",
        names: &["routed_experts"],
        family: "routed",
        library: true,
        build: routed_experts,
    },
    EntrySpec {
        id: "routed_combine",
        names: &["routed_combine"],
        family: "routed",
        library: true,
        build: routed_combine,
    },
    EntrySpec {
        id: "shape_rows",
        names: &["shape_rows"],
        family: "sampling",
        library: false,
        build: shape_rows,
    },
    EntrySpec {
        id: "sample_rows",
        names: &["sample_rows"],
        family: "sampling",
        library: false,
        build: sample_rows,
    },
    EntrySpec {
        id: "import_dense",
        names: &["import_dense"],
        family: "import",
        library: false,
        build: import_dense,
    },
    EntrySpec {
        id: "repack_weight",
        names: &["repack_weight"],
        family: "import",
        library: false,
        build: repack_weight,
    },
    EntrySpec {
        id: "copy_rows",
        names: &["copy_rows"],
        family: "state",
        library: false,
        build: copy_rows,
    },
    EntrySpec {
        id: "conditioning_overlay",
        names: &["conditioning_overlay", "qwen_conditioning_overlay"],
        family: "state",
        library: false,
        build: conditioning_overlay,
    },
    EntrySpec {
        id: "vision_patch_stem",
        names: &["vision_patch_stem"],
        family: "vision",
        library: false,
        build: vision_stem,
    },
    EntrySpec {
        id: "vision_norm",
        names: &["vision_norm"],
        family: "vision",
        library: false,
        build: vision_norm,
    },
    EntrySpec {
        id: "vision_linear",
        names: &["vision_linear"],
        family: "vision",
        library: false,
        build: vision_linear,
    },
    EntrySpec {
        id: "vision_attention",
        names: &["vision_attention"],
        family: "vision",
        library: false,
        build: vision_attention,
    },
];

// ---------------------------------------------------------------------------
// Configurations
// ---------------------------------------------------------------------------

/// A tuning parameter of the configuration domain: an entry parameter by its
/// name, a launch-scoped one as `name@launch` (see `specialization`).
struct Parameter {
    name: String,
    values: Vec<u64>,
}

/// The entry's parameters, then every launch's scoped parameters.
fn parameters(native: &NativeImplementation) -> Vec<Parameter> {
    let entry = native.params.iter().map(|p| Parameter {
        name: p.name.clone(),
        values: p.values.clone(),
    });
    let scoped = native
        .launches
        .iter()
        .enumerate()
        .flat_map(|(launch, declared)| {
            declared.params.iter().map(move |p| Parameter {
                name: format!("{}@{launch}", p.name),
                values: p.values.clone(),
            })
        });
    entry.chain(scoped).collect()
}

/// Every configuration when the domain has at most 48; otherwise the
/// defaults, each single-parameter variation of them and 8 pseudo-random
/// configurations. Inadmissible configurations (`where`) are dropped.
fn configurations(
    native: &NativeImplementation,
    device: &Device,
    statics: &[(&str, u64)],
    seed: &str,
) -> Vec<Vec<(String, u64)>> {
    let params = &parameters(native);
    let total = params.iter().map(|p| p.values.len()).product::<usize>();
    let offered = native.at_device(device.properties());
    // The default the opened device offers at the statics, each parameter's
    // value in `parameters`' order.
    let at = statics
        .iter()
        .fold(NativeSpecialization::new(), |at, (name, value)| at.with_static(*name, *value));
    let defaults = &match offered.default_specialization(&at) {
        Ok(defaults) => defaults,
        Err(NativeSpecializationError::Inadmissible) => return Vec::new(),
        Err(error) => panic!("{seed}: no default at {statics:?}: {error:?}"),
    };
    let valued = |value: Option<u64>| value.expect("a default values every parameter");
    let default = native
        .params
        .iter()
        .map(|p| valued(defaults.param(&p.name)))
        .chain(native.launches.iter().enumerate().flat_map(|(launch, declared)| {
            declared.params.iter().map(move |p| valued(defaults.launch_param(launch, &p.name)))
        }))
        .collect::<Vec<u64>>();
    let mut chosen: Vec<Vec<u64>> = Vec::new();
    let push = |config: Vec<u64>, chosen: &mut Vec<Vec<u64>>| {
        if !chosen.contains(&config) {
            chosen.push(config);
        }
    };
    if total <= 48 {
        let mut index = vec![0usize; params.len()];
        loop {
            push(
                index
                    .iter()
                    .zip(params)
                    .map(|(i, p)| p.values[*i])
                    .collect(),
                &mut chosen,
            );
            let mut digit = 0;
            loop {
                if digit == params.len() {
                    break;
                }
                index[digit] += 1;
                if index[digit] < params[digit].values.len() {
                    break;
                }
                index[digit] = 0;
                digit += 1;
            }
            if digit == params.len() {
                break;
            }
        }
    } else {
        push(default.clone(), &mut chosen);
        for (i, parameter) in params.iter().enumerate() {
            for value in parameter.values.iter().filter(|value| **value != default[i]) {
                let mut config = default.clone();
                config[i] = *value;
                push(config, &mut chosen);
            }
        }
        let mut rng = Rng::keyed(
            seed.bytes()
                .fold(7u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b))),
        );
        for _ in 0..8 {
            push(
                params
                    .iter()
                    .map(|p| p.values[rng.below(p.values.len())])
                    .collect(),
                &mut chosen,
            );
        }
    }
    chosen
        .into_iter()
        .map(|config| {
            params
                .iter()
                .map(|p| p.name.clone())
                .zip(config)
                .collect::<Vec<_>>()
        })
        .filter(
            |config| match offered.validate(&specialization(statics, config)) {
                Ok(_) => true,
                Err(error) => {
                    if std::env::var_os("GOLDEN_VERBOSE").is_some() {
                        println!("{seed}: configuration {config:?} rejected: {error:?}");
                    }
                    false
                }
            },
        )
        .collect()
}

fn specialization(statics: &[(&str, u64)], config: &[(String, u64)]) -> NativeSpecialization {
    let with_statics = statics
        .iter()
        .fold(NativeSpecialization::new(), |s, (name, value)| {
            s.with_static(*name, *value)
        });
    config.iter().fold(with_statics, |s, (name, value)| {
        match name.split_once('@') {
            Some((scoped, launch)) => s.with_launch_param(launch.parse().unwrap(), scoped, *value),
            None => s.with_param(name.clone(), *value),
        }
    })
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

fn outputs(function: &Function, args: &[Value], result: Value, out: &mut Vec<(String, Vec<u8>)>) {
    fn flatten(value: Value, index: &mut usize, out: &mut Vec<(String, Vec<u8>)>) {
        match value {
            Value::Unit => {}
            Value::Tuple(values) => {
                for value in values {
                    flatten(value, index, out);
                }
            }
            Value::Tensor(tensor) | Value::Move(tensor) => {
                out.push((format!("r{index}"), tensor.read().unwrap()));
                *index += 1;
            }
            Value::Scalar(scalar) => {
                out.push((format!("r{index}"), format!("{scalar:?}").into_bytes()));
                *index += 1;
            }
        }
    }
    flatten(result, &mut 0, out);
    for ((name, ty), value) in function.parameters().iter().zip(args) {
        if let (
            SignatureType::Tensor {
                access: TensorAccess::Mutable,
                ..
            },
            Value::Tensor(tensor),
        ) = (ty, value)
        {
            out.push((name.clone(), tensor.read().unwrap()));
        }
    }
}

fn run(
    ctx: &Ctx,
    kernel: &seismic::dynamic::Kernel,
    case: &Case,
) -> Result<Vec<(String, String)>, Error> {
    let slabs = case.args.iter().find_map(|arg| match arg {
        Arg::Region { banks, .. } => Some(ctx.slabs(banks)),
        _ => None,
    });
    let args = case
        .args
        .iter()
        .map(|arg| match arg {
            Arg::Shared(tensor) => Value::Tensor(tensor.clone()),
            Arg::Mutable {
                element,
                shape,
                bytes,
            } => Value::Tensor(ctx.tensor(*element, shape, bytes)),
            Arg::Region { region, .. } => {
                let slabs = slabs.as_ref().expect("a region's store");
                Value::Tensor(slabs.logical_region(*region).unwrap().into())
            }
            Arg::Scalar(scalar) => Value::Scalar(scalar.clone()),
        })
        .collect::<Vec<_>>();
    let parameters = kernel.function().parameters().len();
    assert_eq!(args.len(), parameters, "{}: arguments", case.label);
    let result = kernel.call(&args)?;
    let mut out = Vec::new();
    outputs(kernel.function(), &args, result, &mut out);
    Ok(out
        .into_iter()
        .map(|(name, bytes)| (name, hash(&bytes)))
        .collect())
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Mode {
    Record,
    Compare,
}

struct Report {
    compared: usize,
    mismatches: Vec<String>,
    nondeterministic: Vec<String>,
}

fn run_entry(
    ctx: &Ctx,
    checked: &CheckedModule,
    module: &Module,
    spec: &EntrySpec,
    mode: Mode,
    dir: &Path,
    report: &mut Report,
) {
    let Some(name) = spec
        .names
        .iter()
        .copied()
        .find(|name| checked.entry_named(name).is_some())
    else {
        panic!("{}: none of {:?} is an entry", spec.id, spec.names);
    };
    let id = checked.entry_named(name).unwrap();
    let Some(native) = checked.native_implementation(id, ctx.backend) else {
        println!("{}: no {:?} implementation", spec.id, ctx.backend);
        return;
    };
    let function = module.function(name).unwrap();
    let started = std::time::Instant::now();
    // `GOLDEN_VARIANTS` runs only the listed variants (a long entry split
    // over several runs); their keys go to their own golden file.
    let only = std::env::var("GOLDEN_VARIANTS")
        .ok()
        .filter(|list| !list.is_empty());
    // `GOLDEN_CONFIGURATIONS=a..b` runs configurations a..b of each variant
    // (a variant whose configurations outlast one run); its keys go to their
    // own golden file too.
    let slice = std::env::var("GOLDEN_CONFIGURATIONS")
        .ok()
        .filter(|range| !range.is_empty())
        .map(|range| {
            let (start, end) = range
                .split_once("..")
                .expect("GOLDEN_CONFIGURATIONS is a..b");
            start.parse::<usize>().unwrap()..end.parse::<usize>().unwrap()
        });
    let variants = (spec.build)(ctx)
        .into_iter()
        .filter(|variant| {
            only.as_deref()
                .is_none_or(|list| list.split(',').any(|label| label.trim() == variant.label))
        })
        .collect::<Vec<_>>();
    let mut lines: BTreeMap<String, String> = BTreeMap::new();
    let mut prepared = 0usize;
    for variant in &variants {
        // A variant names the statics of either backend's declaration. The
        // golden entries run over the single residual stream: those of the
        // streams' join (`SN` 1, `IN` 0) and input form (`PT` 1, `NM` the
        // row width, `D` or `H`) that the declaration names. A static named
        // by neither is the dimension of an operand the cases leave absent.
        let width = variant
            .statics
            .iter()
            .find(|(name, _)| *name == "D" || *name == "H")
            .map_or(0, |(_, value)| *value);
        let named = variant
            .statics
            .iter()
            .copied()
            .chain([("SN", 1), ("IN", 0), ("PT", 1), ("NM", width)])
            .collect::<Vec<_>>();
        let statics = native
            .statics
            .iter()
            .map(|name| {
                let value = named
                    .iter()
                    .find(|(known, _)| known == name)
                    .map_or(0, |(_, value)| *value);
                (name.as_str(), value)
            })
            .collect::<Vec<_>>();
        let elements = variant
            .elements
            .iter()
            .map(|(n, e)| (n.to_string(), *e))
            .collect::<BTreeMap<_, _>>();
        let bindings = elements
            .iter()
            .fold(ElementBindings::new(), |bindings, (name, element)| {
                bindings.bind(name, element.id())
            });
        let formed = native
            .at_elements(&bindings)
            .expect("the variant's elements form the implementation");
        let mut configs = configurations(&formed, &ctx.device, &statics, spec.id);
        if configs.is_empty() {
            println!("{}|{}: {:?} admits no configuration", spec.id, variant.label, ctx.backend);
        }
        if !variant.every_configuration {
            configs.truncate(3);
        }
        if let Some(range) = &slice {
            configs = configs
                .into_iter()
                .skip(range.start)
                .take(range.end - range.start)
                .collect();
        }
        for config in &configs {
            let config_label = config
                .iter()
                .map(|(n, v)| format!("{n}={v}"))
                .collect::<Vec<_>>()
                .join(",");
            let prefix = format!("{}|{}", variant.label, config_label);
            let kernel = match function.prepare_native(
                &ctx.charges,
                elements.clone(),
                specialization(&statics, config),
            ) {
                Ok(kernel) => kernel,
                Err(error) => {
                    lines.insert(format!("{prefix}|prepare"), format!("ERR {}", error.kind));
                    if std::env::var_os("GOLDEN_VERBOSE").is_some() {
                        println!("{}: {prefix}: {}", spec.id, error.message);
                    }
                    continue;
                }
            };
            prepared += 1;
            for case in &variant.cases {
                let key = format!("{prefix}|{}", case.label);
                match run(ctx, &kernel, case) {
                    Ok(outputs) => {
                        let again = if mode == Mode::Record {
                            Some(run(ctx, &kernel, case))
                        } else {
                            None
                        };
                        for (output, digest) in &outputs {
                            let stable = match &again {
                                Some(Ok(second)) => {
                                    second.iter().any(|(n, d)| n == output && d == digest)
                                }
                                _ => true,
                            };
                            if !stable {
                                report
                                    .nondeterministic
                                    .push(format!("{}: {key}|{output}", spec.id));
                            }
                            lines.insert(
                                format!("{key}|{output}"),
                                if stable {
                                    digest.clone()
                                } else {
                                    "NONDET".into()
                                },
                            );
                        }
                    }
                    Err(error) => {
                        if std::env::var_os("GOLDEN_VERBOSE").is_some() {
                            println!("{}: {key}: {}", spec.id, error.message);
                        }
                        lines.insert(format!("{key}|call"), format!("ERR {}", error.kind));
                    }
                }
            }
        }
    }
    let variants_part = only
        .as_ref()
        .map_or(String::new(), |list| format!(".{}", list.replace(',', "+")));
    let slice_part = slice.as_ref().map_or(String::new(), |range| {
        format!(".c{}-{}", range.start, range.end)
    });
    let path = dir.join(format!("{}{variants_part}{slice_part}.golden", spec.id));
    match mode {
        Mode::Record => {
            let mut text = String::new();
            for (key, value) in &lines {
                writeln!(text, "{key}\t{value}").unwrap();
            }
            std::fs::write(&path, text).unwrap();
        }
        Mode::Compare => {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let golden = text
                .lines()
                .map(|line| {
                    let (key, value) = line.split_once('\t').unwrap();
                    (key.to_string(), value.to_string())
                })
                .collect::<BTreeMap<_, _>>();
            let keys = golden.keys().chain(lines.keys()).collect::<BTreeSet<_>>();
            for key in keys {
                let (expected, actual) = (golden.get(key), lines.get(key));
                report.compared += 1;
                if expected == Some(&"NONDET".to_string()) {
                    continue;
                }
                if expected != actual {
                    report.mismatches.push(format!(
                        "{}: {key}: golden {expected:?} now {actual:?}",
                        spec.id
                    ));
                }
            }
        }
    }
    let errors = lines.values().filter(|v| v.starts_with("ERR")).count();
    println!(
        "{}: {} keys ({errors} error keys), {prepared} configurations prepared, {:.1}s",
        spec.id,
        lines.len(),
        started.elapsed().as_secs_f64()
    );
}

#[test]
#[ignore = "golden capture/compare; run explicitly with GOLDEN_MODE and GOLDEN_DIR"]
fn golden() {
    let mode = match std::env::var("GOLDEN_MODE").as_deref() {
        Ok("record") => Mode::Record,
        Ok("compare") => Mode::Compare,
        other => panic!("GOLDEN_MODE must be record or compare, got {other:?}"),
    };
    let catalog = seismic::Devices::discover(&[]).unwrap();
    // `GOLDEN_BACKEND=vulkan` selects Vulkan (never chosen by default: a CUDA
    // host also has a Vulkan device).
    let backends = match std::env::var("GOLDEN_BACKEND").ok().as_deref() {
        Some("vulkan") => vec![BackendName::Vulkan],
        Some("cuda") => vec![BackendName::Cuda],
        Some("metal") => vec![BackendName::Metal],
        Some(other) => panic!("GOLDEN_BACKEND={other}: expected metal, cuda or vulkan"),
        None => vec![BackendName::Metal, BackendName::Cuda],
    };
    let (backend, device) = backends
        .into_iter()
        .find_map(|backend| {
            catalog
                .open_backend(backend)
                .ok()
                .map(|device| (backend, device))
        })
        .expect("a device of the selected backend");
    let dir = PathBuf::from(std::env::var("GOLDEN_DIR").expect("GOLDEN_DIR"))
        .join(format!("{backend:?}").to_lowercase());
    std::fs::create_dir_all(&dir).unwrap();
    let families = std::env::var("GOLDEN_FAMILIES").unwrap_or_else(|_| "all".into());
    let families = families.split(',').map(str::trim).collect::<Vec<_>>();
    let entries = std::env::var("GOLDEN_ENTRIES")
        .ok()
        .filter(|list| !list.is_empty());
    let entries = entries
        .as_deref()
        .map(|list| list.split(',').map(str::trim).collect::<Vec<_>>());
    let gguf = std::env::var_os("GOLDEN_GGUF").map(|path| Gguf::open(Path::new(&path)));
    let ctx = Ctx {
        charges: seismic::Charges::tally(&device),
        device,
        backend,
        gguf,
        weights: Default::default(),
    };
    let kernels = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    )
    .join("kernels");
    // `GOLDEN_SOURCES` names the declaration files to load (so another
    // family's in-progress declarations cannot block a run); default: all.
    let sources = match std::env::var("GOLDEN_SOURCES")
        .ok()
        .filter(|list| !list.is_empty())
    {
        Some(list) => list
            .split(',')
            .map(|name| kernels.join(name.trim()))
            .collect::<Vec<_>>(),
        None => vec![kernels],
    };
    let checked = seismic_native_library::load(&sources, seismic_std::sources())
        .unwrap()
        .module;
    let module = Module::load(&sources, true).unwrap();
    let mut report = Report {
        compared: 0,
        mismatches: Vec::new(),
        nondeterministic: Vec::new(),
    };
    for spec in ENTRIES {
        let selected = families.iter().any(|family| {
            *family == "all" || *family == spec.family || (*family == "library" && spec.library)
        }) && entries.as_ref().is_none_or(|list| list.contains(&spec.id));
        if selected {
            run_entry(&ctx, &checked, &module, spec, mode, &dir, &mut report);
        }
    }
    for line in &report.nondeterministic {
        println!("NONDETERMINISTIC {line}");
    }
    if mode == Mode::Compare {
        for line in &report.mismatches {
            println!("MISMATCH {line}");
        }
        println!(
            "compared {} keys, {} mismatches",
            report.compared,
            report.mismatches.len()
        );
        assert!(
            report.mismatches.is_empty(),
            "{} golden mismatches",
            report.mismatches.len()
        );
    }
}
