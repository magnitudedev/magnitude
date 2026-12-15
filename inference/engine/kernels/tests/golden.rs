//! Hash the mutable results of typed Seismic entries at representative
//! model geometries. The executable stays fixed while edits to computation
//! bodies are loaded from disk. ABI changes require rebuilding the bindings.
//!
//! Record mode repeats every case with fresh output and state buffers.
//! Comparison requires the same set of outputs and identical bytes.
//!
//! Choose `record` or `compare` in GOLDEN_MODE and set GOLDEN_DIR to the baseline
//! directory. Model projections read GOLDEN_GGUF, the Qwen3.5-4B-Q4_K_M weights.
//! Narrow the run with GOLDEN_FAMILIES, for example `projection,readout`.
//!
//! Optional filters include GOLDEN_ENTRIES, GOLDEN_VARIANTS, GOLDEN_SOURCES
//! and GOLDEN_BACKEND. GOLDEN_VERBOSE prints each selected case.
//! Families include projection, attention, recurrent,
//! readout, routed, sampling, import, state, vision, library and all.

use magnitude_ggml::Encoding;
use magnitude_kernels::entries;
use seismic::kernel::{
    CertifiedTensor, FormedCompiledKernel, KernelEntry, RowRegime, StagedBindings,
};
use seismic::{BackendName, Device, Element, Layout, PrecisionContract, Tensor};
use seismic_build::bindings::checked_modules;
use seismic_lang::registry::{bf16_round, f16_bits};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod common;
mod gguf_formats;
#[path = "common/golden.rs"]
mod golden_digest;
#[path = "common/grouped.rs"]
#[allow(
    dead_code,
    reason = "golden dispatches live sources and only needs the host reference"
)]
mod grouped;
#[path = "common/tensors.rs"]
mod tensors;

use gguf_formats::{Format, Rng};
use golden_digest::hash;
use grouped::Tables;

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

/// Host image re-uploaded for every invocation of a stateful case.
struct Initial {
    element: Element,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

impl Initial {
    fn upload(&self, ctx: &Ctx) -> Tensor {
        ctx.tensor(self.element, &self.shape, &self.bytes)
    }
}

fn digest(tensor: &Tensor) -> String {
    hash(&tensor.read_to_host().unwrap())
}

fn regime(rows: usize) -> RowRegime {
    [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill]
        .into_iter()
        .find(|r| r.served_row_range().unwrap().contains(&(rows as u64)))
        .unwrap_or(RowRegime::General)
}

type Digests = Vec<(&'static str, String)>;

struct Case {
    label: String,
    invoke: Box<dyn Fn(&Ctx) -> Digests>,
}

impl Case {
    fn new(label: String, invoke: impl Fn(&Ctx) -> Digests + 'static) -> Self {
        Self {
            label,
            invoke: Box::new(invoke),
        }
    }
}

struct Variant {
    label: String,
    cases: Vec<Case>,
}

type Specialization = (&'static str, StagedBindings, PrecisionContract, RowRegime);

struct Ctx {
    sources: HashMap<String, Arc<str>>,
    kernels: RefCell<HashMap<Specialization, Arc<FormedCompiledKernel>>>,
    device: Device,
    /// What its tensors and kernels allocate through: the device's tallies.
    charges: seismic::Charges,
    backend: BackendName,
    gguf: Option<Gguf>,
    /// Resident real weights by (tensor name, rows).
    weights: RefCell<HashMap<(String, usize), (Tensor, Format)>>,
}

impl Ctx {
    fn load(device: Device, paths: &[PathBuf], gguf: Option<Gguf>) -> Self {
        Self {
            sources: live_sources(paths),
            kernels: RefCell::default(),
            charges: seismic::Charges::tally(&device),
            backend: device.backend(),
            device,
            gguf,
            weights: Default::default(),
        }
    }

    /// Golden state cases place all logical rows in a single physical slab.
    fn state<const N: usize>(&self, planes: [&Initial; N]) -> (seismic::SlabTensor, [Tensor; N]) {
        let rows = planes[0].shape[0];
        let regions = planes.map(|plane| {
            assert_eq!(plane.shape[0], rows);
            seismic::SlabRegion {
                element: plane.element,
                row_shape: plane.shape[1..].to_vec(),
            }
        });
        let store = common::slab_tensor(&self.device, rows, rows, &regions);
        store.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let tensors = std::array::from_fn(|i| {
            store
                .region_rows(i, 0, rows)
                .unwrap()
                .write_from_host(&planes[i].bytes)
                .unwrap();
            store.logical_region(i).unwrap()
        });
        (store, tensors)
    }

    fn zeros(&self, element: Element, shape: &[u64]) -> Tensor {
        Tensor::zeros(&self.charges, element, shape).unwrap()
    }

    /// Form once per entry, specialization and served row range. The generated
    /// argument encoder remains the sole definition of argument order and types.
    fn dispatch<E: KernelEntry>(
        &self,
        spec: &E::Spec,
        args: &E::Args<'_>,
        regime: RowRegime,
        dims: &[(&'static str, u64)],
    ) {
        E::validate_optional_ports(spec, args).unwrap();
        let key = (
            E::ENTRY_NAME,
            E::encode_spec(spec),
            E::spec_precision(spec).clone(),
            regime,
        );
        let kernel = self
            .kernels
            .borrow_mut()
            .entry(key)
            .or_insert_with_key(|(name, bindings, precision, regime)| {
                let source = self
                    .sources
                    .get(*name)
                    .unwrap_or_else(|| panic!("missing computation {name}"));
                self.device
                    .form_entry(source, name, bindings, precision.clone(), *regime)
                    .unwrap_or_else(|e| panic!("forming {name} for {regime:?}: {e}"))
            })
            .clone();
        let mut encoded = E::bind_args(args, None);
        for &(name, value) in dims {
            encoded.push_dim(name, value);
        }
        let mut batch = self.device.batch();
        batch.enqueue_encoded(&kernel, &encoded).unwrap();
        batch
            .submit_with_charges(&self.charges)
            .unwrap()
            .wait()
            .unwrap();
    }

    fn layout(&self) -> Layout {
        self.backend.resident_layout()
    }
    fn tensor(&self, element: Element, shape: &[u64], bytes: &[u8]) -> Tensor {
        Tensor::from_host(&self.charges, element, shape, bytes)
            .unwrap_or_else(|e| panic!("upload {} {shape:?}: {e}", element.name()))
    }
    fn dense(&self, element: Element, shape: &[u64], values: &[f32]) -> Tensor {
        self.tensor(element, shape, &dense_bytes(element, values))
    }
    fn dense_mut(&self, element: Element, shape: &[u64], values: &[f32]) -> Initial {
        Initial {
            element,
            shape: shape.to_vec(),
            bytes: dense_bytes(element, values),
        }
    }
    fn ints(&self, shape: &[u64], values: &[i32]) -> Tensor {
        self.tensor(Element::i32(), shape, &i32_bytes(values))
    }
    fn indices(&self, shape: &[u64], values: &[u32]) -> Tensor {
        self.tensor(Element::u32(), shape, &u32_bytes(values))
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
    fn norm(&self, name: &str, element: Element) -> Tensor {
        let values = self.gguf().f32s(name);
        self.dense(element, &[values.len() as u64], &values)
    }
}

/// `out_rows` for O of M rows: the identity when O == M, else a scattered
/// ascending selection that ends at the last row.
fn out_rows(m: usize, o: usize) -> Vec<u32> {
    if o == m {
        return (0..m as u32).collect();
    }
    (0..o)
        .map(|i| if i + 1 == o { m - 1 } else { i * m / o } as u32)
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
/// element, optional dense weight representation).
fn projection_variants() -> Vec<(&'static str, Element, Element, Option<Element>)> {
    vec![
        ("bf16", bf16(), f32e(), None),
        ("f16", f16(), bf16(), None),
        ("f32", f32e(), f32e(), None),
        ("dense-bf16", bf16(), f32e(), Some(bf16())),
        ("dense-f16", f16(), f32e(), Some(f16())),
    ]
}

fn dense_expand(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense)| {
            let (gate, gf) = ctx.real("blk.0.ffn_gate.weight", FFN, dense);
            let (up, uf) = ctx.real("blk.0.ffn_up.weight", FFN, dense);
            let norm = ctx.norm("blk.0.post_attention_norm.weight", nw);
            let weight_element = |f: Format| dense.unwrap_or_else(|| ctx.resident(f));
            let mut rng = Rng::keyed(1);
            let cases = PROJECTION_ROWS
                .iter()
                .map(|&(m, o)| {
                    use entries::dense_expand as entry;
                    let spec = entry::Spec {
                        nw,
                        gw: weight_element(gf),
                        uw: weight_element(uf),
                        a,
                        act: entry::GluActivation::Silu,
                        glu_limit: None,
                        gate_cap: None,
                        up_cap: None,
                        precision: PrecisionContract::Exact,
                        has_norm: true,
                        has_gate_scale: false,
                        has_up_scale: false,
                        has_gate_bound: false,
                        has_up_bound: false,
                    };
                    let residual = ctx.dense(
                        f32e(),
                        &[m as u64, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    );
                    let norm = norm.clone();
                    let gate_weight = gate.clone();
                    let up_weight = up.clone();
                    let out_rows = ctx.indices(&[o as u64], &out_rows(m, o));
                    Case::new(format!("m{m}o{o}"), move |ctx| {
                        let mut out = ctx.zeros(a, &[o as u64, FFN as u64]);
                        let args = entry::Args {
                            residual: &residual,
                            norm: Some(&norm),
                            gate_weight: &gate_weight,
                            up_weight: &up_weight,
                            out_rows: CertifiedTensor::host(&out_rows),
                            gate_scale: None,
                            up_scale: None,
                            gate_bound: None,
                            up_bound: None,
                            eps: 1e-6,
                            out: &mut out,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                        vec![("out", digest(&out))]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

fn dense_output(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, _, dense)| {
            let (down, df) = ctx.real("blk.0.ffn_down.weight", HIDDEN, dense);
            let mut rng = Rng::keyed(2);
            let cases = PROJECTION_ROWS
                .iter()
                .map(|&(m, o)| {
                    use entries::dense_output as entry;
                    let spec = entry::Spec {
                        dw: dense.unwrap_or_else(|| ctx.resident(df)),
                        a,
                        precision: PrecisionContract::Exact,
                        has_inject: false,
                        has_down_scale: false,
                        has_down_bound: false,
                    };
                    let residual = ctx.dense(
                        f32e(),
                        &[m as u64, 1, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    );
                    let product = ctx.dense(
                        a,
                        &[o as u64, FFN as u64],
                        &activations(&mut rng, o, FFN, 0.3),
                    );
                    let down_weight = down.clone();
                    let out_rows = ctx.indices(&[o as u64], &out_rows(m, o));
                    Case::new(format!("m{m}o{o}"), move |ctx| {
                        let mut out = ctx.zeros(f32e(), &[o as u64, 1, HIDDEN as u64]);
                        let args = entry::Args {
                            residual: &residual,
                            inject: None,
                            product: &product,
                            down_weight: &down_weight,
                            out_rows: CertifiedTensor::host(&out_rows),
                            down_scale: None,
                            down_bound: None,
                            out: &mut out,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[("IN", 0)]);
                        vec![("out", digest(&out))]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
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
        .map(|(label, a, nw, dense)| {
            let (q, qf) = ctx.real("blk.3.attn_q.weight", KV * GROUP * 2 * HEAD, dense);
            let (k, kf) = ctx.real("blk.3.attn_k.weight", KV * HEAD, dense);
            let (v, vf) = ctx.real("blk.3.attn_v.weight", KV * HEAD, dense);
            let norm = ctx.norm("blk.3.attn_norm.weight", nw);
            let element = |f: Format| dense.unwrap_or_else(|| ctx.resident(f));
            // Qwen's form: the gate is interleaved in the query segment, so
            // the gate segment is zero rows of the query's element.
            let mut rng = Rng::keyed(3);
            let cases = rows_only()
                .into_iter()
                .map(|m| {
                    use entries::attention_project as entry;
                    let spec = entry::Spec {
                        nw,
                        qw: element(qf),
                        gw: element(qf),
                        kw: element(kf),
                        vw: element(vf),
                        iqw: element(qf),
                        ikw: element(qf),
                        a,
                        y: a,
                        iy: a,
                        mode: entry::ProjectMode::Full,
                        precision: PrecisionContract::Exact,
                        has_input_norm: true,
                        has_query_weight: true,
                        has_gate_weight: false,
                        has_key_weight: true,
                        has_value_weight: true,
                        has_indexer_query_weight: false,
                        has_indexer_key_weight: false,
                        has_query_scale: false,
                        has_gate_scale: false,
                        has_key_scale: false,
                        has_value_scale: false,
                        has_query_bound: false,
                        has_gate_bound: false,
                        has_key_bound: false,
                        has_value_bound: false,
                        has_query_out: true,
                        has_gate_out: false,
                        has_key_out: true,
                        has_value_out: true,
                        has_indexer_query_out: false,
                        has_indexer_key_out: false,
                    };
                    let hidden = ctx.dense(
                        f32e(),
                        &[m as u64, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    );
                    let input_norm = norm.clone();
                    let query_weight = q.clone();
                    let key_weight = k.clone();
                    let value_weight = v.clone();
                    Case::new(format!("m{m}"), move |ctx| {
                        let mut query_out =
                            ctx.zeros(a, &[m as u64, (KV * GROUP * 2 * HEAD) as u64]);
                        let mut key_out = ctx.zeros(a, &[m as u64, (KV * HEAD) as u64]);
                        let mut value_out = ctx.zeros(a, &[m as u64, (KV * HEAD) as u64]);
                        let args = entry::Args {
                            hidden: &hidden,
                            input_norm: Some(&input_norm),
                            query_weight: Some(&query_weight),
                            gate_weight: None,
                            key_weight: Some(&key_weight),
                            value_weight: Some(&value_weight),
                            indexer_query_weight: None,
                            indexer_key_weight: None,
                            query_scale: None,
                            gate_scale: None,
                            key_scale: None,
                            value_scale: None,
                            query_bound: None,
                            gate_bound: None,
                            key_bound: None,
                            value_bound: None,
                            eps: 1e-6,
                            query_out: Some(&mut query_out),
                            gate_out: None,
                            key_out: Some(&mut key_out),
                            value_out: Some(&mut value_out),
                            indexer_query_out: None,
                            indexer_key_out: None,
                        };
                        ctx.dispatch::<entry::Entry>(
                            &spec,
                            &args,
                            regime(m),
                            &[("GR", 0), ("IQ", 0), ("IK", 0)],
                        );
                        vec![
                            ("query_out", digest(&query_out)),
                            ("key_out", digest(&key_out)),
                            ("value_out", digest(&value_out)),
                        ]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

fn attention_output(ctx: &Ctx) -> Vec<Variant> {
    project_gated_rows(ctx, "blk.3.attn_output.weight", KV * GROUP, HEAD, 0.5, 4)
}

fn recurrent_output(ctx: &Ctx) -> Vec<Variant> {
    project_gated_rows(ctx, "blk.0.ssm_out.weight", VALUE_HEADS, STATE, 1.0, 6)
}

/// Attention and recurrent state both produce gated rows for the same projection.
fn project_gated_rows(
    ctx: &Ctx,
    name: &str,
    heads: usize,
    width: usize,
    scale: f32,
    seed: u64,
) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, _, dense)| {
            let (weight, wf) = ctx.real(name, HIDDEN, dense);
            let mut rng = Rng::keyed(seed);
            let cases = rows_only()
                .into_iter()
                .map(|m| {
                    use entries::attention_output as entry;
                    let spec = entry::Spec {
                        ow: dense.unwrap_or_else(|| ctx.resident(wf)),
                        a,
                        unrounded: false,
                        precision: PrecisionContract::Exact,
                        has_output_scale: false,
                        has_output_bound: false,
                    };
                    let hidden = ctx.dense(
                        f32e(),
                        &[m as u64, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    );
                    let gated = ctx.dense(
                        a,
                        &[m as u64, heads as u64, width as u64],
                        &activations(&mut rng, m, heads * width, scale),
                    );
                    let output_weight = weight.clone();
                    Case::new(format!("m{m}"), move |ctx| {
                        let mut out = ctx.zeros(f32e(), &[m as u64, HIDDEN as u64]);
                        let args = entry::Args {
                            hidden: &hidden,
                            gated: &gated,
                            output_weight: &output_weight,
                            output_scale: None,
                            output_bound: None,
                            out: &mut out,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                        vec![("out", digest(&out))]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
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

fn recurrent_project(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense)| {
            let (qkv, qf) = ctx.real("blk.0.attn_qkv.weight", recurrent_channels(), dense);
            let (gate, gf) = ctx.real("blk.0.attn_gate.weight", VALUE_HEADS * STATE, dense);
            let (alpha, af) = ctx.real("blk.0.ssm_alpha.weight", VALUE_HEADS, dense);
            let (beta, bf) = ctx.real("blk.0.ssm_beta.weight", VALUE_HEADS, dense);
            let norm = ctx.norm("blk.0.attn_norm.weight", nw);
            let element = |f: Format| dense.unwrap_or_else(|| ctx.resident(f));
            let mut rng = Rng::keyed(5);
            let cases = rows_only()
                .into_iter()
                .map(|m| {
                    use entries::gated_delta_project as entry;
                    let spec = entry::Spec {
                        nw,
                        qw: element(qf),
                        gw: element(gf),
                        aw: element(af),
                        bw: element(bf),
                        a,
                        precision: PrecisionContract::Exact,
                        has_input_norm: true,
                        has_qkv_bound: false,
                        has_gate_bound: false,
                    };
                    let hidden = ctx.dense(
                        f32e(),
                        &[m as u64, 1, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    );
                    let input_norm = norm.clone();
                    let qkv_weight = qkv.clone();
                    let gate_weight = gate.clone();
                    let alpha_weight = alpha.clone();
                    let beta_weight = beta.clone();
                    Case::new(format!("m{m}"), move |ctx| {
                        let mut out = ctx.zeros(a, &[m as u64, (recurrent_width()) as u64]);
                        let args = entry::Args {
                            hidden: &hidden,
                            input_norm: Some(&input_norm),
                            qkv_weight: &qkv_weight,
                            gate_weight: &gate_weight,
                            alpha_weight: &alpha_weight,
                            beta_weight: &beta_weight,
                            qkv_bound: None,
                            gate_bound: None,
                            eps: 1e-6,
                            out: &mut out,
                        };
                        ctx.dispatch::<entry::Entry>(
                            &spec,
                            &args,
                            regime(m),
                            &[
                                ("NK", KEY_HEADS as u64),
                                ("NV", VALUE_HEADS as u64),
                                ("W", STATE as u64),
                            ],
                        );
                        vec![("out", digest(&out))]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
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
    let mut projection = (0..rows * width)
        .map(|_| rng.uniform(-1.0, 1.0))
        .collect::<Vec<_>>();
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
        segments.extend((row as u32).to_le_bytes());
        segments.extend(((row + slot.rows) as u32).to_le_bytes());
        row += slot.rows;
    }

    let b = slots.len() as u64;
    let gguf = ctx.gguf();
    let convolution = gguf.f32s("blk.0.ssm_conv1d.weight");
    {
        use entries::gated_delta as entry;
        let spec = entry::Spec {
            a,
            rn: f32e(),
            grouped,
            gate_fn: entry::GateFunction::Silu,
            precision: PrecisionContract::Exact,
        };
        let projection = ctx.dense(a, &[rows as u64, width as u64], &projection);
        let convolution = ctx.dense(f32e(), &[channels as u64, CONVOLUTION as u64], &convolution);
        let rate = ctx.dense(f32e(), &[VALUE_HEADS as u64], &gguf.f32s("blk.0.ssm_a"));
        let time_bias = ctx.dense(
            f32e(),
            &[VALUE_HEADS as u64],
            &gguf.f32s("blk.0.ssm_dt.bias"),
        );
        let recurrent_norm = ctx.norm("blk.0.ssm_norm.weight", f32e());
        let segments = ctx.tensor(Element::u64(), &[b], &segments);
        let stop = ctx.indices(
            &[b],
            &slots.iter().map(|s| s.stop as u32).collect::<Vec<_>>(),
        );
        let previous_bank = ctx.indices(
            &[b],
            &slots.iter().map(|s| s.previous as u32).collect::<Vec<_>>(),
        );
        let previous_tape = ctx.indices(&[b], &vec![0; slots.len()]);
        let following_bank = ctx.indices(
            &[b],
            &slots.iter().map(|s| s.following as u32).collect::<Vec<_>>(),
        );
        let initial_window = ctx.dense_mut(
            a,
            &[
                banks as u64,
                (CONVOLUTION - 1 + TAPE) as u64,
                channels as u64,
            ],
            &window,
        );
        let initial_delta = ctx.dense_mut(
            f32e(),
            &[banks as u64, VALUE_HEADS as u64, STATE as u64, STATE as u64],
            &delta,
        );
        let initial_tape =
            ctx.dense_mut(f32e(), &[banks as u64, TAPE as u64, tape_row as u64], &tape);
        Case::new(label.to_owned(), move |ctx| {
            let (_store, [mut window, mut delta, mut tape]) =
                ctx.state([&initial_window, &initial_delta, &initial_tape]);
            let mut out = ctx.zeros(a, &[rows as u64, VALUE_HEADS as u64, STATE as u64]);
            let args = entry::Args {
                projection: &projection,
                convolution: &convolution,
                rate: &rate,
                time_bias: &time_bias,
                recurrent_norm: &recurrent_norm,
                segments: CertifiedTensor::host(&segments),
                stop: CertifiedTensor::host(&stop),
                previous_bank: CertifiedTensor::host(&previous_bank),
                previous_tape: CertifiedTensor::host(&previous_tape),
                following_bank: CertifiedTensor::host(&following_bank),
                window: &mut window,
                delta: &mut delta,
                tape: &mut tape,
                norm_eps: 1e-6 * STATE as f32,
                eps: 1e-6,
                slab_banks: banks as u32,
                out: &mut out,
            };
            ctx.dispatch::<entry::Entry>(
                &spec,
                &args,
                regime(rows),
                &[
                    ("NK", KEY_HEADS as u64),
                    ("NV", VALUE_HEADS as u64),
                    ("W", STATE as u64),
                ],
            );
            vec![
                ("window", digest(&window)),
                ("delta", digest(&delta)),
                ("tape", digest(&tape)),
                ("out", digest(&out)),
            ]
        })
    }
}

fn recurrent_state(ctx: &Ctx) -> Vec<Variant> {
    let slot = |rows, stop, previous, following| Slot {
        rows,
        stop,
        previous,
        following,
    };
    [("bf16", bf16()), ("f32", f32e())]
        .into_iter()
        .map(|(label, a)| {
            let cases = vec![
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
                recurrent_case(ctx, a, "m20stop0", 20, &[slot(19, 0, 0, 1)], 3, false, 37),
            ];
            Variant {
                label: label.into(),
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
            .map(|(m, o)| {
                use entries::readout_features_rows as entry;
                let spec = entry::Spec {
                    nw,
                    a,
                    precision: PrecisionContract::Exact,
                    has_norm: true,
                };
                let hidden = ctx.dense(
                    f32e(),
                    &[m as u64, 1, HIDDEN as u64],
                    &activations(&mut rng, m, HIDDEN, 1.0),
                );
                let norm = norm.clone();
                let out_rows = ctx.indices(&[o as u64], &out_rows(m, o));
                Case::new(format!("m{m}o{o}"), move |ctx| {
                    let mut out = ctx.zeros(a, &[o as u64, HIDDEN as u64]);
                    let args = entry::Args {
                        hidden: &hidden,
                        norm: Some(&norm),
                        out_rows: CertifiedTensor::host(&out_rows),
                        eps: 1e-6,
                        out: &mut out,
                    };
                    ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                    vec![("out", digest(&out))]
                })
            })
            .collect();
        Variant {
            label: label.into(),
            cases,
        }
    })
    .collect()
}

fn head_rows(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense)| {
            let (weight, wf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
            let norm = ctx.norm("output_norm.weight", nw);
            let mut rng = Rng::keyed(8);
            let cases = PROJECTION_ROWS
                .iter()
                .map(|&(m, o)| {
                    use entries::readout_head_rows as entry;
                    let spec = entry::Spec {
                        nw,
                        ow: dense.unwrap_or_else(|| ctx.resident(wf)),
                        a,
                        softcap: None,
                        precision: PrecisionContract::Exact,
                        has_norm: true,
                        has_weight_scale: false,
                    };
                    let hidden = ctx.dense(
                        f32e(),
                        &[m as u64, 1, HIDDEN as u64],
                        &activations(&mut rng, m, HIDDEN, 1.0),
                    );
                    let norm = norm.clone();
                    let weight = weight.clone();
                    let out_rows = ctx.indices(&[o as u64], &out_rows(m, o));
                    Case::new(format!("m{m}o{o}"), move |ctx| {
                        let mut out = ctx.zeros(f32e(), &[o as u64, VOCABULARY_SLICE as u64]);
                        let args = entry::Args {
                            hidden: &hidden,
                            norm: Some(&norm),
                            weight: &weight,
                            out_rows: CertifiedTensor::host(&out_rows),
                            weight_scale: None,
                            eps: 1e-6,
                            out: &mut out,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                        vec![("out", digest(&out))]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

fn selected_rows(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, nw, dense)| {
            let (weight, wf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
            let norm = ctx.norm("output_norm.weight", nw);
            let mut rng = Rng::keyed(9);
            let cases = PROJECTION_ROWS
                .iter()
                .flat_map(|&(m, o)| [(m, o, 37usize), (m, o, 300)])
                .map(|(m, o, sv)| {
                    let selected = (0..sv)
                        .map(|_| rng.below(VOCABULARY_SLICE) as u32)
                        .collect::<Vec<_>>();
                    {
                        use entries::readout_selected_rows as entry;
                        let spec = entry::Spec {
                            nw,
                            ow: dense.unwrap_or_else(|| ctx.resident(wf)),
                            a,
                            softcap: None,
                            precision: PrecisionContract::Exact,
                            has_norm: true,
                        };
                        let hidden = ctx.dense(
                            f32e(),
                            &[m as u64, 1, HIDDEN as u64],
                            &activations(&mut rng, m, HIDDEN, 1.0),
                        );
                        let norm = norm.clone();
                        let weight = weight.clone();
                        let out_rows = ctx.indices(&[o as u64], &out_rows(m, o));
                        let selected = ctx.indices(&[sv as u64], &selected);
                        Case::new(format!("m{m}o{o}s{sv}"), move |ctx| {
                            let mut out = ctx.zeros(f32e(), &[o as u64, sv as u64]);
                            let args = entry::Args {
                                hidden: &hidden,
                                norm: Some(&norm),
                                weight: &weight,
                                out_rows: CertifiedTensor::host(&out_rows),
                                selected: CertifiedTensor::host(&selected),
                                eps: 1e-6,
                                out: &mut out,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                            vec![("out", digest(&out))]
                        })
                    }
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

fn readout_project_rows(ctx: &Ctx) -> Vec<Variant> {
    projection_variants()
        .into_iter()
        .map(|(label, a, _, dense)| {
            let (weight, wf) = ctx.real("token_embd.weight", VOCABULARY_SLICE, dense);
            let mut rng = Rng::keyed(10);
            let cases = rows_only()
                .into_iter()
                .map(|o| {
                    use entries::readout_project_rows as entry;
                    let spec = entry::Spec {
                        ow: dense.unwrap_or_else(|| ctx.resident(wf)),
                        a,
                        precision: PrecisionContract::Exact,
                        has_token_rows: false,
                        has_weight_scale: false,
                    };
                    let features = ctx.dense(
                        a,
                        &[o as u64, HIDDEN as u64],
                        &activations(&mut rng, o, HIDDEN, 1.0),
                    );
                    let weight = weight.clone();
                    Case::new(format!("o{o}"), move |ctx| {
                        let mut logits = ctx.zeros(f32e(), &[o as u64, VOCABULARY_SLICE as u64]);
                        let args = entry::Args {
                            features: &features,
                            weight: &weight,
                            token_rows: None,
                            weight_scale: None,
                            softcap: 0.0,
                            logits: &mut logits,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(o), &[]);
                        vec![("logits", digest(&logits))]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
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
            .map(|m| {
                use entries::draft_rows as entry;
                let spec = entry::Spec {
                    ew: element(tf),
                    a,
                    c: a,
                    en: norm_element,
                    hn: norm_element,
                    cw: element(combine_format),
                    precision: PrecisionContract::Exact,
                    has_directory: false,
                };
                let tokens = ctx.ints(
                    &[m as u64],
                    &(0..m)
                        .map(|_| rng.below(VOCABULARY_SLICE) as i32)
                        .collect::<Vec<_>>(),
                );
                let table = table.clone();
                let conditioning = ctx.dense(
                    a,
                    &[m as u64, 1, HIDDEN as u64],
                    &activations(&mut rng, m, HIDDEN, 1.0),
                );
                let embedding_norm = ctx.norm("output_norm.weight", norm_element);
                let hidden_norm = ctx.dense(
                    norm_element,
                    &[1, HIDDEN as u64],
                    &ctx.gguf().f32s("blk.0.attn_norm.weight"),
                );
                let combine = combine.clone();
                Case::new(format!("m{m}"), move |ctx| {
                    let mut out = ctx.zeros(f32e(), &[m as u64, 1, HIDDEN as u64]);
                    let args = entry::Args {
                        tokens: CertifiedTensor::host(&tokens),
                        directory: None,
                        table: &table,
                        conditioning: &conditioning,
                        embedding_norm: &embedding_norm,
                        hidden_norm: &hidden_norm,
                        combine: &combine,
                        eps: 1e-6,
                        out: &mut out,
                    };
                    ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[("R", 0), ("F", 1)]);
                    vec![("out", digest(&out))]
                })
            })
            .collect();
        Variant {
            label: label.into(),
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
            .map(|m| {
                use entries::embedding_rows as entry;
                let spec = entry::Spec {
                    ew: dense.unwrap_or_else(|| ctx.resident(tf)),
                    a,
                    normalize: false,
                    precision: PrecisionContract::Exact,
                    has_directory: false,
                };
                let table = table.clone();
                let tokens = ctx.ints(
                    &[m as u64],
                    &(0..m)
                        .map(|_| rng.below(VOCABULARY_SLICE) as i32)
                        .collect::<Vec<_>>(),
                );
                Case::new(format!("m{m}"), move |ctx| {
                    let mut embedded = ctx.zeros(a, &[m as u64, HIDDEN as u64]);
                    let mut widened = ctx.zeros(f32e(), &[m as u64, HIDDEN as u64]);
                    let args = entry::Args {
                        table: &table,
                        tokens: CertifiedTensor::host(&tokens),
                        directory: None,
                        scale: 1.0,
                        eps: 0.0,
                        embedded: &mut embedded,
                        widened: &mut widened,
                    };
                    ctx.dispatch::<entry::Entry>(
                        &spec,
                        &args,
                        regime(m),
                        &[("R", 0), ("F", 1), ("X", VOCABULARY_SLICE as u64)],
                    );
                    vec![
                        ("embedded", digest(&embedded)),
                        ("widened", digest(&widened)),
                    ]
                })
            })
            .collect();
        Variant {
            label: label.into(),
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

fn routed_route(ctx: &Ctx) -> Vec<Variant> {
    [
        ("bf16", bf16(), f32e(), bf16()),
        ("f32", f32e(), bf16(), f32e()),
        ("f16", f16(), f32e(), f16()),
    ]
    .into_iter()
    .map(|(label, a, nw, rw)| {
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
                {
                    use entries::routed_route as entry;
                    let spec = entry::Spec {
                        k: ROUTED_CHOICES as u32,
                        nw,
                        rw,
                        srw: f32e(),
                        a,
                        normalize: normalize != 0,
                        precision: PrecisionContract::Exact,
                        has_norm: true,
                        has_expert_scale: false,
                    };
                    let residual = ctx.dense(f32e(), &[m as u64, ROUTED_HIDDEN as u64], &residual);
                    let norm = norm.clone();
                    let router = router.clone();
                    let shared_router = shared.clone();
                    let initial_scores = ctx.dense_mut(
                        f32e(),
                        &[m as u64, ROUTED_CHOICES as u64],
                        &vec![-3.0; m * ROUTED_CHOICES],
                    );
                    Case::new(format!("m{m}n{normalize}"), move |ctx| {
                        let mut normalized = ctx.zeros(a, &[m as u64, ROUTED_HIDDEN as u64]);
                        let mut routes =
                            ctx.zeros(Element::u32(), &[m as u64, ROUTED_CHOICES as u64]);
                        let mut scores = initial_scores.upload(ctx);
                        let mut coefficient = ctx.zeros(f32e(), &[m as u64]);
                        let args = entry::Args {
                            residual: &residual,
                            norm: Some(&norm),
                            router: &router,
                            shared_router: &shared_router,
                            expert_scale: None,
                            eps: 1e-6,
                            normalized: &mut normalized,
                            routes: &mut routes,
                            scores: &mut scores,
                            coefficient: &mut coefficient,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                        vec![
                            ("normalized", digest(&normalized)),
                            ("routes", digest(&routes)),
                            ("scores", digest(&scores)),
                            ("coefficient", digest(&coefficient)),
                        ]
                    })
                }
            })
            .collect();
        Variant {
            label: label.into(),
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

fn routed_weight_variants() -> Vec<(&'static str, Element, [Format; 6], Option<Element>)> {
    let (q4k, q5k, q6k, q8) = (Format::Q4K, Format::Q5K, Format::Q6K, Format::Q8);
    vec![
        ("35b-mix", bf16(), [q4k, q4k, q5k, q8, q8, q8], None),
        ("k-mix", bf16(), [q5k, q6k, q4k, q4k, q6k, q5k], None),
        ("f16", f16(), [q4k, q4k, q5k, q8, q8, q8], None),
        ("dense-bf16", bf16(), [q4k; 6], Some(bf16())),
    ]
}

fn routed_expand(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(14);
            let cases = [1usize, 2, 3, 8]
                .into_iter()
                .map(|m| {
                    use entries::routed_expand as entry;
                    let spec = entry::Spec {
                        egw: weights.elements[0],
                        euw: weights.elements[1],
                        sgw: weights.elements[3],
                        suw: weights.elements[4],
                        a,
                        precision: PrecisionContract::Exact,
                        has_gate_scale: false,
                        has_up_scale: false,
                    };
                    let normalized = ctx.dense(
                        a,
                        &[m as u64, ROUTED_HIDDEN as u64],
                        &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                    );
                    let routes = ctx.indices(
                        &[m as u64, ROUTED_CHOICES as u64],
                        &routes(m, ROUTED_EXPERTS_SMALL, 60 + m as u64)
                            .into_iter()
                            .map(|slot| slot as u32)
                            .collect::<Vec<_>>(),
                    );
                    let expert_gate = weights.tensors[0].clone();
                    let expert_up = weights.tensors[1].clone();
                    let shared_gate = weights.tensors[3].clone();
                    let shared_up = weights.tensors[4].clone();
                    Case::new(format!("m{m}"), move |ctx| {
                        let mut expert_product =
                            ctx.zeros(a, &[m as u64, ROUTED_CHOICES as u64, ROUTED_FFN as u64]);
                        let mut shared_product = ctx.zeros(a, &[m as u64, ROUTED_SHARED as u64]);
                        let args = entry::Args {
                            normalized: &normalized,
                            routes: CertifiedTensor::host(&routes),
                            expert_gate: &expert_gate,
                            expert_up: &expert_up,
                            shared_gate: &shared_gate,
                            shared_up: &shared_up,
                            gate_scale: None,
                            up_scale: None,
                            expert_product: &mut expert_product,
                            shared_product: &mut shared_product,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                        vec![
                            ("expert_product", digest(&expert_product)),
                            ("shared_product", digest(&shared_product)),
                        ]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

fn routed_output(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(15);
            let cases = [1usize, 2, 3, 8]
                .into_iter()
                .map(|m| {
                    let k = ROUTED_CHOICES;
                    {
                        use entries::routed_output as entry;
                        let spec = entry::Spec {
                            edw: weights.elements[2],
                            sdw: weights.elements[5],
                            a,
                            precision: PrecisionContract::Exact,
                            has_inject: false,
                            has_tier_down: false,
                        };
                        let residual = ctx.dense(
                            f32e(),
                            &[m as u64, 1, ROUTED_HIDDEN as u64],
                            &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                        );
                        let expert_product = ctx.dense(
                            a,
                            &[m as u64, k as u64, ROUTED_FFN as u64],
                            &activations(&mut rng, m * k, ROUTED_FFN, 0.3),
                        );
                        let shared_product = ctx.dense(
                            a,
                            &[m as u64, ROUTED_SHARED as u64],
                            &activations(&mut rng, m, ROUTED_SHARED, 0.3),
                        );
                        let sources = ctx.ints(
                            &[m as u64, k as u64],
                            &routes(m, ROUTED_EXPERTS_SMALL, 70 + m as u64),
                        );
                        let scores = ctx.dense(
                            f32e(),
                            &[m as u64, k as u64],
                            &uniform(&mut rng, m * k, 0.0, 0.3),
                        );
                        let coefficient =
                            ctx.dense(f32e(), &[m as u64], &uniform(&mut rng, m, 0.1, 0.9));
                        let expert_down = weights.tensors[2].clone();
                        let shared_down = weights.tensors[5].clone();
                        Case::new(format!("m{m}"), move |ctx| {
                            let mut out = ctx.zeros(f32e(), &[m as u64, 1, ROUTED_HIDDEN as u64]);
                            let args = entry::Args {
                                residual: &residual,
                                inject: None,
                                expert_product: &expert_product,
                                shared_product: &shared_product,
                                sources: CertifiedTensor::host(&sources),
                                scores: &scores,
                                coefficient: &coefficient,
                                expert_down: &expert_down,
                                tier_down: None,
                                shared_down: &shared_down,
                                out: &mut out,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[("TR", 0)]);
                            vec![("out", digest(&out))]
                        })
                    }
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

fn routed_group(ctx: &Ctx) -> Vec<Variant> {
    [(64, &[1usize, 9, 64, 512][..]), (256, &[300][..])]
        .into_iter()
        .map(|(e, rows)| Variant {
            label: format!("e{e}"),
            cases: rows.iter().map(|&m| routed_group_case(ctx, m, e)).collect(),
        })
        .collect()
}

fn routed_group_case(ctx: &Ctx, m: usize, e: usize) -> Case {
    use entries::routed_group as entry;
    let b = group_blocks(m, e);
    let shape = [m as u64, ROUTED_CHOICES as u64];
    let choices = routes(m, e, 80 + m as u64);
    let expected = Tables::reference(&choices, ROUTED_CHOICES, e, ROUTED_TILE, b);
    let routes = ctx.ints(&shape, &choices);
    let spec = entry::Spec {
        precision: PrecisionContract::Exact,
    };
    Case::new(format!("m{m}e{e}"), move |ctx| {
        let mut counts = ctx.tensor(Element::u32(), &[e as u64], &u32_bytes(&vec![u32::MAX; e]));
        let mut order = ctx.zeros(Element::i32(), &[b as u64, ROUTED_TILE as u64]);
        let mut inverse = ctx.ints(&shape, &vec![-1; m * ROUTED_CHOICES]);
        let mut blocks = ctx.zeros(Element::u32(), &[b as u64]);
        let mut used = ctx.tensor(Element::u32(), &[1], &u32::MAX.to_le_bytes());
        let args = entry::Args {
            first: 0,
            active_rows: m as u32,
            routes: CertifiedTensor::host(&routes),
            counts: &mut counts,
            order: &mut order,
            inverse: &mut inverse,
            blocks: &mut blocks,
            used: &mut used,
        };
        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
        [
            ("counts", counts, u32_bytes(&expected.counts)),
            ("order", order, i32_bytes(&expected.order)),
            ("inverse", inverse, i32_bytes(&expected.inverse)),
            ("blocks", blocks, u32_bytes(&expected.blocks)),
            ("used", used, u32_bytes(&[expected.used])),
        ]
        .into_iter()
        .map(|(name, tensor, want)| {
            let bytes = tensor.read_to_host().unwrap();
            assert!(bytes == want, "routed_group {name} differs at M={m} E={e}");
            (name, hash(&bytes))
        })
        .collect()
    })
}

fn routed_experts(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(16);
            let e = ROUTED_EXPERTS_SMALL;
            let cases = [9usize, 64, 300]
                .into_iter()
                .map(|m| {
                    let b = group_blocks(m, e);
                    let routes = routes(m, e, 90 + m as u64);
                    let Tables {
                        order,
                        blocks,
                        used,
                        ..
                    } = Tables::reference(&routes, ROUTED_CHOICES, e, ROUTED_TILE, b);
                    let placement = (0..e as i32).map(|slot| -2 - slot).collect::<Vec<_>>();
                    {
                        use entries::routed_experts as entry;
                        let spec = entry::Spec {
                            egw: weights.elements[0],
                            euw: weights.elements[1],
                            edw: weights.elements[2],
                            a,
                            act: entry::GluActivation::Silu,
                            glu_limit: None,
                            gate_cap: None,
                            up_cap: None,
                            precision: PrecisionContract::Exact,
                            has_records_gate: false,
                            has_records_up: false,
                            has_records_down: false,
                            has_gate_scale: false,
                            has_up_scale: false,
                        };
                        let normalized = ctx.dense(
                            a,
                            &[m as u64, ROUTED_HIDDEN as u64],
                            &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                        );
                        let order = ctx.ints(&[b as u64, ROUTED_TILE as u64], &order);
                        let blocks = ctx.indices(&[b as u64], &blocks);
                        let used = ctx.tensor(Element::u32(), &[1], &used.to_le_bytes());
                        let placement = ctx.ints(&[e as u64], &placement);
                        let expert_gate = weights.tensors[0].clone();
                        let expert_up = weights.tensors[1].clone();
                        let expert_down = weights.tensors[2].clone();
                        Case::new(format!("m{m}"), move |ctx| {
                            let mut out =
                                ctx.zeros(a, &[b as u64, ROUTED_TILE as u64, ROUTED_HIDDEN as u64]);
                            let args = entry::Args {
                                normalized: &normalized,
                                order: CertifiedTensor::host(&order),
                                blocks: CertifiedTensor::host(&blocks),
                                used: &used,
                                placement: CertifiedTensor::host(&placement),
                                expert_gate: &expert_gate,
                                expert_up: &expert_up,
                                expert_down: &expert_down,
                                records_gate: None,
                                records_up: None,
                                records_down: None,
                                gate_scale: None,
                                up_scale: None,
                                out: &mut out,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[("R", 0)]);
                            vec![("out", digest(&out))]
                        })
                    }
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

fn routed_combine(ctx: &Ctx) -> Vec<Variant> {
    routed_weight_variants()
        .into_iter()
        .map(|(label, a, formats, dense)| {
            let weights = routed_weights(ctx, formats, dense);
            let mut rng = Rng::keyed(17);
            let e = ROUTED_EXPERTS_SMALL;
            let k = ROUTED_CHOICES;
            let cases = [9usize, 64, 300]
                .into_iter()
                .map(|m| {
                    let b = group_blocks(m, e);
                    let routes = routes(m, e, 100 + m as u64);
                    let Tables { inverse, used, .. } =
                        Tables::reference(&routes, ROUTED_CHOICES, e, ROUTED_TILE, b);
                    {
                        use entries::routed_combine as entry;
                        let spec = entry::Spec {
                            sgw: weights.elements[3],
                            suw: weights.elements[4],
                            sdw: weights.elements[5],
                            a,
                            precision: PrecisionContract::Exact,
                            has_inject: false,
                        };
                        let residual = ctx.dense(
                            f32e(),
                            &[m as u64, 1, ROUTED_HIDDEN as u64],
                            &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                        );
                        let expert_output = ctx.dense(
                            a,
                            &[b as u64, ROUTED_TILE as u64, ROUTED_HIDDEN as u64],
                            &activations(&mut rng, b * ROUTED_TILE, ROUTED_HIDDEN, 0.2),
                        );
                        let inverse = ctx.ints(&[m as u64, k as u64], &inverse);
                        let used = ctx.tensor(Element::u32(), &[1], &used.to_le_bytes());
                        let scores = ctx.dense(
                            f32e(),
                            &[m as u64, k as u64],
                            &uniform(&mut rng, m * k, 0.0, 0.3),
                        );
                        let normalized = ctx.dense(
                            a,
                            &[m as u64, ROUTED_HIDDEN as u64],
                            &activations(&mut rng, m, ROUTED_HIDDEN, 1.0),
                        );
                        let coefficient =
                            ctx.dense(f32e(), &[m as u64], &uniform(&mut rng, m, 0.1, 0.9));
                        let shared_gate = weights.tensors[3].clone();
                        let shared_up = weights.tensors[4].clone();
                        let shared_down = weights.tensors[5].clone();
                        Case::new(format!("m{m}"), move |ctx| {
                            let mut out = ctx.zeros(f32e(), &[m as u64, 1, ROUTED_HIDDEN as u64]);
                            let args = entry::Args {
                                residual: &residual,
                                inject: None,
                                expert_output: &expert_output,
                                inverse: CertifiedTensor::host(&inverse),
                                used: &used,
                                scores: &scores,
                                normalized: &normalized,
                                coefficient: &coefficient,
                                shared_gate: &shared_gate,
                                shared_up: &shared_up,
                                shared_down: &shared_down,
                                out: &mut out,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                            vec![("out", digest(&out))]
                        })
                    }
                })
                .collect();
            Variant {
                label: label.into(),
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
                    let mut mask = (0..sx * words)
                        .map(|_| rng.next() | 0x0101_0101)
                        .collect::<Vec<u32>>();
                    // Alternate unconstrained and constrained rows in one dispatch.
                    for row in mask.chunks_exact_mut(words).step_by(2) {
                        row.fill(u32::MAX);
                    }
                    {
                        use entries::shape_rows as entry;
                        let spec = entry::Spec {
                            precision: PrecisionContract::Exact,
                            has_mask: true,
                        };
                        let initial_logits =
                            ctx.dense_mut(f32e(), &[sx as u64, v as u64], &logits(&mut rng, sx, v));
                        let mask = ctx.tensor(
                            Element::u32(),
                            &[sx as u64, words as u64],
                            &u32_bytes(&mask),
                        );
                        let params = ctx.dense(f32e(), &[sx as u64, 8], &rows);
                        let history = ctx.ints(&[sx as u64, hn as u64], &history);
                        Case::new(format!("s{sx}"), move |ctx| {
                            let mut logits = initial_logits.upload(ctx);
                            let args = entry::Args {
                                logits: &mut logits,
                                mask: Some(&mask),
                                params: &params,
                                history: CertifiedTensor::host(&history),
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, regime(sx), &[]);
                            vec![("logits", digest(&logits))]
                        })
                    }
                })
                .collect();
            Variant {
                label: format!("v{v}"),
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
                    let mut mask = (0..m * words)
                        .map(|_| rng.next() | 0x0101_0101)
                        .collect::<Vec<u32>>();
                    // Alternate unconstrained and constrained rows in one dispatch.
                    for row in mask.chunks_exact_mut(words).step_by(2) {
                        row.fill(u32::MAX);
                    }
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
                    {
                        use entries::sample_rows as entry;
                        let spec = entry::Spec {
                            precision: PrecisionContract::Exact,
                            has_mask: true,
                        };
                        let logits =
                            ctx.dense(f32e(), &[m as u64, v as u64], &logits(&mut rng, m, v));
                        let mask = ctx.tensor(
                            Element::u32(),
                            &[m as u64, words as u64],
                            &u32_bytes(&mask),
                        );
                        let draws = ctx.tensor(Element::u32(), &[m as u64, 6], &u32_bytes(&draws));
                        Case::new(format!("m{m}"), move |ctx| {
                            let mut tokens = ctx.zeros(Element::i32(), &[m as u64]);
                            let mut status = ctx.zeros(Element::u32(), &[m as u64]);
                            let args = entry::Args {
                                logits: &logits,
                                mask: Some(&mask),
                                draws: &draws,
                                tokens: &mut tokens,
                                status: &mut status,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                            vec![("tokens", digest(&tokens)), ("status", digest(&status))]
                        })
                    }
                })
                .collect();
            Variant {
                label: format!("v{v}"),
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
                {
                    use entries::import_dense as entry;
                    let spec = entry::Spec {
                        e,
                        u,
                        precision: PrecisionContract::Exact,
                    };
                    let source = ctx.dense(e, &shape, &values);
                    Case::new(format!("{shape:?}"), move |ctx| {
                        let mut destination = ctx.zeros(u, &shape);
                        let args = entry::Args {
                            source: &source,
                            destination: &mut destination,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, RowRegime::General, &[]);
                        vec![("destination", digest(&destination))]
                    })
                }
            })
            .collect();
        Variant {
            label: format!("{}-{}", e.name(), u.name()),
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
                    {
                        use entries::repack_weight as entry;
                        let spec = entry::Spec {
                            e: format.source(),
                            u: ctx.resident(format),
                            precision: PrecisionContract::Exact,
                        };
                        let source = ctx.tensor(format.source(), &shape, &external);
                        Case::new(format!("{shape:?}"), move |ctx| {
                            let mut destination = ctx.zeros(ctx.resident(format), &shape);
                            let args = entry::Args {
                                source: &source,
                                destination: &mut destination,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, RowRegime::General, &[]);
                            vec![("destination", digest(&destination))]
                        })
                    }
                })
                .collect();
            Variant {
                label: format.name(),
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
                {
                    use entries::copy_rows as entry;
                    let spec = entry::Spec {
                        a: element,
                        precision: PrecisionContract::Exact,
                    };
                    let initial_rows = Initial {
                        element,
                        shape: vec![t as u64, kv as u64, w as u64],
                        bytes: rows,
                    };
                    let from = ctx.ints(&[n as u64], &from);
                    let to = ctx.ints(&[n as u64], &to);
                    Case::new(format!("n{n}t{t}kv{kv}w{w}"), move |ctx| {
                        let (_store, [mut rows]) = ctx.state([&initial_rows]);
                        let args = entry::Args {
                            rows: &mut rows,
                            from: CertifiedTensor::host(&from),
                            to: CertifiedTensor::host(&to),
                            slab_rows: t as u32,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, RowRegime::General, &[]);
                        vec![("rows", digest(&rows))]
                    })
                }
            })
            .collect();
            Variant {
                label: element.name().into(),
                cases,
            }
        })
        .collect()
}

fn conditioning_overlay(ctx: &Ctx) -> Vec<Variant> {
    let mut rng = Rng::keyed(23);
    let cases = [(1usize, 2560usize), (7, 2560), (3, 100)]
        .into_iter()
        .map(|(m, d)| {
            use entries::conditioning_overlay as entry;
            let spec = entry::Spec {
                precision: PrecisionContract::Exact,
            };
            let input = ctx.dense(
                f32e(),
                &[m as u64, d as u64],
                &activations(&mut rng, m, d, 2.0),
            );
            let initial_out = ctx.dense_mut(f32e(), &[m as u64, d as u64], &vec![5.0; m * d]);
            Case::new(format!("m{m}d{d}"), move |ctx| {
                let mut out = initial_out.upload(ctx);
                let args = entry::Args {
                    input: &input,
                    out: &mut out,
                };
                ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                vec![("out", digest(&out))]
            })
        })
        .collect();
    vec![Variant {
        label: "f32".into(),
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
                .map(|m| {
                    use entries::vision_patch_stem as entry;
                    let spec = entry::Spec {
                        w0: w,
                        w1: w,
                        b,
                        pe: b,
                        precision: PrecisionContract::Exact,
                        has_next_frame_weight: true,
                        has_bias: true,
                        has_table: true,
                        has_indices: true,
                        has_coefficients: true,
                    };
                    let pixels = ctx.dense(
                        f32e(),
                        &[m as u64, c as u64, 2, p as u64, p as u64],
                        &uniform(&mut rng, m * c * 2 * p * p, -1.0, 1.0),
                    );
                    let frame_weight = ctx.dense(
                        w,
                        &[h as u64, c as u64, p as u64, p as u64],
                        &uniform(&mut rng, p * p * c * h, -0.05, 0.05),
                    );
                    let next_frame_weight = ctx.dense(
                        w,
                        &[1, h as u64, c as u64, p as u64, p as u64],
                        &uniform(&mut rng, p * p * c * h, -0.05, 0.05),
                    );
                    let bias = ctx.dense(b, &[h as u64], &uniform(&mut rng, h, -0.1, 0.1));
                    let table = ctx.dense(
                        b,
                        &[l as u64, h as u64],
                        &uniform(&mut rng, h * l, -0.5, 0.5),
                    );
                    let indices = ctx.indices(
                        &[m as u64, 4],
                        &(0..m * 4).map(|i| (i * 5 % l) as u32).collect::<Vec<_>>(),
                    );
                    let coefficients =
                        ctx.dense(f32e(), &[m as u64, 4], &uniform(&mut rng, m * 4, 0.0, 0.5));
                    Case::new(format!("m{m}"), move |ctx| {
                        let mut out = ctx.zeros(f32e(), &[m as u64, h as u64]);
                        let args = entry::Args {
                            pixels: &pixels,
                            frame_weight: &frame_weight,
                            next_frame_weight: Some(&next_frame_weight),
                            bias: Some(&bias),
                            table: Some(&table),
                            indices: Some(CertifiedTensor::host(&indices)),
                            coefficients: Some(&coefficients),
                            out: &mut out,
                        };
                        ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                        vec![("out", digest(&out))]
                    })
                })
                .collect();
            Variant {
                label: label.into(),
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
                    .map(|cells| {
                        use entries::vision_norm as entry;
                        let spec = entry::Spec {
                            nwe: n,
                            nbe: n,
                            y: a,
                            kind: entry::VisionNormKind::Rms,
                            interleave: false,
                            act: entry::VisionActivation::None,
                            precision: PrecisionContract::Exact,
                            has_weight: true,
                            has_bias: true,
                            has_order: false,
                        };
                        let source = ctx.dense(
                            f32e(),
                            &[cells as u64, g as u64, h as u64],
                            &uniform(&mut rng, cells * g * h, -1.0, 1.0),
                        );
                        let weight = ctx.dense(n, &[h as u64], &uniform(&mut rng, h, 0.5, 1.5));
                        let bias = ctx.dense(n, &[h as u64], &uniform(&mut rng, h, -0.1, 0.1));
                        Case::new(format!("c{cells}"), move |ctx| {
                            let mut out = ctx.zeros(a, &[cells as u64, (g * h) as u64]);
                            let args = entry::Args {
                                source: &source,
                                weight: Some(&weight),
                                bias: Some(&bias),
                                order: None,
                                eps: 1e-6,
                                out: &mut out,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, RowRegime::General, &[]);
                            vec![("out", digest(&out))]
                        })
                    })
                    .collect();
                Variant {
                    label: format!("{label}_g{g}"),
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
    use entries::vision_linear::VisionActivation;
    let forms = [
        ("plain", VisionActivation::None, false, false),
        ("tanh", VisionActivation::GeluTanh, false, false),
        ("erf", VisionActivation::GeluErf, false, false),
        ("residual", VisionActivation::None, true, true),
        ("f32", VisionActivation::None, false, true),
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
                let y = if f32_output { f32e() } else { a };
                let cases = [2usize, 70]
                    .into_iter()
                    .map(|m| {
                        use entries::vision_linear as entry;
                        let spec = entry::Spec {
                            a,
                            w,
                            b,
                            y,
                            act: activation,
                            precision: PrecisionContract::Exact,
                            has_bias: true,
                            has_residual: residual,
                            has_gate: false,
                            has_clamp_min: false,
                            has_clamp_max: false,
                        };
                        let x = ctx.dense(
                            a,
                            &[m as u64, k as u64],
                            &uniform(&mut rng, m * k, -1.0, 1.0),
                        );
                        let weight = ctx.dense(
                            w,
                            &[n as u64, k as u64],
                            &uniform(&mut rng, n * k, -0.1, 0.1),
                        );
                        let bias = ctx.dense(b, &[n as u64], &uniform(&mut rng, n, -0.1, 0.1));
                        let residual = residual.then(|| {
                            ctx.dense(
                                f32e(),
                                &[m as u64, n as u64],
                                &uniform(&mut rng, m * n, -1.0, 1.0),
                            )
                        });
                        Case::new(format!("m{m}"), move |ctx| {
                            let mut out = ctx.zeros(y, &[m as u64, n as u64]);
                            let args = entry::Args {
                                x: &x,
                                weight: &weight,
                                bias: Some(&bias),
                                residual: residual.as_ref(),
                                gate: None,
                                clamp_min: None,
                                clamp_max: None,
                                out: &mut out,
                            };
                            ctx.dispatch::<entry::Entry>(&spec, &args, regime(m), &[]);
                            vec![("out", digest(&out))]
                        })
                    })
                    .collect();
                Variant {
                    label: format!("{label}_{form}"),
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
                    {
                        use entries::vision_attention as entry;
                        let spec = entry::Spec {
                            a,
                            unit_scale: false,
                            precision: PrecisionContract::Exact,
                            has_query_norm: false,
                            has_key_norm: false,
                            has_value_norm: false,
                            has_spans: false,
                        };
                        let query = ctx.dense(a, &shape, &uniform(&mut rng, count, -1.0, 1.0));
                        let key = ctx.dense(a, &shape, &uniform(&mut rng, count, -1.0, 1.0));
                        let value = ctx.dense(a, &shape, &uniform(&mut rng, count, -1.0, 1.0));
                        let coordinates = ctx.ints(
                            &[m as u64, 2],
                            &(0..m * 2).map(|i| (i % 9) as i32).collect::<Vec<_>>(),
                        );
                        Case::new(format!("m{m}"), move |ctx| {
                            let mut out = ctx.zeros(a, &shape);
                            let args = entry::Args {
                                query: &query,
                                key: &key,
                                value: &value,
                                query_norm: None,
                                key_norm: None,
                                value_norm: None,
                                coordinates: &coordinates,
                                spans: None,
                                log_base: 10000f32.ln(),
                                eps: 1e-6,
                                out: &mut out,
                            };
                            ctx.dispatch::<entry::Entry>(
                                &spec,
                                &args,
                                regime(m),
                                &[("G", 1), ("P", p as u64)],
                            );
                            vec![("out", digest(&out))]
                        })
                    }
                })
                .collect();
            Variant {
                label: label.into(),
                cases,
            }
        })
        .collect()
}

/// A fixture family and its independent golden file.
struct EntrySpec {
    id: &'static str,
    family: &'static str,
    /// Exercise projection-backed operators together.
    library: bool,
    build: fn(&Ctx) -> Vec<Variant>,
}

const ENTRIES: &[EntrySpec] = &[
    EntrySpec {
        id: "dense_expand",
        family: "projection",
        library: true,
        build: dense_expand,
    },
    EntrySpec {
        id: "dense_output",
        family: "projection",
        library: true,
        build: dense_output,
    },
    EntrySpec {
        id: "attention_project",
        family: "attention",
        library: true,
        build: attention_project,
    },
    EntrySpec {
        id: "attention_output",
        family: "attention",
        library: true,
        build: attention_output,
    },
    EntrySpec {
        id: "recurrent_project",
        family: "recurrent",
        library: true,
        build: recurrent_project,
    },
    EntrySpec {
        id: "recurrent_output",
        family: "recurrent",
        library: true,
        build: recurrent_output,
    },
    EntrySpec {
        id: "gated_delta",
        family: "recurrent",
        library: false,
        build: recurrent_state,
    },
    EntrySpec {
        id: "features_rows",
        family: "readout",
        library: true,
        build: features_rows,
    },
    EntrySpec {
        id: "head_rows",
        family: "readout",
        library: true,
        build: head_rows,
    },
    EntrySpec {
        id: "selected_rows",
        family: "readout",
        library: true,
        build: selected_rows,
    },
    EntrySpec {
        id: "readout_project_rows",
        family: "readout",
        library: true,
        build: readout_project_rows,
    },
    EntrySpec {
        id: "draft_rows",
        family: "readout",
        library: true,
        build: draft_rows,
    },
    EntrySpec {
        id: "embedding_rows",
        family: "readout",
        library: true,
        build: embedding_rows,
    },
    EntrySpec {
        id: "routed_route",
        family: "routed",
        library: false,
        build: routed_route,
    },
    EntrySpec {
        id: "routed_expand",
        family: "routed",
        library: true,
        build: routed_expand,
    },
    EntrySpec {
        id: "routed_output",
        family: "routed",
        library: true,
        build: routed_output,
    },
    EntrySpec {
        id: "routed_group",
        family: "routed",
        library: false,
        build: routed_group,
    },
    EntrySpec {
        id: "routed_experts",
        family: "routed",
        library: true,
        build: routed_experts,
    },
    EntrySpec {
        id: "routed_combine",
        family: "routed",
        library: true,
        build: routed_combine,
    },
    EntrySpec {
        id: "shape_rows",
        family: "sampling",
        library: false,
        build: shape_rows,
    },
    EntrySpec {
        id: "sample_rows",
        family: "sampling",
        library: false,
        build: sample_rows,
    },
    EntrySpec {
        id: "import_dense",
        family: "import",
        library: false,
        build: import_dense,
    },
    EntrySpec {
        id: "repack_weight",
        family: "import",
        library: false,
        build: repack_weight,
    },
    EntrySpec {
        id: "copy_rows",
        family: "state",
        library: false,
        build: copy_rows,
    },
    EntrySpec {
        id: "conditioning_overlay",
        family: "state",
        library: false,
        build: conditioning_overlay,
    },
    EntrySpec {
        id: "vision_patch_stem",
        family: "vision",
        library: false,
        build: vision_stem,
    },
    EntrySpec {
        id: "vision_norm",
        family: "vision",
        library: false,
        build: vision_norm,
    },
    EntrySpec {
        id: "vision_linear",
        family: "vision",
        library: false,
        build: vision_linear,
    },
    EntrySpec {
        id: "vision_attention",
        family: "vision",
        library: false,
        build: vision_attention,
    },
];

// ---------------------------------------------------------------------------
// Capture and compare
// ---------------------------------------------------------------------------

#[derive(PartialEq, Eq, Clone, Copy)]
enum Mode {
    Record,
    Compare,
}

struct Report {
    compared: usize,
    mismatches: Vec<String>,
    recorded: usize,
}

fn run_entry(ctx: &Ctx, spec: &EntrySpec, mode: Mode, dir: &Path, report: &mut Report) {
    let started = std::time::Instant::now();
    let only = std::env::var("GOLDEN_VARIANTS")
        .ok()
        .filter(|list| !list.is_empty());
    let verbose = std::env::var_os("GOLDEN_VERBOSE").is_some();
    let mut lines = BTreeMap::new();
    for variant in (spec.build)(ctx) {
        if only
            .as_deref()
            .is_some_and(|list| !list.split(',').any(|v| v.trim() == variant.label))
        {
            continue;
        }
        for case in variant.cases {
            let key = format!("{}|{}", variant.label, case.label);
            if verbose {
                println!("{} {key}", spec.id);
            }
            let outputs = (case.invoke)(ctx);
            assert!(!outputs.is_empty(), "{} {key}: no results", spec.id);
            if mode == Mode::Record {
                assert_eq!(
                    outputs,
                    (case.invoke)(ctx),
                    "{} {key}: unstable outputs",
                    spec.id
                );
            }
            for (output, digest) in outputs {
                let name = format!("{key}|{output}");
                assert!(
                    lines.insert(name.clone(), digest).is_none(),
                    "{}: duplicate {name}",
                    spec.id
                );
            }
        }
    }
    assert!(!lines.is_empty(), "{}: no cases selected", spec.id);
    let variants_part = only
        .as_ref()
        .map_or(String::new(), |list| format!(".{}", list.replace(',', "+")));
    let path = dir.join(format!("{}{variants_part}.golden", spec.id));
    match mode {
        Mode::Record => {
            let mut text = String::new();
            for (key, value) in &lines {
                writeln!(text, "{key}\t{value}").unwrap();
            }
            std::fs::write(&path, text).unwrap();
            report.recorded += lines.len();
        }
        Mode::Compare => {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let mut golden = BTreeMap::new();
            for line in text.lines() {
                let (key, value) = line.split_once('\t').unwrap();
                assert!(
                    golden.insert(key.to_owned(), value.to_owned()).is_none(),
                    "{}: duplicate key {key}",
                    path.display()
                );
            }
            let keys = golden.keys().chain(lines.keys()).collect::<BTreeSet<_>>();
            for key in keys {
                let (expected, actual) = (golden.get(key), lines.get(key));
                report.compared += 1;
                if expected != actual {
                    report.mismatches.push(format!(
                        "{}: {key}: golden {expected:?} now {actual:?}",
                        spec.id
                    ));
                }
            }
        }
    }
    println!(
        "{}: {} results, {:.1}s",
        spec.id,
        lines.len(),
        started.elapsed().as_secs_f64()
    );
    ctx.kernels.borrow_mut().clear();
}

/// Each file in computations is a closed module, as in the binding build.
/// Preserve the binary across edits by resolving each entry at run time.
fn live_sources(paths: &[PathBuf]) -> HashMap<String, Arc<str>> {
    let mut by_entry = HashMap::new();
    for module in checked_modules(paths, &[], |_| {}).unwrap() {
        let checked = module.checked;
        let source: Arc<str> = checked.source().into();
        for name in checked.entries().keys() {
            assert!(
                by_entry.insert(name.clone(), source.clone()).is_none(),
                "duplicate computation {name}"
            );
        }
    }
    by_entry
}

fn package_dir() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap())
}

#[test]
fn live_copy_rows_uses_checked_source() {
    use entries::copy_rows as entry;
    use BackendName::{Cpu, Cuda, Metal, Vulkan};

    let spec = entry::Spec {
        a: Element::u32(),
        precision: PrecisionContract::Exact,
    };
    for device in seismic_native_tests::devices(&[Metal, Cuda, Vulkan, Cpu]) {
        // Keep the same device, entry and specialization across two live bodies.
        // Reusing the generated body or a stale program would copy the wrong row.
        for (file, expected) in [
            ("computations/state.seismic", [1, 2, 3, 4, 1, 2]),
            ("tests/common/copy_reverse.seismic", [5, 6, 3, 4, 5, 6]),
        ] {
            let ctx = Ctx::load(device.clone(), &[package_dir().join(file)], None);
            let (_store, [mut rows]) = ctx.state([&Initial {
                element: Element::u32(),
                shape: vec![3, 1, 2],
                bytes: u32_bytes(&[1, 2, 3, 4, 5, 6]),
            }]);
            let from = ctx.ints(&[1], &[0]);
            let to = ctx.ints(&[1], &[2]);
            let args = entry::Args {
                rows: &mut rows,
                from: CertifiedTensor::host(&from),
                to: CertifiedTensor::host(&to),
                slab_rows: 3,
            };
            ctx.dispatch::<entry::Entry>(&spec, &args, RowRegime::General, &[]);
            assert_eq!(rows.read_to_host().unwrap(), u32_bytes(&expected), "{file}");
        }
    }
}

#[test]
#[ignore = "golden capture/compare; run explicitly with GOLDEN_MODE and GOLDEN_DIR"]
fn golden() {
    assert!(
        std::env::var_os("GOLDEN_CONFIGURATIONS").is_none(),
        "The compiler selects the launch plan. Select fixtures with GOLDEN_VARIANTS."
    );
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
        Some("cpu") => vec![BackendName::Cpu],
        Some("cuda") => vec![BackendName::Cuda],
        Some("metal") => vec![BackendName::Metal],
        Some(other) => panic!("GOLDEN_BACKEND={other}: expected cpu, metal, cuda or vulkan"),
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
    let kernels = package_dir().join("computations");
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
    let ctx = Ctx::load(device, &sources, gguf);
    let mut report = Report {
        compared: 0,
        mismatches: Vec::new(),
        recorded: 0,
    };
    for spec in ENTRIES {
        let selected = families.iter().any(|family| {
            *family == "all" || *family == spec.family || (*family == "library" && spec.library)
        }) && entries.as_ref().is_none_or(|list| list.contains(&spec.id));
        if selected {
            run_entry(&ctx, spec, mode, &dir, &mut report);
        }
    }
    assert!(
        report.compared + report.recorded > 0,
        "no golden entries selected"
    );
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
