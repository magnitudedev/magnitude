//! Single-stream execution of the dense LFM2 decoder on native HIP.

#[path = "weights.rs"]
mod weights;
use magnitude_artifacts::Package;
use magnitude_family_contracts::*;
use seismic_hip::{compile_module, ArtifactStore, Buffer, Module, Queue};
use std::{ffi::c_void, rc::Rc};
use weights::{Import, Weight};

type Address = *mut c_void;
type Result<T> = std::result::Result<T, String>;

const THREADS: u32 = 128;
fn blocks(count: u32) -> [u32; 3] {
    [count.div_ceil(THREADS), 1, 1]
}
fn rows(count: u32) -> [u32; 3] {
    [count, 1, 1]
}

macro_rules! launch {
    ($module:expr, $name:expr, $grid:expr, $($arg:expr),* $(,)?) => {{
        let kernel = $module.kernel($name)?;
        // Every argument expression is borrowed for this call. HIP copies the
        // scalar values before returning; every allocation is owned by the model.
        unsafe { kernel.launch($grid, [THREADS,1,1], 0,
            &mut [$((&($arg) as *const _ as *mut c_void)),*]) }
    }};
}

#[path = "qwen4.rs"]
mod qwen4;
pub use qwen4::{MixedStreams, Qwen4Mix, Qwen4Model, Qwen4Operators, Qwen4Ple};

fn size(n: u64) -> Result<u32> {
    u32::try_from(n).map_err(|_| format!("HIP tensor dimension {n} exceeds the u32 index domain"))
}

struct Norm {
    weight: Weight,
    epsilon: f32,
}
impl Norm {
    fn load(import: &mut Import, rms: &RmsNorm) -> Result<Self> {
        Ok(Self {
            weight: import.f32(&rms.weight)?,
            epsilon: rms.epsilon as f32,
        })
    }
    fn apply(&self, module: &Module, x: Address, out: Address) -> Result<()> {
        launch!(
            module,
            c"rms",
            rows(1),
            x,
            self.weight.ptr(),
            self.weight.cols,
            self.epsilon,
            out
        )
    }
}

enum Mixer {
    Conv {
        b: Weight,
        c: Weight,
        x: Weight,
        taps: Weight,
        history: Buffer,
    },
    Attention {
        q: Weight,
        k: Weight,
        v: Weight,
        q_norm: Norm,
        k_norm: Norm,
        frequencies: Buffer,
        heads: u32,
        kv_heads: u32,
        width: u32,
        scale: f32,
        keys: Buffer,
        values: Buffer,
    },
}

struct Layer {
    norm: Norm,
    mixer: Mixer,
    output: Weight,
    ffn_norm: Norm,
    gate: Weight,
    up: Weight,
    down: Weight,
}

/// A loaded, single-sequence execution domain. Position zero starts a fresh history.
pub struct Model {
    queue: Rc<Queue>,
    module: Module,
    layers: Vec<Layer>,
    embedding: Weight,
    norm: Norm,
    output: Weight,
    hidden: u32,
    context: u32,
    position: u32,
    residual: Buffer,
    normalized: Buffer,
    a: Buffer,
    b: Buffer,
    c: Buffer,
    mixed: Buffer,
    gate: Buffer,
    up: Buffer,
    scores: Buffer,
    logits: Buffer,
    pub weight_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
}

impl Model {
    pub fn load(queue: Rc<Queue>, package: &Package, context: u32) -> Result<Self> {
        Self::load_cached(queue, package, context, None)
    }

    pub fn load_cached(
        queue: Rc<Queue>,
        package: &Package,
        context: u32,
        store: Option<&dyn ArtifactStore>,
    ) -> Result<Self> {
        let definition =
            magnitude_family_lfm2::inspect_package(package).map_err(|e| e.to_string())?;
        if definition.family.0 != "lfm2" {
            return Err(format!(
                "native HIP requires a dense LFM2 decoder, found {}",
                definition.family.0
            ));
        }
        let d = &definition.decoder;
        if context == 0 || u64::from(context) > d.context_limit {
            return Err(format!(
                "HIP context {context} outside model limit {}",
                d.context_limit
            ));
        }
        let hidden = size(d.hidden)?;
        let mut imp = Import::new(&queue, package.target())?;
        let ExitNorm::Rms(norm) = &d.exit.norm else {
            return Err("HIP requires RMS output normalization".into());
        };
        let norm = Norm::load(&mut imp, norm)?;
        let embedding = imp.weight(&d.entry.embedding)?;
        let output = imp.weight(&d.exit.output)?;
        let mut state_bytes = 0;
        let mut state = |count: u64| floats(&queue, count, &mut state_bytes);
        let mut layers = Vec::new();
        let mut max_heads = 1;
        let mut intermediate = 0;
        for block in &d.blocks {
            let [mix, ffn] = block.sublayers.as_slice() else {
                return Err("HIP expects two LFM2 sublayers".into());
            };
            let (InputNorm::Rms(n), InputNorm::Rms(f), Operator::DenseFfn(ff)) =
                (&mix.input, &ffn.input, &ffn.op)
            else {
                return Err("HIP expects RMS-normalized mixer and dense FFN".into());
            };
            let (mixer, output) = match &mix.op {
                Operator::ShortConv(op) => {
                    let taps = imp.f32(&op.convolution)?;
                    let history = state(u64::from(taps.rows) * u64::from(taps.cols))?;
                    (
                        Mixer::Conv {
                            b: imp.weight(&op.input_gate)?,
                            c: imp.weight(&op.output_gate)?,
                            x: imp.weight(&op.value)?,
                            taps,
                            history,
                        },
                        imp.weight(&op.output)?,
                    )
                }
                Operator::Attention(op) => {
                    let (
                        QueryProjection::Full(q),
                        OutputProjection::Full(out),
                        HeadNorm::Rms(q_norm),
                        [HistorySource {
                            rows: HistoryRows::Own(RowProducer::Projected(kv)),
                            ..
                        }],
                        Rotary::Table {
                            pairs,
                            layout: RotaryLayout::HALF_SPLIT_LEADING,
                            divisors: None,
                            ..
                        },
                    ) = (
                        &op.query,
                        &op.output,
                        &op.query_norm,
                        op.history.as_slice(),
                        &op.rotary,
                    )
                    else {
                        return Err("unsupported LFM2 attention layout on HIP".into());
                    };
                    let (HeadNorm::Rms(k_norm), ValueSource::Projected(v)) =
                        (&kv.key_norm, &kv.value)
                    else {
                        return Err("unsupported LFM2 KV layout on HIP".into());
                    };
                    let width = size(op.width)?;
                    if width as usize != 2 * pairs.len() || pairs.iter().any(|p| p.amplitude != 1.)
                    {
                        return Err("HIP expects full-width rotary with unit amplitude".into());
                    }
                    let freq: Vec<u8> = pairs
                        .iter()
                        .flat_map(|p| (p.frequency as f32).to_ne_bytes())
                        .collect();
                    let frequencies = imp.constant(&freq)?;
                    let heads = size(op.heads)?;
                    let kv_heads = size(op.kv_heads)?;
                    max_heads = max_heads.max(heads);
                    let elements = op.kv_heads * op.width * u64::from(context);
                    (
                        Mixer::Attention {
                            q: imp.weight(q)?,
                            k: imp.weight(&kv.key)?,
                            v: imp.weight(v)?,
                            q_norm: Norm::load(&mut imp, q_norm)?,
                            k_norm: Norm::load(&mut imp, k_norm)?,
                            frequencies,
                            heads,
                            kv_heads,
                            width,
                            scale: op.scale as f32,
                            keys: state(elements)?,
                            values: state(elements)?,
                        },
                        imp.weight(out)?,
                    )
                }
                _ => return Err("unsupported LFM2 mixer on HIP".into()),
            };
            let FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                gate,
                up,
            } = &ff.up
            else {
                return Err("HIP expects a SwiGLU feed-forward".into());
            };
            intermediate = intermediate.max(ff.intermediate);
            layers.push(Layer {
                norm: Norm::load(&mut imp, n)?,
                mixer,
                output,
                ffn_norm: Norm::load(&mut imp, f)?,
                gate: imp.weight(gate)?,
                up: imp.weight(up)?,
                down: imp.weight(&ff.down)?,
            });
        }
        let weight_bytes = imp.bytes;
        let module = compile_module(
            &queue,
            "lfm2.hip",
            concat!(include_str!("projection.hip"), include_str!("dense.hip")),
            store,
        )?;
        let mut scratch_bytes = 0;
        let mut scratch = |count| floats(&queue, count, &mut scratch_bytes);
        Ok(Self {
            residual: scratch(d.hidden)?,
            normalized: scratch(d.hidden)?,
            a: scratch(d.hidden)?,
            b: scratch(d.hidden)?,
            c: scratch(d.hidden)?,
            mixed: scratch(d.hidden)?,
            gate: scratch(intermediate)?,
            up: scratch(intermediate)?,
            scores: scratch(u64::from(max_heads) * u64::from(context))?,
            logits: scratch(d.vocabulary)?,
            weight_bytes,
            state_bytes,
            scratch_bytes,
            module,
            queue,
            hidden,
            context,
            position: 0,
            layers,
            norm,
            embedding,
            output,
        })
    }

    /// Invalidate all old KV rows and convolution taps. Kernels only read history
    /// at positions strictly below the current one.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Append a token. Only the boundary row requested by the caller runs readout.
    pub fn step(&mut self, token: u32, readout: bool) -> Result<Option<Vec<f32>>> {
        if self.position >= self.context || token >= self.embedding.rows {
            return Err(format!(
                "HIP token {token} or sequence position {} out of range",
                self.position
            ));
        }
        let m = &self.module;
        let pos = self.position;
        let h = self.hidden;
        let res = self.residual.address();
        let input = self.normalized.address();
        let (a, b, c, y) = (
            self.a.address(),
            self.b.address(),
            self.c.address(),
            self.mixed.address(),
        );
        launch!(
            m,
            c"embedding",
            blocks(h),
            self.embedding.ptr(),
            self.embedding.kind,
            token,
            h,
            res
        )?;
        for layer in &self.layers {
            layer.norm.apply(m, res, input)?;
            match &layer.mixer {
                Mixer::Conv {
                    b: wb,
                    c: wc,
                    x,
                    taps,
                    history,
                } => {
                    wb.project(m, input, a, false)?;
                    wc.project(m, input, b, false)?;
                    x.project(m, input, c, false)?;
                    launch!(
                        m,
                        c"short_conv",
                        blocks(h),
                        a,
                        b,
                        c,
                        taps.ptr(),
                        h,
                        taps.cols,
                        pos,
                        history.address(),
                        y
                    )?;
                }
                Mixer::Attention {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    frequencies,
                    heads,
                    kv_heads,
                    width,
                    scale,
                    keys,
                    values,
                } => {
                    q.project(m, input, a, false)?;
                    k.project(m, input, b, false)?;
                    v.project(m, input, c, false)?;
                    let freq = frequencies.address();
                    let stride = kv_heads * width;
                    let offset = pos as usize * stride as usize * 4;
                    let groups = heads / kv_heads;
                    let length = pos + 1;
                    // q, k, v have already consumed the normalized input.
                    launch!(
                        m,
                        c"head_rope",
                        rows(*heads),
                        a,
                        q_norm.weight.ptr(),
                        freq,
                        *width,
                        q_norm.epsilon,
                        pos,
                        input
                    )?;
                    launch!(
                        m,
                        c"head_rope",
                        rows(*kv_heads),
                        b,
                        k_norm.weight.ptr(),
                        freq,
                        *width,
                        k_norm.epsilon,
                        pos,
                        keys.address().wrapping_byte_add(offset)
                    )?;
                    launch!(
                        m,
                        c"save_values",
                        blocks(stride),
                        c,
                        stride,
                        values.address().wrapping_byte_add(offset)
                    )?;
                    launch!(
                        m,
                        c"attention_scores",
                        [length, *heads, 1],
                        input,
                        keys.address(),
                        *width,
                        groups,
                        stride,
                        length,
                        *scale,
                        self.scores.address()
                    )?;
                    launch!(
                        m,
                        c"attention_values",
                        rows(*heads),
                        self.scores.address(),
                        values.address(),
                        *width,
                        groups,
                        stride,
                        length,
                        y
                    )?;
                }
            }
            layer.output.project(m, y, res, true)?;
            layer.ffn_norm.apply(m, res, input)?;
            layer.gate.project(m, input, self.gate.address(), false)?;
            layer.up.project(m, input, self.up.address(), false)?;
            launch!(
                m,
                c"silu_gate",
                blocks(layer.gate.rows),
                self.gate.address(),
                self.up.address(),
                layer.gate.rows
            )?;
            layer.down.project(m, self.gate.address(), res, true)?;
        }
        let logits = if readout {
            self.norm.apply(m, res, input)?;
            self.output
                .project(m, input, self.logits.address(), false)?;
            let mut result = vec![0u8; self.output.rows as usize * 4];
            self.logits.read(0, &mut result)?;
            Some(
                result
                    .chunks_exact(4)
                    .map(|x| f32::from_ne_bytes(x.try_into().unwrap()))
                    .collect(),
            )
        } else {
            None
        };
        self.position += 1;
        Ok(logits)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.queue.synchronize()
    }
}

impl Weight {
    fn project(&self, module: &Module, x: Address, out: Address, add: bool) -> Result<()> {
        launch!(
            module,
            c"projection",
            rows(self.rows),
            self.ptr(),
            self.kind,
            x,
            self.cols,
            out,
            u32::from(add)
        )
    }
}

fn floats(queue: &Rc<Queue>, elements: u64, total: &mut u64) -> Result<Buffer> {
    let bytes = elements
        .checked_mul(4)
        .ok_or("HIP allocation size overflow")?;
    let buffer = queue.allocate(bytes.try_into().map_err(|_| "HIP allocation too large")?)?;
    *total = total.checked_add(bytes).ok_or("HIP accounting overflow")?;
    Ok(buffer)
}
