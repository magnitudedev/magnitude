//! Real GGUF projections. Compare emitted exact and budgeted selections on the
//! same tensors. The 4B checks also use an independent f64 product oracle.
//! Environment variables MAGNITUDE_GGUF_{4B,12B,26B} select local weights.
mod projections;
use magnitude_kernels::entries::{dense_expand, routed_experts};
use projections::*;
use std::collections::HashMap;
use std::fs;
/// The tensors of a GGUF file: name -> (GGUF type id, dims, bytes).
struct Gguf {
    bytes: Vec<u8>,
    tensors: HashMap<String, (u32, Vec<u64>, usize)>,
    data: usize,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        let slice = &self.bytes[self.at..self.at + n];
        self.at += n;
        slice
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn string(&mut self) -> String {
        let n = self.u64() as usize;
        String::from_utf8(self.take(n).to_vec()).unwrap()
    }
    /// Skip one metadata value of GGUF type `kind`, returning it when it is an
    /// unsigned integer.
    fn value(&mut self, kind: u32) -> Option<u64> {
        match kind {
            0 | 1 | 7 => Some(u64::from(self.take(1)[0])),
            2 | 3 => Some(u64::from(u16::from_le_bytes(self.take(2).try_into().unwrap()))),
            4 | 5 | 6 => Some(u64::from(self.u32())),
            8 => {
                self.string();
                None
            }
            9 => {
                let inner = self.u32();
                let n = self.u64();
                for _ in 0..n {
                    self.value(inner);
                }
                None
            }
            10 | 11 | 12 => Some(self.u64()),
            other => panic!("GGUF metadata type {other}"),
        }
    }
}

impl Gguf {
    fn open(path: &str) -> Self {
        let bytes = fs::read(path).unwrap();
        let mut cursor = Cursor { bytes: &bytes, at: 0 };
        assert_eq!(cursor.take(4), b"GGUF");
        cursor.u32();
        let count = cursor.u64();
        let metadata = cursor.u64();
        let mut alignment = 32u64;
        for _ in 0..metadata {
            let key = cursor.string();
            let kind = cursor.u32();
            let value = cursor.value(kind);
            if key == "general.alignment" {
                alignment = value.unwrap();
            }
        }
        let mut tensors = HashMap::new();
        for _ in 0..count {
            let name = cursor.string();
            let dims = (0..cursor.u32()).map(|_| cursor.u64()).collect::<Vec<_>>();
            let kind = cursor.u32();
            let offset = cursor.u64() as usize;
            tensors.insert(name, (kind, dims, offset));
        }
        let data = (cursor.at as u64).div_ceil(alignment) * alignment;
        Self {
            data: data as usize,
            tensors,
            bytes,
        }
    }

    /// The external format and raw bytes of rows [first, first + rows) of a
    /// quantized matrix (GGUF dims are [K, N]).
    fn rows(&self, name: &str, first: usize, rows: usize) -> (Format, usize, Vec<u8>) {
        let (kind, dims, offset) = &self.tensors[name];
        let encoding =
            magnitude_ggml::Encoding::from_id(*kind).unwrap_or_else(|| panic!("{name}: GGUF type {kind}"));
        let format = Format::rounded(encoding);
        let k = dims[0] as usize;
        let block_bytes = encoding.block_bytes() as usize;
        let row_bytes = k / format.block_values() * block_bytes;
        let start = self.data + offset + first * row_bytes;
        (format, k, self.bytes[start..start + rows * row_bytes].to_vec())
    }

    fn f32s(&self, name: &str) -> Vec<f32> {
        let (kind, dims, offset) = &self.tensors[name];
        assert_eq!(*kind, 0, "{name} is not F32");
        let n = dims.iter().product::<u64>() as usize;
        let start = self.data + offset;
        self.bytes[start..start + 4 * n]
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }
}

/// Token-embedding rows as a residual, with `outliers` channels scaled up the
/// way massive activations are.
fn residual(gguf: &Gguf, m: usize, outliers: bool) -> Vec<f32> {
    let (format, k, external) = gguf.rows("token_embd.weight", 1000, m);
    let packet = format.element(Layout::Packet);
    let bytes = packet
        .repack_host(format.source(), &[m as u64, k as u64], &external)
        .unwrap();
    let mut values: Vec<f32> = packet
        .decode_host(&[m as u64, k as u64], &bytes)
        .unwrap()
        .into_iter()
        .map(|v| v as f32 * 40.0)
        .collect();
    if outliers {
        for row in 0..m {
            for channel in [7usize, 911, 1700, 2301] {
                values[row * k + channel] *= 60.0;
            }
        }
    }
    values
}

#[test]
fn real_4b_projections_match_their_operand_emulation() {
    let Ok(path) = std::env::var("MAGNITUDE_GGUF_4B") else {
        eprintln!("MAGNITUDE_GGUF_4B unset; skipping");
        return;
    };
    let Some(device) = cuda() else { return };
    let gguf = Gguf::open(&path);
    let norm_values = gguf.f32s("blk.0.post_attention_norm.weight");
    let h = norm_values.len();
    // Real matrices as the gate and up streams: (gate, first row, up, first
    // row, rows).
    let pairs = [
        (
            "blk.0.ffn_gate.weight",
            0usize,
            "blk.0.ffn_up.weight",
            0usize,
            512usize,
        ),
        ("blk.0.attn_qkv.weight", 512, "blk.0.attn_qkv.weight", 6144, 512),
        ("token_embd.weight", 20000, "token_embd.weight", 90000, 512),
        ("blk.0.ssm_alpha.weight", 0, "blk.0.ssm_beta.weight", 0, 32),
        ("blk.3.ffn_gate.weight", 4096, "blk.3.ffn_up.weight", 4096, 512),
    ];

    for (gate_name, gate_first, up_name, up_first, f) in pairs {
        let load = |name: &str, first| {
            let (format, k, bytes) = gguf.rows(name, first, f);
            assert_eq!(k, h);
            Weight::packed(&device, format, Layout::Mma16, &[f as u64, k as u64], &bytes)
        };
        let gate = load(gate_name, gate_first);
        let up = load(up_name, up_first);
        for outliers in [false, true] {
            for m in [1usize, 3, 12, 64, 128] {
                let x = residual(&gguf, m, outliers);
                dense::expand(
                    &device,
                    &x,
                    &norm_values,
                    &gate,
                    &up,
                    &(0..m as u32).collect::<Vec<_>>(),
                    [None; 2],
                    None,
                );
            }
        }
    }
}

fn budget() -> PrecisionContract {
    PrecisionContract::relative_rms(0.005).unwrap()
}
fn compare(reference: &[f32], actual: &[f32], bf16: bool, check_peak: bool) {
    assert_eq!(reference.len(), actual.len());
    assert!(reference.iter().chain(actual).all(|v| v.is_finite()));
    let scale =
        (reference.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / reference.len() as f64).sqrt();
    let rms = (reference
        .iter()
        .zip(actual)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        / reference.len() as f64)
        .sqrt()
        / scale;
    assert!(rms <= 0.005, "relative RMS {rms}");
    if !check_peak {
        return;
    }
    let radius = |value: f32, toward: f32| {
        if !bf16 {
            return 0.;
        }
        let bits = value.to_bits() >> 16;
        let adjacent = if value == 0.0 {
            1 | if toward < 0.0 { 0x8000 } else { 0 }
        } else if (value > 0.0) == (toward > value) {
            bits + 1
        } else {
            bits - 1
        };
        (f32::from_bits(adjacent << 16) as f64 - value as f64).abs() * 0.5
    };
    let peak = reference
        .iter()
        .zip(actual)
        .map(|(&a, &b)| ((a as f64 - b as f64).abs() - radius(a, b) - radius(b, a)).max(0.0) / scale)
        .fold(0.0f64, f64::max);

    assert!(peak <= 0.25, "normalized peak {peak}");
}
#[test]
fn real_12b_projection_precision() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let Ok(path) = std::env::var("MAGNITUDE_GGUF_12B") else {
        return;
    };
    let gguf = Gguf::open(&path);
    let (rows, hidden, intermediate) = (512usize, 3840usize, 15360usize);
    let load = |name: &str| {
        let (format, width, bytes) = gguf.rows(name, 0, intermediate);
        assert_eq!(width, hidden);
        let resident = format.element(Layout::Mma16);
        let shape = [intermediate as u64, hidden as u64];
        let packed = resident.repack_host(format.source(), &shape, &bytes).unwrap();
        Tensor::from_host(&charges, resident, &shape, &packed).unwrap()
    };
    let gate = load("blk.0.ffn_gate.weight");
    let up = load("blk.0.ffn_up.weight");
    let values = residual(&gguf, rows, false);
    let residual = f32_tensor(&device, &[rows as u64, hidden as u64], &values);
    let norm = f32_tensor(&device, &[hidden as u64], &gguf.f32s("blk.0.ffn_norm.weight"));

    let ids = u32_tensor(&device, &[rows as u64], &(0..rows as u32).collect::<Vec<_>>());
    let run = |precision: PrecisionContract| {
        let exact = precision.is_exact();
        let mut out = poison(&device, DType::BF16, &[rows as u64, intermediate as u64]);
        let kernel = device
            .prepare_kernel_with_regime::<dense_expand::Entry>(
                &dense_expand::Spec {
                    a: Element::bf16(),
                    nw: Element::f32(),
                    gw: gate.element(),
                    uw: up.element(),
                    act: dense_expand::GluActivation::Silu,
                    glu_limit: None,
                    gate_cap: None,
                    up_cap: None,
                    precision,
                    has_norm: true,
                    has_gate_scale: false,
                    has_up_scale: false,
                    has_gate_bound: false,
                    has_up_bound: false,
                },
                regime(rows),
            )
            .unwrap();
        let pending = kernel
            .enqueue(&dense_expand::Args {
                residual: &residual,
                norm: Some(&norm),
                gate_weight: &gate,
                up_weight: &up,
                out_rows: CertifiedTensor::host(&ids),
                gate_scale: None,
                up_scale: None,
                gate_bound: None,
                up_bound: None,
                eps: EPSILON,
                out: &mut out,
            }, &Default::default())
            .unwrap();
        if exact {
            check_exact(pending.selections()[0].prepared());
        }
        pending.wait().unwrap();
        read_bf16(&out)
    };
    let reference = run(PrecisionContract::Exact);
    compare(&reference, &run(budget()), true, true);
    let (format, width, bytes) = gguf.rows("blk.0.ffn_down.weight", 0, hidden);
    assert_eq!(width, intermediate);
    let resident = format.element(Layout::Mma16);
    let shape = [1, hidden as u64, intermediate as u64];
    let packed = resident.repack_host(format.source(), &shape, &bytes).unwrap();
    let down = Tensor::from_host(&charges, resident, &shape, &packed).unwrap();
    for (m, dtype) in [(rows, DType::BF16), (1, DType::F16), (40, DType::F16)] {
        let input = tensor(
            &device,
            dtype,
            &[m as u64, 1, intermediate as u64],
            &reference[..m * intermediate],
        );
        let run = |p| dense::project(&device, &input, &down, None, DType::F32, m, 1, hidden, p);
        let exact = run(PrecisionContract::Exact);
        let selected = run(budget());
        if m == 1 {
            assert_eq!(exact, selected, "decode changed");
        }
        compare(&exact, &selected, false, m == rows);
    }
}
/// Actual 26B packed expert matrices and full balanced 512x8 routed coverage.
/// This isolates operand reuse; the order is synthetic, not a trained router.
#[test]
fn real_26b_grouped_projection_precision() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let Ok(path) = std::env::var("MAGNITUDE_GGUF_26B") else {
        return;
    };
    let gguf = Gguf::open(&path);
    let (m, e, f, h, t) = (512usize, 128usize, 704usize, 2816usize, 32usize);
    let load = |name: &str, columns: usize, rows: usize, offset: usize, stride: usize| {
        let mut external = Vec::new();
        let mut format = None;
        for expert in 0..e {
            let (kind, width, bytes) = gguf.rows(name, expert * stride + offset, rows);
            assert_eq!(width, columns);
            format = Some(kind);
            external.extend_from_slice(&bytes);
        }
        let format = format.unwrap();
        let shape = [e as u64, rows as u64, columns as u64];
        let resident = format.element(Layout::Mma16);
        let bytes = resident.repack_host(format.source(), &shape, &external).unwrap();
        Tensor::from_host(&charges, resident, &shape, &bytes).unwrap()
    };
    let gate = load("blk.0.ffn_gate_up_exps.weight", h, f, 0, f * 2);
    let up = load("blk.0.ffn_gate_up_exps.weight", h, f, f, f * 2);
    let down = load("blk.0.ffn_down_exps.weight", f, h, 0, h);
    let norm = gguf
        .f32s("blk.0.ffn_norm.weight")
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();

    let (input, _) = normalized(
        &device,
        &residual(&gguf, m, false),
        &norm,
        &(0..m as u32).collect::<Vec<_>>(),
    );
    let input = bf16_tensor(&device, &[m as u64, h as u64], &input);
    let order = i32_tensor(
        &device,
        &[e as u64, t as u64],
        &(0..e * t).map(|i| (i % m) as i32).collect::<Vec<_>>(),
    );
    let blocks = u32_tensor(&device, &[e as u64], &(0..e as u32).collect::<Vec<_>>());
    let placement = i32_tensor(
        &device,
        &[e as u64],
        &(0..e as i32).map(|id| -2 - id).collect::<Vec<_>>(),
    );
    let used = u32_tensor(&device, &[1], &[e as u32]);
    let run = |precision: PrecisionContract| {
        let exact = precision.is_exact();
        let mut out = poison(&device, DType::BF16, &[e as u64, t as u64, h as u64]);
        let kernel = device
            .prepare_kernel_with_regime::<routed_experts::Entry>(
                &routed_experts::Spec {
                    act: routed_experts::GluActivation::Gelu,
                    glu_limit: None,
                    gate_cap: None,
                    up_cap: None,
                    a: Element::bf16(),
                    egw: gate.element(),
                    euw: up.element(),
                    edw: down.element(),
                    has_records_gate: false,
                    has_records_up: false,
                    has_records_down: false,
                    has_gate_scale: false,
                    has_up_scale: false,
                    precision,
                },
                regime(m),
            )
            .unwrap();
        let pending = kernel
            .enqueue_with_dims(
                &routed_experts::Args {
                    normalized: &input,
                    order: CertifiedTensor::host(&order),
                    blocks: CertifiedTensor::host(&blocks),
                    used: &used,
                    placement: CertifiedTensor::host(&placement),
                    expert_gate: &gate,
                    expert_up: &up,
                    expert_down: &down,
                    records_gate: None,
                    records_up: None,
                    records_down: None,
                    gate_scale: None,
                    up_scale: None,
                    out: &mut out,
                },
                &Default::default(),
                &[("R", 0)],
            )
            .unwrap();
        if exact {
            check_exact(pending.selections()[0].prepared());
        }
        pending.wait().unwrap();
        read_bf16(&out)
    };
    compare(&run(PrecisionContract::Exact), &run(budget()), true, false);
}
