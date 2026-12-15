//! Compare the CPU `project_rows` entry with ggml-mul-mat on identical GGUF
//! weights and F32 activations. Use one process per worker count.
//!
//! `kernel_h2h --write-data DIR [--quants a,b] [--shapes NxK,..]` writes
//! `w-QUANT-NxK.bin` and 512 activation rows per K in `x-K.bin`.
//! `kernel_h2h --data DIR --threads T --rotation-bytes B --host H --cpu C
//! --placement P [--quants a,b] [--shapes NxK,..] [--rows 1,..]
//! [--search full|forms|default] [--seconds S]` prints JSONL.
//!
//! Each sample replays a batch over independent copies of the weights.
//! For up to eight activation rows, choose B well above the last-level
//! cache size to approximate the weight traffic of a model step. Larger
//! batches use a single copy. Times are per call over 20 passes.
//!
//! `default` measures the serving row regime with the default precision
//! contract. `forms` adds Exact. `full` (the default) also measures both
//! contracts without a row specialization and reports the fastest passing
//! case, plus the two serving cases, each once. The compiler chooses all
//! tiling and operand representations. Each case checks up to 64 columns
//! against an f64 dot product. `--seconds S` repeats each reported case in
//! 50 ms samples after a `repeating ...` marker on stderr for profilers.

use magnitude_ggml::Encoding;
use magnitude_kernels::entries::project_rows;
use seismic::kernel::RowRegime;
use seismic::measure::{measure, Measure, Pending, Stop, Work};
use seismic::{
    BackendName, Charges, Element, GgufScales, GraphTiming, OperandRecipe, Point, PrecisionContract, Tensor,
};

/// A block's scale field, set so the block's largest code reaches `reach`:
/// an f16 at a byte offset; an f16 whose four nibbles are the top nibbles
/// of the four u16 words from a byte offset (IQ1_M's); or an E8M0 exponent
/// byte (`2^(e - 128)` a code unit). Each with the code magnitude it
/// scales.
enum Scale {
    F16(usize, f32),
    F16Nibbles(usize, f32),
    E8M0(usize, f32),
}

/// Each quant: its name, encoding, and scale fields. Every type of the
/// direct (q8_0), hierarchical (q4_k, q5_k, q6_k), table (iq4_nl), float
/// code (mxfp4) and odd (q1_0) classes the head-to-head has timed, and every
/// grid type (iq1_s .. iq3_s).
const QUANTS: [(&str, Encoding, &[Scale]); 14] = [
    (
        "q4_k",
        Encoding::Q4K,
        &[Scale::F16(0, 945.0), Scale::F16(2, 63.0)],
    ),
    (
        "q5_k",
        Encoding::Q5K,
        &[Scale::F16(0, 1953.0), Scale::F16(2, 63.0)],
    ),
    ("q6_k", Encoding::Q6K, &[Scale::F16(208, 4096.0)]),
    ("q8_0", Encoding::Q8_0, &[Scale::F16(0, 127.0)]),
    ("iq4_nl", Encoding::Iq4Nl, &[Scale::F16(0, 128.0)]),
    ("mxfp4", Encoding::Mxfp4, &[Scale::E8M0(0, 12.0)]),
    ("q1_0", Encoding::Q1_0, &[Scale::F16(0, 1.0)]),
    // Grid magnitudes: the largest local scale times the largest point.
    ("iq2_xxs", Encoding::Iq2Xxs, &[Scale::F16(0, 167.0)]),
    ("iq2_xs", Encoding::Iq2Xs, &[Scale::F16(0, 167.0)]),
    ("iq2_s", Encoding::Iq2S, &[Scale::F16(0, 167.0)]),
    ("iq3_xxs", Encoding::Iq3Xxs, &[Scale::F16(0, 481.0)]),
    ("iq3_s", Encoding::Iq3S, &[Scale::F16(0, 465.0)]),
    ("iq1_s", Encoding::Iq1S, &[Scale::F16(0, 17.0)]),
    ("iq1_m", Encoding::Iq1M, &[Scale::F16Nibbles(48, 17.0)]),
];
/// Weight rows × K: Qwen3.6-35B-A3B's expert gate_up and down, a dense 4B
/// projection, and the standard 14336 × 4096.
const SHAPES: [(usize, usize); 4] = [(1024, 2048), (2048, 512), (9728, 2560), (14336, 4096)];
const ROWS: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, PREFILL];
const PREFILL: usize = 512;
const SAMPLES: usize = 20;
/// Device seconds one sample of a `--seconds` repeat covers at least.
const SAMPLE_SECONDS: f64 = 0.05;
/// Weight rows the correctness check reads: eight groups of eight.
const CHECKED: usize = 64;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn source(encoding: Encoding) -> Element {
    Element::gguf_packet_source(encoding, GgufScales::Own).expect("a GGUF source")
}

/// Bytes and values of one GGUF block of `encoding`.
fn block(encoding: Encoding) -> (usize, usize) {
    let values = source(encoding).logical_group().expect("a source has packets");
    (
        source(encoding)
            .canonical_byte_len(&[1, values])
            .expect("a packet's bytes") as usize,
        values as usize,
    )
}

fn write_data(dir: &std::path::Path, quants: &[String], shapes: &[(usize, usize)]) {
    std::fs::create_dir_all(dir).expect("data directory");
    for (index, (name, encoding, fields)) in QUANTS
        .iter()
        .enumerate()
        .filter(|(_, q)| quants.iter().any(|s| s == q.0))
    {
        let (bytes, values) = block(*encoding);
        for &(n, k) in shapes {
            let mut rng = Rng((index * 7919 + n * 31 + k) as u64);
            let scale = 2.0 / (k as f32).sqrt();
            let mut data = vec![0u8; n * k / values * bytes];
            for block in data.chunks_exact_mut(bytes) {
                block.iter_mut().for_each(|byte| *byte = rng.next() as u8);
                let reach = scale * (0.5 + rng.unit() as f32);
                for field in *fields {
                    match *field {
                        Scale::F16(at, magnitude) => block[at..at + 2]
                            .copy_from_slice(&seismic::f16_bits(reach / magnitude).to_le_bytes()),
                        Scale::F16Nibbles(at, magnitude) => {
                            let bits = seismic::f16_bits(reach / magnitude);
                            for (i, word) in block[at..at + 8].chunks_exact_mut(2).enumerate() {
                                let top = (bits >> (4 * i)) & 0xf;
                                let kept = u16::from_le_bytes([word[0], word[1]]) & 0x0fff;
                                word.copy_from_slice(&(kept | (top << 12)).to_le_bytes());
                            }
                        }
                        Scale::E8M0(at, magnitude) => {
                            block[at] = (128.0 + (reach / magnitude).log2().round()) as u8
                        }
                    }
                }
            }
            std::fs::write(dir.join(format!("w-{name}-{n}x{k}.bin")), data).expect("weights file");
        }
    }
    let mut ks = shapes.iter().map(|shape| shape.1).collect::<Vec<_>>();
    ks.sort_unstable();
    ks.dedup();
    for k in ks {
        let mut rng = Rng(k as u64);
        let normal = (0..PREFILL * k).map(|_| {
            let (u, v) = (rng.unit().max(f64::MIN_POSITIVE), rng.unit());
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        });
        std::fs::write(
            dir.join(format!("x-{k}.bin")),
            normal.flat_map(f32::to_le_bytes).collect::<Vec<_>>(),
        )
        .expect("activations file");
    }
}

/// The f64 reference and the int8-activation bound of the checked rows,
/// `[activation row][checked row]`, and the checked rows' indices.
struct Check {
    rows: Vec<usize>,
    reference: Vec<f64>,
    bound: Vec<f64>,
    exact_bound: Vec<f64>,
}

impl Check {
    fn new(element: Element, encoding: Encoding, gguf: &[u8], x: &[f32], n: usize, k: usize) -> Self {
        let row_bytes = gguf.len() / n;
        // Eight groups of eight rows spread over the matrix.
        let (groups, size) = if n < CHECKED { (1, n) } else { (CHECKED / 8, 8) };
        let mut rows = Vec::new();
        let mut weights = Vec::new();
        for group in 0..groups {
            let first = group * n / groups / size * size;
            let shape = [1, size as u64, k as u64];
            let packed = element
                .repack_host(
                    source(encoding),
                    &shape,
                    &gguf[first * row_bytes..(first + size) * row_bytes],
                )
                .expect("checked rows repack");
            weights.extend(element.decode_host(&shape, &packed).expect("checked rows decode"));
            rows.extend(first..first + size);
        }
        let (mut reference, mut bound, mut exact_bound) = (Vec::new(), Vec::new(), Vec::new());
        // A rounded product and K additions in binary32. Keep the original
        // int8 step allowance only for contracts that admit operand rounding.
        let ku = (k + 1) as f64 * f32::EPSILON as f64 / 2.0;
        let gamma = ku / (1.0 - ku);
        for x in x.chunks_exact(k) {
            let steps = x
                .chunks(256)
                .map(|run| run.iter().fold(0f32, |m, v| m.max(v.abs())) as f64 / 127.0)
                .collect::<Vec<_>>();
            for w in weights.chunks_exact(k) {
                let exact = w.iter().zip(x).map(|(w, x)| w * *x as f64).sum::<f64>();
                let rounding = w
                    .iter()
                    .enumerate()
                    .map(|(i, w)| w.abs() * steps[i / 256] * 0.5)
                    .sum::<f64>();
                let magnitude = w.iter().zip(x).map(|(w, x)| (w * *x as f64).abs()).sum::<f64>();
                reference.push(exact);
                let limit = rounding + 1e-4 * magnitude;
                bound.push(limit);
                exact_bound.push(limit.min(gamma * magnitude));
            }
        }
        Self {
            rows,
            reference,
            bound,
            exact_bound,
        }
    }
    /// Relative RMS error of `y` (activation-major, `n` columns) and whether
    /// every checked value is within its bound.
    fn judge(&self, y: &[f32], n: usize, precision: &PrecisionContract) -> (f64, bool) {
        let limits = if precision == &PrecisionContract::Exact {
            &self.exact_bound
        } else {
            &self.bound
        };
        let (mut error, mut scale, mut within) = (0.0, 0.0, true);
        for (a, y) in y.chunks_exact(n).enumerate() {
            for (c, row) in self.rows.iter().enumerate() {
                let i = a * self.rows.len() + c;
                let (exact, bound) = (self.reference[i], limits[i]);
                let difference = y[*row] as f64 - exact;
                (error, scale) = (error + difference * difference, scale + exact * exact);
                within &= difference.abs() <= bound;
            }
        }
        ((error / scale.max(f64::MIN_POSITIVE)).sqrt(), within)
    }
}

fn arguments() -> std::collections::HashMap<String, String> {
    let words = std::env::args().skip(1).collect::<Vec<_>>();
    words
        .chunks(2)
        .map(|pair| {
            (
                pair[0].trim_start_matches("--").to_owned(),
                pair.get(1).cloned().unwrap_or_default(),
            )
        })
        .collect()
}

fn f32_tensor(charges: &Charges, shape: &[u64], values: &[f32]) -> Tensor {
    Tensor::from_host(
        charges,
        Element::f32(),
        shape,
        &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .expect("an F32 tensor")
}

struct Trial {
    point: Point,
    config: String,
    ms: [f64; SAMPLES],
    rel_err: f64,
    within: bool,
}

impl Trial {
    fn prepare(
        charges: &Charges,
        source: &Tensor,
        weights: &[Tensor],
        check: &Check,
        regime: RowRegime,
        precision: PrecisionContract,
    ) -> Self {
        let device = charges.device();
        let m = source.extents()[0] as usize;
        let n = weights[0].extents()[1] as usize;
        let label = if precision == PrecisionContract::Exact {
            "exact"
        } else {
            "default"
        };
        let kernel = device
            .prepare_kernel_with_regime::<project_rows::Entry>(
                &project_rows::Spec {
                    a: source.element(),
                    w: weights[0].element(),
                    y: Element::f32(),
                    has_weight_scale: false,
                    has_weight_bound: false,
                    precision: precision.clone(),
                },
                regime,
            )
            .expect("prepare project_rows");
        let mut out = f32_tensor(charges, &[m as u64, 1, n as u64], &vec![f32::NAN; m * n]);
        let mut batch = device.batch();
        for weight in weights {
            batch
                .enqueue(
                    &kernel,
                    &project_rows::Args {
                        source,
                        weight,
                        weight_scale: None,
                        weight_bound: None,
                        out: &mut out,
                    },
                    &Default::default(),
                )
                .expect("bind project_rows");
        }
        let point = batch
            .into_measurement(charges, GraphTiming::Device, weights.len())
            .expect("a placed rotation");
        point
            .submit(1)
            .expect("warmup")
            .wait()
            .expect("warmup completion");
        let y = out
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        let (rel_err, within) = check.judge(&y, n, &precision);
        Self {
            point,
            config: format!("regime={regime:?},precision={label}"),
            ms: [0.; SAMPLES],
            rel_err,
            within,
        }
    }

    fn quantile(&self, q: f64) -> f64 {
        self.ms[((SAMPLES - 1) as f64 * q).round() as usize]
    }
}

fn main() {
    seismic::threads::main("kernel-h2h", start)
}

fn start() {
    let options = arguments();
    let selected = |name: &str, all: Vec<String>| match options.get(name) {
        Some(list) => list.split(',').map(str::to_owned).collect::<Vec<_>>(),
        None => all,
    };
    let shapes = selected("shapes", SHAPES.iter().map(|(n, k)| format!("{n}x{k}")).collect())
        .into_iter()
        .map(|shape| {
            let (n, k) = shape.split_once('x').expect("a shape is NxK");
            (
                n.parse::<usize>().expect("N is a count"),
                k.parse::<usize>().expect("K is a count"),
            )
        })
        .collect::<Vec<_>>();
    let quants = selected("quants", QUANTS.iter().map(|q| q.0.to_owned()).collect());
    for name in &quants {
        let &(_, encoding, _) = QUANTS
            .iter()
            .find(|q| q.0 == name.as_str())
            .expect("unknown quant");
        let (_, width) = block(encoding);
        for &(n, k) in &shapes {
            assert!(
                n > 0 && k > 0 && k % 32 == 0 && k % width == 0,
                "invalid {name} projection {n}x{k}"
            );
        }
    }
    if let Some(dir) = options.get("write-data") {
        return write_data(std::path::Path::new(dir), &quants, &shapes);
    }
    let option = |name: &str| {
        options
            .get(name)
            .unwrap_or_else(|| panic!("--{name} is required"))
            .clone()
    };
    let threads = option("threads")
        .parse::<std::num::NonZeroUsize>()
        .expect("--threads is a positive count");
    // Keep the process-wide CPU pool alive so the device uses the requested thread count.
    let host = std::sync::Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
    let pool = seismic_cpu::open_host(threads, host).expect("the host pool");
    assert_eq!(
        pool.executor.workers(),
        threads.get(),
        "the pool has the asked participants"
    );
    let device = seismic::Devices::discover(&[])
        .unwrap()
        .open_backend(BackendName::Cpu)
        .expect("the CPU device");
    let charges = seismic::Charges::tally(&device);
    let rotation: usize = option("rotation-bytes")
        .parse()
        .expect("--rotation-bytes is a byte count");
    let data = std::path::PathBuf::from(option("data"));
    let choices = match options.get("search").map_or("full", String::as_str) {
        "full" => 4,
        "forms" => 2,
        "default" => 1,
        _ => panic!("--search is full, forms or default"),
    };
    let seconds = options
        .get("seconds")
        .map(|s| s.parse::<f64>().expect("--seconds is a duration"));
    let rows: Vec<usize> = selected("rows", ROWS.iter().map(usize::to_string).collect())
        .iter()
        .map(|r| r.parse().unwrap())
        .collect();
    let prefix =
        format!(
        "\"host\":\"{}\",\"cpu\":\"{}\",\"placement\":\"{}\",\"engine\":\"magnitude\",\"threads\":{threads}",
        option("host"), option("cpu"), option("placement")
    );
    assert!(
        rows.iter().all(|&m| (1..=PREFILL).contains(&m)),
        "rows must be in 1..={PREFILL}"
    );
    let max_rows = *rows.iter().max().expect("at least one row count");
    for &(name, encoding, _) in QUANTS.iter().filter(|q| quants.iter().any(|s| s == q.0)) {
        for &(n, k) in &shapes {
            let shape = format!("{n}x{k}");
            let gguf = std::fs::read(data.join(format!("w-{name}-{shape}.bin"))).expect("weights file");
            let x = std::fs::read(data.join(format!("x-{k}.bin"))).expect("activations file");
            let x = x[..max_rows * k * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            let element = source(encoding)
                .converted(device.backend().resident_layout(), OperandRecipe::Rounded)
                .expect("a CPU layout");
            let dims = [1, n as u64, k as u64];
            let packed = element
                .repack_host(source(encoding), &dims, &gguf)
                .expect("repack");
            let copies = if rows.iter().any(|&m| m <= 8) {
                rotation.div_ceil(gguf.len()).max(1)
            } else {
                1
            };
            let weights = (0..copies)
                .map(|_| Tensor::from_host(&charges, element, &dims, &packed).unwrap())
                .collect::<Vec<_>>();
            let check = Check::new(element, encoding, &gguf, &x, n, k);
            for &m in &rows {
                let activations = f32_tensor(&charges, &[m as u64, 1, k as u64], &x[..m * k]);
                let calls = if m <= 8 { copies } else { 1 };
                let serving = [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill]
                    .into_iter()
                    .find(|r| r.served_row_range().unwrap().contains(&(m as u64)))
                    .expect("a supported row count");
                let mut trials: Vec<_> = [
                    (serving, PrecisionContract::default()),
                    (serving, PrecisionContract::Exact),
                    (RowRegime::General, PrecisionContract::default()),
                    (RowRegime::General, PrecisionContract::Exact),
                ]
                .into_iter()
                .take(choices)
                .map(|(regime, precision)| {
                    Trial::prepare(
                        &charges,
                        &activations,
                        &weights[..calls],
                        &check,
                        regime,
                        precision,
                    )
                })
                .collect();
                // Interleave complete passes so thermal drift affects all cases.
                for i in 0..SAMPLES {
                    for trial in &mut trials {
                        let pending = trial.point.submit(1).expect("a pass");
                        trial.ms[i] = pending.seconds().expect("a timed pass") * 1e3
                            / trial.point.calls_per_pass() as f64;
                    }
                }
                for trial in &mut trials {
                    trial.ms.sort_by(f64::total_cmp);
                }
                let best = if choices == 4 {
                    trials
                        .iter()
                        .enumerate()
                        .filter(|(_, t)| t.within)
                        .min_by(|(_, a), (_, b)| a.quantile(0.5).total_cmp(&b.quantile(0.5)))
                        .map(|(i, _)| i)
                } else {
                    None
                };
                let report = |choice: &str, trial: &Trial| {
                    if let Some(seconds) = seconds {
                        eprintln!("repeating {name} {shape} rows {m} for {seconds} s");
                        let samples =
                            std::num::NonZeroUsize::new((seconds / SAMPLE_SECONDS).ceil().max(1.0) as usize)
                                .unwrap();
                        let how = Measure {
                            stop: Stop::Count(samples),
                            min_sample_seconds: SAMPLE_SECONDS,
                        };
                        measure(&trial.point, &how, None).expect("a timed repeat");
                    }
                    let [median, p10, p90] = [0.5, 0.1, 0.9].map(|q| trial.quantile(q));
                    let rel_err = if trial.rel_err.is_finite() {
                        format!("{:.3e}", trial.rel_err)
                    } else {
                        "null".to_owned()
                    };
                    println!(
                        "{{{prefix},\"quant\":\"{name}\",\"shape\":\"{shape}\",\"rows\":{m},\"config\":\"{}\",\"choice\":\"{choice}\",\"copies\":{calls},\"ms_median\":{median:.5},\"ms_p10\":{p10:.5},\"ms_p90\":{p90:.5},\"gbps\":{:.3},\"rel_err\":{rel_err},\"within\":{}}}",
                        trial.config, gguf.len() as f64 / median / 1e6, trial.within
                    );
                };
                if let Some(i) = best {
                    report("best", &trials[i]);
                }
                for (i, label) in ["default", "other_form"]
                    .into_iter()
                    .take(trials.len())
                    .enumerate()
                {
                    if Some(i) != best {
                        report(label, &trials[i]);
                    }
                }
            }
        }
    }
}
