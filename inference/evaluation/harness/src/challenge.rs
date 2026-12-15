//! Same-build, single-device comparison. Both executables are formed from one
//! search on the opened device. No model state or serving generation is touched.
//! The fixture supplies inputs and a reference, never an alternate schedule.

use magnitude_harness::digest::sha256_hex;
use magnitude_kernels::entries::project_rows::{Args, Entry, Spec};
use seismic::kernel::{CompiledKernel, KernelCandidate, KernelChallenge, KernelEntry, RowRegime};
use seismic::measure::{Pending, Shuffle, Timing, Work};
use seismic::{
    BackendName, Charges, Devices, Element, GraphTiming, KernelIdentity, Point, PrecisionContract, ReplayObservation,
    Tensor, TraceDetail,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(clap::Args)]
pub(crate) struct Options {
    #[arg(long)]
    device: String,
    #[arg(long)]
    entry: String,
    /// One or more M x G x K x N shapes for project_rows.
    #[arg(long, required = true, value_parser = parse_shape)]
    shape: Vec<[usize; 4]>,
    /// Seed and exact block order supplied by the rig independently of fixture data.
    #[arg(long)]
    seed: String,
    #[arg(long)]
    order: String,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    build_identity: PathBuf,
}

fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Exact multiples of 1/8 are representable in F16. With 49*K <= 2^24,
/// every partial sum in any F32 accumulation order is exact. This tests
/// every result independently without inventing an error tolerance.
fn operands(rng: &mut Shuffle, len: usize) -> Vec<i32> {
    (0..len)
        .map(|_| {
            let magnitude = 1 + rng.below(7) as i32;
            if rng.below(2) == 0 {
                magnitude
            } else {
                -magnitude
            }
        })
        .collect()
}

fn encoded(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| seismic::f16_bits(x as f32 / 8.).to_le_bytes())
        .collect()
}

fn projection([m, g, k, n]: [usize; 4], source: &[i32], weight: &[i32]) -> Vec<u8> {
    let mut expected = Vec::with_capacity(m * g * n * 4);
    for (index, row) in source.chunks_exact(k).enumerate() {
        let base = (index % g) * n * k;
        for column in weight[base..base + n * k].chunks_exact(k) {
            let dot: i32 = row.iter().zip(column).map(|(x, w)| x * w).sum();
            expected.extend((dot as f32 / 64.).to_le_bytes());
        }
    }
    expected
}

struct Trial<'a> {
    kernel: &'a CompiledKernel<Entry>,
    replay: Point,
    source: &'a Tensor,
    weight: &'a Tensor,
    out: Tensor,
}

fn check(out: &Tensor, expected: &[u8]) -> Result<String, String> {
    let actual = out.read_to_host().map_err(error)?;
    if actual.len() != expected.len() {
        return Err(format!(
            "read {} bytes, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        let start = i / 4 * 4;
        let word = |bytes: &[u8]| f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
        return Err(format!(
            "output {} expected {}, observed {}",
            i / 4,
            word(expected),
            word(&actual)
        ));
    }
    Ok(sha256_hex(&actual))
}

impl<'a> Trial<'a> {
    fn prepare(
        charges: &Charges,
        kernel: &'a CompiledKernel<Entry>,
        source: &'a Tensor,
        weight: &'a Tensor,
        expected: &[u8],
        record: &mut Value,
    ) -> Result<Self, String> {
        let poison = vec![0xff; expected.len()];
        let mut out = Tensor::from_host(
            charges,
            Element::f32(),
            &[
                source.extents()[0],
                source.extents()[1],
                weight.extents()[1],
            ],
            &poison,
        )
        .map_err(error)?;
        let mut batch = charges.device().batch();
        batch
            .enqueue(
                kernel,
                &Args {
                    source,
                    weight,
                    weight_scale: None,
                    weight_bound: None,
                    out: &mut out,
                },
                &Default::default(),
            )
            .map_err(error)?;
        let replay = batch
            .into_measurement(charges, GraphTiming::Device, 1)
            .map_err(error)?;
        let mut trial = Self {
            kernel,
            replay,
            source,
            weight,
            out,
        };
        // Only the preflight is traced. The dispatcher reports the actual
        // issue sequence, including any repeats and launch elision.
        let trace = charges
            .device()
            .trace_submissions(TraceDetail::Launches)
            .map_err(error)?;
        trial.dispatch()?;
        let issued = trace
            .collect()
            .map_err(error)?
            .into_iter()
            .flat_map(|submission| submission.launches)
            .filter_map(|launch| {
                launch.geometry.map(|grid| {
                    json!({
                        "index": launch.launch, "entry": launch.entry,
                        "occurrence": launch.occurrence,
                        "workgroups": grid.workgroups, "block": grid.threads_per_workgroup,
                        "shared_bytes": grid.shared_bytes,
                    })
                })
            })
            .collect::<Vec<_>>();
        drop(trace);
        if issued.is_empty() {
            return Err("no active dispatch recorded for preflight".into());
        }
        record["issued"] = Value::Array(issued);
        record["direct_sha256"] = json!(check(&trial.out, expected)?);
        trial.out.write_from_host(&poison).map_err(error)?;
        trial
            .replay
            .submit(1)
            .map_err(error)?
            .wait()
            .map_err(error)?;
        record["replay_sha256"] = json!(check(&trial.out, expected)?);
        Ok(trial)
    }

    fn dispatch(&mut self) -> Result<(), String> {
        self.kernel
            .dispatch_in_place(&Args {
                source: self.source,
                weight: self.weight,
                weight_scale: None,
                weight_bound: None,
                out: &mut self.out,
            })
            .map_err(error)
    }

    fn sample(&mut self, challenge: &KernelChallenge<Entry>, index: usize, expected: &[u8]) -> Result<Reading, String> {
        // Same warm, resident policy irrespective of execution order. The host
        // observation includes argument binding, normal issue and completion.
        // The independent device observation uses the same complete entry.
        self.dispatch()?;
        let start = Instant::now();
        self.dispatch()?;
        let host_s = start.elapsed().as_secs_f64();
        let observation = self.replay.observe_candidate(challenge, index, expected)?;
        let device_s = observation.device_ns() / 1e9;
        if !(host_s > 0. && host_s.is_finite() && device_s > 0. && device_s.is_finite()) {
            return Err(format!("unresolved timing host={host_s} device={device_s}"));
        }
        Ok(Reading { host_s, device_s, observation })
    }
}

#[derive(Clone, Copy, Serialize)]
struct Reading<T = ReplayObservation> {
    observation: T,
    host_s: f64,
    device_s: f64,
}

#[derive(Serialize)]
struct Round<T = ReplayObservation> {
    first: usize,
    readings: [Reading<T>; 4],
}

impl<T: Copy> Round<T> {
    fn measure(
        first: usize,
        mut sample: impl FnMut(usize) -> Result<Reading<T>, String>,
    ) -> Result<Self, String> {
        let second = 1 - first;
        Ok(Self {
            first,
            readings: [
                sample(first)?,
                sample(second)?,
                sample(second)?,
                sample(first)?,
            ],
        })
    }

    fn means(&self, get: fn(Reading<T>) -> f64) -> [f64; 2] {
        let [a, b, c, d] = self.readings.map(get);
        let mut means = [(a + d) / 2., (b + c) / 2.];
        if self.first == 1 {
            means.swap(0, 1);
        }
        means
    }
}

// Six intervals (two sides and the paired difference on each clock).
// Bonferroni across all six under the conditional sign assumptions of Timing.
const ERROR_RATE: f64 = 0.05;
fn summary<T: Copy>(rounds: &[Round<T>], get: fn(Reading<T>) -> f64, error_rate: f64) -> Value {
    let samples: Vec<_> = rounds.iter().map(|r| r.means(get)).collect();
    let timing = |value: fn([f64; 2]) -> f64| {
        Timing::of(
            &samples.iter().copied().map(value).collect::<Vec<_>>(),
            error_rate / 6.,
        )
    };
    let selected = timing(|[a, _]| a);
    let challenger = timing(|[_, b]| b);
    let delta = timing(|[a, b]| b - a);
    let order = match delta.interval {
        Some((lo, _)) if lo > 0. => "selected",
        Some((_, hi)) if hi < 0. => "challenger",
        _ => "unresolved",
    };
    json!({"selected":selected, "challenger":challenger,"challenger_minus_selected":delta,
           "faster":order, "selected_excess":selected.median/selected.median.min(challenger.median)-1.})
}

fn describe(
    candidate: &KernelCandidate<Entry>,
    output: &Path,
    role: &str,
) -> Result<Value, String> {
    let formed = candidate
        .kernel
        .formed()
        .expect("admitted executable is formed");
    let launches: Vec<_> = formed
        .prepared()
        .lowered_kernels()
        .iter()
        .enumerate()
        .map(|(index, code)| -> Result<Value, String> {
            let entry = &code.source.entries[0];
            // Retain exactly what was formed, before timing. The toolchain
            // may lower this further; a PTX instruction is no traffic counter.
            let (extension, payload): (&str, Cow<'_, [u8]>) = match formed.prepared().target() {
                BackendName::Cuda => ("ptx", Cow::Borrowed(code.source.text.as_bytes())),
                BackendName::Metal => ("metal", Cow::Borrowed(code.source.text.as_bytes())),
                BackendName::Vulkan => (
                    "spv",
                    Cow::Owned(
                        code.spirv_words
                            .as_ref()
                            .expect("Vulkan launches have SPIR-V")
                            .iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect(),
                    ),
                ),
                BackendName::Cpu => unreachable!("GPU measurement"),
            };
            let filename = format!("{role}-{index}.{extension}");
            std::fs::write(output.join(&filename), &payload).map_err(error)?;
            Ok(json!({
                "artifact": formed.launch_keys()[index].as_str(),
                "program_file": filename, "program_sha256": sha256_hex(&payload),
                "source_digest": code.source_digest,
                "symbol": entry.symbol,
                "group_size": entry.group_size,
                "constants": entry.constants,
                "required_subgroup_size": code.subgroup_mode.required_width(),
                "subgroup_mode": code.subgroup_mode,
                "dynamic_smem_bytes": code.dynamic_smem_bytes,
                "disable_fmad": code.disable_fmad,
                "require_safe_math": code.require_safe_math,
                "statistics": formed.launch_stats()[index],
            }))
        })
        .collect::<Result<_, _>>()?;
    // The rig schema uses JSON null for an unavailable prediction.
    // The accompanying error preserves why this execution has no price.
    let predicted_us = match &candidate.predicted_us {
        Ok(t) if t.is_finite() && *t >= 0. => json!(t),
        Ok(_) => return Err("invalid compiler prediction".into()),
        Err(_) => serde_json::Value::Null,
    };
    Ok(json!({
        "artifact": KernelIdentity::of(formed).as_str(),
        "dispatch_digest": candidate.dispatch_digest,
        "launches": launches,
        "predicted_us": predicted_us,
        "prediction_evidence": candidate.predicted_us.as_ref().map_err(ToString::to_string),
        "missing_rates": candidate.missing_rates,
        "plan": candidate.plan,
    }))
}

fn parse_shape(value: &str) -> Result<[usize; 4], String> {
    let shape: [usize; 4] = value
        .split('x')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .map_err(error)?
        .try_into()
        .map_err(|_| "expected MxGxKxN")?;
    let [m, g, k, n] = shape;
    if shape.contains(&0) || k % 32 != 0 || k > (1 << 24) / 49 {
        return Err("expected positive dimensions, K divisible by 32 with 49*K <= 2^24".into());
    }
    for dims in [[m, g, k], [g, n, k], [m, g, n]] {
        dims.into_iter()
            .try_fold(4usize, usize::checked_mul)
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or("tensor byte size overflow")?;
    }
    Ok(shape)
}

// Each round visits every shape once. A visit is (shape index, challenger first).
type Order = Vec<Vec<(usize, bool)>>;

fn block_order(raw: &str, count: usize) -> Result<Order, String> {
    let order: Order = serde_json::from_str(raw).map_err(error)?;
    if order.is_empty() {
        return Err("expected at least one paired block".into());
    }
    for visits in &order {
        let mut indices = visits.iter().map(|v| v.0).collect::<Vec<_>>();
        indices.sort_unstable();
        if indices.into_iter().ne(0..count) {
            return Err("each round must visit every shape exactly once".into());
        }
    }
    Ok(order)
}

struct Comparison<'a> {
    challenge: &'a KernelChallenge<Entry>,
    pair: [Trial<'a>; 2],
    expected: &'a [u8],
    rounds: Vec<Round>,
}

impl Comparison<'_> {
    fn measure(&mut self, first: bool) -> Result<(), String> {
        let round = Round::measure(usize::from(first), |i| self.pair[i].sample(self.challenge, i, self.expected))?;
        self.rounds.push(round);
        Ok(())
    }

    fn finish(self) -> Result<(Vec<Round>, [String; 2]), String> {
        let [a, b] = self.pair;
        Ok((
            self.rounds,
            [check(&a.out, self.expected)?, check(&b.out, self.expected)?],
        ))
    }
}

struct Fixture {
    challenge: KernelChallenge<Entry>,
    source: Tensor,
    weight: Tensor,
    x: Vec<u8>,
    w: Vec<u8>,
    expected: Vec<u8>,
    path: PathBuf,
    record: Value,
}

impl Fixture {
    fn form(
        options: &Options,
        charges: &Charges,
        build: &Value,
        index: usize,
        order: &Order,
        error_rate: f64,
    ) -> Result<Self, String> {
        let shape = options.shape[index];
        let [m, g, k, n] = shape;
        let output = if options.shape.len() == 1 {
            options.output.clone()
        } else {
            options.output.join(format!("{m}x{g}x{k}x{n}"))
        };
        std::fs::create_dir_all(&output).map_err(error)?;
        let device = charges.device();
        let spec = Spec {
            a: Element::f16(),
            w: Element::f16(),
            y: Element::f32(),
            has_weight_scale: false,
            has_weight_bound: false,
            precision: PrecisionContract::default(),
        };
        let [rows, groups, inner, columns] = shape.map(|x| x as u64);
        let dimensions = [("M", rows), ("G", groups), ("K", inner), ("N", columns)];
        let regime = [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill]
            .into_iter()
            .find(|r| {
                r.served_row_range()
                    .is_some_and(|range| range.contains(&rows))
            })
            .unwrap_or(RowRegime::General);
        let challenge = device
            .kernel_challenge::<Entry>(&spec, regime, &dimensions)
            .map_err(error)?;
        let [selected, challenger] = challenge.candidates();
        let mut rng = Shuffle::default();
        let x = operands(&mut rng, m * g * k);
        let w = operands(&mut rng, g * n * k);
        let expected = projection(shape, &x, &w);
        let x = encoded(&x);
        let w = encoded(&w);
        let order_bits: String = order
            .iter()
            .map(|round| {
                if round.iter().find(|v| v.0 == index).unwrap().1 {
                    '1'
                } else {
                    '0'
                }
            })
            .collect();
        let record = json!({
            "entry":options.entry, "backend":options.device, "shape":shape, "regime":format!("{regime:?}"),
            "operands":"F16 × F16 → F32", "precision":format!("{:?}",spec.precision),
            "source_sha256":sha256_hex(Entry::SOURCE_MODULE.as_bytes()),
            "input_sha256":sha256_hex(&x),"weight_sha256":sha256_hex(&w),
            "reference_sha256":sha256_hex(&expected),"problem_key":challenge.problem_key(),
            "build":build, "compiler":seismic::SEISMIC_COMPILER_BUILD_ID,
            "device":format!("{:?}",device.info()),"profile":device.hardware_profile(),
            "device_spec":format!("{:?}",device.device_spec()?),
            "selected":describe(selected, &output, "selected")?,
            "challenger":describe(challenger, &output, "challenger")?,
            "order_for_shared_rates": challenge.order_for_shared_rates(),
            "residency":"resident inputs, private output per candidate, untimed dispatch warmup and exact output readback before and after each device sample",
            "order":"See schedule.json. Each block runs first, second, second, first. Untraced host dispatch through completion followed by device replay",
            "order_bits":order_bits,"shape_index":index,
            "error_rate":error_rate, "independent_lower_bound_s":null,
        });
        let path = output.join("challenge.json");
        // Keep the original predictions and keys even if preflight fails.
        std::fs::write(&path, serde_json::to_vec_pretty(&record).map_err(error)?).map_err(error)?;
        let source =
            Tensor::from_host(charges, spec.a, &[rows, groups, inner], &x).map_err(error)?;
        let weight =
            Tensor::from_host(charges, spec.w, &[groups, columns, inner], &w).map_err(error)?;
        Ok(Self {
            challenge,
            source,
            weight,
            x,
            w,
            expected,
            path,
            record,
        })
    }

    fn check_inputs(&self) -> Result<(), String> {
        if self.source.read_to_host().map_err(error)? != self.x
            || self.weight.read_to_host().map_err(error)? != self.w
        {
            return Err("read-only inputs changed during the experiment".into());
        }
        Ok(())
    }

    fn prepare<'a>(
        &'a mut self,
        charges: &Charges,
        samples: usize,
    ) -> Result<Comparison<'a>, String> {
        let [selected, challenger] = self.challenge.candidates();
        let (source, weight) = (&self.source, &self.weight);
        let mut prepare = |candidate: &'a KernelCandidate<Entry>, role: &str| {
            Trial::prepare(
                charges,
                &candidate.kernel,
                source,
                weight,
                &self.expected,
                &mut self.record[role],
            )
            .map_err(|e| format!("{role}: {e}"))
        };
        let pair = [
            prepare(selected, "selected")?,
            prepare(challenger, "challenger")?,
        ];
        self.check_inputs()?;
        self.save()?;
        Ok(Comparison {
            challenge: &self.challenge,
            pair,
            expected: &self.expected,
            rounds: Vec::with_capacity(samples),
        })
    }

    fn save(&self) -> Result<(), String> {
        std::fs::write(
            &self.path,
            serde_json::to_vec_pretty(&self.record).map_err(error)?,
        )
        .map_err(error)
    }
}

pub(crate) fn run(options: Options) -> Result<(), String> {
    if options.entry != Entry::ENTRY_NAME {
        return Err(format!("no challenge fixture for {}", options.entry));
    }
    let count = options.shape.len();
    let order = block_order(&options.order, count)?;
    let mut distinct = options.shape.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != count {
        return Err("duplicate challenge shape".into());
    }
    let backend = crate::memory::backend(&options.device)?;
    if backend == BackendName::Cpu {
        return Err("a device timestamp challenge requires a GPU".into());
    }
    let device = Devices::discover(&[])
        .map_err(error)?
        .open_backend(backend)
        .map_err(error)?;
    let charges = Charges::tally(&device);
    let build: Value =
        serde_json::from_slice(&std::fs::read(&options.build_identity).map_err(error)?)
            .map_err(error)?;
    let error_rate = ERROR_RATE / count as f64;
    let schedule = json!({
        "seed":options.seed, "shapes":options.shape, "error_rate":ERROR_RATE,
        "rounds":order, "visit":["shape_index","challenger_first"]
    });
    std::fs::create_dir_all(&options.output).map_err(error)?;
    std::fs::write(
        options.output.join("schedule.json"),
        serde_json::to_vec_pretty(&schedule).map_err(error)?,
    )
    .map_err(error)?;
    let mut fixtures = (0..count)
        .map(|i| Fixture::form(&options, &charges, &build, i, &order, error_rate))
        .collect::<Result<Vec<_>, _>>()?;
    // No timed samples until every shape passes both paths for both plans.
    let mut comparisons = fixtures
        .iter_mut()
        .map(|f| f.prepare(&charges, order.len()))
        .collect::<Result<Vec<_>, _>>()?;
    for visits in order {
        for (index, first) in visits {
            comparisons[index].measure(first)?;
        }
    }
    let results = comparisons
        .into_iter()
        .map(Comparison::finish)
        .collect::<Result<Vec<_>, _>>()?;
    for (fixture, (rounds, [a, b])) in fixtures.iter_mut().zip(results) {
        fixture.record["selected"]["final_sha256"] = json!(a);
        fixture.record["challenger"]["final_sha256"] = json!(b);
        fixture.check_inputs()?;
        fixture.record["verified_output_elements"] = json!(fixture.expected.len() / 4);
        let first = rounds.first().ok_or("no observations")?;
        let mut scopes = [first.readings[0].observation.scope(), first.readings[1].observation.scope()];
        if first.first == 1 {
            scopes.swap(0, 1);
        }
        let observed = ReplayObservation::order(
            scopes, rounds.iter().map(|r| r.readings.map(|reading| reading.observation)),
            error_rate / 6.,
        )?;
        let order = match observed {
            Some(scope) if scope == scopes[0] => "selected",
            Some(scope) if scope == scopes[1] => "challenger",
            Some(_) => return Err("observation outside the paired workload".into()),
            None => "unresolved",
        };
        fixture.record["device_s"] = summary(&rounds, |r| r.device_s, error_rate);
        if fixture.record["device_s"]["faster"] != order {
            return Err("paired device summary disagrees with scoped observations".into());
        }
        fixture.record["operational_order"] = json!(order);
        fixture.record["host_s"] = summary(&rounds, |r| r.host_s, error_rate);
        fixture.record["rounds"] = json!(rounds);
        fixture.save()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_requires_complete_permutations() {
        let valid = "[[[1,true],[0,false]],[[0,true],[1,true]]]";
        assert_eq!(block_order(valid, 2).unwrap()[0], [(1, true), (0, false)]);
        for invalid in [
            "[]",
            "[[[0,true]]]",
            "[[[0,true],[0,false]]]",
            "[[[0,true],[2,false]]]",
        ] {
            assert!(block_order(invalid, 2).is_err());
        }
        use clap::Parser;
        let cli = crate::Cli::try_parse_from([
            "magnitude-harness",
            "challenge",
            "--device",
            "cuda",
            "--entry",
            "project_rows",
            "--shape",
            "128x2x512x256",
            "--shape",
            "256x2x256x256",
            "--order",
            valid,
            "--seed",
            "test",
            "--output",
            "out",
            "--build-identity",
            "build.json",
        ])
        .unwrap();
        let crate::Command::Challenge(settings) = cli.command else {
            unreachable!()
        };
        assert_eq!(settings.shape, [[128, 2, 512, 256], [256, 2, 256, 256]]);
        assert!(parse_shape("128x2x512").is_err());
        assert!(parse_shape("128x2x31x256").is_err());
    }

    #[test]
    fn grouped_reference_keeps_weight_banks_distinct() {
        let bytes = projection([2, 2, 2, 1], &[1, 2, 3, 4, 5, 6, 7, 8], &[3, 4, 5, 6]);
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()) * 64.)
            .collect();
        assert_eq!(values, [11., 39., 39., 83.]);
    }

    #[test]
    fn paired_blocks_remove_linear_drift_and_keep_unresolved_ties() {
        let rounds: Vec<_> = (0..15)
            .map(|i| {
                let mut tick = 0.;
                Round::measure(i % 2, |side| {
                    tick += 1.;
                    Ok(Reading {
                        device_s: tick + if side == 0 { 1. } else { 0. },
                        host_s: tick,
                        observation: (),
                    })
                })
                .unwrap()
            })
            .collect();
        let device = summary(&rounds, |r| r.device_s, ERROR_RATE);
        assert_eq!(device["faster"], "challenger");
        assert_eq!(device["challenger_minus_selected"]["median"], -1.);
        assert_eq!(
            summary(&rounds, |r| r.host_s, ERROR_RATE)["faster"],
            "unresolved"
        );
        assert_eq!(
            summary(&rounds[..1], |r| r.device_s, ERROR_RATE)["faster"],
            "unresolved"
        );
    }
}
