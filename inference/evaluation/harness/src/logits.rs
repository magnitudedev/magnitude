//! `logits`: the engine's next-token distribution predicting every token of
//! every scored span, teacher-forced over the full rendered conversation
//! (contract "Logits output"). The row at position `p` is the distribution
//! the forward of `tokens[p]` returns, the prediction of `tokens[p + 1]`, so
//! a span `[start, end)` yields rows at positions `start - 1 ..= end - 2`.
//!
//! Each lane's tokens before those positions are prefilled in chunks of
//! at most `PREFILL_ROWS` rows, packed across the lanes decoded together;
//! each predicting position is then fed as a decode (or, with a verify width
//! above one, as rows of one verification forward).
//!
//! With a sample, only runs of a few predicting positions spread evenly over
//! each lane's are scored, the tokens between them prefilled: decode steps
//! from many depths of every lane at a fraction of the rows.

use crate::artifacts::Artifacts;
use crate::digest::sha256_hex;
use crate::engine::{self, Engine, EngineOptions, Load, PREFILL_ROWS, Sequence};
use crate::render::Rendered;
use magnitude_executor::TokenId;
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

/// Typed execution lineage receipt emitted alongside scored logits so
/// downstream fidelity gates (`mrig kl --yardstick-perturbed`) can verify
/// matched artifact, physics/ledger, and natural-routing provenance without
/// trusting unverified flags.
#[derive(Serialize)]
struct LineageReceipt {
    artifact_digest: String,
    ledger_digest: String,
    routing_mode: &'static str,
}

fn sha256_update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn build_standard_lineage(
    artifacts: &Artifacts,
    options: &EngineOptions,
    rendered_digest: &str,
    engine: &Engine,
    trace: &seismic::host_trace::HostTrace,
) -> LineageReceipt {
    let physics = engine.device().device_physics();
    let legality = physics.spec().legality_digest_bytes();

    let mut artifact = Sha256::new();
    sha256_update_len_prefixed(&mut artifact, b"magnitude.lineage.artifact.v1");
    sha256_update_len_prefixed(&mut artifact, seismic::SEISMIC_COMPILER_BUILD_ID.as_bytes());
    sha256_update_len_prefixed(&mut artifact, artifacts.model.as_bytes());
    sha256_update_len_prefixed(&mut artifact, rendered_digest.as_bytes());
    sha256_update_len_prefixed(&mut artifact, &legality);
    let mut seen_codes: Vec<[u8; 32]> = Vec::new();
    for event in &trace.events {
        if event.cache == "target_execution" && event.outcome == "submit" {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&event.reason) {
                if let Some(arr) = value.get("code_digest").and_then(|v| v.as_array()) {
                    if arr.len() == 32 {
                        let mut bytes = [0u8; 32];
                        if arr.iter().enumerate().all(|(i, v)| {
                            v.as_u64()
                                .and_then(|n| u8::try_from(n).ok())
                                .map(|b| bytes[i] = b)
                                .is_some()
                        }) && !seen_codes.contains(&bytes)
                        {
                            seen_codes.push(bytes);
                            artifact.update(bytes);
                        }
                    }
                }
            }
        }
    }
    let artifact_digest = format!("{:x}", artifact.finalize());

    let mut ledger = Sha256::new();
    sha256_update_len_prefixed(&mut ledger, b"magnitude.lineage.ledger.v1");
    sha256_update_len_prefixed(&mut ledger, &legality);
    let observations_bytes =
        serde_json::to_vec(&physics.observations()).expect("CalibrationRecord serializes");
    sha256_update_len_prefixed(&mut ledger, &observations_bytes);
    if let Some(codec) = options.kv_codec {
        sha256_update_len_prefixed(&mut ledger, format!("{codec:?}").as_bytes());
    }
    if let Some(profile) = &options.numerical_profile {
        sha256_update_len_prefixed(&mut ledger, format!("{profile:?}").as_bytes());
    }
    let ledger_digest = format!("{:x}", ledger.finalize());

    LineageReceipt {
        artifact_digest,
        ledger_digest,
        routing_mode: "natural",
    }
}

fn build_qualification_lineage(
    artifacts: &Artifacts,
    rendered_digest: &str,
    logits_sha256: &str,
    qualification: &serde_json::Value,
) -> LineageReceipt {
    let qual_bytes = serde_json::to_vec(qualification).expect("qualification receipt serializes");
    let mut artifact = Sha256::new();
    sha256_update_len_prefixed(&mut artifact, b"magnitude.lineage.qualification.v1");
    sha256_update_len_prefixed(&mut artifact, seismic::SEISMIC_COMPILER_BUILD_ID.as_bytes());
    sha256_update_len_prefixed(&mut artifact, artifacts.model.as_bytes());
    sha256_update_len_prefixed(&mut artifact, rendered_digest.as_bytes());
    sha256_update_len_prefixed(&mut artifact, logits_sha256.as_bytes());
    let artifact_digest = format!("{:x}", artifact.finalize());
    let ledger_digest = sha256_hex(&qual_bytes);
    LineageReceipt {
        artifact_digest,
        ledger_digest,
        routing_mode: "qualification",
    }
}

pub struct LogitsOptions {
    pub numerical_qualification: bool,
    /// Lanes decoded together.
    pub batch: usize,
    /// Scored rows per teacher-forced forward; above one they run as one
    /// verification forward.
    pub verify_width: usize,
    /// Passes over the lanes on the one load.
    pub passes: usize,
    /// Score only a sample of each lane's predicting positions.
    pub sample: Option<Sample>,
}

/// `windows` runs of `steps` predicting positions, spread evenly over a
/// lane's predicting positions.
#[derive(Clone, Copy)]
pub struct Sample {
    pub windows: usize,
    pub steps: usize,
}

/// One lane's walk through its tokens: its sequence, its tokens, the
/// positions it scores and where its rows go in the output.
struct Walk {
    sequence: Sequence,
    tokens: Vec<TokenId>,
    /// The ascending, disjoint, nonempty runs of predicting positions scored.
    scored: Vec<Range<usize>>,
    /// The first output row of this lane.
    base: usize,
}

/// The positions whose rows predict the tokens of `span`.
fn predicting(span: &Range<usize>) -> Range<usize> {
    span.start - 1..span.end - 1
}

/// The runs of predicting positions scored for scored spans `spans`: all of
/// them, or `sample`'s windows. The `i`th window starts at the `i`th of
/// `windows` evenly spaced indices into the positions and ends after `steps`
/// positions or at its span's end; with no more positions than the windows
/// would take, all are scored.
fn scored_rows(spans: &[Range<usize>], sample: Option<Sample>) -> Vec<Range<usize>> {
    let all = spans
        .iter()
        .map(predicting)
        .filter(|rows| !rows.is_empty())
        .collect::<Vec<_>>();
    let Some(Sample { windows, steps }) = sample else {
        return all;
    };
    let total = all.iter().map(ExactSizeIterator::len).sum::<usize>();
    if total <= windows * steps {
        return all;
    }
    // Consecutive starts lie at least `total / windows >= steps` positions apart.
    (0..windows)
        .map(|window| {
            let mut index = window * total / windows;
            let rows = all
                .iter()
                .find(|rows| {
                    let holds = index < rows.len();
                    if !holds {
                        index -= rows.len();
                    }
                    holds
                })
                .expect("an index below the total lies in a span");
            let start = rows.start + index;
            start..(start + steps).min(rows.end)
        })
        .collect()
}

impl Walk {
    /// Output row of position `position`.
    fn row(&self, position: usize) -> usize {
        let mut row = self.base;
        for rows in &self.scored {
            if rows.contains(&position) {
                return row + position - rows.start;
            }
            row += rows.len();
        }
        unreachable!("a predicting position lies before a scored run")
    }
}

/// Write `<stem>.f32` and `<stem>.json` for `rendered` (whose file digest is
/// `rendered_digest`). Returns the execution device's name.
pub fn run(
    artifacts: &Artifacts,
    options: &EngineOptions,
    logits: &LogitsOptions,
    rendered: &[Rendered],
    rendered_digest: &str,
    stem: &Path,
) -> Result<String, String> {
    let longest = rendered
        .iter()
        .map(|lane| lane.tokens.len())
        .max()
        .expect("a run renders at least one lane");
    let batch = logits.batch.min(rendered.len());
    let rows_per_step = batch * logits.verify_width;
    let load = Load {
        method: magnitude_engine::options::ModelMethod::Plain,
        proposals: None,
        context_tokens: longest + logits.verify_width,
        // Every lane of a batch holds its sequence until it is scored.
        sequences: std::num::NonZeroUsize::new(batch)
            .expect("a positive batch of a nonempty run"),
        decode_rows: rows_per_step,
        exported_logits_rows: rows_per_step.max(PREFILL_ROWS),
        lookahead: false,
        record_routes: false,
    };
    let mut rows = Vec::new();
    let mut scored = Vec::with_capacity(rendered.len());
    for lane in rendered {
        if lane
            .scored_spans
            .iter()
            .any(|span| span.start == 0 || span.end > lane.tokens.len())
        {
            return Err(format!(
                "{}: a scored span must follow its first token and lie within its tokens",
                lane.label()
            ));
        }
        let runs = scored_rows(&lane.scored_spans, logits.sample);
        let base = rows.len();
        for window in &runs {
            rows.extend(
                window.clone().map(
                    |position| json!({ "template": lane.template, "lane": lane.lane, "position": position }),
                ),
            );
        }
        scored.push((base, runs));
    }
    let mut metadata = json!({
        "producer": "harness",
        "model": artifacts.model,
        "rendered_digest": rendered_digest,
        "rows": rows,
        "sample": logits.sample.map(|Sample { windows, steps }| json!({ "windows": windows, "steps": steps })),
    });
    if logits.numerical_qualification {
        use sha2::{Digest, Sha256};
        if rows.is_empty() {
            return Err("numerical qualification requires scored rows".into());
        }
        let mut session = engine::qualification(artifacts, options, &load)?;
        let device = session.device_name().to_owned();
        let vocabulary = session.vocabulary();
        let data = stem.with_extension("f32");
        let mut file = File::options().create_new(true).read(true).write(true)
            .open(&data).map_err(|e| format!("{}: {e}", data.display()))?;
        for (group, chunk) in rendered.chunks(batch).enumerate() {
            let scores = &scored[group * batch..][..chunk.len()];
            let lanes = chunk.iter().zip(scores)
                .map(|(lane, (_, runs))| (lane.tokens.as_slice(), runs.as_slice()))
                .collect::<Vec<_>>();
            // Each lane must emit precisely its requested positions, once and in order.
            let mut expected = scores.iter().map(|(base, runs)| {
                (*base..).zip(runs.iter().cloned().flatten())
            }).collect::<Vec<_>>();
            session.score(&lanes, logits.verify_width, |lane, position, values| {
                let Some((row, predicted)) = expected.get_mut(lane).and_then(Iterator::next) else {
                    return Err("unexpected numerical logits row".into());
                };
                if predicted != position || values.len() != vocabulary {
                    return Err("numerical logits position or vocabulary mismatch".into());
                }
                let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
                file.seek(SeekFrom::Start((row * vocabulary * 4) as u64))
                    .and_then(|_| file.write_all(&bytes)).map_err(|e| e.to_string())
            })?;
            if expected.iter_mut().any(|rows| rows.next().is_some()) {
                return Err("missing numerical logits row".into());
            }
        }
        let qual_receipt = session.finish()?;
        metadata["qualification"] = qual_receipt.clone();
        metadata["vocabulary"] = json!(vocabulary);
        metadata["objective"] = json!("numerical_qualification");
        file.rewind().map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        std::io::copy(&mut file, &mut hash).map_err(|e| e.to_string())?;
        let logits_sha256 = format!("{:x}", hash.finalize());
        metadata["logits_sha256"] = json!(&logits_sha256);
        let lineage =
            build_qualification_lineage(artifacts, rendered_digest, &logits_sha256, &qual_receipt);
        metadata["lineage"] = serde_json::to_value(&lineage).expect("LineageReceipt serializes");
        metadata["artifact_digest"] = json!(lineage.artifact_digest);
        metadata["ledger_digest"] = json!(lineage.ledger_digest);
        metadata["routing_mode"] = json!(lineage.routing_mode);
        return write_header(stem, metadata, device);
    }
    let mut engine = Engine::open(artifacts, options, &load)?;
    let vocabulary = engine.vocabulary;
    let indices = (0..rendered.len()).collect::<Vec<_>>();
    let trace_capture = seismic::host_trace::start();
    let scoring = std::time::Instant::now();
    // Each pass over the lanes runs on the one load, in the state the last left its bank.
    for pass in 0..logits.passes {
        let data = match pass {
            0 => stem.with_extension("f32"),
            pass => stem.with_file_name(format!("{}-{pass}.f32", stem.file_name().expect("a logits stem names a file").to_string_lossy())),
        };
        let mut file = File::create(&data).map_err(|error| format!("{}: {error}", data.display()))?;
        file.set_len((rows.len() * vocabulary * 4) as u64)
            .map_err(|error| format!("{}: {error}", data.display()))?;
        for (group, chunk) in indices.chunks(batch).enumerate() {
            let mut walks = Vec::with_capacity(chunk.len());
            for &index in chunk {
                let sequence = engine.open_sequence()?;
                let tokens = engine::tokens(&rendered[index].tokens);
                // Every row is teacher-forced: the whole sequence is known,
                // as a prompt is when its request is admitted.
                engine.prefetch(&sequence, &tokens)?;
                let (base, runs) = &scored[index];
                walks.push(Walk {
                    sequence,
                    tokens,
                    scored: runs.clone(),
                    base: *base,
                });
            }
            score(
                &mut engine,
                &mut walks,
                logits.verify_width,
                vocabulary,
                &mut file,
            )?;
            for walk in walks {
                engine.close(walk.sequence)?;
            }
            eprintln!(
                "magnitude-harness: scored {} of {} lanes (batch {group})",
                (group * batch + chunk.len()).min(rendered.len()),
                rendered.len()
            );
        }
        file.flush()
            .map_err(|error| format!("{}: {error}", data.display()))?;
    }
    // What the rig's estimate reads: scored rows per second of the whole walk (its prefill between windows included).
    let throughput = scoring_record(rows.len() * logits.passes, scoring.elapsed().as_secs_f64());
    eprintln!("magnitude-harness: scored {throughput}");
    // A streamed load's decode misses: the fewest any streamed layer took
    // (none means some layer never read past its bank), all of them, and
    // those its CPU site served.
    let experts = engine.domain.expert_costs().map(|costs| {
        json!({
            "least_layer_misses": costs.layers.iter().map(|layer| layer.misses).min(),
            "misses": costs.layers.iter().map(|layer| layer.misses).sum::<u64>(),
            "sited": costs.layers.iter().map(|layer| layer.sited).sum::<u64>(),
        })
    });
    // What each stored table's steps read after they were queued: none of
    // host-known rows once their prefetch held them.
    let tables = engine
        .domain
        .stored_table_waits()?
        .into_iter()
        .map(|(block, waits)| {
            json!({
                "block": block,
                "known_steps": waits.known_steps,
                "known_waited": waits.known_waited,
                "known_rows": waits.known_rows,
                "selected_steps": waits.selected_steps,
                "selected_rows": waits.selected_rows,
            })
        })
        .collect::<Vec<_>>();
    if !tables.is_empty() {
        eprintln!("magnitude-harness: stored table reads after their steps were queued: {}", json!(tables));
    }
    let trace = trace_capture.finish();
    let lineage = build_standard_lineage(artifacts, options, rendered_digest, &engine, &trace);
    metadata["lineage"] = serde_json::to_value(&lineage).expect("LineageReceipt serializes");
    metadata["artifact_digest"] = json!(lineage.artifact_digest);
    metadata["ledger_digest"] = json!(lineage.ledger_digest);
    metadata["routing_mode"] = json!(lineage.routing_mode);
    metadata["vocabulary"] = json!(vocabulary);
    metadata["experts"] = json!(experts);
    metadata["scoring"] = throughput;
    metadata["stored_tables"] = json!(tables);
    write_header(stem, metadata, engine.device().info().name().to_owned())
}

fn write_header(stem: &Path, metadata: serde_json::Value, device: String) -> Result<String, String> {
    let path = stem.with_extension("json");
    std::fs::write(
        &path,
        serde_json::to_vec(&metadata).expect("logits metadata serializes"),
    )
    .map_err(|error| format!("writing {}: {error}", path.display()))?;
    Ok(device)
}

/// The scoring walk's throughput: the rows it scored (every pass's), its seconds and their quotient.
fn scoring_record(rows: usize, seconds: f64) -> serde_json::Value {
    json!({ "rows": rows, "seconds": seconds, "rows_per_second": rows as f64 / seconds })
}

/// Advance every walk through its predicting positions: a packed prefill
/// step while any walk has tokens to take before its next ones, otherwise
/// one teacher-forced step of every walk among them.
fn score(
    engine: &mut Engine,
    walks: &mut [Walk],
    width: usize,
    vocabulary: usize,
    file: &mut File,
) -> Result<(), String> {
    let lanes = walks.iter().map(|walk| (
        walk.sequence.request, walk.tokens.as_slice(), walk.scored.as_slice(),
    )).collect::<Vec<_>>();
    engine.score_logits(&lanes, width, |lane, position, logits| {
        let row = walks[lane].row(position);
        let bytes = logits.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
        file.seek(SeekFrom::Start((row * vocabulary * 4) as u64))
            .and_then(|_| file.write_all(&bytes))
            .map_err(|error| error.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_spreads_disjoint_windows_within_the_spans() {
        // Predicting positions 9..29 and 39..59: forty in all.
        let spans = [10..30, 40..60];
        let sample = |windows, steps| scored_rows(&spans, Some(Sample { windows, steps }));
        assert_eq!(scored_rows(&spans, None), [9..29, 39..59]);
        assert_eq!(sample(4, 3), [9..12, 19..22, 39..42, 49..52]);
        // A window starting near a span's end ends with it.
        assert_eq!(sample(3, 8), [9..17, 22..29, 45..53]);
        // No more positions than the windows would take: all of them.
        assert_eq!(sample(5, 8), [9..29, 39..59]);
    }

    #[test]
    fn a_scoring_walk_reports_its_rows_per_second() {
        let record = scoring_record(128, 64.0);
        assert_eq!(record["rows"], 128);
        assert_eq!(record["rows_per_second"], 2.0);
    }
}
