//! Reopen the same post-prompt numerical and token state used by the
//! steady-window retries. Never advance beyond the measured trajectory.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn restore(
    engine: &mut Engine,
    sequences: &mut Vec<Sequence>,
    checkpoints: &[Checkpoint],
) -> Result<(), String> {
    for sequence in sequences.drain(..) {
        engine.close(sequence)?;
    }
    for checkpoint in checkpoints {
        sequences.push(engine.open_from(checkpoint)?);
    }
    Ok(())
}

pub(super) struct Replay {
    checkpoints: Vec<Checkpoint>,
    measured: BTreeMap<usize, Sample>,
}

fn prefixes(steps: usize, requested: usize) -> impl Iterator<Item = usize> {
    (0..requested)
        .step_by(steps)
        .map(move |offset| steps.min(requested - offset))
}

impl Replay {
    // Use only instants already recorded by the primary trace. No fence,
    // submission counter read or checkpoint inside the measured window.
    pub(super) fn measured(
        checkpoints: Vec<Checkpoint>,
        time: &TimeOptions,
        host: &seismic::host_trace::HostTrace,
        submissions: &[seismic::TracedSubmission],
        phases: &[steps::HostPhases],
    ) -> Result<Self, String> {
        let mut measured = BTreeMap::new();
        for count in prefixes(time.steps, time.attribution_steps) {
            if let std::collections::btree_map::Entry::Vacant(entry) = measured.entry(count) {
                let ends = phases[..count].iter().map(|s| s.end).collect::<Vec<_>>();
                entry.insert(Sample::decode(host, submissions, &ends)?);
            }
        }
        Ok(Self {
            checkpoints,
            measured,
        })
    }

    pub(super) fn attribute(
        self,
        engine: &mut Engine,
        sequences: &mut Vec<Sequence>,
        time: &TimeOptions,
        mode: DecodeMode,
        make: &MakeStep,
        selected: &[u32],
    ) -> Result<Value, String> {
        if time.attribution_steps == 0 {
            return Ok(Value::Null);
        }
        let mut submissions = Vec::new();
        let mut runs = Vec::new();
        let mut reasons = BTreeSet::new();
        let mut different = false;
        let mut execution = None;
        for count in prefixes(time.steps, time.attribution_steps) {
            restore(engine, sequences, &self.checkpoints)?;
            // Sampling in both modes is greedy with empty shaping, no
            // penalties, mask or RNG stream. The checkpoint owns the last
            // selection, token history, target, head and any trailing pairs.
            let mut tokens = Vec::with_capacity((time.warm + count) * sequences.len());
            let mut record = |sequences: &[Sequence]| {
                tokens.extend(
                    sequences
                        .iter()
                        .map(|s| s.selected.map_or(u32::MAX, |token| token.0)),
                )
            };
            {
                let trace = traced(engine, TraceDetail::Submissions)?;
                let per_step = (!engine.lookahead).then_some(&trace);
                for _ in 0..time.warm {
                    decode_step(engine, mode, sequences, make, per_step)?;
                    record(sequences);
                }
                trace.collect().map_err(|e| e.to_string())?;
            }
            let trace = traced(engine, TraceDetail::Launches)?;
            let before = baseline(engine, time.timing)?;
            let capture = seismic::host_trace::start();
            let start = submissions.len();
            let mut ends = Vec::with_capacity(count);
            for _ in 0..count {
                let step = decode_step(engine, mode, sequences, make, Some(&trace))?;
                record(sequences);
                ends.push(step.end);
                submissions.extend(step.submissions);
            }
            let host = capture.finish();
            submissions.extend(trace.collect().map_err(|e| e.to_string())?);
            let receipt = completed(engine, before, count)?;
            let observed = Sample::decode(&host, &submissions[start..], &ends)?;
            let mut comparison =
                identity::compare(std::slice::from_ref(&self.measured[&count]), observed);
            let expected = &selected[..tokens.len()];
            let mut gaps = Vec::new();
            if tokens != expected {
                comparison["status"] = json!("different");
                gaps.push("warm or measured selections diverged");
            }
            if tokens.contains(&u32::MAX) {
                gaps.push("missing selection");
            }
            if mode == DecodeMode::TwoRow {
                gaps.push("intermediate two-row proposals unverified");
            }
            if !gaps.is_empty() {
                if comparison["status"] == "matched" {
                    comparison["status"] = json!("unverified");
                }
                comparison["reasons"]
                    .as_array_mut()
                    .unwrap()
                    .extend(gaps.into_iter().map(Value::from));
            }
            different |= comparison["status"] == "different";
            reasons.extend(
                comparison["reasons"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_owned()),
            );
            let digest = |tokens: &[u32]| {
                crate::digest::sha256_hex(
                    &tokens
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
            };
            let mut replay = json!({
                "first_step":0, "steps":count, "warm":time.warm,
                "selected_sha256":digest(&tokens),
                "measured_selected_sha256":digest(expected),
                "comparison":comparison,
            });
            if let Some(receipt) = receipt {
                if time.attribution_steps <= time.steps {
                    execution = Some(receipt);
                } else {
                    replay["execution"] = json!(receipt);
                }
            }
            runs.push(replay);
        }
        let mut report = attribution(&submissions, time.attribution_steps);
        report["scope"] = json!("replayed_decode_prefix");
        report["replay"] = Value::Array(runs);
        let status = if different {
            "different"
        } else if reasons.is_empty() {
            "matched"
        } else {
            "unverified"
        };
        report["comparison"] = json!({"status":status, "reasons":reasons});
        if let Some(receipt) = execution {
            report["execution"] = json!(receipt);
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_stays_inside_the_named_primary_prefix() {
        assert_eq!(prefixes(32, 3).collect::<Vec<_>>(), [3]);
        assert_eq!(prefixes(2, 5).collect::<Vec<_>>(), [2, 2, 1]);
        assert_eq!(prefixes(4, 8).collect::<Vec<_>>(), [4, 4]);
        assert_eq!(prefixes(4, 0).count(), 0);
    }
}
