//! Identify a diagnostic separately from the primary window. Equal launch
//! counts alone cannot identify the executed program or the visited history.
use seismic::{TracedSubmission, host_trace::HostTrace};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Invocation {
    family: String,
    generation: u64,
    actual_rows: usize,
    dispatch_rows: usize,
    code_digest: [u8; 32],
    domains: Vec<[u8; 32]>,
    routes: String,
}

#[derive(Serialize)]
#[serde(tag = "scope", content = "digest", rename_all = "snake_case")]
enum LaunchStream {
    RepeatedUnit(String),
    VariableWindow(String),
    Unknown,
}

#[derive(Serialize)]
pub(super) struct Sample {
    units: usize,
    steps: usize,
    launches: usize,
    indirect: usize,
    stream: LaunchStream,
    step_launches: Vec<usize>,
    invocations: Vec<Invocation>,
}

impl Sample {
    pub(super) fn capture(
        trace: &HostTrace,
        submissions: &[TracedSubmission],
        units: usize,
        steps: usize,
    ) -> Result<Self, String> {
        Self::through(trace, submissions, units, steps, u64::MAX)
    }

    pub(super) fn decode(
        trace: &HostTrace,
        submissions: &[TracedSubmission],
        ends: &[f64],
    ) -> Result<Self, String> {
        let mut offset = 0;
        let mut counts = Vec::new();
        let mut boundary_known = true;
        let mut previous = f64::NEG_INFINITY;
        for &end in ends {
            let old = offset;
            while offset < submissions.len() && submissions[offset].committed <= end {
                boundary_known &= submissions[offset].encode_start > previous;
                offset += 1;
            }
            previous = end;
            counts.push(submissions[old..offset].iter().map(|s| s.dispatches).sum());
        }
        let end_ns =
            (ends.last().expect("a measured prefix") * 1e9).round() as u64 - trace.origin_ns;
        let mut sample = Self::through(
            trace,
            &submissions[..offset],
            ends.len(),
            ends.len(),
            end_ns,
        )?;
        if !boundary_known
            || submissions[offset..]
                .iter()
                .any(|s| s.encode_start <= previous)
        {
            sample.stream = LaunchStream::Unknown;
        }
        sample.step_launches = counts;
        Ok(sample)
    }

    fn through(
        trace: &HostTrace,
        submissions: &[TracedSubmission],
        units: usize,
        steps: usize,
        end_ns: u64,
    ) -> Result<Self, String> {
        let invocations = trace
            .events
            .iter()
            .filter(|event| {
                event.at_ns <= end_ns
                    && event.cache == "target_execution"
                    && event.outcome == "submit"
            })
            .map(|event| {
                serde_json::from_str(&event.reason)
                    .map_err(|error| format!("invalid decoder execution identity: {error}"))
            })
            .collect::<Result<_, _>>()?;
        let stream = match TracedSubmission::launch_digest(submissions, units) {
            Some(digest) => LaunchStream::RepeatedUnit(digest),
            None => match TracedSubmission::launch_digest(submissions, 1) {
                Some(digest) => LaunchStream::VariableWindow(digest),
                None => LaunchStream::Unknown,
            },
        };
        Ok(Self {
            units,
            steps,
            launches: submissions.iter().map(|s| s.dispatches).sum(),
            indirect: submissions.iter().map(|s| s.indirect_dispatches()).sum(),
            stream,
            step_launches: Vec::new(),
            invocations,
        })
    }
}

/// A prefill unit is a whole replayed sample. Decode units are individual
/// steps. Compare every sample and every repetition, never a convenient pair.
pub(super) fn compare(measured: &[Sample], diagnostic: Sample) -> Value {
    let mut different = BTreeSet::new();
    let mut missing = BTreeSet::new();
    if measured.is_empty() {
        missing.insert("no measured sample");
    }
    for sample in measured.iter().chain([&diagnostic]) {
        if sample.invocations.is_empty() || sample.invocations.len() != sample.steps {
            missing.insert("incomplete decoder identities");
        }
        if sample.indirect > 0 {
            missing.insert("indirect launch grid unresolved");
        }
        if sample.invocations.iter().any(|id| id.routes != "none") {
            missing.insert("expert routes unresolved");
        }
    }
    for sample in measured {
        let same_count = |a: usize, b: usize| {
            a as u128 * diagnostic.units as u128 == b as u128 * sample.units as u128
        };
        if sample.step_launches != diagnostic.step_launches {
            different.insert("launches per step");
        }
        if !same_count(sample.launches, diagnostic.launches) {
            different.insert("launch count");
        }
        use LaunchStream::*;
        match (&sample.stream, &diagnostic.stream) {
            (Unknown, _) | (_, Unknown) => {
                missing.insert("missing launch identity");
            }
            (VariableWindow(_), VariableWindow(_)) if sample.units != diagnostic.units => {
                missing.insert("variable launch sequences over different window lengths");
            }
            (RepeatedUnit(a), RepeatedUnit(b)) | (VariableWindow(a), VariableWindow(b))
                if a == b => {}
            _ => {
                different.insert("native kernels, order or launch geometry");
            }
        }
        if !same_count(sample.steps, diagnostic.steps) {
            different.insert("decoder steps per unit");
        }
        if sample.invocations.len() != sample.steps
            || diagnostic.invocations.len() != diagnostic.steps
        {
            continue;
        }
        // Require the same ordered invocations per unit even across windows
        // of different lengths (including a last step with a new history).
        for (a, b) in sample
            .invocations
            .iter()
            .chain(&diagnostic.invocations)
            .zip(diagnostic.invocations.iter().chain(&sample.invocations))
        {
            if a.family != b.family {
                different.insert("decoder family");
            }
            if a.generation != b.generation {
                different.insert("generation");
            }
            if a.actual_rows != b.actual_rows || a.dispatch_rows != b.dispatch_rows {
                different.insert("row shape");
            }
            if a.code_digest != b.code_digest {
                different.insert("selected code");
            }
            if a.domains != b.domains {
                different.insert("history or segment traversal");
            }
            if a.routes != b.routes {
                different.insert("routing mode");
            }
        }
    }
    let status = if !different.is_empty() {
        "different"
    } else if !missing.is_empty() {
        "unverified"
    } else {
        "matched"
    };
    json!({
        "status": status,
        "reasons": different.into_iter().chain(missing).collect::<Vec<_>>(),
        "digest_basis": "ordered native artifacts, manifests, launch indices, geometry and indirect flags excluding scalar data and graph scheduling",
        "measured": measured,
        "diagnostic": diagnostic,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(depths: &[u8]) -> Sample {
        Sample {
            units: depths.len(),
            steps: depths.len(),
            launches: 3 * depths.len(),
            indirect: 0,
            stream: LaunchStream::RepeatedUnit("native".into()),
            step_launches: Vec::new(),
            invocations: depths
                .iter()
                .map(|d| Invocation {
                    family: "decode".into(),
                    generation: 1,
                    code_digest: [2; 32],
                    actual_rows: 1,
                    dispatch_rows: 1,
                    domains: vec![[*d; 32]],
                    routes: "none".into(),
                })
                .collect(),
        }
    }

    #[test]
    fn decode_prefix_excludes_later_launches_and_history() {
        let events = sample(&[3, 4, 5])
            .invocations
            .into_iter()
            .enumerate()
            .map(|(i, invocation)| seismic::host_trace::Event {
                cache: "target_execution",
                outcome: "submit",
                thread: 1,
                at_ns: 100_000_000 + i as u64 * 1_000_000_000,
                reason: serde_json::to_string(&invocation).unwrap(),
            })
            .collect();
        let trace = HostTrace {
            origin_ns: 1_000_000_000,
            wall_ns: 3_000_000_000,
            spans: vec![],
            events,
        };
        let submissions = [1., 2., 3.].map(|start| TracedSubmission {
            sequence: Default::default(),
            dispatches: start as usize,
            graph_replays: 0,
            encode_start: start + 0.05,
            committed: start + 0.09,
            device: (start + 0.1, start + 0.2),
            launches: vec![],
            queue: vec![],
        });
        let prefix = Sample::decode(&trace, &submissions, &[2., 3.]).unwrap();
        assert_eq!(prefix.step_launches, [1, 2]);
        assert_eq!(prefix.launches, 3);
        assert_eq!(prefix.invocations.len(), 2);
        assert_eq!(prefix.invocations[1].domains, [[4; 32]]);
        let mut a = sample(&[1, 2]);
        let mut b = sample(&[1, 2]);
        a.step_launches = vec![1, 5];
        b.step_launches = vec![3, 3];
        assert_eq!(compare(&[a], b)["reasons"], json!(["launches per step"]));
    }

    #[test]
    fn attribution_compares_every_repetition_and_requires_route_evidence() {
        let measured = [sample(&[1, 1, 1])];
        assert_eq!(compare(&measured, sample(&[1]))["status"], "matched");
        let changed = compare(&measured, sample(&[1, 2]));
        assert_eq!(changed["status"], "different");
        assert_eq!(changed["reasons"], json!(["history or segment traversal"]));
        let mut other = sample(&[1]);
        other.stream = LaunchStream::RepeatedUnit("rival".into());
        assert_eq!(compare(&measured, other)["status"], "different");
        let mut mixed = sample(&[1, 1]);
        mixed.stream = LaunchStream::VariableWindow("mixed".into());
        assert_eq!(compare(&measured, mixed)["status"], "different");
        let mut unknown = sample(&[1]);
        unknown.invocations[0].routes = "unresolved".into();
        assert_eq!(compare(&[sample(&[1])], unknown)["status"], "different");
        let mut indirect = sample(&[1]);
        indirect.indirect = 1;
        assert_eq!(compare(&measured, indirect)["status"], "unverified");
    }
}
