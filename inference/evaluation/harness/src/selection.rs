//! Replay checks compare compiler outputs. A reference cannot override
//! target legality or precision, and any changed artifact invalidates a run.

use crate::tuning::{TRACE, Trace};
use magnitude_engine::{FormationRecord, FormationWork};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, path::Path};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
struct Selection {
    rank: usize,
    backend: seismic::BackendName,
    entry: String,
    bindings: String,
    precision: String,
    artifact: String,
}

impl Selection {
    fn name(&self) -> String {
        format!(
            "{} [{}] rank {} {}",
            self.entry, self.bindings, self.rank, self.artifact
        )
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Selections(BTreeSet<Selection>);

impl Selections {
    fn of<'a>(records: impl Iterator<Item = &'a FormationRecord>) -> Result<Self, String> {
        let mut selected = BTreeSet::new();
        for record in records {
            if record.work == FormationWork::Deferred {
                return Err(format!("rank {} preparation deferred", record.rank));
            }
            for kernel in &record.kernels {
                selected.insert(Selection {
                    rank: record.rank,
                    backend: record.backend,
                    entry: kernel.entry.clone(),
                    bindings: serde_json::to_string(&kernel.bindings).map_err(|e| e.to_string())?,
                    precision: kernel.precision.clone(),
                    artifact: kernel.artifact.clone(),
                });
            }
        }
        if selected.is_empty() {
            return Err("no compiler artifacts observed".into());
        }
        Ok(Self(selected))
    }

    /// A warm-up process may be omitted for a cached load. Compare the actual
    /// load set in either case, or the warm-up set for a prepare-only run.
    pub fn observed(trace: &Trace) -> Result<Self, String> {
        let has_load = trace.records.iter().any(|r| r.work == FormationWork::Load);
        Self::of(
            trace
                .records
                .iter()
                .filter(|r| !has_load || r.work == FormationWork::Load),
        )
    }

    pub fn select(path: &Path, number: usize, pattern: Option<&str>) -> Result<Self, String> {
        let path = if path.is_dir() {
            path.join(TRACE)
        } else {
            path.to_owned()
        };
        let trace = Trace::read(&path)?;
        let record = number
            .checked_sub(1)
            .and_then(|i| trace.records.get(i))
            .ok_or_else(|| format!("{} has no formation record {number}", path.display()))?;
        let mut selected = Self::of(std::iter::once(record))?;
        if let Some(pattern) = pattern {
            selected.0.retain(|unit| unit.name().contains(pattern));
            if selected.0.is_empty() {
                return Err(format!("no compiler artifact matches {pattern:?}"));
            }
        }
        Ok(selected)
    }

    pub fn verify(&self, actual: &Self, exact: bool) -> Result<(), String> {
        if self.0.is_empty() {
            return Err("empty artifact reference".into());
        }
        if let Some(missing) = self.0.difference(&actual.0).next() {
            return Err(format!(
                "expected compiler artifact absent: {}",
                missing.name()
            ));
        }
        if exact && let Some(extra) = actual.0.difference(&self.0).next() {
            return Err(format!("unrecorded compiler artifact: {}", extra.name()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_checks_actual_artifacts_and_precision() {
        let unit = Selection {
            rank: 0,
            backend: seismic::BackendName::Cpu,
            entry: "x".into(),
            bindings: "{}".into(),
            precision: "Exact".into(),
            artifact: "a".into(),
        };
        let reference = Selections(BTreeSet::from([unit.clone()]));
        let mut actual = Selections(BTreeSet::from([unit.clone()]));
        assert!(reference.verify(&actual, true).is_ok());
        actual.0.insert(Selection {
            artifact: "b".into(),
            ..unit.clone()
        });
        assert!(reference.verify(&actual, true).is_err());
        assert!(reference.verify(&actual, false).is_ok());
        let relaxed = Selections(BTreeSet::from([Selection {
            precision: "relaxed".into(),
            ..unit
        }]));
        assert!(reference.verify(&relaxed, false).is_err());
        assert!(Selections(BTreeSet::new()).verify(&actual, false).is_err());
    }
}
