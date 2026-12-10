//! A unit's stored record, as its two readers take it.
//!
//! A search's result ([`seismic::TuningResult`]) holds every candidate and
//! every measurement the search made: megabytes for one unit of a model
//! whose search measured thousands of candidates. A load serves the unit's
//! choice and holds that choice to the points it serves; it needs nothing
//! of the other candidates. So a record is stored as its [`StoredChoice`],
//! which every load decodes, and its evidence, the result itself, which is
//! decoded only where it is stated or chosen from again
//! ([`crate::kernel_cache`]): by a tuning trace, on the trace's own thread,
//! and by a load under a numerical requirement other than the one the
//! record was searched under. A load that is asked for no trace, under the
//! requirement its records were searched under, never reads the evidence.

use super::PointShape;
use crate::kernel_cache::StoredEvidence;
use seismic::{
    Configuration, CoverageCheck, NumericalRequirement, SearchStop, TuningDisposition,
    TuningMethod, TuningResult,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// What a load needs of a unit's record: the choice, what it was chosen
/// under, how its search stood, and what the evidence holds of the choice
/// itself. Derived from the result when the record is published
/// ([`StoredChoice::of`]) and stored beside it. A record is settled once the
/// optional work of the search that published it stopped; one published
/// before then ([`StoredChoice::provisional`]) is what a search that did not
/// end left behind, and no reader takes it for the unit's choice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct StoredChoice {
    /// The chosen configuration, for the load to prepare.
    pub overall: Configuration,
    pub disposition: TuningDisposition,
    /// What `overall` was chosen under: a load under another requirement
    /// chooses again from the evidence ([`seismic::reselect`]).
    pub requirement: NumericalRequirement,
    /// Whether the result's search reached its own end.
    pub stop: Option<SearchStop>,
    pub coverage: Option<CoverageCheck>,
    /// Configurations the result records as measured.
    pub measured: usize,
    pub excluded: usize,
    /// Configurations rejected during formation or by the requirement.
    pub rejections: usize,
    /// The first rejection's configuration and reason.
    pub first_rejection: Option<String>,
    pub chosen: ChosenEvidence,
    pub settled: bool,
    /// The search budget the record was searched within, in milliseconds:
    /// the record serves any load whose budget is no larger, since more time
    /// could have reached no further than the search did
    /// ([`Self::searched_within`]).
    pub budget_ms: u64,
    /// Whether any of the result's points carried serving demand. A record
    /// made without demand settles a unit no load ran: a load that serves
    /// the unit searches it, and one that does not reads it.
    pub demanded: bool,
}

/// What a unit's evidence holds of its chosen configuration: what a load
/// holds the choice to before it serves it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ChosenEvidence {
    /// The evidence records the chosen configuration as excluded.
    pub excluded: bool,
    /// The chosen configuration's measurement, when it was measured.
    pub measured: Option<MeasuredChoice>,
    /// The search served it: its default, or a promotion that was timed,
    /// confirmed and covered.
    pub promoted: bool,
}

/// The measurements of a chosen configuration against the unit's default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct MeasuredChoice {
    /// The first constraint of the record's requirement its measurements
    /// violate, if any.
    pub violation: Option<String>,
    /// The points it holds a measurement at.
    pub observed: Vec<String>,
}

impl ChosenEvidence {
    pub(crate) fn of(result: &TuningResult) -> Self {
        let chosen = || {
            result
                .configurations
                .iter()
                .filter(|record| record.configuration == result.overall)
        };
        Self {
            excluded: chosen().any(|record| matches!(record.outcome, seismic::Outcome::Excluded(_))),
            measured: chosen()
                .find(|record| matches!(record.outcome, seismic::Outcome::Measured { .. }))
                .map(|record| MeasuredChoice {
                    violation: result
                        .admitted(record)
                        .err()
                        .map(|violation| violation.to_string()),
                    observed: record
                        .observations
                        .iter()
                        .map(|observation| result.observations[*observation].point.clone())
                        .collect(),
                }),
            promoted: result.served.contains(&result.overall),
        }
    }

    /// A recorded canonical fallback is usable without evidence of its own,
    /// unless the canonical artifact itself was rejected.
    pub(crate) fn usable_fallback(&self) -> Result<(), String> {
        if self.excluded {
            return Err("canonical artifact was rejected; an unqualified fallback cannot override a fidelity failure".into());
        }
        Ok(())
    }

    /// A qualified choice was measured, was served by its search, holds a
    /// measurement against the validation reference at every one of `shapes`
    /// (unless it is the validation reference itself, which is exact against
    /// itself and carries no self-observations), and every one of its
    /// measurements is admitted by the requirement the record is served under.
    pub(crate) fn qualified_at(
        &self,
        shapes: &[PointShape],
        is_reference: bool,
    ) -> Result<(), String> {
        let measured = self
            .measured
            .as_ref()
            .ok_or_else(|| "selected configuration was not measured".to_owned())?;
        if !self.promoted {
            return Err("selected configuration was never promoted".into());
        }
        if let Some(violation) = &measured.violation {
            return Err(violation.clone());
        }
        if !is_reference {
            for shape in shapes {
                if !measured.observed.contains(&shape.label) {
                    return Err(format!(
                        "selected artifact has no measurement against the validation reference at {}",
                        shape.label
                    ));
                }
            }
        }
        Ok(())
    }
}

impl StoredChoice {
    /// The choice of `result`, as it stands under the requirement `result`
    /// states, of a search that ran within `budget`.
    pub(crate) fn of(result: &TuningResult, budget: std::time::Duration) -> Self {
        let measured = result
            .configurations
            .iter()
            .filter(|record| matches!(record.outcome, seismic::Outcome::Measured { .. }))
            .count();
        let first_rejection = result.rejections().next().map(|record| {
            let reason = match (&record.outcome, result.admitted(record)) {
                (seismic::Outcome::Excluded(exclusion), _) => format!("{exclusion:?}"),
                // A survey's record: measured and timed, and not admitted.
                (seismic::Outcome::Measured { .. }, Err(violation)) => violation.to_string(),
                (seismic::Outcome::Measured { .. }, Ok(())) => {
                    unreachable!("a rejection was not formed or is not admitted")
                }
            };
            format!("{:?}: {reason}", record.configuration.params)
        });
        Self {
            overall: result.overall.clone(),
            disposition: result.disposition.clone(),
            requirement: result.requirement.clone(),
            stop: match &result.method {
                TuningMethod::Search { complete, .. } => Some(if *complete {
                    SearchStop::Exhausted
                } else {
                    SearchStop::Expired
                }),
                TuningMethod::Survey { .. } | TuningMethod::Census => None,
            },
            coverage: result.coverage.clone(),
            measured,
            excluded: result.configurations.len() - measured,
            rejections: result.rejections().count(),
            first_rejection,
            chosen: ChosenEvidence::of(result),
            settled: true,
            budget_ms: u64::try_from(budget.as_millis()).unwrap_or(u64::MAX),
            demanded: result.points.iter().any(|point| point.weight > 0.),
        }
    }

    /// Whether the search that made the record reached as far as one within
    /// `budget` could: its end was neither its budget's nor the memory
    /// room's (it ran to its end, or was no search), or its budget was at
    /// least as large.
    pub(crate) fn searched_within(&self, budget: std::time::Duration) -> bool {
        reached_within(self.stop, self.budget_ms, budget)
    }

    /// The choice as a search publishes it before its optional work stops:
    /// a later search of the unit searches it again.
    pub(crate) fn provisional(self) -> Self {
        Self {
            settled: false,
            ..self
        }
    }

    /// The choice of a unit whose remaining pieces did not fit the memory
    /// room when its load's optional work stopped: that, not the budget,
    /// is what stopped its search. The evidence cannot say so (the refusal
    /// is the allocator's, and a unit still at its census has no search to
    /// state a stop for), so the choice is told.
    pub(crate) fn without_room(self) -> Self {
        Self {
            stop: Some(SearchStop::NoRoom),
            ..self
        }
    }

    /// Enforce the single terminal-choice contract shared by `Tuner::publish`
    /// (write path) and `Tuner::stored` (read path): the chosen specialization
    /// satisfies the entry's served contract, any fallback matches its declared
    /// canonical default or validation reference without being excluded, and
    /// any qualified candidate under serving demand carries matching numerical
    /// evidence at every served shape.
    pub(crate) fn validate_terminal(
        &self,
        entry: &'static str,
        shapes: &[PointShape],
        defaults: &seismic::NativeSpecialization,
        reference: &seismic::NativeSpecialization,
        stored_valid: impl FnOnce(&seismic::NativeSpecialization) -> bool,
    ) -> Result<(), String> {
        let chosen = self.overall.specialization();
        if !stored_valid(&chosen) {
            return Err(format!(
                "terminal tuning choice for {entry} fails its served contract; search cannot reopen"
            ));
        }
        match &self.disposition {
            TuningDisposition::CanonicalFallback { .. } => {
                if chosen != *defaults {
                    return Err(
                        "terminal fallback: choice is not the declared canonical default; search cannot reopen"
                            .into(),
                    );
                }
                self.chosen.usable_fallback()?;
            }
            TuningDisposition::ReferenceFallback { .. } => {
                if chosen != *reference {
                    return Err(
                        "terminal reference fallback: choice is not the declared validation reference; search cannot reopen"
                            .into(),
                    );
                }
                self.chosen.usable_fallback()?;
            }
            TuningDisposition::QualifiedCandidate => {
                if shapes.iter().any(|shape| shape.weight > 0.) {
                    self.chosen
                        .qualified_at(shapes, chosen == *reference)
                        .map_err(|detail| {
                            format!("terminal tuning choice for {entry} lacks matching numerical evidence: {detail}; search cannot reopen")
                        })?;
                }
            }
        }
        Ok(())
    }
}

/// The evidence of a unit's choice: every candidate and measurement of its
/// search. A search holds its own; a stored unit's is the bytes taken with
/// its choice, undecoded until something states it, or unread when neither
/// re-selection nor the observer needs it.
#[derive(Clone, Debug, PartialEq)]
pub enum Receipt {
    Held(Arc<TuningResult>),
    Stored(StoredEvidence),
    Unread,
}

impl Receipt {
    /// The evidence, read from the store if that is where it is.
    pub fn read(&self) -> Result<Arc<TuningResult>, String> {
        match self {
            Self::Held(result) => Ok(result.clone()),
            Self::Stored(evidence) => evidence.read().map(Arc::new),
            Self::Unread => Err("stored tuning evidence was not read".into()),
        }
    }
}

/// Whether a search that stopped as `stop`, within `searched_ms`, reached as
/// far as one within `budget` could: it did not stop at its budget, or its
/// budget was at least as large.
pub(crate) fn reached_within(stop: Option<SearchStop>, searched_ms: u64, budget: std::time::Duration) -> bool {
    match stop {
        // The room the search was given is the machine's moment, which the
        // key does not hold: a search with room searches the unit again.
        Some(SearchStop::NoRoom) => false,
        Some(SearchStop::Expired) => u128::from(searched_ms) >= budget.as_millis(),
        _ => true,
    }
}
