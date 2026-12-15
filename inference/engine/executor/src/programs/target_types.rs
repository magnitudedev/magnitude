//! Shared target execution output, submission chunking, and flight types.

use std::sync::Arc;
use std::time::Instant;

use crate::GraphOutputTensor;
use crate::stored_table::StoredTable;

/// Exponentially growing command-buffer submission chunk schedule.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubmissionChunks {
    limit: usize,
    max_limit: usize,
}

impl SubmissionChunks {
    /// Maximum runs batched into a single decode queue submission.
    const DECODE_MAX_LIMIT: usize = 32;
    /// Maximum runs batched into a single prefill queue submission.
    const PREFILL_MAX_LIMIT: usize = 4;

    pub(crate) const fn new() -> Self {
        Self {
            limit: 4,
            max_limit: Self::DECODE_MAX_LIMIT,
        }
    }

    pub(crate) const fn prefill() -> Self {
        Self {
            limit: 4,
            max_limit: Self::PREFILL_MAX_LIMIT,
        }
    }

    pub(crate) const fn decode_unparked() -> Self {
        Self {
            limit: usize::MAX,
            max_limit: usize::MAX,
        }
    }

    const fn limit(self) -> usize {
        self.limit
    }

    fn advance(&mut self) {
        self.limit = self.limit.saturating_mul(2).min(self.max_limit);
    }

    fn count_with(mut schedule: Self, mut runs: usize) -> usize {
        let mut chunks = 0;
        while runs > 0 {
            chunks += 1;
            runs = runs.saturating_sub(schedule.limit());
            schedule.advance();
        }
        chunks
    }

    /// Number of queue submissions required for `runs` decode runs.
    pub(crate) fn count(runs: usize) -> usize {
        Self::count_with(Self::new(), runs)
    }

    /// Number of queue submissions required for `runs` prefill runs.
    pub(crate) fn count_prefill(runs: usize) -> usize {
        Self::count_with(Self::prefill(), runs)
    }

    /// Number of queue submissions required for `runs` unparked dense decode runs.
    pub(crate) fn count_decode_unparked(runs: usize) -> usize {
        Self::count_with(Self::decode_unparked(), runs)
    }
}

/// A run's read of a stored table: the table and the step it queued there.
#[derive(Clone)]
pub struct StoredRead {
    table: Arc<StoredTable>,
    value: u64,
}

impl StoredRead {
    /// A read of `table`'s step `value`.
    pub fn new(table: Arc<StoredTable>, value: u64) -> Self {
        Self { table, value }
    }
}

pub struct TargetReadoutGraphResult {
    pub features: GraphOutputTensor,
    pub logits: Option<GraphOutputTensor>,
    pub selected: Option<GraphOutputTensor>,
    /// The token rows each selection was made on. Host input exports
    /// `[rows] Option<Index<V>>` directly. Device input keeps the original
    /// selection lease and its separate token column.
    pub token_rows: Option<GraphOutputTensor>,
    /// The batch row the readout's window starts at (`RowWindow`): batch
    /// row `r` is row `r - window` of `token_rows`.
    pub window: usize,
    /// Indices into the feature output rows, in projected logits order.
    pub projected_output_rows: Vec<usize>,
}

/// Host instants at which a step's first and last command buffers were
/// committed to the device queue.
#[derive(Clone, Copy, Debug)]
pub struct CommitSpan {
    pub first: Instant,
    pub last: Instant,
}

/// A target step's readout and the commit span of its device work.
pub struct TargetOutput {
    pub boundary: Option<crate::FeatureRef>,
    pub readout: Option<TargetReadoutGraphResult>,
    pub commits: CommitSpan,
    /// The step's reads of stored tables (`StoredTable`).
    pub stored_reads: Vec<StoredRead>,
    /// The step of a streamed load's expert bank, until it completes.
    pub(crate) expert_step: Option<crate::experts::ExpertStep>,
    /// Device buffers/slots retained until the step's GPU completions finish.
    #[allow(dead_code)]
    pub(crate) retained: Vec<Box<dyn std::any::Any + Send>>,
    /// True if submitting this step built or waited on a cold graph family
    /// preparation, so latency-sensitive callers can distinguish cold-prep
    /// submissions from steady-state decode steps.
    pub(crate) cold_prep: bool,
}

impl TargetOutput {
    /// Whether this submission built or waited on a cold graph family build.
    pub fn cold_prep(&self) -> bool {
        self.cold_prep
    }
}

/// A target step's output once the step completed (or will never be used,
/// an orphan's): its reads and its expert bank's step completed
/// ([`TargetOutput::complete`]).
pub(crate) struct CompletedTargetOutput {
    pub boundary: Option<crate::FeatureRef>,
    pub readout: Option<TargetReadoutGraphResult>,
    pub commits: CommitSpan,
    /// Per batch slot, why the weights its rows named could not be read:
    /// that slot's outputs are not to be used.
    pub failures: Vec<Option<crate::WeightReadError>>,
    /// How the step's expert bank's step ended.
    pub(crate) experts: ExpertStepEnd,
    /// The expert bank's step it ran in, of a streamed load: what the
    /// interest ledger knows its passes by (`ElasticBank::decided`).
    pub(crate) expert_step: Option<crate::experts::Step>,
}

/// How a step's expert bank's step ended.
#[derive(Clone, Debug)]
pub(crate) enum ExpertStepEnd {
    /// It ran; the experts it could not read fail their slots
    /// ([`CompletedTargetOutput::failures`]).
    Ran,
    /// A late beat of the load's pulse interrupted it: the step's outputs
    /// are not to be used, and it is re-run from its accepted state.
    Interrupted(String),
}

impl TargetOutput {
    pub(crate) fn complete(
        mut self,
        batch: &magnitude_batching::ValidatedTargetBatch,
        recorded: Option<crate::experts::Recording>,
        timing: crate::experts::StepTiming,
    ) -> Result<CompletedTargetOutput, crate::InvariantError> {
        let step = self.expert_step.take().map(|step| match recorded {
            Some(recording) => step.recorded(recording),
            None => step,
        });
        let expert_step = step.as_ref().map(crate::experts::ExpertStep::sequence);
        let (experts, unread) = match step.map(|step| step.complete_with(timing)) {
            None | Some(Ok(())) => (ExpertStepEnd::Ran, None),
            Some(Err(
                crate::experts::StepFailure::Read { rows, reason }
                | crate::experts::StepFailure::Site { rows, reason },
            )) => (
                ExpertStepEnd::Ran,
                Some((rows, crate::WeightReadError { detail: reason })),
            ),
            Some(Err(crate::experts::StepFailure::Interrupted(reason))) => {
                (ExpertStepEnd::Interrupted(reason), None)
            }
            Some(Err(failure @ crate::experts::StepFailure::Watcher(_))) => {
                return Err(crate::InvariantError {
                    context: "expert bank",
                    detail: failure.to_string(),
                });
            }
        };
        let failures = (0..batch.actual_slots())
            .map(|slot| {
                let rows = batch
                    .slot(slot)
                    .ok_or_else(|| crate::InvariantError {
                        context: "target output",
                        detail: "a completed target slot has no batch segment".into(),
                    })?
                    .span();
                let table = self.stored_reads.iter().find_map(|read| {
                    read.table
                        .failure(read.value)
                        .filter(|failure| failure.fails(slot))
                        .map(|failure| crate::WeightReadError {
                            detail: failure.error,
                        })
                });
                Ok(table.or_else(|| {
                    unread
                        .as_ref()
                        .and_then(|(failed, error)| failed.fails(rows).then(|| error.clone()))
                }))
            })
            .collect::<Result<Vec<_>, crate::InvariantError>>()?;
        for read in &self.stored_reads {
            read.table.retire(read.value);
        }
        let boundary = self.boundary.take();
        let readout = self.readout.take();
        let commits = self.commits;
        Ok(CompletedTargetOutput {
            boundary,
            readout,
            commits,
            failures,
            experts,
            expert_step,
        })
    }
}
