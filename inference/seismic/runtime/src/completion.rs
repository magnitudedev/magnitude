//! Physical completion of issued native work, independent of its encoding
//! and of the tensors it uses.

use crate::api::{CallError, CompletionOutcome};
use seismic_compiler::errors::ExecutionError;

/// Completion of submitted device work, as allocation fences observe it.
/// The work ends complete or faulted, the device running none of it any
/// more either way; a fault reaches its submitter and what reads what the
/// work wrote, while a release of what it used needs only its end.
pub(crate) trait DeviceCompletion: Send + Sync {
    /// Whether the work completed, without waiting: `Ok(false)` while it
    /// runs, its fault once it ended without completing.
    fn completed(&self) -> Result<bool, ExecutionError>;
    /// Block until the work ends: its fault where it did not complete.
    fn ended(&self) -> Result<(), ExecutionError>;
    /// Block until the work ends, to release what it used: a fault ends it
    /// as completion does, and reaches its submitter and whoever orders
    /// after it, so a release needs only the end.
    fn retire(&self) {
        match self.ended() {
            Ok(()) | Err(_) => {}
        }
    }
    /// The native work this is the completion of, which work of another
    /// native queue waits for on the device (`Allocation::queue_order`);
    /// none for other work.
    fn native(&self) -> Option<&RouteSubmission> {
        None
    }
}

/// Work one backend committed: what an encoder issues, whole or as the
/// prefix it committed before failing.
pub(crate) enum Committed {
    Cpu {
        outcome: Result<(), ExecutionError>,
        /// Execution interval on the [`crate::native::trace::host_seconds`] clock.
        interval: (f64, f64),
        /// Each launch's interval at launch detail (`cpu::run`), on the
        /// same clock.
        launches: Option<Vec<Option<(f64, f64)>>>,
    },
    #[cfg(target_os = "macos")]
    Metal(seismic_metal::DirectSubmission),
    Cuda(seismic_cuda::direct::DirectSubmission),
    #[cfg(not(target_os = "macos"))]
    Vulkan(crate::native::vulkan::VulkanSubmission),
}

impl DeviceCompletion for Committed {
    fn completed(&self) -> Result<bool, ExecutionError> {
        // Querying a backend submission calls into the device driver (e.g.
        // `cuEventQuery` on CUDA), which acquires the driver context mutex and
        // can deadlock if called inside a no-blocking-allocation scope (such as
        // `residency` or `expert-requests`) while a submitting thread holds the
        // driver mutex behind a spinning kernel.
        seismic_memory::assert_blocking_allocation_allowed("Committed::completed");
        match self {
            Self::Cpu { outcome, .. } => outcome.clone().map(|()| true),
            #[cfg(target_os = "macos")]
            Self::Metal(submission) => submission.completed(),
            Self::Cuda(submission) => submission.completed(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(submission) => submission.completed(),
        }
    }
    fn ended(&self) -> Result<(), ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("Committed::ended");
        match self {
            Self::Cpu { outcome, .. } => outcome.clone(),
            #[cfg(target_os = "macos")]
            Self::Metal(submission) => submission.finish(),
            Self::Cuda(submission) => submission.finish(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(submission) => submission.finish(),
        }
    }
}

impl Committed {
    /// Device execution time of the completed work.
    pub(crate) fn device_seconds(&self) -> Result<f64, ExecutionError> {
        match self {
            Self::Cpu { interval, .. } => Ok(interval.1 - interval.0),
            #[cfg(target_os = "macos")]
            Self::Metal(submission) => submission.device_seconds(),
            Self::Cuda(submission) => submission.device_seconds(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(submission) => submission.device_seconds(),
        }
    }

    /// Wait for every committed device operation to stop executing, proving
    /// GPU quiescence without failing on a transient capacity refusal of work
    /// that never ran on Vulkan (or an already-ended OOM command buffer on
    /// Metal).
    pub(crate) fn fenced(&self) -> Result<(), ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("Committed::fenced");
        match self {
            Self::Cpu { outcome, .. } => outcome.clone(),
            #[cfg(target_os = "macos")]
            Self::Metal(submission) => match submission.finish() {
                Ok(()) | Err(ExecutionError::DeviceRefused { .. }) => Ok(()),
                Err(err) => Err(err),
            },
            Self::Cuda(submission) => submission.finish(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(submission) => submission.ended(),
        }
    }

    /// Wait for the committed work to end and classify both its outcome and
    /// whether all committed device work is proven drained (quiesced).
    pub(crate) fn finish_outcome(&self) -> CompletionOutcome {
        match self.ended() {
            Ok(()) => CompletionOutcome::Completed,
            Err(err) => {
                // On Vulkan (`Device::wait`) and Metal (`DirectSubmission::finish`),
                // `ExecutionError::DeviceRefused` is returned ONLY after all prior
                // handed-over / committed GPU commands have completely finished
                // executing (`ended()` returned `Ok(())`). On CPU, execution is
                // synchronous. On CUDA, `cuEventSynchronize` failing never proves
                // the stream drained.
                let drained = match self {
                    Self::Cpu { .. } => !err.is_device_lost() && err.capacity_refusal().is_some(),
                    #[cfg(target_os = "macos")]
                    Self::Metal(_) => matches!(err, ExecutionError::DeviceRefused { .. }),
                    #[cfg(not(target_os = "macos"))]
                    Self::Vulkan(_) => matches!(err, ExecutionError::DeviceRefused { .. }),
                    Self::Cuda(_) => false,
                };
                if drained {
                    CompletionOutcome::DrainedWithError(CallError::Execution(err))
                } else {
                    CompletionOutcome::Undrained(CallError::Execution(err))
                }
            }
        }
    }
}

/// Issuing stopped after a prefix was committed: the prefix runs on as the
/// submission's work, and its outcome reports the issue. Only this
/// exceptional outcome owns the allocation.
pub(crate) struct IssuedFailure {
    pub(crate) submitted: Committed,
    pub(crate) issue: CallError,
}

impl IssuedFailure {
    /// Wait for the committed prefix to drain and classify both the issue
    /// error and whether GPU quiescence was proven.
    pub(crate) fn outcome_with_drain(&self) -> CompletionOutcome {
        match self.submitted.fenced() {
            Ok(()) => {
                if self.issue.is_device_lost()
                    || matches!(
                        self.issue,
                        CallError::Unfenced { .. }
                            | CallError::Execution(ExecutionError::IssueAndCompletionFailed { .. })
                    )
                {
                    CompletionOutcome::Undrained(self.issue.clone())
                } else {
                    CompletionOutcome::DrainedWithError(self.issue.clone())
                }
            }
            Err(fence) => CompletionOutcome::Undrained(CallError::Unfenced {
                issue: Box::new(self.issue.clone()),
                fence,
            }),
        }
    }

    pub(crate) fn outcome(&self) -> CallError {
        match self.outcome_with_drain() {
            CompletionOutcome::DrainedWithError(error) | CompletionOutcome::Undrained(error) => {
                error
            }
            CompletionOutcome::Completed => {
                unreachable!("an issued failure always reports an error")
            }
        }
    }
}

/// One unit of issued native work: committed whole, or a committed prefix
/// whose issue failed.
pub(crate) enum RouteSubmission {
    Committed(Committed),
    Failed(Box<IssuedFailure>),
}

impl RouteSubmission {
    pub(crate) fn committed(&self) -> &Committed {
        match self {
            Self::Committed(committed) => committed,
            Self::Failed(failure) => &failure.submitted,
        }
    }

    /// Wait for completion and report both the outcome and whether all
    /// committed device work is proven drained (quiesced).
    pub(crate) fn finish_outcome(&self) -> CompletionOutcome {
        match self {
            Self::Committed(committed) => committed.finish_outcome(),
            Self::Failed(failure) => failure.outcome_with_drain(),
        }
    }

    /// Wait for completion and report the work's outcome: a failed issue's
    /// error once its committed prefix has completed.
    pub(crate) fn finish(&self) -> Result<(), CallError> {
        self.finish_outcome().into_result()
    }
}

impl DeviceCompletion for RouteSubmission {
    fn completed(&self) -> Result<bool, ExecutionError> {
        self.committed().completed()
    }
    fn ended(&self) -> Result<(), ExecutionError> {
        self.committed().ended()
    }
    fn native(&self) -> Option<&RouteSubmission> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_compiler::errors::RefusalReading;

    fn cpu_committed(outcome: Result<(), ExecutionError>) -> Committed {
        Committed::Cpu {
            outcome,
            interval: (0.0, 0.0),
            launches: None,
        }
    }

    #[test]
    fn issued_failure_with_clean_prefix_drain_and_capacity_refusal_is_drained() {
        let issue = CallError::Execution(ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Host,
        });
        let failure = IssuedFailure {
            submitted: cpu_committed(Ok(())),
            issue: issue.clone(),
        };
        assert_eq!(
            failure.outcome_with_drain(),
            CompletionOutcome::DrainedWithError(issue.clone())
        );
        assert!(failure.outcome_with_drain().is_drained());
        assert_eq!(failure.outcome(), issue);
    }

    #[test]
    fn issued_failure_with_fence_error_or_device_lost_is_undrained() {
        let issue = CallError::Execution(ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Host,
        });
        let fence_err = ExecutionError::DeviceLost("device gone".into());
        let unfenced = IssuedFailure {
            submitted: cpu_committed(Err(fence_err.clone())),
            issue: issue.clone(),
        };
        assert_eq!(
            unfenced.outcome_with_drain(),
            CompletionOutcome::Undrained(CallError::Unfenced {
                issue: Box::new(issue),
                fence: fence_err,
            })
        );
        assert!(!unfenced.outcome_with_drain().is_drained());

        let lost = CallError::Execution(ExecutionError::DeviceLost("lost".into()));
        let lost_issue = IssuedFailure {
            submitted: cpu_committed(Ok(())),
            issue: lost.clone(),
        };
        assert_eq!(
            lost_issue.outcome_with_drain(),
            CompletionOutcome::Undrained(lost)
        );
        assert!(!lost_issue.outcome_with_drain().is_drained());
    }
}
