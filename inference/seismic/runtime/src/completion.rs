//! Physical completion of issued native work, independent of its encoding
//! and of the tensors it uses.

use crate::api::CallError;
use seismic_native_target::errors::ExecutionError;

/// A signal already handed to a Vulkan queue. A side-queue wait owns its
/// semaphore until the waiting submission retires; a compute semaphore is
/// retained by the opened device itself.
#[cfg(not(target_os = "macos"))]
pub(crate) type VulkanWait = (
    seismic_vulkan::vk::Semaphore,
    u64,
    Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
);

/// Completion of submitted device work, as allocation fences observe it.
/// The target distinguishes a terminal fault from a lost observation.
/// Writers must report either to their readers. Lifetime owners need
/// only the end, which a lost observation cannot establish.
pub(crate) trait DeviceCompletion: Send + Sync {
    /// Poll the execution outcome, reporting observation failures as unfenced.
    fn completed(&self) -> Result<bool, ExecutionError>;
    /// Wait for the execution outcome or an unfenced observation failure.
    fn ended(&self) -> Result<(), ExecutionError>;
    /// Poll physical retirement independently of numerical success.
    fn retired(&self) -> Result<bool, ExecutionError> {
        match self.completed() {
            Err(error) if !error.is_unfenced() => Ok(true),
            status => status,
        }
    }
    /// Wait for physical retirement independently of numerical success.
    fn retire(&self) -> Result<(), ExecutionError> {
        match self.ended() {
            Err(error) if !error.is_unfenced() => Ok(()),
            status => status,
        }
    }
    /// The native work this is the completion of, which work of another
    /// native queue waits for on the device (`Allocation::queue_order`);
    /// none for other work.
    fn native(&self) -> Option<&RouteSubmission> {
        None
    }

    /// An unsignalled host gate must not turn into a device-side wait.
    #[cfg(not(target_os = "macos"))]
    fn ready_vulkan_wait(&self) -> Option<VulkanWait> {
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
    #[cfg(not(target_os = "macos"))]
    fn ready_vulkan_wait(&self) -> Option<VulkanWait> {
        match self {
            Self::Vulkan(submission) => submission.ready_timeline_wait(),
            _ => None,
        }
    }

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

#[cfg(test)]
#[test]
fn physical_retirement_preserves_observation_loss() {
    let known = ExecutionError::SubmissionFailed("terminal fault".into());
    let unknown = ExecutionError::SynchronizationFailed("context entry failed".into()).unfenced();
    for error in [known, unknown] {
        let submission = Committed::Cpu { outcome: Err(error.clone()), interval: (0.0, 0.0), launches: None };
        assert_eq!(submission.completed(), Err(error.clone()));
        assert_eq!(submission.ended(), Err(error.clone()));
        if error.is_unfenced() {
            assert_eq!(submission.retired(), Err(error.clone()));
            assert_eq!(submission.retire(), Err(error));
        } else {
            assert_eq!(submission.retired(), Ok(true));
            assert_eq!(submission.retire(), Ok(()));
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
}

/// Issuing stopped after a prefix was committed: the prefix runs on as the
/// submission's work, and its outcome reports the issue. Only this
/// exceptional outcome owns the allocation.
pub(crate) struct IssuedFailure {
    pub(crate) submitted: Committed,
    pub(crate) issue: CallError,
}

impl IssuedFailure {
    pub(crate) fn outcome(&self) -> CallError {
        match self.submitted.ended() {
            Ok(()) => self.issue.clone(),
            Err(completion) => self.issue.clone().with_completion(completion),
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

    /// Wait for completion and report the work's outcome: a failed issue's
    /// error once its committed prefix has completed.
    pub(crate) fn finish(&self) -> Result<(), CallError> {
        match self {
            Self::Committed(committed) => committed.ended().map_err(CallError::Execution),
            Self::Failed(failure) => Err(failure.outcome()),
        }
    }
}

impl DeviceCompletion for RouteSubmission {
    #[cfg(not(target_os = "macos"))]
    fn ready_vulkan_wait(&self) -> Option<VulkanWait> {
        self.committed().ready_vulkan_wait()
    }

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
