//! Submission tracing for measurement. While a trace is active on a device,
//! every native submission on that device is recorded with its host encode
//! interval and, once complete, its device interval on the same host clock.
//! At launch detail each launch runs in its own timed unit (Metal encoder,
//! CUDA event pair, Vulkan timestamp pair, CPU pool job), so device time is attributed to
//! entries; that changes the device work and is for attribution runs only.

mod sequence;
pub use sequence::TraceSequence;
pub(crate) use sequence::Dispatch;
mod work;
pub use work::TracedWork;

use crate::api::device::DeviceInner;
use crate::backends::OpenedKind;
use crate::completion::{Committed, RouteSubmission};
use seismic_native_target::errors::ExecutionError;
use std::sync::{Arc, Mutex};

/// How much a trace records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceDetail {
    /// Production submissions, timed per submission.
    Submissions,
    /// Every launch in its own timed unit.
    Launches,
}

#[derive(Debug)]
pub enum TraceError {
    /// Another trace is already active on the device.
    AlreadyActive,
    Execution(ExecutionError),
    /// The traced work's issue failed after it committed a prefix.
    Issue(crate::api::CallError),
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyActive => formatter.write_str("a submission trace is already active"),
            Self::Execution(error) => write!(formatter, "{error}"),
            Self::Issue(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for TraceError {}

/// The host monotonic clock (seconds) every traced time is expressed in. On
/// macOS it is the time base of Metal's command-buffer GPU times.
pub fn host_seconds() -> f64 {
    #[cfg(target_os = "macos")]
    {
        seismic_metal::host_seconds()
    }
    #[cfg(not(target_os = "macos"))]
    {
        origin().elapsed().as_secs_f64()
    }
}

/// The instant [`host_seconds`] counts from.
#[cfg(not(target_os = "macos"))]
fn origin() -> std::time::Instant {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *ORIGIN.get_or_init(std::time::Instant::now)
}

/// `instant` on the [`host_seconds`] clock.
#[cfg(not(target_os = "macos"))]
pub(crate) fn host_seconds_at(instant: std::time::Instant) -> f64 {
    instant.saturating_duration_since(origin()).as_secs_f64()
}

/// Evaluated physical geometry of a traced launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TracedLaunchGeometry {
    pub workgroups: [u64; 3],
    /// First global workgroup of this physical dispatch.
    pub dispatch_base: [u32; 3],
    pub threads_per_workgroup: [u64; 3],
    pub shared_bytes: u64,
}

/// One launch of a traced submission.
#[derive(Clone, Debug)]
pub struct TracedLaunch {
    /// Entry name of the call the launch belongs to.
    pub entry: String,
    /// Exact native launch identity when issued by a formed call.
    pub artifact: Option<String>,
    /// Program in the same opening's qualification receipt. Its choice
    /// identifies the search decision and selected region.
    pub program: Option<usize>,
    /// Selected physical candidate, or authored for a native program.
    pub algorithm: Option<String>,
    /// For a device-resolved indirect grid, geometry is the admitted bound.
    pub indirect_envelope: bool,
    pub work: TracedWork,
    /// Index of the launch within its call (multi-launch entries).
    pub launch: usize,
    /// Zero-based occurrence of this launch within its call's repeat block.
    /// Nonrepeated launches have occurrence zero.
    pub occurrence: usize,
    /// Evaluated geometry; `None` when the launch condition is inactive.
    pub geometry: Option<TracedLaunchGeometry>,
    /// Device interval; `None` without launch timing or for an empty launch.
    pub device: Option<(f64, f64)>,
}

/// One completed traced submission. Times are [`host_seconds`].
#[derive(Clone, Debug)]
pub struct TracedSubmission {
    pub sequence: TraceSequence,
    /// Submitted kernel dispatches, including active graph nodes. Available
    /// even when the production trace records no per-launch samples.
    pub dispatches: usize,
    /// Logical graph replays begun in this submission. A Vulkan graph split
    /// across watchdog primaries counts once.
    pub graph_replays: usize,
    /// Host time when encoding began.
    pub encode_start: f64,
    /// Host time when the submission was committed to the device queue.
    pub committed: f64,
    /// Device execution interval.
    pub device: (f64, f64),
    /// Launches in order, populated at [`TraceDetail::Launches`]; empty at
    /// [`TraceDetail::Submissions`].
    pub launches: Vec<TracedLaunch>,
    /// The queue submissions the work was divided into, in order, on a
    /// backend that divides it at its timeline boundaries (Vulkan, whose
    /// parks and publications end queue submissions); empty on one that
    /// submits it whole (CPU, CUDA, Metal).
    pub queue: Vec<TracedQueueSubmission>,
}

/// One queue submission of a traced submission. Times are [`host_seconds`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TracedQueueSubmission {
    /// When it was handed to the queue (the instant before the submission
    /// call that took it): at its commit, or, where it was held behind a
    /// host gate (a park), when the gate's raising released it.
    pub handed: f64,
    /// When that submission call returned.
    pub taken: f64,
    /// Where it was handed to the queue waiting on a gate the host had not
    /// raised, when the host raised the last of them and why; `None` where
    /// its gates were raised (or it had none) as it was handed over.
    pub opened: Option<(f64, GateOpening)>,
    /// Device execution interval.
    pub device: (f64, f64),
}

pub use seismic_native_target::GateOpening;

enum PendingTarget {
    Route(Arc<RouteSubmission>),
    #[cfg(not(target_os = "macos"))]
    VulkanMeasured(Arc<seismic_vulkan::direct::DirectSubmission<seismic_vulkan::direct::Measured>>),
    #[cfg(not(target_os = "macos"))]
    VulkanTimed(Arc<seismic_vulkan::direct::DirectSubmission<seismic_vulkan::direct::Timed>>),
}

pub(crate) struct IssueCounts {
    pub(crate) sequence: TraceSequence,
    pub(crate) dispatches: usize,
    pub(crate) graph_replays: usize,
}

impl IssueCounts {
    pub(crate) fn direct(dispatches: usize, sequence: TraceSequence) -> Self {
        Self { dispatches, graph_replays: 0, sequence }
    }
}

struct Pending {
    counts: IssueCounts,
    target: PendingTarget,
    labels: Vec<TracedLaunch>,
    encode_start: f64,
    committed: f64,
}

enum Timeline {
    /// The batch records elapsed device time without synchronizing host clocks.
    Elapsed,
    /// Device intervals are already host times (CPU, and Metal at
    /// submission detail).
    Host,
    /// Metal at launch detail: the process's timestamp page pool.
    #[cfg(target_os = "macos")]
    Metal(&'static seismic_metal::LaunchTimestamps),
    Cuda(seismic_cuda::direct::TimelineAnchor),
    #[cfg(not(target_os = "macos"))]
    Vulkan(seismic_vulkan::direct::TimelineAnchor),
}

pub(crate) struct TraceSink {
    detail: TraceDetail,
    timeline: Timeline,
    pending: Mutex<Vec<Pending>>,
}

impl TraceSink {
    pub(crate) fn captures_sequence(&self) -> bool {
        !matches!(self.timeline, Timeline::Elapsed)
    }

    pub(crate) fn detail(&self) -> TraceDetail {
        self.detail
    }

    /// The timestamp pages of a Metal launch-detail trace.
    #[cfg(target_os = "macos")]
    pub(crate) fn metal_timestamps(&self) -> &'static seismic_metal::LaunchTimestamps {
        match self.timeline {
            Timeline::Metal(timestamps) => timestamps,
            _ => unreachable!("a Metal launch-detail trace always holds timestamp pages"),
        }
    }

    pub(crate) fn record(
        &self,
        route: Arc<RouteSubmission>,
        counts: IssueCounts,
        labels: Vec<TracedLaunch>,
        encode_start: f64,
        committed: f64,
    ) {
        self.pending
            .lock()
            .expect("trace sink lock is never poisoned")
            .push(Pending {
                target: PendingTarget::Route(route),
                counts,
                labels,
                encode_start,
                committed,
            });
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn record_vulkan_measured(
        &self,
        submission: Arc<seismic_vulkan::direct::DirectSubmission<seismic_vulkan::direct::Measured>>,
        counts: IssueCounts,
        labels: Vec<TracedLaunch>,
        encode_start: f64,
        committed: f64,
    ) {
        self.pending
            .lock()
            .expect("trace sink lock is never poisoned")
            .push(Pending {
                target: PendingTarget::VulkanMeasured(submission),
                counts,
                labels,
                encode_start,
                committed,
            });
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn record_vulkan_timed(
        &self,
        submission: Arc<seismic_vulkan::direct::DirectSubmission<seismic_vulkan::direct::Timed>>,
        counts: IssueCounts,
        labels: Vec<TracedLaunch>,
        encode_start: f64,
        committed: f64,
    ) {
        self.pending
            .lock()
            .expect("trace sink lock is never poisoned")
            .push(Pending {
                target: PendingTarget::VulkanTimed(submission),
                counts,
                labels,
                encode_start,
                committed,
            });
    }
}

/// Device execution time for one submitted batch. Each sample has a private
/// trace sink, so overlapping samples cannot record one another's work or
/// consume events from an active device-wide trace.
pub struct BatchTiming(Arc<TraceSink>);

impl BatchTiming {
    pub(crate) fn new() -> Self {
        Self(Arc::new(TraceSink {
            detail: TraceDetail::Submissions,
            timeline: Timeline::Elapsed,
            pending: Mutex::new(Vec::new()),
        }))
    }

    pub(crate) fn sink(&self) -> Arc<TraceSink> {
        Arc::clone(&self.0)
    }

    /// Resolve the submission timestamps after the batch completes. Empty
    /// batches have no measured interval and cannot produce a timing sample.
    pub fn device_seconds(self) -> Result<f64, crate::api::CallError> {
        use crate::api::CallError;
        let submissions = std::mem::take(
            &mut *self.0.pending.lock().expect("trace sink lock is never poisoned"),
        );
        if submissions.is_empty() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "no device submission to measure".into(),
            )));
        }
        submissions.into_iter().try_fold(0.0, |total, pending| {
            let elapsed = match pending.target {
                PendingTarget::Route(route) => {
                    route.finish()?;
                    route.committed().device_seconds()
                }
                #[cfg(not(target_os = "macos"))]
                PendingTarget::VulkanMeasured(submission) => {
                    submission.finish().map_err(CallError::Execution)?;
                    submission.device_seconds()
                }
                #[cfg(not(target_os = "macos"))]
                PendingTarget::VulkanTimed(submission) => {
                    submission.finish().map_err(CallError::Execution)?;
                    submission.device_seconds()
                }
            };
            Ok(total + elapsed.map_err(CallError::Execution)?)
        })
    }
}

/// An active trace. Dropping it stops recording.
pub struct SubmissionTrace {
    device: Arc<DeviceInner>,
    sink: Arc<TraceSink>,
}

impl SubmissionTrace {
    pub fn start(device: &Arc<DeviceInner>, detail: TraceDetail) -> Result<Self, TraceError> {
        if device.is_qualification() {
            return Err(TraceError::Execution(ExecutionError::SubmissionFailed(
                "numerical qualification does not authorize submission timing".into(),
            )));
        }
        let timeline = match &device.kind {
            OpenedKind::Cuda(opened) => Timeline::Cuda(
                seismic_cuda::direct::TimelineAnchor::record(opened.service(), host_seconds)
                    .map_err(TraceError::Execution)?,
            ),
            #[cfg(not(target_os = "macos"))]
            OpenedKind::Vulkan(opened) => Timeline::Vulkan(
                seismic_vulkan::direct::TimelineAnchor::record(opened.service(), host_seconds)
                    .map_err(TraceError::Execution)?,
            ),
            #[cfg(target_os = "macos")]
            OpenedKind::Metal(opened) if detail == TraceDetail::Launches => Timeline::Metal(
                seismic_metal::LaunchTimestamps::shared(opened.service())
                    .map_err(TraceError::Execution)?,
            ),
            _ => Timeline::Host,
        };
        let sink = Arc::new(TraceSink {
            detail,
            timeline,
            pending: Mutex::new(Vec::new()),
        });
        let mut active = device
            .trace
            .lock()
            .expect("trace slot lock is never poisoned");
        if active.is_some() {
            return Err(TraceError::AlreadyActive);
        }
        *active = Some(sink.clone());
        Ok(Self {
            device: device.clone(),
            sink,
        })
    }

    /// Wait for every submission recorded so far and return them in
    /// submission order, leaving the trace active and empty.
    pub fn collect(&self) -> Result<Vec<TracedSubmission>, TraceError> {
        let pending = std::mem::take(
            &mut *self
                .sink
                .pending
                .lock()
                .expect("trace sink lock is never poisoned"),
        );
        pending
            .into_iter()
            .map(|pending| self.resolve(pending))
            .collect()
    }

    fn resolve(&self, pending: Pending) -> Result<TracedSubmission, TraceError> {
        let execution = TraceError::Execution;
        let (device, intervals, queue) = match (&pending.target, &self.sink.timeline) {
            (PendingTarget::Route(route), timeline) => {
                let committed = match &**route {
                    RouteSubmission::Committed(committed) => committed,
                    RouteSubmission::Failed(failure) => {
                        return Err(TraceError::Issue(failure.outcome()))
                    }
                };
                match (committed, timeline) {
                    (
                        Committed::Cpu {
                            outcome,
                            interval,
                            launches,
                        },
                        _,
                    ) => {
                        outcome.clone().map_err(execution)?;
                        (*interval, launches.clone(), Vec::new())
                    }
                    #[cfg(target_os = "macos")]
                    (Committed::Metal(submission), _) => {
                        submission.finish().map_err(execution)?;
                        let queue = submission
                            .queue_submissions()
                            .map_err(execution)?
                            .into_iter()
                            .map(|(handed, taken, device)| TracedQueueSubmission {
                                handed,
                                taken,
                                opened: None,
                                device,
                            })
                            .collect();
                        (
                            submission.device_interval().map_err(execution)?,
                            submission.launch_intervals().map_err(execution)?,
                            queue,
                        )
                    }
                    (Committed::Cuda(submission), Timeline::Cuda(anchor)) => {
                        submission.finish().map_err(execution)?;
                        (
                            submission.device_interval(anchor).map_err(execution)?,
                            submission.launch_intervals(anchor).map_err(execution)?,
                            Vec::new(),
                        )
                    }
                    (Committed::Cuda(_), _) => {
                        unreachable!("a CUDA device trace always holds a CUDA timeline")
                    }
                    #[cfg(not(target_os = "macos"))]
                    (Committed::Vulkan(_), _) => {
                        unreachable!("Vulkan compute traces own their measured submission directly")
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            (PendingTarget::VulkanMeasured(submission), Timeline::Vulkan(anchor)) => {
                submission.finish().map_err(execution)?;
                let device = submission.device_interval(anchor).map_err(execution)?;
                let queue = submission
                    .handed()
                    .map(|(handed, taken)| {
                        vec![TracedQueueSubmission {
                            handed: host_seconds_at(handed),
                            taken: host_seconds_at(taken),
                            opened: submission
                                .opened()
                                .map(|(at, opening)| (host_seconds_at(at), opening)),
                            device,
                        }]
                    })
                    .unwrap_or_default();
                (device, None, queue)
            }
            #[cfg(not(target_os = "macos"))]
            (PendingTarget::VulkanTimed(submission), Timeline::Vulkan(anchor)) => {
                submission.finish().map_err(execution)?;
                let device = submission.device_interval(anchor).map_err(execution)?;
                let intervals = Some(submission.launch_intervals(anchor).map_err(execution)?);
                let queue = submission
                    .handed()
                    .map(|(handed, taken)| {
                        vec![TracedQueueSubmission {
                            handed: host_seconds_at(handed),
                            taken: host_seconds_at(taken),
                            opened: submission
                                .opened()
                                .map(|(at, opening)| (host_seconds_at(at), opening)),
                            device,
                        }]
                    })
                    .unwrap_or_default();
                (device, intervals, queue)
            }
            #[cfg(not(target_os = "macos"))]
            (PendingTarget::VulkanMeasured(_) | PendingTarget::VulkanTimed(_), _) => {
                unreachable!("a Vulkan device trace always holds a Vulkan timeline")
            }
        };
        if intervals
            .as_ref()
            .is_some_and(|intervals| intervals.len() != pending.labels.len())
        {
            return Err(TraceError::Execution(ExecutionError::SubmissionFailed(
                "timed submission launch count differs from its calls".into(),
            )));
        }
        let launches = pending
            .labels
            .into_iter()
            .enumerate()
            .map(|(index, mut launch)| {
                launch.device = intervals.as_ref().and_then(|intervals| intervals[index]);
                launch
            })
            .collect();
        Ok(TracedSubmission {
            sequence: pending.counts.sequence,
            dispatches: pending.counts.dispatches,
            graph_replays: pending.counts.graph_replays,
            encode_start: pending.encode_start,
            committed: pending.committed,
            device,
            launches,
            queue,
        })
    }
}

impl Drop for SubmissionTrace {
    fn drop(&mut self) {
        let mut active = self
            .device
            .trace
            .lock()
            .expect("trace slot lock is never poisoned");
        if active
            .as_ref()
            .is_some_and(|sink| Arc::ptr_eq(sink, &self.sink))
        {
            *active = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::CallError;
    use crate::completion::IssuedFailure;

    fn committed(interval: (f64, f64)) -> Committed {
        Committed::Cpu { outcome: Ok(()), interval, launches: None }
    }

    #[test]
    fn elapsed_time_is_local_to_each_batch_and_excludes_queue_gaps() {
        let first = BatchTiming::new();
        let other = BatchTiming::new();
        for (batch, interval) in [(&first, (2.0, 3.0)), (&other, (4.0, 9.0)), (&first, (11.0, 13.0))] {
            batch.sink().record(
                Arc::new(RouteSubmission::Committed(committed(interval))),
                IssueCounts::direct(1, TraceSequence::default()),
                Vec::new(),
                0.0,
                1.0,
            );
        }
        assert_eq!(first.device_seconds(), Ok(3.0));
        assert_eq!(other.device_seconds(), Ok(5.0));
        assert!(BatchTiming::new().device_seconds().is_err());
    }

    #[test]
    fn failed_issue_cannot_report_prefix_timing_as_a_valid_sample() {
        let batch = BatchTiming::new();
        let issue = CallError::Execution(ExecutionError::SubmissionFailed("issue error".into()));
        batch.sink().record(
            Arc::new(RouteSubmission::Failed(Box::new(IssuedFailure {
                submitted: committed((1.0, 2.0)),
                issue: issue.clone(),
            }))),
            IssueCounts::direct(1, TraceSequence::default()),
            Vec::new(),
            0.0,
            1.0,
        );
        assert_eq!(batch.device_seconds(), Err(issue));
    }
}
