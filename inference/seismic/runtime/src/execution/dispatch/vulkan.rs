//! One queue-submission policy for typed launches and captured Vulkan steps.
//! Divide before issue, using measured pipeline/grid costs on watchdog-bound
//! hosts. Keep every primary unsubmitted until the complete step is encoded.
//! A failed commit drains any issued prefix before releasing its leases.

use super::{
    host_seconds, IssueCounts, BackendSubmission, CudaGraphReplayError, DeviceInner, StepTraceState, TraceDetail,
    TraceSequence, TraceSink, TracedLaunch,
};
use crate::backends::vulkan::{
    counted, LaunchCosts, SubmissionWindow, VulkanOpened, WatchdogBudget, WatchdogKey,
};
use crate::completion::{DeviceCompletion, VulkanWait};
use crate::native::vulkan::{attach_waits, collect_device_waits};
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::ArtifactKey;
use seismic_vulkan::direct::{
    DirectBatch, DirectGraph, DirectLaunch, DirectSubmission, Measured, Timed, Timing, Unmeasured,
};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

type Costs = Arc<LaunchCosts<WatchdogKey>>;
type Counts = Arc<[(WatchdogKey, u32)]>;
fn estimate(
    opened: &VulkanOpened,
    artifact: &ArtifactKey,
    launch: &DirectLaunch<'_>,
    base: [u32; 3],
) -> (Option<WatchdogKey>, Option<f64>) {
    match &opened.watchdog {
        Some(costs) => {
            let key = WatchdogKey::new(artifact, launch.function, launch.groups, launch.grid.is_some(), base);
            (Some(key), costs.estimate_one(key))
        }
        None => (None, Some(0.0)),
    }
}

/// Expand only a live, proven independent attention grid. The unmodified
/// grid already passed the device's per-axis limits. Inspection, native
/// shaders and indirect commands carry no such permission.
pub(super) fn attention_windows(
    device: &DeviceInner,
    formed: &super::FormedCompiledKernel,
    layout: &super::DispatchLayout,
    launches: Vec<super::PreparedKernelLaunch>,
) -> Vec<super::PreparedKernelLaunch> {
    use super::{FormedCompiledRoute, PreparedKernelLaunch, ResolvedGrid, slices::Rect};
    let FormedCompiledRoute::Vulkan { opened, launches: modules } = formed.route() else {
        return launches;
    };
    let Some(costs) = &opened.watchdog else { return launches };
    if !launches.iter().any(|l| layout.launches[l.launch_index].independent_simt_attention) {
        return launches;
    }
    let target = WatchdogBudget::current().submission_seconds.expect("watchdog enabled");
    let seismic_lang::device::DeviceProperties::Vulkan(props) = device.properties() else {
        unreachable!("Vulkan route was checked against this device")
    };
    let mut result = Vec::with_capacity(launches.len());
    for launch in launches {
        let idx = launch.launch_index;
        let ResolvedGrid::Direct([x, y, 1]) = launch.grid else {
            result.push(launch);
            continue;
        };
        if x == 0 || y == 0 || !layout.launches[idx].independent_simt_attention {
            result.push(launch);
            continue;
        }
        let (_, function, _) = modules.formed(idx).expect("formed Vulkan launch");
        let kernel = &formed.launch_keys()[idx];
        let root = Rect {
            base: [0; 3],
            groups: [x, y, 1].map(|n| u32::try_from(n).expect("verified Vulkan grid")),
        };
        root.visit(props.units.reported(), target, &|slice| {
            costs.estimate_one(WatchdogKey::new(
                kernel, function, slice.groups.map(u64::from), false, slice.base,
            ))
        }, &mut |slice| {
            result.push(PreparedKernelLaunch {
                dispatch_base: slice.base,
                grid: ResolvedGrid::Direct(slice.groups.map(u64::from)),
                ..launch
            });
        });
    }
    result
}

enum Commands {
    Unmeasured(DirectBatch<Unmeasured>),
    Measured(DirectBatch<Measured>),
    Timed(DirectBatch<Timed>),
}

impl Commands {
    fn continue_arguments<T: Timing>(&mut self, next: &mut DirectBatch<T>) {
        match self {
            Self::Measured(previous) => next.continue_arguments_from(previous),
            Self::Timed(previous) => next.continue_arguments_from(previous),
            Self::Unmeasured(previous) => next.continue_arguments_from(previous),
        }
    }

    fn split_after(&mut self, previous: &mut Self) {
        match self {
            Self::Measured(next) => previous.continue_arguments(next),
            Self::Timed(next) => previous.continue_arguments(next),
            Self::Unmeasured(next) => previous.continue_arguments(next),
        }
    }
}

struct Part {
    commands: Commands,
    launches: usize,
    kinds: Option<Counts>,
}

impl Part {
    fn open(
        opened: &VulkanOpened,
        estimate: Option<f64>,
        traced: bool,
        timing_capacity: Option<usize>,
        waits: Vec<VulkanWait>,
    ) -> Result<Self, ExecutionError> {
        let service = opened.service();
        let commands = if let Some(capacity) = timing_capacity {
            let mut batch = DirectBatch::timed(service, capacity)?;
            attach_waits(&mut batch, waits);
            Commands::Timed(batch)
        } else if traced || opened.watchdog.as_ref().is_some_and(|c| c.measures(estimate)) {
            let mut batch = DirectBatch::new(service)?;
            attach_waits(&mut batch, waits);
            Commands::Measured(batch)
        } else {
            let mut batch = DirectBatch::unmeasured(service)?;
            attach_waits(&mut batch, waits);
            Commands::Unmeasured(batch)
        };
        Ok(Self {
            commands,
            launches: 0,
            kinds: None,
        })
    }
}

/// Direct recording. Only the first primary consumes the waits; subsequent
/// primaries run on the same queue with a leading dependency on earlier work.
#[derive(Default)]
pub(super) struct Batches {
    waits: Vec<VulkanWait>,
    parts: Vec<Part>,
    window: SubmissionWindow,
    measured_kinds: Vec<WatchdogKey>,
    timing_capacity: Option<usize>,
}

impl Batches {
    pub(super) fn follow(&mut self, wait: VulkanWait) {
        assert!(self.parts.is_empty(), "device waits precede all Vulkan launches");
        self.waits.push(wait);
    }

    fn close_part(&mut self) {
        if !self.measured_kinds.is_empty() {
            self.parts.last_mut().expect("measurement has a primary").kinds =
                Some(counted(&self.measured_kinds).into());
            self.measured_kinds.clear();
        }
        self.window = SubmissionWindow::default();
    }

    pub(super) fn launch(
        &mut self,
        opened: &VulkanOpened,
        artifact: &ArtifactKey,
        launch: &DirectLaunch<'_>,
        base: [u32; 3],
        trace: Option<&StepTraceState>,
        min_launches: usize,
    ) -> Result<(), ExecutionError> {
        let (key, next) = estimate(opened, artifact, launch, base);
        if !self
            .window
            .accepts(next, WatchdogBudget::current().submission_seconds)
            || self.timing_capacity == Some(self.window.count())
        {
            self.close_part();
        }
        if self.window.count() == 0 {
            self.timing_capacity = trace
                .filter(|t| t.sink.detail() == TraceDetail::Launches)
                .map(|t| {
                    if next.is_none() {
                        1
                    } else {
                        t.vulkan_launch_capacity.max(min_launches).max(1)
                    }
                });
            let mut part = Part::open(
                opened,
                next,
                trace.is_some(),
                self.timing_capacity,
                std::mem::take(&mut self.waits),
            )?;
            if let Some(previous) = self.parts.last_mut() {
                part.commands.split_after(&mut previous.commands);
            }
            self.parts.push(part);
        }
        let part = self.parts.last_mut().expect("opened a Vulkan primary");
        match &mut part.commands {
            Commands::Unmeasured(batch) => {
                batch.launch_at(launch, base)?;
                if self.window.count() > 0 {
                    if let (Some(costs), Some(seconds)) = (&opened.watchdog, next) {
                        costs.accrue(seconds);
                    }
                }
            }
            Commands::Measured(batch) => {
                batch.launch_at(launch, base)?;
                self.measured_kinds.extend(key);
            }
            Commands::Timed(batch) => {
                batch.launch_at(launch, base)?;
                self.measured_kinds.extend(key);
            }
        }
        part.launches += 1;
        self.window.include(next);
        Ok(())
    }

    pub(super) fn commit(
        mut self,
        device: &DeviceInner,
        trace: Option<&mut StepTraceState>,
    ) -> Result<Submission, ExecutionError> {
        self.close_part();
        let crate::backends::OpenedKind::Vulkan(opened) = &device.kind else {
            unreachable!("Vulkan batch owns a Vulkan device")
        };
        let detail = trace.map(|trace| {
            let labels = std::mem::take(&mut trace.labels);
            let sequence = std::mem::take(&mut trace.sequence);
            let start = trace.encode_start;
            trace.reset_segment();
            (&*trace.sink, start, labels, sequence, false)
        });
        issue(self.parts, device, opened.watchdog.clone(), detail)
    }
}

struct GraphPart {
    segments: Range<usize>,
    launches: usize,
    kinds: Option<Counts>,
    cold: bool,
}

/// A watchdog boundary ends a secondary command buffer. The driver's smaller
/// command-size limit may end additional secondaries within the same primary.
#[derive(Default)]
pub(super) struct GraphRecording {
    parts: Vec<GraphPart>,
    window: SubmissionWindow,
    kinds: Vec<WatchdogKey>,
    segment: usize,
    segment_launches: usize,
}

impl GraphRecording {
    fn close_part(&mut self) {
        if self.window.count() == 0 {
            return;
        }
        let start = self.parts.last().map_or(0, |part| part.segments.end);
        self.parts.push(GraphPart {
            segments: start..self.segment + 1,
            launches: self.window.count(),
            kinds: (!self.kinds.is_empty()).then(|| counted(&self.kinds).into()),
            cold: self.window.seconds().is_none(),
        });
        self.kinds.clear();
        self.window = SubmissionWindow::default();
    }

    /// Return whether to begin a new secondary before this launch. Even
    /// when both boundaries coincide there must be only one new segment.
    fn include(&mut self, next: Option<f64>, limit: Option<f64>) -> bool {
        let split = !self.window.accepts(next, limit);
        if split {
            self.close_part();
        }
        let begin = split || self.segment_launches == super::VULKAN_GRAPH_SEGMENT_LAUNCHES;
        if begin {
            self.segment += 1;
            self.segment_launches = 0;
        }
        self.segment_launches += 1;
        self.window.include(next);
        begin
    }

    pub(super) fn launch(
        &mut self,
        builder: &mut seismic_vulkan::direct::DirectGraphBuilder,
        opened: &VulkanOpened,
        artifact: &ArtifactKey,
        launch: &DirectLaunch<'_>,
        base: [u32; 3],
    ) -> Result<(), ExecutionError> {
        let (key, next) = estimate(opened, artifact, launch, base);
        if self.include(next, WatchdogBudget::current().submission_seconds) {
            builder.segment()?;
        }
        self.kinds.extend(key);
        builder.launch_at(launch, base)
    }

    pub(super) fn finish(mut self) -> GraphPlan {
        self.close_part();
        GraphPlan(self.parts)
    }
}

pub(super) struct GraphPlan(Vec<GraphPart>);

pub(super) enum Bindings<'a> {
    Existing(&'a DirectGraph),
    Update(&'a mut DirectGraph, Vec<Vec<u8>>),
}

impl GraphPlan {
    pub(super) fn replay(
        &self,
        opened: &VulkanOpened,
        device: &DeviceInner,
        bindings: Bindings<'_>,
        trace: Option<(&TraceSink, f64, TraceSequence)>,
        after: &[Arc<dyn DeviceCompletion>],
    ) -> Result<BackendSubmission, CudaGraphReplayError> {
        if self.0.is_empty() {
            return Ok(BackendSubmission::Completed);
        }
        let pre = |err: ExecutionError| CudaGraphReplayError::PreIssue(err.into());
        let mut waits = collect_device_waits(device.device_id(), after, &[]).map_err(pre)?;
        let mut parts = Vec::with_capacity(self.0.len());
        for record in &self.0 {
            let estimate = match (&opened.watchdog, &record.kinds) {
                (Some(costs), Some(kinds)) => costs.estimate(kinds),
                _ => Some(0.0),
            };
            // Recapture before mutating argument blocks. Cold parts can now
            // coalesce; a growing aggregate may need smaller secondaries.
            let limit = WatchdogBudget::current().division_limit_seconds;
            if (record.cold && estimate.is_some() && self.0.len() > 1)
                || (record.launches > 1 && limit.is_some_and(|max| estimate.is_none_or(|s| s > max)))
            {
                return Err(pre(ExecutionError::SubmissionFailed(
                    "Vulkan watchdog measurements require a new graph division".into(),
                )));
            }
            let mut part = Part::open(
                opened,
                estimate,
                trace.is_some(),
                None,
                std::mem::take(&mut waits),
            )
            .map_err(pre)?;
            part.launches = record.launches;
            if matches!(&part.commands, Commands::Measured(_)) {
                part.kinds = record.kinds.clone();
            }
            parts.push(part);
        }
        let graph: &DirectGraph = match bindings {
            Bindings::Existing(graph) => graph,
            Bindings::Update(graph, blocks) => {
                match &mut parts[0].commands {
                    Commands::Measured(batch) => batch.rebind(graph, blocks),
                    Commands::Unmeasured(batch) => batch.rebind(graph, blocks),
                    Commands::Timed(_) => unreachable!("graph timing uses submission timestamps"),
                }
                .map_err(pre)?;
                graph
            }
        };
        for (part, record) in parts.iter_mut().zip(&self.0) {
            let segments = record.segments.clone();
            match &mut part.commands {
                Commands::Measured(batch) => batch.replay_segments(graph, segments),
                Commands::Unmeasured(batch) => batch.replay_segments(graph, segments),
                Commands::Timed(_) => unreachable!("graph timing uses submission timestamps"),
            }
            .map_err(pre)?;
        }
        let detail = trace.map(|(sink, start, sequence)| {
            debug_assert_eq!(sink.detail(), TraceDetail::Submissions);
            (sink, start, Vec::new(), sequence, true)
        });
        issue(parts, device, opened.watchdog.clone(), detail)
            .map(BackendSubmission::Vulkan)
            .map_err(|err| CudaGraphReplayError::PostIssueUncertain(err.into()))
    }
}

enum Flight {
    Unmeasured(DirectSubmission<Unmeasured>),
    Measured(Arc<DirectSubmission<Measured>>),
    Timed(Arc<DirectSubmission<Timed>>),
}

impl Flight {
    fn finish(&self) -> Result<(), ExecutionError> {
        match self {
            Self::Unmeasured(s) => s.finish(),
            Self::Measured(s) => s.finish(),
            Self::Timed(s) => s.finish(),
        }
    }
}

/// Until all commits succeed the caller has no completion handle. Drain any
/// issued prefix on an error or unwind before the caller can release storage.
struct Issuing(Vec<(Flight, Option<Counts>)>);

impl Issuing {
    fn drain(&mut self) -> Result<(), ExecutionError> {
        let flights = std::mem::take(&mut self.0);
        match flights.last() {
            Some((last, _)) => last.finish(),
            None => Ok(()),
        }
    }

    fn failure(&mut self, issue: ExecutionError) -> ExecutionError {
        match self.drain() {
            Ok(()) => issue,
            Err(completion) => ExecutionError::IssueAndCompletionFailed {
                issue: Box::new(issue),
                completion: Box::new(completion),
            },
        }
    }
}

impl Drop for Issuing {
    fn drop(&mut self) {
        if let Err(error) = self.drain() {
            tracing::error!(%error, "Vulkan prefix retirement failed while unwinding");
        }
    }
}

fn issue(
    parts: Vec<Part>,
    device: &DeviceInner,
    costs: Option<Costs>,
    trace: Option<(&TraceSink, f64, Vec<TracedLaunch>, TraceSequence, bool)>,
) -> Result<Submission, ExecutionError> {
    assert!(!parts.is_empty(), "a Vulkan submission has at least one primary");
    let mut issued = Issuing(Vec::with_capacity(parts.len()));
    let (sink, mut start, labels, mut sequence, graph) = match trace {
        Some((sink, start, labels, sequence, graph)) => (Some(sink), start, labels, sequence, graph),
        None => (None, 0.0, Vec::new(), TraceSequence::default(), false),
    };
    let mut labels = labels.into_iter();
    device.ran_work();
    for part in parts {
        let flight = match part.commands {
            Commands::Unmeasured(batch) => batch.commit().map(Flight::Unmeasured),
            Commands::Measured(batch) => batch.commit().map(|s| Flight::Measured(Arc::new(s))),
            Commands::Timed(batch) => batch.commit().map(|s| Flight::Timed(Arc::new(s))),
        }
        .map_err(|error| issued.failure(error))?;
        issued.0.push((flight, part.kinds));
        if let Some(sink) = sink {
            let committed = host_seconds();
            let names = labels.by_ref().take(part.launches).collect();
            let counts = IssueCounts {
                sequence: sequence.split(part.launches),
                dispatches: part.launches,
                graph_replays: usize::from(graph && issued.0.len() == 1),
            };
            match &issued.0.last().expect("just issued").0 {
                Flight::Measured(sub) => {
                    sink.record_vulkan_measured(Arc::clone(sub), counts, names, start, committed)
                }
                Flight::Timed(sub) => sink.record_vulkan_timed(Arc::clone(sub), counts, names, start, committed),
                Flight::Unmeasured(_) => unreachable!("traced Vulkan commands are timestamped"),
            }
            start = committed;
        }
    }
    Ok(Submission {
        flights: std::mem::take(&mut issued.0),
        costs,
        observed: OnceLock::new(),
    })
}

/// Every slice runs on the same ordered timeline. Completion of its last
/// point covers the entire batch. Read timestamps at most once per batch.
pub(crate) struct Submission {
    flights: Vec<(Flight, Option<Counts>)>,
    costs: Option<Costs>,
    observed: OnceLock<Result<(), ExecutionError>>,
}

impl Submission {
    pub(super) fn ready_timeline_wait(&self) -> Option<VulkanWait> {
        fn handed<T: Timing>(submission: &DirectSubmission<T>) -> Option<VulkanWait> {
            submission.handed()?;
            let (semaphore, value) = submission.timeline_wait();
            Some((semaphore, value, None))
        }
        match self.last() {
            Flight::Unmeasured(s) => handed(s),
            Flight::Measured(s) => handed(s),
            Flight::Timed(s) => handed(s),
        }
    }

    pub(super) fn count(&self) -> usize {
        self.flights.len()
    }

    fn last(&self) -> &Flight {
        &self.flights.last().expect("nonempty Vulkan submission").0
    }

    fn observe(&self) -> Result<(), ExecutionError> {
        let Some(costs) = &self.costs else { return Ok(()) };
        self.observed
            .get_or_init(|| {
                for (flight, kinds) in &self.flights {
                    let Some(kinds) = kinds else { continue };
                    let seconds = match flight {
                        Flight::Measured(s) => s.device_seconds()?,
                        Flight::Timed(s) => s.device_seconds()?,
                        Flight::Unmeasured(_) => unreachable!("only timed batches have observations"),
                    };
                    costs.observe(kinds, seconds);
                }
                Ok(())
            })
            .clone()
    }

    pub(super) fn completed(&self) -> Result<bool, ExecutionError> {
        let ready = match self.last() {
            Flight::Unmeasured(s) => s.completed()?,
            Flight::Measured(s) => s.completed()?,
            Flight::Timed(s) => s.completed()?,
        };
        if ready {
            self.observe()?;
        }
        Ok(ready)
    }

    pub(super) fn finish(&self) -> Result<(), ExecutionError> {
        self.last().finish()?;
        self.observe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secondary_limits_and_watchdog_cuts_cover_each_launch_once() {
        let mut recording = GraphRecording::default();
        for i in 0..128 {
            assert_eq!(recording.include(Some(0.001), Some(1.0)), i == 64);
        }
        // Unknown work starts its own primary precisely on the secondary
        // boundary. Neither a spurious empty segment nor a hole is legal.
        assert!(recording.include(None, Some(1.0)));
        assert!(recording.include(Some(0.75), Some(1.0)));
        assert!(recording.include(Some(0.5), Some(1.0)));
        assert!(!recording.include(Some(0.5), Some(1.0)));
        let parts = recording.finish().0;
        assert_eq!(
            parts
                .iter()
                .map(|p| (p.segments.clone(), p.launches, p.cold))
                .collect::<Vec<_>>(),
            [
                (0..2, 128, false),
                (2..3, 1, true),
                (3..4, 1, false),
                (4..5, 2, false)
            ]
        );
    }
}
