//! Vulkan submission of native dispatch lists (Vulkan backend spec §8.6),
//! the counterpart of `cuda.rs`.
//!
//! A submission of sealed graph runs (one run, or a sequence of runs
//! submitted together) replays secondary command buffers: one graph per
//! run's calls between timeline boundaries, recorded once and executed
//! inside the submission's primary buffers. A launch's only push constant
//! is its argument block's address, so a graph's commands hold no buffer
//! address but an indirect dispatch's grid: a graph is keyed by its shape
//! (`ReplayKeys`: the run's plan, the calls' place in it, the launches they
//! encode, and where its grids lie), and a replay binding other storage
//! than the graph's rewrites the changed argument blocks in queue order
//! first (`DirectBatch::rebind`). Per-step host values live in each run's
//! upload region, which the argument blocks address, never in the blocks
//! themselves.
//!
//! Drivers reset a device whose queue submission runs past a watchdog (two
//! seconds by default under Windows TDR and recent amdgpu kernels), so a
//! sealed submission is divided at launch boundaries into queue submissions
//! of bounded measured device time. Every launch's device time is learned
//! per launch kind (pipeline and group counts) from the timestamps each
//! queue submission already writes: a launch of an unmeasured kind is
//! submitted alone, and measured launches are grouped up to
//! [`SUBMISSION_SECONDS`]. A division is recorded as one graph with a
//! segment (secondary command buffer) per part, so its parts share argument
//! storage, and is kept while its parts stay within
//! [`DIVISION_LIMIT_SECONDS`] and was formed from measured launches only.
//!
//! Standalone calls, and every launch of a launch-detail trace (timed one by
//! one), are recorded launch by launch and divided into queue submissions under
//! the same [`SUBMISSION_SECONDS`] budget so multi-repetition tuning and long
//! traces stay clear of driver watchdogs too.
//!
//! A span mark inside a graph (`spans`) ends a segment of it and no part:
//! a run not sampled executes the segments as one, and a sampled run stamps
//! between them in its primary buffer.
//!
//! A timeline boundary (`timeline`) ends a queue submission: the one before
//! it signals its signals' timeline semaphores, and the one after it waits
//! on its gates'. The calls between boundaries are recorded and divided as
//! a submission of their own.

use super::graph_replays::{Replays, Shaped, WeakDep};
use super::hazard::{self, LevelLaunch, PlacementScratch};
use super::timeline::{TimelineAction, TimelineKind, TimelineOperation, VulkanTimeline};
use super::{graph_segments, DispatchList, EncodeFailure, Encoding, NativeRoute, ReplayKeys};
use crate::completion::Committed;
use crate::api::CallError;
use crate::backends::vulkan_buffer;
use crate::driver::Allocation;
use seismic_compiler::errors::ExecutionError;
use seismic_compiler::graph_cost::GraphCensus;
use seismic_vulkan::direct::{
    DirectBatch, DirectGraph, DirectGraphBuilder, DirectLaunch, DirectSubmission, Gate, HostTimeline, LaunchKind, Reached,
    Measured, Timed, TimelineAnchor, Timing, Unmeasured,
};
pub(crate) use seismic_vulkan::WatchdogBudget;
#[cfg(test)]
use seismic_vulkan::watchdog::{
    parse_amdgpu_lockup_timeout, parse_intel_drm_timeouts, AmdgpuLockupTimeout,
    IntelWatchdogTimeout,
};
use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

/// Cost-tracking identity of a Vulkan launch: its pipeline and grid plus
/// whether it belongs to a multi-round (`repeat (ROUNDS)` with `ROUNDS > 1`)
/// dispatch. Isolating `repeating` ensures a short-context `ROUNDS == 1` call
/// (e.g. `m512-c0` during tuning or short-prompt serving) never teaches a tiny
/// time estimate to a long-context `ROUNDS > 1` call sharing the same pipeline
/// and grid, which would otherwise pack too many rounds into one submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CostKey {
    launch: LaunchKind,
    repeating: bool,
}

/// A device's recorded graphs of sealed-plan submissions, and the measured
/// device time of each launch kind they run.
#[derive(Default)]
pub(crate) struct VulkanReplays {
    graphs: Replays<Divided>,
    costs: Arc<LaunchCosts<CostKey>>,
    placement: Mutex<PlacementScratch>,
    watchdog: OnceLock<WatchdogBudget>,
}

impl VulkanReplays {
    fn watchdog(&self, device: &seismic_vulkan::Device) -> WatchdogBudget {
        *self
            .watchdog
            .get_or_init(|| WatchdogBudget::for_device(device.info()))
    }
    /// What the graphs cost serving so far (`Replays::counts`), each
    /// division formed again (`Divided::refresh`) among the recordings.
    pub(crate) fn counts(&self) -> super::graph_replays::GraphReplays {
        self.graphs.counts()
    }

    /// Cumulative host wall time (seconds) spent recording/instantiating graphs.
    pub(crate) fn record_seconds(&self) -> f64 {
        self.graphs.record_seconds()
    }

    /// Release graphs beyond `budget` (`Replays::fit_to`).
    pub(crate) fn fit_to(&self, budget: GraphCensus) {
        self.graphs.fit_to(budget);
    }

    /// What the graphs of plan `plan`'s runs cost so far.
    pub(crate) fn plan_counts(&self, plan: u64) -> super::graph_replays::GraphReplays {
        self.graphs.plan_counts(plan)
    }

    /// Track a live plan key in `by_plan` so it is pruned when dropped.
    pub(crate) fn register_plan(&self, plan: u64) {
        self.graphs.register_plan(plan);
    }

    /// Release a live plan key from `by_plan` when dropped.
    pub(crate) fn unregister_plan(&self, plan: u64) {
        self.graphs.unregister_plan(plan);
    }

    /// Drop every graph if none is held (`Replays::clear_unheld`).
    pub(crate) fn clear_unheld(&self, unheld: impl FnOnce() -> bool) {
        self.graphs.clear_unheld(unheld)
    }
}

/// One sealed submission's launches (the non-empty ones, in order) divided
/// into consecutive parts, recorded as one graph with a segment per part;
/// `measured` says whether every launch had a measured time when the parts
/// were formed.
impl super::graph_replays::RecordedGraph for Divided {
    /// None before its first replay records it (`Divided::refresh`).
    fn census(&self) -> GraphCensus {
        self.graph.as_ref().map_or(GraphCensus::default(), DirectGraph::census)
    }
    fn idle(&self) -> Result<bool, CallError> {
        Ok(true)
    }
    /// An argument-block rewrite runs in queue order beside the launches
    /// in flight (`DirectBatch::rebind`).
    fn updates_in_flight() -> bool {
        seismic_lang::registry::BackendName::Vulkan.graphs_update_in_flight()
    }
}

struct Divided {
    launches: Vec<CostKey>,
    /// ASAP hazard-level schedule of the segment's launches (in recorded order).
    schedule: Vec<LevelLaunch>,
    /// The marks the graph holds, each the scheduled launch it precedes, in order.
    marks: Vec<usize>,
    parts: Vec<Part>,
    graph: Option<DirectGraph>,
    measured: bool,
    /// Whether the graph binds other storage than the replay about to run
    /// (`Replays::replay`): its argument blocks are rewritten before its
    /// first part runs, unless it is recorded again.
    stale: bool,
    /// Non-owning weak dependencies of every indirect-dispatch grid allocation
    /// whose raw `vk::Buffer` handle is baked into `graph`'s secondary command
    /// buffers. If any retires, `refresh` discards `graph` and re-records.
    indirect_deps: Vec<WeakDep>,
}

/// A range of a division's launches and its distinct launch kinds with how
/// often each occurs, the segments of the graph that hold them, and the
/// graph's marks among them, each with the segment it follows.
struct Part {
    launches: Range<usize>,
    kinds: Vec<(CostKey, u32)>,
    segments: Range<usize>,
    marks: Vec<(usize, usize)>,
}

/// Lazily-created side-queue transfer queue used by `submit_fill_copies` on
/// Vulkan devices that expose a distinct `side_family`.
pub(crate) struct VulkanFillQueue {
    queue: Arc<seismic_vulkan::transfer::TransferQueue>,
    producer_queue_id: u64,
    next: std::sync::atomic::AtomicU64,
}

/// A GPU-side timeline wait together with an optional owner handle (such as
/// `Arc<TransferQueue>`) that keeps the waited `vk::Semaphore` alive until
/// the waiting submission retires on the GPU.
struct DeviceWait {
    semaphore: seismic_vulkan::vk::Semaphore,
    value: u64,
    owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

/// Collect GPU-side `(semaphore, value, owner)` waits from cross-queue
/// allocation fences (`after`) and explicit transfer handles
/// (`after_transfers`), deduplicating to the maximum value per semaphore. Any
/// fence that is not backed by a GPU-submitted Vulkan timeline (or is still
/// held behind a host gate) is waited on the host so we never emit a "wait
/// before signal".
fn collect_device_waits(
    device_id: u64,
    after: &[Arc<dyn crate::completion::DeviceCompletion>],
    after_transfers: &[super::transfer::TransferSync],
) -> Result<Vec<DeviceWait>, ExecutionError> {
    let mut waits: Vec<DeviceWait> = Vec::new();
    let mut push_wait = |semaphore: seismic_vulkan::vk::Semaphore,
                         value: u64,
                         owner: Option<Arc<dyn std::any::Any + Send + Sync>>| {
        if let Some(existing) = waits.iter_mut().find(|wait| wait.semaphore == semaphore) {
            existing.value = existing.value.max(value);
            if existing.owner.is_none() {
                existing.owner = owner;
            }
        } else {
            waits.push(DeviceWait { semaphore, value, owner });
        }
    };
    for fence in after {
        if fence.completed()? {
            continue;
        }
        if let Some(route) = fence.native() {
            if let Committed::Vulkan(submission) = route.committed() {
                if let Some((semaphore, value, owner)) = submission.ready_timeline_wait() {
                    push_wait(semaphore, value, owner);
                    continue;
                }
            }
        }
        fence.ended()?;
    }
    for sync in after_transfers {
        if sync.id().device_id != device_id {
            return Err(ExecutionError::SubmissionFailed(format!(
                "transfer sync {:?} belongs to device {}, not Vulkan device {device_id}",
                sync.id(),
                sync.id().device_id,
            )));
        }
        let Some((semaphore, value, owner)) = sync.vulkan_wait() else {
            return Err(ExecutionError::SubmissionFailed(format!(
                "transfer sync {:?} is not backed by a Vulkan timeline semaphore",
                sync.id(),
            )));
        };
        push_wait(semaphore, value, Some(owner));
    }
    Ok(waits)
}

/// Encode `work` on the device's queue: a replay when the list is made of
/// sealed plans and is not timed, else launch by launch, its graphs kept
/// within `budget`. Where its device time is read (a trace, a measurement),
/// every queue submission is measured.
pub(super) fn encode(
    device: &seismic_vulkan::Device,
    replays: &VulkanReplays,
    budget: GraphCensus,
    work: &Encoding<'_, impl DispatchList>,
) -> Result<Committed, EncodeFailure> {
    let Encoding { device_id, list, repetitions, observed, retained, after, after_transfers, .. } = *work;
    let device_waits = collect_device_waits(device_id, after, after_transfers)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    let timed = work.timed.map(|(_, launches)| launches);
    // The calls between timeline boundaries form one segment, and a sealed
    // run's of them a graph. A boundary ends a queue submission: the next
    // one waits on its gates' timelines, and the one it ends signals its
    // signals'.
    let watchdog = replays.watchdog(device);
    let encoded = list.encoded();
    let Some(runs) = list.runs().filter(|_| timed.is_none()) else {
        let segments = graph_segments(list, None);
        let mut submissions = Issuing::default();
        let issued = match timed {
            Some(launches) => encode_ungraphed(
                list,
                repetitions,
                &segments,
                &encoded,
                &replays.costs,
                watchdog,
                false,
                &device_waits,
                &mut submissions,
                || DirectBatch::timed(device, launches),
                QueueSubmission::Timed,
            ),
            None => encode_ungraphed(
                list,
                repetitions,
                &segments,
                &encoded,
                &replays.costs,
                watchdog,
                true,
                &device_waits,
                &mut submissions,
                || DirectBatch::new(device),
                QueueSubmission::Measured,
            ),
        };
        let kinds = match issued {
            Ok(kinds) => kinds,
            Err(error) => return Err(submissions.failed(error)),
        };
        let feedback = Feedback {
            costs: Arc::clone(&replays.costs),
            kinds,
        };
        return Ok(Committed::Vulkan(submissions.into_submission(Some(feedback))));
    };
    let segments = graph_segments(list, Some(&runs));
    let keys = ReplayKeys { runs, encoded: Some(&encoded) };
    let (graphed, shaped, indirect_deps): (Vec<Range<usize>>, Vec<Shaped>, Vec<Vec<WeakDep>>) = {
        let mut scratch = replays
            .placement
            .lock()
            .expect("vulkan placement scratch is never poisoned");
        let mut graphed = Vec::new();
        let mut shaped = Vec::new();
        let mut indirect_deps = Vec::new();
        for (calls, _) in &segments {
            if calls.is_empty() {
                continue;
            }
            let (bound, grids, deps, ind_deps) = bindings(list, calls.clone(), &encoded);
            let placement = hazard::relative_placement_with(&mut scratch, list, calls.clone());
            graphed.push(calls.clone());
            shaped.push(keys.shaped(calls, grids.into_iter().chain(placement), bound, Vec::new(), deps));
            indirect_deps.push(ind_deps);
        }
        (graphed, shaped, indirect_deps)
    };
    // Recording a division takes nothing a park's answer needs (a Vulkan
    // park is a submission boundary, and recording command buffers holds
    // no device-wide lock), so it waits for nothing.
    let (taken, _taken_guard) = replays.graphs.record(&shaped, budget, retained, || Ok(()), |index| {
        let marks_in: Vec<usize> = keys.marks(&graphed[index]).collect();
        let (schedule, marks) = hazard::schedule_calls(list, graphed[index].clone(), &encoded, &marks_in);
        let mut launches = Vec::with_capacity(schedule.len());
        each_scheduled_launch(list, graphed[index].start, &schedule, |launch, repeating, _| {
            launches.push(CostKey {
                launch: launch.kind(),
                repeating,
            });
            Ok(())
        })?;
        Ok(Divided {
            launches,
            schedule,
            marks,
            parts: Vec::new(),
            graph: None,
            measured: false,
            stale: false,
            indirect_deps: indirect_deps[index].clone(),
        })
    })
    .map_err(EncodeFailure::uncommitted)?;
    let mut queued = Queued::new(device, &replays.costs, watchdog, observed, device_waits);
    let issued = (|| {
        for _ in 0..repetitions {
            let mut graphs = graphed.iter().zip(&shaped).zip(&indirect_deps).zip(&taken);
            for (calls, boundary) in &segments {
                if !calls.is_empty() {
                    let (((calls, shaped), ind_deps), &identity) = graphs.next().expect("a graph per segment of calls");
                    let mut needs_harvest = false;
                    replays.graphs.replay(
                        shaped,
                        identity,
                        |divided, _| {
                            divided.stale = true;
                            Ok(())
                        },
                        |divided| {
                            let all_measured = divided.measured
                                || divided
                                    .launches
                                    .iter()
                                    .all(|key| replays.costs.estimate_one(*key).is_some());
                            if !all_measured {
                                // Cold unmeasured discovery: execute directly into
                                // primary command buffers without allocating
                                // throwaway 1-launch secondary command buffers
                                // (which would otherwise blow up `VkCommandPool` on
                                // deep single-graph encoders like 27-layer Vision
                                // and immediately be discarded once costs are
                                // learned). Harvest on first repeat or batch cap so
                                // repeated layers inside the same graph coalesce
                                // right away.
                                needs_harvest = true;
                                divided.stale = false;
                                let stamps = keys.stamps(list, calls);
                                let mut launch_index = 0usize;
                                let mut mark_idx = 0usize;
                                each_scheduled_launch_call(
                                    list,
                                    calls.start,
                                    &divided.schedule,
                                    |launch, repeating, barrier| {
                                        while !stamps.is_empty()
                                            && divided.marks.get(mark_idx) == Some(&launch_index)
                                        {
                                            queued.stamp_one(stamps[mark_idx])?;
                                            mark_idx += 1;
                                        }
                                        let kind = CostKey {
                                            launch: launch.kind(),
                                            repeating,
                                        };
                                        let mut estimate = replays.costs.estimate_one(kind);
                                        if estimate.is_none()
                                            && queued.should_harvest_before_unmeasured(&[(kind, 1)])
                                            && queued.harvest_unmeasured()?
                                        {
                                            estimate = replays.costs.estimate_one(kind);
                                        }
                                        let emit_barrier = barrier || launch_index == 0;
                                        queued.add_direct(launch, emit_barrier, kind, estimate)?;
                                        launch_index += 1;
                                        Ok(())
                                    },
                                )?;
                                while !stamps.is_empty() && mark_idx < divided.marks.len() {
                                    queued.stamp_one(stamps[mark_idx])?;
                                    mark_idx += 1;
                                }
                                return Ok(());
                            }
                            if divided.refresh(device, list, calls.start, &replays.costs, watchdog, ind_deps)? {
                                replays.graphs.count_recorded(&shaped.key);
                            }
                            needs_harvest = !divided.measured;
                            // The launches' argument blocks as this run
                            // binds them, in scheduled launch order, which its
                            // first part rewrites.
                            let mut rebind = None;
                            if std::mem::take(&mut divided.stale) {
                                let mut blocks = Vec::with_capacity(divided.schedule.len());
                                each_scheduled_launch(list, calls.start, &divided.schedule, |launch, _, _| {
                                    blocks.push(launch.argument_block());
                                    Ok(())
                                })?;
                                rebind = Some(blocks);
                            }
                            let stamps = keys.stamps(list, calls);
                            let Divided { parts, graph, .. } = divided;
                            let graph = graph.as_mut().expect("a refreshed division is recorded");
                            for part in parts.iter() {
                                let mut estimate = replays.costs.estimate(&part.kinds);
                                if estimate.is_none()
                                    && queued.should_harvest_before_unmeasured(&part.kinds)
                                    && queued.harvest_unmeasured()?
                                {
                                    estimate = replays.costs.estimate(&part.kinds);
                                }
                                queued.add(graph, part, &stamps, estimate, rebind.take())?;
                            }
                            Ok(())
                        },
                    )?;
                    queued.stamps(list.stamps(*boundary))?;
                    if needs_harvest {
                        queued.harvest_unmeasured()?;
                    }
                    queued.timelines(list.timelines(*boundary))?;
                } else {
                    queued.stamps(list.stamps(*boundary))?;
                    queued.timelines(list.timelines(*boundary))?;
                }
            }
        }
        // A division is recorded at its replay: the budget holds it there.
        replays.graphs.fit_after_replay(&taken, budget);
        queued.finish()
    })();
    let submissions = match issued {
        Ok(submissions) => submissions,
        Err(error) => {
            // The open batch, and any rewrite of argument blocks it carried,
            // is dropped uncommitted: the graphs bind what is unknown.
            replays.graphs.unbind(&shaped, |divided| {
                if let Some(graph) = &mut divided.graph {
                    graph.unbind();
                }
            });
            return Err(std::mem::take(&mut queued.submissions).failed(error));
        }
    };
    Ok(Committed::Vulkan(submissions.submissions.into_submission(Some(Feedback {
        costs: replays.costs.clone(),
        kinds: submissions.kinds,
    }))))
}

impl Divided {
    /// Form the parts again unless the current ones were formed from
    /// measured launches and are each still estimated within
    /// [`DIVISION_LIMIT_SECONDS`]; record the graph again when they change.
    /// Whether it recorded a graph that was recorded before.
    fn refresh(
        &mut self,
        device: &seismic_vulkan::Device,
        list: &impl DispatchList,
        calls_start: usize,
        costs: &LaunchCosts<CostKey>,
        budget: WatchdogBudget,
        indirect_deps: &[WeakDep],
    ) -> Result<bool, CallError> {
        let indirect_retired = self.indirect_deps.iter().any(|dep| dep.strong_count() == 0);
        if indirect_retired {
            // An indirect-dispatch grid buffer baked as a raw `vk::Buffer`
            // into the secondary command buffers has been freed; discard the
            // recorded graph so it is re-recorded with the live `vk::Buffer`.
            self.graph = None;
        }
        let current = self.measured
            && self.graph.is_some()
            && self.parts.iter().all(|part| {
                costs.estimate(&part.kinds).is_some_and(|seconds| {
                    budget
                        .division_limit_seconds
                        .is_none_or(|limit| seconds <= limit)
                })
            });
        if current {
            return Ok(false);
        }
        let estimates = costs.estimates(&self.launches);
        let measured = estimates.iter().all(Option::is_some);
        let mut ranges = divide(&estimates, budget.submission_seconds);
        if ranges.is_empty() {
            // No launch does device work: one empty part keeps the
            // submission's ordering and completion.
            ranges.push(0..0);
        }
        if self.graph.is_some()
            && ranges.len() == self.parts.len()
            && ranges
                .iter()
                .zip(&self.parts)
                .all(|(range, part)| *range == part.launches)
        {
            self.measured = measured;
            return Ok(false);
        }
        let (ends, located) = located(&ranges, &self.marks);
        let mut builder = DirectGraphBuilder::new(device).map_err(CallError::Execution)?;
        let mut index = 0usize;
        let mut segment = 0usize;
        each_scheduled_launch(list, calls_start, &self.schedule, |launch, _, barrier| {
            while ends[segment] <= index && segment + 1 < ends.len() {
                segment += 1;
                builder.segment()?;
            }
            index += 1;
            builder.launch_with_barrier(launch, barrier)
        })?;
        for _ in segment + 1..ends.len() {
            builder.segment().map_err(CallError::Execution)?;
        }
        let graph = builder.instantiate().map_err(CallError::Execution)?;
        // Recorded from this replay's launches: it binds their storage and live
        // indirect-grid `vk::Buffer` handles.
        self.stale = false;
        self.indirect_deps = indirect_deps.to_vec();
        self.parts = ranges
            .into_iter()
            .zip(located)
            .map(|(launches, (segments, marks))| Part {
                kinds: counted(&self.launches[launches.clone()]),
                launches,
                segments,
                marks,
            })
            .collect();
        self.measured = measured;
        let again = self.graph.replace(graph).is_some();
        Ok(again)
    }
}

/// The segments of a graph of the parts `ranges` holding `marks`, the
/// launches its marks precede, in order: the launch each segment ends at, and
/// for each part its segments and its marks, each with the segment it
/// follows and its ordinal. A part ends a segment, and so does a mark: a mark
/// where a part ends is the part's.
fn located(ranges: &[Range<usize>], marks: &[usize]) -> (Vec<usize>, Vec<(Range<usize>, Vec<(usize, usize)>)>) {
    let mut ends = Vec::new();
    let mut parts = Vec::with_capacity(ranges.len());
    let mut ordinal = 0;
    for range in ranges {
        let first = ends.len();
        let mut held = Vec::new();
        while marks.get(ordinal).is_some_and(|&mark| mark <= range.end) {
            held.push((ends.len(), ordinal));
            ends.push(marks[ordinal]);
            ordinal += 1;
        }
        if ends.len() == first || ends.last() != Some(&range.end) {
            ends.push(range.end);
        }
        parts.push((first..ends.len(), held));
    }
    (ends, parts)
}

/// Distinct kinds of `launches` with their counts, in first-use order.
fn counted<K: Copy + Eq>(launches: &[K]) -> Vec<(K, u32)> {
    let mut kinds: Vec<(K, u32)> = Vec::new();
    for launch in launches {
        match kinds.iter_mut().find(|(kind, _)| kind == launch) {
            Some((_, count)) => *count += 1,
            None => kinds.push((*launch, 1)),
        }
    }
    kinds
}

/// Consecutive launch ranges: a launch without an estimate stands alone so its
/// cost is measured safely, and measured launches (including repeat rounds
/// bounded by `WatchdogBudget`) are grouped while their estimated device time
/// stays within `seconds` (a launch estimated beyond `seconds` stands alone).
fn divide(estimates: &[Option<f64>], seconds: Option<f64>) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut sum = 0.0;
    for (index, estimate) in estimates.iter().enumerate() {
        match estimate {
            None => {
                if start < index {
                    ranges.push(start..index);
                }
                ranges.push(index..index + 1);
                start = index + 1;
                sum = 0.0;
            }
            Some(estimate) => {
                let exceeds = seconds.is_some_and(|limit| sum + estimate > limit);
                if start < index && exceeds {
                    ranges.push(start..index);
                    start = index;
                    sum = 0.0;
                }
                sum += estimate;
            }
        }
    }
    if start < estimates.len() {
        ranges.push(start..estimates.len());
    }
    ranges
}

/// Measured device time per launch kind, learned from completed queue
/// submissions.
struct LaunchCosts<K> {
    seconds: Mutex<HashMap<K, f64>>,
    /// Estimated device time queued in unmeasured batches since the last
    /// measured one ([`Self::measures`]).
    unmeasured: Mutex<f64>,
}

impl<K> Default for LaunchCosts<K> {
    fn default() -> Self {
        Self {
            seconds: Mutex::new(HashMap::new()),
            unmeasured: Mutex::new(0.0),
        }
    }
}

impl<K: Copy + Eq + Hash> LaunchCosts<K> {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<K, f64>> {
        self.seconds
            .lock()
            .expect("launch cost lock is never poisoned")
    }

    fn estimates(&self, launches: &[K]) -> Vec<Option<f64>> {
        let seconds = self.lock();
        launches
            .iter()
            .map(|launch| seconds.get(launch).copied())
            .collect()
    }

    /// Whether a batch whose first part is estimated at `estimate` writes
    /// its timestamps: where its kinds are unmeasured (`None`), and
    /// otherwise once a [`SUBMISSION_SECONDS`] of estimated work has gone
    /// unmeasured since the last, so every kind's estimate is relearned
    /// within that much of its work (a launch whose time grows, attention
    /// over a lengthening history, is caught before a submission formed by
    /// it could reach a watchdog) at a measured batch's cost (two
    /// timestamps and a query reset, about 5 µs on an RTX 3090) per
    /// [`SUBMISSION_SECONDS`] of device work.
    fn measures(&self, estimate: Option<f64>, budget: WatchdogBudget) -> bool {
        self.measures_within(estimate, budget.submission_seconds)
    }

    fn measures_within(&self, estimate: Option<f64>, limit: Option<f64>) -> bool {
        let Some(estimate) = estimate else {
            return true;
        };
        let Some(limit) = limit else {
            return false;
        };
        let mut unmeasured = self.unmeasured.lock().expect("launch cost lock is never poisoned");
        *unmeasured += estimate;
        if *unmeasured >= limit {
            *unmeasured = 0.0;
            return true;
        }
        false
    }

    /// A part of `estimate` joined an unmeasured batch: its work goes
    /// unmeasured too ([`Self::measures`]).
    fn accrue(&self, estimate: f64) {
        *self.unmeasured.lock().expect("launch cost lock is never poisoned") += estimate;
    }

    /// The estimated time of one launch of kind `kind`, if measured.
    fn estimate_one(&self, kind: K) -> Option<f64> {
        self.lock().get(&kind).copied()
    }

    /// The estimated time of launches counted by kind; `None` when a kind
    /// has not been measured.
    fn estimate(&self, kinds: &[(K, u32)]) -> Option<f64> {
        let seconds = self.lock();
        sum(&seconds, kinds)
    }

    /// Learn from a completed queue submission that ran `kinds` in
    /// `measured` seconds: the estimates of its kinds are scaled to sum to
    /// it, and unmeasured kinds take an equal share per launch.
    fn observe(&self, kinds: &[(K, u32)], measured: f64) {
        if kinds.is_empty() || !measured.is_finite() || measured < 0.0 {
            return;
        }
        let mut seconds = self.lock();
        match sum(&seconds, kinds) {
            Some(estimated) if estimated > 0.0 => {
                // Keep a monotonic upper bound per launch kind for watchdog
                // slicing: launches with data-dependent work (attention over
                // growing KV length `T`, early-returning `repeat` rounds, or
                // indirect MoE grids) must never have their safety estimate
                // collapsed by an empty round or short-context call.
                if measured > estimated {
                    let scale = measured / estimated;
                    for (kind, _) in kinds {
                        if let Some(value) = seconds.get_mut(kind) {
                            *value *= scale;
                        }
                    }
                }
            }
            _ => {
                let launches = kinds.iter().map(|(_, count)| *count as f64).sum::<f64>();
                for (kind, _) in kinds {
                    let share = measured / launches;
                    let value = seconds.entry(*kind).or_insert(share);
                    if *value <= 0.0 {
                        *value = share;
                    }
                }
            }
        }
    }
}

fn sum<K: Eq + Hash>(seconds: &HashMap<K, f64>, kinds: &[(K, u32)]) -> Option<f64> {
    kinds.iter().try_fold(0.0, |total, (kind, count)| {
        seconds
            .get(kind)
            .map(|value| total + value * f64::from(*count))
    })
}

fn fits_submission_within(queued: Option<f64>, estimate: Option<f64>, limit: Option<f64>) -> bool {
    match (queued, estimate) {
        (Some(queued), Some(estimate)) => limit.is_none_or(|limit| queued + estimate <= limit),
        _ => false,
    }
}

fn fits_submission(queued: Option<f64>, estimate: Option<f64>, budget: WatchdogBudget) -> bool {
    fits_submission_within(queued, estimate, budget.submission_seconds)
}

/// Maximum unharvested unmeasured submissions queued before draining their
/// completion and teaching [`LaunchCosts`], even when every launch has a
/// distinct [`CostKey`]. Keeps live timestamp slices and unretired
/// `vkQueueSubmit2` bursts bounded during cold first-request encoding.
const UNMEASURED_HARVEST_BATCH: usize = 32;

/// Whether any launch kind in `kinds` already appears among unobserved queued
/// batches (`pending` + optional `open` batch).
fn overlaps_unobserved<K: Eq>(
    kinds: &[(K, u32)],
    pending: &[Vec<(K, u32)>],
    open: Option<&[(K, u32)]>,
) -> bool {
    kinds.iter().any(|(needle, _)| {
        pending
            .iter()
            .flat_map(|batch| batch.iter())
            .chain(open.into_iter().flatten())
            .any(|(seen, _)| seen == needle)
    })
}

/// Parts queued into batches: consecutive parts share a queue submission
/// while their estimated time fits [`WatchdogBudget::submission_seconds`]; a
/// part of unmeasured launches is submitted alone. Each batch is committed as
/// soon as the next part does not fit it, so the device starts on it at once.
struct Queued<'a> {
    device: &'a seismic_vulkan::Device,
    costs: &'a LaunchCosts<CostKey>,
    watchdog: WatchdogBudget,
    /// Whether every batch is measured (the run is observed).
    observed: bool,
    open: Option<(QueueBatch, Option<f64>, Vec<(CostKey, u32)>)>,
    /// Gates the next batch opened waits on.
    gates: Vec<TimelineOperation>,
    /// Set once any `TimelineAction::Wait` is queued in this `encode()` call:
    /// submissions behind a host gate cannot be synchronously harvested here
    /// without deadlocking the thread that would raise the gate.
    host_gated: bool,
    /// Device-signalled timeline semaphores the first batch opened waits on
    /// (from `after` fill copies and `after_transfers`), retaining their
    /// owners until the waiting submission retires.
    device_waits: Vec<DeviceWait>,
    submissions: Issuing,
    kinds: Vec<Vec<(CostKey, u32)>>,
    /// Index in `submissions` / `kinds` up to which feedback has already been
    /// harvested into `costs` (only nonzero when `observed == true`).
    observed_up_to: usize,
    /// Committed unharvested submissions since the last harvest.
    unobserved_submissions: usize,
    /// Latest already-completed submission retained when `!observed` drains
    /// `submissions` during cold cost harvesting, so `finish()` never emits
    /// an empty dummy submission if nothing follows.
    completed_anchor: Option<QueueSubmission>,
}

struct QueuedSubmissions {
    submissions: Issuing,
    kinds: Vec<Vec<(CostKey, u32)>>,
}

impl<'a> Queued<'a> {
    fn new(
        device: &'a seismic_vulkan::Device,
        costs: &'a LaunchCosts<CostKey>,
        watchdog: WatchdogBudget,
        observed: bool,
        device_waits: Vec<DeviceWait>,
    ) -> Self {
        Self {
            device,
            costs,
            watchdog,
            observed,
            open: None,
            gates: Vec::new(),
            host_gated: false,
            device_waits,
            submissions: Issuing::default(),
            kinds: Vec::new(),
            observed_up_to: 0,
            unobserved_submissions: 0,
            completed_anchor: None,
        }
    }

    fn can_harvest(&self) -> bool {
        !self.host_gated && !self.device.has_parked_host_gate()
    }

    fn should_harvest_before_unmeasured(&self, kinds: &[(CostKey, u32)]) -> bool {
        if !self.can_harvest() {
            return false;
        }
        let open_kinds = self.open.as_ref().map(|(_, _, k)| k.as_slice());
        let pending_count = self.unobserved_submissions + usize::from(open_kinds.is_some());
        pending_count >= UNMEASURED_HARVEST_BATCH
            || overlaps_unobserved(kinds, &self.kinds[self.observed_up_to..], open_kinds)
    }

    /// Wait for committed unharvested submissions and teach `self.costs`
    /// immediately so subsequent parts and layers see `measured = true` and
    /// coalesce into batched submissions instead of flooding the Vulkan queue
    /// with 1-launch submissions. Returns `Ok(true)` if any submissions were
    /// harvested.
    fn harvest_unmeasured(&mut self) -> Result<bool, CallError> {
        if !self.can_harvest() {
            return Ok(false);
        }
        self.commit()?;
        if self.submissions.0.len() <= self.observed_up_to {
            return Ok(false);
        }
        let last = self
            .submissions
            .0
            .last()
            .expect("non-empty unharvested submissions");
        last.finish().map_err(CallError::Execution)?;
        observe_submissions(
            self.submissions.0[self.observed_up_to..]
                .iter()
                .zip(&self.kinds[self.observed_up_to..]),
            |submission| match submission {
                QueueSubmission::Measured(submission) => Some(submission.device_seconds()),
                QueueSubmission::Timed(submission) => Some(submission.device_seconds()),
                QueueSubmission::Unmeasured(_) => None,
            },
            |kinds, seconds| self.costs.observe(kinds, seconds),
        )
        .map_err(CallError::Execution)?;
        if self.observed {
            for kinds in &mut self.kinds[self.observed_up_to..] {
                kinds.clear();
            }
            self.observed_up_to = self.submissions.0.len();
        } else {
            self.kinds.clear();
            let last = self.submissions.0.pop();
            self.submissions.0.clear();
            self.completed_anchor = last;
            self.observed_up_to = 0;
        }
        self.unobserved_submissions = 0;
        Ok(true)
    }

    /// Open a batch, which waits on the gates of the boundary before it:
    /// measured where the run is observed or the costs ask
    /// ([`LaunchCosts::measures`], for its first part's `estimate`; a batch
    /// of no part has no work to learn).
    fn open(&mut self, estimate: Option<Option<f64>>) -> Result<(), CallError> {
        let measured = self.observed
            || estimate.is_some_and(|estimate| self.costs.measures(estimate, self.watchdog));
        let mut batch = QueueBatch::new(self.device, measured).map_err(CallError::Execution)?;
        for gate in self.gates.drain(..) {
            batch.wait_timeline(&vulkan_timeline(&gate).gate, gate.value);
        }
        for wait in self.device_waits.drain(..) {
            batch.wait_device_wait(wait);
        }
        self.open = Some((batch, Some(0.0), Vec::new()));
        Ok(())
    }

    /// Stamp one mark in the open batch (an empty one when none is open).
    fn stamp_one(&mut self, stamp: &super::spans::Stamp) -> Result<(), CallError> {
        if self.open.is_none() {
            self.open(None)?;
        }
        let (batch, ..) = self.open.as_mut().expect("a batch is open");
        batch.stamp(vulkan_stamps(stamp), stamp.mark);
        Ok(())
    }

    /// Stamp a boundary's marks in the open batch (an empty one when none is
    /// open), once the work queued before them completes (`spans`).
    fn stamps(&mut self, stamps: &[super::spans::Stamp]) -> Result<(), CallError> {
        if stamps.is_empty() {
            return Ok(());
        }
        if self.open.is_none() {
            self.open(None)?;
        }
        let (batch, ..) = self.open.as_mut().expect("a batch is open");
        for stamp in stamps {
            batch.stamp(vulkan_stamps(stamp), stamp.mark);
        }
        Ok(())
    }

    /// A boundary's timeline operations: its signals end the open batch
    /// (an empty one when none is open), and its gates make the next batch
    /// wait.
    fn timelines(&mut self, operations: &[TimelineOperation]) -> Result<(), CallError> {
        if operations.is_empty() {
            return Ok(());
        }
        if operations
            .iter()
            .any(|operation| operation.action == TimelineAction::Signal)
        {
            if self.open.is_none() {
                self.open(None)?;
            }
            let (batch, ..) = self.open.as_mut().expect("a batch is open");
            for operation in operations {
                if operation.action == TimelineAction::Signal {
                    batch.signal_timeline(&vulkan_timeline(operation).reached, operation.value);
                }
            }
        }
        self.commit()?;
        let has_wait = operations
            .iter()
            .any(|operation| operation.action == TimelineAction::Wait);
        if has_wait {
            self.host_gated = true;
        }
        self.gates.extend(
            operations
                .iter()
                .filter(|operation| operation.action == TimelineAction::Wait)
                .cloned(),
        );
        Ok(())
    }

    /// Queue one launch directly into the open primary batch (used during cold
    /// unmeasured discovery so no throwaway 1-launch secondary command buffers
    /// are allocated while learning `CostKey`s).
    fn add_direct(
        &mut self,
        launch: &DirectLaunch<'_>,
        barrier_before: bool,
        kind: CostKey,
        estimate: Option<f64>,
    ) -> Result<(), CallError> {
        let joins = self
            .open
            .as_ref()
            .is_some_and(|(_, queued, _)| fits_submission(*queued, estimate, self.watchdog));
        if !joins {
            self.commit()?;
            self.open(Some(estimate))?;
        } else if let (Some((QueueBatch::Unmeasured(_), ..)), Some(estimate)) = (&self.open, estimate) {
            self.costs.accrue(estimate);
        }
        let (batch, queued, kinds) = self.open.as_mut().expect("a batch is open");
        batch
            .launch_with_barrier(launch, barrier_before)
            .map_err(CallError::Execution)?;
        *queued = queued
            .zip(estimate)
            .map(|(queued, estimate)| queued + estimate);
        match kinds.iter_mut().find(|(seen, _)| *seen == kind) {
            Some((_, count)) => *count += 1,
            None => kinds.push((kind, 1)),
        }
        Ok(())
    }

    /// Queue `part` of `graph`, having first rewritten the graph's argument
    /// blocks to `rebind` in the same batch, where the replay binds other
    /// storage than the graph; where `stamps` is a sampled run's at the
    /// graph's marks, each stamped at its mark.
    fn add(
        &mut self,
        graph: &mut DirectGraph,
        part: &Part,
        stamps: &[&super::spans::Stamp],
        estimate: Option<f64>,
        rebind: Option<Vec<Vec<u8>>>,
    ) -> Result<(), CallError> {
        let joins = self
            .open
            .as_ref()
            .is_some_and(|(_, queued, _)| fits_submission(*queued, estimate, self.watchdog));
        if !joins {
            self.commit()?;
            self.open(Some(estimate))?;
        } else if let (Some((QueueBatch::Unmeasured(_), ..)), Some(estimate)) = (&self.open, estimate) {
            self.costs.accrue(estimate);
        }
        let (batch, queued, kinds) = self.open.as_mut().expect("a batch is open");
        if let Some(blocks) = rebind {
            batch.rebind(graph, blocks).map_err(CallError::Execution)?;
        }
        let mut next = part.segments.start;
        for &(segment, mark) in part.marks.iter().filter(|_| !stamps.is_empty()) {
            batch.replay_segments(graph, next..segment + 1).map_err(CallError::Execution)?;
            next = segment + 1;
            batch.stamp(vulkan_stamps(stamps[mark]), stamps[mark].mark);
        }
        if next < part.segments.end {
            batch.replay_segments(graph, next..part.segments.end).map_err(CallError::Execution)?;
        }
        *queued = queued
            .zip(estimate)
            .map(|(queued, estimate)| queued + estimate);
        for (kind, count) in &part.kinds {
            match kinds.iter_mut().find(|(queued, _)| queued == kind) {
                Some((_, queued)) => *queued += count,
                None => kinds.push((*kind, *count)),
            }
        }
        Ok(())
    }

    fn commit(&mut self) -> Result<(), CallError> {
        if let Some((batch, _, kinds)) = self.open.take() {
            self.submissions
                .push(batch.commit().map_err(CallError::Execution)?);
            self.kinds.push(kinds);
            self.unobserved_submissions += 1;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<QueuedSubmissions, CallError> {
        self.commit()?;
        if self.submissions.is_empty() {
            if !self.gates.is_empty() {
                // Gates end the list: an empty batch still orders the
                // submission, waits on them and reports its completion.
                self.open(None)?;
                self.commit()?;
            } else if let Some(anchor) = self.completed_anchor.take() {
                // Earlier unmeasured work already completed and taught costs;
                // hand back its final completed submission instead of issuing
                // an extra empty `vkQueueSubmit2`.
                self.submissions.push(anchor);
                self.kinds.push(Vec::new());
            } else {
                // Nothing was queued (no repetition): an empty batch still
                // orders the submission and reports its completion.
                self.open(None)?;
                self.commit()?;
            }
        } else {
            self.completed_anchor = None;
        }
        Ok(QueuedSubmissions {
            submissions: std::mem::take(&mut self.submissions),
            kinds: std::mem::take(&mut self.kinds),
        })
    }
}

/// Queue submissions committed while issuing, not yet handed to a
/// completion. They run on storage the caller regains, so dropped unhanded
/// (issuing unwound) they are waited for.
#[derive(Default)]
struct Issuing(Vec<QueueSubmission>);

impl Issuing {
    fn push(&mut self, submission: QueueSubmission) {
        self.0.push(submission);
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Hand every submission to the work's completion.
    fn into_submission(mut self, feedback: Option<Feedback>) -> VulkanSubmission {
        VulkanSubmission::new(std::mem::take(&mut self.0), feedback)
    }

    /// Issuing failed after these were committed: the uncommitted batch is
    /// discarded, and the committed ones run on as the submission's
    /// completion, which the caller can answer even where one is parked.
    fn failed(self, error: CallError) -> EncodeFailure {
        let committed = (!self.is_empty()).then(|| Committed::Vulkan(self.into_submission(None)));
        EncodeFailure { error, committed }
    }
}

impl Drop for Issuing {
    /// Submissions never handed to a completion end before what they use
    /// is released; a fault ends one as completion does, and the issue
    /// that abandoned them is what their caller reports.
    fn drop(&mut self) {
        for submission in &self.0 {
            match submission.finish() {
                Ok(()) | Err(_) => {}
            }
        }
    }
}

/// What a completed submission teaches its device's launch costs.
struct Feedback {
    costs: Arc<LaunchCosts<CostKey>>,
    kinds: Vec<Vec<(CostKey, u32)>>,
}

/// One unit of native work on Vulkan: either one or more compute queue
/// submissions in commit order, or a side-queue fill-copy batch on
/// `TransferQueue`.
pub(crate) struct VulkanSubmission {
    kind: VulkanSubmissionKind,
}

enum VulkanSubmissionKind {
    Compute {
        submissions: Vec<QueueSubmission>,
        feedback: Mutex<Option<Feedback>>,
    },
    Fill {
        queue: Arc<seismic_vulkan::transfer::TransferQueue>,
        value: u64,
        sync: super::transfer::TransferSync,
    },
}

/// Queue one ungraphed launch into `batch`, splitting into a new queue
/// submission if adding it would exceed [`WatchdogBudget::submission_seconds`]
/// (or either side is unmeasured).
#[allow(clippy::too_many_arguments)]
fn queue_ungraphed_launch<T: Timing>(
    launch: &DirectLaunch<'_>,
    repeating: bool,
    barrier: bool,
    costs: &LaunchCosts<CostKey>,
    watchdog: WatchdogBudget,
    batch: &mut DirectBatch<T>,
    queued: &mut Option<f64>,
    kinds: &mut Vec<(CostKey, u32)>,
    batch_kinds: &mut Vec<Vec<(CostKey, u32)>>,
    submissions: &mut Issuing,
    new_batch: &mut impl FnMut() -> Result<DirectBatch<T>, ExecutionError>,
    wrap: &impl Fn(DirectSubmission<T>) -> QueueSubmission,
) -> Result<(), ExecutionError> {
    let kind = CostKey {
        launch: launch.kind(),
        repeating,
    };
    let estimate = costs.estimate_one(kind);
    if !kinds.is_empty() && !fits_submission(*queued, estimate, watchdog) {
        let next = new_batch()?;
        submissions.push(wrap(std::mem::replace(batch, next).commit()?));
        batch_kinds.push(std::mem::take(kinds));
        *queued = Some(0.0);
    }
    *queued = if kinds.is_empty() {
        estimate
    } else {
        queued.zip(estimate).map(|(queued, estimate)| queued + estimate)
    };
    match kinds.iter_mut().find(|(seen, _)| *seen == kind) {
        Some((_, count)) => *count += 1,
        None => kinds.push((kind, 1)),
    }
    batch.launch_with_barrier(launch, barrier)
}

/// Encode an ungraphed list (timed or plain measured) into one or more queue
/// submissions split at timeline boundaries and whenever adding the next launch
/// would exceed [`WatchdogBudget::submission_seconds`] (or either the batch or
/// launch is unmeasured, matching [`Queued`]). Returns each committed
/// submission's launch kinds so completion teaches [`LaunchCosts`].
#[allow(clippy::too_many_arguments)]
fn encode_ungraphed<T: Timing>(
    list: &impl DispatchList,
    repetitions: usize,
    segments: &[(Range<usize>, usize)],
    encoded: &[Vec<bool>],
    costs: &LaunchCosts<CostKey>,
    watchdog: WatchdogBudget,
    use_asap: bool,
    device_waits: &[DeviceWait],
    submissions: &mut Issuing,
    mut new_batch: impl FnMut() -> Result<DirectBatch<T>, ExecutionError>,
    wrap: impl Fn(DirectSubmission<T>) -> QueueSubmission,
) -> Result<Vec<Vec<(CostKey, u32)>>, CallError> {
    let mut batch = new_batch().map_err(CallError::Execution)?;
    for wait in device_waits {
        match &wait.owner {
            Some(owner) => batch.wait_device_semaphore_owned(wait.semaphore, wait.value, Arc::clone(owner)),
            None => batch.wait_device_semaphore(wait.semaphore, wait.value),
        }
    }
    let mut queued: Option<f64> = Some(0.0);
    let mut kinds: Vec<(CostKey, u32)> = Vec::new();
    let mut batch_kinds: Vec<Vec<(CostKey, u32)>> = Vec::new();
    let schedules: Vec<Vec<LevelLaunch>> = if use_asap {
        segments
            .iter()
            .map(|(calls, _)| hazard::schedule_calls(list, calls.clone(), encoded, &[]).0)
            .collect()
    } else {
        Vec::new()
    };
    for _ in 0..repetitions {
        for (seg_idx, (calls, boundary)) in segments.iter().enumerate() {
            if use_asap {
                let mut first = true;
                each_scheduled_launch(list, calls.start, &schedules[seg_idx], |launch, repeating, barrier| {
                    // The first launch of each segment/repetition must barrier
                    // against any earlier work already recorded in `batch`;
                    // `DirectBatch::launch_with_barrier` elides it when nothing
                    // precedes it in the batch.
                    let barrier = barrier || std::mem::take(&mut first);
                    queue_ungraphed_launch(
                        launch,
                        repeating,
                        barrier,
                        costs,
                        watchdog,
                        &mut batch,
                        &mut queued,
                        &mut kinds,
                        &mut batch_kinds,
                        submissions,
                        &mut new_batch,
                        &wrap,
                    )
                })?;
            } else {
                each_launch(list, calls.clone(), encoded, |launch| match launch {
                    Some((launch, repeating)) => queue_ungraphed_launch(
                        launch,
                        repeating,
                        true,
                        costs,
                        watchdog,
                        &mut batch,
                        &mut queued,
                        &mut kinds,
                        &mut batch_kinds,
                        submissions,
                        &mut new_batch,
                        &wrap,
                    ),
                    None => {
                        batch.skip();
                        Ok(())
                    }
                })?;
            }
            for stamp in list.stamps(*boundary) {
                batch.stamp(vulkan_stamps(stamp), stamp.mark);
            }
            let operations = list.timelines(*boundary);
            if operations.is_empty() {
                continue;
            }
            for operation in operations {
                if operation.action == TimelineAction::Signal {
                    batch.signal_timeline(&vulkan_timeline(operation).reached, operation.value);
                }
            }
            let next = new_batch().map_err(CallError::Execution)?;
            submissions.push(wrap(
                std::mem::replace(&mut batch, next)
                    .commit()
                    .map_err(CallError::Execution)?,
            ));
            batch_kinds.push(std::mem::take(&mut kinds));
            queued = Some(0.0);
            for operation in operations {
                if operation.action == TimelineAction::Wait {
                    batch.wait_timeline(&vulkan_timeline(operation).gate, operation.value);
                }
            }
        }
    }
    submissions.push(wrap(batch.commit().map_err(CallError::Execution)?));
    batch_kinds.push(kinds);
    Ok(batch_kinds)
}

/// One queue submission of a [`VulkanSubmission`]: measured (its device
/// interval read once it completes: its kinds' costs learned from it, a
/// trace placed by it), timed (each launch's device interval read too), or not.
enum QueueSubmission {
    Measured(DirectSubmission<Measured>),
    Timed(DirectSubmission<Timed>),
    Unmeasured(DirectSubmission<Unmeasured>),
}

impl QueueSubmission {
    fn completed(&self) -> Result<bool, ExecutionError> {
        match self {
            Self::Measured(submission) => submission.completed(),
            Self::Timed(submission) => submission.completed(),
            Self::Unmeasured(submission) => submission.completed(),
        }
    }

    fn finish(&self) -> Result<(), ExecutionError> {
        match self {
            Self::Measured(submission) => submission.finish(),
            Self::Timed(submission) => submission.finish(),
            Self::Unmeasured(submission) => submission.finish(),
        }
    }

    fn ended(&self) -> Result<(), ExecutionError> {
        match self {
            Self::Measured(submission) => submission.ended(),
            Self::Timed(submission) => submission.ended(),
            Self::Unmeasured(submission) => submission.ended(),
        }
    }

    fn handed(&self) -> Option<(std::time::Instant, std::time::Instant)> {
        match self {
            Self::Measured(submission) => submission.handed(),
            Self::Timed(submission) => submission.handed(),
            Self::Unmeasured(submission) => submission.handed(),
        }
    }

    fn timeline_wait(&self) -> (seismic_vulkan::vk::Semaphore, u64) {
        match self {
            Self::Measured(submission) => submission.timeline_wait(),
            Self::Timed(submission) => submission.timeline_wait(),
            Self::Unmeasured(submission) => submission.timeline_wait(),
        }
    }

    fn opened(&self) -> Option<(std::time::Instant, seismic_native_target::GateOpening)> {
        match self {
            Self::Measured(submission) => submission.opened(),
            Self::Timed(submission) => submission.opened(),
            Self::Unmeasured(submission) => submission.opened(),
        }
    }

    fn device_seconds(&self) -> Result<f64, ExecutionError> {
        match self {
            Self::Measured(submission) => submission.device_seconds(),
            Self::Timed(submission) => submission.device_seconds(),
            Self::Unmeasured(_) => Err(ExecutionError::SubmissionFailed(
                "an unobserved Vulkan submission's device time was read".into(),
            )),
        }
    }

    fn device_interval(&self, anchor: &TimelineAnchor) -> Result<(f64, f64), ExecutionError> {
        match self {
            Self::Measured(submission) => submission.device_interval(anchor),
            Self::Timed(submission) => submission.device_interval(anchor),
            Self::Unmeasured(_) => Err(ExecutionError::SubmissionFailed(
                "an unobserved Vulkan submission's device time was read".into(),
            )),
        }
    }

    fn launch_intervals(
        &self,
        anchor: &TimelineAnchor,
    ) -> Result<Option<Vec<Option<(f64, f64)>>>, ExecutionError> {
        match self {
            Self::Timed(submission) => submission.launch_intervals(anchor).map(Some),
            Self::Measured(_) => Ok(None),
            Self::Unmeasured(_) => Err(ExecutionError::SubmissionFailed(
                "an unobserved Vulkan submission's device time was read".into(),
            )),
        }
    }
}

/// The open batch of a [`Queued`], measured or not.
enum QueueBatch {
    Measured(DirectBatch<Measured>),
    Unmeasured(DirectBatch<Unmeasured>),
}

impl QueueBatch {
    fn new(device: &seismic_vulkan::Device, measured: bool) -> Result<Self, ExecutionError> {
        Ok(match measured {
            true => Self::Measured(DirectBatch::new(device)?),
            false => Self::Unmeasured(DirectBatch::unmeasured(device)?),
        })
    }

    fn wait_timeline(&mut self, timeline: &HostTimeline<Gate>, value: u64) {
        match self {
            Self::Measured(batch) => batch.wait_timeline(timeline, value),
            Self::Unmeasured(batch) => batch.wait_timeline(timeline, value),
        }
    }

    fn wait_device_wait(&mut self, wait: DeviceWait) {
        match (self, wait.owner) {
            (Self::Measured(batch), Some(owner)) => {
                batch.wait_device_semaphore_owned(wait.semaphore, wait.value, owner)
            }
            (Self::Unmeasured(batch), Some(owner)) => {
                batch.wait_device_semaphore_owned(wait.semaphore, wait.value, owner)
            }
            (Self::Measured(batch), None) => batch.wait_device_semaphore(wait.semaphore, wait.value),
            (Self::Unmeasured(batch), None) => batch.wait_device_semaphore(wait.semaphore, wait.value),
        }
    }

    fn signal_timeline(&mut self, timeline: &HostTimeline<Reached>, value: u64) {
        match self {
            Self::Measured(batch) => batch.signal_timeline(timeline, value),
            Self::Unmeasured(batch) => batch.signal_timeline(timeline, value),
        }
    }

    fn stamp(&mut self, stamps: &seismic_vulkan::direct::Stamps, mark: usize) {
        match self {
            Self::Measured(batch) => batch.stamp(stamps, mark),
            Self::Unmeasured(batch) => batch.stamp(stamps, mark),
        }
    }

    fn launch_with_barrier(
        &mut self,
        launch: &DirectLaunch<'_>,
        barrier_before: bool,
    ) -> Result<(), ExecutionError> {
        match self {
            Self::Measured(batch) => batch.launch_with_barrier(launch, barrier_before),
            Self::Unmeasured(batch) => batch.launch_with_barrier(launch, barrier_before),
        }
    }

    fn replay_segments(&mut self, graph: &DirectGraph, segments: Range<usize>) -> Result<(), ExecutionError> {
        match self {
            Self::Measured(batch) => batch.replay_segments(graph, segments),
            Self::Unmeasured(batch) => batch.replay_segments(graph, segments),
        }
    }

    fn rebind(&mut self, graph: &mut DirectGraph, blocks: Vec<Vec<u8>>) -> Result<(), ExecutionError> {
        match self {
            Self::Measured(batch) => batch.rebind(graph, blocks),
            Self::Unmeasured(batch) => batch.rebind(graph, blocks),
        }
    }

    fn commit(self) -> Result<QueueSubmission, ExecutionError> {
        Ok(match self {
            Self::Measured(batch) => QueueSubmission::Measured(batch.commit()?),
            Self::Unmeasured(batch) => QueueSubmission::Unmeasured(batch.commit()?),
        })
    }
}

/// Encode ordered moves (`super::moves`) as one queue submission of
/// copies and word writes (`DirectBatch::transfer`), which the queue runs
/// after every earlier submission and any fill copies in `after`, with
/// explicit host-gate handling ([`super::moves::MoveSubmitMode`]): refused,
/// nothing submitted, where a step is refused or the submission fails.
pub(super) fn encode_moves_with(
    device: &seismic_vulkan::Device,
    device_id: u64,
    after: &[Arc<dyn crate::completion::DeviceCompletion>],
    steps: &[super::moves::MoveStep<'_>],
    mode: super::moves::MoveSubmitMode,
) -> Result<Option<Committed>, ExecutionError> {
    use super::moves::{MoveStep, MoveSubmitMode};
    use crate::backends::vulkan_transfer_end;
    let (mut copies, mut words) = (Vec::new(), Vec::new());
    for step in steps {
        match *step {
            MoveStep::Copy { source, source_offset, destination, destination_offset, bytes } => {
                copies.push((vulkan_transfer_end(source, source_offset), vulkan_transfer_end(destination, destination_offset), bytes))
            }
            MoveStep::Word { destination, offset, value } => words.push((vulkan_transfer_end(destination, offset), value)),
        }
    }
    let device_waits = collect_device_waits(device_id, after, &[])?;
    let mut batch = match mode {
        MoveSubmitMode::Normal => DirectBatch::unmeasured(device)?,
        MoveSubmitMode::IfUnheld => match DirectBatch::unmeasured_if_unheld(device)? {
            Some(batch) => batch,
            None => return Ok(None),
        },
        MoveSubmitMode::NoHeldWait => DirectBatch::unmeasured_without_held_wait(device)?,
    };
    for wait in device_waits {
        match wait.owner {
            Some(owner) => batch.wait_device_semaphore_owned(wait.semaphore, wait.value, owner),
            None => batch.wait_device_semaphore(wait.semaphore, wait.value),
        }
    }
    batch.transfer(&copies, &words)?;
    let submission = match mode {
        MoveSubmitMode::Normal | MoveSubmitMode::NoHeldWait => QueueSubmission::Unmeasured(batch.commit()?),
        MoveSubmitMode::IfUnheld => match batch.commit_if_unheld()? {
            Some(submission) => QueueSubmission::Unmeasured(submission),
            None => return Ok(None),
        },
    };
    Ok(Some(Committed::Vulkan(VulkanSubmission::new(vec![submission], None))))
}

/// Encode a batch of byte copies on Vulkan: on `side_family` via
/// `TransferQueue::copy_after` when the device exposes a side queue (waiting
/// on compute readers in `after` at `TRANSFER` so no slot is overwritten until
/// the final reader retires, and returning a timeline-semaphore-backed
/// `TransferSync`), or on the compute queue via `DirectBatch::transfer` on
/// single-queue Vulkan devices.
pub(super) fn encode_fill_copies(
    device: &seismic_vulkan::Device,
    fill_queue_slot: &Mutex<Option<Arc<VulkanFillQueue>>>,
    device_id: u64,
    after: &[Arc<dyn crate::completion::DeviceCompletion>],
    runs: &[super::FillCopyRun<'_>],
) -> Result<Committed, EncodeFailure> {
    use crate::backends::vulkan_transfer_end;
    let device_waits = collect_device_waits(device_id, after, &[])
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    if !device.has_side_queue() {
        let copies = runs
            .iter()
            .filter(|run| run.bytes > 0)
            .map(|run| {
                (
                    vulkan_transfer_end(run.source.allocation(), run.source.byte_offset() + run.source_offset),
                    vulkan_transfer_end(
                        run.destination.allocation(),
                        run.destination.byte_offset() + run.destination_offset,
                    ),
                    run.bytes,
                )
            })
            .collect::<Vec<_>>();
        let mut batch = DirectBatch::unmeasured(device)
            .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
        for wait in device_waits {
            match wait.owner {
                Some(owner) => batch.wait_device_semaphore_owned(wait.semaphore, wait.value, owner),
                None => batch.wait_device_semaphore(wait.semaphore, wait.value),
            }
        }
        batch
            .transfer(&copies, &[])
            .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
        let submission = QueueSubmission::Unmeasured(
            batch
                .commit()
                .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?,
        );
        return Ok(Committed::Vulkan(VulkanSubmission::new(vec![submission], None)));
    }
    let fill_queue = {
        let mut slot = fill_queue_slot
            .lock()
            .expect("vulkan fill queue lock is never poisoned");
        if let Some(existing) = slot.as_ref() {
            Arc::clone(existing)
        } else {
            let queue = Arc::new(
                seismic_vulkan::transfer::TransferQueue::new(device)
                    .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?,
            );
            let created = Arc::new(VulkanFillQueue {
                queue,
                producer_queue_id: super::transfer::next_queue_id(),
                next: std::sync::atomic::AtomicU64::new(1),
            });
            *slot = Some(Arc::clone(&created));
            created
        }
    };
    let items: Vec<seismic_vulkan::transfer::TransferItem<'_>> = runs
        .iter()
        .map(|run| {
            seismic_vulkan::transfer::TransferItem::Run(seismic_vulkan::transfer::TransferRun {
                source: vulkan_transfer_end(run.source.allocation(), run.source.byte_offset() + run.source_offset),
                destination: vulkan_transfer_end(
                    run.destination.allocation(),
                    run.destination.byte_offset() + run.destination_offset,
                ),
                bytes: run.bytes,
            })
        })
        .collect();
    let raw_waits: Vec<(seismic_vulkan::vk::Semaphore, u64)> = device_waits
        .iter()
        .map(|wait| (wait.semaphore, wait.value))
        .collect();
    let wait_owners: Vec<Arc<dyn std::any::Any + Send + Sync>> = device_waits
        .into_iter()
        .filter_map(|wait| wait.owner)
        .collect();
    // Caller holds `device.native.order`, serializing value assignment and
    // submission on `fill_queue` so timeline values are strictly increasing.
    let value = fill_queue.next.load(std::sync::atomic::Ordering::Relaxed);
    fill_queue
        .queue
        .copy_after(&items, value, &raw_waits, wait_owners)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    fill_queue
        .next
        .store(value + 1, std::sync::atomic::Ordering::Relaxed);
    let sync = super::transfer::TransferSync::from_vulkan_queue(
        device_id,
        fill_queue.producer_queue_id,
        value,
        Arc::clone(&fill_queue.queue),
    );
    Ok(Committed::Vulkan(VulkanSubmission::fill(
        Arc::clone(&fill_queue.queue),
        value,
        sync,
    )))
}

/// Record measured device durations for completed submissions into launch cost
/// feedback, skipping unmeasured submissions (`None`) and propagating any
/// execution error (notably `ExecutionError::DeviceLost` from post-completion
/// timestamp queries) instead of swallowing it.
fn observe_submissions<S, K>(
    entries: impl IntoIterator<Item = (S, K)>,
    mut measure: impl FnMut(S) -> Option<Result<f64, ExecutionError>>,
    mut record: impl FnMut(K, f64),
) -> Result<(), ExecutionError> {
    for (submission, kinds) in entries {
        if let Some(seconds) = measure(submission) {
            record(kinds, seconds?);
        }
    }
    Ok(())
}

impl VulkanSubmission {
    fn new(submissions: Vec<QueueSubmission>, feedback: Option<Feedback>) -> Self {
        assert!(
            !submissions.is_empty(),
            "VulkanSubmission::new precondition: at least one queue submission"
        );
        Self {
            kind: VulkanSubmissionKind::Compute {
                submissions,
                feedback: Mutex::new(feedback),
            },
        }
    }

    fn fill(
        queue: Arc<seismic_vulkan::transfer::TransferQueue>,
        value: u64,
        sync: super::transfer::TransferSync,
    ) -> Self {
        Self {
            kind: VulkanSubmissionKind::Fill { queue, value, sync },
        }
    }

    /// The `(semaphore, value, owner)` timeline wait for this submission when
    /// its signal is already submitted to a Vulkan queue (never parked behind
    /// a host gate).
    pub(crate) fn ready_timeline_wait(
        &self,
    ) -> Option<(
        seismic_vulkan::vk::Semaphore,
        u64,
        Option<Arc<dyn std::any::Any + Send + Sync>>,
    )> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => {
                let last = submissions.last().expect("a Vulkan submission has a queue submission");
                last.handed().is_some().then(|| {
                    let (semaphore, value) = last.timeline_wait();
                    (semaphore, value, None)
                })
            }
            VulkanSubmissionKind::Fill { queue, value, .. } => Some((
                queue.semaphore(),
                *value,
                Some(queue.semaphore_owner() as Arc<dyn std::any::Any + Send + Sync>),
            )),
        }
    }

    /// The `TransferSync` handle if this submission is a side-queue fill copy.
    #[allow(dead_code)]
    pub(crate) fn transfer_sync(&self) -> Option<super::transfer::TransferSync> {
        match &self.kind {
            VulkanSubmissionKind::Compute { .. } => None,
            VulkanSubmissionKind::Fill { sync, .. } => Some(sync.clone()),
        }
    }

    /// Teach the launch costs once, after completion, propagating any execution
    /// error (notably `ExecutionError::DeviceLost` from post-completion
    /// timestamp queries) so a hung submission fails immediately instead of
    /// misattributing the device loss to a subsequent op or transfer.
    fn observe(&self) -> Result<(), ExecutionError> {
        let VulkanSubmissionKind::Compute { submissions, feedback } = &self.kind else {
            return Ok(());
        };
        let Some(feedback) = feedback
            .lock()
            .expect("submission feedback lock is never poisoned")
            .take()
        else {
            return Ok(());
        };
        observe_submissions(
            submissions.iter().zip(&feedback.kinds),
            |submission| match submission {
                QueueSubmission::Measured(submission) => Some(submission.device_seconds()),
                QueueSubmission::Timed(submission) => Some(submission.device_seconds()),
                QueueSubmission::Unmeasured(_) => None,
            },
            |kinds, seconds| feedback.costs.observe(kinds, seconds),
        )
    }

    /// Whether every queue submission completed, without waiting: the last
    /// completes after every earlier one, and a refusal or the device's
    /// loss reaches it too.
    pub(crate) fn completed(&self) -> Result<bool, ExecutionError> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => {
                let complete = submissions
                    .last()
                    .expect("a Vulkan submission has a queue submission")
                    .completed()?;
                if complete {
                    self.observe()?;
                }
                Ok(complete)
            }
            VulkanSubmissionKind::Fill { queue, value, .. } => queue.reached(*value),
        }
    }

    pub(crate) fn finish(&self) -> Result<(), ExecutionError> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => {
                for submission in submissions {
                    submission.finish()?;
                }
                self.observe()?;
                Ok(())
            }
            VulkanSubmissionKind::Fill { queue, value, .. } => {
                while !queue.wait(*value, std::time::Duration::from_secs(1))? {}
                Ok(())
            }
        }
    }

    /// Wait for every handed-over device submission through this batch to end,
    /// ignoring transient refusals of unissued batches that never ran.
    pub(crate) fn ended(&self) -> Result<(), ExecutionError> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => {
                for submission in submissions {
                    submission.ended()?;
                }
                Ok(())
            }
            VulkanSubmissionKind::Fill { queue, value, .. } => {
                while !queue.wait(*value, std::time::Duration::from_secs(1))? {}
                Ok(())
            }
        }
    }

    pub(crate) fn device_seconds(&self) -> Result<f64, ExecutionError> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => {
                submissions.iter().try_fold(0.0, |total, submission| {
                    Ok(total + submission.device_seconds()?)
                })
            }
            VulkanSubmissionKind::Fill { .. } => Err(ExecutionError::SubmissionFailed(
                "a Vulkan fill copy submission has no compute timestamps".into(),
            )),
        }
    }

    pub(crate) fn device_interval(
        &self,
        anchor: &TimelineAnchor,
    ) -> Result<(f64, f64), ExecutionError> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => {
                let (start, _) = submissions[0].device_interval(anchor)?;
                let (_, end) = submissions
                    .last()
                    .expect("a Vulkan submission has a queue submission")
                    .device_interval(anchor)?;
                Ok((start, end))
            }
            VulkanSubmissionKind::Fill { .. } => Err(ExecutionError::SubmissionFailed(
                "a Vulkan fill copy submission has no compute timestamps".into(),
            )),
        }
    }

    /// Each queue submission's hand-off to the queue and device interval,
    /// on the anchor's host clock, in commit order. Reading its interval
    /// waits for its completion, and a completed one was handed over.
    pub(crate) fn queue_submissions(
        &self,
        anchor: &TimelineAnchor,
    ) -> Result<Vec<super::trace::TracedQueueSubmission>, ExecutionError> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => submissions
                .iter()
                .map(|submission| {
                    let device = submission.device_interval(anchor)?;
                    let (handed, taken) = submission
                        .handed()
                        .expect("a completed queue submission was handed to the queue");
                    let opened = submission
                        .opened()
                        .map(|(at, opening)| (super::trace::host_seconds_at(at), opening));
                    Ok(super::trace::TracedQueueSubmission {
                        handed: super::trace::host_seconds_at(handed),
                        taken: super::trace::host_seconds_at(taken),
                        opened,
                        device,
                    })
                })
                .collect(),
            VulkanSubmissionKind::Fill { .. } => Err(ExecutionError::SubmissionFailed(
                "a Vulkan fill copy submission has no compute timestamps".into(),
            )),
        }
    }

    /// Per-launch intervals of a timed submission: one queue submission,
    /// or one per timeline segment, each timing its own launches in order.
    pub(crate) fn launch_intervals(
        &self,
        anchor: &TimelineAnchor,
    ) -> Result<Option<Vec<Option<(f64, f64)>>>, ExecutionError> {
        match &self.kind {
            VulkanSubmissionKind::Compute { submissions, .. } => {
                let mut intervals = Vec::new();
                for submission in submissions {
                    let Some(own) = submission.launch_intervals(anchor)? else {
                        return Ok(None);
                    };
                    intervals.extend(own);
                }
                Ok(Some(intervals))
            }
            VulkanSubmissionKind::Fill { .. } => Ok(None),
        }
    }
}

/// The semaphores of the timeline an operation bound on this device: a
/// signal raises its `reached`, a wait waits on its `gate`
/// (`VulkanTimeline`).
/// A stamp's Vulkan stamps.
fn vulkan_stamps(stamp: &super::spans::Stamp) -> &seismic_vulkan::direct::Stamps {
    let super::spans::Stamps::Vulkan(stamps) = &*stamp.stamps else {
        unreachable!("a run's stamps are of its own device");
    };
    stamps
}

fn vulkan_timeline(operation: &TimelineOperation) -> &VulkanTimeline {
    let TimelineKind::Vulkan(timeline) = operation.timeline.kind() else {
        unreachable!("a run binds timelines of its own device");
    };
    timeline
}

/// A launch of call `index` as it is encoded: `None` when inactive, left
/// out by `encoded`, or empty ([`super::LaunchGeometry::is_empty`]): an
/// empty launch does no device work, so no path records or dispatches it.
fn encoded_launch(
    launch: Option<super::LaunchGeometry>,
    encoded: &[Vec<bool>],
    index: usize,
    ordinal: usize,
) -> Option<super::LaunchGeometry> {
    launch.filter(|launch| encoded[index][ordinal] && !launch.is_empty())
}

/// Visit every launch of `schedule` (with offsets relative to `base`) in
/// scheduled order, passing whether it belongs to a multi-round `repeat`
/// dispatch (`rounds > 1`) and whether a compute barrier must precede it.
fn each_scheduled_launch(
    list: &impl DispatchList,
    base: usize,
    schedule: &[LevelLaunch],
    mut visit: impl FnMut(&DirectLaunch<'_>, bool, bool) -> Result<(), ExecutionError>,
) -> Result<(), CallError> {
    each_scheduled_launch_call(list, base, schedule, |launch, repeating, barrier| {
        visit(launch, repeating, barrier).map_err(CallError::Execution)
    })
}

fn each_scheduled_launch_call(
    list: &impl DispatchList,
    base: usize,
    schedule: &[LevelLaunch],
    mut visit: impl FnMut(&DirectLaunch<'_>, bool, bool) -> Result<(), CallError>,
) -> Result<(), CallError> {
    let mut buffers = Vec::new();
    let mut typed = Vec::new();
    for &LevelLaunch { offset, ordinal, barrier, .. } in schedule {
        let index = base + offset;
        buffers.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        let NativeRoute::Vulkan { launches, .. } = &dispatch.kernel.route else {
            unreachable!("one device has one native route");
        };
        typed.clear();
        typed.extend(
            buffers
                .iter()
                .map(|(allocation, offset)| (vulkan_buffer(allocation), *offset)),
        );
        let scalars = dispatch
            .kernel
            .scalar_slots()
            .map(|slots| (vulkan_buffer(slots), 0));
        let launch = dispatch.launches[ordinal]
            .expect("scheduled launch is active and non-empty");
        let (module, function) = launches.launch(ordinal);
        let direct = DirectLaunch {
            module,
            function,
            buffers: &typed,
            words: super::word_bytes(dispatch.words),
            scalar_results: scalars,
            groups: launch.groups,
            grid: launch.grid.map(|buffer| typed[dispatch.kernel.argument(usize::from(buffer))]),
        };
        visit(&direct, dispatch.rounds > 1, barrier)?;
    }
    Ok(())
}

/// Visit every launch of the calls `calls` of one pass over `list` in
/// order; `None` for a launch not encoded ([`encoded_launch`]).
fn each_launch(
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
    mut visit: impl FnMut(Option<(&DirectLaunch<'_>, bool)>) -> Result<(), ExecutionError>,
) -> Result<(), CallError> {
    let mut buffers = Vec::new();
    let mut typed = Vec::new();
    for index in calls {
        buffers.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        let NativeRoute::Vulkan { launches, .. } = &dispatch.kernel.route else {
            unreachable!("one device has one native route");
        };
        typed.clear();
        typed.extend(
            buffers
                .iter()
                .map(|(allocation, offset)| (vulkan_buffer(allocation), *offset)),
        );
        let scalars = dispatch
            .kernel
            .scalar_slots()
            .map(|slots| (vulkan_buffer(slots), 0));
        let repeating = dispatch.rounds > 1;
        for ordinal in dispatch.kernel.implementation.dispatch_order(dispatch.rounds) {
            let launch = encoded_launch(dispatch.launches[ordinal], encoded, index, ordinal).map(|launch| {
                let (module, function) = launches.launch(ordinal);
                DirectLaunch {
                    module,
                    function,
                    buffers: &typed,
                    words: super::word_bytes(dispatch.words),
                    scalar_results: scalars,
                    groups: launch.groups,
                    grid: launch.grid.map(|buffer| typed[dispatch.kernel.argument(usize::from(buffer))]),
                }
            });
            visit(launch.as_ref().map(|launch| (launch, repeating))).map_err(CallError::Execution)?;
        }
    }
    Ok(())
}

/// Every buffer `(identity, offset, extent, address)` `calls` of `list` bind,
/// in dispatch order, which with the sealed plans fix every argument block of
/// their graph; every indirect grid `(identity, offset, extent, address)` in
/// launch order (an indirect dispatch bakes its grid's `vk::Buffer` into the
/// secondary command buffers, so that is part of the graph's shape); plus
/// deduplicated non-owning weak dependencies for all bound allocations and for
/// indirect-grid allocations specifically.
fn bindings(
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
) -> (Vec<u64>, Vec<u64>, Vec<WeakDep>, Vec<WeakDep>) {
    let mut bound = Vec::new();
    let mut grids = Vec::new();
    let mut deps = Vec::new();
    let mut seen_deps = std::collections::HashSet::new();
    let mut indirect_deps = Vec::new();
    let mut seen_indirect = std::collections::HashSet::new();
    let mut buffers: Vec<(&Allocation, u64)> = Vec::new();
    let mut views: Vec<(u64, Option<(u64, WeakDep)>)> = Vec::new();
    for index in calls {
        buffers.clear();
        views.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        list.buffer_views(index, &mut views);
        for (i, &(allocation, offset)) in buffers.iter().enumerate() {
            let dep: WeakDep = allocation.weak();
            if seen_deps.insert(dep.as_ptr() as *const () as usize) {
                deps.push(dep);
            }
            let (view_bytes, suballoc_id) = match views.get(i) {
                Some((bytes, Some((lease_id, sub_dep)))) => {
                    if seen_deps.insert(sub_dep.as_ptr() as *const () as usize) {
                        deps.push(sub_dep.clone());
                    }
                    (*bytes, *lease_id)
                }
                Some((bytes, None)) => (*bytes, 0),
                None => (allocation.bytes(), 0),
            };
            bound.extend([
                allocation.identity(),
                suballoc_id,
                offset,
                view_bytes,
                vulkan_buffer(allocation).address() + offset,
            ]);
        }
        if let Some(slots) = dispatch.kernel.scalar_slots() {
            let dep: WeakDep = slots.weak();
            if seen_deps.insert(dep.as_ptr() as *const () as usize) {
                deps.push(dep);
            }
            bound.extend([
                slots.identity(),
                slots.bytes(),
                vulkan_buffer(slots).address(),
            ]);
        }
        for ordinal in dispatch.kernel.implementation.dispatch_order(dispatch.rounds) {
            if let Some(grid) =
                encoded_launch(dispatch.launches[ordinal], encoded, index, ordinal).and_then(|launch| launch.grid)
            {
                let arg = dispatch.kernel.argument(usize::from(grid));
                let (allocation, offset) = buffers[arg];
                let dep: WeakDep = allocation.weak();
                if seen_indirect.insert(dep.as_ptr() as *const () as usize) {
                    indirect_deps.push(dep);
                }
                let (view_bytes, suballoc_id) = match views.get(arg) {
                    Some((bytes, Some((lease_id, sub_dep)))) => {
                        if seen_indirect.insert(sub_dep.as_ptr() as *const () as usize) {
                            indirect_deps.push(sub_dep.clone());
                        }
                        (*bytes, *lease_id)
                    }
                    Some((bytes, None)) => (*bytes, 0),
                    None => (allocation.bytes(), 0),
                };
                grids.extend([
                    allocation.identity(),
                    suballoc_id,
                    offset,
                    view_bytes,
                    vulkan_buffer(allocation).address() + offset,
                ]);
            }
        }
    }
    (bound, grids, deps, indirect_deps)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only an active, encoded launch with work is encoded: an empty grid or
    /// an empty group is left out like an inactive launch, so recording,
    /// rebinding and the graph's shape all see the same launches.
    #[test]
    fn empty_launches_are_not_encoded() {
        let launch = |groups, threads| {
            Some(super::super::LaunchGeometry { groups, grid: None, barrier: None, threads, shared_bytes: 0 })
        };
        let encoded = vec![vec![true, false]];
        let work = launch([2, 1, 1], [32, 1, 1]);
        assert_eq!(encoded_launch(work, &encoded, 0, 0), work);
        assert_eq!(encoded_launch(work, &encoded, 0, 1), None);
        assert_eq!(encoded_launch(None, &encoded, 0, 0), None);
        assert_eq!(encoded_launch(launch([0, 1, 1], [32, 1, 1]), &encoded, 0, 0), None);
        assert_eq!(encoded_launch(launch([2, 1, 1], [0, 1, 1]), &encoded, 0, 0), None);
    }

    /// Parts and marks each end a segment, once where they meet; a mark is
    /// held by the part it ends or lies in, and one before any launch makes
    /// an empty segment it follows.
    #[test]
    fn marks_end_segments_of_the_parts_they_lie_in() {
        let (ends, parts) = located(&[0..4, 4..9], &[2, 4, 6]);
        assert_eq!(ends, [2, 4, 6, 9]);
        assert_eq!(parts, [(0..2, vec![(0, 0), (1, 1)]), (2..4, vec![(2, 2)])]);
        let (ends, parts) = located(&[0..3], &[0]);
        assert_eq!(ends, [0, 3]);
        assert_eq!(parts, [(0..2, vec![(0, 0)])]);
        assert_eq!(located(&[0..0], &[]), (vec![0], vec![(0..1, Vec::new())]));
    }

    /// A batch is measured where its kinds are unmeasured, and otherwise
    /// once a submission's worth of estimated work went unmeasured, joined
    /// parts' work counted with the opening part's.
    #[test]
    fn a_batch_is_measured_once_a_submissions_worth_of_work_went_unmeasured() {
        let costs = LaunchCosts::<u32>::default();
        assert!(costs.measures(None, WatchdogBudget::from_watchdog_seconds(2.0)), "unmeasured kinds are measured");
        assert!(!costs.measures_within(Some(0.04), Some(0.1)));
        costs.accrue(0.04);
        assert!(costs.measures_within(Some(0.03), Some(0.1)), "0.11 s went unmeasured");
        assert!(!costs.measures_within(Some(0.05), Some(0.1)), "the count starts again");
        assert!(!costs.measures_within(Some(5.0), None), "unbounded headless budget does not force re-measurement");
    }

    #[test]
    fn unmeasured_launches_are_divided_alone() {
        assert_eq!(divide(&[None, None, None], Some(0.1)), vec![0..1, 1..2, 2..3]);
        assert_eq!(
            divide(&[Some(0.01), None, Some(0.01), Some(0.01)], Some(0.1)),
            vec![0..1, 1..2, 2..4]
        );
    }

    #[test]
    fn measured_launches_are_grouped_within_the_budget() {
        assert_eq!(divide(&[Some(0.001); 50], Some(0.1)), vec![0..50]);
        assert_eq!(
            divide(&[Some(0.04), Some(0.04), Some(0.04), Some(0.04)], Some(0.1)),
            vec![0..2, 2..4]
        );
        // A launch beyond the budget stands alone.
        assert_eq!(
            divide(&[Some(0.01), Some(0.5), Some(0.01)], Some(0.1)),
            vec![0..1, 1..2, 2..3]
        );
        // Measured repeat rounds coalesce within the watchdog budget instead of
        // forcing a separate queue submission per microsecond round, and still
        // split whenever accumulated estimated time exceeds the watchdog budget
        // or when a round is unmeasured.
        assert_eq!(
            divide(&[Some(0.001), Some(0.001), Some(0.001), Some(0.001), Some(0.001)], Some(0.1)),
            vec![0..5]
        );
        assert!(divide(&[], Some(0.1)).is_empty());
        // Unbounded headless compute budget never splits measured launches.
        assert_eq!(
            divide(&[Some(0.5), Some(0.5), Some(0.5)], None),
            vec![0..3]
        );
    }

    #[test]
    fn watchdog_budget_scales_with_driver_timeout_and_supports_headless_unbounded() {
        let tdr = WatchdogBudget::from_watchdog_seconds(2.0);
        assert_eq!(tdr.submission_seconds, Some(0.1));
        assert_eq!(tdr.division_limit_seconds, Some(0.4));

        let amdgpu = WatchdogBudget::from_watchdog_seconds(10.0);
        assert_eq!(amdgpu.submission_seconds, Some(0.5));
        assert_eq!(amdgpu.division_limit_seconds, Some(2.0));

        let unbounded = WatchdogBudget::unbounded();
        assert_eq!(unbounded.submission_seconds, None);
        assert_eq!(unbounded.division_limit_seconds, None);
        assert_eq!(WatchdogBudget::from_watchdog_seconds(0.0), unbounded);

        assert_eq!(parse_amdgpu_lockup_timeout("10000\n"), AmdgpuLockupTimeout::FiniteSeconds(10.0));
        assert_eq!(parse_amdgpu_lockup_timeout("0\n"), AmdgpuLockupTimeout::Disabled);
        assert_eq!(
            parse_amdgpu_lockup_timeout("10000,10000,10000,5000"),
            AmdgpuLockupTimeout::FiniteSeconds(5.0)
        );
        assert_eq!(parse_amdgpu_lockup_timeout("0,0,0,0"), AmdgpuLockupTimeout::Disabled);
        assert_eq!(parse_amdgpu_lockup_timeout(""), AmdgpuLockupTimeout::Unspecified);
        assert_eq!(parse_amdgpu_lockup_timeout("\n"), AmdgpuLockupTimeout::Unspecified);
        assert_eq!(parse_amdgpu_lockup_timeout(" , "), AmdgpuLockupTimeout::Unspecified);
        assert_eq!(parse_amdgpu_lockup_timeout("0,bogus"), AmdgpuLockupTimeout::Unspecified);

        // Empty/unspecified amdgpu lockup_timeout retains a safe finite budget
        // and still splits long repeated submissions instead of coalescing
        // past the kernel scheduler watchdog.
        let empty_budget = WatchdogBudget::from_amdgpu_lockup_timeout("");
        assert_eq!(empty_budget, tdr);
        assert_eq!(
            divide(&[Some(0.06), Some(0.06), Some(0.06), Some(0.06)], empty_budget.submission_seconds),
            vec![0..1, 1..2, 2..3, 3..4]
        );
        assert_eq!(
            divide(&[Some(0.04), Some(0.04), Some(0.04), Some(0.04)], empty_budget.submission_seconds),
            vec![0..2, 2..4]
        );
        assert_eq!(WatchdogBudget::from_amdgpu_lockup_timeout("0\n"), unbounded);

        // Intel Linux DRM `xe` (`job_timeout_ms`) and `i915`
        // (`preempt_timeout_ms` / `heartbeat_interval_ms`) watchdog parsing
        // (Issues #693/#724):
        assert_eq!(
            parse_intel_drm_timeouts(&["5000\n"], &[]),
            IntelWatchdogTimeout::FiniteSeconds(5.0)
        );
        let xe = WatchdogBudget::from_intel_drm_timeouts(&["5000\n"], &[], 5.0);
        assert_eq!(xe.submission_seconds, Some(0.25));
        assert_eq!(xe.division_limit_seconds, Some(1.0));

        assert_eq!(
            parse_intel_drm_timeouts(&[], &["640\n", "2500\n"]),
            IntelWatchdogTimeout::FiniteSeconds(0.64)
        );
        let i915 = WatchdogBudget::from_intel_drm_timeouts(&[], &["640\n", "2500\n"], 0.64);
        assert_eq!(i915.submission_seconds, Some(0.032));
        assert_eq!(i915.division_limit_seconds, Some(0.128));

        // Disabling preempt_timeout_ms (0) while keeping heartbeat_interval_ms
        // still preserves the finite heartbeat watchdog.
        assert_eq!(
            parse_intel_drm_timeouts(&[], &["0\n", "2500\n"]),
            IntelWatchdogTimeout::FiniteSeconds(2.5)
        );
        // Only explicit 0 across all readable engines disables the watchdog.
        assert_eq!(
            parse_intel_drm_timeouts(&["0\n"], &[]),
            IntelWatchdogTimeout::Disabled
        );
        assert_eq!(
            WatchdogBudget::from_intel_drm_timeouts(&["0\n"], &[], 5.0),
            unbounded
        );
        // Unreadable/empty sysfs falls back to conservative finite budget
        // instead of unbounded.
        assert_eq!(
            parse_intel_drm_timeouts(&[], &[]),
            IntelWatchdogTimeout::Unspecified
        );
        assert_eq!(
            WatchdogBudget::from_intel_drm_timeouts(&[], &[], 0.64),
            WatchdogBudget::from_watchdog_seconds(0.64)
        );
    }

    #[test]
    fn costs_learn_unmeasured_kinds_and_scale_measured_ones() {
        let costs = LaunchCosts::<u32>::default();
        assert_eq!(costs.estimate(&[(1, 1)]), None);
        costs.observe(&[(1, 1)], 0.02);
        costs.observe(&[(2, 1)], 0.01);
        assert_eq!(
            costs.estimates(&[1, 2, 3]),
            vec![Some(0.02), Some(0.01), None]
        );
        // Four launches of kind 1 and two of kind 2 estimated 0.1 s took
        // 0.2 s: both kinds double.
        costs.observe(&[(1, 4), (2, 2)], 0.2);
        let estimate = costs.estimate(&[(1, 1), (2, 1)]).expect("both measured");
        assert!((estimate - 0.06).abs() < 1e-12);
        // Repeated launches of one kind share the measured time.
        costs.observe(&[(3, 4)], 0.08);
        assert!((costs.estimate(&[(3, 1)]).expect("measured") - 0.02).abs() < 1e-12);
        // An early-returning repeat round or short-context call never shrinks
        // an existing watchdog safety bound.
        costs.observe(&[(3, 1)], 0.00001);
        assert!((costs.estimate(&[(3, 1)]).expect("measured") - 0.02).abs() < 1e-12);
    }

    #[test]
    fn counted_kinds_keep_first_use_order() {
        assert_eq!(counted(&[3, 1, 3, 3, 2, 1]), vec![(3, 3), (1, 2), (2, 1)]);
    }

    #[test]
    fn fits_submission_splits_unmeasured_and_over_budget_launches() {
        let costs = LaunchCosts::<u32>::default();
        assert_eq!(costs.estimate_one(1), None);
        assert!(!fits_submission_within(Some(0.01), None, Some(0.1)));
        assert!(!fits_submission_within(None, Some(0.01), Some(0.1)));
        assert!(!fits_submission_within(None, None, Some(0.1)));
        costs.observe(&[(1, 1)], 0.04);
        assert_eq!(costs.estimate_one(1), Some(0.04));
        assert!(fits_submission_within(Some(0.04), costs.estimate_one(1), Some(0.1)));
        assert!(!fits_submission_within(Some(0.08), costs.estimate_one(1), Some(0.1)));
        // Unbounded headless budget admits any two measured launches together.
        assert!(fits_submission_within(Some(5.0), costs.estimate_one(1), None));
        assert!(!fits_submission_within(Some(5.0), None, None));
    }

    #[test]
    fn collect_device_waits_rejects_foreign_and_non_vulkan_sync() {
        let foreign = super::super::transfer::TransferSync::cpu_for_test(99, 1);
        let err = collect_device_waits(42, &[], &[foreign])
            .err()
            .expect("foreign-device sync must be rejected");
        assert!(err.to_string().contains("belongs to device 99"));

        let non_vulkan = super::super::transfer::TransferSync::cpu_for_test(42, 1);
        let err = collect_device_waits(42, &[], &[non_vulkan])
            .err()
            .expect("non-Vulkan sync must be rejected");
        assert!(err.to_string().contains("not backed by a Vulkan timeline semaphore"));
    }

    #[test]
    fn repeating_cost_key_isolates_single_round_from_multi_round_estimates() {
        let costs = LaunchCosts::<(u64, bool)>::default();
        let single = (1u64, false);
        let repeating = (1u64, true);
        // A fast single-round call (e.g. m512-c0) must not populate the cost
        // estimate for multi-round calls sharing the same pipeline and grid.
        costs.observe(&[(single, 1)], 0.002);
        assert_eq!(costs.estimate_one(single), Some(0.002));
        assert_eq!(costs.estimate_one(repeating), None);
        assert!(!fits_submission_within(Some(0.002), costs.estimate_one(repeating), Some(0.1)));
    }

    /// Issue #571 regression: `observe_submissions` records measured durations,
    /// cleanly skips unmeasured submissions, and propagates `DeviceLost` (or
    /// any execution error) instead of swallowing it via `.ok()`.
    #[test]
    fn observe_submissions_propagates_device_lost_and_skips_unmeasured() {
        let costs = LaunchCosts::<u32>::default();

        // Healthy measured + unmeasured entries succeed and record only measured entries.
        let entries = [
            (Some(Ok(0.015)), vec![(1u32, 1u32)]),
            (None, vec![(2, 1)]),
            (Some(Ok(0.030)), vec![(3, 1)]),
        ];
        observe_submissions(entries, |reading| reading, |kinds, secs| {
            costs.observe(&kinds, secs);
        })
        .expect("healthy and unmeasured submissions succeed");
        assert_eq!(costs.estimate_one(1), Some(0.015));
        assert_eq!(costs.estimate_one(2), None);
        assert_eq!(costs.estimate_one(3), Some(0.030));

        // DeviceLost from a post-completion timestamp read propagates immediately
        // instead of being swallowed and attributed to a later submission.
        let mut recorded = Vec::new();
        let entries = [
            (Some(Ok(0.01)), 10u32),
            (
                Some(Err(ExecutionError::DeviceLost(
                    "vkGetQueryPoolResults: VK_NOT_READY".into(),
                ))),
                11,
            ),
            (Some(Ok(0.02)), 12),
        ];
        let err = observe_submissions(entries, |reading| reading, |kind, secs| {
            recorded.push((kind, secs));
        })
        .expect_err("DeviceLost must propagate out of observe");
        assert!(matches!(err, ExecutionError::DeviceLost(_)), "{err:?}");
        assert_eq!(
            recorded,
            vec![(10, 0.01)],
            "must stop observing immediately on DeviceLost"
        );
    }

    #[test]
    fn overlaps_unobserved_detects_repeated_unmeasured_cost_keys() {
        let pending = vec![vec![(1u32, 1u32)], vec![(2, 1)]];
        let open = [(3u32, 1u32)];
        assert!(overlaps_unobserved(&[(1, 1)], &pending, Some(&open)));
        assert!(overlaps_unobserved(&[(3, 1)], &pending, Some(&open)));
        assert!(!overlaps_unobserved(&[(4, 1)], &pending, Some(&open)));
        assert!(!overlaps_unobserved(&[(4, 1)], &[], None));
    }
}
