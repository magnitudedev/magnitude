//! CUDA submission of native dispatch lists.
//!
//! A submission of sealed graph runs (one run, or a sequence of runs
//! submitted together) replays CUDA graphs: one per run, launched with one
//! driver call, which holds the timeline nodes inside the run as nodes of
//! its own. A graph is keyed by
//! its shape (`ReplayKeys`): the run's layout, the calls' place in it and
//! the launches its slot's graph of the layout holds (`LayoutForms`: every
//! launch any plan of the layout the slot runs makes), never the class or
//! the storage they bind. Its arguments are the plan's sealed words and
//! geometry plus the buffer addresses the run binds, and its nodes are
//! enabled where the run makes and encodes their launches; a replay binding
//! other parameters than the graph's sets the changed launches' first
//! (`DirectGraph::bind`). Per-step values never live in
//! arguments: host-written inputs are written into each run's upload region,
//! which the graph addresses. A graph's launches run in stream order, a
//! chain.
//!
//! A timeline node inside a run (`graph_segments`) is a node of its graph,
//! in its chain (`timeline_nodes`): a wait on a gate's host word, or a write
//! of a signal's, each bound to the run's word and value as its launches
//! are (`DirectGraph::bind_word`), so a block's run is one graph whatever
//! parks, publications and waits it holds. A write's waiters wake as it
//! lands (`DirectBatch::replay`).
//!
//! A graph is instantiated as a run first needs one ([`record_run`]), of
//! its layout over placeholder storage, only once the device's queued work
//! has drained (`Replays::record`'s `prepare`): the driver holds the context
//! while instantiation waits on the device, so behind a parked kernel it
//! would hold every other thread's driver calls, a park's answer among them
//! (a transfer), until the park gave up. A run takes a graph bound to its
//! storage, else one whose launches completed (`DirectGraph::idle`), so
//! setting its parameters waits for no device work.
//!
//! Standalone calls and every launch of a launch-detail trace (timed one by
//! one) run launch by launch, in stream order. A launched plan's run
//! (`NativeGraphDraft::seal_launched`: per-use work whose shapes no load
//! enumerates) runs launch by launch in its place among the graphs of its
//! submission, and its slots instantiate nothing.
//!
//! A span mark inside a graph (`spans`) is a node of it, in its chain, which
//! a sampled run sets to stamp its events, its identity part of what the
//! graph binds.
//!
//! Native work runs on one of two streams: compute, or fill beside it
//! (`NativeQueue::Fill`), whose moves overlap compute and whose spinning
//! waits hold only later fills. A submission's stream first waits on the
//! end events of the other stream's submissions it must follow by what it
//! touches (`Allocation::queue_order`, `cuStreamWaitEvent`).
//!
//! A timeline boundary between runs, or in a list launched call by call
//! (`timeline`), divides the calls: at it the stream waits on a gate's host
//! word (`cuStreamWaitValue32`) or writes a signal's
//! (`cuStreamWriteValue32`).

use super::graph_replays::{ReplayUpdate, Replays, Shaped, TakenGraphs, WeakDep};
use super::timeline::{TimelineAction, TimelineKind, TimelineNode, TimelineOperation};
use super::{graph_segments, DispatchList, EncodeFailure, Encoding, NativeRoute, ReplayKeys};
use crate::api::CallError;
use crate::completion::{Committed, DeviceCompletion};
use sha2::{Digest, Sha256};
use crate::backends::cuda_buffer;
use crate::storage::Allocation;
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::graph_cost::GraphCensus;
use seismic_cuda::direct::{DirectBatch, DirectGraph, DirectGraphBuilder, DirectLaunch, DirectSubmission, HostWord};
use seismic_cuda::NativeStream;
use seismic_lang::registry::BackendName;
use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

type Executor = seismic_cuda::Executor;

/// A device's CUDA graphs of sealed-plan submissions.
pub(crate) type CudaReplays = Replays<DirectGraph>;

impl super::graph_replays::RecordedGraph for DirectGraph {
    fn census(&self) -> GraphCensus {
        DirectGraph::census(self)
    }
    fn idle(&self) -> Result<bool, CallError> {
        DirectGraph::idle(self).map_err(CallError::Execution)
    }
    /// An update of a graph in flight waits for it on the host (20.5 µs a
    /// launch against 2.0 µs, `graph_cost::graph_update_cost_probe`).
    fn updates_in_flight() -> bool {
        seismic_lang::registry::BackendName::Cuda.graphs_update_in_flight()
    }
    /// Recorded over placeholder storage ([`record_run`]).
    fn recorded_bound() -> bool {
        false
    }
}

pub(super) fn commit_batch_error(error: ExecutionError) -> CallError {
    match error {
        // `DirectBatch::commit()` returns `IssueAndCompletionFailed` when
        // issued work could not be fenced and fallback `stream.synchronize()`
        // also failed; surface as `CallError::Unfenced` so callers quarantine
        // `BindingLease` and mirrors poison their staging slots.
        ExecutionError::IssueAndCompletionFailed { issue, completion } => CallError::Unfenced {
            issue: Box::new(CallError::Execution(*issue)),
            fence: *completion,
        },
        other => CallError::Execution(other),
    }
}

fn commit_batch(batch: DirectBatch) -> Result<Committed, EncodeFailure> {
    batch
        .commit()
        .map(Committed::Cuda)
        .map_err(|error| EncodeFailure::uncommitted(commit_batch_error(error)))
}

/// Encode `work` on its queue's stream (the compute stream, or the fill
/// stream beside it), after the work of the other stream it follows: a
/// replay when the list is made of sealed plans and is not timed, else
/// launch by launch, its graphs kept within `budget`. A failure after work
/// was issued abandons the batch: the issued work runs on, fenced by the
/// abandoned submission.
pub(super) fn encode(
    device: &seismic_cuda::Device,
    replays: &CudaReplays,
    budget: GraphCensus,
    native: &super::NativeState,
    work: &Encoding<'_, impl DispatchList>,
) -> Result<Committed, EncodeFailure> {
    let stream = match work.queue {
        super::NativeQueue::Compute => NativeStream::Compute,
        super::NativeQueue::Fill => NativeStream::Fill,
    };
    let mut batch = if work.timed.is_some() {
        DirectBatch::timed(device, stream)
    } else if work.observed {
        DirectBatch::new(device, stream)
    } else {
        DirectBatch::unobserved(device, stream)
    }
    .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    // Nothing is issued yet: a failed wait abandons no work, and `DirectBatch`
    // defers its `start` event until `issue` begins so upstream cross-stream
    // and DMA transfer waits are excluded from `device_seconds()`.
    follow_fences(&mut batch, work.after)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    for sync in work.after_transfers {
        if sync.id().device_id != work.device_id {
            return Err(EncodeFailure::uncommitted(CallError::Execution(
                ExecutionError::SubmissionFailed(format!(
                    "transfer sync {:?} belongs to device {}, not CUDA device {}",
                    sync.id(),
                    sync.id().device_id,
                    work.device_id,
                )),
            )));
        }
        let Some(event) = sync.cuda_event() else {
            return Err(EncodeFailure::uncommitted(CallError::Execution(
                ExecutionError::SubmissionFailed(format!(
                    "transfer sync {:?} is not backed by a CUDA event",
                    sync.id(),
                )),
            )));
        };
        batch
            .follow_event(event)
            .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    }
    let is_whole_step = work.list.has_cuda_external_ops();
    let issued = issue(&mut batch, device, replays, budget, native, work);
    // Any batch that issued host-gated work (whole-step external ops OR native
    // `TimelineNode::Wait` / `TimelineNode::Park` graphs/waits) MUST use
    // `commit_no_sync` / `abandon_no_sync` so an end-event recording failure
    // after launching a parked graph NEVER synchronously blocks on the parked
    // stream.
    let no_sync = is_whole_step || batch.is_host_gated();
    match issued {
        Ok(()) => {
            if no_sync {
                batch
                    .commit_no_sync()
                    .map(Committed::Cuda)
                    .map_err(|fence| {
                        // GPU work may already be in flight and parked on a
                        // host gate/timeline; retain backings across Drop and
                        // return `Unfenced` immediately without deadlocking on sync.
                        std::mem::forget(Arc::clone(work.retained));
                        EncodeFailure::uncommitted(CallError::Unfenced {
                            issue: Box::new(CallError::Execution(fence.clone())),
                            fence,
                        })
                    })
            } else {
                commit_batch(batch)
            }
        }
        Err(error) => {
            let abandoned = if no_sync {
                batch.abandon_no_sync()
            } else {
                batch.abandon()
            };
            Err(match abandoned {
                Ok(Some(fenced)) if is_whole_step => {
                    // A partial prefix of a host-gated whole-step sequence was
                    // already enqueued (e.g., `start_gate` was issued before a
                    // later barrier failed). NEVER wrap this in `committed: Some`
                    // (which `EncodeFailure::completion` would surface as `Ok`
                    // and trick the coordinator into opening `start_gate`!).
                    // Retain backings and return `Unfenced` immediately so the
                    // coordinator quarantines cleanly without deadlocking peers.
                    std::mem::forget(Arc::clone(work.retained));
                    std::mem::forget(fenced);
                    EncodeFailure::uncommitted(CallError::Unfenced {
                        issue: Box::new(error),
                        fence: ExecutionError::SubmissionFailed(
                            "partial whole-step sequence enqueued before failure".into(),
                        ),
                    })
                }
                Ok(fenced) => EncodeFailure {
                    error,
                    committed: fenced.map(Committed::Cuda),
                },
                // The stream was waited for (or skipped sync for host-gated
                // work): retain backings if host-gated and report Unfenced.
                Err(fence) => {
                    if no_sync {
                        std::mem::forget(Arc::clone(work.retained));
                    }
                    EncodeFailure::uncommitted(CallError::Unfenced {
                        issue: Box::new(error),
                        fence,
                    })
                }
            })
        }
    }
}

/// Encode ordered moves (`super::moves`) on the compute stream, after
/// `after` (the fill stream's work they follow), each step's ends at the
/// device addresses `address` names: refused where none of them was
/// issued.
///
/// # Panics
/// Where issuing failed after a step was issued (`super::moves::submit`).
pub(super) fn encode_moves(
    device: &seismic_cuda::Device,
    after: &[Arc<dyn DeviceCompletion>],
    steps: &[super::moves::MoveStep<'_>],
    address: impl Fn(&Arc<Allocation>, u64) -> u64,
) -> Result<Committed, ExecutionError> {
    use super::moves::MoveStep;
    let _no_host_gated = device.drain_host_gated_flights();
    let mut batch = DirectBatch::unobserved(device, NativeStream::Compute)?;
    follow_fences(&mut batch, after)?;
    for (index, step) in steps.iter().enumerate() {
        let issued = match *step {
            MoveStep::Copy { source, source_offset, destination, destination_offset, bytes } => {
                batch.copy(address(destination, destination_offset), address(source, source_offset), bytes)
            }
            MoveStep::Word { destination, offset, value } => batch.write_u64(address(destination, offset), value),
        };
        if let Err(error) = issued {
            assert!(index == 0, "invariant violated: ordered moves failed after {index} of them were issued: {error}");
            // Only waits on the fill stream were issued: the batch ends
            // behind them.
            drop(batch.abandon());
            return Err(error);
        }
    }
    let committed = batch
        .commit()
        .unwrap_or_else(|error| panic!("invariant violated: ordered moves were issued but their end was not recorded: {error}"));
    Ok(Committed::Cuda(committed))
}

/// Encode a batch of host-to-device (`cuMemcpyHtoDAsync`) and device-to-device
/// (`cuMemcpyDtoDAsync`) byte copies on `NativeStream::Fill`, after `after`
/// (cross-queue fences from `Allocation::queue_order`), ending with
/// `cuEventRecord` (`DirectBatch::commit`) so subsequent compute work reading
/// the written allocations waits via `DirectBatch::follow` (`cuStreamWaitEvent`).
pub(super) fn encode_fill_copies(
    device: &seismic_cuda::Device,
    after: &[Arc<dyn DeviceCompletion>],
    runs: &[super::FillCopyRun<'_>],
) -> Result<Committed, EncodeFailure> {
    enum CheckedCopy {
        Upload { source: *const u8, destination: u64, bytes: u64 },
        Within { source: u64, destination: u64, bytes: u64 },
    }
    let refused = |why: &str| EncodeFailure::uncommitted(CallError::Execution(ExecutionError::SubmissionFailed(why.into())));
    let mut checked = Vec::with_capacity(runs.len());
    for run in runs {
        if run.bytes == 0 {
            continue;
        }
        let src_buf = cuda_buffer(run.source.allocation());
        let dst_buf = cuda_buffer(run.destination.allocation());
        let src_off = run.source.byte_offset() + run.source_offset;
        let dst_off = run.destination.byte_offset() + run.destination_offset;
        let dst_ptr = dst_buf.pointer() + dst_off;
        let src_host = run.source.allocation().storage().host_address();
        let dst_host = run.destination.allocation().storage().host_address();
        match (src_host, dst_host) {
            (Some(mapped), None) => {
                let offset = usize::try_from(src_off).map_err(|_| refused("fill copy source offset exceeds host address space"))?;
                // SAFETY: `src_off + run.bytes <= source.byte_len()` was verified by the caller.
                let source = unsafe { mapped.as_ptr().add(offset) };
                checked.push(CheckedCopy::Upload { source, destination: dst_ptr, bytes: run.bytes });
            }
            (None, None) => {
                checked.push(CheckedCopy::Within {
                    source: src_buf.pointer() + src_off,
                    destination: dst_ptr,
                    bytes: run.bytes,
                });
            }
            (_, Some(_)) => {
                return Err(refused("fill DMA destination must be device memory"));
            }
        }
    }
    let mut batch = DirectBatch::unobserved(device, NativeStream::Fill)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    follow_fences(&mut batch, after)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    for step in checked {
        let issued = match step {
            // SAFETY: caller retains every source and destination allocation until completion.
            CheckedCopy::Upload { source, destination, bytes } => unsafe { batch.upload(destination, source, bytes) },
            CheckedCopy::Within { source, destination, bytes } => batch.copy(destination, source, bytes),
        };
        if let Err(error) = issued {
            let error = CallError::Execution(error);
            return Err(match batch.abandon() {
                Ok(fenced) => EncodeFailure { error, committed: fenced.map(Committed::Cuda) },
                Err(fence) => EncodeFailure::uncommitted(CallError::Unfenced { issue: Box::new(error), fence }),
            });
        }
    }
    commit_batch(batch)
}

/// Encode a single host-to-device upload mirror copy (`cuMemcpyHtoDAsync`) on
/// `NativeStream::Compute`, ordered after `after`.
pub(super) fn encode_upload_mirror(
    device: &seismic_cuda::Device,
    after: &[Arc<dyn DeviceCompletion>],
    host: &Allocation,
    device_alloc: &Allocation,
    bytes: u64,
) -> Result<Committed, EncodeFailure> {
    let src_host = host
        .storage()
        .host_address()
        .expect("upload mirror source is pinned host memory")
        .as_ptr()
        .cast_const();
    let dst_ptr = cuda_buffer(device_alloc).pointer();
    let mut batch = DirectBatch::unobserved(device, NativeStream::Compute)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    follow_fences(&mut batch, after)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    // SAFETY: caller fences `host` and `device_alloc` until this submission completes.
    if let Err(error) = unsafe { batch.upload(dst_ptr, src_host, bytes) } {
        let error = CallError::Execution(error);
        return Err(match batch.abandon() {
            Ok(fenced) => EncodeFailure { error, committed: fenced.map(Committed::Cuda) },
            Err(fence) => EncodeFailure::uncommitted(CallError::Unfenced { issue: Box::new(error), fence }),
        });
    }
    commit_batch(batch)
}

/// One segment of a sealed-plan submission: its work (if any) and the
/// boundary after it whose stamps and timelines follow.
struct Segment<'l> {
    work: SegmentWork<'l>,
    boundary: usize,
}

enum SegmentWork<'l> {
    Empty,
    Direct {
        calls: Range<usize>,
        host_gated: bool,
    },
    Graphed(GraphedSegment<'l>),
}

/// A graphed run segment resolved to its shape and recorded graph identity.
struct GraphedSegment<'l> {
    calls: Range<usize>,
    words: Vec<(&'l HostWord, u32)>,
    shaped: Shaped,
    identity: u64,
}

/// Issue `work` on `batch`'s stream.
fn issue(
    batch: &mut DirectBatch,
    device: &seismic_cuda::Device,
    replays: &CudaReplays,
    budget: GraphCensus,
    native: &super::NativeState,
    work: &Encoding<'_, impl DispatchList>,
) -> Result<(), CallError> {
    let Encoding { list, repetitions, retained, leading_copies, .. } = *work;
    let issue_leading_copies = |batch: &mut DirectBatch| -> Result<(), CallError> {
        for copy in leading_copies {
            if copy.bytes == 0 {
                continue;
            }
            let src_ptr = cuda_buffer(&copy.source).pointer() + copy.source_offset;
            let dst_ptr = cuda_buffer(&copy.destination).pointer() + copy.destination_offset;
            batch
                .copy(dst_ptr, src_ptr, copy.bytes)
                .map_err(CallError::Execution)?;
        }
        Ok(())
    };
    let timed = work.timed.is_some();
    // Which launches the run encodes, by their conditions' words as the host
    // holds them now: a graph records every launch a call can make, and
    // runs those encoded.
    let encoded = list.encoded();
    if (list.has_cuda_external_ops() || timed)
        && list
            .runs()
            .is_some_and(|runs| runs.iter().any(|run| segment_is_host_gated(run, &run.calls)))
    {
        // Classify native `Park` / `Wait` runs BEFORE routing into
        // `issue_whole_sequence` (which falls back to `launch_direct_whole_sequence`
        // for sequences carrying native timelines) or the timed fallback, so
        // `batch.mark_host_gated()` preserves WDDM driver-memory exclusion even
        // when accompanying external ops are ungated copies.
        batch.mark_host_gated();
    }
    if list.has_cuda_external_ops() {
        return issue_whole_sequence(
            batch,
            device,
            replays,
            native,
            list,
            &encoded,
            repetitions,
            timed,
            retained,
            issue_leading_copies,
        );
    }
    match list.runs().filter(|_| !timed) {
        Some(runs) => {
            // Each run's calls are one graph of their shape, its timeline
            // nodes inside it, instantiated with the run's slot
            // ([`instantiate`]), except a launched plan's, launched call by
            // call in their place; the stream waits on or writes the words
            // of the boundaries between graphs.
            let keys = ReplayKeys { runs, encoded: None };
            let (segments, _taken_guard) = plan_segments(device, replays, budget, list, &keys, &encoded, retained)?;
            issue_leading_copies(batch)?;
            for _ in 0..repetitions {
                for segment in &segments {
                    match &segment.work {
                        SegmentWork::Empty => {}
                        SegmentWork::Direct { calls, host_gated } => {
                            if *host_gated {
                                batch.mark_host_gated();
                            }
                            launch_direct_segment(batch, list, calls.clone(), &encoded)?
                        }
                        SegmentWork::Graphed(graph) => replay_segment(batch, device, replays, list, &keys, &encoded, graph)?,
                    }
                    stamps(batch, list.stamps(segment.boundary))?;
                    timelines(batch, list.timelines(segment.boundary))?;
                }
            }
        }
        None => {
            let segments = graph_segments(list, None);
            issue_leading_copies(batch)?;
            for _ in 0..repetitions {
                for (calls, boundary) in &segments {
                    launch(batch, list, calls.clone(), &encoded)?;
                    stamps(batch, list.stamps(*boundary))?;
                    timelines(batch, list.timelines(*boundary))?;
                }
            }
        }
    }
    Ok(())
}

/// Sentinel second key word distinguishing whole-sequence graphs with embedded
/// external CUDA ops from single-run `P = 1` graphs (whose second word is a
/// call index `calls.start`).
const WHOLE_SEQUENCE_KEY_SENTINEL: u64 = u64::MAX;

/// Issue a sequence carrying embedded `DirectExternalOp`s as ONE whole-sequence
/// `DirectGraph` (1 `cuGraphLaunch` per submission), strictly authorized by the
/// sequence's private `GraphHold` budget (`list.whole_step_hold_budget()`),
/// falling back to direct stream-ordered execution when timed, ungraphed,
/// unauthorized (`None`), or private hold capacity is insufficient.
#[allow(clippy::too_many_arguments)]
fn issue_whole_sequence(
    batch: &mut DirectBatch,
    device: &seismic_cuda::Device,
    replays: &CudaReplays,
    native: &super::NativeState,
    list: &impl DispatchList,
    encoded: &[Vec<bool>],
    repetitions: usize,
    timed: bool,
    retained: &Arc<dyn Any + Send + Sync>,
    issue_leading_copies: impl FnOnce(&mut DirectBatch) -> Result<(), CallError>,
) -> Result<(), CallError> {
    let Some(private_budget) = list.whole_step_hold_budget() else {
        native.record_whole_step_direct_fallback();
        issue_leading_copies(batch)?;
        for _ in 0..repetitions {
            launch_direct_whole_sequence(batch, list, encoded)?;
        }
        return Ok(());
    };
    let Some(runs) = list.runs().filter(|runs| {
        !timed
            && !runs.is_empty()
            && !runs.iter().any(|run| run.launched || !run.timelines.is_empty())
            && !list.has_timelines()
    }) else {
        native.record_whole_step_direct_fallback();
        issue_leading_copies(batch)?;
        for _ in 0..repetitions {
            launch_direct_whole_sequence(batch, list, encoded)?;
        }
        return Ok(());
    };

    let seq_launches: u64 = runs
        .iter()
        .flat_map(|run| run.graph.form.iter())
        .map(|&mask| u64::from(mask.count_ones()))
        .sum::<u64>()
        + runs
            .iter()
            .filter(|run| {
                run.mirrors_upload
                    && !run.calls.is_empty()
                    && list.upload_mirror(run.calls.start).is_some()
            })
            .count() as u64
        + (0..=list.count())
            .map(|b| list.cuda_external_ops(b).len() as u64)
            .sum::<u64>();
    let incoming = GraphCensus::launch(0)
        .times(seq_launches)
        .and_then(GraphCensus::graph);
    if !incoming.is_some_and(|c| c.within(private_budget)) {
        native.record_whole_step_direct_fallback();
        issue_leading_copies(batch)?;
        for _ in 0..repetitions {
            launch_direct_whole_sequence(batch, list, encoded)?;
        }
        return Ok(());
    }

    let whole_census = incoming.expect("checked within private_budget above");
    let graph_cost = runs
        .first()
        .map_or(seismic_native_target::graph_cost::GraphCost::None, |run| {
            super::graph::layout_graph_cost_and_census(&run.graph).0
        });
    let whole_shaped = shaped_whole_sequence_for_device(Some(device), list, &runs, encoded);
    let (taken, _taken_guard) = replays.record_or_direct(
        std::slice::from_ref(&whole_shaped),
        private_budget,
        graph_cost,
        |_| whole_census,
        retained,
        || device.drain().map_err(CallError::Execution),
        |_| record_whole_sequence(device, list, &runs, encoded).map_err(CallError::Execution),
    )?;
    issue_leading_copies(batch)?;
    for _ in 0..repetitions {
        match taken[0] {
            Some(identity) => {
                native.record_whole_step_replay();
                replays.replay(
                    &whole_shaped,
                    identity,
                    |graph, update| {
                        if update == ReplayUpdate::Launches {
                            bind_whole_sequence(device, graph, list, &runs, encoded)?;
                        }
                        Ok(())
                    },
                    |graph| batch.replay(graph).map_err(CallError::Execution),
                )?;
            }
            None => {
                native.record_whole_step_direct_fallback();
                launch_direct_whole_sequence(batch, list, encoded)?;
            }
        }
    }
    Ok(())
}

/// Compute the exact [`GraphCensus`] required to record `list` as one
/// whole-sequence CUDA graph (`None` if `list` is ineligible or overflows).
pub(super) fn whole_sequence_census(list: &impl DispatchList) -> Option<GraphCensus> {
    if list.has_timelines() {
        return None;
    }
    let runs = list.runs().filter(|runs| {
        !runs.is_empty() && !runs.iter().any(|run| run.launched || !run.timelines.is_empty())
    })?;
    let seq_launches: u64 = runs
        .iter()
        .flat_map(|run| run.graph.form.iter())
        .map(|&mask| u64::from(mask.count_ones()))
        .sum::<u64>()
        + runs
            .iter()
            .filter(|run| {
                run.mirrors_upload
                    && !run.calls.is_empty()
                    && list.upload_mirror(run.calls.start).is_some()
            })
            .count() as u64
        + (0..=list.count())
            .map(|b| list.cuda_external_ops(b).len() as u64)
            .sum::<u64>();
    GraphCensus::launch(0)
        .times(seq_launches)
        .and_then(GraphCensus::graph)
}

/// Compile a standalone whole-sequence `DirectGraph` for an immutable
/// `CompiledWholeStep` replay descriptor, strictly honoring `budget` (returns
/// `Ok(None)` if the graph does not fit `budget` or is not eligible).
pub(super) fn compile_whole_sequence(
    device: &seismic_cuda::Device,
    budget: GraphCensus,
    list: &impl DispatchList,
) -> Result<Option<DirectGraph>, CallError> {
    let Some(incoming) = whole_sequence_census(list) else {
        tracing::warn!(
            has_timelines = list.has_timelines(),
            runs = list.runs().map_or(0, |r| r.len()),
            "CUDA compile_whole_sequence refused: sequence ineligible for whole-sequence capture"
        );
        return Ok(None);
    };
    if !incoming.within(budget) {
        tracing::warn!(
            ?incoming,
            ?budget,
            "CUDA compile_whole_sequence refused: graph census exceeds private hold budget"
        );
        return Ok(None);
    }
    let Some(runs) = list.runs() else {
        tracing::warn!("CUDA compile_whole_sequence refused: DispatchList::runs() unavailable");
        return Ok(None);
    };
    let encoded = list.encoded();
    device.drain().map_err(CallError::Execution)?;
    match record_whole_sequence(device, list, &runs, &encoded) {
        Ok(graph) => Ok(Some(graph)),
        Err(
            ref e @ (ExecutionError::DeviceRefused { .. }
            | ExecutionError::AllocationCapacity { .. }),
        ) => {
            tracing::warn!(
                ?incoming,
                "CUDA compile_whole_sequence capacity refusal during instantiate/upload: {e}"
            );
            Ok(None)
        }
        Err(e) => Err(CallError::Execution(e)),
    }
}

/// Compute the exact [`GraphCensus`] required to record a multi-lane
/// [`super::graph::DagNodeSpec`] DAG (`None` if ineligible or overflows).
pub(super) fn whole_sequence_dag_census(
    list: &impl DispatchList,
    dag_ops: &[super::graph::DagNodeSpec],
) -> Option<GraphCensus> {
    use super::graph::DagNodeSpec;

    if dag_ops.is_empty() || list.has_timelines() {
        return None;
    }
    let runs = list.runs()?;
    if runs.iter().any(|run| run.launched || !run.timelines.is_empty()) {
        return None;
    }
    let mut covered_runs = vec![false; runs.len()];
    let mut launches = 0u64;
    for spec in dag_ops {
        match spec {
            DagNodeSpec::Run { run_range, .. } => {
                if run_range.end > runs.len() {
                    return None;
                }
                for run_idx in run_range.clone() {
                    if covered_runs[run_idx] {
                        return None;
                    }
                    covered_runs[run_idx] = true;
                    let run = &runs[run_idx];
                    launches = launches.checked_add(
                        run.graph
                            .form
                            .iter()
                            .map(|&mask| u64::from(mask.count_ones()))
                            .sum::<u64>(),
                    )?;
                    if run.mirrors_upload
                        && !run.calls.is_empty()
                        && list.upload_mirror(run.calls.start).is_some()
                    {
                        launches = launches.checked_add(1)?;
                    }
                }
            }
            DagNodeSpec::PassThrough { .. } => {}
            DagNodeSpec::Kernel { .. } => {
                launches = launches.checked_add(1)?;
            }
            DagNodeSpec::BatchMemOp { ops, .. } => {
                if ops.is_empty() {
                    return None;
                }
                launches = launches.checked_add(1)?;
            }
            DagNodeSpec::MemcpyDtoH { bytes, .. } | DagNodeSpec::MemcpyHtoD { bytes, .. } => {
                if *bytes == 0 {
                    return None;
                }
                launches = launches.checked_add(1)?;
            }
        }
    }
    if !covered_runs.into_iter().all(|c| c) {
        return None;
    }
    GraphCensus::launch(0)
        .times(launches)
        .and_then(GraphCensus::graph)
}

/// Compile a standalone multi-lane DAG `DirectGraph` for an immutable
/// `CompiledWholeStep` replay descriptor, strictly honoring `budget` (returns
/// `Ok(None)` if the graph does not fit `budget` or is not eligible).
pub(super) fn compile_whole_dag_sequence(
    device: &seismic_cuda::Device,
    budget: GraphCensus,
    list: &impl DispatchList,
    dag_ops: &[super::graph::DagNodeSpec],
) -> Result<Option<DirectGraph>, CallError> {
    let Some(incoming) = whole_sequence_dag_census(list, dag_ops) else {
        tracing::warn!(
            dag_ops = dag_ops.len(),
            runs = list.runs().map_or(0, |r| r.len()),
            has_timelines = list.has_timelines(),
            "CUDA compile_whole_dag_sequence refused: sequence ineligible or census overflow"
        );
        return Ok(None);
    };
    if !incoming.within(budget) {
        tracing::warn!(
            ?incoming,
            ?budget,
            "CUDA compile_whole_dag_sequence refused: graph census exceeds private hold budget"
        );
        return Ok(None);
    }
    let Some(runs) = list.runs() else {
        tracing::warn!("CUDA compile_whole_dag_sequence refused: DispatchList::runs() unavailable");
        return Ok(None);
    };
    let encoded = list.encoded();
    device.drain().map_err(CallError::Execution)?;
    match record_whole_dag_sequence(device, list, &runs, &encoded, dag_ops) {
        Ok(graph) => Ok(Some(graph)),
        Err(
            ref e @ (ExecutionError::DeviceRefused { .. }
            | ExecutionError::AllocationCapacity { .. }),
        ) => {
            tracing::warn!(
                ?incoming,
                "CUDA compile_whole_dag_sequence capacity refusal during instantiate/upload: {e}"
            );
            Ok(None)
        }
        Err(e) => Err(CallError::Execution(e)),
    }
}

/// Record ONE multi-lane CUDA `DirectGraph` from `dag_ops`, preserving
/// cross-run `DagOrder` hazard tracking on shared mutable `Allocation`s while
/// allowing independent lanes (e.g. TX/RX Copy-Engine and peer microbatch SM
/// compute) to run concurrently.
fn record_whole_dag_sequence(
    device: &seismic_cuda::Device,
    list: &impl DispatchList,
    runs: &[super::PlanRun],
    encoded: &[Vec<bool>],
    dag_ops: &[super::graph::DagNodeSpec],
) -> Result<DirectGraph, ExecutionError> {
    use super::graph::DagNodeSpec;

    assert!(device.idle()?, "a graph is recorded only with no device work queued");
    let mut builder = DirectGraphBuilder::new(device)?;
    let mut dag = super::hazard::DagOrder::default();
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut accesses = Vec::new();
    let mut after = Vec::new();
    let mut kernel_tokens: Vec<seismic_cuda::DagToken> = Vec::new();
    let mut kernel_pdl_eligible: Vec<bool> = Vec::new();
    let mut spec_sinks: Vec<Vec<seismic_cuda::DagToken>> = Vec::with_capacity(dag_ops.len());
    let mut incoming: Vec<seismic_cuda::DagToken> = Vec::new();

    let collect_deps = |deps: &[usize],
                        spec_sinks: &[Vec<seismic_cuda::DagToken>],
                        into: &mut Vec<seismic_cuda::DagToken>| {
        into.clear();
        for &dep in deps {
            for &tok in &spec_sinks[dep] {
                if !into.contains(&tok) {
                    into.push(tok);
                }
            }
        }
    };

    for spec in dag_ops {
        match spec {
            DagNodeSpec::PassThrough { deps } => {
                collect_deps(deps, &spec_sinks, &mut incoming);
                spec_sinks.push(incoming.clone());
            }
            DagNodeSpec::Kernel { op, deps } => {
                collect_deps(deps, &spec_sinks, &mut incoming);
                let tok = builder.push_kernel_deps(op, &incoming)?;
                spec_sinks.push(vec![tok]);
            }
            DagNodeSpec::BatchMemOp { ops, deps } => {
                collect_deps(deps, &spec_sinks, &mut incoming);
                let tok = builder.push_batch_mem_op_deps(ops, &incoming)?;
                spec_sinks.push(vec![tok]);
            }
            DagNodeSpec::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
                deps,
            } => {
                collect_deps(deps, &spec_sinks, &mut incoming);
                let tok = builder.push_memcpy_dtoh(*dst_host as *mut u8, *src_dev, *bytes, &incoming)?;
                spec_sinks.push(vec![tok]);
            }
            DagNodeSpec::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
                deps,
            } => {
                collect_deps(deps, &spec_sinks, &mut incoming);
                let tok = builder.push_memcpy_htod(*dst_dev, *src_host as *const u8, *bytes, &incoming)?;
                spec_sinks.push(vec![tok]);
            }
            DagNodeSpec::Run { run_range, deps } => {
                collect_deps(deps, &spec_sinks, &mut incoming);
                let mut cur_incoming = incoming.clone();
                for run_idx in run_range.clone() {
                    let run = &runs[run_idx];
                    if run.mirrors_upload && !run.calls.is_empty() {
                        if let Some((host, device_alloc, bytes)) = list.upload_mirror(run.calls.start) {
                            let src_host = host
                                .storage()
                                .host_address()
                                .expect("upload mirror source is pinned host memory")
                                .as_ptr()
                                .cast_const();
                            let dst_device = cuda_buffer(device_alloc).pointer();
                            let upload_tok = builder.upload_deps(
                                dst_device,
                                src_host,
                                bytes.max(1),
                                &cur_incoming,
                            )?;
                            cur_incoming = vec![upload_tok];
                        }
                    }
                    let run_first_node = kernel_tokens.len();
                    let mut scope_floor = None;
                    let mut scope_sinks = Vec::new();
                    let mut has_intra_outgoing: Vec<bool> = Vec::new();
                    for index in run.calls.clone() {
                        let local_idx = index - run.calls.start;
                        let mask = run.graph.form[local_idx];
                        if mask == 0 {
                            continue;
                        }
                        buffers.clear();
                        let dispatch = list.dispatch(index, &mut buffers);
                        reaches.clear();
                        list.reaches(index, &mut reaches);
                        accesses.clear();
                        super::hazard::dispatch_accesses(&dispatch, &reaches, &mut accesses);
                        for ordinal in (0..u64::BITS as usize).filter(|&ordinal| holds(mask, ordinal)) {
                            let alone = dispatch
                                .launches
                                .get(ordinal)
                                .copied()
                                .flatten()
                                .is_some_and(|l| l.barrier.is_some());
                            let node_idx = kernel_tokens.len();
                            let pure_raw_pdl = dag.place_next_scoped(
                                node_idx,
                                &accesses,
                                alone,
                                run_first_node,
                                &mut scope_floor,
                                &mut scope_sinks,
                                &mut after,
                            );
                            let mut has_intra_run_dep = false;
                            for &p in &after {
                                if p >= run_first_node {
                                    has_intra_run_dep = true;
                                    has_intra_outgoing[p - run_first_node] = true;
                                }
                            }
                            let external_deps: &[seismic_cuda::DagToken] =
                                if has_intra_run_dep { &[] } else { &cur_incoming };
                            // Admit PDL only on a single pure RAW predecessor
                            // edge with zero WAR/WAW hazard AND where the
                            // loaded producer launch was discharged as
                            // single-wave safe via `cuOccupancyMaxActiveBlocksPerMultiprocessor`
                            // (`CU_FUNC_ATTRIBUTE_NUM_REGS` + `SHARED_SIZE_BYTES`) (S3.4).
                            let external_ok = external_deps.is_empty()
                                || (external_deps.len() == 1
                                    && after.len() == 1
                                    && kernel_tokens[after[0]] == external_deps[0]);
                            let added = with_launch(list, index, ordinal, |launch| {
                                let runs_now = encoded[index][ordinal] && !launch.is_empty();
                                let allow_programmatic = external_ok
                                    && admit_loaded_pdl_edge(
                                        pure_raw_pdl,
                                        &after,
                                        &kernel_pdl_eligible,
                                        launch.module.programmatic(),
                                    );
                                let is_pdl = loaded_launch_single_wave_pdl_safe(device, launch)?;
                                builder
                                    .launch_deps(
                                        launch,
                                        &after,
                                        external_deps,
                                        allow_programmatic,
                                        runs_now,
                                    )
                                    .map(|(_, tok)| (tok, is_pdl))
                            })
                            .expect("whole-sequence DAG holds only launches present in list");
                            let (tok, is_pdl) = added?;
                            kernel_tokens.push(tok);
                            kernel_pdl_eligible.push(is_pdl);
                            has_intra_outgoing.push(false);
                        }
                    }
                    if kernel_tokens.len() > run_first_node {
                        cur_incoming = (run_first_node..kernel_tokens.len())
                            .filter(|&i| !has_intra_outgoing[i - run_first_node])
                            .map(|i| kernel_tokens[i])
                            .collect();
                    }
                }
                spec_sinks.push(cur_incoming);
            }
        }
    }
    builder.instantiate()
}

/// Cached multiprocessor count per CUDA device ordinal (queried once).
fn device_multiprocessor_count(device: &seismic_cuda::Device) -> Option<u64> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<u32, u64>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let ordinal = device.ordinal();
    if let Ok(guard) = map.lock() {
        if let Some(&sms) = guard.get(&ordinal) {
            return Some(sms);
        }
    }
    let sms = seismic_cuda::describe(ordinal)
        .ok()
        .map(|d| d.properties.units.get())?;
    if let Ok(mut guard) = map.lock() {
        guard.insert(ordinal, sms);
    }
    Some(sms)
}

/// Pure loaded-executable single-wave PDL occupancy check (S3.4, Astra `mn79u8`).
///
/// Returns `true` iff the loaded producer kernel's concrete launch grid fits
/// strictly within one resident wave on the device
/// (`0 < grid_ctas <= active_blocks_per_sm * multiprocessor_count`), where
/// `active_blocks_per_sm` comes from `cuOccupancyMaxActiveBlocksPerMultiprocessor`
/// on the loaded `CUfunction` (reflecting actual `CU_FUNC_ATTRIBUTE_NUM_REGS`,
/// `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`, and dynamic `shared_bytes`).
fn is_loaded_launch_single_wave_pdl_safe(
    module_programmatic: bool,
    grid: [u64; 3],
    block: [u64; 3],
    active_blocks_per_sm: u64,
    multiprocessor_count: u64,
) -> bool {
    if !module_programmatic || active_blocks_per_sm == 0 || multiprocessor_count == 0 {
        return false;
    }
    let Some(block_threads) = block[0]
        .checked_mul(block[1])
        .and_then(|v| v.checked_mul(block[2]))
    else {
        return false;
    };
    let Some(grid_ctas) = grid[0]
        .checked_mul(grid[1])
        .and_then(|v| v.checked_mul(grid[2]))
    else {
        return false;
    };
    if block_threads == 0 || grid_ctas == 0 {
        return false;
    }
    grid_ctas <= active_blocks_per_sm.saturating_mul(multiprocessor_count)
}

/// Pure producer/consumer PDL edge admission (S3.4): selects `Edge::Programmatic`
/// iff the DAG edge has a single pure-RAW predecessor, the loaded producer launch
/// was discharged as single-wave PDL safe, and the consumer module defines
/// `seismic_programmatic_dependency`. Otherwise selects an ordinary barrier edge
/// (`Edge::Complete`).
fn admit_loaded_pdl_edge(
    pure_raw_pdl: bool,
    after: &[usize],
    producer_pdl_safe: &[bool],
    consumer_programmatic: bool,
) -> bool {
    pure_raw_pdl
        && consumer_programmatic
        && after.len() == 1
        && producer_pdl_safe.get(after[0]).copied().unwrap_or(false)
}

/// Discharge single-wave PDL safety for one concrete loaded CUDA launch via
/// `DirectModule::active_blocks` (`cuOccupancyMaxActiveBlocksPerMultiprocessor`,
/// accounting for loaded `CU_FUNC_ATTRIBUTE_NUM_REGS` + `SHARED_SIZE_BYTES` +
/// dynamic `launch.shared_bytes`).
fn loaded_launch_single_wave_pdl_safe(
    device: &seismic_cuda::Device,
    launch: &DirectLaunch<'_>,
) -> Result<bool, ExecutionError> {
    if !launch.module.programmatic() || launch.is_empty() {
        return Ok(false);
    }
    let Some(block_threads) = launch.block[0]
        .checked_mul(launch.block[1])
        .and_then(|v| v.checked_mul(launch.block[2]))
    else {
        return Ok(false);
    };
    if block_threads == 0 {
        return Ok(false);
    }
    let active_blocks_per_sm = launch.module.active_blocks(
        device,
        launch.function,
        block_threads,
        launch.shared_bytes,
    )?;
    let Some(num_sms) = device_multiprocessor_count(device) else {
        return Ok(false);
    };
    Ok(is_loaded_launch_single_wave_pdl_safe(
        true,
        launch.grid,
        launch.block,
        active_blocks_per_sm,
        num_sms,
    ))
}

/// Deterministic 256-bit digest of the recorded CUDA dependency graph
/// (predecessor lists + PDL eligibility + DAG barrier resets), shared by both
/// whole-sequence (`walk_whole_sequence_dag`) and per-segment layout
/// (`walk_segment_dag`) keying so graph reuse is exact with respect to the
/// recorded dependency edges.
#[derive(Default)]
struct DepTopologyHasher {
    digest: Sha256,
}

impl DepTopologyHasher {
    fn reset(&mut self, tag: u8) {
        self.digest.update([tag]);
    }

    fn launch(&mut self, after: &[usize], pure_raw_pdl: bool) {
        self.digest.update([0x10u8, u8::from(pure_raw_pdl)]);
        self.digest.update((after.len() as u64).to_le_bytes());
        for &pred in after {
            self.digest.update((pred as u64).to_le_bytes());
        }
    }

    fn finish(self) -> [u64; 4] {
        let hash: [u8; 32] = self.digest.finalize().into();
        [
            u64::from_le_bytes(hash[0..8].try_into().expect("8 bytes")),
            u64::from_le_bytes(hash[8..16].try_into().expect("8 bytes")),
            u64::from_le_bytes(hash[16..24].try_into().expect("8 bytes")),
            u64::from_le_bytes(hash[24..32].try_into().expect("8 bytes")),
        ]
    }
}

/// One recorded node/barrier step of a whole-sequence CUDA graph, emitted by
/// [`walk_whole_sequence_dag`] in exact recording order so
/// [`shaped_whole_sequence`] (keying) and [`record_whole_sequence`] (recording)
/// share a single owner for `DagOrder` predecessor lists and PDL eligibility.
enum WholeSequenceStep<'a> {
    ExternalOp(&'a seismic_cuda::direct::DirectExternalOp),
    Upload {
        host: &'a Allocation,
        device_alloc: &'a Allocation,
        bytes: u64,
    },
    Launch {
        index: usize,
        ordinal: usize,
        after: &'a [usize],
        pure_raw_pdl: bool,
    },
}

fn walk_whole_sequence_dag<E>(
    list: &impl DispatchList,
    runs: &[super::PlanRun],
    mut visit: impl FnMut(WholeSequenceStep<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let mut dag = super::hazard::DagOrder::default();
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut accesses = Vec::new();
    let mut after = Vec::new();
    let mut nodes = 0usize;

    for run in runs {
        for index in run.calls.clone() {
            for op in list.cuda_external_ops(index) {
                visit(WholeSequenceStep::ExternalOp(op))?;
                dag.reset(nodes);
            }
            if index == run.calls.start && run.mirrors_upload {
                if let Some((host, device_alloc, bytes)) = list.upload_mirror(index) {
                    visit(WholeSequenceStep::Upload {
                        host,
                        device_alloc,
                        bytes,
                    })?;
                    dag.reset(nodes);
                }
            }
            let local_idx = index - run.calls.start;
            let mask = run.graph.form[local_idx];
            if mask == 0 {
                continue;
            }
            buffers.clear();
            let dispatch = list.dispatch(index, &mut buffers);
            reaches.clear();
            list.reaches(index, &mut reaches);
            accesses.clear();
            super::hazard::dispatch_accesses(&dispatch, &reaches, &mut accesses);
            for ordinal in (0..u64::BITS as usize).filter(|&ordinal| holds(mask, ordinal)) {
                let alone = dispatch
                    .launches
                    .get(ordinal)
                    .copied()
                    .flatten()
                    .is_some_and(|l| l.barrier.is_some());
                let pure_raw_pdl = dag.place_next(nodes, &accesses, alone, &mut after);
                visit(WholeSequenceStep::Launch {
                    index,
                    ordinal,
                    after: &after,
                    pure_raw_pdl,
                })?;
                nodes += 1;
            }
        }
    }
    for op in list.cuda_external_ops(list.count()) {
        visit(WholeSequenceStep::ExternalOp(op))?;
        dag.reset(nodes);
    }
    Ok(())
}

/// Hash the exact dependency topology (predecessor lists + discharged PDL
/// eligibility + barrier resets) that [`record_whole_sequence`] will record
/// for `(list, runs)`.
fn whole_sequence_dep_topology_hash(
    list: &impl DispatchList,
    runs: &[super::PlanRun],
) -> [u64; 4] {
    whole_sequence_dep_topology_hash_for_device(None, list, runs)
}

fn whole_sequence_dep_topology_hash_for_device(
    device: Option<&seismic_cuda::Device>,
    list: &impl DispatchList,
    runs: &[super::PlanRun],
) -> [u64; 4] {
    let mut hasher = DepTopologyHasher::default();
    let mut producer_pdl_safe: Vec<bool> = Vec::new();
    walk_whole_sequence_dag::<std::convert::Infallible>(list, runs, |step| {
        match step {
            WholeSequenceStep::ExternalOp(_) => hasher.reset(1),
            WholeSequenceStep::Upload { .. } => hasher.reset(2),
            WholeSequenceStep::Launch {
                index,
                ordinal,
                after,
                pure_raw_pdl,
            } => {
                let effective_pdl = if let Some(dev) = device {
                    let (allow, is_safe) = with_launch(list, index, ordinal, |launch| {
                        let allow = admit_loaded_pdl_edge(
                            pure_raw_pdl,
                            after,
                            &producer_pdl_safe,
                            launch.module.programmatic(),
                        );
                        let is_safe = loaded_launch_single_wave_pdl_safe(dev, launch)
                            .unwrap_or(false);
                        (allow, is_safe)
                    })
                    .unwrap_or((false, false));
                    producer_pdl_safe.push(is_safe);
                    allow
                } else {
                    producer_pdl_safe.push(pure_raw_pdl);
                    pure_raw_pdl
                };
                hasher.launch(after, effective_pdl);
            }
        }
        Ok(())
    })
    .unwrap_or_else(|never| match never {});
    hasher.finish()
}

/// Build the `Shaped` key and exact binding words for a whole-sequence graph
/// with embedded `DirectExternalOp`s.
fn shaped_whole_sequence(
    list: &impl DispatchList,
    runs: &[super::PlanRun],
    encoded: &[Vec<bool>],
) -> Shaped {
    shaped_whole_sequence_for_device(None, list, runs, encoded)
}

fn shaped_whole_sequence_for_device(
    device: Option<&seismic_cuda::Device>,
    list: &impl DispatchList,
    runs: &[super::PlanRun],
    encoded: &[Vec<bool>],
) -> Shaped {
    let mut key = Vec::with_capacity(runs.len() * 8 + 36);
    // `key[0]` MUST be the first run's layout key so `Replays::by_plan`
    // accounting associates this graph with a registered plan key.
    key.push(runs[0].layout);
    key.push(WHOLE_SEQUENCE_KEY_SENTINEL);
    key.push(runs.len() as u64);
    for run in runs {
        let has_upload = run.mirrors_upload
            && !run.calls.is_empty()
            && list.upload_mirror(run.calls.start).is_some();
        key.push(run.layout);
        key.push(run.regime);
        key.push(run.calls.start as u64);
        key.push(run.calls.end as u64);
        key.push(u64::from(has_upload));
        key.push(run.graph.form.len() as u64);
        key.extend_from_slice(&run.graph.form);
    }
    for boundary in 0..=list.count() {
        for op in list.cuda_external_ops(boundary) {
            let (kind_tag, subcount, fn_id) = op.structure_key();
            key.push(boundary as u64);
            key.push(kind_tag);
            key.push(subcount);
            key.push(fn_id);
        }
    }
    // Key graph reuse on the exact recorded dependency graph (predecessor lists
    // + PDL eligibility derived from concrete allocation byte ranges via
    // `walk_whole_sequence_dag`). Overlap-preserving size changes keep the exact
    // same digest and reuse the cached graph via Tier 2.5 (`recorded = 0`);
    // overlap-changing size changes (e.g. writer `[0,4)` -> `[0,8)` beside
    // reader `[4,8)`) produce a distinct key so a fresh graph with the true
    // RAW edge is always recorded and stale graphs can never be reused or stolen.
    key.extend_from_slice(&whole_sequence_dep_topology_hash_for_device(
        device, list, runs,
    ));

    let mut launch_bound = Vec::with_capacity(runs.len() * 16 + 64);
    let mut deps: Vec<WeakDep> = Vec::new();
    let mut seen_deps: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut push_dep = |dep: WeakDep| {
        let addr = dep.as_ptr() as *const () as usize;
        if seen_deps.insert(addr) {
            deps.push(dep);
        }
    };
    for run in runs {
        launch_bound.push(run.plan);
        if run.mirrors_upload && !run.calls.is_empty() {
            let (host_id, src_host, dev_id, dst_device, bytes) =
                match list.upload_mirror(run.calls.start) {
                    Some((host, device_alloc, bytes)) => {
                        push_dep(host.weak());
                        push_dep(device_alloc.weak());
                        (
                            host.identity(),
                            host.storage()
                                .host_address()
                                .expect("upload mirror source is pinned host memory")
                                .as_ptr() as usize as u64,
                            device_alloc.identity(),
                            cuda_buffer(device_alloc).pointer(),
                            bytes,
                        )
                    }
                    None => (0, 0, 0, 0, 0),
                };
            launch_bound.extend([host_id, src_host, dev_id, dst_device, bytes]);
        }
        launch_bound.extend(super::encoded_words(encoded, run.calls.clone()));
        extend_buffer_bindings(list, run.calls.clone(), &mut launch_bound, &mut push_dep);
    }
    for boundary in 0..=list.count() {
        for op in list.cuda_external_ops(boundary) {
            op.encode_binding_words(&mut launch_bound);
        }
    }

    let mut regime: u64 = 0xcbf2_9ce4_8422_2325;
    for run in runs {
        regime ^= run.regime;
        regime = regime.wrapping_mul(0x0000_0100_0000_01b3);
    }

    Shaped {
        key,
        regime,
        launch_bound,
        word_bound: Vec::new(),
        deps,
    }
}

/// Record ONE whole-sequence `DirectGraph` containing all runs in `runs` and
/// all `DirectExternalOp`s at their boundaries in `0..=list.count()`.
fn record_whole_sequence(
    device: &seismic_cuda::Device,
    list: &impl DispatchList,
    runs: &[super::PlanRun],
    encoded: &[Vec<bool>],
) -> Result<DirectGraph, ExecutionError> {
    assert!(device.idle()?, "a graph is recorded only with no device work queued");
    let mut builder = DirectGraphBuilder::new(device)?;
    let mut producer_pdl_safe: Vec<bool> = Vec::new();
    walk_whole_sequence_dag(list, runs, |step| match step {
        WholeSequenceStep::ExternalOp(op) => builder.external_op(op.clone()),
        WholeSequenceStep::Upload {
            host,
            device_alloc,
            bytes,
        } => {
            let src_host = host
                .storage()
                .host_address()
                .expect("upload mirror source is pinned host memory")
                .as_ptr()
                .cast_const();
            let dst_device = cuda_buffer(device_alloc).pointer();
            builder.upload(dst_device, src_host, bytes.max(1))
        }
        WholeSequenceStep::Launch {
            index,
            ordinal,
            after,
            pure_raw_pdl,
        } => {
            let is_safe = with_launch(list, index, ordinal, |launch| {
                let runs_now = encoded[index][ordinal] && !launch.is_empty();
                let allow_programmatic = admit_loaded_pdl_edge(
                    pure_raw_pdl,
                    after,
                    &producer_pdl_safe,
                    launch.module.programmatic(),
                );
                let safe = loaded_launch_single_wave_pdl_safe(device, launch)?;
                builder.launch_with_pdl(launch, after, allow_programmatic, runs_now)?;
                Ok::<bool, ExecutionError>(safe)
            })
            .expect("whole-sequence graph holds only launches present in list")?;
            producer_pdl_safe.push(is_safe);
            Ok(())
        }
    })?;
    builder.instantiate()
}

/// Rebind all runs, upload mirrors, and external ops of a whole-sequence
/// `DirectGraph` (no-op per node when parameters match cached values).
fn bind_whole_sequence(
    device: &seismic_cuda::Device,
    graph: &mut DirectGraph,
    list: &impl DispatchList,
    runs: &[super::PlanRun],
    encoded: &[Vec<bool>],
) -> Result<(), CallError> {
    let mut node = 0usize;
    let mut upload_idx = 0usize;
    let mut ext_idx = 0usize;

    for run in runs {
        for index in run.calls.clone() {
            for op in list.cuda_external_ops(index) {
                graph
                    .bind_external_op(ext_idx, op)
                    .map_err(CallError::Execution)?;
                ext_idx += 1;
            }
            if index == run.calls.start && run.mirrors_upload {
                if let Some((host, device_alloc, bytes)) = list.upload_mirror(index) {
                    let src_host = host
                        .storage()
                        .host_address()
                        .expect("upload mirror source is pinned host memory")
                        .as_ptr()
                        .cast_const();
                    let dst_device = cuda_buffer(device_alloc).pointer();
                    graph
                        .bind_upload_at(
                            upload_idx,
                            device_alloc.identity(),
                            dst_device,
                            host.identity(),
                            src_host,
                            bytes,
                        )
                        .map_err(CallError::Execution)?;
                    upload_idx += 1;
                }
            }
            let local_idx = index - run.calls.start;
            let mask = run.graph.form[local_idx];
            each_launch(list, index..index + 1, encoded, |_, ordinal, launch, runs_now| {
                if !holds(mask, ordinal) {
                    return Ok(());
                }
                match launch {
                    Some(launch) => graph.bind(device, node, launch, runs_now)?,
                    None => graph.disable(node)?,
                }
                node += 1;
                Ok(())
            })
            .map_err(CallError::Execution)?;
        }
    }
    for op in list.cuda_external_ops(list.count()) {
        graph
            .bind_external_op(ext_idx, op)
            .map_err(CallError::Execution)?;
        ext_idx += 1;
    }
    assert_eq!(node, graph.nodes(), "whole-sequence launches match graph nodes");
    assert_eq!(ext_idx, graph.external_ops(), "whole-sequence external ops match graph nodes");
    Ok(())
}

/// Direct stream-ordered fallback for a sequence with embedded
/// `DirectExternalOp`s (used when timed, ungraphed, or capacity-exhausted).
fn launch_direct_whole_sequence(
    batch: &mut DirectBatch,
    list: &impl DispatchList,
    encoded: &[Vec<bool>],
) -> Result<(), CallError> {
    let fail_after = list.fail_direct_after_external_ops();
    let mut issued_ext = 0usize;
    for index in 0..list.count() {
        for op in list.cuda_external_ops(index) {
            if fail_after == Some(issued_ext) {
                return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                    format!("injected direct-fallback failure after {issued_ext} external ops"),
                )));
            }
            batch.external_op(op).map_err(CallError::Execution)?;
            issued_ext += 1;
        }
        stamps(batch, list.stamps(index))?;
        timelines(batch, list.timelines(index))?;
        launch(batch, list, index..index + 1, encoded)?;
    }
    for op in list.cuda_external_ops(list.count()) {
        if fail_after == Some(issued_ext) {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                format!("injected direct-fallback failure after {issued_ext} external ops"),
            )));
        }
        batch.external_op(op).map_err(CallError::Execution)?;
        issued_ext += 1;
    }
    stamps(batch, list.stamps(list.count()))?;
    timelines(batch, list.timelines(list.count()))?;
    Ok(())
}

/// Whether `calls` within `run` contains any host-gated timeline node
/// (`TimelineNode::Wait` or `TimelineNode::Park`), including a first-call
/// `Park` (`at == calls.start`) and independent of `run.holds_timelines`
/// (which is false for direct launched segments).
fn segment_is_host_gated(run: &super::PlanRun, calls: &Range<usize>) -> bool {
    let start = run.calls.start;
    run.timelines.iter().any(|&(position, node)| {
        let at = start + position;
        matches!(node, TimelineNode::Wait | TimelineNode::Park) && calls.contains(&at)
    })
}

/// Classify each segment of a sealed-plan submission once, record any missing
/// layout graphs, and bind every graphed segment to its resolved graph
/// identity.
fn plan_segments<'l, 'r>(
    device: &seismic_cuda::Device,
    replays: &'r CudaReplays,
    budget: GraphCensus,
    list: &'l impl DispatchList,
    keys: &ReplayKeys<'_>,
    encoded: &[Vec<bool>],
    retained: &Arc<dyn Any + Send + Sync>,
) -> Result<(Vec<Segment<'l>>, TakenGraphs<'r, DirectGraph>), CallError> {
    enum Pending<'l> {
        Empty,
        Direct {
            calls: Range<usize>,
            host_gated: bool,
        },
        Graphed {
            calls: Range<usize>,
            words: Vec<(&'l HostWord, u32)>,
            host_gated: bool,
        },
    }

    let raw = graph_segments(list, Some(&keys.runs));
    let mut pending = Vec::with_capacity(raw.len());
    let mut graphed_layouts = Vec::new();
    let mut shaped_graphs = Vec::new();
    for (calls, boundary) in raw {
        let work = if calls.is_empty() {
            Pending::Empty
        } else if keys.launched(&calls) {
            assert!(
                !keys.run(&calls).holds_timelines,
                "a direct (launched) run must not hold timelines inside an unsplit segment"
            );
            let host_gated = segment_is_host_gated(keys.run(&calls), &calls);
            Pending::Direct { calls, host_gated }
        } else {
            let run = keys.run(&calls);
            assert_eq!(calls, run.calls, "a graphed run is one graph");
            let words = held_operations(list, keys, &calls);
            let host_gated = segment_is_host_gated(run, &calls);
            shaped_graphs.push(shaped(list, keys, &calls, encoded, &words));
            graphed_layouts.push(&run.graph);
            Pending::Graphed { calls, words, host_gated }
        };
        pending.push((work, boundary));
    }
    // A run whose layout has no graph yet (or needs more graphs than exist for
    // this submission) records it once queued work has drained; when all
    // existing graphs of a layout are merely in flight on the GPU, fall back
    // to direct stream-ordered launch without calling `device.drain()`.
    let graph_cost = graphed_layouts
        .first()
        .map_or(seismic_native_target::graph_cost::GraphCost::None, |layout| {
            super::graph::layout_graph_cost_and_census(layout).0
        });
    let (taken, guard) = replays.record_or_direct(
        &shaped_graphs,
        budget,
        graph_cost,
        |index| super::graph::layout_graph_cost_and_census(graphed_layouts[index]).1,
        retained,
        || device.drain().map_err(CallError::Execution),
        |index| {
            let (key, graph) = super::graph::record_layout_for_regime(
                graphed_layouts[index],
                shaped_graphs[index].regime,
            )
            .map_err(CallError::Execution)?;
            assert_eq!(key, shaped_graphs[index].key, "a run's graph is its layout's");
            Ok(graph)
        },
    )?;
    let mut resolved = shaped_graphs.into_iter().zip(taken);
    let segments = pending
        .into_iter()
        .map(|(work, boundary)| {
            let work = match work {
                Pending::Empty => SegmentWork::Empty,
                Pending::Direct { calls, host_gated } => SegmentWork::Direct { calls, host_gated },
                Pending::Graphed { calls, words, host_gated } => {
                    let (shaped, identity) = resolved
                        .next()
                        .expect("one resolved entry per graphed segment");
                    match identity {
                        Some(identity) => SegmentWork::Graphed(GraphedSegment { calls, words, shaped, identity }),
                        None => SegmentWork::Direct { calls, host_gated },
                    }
                }
            };
            Segment { work, boundary }
        })
        .collect();
    debug_assert!(resolved.next().is_none());
    Ok((segments, guard))
}

/// Replay one graphed segment on `batch`'s stream, rebinding its launches
/// where its storage or encoded launches changed and its word nodes to this
/// run's words.
fn replay_segment(
    batch: &mut DirectBatch,
    device: &seismic_cuda::Device,
    replays: &CudaReplays,
    list: &impl DispatchList,
    keys: &ReplayKeys<'_>,
    encoded: &[Vec<bool>],
    segment: &GraphedSegment<'_>,
) -> Result<(), CallError> {
    replays.replay_with_deps(
        &segment.shaped,
        segment.identity,
        || collect_segment_deps(list, keys, &segment.calls),
        // The graph's launches, in the order its nodes were added, bound to
        // this run's storage and run where encoded, unless they bind what
        // they bound before; then its words, to this run's.
        |graph, update| {
            if update == ReplayUpdate::Launches {
                bind_launches(device, graph, list, keys, &segment.calls, encoded)?;
            }
            assert_eq!(segment.words.len(), graph.words(), "a run's timeline nodes are its graph's words");
            for (index, &(word, value)) in segment.words.iter().enumerate() {
                graph.bind_word(index, word, value).map_err(CallError::Execution)?;
            }
            Ok(())
        },
        |graph| batch.replay(graph).map_err(CallError::Execution),
    )
}

/// Bind `graph`'s launches, in the order its nodes were added, to the run
/// of `calls` of `list`: its storage, each run where encoded, and the
/// stamps of a sampled run at its marks.
fn bind_launches(
    device: &seismic_cuda::Device,
    graph: &mut DirectGraph,
    list: &impl DispatchList,
    keys: &ReplayKeys<'_>,
    calls: &Range<usize>,
    encoded: &[Vec<bool>],
) -> Result<(), CallError> {
    if keys.run(calls).mirrors_upload && !calls.is_empty() {
        match list.upload_mirror(calls.start) {
            Some((host, device_alloc, bytes)) => {
                let src_host = host
                    .storage()
                    .host_address()
                    .expect("upload mirror source is pinned host memory")
                    .as_ptr()
                    .cast_const();
                let dst_device = cuda_buffer(device_alloc).pointer();
                graph
                    .bind_upload(device_alloc.identity(), dst_device, host.identity(), src_host, bytes)
                    .map_err(CallError::Execution)?;
            }
            None => graph.disable_upload().map_err(CallError::Execution)?,
        }
    }
    let form = keys.form(calls);
    let mut node = 0;
    each_launch(list, calls.clone(), encoded, |index, ordinal, launch, runs| {
        if !holds(form[index - calls.start], ordinal) {
            assert!(
                launch.is_none_or(|launch| launch.is_empty()),
                "a run makes only non-empty launches its layout's graph holds"
            );
            return Ok(());
        }
        match launch {
            Some(launch) => graph.bind(device, node, launch, runs)?,
            // Another plan of the layout makes it.
            None => graph.disable(node)?,
        }
        node += 1;
        Ok(())
    })
    .map_err(CallError::Execution)?;
    assert_eq!(node, graph.nodes(), "a shape's launches are its graph's nodes");
    let stamped = keys.stamps(list, calls).into_iter().map(|stamp| (cuda_stamps(stamp), stamp.mark));
    graph.sample(&stamped.collect::<Vec<_>>()).map_err(CallError::Execution)
}

/// The nodes a CUDA graph holds of a timeline node inside it
/// (`graph_segments`): a wait's one, a signal's write and the event its
/// word's waiters wake behind (`DirectGraphBuilder::write_word`); none of a
/// park's or a publication's, whose kernels park themselves.
pub(super) fn timeline_nodes(node: TimelineNode) -> u64 {
    const _: () = assert!(BackendName::Cuda.parks_in_kernels());
    match node {
        TimelineNode::Wait => 1,
        TimelineNode::Signal => 2,
        TimelineNode::Park | TimelineNode::Publish => 0,
    }
}

/// The calls of `list` each timeline node the graph of `calls` holds
/// precedes, in order, once each: those of a wait or a signal inside it
/// (`PlanRun::held_timelines`).
fn held_boundaries(keys: &ReplayKeys<'_>, calls: &Range<usize>) -> Vec<usize> {
    let mut boundaries = keys
        .run(calls)
        .held_timelines(calls)
        .filter(|&(_, node)| timeline_nodes(node) != 0)
        .map(|(at, _)| at)
        .collect::<Vec<_>>();
    boundaries.dedup();
    boundaries
}

/// What the run binds the words of the graph of `calls` of `list` to, in
/// the order its word nodes were added: each timeline operation at a node
/// it holds, its host word (a gate's, or a signal's reached word) and the
/// value's low 32 bits (`timeline`).
fn held_operations<'l>(list: &'l impl DispatchList, keys: &ReplayKeys<'_>, calls: &Range<usize>) -> Vec<(&'l HostWord, u32)> {
    held_boundaries(keys, calls)
        .into_iter()
        .flat_map(|boundary| list.timelines(boundary))
        .map(cuda_timeline_word)
        .collect()
}

/// Launch the calls `calls` of `list` directly on `batch`'s stream, emitting
/// any internal stamps and timelines that were held inside an unsplit graphed
/// segment when it falls back to direct launch.
fn launch_direct_segment(
    batch: &mut DirectBatch,
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
) -> Result<(), CallError> {
    let mut start = calls.start;
    for boundary in calls.start + 1..calls.end {
        if !list.stamps(boundary).is_empty() || !list.timelines(boundary).is_empty() {
            launch(batch, list, start..boundary, encoded)?;
            stamps(batch, list.stamps(boundary))?;
            timelines(batch, list.timelines(boundary))?;
            start = boundary;
        }
    }
    launch(batch, list, start..calls.end, encoded)
}

/// Launch the calls `calls` of `list` directly on a caller-owned CUDA
/// [`seismic_cuda::transfer::TransferQueue`]'s stream in FIFO order behind
/// `wait_events` and prior copies, recording a completion [`seismic_cuda::Event`]
/// when `record_event` is true.
pub(super) fn launch_on_transfer(
    queue: &seismic_cuda::transfer::TransferQueue,
    value: u32,
    wait_events: &[&seismic_cuda::Event],
    record_event: bool,
    list: &impl DispatchList,
) -> Result<Option<Arc<seismic_cuda::PooledEvent>>, seismic_cuda::transfer::CopyError> {
    let encoded: Vec<Vec<bool>> = (0..list.count())
        .map(|index| {
            let mut buffers = Vec::new();
            let dispatch = list.dispatch(index, &mut buffers);
            (0..dispatch.launches.len())
                .map(|ordinal| list.encodes(index, ordinal))
                .collect()
        })
        .collect();
    queue
        .with_direct_batch_signaled(value, wait_events, record_event, |batch| {
            launch(batch, list, 0..list.count(), &encoded).map_err(|err| match err {
                CallError::Execution(e) => e,
                other => ExecutionError::SubmissionFailed(other.to_string()),
            })
        })
        .map(|((), event)| event)
}

/// Launch the calls `calls` of `list` on `batch`'s stream one by one, each
/// launch where `encoded`, emitting any run's leading host-to-device upload
/// mirror copy before its first call.
fn launch(batch: &mut DirectBatch, list: &impl DispatchList, calls: Range<usize>, encoded: &[Vec<bool>]) -> Result<(), CallError> {
    let (mut buffers, mut typed) = (Vec::new(), Vec::new());
    for index in calls {
        if let Some((host, device_alloc, bytes)) = list.upload_mirror(index) {
            let src_host = host
                .storage()
                .host_address()
                .expect("upload mirror source is pinned host memory")
                .as_ptr()
                .cast_const();
            let dst_device = cuda_buffer(device_alloc).pointer();
            // SAFETY: caller retains `host` and `device_alloc` until submission completes.
            unsafe { batch.upload(dst_device, src_host, bytes) }.map_err(CallError::Execution)?;
        }
        call_launches(list, index, &mut buffers, &mut typed, |ordinal, launch| {
            let runs = launch.is_some_and(|launch| encoded[index][ordinal] && !launch.is_empty());
            match launch.filter(|_| runs) {
                Some(launch) => batch.launch(launch),
                None => {
                    batch.skip();
                    Ok(())
                }
            }
        })
        .map_err(CallError::Execution)?;
    }
    Ok(())
}

/// The graph of the segment `calls` of `list`'s run: keyed by its run's
/// layout, its place in the run and the launches the layout's graph holds
/// of each call (`LayoutForms`), with `launch_bound` holding every launch
/// parameter a replay sets (the run's plan, its launches' functions, geometry
/// and words; the launches it encodes; each buffer's `(identity, offset,
/// extent, address)` and scalar-slot identity; the upload mirror's identities,
/// addresses, and bytes; the stamps' monotonic identities), `word_bound`
/// holding `(identity, address, value)` per timeline-word node, and `deps`
/// holding deduplicated non-owning weak dependencies for every referenced
/// resource.
fn shaped(list: &impl DispatchList, keys: &ReplayKeys<'_>, calls: &Range<usize>, encoded: &[Vec<bool>], words: &[(&HostWord, u32)]) -> Shaped {
    let mut launch_bound = Vec::with_capacity(64);
    launch_bound.push(keys.plan(calls));
    if keys.run(calls).mirrors_upload && !calls.is_empty() {
        let (host_id, src_host, dev_id, dst_device, bytes) = match list.upload_mirror(calls.start) {
            Some((host, device_alloc, bytes)) => (
                host.identity(),
                host.storage()
                    .host_address()
                    .expect("upload mirror source is pinned host memory")
                    .as_ptr() as usize as u64,
                device_alloc.identity(),
                cuda_buffer(device_alloc).pointer(),
                bytes,
            ),
            None => (0, 0, 0, 0, 0),
        };
        launch_bound.extend([host_id, src_host, dev_id, dst_device, bytes]);
    }
    launch_bound.extend(super::encoded_words(encoded, calls.clone()));
    if !list.extend_run_bindings(calls.clone(), &mut launch_bound, &|allocation| {
        cuda_buffer(allocation).pointer()
    }) {
        extend_buffer_bindings(list, calls.clone(), &mut launch_bound, |_| {});
    }
    let stamps = keys.stamps(list, calls);
    launch_bound.push(stamps.first().map_or(0, |stamp| cuda_stamps(stamp).identity()));
    let word_bound = words
        .iter()
        .flat_map(|&(word, value)| [word.identity(), word.device_address(), u64::from(value)])
        .collect();
    // `DirectGraph::recorded_bound()` is false: weak dependencies are collected
    // lazily inside `replay_with_deps` only when `needs_update` is true,
    // keeping Tier-1 hits free of `Weak` refcount cloning and `HashSet` work.
    // Key per-segment CUDA graph reuse on `(form, dep_topology, regime)` so
    // distinct compiled `CUfunction` regimes (e.g. `M=1` GEMV vs `M=4`
    // multi-row vs `M=23` prefill MMA with different static/dynamic `.shared`
    // layouts) never share or steal a `CUgraphExec` and mutate `CUfunction`
    // in place via `cuGraphExecKernelNodeSetParams` (which triggers CUDA
    // 717/700 on Blackwell sm_121).
    keys.shaped(
        calls,
        keys.form(calls)
            .iter()
            .copied()
            .chain(keys.run(calls).graph.dep_topology)
            .chain(std::iter::once(keys.run(calls).regime)),
        launch_bound,
        word_bound,
        Vec::new(),
    )
}

/// Collect deduplicated non-owning weak dependencies for `calls` on a graph
/// update (never called on Tier-1 hits).
fn collect_segment_deps(list: &impl DispatchList, keys: &ReplayKeys<'_>, calls: &Range<usize>) -> Vec<WeakDep> {
    let mut deps: Vec<WeakDep> = Vec::new();
    let mut seen_deps: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut push_dep = |dep: WeakDep| {
        let addr = dep.as_ptr() as *const () as usize;
        if seen_deps.insert(addr) {
            deps.push(dep);
        }
    };
    if keys.run(calls).mirrors_upload && !calls.is_empty() {
        if let Some((host, device_alloc, _)) = list.upload_mirror(calls.start) {
            push_dep(host.weak());
            push_dep(device_alloc.weak());
        }
    }
    if !list.collect_run_deps(calls.clone(), &mut push_dep) {
        let mut scratch = Vec::new();
        extend_buffer_bindings(list, calls.clone(), &mut scratch, &mut push_dep);
    }
    for stamp in keys.stamps(list, calls) {
        push_dep(Arc::downgrade(&stamp.stamps) as WeakDep);
    }
    for boundary in held_boundaries(keys, calls) {
        for operation in list.timelines(boundary) {
            push_dep(Arc::downgrade(&operation.timeline) as WeakDep);
        }
    }
    deps
}

/// Whether a call's word of a layout's graph (`LayoutForms`) holds launch
/// `ordinal`.
fn holds(word: u64, ordinal: usize) -> bool {
    word >> ordinal & 1 == 1
}

/// One recorded step of a per-segment layout CUDA graph, emitted by
/// [`walk_segment_dag`] in exact recording order so [`layout_dep_topology_hash`]
/// and [`record`] share a single owner for `DagOrder` predecessor lists and PDL
/// eligibility.
enum SegmentStep<'a> {
    Mark,
    Wait,
    Signal,
    Park,
    Launch {
        index: usize,
        ordinal: usize,
        after: &'a [usize],
        pure_raw_pdl: bool,
    },
}

fn walk_segment_dag<E>(
    calls: Range<usize>,
    form: &[u64],
    marks: &[usize],
    timelines: &[(usize, TimelineNode)],
    mut fill_accesses: impl FnMut(usize, &mut Vec<super::hazard::Access>),
    mut has_barrier: impl FnMut(usize, usize) -> bool,
    mut visit: impl FnMut(SegmentStep<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let mut dag = super::hazard::DagOrder::default();
    let mut accesses = Vec::new();
    let mut after = Vec::new();
    let mut nodes = 0usize;
    let mut marks = marks.iter().peekable();
    let mut timelines = timelines.iter().peekable();
    for index in calls {
        while marks.next_if_eq(&&index).is_some() {
            visit(SegmentStep::Mark)?;
            dag.reset(nodes);
        }
        let mut parked_call = false;
        while let Some((_, node)) = timelines.next_if(|(at, _)| *at == index) {
            match node {
                TimelineNode::Wait => {
                    visit(SegmentStep::Wait)?;
                    dag.reset(nodes);
                }
                TimelineNode::Signal => {
                    visit(SegmentStep::Signal)?;
                    dag.reset(nodes);
                }
                TimelineNode::Park => {
                    parked_call = true;
                    visit(SegmentStep::Park)?;
                }
                TimelineNode::Publish => {}
            }
        }
        if form[index] == 0 {
            continue;
        }
        accesses.clear();
        fill_accesses(index, &mut accesses);
        for ordinal in (0..u64::BITS as usize).filter(|&ordinal| holds(form[index], ordinal)) {
            let alone = parked_call || has_barrier(index, ordinal);
            let pure_raw_pdl = dag.place_next(nodes, &accesses, alone, &mut after);
            visit(SegmentStep::Launch {
                index,
                ordinal,
                after: &after,
                pure_raw_pdl,
            })?;
            nodes += 1;
        }
    }
    Ok(())
}

/// Compute the 256-bit dependency-topology digest for a CUDA [`LayoutGraph`]
/// (`plans` + `form`) using the exact same [`walk_segment_dag`] driver as
/// [`record`].
pub(super) fn layout_dep_topology_hash(
    plans: &[Arc<super::graph::NativeGraphPlan>],
    form: &[u64],
) -> [u64; 4] {
    let Some(first) = plans.first() else {
        return [0; 4];
    };
    let (marks, timelines) = first.cuda_segment_marks_and_timelines();
    let mut reaches = Vec::new();
    let mut hasher = DepTopologyHasher::default();
    walk_segment_dag::<std::convert::Infallible>(
        0..form.len(),
        form,
        &marks,
        &timelines,
        |index, accesses| {
            for plan in plans {
                reaches.clear();
                plan.placeholder_reaches(index, &mut reaches);
                super::hazard::kernel_accesses(plan.cuda_node_kernel(index), &reaches, accesses);
            }
        },
        |index, ordinal| plans.iter().any(|plan| plan.cuda_node_has_barrier(index, ordinal)),
        |step| {
            match step {
                SegmentStep::Mark => hasher.reset(1),
                SegmentStep::Wait => hasher.reset(2),
                SegmentStep::Signal => hasher.reset(3),
                SegmentStep::Park => hasher.reset(4),
                SegmentStep::Launch {
                    after,
                    pure_raw_pdl,
                    ..
                } => hasher.launch(after, pure_raw_pdl),
            }
            Ok(())
        },
    )
    .unwrap_or_else(|never| match never {});
    hasher.finish()
}

/// Record the graph of the segment `calls` of the plan runs `lists`, which
/// are of one layout: a node for each launch `form` holds of a call (a word
/// per call of the plan), each following the one before. A launch is the
/// first run's, run where it encodes it and does device work, or where
/// that run does not make it, another's that does, disabled until a run
/// making it binds it ([`DirectGraph::bind`]). How a node follows the one
/// before is its kernel entry's, alike for every plan of a layout. Before
/// each call stand a node for each of `marks` the graph holds there, then
/// the nodes of each of `timelines` there (`timeline_nodes`), each on
/// `placeholder` until a replay binds its run's word
/// ([`DirectGraph::bind_word`]).
fn record<L: DispatchList>(
    device: &seismic_cuda::Device,
    lists: &[L],
    calls: Range<usize>,
    form: &[u64],
    marks: &[usize],
    timelines: &[(usize, TimelineNode)],
    placeholder: &HostWord,
    upload_placeholder_device: Option<u64>,
) -> Result<DirectGraph, ExecutionError> {
    let encoded = lists[0].encoded();
    let mut builder = DirectGraphBuilder::new(device)?;
    if let Some(dst_device) = upload_placeholder_device {
        builder.upload(dst_device, placeholder.host_pointer(), 4)?;
    }
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut producer_pdl_safe: Vec<bool> = Vec::new();
    walk_segment_dag(
        calls,
        form,
        marks,
        timelines,
        |index, accesses| {
            for list in lists {
                buffers.clear();
                let dispatch = list.dispatch(index, &mut buffers);
                reaches.clear();
                list.reaches(index, &mut reaches);
                super::hazard::dispatch_accesses(&dispatch, &reaches, accesses);
            }
        },
        |index, ordinal| {
            lists.iter().any(|list| {
                let mut bufs = Vec::new();
                let dispatch = list.dispatch(index, &mut bufs);
                dispatch
                    .launches
                    .get(ordinal)
                    .copied()
                    .flatten()
                    .is_some_and(|launch| launch.barrier.is_some())
            })
        },
        |step| match step {
            SegmentStep::Mark => builder.mark(),
            SegmentStep::Wait => builder.wait_word(placeholder, 0),
            SegmentStep::Signal => builder.write_word(placeholder, 0),
            SegmentStep::Park => {
                // A parking kernel spins on a host word; isolate it in the
                // DAG (`alone = true`) so it never shares the GPU with
                // concurrent kernels, and mark the graph host-gated so
                // `DirectBatch::replay` guards WDDM/driver memory ops and
                // flushes immediately, and post-park launches linearize on
                // a single hardware queue.
                builder.mark_host_gated();
                Ok(())
            }
            SegmentStep::Launch {
                index,
                ordinal,
                after,
                pure_raw_pdl,
            } => {
                // Discharge loaded-executable single-wave PDL safety across
                // every plan in `lists` that issues this node so a shared
                // layout graph never admits `Edge::Programmatic` when any
                // concrete launch in the layout exceeds 1 resident wave (S3.4).
                let mut all_plans_single_wave_safe = true;
                for list in lists {
                    if let Some(safe) = with_launch(list, index, ordinal, |launch| {
                        if launch.is_empty() {
                            Ok(true)
                        } else {
                            loaded_launch_single_wave_pdl_safe(device, launch)
                        }
                    }) {
                        all_plans_single_wave_safe &= safe?;
                    }
                }
                lists
                    .iter()
                    .enumerate()
                    .find_map(|(made, list)| {
                        with_launch(list, index, ordinal, |launch| {
                            if launch.is_empty() {
                                return None;
                            }
                            let runs = made == 0 && encoded[index][ordinal];
                            let allow_programmatic = admit_loaded_pdl_edge(
                                pure_raw_pdl,
                                after,
                                &producer_pdl_safe,
                                launch.module.programmatic(),
                            );
                            Some(builder.launch_with_pdl(launch, after, allow_programmatic, runs))
                        })
                        .flatten()
                    })
                    .expect("a layout's graph holds only non-empty launches a plan of it makes")?;
                producer_pdl_safe.push(all_plans_single_wave_safe);
                Ok(())
            }
        },
    )?;
    builder.instantiate()
}

/// Record the graph of a run of `lists[0]`, one sealed plan's run over
/// placeholder storage: a graph of the plan's layout whose nodes are the
/// launches its form holds, which the plans `lists` of that layout make
/// ([`record`]), its word nodes on a placeholder word. A replay binds it to
/// its run's storage and words before it runs. Returns its shape's key with
/// it. Instantiation holds the context while the driver waits on the
/// device, which a kernel parked on a host answer made by driver calls
/// would hang, so a recording with work queued is an invariant violation.
/// It holds by one guard: every recording, and the drain before it, runs
/// under the device's submission order lock (`NativeState::order`: a
/// submission's encoding holds it, `submit`, and so does
/// `NativeGraphFamily::record_decode`), so no native submission is queued
/// between the drain and the recording; other work on the device's native
/// streams there would break the invariant this asserts.
pub(super) fn record_run<L: DispatchList>(
    device: &seismic_cuda::Device,
    lists: &[L],
    placeholder: &Allocation,
) -> Result<(Vec<u64>, DirectGraph), ExecutionError> {
    assert!(device.idle()?, "a graph is recorded only with no device work queued");
    let list = &lists[0];
    let runs = list.runs().expect("a recorded graph is a sealed plan's");
    let form = runs[0].graph.form.clone();
    let mirrors_upload = runs[0].mirrors_upload;
    let keys = ReplayKeys { runs, encoded: None };
    let calls = 0..list.count();
    let key = run_key(lists);
    let marks = keys.marks(&calls).collect::<Vec<_>>();
    let mut timelines: Vec<_> = keys.run(&calls).held_timelines(&calls).collect();
    if keys
        .run(&calls)
        .timelines
        .iter()
        .any(|&(pos, node)| pos == 0 && node == TimelineNode::Park)
    {
        timelines.insert(0, (calls.start, TimelineNode::Park));
    }
    let upload_placeholder_device = (mirrors_upload && !calls.is_empty())
        .then(|| cuda_buffer(placeholder).pointer());
    let graph = record(
        device,
        lists,
        calls,
        &form,
        &marks,
        &timelines,
        device.placeholder_word(),
        upload_placeholder_device,
    )?;
    Ok((key, graph))
}

/// The key of the graph of a run of `lists[0]`, one sealed plan's run over
/// placeholder storage ([`record_run`]), which binds no timeline.
pub(super) fn run_key<L: DispatchList>(lists: &[L]) -> Vec<u64> {
    let list = &lists[0];
    let keys = ReplayKeys { runs: list.runs().expect("a recorded graph is a sealed plan's"), encoded: None };
    shaped(list, &keys, &(0..list.count()), &list.encoded(), &[]).key
}

/// Queue waits on `batch` for every prior native submission in `after`.
fn follow_fences(batch: &mut DirectBatch, after: &[Arc<dyn DeviceCompletion>]) -> Result<(), ExecutionError> {
    for fence in after {
        batch.follow(cuda_submission(fence.as_ref()))?;
    }
    Ok(())
}

/// A native queue fence's CUDA submission.
pub(super) fn cuda_submission(fence: &dyn DeviceCompletion) -> &DirectSubmission {
    let route = fence.native().expect("a native queue's fence is native work");
    let Committed::Cuda(submission) = route.committed() else {
        unreachable!("one device's native work is of its backend");
    };
    submission
}

/// A timeline operation's CUDA host word (a gate's for a wait, a signal's
/// reached word for a signal) and its low 32-bit value (`timeline`).
fn cuda_timeline_word(operation: &TimelineOperation) -> (&HostWord, u32) {
    let TimelineKind::Cuda(timeline) = operation.timeline.kind() else {
        unreachable!("a run binds timelines of its own device");
    };
    let word = match operation.action {
        TimelineAction::Wait => &timeline.gate,
        TimelineAction::Signal => &timeline.reached,
    };
    (word, operation.value as u32)
}

/// A stamp's CUDA stamps.
fn cuda_stamps(stamp: &super::spans::Stamp) -> &seismic_cuda::direct::Stamps {
    // Where CUDA is the only backend with stamps, the pattern is irrefutable.
    #[allow(irrefutable_let_patterns)]
    let super::spans::Stamps::Cuda(stamps) = &*stamp.stamps else {
        unreachable!("a run's stamps are of its own device");
    };
    stamps
}

/// Stamp a boundary's marks on the stream, once the work before them
/// completes (`spans`).
fn stamps(batch: &mut DirectBatch, stamps: &[super::spans::Stamp]) -> Result<(), CallError> {
    for stamp in stamps {
        batch.stamp(cuda_stamps(stamp), stamp.mark).map_err(CallError::Execution)?;
    }
    Ok(())
}

/// Queue a boundary's timeline operations on the stream.
fn timelines(batch: &mut DirectBatch, operations: &[TimelineOperation]) -> Result<(), CallError> {
    for operation in operations {
        let (word, value) = cuda_timeline_word(operation);
        match operation.action {
            TimelineAction::Wait => batch.wait_word(word, value),
            TimelineAction::Signal => batch.write_word(word, value),
        }
        .map_err(CallError::Execution)?;
    }
    Ok(())
}

/// Visit every launch of the calls `calls` of one pass over `list`, by call
/// and declaration ordinal, in order: `None` for one whose `when` condition
/// does not hold (`CallLaunches::geometry`), with whether it runs, encoded
/// (`encoded`) and of device work.
fn each_launch(
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
    mut visit: impl FnMut(usize, usize, Option<&DirectLaunch<'_>>, bool) -> Result<(), ExecutionError>,
) -> Result<(), ExecutionError> {
    let (mut buffers, mut typed) = (Vec::new(), Vec::new());
    for index in calls {
        call_launches(list, index, &mut buffers, &mut typed, |ordinal, launch| {
            let runs = launch.is_some_and(|launch| encoded[index][ordinal] && !launch.is_empty());
            visit(index, ordinal, launch, runs)
        })?;
    }
    Ok(())
}

/// `make` of launch `ordinal` of call `index` of `list`, where the call
/// makes it (its `when` condition holds); else none.
fn with_launch<R>(list: &impl DispatchList, index: usize, ordinal: usize, make: impl FnOnce(&DirectLaunch<'_>) -> R) -> Option<R> {
    let mut make = Some(make);
    let mut made = None;
    call_launches(list, index, &mut Vec::new(), &mut Vec::new(), |at, launch| {
        if at == ordinal {
            made = launch.map(|launch| make.take().expect("a call's launch is visited once")(launch));
        }
        Ok::<_, std::convert::Infallible>(())
    })
    .unwrap_or_else(|never| match never {});
    made
}

/// Visit each launch of call `index` of `list` by declaration ordinal, in
/// order, `None` for one it does not make, its buffers bound in `buffers`
/// and `typed` (kept by the caller across calls).
fn call_launches<'s, E>(
    list: &'s impl DispatchList,
    index: usize,
    buffers: &mut Vec<(&'s Allocation, u64)>,
    typed: &mut Vec<(&'s seismic_cuda::Buffer, u64)>,
    mut visit: impl FnMut(usize, Option<&DirectLaunch<'_>>) -> Result<(), E>,
) -> Result<(), E> {
    buffers.clear();
    let dispatch = list.dispatch(index, buffers);
    let NativeRoute::Cuda { launches, .. } = &dispatch.kernel.route else {
        unreachable!("one device has one native route");
    };
    typed.clear();
    typed.extend(buffers.iter().map(|(allocation, offset)| (cuda_buffer(allocation), *offset)));
    let scalars = dispatch
        .kernel
        .scalar_slots()
        .map(|slots| (cuda_buffer(slots), 0));
    for (ordinal, launch) in dispatch.launches.iter().enumerate() {
        let Some(launch) = launch else {
            visit(ordinal, None)?;
            continue;
        };
        let (module, function) = launches.launch(ordinal);
        visit(
            ordinal,
            Some(&DirectLaunch {
                module,
                function,
                buffers: typed,
                words: super::word_bytes(dispatch.words),
                scalar_results: scalars,
                grid: launch.groups,
                block: launch.threads,
                shared_bytes: launch.shared_bytes,
            }),
        )?;
    }
    Ok(())
}

/// Which launches a call makes (those whose `when` condition holds), as a
/// word of a CUDA graph's shape: bit `ordinal` set for each, a node of the
/// graph. What else a launch is, its function, geometry and arguments, a
/// replay binds (`DirectGraph::bind`); how a node follows the one before
/// (`DirectModule::programmatic`) is its kernel entry's, alike for every
/// class of a layout, which binding asserts.
pub(super) fn launch_structure(geometry: &[Option<super::LaunchGeometry>], into: &mut Vec<u64>) {
    assert!(geometry.len() <= 64, "a call declares at most 64 launches");
    into.push(
        geometry
            .iter()
            .enumerate()
            .filter(|(_, launch)| launch.is_some_and(|launch| !launch.is_empty()))
            .fold(0, |made, (ordinal, _)| made | 1 << ordinal),
    );
}

/// Every buffer `(allocation_identity, suballoc_lease_identity, offset,
/// view_bytes, address)` and scalar-result slot `calls` of `list` bind, in
/// dispatch order, plus their weak dependencies (including `SlabHold` leases
/// for pooled views inside shared `PoolBlock` allocations).
fn extend_buffer_bindings(
    list: &impl DispatchList,
    calls: Range<usize>,
    into: &mut Vec<u64>,
    mut push_dep: impl FnMut(WeakDep),
) {
    let mut buffers: Vec<(&Allocation, u64)> = Vec::new();
    let mut views: Vec<(u64, Option<(u64, WeakDep)>)> = Vec::new();
    for index in calls {
        buffers.clear();
        views.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        list.buffer_views(index, &mut views);
        for (i, &(allocation, offset)) in buffers.iter().enumerate() {
            push_dep(allocation.weak());
            let (view_bytes, suballoc_id) = match views.get(i) {
                Some((bytes, Some((lease_id, dep)))) => {
                    push_dep(dep.clone());
                    (*bytes, *lease_id)
                }
                Some((bytes, None)) => (*bytes, 0),
                None => (allocation.bytes(), 0),
            };
            into.extend([
                allocation.identity(),
                suballoc_id,
                offset,
                view_bytes,
                cuda_buffer(allocation).pointer() + offset,
            ]);
        }
        if let Some(slots) = dispatch.kernel.scalar_slots() {
            push_dep(slots.weak());
            into.extend([
                slots.identity(),
                slots.bytes(),
                cuda_buffer(slots).pointer(),
            ]);
        }
    }
}

#[cfg(test)]
mod dep_topology_tests {
    use super::*;
    use crate::native::graph_replays::RecordedGraph;
    use crate::native::hazard::{Reach, Through};
    use seismic_native_target::graph_cost::{GraphCensus, GraphCost};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RecordedNodeEdges {
        after: Vec<usize>,
        pure_raw_pdl: bool,
    }

    struct MockGraph {
        edges: Vec<RecordedNodeEdges>,
    }

    impl RecordedGraph for MockGraph {
        fn census(&self) -> GraphCensus {
            GraphCensus {
                graphs: 1,
                launches: self.edges.len() as u64,
                ..Default::default()
            }
        }

        fn idle(&self) -> Result<bool, CallError> {
            Ok(true)
        }

        fn updates_in_flight() -> bool {
            false
        }
    }

    struct RangeDispatchList<'a> {
        kernel: &'a super::super::NativePrepared,
        /// Per-call `(read_alloc_id, read_range, write_alloc_id, write_range)`.
        calls: Vec<(u64, Range<u64>, u64, Range<u64>)>,
    }

    const ACTIVE: [Option<super::super::LaunchGeometry>; 1] = [Some(super::super::LaunchGeometry {
        groups: [1, 1, 1],
        grid: None,
        barrier: None,
        threads: [1, 1, 1],
        shared_bytes: 0,
    })];

    impl DispatchList for RangeDispatchList<'_> {
        fn count(&self) -> usize {
            self.calls.len()
        }

        fn dispatch<'s>(&'s self, _index: usize, _buffers: &mut Vec<(&'s Allocation, u64)>) -> super::super::Dispatch<'s> {
            super::super::Dispatch {
                kernel: self.kernel,
                words: &[],
                launches: &ACTIVE,
                rounds: 1,
                representations: &[],
            }
        }

        fn reaches(&self, index: usize, reaches: &mut Vec<Reach>) {
            let (read_alloc, ref read_range, write_alloc, ref write_range) = self.calls[index];
            reaches.push(Reach {
                buffer: 0,
                allocation: read_alloc,
                offset: read_range.start,
                bytes: read_range.end - read_range.start,
                through: Through::Binding,
            });
            reaches.push(Reach {
                buffer: 1,
                allocation: write_alloc,
                offset: write_range.start,
                bytes: write_range.end - write_range.start,
                through: Through::Binding,
            });
        }

        fn encodes(&self, _index: usize, _ordinal: usize) -> bool {
            true
        }

        fn runs(&self) -> Option<Vec<super::super::PlanRun>> {
            None
        }
    }

    fn copy_kernel() -> Arc<super::super::NativePrepared> {
        use crate::native::{CpuLaunchVariants, CpuNativeKernels};
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        static KERNELS: CpuNativeKernels = CpuNativeKernels {
            digest: "cuda-dep-topology-test",
            elements: &[],
            launches: &[CpuLaunchVariants {
                kernel: "copy",
                variants: &crate::native::cpu::UNRUN_VARIANTS,
            }],
        };
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(seismic_lang::registry::BackendName::Cpu)
            .unwrap();
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "cuda-dep-topology.seismic".into(),
            text: "fn copy[N](x: &tensor[N] f32, y: &mut tensor[N] f32):\n    for i in 0..N:\n        y[i] = x[i]\n\nnative copy for cpu from \"copy.rs\":\n    static (N)\n    launch copy:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".into(),
        }]))
        .unwrap();
        super::super::NativePrepared::prepare(
            &device,
            &module,
            module.entry_named("copy").unwrap(),
            seismic_lang::entry::ElementBindings::new(),
            seismic_lang::checked::NativeSpecialization::new().with_static("N", 8),
            Some(&KERNELS),
        )
        .unwrap()
    }

    fn collect_edges(list: &RangeDispatchList<'_>, runs: &[super::super::PlanRun]) -> Vec<RecordedNodeEdges> {
        let mut edges = Vec::new();
        walk_whole_sequence_dag::<std::convert::Infallible>(list, runs, |step| {
            if let WholeSequenceStep::Launch {
                after,
                pure_raw_pdl,
                ..
            } = step
            {
                edges.push(RecordedNodeEdges {
                    after: after.to_vec(),
                    pure_raw_pdl,
                });
            }
            Ok(())
        })
        .unwrap_or_else(|never| match never {});
        edges
    }

    fn mock_run(plan_id: u64, regime: u64, layout: u64) -> super::super::PlanRun {
        super::super::PlanRun {
            plan: plan_id,
            regime,
            layout,
            calls: 0..2,
            timelines: Vec::new(),
            marks: Vec::new(),
            launched: false,
            holds_timelines: false,
            mirrors_upload: false,
            graph: Arc::new(super::super::LayoutGraph::new(
                Arc::from([1u64, 1u64]),
                Vec::new(),
            )),
        }
    }

    /// Astra `m5eeyw`: CUDA whole-sequence graph reuse MUST be keyed on the
    /// actual recorded dependency topology (`DagOrder` predecessor lists + PDL
    /// eligibility derived from concrete allocation byte ranges).
    ///
    /// - Overlap-preserving size changes (same RAW/WAR/WAW graph, e.g. repeat
    ///   requests with different prompt/KV lengths) produce the EXACT same
    ///   dependency key and reuse the cached graph via Tier 2.5 (`recorded=0`).
    /// - Overlap-changing size changes (writer `[0,4)` -> `[0,8)` beside reader
    ///   `[4,8)`) produce a DISTINCT dependency key so a fresh graph with the
    ///   true RAW edge is recorded (and never reused or stolen even under tight
    ///   1-graph budget).
    #[test]
    fn whole_sequence_dependency_topology_keying_reuses_overlap_preserving_and_separates_overlap_changing() {
        let kernel = copy_kernel();
        let encoded = vec![vec![true], vec![true]];
        let retained: Arc<dyn Any + Send + Sync> = Arc::new(());

        // Shared allocation `SHARED = 100`; distinct scratch allocations for
        // the non-overlapping operand of each call.
        const SHARED: u64 = 100;
        const SRC0: u64 = 101;
        const DST1: u64 = 102;

        // 1) Disjoint baseline: call 0 writes SHARED[0..4), call 1 reads SHARED[4..8).
        let list_disjoint_small = RangeDispatchList {
            kernel: &kernel,
            calls: vec![
                (SRC0, 0..4, SHARED, 0..4),
                (SHARED, 4..8, DST1, 0..4),
            ],
        };
        // 2) Overlap-preserving disjoint resize: call 0 writes SHARED[0..4), call 1 reads SHARED[16..64).
        let list_disjoint_large = RangeDispatchList {
            kernel: &kernel,
            calls: vec![
                (SRC0, 0..4, SHARED, 0..4),
                (SHARED, 16..64, DST1, 0..48),
            ],
        };
        // 3) Overlap-changing resize (Astra m5eeyw): call 0 widens write to SHARED[0..8) beside reader SHARED[4..8).
        let list_raw_small = RangeDispatchList {
            kernel: &kernel,
            calls: vec![
                (SRC0, 0..8, SHARED, 0..8),
                (SHARED, 4..8, DST1, 0..4),
            ],
        };
        // 4) Overlap-preserving RAW resize (normal repeat request with larger prompt/KV length):
        //    call 0 writes SHARED[0..64), call 1 reads SHARED[32..64).
        let list_raw_large = RangeDispatchList {
            kernel: &kernel,
            calls: vec![
                (SRC0, 0..64, SHARED, 0..64),
                (SHARED, 32..64, DST1, 0..32),
            ],
        };

        // All four share the exact same layout, launch mask, and compiled `regime`
        // (differing only in plan_id / byte ranges).
        let run_1 = [mock_run(1, 777, 42)];
        let run_2 = [mock_run(2, 777, 42)];
        let run_3 = [mock_run(3, 777, 42)];
        let run_4 = [mock_run(4, 777, 42)];

        let edges_disjoint_small = collect_edges(&list_disjoint_small, &run_1);
        let edges_disjoint_large = collect_edges(&list_disjoint_large, &run_2);
        let edges_raw_small = collect_edges(&list_raw_small, &run_3);
        let edges_raw_large = collect_edges(&list_raw_large, &run_4);

        assert_eq!(
            edges_disjoint_small,
            vec![
                RecordedNodeEdges { after: vec![], pure_raw_pdl: false },
                RecordedNodeEdges { after: vec![], pure_raw_pdl: false },
            ],
            "disjoint [0,4) and [4,8) must record no RAW edge"
        );
        assert_eq!(edges_disjoint_small, edges_disjoint_large);
        assert_eq!(
            edges_raw_small,
            vec![
                RecordedNodeEdges { after: vec![], pure_raw_pdl: false },
                RecordedNodeEdges { after: vec![0], pure_raw_pdl: true },
            ],
            "widened [0,8) beside [4,8) must record a pure RAW edge from node 0"
        );
        assert_eq!(edges_raw_small, edges_raw_large);

        let shaped_disjoint_small = shaped_whole_sequence(&list_disjoint_small, &run_1, &encoded);
        let shaped_disjoint_large = shaped_whole_sequence(&list_disjoint_large, &run_2, &encoded);
        let shaped_raw_small = shaped_whole_sequence(&list_raw_small, &run_3, &encoded);
        let shaped_raw_large = shaped_whole_sequence(&list_raw_large, &run_4, &encoded);

        assert_eq!(
            shaped_disjoint_small.key, shaped_disjoint_large.key,
            "overlap-preserving disjoint size change must share the exact same Shaped::key"
        );
        assert_ne!(
            shaped_disjoint_small.key, shaped_raw_small.key,
            "overlap-changing [0,4)->[0,8) beside [4,8) MUST produce a distinct Shaped::key"
        );
        assert_eq!(
            shaped_raw_small.key, shaped_raw_large.key,
            "overlap-preserving RAW size change must share the exact same Shaped::key"
        );

        // Verify end-to-end replay cache behavior with generous budget (2 graphs).
        let replays: Replays<MockGraph> = Replays::default();
        let budget_2 = GraphCensus {
            graphs: 2,
            launches: 4,
            ..Default::default()
        };
        let census_1 = GraphCensus {
            graphs: 1,
            launches: 2,
            ..Default::default()
        };

        // Step 1: Record disjoint baseline.
        let (taken_1, guard_1) = replays
            .record_or_direct(
                std::slice::from_ref(&shaped_disjoint_small),
                budget_2,
                GraphCost::None,
                |_| census_1,
                &retained,
                || Ok(()),
                |_| Ok(MockGraph { edges: edges_disjoint_small.clone() }),
            )
            .unwrap();
        let id_disjoint = taken_1[0].expect("disjoint graph recorded");
        replays
            .replay(&shaped_disjoint_small, id_disjoint, |_, _| Ok(()), |g| {
                assert_eq!(g.edges, edges_disjoint_small);
                Ok(())
            })
            .unwrap();
        drop(guard_1);
        assert_eq!(replays.counts().recorded, 1);

        // Step 2: Overlap-preserving disjoint resize -> MUST hit Tier 2.5 (recorded stays 1, same graph id).
        let (taken_2, guard_2) = replays
            .record_or_direct(
                std::slice::from_ref(&shaped_disjoint_large),
                budget_2,
                GraphCost::None,
                |_| census_1,
                &retained,
                || panic!("overlap-preserving resize must reuse cached graph without draining"),
                |_| panic!("overlap-preserving resize must reuse cached graph without recording"),
            )
            .unwrap();
        assert_eq!(
            taken_2[0],
            Some(id_disjoint),
            "overlap-preserving resize must reuse cached graph via Tier 2.5"
        );
        let mut updated_on_reuse = false;
        replays
            .replay(
                &shaped_disjoint_large,
                id_disjoint,
                |_, update| {
                    updated_on_reuse = update == ReplayUpdate::Launches;
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert!(updated_on_reuse, "different launch_bound must trigger param update");
        drop(guard_2);
        assert_eq!(replays.counts().recorded, 1);

        // Step 3: Overlap-changing [0,4)->[0,8) beside [4,8) -> MUST NOT reuse
        // `id_disjoint`; MUST record a fresh graph with the true RAW edge `[0]`.
        let (taken_3, guard_3) = replays
            .record_or_direct(
                std::slice::from_ref(&shaped_raw_small),
                budget_2,
                GraphCost::None,
                |_| census_1,
                &retained,
                || Ok(()),
                |_| Ok(MockGraph { edges: edges_raw_small.clone() }),
            )
            .unwrap();
        let id_raw = taken_3[0].expect("RAW graph recorded");
        assert_ne!(
            id_raw, id_disjoint,
            "overlap-changing resize must record a distinct graph with RAW edge"
        );
        replays
            .replay(&shaped_raw_small, id_raw, |_, _| Ok(()), |g| {
                assert_eq!(g.edges, edges_raw_small);
                Ok(())
            })
            .unwrap();
        drop(guard_3);
        assert_eq!(replays.counts().recorded, 2);

        // Step 4: Overlap-preserving RAW resize ([0,8) -> [0,64) beside [32,64))
        // -> MUST hit Tier 2.5 on `id_raw` (recorded stays 2, 0 new recordings!).
        let (taken_4, guard_4) = replays
            .record_or_direct(
                std::slice::from_ref(&shaped_raw_large),
                budget_2,
                GraphCost::None,
                |_| census_1,
                &retained,
                || panic!("overlap-preserving RAW resize must reuse cached graph without draining"),
                |_| panic!("overlap-preserving RAW resize must reuse cached graph without recording"),
            )
            .unwrap();
        assert_eq!(
            taken_4[0],
            Some(id_raw),
            "overlap-preserving RAW resize must reuse cached RAW graph via Tier 2.5"
        );
        replays
            .replay(&shaped_raw_large, id_raw, |_, _| Ok(()), |g| {
                assert_eq!(g.edges, edges_raw_large);
                Ok(())
            })
            .unwrap();
        drop(guard_4);
        assert_eq!(replays.counts().recorded, 2);

        // Step 5: Tight budget (1 graph total): switching from disjoint to RAW
        // MUST evict and record a fresh RAW graph, NEVER steal the stale
        // no-edge graph via Tier 3.
        let tight_replays: Replays<MockGraph> = Replays::default();
        let budget_1 = GraphCensus {
            graphs: 1,
            launches: 2,
            ..Default::default()
        };
        let (t1, g1) = tight_replays
            .record_or_direct(
                std::slice::from_ref(&shaped_disjoint_small),
                budget_1,
                GraphCost::None,
                |_| census_1,
                &retained,
                || Ok(()),
                |_| Ok(MockGraph { edges: edges_disjoint_small.clone() }),
            )
            .unwrap();
        let tight_disjoint_id = t1[0].unwrap();
        drop(g1);
        let (t2, g2) = tight_replays
            .record_or_direct(
                std::slice::from_ref(&shaped_raw_small),
                budget_1,
                GraphCost::None,
                |_| census_1,
                &retained,
                || Ok(()),
                |_| Ok(MockGraph { edges: edges_raw_small.clone() }),
            )
            .unwrap();
        let tight_raw_id = t2[0].unwrap();
        assert_ne!(
            tight_raw_id, tight_disjoint_id,
            "even under 1-graph budget, RAW submission must NEVER steal stale no-edge graph"
        );
        tight_replays
            .replay(&shaped_raw_small, tight_raw_id, |_, _| Ok(()), |g| {
                assert_eq!(g.edges, edges_raw_small);
                Ok(())
            })
            .unwrap();
        drop(g2);
        assert_eq!(tight_replays.counts().recorded, 2);
    }

    #[test]
    fn distinct_cufunction_regimes_never_share_or_steal_cuda_graph_exec() {
        let kernel = copy_kernel();
        const SRC0: u64 = 0x1001;
        const SHARED: u64 = 0x2002;
        const DST1: u64 = 0x3003;
        let list = RangeDispatchList {
            kernel: &kernel,
            calls: vec![
                (SRC0, 0..8, SHARED, 0..8),
                (SHARED, 4..8, DST1, 0..4),
            ],
        };
        let encoded = vec![vec![true], vec![true]];

        // Hold `layout` CONSTANT (`42`) and vary ONLY `regime` (`CUfunction` set)!
        let run_m1 = mock_run(100, 0x1111_2222_3333_4444, 42);
        let run_m4 = mock_run(101, 0xaaaa_bbbb_cccc_dddd, 42);
        let run_m4_kv2 = mock_run(102, 0xaaaa_bbbb_cccc_dddd, 42);

        // Whole-sequence keys MUST differ across regimes (different `CUfunction` sets)
        // and match within the same regime.
        let ws_m1 = shaped_whole_sequence(&list, std::slice::from_ref(&run_m1), &encoded);
        let ws_m4 = shaped_whole_sequence(&list, std::slice::from_ref(&run_m4), &encoded);
        let ws_m4_kv2 = shaped_whole_sequence(&list, std::slice::from_ref(&run_m4_kv2), &encoded);
        assert_ne!(
            ws_m1.key, ws_m4.key,
            "different CUfunction regimes must produce distinct whole-sequence graph keys"
        );
        assert_eq!(
            ws_m4.key, ws_m4_kv2.key,
            "same CUfunction regime must share whole-sequence graph key for Tier 2.5 reuse"
        );

        // Per-segment `shaped()` keys MUST also differ across regimes and match within a regime.
        let keys_m1 = ReplayKeys {
            runs: vec![run_m1],
            encoded: None,
        };
        let keys_m4 = ReplayKeys {
            runs: vec![run_m4],
            encoded: None,
        };
        let keys_m4_kv2 = ReplayKeys {
            runs: vec![run_m4_kv2],
            encoded: None,
        };
        let seg_m1 = shaped(&list, &keys_m1, &(0..2), &encoded, &[]);
        let seg_m4 = shaped(&list, &keys_m4, &(0..2), &encoded, &[]);
        let seg_m4_kv2 = shaped(&list, &keys_m4_kv2, &(0..2), &encoded, &[]);
        assert_ne!(
            seg_m1.key, seg_m4.key,
            "different CUfunction regimes must produce distinct per-segment graph keys"
        );
        assert_eq!(
            seg_m4.key, seg_m4_kv2.key,
            "same CUfunction regime must share per-segment graph key for Tier 2.5 reuse"
        );

        // Even under a 1-graph budget, `seg_m4` MUST NOT steal `seg_m1`'s `CUgraphExec`
        // (which would mutate `CUfunction` in place via `cuGraphExecKernelNodeSetParams`).
        let replays: Replays<MockGraph> = Replays::default();
        let retained: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let census_1 = GraphCensus {
            graphs: 1,
            launches: 2,
            ..Default::default()
        };
        let budget_1 = census_1;
        let edges = vec![
            RecordedNodeEdges {
                after: vec![],
                pure_raw_pdl: false,
            },
            RecordedNodeEdges {
                after: vec![0],
                pure_raw_pdl: true,
            },
        ];
        let (t1, g1) = replays
            .record_or_direct(
                std::slice::from_ref(&seg_m1),
                budget_1,
                GraphCost::None,
                |_| census_1,
                &retained,
                || Ok(()),
                |_| Ok(MockGraph { edges: edges.clone() }),
            )
            .unwrap();
        let id_m1 = t1[0].expect("M=1 graph recorded");
        drop(g1);
        let (t2, g2) = replays
            .record_or_direct(
                std::slice::from_ref(&seg_m4),
                budget_1,
                GraphCost::None,
                |_| census_1,
                &retained,
                || Ok(()),
                |_| Ok(MockGraph { edges: edges.clone() }),
            )
            .unwrap();
        let id_m4 = t2[0].expect("M=4 graph recorded");
        assert_ne!(
            id_m1, id_m4,
            "different CUfunction regime must NEVER steal an existing regime's CUgraphExec"
        );
        drop(g2);
    }

    #[test]
    fn s3_loaded_executable_pdl_edge_discharge() {
        // 170 SMs * 2 active blocks/SM = 340 CTAs wave capacity.
        assert!(is_loaded_launch_single_wave_pdl_safe(
            true,
            [340, 1, 1],
            [256, 1, 1],
            2,
            170
        ));
        // 341 CTAs requires 2 waves -> MUST NOT be single-wave PDL safe!
        assert!(!is_loaded_launch_single_wave_pdl_safe(
            true,
            [341, 1, 1],
            [256, 1, 1],
            2,
            170
        ));
        // Loaded occupancy dropped to 1 block/SM (e.g. ptxas raised CU_FUNC_ATTRIBUTE_NUM_REGS)
        // -> 200 CTAs > 170 capacity -> rejected at loaded-executable edge selection!
        assert!(!is_loaded_launch_single_wave_pdl_safe(
            true,
            [200, 1, 1],
            [256, 1, 1],
            1,
            170
        ));
        // Non-programmatic module or 0 active blocks -> rejected.
        assert!(!is_loaded_launch_single_wave_pdl_safe(
            false,
            [1, 1, 1],
            [256, 1, 1],
            2,
            170
        ));
        assert!(!is_loaded_launch_single_wave_pdl_safe(
            true,
            [1, 1, 1],
            [256, 1, 1],
            0,
            170
        ));

        // Edge admission: pure RAW + single single-wave producer + programmatic consumer -> PDL.
        let producer_safe = [true, false];
        assert!(admit_loaded_pdl_edge(true, &[0], &producer_safe, true));
        // Multi-wave producer (index 1) -> ordinary barrier edge (false).
        assert!(!admit_loaded_pdl_edge(true, &[1], &producer_safe, true));
        // Non-RAW (WAR/WAW) or multiple predecessors -> ordinary barrier edge (false).
        assert!(!admit_loaded_pdl_edge(false, &[0], &producer_safe, true));
        assert!(!admit_loaded_pdl_edge(true, &[0, 1], &producer_safe, true));
        // Non-programmatic consumer -> ordinary barrier edge (false).
        assert!(!admit_loaded_pdl_edge(true, &[0], &producer_safe, false));
    }
}
