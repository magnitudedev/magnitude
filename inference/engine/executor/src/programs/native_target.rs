//! Ordered target execution through sealed Seismic native graphs. A step
//! queues one run per graph without waiting; the device queue orders them,
//! and the returned submission owns the launch until completion is observed.
//! A chain of steps interleaves their runs block by block, as a wavefront
//! at a scratch-served layer: each step's back there, then its next block,
//! so the next layer's requests are published while the layer's later
//! backs wait.

use super::{
    Branded, Chain, DeviceSubmission, TargetProgram,
    graph::readout::{
        BoundTargetReadoutGraphs, PreparedFeatureInputs, ReadoutClass, ReadoutKind, certifies,
        shapes, write_selection,
    },
    native_target_graph::{
        BankRun, BoundTargetGraphs, CarryPorts, EntryTokens, GroupBuffers, LaunchControl, LaunchControlLayout,
        TokenRow, complete, packed_selection_scores,
    },
};
use crate::device_table::{SelectedRead, SubmittedRead};
use crate::host_tables::HostTableError;
use crate::stored_table::{NoticeStep, StepRows, StoredTable};
use crate::operators::attention::graph::{AttentionReadControls, IndexerHistoryPorts};
use crate::operators::attention::pooled::ListPorts;
use crate::operators::block::{BankPorts, HistoryPorts};
use crate::operators::streams::ResidualCarry;
use crate::experts::{AheadOf, DecodeRow, StepRoute};
use crate::operators::routed::split::{RunStage, SplitPorts};
use crate::{
    DeviceError, GraphOutputTensor, InvariantError,
    NativeGraphOutputLease, NativeGraphWorkspaceLease, SubmitError, TargetGraphOutputLease,
    TargetGraphWorkspaceLease, TargetLaunchCore, TargetLaunchWorkspace, TargetTokens,
    ValidatedTargetLaunch, completion::CompletionWaiter, native::AttestedState,
};
use magnitude_batching::{Demand, TargetBatchUpload};
use magnitude_family_contracts::Decoder;
use magnitude_kernels::{conditioning_overlay, feature_copy};
use magnitude_state::LayerRef;
use seismic::{
    Device, Element, NativeGraphCompletion, NativeGraphOutputs, NativeGraphPlan,
    NativeGraphSequence, NativePort, NativeQueue, Tensor,
};
use std::{borrow::Cow, cell::RefCell, collections::BTreeMap, rc::Rc, sync::Arc, time::Instant};

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "native target program",
        detail: detail.into(),
    })
}

/// Host tokens as entry input rows: the `sample_rows` result layout
/// (token, status), status 0.
fn token_rows(tokens: &[i32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| [*token, 0])
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A launch's encoded visible spans, `segments` a row, with each row's
/// padded to `padded` spans by empty ones.
fn padded_spans(visible: &[u8], segments: u64, padded: u64) -> Vec<u8> {
    let (row, padded) = (segments as usize * 8, padded as usize * 8);
    visible
        .chunks_exact(row)
        .flat_map(|spans| {
            spans
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0, padded - row))
        })
        .collect()
}


fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Step `sequence`'s words (`routed_step`'s `sequence`) as bytes.
fn step_bytes(step: u64, front: u32, active_rows: u32) -> Vec<u8> {
    magnitude_kernels::step_words_for(step, front, active_rows)
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// Doubling submission-chunk schedule (`4, 8, 16, 32, 32, …` runs per queue
/// submission, capped at [`Self::MAX_LIMIT`]): the single owner used both by
/// [`StepSubmitter`] at execution time and by
/// [`crate::ExecutionPlan::command_buffer_capacity`] when sizing the command
/// queue at load time. Starting at `4` keeps `Entry` (which ends on an
/// `MTLSharedEvent` on Metal) and the leading blocks (`Block 0..`) in the same
/// `DirectBatch`, eliminating the `Entry`-only micro-submission cut
/// (`Sub 1 -> Sub 2`) that triggers intermittent +260–330 ms Metal queue
/// stalls on macOS / Apple Silicon while preserving fast first-chunk launch.
/// Capping decode at `32` leaves decode steps (4 + 8 + 16 + 32 = 60 runs)
/// unchanged while bounding very deep models. Prefill runs process up to 512
/// rows per dispatch (orders of magnitude heavier per run than decode), so
/// prefill caps at `4` runs per submission to keep every single queue
/// submission well below OS/driver/hypervisor GPU hang watchdogs (Windows WDDM
/// 2s TDR, Linux `amdgpu` / SR-IOV `lockup_timeout`, macOS Metal watchdog)
/// with negligible (< 0.1%) submission boundary overhead.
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

    /// Reset chunk limit after a synchronous mid-step GPU drain
    /// (`wait_completion`), preserving this schedule's `max_limit`:
    /// `2` coalesces `DecodeBack(L) + DecodeFront(L+1)` on consecutive split
    /// layers into one submission while immediately flushing `DecodeBack(L) +
    /// Whole(L+1)` so a drained GPU never sits idle while 8–32 gated `Whole`
    /// layers are bound on the host.
    pub(crate) const fn after_drain(self) -> Self {
        Self {
            limit: 2,
            max_limit: self.max_limit,
        }
    }

    const fn limit(self) -> usize {
        self.limit
    }

    fn advance(&mut self) {
        self.limit = self.limit.saturating_mul(2).min(self.max_limit);
    }

    /// Number of queue submissions required for `runs` queued runs under
    /// `schedule`.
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
}

/// Submits a step's runs in sequences of doubling length (1, 2, 4, … runs):
/// the device starts on the first run as soon as it is queued, and each
/// sequence is queued while the device executes the previous ones, so a step
/// of N runs has about log2(N) submission boundaries instead of N. Every run
/// replays one of the graphs its family's slots hold
/// (`seismic::NativeGraphFamily::launch`), so a sequence of any length and
/// mix of places and classes records nothing once each shape has run. A
/// scratch-served chain's submissions are its release's boundaries
/// ([`RunningRelease`]).
/// One queued `OnceStage::Fill` awaiting producer-enqueued host-tier -> VRAM
/// scratch DMA (`ExpertTransport::submit_prefill_dma`) before its consuming
/// `Pass` runs on `NativeQueue::Compute`.
struct PendingPrefillDma {
    bank: Arc<crate::experts::ExpertBank>,
    group: u64,
    block: usize,
    layer: usize,
    place: usize,
    sequence: u64,
    window: u64,
    front_epoch: std::num::NonZeroU64,
}

/// RAII guard for a generation-scoped prefill `Pass` reader reservation.
///
/// Guarantees by construction:
/// - Early return before GPU submission (`backs.next()` empty, attach error, or
///   subsequent place sync error) closes reader admission with 0 readers so the
///   generation retires cleanly once the producer stops.
/// - Normal GPU submission registers the completion and closes reader admission
///   atomically via `ExpertBank::track_pass_completion`.
/// - Failed submission or unwind after an accepted GPU submission quarantines
///   the generation so uncertain GPU storage is never prematurely freed.
struct TrackedPrefillPass {
    bank: Arc<crate::experts::ExpertBank>,
    key: crate::experts::transport::PassKey,
    closes_generation: bool,
    submitted: bool,
    finalized: bool,
}

impl TrackedPrefillPass {
    fn new(
        bank: Arc<crate::experts::ExpertBank>,
        key: crate::experts::transport::PassKey,
        closes_generation: bool,
    ) -> Self {
        Self { bank, key, closes_generation, submitted: false, finalized: false }
    }

    fn close_empty(&mut self) {
        if !self.finalized {
            self.finalized = true;
            if self.closes_generation {
                self.bank.transport().close_pass_readers(self.key);
            }
        }
    }

    fn quarantine(&mut self) {
        if !self.finalized {
            self.finalized = true;
            self.bank.transport().quarantine_pass(self.key);
        }
    }
}

impl Drop for TrackedPrefillPass {
    fn drop(&mut self) {
        if self.finalized {
            return;
        }
        if self.submitted {
            self.bank.transport().quarantine_pass(self.key);
        } else {
            self.bank.transport().close_pass_readers(self.key);
        }
    }
}

pub(crate) struct ReservedUnifiedFlight {
    bank: Arc<crate::experts::ExpertBank>,
    gen: u64,
    committed: bool,
}

impl ReservedUnifiedFlight {
    pub(crate) fn new(bank: Arc<crate::experts::ExpertBank>, gen: u64) -> Self {
        Self {
            bank,
            gen,
            committed: false,
        }
    }
}

impl Drop for ReservedUnifiedFlight {
    fn drop(&mut self) {
        if !self.committed {
            self.bank.cancel_unified_decode_flight(self.gen);
        }
    }
}

struct StepSubmitter<'p> {
    device: Device,
    release: Option<RunningRelease<'p>>,
    sequence: NativeGraphSequence,
    queued: usize,
    schedule: SubmissionChunks,
    completions: Vec<(u64, NativeGraphCompletion)>,
    /// Monotonic counter assigned to each non-empty `Compute` submission
    /// flushed via `flush()`, so `enqueue_prefill_dma` can wait on the exact
    /// `Front(L)` submission that wrote a set's `routed_scratch_request`
    /// words instead of draining unrelated later compute (`Pass`/`Combine`).
    flush_epoch: u64,
    /// Highest `flush_epoch` already observed complete on the `Compute` queue.
    waited_epoch: u64,
    /// Set if an intermediate `flush_and_wait` failed after popping its
    /// completion from `self.completions`, so `refuse()` never treats the
    /// device as drained when a waited submission faulted.
    wait_failed: bool,
    /// Expert banks whose async `DecodeReactor` received committed unified
    /// streamed decode layers during this submission, with the highest `gen`
    /// committed per bank, drained through that generation after GPU completion
    /// in `TargetOutput::complete` or fully in `StepSubmitter::abandon_unsubmitted`.
    decode_reactor_banks: Vec<(Arc<crate::experts::ExpertBank>, u64)>,
    /// Reserved host-gated unified decode flight queued as the terminal graph
    /// in `self.sequence`: flushed immediately in `queue_as_with_unified`,
    /// committed to `DecodeReactor` right before `sequence.submit()` (so even a
    /// synchronous backend `stream.synchronize()` fallback sees it awake),
    /// cancelled via `Drop` if submission never runs, or failed/unblocked via
    /// `fail_unified_decode_flights()` on submission error or partial issue
    /// failure.
    pending_unified: Option<ReservedUnifiedFlight>,
    /// Queued `OnceStage::Fill` launches whose host-tier -> scratch DMA will
    /// be coalesced and submitted right before their consuming `Pass` without
    /// draining `Compute` or calling `cuEventSynchronize`.
    pending_prefill_dma: Vec<PendingPrefillDma>,
    /// Exclusive host-visible per-layer prompt route buffers for grouped
    /// prefill chains (`GroupBuffers::acquire_prompt_routes`), attached to the
    /// last step of the chain so `TargetOutput::complete` emits
    /// `Told::PromptRoutes` after all GPU completions finish.
    prompt_routes: Option<PromptRoutesCapture>,
    /// The stored-table reads of the runs since the last submission, the
    /// first `queued_reads` of them the queued runs', then of the submitted
    /// runs.
    pending_reads: Vec<StoredRead>,
    queued_reads: usize,
    reads: Vec<StoredRead>,
    /// Pre-queued stored-table steps whose gates/reads have not yet been bound
    /// into a block run; abandoned on error so they never poison the table.
    prequeued_reads: Vec<StoredRead>,
    /// The landed reads of the runs since the last submission, the first
    /// `queued_landed` of them the queued runs', then of the submitted
    /// runs.
    pending_landed: Vec<SelectedRead>,
    queued_landed: usize,
    landed: Vec<SubmittedRead>,
    /// Most recent measured completion wait duration, used to scale the
    /// non-blocking poll budget to a bounded fraction of layer duration.
    last_wait: Option<std::time::Duration>,
    /// Park registrations and site-request publications deferred from runs
    /// currently buffered in `self.sequence`: activated immediately before
    /// `sequence.submit()` and unwound automatically if submission fails or
    /// fails partway after draining its committed prefix.
    pending_parks: crate::experts::QueuedParks,
    retained: Vec<Box<dyn std::any::Any + Send>>,
    #[cfg(test)]
    fail_next_flush: Option<SubmitError>,
}

/// A scratch-served chain's release of its load's expert bank beside its
/// running steps (`ExpertBank::release_running`), taken at each submission
/// of its runs: the bank, the chain's prompt group, what reads
/// memory, the last block every pass of which is queued and the last
/// submitted, and the block a cut's install awaits the submission of. A
/// chain's encoding is throttled by the device, so its submissions come at
/// the device's pace (a 16k prompt's chain of 31 chunks, 43 s on an M4 Pro,
/// about every 29 ms): memory another program takes while it runs is
/// answered within the passes the watcher decided ahead of them, not at
/// the chain's end.
struct RunningRelease<'p> {
    bank: Arc<crate::experts::ExpertBank>,
    chain: crate::experts::ScratchGroup,
    pressure: &'p dyn Fn() -> Option<crate::domain::RunningPressure>,
    queued: Option<usize>,
    submitted: Option<usize>,
    awaits: Option<usize>,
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

impl<'p> StepSubmitter<'p> {
    fn new(device: &Device, release: Option<RunningRelease<'p>>, prefill: bool) -> Self {
        Self {
            device: device.clone(),
            release,
            sequence: device.native_sequence(NativeQueue::Compute),
            queued: 0,
            schedule: if prefill {
                SubmissionChunks::prefill()
            } else {
                SubmissionChunks::new()
            },
            completions: Vec::new(),
            flush_epoch: 0,
            waited_epoch: 0,
            wait_failed: false,
            decode_reactor_banks: Vec::new(),
            pending_unified: None,
            pending_prefill_dma: Vec::new(),
            prompt_routes: None,
            pending_reads: Vec::new(),
            queued_reads: 0,
            reads: Vec::new(),
            prequeued_reads: Vec::new(),
            pending_landed: Vec::new(),
            queued_landed: 0,
            landed: Vec::new(),
            last_wait: None,
            pending_parks: crate::experts::QueuedParks::default(),
            retained: Vec::new(),
            #[cfg(test)]
            fail_next_flush: None,
        }
    }

    /// Host-visible `[rows, K]` `i32` route chunked buffer override for block
    /// `index` when capturing grouped-prefill per-row routes.
    fn prompt_routes_buffer(&self, index: usize) -> Option<&super::native_target_graph::ChunkedRowBuffer> {
        self.prompt_routes.as_ref().and_then(|capture| capture.lease.routes(index))
    }

    /// The next run queued reads a stored table at its step `value`.
    fn reads(&mut self, table: Arc<StoredTable>, value: u64) {
        self.pending_reads.push(StoredRead { table, value });
    }

    /// Track a pre-queued stored-table step until its n-gram block binds it
    /// into the graph (`activate_prequeued_read`), so an earlier error abandons
    /// it instead of leaking or poisoning the table.
    fn prequeue_read(&mut self, table: Arc<StoredTable>, value: u64) {
        self.prequeued_reads.push(StoredRead { table, value });
    }

    /// Move a previously pre-queued stored-table step into `pending_reads` now
    /// that its n-gram block is binding its gate and read signal into the run.
    fn activate_prequeued_read(&mut self, table: Arc<StoredTable>, value: u64) {
        if let Some(pos) = self
            .prequeued_reads
            .iter()
            .position(|read| Arc::ptr_eq(&read.table, &table) && read.value == value)
        {
            self.prequeued_reads.remove(pos);
        }
        self.pending_reads.push(StoredRead { table, value });
    }

    /// The next run queued makes the landed read `read`.
    fn lands(&mut self, read: SelectedRead) {
        self.pending_landed.push(read);
    }

    /// Whether `self.device` has a separate host-staging store (discrete GPU)
    /// rather than a single unified memory pool.
    fn split_host(&self) -> bool {
        !crate::memory::ledger::shares_host(&self.device)
    }

    /// After a failure, once every already-submitted completion has been
    /// observed (`drained == true` iff every submitted compute run is proven
    /// quiescent): retire the stored-table reads of already-submitted runs
    /// (idempotently advancing the read timeline if a Vulkan transient refusal
    /// dropped a held submission before it ran), settle decode DMA landings
    /// safely, and abandon the stored-table steps of runs never submitted.
    ///
    /// `StoredTable::abort` is called ONLY when `drained == false` (genuine
    /// drain failure / `Unfenced` / `DeviceLost`) or if advancing the read
    /// timeline via `abandon` itself fails.
    fn abandon_unsubmitted(self, drained: bool, error: &SubmitError) {
        for (bank, max_gen) in self.decode_reactor_banks {
            let _ = bank.drain_decode_reactor_through(max_gen);
        }
        drop(self.pending_prefill_dma);
        for read in self.reads {
            if drained {
                if let Err(reason) = read.table.abandon(read.value) {
                    read.table
                        .abort(format!("abandon step {} failed: {reason}", read.value));
                }
            } else {
                read.table.abort(error.to_string());
            }
            read.table.retire(read.value);
        }
        for read in self.pending_reads {
            if drained {
                if let Err(reason) = read.table.abandon(read.value) {
                    read.table
                        .abort(format!("abandon step {} failed: {reason}", read.value));
                }
                read.table.retire(read.value);
            } else {
                read.table.abort(error.to_string());
            }
        }
        for read in self.prequeued_reads {
            if let Err(reason) = read.table.abandon(read.value) {
                read.table
                    .abort(format!("abandon step {} failed: {reason}", read.value));
            }
            read.table.retire(read.value);
        }
    }

    /// The steps of a chain whose runs all queued (`queue_chain`): each
    /// launch with its command sequences and expert step, the last taking
    /// every read.
    fn into_steps(self, runs: Chain<((ValidatedTargetLaunch, Banked), QueuedRuns)>) -> Chain<(ValidatedTargetLaunch, DeviceStep)> {
        // Each launch takes its command sequences, from where the
        // launch before it ended.
        let mut completions = self.completions.into_iter().map(|(_, completion)| completion);
        let mut taken = 0;
        let mut steps = runs.map(|((launch, banked), runs)| {
            let step = DeviceStep {
                readout: runs.readout,
                commits: runs.commits,
                cold_prep: runs.cold_prep,
                completions: completions.by_ref().take(runs.sequences - taken).collect(),
                stored_reads: Vec::new(),
                landed_reads: Vec::new(),
                expert_step: banked.map(|(_, step)| step),
                retained: Vec::new(),
                decode_reactor_banks: Vec::new(),
                prompt_routes: None,
            };
            taken = runs.sequences;
            (launch, step)
        });
        // Every launch's reads are queued before the first ends, and
        // a chain of several launches is one request that commits as
        // one: its last step, which completes once every read's gate
        // opened, takes them all.
        let (_, last) = steps.last_mut();
        last.stored_reads = self.reads;
        last.landed_reads = self.landed;
        last.retained = self.retained;
        last.decode_reactor_banks = self.decode_reactor_banks;
        last.prompt_routes = self.prompt_routes;
        steps
    }

    /// Normalize `error` against `split_host`, observe every remaining
    /// completion outcome (never short-circuiting so all in-flight runs drain),
    /// escalate to `DeviceLost` if any drained completion observed device loss,
    /// and settle `StoredTable` reads without poisoning tables when the device
    /// is proven drained.
    fn finalize_refusal(
        self,
        error: SubmitError,
        split_host: bool,
        remaining_outcomes: impl IntoIterator<Item = seismic::CompletionOutcome>,
    ) -> SubmitError {
        let error = error.normalize_resource(split_host);
        let mut remaining_drained = true;
        let mut drain_device_lost: Option<SubmitError> = None;
        for outcome in remaining_outcomes {
            match outcome {
                seismic::CompletionOutcome::Completed
                | seismic::CompletionOutcome::DrainedWithError(_) => {}
                seismic::CompletionOutcome::Undrained(err) => {
                    remaining_drained = false;
                    if !error.is_device_lost()
                        && drain_device_lost.is_none()
                        && err.is_device_lost()
                    {
                        drain_device_lost = Some(SubmitError::from_call_for(err, split_host));
                    }
                }
            }
        }
        let drained = !self.wait_failed && remaining_drained && !error.is_device_lost();
        self.abandon_unsubmitted(drained, &error);
        drain_device_lost.unwrap_or(error)
    }

    /// The refusal of a chain whose runs failed to queue (`queue_chain`):
    /// runs already submitted are observed, the rest abandoned, and each
    /// expert step refused.
    fn refuse(mut self, error: SubmitError, steps: Chain<(ValidatedTargetLaunch, Banked)>) -> super::ChainRefusal {
        // The failure is reported; outcomes of runs submitted before
        // it matter only for draining the device. Runs still queued
        // are dropped unsubmitted, and their stored-table steps
        // read nothing.
        let split_host = self.split_host();
        let completions = std::mem::take(&mut self.completions);
        let error = self.finalize_refusal(
            error,
            split_host,
            completions
                .into_iter()
                .map(|(_, completion)| completion.wait_outcome()),
        );
        // The device is past the chain's runs: each step is refused,
        // none fed, as no run of the chain's is known to have written
        // its records. A watcher that panicked fails the load.
        let (chain, expert_steps) = steps.unzip();
        let watcher = expert_steps.into_iter().flatten().map(|(_, step)| step.refuse()).filter_map(Result::err).reduce(|first, _| first);
        let error = match watcher {
            Some(failure) => invalid(format!("{error}; {failure}")),
            None => error,
        };
        super::ChainRefusal { error, chain }
    }

    /// Queue `ready`, `register` given its outputs before anything queued
    /// is submitted: a run's parks are registered before the device can
    /// reach them (`crate::experts::Parks`). Flushes immediately when the
    /// submission schedule limit is reached; callers holding an
    /// [`crate::ActiveGraphOutput`] should prefer [`Self::enqueue`] /
    /// [`Self::enqueue_as_with_unified`] followed by [`Self::flush_if_due`]
    /// after parking or publishing the output slot.
    fn queue(
        &mut self,
        ready: seismic::ReadyNativeGraphRun<'_>,
        register: impl FnOnce(&NativeGraphOutputs, &mut crate::experts::QueuedParks),
    ) -> Result<NativeGraphOutputs, SubmitError> {
        let outputs = self.enqueue(ready, register)?;
        self.flush_if_due()?;
        Ok(outputs)
    }

    /// Append `ready` to the pending sequence and invoke `register` without
    /// flushing to the device. Callers must follow up with
    /// [`Self::flush_if_due`] once any [`crate::ActiveGraphOutput`] has been
    /// parked or published.
    fn enqueue(
        &mut self,
        ready: seismic::ReadyNativeGraphRun<'_>,
        register: impl FnOnce(&NativeGraphOutputs, &mut crate::experts::QueuedParks),
    ) -> Result<NativeGraphOutputs, SubmitError> {
        self.enqueue_as_with_unified(ready, false, None, |outputs, parks| {
            register(outputs, parks);
            Ok(())
        })
        .map(|(outputs, _)| outputs)
    }

    fn enqueue_as_with_unified(
        &mut self,
        ready: seismic::ReadyNativeGraphRun<'_>,
        sampled: bool,
        unified: Option<ReservedUnifiedFlight>,
        register: impl FnOnce(&NativeGraphOutputs, &mut crate::experts::QueuedParks) -> Result<(), SubmitError>,
    ) -> Result<(NativeGraphOutputs, Option<seismic::NativeSpans>), SubmitError> {
        assert!(
            self.pending_unified.is_none(),
            "host-gated unified flight must flush immediately as the terminal graph of its sequence"
        );
        let split_host = self.split_host();
        let (outputs, spans) = match sampled {
            true => ready
                .queue_sampled(&mut self.sequence)
                .map(|(outputs, spans)| (outputs, Some(spans)))
                .map_err(|err| SubmitError::from_call_for(err, split_host))?,
            false => (
                ready
                    .queue(&mut self.sequence)
                    .map_err(|err| SubmitError::from_call_for(err, split_host))?,
                None,
            ),
        };
        register(&outputs, &mut self.pending_parks)?;
        if let Some(flight) = unified {
            self.pending_unified = Some(flight);
        }
        (self.queued_reads, self.queued_landed) = (self.pending_reads.len(), self.pending_landed.len());
        self.queued += 1;
        Ok((outputs, spans))
    }

    /// Submit the buffered sequence when a host-gated unified flight is
    /// pending or the submission schedule's chunk limit has been reached.
    fn flush_if_due(&mut self) -> Result<(), SubmitError> {
        if self.pending_unified.is_some() {
            // Host-gated unified decode flights park the GPU compute stream on
            // `WAIT_VALUE_32(land_gate >= gen)` until `finish_flush()` commits
            // `gen` to `DecodeReactor`. Submit immediately so no subsequent
            // graph (unified or non-unified) can follow it in the same
            // sequence and block `cuGraphExec*SetParams` before `finish_flush()`
            // wakes the reactor.
            self.flush()?;
        } else if self.queued >= self.schedule.limit() {
            self.flush()?;
            self.schedule.advance();
        }
        Ok(())
    }

    /// Queue `ready`, a fill, `register` given its outputs before anything
    /// it is queued with is submitted, once what is queued is submitted, so
    /// no park of the fill holds work queued before it. Where fills run
    /// beside compute it is submitted alone on the fill queue
    /// (`seismic::NativeQueue::Fill`): the device orders it after the
    /// submitted work it must follow by what it touches, and later work
    /// after it likewise, so its moves and parks hold only what reads what
    /// it writes. On Metal, flush again right after queuing the fill so
    /// host-spinning `routed_round` kernels run in their own dedicated
    /// `MTLCommandBuffer` and never share a `MTLDispatchType::Concurrent`
    /// compute encoder or command-buffer lifetime with `Pass(L)`,
    /// `Combine(L)`, or `Front(L+1)` / `Readout`.
    fn fill(
        &mut self,
        ready: seismic::ReadyNativeGraphRun<'_>,
        register: impl FnOnce(&NativeGraphOutputs, &mut crate::experts::QueuedParks),
    ) -> Result<(), SubmitError> {
        self.flush()?;
        if self.device.backend() != seismic::BackendName::Cuda {
            self.queue(ready, register)?;
            if self.device.backend() == seismic::BackendName::Metal {
                self.flush()?;
            }
            return Ok(());
        }
        let split_host = self.split_host();
        let mut sequence = self.device.native_sequence(NativeQueue::Fill);
        let outputs = ready
            .queue(&mut sequence)
            .map_err(|err| SubmitError::from_call_for(err, split_host))?;
        let mut fill_parks = crate::experts::QueuedParks::default();
        register(&outputs, &mut fill_parks);
        let active_parks = fill_parks.activate();
        let completion = sequence
            .submit()
            .map_err(|err| SubmitError::from_call_for(err, split_host))?;
        if completion.has_issue_failure() {
            self.wait_completion(Some(completion))?;
            unreachable!("a completion with an issue failure must return Err from wait()");
        }
        active_parks.commit();
        self.completions.push((0, completion));
        Ok(())
    }

    /// Compute submission epoch of the graph most recently queued into
    /// `self.sequence`: `self.flush_epoch` if `queue()` just flushed it, or
    /// `self.flush_epoch + 1` if it is still buffered for the next `flush()`.
    fn last_queued_epoch(&self) -> std::num::NonZeroU64 {
        let epoch = if self.queued == 0 {
            self.flush_epoch
        } else {
            self.flush_epoch + 1
        };
        std::num::NonZeroU64::new(epoch)
            .expect("last_queued_epoch called before any Compute graph was queued")
    }

    /// Wait until the `Compute` submission at `epoch` (and, by FIFO queue
    /// order, every earlier `Compute` submission) has completed on the GPU,
    /// without draining later submissions already in flight.
    fn wait_through_epoch(&mut self, epoch: std::num::NonZeroU64) -> Result<(), SubmitError> {
        let epoch = epoch.get();
        if self.waited_epoch >= epoch {
            return Ok(());
        }
        if self.flush_epoch < epoch {
            self.flush()?;
        }
        let pos = self
            .completions
            .iter()
            .position(|(e, _)| *e == epoch)
            .expect("front compute submission epoch must be tracked in completions");
        let (_, completion) = self.completions.remove(pos);
        self.wait_completion(Some(completion))?;
        self.waited_epoch = self.waited_epoch.max(epoch);
        Ok(())
    }

    /// Non-blockingly poll the `Compute` submission at `epoch` (`cuEventQuery`
    /// on CUDA/WDDM). Returns `Ok(true)` once `epoch` has retired cleanly (and
    /// advances `self.waited_epoch`), `Ok(false)` while still running, or `Err`
    /// immediately if `epoch` faulted asynchronously on the GPU.
    fn poll_epoch(&mut self, epoch: std::num::NonZeroU64) -> Result<bool, SubmitError> {
        let epoch = epoch.get();
        if self.waited_epoch >= epoch {
            return Ok(true);
        }
        let Some(pos) = self.completions.iter().position(|(e, _)| *e == epoch) else {
            return Ok(true);
        };
        if !self.completions[pos].1.is_complete() {
            return Ok(false);
        }
        let (_, completion) = self.completions.remove(pos);
        self.wait_completion(Some(completion))?;
        self.waited_epoch = self.waited_epoch.max(epoch);
        Ok(true)
    }

    /// Wait on the host condvar for `Copies` async-DMA `PrefillFill` sync
    /// handles covering `(block, set, window)` and attach a cross-stream
    /// `cuStreamWaitEvent` (`follow_transfer`) before `Pass` runs on
    /// `NativeQueue::Compute` — zero `routed_round`, zero `routed_copy`, zero
    /// `cuEventSynchronize` drains.
    ///
    /// Returns `Some(TrackedPrefillPass)` carrying the atomically published
    /// generation token so `Pass(L)` registers its GPU completion against that
    /// exact generation (or closes reader admission cleanly on 0-reader abort).
    fn enqueue_prefill_dma(
        &mut self,
        block: usize,
        set: &std::ops::Range<usize>,
        window: u64,
        closes_generation: bool,
        shared_set_generation: bool,
    ) -> Result<Option<TrackedPrefillPass>, SubmitError> {
        if self.pending_prefill_dma.is_empty() {
            return Ok(None);
        }
        let (matching, remaining): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending_prefill_dma)
            .into_iter()
            .partition(|p| p.block == block && set.contains(&p.place) && p.window == window);
        self.pending_prefill_dma = remaining;
        if matching.is_empty() {
            return Ok(None);
        }
        // Flush any queued independent Compute work (`Front`/`Combine`) first
        // so the GPU stays busy while awaiting the host-side `Copies` sync.
        self.flush()?;
        let bank = matching[0].bank.clone();
        let group = matching[0].group;
        let layer = matching[0].layer;
        if bank.parks().kept() {
            let max_sequence = matching
                .iter()
                .map(|p| p.sequence)
                .max()
                .expect("matching is non-empty");
            if bank.parks().prefill_front_visible(layer) < max_sequence {
                // On boundary-parked backends (Vulkan), `OnceStage::Fill` is
                // skipped under `tier_copy_dma`, so no park boundary orders
                // `Front`'s host-visible `routed_scratch_request` writes.
                // Wait only on the `Front` submission epoch that wrote this
                // set's requests — never draining unrelated later `Pass` /
                // `Combine` / next-layer `Front` submissions already running
                // on the GPU — before exposing `layer` through `max_sequence`
                // to `Requests::serve`.
                let need_epoch = matching
                    .iter()
                    .map(|p| p.front_epoch)
                    .max()
                    .expect("matching is non-empty");
                self.wait_through_epoch(need_epoch)?;
                bank.parks().mark_prefill_front_visible(layer, max_sequence);
            }
        }
        let mut tracked: Option<TrackedPrefillPass> = None;
        for pending in matching {
            let front_epoch = pending.front_epoch;
            let ready = pending
                .bank
                .transport()
                .take_prefill_sync_while(
                    pending.layer,
                    pending.sequence,
                    pending.window,
                    std::time::Duration::from_millis(2),
                    || self.poll_epoch(front_epoch).map(|_| ()),
                    SubmitError::execution,
                )?;
            match &tracked {
                Some(existing) => {
                    debug_assert_eq!(
                        existing.key.generation, ready.generation,
                        "all places in pass set ({layer}, {:?}, {window}) share one ScratchGenId",
                        set,
                    );
                }
                None => {
                    tracked = Some(TrackedPrefillPass::new(
                        bank.clone(),
                        crate::experts::transport::PassKey {
                            generation: ready.generation,
                            group,
                            layer,
                            set_start: if shared_set_generation { 0 } else { set.start },
                            window,
                        },
                        closes_generation,
                    ));
                }
            }
            for sync in ready.syncs {
                self.follow_transfer(sync)?;
            }
        }
        Ok(tracked)
    }

    /// Commit any pending unified decode flight before `sequence.submit()` so
    /// `DecodeReactor` is already awake to serve `WAIT_VALUE_32` if trailing
    /// event recording fails and the backend falls back synchronously to
    /// `stream.synchronize()`. Any submission failure or partial issue failure
    /// immediately faults and unblocks `DecodeReactor` through `flight.gen` so
    /// unissued GPU flights cannot wedge `drain_decode_reactor_through()`.
    fn submit_sequence_with_unified(
        &mut self,
        sequence: NativeGraphSequence,
        issue_failure_reason: &str,
    ) -> Result<Option<NativeGraphCompletion>, SubmitError> {
        if sequence.is_empty() {
            return Ok(None);
        }
        let unified = self.pending_unified.take().map(|mut flight| {
            let bank = flight.bank.clone();
            let gen = flight.gen;
            flight.committed = true;
            bank.commit_unified_decode_flight(gen);
            self.track_decode_reactor(bank.clone(), gen);
            (bank, gen)
        });
        match sequence.submit() {
            Ok(completion) if completion.has_issue_failure() => {
                if let Some((bank, gen)) = unified {
                    bank.fail_unified_decode_flights(gen, issue_failure_reason);
                }
                Ok(Some(completion))
            }
            Ok(completion) => Ok(Some(completion)),
            Err(err) => {
                if let Some((bank, gen)) = unified {
                    bank.fail_unified_decode_flights(gen, "GPU compute sequence submission failed");
                }
                Err(SubmitError::from_call_for(err, self.split_host()))
            }
        }
    }

    /// Submit the current compute sequence containing `Pass(L)` immediately
    /// (BEFORE `Combine(L)` and `Front(L+1)`) and register its completion with
    /// `ExpertTransport` against `tracked.key.generation` so `Requests::serve`
    /// retires `Pass(L)`'s `ScratchRing` + `WindowTable` generation only after
    /// the GPU pass finishes. On submission error or post-submit failure,
    /// quarantines the generation rather than freeing uncertain GPU storage.
    fn flush_tracked_pass(&mut self, mut tracked: TrackedPrefillPass) -> Result<(), SubmitError> {
        self.queued = 0;
        let sequence = std::mem::replace(&mut self.sequence, self.device.native_sequence(NativeQueue::Compute));
        let active_parks = std::mem::take(&mut self.pending_parks).activate();
        match self.submit_sequence_with_unified(sequence, "tracked GPU pass issue failed partway") {
            Ok(Some(completion)) if completion.has_issue_failure() => {
                tracked.quarantine();
                self.wait_completion(Some(completion))?;
                unreachable!("a completion with an issue failure must return Err from wait()");
            }
            Ok(Some(completion)) => {
                active_parks.commit();
                tracked.submitted = true;
                if tracked.closes_generation {
                    tracked.bank.track_pass_completion(tracked.key, completion);
                } else {
                    tracked.bank.register_pass_reader(tracked.key, completion);
                }
                tracked.finalized = true;
                self.finish_flush();
            }
            Ok(None) => {
                tracked.close_empty();
                (self.queued_reads, self.queued_landed) = (0, 0);
            }
            Err(err) => {
                tracked.quarantine();
                return Err(err);
            }
        }
        Ok(())
    }

    /// Submit what is queued, with the reads its runs make; those of the
    /// run about to be queued stay pending. A submission is a boundary of
    /// the chain's release: every pass queued is submitted.
    fn flush(&mut self) -> Result<(), SubmitError> {
        let sequence = std::mem::replace(&mut self.sequence, self.device.native_sequence(NativeQueue::Compute));
        let pending_parks = std::mem::take(&mut self.pending_parks);
        self.queued = 0;
        let active_parks = pending_parks.activate();
        #[cfg(test)]
        if let Some(error) = self.fail_next_flush.take() {
            drop(sequence);
            return Err(error);
        }
        match self.submit_sequence_with_unified(sequence, "GPU compute sequence issue failed partway")? {
            Some(completion) if completion.has_issue_failure() => {
                self.wait_completion(Some(completion))?;
                unreachable!("a completion with an issue failure must return Err from wait()");
            }
            Some(completion) => {
                active_parks.commit();
                self.flush_epoch += 1;
                self.completions.push((self.flush_epoch, completion));
                self.finish_flush();
            }
            None => {
                (self.queued_reads, self.queued_landed) = (0, 0);
            }
        }
        Ok(())
    }

    fn finish_flush(&mut self) {
        debug_assert!(
            self.pending_unified.is_none(),
            "pending_unified must be committed before finish_flush"
        );
        self.reads.extend(self.pending_reads.drain(..self.queued_reads));
        self.landed
            .extend(self.pending_landed.drain(..self.queued_landed).map(SelectedRead::submitted));
        if let Some(release) = &mut self.release {
            release.submitted = release.queued;
            release.awaits = release.bank.release_running(release.chain, release.submitted, release.pressure);
        }
        (self.queued_reads, self.queued_landed) = (0, 0);
    }

    fn track_decode_reactor(&mut self, bank: Arc<crate::experts::ExpertBank>, gen: u64) {
        if let Some((_, max_gen)) = self
            .decode_reactor_banks
            .iter_mut()
            .find(|(b, _)| Arc::ptr_eq(b, &bank))
        {
            *max_gen = (*max_gen).max(gen);
        } else {
            self.decode_reactor_banks.push((bank, gen));
        }
    }

    /// Wait on a transfer batch's completion event (`cuStreamWaitEvent` on
    /// CUDA, timeline semaphore wait on Vulkan) before running any work queued
    /// in the current compute sequence.
    fn follow_transfer(&mut self, sync: seismic::TransferSync) -> Result<(), SubmitError> {
        let split_host = self.split_host();
        self.sequence
            .follow_transfer(sync)
            .map_err(|err| SubmitError::from_call_for(err, split_host))
    }

    /// Adaptive non-blocking poll budget derived from the most recently
    /// measured completion duration (`last_wait`):
    /// - For fast decode layers (`last_wait <= 1 ms`), spins up to
    ///   `last_wait / 2` (avoiding OS blocking-sync wakeup latency without
    ///   over-spinning).
    /// - For long prefill layers (`last_wait > 1 ms`), returns `Duration::ZERO`
    ///   so the thread blocks immediately on the hardware completion event.
    /// - Before any measurement, spins `Duration::ZERO` (pure hardware event
    ///   wait until a fast layer is observed).
    fn fast_poll_budget(last_wait: Option<std::time::Duration>) -> std::time::Duration {
        match last_wait {
            Some(dt) if dt <= std::time::Duration::from_millis(1) => dt / 2,
            _ => std::time::Duration::ZERO,
        }
    }

    /// Interpret one awaited completion outcome: `DrainedWithError` (such as a
    /// partial-issue `Capacity` refusal whose committed prefix drained cleanly
    /// or a Vulkan `transient_refusals` refusal after `Device::ended` drained)
    /// returns the normalized `SubmitError` WITHOUT setting `self.wait_failed`.
    /// Only `Undrained` (`CallError::Unfenced`, `DeviceLost`, timeout, or CUDA
    /// synchronize fault) marks `self.wait_failed = true`.
    fn record_wait_outcome(
        &mut self,
        outcome: seismic::CompletionOutcome,
        split_host: bool,
    ) -> Result<(), SubmitError> {
        match outcome {
            seismic::CompletionOutcome::Completed => Ok(()),
            seismic::CompletionOutcome::DrainedWithError(err) => {
                Err(SubmitError::from_call_for(err, split_host))
            }
            seismic::CompletionOutcome::Undrained(err) => {
                self.wait_failed = true;
                Err(SubmitError::from_call_for(err, split_host))
            }
        }
    }

    /// Wait on a submission's completion event, polling non-blockingly for an
    /// adaptive fraction of the measured layer duration before falling back to
    /// blocking `wait_outcome()`.
    /// Holds zero residency locks and uses zero `cuStreamWaitValue32`.
    fn wait_completion(&mut self, completion: Option<NativeGraphCompletion>) -> Result<(), SubmitError> {
        if let Some(completion) = completion {
            let poll_budget = Self::fast_poll_budget(self.last_wait);
            let started = std::time::Instant::now();
            if !poll_budget.is_zero() {
                while !completion.is_complete() {
                    if started.elapsed() >= poll_budget {
                        break;
                    }
                    std::thread::yield_now();
                }
            }
            let split_host = self.split_host();
            self.record_wait_outcome(completion.wait_outcome(), split_host)?;
            self.last_wait = Some(started.elapsed());
            self.schedule = self.schedule.after_drain();
        }
        Ok(())
    }

    /// Every pass of the chain's blocks through `through` is queued (none
    /// where no block's is): submitted at once where a cut's install awaits
    /// them, so it installs at this boundary.
    fn passed(&mut self, through: Option<usize>) -> Result<(), SubmitError> {
        let Some(release) = &mut self.release else {
            return Ok(());
        };
        release.queued = through;
        match release.awaits.zip(through) {
            Some((block, through)) if through >= block => self.flush(),
            _ => Ok(()),
        }
    }
}

/// Diagnostic output, chosen once when the program is bound.
#[derive(Clone, Copy)]
struct TargetTrace {
    batch: bool,
    blocks: bool,
}

impl TargetTrace {
    fn from_environment() -> Self {
        Self {
            batch: std::env::var_os("MAGNITUDE_TRACE_TARGET").is_some(),
            blocks: std::env::var_os("MAGNITUDE_TRACE_TARGET_BLOCKS").is_some(),
        }
    }
}

/// A sealed single-range conditioning overlay for one row count, or the
/// boundary capture's copy of one row. The source and the destination
/// hidden rows are late bindings, so a plan serves every placement of that
/// many rows. A step makes its slot with earlier steps in flight, and an
/// overlay's rows are a request's, which no load enumerates, so the plan is
/// launched (`seismic::NativeGraph::seal_launched`): its slot holds no
/// graph, and its one launch runs in its place in the step's submission.
#[derive(Clone)]
struct OverlayGraph {
    plan: NativeGraphPlan,
    source: NativePort,
    destination: NativePort,
}

#[derive(Clone)]
pub struct NativeTargetProgram {
    device: Device,
    state: AttestedState,
    geometry: Decoder,
    graphs: Rc<BoundTargetGraphs>,
    readout_graphs: Rc<BoundTargetReadoutGraphs>,
    /// Overlay plans by row count, sealed on first use.
    overlays: Rc<RefCell<BTreeMap<u64, OverlayGraph>>>,
    boundary_copy: Rc<RefCell<Option<OverlayGraph>>>,
    waiter: CompletionWaiter,
    trace: TargetTrace,
}

/// The launch whose rows a step runs: its advances' state and conditioning.
struct RowState<'a>(&'a TargetLaunchCore);

/// A pooled source's planes and reads (`RowState::pooled`).
struct PooledPlanes<'a> {
    window: Option<(usize, [&'a Tensor; 2])>,
    block_read: usize,
    rows: &'a Tensor,
    index_keys: Option<&'a Tensor>,
}

pub struct TargetReadoutGraphResult {
    pub features: GraphOutputTensor,
    pub logits: Option<GraphOutputTensor>,
    pub selected: Option<GraphOutputTensor>,
    /// The step's `[rows, 2]` (token, status) token rows in the readout's
    /// window, of a selecting readout of a fronting load
    /// (`TokenRowPorts`): the token row each selection was made on.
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
    /// The step's landed reads of the table rows the device selected its
    /// tokens for (`DeviceTable::read_selected`); none of a step of the
    /// host's tokens or of a table held whole.
    pub landed_reads: Vec<SubmittedRead>,
    /// The step's reads of stored tables (`StoredTable`).
    pub stored_reads: Vec<StoredRead>,
    /// The step of a streamed load's expert bank, until it completes.
    pub(crate) expert_step: Option<crate::experts::ExpertStep>,
    /// Device buffers/slots retained until the step's GPU completions finish.
    #[allow(dead_code)]
    pub(crate) retained: Vec<Box<dyn std::any::Any + Send>>,
    pub(crate) decode_reactor_banks: Vec<(Arc<crate::experts::ExpertBank>, u64)>,
    /// Host-visible per-layer prompt routes captured during a grouped prefill
    /// chain, extracted and emitted to `NameLedger` in [`TargetOutput::complete`].
    pub(crate) prompt_routes: Option<PromptRoutesCapture>,
    /// True if submitting this step built or waited on a cold graph family
    /// preparation (`BoundBarFamily`), so latency-sensitive callers can
    /// distinguish cold-prep submissions from steady-state decode steps.
    pub(crate) cold_prep: bool,
}

impl TargetOutput {
    /// Whether this submission built or waited on a cold graph family build.
    pub fn cold_prep(&self) -> bool {
        self.cold_prep
    }
}

/// Host-visible per-layer prompt routes captured during a grouped prefill
/// chain (`GroupBuffers::acquire_prompt_routes`), extracted into
/// [`crate::experts::PromptRoutes`] once all GPU completions of the chain
/// finish in [`TargetOutput::complete`].
pub(crate) struct PromptRoutesCapture {
    lease: super::native_target_graph::PromptRoutesLease,
    bank: Arc<crate::experts::ExpertBank>,
    /// `(region_start, tokens, row_requests)` for each grouped launch in the
    /// chain with host-supplied tokens.
    spans: Vec<(u64, Box<[crate::operation::TokenId]>, Box<[Option<crate::operation::RequestId>]>)>,
}

impl PromptRoutesCapture {
    /// Read captured per-row `[rows, K]` `i32` routes from the exclusively
    /// owned host-visible slot into [`crate::experts::PromptRoutes`].
    ///
    /// Must only be called after every GPU completion of the chain has finished
    /// (guaranteed by `DeviceSubmission::complete` calling `wait_all` before
    /// `TargetOutput::complete`).
    fn extract(self) -> Option<crate::experts::PromptRoutes> {
        let total_rows: usize = self.spans.iter().map(|(_, tokens, _)| tokens.len()).sum();
        if total_rows == 0 {
            return None;
        }
        let selected = self
            .lease
            .iter_blocks()
            .next()
            .and_then(|(_, buf)| buf.tail_extents().first().copied())
            .unwrap_or(0) as usize;
        if selected == 0 {
            return None;
        }
        let layers = self.bank.plan().layers().len();
        let mut layer_routes: Vec<Vec<u16>> = vec![Vec::new(); layers];
        let mut raw = Vec::<u8>::new();
        for (block_idx, buf) in self.lease.iter_blocks() {
            let Some(layer) = self.bank.plan().block_layer(block_idx) else {
                continue;
            };
            if layer >= layers || buf.tail_extents().first().copied().unwrap_or(0) as usize != selected {
                continue;
            }
            let region_rows = buf.region_rows().max(1);
            let mut routes = Vec::with_capacity(total_rows.saturating_mul(selected));
            let mut ok = true;
            for (region_start, span_tokens, _) in &self.spans {
                let count = span_tokens.len().saturating_mul(selected);
                if count == 0 {
                    continue;
                }
                let place = usize::try_from(region_start / region_rows).unwrap_or(usize::MAX);
                let Ok(slice) = buf.place_rows(place, span_tokens.len() as u64) else {
                    ok = false;
                    break;
                };
                raw.resize(count.saturating_mul(4), 0);
                // SAFETY: `TargetOutput::complete` runs only after all GPU
                // completions for this chain have finished, and `self.lease`
                // prevents any pipelined successor chain from reusing this slot.
                if unsafe { slice.read_shared(0, &mut raw) }.is_err() {
                    ok = false;
                    break;
                }
                for chunk in raw.chunks_exact(4) {
                    let expert = i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    routes.push(u16::try_from(expert).unwrap_or(u16::MAX));
                }
            }
            if ok && routes.len() == total_rows.saturating_mul(selected) {
                layer_routes[layer] = routes;
            }
        }
        let mut tokens = Vec::with_capacity(total_rows);
        let mut row_requests = Vec::with_capacity(total_rows);
        for (_, span_tokens, span_requests) in self.spans {
            tokens.extend_from_slice(&span_tokens);
            row_requests.extend_from_slice(&span_requests);
        }
        Some(crate::experts::PromptRoutes {
            tokens: tokens.into_boxed_slice(),
            row_requests: row_requests.into_boxed_slice(),
            layer_routes,
            selected,
        })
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
    /// The step of `batch` completed, or will never be used (an orphan's):
    /// its landed reads bring the rows they landed into slots of their own
    /// (`SubmittedRead::complete`), its expert bank's step completes (its
    /// misses `recorded` where the load records them), and its stored
    /// tables forget its failures. Each slot fails where a stored table's
    /// rows it named, or the experts its rows named, could not be read, and
    /// every slot where a landed read could not land its rows (the step then
    /// read other rows). A watcher that panicked serves no step again: the
    /// load fails.
    pub(crate) fn complete(
        mut self,
        batch: &magnitude_batching::ValidatedTargetBatch,
        recorded: Option<crate::experts::Recording>,
        timing: crate::experts::StepTiming,
    ) -> Result<CompletedTargetOutput, crate::InvariantError> {
        let mut reactor_error: Option<String> = None;
        for (bank, target_gate) in self.decode_reactor_banks.drain(..) {
            if let Err(err) = bank.drain_decode_reactor_through(target_gate) {
                if reactor_error.is_none() {
                    reactor_error = Some(err);
                }
            }
        }
        if let Some(detail) = reactor_error {
            return Err(crate::InvariantError {
                context: "decode dma reactor",
                detail,
            });
        }
        let landing = std::mem::take(&mut self.landed_reads)
            .into_iter()
            .map(SubmittedRead::complete)
            .fold(None, |failure, outcome| {
                failure.or(outcome.err().map(|detail| crate::WeightReadError { detail }))
            });
        let prompt_routes = self.prompt_routes.take().and_then(PromptRoutesCapture::extract);
        let step = self.expert_step.take().map(|step| {
            let step = match recorded {
                Some(recording) => step.recorded(recording),
                None => step,
            };
            match prompt_routes {
                Some(routes) => step.with_prompt_routes(routes),
                None => step,
            }
        });
        let expert_step = step.as_ref().map(crate::experts::ExpertStep::sequence);
        let (experts, unread) = match step.map(|step| step.complete_with(timing)) {
            None | Some(Ok(())) => (ExpertStepEnd::Ran, None),
            Some(Err(
                crate::experts::StepFailure::Read { rows, reason } | crate::experts::StepFailure::Site { rows, reason },
            )) => (ExpertStepEnd::Ran, Some((rows, crate::WeightReadError { detail: reason }))),
            Some(Err(crate::experts::StepFailure::Interrupted(reason))) => (ExpertStepEnd::Interrupted(reason), None),
            Some(Err(failure @ crate::experts::StepFailure::Watcher(_))) => {
                return Err(crate::InvariantError { context: "expert bank", detail: failure.to_string() });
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
                        .map(|failure| crate::WeightReadError { detail: failure.error })
                });
                Ok(table
                    .or_else(|| landing.clone())
                    .or_else(|| unread.as_ref().and_then(|(failed, error)| failed.fails(rows).then(|| error.clone()))))
            })
            .collect::<Result<Vec<_>, crate::InvariantError>>()?;
        for read in &self.stored_reads {
            read.table.retire(read.value);
        }
        let boundary = self.boundary.take();
        let readout = self.readout.take();
        let commits = self.commits;
        Ok(CompletedTargetOutput { boundary, readout, commits, failures, experts, expert_step })
    }
}

/// Runs of one step queued on the device, with the outputs they will fill.
struct DeviceStep {
    readout: Option<TargetReadoutGraphResult>,
    commits: CommitSpan,
    cold_prep: bool,
    completions: Vec<NativeGraphCompletion>,
    landed_reads: Vec<SubmittedRead>,
    stored_reads: Vec<StoredRead>,
    expert_step: Option<crate::experts::ExpertStep>,
    retained: Vec<Box<dyn std::any::Any + Send>>,
    decode_reactor_banks: Vec<(Arc<crate::experts::ExpertBank>, u64)>,
    prompt_routes: Option<PromptRoutesCapture>,
}

/// One launch of a chain once its readout is queued: its readout, its
/// commit span, and where its command sequences end in the chain's
/// (`StepSubmitter`). A launch's begin where the one before it ends.
/// A launch's expert step and the bank serving it, of a streamed load.
type Banked = Option<(Arc<crate::experts::ExpertBank>, crate::experts::ExpertStep)>;

struct QueuedRuns {
    readout: Option<TargetReadoutGraphResult>,
    commits: CommitSpan,
    sequences: usize,
    cold_prep: bool,
}

/// The rows of the launch-row buffers a launch of a chain owns: the draft
/// input rows its blocks write and its readout reads, the per-layer rows and
/// the kept token rows its entry writes and its blocks read. A chain runs
/// each block over every launch before the next block, so its `k`th launch
/// takes region `k` (`PreparedTargetGraphs::region_start`) of its group's
/// buffers (`BoundTargetGraphs::group`), never rows another launch of the
/// chain writes or reads.
#[derive(Clone)]
struct ChainRegion {
    /// The launch's place in its chain, whose words of the expert bank's
    /// placed parts it binds (`BankPart::placed`).
    place: usize,
    /// The region's first row.
    start: u64,
    /// The buffers of the launch's group.
    group: Arc<GroupBuffers>,
}

/// A chain's output slots: each launch's, which its entry writes, and the
/// chain's spare (`TargetProgram::submit`). A graph of a run reads only its
/// run's latest output, so between graphs each run holds one slot and one
/// is free: the next graph writes it, and the slot its run held is the free
/// one once that graph is queued (the device queue orders its rewrite after
/// every read).
struct OutputRotation<'l> {
    slots: Vec<&'l mut TargetGraphOutputLease>,
    free: usize,
}

impl<'l> OutputRotation<'l> {
    /// The rotation of a chain's launches' `slots`, in chain order, and its
    /// `spare`.
    fn new(mut slots: Vec<&'l mut TargetGraphOutputLease>, spare: &'l mut TargetGraphOutputLease) -> Self {
        let free = slots.len();
        slots.push(spare);
        Self { slots, free }
    }

    /// Activate the slot of the launch at `place` for its entry's `plan`,
    /// queue into it via `queue`, and park the active outputs in that slot.
    fn entry(
        &mut self,
        place: usize,
        plan: &NativeGraphPlan,
        queue: impl FnOnce(NativeGraphOutputs) -> Result<NativeGraphOutputs, SubmitError>,
    ) -> Result<usize, SubmitError> {
        let active = self.slots[place]
            .activate(plan)
            .map_err(SubmitError::Invariant)?
            .run_outputs(queue)?;
        self.slots[place].hold(active);
        Ok(place)
    }

    /// Activate the free slot for `plan`, queue into it via `queue`, and park
    /// the active outputs in that slot.
    fn run_free<T>(
        &mut self,
        plan: &NativeGraphPlan,
        queue: impl FnOnce(NativeGraphOutputs) -> Result<(NativeGraphOutputs, T), SubmitError>,
    ) -> Result<(usize, T), SubmitError> {
        let at = self.free;
        let (active, value) = self.slots[at]
            .activate(plan)
            .map_err(SubmitError::Invariant)?
            .run(queue)?;
        self.slots[at].hold(active);
        Ok((at, value))
    }

    fn outputs(&self, at: usize) -> &NativeGraphOutputs {
        self.slots[at]
            .active_outputs()
            .expect("output rotation slot is active")
    }

    /// Free slot `at`, whose outputs every reader queued has read.
    fn recycle(&mut self, at: usize) -> Result<(), SubmitError> {
        self.slots[at]
            .recycle_active()
            .map_err(SubmitError::Invariant)?;
        self.free = at;
        Ok(())
    }
}

impl Drop for OutputRotation<'_> {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if slot.is_active() {
                slot.recycle_active()
                    .expect("an active target output slot outlived its exported tensor views");
            }
        }
    }
}

impl ChainRegion {
    /// Whether the launch is alone in its chain, in the floor's one region:
    /// only then may it use the per-layer token-row slots, which lie in
    /// every row of it.
    fn alone(&self) -> bool {
        self.group.places() == 1
    }

    /// The region's leading `rows` of `buffer`, guaranteed contiguous within a
    /// single backing chunk of `buffer`.
    fn rows(
        &self,
        buffer: &super::native_target_graph::ChunkedRowBuffer,
        rows: u64,
    ) -> Result<Tensor, SubmitError> {
        buffer.place_rows(self.place, rows).map_err(invalid)
    }
}

/// What a step's run is threaded with from its launch: its batch, its view
/// of the state of the launch's rows, the graph workspace its entry and
/// blocks run in, and its readout's workspace and output.
struct RunLaunch<'l> {
    batch: TargetBatchUpload<'l>,
    state: RowState<'l>,
    graph_workspace: &'l mut TargetGraphWorkspaceLease,
    readout: (&'l mut NativeGraphWorkspaceLease, &'l mut NativeGraphOutputLease),
}

/// The class of a block a run takes at its rows: its history segment class,
/// the tiles it lists with their list's bytes, and whether it scores.
struct BlockRun {
    rows: u64,
    segments: u64,
    listed: Option<(u64, Vec<u8>)>,
    scored: bool,
}

/// One step's queued work between its blocks: its launch, what the next
/// block reads and the outputs still in use (`begin_run`, `run_block`,
/// `finish_run`).
struct TargetRun<'l> {
    launch: RunLaunch<'l>,
    /// The output slot index in the chain's rotation (`OutputRotation`) the
    /// run's latest graph wrote, which holds `hidden`.
    output: usize,
    /// The block whose front the run queued last and its class, whose back
    /// its merge set queues next (`run_sets`).
    back: Option<(usize, BlockRun)>,
    /// The scratch-served streamed block whose front the run queued and
    /// whose fill is not yet queued (`run_sets`).
    unfilled: Option<(usize, u64)>,
    /// Compute submission epoch of the most recent `Front` queued for a
    /// `tier_copy_dma` streamed block (`StepSubmitter::last_queued_epoch`).
    front_epoch: Option<std::num::NonZeroU64>,
    residual: Option<Tensor>,
    /// The carry the next block reads (`ResidualCarry`).
    hidden: ResidualCarry<Tensor>,
    /// Which of its place's operand carries (`GroupBuffers::operands`) the
    /// run's latest graph formed the next block's operand into, beside
    /// `hidden`; none where it formed none.
    carried: Option<usize>,
    per_layer_rows: Option<Tensor>,
    region: ChainRegion,
    controls: GraphControls,
    window: RowWindow,
    segments: u64,
    slots: u64,
    /// The entry's selection notice, of a step reading selected tokens in a
    /// model with a stored table.
    notice: Option<Arc<NoticeStep>>,
    /// The recurrent component the next recurrent block binds first.
    recurrent_component: usize,
    /// Blocks whose outputs the step reads; the last one's output feeds the
    /// readout.
    executed: usize,
    first_commit: Instant,
    /// The step of its load's expert bank it runs, of a streamed load.
    bank: Option<BankRun>,
    /// Whether any row demands features: a launch none of whose rows does
    /// runs each tapped block's untapped graphs, as a load without the
    /// drafter runs the block.
    tapped: bool,
    /// Pre-queued stored-table steps for host-token runs, started at
    /// `begin_run` so the filler overlaps preceding blocks before the GPU
    /// reaches the n-gram block's gate.
    stored_steps: BTreeMap<usize, crate::stored_table::StoredStep>,
}

impl RowState<'_> {
    fn tokens(&self) -> &TargetTokens {
        self.0.tokens()
    }
    fn host_guesses(&self) -> Vec<[i32; 2]> {
        self.0.host_guesses()
    }
    /// The state store's recurrent arenas, one per component. Every slot's
    /// advance belongs to the same store; the batch's bank columns select
    /// the rows each slot reads and publishes.
    fn recurrent_arenas(&self) -> Result<&[Tensor], SubmitError> {
        self.0
            .slot(0)
            .map(|slot| slot.advance.bindings().recurrent)
            .ok_or_else(|| invalid("recurrent batch has no state advance"))
    }
    /// `layer`'s history read (`HistoryReads::read`, the index of its
    /// controls) and planes in the codec's plane-descriptor order, as the
    /// attention graph's state ports take them. A Shared layer binds its
    /// source layer's planes and its source domain's shared read.
    fn history(&self, layer: LayerRef) -> Result<(usize, Vec<&Tensor>), SubmitError> {
        let store = self.0.store();
        let missing = || invalid("attention layer has no history in its store");
        let source = store.history_source(layer).ok_or_else(missing)?;
        let read = store.history_reads().read(layer).ok_or_else(missing)?;
        let planes = self
            .0
            .slot(0)
            .map(|slot| slot.advance.bindings().history)
            .ok_or_else(|| invalid("attention batch has no state advance"))?;
        Ok((
            read,
            planes
                .iter()
                .filter(|plane| plane.domain == source.domain && plane.layer == source.layer)
                .map(|plane| &plane.buffer)
                .collect(),
        ))
    }
    /// Target block `block`'s indexer histories: its optional raw keys' Window
    /// (absent at rate 1) and its block keys' reads, each with its planes in
    /// descriptor order.
    fn indexer(
        &self,
        block: u32,
    ) -> Result<(Option<(usize, Vec<&Tensor>)>, (usize, Vec<&Tensor>)), SubmitError> {
        let store = self.0.store();
        let (window, blocks) = store
            .produced_domains(LayerRef::IndexKeys { block, part: 0 })
            .ok_or_else(|| invalid("a selected attention layer has no indexer history"))?;
        let planes = self
            .0
            .slot(0)
            .map(|slot| slot.advance.bindings().history)
            .ok_or_else(|| invalid("attention batch has no state advance"))?;
        let layer = LayerRef::IndexKeys { block, part: 0 };
        let of = |domain: magnitude_state::HistoryDomainId| {
            (
                domain.0,
                planes
                    .iter()
                    .filter(|plane| plane.domain == domain && plane.layer == layer)
                    .map(|plane| &plane.buffer)
                    .collect(),
            )
        };
        Ok((window.map(of), of(blocks)))
    }
    /// Target block `block`'s pooled source `part`
    /// (`StateStore::produced_domains`): its Window read with its pending
    /// rows and coordinates (none at rate 1), its Block read with its pooled
    /// rows, and the index keys an own indexer keeps beside them.
    fn pooled(&self, block: u32, part: u32) -> Result<PooledPlanes<'_>, SubmitError> {
        let store = self.0.store();
        let (window, blocks) = store
            .produced_domains(LayerRef::Pooled { block, part })
            .ok_or_else(|| invalid("an index-list source has no pooled history"))?;
        let planes = self
            .0
            .slot(0)
            .map(|slot| slot.advance.bindings().history)
            .ok_or_else(|| invalid("attention batch has no state advance"))?;
        let of = |domain: magnitude_state::HistoryDomainId, layer: LayerRef| {
            planes
                .iter()
                .filter(move |plane| plane.domain == domain && plane.layer == layer)
                .map(|plane| &plane.buffer)
                .collect::<Vec<_>>()
        };
        let pooled = LayerRef::Pooled { block, part };
        let window = window
            .map(|domain| match of(domain, pooled)[..] {
                [rows, coordinates] => Ok((domain.0, [rows, coordinates])),
                _ => Err(invalid("a pooled source's window planes are not two")),
            })
            .transpose()?;
        let [rows] = of(blocks, pooled)[..] else {
            return Err(invalid("a pooled source's Block planes are not one"));
        };
        let index_keys = match of(blocks, LayerRef::IndexKeys { block, part })[..] {
            [] => None,
            [keys] => Some(keys),
            _ => return Err(invalid("a pooled source's index-key planes are not one")),
        };
        Ok(PooledPlanes { window, block_read: blocks.0, rows, index_keys })
    }
}

impl NativeTargetProgram {
    /// What its per-step graph slots and outputs are formed through:
    /// charges that allocate nothing, as none of those plans needs storage.
    /// The overlay and boundary-copy plans refuse any slot storage or
    /// upload when sealed (`overlay`, `boundary_copy`); the per-layer entry
    /// graph refuses exports when sealed (`PreparedPerLayerEntryGraph`); a
    /// block's fill and pass graphs (`OnceStage`) export nothing, as only a
    /// `Stage::Run` graph exports (`SealedBlockGraph::prepare`), and run in
    /// their launch's planned graph workspace. Every storage a step uses is
    /// a planned claim's; a plan that asked for more fails its step.
    fn unallocating(&self) -> seismic::Charges {
        seismic::Charges::none(&self.device)
    }

    /// What the graphs of the overlay plans sealed so far cost serving:
    /// plans of no graph family (`seismic::NativeGraphPlan::graph_replays`).
    pub(crate) fn overlay_graph_replays(&self) -> seismic::GraphReplays {
        let overlays = self.overlays.borrow();
        let copy = self.boundary_copy.borrow();
        overlays
            .values()
            .chain(copy.iter())
            .fold(seismic::GraphReplays::default(), |counts, overlay| counts.plus(overlay.plan.graph_replays()))
    }

    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        self.graphs.constant_bytes()
    }

    pub(crate) fn runtime_scratch_bytes(&self) -> Result<u64, String> {
        self.graphs.runtime_scratch_bytes()
    }

    pub(crate) fn group_demand(&self, places: usize) -> Result<crate::memory::ClaimDemand, String> {
        self.graphs.group_demand(places)
    }

    pub(crate) fn group_demand_for(
        &self,
        places: usize,
        max_rows: Option<u64>,
    ) -> Result<crate::memory::ClaimDemand, String> {
        self.graphs.group_demand_for(places, max_rows)
    }

    pub(crate) fn prefill_arena_bytes_for(&self, places: usize, max_rows: Option<u64>) -> u64 {
        self.graphs.prefill_arena_bytes_for(places, max_rows)
    }

    pub(crate) fn hold_group(
        &self,
        charges: &seismic::Charges,
        places: std::num::NonZeroUsize,
        max_rows: Option<u64>,
    ) -> Result<(), crate::resources::AllocationError> {
        self.graphs.hold_group(charges, places, max_rows)
    }

    /// Detach a group's buffers and elastic prefill arena synchronously for
    /// background release on the `Releases` worker ([`Self::hold_group`]).
    pub(crate) fn take_group(&self) -> Option<Box<dyn FnOnce() + Send>> {
        self.graphs.take_group()
    }

    /// The floor's buffers alone held again ([`Self::hold_group`]).
    pub(crate) fn release_group(&self) {
        self.graphs.release_group()
    }

    pub(crate) fn new(
        device: Device,
        state: AttestedState,
        geometry: Decoder,
        graphs: BoundTargetGraphs,
        readout_graphs: BoundTargetReadoutGraphs,
    ) -> Result<Self, SubmitError> {
        let waiter = CompletionWaiter::spawn()
            .map_err(|error| SubmitError::Device(DeviceError::Execution(error)))?;
        Ok(Self {
            device,
            state,
            geometry,
            graphs: Rc::new(graphs),
            readout_graphs: Rc::new(readout_graphs),
            overlays: Rc::new(RefCell::new(BTreeMap::new())),
            boundary_copy: Rc::default(),
            waiter,
            trace: TargetTrace::from_environment(),
        })
    }

    /// The readout over a run's final hidden rows, from batch row
    /// `window.first` on (`RowWindow`), in its launch's region.
    fn graph_readout(
        &self,
        run: &mut TargetRun<'_>,
        submitter: &mut StepSubmitter,
    ) -> Result<Option<TargetReadoutGraphResult>, SubmitError> {
        let (workspace, output) = &mut run.launch.readout;
        let workspace = &mut **workspace;
        let output = &mut **output;
        let (batch, region, window, hidden, residual) = (
            &run.launch.batch,
            &run.region,
            run.window,
            &run.hidden.rows,
            run.residual.as_ref(),
        );
        let actual_outputs = batch.out_rows.len();
        if actual_outputs == 0 {
            return Ok(None);
        }
        let output_class = magnitude_batching::row_class(actual_outputs)
            .ok_or_else(|| invalid("readout output rows have no class"))?;
        let actual_selected = batch.select_rows.len();
        let selected_class = if actual_selected == 0 {
            0
        } else {
            magnitude_batching::row_class(actual_selected)
                .ok_or_else(|| invalid("readout selected rows have no class"))?
        };
        // Projected outputs, the selected ones first and in selection order:
        // shaping and sampling read the leading selected logits rows.
        let mut projected_output_rows = Vec::new();
        // Whether a selected row also reads its logits on the host.
        let mut selection_reads_logits = false;
        // Whether a row demands features: only then does a tapped load's
        // readout fuse its draft's taps (`BoundTargetReadoutGraphs::class`).
        let mut features = false;
        for &output_index in batch.select_rows {
            projected_output_rows.push(
                usize::try_from(output_index)
                    .map_err(|_| invalid("negative selection output row"))?,
            );
        }
        for (output_index, &row) in batch.out_rows.iter().enumerate() {
            let row = usize::try_from(row).map_err(|_| invalid("negative readout row"))?;
            let demand = batch
                .demand
                .get(row)
                .and_then(|bits| Demand::from_bits(*bits))
                .ok_or_else(|| invalid("readout demand is absent or invalid"))?;
            let selected = projected_output_rows[..actual_selected].contains(&output_index);
            selection_reads_logits |= selected && demand.contains(Demand::LOGITS);
            features |= demand.computes_features();
            if demand.computes_logits() && !selected {
                projected_output_rows.push(output_index);
            } else if selected && !demand.computes_logits() {
                return Err(invalid("selection row has no projected logits"));
            }
        }
        let actual_projected = projected_output_rows.len();
        if actual_projected > self.readout_graphs.prepared.max_projected_rows() {
            return Err(invalid(format!(
                "readout requests {actual_projected} logits rows; admitted maximum is {}",
                self.readout_graphs.prepared.max_projected_rows()
            )));
        }
        let projected_class = if actual_projected == 0 {
            0
        } else {
            magnitude_batching::row_class(actual_projected)
                .ok_or_else(|| invalid("readout projected rows have no class"))?
        };
        // A selection the certified readout serves: every selected row
        // samples or takes its largest admitted logit at a temperature at
        // most, none reads its logits, and nothing else projects.
        let certified = actual_projected == actual_selected
            && self
                .readout_graphs
                .prepared
                .certifies(projected_class as u64)
            && !selection_reads_logits
            && batch.shaping[..actual_selected].iter().all(certifies);
        let kind = if actual_selected > 0 {
            ReadoutKind::Selection {
                shaped: batch.shaping[..actual_selected].iter().any(shapes),
                certified,
            }
        } else if actual_projected > 0 {
            ReadoutKind::Logits
        } else {
            ReadoutKind::Features
        };
        let class = ReadoutClass {
            rows: window.rows,
            outputs: output_class as u64,
            projected: projected_class as u64,
            selected: selected_class as u64,
            kind,
        };
        let (graph, bound) = self.readout_graphs.class(class, features).map_err(invalid)?;
        let mut active = workspace.slot_mut().activate(&graph.plan).map_err(SubmitError::from)?;
        let mut bindings = bound.bindings();
        match &graph.feature_inputs {
            PreparedFeatureInputs::Output(_) => {}
            PreparedFeatureInputs::Residual(port) => {
                bindings
                    .set(
                        &self.unallocating(),
                        port,
                        residual.ok_or_else(|| invalid("residual conditioning was not exported"))?,
                    )
                    .map_err(SubmitError::from)?;
            }
            PreparedFeatureInputs::Taps(ports) => {
                let tap_rows = self.tap_rows(region, class.rows)?;
                bindings
                    .set(&self.unallocating(), &ports.taps, &tap_rows)
                    .map_err(SubmitError::from)?;
            }
        }
        if let Some(rows) = graph.final_rows() {
            bindings
                .set(&self.unallocating(), &rows.hidden, hidden)
                .map_err(SubmitError::from)?;
        }
        let mut out_rows = vec![0_i32; output_class];
        for (index, &row) in batch.out_rows.iter().enumerate() {
            out_rows[index] = window.row(row)?;
        }
        active
            .write_input(&graph.out_rows, &i32_bytes(&out_rows))
            .map_err(SubmitError::from)?;
        if let Some(projection) = &graph.projection {
            // The head gathers the hidden rows of the projected outputs.
            let mut rows = vec![0_i32; projected_class];
            for (index, &output_index) in projected_output_rows.iter().enumerate() {
                rows[index] = window.row(
                    *batch
                        .out_rows
                        .get(output_index)
                        .ok_or_else(|| invalid("projected output row exceeds output rows"))?,
                )?;
            }
            active
                .write_input(&projection.logit_rows, &i32_bytes(&rows))
                .map_err(SubmitError::from)?;
            if let Some(selection) = &projection.selection {
                write_selection(
                    batch,
                    &mut active,
                    &selection.ports,
                    selected_class,
                    batch.mask_words,
                )?;
                // The step's token rows in the readout's window: the kept host rows,
                // or the selection the step read.
                if let Some(ports) = &selection.token_rows {
                    let rows = u64::try_from(batch.class.rows())
                        .map_err(|_| invalid("row class exceeds u64"))?;
                    let tokens = match run.launch.state.tokens() {
                        TargetTokens::Host(..) => self.kept_token_rows(region, rows)?,
                        TargetTokens::Selected { selected, .. } => selected.tensor().clone(),
                    };
                    bindings
                        .set(&self.unallocating(), &ports.tokens, &window.slice(&tokens)?)
                        .map_err(SubmitError::from)?;
                }
            }
        }
        let active_output = output
            .activate(&graph.plan)
            .map_err(SubmitError::Invariant)?;
        let active_output = active_output.run_outputs(|outputs| {
            let ready = active.attach(bindings, outputs).map_err(SubmitError::from)?;
            submitter.enqueue(ready, |_, _| {})
        })?;
        let owner = active_output.publish();
        submitter.flush_if_due()?;
        let features = owner
            .tensor(&graph.features)
            .ok_or_else(|| invalid("readout features were not exported"))?;
        let (logits, selected, token_rows) = match &graph.projection {
            None => (None, None, None),
            Some(projection) => {
                let logits = projection
                    .logits
                    .as_ref()
                    .map(|edge| {
                        owner
                            .tensor(edge)
                            .ok_or_else(|| invalid("readout logits were not exported"))
                    })
                    .transpose()?;
                let (selected, token_rows) = match &projection.selection {
                    None => (None, None),
                    Some(selection) => (
                        Some(
                            owner
                                .tensor(&selection.selected)
                                .ok_or_else(|| invalid("readout selection was not exported"))?,
                        ),
                        selection
                            .token_rows
                            .as_ref()
                            .map(|ports| {
                                owner
                                    .tensor(&ports.rows)
                                    .ok_or_else(|| invalid("readout token rows were not exported"))
                            })
                            .transpose()?,
                    ),
                };
                (logits, selected, token_rows)
            }
        };
        Ok(Some(TargetReadoutGraphResult {
            features,
            logits,
            selected,
            token_rows,
            window: usize::try_from(window.first).map_err(|_| invalid("readout window exceeds usize"))?,
            projected_output_rows,
        }))
    }

    /// The leading `rows` draft input rows of a tapped target in `region`.
    fn tap_rows(&self, region: &ChainRegion, rows: u64) -> Result<Tensor, SubmitError> {
        region.rows(
            region
                .group
                .taps
                .as_ref()
                .ok_or_else(|| invalid("a tapped graph has no bound draft input rows"))?,
            rows,
        )
    }

    fn boundary_copy(&self) -> Result<OverlayGraph, SubmitError> {
        if let Some(graph) = self.boundary_copy.borrow().as_ref() {
            return Ok(graph.clone());
        }
        let (element, width) = self.readout_graphs.prepared.residual_width.map_or((Element::dense(crate::planning::activation_dtype(self.geometry.activation_dtype)), self.geometry.hidden), |width| (Element::f32(), width));
        let mut graph = self.device.native_graph();
        let source = graph
            .port(element, &[1, width])
            .map_err(SubmitError::from)?;
        let mut destination = graph
            .port(element, &[1, width])
            .map_err(SubmitError::from)?;
        graph
            .enqueue(
                &self.state.feature_copy,
                feature_copy::WorkflowArgs {
                    input: source.tensor().into(),
                    out: destination.tensor_mut().into(),
                },
            )
            .map_err(SubmitError::from)?;
        let plan = graph.seal_launched().map_err(SubmitError::from)?;
        if plan.slot_storage_bytes() != 0 || plan.upload_bytes() != 0 {
            return Err(invalid(
                "boundary capture unexpectedly requires graph storage",
            ));
        }
        let graph = OverlayGraph {
            plan,
            source,
            destination,
        };
        *self.boundary_copy.borrow_mut() = Some(graph.clone());
        Ok(graph)
    }

    fn overlay(&self, rows: u64) -> Result<OverlayGraph, SubmitError> {
        if let Some(overlay) = self.overlays.borrow().get(&rows) {
            return Ok(overlay.clone());
        }
        let kernel = self
            .state
            .conditioning
            .as_ref()
            .ok_or_else(|| invalid("conditioning program slot is absent"))?;
        let mut graph = self.device.native_graph();
        let source = graph
            .port(Element::f32(), &[rows, self.geometry.hidden])
            .map_err(SubmitError::from)?;
        let mut destination = graph
            .port(Element::f32(), &[rows, self.geometry.hidden])
            .map_err(SubmitError::from)?;
        graph
            .enqueue(
                kernel,
                conditioning_overlay::WorkflowArgs {
                    input: source.tensor().into(),
                    out: destination.tensor_mut().into(),
                },
            )
            .map_err(SubmitError::from)?;
        let plan = graph.seal_launched().map_err(SubmitError::from)?;
        if plan.slot_storage_bytes() != 0 || plan.upload_bytes() != 0 {
            return Err(invalid(
                "conditioning overlay unexpectedly requires graph storage",
            ));
        }
        let overlay = OverlayGraph {
            plan,
            source,
            destination,
        };
        self.overlays.borrow_mut().insert(rows, overlay.clone());
        Ok(overlay)
    }

    /// Queue a per-layer model's per-layer entry over a beginning run's
    /// embedded and overlaid hidden rows, and return the per-layer rows its
    /// blocks read, in the launch's region. Each batch row gathers its
    /// token's table row, a row of `media_rows` the entry's media row.
    fn queue_per_layer_entry(
        &self,
        run: &mut TargetRun<'_>,
        media_rows: &[std::ops::Range<usize>],
        submitter: &mut StepSubmitter,
    ) -> Result<Option<Tensor>, SubmitError> {
        let (batch, region, rows, hidden) = (&run.launch.batch, &run.region, run.window.rows, &run.hidden.rows);
        let Some(entry) = self.graphs.per_layer_entry(rows) else {
            return Ok(None);
        };
        let (graph, bound, per_layer) = entry.map_err(invalid)?;
        let TargetTokens::Host(..) = run.launch.state.tokens() else {
            return Err(invalid(
                "a per-layer entry gathers table rows by host tokens",
            ));
        };
        let media_row = self
            .geometry
            .entry
            .per_layer
            .as_ref()
            .ok_or_else(|| invalid("a per-layer entry graph without its geometry"))?
            .media_row;
        let media_row =
            i64::try_from(media_row).map_err(|_| invalid("per-layer media row exceeds i64"))?;
        let table_rows = batch
            .tokens
            .iter()
            .enumerate()
            .map(|(row, token)| {
                if media_rows.iter().any(|range| range.contains(&row)) {
                    media_row
                } else {
                    i64::from(*token)
                }
            })
            .collect::<Vec<_>>();
        let per_layer_rows = region
            .group
            .per_layer_rows
            .as_ref()
            .ok_or_else(|| invalid("a per-layer entry without its per-layer rows"))?;
        let mut inputs = region.rows(per_layer_rows, rows)?;
        // The token whose per-layer row this step writes into a token
        // row's slot, and the slot.
        let mut written = None;
        // The token rows' slots are the floor's per-layer rows after the
        // first, the last row the first slot, so only a launch alone in its
        // chain reads or writes one. Its entry writes the leading rows: alone,
        // its region is the floor's, from row 0, so its rows after the first
        // overwrite the slots of the last `rows - 1` rows but the last.
        if region.alone() {
            let last = per_layer_rows.total_rows() - 1;
            per_layer
                .token_rows
                .overwrite((last + 1 - rows) as usize..last as usize);
            if let ([token], true) = (batch.tokens, media_rows.is_empty()) {
                let slot = |slot: usize| {
                    let row = last - slot as u64;
                    per_layer_rows.slice_single_chunk(row, row + 1).map_err(SubmitError::from)
                };
                let token = u64::try_from(*token)
                    .map_err(|_| invalid(format!("token {token} has no per-layer row")))?;
                match per_layer.token_rows.find(token).map_err(invalid)? {
                    TokenRow::Held(held) => return Ok(Some(slot(held)?)),
                    TokenRow::Free(free) => {
                        inputs = slot(free)?;
                        written = Some((token, free));
                    }
                    TokenRow::None => {}
                }
            }
        }
        let mut active = run
            .launch
            .graph_workspace
            .slot_mut()
            .activate(&graph.plan)
            .map_err(SubmitError::from)?;
        per_layer
            .table
            .gather(&table_rows, |gathered| {
                active
                    .write_input(&graph.ports.gathered, gathered)
                    .map_err(SubmitError::from)
            })
            .map_err(|error: HostTableError| invalid(error.to_string()))??;
        let mut bindings = bound.bindings();
        bindings.set(&self.unallocating(), &graph.ports.hidden, hidden).map_err(SubmitError::from)?;
        bindings.set(&self.unallocating(), &graph.ports.rows, &inputs).map_err(SubmitError::from)?;
        let ready = active
            .attach(bindings, graph.plan.new_outputs(&self.unallocating()).map_err(SubmitError::from)?)
            .map_err(SubmitError::from)?;
        submitter.queue(ready, |_, _| {})?;
        if let Some((token, slot)) = written {
            per_layer.token_rows.hold(token, slot);
        }
        Ok(Some(inputs))
    }

    /// The rows block `index`'s stored table is read at in a step: its row
    /// rule over each slot's tokens and the tokens its sequence holds before
    /// them (`NGramHash::rows`), the rule the device evaluates
    /// (`ngram_rows`). Of host tokens they are known now; of selected
    /// tokens, the table's filler learns them from the step's notice.
    fn stored_step_rows(
        &self,
        index: usize,
        batch: &TargetBatchUpload<'_>,
        state: &RowState<'_>,
        notice: Option<&Arc<NoticeStep>>,
    ) -> Result<StepRows, SubmitError> {
        let hash = crate::operators::row_rules(&self.geometry)
            .into_iter()
            .find_map(|(block, hash)| (block == index).then(|| hash.clone()))
            .ok_or_else(|| invalid("a stored table's block has no row rule"))?;
        let blocking = self.graphs.prepared.controls().media_mask
            && hash.media == magnitude_family_contracts::NGramMedia::Blocking;
        match state.tokens() {
            TargetTokens::Host(host_slots) => {
                let mut rows = Vec::new();
                for (slot, host) in host_slots.iter().enumerate() {
                    let [start, end] = batch.segments[slot];
                    let raw = usize::try_from(start)
                        .ok()
                        .zip(usize::try_from(end).ok())
                        .and_then(|(start, end)| batch.tokens.get(start..end))
                        .ok_or_else(|| invalid("a slot's segment lies outside the batch"))?;
                    let tokens = raw
                        .iter()
                        .enumerate()
                        .map(|(offset, token)| {
                            let is_media = blocking
                                && host.conditioning_slices.iter().any(|slice| {
                                    offset >= slice.destination
                                        && offset < slice.destination + slice.source.features.rows()
                                });
                            if is_media {
                                Ok(None)
                            } else {
                                u64::try_from(*token)
                                    .map(Some)
                                    .map_err(|_| invalid("a host token is negative"))
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    rows.push(hash.rows_with_media(&host.slot.preceding, &tokens));
                }
                Ok(StepRows::Known(rows))
            }
            TargetTokens::Selected { slots, .. } => {
                let notice = notice
                    .cloned()
                    .ok_or_else(|| invalid("selected tokens without their notice"))?;
                let preceding: Vec<Vec<Option<u64>>> =
                    slots.iter().map(|slot| slot.preceding.clone()).collect();
                let segments = batch.segments[..preceding.len()].to_vec();
                Ok(StepRows::Selected(Box::new(move || {
                    // A slot's rows are its segment's selection rows (a
                    // front pass's exact token and guesses); a slot a
                    // selection of which failed names none, as its step is
                    // never used.
                    let selected = notice.read()?;
                    Ok(preceding
                        .iter()
                        .zip(&segments)
                        .map(|(preceding, &[start, end])| {
                            let rows = usize::try_from(start)
                                .ok()
                                .zip(usize::try_from(end).ok())
                                .and_then(|(start, end)| selected.get(start..end));
                            let tokens = rows.and_then(|rows| {
                                rows.iter()
                                    .map(|&[token, status]| {
                                        u64::try_from(token)
                                            .ok()
                                            .filter(|_| status == 0)
                                            .map(Some)
                                    })
                                    .collect::<Option<Vec<_>>>()
                            });
                            tokens.map_or_else(Vec::new, |tokens| {
                                hash.rows_with_media(preceding, &tokens)
                            })
                        })
                        .collect())
                })))
            }
        }
    }

    /// The leading `rows` in `region` of the token rows a model whose
    /// blocks read the step's token rows keeps
    /// (`GroupBuffers::token_rows`).
    fn kept_token_rows(&self, region: &ChainRegion, rows: u64) -> Result<Tensor, SubmitError> {
        region.rows(
            region
                .group
                .token_rows
                .as_ref()
                .ok_or_else(|| invalid("the model keeps no token rows"))?,
            rows,
        )
    }

    /// The leading `rows` in `region` of the host's guesses a load that
    /// fronts keeps (`GroupBuffers::kept_guesses`).
    fn kept_guess_rows(&self, region: &ChainRegion, rows: u64) -> Result<Tensor, SubmitError> {
        region.rows(
            region
                .group
                .kept_guesses
                .as_ref()
                .ok_or_else(|| invalid("the load keeps no guesses"))?,
            rows,
        )
    }

    /// Conditioning rows that replace embedding rows, as (source, first
    /// batch row, end batch row). Most steps have none.
    fn conditioning_sources(
        &self,
        state: &RowState<'_>,
        batch: &TargetBatchUpload<'_>,
    ) -> Result<Vec<(Tensor, usize, usize)>, SubmitError> {
        let TargetTokens::Host(host_slots) = state.tokens() else {
            return Ok(Vec::new());
        };
        let mut sources = Vec::new();
        for (slot, host) in host_slots.iter().enumerate() {
            let conditioning = host.conditioning.as_ref();
            let slices = &host.conditioning_slices;
            if conditioning.is_none() && slices.is_empty() {
                continue;
            }
            let [start, end] = batch.segments[slot];
            let start = usize::try_from(start)
                .map_err(|_| invalid("conditioning segment start is negative"))?;
            let end = usize::try_from(end)
                .map_err(|_| invalid("conditioning segment end is negative"))?;
            if let Some(conditioning) = conditioning {
                if end - start != conditioning.allocation().rows() {
                    return Err(invalid("conditioning rows differ from validated segment"));
                }
                for range in conditioning.allocation().ranges() {
                    let source = conditioning
                        .allocation()
                        .tensor()
                        .map_err(|error| SubmitError::execution(error.to_string()))?
                        .slice_leading(range.destination.start as u64, range.destination.end as u64)
                        .map_err(SubmitError::from)?;
                    sources.push((
                        source,
                        start + range.destination.start,
                        start + range.destination.end,
                    ));
                }
            }
            for slice in slices {
                let source_end = slice
                    .source
                    .start
                    .checked_add(slice.source.count)
                    .ok_or_else(|| invalid("conditioning source span overflows"))?;
                let destination_start = start
                    .checked_add(slice.destination)
                    .ok_or_else(|| invalid("conditioning destination overflows"))?;
                let destination_end = destination_start
                    .checked_add(slice.source.count)
                    .ok_or_else(|| invalid("conditioning destination span overflows"))?;
                if destination_end > end {
                    return Err(invalid("conditioning slice exceeds validated slot"));
                }
                let source = slice
                    .source
                    .features
                    .allocation()
                    .tensor()
                    .map_err(|error| SubmitError::execution(error.to_string()))?
                    .slice_leading(slice.source.start as u64, source_end as u64)
                    .map_err(SubmitError::from)?;
                sources.push((source, destination_start, destination_end));
            }
        }
        Ok(sources)
    }

    /// Queue every run of a chain (`TargetProgram::submit`), one step per
    /// launch: each launch with its queued step. On failure, runs already
    /// queued are observed before the caller regains the storage they use,
    /// and the expert steps are refused: the launches go with the failure.
    fn queue_chain(
        &self,
        chain: Chain<ValidatedTargetLaunch>,
        spare: &mut TargetGraphOutputLease,
        pressure: &dyn Fn() -> Option<crate::domain::RunningPressure>,
    ) -> Result<Chain<(ValidatedTargetLaunch, DeviceStep)>, super::ChainRefusal> {
        let refused = |error, chain| super::ChainRefusal { error, chain };
        // A streamed load's steps, in chain order, one group: the watcher
        // serves each from before its first run is queued until it
        // completes.
        let route = |launch: &ValidatedTargetLaunch| {
            match crate::operators::routed::fused_graph::decodes(launch.batch().upload().class.rows() as u64) {
                true => StepRoute::Decode,
                false => StepRoute::Grouped,
            }
        };
        // Per block, the steps of the merge set its group ends with
        // (`Shared::begin`): the whole group but at a streamed layer of a
        // group that is not resident (`ExpertBank::begin`).
        let mut sets = vec![chain.len(); self.geometry.blocks.len()];
        // Each launch with its expert step, of a streamed load: a decode
        // launch's rows are at their positions (validated nonnegative); and
        // how its chain is served: scratch-served where a group of grouped
        // launches is not resident, its decode in the resident forms where
        // it is.
        let (steps, serving) = match &self.graphs.bank {
            Some(bank) => {
                let begun = bank.begin(chain, |launch| route(launch), |launch| launch.work());
                let (steps, merges, serving) = begun.map_err(|(error, chain)| refused(invalid(error), chain))?;
                let steps = steps.map(|(launch, step)| {
                    let upload = launch.batch().upload();
                    let step = match route(&launch) {
                        StepRoute::Decode => {
                            let rows = upload.actual_rows;
                            let (slots, front) = (&upload.row_slots[..rows], &upload.front[..rows]);
                            let positions = upload.coordinates[..rows].iter().map(|row| row[0] as u64);
                            let tokens = matches!(launch.tokens(), crate::lanes::TargetTokens::Host(_))
                                .then(|| &upload.tokens[..rows]);
                            step.decoding(
                                decode_rows(positions, slots, front, upload.stop, tokens, |slot| {
                                    launch.slot(slot).expect("a row's slot is in range").request
                                })
                                .into_iter(),
                                upload.class.rows() - rows,
                            )
                        }
                        // Its slots of more rows than they commit run
                        // rows ahead (a verification wider than the decode
                        // form), each awaiting its verdict.
                        StepRoute::Grouped => {
                            let rows = &upload.row_slots[..upload.actual_rows];
                            let ahead = |slot: usize| rows.iter().filter(|&&of| of as usize == slot).count() > upload.stop[slot] as usize;
                            step.guessing(
                                launch
                                    .slots()
                                    .enumerate()
                                    .filter(|&(slot, _)| ahead(slot))
                                    .map(|(_, slot)| slot.request),
                            )
                        }
                        StepRoute::DraftDecode => {
                            unreachable!("target launches never use DraftDecode")
                        }
                    };
                    (launch, Some((bank.clone(), step)))
                });
                // A streamed layer is a block's routed sublayer or a parallel
                // sublayer's routed branch.
                for (scope, size) in merges {
                    use magnitude_family_contracts::WeightScope;
                    match scope {
                        WeightScope::TargetSublayer(at) | WeightScope::TargetBranch { sublayer: at, .. } => {
                            sets[at.block as usize] = size;
                        }
                        WeightScope::DraftSublayer(_) | WeightScope::HeadSublayer(_) => continue,
                        _ => {
                            let error = invalid(format!("an expert bank layer of {scope:?} outside the target's blocks"));
                            return Err(refused(error, steps.map(|(launch, _)| launch)));
                        }
                    }
                }
                (steps, Some(serving))
            }
            None => (chain.map(|launch| (launch, None)), None),
        };
        // A scratch-served chain is a prompt group's, whose steps run long
        // (a 16k prompt's 31 chunks one chain of 43 s): memory is read and
        // the bank released between its submissions.
        let release = match (&self.graphs.bank, &serving) {
            (Some(bank), Some(serving)) if serving.scratch() => {
                let chain = steps
                    .iter()
                    .find_map(|(_, banked)| banked.as_ref())
                    .and_then(|(_, step)| step.scratch_group())
                    .expect("a scratch-served chain's steps are a prompt group's");
                Some(RunningRelease { bank: bank.clone(), chain, pressure, queued: None, submitted: None, awaits: None })
            }
            _ => None,
        };
        let prefill = steps.iter().any(|(launch, _)| {
            !crate::operators::routed::fused_graph::decodes(launch.batch().upload().class.rows() as u64)
        });
        let (submitter, queued) = steps.scoped(
            Box::new(StepSubmitter::new(&self.device, release, prefill)),
            |steps, submitter| self.queue_runs(steps, spare, &sets, serving.as_ref(), submitter),
        );
        // Each outcome is taken in a frame of its own, beside the queuing's.
        match queued {
            Ok(runs) => Ok(submitter.into_steps(runs)),
            Err((error, steps)) => Err(submitter.refuse(error, steps)),
        }
    }

    /// Queue a chain's runs: every launch's entry, then each block over
    /// every launch in chain order, then every launch's readout, each
    /// ending its own command sequences. Each launch is exactly the step it
    /// would be alone, in its own region of the launch-row buffers
    /// (`ChainRegion`); every run follows the runs it reads, as launch
    /// `k + 1` reads launch `k`'s history rows and successor bank at the
    /// block it runs.
    fn queue_runs<'b>(
        &self,
        steps: Branded<'b, &'b mut (ValidatedTargetLaunch, Banked)>,
        spare: &mut TargetGraphOutputLease,
        sets: &[usize],
        serving: Option<&crate::experts::ChainServing>,
        submitter: &mut StepSubmitter,
    ) -> Result<Branded<'b, QueuedRuns>, SubmitError> {
        if let Some(bar) = &self.graphs.block_attn_res {
            return self.queue_block_attn_res_runs(bar, steps, sets, serving, submitter);
        }
        let scratch = serving.is_some_and(crate::experts::ChainServing::scratch);
        let group = self.graphs.group(steps.len()).map_err(invalid)?;
        if let Some(bank) = &self.graphs.bank {
            let mut spans = Vec::new();
            for (place, (launch, _)) in steps.iter().enumerate() {
                let upload = launch.batch().upload();
                if crate::operators::routed::fused_graph::decodes(upload.class.rows() as u64) {
                    continue;
                }
                if !matches!(launch.tokens(), TargetTokens::Host(_)) || upload.actual_rows == 0 {
                    continue;
                }
                let tokens: Box<[crate::operation::TokenId]> = upload.tokens[..upload.actual_rows]
                    .iter()
                    .filter_map(|&id| u32::try_from(id).ok().map(crate::operation::TokenId))
                    .collect();
                if tokens.len() == upload.actual_rows {
                    let row_requests: Box<[Option<crate::operation::RequestId>]> = upload.row_slots[..upload.actual_rows]
                        .iter()
                        .map(|&slot| usize::try_from(slot).ok().and_then(|idx| launch.slot(idx)).map(|s| s.request))
                        .collect();
                    spans.push((self.graphs.prepared.region_start(place), tokens, row_requests));
                }
            }
            if !spans.is_empty() {
                if let Some(lease) = group.acquire_prompt_routes() {
                    submitter.prompt_routes = Some(PromptRoutesCapture {
                        lease,
                        bank: bank.clone(),
                        spans,
                    });
                }
            }
        }
        let executed_blocks = self.chain_executed_blocks(&steps);
        if executed_blocks.iter().any(|&exec| exec < self.geometry.blocks.len()) {
            if let Some((bank, step)) = steps.iter().next().and_then(|(_, banked)| banked.as_ref()) {
                bank.set_group_first_places(step.sequence(), &executed_blocks);
            }
        }
        // Every step of the group holds its group's record.
        let reads = steps
            .iter()
            .next()
            .and_then(|(_, banked)| banked.as_ref())
            .and_then(|(bank, step)| Some((bank.clone(), step.group_reads()?)));
        let reads = reads.as_ref().map(|(bank, record)| (&**bank, *record));
        let (launches, outputs) = steps
            .map(|(launch, banked)| {
                let actual_rows = launch.batch().upload().actual_rows as u32;
                let bank = banked.as_ref().map(|(bank, step)| BankRun {
                    bank: bank.clone(),
                    sequence: step.sequence(),
                    front: step.front(),
                    actual_rows,
                    sampled: step.samples(),
                    serving: serving.expect("a banked chain has its serving state").clone(),
                });
                let (core, graph_workspace, graph_output, workspace, output) = launch.submission_parts_mut();
                ((core, graph_workspace, (workspace, output), bank), graph_output)
            })
            .unzip();
        let (first, rest) = outputs.into_chain().split_first();
        let mut rotation =
            OutputRotation::new(std::iter::once(first).chain(rest).collect(), spare);
        let mut place = 0;
        let mut chain_all_host = false;
        let mut runs = launches.try_map(
            |(core, graph_workspace, readout, bank)| {
                // A later launch's entry runs before the chain's readouts,
                // so it cannot read a selection the chain makes.
                if place > 0 && matches!(core.tokens(), TargetTokens::Selected { .. }) {
                    return Err(invalid("a chained launch reads selected tokens"));
                }
                if place == 0 {
                    chain_all_host = matches!(core.tokens(), TargetTokens::Host(..));
                }
                let region = ChainRegion {
                    place,
                    start: self.graphs.prepared.region_start(place),
                    group: group.clone(),
                };
                let executed = executed_blocks[place];
                place += 1;
                let launch = RunLaunch {
                    batch: core.batch().upload(),
                    state: RowState(core),
                    graph_workspace,
                    readout,
                };
                let mut run = self.begin_run(launch, region, bank, &mut rotation, submitter)?;
                run.executed = executed;
                // Pre-queue only when place == 0 is Host (so every run in the
                // chain is Host and queued in strict chain order, never jumping
                // ahead of a Selected run at place 0).
                if chain_all_host
                    && !self.graphs.stored.is_empty()
                    && matches!(run.launch.state.tokens(), TargetTokens::Host(..))
                {
                    let effective_executed = if run.launch.batch.out_rows.is_empty() {
                        run.executed.min(self.graphs.prepared.stateless_tail())
                    } else {
                        run.executed
                    };
                    for (&block_index, table) in &self.graphs.stored {
                        if block_index >= effective_executed {
                            break;
                        }
                        let rows = self.stored_step_rows(
                            block_index,
                            &run.launch.batch,
                            &run.launch.state,
                            None,
                        )?;
                        let step = table.queue(rows).map_err(invalid)?;
                        submitter.prequeue_read(table.clone(), step.value);
                        run.stored_steps.insert(block_index, step);
                    }
                }
                Ok(run)
            },
        )?;
        // A wavefront over merge sets: at each block, the backs of the block
        // before by its merge sets, in chain order, each set's runs then
        // taking the block; so a step's next front follows its own back and
        // precedes the next set's backs, every front of a block precedes its
        // first set's pass, and its later sets' passes overlap the next
        // block's reads its earlier fronts requested.
        for index in 0..=self.geometry.blocks.len() {
            self.run_sets(&mut runs, index, sets, scratch, reads, &mut rotation, submitter)?;
            // Every pass of the block before is queued: a pass runs at the
            // set's next block (`run_sets`).
            submitter.passed(index.checked_sub(1))?;
        }
        runs.try_map(|run| {
            let (readout, commits) = self.finish_run(run, &mut rotation, submitter)?;
            submitter.flush()?;
            Ok::<_, SubmitError>(QueuedRuns {
                readout,
                commits,
                sequences: submitter.completions.len(),
                cold_prep: false,
            })
        })
    }

    /// Per-place executed block count for a chain of launches using the
    /// model-derived `windowed_tail` causal receptive field.
    ///
    /// Strict liveness gate: a chunk stops early at block `b` only when it is
    /// a single-request host-token prompt chunk with zero `out_rows` and at
    /// least `R(b)` trailing tokens of the same request follow it before the
    /// earliest requested output row (or chain end).
    fn chain_executed_blocks(
        &self,
        steps: &Branded<'_, &mut (ValidatedTargetLaunch, Banked)>,
    ) -> Vec<usize> {
        let blocks = self.geometry.blocks.len();
        let tail = self.graphs.prepared.windowed_tail();
        let count = steps.len();
        let mut executed = vec![blocks; count];
        if count <= 1 || tail.iter().all(Option::is_none) {
            return executed;
        }
        let info: Vec<Option<(crate::operation::RequestId, usize, Option<usize>)>> = steps
            .iter()
            .map(|(launch, _)| {
                let upload = launch.batch().upload();
                if crate::operators::routed::fused_graph::decodes(upload.class.rows() as u64)
                    || !matches!(launch.tokens(), TargetTokens::Host(_))
                    || upload.actual_rows == 0
                {
                    return None;
                }
                let mut req: Option<crate::operation::RequestId> = None;
                for &slot in &upload.row_slots[..upload.actual_rows] {
                    let idx = usize::try_from(slot).ok()?;
                    let slot_req = launch.slot(idx)?.request;
                    match req {
                        None => req = Some(slot_req),
                        Some(existing) if existing == slot_req => {}
                        Some(_) => return None,
                    }
                }
                let min_out = upload
                    .out_rows
                    .iter()
                    .filter_map(|&row| usize::try_from(row).ok())
                    .min();
                Some((req?, upload.actual_rows, min_out))
            })
            .collect();
        let mut suffix_req: Option<crate::operation::RequestId> = None;
        let mut following: usize = 0;
        for place in (0..count).rev() {
            match info[place] {
                Some((req, actual_rows, min_out)) => {
                    if suffix_req == Some(req) && min_out.is_none() && following > 0 {
                        if let Some(stop_at) =
                            tail.iter().position(|rf| rf.is_some_and(|need| following >= need))
                        {
                            executed[place] = stop_at;
                        }
                    }
                    if let Some(first_out) = min_out {
                        // Earliest output row in this chunk bounds the causal
                        // distance for all earlier chunks of the same request.
                        suffix_req = Some(req);
                        following = first_out + 1;
                    } else if suffix_req == Some(req) {
                        following = following.saturating_add(actual_rows);
                    } else {
                        suffix_req = Some(req);
                        following = actual_rows;
                    }
                }
                None => {
                    suffix_req = None;
                    following = 0;
                }
            }
        }
        executed
    }

    /// Execute a chain of `ResidualForm::BlockAttention` (Inkling 2) launches
    /// through `BoundBlockAttnRes` in layer-by-layer wavefront order and feed
    /// each launch's final `[M, hidden]` F32 hidden state directly into
    /// `self.graph_readout`.
    fn queue_block_attn_res_runs<'b>(
        &self,
        bar: &super::native_target_graph::block_attn_res::BoundBlockAttnRes,
        steps: Branded<'b, &'b mut (ValidatedTargetLaunch, Option<(Arc<crate::experts::ExpertBank>, crate::experts::ExpertStep)>)>,
        sets: &[usize],
        serving: Option<&crate::experts::ChainServing>,
        submitter: &mut StepSubmitter,
    ) -> Result<Branded<'b, QueuedRuns>, SubmitError> {
        use super::native_target_graph::block_attn_res::BlockAttnResLayerState;
        use super::native_target_graph::block_attn_res_graph::{
            BarChainStep, BarHistoryRead, queue_sealed_chain,
        };
        let group = self.graphs.group(steps.len()).map_err(invalid)?;

        struct OwnedBarHistoryRead<'l> {
            visible: Cow<'l, [i32]>,
            fresh: &'l [i32],
            destinations: &'l [i32],
        }

        struct StepSetup<'l> {
            first_commit: Instant,
            bank_run: Option<BankRun>,
            batch: TargetBatchUpload<'l>,
            state: RowState<'l>,
            graph_workspace: &'l mut TargetGraphWorkspaceLease,
            workspace: &'l mut NativeGraphWorkspaceLease,
            output: &'l mut NativeGraphOutputLease,
            rows: u64,
            slots: usize,
            spans: u64,
            entry_hidden: Tensor,
            overlay_bufs: Vec<(usize, usize, Vec<f32>)>,
            layers: Vec<BlockAttnResLayerState>,
            history_reads: Vec<OwnedBarHistoryRead<'l>>,
            history_read_for_layer: Vec<usize>,
            conv_segments: &'l [i32],
            host_guesses: Vec<[i32; 2]>,
            banked_info: Option<(Arc<crate::experts::ExpertBank>, u64, u32, Option<usize>)>,
            region: ChainRegion,
            raw_taps_tensor: Option<Tensor>,
        }

        let mut place = 0usize;
        let mut setups = steps.try_map(|(launch, banked)| {
            let first_commit = Instant::now();
            let (core, graph_workspace, graph_output, workspace, output) =
                launch.submission_parts_mut();
            let batch = core.batch().upload();
            let state = RowState(core);
            let actual_rows = u32::try_from(batch.tokens.len())
                .map_err(|_| invalid("actual rows exceed u32"))?;
            let bank_run = banked.as_ref().map(|(bank, step)| BankRun {
                bank: bank.clone(),
                sequence: step.sequence(),
                front: step.front(),
                sampled: step.samples(),
                actual_rows,
                serving: serving.expect("a banked chain has its serving state").clone(),
            });
            let banked_info = banked.as_ref().map(|(bank, step)| {
                (bank.clone(), step.sequence(), step.front(), step.group_reads())
            });
            let rows = u64::try_from(batch.class.rows())
                .map_err(|_| invalid("row class exceeds u64"))?;
            let slots = batch.segments.len().saturating_sub(1);
            let region = ChainRegion {
                place,
                start: self.graphs.prepared.region_start(place),
                group: group.clone(),
            };
            place += 1;

            // Queue the shared `PreparedTargetEntryGraph` so resident/stored
            // embedding tables (`directory`, `EntryNotice`, `LandedReadPorts`),
            // `TargetTokens::Selected`, and `EntryNorm::Rms` all run through
            // the single authoritative entry path.
            let source = match state.tokens() {
                TargetTokens::Host(..) => EntryTokens::Uploaded,
                TargetTokens::Selected { .. } => EntryTokens::Selected,
            };
            let (entry, entry_bound) = self.graphs.entry(rows, source).map_err(invalid)?;
            let entry_hidden = {
                let mut active = graph_workspace
                    .slot_mut()
                    .activate(&entry.plan)
                    .map_err(SubmitError::from)?;
                let mut bindings = entry_bound.bindings();
                match state.tokens() {
                    TargetTokens::Host(..) => {
                        let mapped = self
                            .graphs
                            .embedding
                            .indices(batch.tokens)
                            .map_err(invalid)?;
                        active
                            .write_input(&entry.tokens, &token_rows(&mapped))
                            .map_err(SubmitError::from)?;
                    }
                    TargetTokens::Selected { selected, .. } => bindings
                        .set(&self.unallocating(), &entry.tokens, selected.tensor())
                        .map_err(SubmitError::from)?,
                }
                if let Some(kept) = &entry.kept_guesses {
                    active
                        .write_input(&kept.uploaded, &i32_bytes(state.host_guesses().as_flattened()))
                        .map_err(SubmitError::from)?;
                    bindings
                        .set(
                            &self.unallocating(),
                            &kept.rows,
                            &self.kept_guess_rows(&region, rows)?,
                        )
                        .map_err(SubmitError::from)?;
                }
                if let Some(ports) = &entry.notice {
                    let step = self
                        .graphs
                        .notice
                        .as_ref()
                        .ok_or_else(|| invalid("an entry notice without a selection notice"))?
                        .next(rows)
                        .map_err(invalid)?;
                    bindings
                        .set(&self.unallocating(), &ports.tokens, &step.tokens)
                        .map_err(SubmitError::from)?;
                    bindings
                        .set_timeline(ports.signal, &step.timeline, step.value)
                        .map_err(SubmitError::from)?;
                }
                if let Some(ports) = &entry.landed {
                    let read = ports
                        .queue(&self.graphs.embedding, &self.unallocating(), &mut bindings)
                        .map_err(invalid)?;
                    submitter.lands(read);
                }
                let active_out = graph_output
                    .activate(&entry.plan)
                    .map_err(SubmitError::Invariant)?
                    .run_outputs(|outputs| {
                        let ready = active.attach(bindings, outputs).map_err(SubmitError::from)?;
                        submitter.enqueue(ready, |_, _| {})
                    })?;
                graph_output.hold(active_out);
                submitter.flush_if_due()?;
                graph_output
                    .active_outputs()
                    .and_then(|o| o.exported(&entry.hidden))
                    .ok_or_else(|| invalid("BlockAttnRes entry hidden was not exported"))?
            };

            let cond_sources = self.conditioning_sources(&state, &batch)?;
            for (source, start, end) in cond_sources {
                let overlay = self.overlay((end - start) as u64)?;
                let destination = entry_hidden
                    .slice_leading(start as u64, end as u64)
                    .map_err(SubmitError::from)?;
                let mut bindings = overlay.plan.bindings();
                bindings
                    .set(&self.unallocating(), &overlay.source, &source)
                    .map_err(SubmitError::from)?;
                bindings
                    .set(&self.unallocating(), &overlay.destination, &destination)
                    .map_err(SubmitError::from)?;
                let mut slot = overlay
                    .plan
                    .new_slot(&self.unallocating())
                    .map_err(SubmitError::from)?;
                let ready = slot
                    .attach(
                        bindings,
                        overlay
                            .plan
                            .new_outputs(&self.unallocating())
                            .map_err(SubmitError::from)?,
                    )
                    .map_err(SubmitError::from)?;
                submitter.queue(ready, |_, _| {})?;
            }
            let overlay_bufs: Vec<(usize, usize, Vec<f32>)> = Vec::new();

            let arenas = state.recurrent_arenas().unwrap_or(&[]);
            let mut arena_cursor = 0usize;
            let mut layers = Vec::with_capacity(self.geometry.blocks.len());
            let mut domain_to_read: Vec<Option<usize>> = vec![None; batch.histories.len()];
            let mut history_reads: Vec<OwnedBarHistoryRead<'_>> =
                Vec::with_capacity(batch.histories.len());
            let mut history_read_for_layer = Vec::with_capacity(self.geometry.blocks.len());
            let mut spans: Option<u64> = None;

            for (b_idx, block) in self.geometry.blocks.iter().enumerate() {
                let layer_ref = LayerRef::Target(b_idx as u32);
                let (read_idx, planes) = state.history(layer_ref)?;
                if planes.len() < 2 {
                    return Err(invalid("BlockAttnRes attention expects dense K and V planes"));
                }
                let history_key = planes[0].clone();
                let history_value = planes[1].clone();
                let domain = state
                    .0
                    .store()
                    .history_source(layer_ref)
                    .ok_or_else(|| invalid("BlockAttnRes layer has no history domain"))?
                    .domain;
                let slab_rows = state.0.store().history_slab_rows(domain) as u32;

                let hist_read = batch
                    .histories
                    .get(read_idx)
                    .ok_or_else(|| invalid("missing history read for BlockAttnRes layer"))?;
                let dense_idx = match domain_to_read[read_idx] {
                    Some(idx) => idx,
                    None => {
                        let vis_cow: Cow<'_, [i32]> = match hist_read.visible.as_slice() {
                            [single] => Cow::Borrowed(single.as_flattened()),
                            multi => Cow::Owned(
                                multi
                                    .iter()
                                    .flat_map(|row| row.as_flattened().iter().copied())
                                    .collect(),
                            ),
                        };
                        let vis_len = vis_cow.len() as u64;
                        let row_stride = (2 * rows).max(1);
                        let layer_spans = (vis_len / row_stride).max(1);
                        if vis_len != layer_spans * 2 * rows {
                            return Err(invalid(
                                "BlockAttnRes visible table length disagrees with [M, R, 2]",
                            ));
                        }
                        match spans {
                            None => spans = Some(layer_spans),
                            Some(expected) if expected != layer_spans => {
                                return Err(invalid(
                                    "BlockAttnRes history domains disagree on visible span count",
                                ));
                            }
                            Some(_) => {}
                        }
                        let idx = history_reads.len();
                        history_reads.push(OwnedBarHistoryRead {
                            visible: vis_cow,
                            fresh: hist_read.fresh.as_flattened(),
                            destinations: &hist_read.destinations,
                        });
                        domain_to_read[read_idx] = Some(idx);
                        idx
                    }
                };
                history_read_for_layer.push(dense_idx);

                let mut take_conv = |present: bool| -> Result<Option<Tensor>, SubmitError> {
                    if !present {
                        return Ok(None);
                    }
                    let t = arenas
                        .get(arena_cursor)
                        .ok_or_else(|| invalid("missing ConvWindow arena for BlockAttnRes"))?
                        .clone();
                    arena_cursor += 1;
                    Ok(Some(t))
                };
                let (has_kc, has_vc) = match block.sublayers.first().map(|s| &s.op) {
                    Some(magnitude_family_contracts::Operator::Attention(a)) => {
                        match &a.history[0].rows {
                            magnitude_family_contracts::HistoryRows::Own(
                                magnitude_family_contracts::RowProducer::Projected(p),
                            ) => (p.key_conv.is_some(), p.value_conv.is_some()),
                            _ => (false, false),
                        }
                    }
                    _ => (false, false),
                };
                let has_attn_pc = block
                    .sublayers
                    .first()
                    .is_some_and(|s| s.post_conv.is_some());
                let has_ffn_pc = block
                    .sublayers
                    .get(1)
                    .is_some_and(|s| s.post_conv.is_some());

                let key_conv_window = take_conv(has_kc)?;
                let value_conv_window = take_conv(has_vc)?;
                let attn_post_conv_window = take_conv(has_attn_pc)?;
                let ffn_post_conv_window = take_conv(has_ffn_pc)?;
                let slab_banks = state.0.store().bank_slab_banks().max(1) as u32;

                layers.push(BlockAttnResLayerState {
                    history_key,
                    history_value,
                    key_conv_window,
                    value_conv_window,
                    attn_post_conv_window,
                    ffn_post_conv_window,
                    slab_rows,
                    slab_banks,
                });
            }

            let conv_segments = batch.segments[..=slots].as_flattened();
            let host_guesses = match state.tokens() {
                TargetTokens::Host(..) => state.host_guesses(),
                TargetTokens::Selected { .. } => vec![[0; 2]; batch.class.rows()],
            };

            let raw_taps_tensor: Option<Tensor> = if !bar.prepared.tap_points.is_empty() {
                region
                    .group
                    .taps
                    .as_ref()
                    .map(|tap_buf| region.rows(tap_buf, rows))
                    .transpose()?
            } else {
                None
            };

            Ok(StepSetup {
                first_commit,
                bank_run,
                batch,
                state,
                graph_workspace,
                workspace,
                output,
                rows,
                slots,
                spans: spans.unwrap_or(1),
                entry_hidden,
                overlay_bufs,
                layers,
                history_reads,
                history_read_for_layer,
                conv_segments,
                host_guesses,
                banked_info,
                region,
                raw_taps_tensor,
            })
        })?;

        // Run the entire chain in strict layer-by-layer wavefront order.
        let (exit_hiddens, bar_retained, cold_prep) = {
            let mut chain_steps: Vec<BarChainStep<'_>> = setups
                .iter_mut()
                .map(|s| {
                    let selected_guesses = match s.state.tokens() {
                        TargetTokens::Selected {
                            guesses: Some(g), ..
                        } => Some(g.tensor()),
                        _ => None,
                    };
                    let bar_bank_run = s.banked_info.as_ref().map(|(bank, seq, front, gr)| {
                        super::native_target_graph::block_attn_res::BlockAttnResBankRun {
                            bank,
                            sequence: *seq,
                            front: *front,
                            place: s.region.place,
                            group_reads: *gr,
                            guesses: selected_guesses,
                            host_guesses: &s.host_guesses,
                            serving: serving.expect("a banked chain has its serving state"),
                        }
                    });
                    let routed_slot_id = s.graph_workspace.slot_id();
                    let history_reads = s
                        .history_reads
                        .iter()
                        .map(|r| BarHistoryRead {
                            visible: r.visible.as_ref(),
                            fresh: r.fresh,
                            destinations: r.destinations,
                        })
                        .collect();
                    BarChainStep {
                        routed_slot: s.graph_workspace.slot_mut(),
                        routed_slot_id,
                        layers: std::mem::take(&mut s.layers),
                        entry_hidden: s.entry_hidden.clone(),
                        coordinates: s.batch.coordinates.as_flattened(),
                        media_overlays: std::mem::take(&mut s.overlay_bufs),
                        history_reads,
                        history_read_for_layer: std::mem::take(&mut s.history_read_for_layer),
                        spans: s.spans,
                        conv_segments: s.conv_segments,
                        conv_stop: &s.batch.stop[..s.slots],
                        conv_prev_bank: &s.batch.bank[..s.slots],
                        conv_prev_tape: &s.batch.previous_tape[..s.slots],
                        conv_next_bank: &s.batch.following_bank[..s.slots],
                        tap_buf: s.raw_taps_tensor.clone(),
                        bank_run: bar_bank_run,
                    }
                })
                .collect();
            let mut active_dma_pass: Option<TrackedPrefillPass> = None;
            queue_sealed_chain(
                bar,
                &self.geometry,
                &mut chain_steps,
                Some(self.graphs.passes()),
                sets,
                |action| {
                    use super::native_target_graph::block_attn_res_graph::BarComputeAction;
                    match action {
                        BarComputeAction::Queue { ready, register } => {
                            let mut reg_err: Option<String> = None;
                            submitter
                                .queue(ready, |outputs, parks| {
                                    if let Err(err) = register(outputs, parks) {
                                        reg_err = Some(err);
                                    }
                                })
                                .map_err(|e| e.to_string())?;
                            if let Some(err) = reg_err {
                                return Err(err);
                            }
                            Ok(())
                        }
                        BarComputeAction::UnifiedDecode {
                            flight,
                            ready,
                            register,
                        } => {
                            submitter
                                .enqueue_as_with_unified(ready, false, Some(flight), |outputs, parks| {
                                    register(outputs, parks).map_err(invalid)
                                })
                                .map_err(|e| e.to_string())?;
                            submitter.flush_if_due().map_err(|e| e.to_string())
                        }
                        BarComputeAction::FlushFront {
                            bank,
                            layer,
                            max_sequence,
                        } => {
                            submitter.flush().map_err(|e| e.to_string())?;
                            if bank.tier_copy_dma()
                                && bank.parks().kept()
                                && bank.parks().prefill_front_visible(layer) < max_sequence
                            {
                                let epoch = std::num::NonZeroU64::new(submitter.flush_epoch).expect(
                                    "FlushFront requires a flushed Compute submission before marking Front visible",
                                );
                                submitter
                                    .wait_through_epoch(epoch)
                                    .map_err(|e| e.to_string())?;
                                bank.parks().mark_prefill_front_visible(layer, max_sequence);
                            }
                            Ok(())
                        }
                        BarComputeAction::BeginDmaPassSet {
                            bank,
                            group,
                            layer,
                            set_start,
                            window,
                            closes_generation,
                            sequences,
                        } => {
                            debug_assert!(
                                active_dma_pass.is_none(),
                                "nested BeginDmaPassSet before EndDmaPassSet"
                            );
                            let mut tracked: Option<TrackedPrefillPass> = None;
                            let front_epoch = std::num::NonZeroU64::new(submitter.flush_epoch);
                            for sequence in sequences {
                                let dma_ready = bank
                                    .transport()
                                    .take_prefill_sync_while(
                                        layer,
                                        sequence,
                                        window,
                                        std::time::Duration::from_millis(2),
                                        || match front_epoch {
                                            Some(epoch) => submitter.poll_epoch(epoch).map(|_| ()).map_err(|e| e.to_string()),
                                            None => Ok(()),
                                        },
                                        |e| e,
                                    )?;
                                match &tracked {
                                    Some(existing) => {
                                        debug_assert_eq!(
                                            existing.key.generation, dma_ready.generation,
                                            "all steps in BlockAttnRes pass set ({layer}, {set_start}, {window}) share one ScratchGenId",
                                        );
                                    }
                                    None => {
                                        tracked = Some(TrackedPrefillPass::new(
                                            bank.clone(),
                                            crate::experts::transport::PassKey {
                                                generation: dma_ready.generation,
                                                group,
                                                layer,
                                                set_start,
                                                window,
                                            },
                                            closes_generation,
                                        ));
                                    }
                                }
                                for sync in dma_ready.syncs {
                                    submitter.follow_transfer(sync).map_err(|e| e.to_string())?;
                                }
                            }
                            active_dma_pass = tracked;
                            Ok(())
                        }
                        BarComputeAction::EndDmaPassSet => {
                            if let Some(tracked) = active_dma_pass.take() {
                                submitter
                                    .flush_tracked_pass(tracked)
                                    .map_err(|e| e.to_string())?;
                            }
                            Ok(())
                        }
                    }
                },
            )?
        };
        submitter.retained.push(bar_retained);

        let mut exits = exit_hiddens.into_iter();
        let queued = setups.try_map(|s| {
            let exit_hidden = exits.next().expect("exit_hidden per step");
            let mut run = TargetRun {
                launch: RunLaunch {
                    batch: s.batch,
                    state: s.state,
                    graph_workspace: s.graph_workspace,
                    readout: (s.workspace, s.output),
                },
                output: 0,
                back: None,
                unfilled: None,
                front_epoch: None,
                residual: None,
                hidden: ResidualCarry {
                    rows: exit_hidden,
                    pre: None,
                },
                carried: None,
                per_layer_rows: None,
                region: s.region,
                controls: GraphControls {
                    histories: Vec::new(),
                    launch: Vec::new(),
                },
                window: RowWindow {
                    first: 0,
                    rows: s.rows,
                },
                segments: s.spans,
                slots: s.slots as u64,
                notice: None,
                recurrent_component: 0,
                executed: self.geometry.blocks.len(),
                first_commit: s.first_commit,
                bank: s.bank_run,
                tapped: s.raw_taps_tensor.is_some(),
                stored_steps: BTreeMap::new(),
            };
            let mut readout = self.graph_readout(&mut run, submitter)?;
            if !self.readout_graphs.prepared.fuses {
                if let (Some(r), Some(taps_t)) = (readout.as_mut(), s.raw_taps_tensor) {
                    if r.features.tensor().extents().last().copied() != taps_t.extents().last().copied() {
                        r.features = crate::GraphOutputTensor::standalone(taps_t);
                    }
                }
            }
            let commits = CommitSpan {
                first: s.first_commit,
                last: Instant::now(),
            };
            submitter.flush()?;
            Ok::<_, SubmitError>(QueuedRuns {
                readout,
                commits,
                sequences: submitter.completions.len(),
                cold_prep,
            })
        })?;
        Ok(queued)
    }

    /// Queue a step's entry: its embedding, conditioning overlays and
    /// per-layer inputs. The returned run then takes its blocks in order
    /// (`run_block`) and its readout (`finish_run`).
    fn begin_run<'l>(
        &self,
        launch: RunLaunch<'l>,
        region: ChainRegion,
        bank: Option<BankRun>,
        rotation: &mut OutputRotation<'_>,
        submitter: &mut StepSubmitter,
    ) -> Result<TargetRun<'l>, SubmitError> {
        let RunLaunch {
            batch: upload,
            state: rows_state,
            graph_workspace,
            readout,
        } = launch;
        let (batch, state) = (&upload, &rows_state);
        let rows =
            u64::try_from(batch.class.rows()).map_err(|_| invalid("row class exceeds u64"))?;
        let tokens = state.tokens();
        let source = match tokens {
            TargetTokens::Host(..) => EntryTokens::Uploaded,
            TargetTokens::Selected { .. } => EntryTokens::Selected,
        };
        let (entry, entry_bound) = self.graphs.entry(rows, source).map_err(invalid)?;
        // A step reading selected tokens in a model with a stored table
        // copies them for the host first (`EntryNotice`).
        let mut notice = None;
        let entry_at = {
            let mut active = graph_workspace
                .slot_mut()
                .activate(&entry.plan)
                .map_err(SubmitError::from)?;
            let mut bindings = entry_bound.bindings();
            match tokens {
                TargetTokens::Host(..) => {
                    let rows = self
                        .graphs
                        .embedding
                        .indices(batch.tokens)
                        .map_err(invalid)?;
                    active
                        .write_input(&entry.tokens, &token_rows(&rows))
                        .map_err(SubmitError::from)?;
                    // A model whose blocks read the step's token rows keeps
                    // the host's tokens in the bound token rows.
                    if let Some(kept) = &entry.kept_tokens {
                        active
                            .write_input(&kept.uploaded, &token_rows(batch.tokens))
                            .map_err(SubmitError::from)?;
                        bindings
                            .set(
                                &self.unallocating(),
                                &kept.rows,
                                &self.kept_token_rows(&region, batch.tokens.len() as u64)?,
                            )
                            .map_err(SubmitError::from)?;
                    }
                }
                TargetTokens::Selected { selected, .. } => bindings
                    .set(&self.unallocating(), &entry.tokens, selected.tensor())
                    .map_err(SubmitError::from)?,
            }
            // Of host tokens, the host's guesses are kept for the step words.
            if let Some(kept) = &entry.kept_guesses {
                active
                    .write_input(&kept.uploaded, &i32_bytes(state.host_guesses().as_flattened()))
                    .map_err(SubmitError::from)?;
                bindings.set(&self.unallocating(), &kept.rows, &self.kept_guess_rows(&region, rows)?).map_err(SubmitError::from)?;
            }
            // Selected tokens are copied for the host, which learns from
            // them the stored tables' rows the step names.
            if let Some(ports) = &entry.notice {
                let step = self
                    .graphs
                    .notice
                    .as_ref()
                    .ok_or_else(|| invalid("an entry notice without a selection notice"))?
                    .next(rows)
                    .map_err(invalid)?;
                bindings.set(&self.unallocating(), &ports.tokens, &step.tokens).map_err(SubmitError::from)?;
                bindings
                    .set_timeline(ports.signal, &step.timeline, step.value)
                    .map_err(SubmitError::from)?;
                notice = Some(Arc::new(step));
            }
            // Selected tokens of a table with landing slots: a landed read.
            if let Some(ports) = &entry.landed {
                let read = ports
                    .queue(&self.graphs.embedding, &self.unallocating(), &mut bindings)
                    .map_err(invalid)?;
                submitter.lands(read);
            }
            let entry_at = rotation.entry(region.place, &entry.plan, |outputs| {
                let ready = active.attach(bindings, outputs).map_err(SubmitError::from)?;
                submitter.enqueue(ready, |_, _| {})
            })?;
            submitter.flush_if_due()?;
            entry_at
        };
        // The device embeds while the host prepares the remaining runs.
        let first_commit = Instant::now();
        let segments = u64::try_from(batch.class.segments())
            .map_err(|_| invalid("segment class exceeds u64"))?;
        let slots = batch
            .segments
            .len()
            .checked_sub(1)
            .ok_or_else(|| invalid("batch has no terminal segment row"))?;
        let slots = u64::try_from(slots)
            .map_err(|_| invalid("request slot class exceeds u64"))?;
        let conditioning = self.conditioning_sources(state, batch)?;
        let media_rows = conditioning
            .iter()
            .map(|(_, start, end)| *start..*end)
            .collect::<Vec<_>>();
        let controls = GraphControls::new(
            batch,
            &media_rows,
            self.graphs.prepared.controls(),
            graph_workspace.slot_mut(),
        )?;
        let hidden = rotation
            .outputs(entry_at)
            .exported(&entry.hidden)
            .ok_or_else(|| invalid("target embedding hidden was not exported"))?;
        for (source, start, end) in conditioning {
            let overlay = self.overlay((end - start) as u64)?;
            let destination = hidden
                .slice_leading(start as u64, end as u64)
                .map_err(SubmitError::from)?;
            let mut bindings = overlay.plan.bindings();
            bindings.set(&self.unallocating(), &overlay.source, &source).map_err(SubmitError::from)?;
            bindings
                .set(&self.unallocating(), &overlay.destination, &destination)
                .map_err(SubmitError::from)?;
            let mut slot = overlay.plan.new_slot(&self.unallocating()).map_err(SubmitError::from)?;
            let ready = slot
                .attach(bindings, overlay.plan.new_outputs(&self.unallocating()).map_err(SubmitError::from)?)
                .map_err(SubmitError::from)?;
            submitter.queue(ready, |_, _| {})?;
        }
        if self.trace.batch {
            eprintln!(
                "target batch actual_rows={} class_rows={} actual_slots={} outputs={} selections={}",
                batch.actual_rows,
                batch.class.rows(),
                batch.actual_slots,
                batch.out_rows.len(),
                batch.select_rows.len()
            );
            for (domain, history) in controls.histories.iter().enumerate() {
                let spans = history
                    .visible
                    .chunks_exact(8)
                    .map(|span| {
                        let bound = |at: usize| {
                            i32::from_le_bytes([span[at], span[at + 1], span[at + 2], span[at + 3]])
                        };
                        (bound(0), bound(4))
                    })
                    .collect::<Vec<_>>();
                // Every row of a decode launch; a prefill launch's first
                // and last.
                let per_row = spans.chunks((segments as usize).max(1)).collect::<Vec<_>>();
                let shown = match per_row.len() {
                    0..=16 => per_row,
                    rows => vec![per_row[0], per_row[rows - 1]],
                };
                eprintln!(
                    "target batch history domain={domain} segments={segments} spans={shown:?}"
                );
            }
        }
        let mut tapped = false;
        for &bits in batch.demand.iter() {
            let demand = Demand::from_bits(bits).ok_or_else(|| invalid("row demand is invalid"))?;
            tapped |= demand.computes_features();
        }
        let mut run = TargetRun {
            launch: RunLaunch {
                batch: upload,
                state: rows_state,
                graph_workspace,
                readout,
            },
            output: entry_at,
            back: None,
            unfilled: None,
            front_epoch: None,
            residual: None,
            hidden: ResidualCarry::rows(hidden),
            carried: None,
            per_layer_rows: None,
            region,
            controls,
            window: RowWindow::whole(rows),
            segments,
            slots,
            notice,
            recurrent_component: 0,
            executed: self.geometry.blocks.len(),
            first_commit,
            bank,
            tapped,
            stored_steps: BTreeMap::new(),
        };
        run.per_layer_rows = self.queue_per_layer_entry(&mut run, &media_rows, submitter)?;
        Ok(run)
    }

    /// Queue block `index` of a step's run: the whole block, or a split
    /// block's front, whose back `run_sets` queues once the chain's later
    /// runs queued their fronts there. Blocks are taken in
    /// order; a run whose stateless tail reads no rows stops before it.
    fn run_block(
        &self,
        run: &mut TargetRun<'_>,
        index: usize,
        rotation: &mut OutputRotation<'_>,
        submitter: &mut StepSubmitter,
    ) -> Result<(), SubmitError> {
        if index >= run.executed {
            return Ok(());
        }
        let (batch, state) = (&run.launch.batch, &run.launch.state);
        let segments = run.segments;
        if index == self.graphs.prepared.stateless_tail() {
            // From here no block publishes state: run the rest over the
            // rows the readout consumes, or not at all without any.
            let rows = run.window.rows;
            match RowWindow::consumed(batch.out_rows, rows)? {
                None => {
                    run.executed = index;
                    return Ok(());
                }
                Some(tail) if tail.rows < rows => {
                    // The streamed layers from here name their requests'
                    // rows within the window.
                    if let Some(BankRun { bank, sequence, .. }) = &run.bank {
                        bank.window(*sequence, index, run.window.first + tail.first).map_err(invalid)?;
                    }
                    run.hidden = run.hidden.as_ref().try_map(|carried| tail.slice(carried))?;
                    // An operand is carried at one row: none survives a
                    // narrower window (no block of the tail reads one,
                    // `block_carries`).
                    run.carried = None;
                    run.per_layer_rows = run
                        .per_layer_rows
                        .as_ref()
                        .map(|inputs| tail.slice(inputs))
                        .transpose()?;
                    run.controls.window(rows, tail)?;
                    run.window = tail;
                }
                Some(_) => {}
            }
        }
        let controls = &run.controls;
        let rows = run.window.rows;
        // A block with listing classes lists the history row tiles the
        // launch's rows see in the smallest class that holds them; a
        // launch that sees more than the largest (many requests with long
        // histories) takes the class that lists none.
        let listed = match self.graphs.prepared.listed_tiles(index, rows) {
            [] => None,
            classes => {
                let (read, _) = state.history(LayerRef::Target(index as u32))?;
                let visible = &controls
                    .histories
                    .get(read)
                    .ok_or_else(|| invalid("the batch lacks a listing block's history read"))?
                    .visible;
                classes.iter().find_map(|&tiles| {
                    crate::operators::attention::graph::history_tile_bytes(
                        visible,
                        usize::try_from(tiles).expect("a tile count fits in usize"),
                    )
                    .map(|bytes| (tiles, bytes))
                })
            }
        };
        // A listing class may be sealed for more segments than the launch
        // has: its rows' spans are then padded with empty ones.
        let block_segments = match &listed {
            Some(_) => self.graphs.prepared.listed_segments(index, segments),
            None => segments,
        };
        let scored = match self.graphs.prepared.selection(index) {
            None => false,
            Some(selection) => {
                let (_, (block_read, _)) = state.indexer(index as u32)?;
                let blocks = controls
                    .histories
                    .get(block_read)
                    .ok_or_else(|| invalid("the batch lacks an indexer's history read"))?;
                packed_selection_scores(
                    &blocks.visible,
                    &blocks.destinations,
                    segments as usize,
                    selection.indexer.top,
                )
            }
        };
        let class = BlockRun {
            rows,
            segments: block_segments,
            listed,
            scored,
        };
        let stages = self.graphs.prepared.stages(index, rows);
        // A run whose block's streamed layer is whole takes the whole decode
        // block's resident form (`RunStage::Resident`).
        let resident = run.bank.as_ref().is_some_and(|bank| bank.block_decode_resident(index));
        let stage = self.graphs.prepared.run_stage(index, rows, stages[0], resident);
        self.run_stage(run, index, &class, stage, rotation, submitter)?;
        run.back = (stages.len() > 1).then_some((index, class));
        Ok(())
    }

    /// Queue the backs the runs' fronts at the block before `index` left
    /// (`run_block`), by merge set, each set's runs then taking block
    /// `index` (none past the last). The group's runs end with a set of
    /// `sets[block]` runs and begin with single ones. A set's backs follow
    /// its pass (`run_pass`); its group's `reads` record takes the pass's
    /// reads.
    ///
    /// In a `scratch`-served group at a streamed layer, the pass reads the
    /// scratch tier its runs' fills (`run_fill`) wrote, which every
    /// streamed layer shares, so a fill follows its run's front, the layer
    /// before's last pass, and the passes of its own layer's merge sets
    /// before its own (whose steps' records its seeding keeps: the
    /// watcher's `Scratch` seeding), and precedes its set's pass. Where
    /// fills run beside compute (`seismic::BackendName::fills_beside_compute`)
    /// each is queued as soon as those allow, so it moves beside the backs
    /// and fronts after it, which are submitted ahead of any later pass;
    /// where they share the compute queue, right
    /// before its set's pass, which leaves its request the most host time.
    /// The device orders each by what it touches.
    #[allow(clippy::too_many_arguments)]
    fn run_sets(
        &self,
        runs: &mut Branded<'_, TargetRun<'_>>,
        index: usize,
        sets: &[usize],
        scratch: bool,
        reads: Option<(&crate::experts::ExpertBank, usize)>,
        rotation: &mut OutputRotation<'_>,
        submitter: &mut StepSubmitter,
    ) -> Result<(), SubmitError> {
        let count = runs.len();
        let block = runs.iter_mut().find_map(|run| run.back.as_ref().map(|&(at, _)| at));
        let merged = block.map_or(1, |at| sets[at]);
        let bank_run = runs.iter().next().and_then(|run| run.bank.clone());
        let block_whole = |at: usize| bank_run.as_ref().is_some_and(|bank| bank.block_whole(at));
        let filled = |at: usize| scratch && self.graphs.prepared.streams(at) && !block_whole(at);
        let tier_copy_dma = bank_run.as_ref().is_some_and(|bank| bank.bank.tier_copy_dma());
        let early = fill_runs_beside_compute(
            self.device.backend(),
            self.device.has_side_queue(),
            tier_copy_dma,
        );
        let max_chunk_places = runs
            .iter()
            .next()
            .map_or(count.max(1), |run| run.region.group.split_chunk_places());
        // The runs of block `index`'s first pass set, whose fills follow no
        // pass of their own layer.
        let first_set = self
            .graphs
            .passes()
            .sets_within(count, sets.get(index).copied().unwrap_or(1), max_chunk_places)
            .into_iter()
            .next()
            .unwrap_or(0..0);
        let first = |place: usize| index < self.geometry.blocks.len() && first_set.contains(&place);
        // A pass covers at most the runs whose rows its graph holds
        // (`group_pass_rows`) and stays within a single chunk of the split
        // buffers (`max_chunk_places`): a longer merge set is several passes.
        let block_windows = if block.is_some_and(filled) { self.graphs.prepared.windows() } else { 1 };
        for set in self.graphs.passes().sets_within(count, merged, max_chunk_places) {
            if let Some(at) = block {
                for w in 0..block_windows {
                    if filled(at) {
                        // Where fills share the compute queue, the set's fills run
                        // back to back, each but the last directly followed by a
                        // sibling's (`ExpertBank::fill_followed`).
                        let unfilled = |(place, run): &(usize, &mut TargetRun<'_>)| set.contains(place) && run.unfilled == Some((at, w));
                        let fills = runs.iter_mut().enumerate().filter(unfilled).count();
                        for (filled_idx, (_, run)) in runs.iter_mut().enumerate().filter(unfilled).enumerate() {
                            self.run_fill(run, at, w, !early && filled_idx + 1 < fills, submitter)?;
                        }
                    }
                    let shared_set_generation = block_windows == 1;
                    let closes_generation = !shared_set_generation || set.end == count;
                    self.run_pass(runs, at, set.clone(), w, closes_generation, shared_set_generation, reads, submitter)?;
                }
            }
            // No pass of the block before follows in this call: its last
            // window's last has been queued.
            let passed = early && (block.is_none() || set.end == count);
            if passed {
                for (_, run) in runs.iter_mut().enumerate().filter(|(place, run)| first(*place) && run.unfilled == Some((index, 0))) {
                    self.run_fill(run, index, 0, false, submitter)?;
                }
            }
            for (place, run) in runs.iter_mut().enumerate().filter(|(place, _)| set.contains(place)) {
                if let Some((at, class)) = run.back.take() {
                    self.run_stage(run, at, &class, RunStage::Combine, rotation, submitter)?;
                }
                if index < self.geometry.blocks.len() {
                    self.run_block(run, index, rotation, submitter)?;
                    if filled(index) && run.back.as_ref().is_some_and(|&(at, _)| at == index) {
                        run.unfilled = Some((index, 0));
                        run.front_epoch = Some(submitter.last_queued_epoch());
                        if passed && first(place) {
                            self.run_fill(run, index, 0, false, submitter)?;
                        }
                    }
                }
            }
            // The device orders a submission by all it touches: fronts left
            // queued would wait, with the next pass behind them, for the
            // fill that pass reads, and their requests with them.
            if early && index < self.geometry.blocks.len() && filled(index) {
                submitter.flush()?;
            }
        }
        Ok(())
    }

    /// Queue a scratch-served run's fill at block `index` (`OnceStage::Fill`,
    /// `StepSubmitter::fill`): where fills run beside compute no park of it
    /// holds compute, and where they share its queue a park holds only what
    /// follows it. It runs in its run's workspace, the graphs' shared arena,
    /// which it touches, and so orders against, only where its graph places
    /// something there. `followed`: the next launch on its queue is a
    /// sibling's fill, which waits on nothing queued after this one.
    fn run_fill(&self, run: &mut TargetRun<'_>, index: usize, window: u64, followed: bool, submitter: &mut StepSubmitter) -> Result<(), SubmitError> {
        run.unfilled = if window + 1 < self.graphs.prepared.windows() {
            Some((index, window + 1))
        } else {
            None
        };
        // On `tier_copy_dma` (CUDA `Placer::Tier`), host-side repack + `Copies`
        // async DMA (`PrefillFill`) into `ScratchRing` completely replaces
        // GPU-spinning `OnceStage::Fill` (`routed_round`, `routed_scratch_grids`,
        // `routed_copy`, `routed_seed_commit`). Only record the pending sync
        // handle so `run_pass` emits a single `cuStreamWaitEvent` gate before
        // `Pass(L)`.
        if let Some(bank) = &run.bank {
            if let Some(layer) = bank.tier_copy_dma_layer(index).map_err(invalid)? {
                submitter.pending_prefill_dma.push(PendingPrefillDma {
                    bank: bank.bank.clone(),
                    group: bank.sequence.saturating_sub(run.region.place as u64),
                    block: index,
                    layer,
                    place: run.region.place,
                    sequence: bank.sequence,
                    window,
                    front_epoch: run
                        .front_epoch
                        .expect("tier_copy_dma fill requires a queued Front compute epoch"),
                });
                return Ok(());
            }
        }
        let (graph, bound) = self.graphs.fill(index).map_err(invalid)?;
        let mut bindings = bound.bindings_for(&graph.plan);
        if let Some(bank) = &run.bank {
            bank.bind(graph, index, run.region.place, &self.unallocating(), &mut bindings).map_err(invalid)?;
            bank.bind_window(graph, index, window, &self.unallocating(), &mut bindings).map_err(invalid)?;
            bank.fill_followed(index, window, followed).map_err(invalid)?;
        }
        let mut active = self.activate_target(run.launch.graph_workspace.slot_mut(), &graph.plan)?;
        let ready = active
            .attach(bindings, graph.plan.new_outputs(&self.unallocating()).map_err(SubmitError::from)?)
            .map_err(SubmitError::from)?;
        let mut registered = Ok(());
        submitter.fill(ready, |outputs, parks| {
            registered = run
                .bank
                .as_ref()
                .map_or(Ok(()), |bank| bank.register_fill_parks(graph, index, window, outputs, parks));
        })?;
        registered.map_err(invalid)
    }

    /// Activate `plan` on `slot`, routing prefill plans whose workspace exceeds
    /// the slot's shared startup arena (`covered_workspace_bytes`) to the
    /// unified elastic prefill arena held by `BoundTargetGraphs::prefill_arena`.
    fn activate_target<'a>(
        &self,
        slot: &'a mut seismic::NativeGraphFamilySlot,
        plan: &seismic::NativeGraphPlan,
    ) -> Result<seismic::NativeGraphFamilyActive<'a>, SubmitError> {
        if plan.workspace_bytes() > self.graphs.covered_workspace_bytes() {
            if let Some(arena) = self.graphs.prefill_arena() {
                return slot.activate_in(plan, &arena).map_err(SubmitError::from);
            }
        }
        slot.activate(plan).map_err(SubmitError::from)
    }

    /// Queue block `index`'s pass over merge set `set` of the chain's runs,
    /// once every front there is queued: one grouping and expert pass over
    /// the crossed rows from the set's first run's that has a back there
    /// through its last's (a stopped run's region between them is computed
    /// and never read), into the merged buffers its runs' backs combine
    /// from, and its reads into its group's `reads` record. It runs in that
    /// last run's workspace.
    #[allow(clippy::too_many_arguments)]
    fn run_pass(
        &self,
        runs: &mut Branded<'_, TargetRun<'_>>,
        index: usize,
        set: std::ops::Range<usize>,
        window: u64,
        closes_generation: bool,
        shared_set_generation: bool,
        reads: Option<(&crate::experts::ExpertBank, usize)>,
        submitter: &mut StepSubmitter,
    ) -> Result<(), SubmitError> {
        // Attach cross-stream `cuStreamWaitEvent` on the `Copies` `PrefillFill`
        // completion signal for `(index, set, window)` before `Pass` runs on
        // `NativeQueue::Compute` (zero `routed_round`, zero `cuEventSynchronize`).
        let tracked_pass = submitter.enqueue_prefill_dma(
            index,
            &set,
            window,
            closes_generation,
            shared_set_generation,
        )?;
        let launches = runs.len();
        let mut backs = runs
            .iter_mut()
            .enumerate()
            .filter_map(|(place, run)| {
                let (_, class) = run.back.as_ref().filter(|(at, _)| set.contains(&place) && *at == index)?;
                Some((run.region.start, class.rows, run))
            });
        let Some(head) = backs.next() else {
            if let Some(mut tracked) = tracked_pass {
                tracked.close_empty();
            }
            return Ok(());
        };
        let first = head.0;
        let (start, last_rows, run) = backs.last().unwrap_or(head);
        let rows = last_rows + start - first;
        let group = run.region.group.clone();
        let super::native_target_graph::ChunkedSplitValues {
            crossing,
            experts,
            inverse,
            table,
        } = group.split(index).map_err(invalid)?;
        let (chunk_start_place, chunk_places, _) = crossing.routes.chunk_for_place(set.start).map_err(invalid)?;
        let pass_launches = launches.min(chunk_places);
        let (graph, bound, pass_rows) = self.graphs.pass(index, pass_launches).map_err(invalid)?;
        let into = &graph.ports.ports;
        // The pass's graph holds `pass_rows` crossed rows inside the single
        // backing chunk containing `set`: the chunk's rows from the set's
        // first, or its last ones where fewer follow it, the set's rows from
        // `first` of them.
        let chunk_base_row = (chunk_start_place as u64) * group.region_rows();
        let chunk_rows = (chunk_places as u64) * group.region_rows();
        let local_first = first
            .checked_sub(chunk_base_row)
            .ok_or_else(|| invalid("pass start precedes its split buffer chunk"))?;
        let view = local_first.min(chunk_rows - pass_rows);
        let first = local_first - view;
        let rows_of = |buffer: &super::native_target_graph::ChunkedRowBuffer| {
            buffer.chunk_slice(set.start, view, view + pass_rows).map_err(invalid)
        };
        let mut bindings = bound.bindings_for(&graph.plan);
        let routes_override = submitter.prompt_routes_buffer(index);
        for (idx, (port, buffer)) in into.crossing.iter().zip(crossing.pass().iter()).enumerate() {
            let buffer = if idx == 0 { routes_override.unwrap_or(buffer) } else { buffer };
            bindings.set(&self.unallocating(), port, &rows_of(buffer)?).map_err(SubmitError::from)?;
        }
        if let Some(bank) = &run.bank {
            bank.bind_window(graph, index, window, &self.unallocating(), &mut bindings).map_err(invalid)?;
        }
        // A streamed layer's pass writes its set's reads into its group's
        // record at the set's first place (`BankPart::GroupReads`).
        if let Some((bank, record)) = reads {
            let at = bank.group_reads_at(record, set.start);
            for (port, words) in super::native_target_graph::placed_banks(bank, graph, index, at).map_err(invalid)? {
                bindings.set(&self.unallocating(), port, &words).map_err(SubmitError::from)?;
            }
        }
        bindings
            .set(&self.unallocating(), &into.experts, &experts.slice_leading(0, graph.ports.blocks).map_err(SubmitError::from)?)
            .map_err(SubmitError::from)?;
        bindings.set(&self.unallocating(), &into.inverse, &rows_of(inverse)?).map_err(SubmitError::from)?;
        for (port, entry) in [(&into.rows, rows), (&into.first, first)] {
            bindings
                .set(&self.unallocating(), port, &table.slice_leading(entry, entry + 1).map_err(SubmitError::from)?)
                .map_err(SubmitError::from)?;
        }
        let mut active = self.activate_target(run.launch.graph_workspace.slot_mut(), &graph.plan)?;
        let ready = active
            .attach(bindings, graph.plan.new_outputs(&self.unallocating()).map_err(SubmitError::from)?)
            .map_err(SubmitError::from)?;
        submitter.queue(ready, |_, _| {})?;
        if let Some(tracked) = tracked_pass {
            submitter.flush_tracked_pass(tracked)?;
        }
        Ok(())
    }

    /// Queue the graph of `stage` of block `index` of a step's run, of
    /// `class`, into the chain's free output slot, freeing the run's last.
    #[allow(clippy::too_many_arguments)]
    fn run_stage(
        &self,
        run: &mut TargetRun<'_>,
        index: usize,
        class: &BlockRun,
        stage: RunStage,
        rotation: &mut OutputRotation<'_>,
        submitter: &mut StepSubmitter,
    ) -> Result<(), SubmitError> {
        let RunLaunch {
            batch,
            state,
            graph_workspace,
            ..
        } = &mut run.launch;
        let (batch, state) = (&*batch, &*state);
        let (segments, slots, bank) = (run.segments, run.slots, run.bank.as_ref());
        let controls = &run.controls;
        let BlockRun {
            rows,
            segments: block_segments,
            listed: ref listed_tiles,
            scored,
        } = *class;
        {
            let block_started = self.trace.blocks.then(Instant::now);
            let (graph, bound) = self
                .graphs
                .block(
                    rows,
                    block_segments,
                    slots,
                    listed_tiles.as_ref().map_or(0, |(tiles, _)| *tiles),
                    scored,
                    index,
                    stage,
                    run.tapped,
                )
                .map_err(invalid)?;
            let mut active = self.activate_target(graph_workspace.slot_mut(), &graph.plan)?;
            let tap_rows = graph
                .taps
                .as_ref()
                .map(|_| self.tap_rows(&run.region, rows))
                .transpose()?;
            let mut bindings = bound.bindings_for(&graph.plan);
            if let Some(hidden) = graph.hidden.as_ref() {
                bindings.set(&self.unallocating(), &hidden.rows, &run.hidden.rows).map_err(SubmitError::from)?;
                match (&hidden.pre, &run.hidden.pre) {
                    (Some(port), Some(pre)) => bindings.set(&self.unallocating(), port, pre).map_err(SubmitError::from)?,
                    (None, None) => {}
                    _ => return Err(invalid("a block graph's pre port disagrees with the carry it reads")),
                }
            } else {
                return Err(invalid("a run's graph reads no rows"));
            }
            // The operand the block before formed for this graph's
            // projection, and the one this graph forms for the next
            // block's: its place's two carries in turn.
            let carried = match (&graph.operand_in, &graph.operand) {
                (None, None) => None,
                (operand_in, operand) => {
                    let carries = run.region.group.operands(run.region.place).map_err(invalid)?;
                    let mut bind = |ports: &CarryPorts, at: usize| {
                        let [rows, quantized] = &carries[at];
                        bindings.set(&self.unallocating(), &ports.carry.rows, rows).map_err(SubmitError::from)?;
                        bindings.set(&self.unallocating(), &ports.carry.quantized, quantized).map_err(SubmitError::from)
                    };
                    let read = match (operand_in, run.carried) {
                        (None, _) => None,
                        (Some(ports), Some(at)) => {
                            bind(ports, at)?;
                            Some(at)
                        }
                        (Some(_), None) => {
                            return Err(invalid("a block graph reads an operand the block before did not carry"));
                        }
                    };
                    match operand {
                        None => None,
                        Some(ports) => {
                            let at = read.map_or(0, |read| 1 - read);
                            bind(ports, at)?;
                            Some(at)
                        }
                    }
                }
            };
            // A split block binds its chain place's words of the bank's
            // placed parts and its rows of the crossing buffers; a back after
            // the group's pass the chain's experts' rows and its rows'
            // positions in them.
            if let Some(bank) = bank {
                bank.bind(graph, index, run.region.place, &self.unallocating(), &mut bindings).map_err(invalid)?;
            }
            let mut reserved_unified: Option<ReservedUnifiedFlight> = None;
            if let Some(unified) = &graph.unified_decode {
                let bank = bank.ok_or_else(|| invalid("unified streamed decode graph without an expert bank"))?;
                let flight = bank
                    .prepare_unified_decode_flight(index, rows, unified.mask_hits_back, unified.direct_tier)
                    .map_err(invalid)?;
                let guard = ReservedUnifiedFlight {
                    bank: bank.bank.clone(),
                    gen: flight.gen,
                    committed: false,
                };
                unified
                    .bind_flight(&self.unallocating(), &flight, &mut bindings)
                    .map_err(SubmitError::from)?;
                reserved_unified = Some(guard);
            }
            if let Some(ports) = &graph.ports {
                match ports {
                    SplitPorts::Front(ports) => {
                        let super::native_target_graph::ChunkedSplitValues { crossing, .. } =
                            run.region.group.split(index).map_err(invalid)?;
                        let routes_override = submitter.prompt_routes_buffer(index);
                        for (idx, (port, buffer)) in ports.iter().zip(crossing.iter()).enumerate() {
                            let buffer = if idx == 0 { routes_override.unwrap_or(buffer) } else { buffer };
                            bindings.set(&self.unallocating(), port, &run.region.rows(buffer, rows)?).map_err(SubmitError::from)?;
                        }
                    }
                    SplitPorts::Back(ports) => {
                        let super::native_target_graph::ChunkedSplitValues { crossing, experts, inverse, .. } =
                            run.region.group.split(index).map_err(invalid)?;
                        for (port, buffer) in ports.crossing.iter().zip(crossing.back().iter()) {
                            bindings.set(&self.unallocating(), port, &run.region.rows(buffer, rows)?).map_err(SubmitError::from)?;
                        }
                        bindings.set(&self.unallocating(), &ports.experts, experts).map_err(SubmitError::from)?;
                        bindings
                            .set(&self.unallocating(), &ports.inverse, &run.region.rows(inverse, rows)?)
                            .map_err(SubmitError::from)?;
                    }
                }
            }
            // A graph that sets the run's step words writes its sequence,
            // and a decode graph's binds the guesses its front rows run on:
            // the previous step's, or the host's kept rows.
            if let (Some(inputs), Some(bank)) = (&graph.step_inputs, bank) {
                // STEP_FRONT's bits are front rows, each run of them
                // following its exact row (`decode_rows`): never row 0, each
                // below VERIFY_ROWS (its STEP_GUESSES field fits) and the
                // graph's rows, and none in a graph of no token rows (a
                // prompt's front). `routed_step` reads them unchecked.
                assert!(
                    bank.front & 1 == 0
                        && u64::from(bank.front)
                            < 1 << magnitude_kernels::constants::VERIFY_ROWS.min(u64::from(bank.actual_rows).min(rows)),
                    "step {}'s front rows {:#b} do not each follow an exact row below VERIFY_ROWS and its {} active / {rows} class rows",
                    bank.sequence,
                    bank.front,
                    bank.actual_rows
                );
                active
                    .write_input(&inputs.sequence, &step_bytes(bank.sequence, bank.front, bank.actual_rows))
                    .map_err(SubmitError::from)?;
                match &inputs.guesses {
                    Some(port) => {
                        let guesses = match state.tokens() {
                            TargetTokens::Host(..) => &self.kept_guess_rows(&run.region, rows)?,
                            TargetTokens::Selected { guesses: Some(guesses), .. } => guesses.tensor(),
                            TargetTokens::Selected { guesses: None, .. } if bank.front == 0 => {
                                &self.kept_guess_rows(&run.region, rows)?
                            }
                            TargetTokens::Selected { guesses: None, .. } => {
                                return Err(invalid("a step of selected tokens on a load that fronts has no guesses"));
                            }
                        };
                        bindings.set(&self.unallocating(), port, guesses).map_err(SubmitError::from)?;
                    }
                    None => assert_eq!(bank.front, 0, "step {}'s graph of no token rows runs front rows", bank.sequence),
                }
            }
            match (&graph.per_layer, &run.per_layer_rows) {
                (None, _) => {}
                (Some(port), Some(inputs)) => bindings.set(&self.unallocating(), port, inputs).map_err(SubmitError::from)?,
                (Some(_), None) => {
                    return Err(invalid("a per-layer block graph has no per-layer rows"));
                }
            }
            if let Some(port) = &graph.media_mask {
                bindings
                    .set(&self.unallocating(), port, controls.bound(LaunchControl::MediaMask)?)
                    .map_err(SubmitError::from)?;
            }
            // An n-gram input reads the step's token rows: the host's, as
            // the entry kept them, or the previous step's selection.
            if let Some(ports) = &graph.ngram {
                match state.tokens() {
                    TargetTokens::Host(..) => bindings
                        .set(&self.unallocating(), &ports.tokens, &self.kept_token_rows(&run.region, rows)?)
                        .map_err(SubmitError::from)?,
                    TargetTokens::Selected { selected, .. } => bindings
                        .set(&self.unallocating(), &ports.tokens, selected.tensor())
                        .map_err(SubmitError::from)?,
                }
                // Its table's rows: written by the host before the step's
                // gate opens, from the step's tokens and the ones before.
                let table = self
                    .graphs
                    .stored
                    .get(&index)
                    .ok_or_else(|| invalid("an n-gram block has no stored table"))?;
                let step = match run.stored_steps.remove(&index) {
                    Some(step) => {
                        submitter.activate_prequeued_read(table.clone(), step.value);
                        step
                    }
                    None => {
                        let rows = self.stored_step_rows(index, batch, state, run.notice.as_ref())?;
                        let step = table.queue(rows).map_err(invalid)?;
                        submitter.reads(table.clone(), step.value);
                        step
                    }
                };
                bindings
                    .set_timeline(ports.table.gate, &step.gate, step.value)
                    .map_err(SubmitError::from)?;
                bindings
                    .set_timeline(ports.table.read, &step.read, step.value)
                    .map_err(SubmitError::from)?;
            }
            if let (Some(ports), Some(tap_rows)) = (&graph.taps, &tap_rows) {
                let taps = self.graphs.prepared.block_taps(index);
                bindings.set(&self.unallocating(), &ports.taps, tap_rows).map_err(SubmitError::from)?;
                let [entry, middle, output] = stage.taps();
                for (port, tap) in [
                    (&ports.entry, taps.entry.filter(|_| entry)),
                    (&ports.middle, taps.middle.filter(|_| middle)),
                    (&ports.output, taps.output.filter(|_| output)),
                ] {
                    match (port, tap) {
                        (Some(port), Some(tap)) => active
                            .write_input(port, &i32_bytes(&[tap as i32]))
                            .map_err(SubmitError::from)?,
                        (None, None) => {}
                        _ => return Err(invalid("a block's tap ports differ from its taps")),
                    }
                }
            }
            // A graph binds its block's history and bank, and their
            // controls.
            if let Some(HistoryPorts {
                planes: ports,
                coordinates,
                destinations,
                read: AttentionReadControls { visible, fresh, history_tiles },
                indexer,
                picked,
            }) = &graph.state.history
            {
                // An index-list source (`attention::pooled`) binds its
                // pooled source's Block plane and the launch's picks table of
                // that source's read; an indexing source also the read's
                // index keys, its rows' complete units and lists (the read's
                // spans, the pool table a producing indexer stores, or the
                // pool table a restricted indexer lists); an own source also
                // its Block destinations and, above rate 1, its Window planes
                // and the window's spans and destinations.
                if let Some(picked) = picked {
                    // The block's own source: a graph its shape shares with
                    // other blocks names none.
                    let source = self
                        .graphs
                        .prepared
                        .pooled_source(index)
                        .expect("a block whose graph binds an index-list source keeps its own pooled source");
                    let pooled = state.pooled(source.block, source.part)?;
                    let block_read = pooled.block_read;
                    let batch_rows = batch.class.rows() as u64;
                    let (picks_buf, top) = run.region.group.picks(block_read).map_err(invalid)?;
                    let region_picks = run.region.rows(picks_buf, batch_rows)?;
                    let slot_top = region_picks.extents()[1];
                    let picks_view = if top == slot_top {
                        run.window.slice(&region_picks)?
                    } else {
                        let total = batch_rows * slot_top;
                        let used = batch_rows * top;
                        let packed = region_picks
                            .reshape(&[total])
                            .map_err(SubmitError::from)?
                            .slice_leading(0, used)
                            .map_err(SubmitError::from)?
                            .reshape(&[batch_rows, top])
                            .map_err(SubmitError::from)?;
                        run.window.slice(&packed)?
                    };
                    bindings.set(&self.unallocating(), &picked.plane, pooled.rows).map_err(SubmitError::from)?;
                    bindings.set(&self.unallocating(), &picked.picks, &picks_view).map_err(SubmitError::from)?;
                    if let Some(index) = &picked.index {
                        let index_keys = pooled
                            .index_keys
                            .ok_or_else(|| invalid("an indexed pooled source has no index keys"))?;
                        bindings.set(&self.unallocating(), &index.index_keys, index_keys).map_err(SubmitError::from)?;
                        let pool_view = || -> Result<Tensor, SubmitError> {
                            let (pool_buf, pool_blocks) = run.region.group.pool(block_read).map_err(invalid)?;
                            let region_pool = run.region.rows(pool_buf, batch_rows)?;
                            let slot_spans = region_pool.extents()[1];
                            let pool_spans = pool_blocks
                                .checked_add(segments)
                                .ok_or_else(|| invalid("candidate pool spans overflow"))?;
                            if pool_spans == slot_spans {
                                run.window.slice(&region_pool)
                            } else {
                                let total = batch_rows * slot_spans * 2;
                                let used = batch_rows * pool_spans * 2;
                                let packed = region_pool
                                    .reshape(&[total])
                                    .map_err(SubmitError::from)?
                                    .slice_leading(0, used)
                                    .map_err(SubmitError::from)?
                                    .reshape(&[batch_rows, pool_spans, 2])
                                    .map_err(SubmitError::from)?;
                                run.window.slice(&packed)
                            }
                        };
                        let mut tables = vec![(&index.complete, LaunchControl::Complete { read: block_read })];
                        match &index.lists {
                            ListPorts::Visible { spans, pool: stored } => {
                                tables.push((spans, LaunchControl::Visible { read: block_read }));
                                if let Some(stored) = stored {
                                    bindings.set(&self.unallocating(), stored, &pool_view()?).map_err(SubmitError::from)?;
                                }
                            }
                            ListPorts::Pool(listed) => {
                                bindings.set(&self.unallocating(), listed, &pool_view()?).map_err(SubmitError::from)?;
                            }
                        }
                        if let Some(own) = &index.own {
                            tables.push((
                                &own.block_destinations,
                                LaunchControl::Destinations { read: block_read },
                            ));
                            match (&own.window, pooled.window) {
                                (Some(window), Some((window_read, [window_rows, window_coordinates]))) => {
                                    bindings.set(&self.unallocating(), &window.rows, window_rows).map_err(SubmitError::from)?;
                                    bindings
                                        .set(&self.unallocating(), &window.coordinates, window_coordinates)
                                        .map_err(SubmitError::from)?;
                                    tables.push((&window.visible, LaunchControl::Visible { read: window_read }));
                                    tables.push((
                                        &window.destinations,
                                        LaunchControl::Destinations { read: window_read },
                                    ));
                                }
                                (None, None) => {}
                                _ => return Err(invalid("a pooled source's window disagrees with its graph's")),
                            }
                        }
                        for (port, control) in tables {
                            bindings.set(&self.unallocating(), port, controls.bound(control)?).map_err(SubmitError::from)?;
                        }
                    }
                }
                // A selected read's keys: their planes, its rows' spans and
                // destinations in their Window read and destinations in
                // their Block read, and where its class scores, its
                // indexer's spans, complete units and unit lists there.
                if let Some(IndexerHistoryPorts { planes, tables }) = indexer {
                    let (window, (block_read, blocks)) = state.indexer(index as u32)?;
                    let [block_keys] = blocks.as_slice() else {
                        return Err(invalid("a selected read's unit-key planes are not one"));
                    };
                    bindings.set(&self.unallocating(), &planes.block_keys, block_keys).map_err(SubmitError::from)?;
                    let read = |read| LaunchControl::Visible { read };
                    match (&planes.window, &tables.window, window) {
                        (Some(win_planes), Some(win_tables), Some((window_read, win_bufs))) => {
                            let [window_keys, window_coordinates] = win_bufs.as_slice() else {
                                return Err(invalid("a selected read's pending-key planes are not two"));
                            };
                            for (port, plane) in [
                                (&win_planes.keys, window_keys),
                                (&win_planes.coordinates, window_coordinates),
                            ] {
                                bindings.set(&self.unallocating(), port, plane).map_err(SubmitError::from)?;
                            }
                            for (port, control) in [
                                (&win_tables.visible, read(window_read)),
                                (&win_tables.destinations, LaunchControl::Destinations { read: window_read }),
                            ] {
                                bindings.set(&self.unallocating(), port, controls.bound(control)?).map_err(SubmitError::from)?;
                            }
                        }
                        (None, None, None) => {}
                        _ => return Err(invalid("a selected read's window ports disagree with its state")),
                    }
                    let index_tables = tables.index.iter().flat_map(|index| {
                        [
                            Some((&index.block_visible, read(block_read))),
                            Some((&index.complete, LaunchControl::Complete { read: block_read })),
                            index
                                .units
                                .as_ref()
                                .map(|units| (units, LaunchControl::Units { read: block_read })),
                        ]
                        .into_iter()
                        .flatten()
                    });
                    for (port, control) in std::iter::once((
                        &tables.block_destinations,
                        LaunchControl::Destinations { read: block_read },
                    ))
                    .chain(index_tables)
                    {
                        bindings.set(&self.unallocating(), port, controls.bound(control)?).map_err(SubmitError::from)?;
                    }
                }
                let (read, history) = state.history(LayerRef::Target(index as u32))?;
                if history.len() != ports.len() {
                    return Err(invalid(
                        "the layer's history planes disagree with its attention entry",
                    ));
                }
                for (port, plane) in ports.iter().zip(history) {
                    bindings.set(&self.unallocating(), port, plane).map_err(SubmitError::from)?;
                }
                // A listing class sealed for more segments than the
                // launch has reads its spans padded.
                let spans = match block_segments == segments {
                    true => LaunchControl::Visible { read },
                    false => LaunchControl::Padded { read },
                };
                for (port, control) in [
                    (coordinates, LaunchControl::Coordinates),
                    (visible, spans),
                    (fresh, LaunchControl::Fresh { read }),
                    (destinations, LaunchControl::Destinations { read }),
                ] {
                    bindings.set(&self.unallocating(), port, controls.bound(control)?).map_err(SubmitError::from)?;
                }
                match (history_tiles, &listed_tiles) {
                    (Some(tiles), Some((_, bytes))) => {
                        active.write_input(&tiles.port, bytes).map_err(SubmitError::from)?
                    }
                    (None, None) => {}
                    _ => {
                        return Err(invalid(
                            "the block's graph class and its history tile list disagree",
                        ));
                    }
                }
            }
            if let Some(BankPorts { components, controls: recurrent }) = &graph.state.bank {
                let arenas = state.recurrent_arenas()?;
                for (offset, port) in components.iter().enumerate() {
                    bindings
                        .set(
                            &self.unallocating(),
                            port,
                            arenas
                                .get(run.recurrent_component + offset)
                                .ok_or_else(|| invalid("recurrent bank arena is absent"))?,
                        )
                        .map_err(SubmitError::from)?;
                }
                for (port, control) in [
                    (&recurrent.segments, LaunchControl::Segments),
                    (&recurrent.stop, LaunchControl::Stop),
                    (&recurrent.previous_bank, LaunchControl::PreviousBank),
                    (&recurrent.previous_tape, LaunchControl::PreviousTape),
                    (&recurrent.following_bank, LaunchControl::FollowingBank),
                ] {
                    bindings.set(&self.unallocating(), port, controls.bound(control)?).map_err(SubmitError::from)?;
                }
            }
            // A sampled step times each block whose routed layer streams.
            let sampled = bank.is_some_and(|bank| bank.samples(graph));
            let mut reserved_unified = reserved_unified;
            let (next, spans) = rotation.run_free(&graph.plan, |outputs| {
                let ready = active.attach(bindings, outputs).map_err(SubmitError::from)?;
                submitter.enqueue_as_with_unified(ready, sampled, reserved_unified.take(), |outputs, parks| {
                    bank.map_or(Ok(()), |bank| bank.register_parks(graph, index, outputs, parks).map_err(invalid))
                })
            })?;
            submitter.flush_if_due()?;
            if let (Some(bank), Some(spans)) = (bank, spans) {
                bank.block_sampled(graph, index, spans).map_err(invalid)?;
            }
            if let Some(bank) = &graph.state.bank {
                run.recurrent_component += bank.components.len();
            }
            let outputs = rotation.outputs(next);
            let residual = graph
                .residual
                .as_ref()
                .map(|edge| outputs.exported(edge).ok_or_else(|| invalid("target residual was not exported")))
                .transpose()?;
            let hidden = graph
                .output
                .as_ref()
                .try_map(|output| {
                    outputs
                        .exported(output)
                        .ok_or_else(|| invalid("target block output was not exported"))
                })?;
            run.residual = residual;
            run.hidden = hidden;
            run.carried = carried;
            rotation.recycle(std::mem::replace(&mut run.output, next))?;
            if let Some(started) = block_started {
                let kind = graph.state.kind();
                eprintln!(
                    "target block {index} {kind} rows {rows} lists {} history tiles {:.3}s",
                    listed_tiles.as_ref().map_or(0, |(tiles, _)| *tiles),
                    started.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    }

    /// Queue a step's readout and boundary capture once every block is
    /// queued, and return its readout and commit span.
    fn finish_run(
        &self,
        mut run: TargetRun<'_>,
        rotation: &mut OutputRotation<'_>,
        submitter: &mut StepSubmitter,
    ) -> Result<(Option<TargetReadoutGraphResult>, CommitSpan), SubmitError> {
        let result = self.graph_readout(&mut run, submitter)?;
        let TargetRun {
            launch: RunLaunch { batch, state, .. },
            output,
            residual,
            hidden,
            first_commit,
            stored_steps,
            ..
        } = run;
        debug_assert!(
            stored_steps.is_empty(),
            "pre-queued stored-table steps were not all consumed by run_stage"
        );
        if let Some(boundary) = state.0.boundary() {
            let features = &result
                .as_ref()
                .ok_or_else(|| invalid("boundary capture has no features"))?
                .features;
            let row = batch.actual_rows - 1;
            let source = features
                .tensor()
                .slice_leading(row as u64, row as u64 + 1)
                .map_err(SubmitError::from)?;
            let destination = boundary
                .allocation()
                .tensor()
                .map_err(|error| SubmitError::execution(error.to_string()))?;
            let copy = self.boundary_copy()?;
            let mut bindings = copy.plan.bindings();
            bindings.set(&self.unallocating(), &copy.source, &source).map_err(SubmitError::from)?;
            bindings
                .set(&self.unallocating(), &copy.destination, destination)
                .map_err(SubmitError::from)?;
            let mut slot = copy.plan.new_slot(&self.unallocating()).map_err(SubmitError::from)?;
            let ready = slot
                .attach(bindings, copy.plan.new_outputs(&self.unallocating()).map_err(SubmitError::from)?)
                .map_err(SubmitError::from)?;
            submitter.queue(ready, |_, _| {})?;
        }
        let last_commit = Instant::now();
        // Every consumer of the final hidden rows is queued, so its output
        // slot returns to the rotation; the device queue orders any reuse.
        drop(hidden);
        drop(residual);
        rotation.recycle(output)?;
        Ok((
            result,
            CommitSpan {
                first: first_commit,
                last: last_commit,
            },
        ))
    }
}

/// The batch rows a step's blocks run over: `rows` rows (a row class) from
/// batch row `first`. Every block before the stateless tail runs the whole
/// batch; the tail runs the smallest window that holds the rows the readout
/// consumes. A row's computation in a block reads only its own hidden,
/// per-layer and control rows and the history, so a window's rows compute
/// what they would in the whole batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowWindow {
    first: u64,
    rows: u64,
}

impl RowWindow {
    fn whole(rows: u64) -> Self {
        Self { first: 0, rows }
    }

    /// The window of the row class covering `out_rows` within a batch of
    /// `rows` rows, placed at their first row unless that would pass the
    /// batch's end. `None` when no row is consumed.
    fn consumed(out_rows: &[i32], rows: u64) -> Result<Option<Self>, SubmitError> {
        let row = |row: &i32| {
            u64::try_from(*row)
                .ok()
                .filter(|row| *row < rows)
                .ok_or_else(|| invalid("readout row lies outside the batch"))
        };
        let rows_read = out_rows.iter().map(row).collect::<Result<Vec<_>, _>>()?;
        let (Some(&first), Some(&last)) = (rows_read.iter().min(), rows_read.iter().max()) else {
            return Ok(None);
        };
        let class = magnitude_batching::row_class((last - first + 1) as usize)
            .ok_or_else(|| invalid("consumed rows have no row class"))? as u64;
        Ok(Some(Self {
            first: first.min(rows - class),
            rows: class,
        }))
    }

    /// The window's rows of a tensor over the batch rows.
    fn slice(self, rows: &Tensor) -> Result<Tensor, SubmitError> {
        rows.slice_leading(self.first, self.first + self.rows)
            .map_err(SubmitError::from)
    }

    /// Batch row `row` as a row of the window.
    fn row(self, row: i32) -> Result<i32, SubmitError> {
        u64::try_from(row)
            .ok()
            .and_then(|row| row.checked_sub(self.first))
            .filter(|row| *row < self.rows)
            .map(|row| row as i32)
            .ok_or_else(|| invalid("readout row lies outside the step's row window"))
    }

    /// The window's rows of a per-row host table over `batch_rows` rows.
    fn rows_of(self, table: &[u8], batch_rows: u64) -> Vec<u8> {
        let stride = table.len() / batch_rows as usize;
        table[self.first as usize * stride..(self.first + self.rows) as usize * stride].to_vec()
    }
}

/// A launch's per-step controls: what the host reads of them to class its
/// blocks, and their one upload, which every block graph of the launch
/// binds (`ControlSource::Bound`).
struct GraphControls {
    /// One control set per history read, in read order: an attention block
    /// reads its own read's.
    histories: Vec<HistoryControls>,
    /// Each control's view of the launch's upload, in upload order
    /// (`LaunchControlLayout::controls`).
    launch: Vec<(LaunchControl, Tensor)>,
}

/// What the host reads of one history read's controls: its rows' visible
/// spans and destinations (`history_tile_bytes`, `selection_scores`).
struct HistoryControls {
    visible: Vec<u8>,
    destinations: Vec<u8>,
}

impl GraphControls {
    /// Keep the per-row controls of `window`'s rows, of controls over
    /// `batch_rows` rows. The per-slot recurrent controls stay whole: only
    /// attention blocks run a window (`stateless_tail`).
    fn window(&mut self, batch_rows: u64, window: RowWindow) -> Result<(), SubmitError> {
        for history in &mut self.histories {
            history.visible = window.rows_of(&history.visible, batch_rows);
            history.destinations = window.rows_of(&history.destinations, batch_rows);
        }
        for (control, view) in &mut self.launch {
            if control.per_row() {
                *view = window.slice(view)?;
            }
        }
        Ok(())
    }

    /// The launch's view of `control`.
    fn bound(&self, control: LaunchControl) -> Result<&Tensor, SubmitError> {
        self.launch
            .iter()
            .find(|(of, _)| *of == control)
            .map(|(_, view)| view)
            .ok_or_else(|| invalid(format!("the launch's upload has no {control:?}")))
    }

    /// The controls of `batch`, uploaded once into an idle region of the
    /// launch's graph workspace `slot` as `layout` places them.
    fn new(
        batch: &TargetBatchUpload<'_>,
        media_rows: &[std::ops::Range<usize>],
        layout: &LaunchControlLayout,
        slot: &mut seismic::NativeGraphFamilySlot,
    ) -> Result<Self, SubmitError> {
        let rows = batch.class.rows();
        let segments = batch.class.segments();
        let slots = batch
            .segments
            .len()
            .checked_sub(1)
            .ok_or_else(|| invalid("batch has no terminal segment row"))?;
        if !slots.is_power_of_two()
            || batch.actual_slots > slots
            || batch.actual_rows > rows
            || batch.tokens.len() != rows
            || batch.coordinates.len() != rows
            || batch.histories.iter().any(|history| {
                history.visible.len() != rows
                    || history.fresh.len() != rows
                    || history.destinations.len() != rows
                    || history
                        .visible
                        .iter()
                        .any(|ranges| ranges.len() != segments)
            })
        {
            return Err(invalid(
                "validated batch does not match exact graph row, segment, and slot classes",
            ));
        }
        let histories = batch
            .histories
            .iter()
            .map(|history| HistoryControls {
                visible: history
                    .visible
                    .iter()
                    .flatten()
                    .flatten()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                destinations: i32_bytes(&history.destinations),
            })
            .collect::<Vec<_>>();
        let pairs = |pairs: &[[i32; 2]]| i32_bytes(pairs.as_flattened());
        let (rows, segments, class_slots) = (rows as u64, segments as u64, slots as u64);
        let controls = layout.controls(rows, segments, class_slots);
        let read = |read: usize| {
            batch
                .histories
                .get(read)
                .zip(histories.get(read))
                .ok_or_else(|| invalid("the batch lacks a history read its layout places"))
        };
        let uploaded = {
            let mut completed: Vec<Option<Vec<i32>>> = vec![None; batch.histories.len()];
            let bytes = controls
                .iter()
                .map(|(control, extents)| {
                    let mut complete_at = |at: usize| -> Result<usize, SubmitError> {
                        let history = batch.histories.get(at).ok_or_else(|| {
                            invalid("the batch lacks a history read its layout places")
                        })?;
                        if completed[at].is_none() {
                            completed[at] = Some(complete(&history.visible));
                        }
                        Ok(at)
                    };
                    Ok(match *control {
                        LaunchControl::Coordinates => {
                            Cow::Owned(i32_bytes(batch.coordinates.as_flattened()))
                        }
                        LaunchControl::MediaMask => {
                            let mask = (0..rows)
                                .map(|row| {
                                    let row = row as usize;
                                    i32::from(media_rows.iter().any(|r| r.contains(&row)))
                                })
                                .collect::<Vec<_>>();
                            Cow::Owned(i32_bytes(&mask))
                        }
                        LaunchControl::Visible { read: at } => {
                            Cow::Borrowed(read(at)?.1.visible.as_slice())
                        }
                        LaunchControl::Padded { read: at } => {
                            Cow::Owned(padded_spans(&read(at)?.1.visible, segments, extents[1]))
                        }
                        LaunchControl::Fresh { read: at } => {
                            Cow::Owned(pairs(&read(at)?.0.fresh))
                        }
                        LaunchControl::Destinations { read: at } => {
                            Cow::Borrowed(read(at)?.1.destinations.as_slice())
                        }
                        // The rows a row's visible spans list in a Block read are
                        // its complete groups, and its unit list `[0, c)`.
                        LaunchControl::Complete { read: at } => {
                            let at = complete_at(at)?;
                            Cow::Owned(i32_bytes(completed[at].as_deref().unwrap()))
                        }
                        LaunchControl::Units { read: at } => {
                            let at = complete_at(at)?;
                            Cow::Owned(
                                completed[at]
                                    .as_deref()
                                    .unwrap()
                                    .iter()
                                    .flat_map(|&complete| [0i32, complete])
                                    .flat_map(i32::to_le_bytes)
                                    .collect(),
                            )
                        }
                        LaunchControl::Segments => Cow::Owned(pairs(&batch.segments[..=slots])),
                        LaunchControl::Stop => Cow::Owned(i32_bytes(&batch.stop[..slots])),
                        LaunchControl::PreviousBank => Cow::Owned(i32_bytes(&batch.bank[..slots])),
                        LaunchControl::PreviousTape => {
                            Cow::Owned(i32_bytes(&batch.previous_tape[..slots]))
                        }
                        LaunchControl::FollowingBank => {
                            Cow::Owned(i32_bytes(&batch.following_bank[..slots]))
                        }
                    })
                })
                .collect::<Result<Vec<_>, SubmitError>>()?;
            let tensors = controls
                .iter()
                .zip(&bytes)
                .map(|((_, extents), bytes)| (Element::i32(), extents.as_slice(), bytes.as_ref()))
                .collect::<Vec<_>>();
            slot.upload(&tensors).map_err(SubmitError::from)?
        };
        let launch = controls
            .into_iter()
            .map(|(control, _)| control)
            .zip(uploaded)
            .collect();
        Ok(Self { histories, launch })
    }
}

impl TargetProgram for NativeTargetProgram {
    type Submission = DeviceSubmission<TargetLaunchCore, TargetLaunchWorkspace, TargetOutput>;

    /// The device queue completes command sequences in order, so each
    /// launch ends its own sequences after its readout and completes with
    /// them.
    fn submit(
        &mut self,
        chain: Chain<ValidatedTargetLaunch>,
        mut spare: TargetGraphOutputLease,
        pressure: &dyn Fn() -> Option<crate::domain::RunningPressure>,
    ) -> Result<Chain<Self::Submission>, super::ChainRefusal> {
        Ok(self.queue_chain(chain, &mut spare, pressure)?.map(|(launch, queued)| {
            let (core, workspace) = launch.into_submission_parts();
            let boundary = core.boundary().cloned();
            DeviceSubmission::new(
                self.waiter.completion(queued.completions),
                core,
                workspace,
                TargetOutput {
                    boundary,
                    readout: queued.readout,
                    commits: queued.commits,
                    landed_reads: queued.landed_reads,
                    stored_reads: queued.stored_reads,
                    expert_step: queued.expert_step,
                    retained: queued.retained,
                    decode_reactor_banks: queued.decode_reactor_banks,
                    prompt_routes: queued.prompt_routes,
                    cold_prep: queued.cold_prep,
                },
            )
        }))
    }
}

/// A decode launch's batch rows ([`ExpertStep::decoding`]), each at its
/// position (`positions`) and of the request of its slot (`requests`, per
/// slot), by the operation's counts. A slot's rows run in order: its
/// committed rows (`stop`, per slot) are exact rows, then its acceptable
/// rows, or else its front rows (`front`, per row), which trail them. A row
/// past the committed ones is an ahead row: its index among the slot's ahead
/// rows, and the slot's acceptable rows.
fn decode_rows(
    positions: impl Iterator<Item = u64>,
    slots: &[i32],
    front: &[bool],
    stop: &[i32],
    tokens: Option<&[i32]>,
    request: impl Fn(usize) -> crate::operation::RequestId,
) -> Vec<DecodeRow> {
    positions
        .enumerate()
        .map(|(row, position)| {
            let slot = usize::try_from(slots[row]).expect("a row's slot is nonnegative");
            let exact = usize::try_from(stop[slot]).expect("a slot's committed rows are nonnegative");
            let of_slot = || (0..slots.len()).filter(|&other| slots[other] == slots[row]);
            let offset = of_slot().take_while(|&other| other < row).count();
            let ahead = offset.checked_sub(exact).map(|index| {
                let acceptable = of_slot().filter(|&other| !front[other]).count().saturating_sub(exact);
                AheadOf::new(exact, acceptable, index)
            });
            let token = tokens
                .and_then(|tokens| tokens.get(row).copied())
                .and_then(|id| u32::try_from(id).ok())
                .map(crate::operation::TokenId);
            DecodeRow { position, request: request(slot), ahead, token }
        })
        .collect()
}

#[cfg(test)]
mod decode_rows_tests {
    use super::{AheadOf, DecodeRow, decode_rows};
    use crate::operation::RequestId;

    fn rows(slots: &[i32], front: &[bool], stop: &[i32]) -> Vec<Option<AheadOf>> {
        let requests = [RequestId(10), RequestId(11)];
        let decoded = decode_rows((0..slots.len() as u64).map(|row| 100 + row), slots, front, stop, None, |slot| requests[slot]);
        assert!(decoded.iter().enumerate().all(|(row, decoded)| decoded.position == 100 + row as u64 && decoded.request == requests[slots[row] as usize]));
        decoded.into_iter().map(|DecodeRow { ahead, .. }| ahead).collect()
    }

    /// Plain decode and a prompt chunk have no ahead row.
    #[test]
    fn exact_rows_are_no_ahead_rows() {
        assert_eq!(rows(&[0], &[false], &[1]), [None]);
        assert_eq!(rows(&[0, 0, 0], &[false; 3], &[3]), [None; 3]);
    }

    /// An exact row beside a front row: the front row is the first guessed
    /// row, exact one pass on.
    #[test]
    fn a_two_row_passs_front_row_is_its_first_guess() {
        let front = AheadOf::new(1, 0, 0);
        assert_eq!(rows(&[0, 0], &[false, true], &[1]), [None, Some(front)]);
        assert!(front.front() && front.exact_in() == 1 && front.guessed().get() == 1);
    }

    /// An exact row before three front rows: front row `d` is the `d`-th
    /// guessed row, exact `d` passes on.
    #[test]
    fn a_front_passs_rows_are_exact_their_depth_passes_on() {
        let rows = rows(&[0, 0, 0, 0], &[false, true, true, true], &[1]);
        assert_eq!(rows, [None, Some(AheadOf::new(1, 0, 0)), Some(AheadOf::new(1, 0, 1)), Some(AheadOf::new(1, 0, 2))]);
        let ahead = rows.iter().flatten().map(|ahead| (ahead.front(), ahead.exact_in(), ahead.guessed().get())).collect::<Vec<_>>();
        assert_eq!(ahead, [(true, 1, 1), (true, 2, 2), (true, 3, 3)]);
    }

    /// A verification of k drafts: acceptable rows, each guessed, exact in
    /// their own pass.
    #[test]
    fn a_verifications_proposals_are_acceptable_guesses() {
        let rows = rows(&[0, 0, 0], &[false; 3], &[1]);
        assert_eq!(rows, [None, Some(AheadOf::new(1, 2, 0)), Some(AheadOf::new(1, 2, 1))]);
        let ahead = rows.iter().flatten().map(|ahead| (ahead.row(), ahead.acceptable(), ahead.guessed().get())).collect::<Vec<_>>();
        assert_eq!(ahead, [(0, 2, 1), (1, 2, 2)]);
        assert!(rows.iter().flatten().all(|ahead| !ahead.front() && ahead.exact_in() == 0));
    }

    /// A hybrid verify pass with trailing front rows behind acceptable rows:
    /// acceptable rows have `exact_in == 0`, trailing front rows have
    /// `exact_in == 1` (exact on the next verify pass once all acceptable
    /// rows + bonus stand).
    #[test]
    fn a_front_row_behind_acceptable_rows_is_exact_next_pass() {
        let out = rows(&[0, 0, 0, 0], &[false, false, true, true], &[1]);
        assert_eq!(
            out,
            [None, Some(AheadOf::new(1, 1, 0)), Some(AheadOf::new(1, 1, 1)), Some(AheadOf::new(1, 1, 2))]
        );
        let ahead = out.iter().flatten().map(|a| (a.front(), a.exact_in(), a.guessed().get())).collect::<Vec<_>>();
        assert_eq!(ahead, [(false, 0, 1), (true, 1, 2), (true, 1, 3)]);
    }

    /// A front row with no exact row before it is no pass's (`Rows`).
    #[test]
    #[should_panic(expected = "follow at least one exact row")]
    fn a_front_row_alone_is_no_pass() {
        rows(&[0], &[true], &[0]);
    }

    /// Slots are counted apart, each with its own request and its own
    /// committed rows.
    #[test]
    fn slots_are_counted_apart() {
        let rows = rows(&[0, 1, 0, 1, 1], &[false, false, true, false, true], &[1, 2]);
        assert_eq!(rows, [None, None, Some(AheadOf::new(1, 0, 0)), None, Some(AheadOf::new(2, 0, 0))]);
    }
}

/// Whether a fill in [`NativeTargetGraph::run_sets`] actually executes on a
/// queue beside compute:
/// - `tier_copy_dma`: producer is `Copies` async DMA on the side/transfer queue
///   (already gated on `tiered && backend.fills_beside_compute() && has_side_queue`).
/// - `OnceStage::Fill` compute graph (`StepSubmitter::fill`): only CUDA has a
///   second compute stream (`NativeQueue::Fill`); Vulkan's side queue runs DMA
///   transfers only, so non-DMA `OnceStage::Fill` graphs share `NativeQueue::Compute`.
fn fill_runs_beside_compute(
    backend: seismic::BackendName,
    has_side_queue: bool,
    tier_copy_dma: bool,
) -> bool {
    tier_copy_dma || (backend == seismic::BackendName::Cuda && has_side_queue)
}

#[cfg(test)]
mod fill_producer_tests {
    use super::fill_runs_beside_compute;
    use seismic::BackendName;

    #[test]
    fn early_fills_gate_on_actual_producer_not_just_side_queue() {
        // Discrete Vulkan with tier_copy_dma -> Copies DMA runs on side_family.
        assert!(fill_runs_beside_compute(BackendName::Vulkan, true, true));
        // Non-DMA Vulkan with a side queue -> OnceStage::Fill runs on Compute,
        // so early fills must NOT be enabled merely because has_side_queue is true.
        assert!(!fill_runs_beside_compute(BackendName::Vulkan, true, false));
        // Single-queue Vulkan -> always shares Compute.
        assert!(!fill_runs_beside_compute(BackendName::Vulkan, false, false));
        // CUDA -> both tier_copy_dma and OnceStage::Fill run on NativeStream::Fill.
        assert!(fill_runs_beside_compute(BackendName::Cuda, true, true));
        assert!(fill_runs_beside_compute(BackendName::Cuda, true, false));
        // Metal / CPU -> always share Compute.
        assert!(!fill_runs_beside_compute(BackendName::Metal, false, false));
        assert!(!fill_runs_beside_compute(BackendName::Cpu, false, false));
    }
}

#[cfg(test)]
mod row_window_tests {
    use super::RowWindow;

    #[test]
    fn an_unread_step_runs_no_tail() {
        assert_eq!(RowWindow::consumed(&[], 512).unwrap(), None);
    }

    #[test]
    fn the_window_is_the_row_class_covering_the_consumed_rows() {
        // A prompt chunk's last row.
        let last = RowWindow::consumed(&[511], 512).unwrap().unwrap();
        assert_eq!(
            last,
            RowWindow {
                first: 511,
                rows: 1
            }
        );
        assert_eq!(last.row(511).unwrap(), 0);
        assert!(last.row(510).is_err());
        // Rows spanning 11 rows take the 16-row class, kept inside the batch.
        let spread = RowWindow::consumed(&[500, 510, 505], 512).unwrap().unwrap();
        assert_eq!(
            spread,
            RowWindow {
                first: 496,
                rows: 16
            }
        );
        assert_eq!(spread.row(510).unwrap(), 14);
        // Rows across the batch keep the whole batch.
        assert_eq!(
            RowWindow::consumed(&[0, 511], 512).unwrap().unwrap(),
            RowWindow::whole(512)
        );
        assert!(RowWindow::consumed(&[512], 512).is_err());
    }

    #[test]
    fn a_window_takes_its_rows_of_a_host_table() {
        let table = (0..8u8).flat_map(|row| [row, row]).collect::<Vec<_>>();
        let window = RowWindow { first: 4, rows: 2 };
        assert_eq!(window.rows_of(&table, 8), vec![4, 4, 5, 5]);
    }

    #[test]
    fn fast_poll_budget_scales_with_measured_layer_wait() {
        assert_eq!(super::StepSubmitter::fast_poll_budget(None), std::time::Duration::ZERO);
        assert_eq!(
            super::StepSubmitter::fast_poll_budget(Some(std::time::Duration::from_micros(80))),
            std::time::Duration::from_micros(40),
        );
        // Heavy prefill (> 1 ms) blocks immediately on hardware event with zero spin.
        assert_eq!(
            super::StepSubmitter::fast_poll_budget(Some(std::time::Duration::from_millis(5))),
            std::time::Duration::ZERO,
        );
    }
}

#[cfg(test)]
mod stored_table_refusal_drain_tests {
    use super::StepSubmitter;
    use crate::planning::DirectoryForm;
    use crate::stored_table::{RowRange, StepRows, StoredSlots, StoredTable};
    use crate::{ResourceKind, SubmitError};
    use magnitude_family_contracts::WeightDescriptor;
    use seismic::{CallError, CompletionOutcome, ExecutionError, RefusalReading};
    use seismic_io::{CachePolicy, Reader};
    use std::sync::Arc;
    use std::time::Duration;

    const ROWS: u64 = 16;
    const WIDTH: u64 = 160;
    const ROW_BYTES: usize = 90;

    fn make_stored_table(tag: &str, slots: u64) -> (std::path::PathBuf, seismic::Device, Arc<StoredTable>) {
        let stored = seismic::Element::named("gguf_iq4_nl").unwrap();
        let resident = seismic::Element::named("iq4g32s@rows16").unwrap();
        let path = std::env::temp_dir().join(format!(
            "magnitude-submitter-drain-{tag}-{}.bin",
            std::process::id()
        ));
        let mut bytes = vec![0u8; 64 + (ROWS as usize) * ROW_BYTES];
        for row in 0..ROWS {
            let raw: Vec<u8> = (0..ROW_BYTES)
                .map(|b| (row as usize * 7 + b * 13) as u8)
                .collect();
            let encoded = resident.repack_source(stored, &[1, WIDTH], raw).unwrap();
            let off = 64 + (row as usize) * ROW_BYTES;
            bytes[off..off + ROW_BYTES].copy_from_slice(&encoded);
        }
        std::fs::write(&path, bytes).unwrap();

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let regions = [seismic::SlabRegion {
            element: resident,
            row_shape: vec![slots, WIDTH],
        }];
        let slab = seismic::SlabLayout::for_regions(1, 1, &regions).unwrap();
        let granule = slab.slab_bytes.next_multiple_of(slab.slab_alignment);
        let entry: Arc<dyn seismic::memory::Entry> =
            Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
        let pool = seismic::Pool::open(
            &seismic::PoolCharges::one(&device.charges_in(seismic::Contract::Shared, entry)),
            seismic::Contract::Shared,
            granule,
            2 * granule,
        )
        .unwrap();
        let table = StoredTable::new(
            &charges,
            &WeightDescriptor::stored("ngram_drain_test", [ROWS, WIDTH]),
            stored,
            resident,
            ROWS,
            WIDTH,
            StoredSlots::Whole {
                pool,
                records: 1,
                record_rows: slots,
            },
            DirectoryForm::Hashed,
            vec![RowRange {
                source: Reader::open(&path, CachePolicy::Uncached).unwrap(),
                first: 64,
                bytes: ROW_BYTES,
            }],
            None,
        )
        .unwrap();
        (path, device, Arc::new(table))
    }

    /// Bug 1 Path A (`#961`/`#954`/`#355`): a mid-submit `has_issue_failure`
    /// `Capacity` refusal whose committed prefix drained cleanly
    /// (`CompletionOutcome::DrainedWithError`) must keep `drained == true`,
    /// must NOT poison `StoredTable`, and must allow an immediate retry.
    #[test]
    fn mid_submit_issue_failure_capacity_keeps_drained_and_allows_retry() {
        let (path, device, table) = make_stored_table("issue-failure-capacity", 4);
        let mut submitter = StepSubmitter::new(&device, None, true);

        // Step 1 was submitted and executed on the GPU.
        let step1 = table.queue(StepRows::Known(vec![vec![0, 1]])).unwrap();
        assert!(step1.gate.wait_signalled(step1.value, Duration::from_secs(5)).unwrap());
        step1.read.reach(step1.value).unwrap();
        submitter.reads.push(super::StoredRead::new(table.clone(), step1.value));

        // Step 2 was queued into the sequence that hit a mid-submit partial
        // issue failure (`DeviceRefused` after its committed prefix drained).
        let step2 = table.queue(StepRows::Known(vec![vec![2, 3]])).unwrap();
        submitter.reads(table.clone(), step2.value);

        let refusal = CallError::Execution(ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Host,
        });
        let err = submitter
            .record_wait_outcome(CompletionOutcome::DrainedWithError(refusal), false)
            .expect_err("DrainedWithError must return Err");
        assert!(!submitter.wait_failed, "drained capacity refusal must not set wait_failed");
        assert!(
            matches!(err, SubmitError::Capacity(ref c) if c.resource == ResourceKind::DeviceMemory),
            "unified memory refusal must normalize to DeviceMemory, got {err:?}"
        );

        let final_err = submitter.finalize_refusal(err, false, [CompletionOutcome::Completed]);
        assert!(
            !final_err.to_string().contains("HostStaging"),
            "unified memory refusal must never label HostStaging: {final_err}"
        );
        assert!(
            step2.read.reached(step2.value).unwrap(),
            "unsubmitted read must be cleanly abandoned on the read timeline"
        );

        // Immediate retry after memory relief must succeed without hitting an
        // aborted StoredTable!
        let retry = table
            .queue(StepRows::Known(vec![vec![4, 5, 6, 7]]))
            .expect("StoredTable must NOT be poisoned after drained capacity refusal");
        assert!(retry.gate.wait_signalled(retry.value, Duration::from_secs(5)).unwrap());
        retry.read.reach(retry.value).unwrap();

        drop(table);
        let _ = std::fs::remove_file(path);
    }

    /// Bug 1 Path B (`#961`/`#954`/`#355`): Vulkan `transient_refusals`
    /// `Device::wait` drains all prior GPU work and then returns
    /// `DeviceRefused` (`CompletionOutcome::DrainedWithError`). Even when a
    /// previously flushed read in `self.reads` never executed on the GPU,
    /// `finalize_refusal` must treat the device as drained, cleanly advance
    /// both `reads` and `pending_reads` via `abandon`, and NOT poison
    /// `StoredTable`.
    #[test]
    fn vulkan_transient_refusal_on_remaining_completion_keeps_drained_and_allows_retry() {
        let (path, device, table) = make_stored_table("vulkan-transient-refusal", 4);
        let mut submitter = StepSubmitter::new(&device, None, true);

        // Step 1 was moved into `self.reads` by `finish_flush()`, then held
        // behind a Vulkan gate and dropped by `record_transient_refusal`
        // (so the GPU never signaled `step1.read`).
        let step1 = table.queue(StepRows::Known(vec![vec![0, 1]])).unwrap();
        submitter.reads.push(super::StoredRead::new(table.clone(), step1.value));

        // Step 2 is still in `pending_reads`.
        let step2 = table.queue(StepRows::Known(vec![vec![2, 3]])).unwrap();
        submitter.reads(table.clone(), step2.value);

        let refusal = ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::HeapReserve {
                heap: 0,
                budget: 32 << 30,
                usage: (32 << 30) - (128 << 20),
                reserve: 128 << 20,
            },
        };
        let submit_err = SubmitError::from_execution(refusal.clone());
        let final_err = submitter.finalize_refusal(
            submit_err,
            false,
            [CompletionOutcome::DrainedWithError(CallError::Execution(refusal))],
        );
        assert!(
            matches!(final_err, SubmitError::Capacity(ref c) if c.resource == ResourceKind::DeviceMemory),
            "unified memory HeapReserve refusal must normalize to DeviceMemory, got {final_err:?}"
        );
        assert!(
            !final_err.to_string().contains("HostStaging"),
            "unified memory refusal must never label HostStaging: {final_err}"
        );
        assert!(step1.read.reached(step1.value).unwrap());
        assert!(step2.read.reached(step2.value).unwrap());

        // Subsequent retry needing all 4 slots succeeds immediately without
        // wedging or hitting an aborted table.
        let retry = table
            .queue(StepRows::Known(vec![vec![4, 5, 6, 7]]))
            .expect("StoredTable must remain healthy after drained Vulkan transient refusal");
        assert!(retry.gate.wait_signalled(retry.value, Duration::from_secs(5)).unwrap());
        retry.read.reach(retry.value).unwrap();

        drop(table);
        let _ = std::fs::remove_file(path);
    }

    /// Correctness invariant: genuine drain failures (`CallError::Unfenced` or
    /// `ExecutionError::DeviceLost` -> `CompletionOutcome::Undrained`) MUST
    /// still `abort()` `StoredTable`, and unified-memory (`!split_host`) abort
    /// diagnostics must still normalize `HostStaging` -> `DeviceMemory`.
    #[test]
    fn genuine_drain_failure_unfenced_and_device_lost_still_abort_stored_table() {
        // Case 1: `record_wait_outcome` observes `CallError::Unfenced`.
        {
            let (path, device, table) = make_stored_table("genuine-unfenced", 4);
            let mut submitter = StepSubmitter::new(&device, None, true);
            let step1 = table.queue(StepRows::Known(vec![vec![0, 1]])).unwrap();
            submitter.reads.push(super::StoredRead::new(table.clone(), step1.value));

            let unfenced = CallError::Unfenced {
                issue: Box::new(CallError::Execution(ExecutionError::DeviceRefused {
                    required: 0,
                    reading: RefusalReading::Host,
                })),
                fence: ExecutionError::SubmissionFailed("fence timed out".into()),
            };
            let err = submitter
                .record_wait_outcome(CompletionOutcome::Undrained(unfenced), false)
                .expect_err("Unfenced must fail");
            assert!(submitter.wait_failed, "Undrained wait must set wait_failed");
            let _ = submitter.finalize_refusal(err, false, []);

            let queued_err = table
                .queue(StepRows::Known(vec![vec![2]]))
                .err()
                .expect("Unfenced drain failure MUST abort StoredTable");
            assert!(
                queued_err.contains("the stored table was aborted"),
                "unexpected error: {queued_err}"
            );

            drop(table);
            let _ = std::fs::remove_file(path);
        }

        // Case 2: remaining completion observes `DeviceLost` (`Undrained`),
        // with a unified-memory `Host` capacity trigger error -> must abort
        // StoredTable AND normalize abort reason away from `HostStaging`.
        {
            let (path, device, table) = make_stored_table("genuine-device-lost", 4);
            let mut submitter = StepSubmitter::new(&device, None, true);
            let step1 = table.queue(StepRows::Known(vec![vec![0, 1]])).unwrap();
            submitter.reads(table.clone(), step1.value);

            let trigger = SubmitError::from_execution(ExecutionError::DeviceRefused {
                required: 0,
                reading: RefusalReading::Host,
            });
            let lost = CallError::Execution(ExecutionError::DeviceLost("GPU hung".into()));
            let _ = submitter.finalize_refusal(
                trigger,
                false,
                [CompletionOutcome::Undrained(lost)],
            );

            let queued_err = table
                .queue(StepRows::Known(vec![vec![2]]))
                .err()
                .expect("DeviceLost during drain MUST abort StoredTable");
            assert!(
                queued_err.contains("the stored table was aborted"),
                "unexpected error: {queued_err}"
            );
            assert!(
                !queued_err.contains("HostStaging"),
                "unified-memory abort reason must never burn HostStaging: {queued_err}"
            );
            assert!(
                queued_err.contains("DeviceMemory"),
                "unified-memory abort reason must label DeviceMemory: {queued_err}"
            );

            drop(table);
            let _ = std::fs::remove_file(path);
        }
    }

    /// Reproduces a mid-submit `SubmitError::Capacity` during
    /// `StepSubmitter::flush_if_due()` while rotating a 2-slot floor
    /// `TargetGraphPool` (`OutputRotation`). Verifies that neither slot leaks
    /// (`pool.available_output() == 2`) and a subsequent target-only retry
    /// acquires both floor slots and completes cleanly.
    #[test]
    fn mid_submit_flush_capacity_refusal_preserves_floor_output_slots_for_retry() {
        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
            .expect("CPU backend opens");
        let implementation = magnitude_kernels::selection_notice::native_implementation(&device)
            .expect("selection_notice implementation")
            .expect("CPU supports selection_notice");
        let copy = magnitude_kernels::selection_notice::native_for_device(
            &device,
            &implementation
                .default_specialization(&seismic::NativeSpecialization::new())
                .expect("default specialization"),
        )
        .expect("selection_notice compiles");
        let mut graph = device.native_graph();
        let src_port = graph.port(seismic::Element::i32(), &[2, 2]).expect("src port");
        let mut dst = graph
            .local_for(&copy, "notice", &[("M", 2)])
            .expect("dst local");
        graph
            .enqueue(
                &copy,
                magnitude_kernels::selection_notice::WorkflowArgs {
                    selection: src_port.tensor().into(),
                    notice: dst.tensor_mut().into(),
                },
            )
            .expect("enqueue");
        graph.export(dst.tensor()).expect("export");
        let plan = graph.seal().expect("seal");
        let family = seismic::NativeGraphFamily::new(&[plan.clone()], 0).expect("family");
        let charges = seismic::Charges::tally(&device);
        let arena = seismic::NativeExecutionArena::new(&charges, family.workspace_bytes().max(1))
            .expect("arena");
        let charge = crate::NativeGraphCharge {
            activations: 1,
            output_slots: 2,
            workspace_bytes: family.workspace_bytes(),
            sync_bytes: family.sync_bytes(),
            output_bytes: family.output_bytes(),
            upload_regions: crate::planning::serial_upload_regions(family.upload_bytes()),
            mirrors_upload: family.mirrors_upload(),
            committed_bytes: 0,
            graphs: family.graphs(),
        };
        let pool = crate::TargetGraphPool::new(
            crate::ResourceDomainId::new("test-target").expect("domain"),
            &family,
            &charge,
            &arena,
            &charges,
            crate::resources::Outputs::Host,
            2,
        )
        .expect("floor pool");
        assert_eq!(pool.available_output(), 2);

        let src_tensor = seismic::Tensor::zeros(
            &charges,
            seismic::Element::i32(),
            &[2, 2],
        )
        .expect("src tensor");

        // Attempt 1: acquire both floor slots (slot 0 + spare), rotate entry ->
        // block, and inject `SubmitError::Capacity` on the flush triggered by
        // `flush_if_due()`.
        {
            let mut workspace = pool.acquire_workspace().expect("workspace");
            let mut slot0 = pool.acquire_output().expect("slot 0");
            let mut spare = pool.acquire_output().expect("spare");
            assert_eq!(pool.available_output(), 0);

            let mut submitter = StepSubmitter::new(&device, None, true);
            let mut rotation = super::OutputRotation::new(vec![&mut slot0], &mut spare);

            // Entry queues into slot 0 (schedule limit starts at 1, so flush
            // triggers on flush_if_due after entry; let entry succeed first).
            let mut active = workspace.slot_mut().activate(&plan).expect("activate ws");
            let mut bindings = plan.bindings();
            bindings.set(&charges, &src_port, &src_tensor).expect("bind");
            let entry_at = rotation
                .entry(0, &plan, |outputs| {
                    let ready = active.attach(bindings, outputs).map_err(SubmitError::from)?;
                    submitter.enqueue(ready, |_, _| {})
                })
                .expect("entry enqueues");
            submitter.flush_if_due().expect("entry flushes");

            // Now inject a mid-submit `SubmitError::Capacity` on the next flush
            // while rotating into the free slot (spare) — the exact path that
            // previously leaked a floor slot forever!
            submitter.fail_next_flush = Some(SubmitError::from_execution(
                ExecutionError::DeviceRefused {
                    required: 0,
                    reading: RefusalReading::Host,
                },
            ));
            let err = (|| -> Result<(), SubmitError> {
                for _ in 0..submitter.schedule.limit() {
                    let mut active = workspace.slot_mut().activate(&plan).map_err(SubmitError::from)?;
                    let mut bindings = plan.bindings();
                    bindings
                        .set(&charges, &src_port, &src_tensor)
                        .map_err(SubmitError::from)?;
                    let (next, _) = rotation.run_free(&plan, |outputs| {
                        let ready = active.attach(bindings, outputs).map_err(SubmitError::from)?;
                        submitter.enqueue_as_with_unified(ready, false, None, |_, _| Ok(()))
                    })?;
                    submitter.flush_if_due()?;
                    rotation.recycle(next)?;
                }
                Ok(())
            })()
            .expect_err("injected capacity refusal must propagate");
            assert!(
                matches!(err, SubmitError::Capacity(_)),
                "expected SubmitError::Capacity, got {err:?}"
            );
            let _ = entry_at;
        }
        assert_eq!(
            pool.available_output(),
            2,
            "mid-submit SubmitError::Capacity must leave all floor output slots available"
        );

        // Attempt 2: immediate target-only retry acquiring both floor slots must
        // succeed and return both slots cleanly.
        {
            let mut workspace = pool.acquire_workspace().expect("workspace retry");
            let mut slot0 = pool.acquire_output().expect("slot 0 retry");
            let mut spare = pool.acquire_output().expect("spare retry");
            assert_eq!(pool.available_output(), 0);

            let mut submitter = StepSubmitter::new(&device, None, true);
            let mut rotation = super::OutputRotation::new(vec![&mut slot0], &mut spare);

            let mut active = workspace.slot_mut().activate(&plan).expect("activate ws retry");
            let mut bindings = plan.bindings();
            bindings.set(&charges, &src_port, &src_tensor).expect("bind retry");
            let at = rotation
                .entry(0, &plan, |outputs| {
                    let ready = active.attach(bindings, outputs).map_err(SubmitError::from)?;
                    submitter.enqueue(ready, |_, _| {})
                })
                .expect("retry entry enqueues");
            submitter.flush_if_due().expect("retry entry flushes");
            assert!(rotation.outputs(at).exported(&dst.tensor()).is_some());
            for (_, completion) in submitter.completions.drain(..) {
                completion.wait().expect("retry completion succeeds");
            }
        }
        assert_eq!(
            pool.available_output(),
            2,
            "retry must return all floor output slots cleanly"
        );
    }

    /// Reproduces a mid-prefill `vkBeginCommandBuffer (secondary)` OOM
    /// (`ExecutionError::DeviceRefused` -> `SubmitError::Capacity`) during
    /// `StepSubmitter::flush()` after earlier layers' parks were committed and
    /// the current batch queued new scratch-round parks: verifies that
    /// uncommitted parks never leak into `Parks`, flush refusal unwinds the
    /// failed batch's parks immediately while preserving earlier committed
    /// parks for drain, and `finalize_refusal` keeps retryable `Capacity` on
    /// clean drains while escalating to `DeviceLost` if a drained completion
    /// observed device loss.
    #[test]
    fn mid_prefill_flush_capacity_refusal_unwinds_queued_parks_and_propagates_retryable_capacity() {
        use crate::experts::{ParkKind, ParkSite, Parks};

        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
            .expect("CPU backend opens");
        let charges = seismic::Charges::tally(&device);
        let parks = Parks::for_test(&device);

        let implementation = magnitude_kernels::selection_notice::native_implementation(&device)
            .expect("selection_notice implementation")
            .expect("CPU supports selection_notice");
        let copy = magnitude_kernels::selection_notice::native_for_device(
            &device,
            &implementation
                .default_specialization(&seismic::NativeSpecialization::new())
                .expect("default specialization"),
        )
        .expect("selection_notice compiles");
        let mut graph = device.native_graph();
        let src_port = graph.port(seismic::Element::i32(), &[2, 2]).expect("src port");
        let mut dst = graph
            .local_for(&copy, "notice", &[("M", 2)])
            .expect("dst local");
        graph
            .enqueue(
                &copy,
                magnitude_kernels::selection_notice::WorkflowArgs {
                    selection: src_port.tensor().into(),
                    notice: dst.tensor_mut().into(),
                },
            )
            .expect("enqueue");
        graph.export(dst.tensor()).expect("export");
        let plan = graph.seal().expect("seal");
        let src_tensor = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[2, 2])
            .expect("src tensor");

        let mut submitter = StepSubmitter::new(&device, None, true);

        // 1. Layer 0 commits cleanly with park values [1, 3].
        let mut slot = plan.new_slot(&charges).expect("slot");
        let mut bindings = plan.bindings();
        bindings.set(&charges, &src_port, &src_tensor).expect("bind");
        let ready = slot
            .attach(bindings, plan.new_outputs(&charges).expect("outputs"))
            .expect("attach");
        let p = Arc::clone(&parks);
        submitter
            .enqueue(ready, move |_, queued| {
                queued.register(Arc::clone(&p), 1, 2, ParkSite { layer: 0, kind: ParkKind::Round(0) });
                queued.register(p, 3, 2, ParkSite { layer: 0, kind: ParkKind::Round(1) });
            })
            .expect("enqueue layer 0");
        assert!(
            parks.pending_values_for_test().is_empty(),
            "parks must stay deferred in StepSubmitter before flush()"
        );
        submitter.flush().expect("layer 0 flushes cleanly");
        assert_eq!(
            parks.pending_values_for_test(),
            vec![1, 3],
            "committed flush must keep layer 0's parks registered"
        );

        // 2. Layer 1 queues parks [5, 7, 9], then flush() fails with
        //    vkBeginCommandBuffer (secondary) ERROR_OUT_OF_DEVICE_MEMORY.
        let mut slot = plan.new_slot(&charges).expect("slot 2");
        let mut bindings = plan.bindings();
        bindings.set(&charges, &src_port, &src_tensor).expect("bind 2");
        let ready = slot
            .attach(bindings, plan.new_outputs(&charges).expect("outputs 2"))
            .expect("attach 2");
        let p = Arc::clone(&parks);
        submitter
            .enqueue(ready, move |_, queued| {
                queued.register(Arc::clone(&p), 5, 2, ParkSite { layer: 0, kind: ParkKind::Round(0) });
                queued.register(Arc::clone(&p), 7, 2, ParkSite { layer: 0, kind: ParkKind::Round(1) });
                queued.register(p, 9, 2, ParkSite { layer: 0, kind: ParkKind::Round(2) });
            })
            .expect("enqueue layer 1");
        submitter.fail_next_flush = Some(SubmitError::from_execution(
            ExecutionError::DeviceRefused {
                required: 0,
                reading: RefusalReading::HeapBudget {
                    budget: 9_601_863_424,
                    usage: 8_612_888_801,
                },
            },
        ));
        let err = submitter
            .flush()
            .expect_err("injected OOM capacity refusal must propagate");
        assert!(
            matches!(err, SubmitError::Capacity(_)),
            "expected retryable SubmitError::Capacity, got {err:?}"
        );
        assert_eq!(
            parks.pending_values_for_test(),
            vec![1, 3],
            "failed flush must immediately unwind its batch's parks while keeping earlier committed parks intact"
        );

        // 3. finalize_refusal preserves retryable Capacity on clean / DrainedWithError drains.
        let preserved = submitter.finalize_refusal(
            err,
            false,
            [seismic::CompletionOutcome::DrainedWithError(
                seismic::CallError::Execution(ExecutionError::DeviceRefused {
                    required: 0,
                    reading: RefusalReading::Host,
                }),
            )],
        );
        assert!(
            matches!(preserved, SubmitError::Capacity(_)),
            "cleanly drained refusal must remain retryable Capacity, got {preserved:?}"
        );

        // 4. finalize_refusal escalates Capacity to DeviceLost if a drained completion
        //    observed silent-TDR / device loss.
        let submitter_lost = StepSubmitter::new(&device, None, true);
        let escalated = submitter_lost.finalize_refusal(
            SubmitError::from_execution(ExecutionError::DeviceRefused {
                required: 0,
                reading: RefusalReading::Host,
            }),
            false,
            [seismic::CompletionOutcome::Undrained(
                seismic::CallError::Execution(ExecutionError::DeviceLost(
                    "vkGetSemaphoreCounterValue: timeline semaphore counter returned u64::MAX".into(),
                )),
            )],
        );
        assert!(
            escalated.is_device_lost(),
            "Undrained DeviceLost during refusal drain must escalate over Capacity, got {escalated:?}"
        );
    }
}
