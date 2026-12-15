//! Copies between the host's pinned memory and the device's on the device's
//! copy engine, beside its compute (`seismic_runtime::native::transfer`): a
//! stream of their own, never the execution stream nor the context's
//! synchronous-read stream, so a copy waits for no launch and no
//! synchronous host read waits for a copy.
//!
//! A batch is queued in its order: one copy per run, by where its ends lie
//! (`cuMemcpyHtoDAsync` from pinned host memory the device maps,
//! `cuMemcpyDtoHAsync` into it, `cuMemcpyDtoDAsync` within the device's),
//! and per signal a `cuStreamWriteValue32` of its value into its word
//! (device memory a kernel may spin on), then `cuStreamWriteValue32` of the
//! batch's value into the queue's mapped completion word: each write follows
//! every copy queued before it (the default flags fence them), so a
//! signal's word holds its value once the runs before it have landed, and
//! the completion word reaches the batch's once every run of the batch, and
//! of every batch before it, has. The stream runs its batches in the order
//! they were queued, so the completion word's value is the last batch
//! complete.

use crate::buffer::Buffer;
use crate::direct::HostWord;
use crate::driver::Stream;
use crate::executor::{Device, PooledEvent};
use seismic_native_target::errors::ExecutionError;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// One copy of a batch: `bytes` bytes from `source` at `source_offset` to
/// `destination` at `destination_offset`, each pinned host memory the
/// device maps or the device's own, not both host memory.
pub struct TransferRun<'a> {
    pub source: &'a Buffer,
    pub source_offset: u64,
    pub destination: &'a Buffer,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// One step of a batch, in order: a copy, or a signal: the 4-byte word at
/// `offset` of `word` (device memory, or pinned host memory the device
/// maps) set to `value` once every run of the batch before it has landed.
pub enum TransferItem<'a> {
    Run(TransferRun<'a>),
    Signal { word: &'a Buffer, offset: u64, value: u32 },
}

/// Whether a failed [`TransferQueue::copy`] / [`TransferQueue::copy_event`]
/// was refused before any item reached the stream, or failed after queuing
/// began (so earlier items of the batch may already be in flight on the now-
/// faulted stream).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopyError {
    /// Refused before any item was queued on the stream (invalid item,
    /// event-allocation failure, or queue already faulted). No completion
    /// value was consumed and no stream work was issued for this call.
    RefusedBeforeIssue(ExecutionError),
    /// A driver call failed after queuing began; the queue is now faulted
    /// and earlier items of the batch may still be in flight until the stream
    /// drains or the context is lost.
    PossiblyIssued(ExecutionError),
}

impl CopyError {
    pub fn into_execution(self) -> ExecutionError {
        match self {
            Self::RefusedBeforeIssue(error) | Self::PossiblyIssued(error) => error,
        }
    }
}

/// Why a driver before API 11.7 has no transfer queue.
const PREDATES_STREAM_VALUES: &str =
    "the CUDA driver predates driver API 11.7 stream memory operations: no transfer signals its completion";

enum WaitDone {
    /// Cleared once `TransferQueue::done` cyclically reaches `value`.
    Batch(u32),
    /// Cleared once the post-wait stream event completes (`write_word_after_events`).
    Event(PooledEvent),
}

struct PendingWait {
    done: WaitDone,
    _events: Vec<Arc<PooledEvent>>,
}

/// Serialized enqueue and fault state for [`TransferQueue`].
struct QueueState {
    fault: Option<String>,
    /// Latest batch value queued on `stream`.
    queued: u32,
    /// Retained graph/module owners from `launch_on_stream` batches, released
    /// once `done` reaches each entry's queued completion value (or quarantined
    /// if the queue faults or fails to synchronize on drop).
    retained: VecDeque<(u32, Vec<Arc<dyn std::any::Any + Send + Sync>>)>,
    /// Cross-stream `PooledEvent`s waited on via `cuStreamWaitEvent` on this
    /// transfer stream, retained until the waiting batch or event completes so
    /// `EventPool` cannot recycle and re-record them while `cuStreamWaitEvent`
    /// is still pending in `stream`'s GPU queue.
    pending_waits: VecDeque<PendingWait>,
}

/// A device's copy queue and its completion word.
pub struct TransferQueue {
    device: Device,
    stream: Arc<Stream>,
    /// Dropped only once the stream is known to write it no more.
    done: std::mem::ManuallyDrop<HostWord>,
    /// Lock-free mirror of `state.fault.is_some()`, set under `state` before
    /// waking waiters so `wait` and `completed` never block on `state`.
    faulted: AtomicBool,
    /// Serializes `copy` enqueueing (`fault` check, `queue`, `wake_after`, and
    /// fault transition) and records why the queue can complete no batch from
    /// now after a driver call fails mid-enqueue. Never acquired on the
    /// lock-free `wait`/`completed` happy paths.
    state: std::sync::Mutex<QueueState>,
}

// The stream and word are driver objects usable from any thread with their
// context made current, which every call does.
unsafe impl Send for TransferQueue {}
unsafe impl Sync for TransferQueue {}

fn submission(error: crate::driver::DriverError) -> ExecutionError {
    ExecutionError::SubmissionFailed(error.to_string())
}

/// A batch's step as the stream queues it, checked: a copy by the driver
/// call its ends take, or a signal's word and value.
enum Checked {
    Upload { source: *const u8, destination: u64, bytes: usize },
    Download { source: u64, destination: *mut u8, bytes: usize },
    Within { source: u64, destination: u64, bytes: usize },
    Signal { word: u64, value: u32 },
}

impl TransferQueue {
    /// A queue on `device` whose completion word holds 0; refused where the
    /// driver writes no stream memory word (before driver API 11.7).
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Self::with_stream(device, Stream::new(device.context()).map_err(submission)?)
    }

    /// [`Self::new`] backed by a high-priority non-blocking CUDA stream
    /// (`cuStreamCreateWithPriority`) so latency-critical demand H2D copies and
    /// gate signals are neither serialized behind nor starved by background
    /// transfer streams.
    pub fn new_high_priority(device: &Device) -> Result<Self, ExecutionError> {
        Self::with_stream(device, Stream::new_high_priority(device.context()).map_err(submission)?)
    }

    fn with_stream(device: &Device, stream: Arc<Stream>) -> Result<Self, ExecutionError> {
        if !device.context().driver.enqueue.stream_values() {
            return Err(ExecutionError::SubmissionFailed(PREDATES_STREAM_VALUES.into()));
        }
        Ok(Self {
            device: device.clone(),
            stream,
            done: std::mem::ManuallyDrop::new(HostWord::new(device)?),
            faulted: AtomicBool::new(false),
            state: std::sync::Mutex::new(QueueState {
                fault: None,
                queued: 0,
                retained: VecDeque::new(),
                pending_waits: VecDeque::new(),
            }),
        })
    }

    /// Queue `items` in order, then the completion word's raise to `value`
    /// (its low 32 bits, compared cyclically by [`Self::completed`]) once
    /// they and every batch queued before have landed. A batch that is
    /// invalid (a run between host memory or outside its buffers, a signal
    /// outside its buffer or unaligned), or one offered to a faulted queue,
    /// is refused before anything is queued; once queuing begins, a driver
    /// call that fails faults the queue ([`Self::completed`]) and returns
    /// `Err` immediately so callers never observe a successful ticket or an
    /// unrecorded event. The caller keeps every run's bytes untouched until
    /// the batch is complete or the faulted stream has drained.
    pub fn copy(&self, items: &[TransferItem<'_>], value: u32) -> Result<(), CopyError> {
        self.copy_after_events(items, value, &[], false).map(|_| ())
    }

    /// [`Self::copy`], also recording a device-only pooled CUDA [`Event`] on the
    /// transfer stream right after the batch's copies so a compute
    /// [`crate::direct::DirectBatch::follow_event`] can wait on it via
    /// `cuStreamWaitEvent` with zero host round-trip, zero `cuStreamWaitValue32`,
    /// and zero per-batch `cuEventCreate`/`cuEventDestroy_v2`.
    pub fn copy_event(&self, items: &[TransferItem<'_>], value: u32) -> Result<Arc<PooledEvent>, CopyError> {
        self.copy_after_events(items, value, &[], true)
            .map(|event| event.expect("copy_after_events with record_event=true returns an event"))
    }

    /// Drain completed entries from `state.pending_waits`; callers drop the
    /// returned vec OUTSIDE `self.state` to avoid nesting `EventPool` locks.
    fn take_completed_waits(&self, state: &mut QueueState) -> Vec<PendingWait> {
        let mut drained = Vec::new();
        let done_word = self.done.load();
        while let Some(front) = state.pending_waits.front() {
            let complete = match &front.done {
                WaitDone::Batch(value) => (done_word.wrapping_sub(*value) as i32) >= 0,
                WaitDone::Event(ev) => ev.query().unwrap_or(false),
            };
            if complete {
                if let Some(item) = state.pending_waits.pop_front() {
                    drained.push(item);
                }
            } else {
                break;
            }
        }
        drained
    }

    /// [`Self::copy`], first ordering the transfer stream after every device
    /// [`PooledEvent`] in `wait_events` via `cuStreamWaitEvent` (e.g., `Compute ->
    /// Transfer` synchronization) and optionally recording a pooled completion
    /// [`PooledEvent`].
    ///
    /// Retains clones of `wait_events` until batch `value` completes on this
    /// transfer stream so `EventPool` cannot recycle and re-record them while
    /// `cuStreamWaitEvent` is still pending.
    pub fn copy_after_events(
        &self,
        items: &[TransferItem<'_>],
        value: u32,
        wait_events: &[Arc<PooledEvent>],
        record_event: bool,
    ) -> Result<Option<Arc<PooledEvent>>, CopyError> {
        let checked = items
            .iter()
            .map(Self::check)
            .collect::<Result<Vec<_>, _>>()
            .map_err(CopyError::RefusedBeforeIssue)?;
        let event = if record_event {
            Some(Arc::new(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)
                    .map_err(CopyError::RefusedBeforeIssue)?,
            ))
        } else {
            None
        };
        let mut faulted_now = false;
        let mut failure = None;
        let drained_waits = {
            let mut state = self.state.lock().expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(CopyError::RefusedBeforeIssue(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                ))));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let wait_result = if wait_events.is_empty() {
                Ok(())
            } else {
                let context = self.device.context();
                context.enter().and_then(|_current| {
                    for ev in wait_events {
                        // SAFETY: both `self.stream` and `ev` belong to `context`
                        // and `ev` was recorded before publishing.
                        let status = unsafe { context.enqueue().stream_wait_event(self.stream.raw(), ev.raw()) };
                        context.driver.check(status, "cuStreamWaitEvent (transfer wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    Ok(())
                })
            };
            let queued = wait_result
                .and_then(|()| self.queue(&checked, value))
                .and_then(|()| {
                    if let Some(ev) = &event {
                        ev.record(&self.stream)?;
                    }
                    Ok(())
                })
                .map_err(submission)
                .and_then(|()| self.stream.flush_submission().map_err(submission));
            if !enqueued_waits.is_empty() {
                state.pending_waits.push_back(PendingWait {
                    done: WaitDone::Batch(value),
                    _events: enqueued_waits,
                });
            }
            match queued {
                Ok(()) => {
                    state.queued = value;
                }
                Err(error) => {
                    state.fault = Some(error.to_string());
                    self.faulted.store(true, Ordering::Release);
                    faulted_now = true;
                    failure = Some(error);
                }
            }
            drained
        };
        drop(drained_waits);
        if faulted_now {
            // Its waiters learn the fault now ([`Self::completed`]), with
            // `state` already released and `faulted` published.
            self.done.wake();
        }
        if let Some(error) = failure {
            return Err(CopyError::PossiblyIssued(error));
        }
        Ok(event)
    }

    /// Wait at most `timeout` for batch `value` ([`Self::completed`]).
    ///
    /// Observes the host-mapped completion word (`self.done`) lock-free without
    /// acquiring `self.state` or issuing `cuLaunchHostFunc` (which takes
    /// `libcuda`'s context `pthread_rwlock_wrlock` and would deadlock against a
    /// compute-stream `cuGraphLaunch` parked behind a host-gated `WAIT_VALUE_32`
    /// decode flight).
    pub fn wait(&self, value: u32, timeout: std::time::Duration) -> Result<bool, ExecutionError> {
        let reached = |done: u32| (done.wrapping_sub(value) as i32) >= 0;
        if reached(self.done.load()) || self.faulted() {
            return self.completed(value);
        }
        let deadline = std::time::Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            if reached(self.done.load()) || self.faulted() {
                return self.completed(value);
            }
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return self.completed(value);
            };
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < 128 {
                std::thread::yield_now();
                spins += 1;
            } else {
                std::thread::sleep(remaining.min(std::time::Duration::from_micros(200)));
            }
        }
    }

    /// Synchronize the transfer stream (`cuStreamSynchronize`), blocking until
    /// every copy queued before this call has landed on the GPU without
    /// creating or destroying any CUDA event handles (`cuEventCreate` /
    /// `cuEventDestroy_v2` take the driver context write-lock and deadlock
    /// against host-gated `WAIT_VALUE_32` graphs on WDDM).
    pub fn synchronize(&self) -> Result<(), ExecutionError> {
        self.stream.synchronize_direct().map_err(|e| submission(e).unfenced())?;
        if self.faulted() {
            let state = self.state.lock().expect("transfer queue lock is never poisoned");
            if let Some(reason) = state.fault.as_deref() {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                )));
            }
        }
        Ok(())
    }

    /// Run `f` with a [`crate::direct::DirectBatch`] targeting this transfer
    /// queue's underlying CUDA `Stream` while holding `self.state` (ensuring
    /// FIFO ordering with all copies and stream word writes on this queue),
    /// first waiting on `wait_events` via `cuStreamWaitEvent`, then emitting
    /// batch completion signal `value` and optional completion [`Event`] on the
    /// same stream so both `BatchFence` / `wait(value)` and downstream stream
    /// waiters track every kernel launch in the batch. Refuses before issue if
    /// the queue has already faulted.
    pub fn with_direct_batch_signaled<R>(
        &self,
        value: u32,
        wait_events: &[Arc<PooledEvent>],
        record_event: bool,
        f: impl FnOnce(&mut crate::direct::DirectBatch) -> Result<R, ExecutionError>,
    ) -> Result<(R, Option<Arc<PooledEvent>>), CopyError> {
        let event = if record_event {
            Some(Arc::new(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)
                    .map_err(CopyError::RefusedBeforeIssue)?,
            ))
        } else {
            None
        };
        let mut faulted_now = false;
        let (out, drained_waits) = {
            let mut state = self.state.lock().expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(CopyError::RefusedBeforeIssue(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                ))));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let wait_res = if wait_events.is_empty() {
                Ok(())
            } else {
                let context = self.device.context();
                context.enter().and_then(|_current| {
                    for ev in wait_events {
                        // SAFETY: both `self.stream` and `ev` belong to `context`
                        // and `ev` was recorded before publishing.
                        let status = unsafe { context.enqueue().stream_wait_event(self.stream.raw(), ev.raw()) };
                        context.driver.check(status, "cuStreamWaitEvent (transfer kernel wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    Ok(())
                })
            };
            if !enqueued_waits.is_empty() {
                state.pending_waits.push_back(PendingWait {
                    done: WaitDone::Batch(value),
                    _events: enqueued_waits,
                });
            }
            let out = if let Err(err) = wait_res {
                let err = submission(err);
                state.fault = Some(err.to_string());
                self.faulted.store(true, Ordering::Release);
                faulted_now = true;
                Err(CopyError::PossiblyIssued(err))
            } else {
                let mut batch = crate::direct::DirectBatch::on_stream(&self.device, self.stream.clone());
                let res = f(&mut batch);
                match res {
                    Ok(out) => {
                        let retained = batch.disarm();
                        let signaled = self
                            .queue(&[], value)
                            .and_then(|()| {
                                if let Some(ev) = &event {
                                    ev.record(&self.stream)?;
                                }
                                Ok(())
                            })
                            .and_then(|()| self.stream.flush_submission())
                            .map_err(submission);
                        match signaled {
                            Ok(()) => {
                                let reached = self.done.load();
                                while state
                                    .retained
                                    .front()
                                    .is_some_and(|(v, _)| (reached.wrapping_sub(*v) as i32) >= 0)
                                {
                                    state.retained.pop_front();
                                }
                                if !retained.is_empty() {
                                    state.retained.push_back((value, retained));
                                }
                                state.queued = value;
                                Ok((out, event))
                            }
                            Err(err) => {
                                crate::direct::quarantine_owners(retained);
                                state.fault = Some(err.to_string());
                                self.faulted.store(true, Ordering::Release);
                                faulted_now = true;
                                Err(CopyError::PossiblyIssued(err))
                            }
                        }
                    }
                    Err(err) => {
                        let _ = batch.abandon();
                        state.fault = Some(err.to_string());
                        self.faulted.store(true, Ordering::Release);
                        faulted_now = true;
                        Err(CopyError::PossiblyIssued(err))
                    }
                }
            };
            (out, drained)
        };
        drop(drained_waits);
        if faulted_now {
            self.done.wake();
        }
        out
    }

    /// Write `value` to mapped/device 32-bit word `device_address` on this
    /// transfer stream in FIFO order behind all previously queued copies
    /// (`cuStreamWriteValue32` + flush). Used to open a `TimelineHost<Gate>`
    /// directly from the GPU copy engine without any host wait on DMA.
    pub fn write_word(&self, device_address: u64, value: u32) -> Result<(), ExecutionError> {
        self.write_word_after_events(device_address, value, &[])
    }

    /// [`Self::write_word`], first ordering this stream after every cross-stream
    /// [`PooledEvent`] in `wait_events` via `cuStreamWaitEvent` (e.g., joined
    /// background `LinkMover` transfers on another copy stream) before writing
    /// `value` to `device_address`.
    pub fn write_word_after_events(
        &self,
        device_address: u64,
        value: u32,
        wait_events: &[Arc<PooledEvent>],
    ) -> Result<(), ExecutionError> {
        let done_event = if wait_events.is_empty() {
            None
        } else {
            Some(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)?,
            )
        };
        let mut faulted_now = false;
        let mut failure = None;
        let drained_waits = {
            let mut state = self.state.lock().expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                )));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let context = self.device.context();
            let result = context
                .enter()
                .and_then(|_current| {
                    let issue = context.enqueue();
                    for ev in wait_events {
                        // SAFETY: both `self.stream` and `ev` belong to `context`
                        // and `ev` was recorded before publishing.
                        let status = unsafe { issue.stream_wait_event(self.stream.raw(), ev.raw()) };
                        context.driver.check(status, "cuStreamWaitEvent (transfer signal gate wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    let status = unsafe { issue.write_value_32(self.stream.raw(), device_address, value, 0) }
                        .ok_or_else(|| crate::driver::DriverError {
                            operation: "transfer signal gate",
                            code: 0,
                            description: PREDATES_STREAM_VALUES.into(),
                        })?;
                    context.driver.check(status, "transfer signal gate")?;
                    if let Some(ref ev) = done_event {
                        ev.record(&self.stream)?;
                    }
                    Ok(())
                })
                .and_then(|()| self.stream.flush_submission())
                .map_err(submission);
            if !enqueued_waits.is_empty() {
                if let Some(ev) = done_event {
                    state.pending_waits.push_back(PendingWait {
                        done: WaitDone::Event(ev),
                        _events: enqueued_waits,
                    });
                }
            }
            if let Err(error) = result {
                state.fault = Some(error.to_string());
                self.faulted.store(true, Ordering::Release);
                faulted_now = true;
                failure = Some(error);
            }
            drained
        };
        drop(drained_waits);
        if faulted_now {
            self.done.wake();
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(())
    }

    fn faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    /// A batch's item as the driver calls that queue it: a signal, or a
    /// run's copy.
    fn check(item: &TransferItem<'_>) -> Result<Checked, ExecutionError> {
        let refused = |why: &str| ExecutionError::SubmissionFailed(why.into());
        let run = match item {
            TransferItem::Run(run) => run,
            TransferItem::Signal { word, offset, value } => {
                if offset % 4 != 0 || offset.checked_add(4).is_none_or(|end| end > word.len()) {
                    return Err(refused("a transfer signal's word lies outside its buffer or is unaligned"));
                }
                return Ok(Checked::Signal { word: word.pointer() + offset, value: *value });
            }
        };
        let within = |buffer: &Buffer, offset: u64| offset.checked_add(run.bytes).is_some_and(|end| end <= buffer.len());
        if !within(run.source, run.source_offset) || !within(run.destination, run.destination_offset) {
            return Err(refused("a transfer run lies outside its buffers"));
        }
        let host = |bytes: u64| usize::try_from(bytes).map_err(|_| refused("a transfer run exceeds the host"));
        let (source_host, destination_host) = (run.source.host_address(), run.destination.host_address());
        if source_host.is_some() && destination_host.is_some() {
            return Err(refused("a transfer run between host memory: the host copies it"));
        }
        let bytes = host(run.bytes)?;
        let (source, destination) = (run.source.pointer() + run.source_offset, run.destination.pointer() + run.destination_offset);
        Ok(match (source_host, destination_host) {
            // SAFETY: within the source's mapped bytes, checked above.
            (Some(mapped), _) => Checked::Upload { source: unsafe { mapped.as_ptr().add(host(run.source_offset)?) }, destination, bytes },
            // SAFETY: within the destination's mapped bytes, checked above.
            (None, Some(mapped)) => {
                Checked::Download { source, destination: unsafe { mapped.as_ptr().add(host(run.destination_offset)?) }, bytes }
            }
            (None, None) => Checked::Within { source, destination, bytes },
        })
    }

    fn queue(&self, steps: &[Checked], value: u32) -> Result<(), crate::driver::DriverError> {
        let context = self.device.context();
        let _current = context.enter()?;
        let issue = context.enqueue();
        let driver = &context.driver;
        let stream = self.stream.raw();
        // The queue's making checked the driver writes stream words.
        let write = |stream, word, value| {
            unsafe { issue.write_value_32(stream, word, value, 0) }.ok_or_else(|| crate::driver::DriverError {
                operation: "transfer signal",
                code: 0,
                description: PREDATES_STREAM_VALUES.into(),
            })
        };
        for step in steps {
            let status = match *step {
                Checked::Upload { bytes: 0, .. } | Checked::Download { bytes: 0, .. } | Checked::Within { bytes: 0, .. } => continue,
                Checked::Upload { source, destination, bytes } => unsafe { issue.upload_async(destination, source.cast(), bytes, stream) },
                Checked::Download { source, destination, bytes } => unsafe {
                    issue.download_async(destination.cast(), source, bytes, stream)
                },
                Checked::Within { source, destination, bytes } => unsafe { issue.memcpy_device_async(destination, source, bytes, stream) },
                // CU_STREAM_WRITE_VALUE_DEFAULT: the write follows the
                // copies before it.
                Checked::Signal { word, value } => write(stream, word, value)?,
            };
            driver.check(status, "transfer copy")?;
        }
        // CU_STREAM_WRITE_VALUE_DEFAULT: the write follows the copies'.
        let status = write(stream, self.done.device_address(), value)?;
        driver.check(status, "transfer completion")
    }

    /// Whether batch `value` (its low 32 bits, compared cyclically) is
    /// complete, or why it never will be: the queue faulted (a driver call
    /// failed while a batch was queued, or a copy faulted, its error the
    /// stream's). A fault is reported once the stream has drained, or once
    /// the stream query fails. The latter cannot establish retirement and
    /// leaves the batch's resources quarantined.
    pub fn completed(&self, value: u32) -> Result<bool, ExecutionError> {
        let reached = || (self.done.load().wrapping_sub(value) as i32) >= 0;
        if !self.faulted() && reached() {
            return Ok(true);
        }
        if !self.stream.query().map_err(|error| submission(error).unfenced())? {
            return Ok(false);
        }
        if !self.faulted() && reached() {
            return Ok(true);
        }
        let fault = self.state.lock().expect("transfer queue lock is never poisoned").fault.clone();
        match fault {
            Some(fault) => Err(ExecutionError::SubmissionFailed(format!("the transfer queue faulted: {fault}"))),
            // The stream drained: the word holds the last value it wrote.
            None => Ok(reached()),
        }
    }
}

impl Drop for TransferQueue {
    /// Every queued copy and completion write ends before the word, and the
    /// storage the copies reach, may be freed. Where the stream cannot be
    /// waited for (the context is lost) the word is never freed: a write
    /// may still reach it.
    fn drop(&mut self) {
        if self.stream.synchronize().is_ok() {
            // SAFETY: dropped once, here; the stream writes it no more.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.done) };
        } else {
            let state = self
                .state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (_, owners) in state.retained.drain(..) {
                crate::direct::quarantine_owners(owners);
            }
            // Stream could not be synchronized: quarantine waited events so
            // they are never recycled while a pending `cuStreamWaitEvent` may
            // still reference them.
            std::mem::forget(std::mem::take(&mut state.pending_waits));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::{DirectBatch, DirectLaunch, DirectModule, TimelineAnchor};
    use std::time::{Duration, Instant};

    /// One block spins `cycles` clock cycles, then writes 1.
    const SPIN: &str = r#"
struct Words { unsigned long long cycles; };
extern "C" __global__ void spin(unsigned int* out, Words words, unsigned int* scalars) {
    long long start = clock64();
    while (clock64() - start < (long long)words.cycles) {}
    out[0] = 1;
}
"#;

    const BYTES: u64 = 256 << 20;

    /// Pinned host bytes holding `pattern(i)` at byte `i`, and a device
    /// block as large, as a pool's that an expert bank's records lie in.
    fn buffers(device: &Device, pattern: impl Fn(u64) -> u8) -> (Buffer, Buffer) {
        let source = device.allocate_mapped(BYTES, &crate::test_entry()).unwrap();
        let host = source.host_address().unwrap();
        for at in 0..BYTES {
            // SAFETY: within the mapping, which no device work reaches yet.
            unsafe { host.as_ptr().add(at as usize).write(pattern(at)) };
        }
        let destination = device.allocate_block(crate::topology::DEVICE_KIND, BYTES, &crate::test_entry(), seismic_memory::SlabFill::Zeroed).unwrap();
        (source, destination)
    }

    fn run(source: &Buffer, destination: &Buffer, from: u64, to: u64, bytes: u64) -> TransferItem<'static> {
        // SAFETY of the lifetime: each test keeps both buffers alive until
        // its batches complete.
        let (source, destination) = unsafe { (&*(source as *const Buffer), &*(destination as *const Buffer)) };
        TransferItem::Run(TransferRun { source, source_offset: from, destination, destination_offset: to, bytes })
    }

    /// The batch's runs land byte for byte where they say, and nothing else
    /// moves.
    #[test]
    fn a_batch_lands_its_runs_exactly() {
        let Some((_exclusive, crate::OpenedCuda { service: device, .. })) = crate::test_device() else { return };
        let (source, destination) = buffers(&device, |at| (at * 7 + at / 4096) as u8);
        let queue = TransferQueue::new(&device).unwrap();
        let half = BYTES / 2;
        // The second half first, then the first half, in one batch, each
        // signalling a word of its own (device memory) once landed.
        let words = device.allocate_device(4096, 4, &crate::test_entry()).unwrap();
        let signal = |offset: u64, value: u32| {
            // SAFETY of the lifetime: `words` outlives the batch.
            TransferItem::Signal { word: unsafe { &*(&words as *const Buffer) }, offset, value }
        };
        queue
            .copy(&[run(&source, &destination, half, 0, half), signal(0, 7), run(&source, &destination, 0, half, half), signal(4, 9)], 1)
            .unwrap();
        let start = Instant::now();
        while !queue.completed(1).unwrap() {
            assert!(start.elapsed() < Duration::from_secs(10), "a transfer never completed");
            std::thread::yield_now();
        }
        let mut signalled = [0u8; 8];
        words.download_at(0, &mut signalled).unwrap();
        assert_eq!(signalled, [7, 0, 0, 0, 9, 0, 0, 0], "each signal is written");
        let mut landed = vec![0u8; BYTES as usize];
        destination.download_at(0, &mut landed).unwrap();
        for (at, byte) in landed.iter().enumerate() {
            let from = (at as u64 + half) % BYTES;
            assert_eq!(*byte, (from * 7 + from / 4096) as u8, "byte {at}");
        }
        // Back to the host: the device's first 64 KiB into pinned memory,
        // after a copy within the device of its second 64 KiB over them.
        const BACK: u64 = 64 << 10;
        let returned = device.allocate_mapped(BACK, &crate::test_entry()).unwrap();
        queue.copy(&[run(&destination, &destination, BACK, 0, BACK), run(&destination, &returned, 0, 0, BACK)], 2).unwrap();
        while !queue.completed(2).unwrap() {
            assert!(start.elapsed() < Duration::from_secs(10), "a transfer never completed");
            std::thread::yield_now();
        }
        // SAFETY: within the mapping, which the completed batch wrote.
        let back = unsafe { std::slice::from_raw_parts(returned.host_address().unwrap().as_ptr(), BACK as usize) };
        assert!(back == &landed[BACK as usize..2 * BACK as usize], "the device's bytes return to the host");
        // An invalid step anywhere refuses the whole batch, queuing nothing:
        // a run between host memory, a signal past or within a word.
        for invalid in [run(&source, &returned, 0, 0, 4), signal(4094, 1), signal(2, 1)] {
            assert!(queue.copy(&[run(&source, &destination, 0, 0, 4), invalid], 3).is_err());
        }
        assert!(!queue.completed(3).unwrap(), "a refused batch queued nothing");
    }

    /// A transfer runs beside a kernel: it completes while a kernel queued
    /// before it on the execution stream still runs. It reports the rate of
    /// a transfer alone.
    #[test]
    fn a_transfer_runs_beside_a_running_kernel() {
        let Some((_exclusive, crate::OpenedCuda { service: device, info: description })) = crate::test_device() else { return };
        let (source, destination) = buffers(&device, |at| at as u8);
        let queue = TransferQueue::new(&device).unwrap();
        // The rate alone, over a warm batch and a timed one.
        queue.copy(&[run(&source, &destination, 0, 0, BYTES)], 1).unwrap();
        while !queue.completed(1).unwrap() {
            std::thread::yield_now();
        }
        let start = Instant::now();
        queue.copy(&[run(&source, &destination, 0, 0, BYTES)], 2).unwrap();
        while !queue.completed(2).unwrap() {
            std::thread::yield_now();
        }
        let rate = BYTES as f64 / start.elapsed().as_secs_f64() / 1e9;
        // The rate is the link's, which this test does not know: reported.
        eprintln!("transfer rate: {rate:.2} GB/s over {} MiB", BYTES >> 20);

        // A kernel spinning about 0.5 s, then a transfer queued behind it.
        let capability = description.compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin = crate::nvrtc::compile_cubin_named(SPIN, "spin.cu", architecture, &["spin"]).unwrap();
        let module = DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap();
        let out = device.allocate_mapped(4, &crate::test_entry()).unwrap();
        let scalars = device.allocate_mapped(4, &crate::test_entry()).unwrap();
        let clock = Instant::now();
        let anchor = TimelineAnchor::record(&device, || clock.elapsed().as_secs_f64()).unwrap();
        let buffers = [(&out, 0)];
        let words = 1_000_000_000u64.to_le_bytes();
        let mut batch = DirectBatch::new(&device, crate::NativeStream::Compute).unwrap();
        batch
            .launch(&DirectLaunch {
                module: &module,
                function: 0,
                buffers: &buffers,
                words: &words,
                scalar_results: Some((&scalars, 0)),
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared_bytes: 0,
            })
            .unwrap();
        let kernel = batch.commit().unwrap();
        queue.copy(&[run(&source, &destination, 0, 0, BYTES)], 3).unwrap();
        while !queue.completed(3).unwrap() {
            std::thread::yield_now();
        }
        let landed = clock.elapsed().as_secs_f64();
        assert!(!kernel.completed().unwrap(), "the kernel ended before the transfer landed: no overlap was observed");
        kernel.finish().unwrap();
        let (began, ended) = kernel.device_interval(&anchor).unwrap();
        eprintln!("kernel {began:.4}..{ended:.4} s, transfer landed at {landed:.4} s");
        assert!(began < landed && landed < ended, "the transfer landed outside the kernel's run");
    }

    /// Each block's threads sum a strided share of `bytes` bytes of `data`,
    /// writing the sum so nothing is elided: a read of every byte, as a
    /// resident step's weight reads are.
    const SUM: &str = r#"
struct Words { unsigned long long words; };
extern "C" __global__ void sum(const unsigned long long* data, unsigned long long* out, Words words, unsigned int* scalars) {
    unsigned long long acc = 0;
    for (unsigned long long at = blockIdx.x * blockDim.x + threadIdx.x; at < words.words; at += (unsigned long long)gridDim.x * blockDim.x)
        acc += data[at];
    if (acc == 0x5eed) out[0] = acc;
}
"#;

    /// Where the device's memory is the host's (GB10), a pool block of
    /// registered host pages, which the host addresses in place, reads as
    /// fast as one of device memory: a kernel reading 1 GiB of each, in
    /// alternating rounds, takes within 3% of the other at the median.
    /// Elsewhere it checks nothing.
    #[test]
    fn where_memory_is_the_hosts_a_host_block_reads_as_a_device_one() {
        let Some((_exclusive, opened)) = crate::test_device() else { return };
        let descriptor = crate::describe(0).unwrap();
        if !descriptor.memory_is_host() {
            return;
        }
        let device = opened.service;
        let capability = opened.info.compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin = crate::nvrtc::compile_cubin_named(SUM, "sum.cu", architecture, &["sum"]).unwrap();
        let module = DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap();
        const READ: u64 = 1 << 30;
        let block = |kind| device.allocate_block(kind, READ, &crate::test_entry(), seismic_memory::SlabFill::Zeroed).unwrap();
        let (host, own) = (block(crate::topology::PINNED_KIND), block(crate::topology::DEVICE_KIND));
        assert!(host.host_address().is_some() && own.host_address().is_none());
        let out = device.allocate_mapped(8, &crate::test_entry()).unwrap();
        let scalars = device.allocate_mapped(4, &crate::test_entry()).unwrap();
        let words = (READ / 8).to_le_bytes();
        let time = |data: &Buffer| {
            let buffers = [(data, 0), (&out, 0)];
            let mut batch = DirectBatch::new(&device, crate::NativeStream::Compute).unwrap();
            batch
                .launch(&DirectLaunch {
                    module: &module,
                    function: 0,
                    buffers: &buffers,
                    words: &words,
                    scalar_results: Some((&scalars, 0)),
                    grid: [1024, 1, 1],
                    block: [256, 1, 1],
                    shared_bytes: 0,
                })
                .unwrap();
            let submission = batch.commit().unwrap();
            submission.finish().unwrap();
            submission.device_seconds().unwrap()
        };
        let (mut on_host, mut on_device) = (Vec::new(), Vec::new());
        for _ in 0..21 {
            on_host.push(time(&host));
            on_device.push(time(&own));
        }
        let median = |times: &mut Vec<f64>| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        };
        let (host, own) = (median(&mut on_host), median(&mut on_device));
        eprintln!(
            "1 GiB read: host block {:.3} ms ({:.1} GB/s), device block {:.3} ms ({:.1} GB/s)",
            host * 1e3,
            READ as f64 / host / 1e9,
            own * 1e3,
            READ as f64 / own / 1e9
        );
        assert!(host <= own * 1.03, "the host block read {host:.6} s against the device one's {own:.6} s");
    }

    /// Repeated `copy_event` batches recycle pre-warmed `PooledEvent`s from
    /// `Device::event_pool()` without per-batch `cuEventCreate`/`cuEventDestroy_v2`,
    /// and repeated `copy` batches reuse `HostWord`'s single `written` event.
    #[test]
    fn pooled_transfer_events_recycle_and_host_word_wakes_reuse_event() {
        let Some((_exclusive, opened)) = crate::test_device() else { return };
        let device = opened.service;
        let queue = TransferQueue::new(&device).unwrap();
        let src = device.allocate_mapped(64, &crate::test_entry()).unwrap();
        let dst = device
            .allocate_device(64, 256, &crate::test_entry())
            .unwrap();
        let items = [TransferItem::Run(TransferRun {
            source: &src,
            source_offset: 0,
            destination: &dst,
            destination_offset: 0,
            bytes: 64,
        })];

        // Exercise `copy_event` (pooled `CU_EVENT_DISABLE_TIMING`) and `copy`
        // (`HostWord::wake_after`) while a host-gated flight guard is active.
        let mut seen_raw = std::collections::HashSet::new();
        {
            let _gated = device.begin_host_gated_flight().unwrap();
            for step in 1u32..=80 {
                let ev = queue.copy_event(&items, step * 2 - 1).unwrap();
                seen_raw.insert(ev.raw() as usize);
                ev.synchronize().unwrap();
                drop(ev);

                queue.copy(&items, step * 2).unwrap();
                assert!(queue.wait(step * 2, Duration::from_secs(5)).unwrap());
            }
        }
        // Completing and dropping each `PooledEvent` before the next batch
        // recycles the exact same pooled handle rather than creating 80 new ones.
        assert!(
            seen_raw.len() <= 2,
            "expected pooled events to recycle across sequential batches, saw {} distinct handles",
            seen_raw.len()
        );
    }

    /// A `PooledEvent` waited on by a downstream stream (`DirectBatch::follow_event`
    /// or `TransferQueue::copy_after_events`) MUST NOT be returned to `EventPool`
    /// (and re-recorded by another stream) when the producer finishes and drops
    /// its handle, until the waiting stream submission itself completes.
    #[test]
    fn waited_pooled_events_are_not_recycled_until_waiter_completes() {
        let Some((_exclusive, opened)) = crate::test_device() else { return };
        let device = opened.service;
        let q_prod = TransferQueue::new(&device).unwrap();
        let q_wait = TransferQueue::new(&device).unwrap();
        let src = device.allocate_mapped(64, &crate::test_entry()).unwrap();
        let dst = device
            .allocate_device(64, 256, &crate::test_entry())
            .unwrap();
        let items = [TransferItem::Run(TransferRun {
            source: &src,
            source_offset: 0,
            destination: &dst,
            destination_offset: 0,
            bytes: 64,
        })];

        // 1. DirectBatch::follow_event retains the waited PooledEvent until
        //    the compute submission completes.
        let ev1 = q_prod.copy_event(&items, 1).unwrap();
        let raw1 = ev1.raw() as usize;
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        batch.follow_event(&ev1).unwrap();
        let sub = batch.commit().unwrap();
        // Producer finished and dropped its handle, while `sub` has NOT yet
        // observed completion (`complete == false`).
        ev1.synchronize().unwrap();
        assert!(
            Arc::strong_count(&ev1) >= 2,
            "DirectSubmission must retain waited PooledEvent until completion"
        );
        drop(ev1);
        // Acquiring a fresh transfer event MUST NOT reuse `raw1` while `sub`
        // still retains it!
        let ev_other = q_prod.copy_event(&items, 2).unwrap();
        assert_ne!(
            ev_other.raw() as usize,
            raw1,
            "PooledEvent was recycled while still held by waiting DirectSubmission"
        );
        ev_other.synchronize().unwrap();
        drop(ev_other);
        // Once `sub` finishes, `raw1` is released back to `EventPool`.
        sub.finish().unwrap();
        let ev_reused = q_prod.copy_event(&items, 3).unwrap();
        assert_eq!(
            ev_reused.raw() as usize,
            raw1,
            "expected released waited PooledEvent to return to EventPool after waiter completion"
        );
        ev_reused.synchronize().unwrap();
        drop(ev_reused);

        // 2. TransferQueue::copy_after_events retains the waited PooledEvent
        //    until the waiting transfer batch completes.
        let ev2 = q_prod.copy_event(&items, 4).unwrap();
        let raw2 = ev2.raw() as usize;
        let _ev_wait = q_wait
            .copy_after_events(&items, 1, &[Arc::clone(&ev2)], true)
            .unwrap();
        ev2.synchronize().unwrap();
        assert!(
            Arc::strong_count(&ev2) >= 2,
            "TransferQueue must retain waited PooledEvent until waiting batch completes"
        );
        drop(ev2);
        // Complete `q_wait` batch 1 and issue batch 2 to drain `pending_waits`.
        assert!(q_wait.wait(1, Duration::from_secs(5)).unwrap());
        q_wait.copy(&items, 2).unwrap();
        assert!(q_wait.wait(2, Duration::from_secs(5)).unwrap());
        let ev_after = q_prod.copy_event(&items, 5).unwrap();
        assert_eq!(
            ev_after.raw() as usize,
            raw2,
            "expected TransferQueue to release waited PooledEvent once waiting batch completed"
        );
        ev_after.synchronize().unwrap();
    }
}
