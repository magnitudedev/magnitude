//! Copies between host and device storage, either way, on the device's
//! second queue, beside the work its first runs
//! (`seismic_runtime::native::transfer`): each batch one command buffer of
//! `vkCmdCopyBuffer` regions, and of each signal a `vkCmdFillBuffer` of its
//! word behind a barrier over the copies before it, submitted to the second
//! queue (`DeviceInfo::side_family`, which pool blocks' zero fills share),
//! signalling the queue's own timeline semaphore with the batch's value.
//! The semaphore's value is the last batch complete.
//!
//! Ordering against the first queue's work, both ways, runs through the
//! host:
//! - The caller queues a batch into bytes only once the first queue's work
//!   that read them has completed (`seismic_runtime::native::transfer`), so
//!   no batch waits on that work.
//! - The host learns a batch is complete only by a semaphore wait on its
//!   value ([`TransferQueue::reached`] waits with no timeout). The batch's
//!   signal makes its writes (behind the batch's barrier) available, and the
//!   host's wait happens-after it. Work that reads them is released only by
//!   the host after that wait, through a semaphore of its own: a park's
//!   answer (the host signals the park timeline the parked submission
//!   waits on), or the submission of a step the host queues once it mapped
//!   the copied record. That submission's semaphore wait makes the writes
//!   visible to the work after it: transfer signal → host wait → host
//!   signal or submission → the waiting submission is one happens-before
//!   chain. No kernel waits on the transfer queue itself.

use crate::device::{barrier, emit_barrier, BarrierScope, Device, Inner};
use crate::Buffer;
use ash::vk;
use seismic_native_target::errors::ExecutionError;
use std::any::Any;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// One end of a run: a buffer's bytes from an offset.
pub struct TransferEnd<'a>(pub &'a Buffer, pub u64);

impl TransferEnd<'_> {
    /// The `(buffer, offset)` of `bytes` bytes from the end's byte 0, which
    /// lie within its buffer.
    pub(crate) fn span(&self, bytes: u64) -> Result<(vk::Buffer, u64), ExecutionError> {
        let TransferEnd(buffer, offset) = *self;
        let range = buffer.range();
        if offset.checked_add(bytes).is_none_or(|end| end > range.bytes()) {
            return Err(ExecutionError::SubmissionFailed("a transfer run lies outside its buffer".into()));
        }
        Ok((range.raw(), range.offset() + offset))
    }
}

/// One copy of a batch: `bytes` bytes from `source` into `destination`.
pub struct TransferRun<'a> {
    pub source: TransferEnd<'a>,
    pub destination: TransferEnd<'a>,
    pub bytes: u64,
}

/// One step of a batch, in order: a copy, or a signal: the 4-byte word at
/// `word` set to `value` once every copy of the batch before it has landed.
pub enum TransferItem<'a> {
    Run(TransferRun<'a>),
    Signal { word: TransferEnd<'a>, value: u32 },
}

/// A byte range `[start, end)` within a single `vk::Buffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BufferSpan {
    buffer: vk::Buffer,
    start: u64,
    end: u64,
}

impl BufferSpan {
    fn new(buffer: vk::Buffer, offset: u64, size: u64) -> Self {
        Self { buffer, start: offset, end: offset + size }
    }

    fn overlaps(self, other: Self) -> bool {
        self.buffer == other.buffer && self.start < other.end && other.start < self.end
    }
}

/// Tracks unsynchronized transfer reads and writes within a single Vulkan
/// command buffer (`TransferQueue::copy_after` and `DirectBatch::transfer`).
///
/// Consecutive `vkCmdCopyBuffer` commands in one Vulkan command buffer have no
/// implicit execution or memory dependency: disjoint copies execute
/// concurrently, while dependent copies (RAW `A -> B` then `B -> C`, WAR, or
/// WAW) and signal fills/updates require a `TRANSFER -> TRANSFER` barrier with
/// `TRANSFER_WRITE -> TRANSFER_READ | TRANSFER_WRITE`.
pub(crate) struct TransferBarrierTracker {
    reads: Vec<BufferSpan>,
    writes: Vec<BufferSpan>,
    has_copy_writes: bool,
}

impl TransferBarrierTracker {
    pub(crate) fn new() -> Self {
        Self {
            reads: Vec::new(),
            writes: Vec::new(),
            has_copy_writes: false,
        }
    }

    /// Record a `vkCmdCopyBuffer` step and return whether a `TRANSFER` barrier
    /// must be emitted before it.
    fn record_copy(&mut self, source: vk::Buffer, destination: vk::Buffer, region: vk::BufferCopy) -> bool {
        let read_span = BufferSpan::new(source, region.src_offset, region.size);
        let write_span = BufferSpan::new(destination, region.dst_offset, region.size);
        let needs_barrier = self
            .writes
            .iter()
            .any(|written| written.overlaps(read_span) || written.overlaps(write_span))
            || self.reads.iter().any(|read| read.overlaps(write_span));
        if needs_barrier {
            self.reset();
        }
        self.reads.push(read_span);
        self.writes.push(write_span);
        self.has_copy_writes = true;
        needs_barrier
    }

    /// Record a transfer signal write (`vkCmdFillBuffer` / `vkCmdUpdateBuffer`)
    /// that must follow every copy before it and return whether a `TRANSFER`
    /// barrier must be emitted before it.
    fn record_signal(&mut self, buffer: vk::Buffer, offset: u64, size: u64) -> bool {
        let write_span = BufferSpan::new(buffer, offset, size);
        let needs_barrier = self.has_copy_writes
            || self.writes.iter().any(|written| written.overlaps(write_span))
            || self.reads.iter().any(|read| read.overlaps(write_span));
        if needs_barrier {
            self.reset();
        }
        self.writes.push(write_span);
        needs_barrier
    }

    fn reset(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.has_copy_writes = false;
    }

    /// Emit the intra-batch `TRANSFER` pipeline barrier when `source -> destination`
    /// hazards with any unsynchronized transfer step recorded earlier in this
    /// command buffer.
    pub(crate) unsafe fn before_copy(
        &mut self,
        raw: &ash::Device,
        command: vk::CommandBuffer,
        source: vk::Buffer,
        destination: vk::Buffer,
        region: vk::BufferCopy,
    ) {
        if self.record_copy(source, destination, region) {
            unsafe { Self::emit_barrier(raw, command) };
        }
    }

    /// Emit the intra-batch `TRANSFER` pipeline barrier before a signal fill or
    /// buffer update so it follows every preceding copy and exposes prior
    /// writes to both subsequent reads and writes.
    pub(crate) unsafe fn before_signal(
        &mut self,
        raw: &ash::Device,
        command: vk::CommandBuffer,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
    ) {
        if self.record_signal(buffer, offset, size) {
            unsafe { Self::emit_barrier(raw, command) };
        }
    }

    unsafe fn emit_barrier(raw: &ash::Device, command: vk::CommandBuffer) {
        unsafe {
            barrier(
                raw,
                command,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
            );
        }
    }
}

/// A recorded step of a batch.
enum Command {
    Copy(vk::Buffer, vk::Buffer, vk::BufferCopy),
    Fill(vk::Buffer, u64, u32),
}

type WaitOwner = Arc<dyn Any + Send + Sync>;

struct State {
    pool: vk::CommandPool,
    /// Highest timeline value handed to the side queue (for bounded wait upper-bound checks).
    submitted: u64,
    /// Command buffers and foreign wait-semaphore owners of batches submitted,
    /// retained until `self.semaphore` reaches `value`, and free command buffers.
    flying: Vec<(u64, vk::CommandBuffer, Vec<WaitOwner>)>,
    free: Vec<vk::CommandBuffer>,
}

/// Owned Vulkan timeline semaphore destroyed when its last owner drops.
///
/// Held inside [`TransferQueue`] and cloned as a `WaitOwner` for cross-queue
/// and same-queue GPU waits so waiting submissions keep the `vk::Semaphore`
/// alive without retaining `Arc<TransferQueue>` (preventing self-referential
/// `Arc` cycles in `TransferQueue::state.flying`) or `Arc<Opened>` (so
/// dropping the caller's [`Device`] runs `Opened::drop` and retires completed
/// submissions instead of keeping `Inner` alive in a retirement cycle).
pub struct TimelineSemaphore {
    inner: Arc<Inner>,
    raw: vk::Semaphore,
}

impl TimelineSemaphore {
    pub fn raw(&self) -> vk::Semaphore {
        self.raw
    }
}

impl Drop for TimelineSemaphore {
    fn drop(&mut self) {
        if self.inner.is_lost() {
            return;
        }
        // SAFETY: every GPU submission signalling or waiting on `self.raw`
        // retains an `Arc<TimelineSemaphore>` (either via `TransferQueue`,
        // whose `Drop` waits for all submitted signals, or via a consumer's
        // `wait_owners`, released only after the consumer retires on GPU).
        unsafe {
            self.inner.device.destroy_semaphore(self.raw, None);
        }
    }
}

/// A device's copy queue and its timeline.
pub struct TransferQueue {
    device: Device,
    semaphore: Arc<TimelineSemaphore>,
    state: Mutex<State>,
    #[cfg(test)]
    activity: Option<seismic_lang::registry::TestDevice>,
}

impl TransferQueue {
    /// A queue on `device`'s second queue, whose timeline holds 0; why the
    /// device has none (a family of one queue).
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        // Backend tests open the device directly, bypassing the runtime
        // recorder. An open without a usable side queue earns no work.
        #[cfg(test)]
        let activity = seismic_lang::registry::TestDevice::opened(
            seismic_lang::registry::BackendName::Vulkan,
        );
        if !device.has_side_queue() {
            return Err(ExecutionError::SubmissionFailed(
                "the device has no second queue: no transfer runs beside its work".into(),
            ));
        }
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let semaphore = device.inner.vk("vkCreateSemaphore", |raw| unsafe {
            raw.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None)
        })?;
        let side_family = device.inner.info.side_family.expect("a second queue has a family");
        let pool = match device.inner.vk("vkCreateCommandPool", |raw| unsafe {
            raw.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(side_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }) {
            Ok(pool) => pool,
            Err(error) => {
                unsafe { device.inner.device.destroy_semaphore(semaphore, None) };
                return Err(error);
            }
        };
        Ok(Self {
            device: device.clone(),
            semaphore: Arc::new(TimelineSemaphore {
                inner: Arc::clone(&device.inner),
                raw: semaphore,
            }),
            state: Mutex::new(State { pool, submitted: 0, flying: Vec::new(), free: Vec::new() }),
            #[cfg(test)]
            activity,
        })
    }

    /// The timeline semaphore signalled as each batch completes, for GPU-side
    /// cross-queue waits (`DirectBatch::wait_device_semaphore`).
    pub fn semaphore(&self) -> vk::Semaphore {
        self.semaphore.raw()
    }

    /// A lifetime owner for [`Self::semaphore`] that keeps the `vk::Semaphore`
    /// alive through consumer GPU completion without retaining
    /// `Arc<TransferQueue>` (avoiding self-referential cycles on same-queue
    /// `copy_after`).
    pub fn semaphore_owner(&self) -> Arc<TimelineSemaphore> {
        Arc::clone(&self.semaphore)
    }

    /// Queue `items` as one batch, which raises the timeline to `value`
    /// once every run has landed and every signal is written: the caller
    /// numbers batches, each above the last. Only an unfenced error may have
    /// issued copies. The caller retains their backing until retirement and
    /// permanently quarantines it if the queue loses completion evidence.
    pub fn copy(&self, items: &[TransferItem<'_>], value: u64) -> Result<(), ExecutionError> {
        self.copy_after(items, value, &[], Vec::new())
    }

    /// [`Self::copy`], waiting on device-signalled `waits` (at `TRANSFER`)
    /// before executing the copies (e.g. waiting for compute readers to retire
    /// before overwriting a scratch slot), keeping `wait_owners` alive until
    /// `self.semaphore` reaches `value`.
    pub fn copy_after(
        &self,
        items: &[TransferItem<'_>],
        value: u64,
        waits: &[(vk::Semaphore, u64)],
        wait_owners: Vec<WaitOwner>,
    ) -> Result<(), ExecutionError> {
        let mut regions: Vec<Command> = Vec::new();
        for item in items {
            let run = match item {
                TransferItem::Run(run) => run,
                TransferItem::Signal { word, value } => {
                    let (buffer, offset) = word.span(4)?;
                    if offset % 4 != 0 {
                        return Err(ExecutionError::SubmissionFailed("a transfer signal's word is not 4-byte aligned".into()));
                    }
                    regions.push(Command::Fill(buffer, offset, *value));
                    continue;
                }
            };
            let ((source, source_offset), (destination, destination_offset)) =
                (run.source.span(run.bytes)?, run.destination.span(run.bytes)?);
            if run.bytes > 0 {
                regions.push(Command::Copy(
                    source,
                    destination,
                    vk::BufferCopy { src_offset: source_offset, dst_offset: destination_offset, size: run.bytes },
                ));
            }
        }
        let raw = &self.device.inner.device;
        let mut state = self.state.lock().expect("transfer lock is never poisoned");
        self.reclaim(&mut state)?;
        let command = match state.free.pop() {
            Some(command) => command,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(state.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                self.device
                    .inner
                    .vk("vkAllocateCommandBuffers", |raw| unsafe {
                        raw.allocate_command_buffers(&info)
                    })?[0]
            }
        };
        let recorded = self
            .device
            .inner
            .vk("vkResetCommandBuffer", |raw| unsafe {
                raw.reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
            })
            .and_then(|()| {
                self.device
                    .inner
                    .vk("vkBeginCommandBuffer", |raw| unsafe {
                        raw.begin_command_buffer(
                            command,
                            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        )
                    })
            })
            .and_then(|()| {
                unsafe {
                    barrier(
                        raw,
                        command,
                        vk::PipelineStageFlags2::HOST,
                        vk::AccessFlags2::HOST_WRITE,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                    );
                    let mut tracker = TransferBarrierTracker::new();
                    for step in &regions {
                        match *step {
                            Command::Copy(source, destination, region) => {
                                tracker.before_copy(raw, command, source, destination, region);
                                raw.cmd_copy_buffer(command, source, destination, std::slice::from_ref(&region))
                            }
                            // A signal follows every copy before it.
                            Command::Fill(buffer, offset, value) => {
                                tracker.before_signal(raw, command, buffer, offset, 4);
                                raw.cmd_fill_buffer(command, buffer, offset, 4, value);
                            }
                        }
                    }
                    // The batch's writes are made available to later work and
                    // to the host, which reads a copy into host storage once
                    // its wait on the batch's value returns.
                    emit_barrier(raw, command, BarrierScope::transfer_write_to_all());
                }
                self.device
                    .inner
                    .vk("vkEndCommandBuffer", |raw| unsafe { raw.end_command_buffer(command) })
            });
        if let Err(error) = recorded {
            state.free.push(command);
            return Err(error);
        }
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
        let wait_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = waits
            .iter()
            .map(|&(semaphore, wait_value)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .value(wait_value)
                    .stage_mask(vk::PipelineStageFlags2::TRANSFER)
            })
            .collect();
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.semaphore.raw())
            .value(value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&commands)
            .signal_semaphore_infos(&signals);
        let outcome = self.device.submit_side(&[submit]);
        if outcome.as_ref().is_err_and(|error| !error.is_unfenced()) {
            state.free.push(command);
        } else {
            state.submitted = state.submitted.max(value);
            state.flying.push((value, command, wait_owners));
        }
        outcome
    }

    /// The command buffers of completed batches, free again, and their
    /// foreign wait-semaphore owners released once the GPU has retired them.
    fn reclaim(&self, state: &mut State) -> Result<(), ExecutionError> {
        let reached = self
            .device
            .inner
            .vk("vkGetSemaphoreCounterValue", |device| unsafe {
                device.get_semaphore_counter_value(self.semaphore.raw())
            })?;
        let (done, flying): (Vec<_>, Vec<_>) = state.flying.drain(..).partition(|(value, _, _)| *value <= reached);
        state.flying = flying;
        state.free.extend(done.into_iter().map(|(_, command, _owners)| command));
        Ok(())
    }

    /// Whether batch `value` is complete, by a semaphore wait that returns
    /// at once (the module documentation: the host happens-after its
    /// signal); why the device can report none (it is lost).
    pub fn reached(&self, value: u64) -> Result<bool, ExecutionError> {
        self.wait(value, Duration::ZERO)
    }

    /// Wait at most `timeout` for batch `value`; whether it completed, or
    /// why the device can make no progress.
    pub fn wait(&self, value: u64, timeout: Duration) -> Result<bool, ExecutionError> {
        self.device
            .inner
            .wait_semaphore(self.semaphore.raw(), value, timeout)
            .map_err(ExecutionError::unfenced)
    }

    /// Wait for batch `value` to complete in bounded chunks, detecting device
    /// loss, timeline counter regression, out-of-bounds counter garbage, or
    /// silent driver TDR stalls instead of spinning forever.
    pub fn finish(&self, value: u64) -> Result<(), ExecutionError> {
        if value == 0 {
            return Ok(());
        }
        self.device
            .inner
            .wait_timeline_bounded(self.semaphore.raw(), value, true, || {
                self.state
                    .lock()
                    .expect("transfer lock is never poisoned")
                    .submitted
            })
            .map_err(ExecutionError::unfenced)
    }
}

impl Drop for TransferQueue {
    /// Every batch queued completes before its command buffers and pool are
    /// freed, and before the storage it copies may be. The underlying
    /// `vk::Semaphore` is owned by [`TimelineSemaphore`] and destroyed only
    /// once both this queue and every consumer submission waiting on it have
    /// dropped. Where the wait fails (the device is lost) they are never
    /// freed: a batch may still use them.
    fn drop(&mut self) {
        let state = self.state.get_mut().expect("transfer lock is never poisoned");
        let last = state.flying.iter().map(|(value, _, _)| *value).max().unwrap_or(0);
        let submitted = state.submitted.max(last);
        let raw = &self.device.inner.device;
        let drained = last == 0
            || self
                .device
                .inner
                .wait_timeline_bounded(self.semaphore.raw(), last, false, || submitted)
                .is_ok();
        // A nonzero signal observed here proves a real submission retired,
        // even in tests that intentionally drop the queue without waiting.
        #[cfg(test)]
        if drained && last != 0 {
            if let Some(activity) = &self.activity {
                activity.ran();
            }
        }
        if !drained {
            // Both sides of the wait must stay alive, including the command
            // pool and device that the timeline owner holds open.
            std::mem::forget(std::mem::take(&mut state.flying));
            std::mem::forget(Arc::clone(&self.semaphore));
        } else if !self.device.inner.is_lost() {
            unsafe { raw.destroy_command_pool(state.pool, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On every device with a second queue, a batch copies upload storage
    /// into device storage byte for byte, each run signalling a word of its
    /// own, and completes at its value; a device without one forms no
    /// transfer queue. It prints the rate of a batch of the whole buffer.
    #[test]
    fn a_batch_lands_its_runs_and_signals() {
        for description in crate::test_devices() {
            let device = Device::open(description.info.uuid, crate::unbounded_stores(&description.info), &Default::default()).expect("a device meeting the floor opens");
            let queue = TransferQueue::new(&device);
            assert_eq!(queue.is_ok(), device.has_side_queue(), "{}: a transfer queue exactly where a side queue is", description.info.name);
            let Ok(queue) = queue else {
                continue;
            };
            let own = device.own();
            let bytes = 8u64 << 20;
            let destination = device.allocate(bytes, 256, &own).expect("device storage");
            let source = device.allocate_upload(bytes, 256, &own).expect("upload storage");
            let pattern = (0..bytes).map(|at| (at % 251) as u8 ^ (at >> 20) as u8).collect::<Vec<_>>();
            device.write(&source, 0, &pattern).unwrap();
            // The source's second half to the destination's start and its
            // first half after, each run signalling a word of its own.
            let half = bytes / 2;
            let words = device.allocate_upload(8, 256, &own).expect("signal words");
            device.write(&words, 0, &[0; 8]).unwrap();
            queue
                .copy(&[
                    TransferItem::Run(TransferRun {
                        source: TransferEnd(&source, half),
                        destination: TransferEnd(&destination, 0),
                        bytes: half,
                    }),
                    TransferItem::Signal { word: TransferEnd(&words, 0), value: 7 },
                    TransferItem::Run(TransferRun {
                        source: TransferEnd(&source, 0),
                        destination: TransferEnd(&destination, half),
                        bytes: half,
                    }),
                    TransferItem::Signal { word: TransferEnd(&words, 4), value: 9 },
                ], 1)
                .unwrap();
            assert!(queue.wait(1, Duration::from_secs(10)).unwrap(), "{}: the batch completes", description.info.name);
            let mut signalled = [0u8; 8];
            device.read(&words, 0, &mut signalled).unwrap();
            assert_eq!(signalled, [7, 0, 0, 0, 9, 0, 0, 0], "{}: each signal is written", description.info.name);
            let mut landed = vec![0u8; bytes as usize];
            device.read(&destination, 0, &mut landed).unwrap();
            let expected = pattern[half as usize..].iter().chain(&pattern[..half as usize]).copied().collect::<Vec<_>>();
            assert!(landed == expected, "{}: the runs land byte for byte", description.info.name);
            // Back to host storage: the destination's first 4 KiB.
            let back = device.allocate_upload(4096, 256, &own).expect("upload storage");
            let run = TransferRun { source: TransferEnd(&destination, 0), destination: TransferEnd(&back, 0), bytes: 4096 };
            queue.copy(&[TransferItem::Run(run)], 2).unwrap();
            assert!(queue.wait(2, Duration::from_secs(10)).unwrap());
            let mut returned = vec![0u8; 4096];
            device.read(&back, 0, &mut returned).unwrap();
            assert!(returned == expected[..4096], "{}: the device's bytes return to the host", description.info.name);
            let started = std::time::Instant::now();
            let run = TransferRun { source: TransferEnd(&source, 0), destination: TransferEnd(&destination, 0), bytes };
            queue.copy(&[TransferItem::Run(run)], 3).unwrap();
            assert!(queue.wait(3, Duration::from_secs(10)).unwrap());
            eprintln!(
                "{}: transfer of {} MiB at {:.2} GB/s",
                description.info.name,
                bytes >> 20,
                bytes as f64 / started.elapsed().as_secs_f64() / 1e9
            );
        }
    }

    /// GPU-side cross-queue timeline synchronization on devices with a side
    /// queue:
    /// 1. Producer publication before consumer read: `TransferQueue::copy` on
    ///    `side_family` writes `mid`, and a compute-queue `DirectBatch`
    ///    immediately waits on `(queue.semaphore(), 1)` via
    ///    `wait_device_semaphore` (no host wait!) and copies `mid -> dst`.
    /// 2. Consumer retirement before slot reuse: `TransferQueue::copy_after` on
    ///    `side_family` waits on `compute_sub.timeline_wait()` before
    ///    overwriting `mid` with a second pattern, leaving `dst` intact with
    ///    the first pattern and `mid` holding the second.
    #[test]
    fn gpu_side_queue_semaphore_orders_producer_before_consumer_and_retires_before_reuse() {
        for description in crate::test_devices() {
            let device = Device::open(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            )
            .expect("a device meeting the floor opens");
            if !device.has_side_queue() {
                continue;
            }
            let queue = std::sync::Arc::new(TransferQueue::new(&device).expect("side queue opens transfer queue"));
            let own = device.own();
            let bytes = 4u64 << 20;
            let src1 = device.allocate_upload(bytes, 256, &own).expect("src1 upload");
            let src2 = device.allocate_upload(bytes, 256, &own).expect("src2 upload");
            let mid = device.allocate(bytes, 256, &own).expect("mid device");
            let dst = device.allocate(bytes, 256, &own).expect("dst device");
            let pat1: Vec<u8> = (0..bytes).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
            let pat2: Vec<u8> = (0..bytes).map(|i| ((i * 13 + 91) & 0xff) as u8).collect();
            device.write(&src1, 0, &pat1).unwrap();
            device.write(&src2, 0, &pat2).unwrap();

            // 1. Producer on side_family copies src1 -> mid (timeline value 1).
            queue
                .copy(
                    &[TransferItem::Run(TransferRun {
                        source: TransferEnd(&src1, 0),
                        destination: TransferEnd(&mid, 0),
                        bytes,
                    })],
                    1,
                )
                .unwrap();

            // 2. Consumer on compute queue waits on (queue.semaphore(), 1) on GPU
            //    (zero host wait!) and copies mid -> dst.
            let mut batch = crate::direct::DirectBatch::unmeasured(&device).unwrap();
            batch.wait_device_semaphore_owned(
                queue.semaphore(),
                1,
                queue.semaphore_owner() as std::sync::Arc<dyn std::any::Any + Send + Sync>,
            );
            batch
                .transfer(&[(TransferEnd(&mid, 0), TransferEnd(&dst, 0), bytes)], &[])
                .unwrap();
            let compute_sub = batch.commit().unwrap();

            // 3. Producer reuses `mid` on side_family ONLY after compute reader
            //    retires (`compute_sub.timeline_wait()`).
            queue
                .copy_after(
                    &[TransferItem::Run(TransferRun {
                        source: TransferEnd(&src2, 0),
                        destination: TransferEnd(&mid, 0),
                        bytes,
                    })],
                    2,
                    &[compute_sub.timeline_wait()],
                    Vec::new(),
                )
                .unwrap();

            assert!(queue.wait(2, Duration::from_secs(10)).unwrap());
            compute_sub.finish().unwrap();

            let mut got_dst = vec![0u8; bytes as usize];
            let mut got_mid = vec![0u8; bytes as usize];
            device.read(&dst, 0, &mut got_dst).unwrap();
            device.read(&mid, 0, &mut got_mid).unwrap();
            assert!(got_dst == pat1, "{}: compute read saw exact pat1 before reuse", description.info.name);
            assert!(got_mid == pat2, "{}: mid holds pat2 after consumer retired", description.info.name);
        }
    }

    /// Same-queue `copy_after` waiting on a previous fence of the same
    /// `TransferQueue` retains `semaphore_owner()` (`Arc<TimelineSemaphore>`)
    /// rather than `Arc<TransferQueue>`, so dropping all external owners drops
    /// `TransferQueue` cleanly with zero `Arc` cycle.
    #[test]
    fn same_queue_copy_after_drops_queue_without_arc_cycle() {
        for description in crate::test_devices() {
            let device = Device::open(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            )
            .expect("a device meeting the floor opens");
            let Ok(queue) = TransferQueue::new(&device) else {
                continue;
            };
            let queue = Arc::new(queue);
            let weak_queue = Arc::downgrade(&queue);
            let weak_sem = Arc::downgrade(&queue.semaphore_owner());

            let own = device.own();
            let bytes = 4096u64;
            let src = device.allocate_upload(bytes, 256, &own).expect("src");
            let dst = device.allocate(bytes, 256, &own).expect("dst");
            queue
                .copy(
                    &[TransferItem::Run(TransferRun {
                        source: TransferEnd(&src, 0),
                        destination: TransferEnd(&dst, 0),
                        bytes,
                    })],
                    1,
                )
                .unwrap();
            queue
                .copy_after(
                    &[TransferItem::Run(TransferRun {
                        source: TransferEnd(&src, 0),
                        destination: TransferEnd(&dst, 0),
                        bytes,
                    })],
                    2,
                    &[(queue.semaphore(), 1)],
                    vec![queue.semaphore_owner() as WaitOwner],
                )
                .unwrap();

            // Dropping external `Arc<TransferQueue>` must drop the queue (waiting
            // on value 2) and release `TimelineSemaphore` with zero cycle.
            drop(queue);
            assert!(
                weak_queue.upgrade().is_none(),
                "{}: same-queue copy_after must not retain Arc<TransferQueue> cycle",
                description.info.name
            );
            assert!(
                weak_sem.upgrade().is_none(),
                "{}: TimelineSemaphore must drop once TransferQueue drops",
                description.info.name
            );
        }
    }

    /// Cross-queue `wait_device_semaphore_owned` with `TimelineSemaphore` (and
    /// any `WaitOwner` that owns a `Device` handle) must neither leak
    /// `TimelineSemaphore`/`Inner` across `Device` drop nor self-deadlock on
    /// `Inner::recording` when retirement drops the last `Opened` handle.
    #[test]
    fn cross_queue_wait_owner_retires_without_cycle_or_reentrant_deadlock() {
        for description in crate::test_devices() {
            let weak_sem;
            {
                let device = Device::open(
                    description.info.uuid,
                    crate::unbounded_stores(&description.info),
                    &Default::default(),
                )
                .expect("a device meeting the floor opens");
                let Ok(queue) = TransferQueue::new(&device) else {
                    continue;
                };
                weak_sem = Arc::downgrade(&queue.semaphore_owner());
                let own = device.own();
                let bytes = 4096u64;
                let src = device.allocate_upload(bytes, 256, &own).expect("src");
                let dst = device.allocate(bytes, 256, &own).expect("dst");
                queue
                    .copy(
                        &[TransferItem::Run(TransferRun {
                            source: TransferEnd(&src, 0),
                            destination: TransferEnd(&dst, 0),
                            bytes,
                        })],
                        1,
                    )
                    .unwrap();

                let mut batch = crate::direct::DirectBatch::unmeasured(&device).unwrap();
                batch.wait_device_semaphore_owned(
                    queue.semaphore(),
                    1,
                    queue.semaphore_owner() as WaitOwner,
                );
                // Also attach a `Device`-owning wait owner to verify that
                // `retire_up_to` drops wait owners after unlocking `recording`
                // instead of self-deadlocking in `Opened::drop`.
                let second_open = Device::open(
                    description.info.uuid,
                    crate::unbounded_stores(&description.info),
                    &Default::default(),
                )
                .expect("second open shares logical device");
                batch.wait_device_semaphore_owned(
                    queue.semaphore(),
                    1,
                    Arc::new(second_open) as WaitOwner,
                );
                let sub = batch.commit().unwrap();
                sub.finish().unwrap();
                drop(sub);
                drop(queue);
            }
            assert!(
                weak_sem.upgrade().is_none(),
                "{}: TimelineSemaphore must drop when Device and TransferQueue drop",
                description.info.name
            );

            // Reopening and recording on the device immediately afterward must
            // complete without deadlocking on `Inner::recording`.
            let device = Device::open(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            )
            .expect("reopen succeeds after retirement");
            let own = device.own();
            let buf = device.allocate(4096, 256, &own).expect("buf");
            let mut out = vec![0u8; 4096];
            device.read(&buf, 0, &mut out).unwrap();
        }
    }

    /// Pure hazard-tracking test for [`TransferBarrierTracker`]: disjoint
    /// copies emit zero intra-batch barriers; RAW (`A -> B` then `B -> C`),
    /// WAR, WAW, and signals following copies emit the minimal barrier and
    /// reset tracked spans so subsequent non-overlapping copies run cleanly.
    #[test]
    fn transfer_barrier_tracker_detects_raw_war_waw_and_elides_disjoint_barriers() {
        use ash::vk::Handle;

        let host = vk::Buffer::from_raw(1);
        let scratch = vk::Buffer::from_raw(2);
        let bank = vk::Buffer::from_raw(3);
        let commits = vk::Buffer::from_raw(4);
        let region = |src_offset, dst_offset, size| vk::BufferCopy { src_offset, dst_offset, size };

        // 1. Disjoint Phase-1 H2D copies (`host -> scratch`) emit zero barriers.
        let mut tracker = TransferBarrierTracker::new();
        assert!(!tracker.record_copy(host, scratch, region(0, 0, 589_824)));
        assert!(!tracker.record_copy(host, scratch, region(589_824, 589_824, 589_824)));
        assert!(!tracker.record_copy(host, scratch, region(1_179_648, 1_179_648, 589_824)));

        // 2. First Phase-2 D2D copy (`scratch -> bank`) reads a region written
        //    in Phase 1 -> RAW hazard requires one barrier and resets tracking.
        assert!(tracker.record_copy(scratch, bank, region(0, 0, 589_824)));
        // Subsequent Phase-2 copies on disjoint scratch/bank slices need no
        // additional barrier because the RAW barrier already flushed Phase 1.
        assert!(!tracker.record_copy(scratch, bank, region(589_824, 589_824, 589_824)));

        // 3. Signal (`commits` fill) follows all copies before it -> requires
        //    one barrier, and a second disjoint signal immediately after needs
        //    no barrier.
        assert!(tracker.record_signal(commits, 0, 4));
        assert!(!tracker.record_signal(commits, 4, 4));
        // Overlapping signal on the same word (WAW) requires a barrier.
        assert!(tracker.record_signal(commits, 4, 4));

        // 4. WAR: copy writing a span previously read by an earlier copy.
        let mut war = TransferBarrierTracker::new();
        assert!(!war.record_copy(scratch, bank, region(0, 0, 4096)));
        assert!(war.record_copy(host, scratch, region(0, 2048, 4096)));

        // 5. WAW: two copies writing overlapping destination spans.
        let mut waw = TransferBarrierTracker::new();
        assert!(!waw.record_copy(host, bank, region(0, 0, 4096)));
        assert!(waw.record_copy(host, bank, region(4096, 2048, 4096)));
    }

    /// Regression for #587 / #201: a single `TransferQueue` batch containing
    /// Phase-1 H2D copies (`host -> scratch`) followed by Phase-2 D2D seed
    /// copies (`scratch -> bank`) and per-record `Signal` fills must emit a
    /// `TRANSFER_WRITE -> TRANSFER_READ | TRANSFER_WRITE` barrier between the
    /// phases (zero `SYNC-HAZARD-READ-AFTER-WRITE` under Vulkan sync
    /// validation and zero stale/poison bytes copied into `bank`). Also tests
    /// the single-queue `DirectBatch::transfer` path.
    #[test]
    fn intra_batch_h2d_then_d2d_chain_and_signals_land_cleanly() {
        for description in crate::test_devices() {
            let device = Device::open(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            )
            .expect("a device meeting the floor opens");
            let own = device.own();
            let chunk = 589_824u64;
            let experts = 4u64;
            let total = chunk * experts;
            let host_src = device.allocate_upload(total, 256, &own).expect("host_src");
            let poison_src = device.allocate_upload(total, 256, &own).expect("poison_src");
            let scratch = device.allocate(total, 256, &own).expect("scratch");
            let bank = device.allocate(total, 256, &own).expect("bank");
            let commits = device.allocate_upload(experts * 8, 256, &own).expect("commits");

            let poison = vec![0xFFu8; total as usize];
            device.write(&poison_src, 0, &poison).unwrap();
            let expected: Vec<u8> = (0..total)
                .map(|i| ((i.wrapping_mul(31) ^ 0x5A) & 0x7F) as u8)
                .collect();
            device.write(&host_src, 0, &expected).unwrap();

            if let Ok(queue) = TransferQueue::new(&device) {
                // Pre-fill scratch with 0xFF poison before testing the chain.
                queue
                    .copy(
                        &[TransferItem::Run(TransferRun {
                            source: TransferEnd(&poison_src, 0),
                            destination: TransferEnd(&scratch, 0),
                            bytes: total,
                        })],
                        1,
                    )
                    .unwrap();
                assert!(queue.wait(1, Duration::from_secs(10)).unwrap());

                // Phase 1: Host -> Scratch (H2D)
                // Phase 2: Scratch -> Bank (D2D) + Signal(commits)
                let mut items = Vec::with_capacity((experts * 3) as usize);
                for e in 0..experts {
                    items.push(TransferItem::Run(TransferRun {
                        source: TransferEnd(&host_src, e * chunk),
                        destination: TransferEnd(&scratch, e * chunk),
                        bytes: chunk,
                    }));
                }
                for e in 0..experts {
                    items.push(TransferItem::Run(TransferRun {
                        source: TransferEnd(&scratch, e * chunk),
                        destination: TransferEnd(&bank, e * chunk),
                        bytes: chunk,
                    }));
                    items.push(TransferItem::Signal {
                        word: TransferEnd(&commits, e * 4),
                        value: 0x100 + e as u32,
                    });
                }
                queue.copy(&items, 2).unwrap();
                assert!(queue.wait(2, Duration::from_secs(10)).unwrap());

                let mut got = vec![0u8; total as usize];
                device.read(&bank, 0, &mut got).unwrap();
                assert!(got == expected, "{}: TransferQueue H2D->D2D chain landed byte-for-byte", description.info.name);
                let mut words = vec![0u8; (experts * 4) as usize];
                device.read(&commits, 0, &mut words).unwrap();
                for e in 0..experts {
                    let word = u32::from_le_bytes(words[(e * 4) as usize..((e + 1) * 4) as usize].try_into().unwrap());
                    assert_eq!(word, 0x100 + e as u32, "{}: signal word {e} written", description.info.name);
                }
            }

            // Also verify `DirectBatch::transfer` handles intra-batch H2D->D2D + word signals.
            let mut batch = crate::direct::DirectBatch::unmeasured(&device).unwrap();
            batch
                .transfer(
                    &[
                        (TransferEnd(&poison_src, 0), TransferEnd(&scratch, 0), chunk),
                        (TransferEnd(&host_src, 0), TransferEnd(&scratch, 0), chunk),
                        (TransferEnd(&scratch, 0), TransferEnd(&bank, 0), chunk),
                    ],
                    &[(TransferEnd(&commits, 0), 0xDEAD_BEEF_CAFE_BABEu64)],
                )
                .unwrap();
            batch.commit().unwrap().finish().unwrap();

            let mut got = vec![0u8; chunk as usize];
            device.read(&bank, 0, &mut got).unwrap();
            assert!(got == expected[..chunk as usize], "{}: DirectBatch::transfer chain landed byte-for-byte", description.info.name);
            let mut word = [0u8; 8];
            device.read(&commits, 0, &mut word).unwrap();
            assert_eq!(u64::from_le_bytes(word), 0xDEAD_BEEF_CAFE_BABEu64);
        }
    }
}
