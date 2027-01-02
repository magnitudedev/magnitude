//! One opened Vulkan device (§8.1–§8.5): the logical device with exactly
//! the floor's features plus the gated ones it has, one queue (compute-only
//! when the device has such a family) and, where the family has one, a
//! second that runs transfers and zeroes pool blocks, a timeline semaphore that
//! numbers every submission, the block allocator, and host access to
//! storage.

use crate::device_info::{self, Description, DeviceInfo, FormationTarget, Probed, Properties};
use crate::instance::{Instance, LoaderError};
use crate::memory::{Buffer, DevicePools, Memory, MemoryStores, Pool, Range};
use ash::vk;
use seismic_compiler::errors::ExecutionError;
use seismic_memory::entry::{Charge, Entry};
use seismic_native_target::GateOpening;
use std::ffi::CStr;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard, Weak};
use std::time::{Duration, Instant};

/// Map a Vulkan call's failure: device loss is its own error.
pub(crate) fn call<T>(result: Result<T, vk::Result>, what: &str) -> Result<T, ExecutionError> {
    result.map_err(|error| match error {
        vk::Result::ERROR_DEVICE_LOST => ExecutionError::DeviceLost(format!("{what}: {error}")),
        other => ExecutionError::SubmissionFailed(format!("{what} failed: {other}")),
    })
}

/// Lock-free snapshot of queue/recording state logged alongside Vulkan
/// capacity/object refusals so no `VK_ERROR_OUT_OF_*` or
/// `VK_ERROR_TOO_MANY_OBJECTS` failure is ever silent.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SubmissionDiagnostics {
    pub(crate) in_flight_submissions: u64,
    pub(crate) retired_len: usize,
    pub(crate) timestamp_slabs: usize,
}

fn is_refusal_vk_result(error: vk::Result) -> bool {
    matches!(
        error,
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
            | vk::Result::ERROR_MEMORY_MAP_FAILED
            | vk::Result::ERROR_TOO_MANY_OBJECTS
    )
}

fn log_vk_error(
    error: vk::Result,
    what: &str,
    required: u64,
    memory: &Memory,
    diagnostics: Option<SubmissionDiagnostics>,
) {
    if is_refusal_vk_result(error) {
        let budget = memory.memory_budget();
        let diag = diagnostics.unwrap_or_default();
        tracing::warn!(
            call = what,
            vk_result = ?error,
            required,
            objects = memory.objects(),
            object_limit = memory.object_limit(),
            in_flight_submissions = diag.in_flight_submissions,
            retired_len = diag.retired_len,
            timestamp_slabs = diag.timestamp_slabs,
            heap_budget = budget.heap_budget_bytes,
            heap_usage = budget.heap_usage_bytes,
            "Vulkan call refused",
        );
    } else {
        tracing::debug!(
            call = what,
            vk_result = ?error,
            required,
            objects = memory.objects(),
            object_limit = memory.object_limit(),
            "Vulkan call returned error",
        );
    }
}

/// Map a Vulkan call that allocates, maps, or backs device/host memory or
/// command objects on an open logical device: device loss stays `DeviceLost`,
/// memory/object exhaustion maps to `DeviceRefused` (logging full submission
/// and heap diagnostics at `warn`), and any other error goes through `fallback`.
pub(crate) fn memory_call<T>(
    result: Result<T, vk::Result>,
    what: &str,
    required: u64,
    inner: &Inner,
    fallback: fn(String) -> ExecutionError,
) -> Result<T, ExecutionError> {
    memory_call_with_reading(
        result,
        what,
        required,
        &inner.memory,
        Some(inner.submission_diagnostics()),
        || {
            let budget = inner.memory.memory_budget();
            seismic_compiler::errors::RefusalReading::HeapBudget {
                budget: budget.heap_budget_bytes,
                usage: budget.heap_usage_bytes,
            }
        },
        fallback,
    )
}

/// Map a Vulkan memory call targeting a specific Vulkan `heap`: preserves
/// non-device-local heap identity (`RefusalReading::HeapReserve`) on
/// `VK_ERROR_OUT_OF_DEVICE_MEMORY` instead of misreporting `device_heaps` VRAM.
pub(crate) fn memory_call_on_heap<T>(
    result: Result<T, vk::Result>,
    what: &str,
    required: u64,
    heap: u32,
    memory: &Memory,
    fallback: fn(String) -> ExecutionError,
) -> Result<T, ExecutionError> {
    memory_call_with_reading(
        result,
        what,
        required,
        memory,
        None,
        || memory.heap_refusal_reading(heap),
        fallback,
    )
}

fn memory_call_with_reading<T>(
    result: Result<T, vk::Result>,
    what: &str,
    required: u64,
    memory: &Memory,
    diagnostics: Option<SubmissionDiagnostics>,
    device_oom_reading: impl FnOnce() -> seismic_compiler::errors::RefusalReading,
    fallback: fn(String) -> ExecutionError,
) -> Result<T, ExecutionError> {
    result.map_err(|error| {
        if error == vk::Result::ERROR_DEVICE_LOST {
            memory.invalidate_instance();
        }
        log_vk_error(error, what, required, memory, diagnostics);
        classify_vk_error(
            error,
            what,
            required,
            device_oom_reading,
            || (memory.object_limit(), memory.objects()),
            fallback,
        )
    })
}

fn classify_vk_error(
    error: vk::Result,
    what: &str,
    required: u64,
    device_oom_reading: impl FnOnce() -> seismic_compiler::errors::RefusalReading,
    objects: impl FnOnce() -> (u64, u64),
    fallback: fn(String) -> ExecutionError,
) -> ExecutionError {
    match error {
        vk::Result::ERROR_DEVICE_LOST => ExecutionError::DeviceLost(format!("{what}: {error}")),
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => ExecutionError::DeviceRefused {
            required,
            reading: device_oom_reading(),
        },
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_MEMORY_MAP_FAILED => {
            ExecutionError::DeviceRefused {
                required,
                reading: seismic_compiler::errors::RefusalReading::Host,
            }
        }
        vk::Result::ERROR_TOO_MANY_OBJECTS => {
            let (limit, held) = objects();
            ExecutionError::DeviceRefused {
                required,
                reading: seismic_compiler::errors::RefusalReading::MemoryObjects { limit, held },
            }
        }
        other => fallback(format!("{what} failed: {other}")),
    }
}

/// Queries allocated per shared timestamp query pool slab for 2-query
/// [`crate::direct::Measured`] batches (512 concurrent submissions per slab,
/// ~8 KiB GPU memory), eliminating per-submission `vkCreateQueryPool` /
/// `vkDestroyQueryPool` driver BO churn.
pub(crate) const TIMESTAMP_SLAB_QUERIES: u32 = 1024;

/// Minimum pooled primary command buffers retained across queue drains so
/// bursty multi-submission steps never churn `vkAllocateCommandBuffers` /
/// `vkFreeCommandBuffers`.
const MIN_FREE_COMMANDS: usize = 64;

/// Minimum pooled argument chunks retained across queue drains, matched 1:1
/// with [`MIN_FREE_COMMANDS`] (up to 64 × 256 KiB = 16 MiB allocated strictly
/// on demand) so streamed MoE multi-park steps reuse pooled argument chunks
/// across concurrent submissions with zero mid-submit upload churn once the
/// expert bank fills VRAM.
const MIN_FREE_CHUNKS: usize = MIN_FREE_COMMANDS;

/// Structural retention cap for submission free lists (`free_queries`): one
/// ready resource for the next submission plus one per active in-flight
/// submission (`recording.retired.len()`).
fn free_cap(in_flight: usize) -> usize {
    in_flight.saturating_add(1)
}

/// Retention cap for pooled primary command buffers: [`free_cap`] with a
/// [`MIN_FREE_COMMANDS`] steady-state floor.
fn free_command_cap(in_flight: usize) -> usize {
    free_cap(in_flight).max(MIN_FREE_COMMANDS)
}

/// Retention cap for pooled argument chunks: [`free_cap`] with a
/// [`MIN_FREE_CHUNKS`] steady-state floor.
fn free_chunk_cap(in_flight: usize) -> usize {
    free_cap(in_flight).max(MIN_FREE_CHUNKS)
}

/// Drain excess entries beyond `cap` from the tail so steady-state low-index
/// entries remain pooled and overflow entries are released first.
fn trim_to_cap<T>(pool: &mut Vec<T>, cap: usize) -> Vec<T> {
    if pool.len() > cap {
        pool.drain(cap..).collect()
    } else {
        Vec::new()
    }
}

/// Why a device could not be opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenError {
    Loader(LoaderError),
    /// No physical device has the requested UUID any more.
    Missing,
    /// The device does not meet the floor.
    Floor(String),
    /// Creating the device or one of its objects failed.
    Creation(String),
    /// Creating the device or initializing its queue failed with
    /// `VK_ERROR_DEVICE_LOST` (for example during or after a GPU driver
    /// timeout / Windows WDDM TDR reset).
    DeviceLost(String),
    /// Creating the device or one of its objects failed for want of memory
    /// (`VK_ERROR_OUT_OF_DEVICE_MEMORY`, `VK_ERROR_OUT_OF_HOST_MEMORY`), or
    /// as another holds what it needs (`VK_ERROR_TOO_MANY_OBJECTS`): opening
    /// it later may succeed.
    Busy(String),
}

impl OpenError {
    /// An open's own allocation or submission that failed: device loss stays
    /// [`Self::DeviceLost`]; for want of memory, [`Self::Busy`].
    fn of(error: ExecutionError) -> Self {
        match error {
            ExecutionError::DeviceLost(_) => Self::DeviceLost(error.to_string()),
            other if other.capacity_refusal().is_some() => Self::Busy(other.to_string()),
            other => Self::Creation(other.to_string()),
        }
    }

    /// Why the device does not meet the floor, when that is the error: the
    /// reason discovery reports as the device's unavailability.
    pub fn floor_reason(&self) -> Option<String> {
        match self {
            Self::Floor(reason) => Some(reason.clone()),
            Self::Loader(_)
            | Self::Missing
            | Self::Creation(_)
            | Self::DeviceLost(_)
            | Self::Busy(_) => None,
        }
    }
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loader(error) => write!(f, "{error}"),
            Self::Missing => f.write_str("the Vulkan device is no longer present"),
            Self::Creation(reason) | Self::DeviceLost(reason) | Self::Busy(reason) => {
                write!(f, "opening the Vulkan device failed: {reason}")
            }
            Self::Floor(reason) => write!(f, "the Vulkan device does not meet the floor: {reason}"),
        }
    }
}

impl std::error::Error for OpenError {}

/// Staging of transfers to and from unmapped device storage.
struct Staging {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    range: Range,
    /// Timeline value of the last submitted transfer using this staging
    /// command buffer and range; 0 when no submission is in flight.
    last_value: u64,
}

/// One step of unmapped device storage staged on the first queue
/// (`Device::transfer`).
enum Staged {
    /// A copy from the staging range into the storage.
    Upload(vk::BufferCopy),
    /// A copy from the storage into the staging range.
    Download(vk::BufferCopy),
    /// Zero over the whole storage, whose bytes are whole words.
    Zero,
}

/// Derive the Vulkan staging buffer size (bytes) from the device's local VRAM
/// capacity (`device_local_bytes`) or probed `LinkCurve::due_depth_bytes`,
/// bounded to `[1 MiB, 64 MiB]` and aligned to 256 bytes so small GPUs never
/// pin an oversized 16 MiB staging buffer.
pub(crate) fn staging_bytes_for_device(device_local_bytes: u64, due_depth_bytes: Option<u64>) -> u64 {
    let target = match due_depth_bytes {
        Some(due) if due > 0 => due,
        _ if device_local_bytes > 0 => device_local_bytes / 1024,
        _ => 16 << 20,
    };
    let clamped = target.clamp(1 << 20, 64 << 20);
    clamped - (clamped % 256)
}

#[cfg(test)]
mod m14_vulkan_staging_tests {
    use super::*;

    #[test]
    fn vulkan_staging_bytes_scales_with_device_vram_and_due_depth() {
        // 4 GiB GPU -> 4 MiB staging (not pinned 16 MiB).
        assert_eq!(staging_bytes_for_device(4u64 << 30, None), 4 << 20);
        // 24 GiB GPU -> 24 MiB staging.
        assert_eq!(staging_bytes_for_device(24u64 << 30, None), 24 << 20);
        // Explicit LinkCurve::due_depth_bytes (32 MiB) takes precedence.
        assert_eq!(staging_bytes_for_device(24u64 << 30, Some(32 << 20)), 32 << 20);
    }
}

/// A slice of a timestamp `vk::QueryPool`: either a 2-query slot sub-allocated
/// from a shared device slab (returned to `Recording::free_measured_slices` on
/// retirement) or a dedicated variable-length pool for [`crate::direct::Timed`]
/// batches.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum QuerySlice {
    Slab { pool: vk::QueryPool, first: u32 },
    Dedicated { pool: vk::QueryPool, count: u32 },
}

impl QuerySlice {
    pub(crate) const fn pool(self) -> vk::QueryPool {
        match self {
            Self::Slab { pool, .. } | Self::Dedicated { pool, .. } => pool,
        }
    }

    pub(crate) const fn first(self) -> u32 {
        match self {
            Self::Slab { first, .. } => first,
            Self::Dedicated { .. } => 0,
        }
    }

    pub(crate) const fn count(self) -> u32 {
        match self {
            Self::Slab { .. } => 2,
            Self::Dedicated { count, .. } => count,
        }
    }
}

/// Resources of one submission (or of a dropped graph), reusable once the
/// timeline reaches `value`.
pub(crate) struct Retired {
    pub(crate) value: u64,
    pub(crate) command: Option<RetiredCommand>,
    pub(crate) queries: Option<QuerySlice>,
    pub(crate) arguments: Vec<Range>,
    /// Owners of device-signalled semaphores waited on by this submission
    /// (e.g. `Arc<TimelineSemaphore>`), kept alive until `value` completes so the
    /// waited `vk::Semaphore` is never destroyed while a submission is parked
    /// behind a host gate or in flight on the GPU.
    pub(crate) _wait_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
}

/// Detached retirement payloads whose destructors must run after
/// `Inner::recording` is unlocked: dropping an `Arc<Opened>` calls
/// `Opened::drop -> retire_completed_best_effort`, and arbitrary
/// `_wait_owners` may hold `Device` / `Opened` / `TransferQueue` handles.
#[derive(Default)]
struct DeferredRetirement {
    wait_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
    opens: Vec<Arc<Opened>>,
}

impl DeferredRetirement {
    fn is_empty(&self) -> bool {
        self.wait_owners.is_empty() && self.opens.is_empty()
    }
}

pub(crate) enum RetiredCommand {
    /// A batch's primary buffer, pooled for reuse.
    Primary(vk::CommandBuffer),
    /// A graph's secondary buffer and the sharded secondary pool it belongs to.
    Secondary {
        pool: vk::CommandPool,
        command: vk::CommandBuffer,
    },
}

/// Maximum live secondary command buffers allocated from one dedicated graph
/// `VkCommandPool`. Sharding long-lived graph secondary command buffers apart
/// from the transient primary-CB pool prevents any single `VkCommandPool` from
/// hitting driver-internal per-pool memory limits (such as Intel `igvk64.dll`
/// returning `VK_ERROR_OUT_OF_HOST_MEMORY` on `vkBeginCommandBuffer` /
/// `vkEndCommandBuffer` when hundreds of secondary CBs share one pool).
const SECONDARY_POOL_CAPACITY: usize = 64;

struct SecondaryPool {
    pool: vk::CommandPool,
    live: usize,
}

/// Maximum 2-query slots per slab (`TIMESTAMP_SLAB_QUERIES / 2 = 512`),
/// tracked in an inline `[u64; 8]` free bitmap (1 = free, 0 = live).
const MAX_SLAB_SLOTS: usize = (TIMESTAMP_SLAB_QUERIES / 2) as usize;
const SLAB_BITMAP_WORDS: usize = MAX_SLAB_SLOTS / 64;

/// One shared timestamp query pool slab and its inline free-slot bitmap.
/// A slab is fully idle iff `live == 0`.
struct TimestampSlab<P> {
    pool: P,
    /// Bit `slot` is `1` when 2-query slot `slot` is free, `0` when live.
    free: [u64; SLAB_BITMAP_WORDS],
    live: u16,
}

/// Bounded sub-allocator of 2-query timestamp slices over shared slab pools:
/// allocates from low-index slabs first in O(1) via `trailing_zeros()`,
/// rejects unknown pools and duplicate releases as invariant violations,
/// retains one warm slab across queue drains, and reclaims any fully idle
/// (`live == 0`) overflow slabs on retirement.
struct TimestampSlabs<P> {
    slabs: Vec<TimestampSlab<P>>,
    queries_per_slab: u32,
}

impl<P: Copy + Eq> TimestampSlabs<P> {
    fn new(queries_per_slab: u32) -> Self {
        assert!(
            queries_per_slab >= 2
                && queries_per_slab % 2 == 0
                && (queries_per_slab / 2) as usize <= MAX_SLAB_SLOTS,
            "queries_per_slab ({queries_per_slab}) must be an even count in 2..={TIMESTAMP_SLAB_QUERIES}"
        );
        Self { slabs: Vec::new(), queries_per_slab }
    }

    fn slots_per_slab(&self) -> usize {
        (self.queries_per_slab / 2) as usize
    }

    fn alloc<E>(&mut self, create: impl FnOnce(u32) -> Result<P, E>) -> Result<(P, u32), E> {
        let slots = self.slots_per_slab();
        for slab in &mut self.slabs {
            if usize::from(slab.live) == slots {
                continue;
            }
            for (word_idx, word) in slab.free.iter_mut().enumerate() {
                if *word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    *word &= !(1u64 << bit);
                    slab.live += 1;
                    return Ok((slab.pool, ((word_idx * 64 + bit) * 2) as u32));
                }
            }
            unreachable!("timestamp slab with live < slots must have a free bit");
        }
        let pool = create(self.queries_per_slab)?;
        let mut free = [0u64; SLAB_BITMAP_WORDS];
        for (word_idx, word) in free.iter_mut().enumerate() {
            let valid = slots.saturating_sub(word_idx * 64).min(64);
            *word = match valid {
                0 => 0,
                64 => u64::MAX,
                n => (1u64 << n) - 1,
            };
        }
        // Slot 0 is allocated immediately.
        free[0] &= !1u64;
        self.slabs.push(TimestampSlab { pool, free, live: 1 });
        Ok((pool, 0))
    }

    fn release(&mut self, pool: P, first: u32) {
        assert!(first % 2 == 0, "timestamp slab offset ({first}) must be even");
        let slot = (first / 2) as usize;
        assert!(
            slot < self.slots_per_slab(),
            "timestamp slab slot ({slot}) out of bounds ({})",
            self.slots_per_slab()
        );
        let slab = self
            .slabs
            .iter_mut()
            .find(|slab| slab.pool == pool)
            .expect("timestamp slab release for unknown query pool");
        let mask = 1u64 << (slot % 64);
        let word = &mut slab.free[slot / 64];
        assert!(
            (*word & mask) == 0,
            "timestamp slab slice (offset {first}) released twice"
        );
        *word |= mask;
        slab.live = slab
            .live
            .checked_sub(1)
            .expect("timestamp slab live count underflow");
    }

    fn reclaim_overflow(&mut self, mut destroy: impl FnMut(P)) {
        let mut idx = self.slabs.len();
        while self.slabs.len() > 1 && idx > 0 {
            idx -= 1;
            if self.slabs[idx].live == 0 {
                let slab = self.slabs.remove(idx);
                destroy(slab.pool);
            }
        }
    }

    fn len(&self) -> usize {
        self.slabs.len()
    }

    fn drain_all(&mut self, mut destroy: impl FnMut(P)) {
        for slab in self.slabs.drain(..) {
            destroy(slab.pool);
        }
    }
}

/// Submission-side state recorded under one lock: command buffers, query
/// pools and retired submissions awaiting completion.
pub(crate) struct Recording {
    pub(crate) pool: vk::CommandPool,
    free_commands: Vec<vk::CommandBuffer>,
    /// Sharded command pools dedicated to long-lived `DirectGraph` secondary
    /// command buffers (`SECONDARY_POOL_CAPACITY` live CBs per pool).
    secondary_pools: Vec<SecondaryPool>,
    /// Dedicated variable-size query pools for `Timed` batches.
    free_queries: Vec<(vk::QueryPool, u32)>,
    /// Shared slab query pools (`TIMESTAMP_SLAB_QUERIES` each), retaining one
    /// warm slab and reclaiming fully idle overflow slabs on retirement.
    timestamp_slabs: TimestampSlabs<vk::QueryPool>,
    retired: Vec<(Retired, Weak<Opened>)>,
}

impl Recording {
    /// Return an unused primary command buffer, freeing excess beyond
    /// [`free_command_cap`].
    pub(crate) fn free_command(&mut self, device: &ash::Device, command: vk::CommandBuffer) {
        self.free_commands.push(command);
        let excess = trim_to_cap(&mut self.free_commands, free_command_cap(self.retired.len()));
        if !excess.is_empty() {
            unsafe { device.free_command_buffers(self.pool, &excess) };
        }
    }
}

/// A pooled primary command buffer the device's own work records, retired
/// for reuse when it drops, on every path: at once while nothing was
/// submitted, else once the timeline reaches the submission's value.
struct Primary<'a> {
    device: &'a Device,
    command: vk::CommandBuffer,
    /// The submission's timeline value; 0 until it is submitted.
    value: u64,
}

impl<'a> Primary<'a> {
    fn take(device: &'a Device) -> Result<Self, ExecutionError> {
        let command = device.command(&mut *device.recording()?, vk::CommandBufferLevel::PRIMARY)?;
        Ok(Self { device, command, value: 0 })
    }
}

impl Drop for Primary<'_> {
    fn drop(&mut self) {
        self.device.retire(Retired {
            value: self.value,
            command: Some(RetiredCommand::Primary(self.command)),
            queries: None,
            arguments: Vec::new(),
            _wait_owners: Vec::new(),
        });
    }
}

/// Bytes of one argument chunk.
pub(crate) const ARGUMENT_CHUNK_BYTES: u64 = 256 << 10;

/// Maximum submissions held on the host behind a shut gate before new batches
/// wait on `handover` for room. Large enough for an entire multi-layer model
/// step to enqueue behind its first park, small enough to keep live driver
/// command buffers (and their kernel IB BOs / mappings) bounded so flooding
/// behind a park applies backpressure instead of exhausting driver pools.
pub(crate) const MAX_HELD_SUBMISSIONS: usize = 512;

/// Maximum unretired GPU submissions allowed in flight on the compute queue
/// before opening a new batch waits for the oldest excess submission to finish
/// and retire its command buffer, query slice, and driver DMA resources.
/// Large enough to keep normal measured multi-layer steps pipelined with zero
/// host stalls, small enough to never exhaust WDDM/Vulkan driver submission
/// rings or overflow a single 512-slot timestamp query slab.
pub(crate) const MAX_IN_FLIGHT_SUBMISSIONS: u64 = 128;

/// Timeline value to wait on before opening a new submission when `unblocked`
/// (highest GPU-handed submission not parked behind any host gate) is at least
/// `limit` ahead of `completed`. Returns `None` when within budget.
fn in_flight_wait_target(unblocked: u64, completed: u64, limit: u64) -> Option<u64> {
    if limit == 0 || unblocked.saturating_sub(completed) < limit {
        return None;
    }
    Some(unblocked.saturating_sub(limit - 1))
}

pub(crate) struct Queue {
    raw: vk::Queue,
    /// The device timeline value the next submission takes.
    next: u64,
    /// Highest timeline value handed to `vkQueueSubmit2` whose host gates are
    /// all raised (guaranteed to complete on the GPU without waiting on any
    /// host thread).
    last_unblocked_handed: u64,
    /// Submissions taken but not yet given to the queue, in order, behind
    /// the one [`Self::waiting`] (`Device::submit_with`).
    held: std::collections::VecDeque<Held>,
    /// The gates of the last submission handed to the queue, while the host
    /// has not raised them all, its stamps, and its device timeline value:
    /// the one submission waiting on the host in the driver, with nothing
    /// behind it ([`Inner::release`]).
    waiting: Option<(Vec<(vk::Semaphore, u64)>, Handed, u64)>,
    /// The queue refused the submission of this value: it and every later
    /// one fail with its refusal's error.
    refused: Option<(u64, Refusal)>,
    /// Ranges `(from, through, error)` that failed with a transient capacity
    /// refusal (`ExecutionError::DeviceRefused`, e.g. `vkQueueSubmit2` OOM)
    /// and were never handed to Vulkan. Waiters for values in `from..=through`
    /// observe `error` once `from - 1` completes, without poisoning subsequent
    /// submissions `> through` after VRAM relief.
    transient_refusals: Vec<(u64, u64, ExecutionError)>,
}

impl Queue {
    /// The queue's refusal of `value`, where it refused it or one before
    /// it held ([`Inner::refuse`]).
    fn refused(&self, value: u64) -> Result<(), ExecutionError> {
        if let Some((from, refusal)) = &self.refused {
            if *from <= value {
                return Err(refusal.error().clone());
            }
        }
        if let Some((_, _, error)) = self
            .transient_refusals
            .iter()
            .find(|(from, through, _)| *from <= value && value <= *through)
        {
            return Err(error.clone());
        }
        Ok(())
    }

    /// The highest timeline value `<= value` actually handed to Vulkan (not
    /// part of any transient capacity-refused range). Waiting for this value
    /// guarantees every prior submission has completed without requiring a
    /// dummy `vkQueueSubmit2` under OOM.
    fn wait_target(&self, value: u64) -> u64 {
        let mut target = value;
        while let Some(&(from, _, _)) = self
            .transient_refusals
            .iter()
            .find(|&&(from, through, _)| from <= target && target <= through)
        {
            target = from.saturating_sub(1);
        }
        target
    }

    /// Record a transient capacity refusal covering `value..queue.next` and
    /// drop any held submissions behind it without permanently poisoning the
    /// queue for later retries.
    fn record_transient_refusal(&mut self, value: u64, error: ExecutionError) {
        self.held.clear();
        self.waiting = None;
        let through = self.next.saturating_sub(1);
        if value <= through {
            self.transient_refusals.push((value, through, error));
        }
    }

    /// The device's loss, where the queue refused `value` or one before it
    /// held and could not raise the timeline past them: nothing will ever
    /// reach `value`.
    fn lost(&self, value: u64) -> Result<(), ExecutionError> {
        match &self.refused {
            Some((from, Refusal::Lost(lost))) if *from <= value => Err(lost.clone()),
            _ => Ok(()),
        }
    }

    /// Whether a host-gated submission is currently parked in the driver
    /// (`waiting`) or any later submission is held behind one (`held`).
    fn is_host_gated(&self) -> bool {
        self.waiting.is_some() || !self.held.is_empty()
    }
}

/// How the queue refused submissions ([`Inner::refuse`]).
enum Refusal {
    /// The device timeline was raised past them (or none took a value),
    /// so their waits end, with this error.
    Raised(ExecutionError),
    /// The queue refused raising the timeline too: the device is lost, and
    /// waits on them end at once with its loss.
    Lost(ExecutionError),
}

impl Refusal {
    fn error(&self) -> &ExecutionError {
        match self {
            Self::Raised(error) | Self::Lost(error) => error,
        }
    }
}

/// A submission's way to the device ([`Stamps`]), shared with its
/// `DirectSubmission`.
pub(crate) type Handed = Arc<Stamps>;

/// When a submission reached the device's queue, and, for one handed over
/// while a gate it waits on was shut, when the host raised its last gate.
#[derive(Default)]
pub(crate) struct Stamps {
    /// The instants before and after the `vkQueueSubmit2` that took it,
    /// whether at its commit or at the release of the gate it was held
    /// behind, set once that call succeeded; never for one the queue
    /// refused.
    pub(crate) handed: OnceLock<(Instant, Instant)>,
    /// When the host raised the last of its gates it was handed over
    /// waiting on, and why; never for one handed over with
    /// its gates raised.
    pub(crate) opened: OnceLock<(Instant, GateOpening)>,
}

/// A submission held on the host until its gates are raised.
struct Held {
    command: vk::CommandBuffer,
    value: u64,
    /// Host-signalled gate waits (`HostTimeline<Gate>`), tracked in
    /// `queue.waiting` so no "wait before signal" piles up in the driver.
    waits: Vec<(vk::Semaphore, u64)>,
    /// Device-signalled timeline waits (e.g. `TransferQueue` on `side_family`,
    /// whose signal is already pending in the driver). Passed to
    /// `vkQueueSubmit2` without triggering the host-gate hold.
    device_waits: Vec<(vk::Semaphore, u64)>,
    signals: Vec<(vk::Semaphore, u64)>,
    handed: Handed,
}

/// Block while `queue.held` is at or above `limit` until a release drains
/// entries, the queue refuses, or the device is lost.
fn wait_for_held_room(
    queue: &Mutex<Queue>,
    handover: &Condvar,
    lost: &OnceLock<ExecutionError>,
    limit: usize,
) -> Result<(), ExecutionError> {
    let mut queue = queue.lock().expect("queue lock is never poisoned");
    loop {
        if let Some(error) = lost.get() {
            return Err(error.clone());
        }
        if let Some((_, refusal)) = &queue.refused {
            return Err(refusal.error().clone());
        }
        if queue.held.len() < limit {
            return Ok(());
        }
        queue = handover
            .wait(queue)
            .expect("queue lock is never poisoned");
    }
}

/// Block while any host-gated submission is parked in `queue.waiting` or any
/// submission is held behind one in `queue.held`, until every host gate opens
/// and drains the hold, the queue refuses, or the device is lost.
fn wait_for_host_gates_open(
    queue: &Mutex<Queue>,
    handover: &Condvar,
    lost: &OnceLock<ExecutionError>,
) -> Result<(), ExecutionError> {
    let mut queue = queue.lock().expect("queue lock is never poisoned");
    loop {
        if let Some(error) = lost.get() {
            return Err(error.clone());
        }
        if let Some((_, refusal)) = &queue.refused {
            return Err(refusal.error().clone());
        }
        if !queue.is_host_gated() {
            return Ok(());
        }
        queue = handover
            .wait(queue)
            .expect("queue lock is never poisoned");
    }
}

/// Advance `queue`'s waiting and held submissions using the provided gate
/// query, submit, handover-notify, and refusal hooks.
///
/// `queue.waiting` is only recorded after `submit` succeeds, and is cleared on
/// gate-query failure so a refused submission or failed query never leaves a
/// `HostTimeline` semaphore handle in `queue.waiting` past its owner's drop.
fn release_queue(
    queue: &mut Queue,
    opening: GateOpening,
    mut raised: impl FnMut(&[(vk::Semaphore, u64)]) -> Result<bool, ExecutionError>,
    mut submit: impl FnMut(&Held) -> Result<(), ExecutionError>,
    mut notify: impl FnMut(),
    mut refuse: impl FnMut(&mut Queue, u64, ExecutionError),
) {
    if let Some((gates, _, _)) = &queue.waiting {
        match raised(gates) {
            Ok(true) => {
                let (_, stamps, value) = queue.waiting.take().expect("a waiting submission");
                queue.last_unblocked_handed = queue.last_unblocked_handed.max(value);
                stamps
                    .opened
                    .set((Instant::now(), opening))
                    .expect("a waiting submission opens once");
                notify();
            }
            Ok(false) => {}
            Err(failed) => {
                queue.waiting = None;
                let value = queue.held.front().map_or(queue.next, |held| held.value);
                refuse(queue, value, failed);
                return;
            }
        }
    }
    while let Some(held) = queue.held.front() {
        if queue.waiting.is_some() {
            return;
        }
        let gates_raised = match raised(&held.waits) {
            Ok(raised) => raised,
            Err(failed) => {
                let value = held.value;
                refuse(queue, value, failed);
                return;
            }
        };
        let held = queue.held.pop_front().expect("a held submission is first");
        notify();
        if let Err(refused) = submit(&held) {
            refuse(queue, held.value, refused);
            return;
        }
        if !gates_raised {
            queue.waiting = Some((held.waits, held.handed, held.value));
            return;
        }
        queue.last_unblocked_handed = queue.last_unblocked_handed.max(held.value);
    }
}

/// Whether a staging command pool and buffer range are safe to destroy when an
/// [`Opened`] drops: either no transfer is in flight (`last_value == 0`), the
/// timeline wait confirmed completion, or the device is lost (Vulkan permits
/// destroying objects after `VK_ERROR_DEVICE_LOST`). On a non-`DeviceLost`
/// wait failure, the submission may still be in flight, so destruction is
/// skipped to prevent Vulkan UB/UAF.
fn staging_safe_to_destroy(
    last_value: u64,
    wait: impl FnOnce(u64) -> Result<(), ExecutionError>,
) -> bool {
    last_value == 0
        || match wait(last_value) {
            Ok(()) | Err(ExecutionError::DeviceLost(_)) => true,
            Err(_) => false,
        }
}

/// Wait for and reset a side-queue fence if dirty, clearing `fence_dirty` only
/// once both wait and reset succeed. If `wait` fails, `reset` is skipped so a
/// fence with a pending signal operation is never reset.
fn clean_dirty_fence(
    fence_dirty: &mut bool,
    wait: impl FnOnce() -> Result<(), ExecutionError>,
    reset: impl FnOnce() -> Result<(), ExecutionError>,
) -> Result<(), ExecutionError> {
    if !*fence_dirty {
        return Ok(());
    }
    wait()?;
    reset()?;
    *fence_dirty = false;
    Ok(())
}

/// Poll interval for bounded Vulkan waits (`vkWaitSemaphores` /
/// `vkWaitForFences`): short enough that device loss observed by another
/// thread or a silent Windows WDDM `Kernel_141` TDR (where `amdvlk64.dll`
/// spins inside `vkWaitSemaphores(..., u64::MAX)` without returning
/// `VK_ERROR_DEVICE_LOST`) is noticed promptly, while normal sub-second
/// completions return on the first wait with zero extra driver calls.
const WAIT_POLL_CHUNK: Duration = Duration::from_secs(1);

/// Maximum zero-progress duration while not parked on a host gate before a
/// Vulkan timeline/fence wait declares the device lost. Far above the Windows
/// WDDM TDR delay (2 s default) and Linux `amdgpu` lockup timeout (10 s), and
/// reset whenever the timeline counter makes forward progress, so long
/// multi-submission pipelines never trip it while a silently TDR-wedged queue
/// exits cleanly instead of burning 100% CPU forever.
const WAIT_STALL_LIMIT: Duration = Duration::from_secs(60);

/// Maximum grace period for post-completion timestamp queries to become
/// visible to `vkGetQueryPoolResults` (without `VK_QUERY_RESULT_WAIT_BIT`).
///
/// On healthy GPUs, timestamps are already written once the submission's
/// timeline semaphore signals (or become host-visible within microseconds).
/// On a Linux RADV / `amdgpu` GPU ring reset, the kernel signals the fence
/// without executing the trailing `vkCmdWriteTimestamp2`, causing
/// `VK_QUERY_RESULT_WAIT_BIT` to spin inside RADV for 120 seconds. Bounding
/// this post-completion grace poll to 50 ms detects the lost ring immediately
/// while tolerating benign visibility lag.
const QUERY_RESULT_GRACE_LIMIT: Duration = Duration::from_millis(50);

/// Initial and ceiling backoff sleeps when a post-completion timestamp query
/// briefly returns `VK_NOT_READY`.
const QUERY_RESULT_INITIAL_POLL_SLEEP: Duration = Duration::from_micros(100);
const QUERY_RESULT_MAX_POLL_SLEEP: Duration = Duration::from_millis(2);

/// Poll a non-blocking `vkGetQueryPoolResults(..., TYPE_64)` call after its
/// submission has already signalled completion. Returns immediately on the
/// first `Ok(())` without consulting the clock; tolerates transient
/// `VK_NOT_READY` up to `grace_limit`; fails immediately on any other Vulkan
/// error or once `grace_limit` expires.
#[allow(clippy::too_many_arguments)]
fn poll_query_timestamps_after_completion(
    grace_limit: Duration,
    mut check_lost: impl FnMut() -> Result<(), ExecutionError>,
    mut read_once: impl FnMut() -> Result<(), vk::Result>,
    mut now: impl FnMut() -> Instant,
    mut pause: impl FnMut(Duration),
    on_vk_error: impl FnOnce(vk::Result) -> ExecutionError,
    on_not_ready_timeout: impl FnOnce(Duration) -> ExecutionError,
) -> Result<(), ExecutionError> {
    check_lost()?;
    match read_once() {
        Ok(()) => return Ok(()),
        Err(vk::Result::NOT_READY) => {}
        Err(other) => return Err(on_vk_error(other)),
    }
    let started = now();
    let mut delay = QUERY_RESULT_INITIAL_POLL_SLEEP;
    loop {
        check_lost()?;
        let elapsed = now().saturating_duration_since(started);
        if elapsed >= grace_limit {
            return Err(on_not_ready_timeout(elapsed));
        }
        let remaining = grace_limit.saturating_sub(elapsed);
        pause(delay.min(remaining));
        delay = (delay * 2).min(QUERY_RESULT_MAX_POLL_SLEEP);
        check_lost()?;
        match read_once() {
            Ok(()) => return Ok(()),
            Err(vk::Result::NOT_READY) => {}
            Err(other) => return Err(on_vk_error(other)),
        }
    }
}

/// Why a bounded Vulkan wait declared the device lost without an explicit
/// `VK_ERROR_DEVICE_LOST` return code.
enum WaitAbort {
    /// No forward GPU progress for `Duration` while unparked.
    Stalled(Duration),
    /// A monotonically non-decreasing Vulkan timeline semaphore counter moved
    /// backwards (e.g. `3144 -> 0` after a silent Windows WDDM `Kernel_141` TDR).
    Regressed { prev: u64, current: u64 },
}

/// Poll a bounded Vulkan wait until it completes, fails, sees device loss, sees
/// a regressed timeline counter, or makes no forward progress for `stall_limit`
/// while not parked on a host gate.
#[allow(clippy::too_many_arguments)]
fn poll_bounded_wait(
    chunk: Duration,
    stall_limit: Duration,
    mut check_lost: impl FnMut() -> Result<(), ExecutionError>,
    mut wait_chunk: impl FnMut(Duration) -> Result<bool, ExecutionError>,
    mut progress: impl FnMut() -> Result<Option<u64>, ExecutionError>,
    mut parked_on_host: impl FnMut() -> bool,
    mut now: impl FnMut() -> Instant,
    on_abort: impl FnOnce(WaitAbort) -> ExecutionError,
) -> Result<(), ExecutionError> {
    check_lost()?;
    let mut stalled_since = now();
    let mut last_progress: Option<u64> = None;
    loop {
        if wait_chunk(chunk)? {
            return Ok(());
        }
        check_lost()?;
        let current_time = now();
        if parked_on_host() {
            stalled_since = current_time;
            last_progress = None;
            continue;
        }
        if let Some(value) = progress()? {
            match last_progress {
                None => last_progress = Some(value),
                Some(prev) if value < prev => {
                    return Err(on_abort(WaitAbort::Regressed { prev, current: value }));
                }
                Some(prev) if value > prev => {
                    last_progress = Some(value);
                    stalled_since = current_time;
                    continue;
                }
                Some(_) => {}
            }
        }
        let elapsed = current_time.saturating_duration_since(stalled_since);
        if elapsed >= stall_limit {
            return Err(on_abort(WaitAbort::Stalled(elapsed)));
        }
    }
}

/// Validate a timeline semaphore counter read from `vkGetSemaphoreCounterValue`.
///
/// On Windows WDDM, a silent `Kernel_141` TDR / GPU reset can leave
/// `amdvlk64.dll` returning `VK_SUCCESS` with sentinel `u64::MAX`
/// (`18446744073709551615`) or values above the highest value ever
/// submitted/signalled on that semaphore without returning
/// `VK_ERROR_DEVICE_LOST`. Reject any counter `== u64::MAX` or exceeding
/// `bound` so every timeline read and wait immediately marks the logical
/// device lost instead of poisoning completion retirement or fooling
/// boundary-parked callers (e.g. `Parks`) into treating future parks as
/// reached.
fn validate_semaphore_counter(current: u64, bound: Option<u64>) -> Result<u64, String> {
    if current == u64::MAX {
        return Err(format!(
            "vkGetSemaphoreCounterValue: timeline semaphore counter returned u64::MAX ({current}) (possible silent driver TDR / device reset)"
        ));
    }
    if let Some(bound) = bound {
        if current > bound {
            return Err(format!(
                "vkGetSemaphoreCounterValue: timeline semaphore counter {current} exceeded submitted bound {bound} (possible silent driver TDR / device reset)"
            ));
        }
    }
    Ok(current)
}

/// Validate a timeline semaphore counter read immediately after
/// `vkWaitSemaphores` returned `VK_SUCCESS` for `target`: in addition to
/// rejecting `u64::MAX` and counters above `bound`, a counter below `target`
/// violates Vulkan's monotone timeline guarantee and indicates a silent driver
/// TDR / reset.
fn validate_waited_semaphore_counter(
    current: u64,
    target: u64,
    bound: Option<u64>,
) -> Result<u64, String> {
    let current = validate_semaphore_counter(current, bound)?;
    if current < target {
        return Err(format!(
            "vkWaitSemaphores: returned VK_SUCCESS for target {target} but vkGetSemaphoreCounterValue reported regressed counter {current} (possible silent driver TDR / device reset)"
        ));
    }
    Ok(current)
}

impl Inner {
    /// Whether any Vulkan call on this logical device has observed
    /// `VK_ERROR_DEVICE_LOST`.
    pub(crate) fn is_lost(&self) -> bool {
        self.lost.get().is_some()
    }

    /// Return the recorded device loss if this logical device has been lost.
    fn check_lost(&self) -> Result<(), ExecutionError> {
        match self.lost.get() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    /// Record device loss under `queue`, draining held submissions and waking
    /// every thread waiting on `handover`. Also detaches the logical device's
    /// `VkInstance` from the process cache so subsequent opens recover on a
    /// fresh instance rather than reusing a pre-TDR poisoned one.
    fn lose_locked(&self, queue: &mut Queue, error: ExecutionError) -> ExecutionError {
        let first = self.lost.get_or_init(|| error).clone();
        crate::instance::invalidate(&self.instance);
        queue.held.clear();
        queue.waiting = None;
        queue.refused = Some((0, Refusal::Lost(first.clone())));
        self.handover.notify_all();
        first
    }

    /// Record device loss on this logical device, waking any blocked waiters.
    pub(crate) fn lose(&self, error: ExecutionError) -> ExecutionError {
        let mut queue = self.queue.lock().expect("queue lock is never poisoned");
        self.lose_locked(&mut queue, error)
    }

    /// Lock-free snapshot of in-flight submissions and recording pool pressure
    /// safe to call under `self.queue` or `self.recording`.
    pub(crate) fn submission_diagnostics(&self) -> SubmissionDiagnostics {
        let handed = self.handed_value.load(Ordering::Relaxed);
        let completed = self.last_completed.load(Ordering::Relaxed);
        SubmissionDiagnostics {
            in_flight_submissions: handed.saturating_sub(completed),
            retired_len: self.retired_len.load(Ordering::Relaxed),
            timestamp_slabs: self.timestamp_slabs_len.load(Ordering::Relaxed),
        }
    }

    /// Classify one Vulkan error code with this logical device's memory budget
    /// and object limits: device loss stays `DeviceLost`, memory/object
    /// exhaustion (`ERROR_OUT_OF_DEVICE_MEMORY`, `ERROR_OUT_OF_HOST_MEMORY`,
    /// `ERROR_MEMORY_MAP_FAILED`, `ERROR_TOO_MANY_OBJECTS`) maps to
    /// `DeviceRefused` (logging diagnostics at `warn`), and any other error
    /// maps to `SubmissionFailed`.
    pub(crate) fn classify(&self, error: vk::Result, what: &str) -> ExecutionError {
        log_vk_error(
            error,
            what,
            0,
            &self.memory,
            Some(self.submission_diagnostics()),
        );
        classify_vk_error(
            error,
            what,
            0,
            || {
                let budget = self.memory.memory_budget();
                seismic_compiler::errors::RefusalReading::HeapBudget {
                    budget: budget.heap_budget_bytes,
                    usage: budget.heap_usage_bytes,
                }
            },
            || (self.memory.object_limit(), self.memory.objects()),
            ExecutionError::SubmissionFailed,
        )
    }

    /// Execute one Vulkan call against this logical device, enforcing the
    /// single device-wide lost state on entry, transitioning to lost on
    /// `VK_ERROR_DEVICE_LOST`, and classifying memory/object exhaustion as
    /// `ExecutionError::DeviceRefused`. Must not be called while holding
    /// `self.queue`.
    pub(crate) fn vk<T>(
        &self,
        what: &str,
        f: impl FnOnce(&ash::Device) -> Result<T, vk::Result>,
    ) -> Result<T, ExecutionError> {
        self.check_lost()?;
        match f(&self.device) {
            Ok(value) => Ok(value),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                let error = ExecutionError::DeviceLost(format!("{what}: {}", vk::Result::ERROR_DEVICE_LOST));
                Err(self.lose(error))
            }
            Err(other) => Err(self.classify(other, what)),
        }
    }

    /// Read `count` 64-bit timestamp query results starting at `first` from
    /// `pool` after the submission that wrote them has already completed.
    ///
    /// Queries with `VK_QUERY_RESULT_64_BIT` only (no `WAIT_BIT`) so a Linux
    /// RADV / `amdgpu` GPU ring reset that signalled the submission's fence
    /// without executing the trailing timestamp write trips `DeviceLost`
    /// within [`QUERY_RESULT_GRACE_LIMIT`] instead of stalling 120 seconds.
    pub(crate) fn query_timestamps_after_completion(
        &self,
        pool: vk::QueryPool,
        first: u32,
        count: u32,
    ) -> Result<Vec<u64>, ExecutionError> {
        self.check_lost()?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut values = vec![0u64; count as usize];
        poll_query_timestamps_after_completion(
            QUERY_RESULT_GRACE_LIMIT,
            || self.check_lost(),
            || unsafe {
                self.device.get_query_pool_results(
                    pool,
                    first,
                    &mut values,
                    vk::QueryResultFlags::TYPE_64,
                )
            },
            Instant::now,
            std::thread::sleep,
            |error| match error {
                vk::Result::ERROR_DEVICE_LOST => self.lose(ExecutionError::DeviceLost(format!(
                    "vkGetQueryPoolResults: {error}"
                ))),
                other => self.classify(other, "vkGetQueryPoolResults"),
            },
            |elapsed| {
                self.lose(ExecutionError::DeviceLost(format!(
                    "vkGetQueryPoolResults: timestamp queries {first}..{} remained VK_NOT_READY for {}ms after submission completion (possible GPU ring reset / device loss)",
                    first.saturating_add(count),
                    elapsed.as_millis(),
                )))
            },
        )?;
        Ok(values)
    }

    /// Variant of [`Self::vk`] safe to call while `self.queue` is already held
    /// (does not re-lock `self.queue`; callers route `DeviceLost` to
    /// [`Self::lose_locked`] / [`Self::refuse`]).
    fn vk_locked<T>(
        &self,
        what: &str,
        f: impl FnOnce(&ash::Device) -> Result<T, vk::Result>,
    ) -> Result<T, ExecutionError> {
        self.check_lost()?;
        match f(&self.device) {
            Ok(value) => Ok(value),
            Err(error) => Err(self.classify(error, what)),
        }
    }

    /// Highest value submitted to be signalled on `self.timeline`.
    pub(crate) fn submitted_timeline(&self) -> u64 {
        self.submitted_timeline.load(Ordering::SeqCst)
    }

    /// Read timeline `semaphore`'s counter through the single silent-TDR
    /// validator, evaluating `bound` **after** `vkGetSemaphoreCounterValue`
    /// returns so concurrent signals that updated their atomic bound before
    /// signalling can never false-positive. Marks this logical device lost on
    /// `u64::MAX`, counter exceeding `bound`, or `VK_ERROR_DEVICE_LOST`.
    /// Must not be called while holding `self.queue`.
    pub(crate) fn semaphore_counter(
        &self,
        semaphore: vk::Semaphore,
        bound: impl FnOnce() -> Option<u64>,
    ) -> Result<u64, ExecutionError> {
        let current = self.vk("vkGetSemaphoreCounterValue", |device| unsafe {
            device.get_semaphore_counter_value(semaphore)
        })?;
        validate_semaphore_counter(current, bound())
            .map_err(|reason| self.lose(ExecutionError::DeviceLost(reason)))
    }

    /// Variant of [`Self::semaphore_counter`] safe to call while `self.queue`
    /// is already held (does not re-lock `self.queue`; callers route the
    /// returned `ExecutionError::DeviceLost` to [`Self::refuse`] /
    /// [`Self::lose_locked`]).
    fn semaphore_counter_locked(
        &self,
        semaphore: vk::Semaphore,
        bound: impl FnOnce() -> Option<u64>,
    ) -> Result<u64, ExecutionError> {
        let current = self.vk_locked("vkGetSemaphoreCounterValue", |device| unsafe {
            device.get_semaphore_counter_value(semaphore)
        })?;
        validate_semaphore_counter(current, bound()).map_err(ExecutionError::DeviceLost)
    }

    /// Wait at most `timeout` for timeline `semaphore` to reach `value`,
    /// enforcing the single device-wide lost state before, after timeout,
    /// on error, and via counter validation on `VK_SUCCESS` so a silent
    /// driver TDR that jumps the counter to `u64::MAX` or resets it to `0`
    /// cannot make `vkWaitSemaphores` return `Ok(true)`.
    /// Must not be called while holding `self.queue`.
    pub(crate) fn wait_semaphore(
        &self,
        semaphore: vk::Semaphore,
        value: u64,
        timeout: std::time::Duration,
        bound: impl FnOnce() -> Option<u64>,
    ) -> Result<bool, ExecutionError> {
        self.check_lost()?;
        let semaphores = [semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let nanoseconds = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        match unsafe { self.device.wait_semaphores(&info, nanoseconds) } {
            Ok(()) => {
                let current = self.semaphore_counter(semaphore, bound)?;
                validate_waited_semaphore_counter(current, value, None)
                    .map_err(|reason| self.lose(ExecutionError::DeviceLost(reason)))?;
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => {
                self.check_lost()?;
                Ok(false)
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                let error = ExecutionError::DeviceLost(format!(
                    "vkWaitSemaphores: {}",
                    vk::Result::ERROR_DEVICE_LOST
                ));
                Err(self.lose(error))
            }
            Err(other) => Err(self.classify(other, "vkWaitSemaphores")),
        }
    }

    /// Wait for timeline `semaphore` to reach `target`, polling in bounded
    /// chunks so device loss or a silent Windows WDDM `Kernel_141` TDR (where
    /// `amdvlk64.dll` stalls `vkWaitSemaphores` or returns regressed / garbage
    /// `u64::MAX` counter values without returning `VK_ERROR_DEVICE_LOST`)
    /// cannot wedge the worker forever.
    pub(crate) fn wait_timeline_bounded(
        &self,
        semaphore: vk::Semaphore,
        target: u64,
        may_park_on_host: bool,
        max_submitted: impl Fn() -> u64,
    ) -> Result<(), ExecutionError> {
        poll_bounded_wait(
            WAIT_POLL_CHUNK,
            WAIT_STALL_LIMIT,
            || self.check_lost(),
            |timeout| {
                self.wait_semaphore(semaphore, target, timeout, || {
                    Some(max_submitted().max(target))
                })
            },
            || {
                let current = self.semaphore_counter(semaphore, || {
                    Some(max_submitted().max(target))
                })?;
                Ok(Some(current))
            },
            || {
                may_park_on_host
                    && self
                        .queue
                        .lock()
                        .expect("queue lock is never poisoned")
                        .waiting
                        .is_some()
            },
            Instant::now,
            |abort| match abort {
                WaitAbort::Stalled(elapsed) => self.lose(ExecutionError::DeviceLost(format!(
                    "vkWaitSemaphores: timeline semaphore stalled at target {target} for {}s with no GPU progress (possible silent driver TDR / device reset)",
                    elapsed.as_secs()
                ))),
                WaitAbort::Regressed { prev, current } => self.lose(ExecutionError::DeviceLost(format!(
                    "vkGetSemaphoreCounterValue: timeline semaphore counter regressed from {prev} to {current} while awaiting {target} (possible silent driver TDR / device reset)"
                ))),
            },
        )
    }

    /// Wait for `fence` to signal in bounded chunks, detecting device loss or
    /// a silent driver TDR instead of spinning forever on `u64::MAX`.
    fn wait_fence_bounded(&self, fence: vk::Fence) -> Result<(), ExecutionError> {
        poll_bounded_wait(
            WAIT_POLL_CHUNK,
            WAIT_STALL_LIMIT,
            || self.check_lost(),
            |timeout| {
                self.check_lost()?;
                let nanoseconds = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
                match unsafe { self.device.wait_for_fences(&[fence], true, nanoseconds) } {
                    Ok(()) => Ok(true),
                    Err(vk::Result::TIMEOUT) => {
                        self.check_lost()?;
                        Ok(false)
                    }
                    Err(vk::Result::ERROR_DEVICE_LOST) => {
                        let error = ExecutionError::DeviceLost(format!(
                            "vkWaitForFences: {}",
                            vk::Result::ERROR_DEVICE_LOST
                        ));
                        Err(self.lose(error))
                    }
                    Err(other) => Err(self.classify(other, "vkWaitForFences")),
                }
            },
            || Ok(None),
            || false,
            Instant::now,
            |abort| match abort {
                WaitAbort::Stalled(elapsed) => self.lose(ExecutionError::DeviceLost(format!(
                    "vkWaitForFences: fence stalled for {}s with no GPU progress (possible silent driver TDR / device reset)",
                    elapsed.as_secs()
                ))),
                WaitAbort::Regressed { .. } => unreachable!("fence waits report no timeline counter"),
            },
        )
    }

    /// Wait for the submission that took `value` to end, run or refused,
    /// so the device uses nothing it used any more.
    pub(crate) fn ended(&self, value: u64) -> Result<(), ExecutionError> {
        let queue = self.queue.lock().expect("queue lock is never poisoned");
        #[cfg(test)]
        if queue.held.front().is_some_and(|held| held.value <= value) {
            if let Some(notify) = self
                .on_handover_wait
                .lock()
                .expect("handover hook lock is never poisoned")
                .take()
            {
                let _ = notify.send(());
            }
        }
        let queue = self
            .handover
            .wait_while(queue, |queue| {
                !self.is_lost() && queue.held.front().is_some_and(|held| held.value <= value)
            })
            .expect("queue lock is never poisoned");
        queue.lost(value)?;
        let target = queue.wait_target(value);
        drop(queue);
        if target == 0 {
            return Ok(());
        }
        self.wait_timeline_bounded(self.timeline, target, true, || self.submitted_timeline())
    }

    /// Give the queue every held submission, in order, up to and including
    /// the first whose gates are not all raised, unless one handed to it
    /// still waits on the host. That one waits on the host inside the
    /// driver, so the device starts it the moment the host raises its gate,
    /// whether before or after the device got there, rather than once the
    /// host has handed it over; every later one stays held until that gate
    /// is raised. A driver blocks the queue's submissions on a "wait before
    /// signal" only once enough work is queued behind one (NVIDIA:
    /// `direct::park_tests`); with nothing behind the one waiting, no driver
    /// call waits on a gate. Its gates stay in its wait: the host's writes
    /// before raising them are ordered before its work as before.
    /// `opening` is why the host raised the gate this release follows.
    /// A gate query the device fails refuses the first submission held and
    /// every one behind it (or, with none held, the next taken): the device
    /// cannot make progress, and no gate is read as raised.
    fn release(&self, queue: &mut Queue, opening: GateOpening) {
        if self.is_lost() {
            return;
        }
        let raw = queue.raw;
        release_queue(
            queue,
            opening,
            |gates| {
                for &(semaphore, value) in gates {
                    let reached = self.semaphore_counter_locked(semaphore, || None)?;
                    if reached < value {
                        return Ok(false);
                    }
                }
                Ok(true)
            },
            |held| self.submit_now(raw, held),
            || self.handover.notify_all(),
            |queue, value, error| self.refuse(queue, value, error),
        );
    }

    fn submit_now(&self, raw: vk::Queue, held: &Held) -> Result<(), ExecutionError> {
        let semaphore = |stages: vk::PipelineStageFlags2| {
            move |&(semaphore, value): &(vk::Semaphore, u64)| {
                vk::SemaphoreSubmitInfo::default().semaphore(semaphore).value(value).stage_mask(stages)
            }
        };
        let signal = std::iter::once(&(self.timeline, held.value))
            .chain(&held.signals)
            .map(semaphore(vk::PipelineStageFlags2::ALL_COMMANDS))
            .collect::<Vec<_>>();
        // A host gate's wait: no stage of the batch, the compute shaders
        // that read what the host wrote before signaling it included,
        // starts before it (Vulkan spec, "Semaphore Waiting": the wait's second
        // synchronization scope is limited to the stages of its mask).
        // A device-signalled semaphore wait (e.g. side-queue DMA) makes the
        // producer's writes visible to compute shaders, indirect dispatch
        // grids, and any batch transfer/rebind before those stages begin.
        let wait = held
            .waits
            .iter()
            .map(semaphore(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_COMMANDS))
            .chain(held.device_waits.iter().map(semaphore(
                vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::DRAW_INDIRECT
                    | vk::PipelineStageFlags2::TRANSFER,
            )))
            .collect::<Vec<_>>();
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(held.command)];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .wait_semaphore_infos(&wait)
            .signal_semaphore_infos(&signal);
        let handing = Instant::now();
        self.submitted_timeline
            .fetch_max(held.value, Ordering::SeqCst);
        self.vk_locked("vkQueueSubmit2", |device| unsafe {
            device.queue_submit2(raw, &[submit], vk::Fence::null())
        })?;
        self.handed_value.fetch_max(held.value, Ordering::Relaxed);
        held.handed
            .handed
            .set((handing, Instant::now()))
            .expect("a submission is handed to the queue once");
        Ok(())
    }

    /// The queue refused the submission of `value`: it and every one held
    /// behind it never run. Where any of them took a value (`value` below
    /// `queue.next`), one empty submission raises the device timeline past
    /// them (after the work submitted before, which the queue still
    /// completes, a submission waiting on the host once the host raises
    /// its gate), so every wait on them ends and reports `refused`
    /// (`Device::wait`); if the queue refuses that too, the device is lost,
    /// and every wait on them ends at once with its loss. Refusing the next
    /// value, with nothing held, records the refusal alone: every value
    /// taken belongs to a submission handed over, which signals it itself,
    /// and a timeline signal must exceed the value it raises from.
    fn refuse(&self, queue: &mut Queue, value: u64, refused: ExecutionError) {
        if matches!(refused, ExecutionError::DeviceLost(_)) {
            self.lose_locked(queue, refused);
            return;
        }
        if matches!(refused, ExecutionError::DeviceRefused { .. }) {
            // Transient capacity refusal (e.g. RADV `vkQueueSubmit2` ENOMEM):
            // avoid issuing a dummy `vkQueueSubmit2` (which would also OOM and
            // falsely poison the device as lost) and keep the queue usable for
            // retries after VRAM reclamation.
            queue.record_transient_refusal(value, refused);
            self.handover.notify_all();
            return;
        }
        queue.held.clear();
        queue.waiting = None;
        if value == queue.next {
            queue.refused = Some((value, Refusal::Raised(refused)));
            self.handover.notify_all();
            return;
        }
        let last = queue.next - 1;
        let signal = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline)
            .value(last)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default().signal_semaphore_infos(&signal);
        self.submitted_timeline.fetch_max(last, Ordering::SeqCst);
        match call(
            unsafe { self.device.queue_submit2(queue.raw, &[submit], vk::Fence::null()) },
            "vkQueueSubmit2",
        ) {
            Ok(()) => {
                queue.refused = Some((value, Refusal::Raised(refused)));
                self.handover.notify_all();
            }
            Err(lost) => {
                self.lose_locked(
                    queue,
                    ExecutionError::DeviceLost(format!(
                        "{refused}, and raising the timeline past the refused submissions then failed: {lost}"
                    )),
                );
            }
        }
    }
}

/// The second queue and what its zero fills record into, formed at its
/// first fill.
struct Side {
    raw: vk::Queue,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    /// Set once `queue_submit2` submits `command` with `fence`, cleared only
    /// after both `wait_for_fences` and `reset_fences` succeed. While true,
    /// `command` may be in flight or `fence` may still be signaled.
    fence_dirty: bool,
}

pub(crate) struct Inner {
    pub(crate) device: ash::Device,
    pub(crate) info: DeviceInfo,
    pub(crate) properties: Properties,
    pub(crate) memory: Memory,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) timeline: vk::Semaphore,
    queue: Mutex<Queue>,
    /// Notified whenever held submissions are handed to the queue or
    /// refused: a wait on one held waits on it before the driver does
    /// (`Device::ended`).
    handover: Condvar,
    /// The first `VK_ERROR_DEVICE_LOST` observed on this logical device, if
    /// any: device loss in Vulkan is device-wide and irreversible, so every
    /// queue, timeline and waiter observes it immediately without blocking.
    lost: OnceLock<ExecutionError>,
    /// Test hook fired under `self.queue` right before `Device::ended` blocks
    /// on `self.handover`, so device-loss unblock tests synchronize without
    /// sleeping.
    #[cfg(test)]
    pub(crate) on_handover_wait: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    /// The family's second queue, where it has one: pool blocks are zeroed
    /// on it (`Inner::zero`) beside work the first runs.
    side: Option<Mutex<Side>>,
    /// `VK_KHR_pipeline_executable_properties`' functions, where formed
    /// pipelines report their statistics (`DeviceInfo::pipeline_statistics`).
    pub(crate) executables: Option<ash::khr::pipeline_executable_properties::Device>,
    recording: Mutex<Recording>,
    /// Lock-free mirrors for diagnostics and fast-path in-flight throttling.
    /// `submitted_timeline` is updated strictly before every `vkQueueSubmit2`
    /// that signals `self.timeline`, serving as the monotone silent-TDR upper
    /// bound for `semaphore_counter`.
    submitted_timeline: AtomicU64,
    handed_value: AtomicU64,
    last_completed: AtomicU64,
    retired_len: AtomicUsize,
    timestamp_slabs_len: AtomicUsize,
    /// Device memory recorded graphs took (their command memory), measured
    /// while each is recorded: what each recording's own measure leaves to
    /// the others recorded beside it (`DirectGraphBuilder`). The driver's
    /// memory, which `Memory`'s reconciliation charges, holds it.
    pub(crate) graphs: std::sync::atomic::AtomicU64,
    /// The tables buffer (`seismic_native_library::VULKAN_TABLES`) in the
    /// device placement, every launch's second push constant: the logical
    /// device's own memory, like the device object and its pipelines, a
    /// block the driver's memory holds ([`Memory::driver_block`]), which
    /// each reconciliation charges to every live open's own entry and no
    /// ledger admits. Small: the tables' bytes (about 38 KiB of ggml grids,
    /// codebooks and conversion tables), rounded up to the device's least
    /// memory object (its heaps over `maxMemoryAllocationCount`). Written
    /// before any open of the device is returned ([`Device::open`]) and
    /// released as the device is destroyed (`Inner::drop`).
    pub(crate) tables: Range,
    /// Dropped after the logical device is destroyed (`Inner::drop`).
    instance: Arc<Instance>,
    /// Ends the destruction once every other field has dropped, last as it
    /// is declared last, on a panic too.
    destroyed: Ends,
}

/// Per-open state of a [`Device`]: its stores, pools, transfer staging,
/// reusable argument chunks, and reconciled driver-memory charge. Dropping
/// the last clone of an open releases its staging, argument chunks, and
/// driver charge from its [`MemoryStores`] without disturbing other opens
/// sharing the logical device.
pub(crate) struct Opened {
    inner: Arc<Inner>,
    pub(crate) stores: MemoryStores,
    pools: DevicePools,
    staging: Mutex<Option<Staging>>,
    free_chunks: Mutex<Vec<Range>>,
    driver_charge: Mutex<Option<Charge>>,
}

impl Drop for Opened {
    fn drop(&mut self) {
        self.inner.retire_completed_best_effort();
        if let Some(staging) = self
            .staging
            .get_mut()
            .expect("staging lock is never poisoned")
            .take()
        {
            if staging_safe_to_destroy(staging.last_value, |value| self.inner.ended(value)) {
                unsafe { self.inner.device.destroy_command_pool(staging.pool, None) };
                self.inner.memory.release(&self.inner.device, &staging.range);
            }
        }
        for chunk in self
            .free_chunks
            .get_mut()
            .expect("free chunks lock is never poisoned")
            .drain(..)
        {
            self.inner.memory.release(&self.inner.device, &chunk);
        }
        if let Some(mut charge) = self
            .driver_charge
            .get_mut()
            .expect("driver charge lock poisoned")
            .take()
        {
            let bytes = charge.bytes();
            if bytes > 0 {
                let change = charge.entry().change();
                charge.shrink(&change, bytes);
            }
        }
    }
}

/// An opened Vulkan device.
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<Inner>,
    opened: Arc<Opened>,
}

/// Memory-budget sample of the device-local heap (`VK_EXT_memory_budget`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    pub heap_budget_bytes: u64,
    pub heap_usage_bytes: u64,
}

/// The process's Vulkan devices: the one logical device of each physical
/// device that something holds, by its UUID, and when it is destroyed.
#[derive(Default)]
struct Registry {
    opened: Vec<([u8; 16], Weak<Inner>, Arc<Destroyed>)>,
}

/// Whether a logical device's destruction has ended (`Inner::drop`): an
/// open of its physical device that finds it no longer held waits for that
/// before creating another. A flag, so a panic that poisoned its lock left
/// nothing inconsistent.
#[derive(Default)]
struct Destroyed {
    ended: Mutex<bool>,
    changed: Condvar,
}

impl Destroyed {
    fn ended(&self) -> bool {
        *self.ended.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn end(&self) {
        *self.ended.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.changed.notify_all();
    }

    // A raw condition-variable wait in the load path (a device open);
    // adopt the bottom-layer wait primitive here once seismic can use it.
    fn wait(&self) {
        let mut ended = self.ended.lock().unwrap_or_else(PoisonError::into_inner);
        while !*ended {
            ended = self.changed.wait(ended).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// A logical device's last field: its drop ends the destruction.
struct Ends(Arc<Destroyed>);

impl Drop for Ends {
    fn drop(&mut self) {
        self.0.end();
    }
}

/// Held shared while the process creates pipelines on any of its logical
/// devices, and exclusively while it destroys one: NVIDIA 580 deadlocks when
/// one logical device is destroyed while another compiles pipelines, which
/// two of a process's devices would otherwise do, whatever their physical
/// devices.
static PIPELINES: RwLock<()> = RwLock::new(());

/// Hold off every device's destruction while pipelines are created.
pub(crate) fn creating_pipelines() -> RwLockReadGuard<'static, ()> {
    PIPELINES.read().unwrap_or_else(PoisonError::into_inner)
}

fn registry() -> MutexGuard<'static, Registry> {
    static REGISTRY: std::sync::OnceLock<Mutex<Registry>> = std::sync::OnceLock::new();
    REGISTRY
        .get_or_init(Mutex::default)
        .lock()
        .expect("the device registry lock is never poisoned")
}

impl Inner {
    /// What the driver holds beyond every block, and what recorded graphs
    /// took, now: the mark a graph's recording measures its command memory
    /// from (`DirectGraphBuilder`), read from `Memory`'s exact snapshot so
    /// no block in transition is ever counted as a graph's.
    pub(crate) fn unheld_mark(&self) -> (u64, u64) {
        (self.memory.unheld().1.driver, self.graphs.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// What the driver took since `mark` that no graph recorded meanwhile
    /// accounts for.
    pub(crate) fn unheld_since(&self, (unheld, graphs): (u64, u64)) -> u64 {
        let grown = self.memory.unheld().1.driver.saturating_sub(unheld);
        let recorded = self.graphs.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(graphs);
        grown.saturating_sub(recorded)
    }
}

impl Device {
    /// Open the physical device with this UUID, revalidating it against
    /// the floor.
    ///
    /// A physical device has one logical device at a time, created by an
    /// open when none is held and shared by every open while one is, like
    /// CUDA's primary context. The last holder of a device (its `Device`s
    /// and buffers) destroys it, never while any of
    /// the process's devices creates pipelines ([`creating_pipelines`]), and
    /// an open meanwhile waits for that destruction to end, without the
    /// registry, before creating another.
    ///
    /// What is allocated through the returned device lies in `stores`: each
    /// buffer charged to the entry its allocation names, its blocks' free
    /// space, its staging and argument chunks to their store's own entry,
    /// and the driver's memory, as each reconciliation finds it
    /// ([`Device::reconcile_driver_memory`]), to the own entry of the
    /// device's store ([`MemoryStores::own`]): an open
    /// sharing a held logical device charges its own to its own, and what
    /// others allocated keeps theirs.
    ///
    /// The device's properties take its probes as `probed` holds them, what
    /// the measurement job stored for the device and driver version; each
    /// probe not run takes its safe value. Opening runs no probe.
    pub fn open(uuid: [u8; 16], stores: MemoryStores, probed: &Probed) -> Result<Self, OpenError> {
        Self::open_with_heap_cap(uuid, stores, probed, None)
    }

    /// Like [`Self::open`], bounding aggregate unified-device heap headroom and
    /// allocation admission by the topology-derived `unified_heap_cap` (e.g.
    /// Windows WDDM `dedicated + min(shared, host_total / 2)` when
    /// `VK_EXT_memory_budget` over-reports above the WDDM residency cliff).
    pub fn open_with_heap_cap(
        uuid: [u8; 16],
        stores: MemoryStores,
        probed: &Probed,
        unified_heap_cap: Option<u64>,
    ) -> Result<Self, OpenError> {
        let mut registry = loop {
            let mut registry = registry();
            let Some(index) = registry.opened.iter().position(|(opened, _, _)| *opened == uuid) else {
                break registry;
            };
            if let Some(inner) = registry.opened[index].1.upgrade() {
                if !inner.is_lost() {
                    if let Some(cap) = unified_heap_cap {
                        inner.memory.tighten_unified_heap_cap(cap);
                    }
                    drop(registry);
                    return Self::opening(inner, stores);
                }
                registry.opened.swap_remove(index);
                break registry;
            }
            let destroyed = registry.opened[index].2.clone();
            if destroyed.ended() {
                registry.opened.swap_remove(index);
                break registry;
            }
            drop(registry);
            destroyed.wait();
        };
        let device = Self::create_device(uuid, stores, probed, unified_heap_cap)?;
        registry.opened.push((uuid, Arc::downgrade(&device.inner), device.inner.destroyed.0.clone()));
        drop(registry);
        Ok(device)
    }

    /// Open a dedicated logical device not registered in the process registry,
    /// for tests that simulate device loss without affecting sibling tests.
    #[cfg(test)]
    pub(crate) fn open_isolated(uuid: [u8; 16], stores: MemoryStores, probed: &Probed) -> Result<Self, OpenError> {
        Self::create_device(uuid, stores, probed, None)
    }

    fn create_device(
        uuid: [u8; 16],
        stores: MemoryStores,
        probed: &Probed,
        unified_heap_cap: Option<u64>,
    ) -> Result<Self, OpenError> {
        // Delays before each fresh-instance retry after `VK_ERROR_DEVICE_LOST`:
        // wait briefly before touching the driver again so a Windows WDDM
        // display-driver TDR reset is not hammered at +0 ms mid-reset (which
        // can elicit `VK_ERROR_UNKNOWN` from `amdvlk64.dll`), then span the
        // ~3.25 s WDDM recovery window on a fresh `VkInstance`.
        const RETRY_DELAYS: [Duration; 4] = [
            Duration::from_millis(250),
            Duration::from_millis(500),
            Duration::from_millis(1000),
            Duration::from_millis(1500),
        ];
        recover_open_on_device_lost(
            &RETRY_DELAYS,
            |fresh| Self::create_device_once(uuid, stores.clone(), probed, fresh, unified_heap_cap),
            std::thread::sleep,
        )
    }

    fn create_device_once(
        uuid: [u8; 16],
        stores: MemoryStores,
        probed: &Probed,
        fresh: bool,
        unified_heap_cap: Option<u64>,
    ) -> Result<Self, OpenError> {
        let descriptions = if fresh {
            crate::discover_fresh()
        } else {
            crate::discover()
        }
        .map_err(OpenError::Loader)?;
        let description = descriptions
            .into_iter()
            .find(|description| description.info.uuid == uuid)
            .ok_or(OpenError::Missing)?;
        let properties = description.properties(probed).map_err(OpenError::Floor)?;
        let Description { handle, info, .. } = description;
        let (instance, physical) = handle.snapshot();
        let inner = Arc::new(Inner::create(instance, physical, info, properties, unified_heap_cap)?);
        // The logical device's tables are written once, before it is
        // registered: no other open finds it until they are.
        let device = Self::opening(inner, stores)?;
        device.write_tables().map_err(OpenError::of)?;
        Ok(device)
    }

    /// A new open of `inner` charging `stores`: the one place an [`Opened`]
    /// is made.
    fn opening(inner: Arc<Inner>, stores: MemoryStores) -> Result<Self, OpenError> {
        let pools = DevicePools::new(&inner.memory).map_err(OpenError::Creation)?;
        let opened = Arc::new(Opened {
            inner: inner.clone(),
            stores,
            pools,
            staging: Mutex::new(None),
            free_chunks: Mutex::new(Vec::new()),
            driver_charge: Mutex::new(None),
        });
        Ok(Self { inner, opened })
    }

    /// The address of the logical device's tables buffer, every launch's
    /// second push constant.
    pub(crate) fn tables(&self) -> u64 {
        self.inner.tables.address()
    }

    /// Write the tables buffer's bytes, once, as the logical device is
    /// created ([`Device::open`]): through its mapping where the storage is
    /// host-visible, else by `vkCmdUpdateBuffer` on the queue, waited on,
    /// which takes no staging.
    fn write_tables(&self) -> Result<(), ExecutionError> {
        let tables = &self.inner.tables;
        let bytes = seismic_native_library::VULKAN_TABLES;
        if tables.mapped().is_some() {
            tables.write_mapped(0, bytes);
            return Ok(());
        }
        let device = &self.inner.device;
        let mut command = Primary::take(self)?;
        let raw = command.command;
        {
            let _recording = self.locked();
            unsafe {
                call(
                    device.begin_command_buffer(
                        raw,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    ),
                    "vkBeginCommandBuffer",
                )?;
                cmd_update_buffer(device, raw, tables.raw(), tables.offset(), bytes);
                barrier(
                    device,
                    raw,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ,
                );
                call(device.end_command_buffer(raw), "vkEndCommandBuffer")?;
            }
        }
        command.value = self.submit(raw)?;
        self.wait(command.value)
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.inner.info
    }

    /// Whether any Vulkan call on this logical device has observed
    /// `VK_ERROR_DEVICE_LOST`.
    pub fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    /// The device's properties (`seismic_lang::device::vulkan`).
    pub fn properties(&self) -> &Properties {
        &self.inner.properties
    }

    /// The target this device forms sources in.
    pub fn formation(&self) -> FormationTarget {
        self.inner.info.formation(&self.inner.properties)
    }

    /// Storage in the backend's own device placement, for what it allocates
    /// beside the topology's, charged to `entry`.
    pub fn allocate(
        &self,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        self.allocate_in(self.opened.pools.device().clone(), bytes, alignment, entry)
    }

    /// Storage in the backend's own upload placement (record tables), which
    /// the host writes with plain memory writes that never wait for device
    /// work, charged to `entry`.
    pub fn allocate_upload(
        &self,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        self.allocate_in(self.opened.pools.upload().clone(), bytes, alignment, entry)
    }

    /// Storage in `kinds`, in order (kinds of one store): an allocation
    /// lands on the first with room, charged to `entry`; the buffer names
    /// the kind it landed on ([`Buffer::kind`]).
    pub fn allocate_kinds(
        &self,
        kinds: &[u32],
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        self.allocate_in(self.opened.pools.pool(&self.inner.memory, kinds)?, bytes, alignment, entry)
    }

    /// A range of `pool`, its bytes charged to `entry` directly on a new block
    /// or carved from an existing shared block.
    fn allocate_in(
        &self,
        pool: Arc<Pool>,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        let (range, carved) = self
            .inner
            .memory
            .allocate_for(&self.inner.device, &pool, bytes, alignment, &self.opened.stores, entry)
            .map_err(|error| match error {
                ExecutionError::DeviceLost(_) => self.inner.lose(error),
                other => other,
            })?;
        Ok(Buffer::new(self.inner.clone(), range, Some(carved)))
    }

    /// A pool block (`seismic_memory::pool`): one memory object and
    /// the buffer bound to it, of memory type `kind`, never shared, every
    /// byte zero and backed, charged exactly to `entry` (its bytes rounded
    /// to whole words and the driver's rounding included) and returned to
    /// the driver when it drops. Zeroed through its mapping where its type
    /// is mappable, else on the second queue, beside work the first runs
    /// or holds parked; on a device without one, on the first queue behind
    /// its submissions.
    pub fn allocate_block(&self, kind: u32, bytes: u64, entry: &Arc<dyn Entry>, fill: seismic_memory::SlabFill) -> Result<Buffer, ExecutionError> {
        self.allocate_block_kinds(&[kind], bytes, entry, fill)
    }

    /// A pool block (`seismic_memory::pool`) landing on the first kind of
    /// `kinds` with room, skipping passable heaps that lack headroom without
    /// hammering `vkAllocateMemory`.
    pub fn allocate_block_kinds(
        &self,
        kinds: &[u32],
        bytes: u64,
        entry: &Arc<dyn Entry>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Buffer, ExecutionError> {
        let range = self
            .inner
            .memory
            .block_kinds(&self.inner.device, kinds, bytes, entry)
            .map_err(|error| match error {
                ExecutionError::DeviceLost(_) => self.inner.lose(error),
                other => other,
            })?;
        // Freed by its drop where zeroing fails.
        let buffer = Buffer::new(self.inner.clone(), range, None);
        if fill == seismic_memory::SlabFill::Zeroed {
            let range = buffer.range();
            match range.mapped() {
                // SAFETY: the block's own mapping, which nothing else reaches yet.
                Some(base) => {
                    unsafe { std::ptr::write_bytes(base, 0, range.bytes() as usize) };
                    // Drain per-core x86 write-combining buffers on uncached
                    // mapped blocks (e.g. ReBAR VRAM / Upload) before another
                    // thread submits device work reading this block.
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
                None if self.inner.side.is_some() => self.inner.zero(&[(range, 0, range.bytes())])?,
                None => drop(self.transfer(range, |_| Staged::Zero)?),
            }
        }
        Ok(buffer)
    }

    /// The own entry of the store of the device's own storage
    /// ([`MemoryStores::own`]).
    pub(crate) fn own(&self) -> Arc<dyn Entry> {
        self.opened.stores.own(&self.inner.memory)
    }


    /// Host write: through the mapping when the storage is host-visible,
    /// else through staging and a transfer on the queue, waited on. The
    /// caller orders it after device work using the storage.
    pub fn write(&self, buffer: &Buffer, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        self.write_range(buffer.range(), offset, bytes)
    }

    /// [`Device::write`] of a range of a block.
    pub(crate) fn write_range(&self, range: &Range, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        range.check_span(offset, bytes.len() as u64);
        if range.mapped().is_some() {
            range.write_mapped(offset, bytes);
            return Ok(());
        }
        let staging_chunk = self.inner.staging_bytes() as usize;
        let mut done = 0usize;
        while done < bytes.len() {
            let length = (bytes.len() - done).min(staging_chunk);
            let _staging = self.transfer(range, |staging| {
                staging.write_mapped(0, &bytes[done..done + length]);
                Staged::Upload(vk::BufferCopy {
                    src_offset: staging.offset(),
                    dst_offset: range.offset() + offset + done as u64,
                    size: length as u64,
                })
            })?;
            done += length;
        }
        Ok(())
    }

    /// Host read; see [`Device::write`].
    pub fn read(
        &self,
        buffer: &Buffer,
        offset: u64,
        into: &mut [u8],
    ) -> Result<(), ExecutionError> {
        self.read_range(buffer.range(), offset, into)
    }

    /// [`Device::read`] of a range of a block.
    pub(crate) fn read_range(&self, range: &Range, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        range.check_span(offset, into.len() as u64);
        if range.mapped().is_some() {
            range.read_mapped(offset, into);
            return Ok(());
        }
        let staging_chunk = self.inner.staging_bytes() as usize;
        let mut done = 0usize;
        while done < into.len() {
            let length = (into.len() - done).min(staging_chunk);
            let staging = self.transfer(range, |staging| {
                Staged::Download(vk::BufferCopy {
                    src_offset: range.offset() + offset + done as u64,
                    dst_offset: staging.offset(),
                    size: length as u64,
                })
            })?;
            staging
                .as_ref()
                .expect("a transfer leaves its staging in place")
                .range
                .read_mapped(0, &mut into[done..done + length]);
            done += length;
        }
        Ok(())
    }

    /// One staged step of `range`, as `step` gives it from the staging
    /// range ([`Staged`]), submitted and waited on. Returns the staging lock
    /// so a read can copy out.
    fn transfer(
        &self,
        range: &Range,
        step: impl FnOnce(&Range) -> Staged,
    ) -> Result<MutexGuard<'_, Option<Staging>>, ExecutionError> {
        let inner = &self.inner;
        let device = &inner.device;
        let mut guard = self
            .opened
            .staging
            .lock()
            .expect("staging lock is never poisoned");
        if guard.is_none() {
            *guard = Some(inner.create_staging(&self.opened.pools, &self.opened.stores)?);
        }
        let staging = guard.as_mut().expect("staging was created above");
        if staging.last_value != 0 {
            self.ended(staging.last_value)?;
            staging.last_value = 0;
        }
        let step = step(&staging.range);
        let command = staging.command;
        inner.vk("vkResetCommandBuffer", |device| unsafe {
            device.reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
        })?;
        inner.vk("vkBeginCommandBuffer", |device| unsafe {
            device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        })?;
        unsafe {
            barrier(
                device,
                command,
                vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
            );
            match step {
                Staged::Upload(copy) => device.cmd_copy_buffer(command, staging.range.raw(), range.raw(), &[copy]),
                Staged::Download(copy) => device.cmd_copy_buffer(command, range.raw(), staging.range.raw(), &[copy]),
                Staged::Zero => device.cmd_fill_buffer(command, range.raw(), range.offset(), range.bytes(), 0),
            }
            barrier(
                device,
                command,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::HOST_READ
                    | vk::AccessFlags2::MEMORY_READ
                    | vk::AccessFlags2::MEMORY_WRITE,
            );
        }
        inner.vk("vkEndCommandBuffer", |device| unsafe {
            device.end_command_buffer(command)
        })?;
        let value = self.submit(command)?;
        staging.last_value = value;
        self.ended(value)?;
        staging.last_value = 0;
        self.queue().refused(value)?;
        Ok(guard)
    }

    /// Submit `command`, signalling the timeline with the next value.
    pub(crate) fn submit(&self, command: vk::CommandBuffer) -> Result<u64, ExecutionError> {
        self.submit_with(command, &[], &[], &[], Handed::default())
    }

    /// Submit `command` once every host gate of `waits` (a timeline the
    /// host raises, `HostTimeline::signal`) reaches its value, after every
    /// earlier submission, signalling the device timeline with the next
    /// value and each of `signals` with its own once the command completes;
    /// `handed` takes the instant the queue takes it.
    ///
    /// The queue holds at most one submission whose gate is shut, with
    /// nothing behind it: the first such one goes to the queue, so the
    /// device starts it the moment the host raises its gate; every later
    /// one is held on the host, with every one behind it, until that gate
    /// is raised ([`Inner::release`]). A driver that takes a submission
    /// waiting on a value no signal operation is pending for (a "wait
    /// before signal") may block every queue's `vkQueueSubmit2` once enough
    /// work is queued behind it, and with it whichever host thread would
    /// raise the gate (NVIDIA: `direct::park_tests`); with none queued
    /// behind the one waiting, no driver call waits on a gate.
    ///
    /// The hold is order, not a means to answer: whatever the host needs to
    /// raise a gate must never be submitted to this queue, where it would be
    /// held behind that gate. An answer's work runs on the host, on the
    /// second queue (`TransferQueue`), which no hold delays, or behind the
    /// gate it opens; never as a staged copy of this queue
    /// ([`Self::transfer`]: a device tensor's host read or write).
    pub(crate) fn submit_with(
        &self,
        command: vk::CommandBuffer,
        waits: &[(vk::Semaphore, u64)],
        device_waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
        handed: Handed,
    ) -> Result<u64, ExecutionError> {
        let mut queue = self.queue();
        self.submit_locked(&mut queue, command, waits, device_waits, signals, handed)
    }

    /// Submit `command` atomically iff no host-gated submission is currently
    /// parked in `queue.waiting` or holding entries in `queue.held`. Returns
    /// `Ok(None)` without assigning a timeline value or enqueueing behind the
    /// shut gate when a host gate is parked, guaranteeing that unordered slab
    /// adoption copies (`Slots::adopt` -> `encode_moves`) can never be trapped
    /// in `queue.held` behind a host gate that a `wait_adopted()` caller must
    /// open.
    pub(crate) fn submit_with_if_unheld(
        &self,
        command: vk::CommandBuffer,
        waits: &[(vk::Semaphore, u64)],
        device_waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
        handed: Handed,
    ) -> Result<Option<u64>, ExecutionError> {
        let mut queue = self.queue();
        self.inner.check_lost()?;
        if let Some((_, refusal)) = &queue.refused {
            return Err(refusal.error().clone());
        }
        if queue.is_host_gated() {
            return Ok(None);
        }
        self.submit_locked(&mut queue, command, waits, device_waits, signals, handed)
            .map(Some)
    }

    fn submit_locked(
        &self,
        queue: &mut Queue,
        command: vk::CommandBuffer,
        waits: &[(vk::Semaphore, u64)],
        device_waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
        handed: Handed,
    ) -> Result<u64, ExecutionError> {
        self.inner.check_lost()?;
        if let Some((_, refusal)) = &queue.refused {
            return Err(refusal.error().clone());
        }
        let value = queue.next;
        queue.next += 1;
        queue.held.push_back(Held {
            command,
            value,
            waits: waits.to_vec(),
            device_waits: device_waits.to_vec(),
            signals: signals.to_vec(),
            handed,
        });
        // Taking a submission raises no gate: one found raised here was
        // raised by a signal whose own release saw it first.
        self.inner.release(queue, GateOpening::Signalled);
        if let Err(err) = queue.refused(value) {
            if matches!(err, ExecutionError::DeviceRefused { .. })
                && queue
                    .transient_refusals
                    .last()
                    .is_some_and(|&(from, through, _)| from == value && through == value)
                && queue.next == value + 1
            {
                queue.transient_refusals.pop();
                queue.next = value;
            }
            return Err(err);
        }
        Ok(value)
    }

    /// Whether a host-gated submission is currently parked on the compute
    /// queue (`queue.waiting`) or holding later submissions in `queue.held`.
    pub fn has_parked_host_gate(&self) -> bool {
        self.queue().is_host_gated()
    }

    /// Wait until every parked host-gated submission on the compute queue has
    /// had its host gate raised and drained out of `queue.held`. Never call
    /// from a thread responsible for answering a host gate or while holding
    /// submission-order locks.
    pub fn wait_host_gates_open(&self) -> Result<(), ExecutionError> {
        wait_for_host_gates_open(&self.inner.queue, &self.inner.handover, &self.inner.lost)
    }

    /// Submit the held submissions whose gates the host has raised, in
    /// order: after a host signal raised one, for `opening`.
    pub(crate) fn release(&self, opening: GateOpening) {
        let mut queue = self.queue();
        self.inner.release(&mut queue, opening);
    }

    /// The device timeline value of the latest submission.
    pub(crate) fn submitted(&self) -> u64 {
        self.queue().next - 1
    }

    /// The timeline value every completed submission has reached; the
    /// device's loss where it cannot say.
    fn completed(&self) -> Result<u64, ExecutionError> {
        let value = self
            .inner
            .semaphore_counter(self.inner.timeline, || Some(self.inner.submitted_timeline()))?;
        self.inner.last_completed.fetch_max(value, Ordering::Relaxed);
        Ok(value)
    }

    /// Whether the submission that took `value` completed, without waiting:
    /// `Ok(false)` while it runs; its error where the queue refused it or
    /// one before it held ([`Self::submit_with`]), or the device is lost.
    pub(crate) fn reached(&self, value: u64) -> Result<bool, ExecutionError> {
        let target = {
            let queue = self.queue();
            queue.lost(value)?;
            queue.wait_target(value)
        };
        if target > 0 && self.completed()? < target {
            return Ok(false);
        }
        self.queue().refused(value).map(|()| true)
    }

    /// Wait for the submission that took `value` to end; its error where
    /// the queue refused it or one before it held ([`Self::submit_with`]),
    /// or the device is lost.
    pub(crate) fn wait(&self, value: u64) -> Result<(), ExecutionError> {
        self.ended(value)?;
        self.queue().refused(value)
    }

    /// Wait for the submission that took `value` to end, run or refused,
    /// so the device uses nothing it used any more; the device's loss
    /// where it cannot say. The driver waits only on a submission handed
    /// to the queue, or refused with the timeline raised past it: one held
    /// is waited on here until it is either, so a refusal or device loss
    /// anywhere on the logical device ends the wait with its loss
    /// ([`Inner::refuse`], [`Inner::lose`]).
    pub(crate) fn ended(&self, value: u64) -> Result<(), ExecutionError> {
        self.inner.ended(value)
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.inner.queue.lock().expect("queue lock is never poisoned")
    }

    /// Wait while the host hold behind a shut gate is at capacity
    /// ([`MAX_HELD_SUBMISSIONS`]) before allocating another batch's command
    /// buffer and query pool.
    pub(crate) fn wait_held_room(&self) -> Result<(), ExecutionError> {
        wait_for_held_room(
            &self.inner.queue,
            &self.inner.handover,
            &self.inner.lost,
            MAX_HELD_SUBMISSIONS,
        )
    }

    /// Enforce [`MAX_IN_FLIGHT_SUBMISSIONS`] on unblocked GPU submissions
    /// before opening a new batch, waiting on older timeline values so an
    /// un-gated submission burst can never exhaust driver queue/CB/DMA-packet
    /// limits or accumulate unbounded live timestamp query slices.
    pub(crate) fn wait_in_flight_room(&self) -> Result<(), ExecutionError> {
        self.inner.check_lost()?;
        let (unblocked, target_opt) = {
            let queue = self.queue();
            if let Some((_, refusal)) = &queue.refused {
                return Err(refusal.error().clone());
            }
            let unblocked = queue.last_unblocked_handed;
            let cached_completed = self.inner.last_completed.load(Ordering::Relaxed);
            (
                unblocked,
                in_flight_wait_target(unblocked, cached_completed, MAX_IN_FLIGHT_SUBMISSIONS),
            )
        };
        if target_opt.is_none() {
            return Ok(());
        }
        let completed = self.completed()?;
        let Some(raw_target) =
            in_flight_wait_target(unblocked, completed, MAX_IN_FLIGHT_SUBMISSIONS)
        else {
            return Ok(());
        };
        let target = self.queue().wait_target(raw_target);
        if target == 0 {
            return Ok(());
        }
        self.inner
            .wait_timeline_bounded(self.inner.timeline, target, false, || {
                self.inner.submitted_timeline()
            })?;
        self.inner.last_completed.fetch_max(target, Ordering::Relaxed);
        Ok(())
    }

    /// The recording lock, without retiring what completed submissions
    /// used: for recording that takes nothing they free.
    pub(crate) fn locked(&self) -> MutexGuard<'_, Recording> {
        self.inner
            .recording
            .lock()
            .expect("recording lock is never poisoned")
    }

    /// The recording lock, with what completed submissions used retired
    /// for reuse; the device's loss where it cannot say which completed.
    pub(crate) fn recording(&self) -> Result<MutexGuard<'_, Recording>, ExecutionError> {
        let mut recording = self.locked();
        let completed = self.completed()?;
        let deferred = self.inner.retire_up_to(&mut recording, completed);
        if !deferred.is_empty() {
            // Release `self.recording` before dropping retired wait owners or
            // `Arc<Opened>` references: dropping an `Opened` runs
            // `Opened::drop -> retire_completed_best_effort`, which re-locks
            // `self.recording`.
            drop(recording);
            drop(deferred);
            recording = self.locked();
        }
        Ok(recording)
    }

    /// A primary command buffer, reset and ready to begin.
    pub(crate) fn command(
        &self,
        recording: &mut Recording,
        level: vk::CommandBufferLevel,
    ) -> Result<vk::CommandBuffer, ExecutionError> {
        if level == vk::CommandBufferLevel::PRIMARY {
            if let Some(command) = recording.free_commands.pop() {
                memory_call(
                    unsafe {
                        self.inner
                            .device
                            .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
                    },
                    "vkResetCommandBuffer",
                    0,
                    &self.inner,
                    ExecutionError::SubmissionFailed,
                )?;
                return Ok(command);
            }
        }
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(recording.pool)
            .level(level)
            .command_buffer_count(1);
        memory_call(
            unsafe { self.inner.device.allocate_command_buffers(&info) },
            "vkAllocateCommandBuffers",
            0,
            &self.inner,
            ExecutionError::SubmissionFailed,
        )
        .map(|commands| commands[0])
    }

    /// Allocate one secondary command buffer for a recorded `DirectGraph` from
    /// a dedicated sharded `VkCommandPool` (at most [`SECONDARY_POOL_CAPACITY`]
    /// live secondary CBs per pool, separate from `recording.pool`).
    pub(crate) fn secondary_command(
        &self,
        recording: &mut Recording,
    ) -> Result<(vk::CommandPool, vk::CommandBuffer), ExecutionError> {
        let pool_index = if let Some(idx) = recording
            .secondary_pools
            .iter()
            .position(|entry| entry.live < SECONDARY_POOL_CAPACITY)
        {
            idx
        } else {
            let create_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(self.inner.info.queue_family);
            let pool = memory_call(
                unsafe { self.inner.device.create_command_pool(&create_info, None) },
                "vkCreateCommandPool (secondary)",
                0,
                &self.inner,
                ExecutionError::SubmissionFailed,
            )?;
            recording.secondary_pools.push(SecondaryPool { pool, live: 0 });
            recording.secondary_pools.len() - 1
        };
        let pool = recording.secondary_pools[pool_index].pool;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::SECONDARY)
            .command_buffer_count(1);
        let command = memory_call(
            unsafe { self.inner.device.allocate_command_buffers(&info) },
            "vkAllocateCommandBuffers (secondary)",
            0,
            &self.inner,
            ExecutionError::SubmissionFailed,
        )?[0];
        recording.secondary_pools[pool_index].live += 1;
        Ok((pool, command))
    }

    /// A 2-query timestamp slice sub-allocated from a shared slab query pool
    /// (`TIMESTAMP_SLAB_QUERIES` queries per slab), avoiding per-submission
    /// `vkCreateQueryPool` / `vkDestroyQueryPool` driver BO churn.
    pub(crate) fn measured_queries(
        &self,
        recording: &mut Recording,
    ) -> Result<QuerySlice, ExecutionError> {
        let (pool, first) = recording.timestamp_slabs.alloc(|query_count| {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(query_count);
            memory_call(
                unsafe { self.inner.device.create_query_pool(&info, None) },
                "vkCreateQueryPool",
                0,
                &self.inner,
                ExecutionError::SubmissionFailed,
            )
        })?;
        self.inner
            .timestamp_slabs_len
            .store(recording.timestamp_slabs.len(), Ordering::Relaxed);
        Ok(QuerySlice::Slab { pool, first })
    }

    /// A dedicated timestamp query pool of at least `queries` queries (for
    /// variable-length `Timed` batches).
    pub(crate) fn queries(
        &self,
        recording: &mut Recording,
        queries: u32,
    ) -> Result<QuerySlice, ExecutionError> {
        if let Some(index) = recording
            .free_queries
            .iter()
            .position(|(_, capacity)| *capacity >= queries)
        {
            let (pool, count) = recording.free_queries.swap_remove(index);
            return Ok(QuerySlice::Dedicated { pool, count });
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(queries);
        memory_call(
            unsafe { self.inner.device.create_query_pool(&info, None) },
            "vkCreateQueryPool",
            0,
            &self.inner,
            ExecutionError::SubmissionFailed,
        )
        .map(|pool| QuerySlice::Dedicated { pool, count: queries })
    }

    /// An argument chunk from the dedicated mandatory submission argument pool.
    pub(crate) fn argument_chunk(
        &self,
        _recording: &mut Recording,
    ) -> Result<Range, ExecutionError> {
        let reused = self
            .opened
            .free_chunks
            .lock()
            .expect("free chunks lock is never poisoned")
            .pop();
        match reused {
            Some(chunk) => Ok(chunk),
            None => self.inner.memory.allocate(
                &self.inner.device,
                self.opened.pools.arguments(),
                ARGUMENT_CHUNK_BYTES,
                256,
                &self.opened.stores,
            ),
        }
    }

    pub(crate) fn retire(&self, retired: Retired) {
        let mut recording = self
            .inner
            .recording
            .lock()
            .expect("recording lock is never poisoned");
        recording
            .retired
            .push((retired, Arc::downgrade(&self.opened)));
        self.inner
            .retired_len
            .store(recording.retired.len(), Ordering::Relaxed);
    }

    /// Settle the charge of the driver's own memory for the device (the
    /// logical device, pipelines, command, query and graph memory) to what
    /// the driver holds now, on the own entry of the store of the device's
    /// own storage ([`MemoryStores::own`]): grown or shrunk, never refused.
    /// The embedder's ledger runs it before each reading of the store.
    /// Returns what the driver grants the process of the device heaps
    /// beyond its usage (budget less usage), read in the one
    /// `VK_EXT_memory_budget` query the charge was settled from: the grant
    /// and the usage the ledger counts are of one instant, so a driver that
    /// shows a free late shows it late in both, and the freed bytes stay
    /// counted as the driver's until it does.
    pub fn reconcile_driver_memory(&self) -> u64 {
        self.reconcile_driver_headroom().left
    }

    /// Like [`Self::reconcile_driver_memory`], returning the full per-epoch
    /// [`crate::ReconcileHeadroom`] (`left`, `device_local_left`, `max_block_left`)
    /// from the same `VK_EXT_memory_budget` query.
    pub fn reconcile_driver_headroom(&self) -> crate::ReconcileHeadroom {
        self.inner
            .memory
            .reconcile_headroom(&self.own(), &self.opened.driver_charge)
    }

    /// Read-only live [`crate::ReconcileHeadroom`] across `device_heaps`
    /// without mutating the driver-memory charge (safe for per-block growth
    /// guards on background resize threads).
    pub fn heap_headroom(&self) -> crate::ReconcileHeadroom {
        self.inner.memory.heap_headroom()
    }

    /// The driver memory charged, as last reconciled (`DriverMemory`).
    pub fn driver_charged(&self) -> u64 {
        self.opened
            .driver_charge
            .lock()
            .expect("driver charge lock poisoned")
            .as_ref()
            .map_or(0, Charge::bytes)
    }

    /// The driver memory held now, read exactly (no block in transition),
    /// without charging it: what the next reconciliation will find at
    /// least.
    pub fn driver_held(&self) -> u64 {
        self.inner.memory.unheld().1.driver
    }

    /// `VK_EXT_memory_budget` of the heaps device storage is allocated
    /// from.
    pub fn memory_budget(&self) -> MemoryBudget {
        self.inner.memory.memory_budget()
    }
}

/// `VK_EXT_memory_budget` of the heaps the device's storage is allocated
/// from, together. The budget is what the driver grants this process of the
/// heaps, its own usage included.
pub(crate) fn memory_budget(instance: &Instance, physical: vk::PhysicalDevice, heaps: &[u32]) -> MemoryBudget {
    let budgets = heap_budgets(instance, physical);
    heaps
        .iter()
        .map(|&heap| budgets[heap as usize])
        .fold(
            MemoryBudget {
                heap_budget_bytes: 0,
                heap_usage_bytes: 0,
            },
            |sum, heap| MemoryBudget {
                heap_budget_bytes: sum.heap_budget_bytes + heap.budget,
                heap_usage_bytes: sum.heap_usage_bytes + heap.usage,
            },
        )
}

/// One heap's `VK_EXT_memory_budget`: what the driver grants this process
/// of the heap, and what the process uses of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapBudget {
    /// `heapBudget`: what the driver grants this process of the heap, its
    /// own usage included.
    pub budget: u64,
    /// `heapUsage`: what this process uses of the heap.
    pub usage: u64,
}

/// Identity used to relocate a physical device on a fresh `VkInstance` when a
/// driver hot-swap (such as a live Windows GPU driver update) poisons the
/// cached instance so `VK_EXT_memory_budget` silently reports `budget == 0`
/// for every heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceHandleIdentity {
    uuid: [u8; 16],
    luid: Option<[u8; 8]>,
    pci: Option<seismic_topology::PciLocation>,
}

#[derive(Clone)]
struct DeviceHandleTarget {
    instance: Arc<Instance>,
    physical: vk::PhysicalDevice,
}

fn match_refreshed_identity<T>(
    identity: DeviceHandleIdentity,
    candidates: &[T],
    ident_of: impl Fn(&T) -> DeviceHandleIdentity,
) -> Option<&T> {
    candidates
        .iter()
        .find(|candidate| ident_of(candidate).uuid == identity.uuid)
        .or_else(|| {
            identity.luid.and_then(|luid| {
                candidates
                    .iter()
                    .find(|candidate| ident_of(candidate).luid == Some(luid))
            })
        })
        .or_else(|| {
            identity.pci.and_then(|pci| {
                candidates
                    .iter()
                    .find(|candidate| ident_of(candidate).pci == Some(pci))
            })
        })
}

fn query_heap_budgets_with_refresh<T: Clone>(
    slot: &RwLock<T>,
    mut query: impl FnMut(&T) -> Vec<HeapBudget>,
    mut refresh: impl FnMut(&T) -> Option<T>,
) -> Vec<HeapBudget> {
    let current = slot
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let budgets = query(&current);
    if !budgets.iter().all(|heap| heap.budget == 0) {
        return budgets;
    }
    let mut guard = slot.write().unwrap_or_else(PoisonError::into_inner);
    let recheck = query(&guard);
    if !recheck.iter().all(|heap| heap.budget == 0) {
        return recheck;
    }
    if let Some(refreshed) = refresh(&guard) {
        let updated = query(&refreshed);
        *guard = refreshed;
        return updated;
    }
    recheck
}

/// An unopened physical device. It holds its instance, so the handle is
/// valid for as long as it is held, and self-heals onto a fresh `VkInstance`
/// if a live driver upgrade poisons the cached instance.
#[derive(Clone)]
pub struct DeviceHandle {
    target: Arc<RwLock<DeviceHandleTarget>>,
    identity: DeviceHandleIdentity,
}

impl DeviceHandle {
    pub(crate) fn new(
        instance: Arc<Instance>,
        physical: vk::PhysicalDevice,
        uuid: [u8; 16],
        luid: Option<[u8; 8]>,
        pci: Option<seismic_topology::PciLocation>,
    ) -> Self {
        Self {
            target: Arc::new(RwLock::new(DeviceHandleTarget { instance, physical })),
            identity: DeviceHandleIdentity { uuid, luid, pci },
        }
    }

    pub(crate) fn snapshot(&self) -> (Arc<Instance>, vk::PhysicalDevice) {
        let guard = self.target.read().unwrap_or_else(PoisonError::into_inner);
        (Arc::clone(&guard.instance), guard.physical)
    }

    /// Every heap's `VK_EXT_memory_budget` budget and usage, in heap order,
    /// read without a logical device. The extension is in the floor, so
    /// every device meeting it reports budgets. If every heap reports
    /// `budget == 0` (the signature of a poisoned `VkInstance` after a live
    /// Windows GPU driver hot-swap), invalidates the stale instance, creates a
    /// fresh `VkInstance`, relocates this physical device, swaps it in, and
    /// re-queries once.
    pub fn heap_budgets(&self) -> Vec<HeapBudget> {
        query_heap_budgets_with_refresh(
            &self.target,
            |target| heap_budgets(&target.instance, target.physical),
            |stale| {
                tracing::warn!(
                    uuid = %device_info::hex(&self.identity.uuid),
                    luid = ?self.identity.luid,
                    pci = ?self.identity.pci,
                    "Vulkan DeviceHandle observed all heaps reporting budget == 0; refreshing onto a fresh VkInstance"
                );
                crate::instance::invalidate(&stale.instance);
                match crate::discover_fresh() {
                    Ok(descriptions) => {
                        if let Some(matched) =
                            match_refreshed_identity(self.identity, &descriptions, |d| {
                                DeviceHandleIdentity {
                                    uuid: d.info.uuid,
                                    luid: d.info.luid,
                                    pci: d.info.pci,
                                }
                            })
                        {
                            let (instance, physical) = matched.handle.snapshot();
                            let refreshed = DeviceHandleTarget { instance, physical };
                            let updated = heap_budgets(&refreshed.instance, refreshed.physical);
                            let total_budget: u64 = updated.iter().map(|h| h.budget).sum();
                            if total_budget > 0 {
                                tracing::info!(
                                    uuid = %device_info::hex(&matched.info.uuid),
                                    driver_info = %matched.info.driver_info,
                                    total_budget,
                                    "Vulkan DeviceHandle recovered non-zero heap budgets on a fresh VkInstance"
                                );
                            } else {
                                tracing::warn!(
                                    uuid = %device_info::hex(&matched.info.uuid),
                                    "Vulkan DeviceHandle still observed budget == 0 after refreshing VkInstance"
                                );
                            }
                            Some(refreshed)
                        } else {
                            tracing::warn!(
                                uuid = %device_info::hex(&self.identity.uuid),
                                discovered = descriptions.len(),
                                "Vulkan DeviceHandle could not relocate physical device on fresh VkInstance"
                            );
                            None
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            uuid = %device_info::hex(&self.identity.uuid),
                            %error,
                            "Vulkan DeviceHandle failed to create fresh VkInstance while recovering zero heap budgets"
                        );
                        None
                    }
                }
            },
        )
    }
}

impl std::fmt::Debug for DeviceHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (_, physical) = self.snapshot();
        f.debug_tuple("DeviceHandle").field(&physical).finish()
    }
}

/// Every heap's budget of `physical`, a device meeting the floor (which
/// requires the extension); a physical-device query needs no logical
/// device.
pub(crate) fn heap_budgets(instance: &Instance, physical: vk::PhysicalDevice) -> Vec<HeapBudget> {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe {
        instance
            .raw()
            .get_physical_device_memory_properties2(physical, &mut properties)
    };
    (0..properties.memory_properties.memory_heap_count as usize)
        .map(|heap| HeapBudget {
            budget: budget.heap_budget[heap],
            usage: budget.heap_usage[heap],
        })
        .collect()
}

/// Maximum byte length of a single `vkCmdUpdateBuffer` call
/// (`VUID-vkCmdUpdateBuffer-dataSize-00036`).
const UPDATE_BUFFER_MAX_BYTES: usize = 65536;

/// Split `bytes` written at `offset` into `(chunk_offset, chunk)` pieces each
/// within `vkCmdUpdateBuffer`'s 65536-byte limit.
fn update_buffer_chunks(offset: u64, bytes: &[u8]) -> impl Iterator<Item = (u64, &[u8])> {
    assert_eq!(
        offset % 4,
        0,
        "vkCmdUpdateBuffer precondition: dstOffset ({offset}) must be a multiple of 4"
    );
    assert_eq!(
        bytes.len() % 4,
        0,
        "vkCmdUpdateBuffer precondition: dataSize ({}) must be a multiple of 4",
        bytes.len()
    );
    bytes
        .chunks(UPDATE_BUFFER_MAX_BYTES)
        .enumerate()
        .map(move |(index, chunk)| (offset + (index * UPDATE_BUFFER_MAX_BYTES) as u64, chunk))
}

/// Record one or more `vkCmdUpdateBuffer` commands to write `bytes` into
/// `buffer` starting at `offset`, chunked to the 65536-byte Vulkan limit
/// (`VUID-vkCmdUpdateBuffer-dataSize-00036`).
pub(crate) unsafe fn cmd_update_buffer(
    device: &ash::Device,
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    bytes: &[u8],
) {
    for (chunk_offset, chunk) in update_buffer_chunks(offset, bytes) {
        device.cmd_update_buffer(command, buffer, chunk_offset, chunk);
    }
}

/// One global memory barrier.
pub(crate) unsafe fn barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    source_stage: vk::PipelineStageFlags2,
    source_access: vk::AccessFlags2,
    destination_stage: vk::PipelineStageFlags2,
    destination_access: vk::AccessFlags2,
) {
    let barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(source_stage)
        .src_access_mask(source_access)
        .dst_stage_mask(destination_stage)
        .dst_access_mask(destination_access)];
    device.cmd_pipeline_barrier2(
        command,
        &vk::DependencyInfo::default().memory_barriers(&barriers),
    );
}

fn creation<T>(result: Result<T, vk::Result>, what: &str) -> Result<T, OpenError> {
    result.map_err(|error| {
        let reason = format!("{what} failed: {error}");
        match error {
            vk::Result::ERROR_DEVICE_LOST => OpenError::DeviceLost(reason),
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_TOO_MANY_OBJECTS => {
                OpenError::Busy(reason)
            }
            _ => OpenError::Creation(reason),
        }
    })
}

/// Attempt `open(false)`; if it hits [`OpenError::DeviceLost`], retry
/// `open(true)` (on a fresh `VkInstance`) across `delays` so a stale
/// pre-TDR `VkInstance` or an in-progress WDDM display-driver reset recovers
/// transparently. Once a device loss has been observed, transient
/// [`OpenError::Missing`] during WDDM adapter re-enumeration is also retried
/// within the same bounded window, preserving the last [`OpenError::DeviceLost`]
/// if the device never comes back.
fn recover_open_on_device_lost<T>(
    delays: &[Duration],
    mut open: impl FnMut(bool) -> Result<T, OpenError>,
    mut sleep: impl FnMut(Duration),
) -> Result<T, OpenError> {
    let mut last_lost = match open(false) {
        Ok(device) => return Ok(device),
        Err(OpenError::DeviceLost(reason)) => {
            tracing::warn!(
                reason = %reason,
                retries = delays.len(),
                "Vulkan device open hit VK_ERROR_DEVICE_LOST; retrying on a fresh VkInstance"
            );
            reason
        }
        Err(other) => return Err(other),
    };
    for (attempt, &delay) in delays.iter().enumerate() {
        if !delay.is_zero() {
            sleep(delay);
        }
        match open(true) {
            Ok(device) => {
                tracing::info!(
                    attempt = attempt + 1,
                    "Vulkan device open recovered on a fresh VkInstance after VK_ERROR_DEVICE_LOST"
                );
                return Ok(device);
            }
            Err(OpenError::DeviceLost(reason)) => {
                last_lost = reason;
            }
            Err(OpenError::Missing) => {
                // During a Windows WDDM TDR display-driver reset the adapter
                // can briefly vanish from `vkEnumeratePhysicalDevices` before
                // reappearing; keep retrying within the bounded window.
            }
            Err(other) => return Err(other),
        }
    }
    Err(OpenError::DeviceLost(last_lost))
}

impl Inner {
    fn create(
        instance: Arc<Instance>,
        physical: vk::PhysicalDevice,
        info: DeviceInfo,
        properties: Properties,
        unified_heap_cap: Option<u64>,
    ) -> Result<Self, OpenError> {
        let target = info.formation(&properties);
        let budgets_before = heap_budgets(&instance, physical);
        let raw = instance.raw();
        let mut extensions: Vec<&CStr> = device_info::FLOOR_EXTENSIONS.to_vec();
        // Enabled wherever the device supports it, whether or not formation
        // takes the path, so the measurement job's probes reach it.
        let matrix = info.queried_cooperative_matrix();
        if matrix {
            extensions.push(ash::khr::cooperative_matrix::NAME);
        }
        if target.f32_atomic_add {
            extensions.push(ash::ext::shader_atomic_float::NAME);
        }
        let shader_fma_enabled = info.shader_fma().float32;
        if shader_fma_enabled {
            extensions.push(device_info::SHADER_FMA_EXTENSION);
        }
        if target.subgroup_uniform_control_flow {
            extensions.push(ash::khr::shader_subgroup_uniform_control_flow::NAME);
        }
        let maximal_reconvergence_enabled = info.queried_maximal_reconvergence();
        if maximal_reconvergence_enabled {
            extensions.push(ash::khr::shader_maximal_reconvergence::NAME);
        }
        if info.pipeline_statistics {
            extensions.push(ash::khr::pipeline_executable_properties::NAME);
        }
        if info.memory_priority {
            extensions.push(ash::ext::memory_priority::NAME);
        }
        let extension_names = extensions
            .iter()
            .map(|name| name.as_ptr())
            .collect::<Vec<_>>();
        let mut shader_fma = device_info::ShaderFmaFeatures::default();
        shader_fma.float16 = info.shader_fma().float16.into();
        shader_fma.float32 = shader_fma_enabled.into();
        shader_fma.float64 = info.shader_fma().float64.into();

        let mut explicit = device_info::explicit_layout_features(
            info.workgroup_memory_explicit_layout_8_bit_access,
        );
        let mut cooperative =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
            .shader_buffer_float32_atomic_add(true);
        let mut uniform_control_flow = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default()
            .shader_subgroup_uniform_control_flow(true);
        let mut maximal_reconvergence =
            vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
        let mut f11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = device_info::vulkan_1_2_features(
            info.queried_float16(),
            target.shared_int64_atomics,
        );
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .maintenance4(true)
            .pipeline_creation_cache_control(true)
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .shader_integer_dot_product(true);
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .features(
                vk::PhysicalDeviceFeatures::default()
                    .shader_int64(true)
                    .shader_int16(true),
            )
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut explicit);
        if matrix {
            features = features.push_next(&mut cooperative);
        }
        if target.f32_atomic_add {
            features = features.push_next(&mut atomic_float);
        }
        if shader_fma_enabled {
            features = features.push_next(&mut shader_fma);
        }
        if target.subgroup_uniform_control_flow {
            features = features.push_next(&mut uniform_control_flow);
        }
        if maximal_reconvergence_enabled {
            features = features.push_next(&mut maximal_reconvergence);
        }
        let mut executables =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        if info.pipeline_statistics {
            features = features.push_next(&mut executables);
        }
        let mut memory_priority =
            vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
        if info.memory_priority {
            features = features.push_next(&mut memory_priority);
        }
        let priorities = [1.0f32; 2];
        // The second queue, of the first's family or of a family of its own.
        let side_family = info.side_family;
        let shares_family = side_family == Some(info.queue_family);
        let mut queues = vec![vk::DeviceQueueCreateInfo::default()
            .queue_family_index(info.queue_family)
            .queue_priorities(&priorities[..if shares_family { 2 } else { 1 }])];
        if let Some(family) = side_family.filter(|_| !shares_family) {
            queues.push(vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities[..1]));
        }
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extension_names)
            .push_next(&mut features);
        let device = creation(
            unsafe { raw.create_device(physical, &create_info, None) },
            "vkCreateDevice",
        )?;
        // From here every created object is destroyed by `Drop` (null
        // handles are ignored), so partial construction cleans up.
        let queue = unsafe { device.get_device_queue(info.queue_family, 0) };
        let side = side_family.map(|family| {
            Mutex::new(Side {
                raw: unsafe { device.get_device_queue(family, u32::from(shares_family)) },
                pool: vk::CommandPool::null(),
                command: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                fence_dirty: false,
            })
        });
        let executables = info
            .pipeline_statistics
            .then(|| ash::khr::pipeline_executable_properties::Device::new(raw, &device));
        // The tables: the device's own block on the device placement's
        // first kind, held as the driver's memory (`Inner::tables`).
        let formed = Memory::new(
            &info,
            &device,
            instance.clone(),
            physical,
            &budgets_before,
            unified_heap_cap,
        )
            .map_err(|reason| OpenError::Creation(reason.into()))
            .and_then(|memory| {
                let tables = memory
                    .driver_block(&device, memory.device_kind(), seismic_native_library::VULKAN_TABLES.len() as u64)
                    .map_err(OpenError::of)?;
                Ok((memory, tables))
            });
        let (memory, tables) = match formed {
            Ok(formed) => formed,
            Err(error) => {
                let _destroying = PIPELINES.write().unwrap_or_else(PoisonError::into_inner);
                unsafe { device.destroy_device(None) };
                return Err(error);
            }
        };
        let mut inner = Self {
            device,
            info,
            properties,
            memory,
            layout: vk::PipelineLayout::null(),
            timeline: vk::Semaphore::null(),
            queue: Mutex::new(Queue {
                raw: queue,
                next: 1,
                last_unblocked_handed: 0,
                held: std::collections::VecDeque::new(),
                waiting: None,
                refused: None,
                transient_refusals: Vec::new(),
            }),
            handover: Condvar::new(),
            lost: OnceLock::new(),
            #[cfg(test)]
            on_handover_wait: Mutex::new(None),
            side,
            executables,
            recording: Mutex::new(Recording {
                pool: vk::CommandPool::null(),
                free_commands: Vec::new(),
                secondary_pools: Vec::new(),
                free_queries: Vec::new(),
                timestamp_slabs: TimestampSlabs::new(TIMESTAMP_SLAB_QUERIES),
                retired: Vec::new(),
            }),
            submitted_timeline: AtomicU64::new(0),
            handed_value: AtomicU64::new(0),
            last_completed: AtomicU64::new(0),
            retired_len: AtomicUsize::new(0),
            timestamp_slabs_len: AtomicUsize::new(0),
            graphs: std::sync::atomic::AtomicU64::new(0),
            tables,
            instance,
            destroyed: Ends(Arc::default()),
        };
        let device = &inner.device;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(16)];
        inner.layout = creation(
            unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                    None,
                )
            },
            "vkCreatePipelineLayout",
        )?;
        let mut timeline = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        inner.timeline = creation(
            unsafe {
                device.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                    None,
                )
            },
            "vkCreateSemaphore",
        )?;
        let pool = creation(
            unsafe {
                device.create_command_pool(&command_pool_info(inner.info.queue_family), None)
            },
            "vkCreateCommandPool",
        )?;
        inner
            .recording
            .get_mut()
            .expect("recording lock is never poisoned")
            .pool = pool;
        Ok(inner)
    }

    #[must_use]
    fn retire_up_to(&self, recording: &mut Recording, completed: u64) -> DeferredRetirement {
        let mut deferred = DeferredRetirement::default();
        let mut index = 0;
        while index < recording.retired.len() {
            if recording.retired[index].0.value <= completed {
                let (mut retired, owner) = recording.retired.swap_remove(index);
                deferred.wait_owners.append(&mut retired._wait_owners);
                match retired.command {
                    Some(RetiredCommand::Primary(command)) => recording.free_commands.push(command),
                    Some(RetiredCommand::Secondary { pool, command }) => {
                        unsafe {
                            self.device.free_command_buffers(pool, &[command]);
                        }
                        if let Some(entry) = recording
                            .secondary_pools
                            .iter_mut()
                            .find(|entry| entry.pool == pool)
                        {
                            entry.live = entry.live.saturating_sub(1);
                        }
                    }
                    None => {}
                }
                match retired.queries {
                    Some(QuerySlice::Slab { pool, first }) => {
                        recording.timestamp_slabs.release(pool, first);
                    }
                    Some(QuerySlice::Dedicated { pool, count }) => {
                        recording.free_queries.push((pool, count));
                    }
                    None => {}
                }
                if !retired.arguments.is_empty() {
                    match owner.upgrade() {
                        Some(opened) => {
                            opened
                                .free_chunks
                                .lock()
                                .expect("free chunks lock is never poisoned")
                                .extend(retired.arguments);
                            if !deferred.opens.iter().any(|existing| Arc::ptr_eq(existing, &opened)) {
                                deferred.opens.push(opened);
                            }
                        }
                        None => {
                            for chunk in retired.arguments {
                                self.memory.release(&self.device, &chunk);
                            }
                        }
                    }
                }
            } else {
                index += 1;
            }
        }
        let cap = free_cap(recording.retired.len());
        let excess_commands = trim_to_cap(&mut recording.free_commands, free_command_cap(recording.retired.len()));
        if !excess_commands.is_empty() {
            unsafe {
                self.device
                    .free_command_buffers(recording.pool, &excess_commands)
            };
        }
        for (pool, _) in trim_to_cap(&mut recording.free_queries, cap) {
            unsafe { self.device.destroy_query_pool(pool, None) };
        }
        recording.timestamp_slabs.reclaim_overflow(|pool| unsafe {
            self.device.destroy_query_pool(pool, None);
        });
        let mut sec_idx = recording.secondary_pools.len();
        while recording.secondary_pools.len() > 1 && sec_idx > 0 {
            sec_idx -= 1;
            if recording.secondary_pools[sec_idx].live == 0 {
                let empty = recording.secondary_pools.remove(sec_idx);
                unsafe { self.device.destroy_command_pool(empty.pool, None) };
            }
        }
        self.retired_len
            .store(recording.retired.len(), Ordering::Relaxed);
        self.timestamp_slabs_len
            .store(recording.timestamp_slabs.len(), Ordering::Relaxed);
        let chunk_cap = free_chunk_cap(recording.retired.len());
        for opened in &deferred.opens {
            let excess_chunks = {
                let mut free = opened
                    .free_chunks
                    .lock()
                    .expect("free chunks lock is never poisoned");
                trim_to_cap(&mut free, chunk_cap)
            };
            for chunk in excess_chunks {
                self.memory.release(&self.device, &chunk);
            }
        }
        deferred
    }

    fn retire_completed_best_effort(&self) {
        let Ok(completed) =
            self.semaphore_counter(self.timeline, || Some(self.submitted_timeline()))
        else {
            return;
        };
        let deferred = {
            let mut recording = self
                .recording
                .lock()
                .expect("recording lock is never poisoned");
            self.retire_up_to(&mut recording, completed)
        };
        drop(deferred);
    }

    fn create_staging(&self, pools: &DevicePools, stores: &MemoryStores) -> Result<Staging, ExecutionError> {
        let device = &self.device;
        let pool = self.vk("vkCreateCommandPool", |device| unsafe {
            device.create_command_pool(&command_pool_info(self.info.queue_family), None)
        })?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command = match self.vk("vkAllocateCommandBuffers", |device| unsafe {
            device.allocate_command_buffers(&info)
        }) {
            Ok(commands) => commands[0],
            Err(error) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(error);
            }
        };
        let staging_bytes = self.staging_bytes();
        let range = match self
            .memory
            .allocate(device, pools.staging(), staging_bytes, 256, stores)
        {
            Ok(range) => range,
            Err(error) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(error);
            }
        };
        Ok(Staging {
            pool,
            command,
            range,
            last_value: 0,
        })
    }

    fn staging_bytes(&self) -> u64 {
        staging_bytes_for_device(self.info.memory.device_local_bytes(), None)
    }
}

impl Device {
    /// Whether the second queue is open (`DeviceInfo::side_family`): what zeroes
    /// pool blocks and runs transfers beside the first's work.
    pub fn has_side_queue(&self) -> bool {
        self.inner.side.is_some()
    }

    /// Live headroom `(available, excess)` for host-tier pool blocks on a
    /// discrete device's non-device-local (GTT / WDDM shared) heap, keeping
    /// command-submission headroom free. `None` on unified devices without a
    /// separate host-tier heap.
    pub fn host_tier_room(&self) -> Option<(u64, u64)> {
        self.inner.memory.host_tier_room()
    }

    /// The device's main compute queue timeline semaphore.
    pub(crate) fn timeline_semaphore(&self) -> vk::Semaphore {
        self.inner.timeline
    }

    /// Submit `submits` to the second queue, with no fence: their own
    /// semaphores signal their completion.
    pub(crate) fn submit_side(&self, submits: &[vk::SubmitInfo2<'_>]) -> Result<(), ExecutionError> {
        let side = self
            .inner
            .side
            .as_ref()
            .expect("a transfer queue exists only beside a second queue")
            .lock()
            .expect("side queue lock is never poisoned");
        self.inner.vk("vkQueueSubmit2", |device| unsafe {
            device.queue_submit2(side.raw, submits, vk::Fence::null())
        })
    }
}

impl Inner {
    /// Write zero over each `(range, offset, bytes)` (whole words, with
    /// `offset` within the range's block) on the second queue, waited on:
    /// beside work the first queue runs or holds parked, which never waits
    /// for it. The fence's signal makes the zeros available, and the
    /// leading barrier of every later submission
    /// (`direct::compute_barrier`) makes them visible to its work.
    ///
    /// # Panics
    /// On a device without a second queue, which zeroes on its first
    /// (`Device::allocate_block`).
    pub(crate) fn zero(&self, regions: &[(&Range, u64, u64)]) -> Result<(), ExecutionError> {
        self.check_lost()?;
        let device = &self.device;
        let mut side = self
            .side
            .as_ref()
            .expect("only a device with a second queue zeroes on it")
            .lock()
            .expect("side queue lock is never poisoned");
        // Formed whole or not at all: the pool, then its command buffer and
        // the fence, each kept only once all are formed (`Drop` destroys a
        // formed pool and fence).
        if side.fence == vk::Fence::null() {
            let side_family = self.info.side_family.expect("a second queue has a family");
            let pool = self.vk("vkCreateCommandPool", |device| unsafe {
                device.create_command_pool(&command_pool_info(side_family), None)
            })?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let formed = self
                .vk("vkAllocateCommandBuffers", |device| unsafe {
                    device.allocate_command_buffers(&info)
                })
                .and_then(|commands| {
                    self.vk("vkCreateFence", |device| unsafe {
                        device.create_fence(&vk::FenceCreateInfo::default(), None)
                    })
                    .map(|fence| (commands[0], fence))
                });
            match formed {
                Ok((command, fence)) => (side.pool, side.command, side.fence) = (pool, command, fence),
                Err(error) => {
                    unsafe { device.destroy_command_pool(pool, None) };
                    return Err(error);
                }
            }
        }
        let fence = side.fence;
        if let Err(error) = clean_dirty_fence(
            &mut side.fence_dirty,
            || self.wait_fence_bounded(fence),
            || self.vk("vkResetFences", |device| unsafe { device.reset_fences(&[fence]) }),
        ) {
            return Err(match error {
                ExecutionError::DeviceLost(_) => error,
                other => self.lose(ExecutionError::DeviceLost(format!(
                    "side-queue fence recovery failed: {other}"
                ))),
            });
        }
        let command = side.command;
        self.vk("vkResetCommandBuffer", |device| unsafe {
            device.reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
        })?;
        self.vk("vkBeginCommandBuffer", |device| unsafe {
            device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        })?;
        unsafe {
            for &(range, offset, bytes) in regions {
                device.cmd_fill_buffer(command, range.raw(), range.offset() + offset, bytes, 0);
            }
            // Make the zero fills available to later device work on any queue
            // and to host reads before signaling the completion fence
            // (matching `TransferQueue::copy_after`).
            barrier(
                device,
                command,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ,
            );
        }
        self.vk("vkEndCommandBuffer", |device| unsafe {
            device.end_command_buffer(command)
        })?;
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
        self.vk("vkQueueSubmit2", |device| unsafe {
            device.queue_submit2(
                side.raw,
                &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
                fence,
            )
        })?;
        side.fence_dirty = true;
        clean_dirty_fence(
            &mut side.fence_dirty,
            || self.wait_fence_bounded(fence),
            || self.vk("vkResetFences", |device| unsafe { device.reset_fences(&[fence]) }),
        )
    }

}

fn command_pool_info<'a>(family: u32) -> vk::CommandPoolCreateInfo<'a> {
    vk::CommandPoolCreateInfo::default()
        .queue_family_index(family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
}

impl Drop for Inner {
    fn drop(&mut self) {
        let device = &self.device;
        unsafe {
            if !self.is_lost() {
                let _ = device.device_wait_idle();
            }
            let recording = self
                .recording
                .get_mut()
                .expect("recording lock is never poisoned");
            for (retired, _) in recording.retired.drain(..) {
                if let Some(QuerySlice::Dedicated { pool, count }) = retired.queries {
                    recording.free_queries.push((pool, count));
                }
                for chunk in retired.arguments {
                    self.memory.release(device, &chunk);
                }
            }
            for (pool, _) in recording.free_queries.drain(..) {
                device.destroy_query_pool(pool, None);
            }
            recording.timestamp_slabs.drain_all(|pool| {
                device.destroy_query_pool(pool, None);
            });
            for secondary in recording.secondary_pools.drain(..) {
                device.destroy_command_pool(secondary.pool, None);
            }
            device.destroy_command_pool(recording.pool, None);
            if let Some(side) = self.side.as_mut() {
                let side = side.get_mut().expect("side queue lock is never poisoned");
                device.destroy_fence(side.fence, None);
                device.destroy_command_pool(side.pool, None);
            }
            self.memory.release(device, &self.tables);
            self.memory.destroy(device);
            device.destroy_semaphore(self.timeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            let _destroying = PIPELINES.write().unwrap_or_else(PoisonError::into_inner);
            device.destroy_device(None);
        }
    }
}

#[cfg(test)]
mod reconcile_tests {
    use super::*;
    use ash::vk::Handle;
    use std::sync::atomic::{AtomicBool, Ordering};

    const BLOCK: u64 = 256 << 20;

    /// The opened devices meeting the floor.
    fn devices() -> Vec<Device> {
        let Ok(devices) = crate::discover() else {
            return Vec::new();
        };
        devices
            .into_iter()
            .filter(|description| description.floor.is_ok())
            .map(|description| Device::open(description.info.uuid, crate::unbounded_stores(&description.info), &Default::default()).expect("a device meeting the floor opens"))
            .collect()
    }

    /// A reconciliation under block churn is exact both ways: pooled
    /// blocks and blocks of their own of 256 MiB created and freed on one
    /// thread while another reconciles in a loop leave the charge at what
    /// the driver holds once churn ends, holding no block (it moved by far
    /// less than one).
    #[test]
    fn a_reconciliation_under_churn_is_exact() {
        for device in devices() {
            let memory = &device.inner.memory;
            let driver = device.own();
            device.reconcile_driver_memory();
            let before = device.driver_charged();
            let stop = Arc::new(AtomicBool::new(false));
            let reconciler = {
                let (device, stop) = (device.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        device.reconcile_driver_memory();
                    }
                })
            };
            let kind = device.opened.pools.device().kinds()[0];
            for _ in 0..20 {
                drop(device.allocate(BLOCK, 256, &driver).expect("a pooled block allocates"));
                drop(device.allocate_block(kind, BLOCK, &driver, seismic_memory::SlabFill::Zeroed).expect("a block of its own allocates"));
            }
            stop.store(true, Ordering::Relaxed);
            reconciler.join().unwrap();
            device.reconcile_driver_memory();
            let unheld = memory.unheld().1.driver;
            let charged = device.driver_charged();
            assert_eq!(charged, unheld, "the charge is what the driver holds");
            assert!(charged.abs_diff(before) < BLOCK / 2, "a block charged as the driver's: moved {}", charged.abs_diff(before));
        }
    }

    /// A dedicated pool allocation (`> 32 MiB`) draws directly from its
    /// caller's `entry` rather than double-charging the store's `own` entry,
    /// so it succeeds even when `own` has less free room than the allocation
    /// (e.g. `target_binding_constants` allocated after bank growth leaves
    /// tight free room on a 16 GB discrete Vulkan GPU).
    #[test]
    fn allocate_dedicated_block_under_tight_own_room_draws_from_entry() {
        const MIB: u64 = 1 << 20;
        let Ok(discovered) = crate::discover() else {
            return;
        };
        for description in discovered.into_iter().filter(|d| d.floor.is_ok()) {
            let own_tally = seismic_memory::entry::Tally::unbounded(
                seismic_topology::StoreIdentity::HostRam,
            );
            let store: Arc<dyn seismic_memory::entry::Store> = Arc::new(own_tally.clone());
            let stores = crate::MemoryStores {
                kinds: (0..description.info.memory.types.len() as u32)
                    .map(|kind| (kind, store.clone()))
                    .collect(),
                host: store,
            };
            let device = Device::open(description.info.uuid, stores, &Default::default())
                .expect("a device meeting the floor opens");
            let baseline_own = own_tally.held();
            own_tally.bound(baseline_own + 16 * MIB);

            let entry_tally = seismic_memory::entry::Tally::limited(
                seismic_topology::StoreIdentity::HostRam,
                128 * MIB,
            );
            let entry: Arc<dyn Entry> = Arc::new(entry_tally.clone());
            let buf = device
                .allocate(64 * MIB, 256, &entry)
                .expect("dedicated allocation draws from entry instead of double-charging own");
            assert_eq!(entry_tally.held(), 64 * MIB);
            assert!(own_tally.held() < baseline_own + 16 * MIB);
            drop(buf);
            assert_eq!(entry_tally.held(), 0);
            assert_eq!(own_tally.held(), baseline_own);
        }
    }

    #[test]
    fn classify_vk_error_maps_all_oom_and_device_loss_codes() {
        use seismic_compiler::errors::RefusalReading;

        let device_reading = || RefusalReading::HeapBudget {
            budget: 1000,
            usage: 900,
        };
        let objects = || (4096, 4096);

        let lost = classify_vk_error(
            vk::Result::ERROR_DEVICE_LOST,
            "vkCreateBuffer",
            64,
            device_reading,
            objects,
            ExecutionError::AllocationFailed,
        );
        assert!(matches!(lost, ExecutionError::DeviceLost(_)));

        let dev_oom = classify_vk_error(
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            "vkAllocateMemory",
            64,
            device_reading,
            objects,
            ExecutionError::AllocationFailed,
        );
        assert!(dev_oom.capacity_refusal().is_some(), "{dev_oom:?}");
        assert!(matches!(
            dev_oom,
            ExecutionError::DeviceRefused {
                required: 64,
                reading: RefusalReading::HeapBudget { budget: 1000, usage: 900 },
            }
        ));

        let shared_heap_oom = classify_vk_error(
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            "vkAllocateMemory",
            64,
            || RefusalReading::HeapReserve {
                heap: 1,
                budget: 16 << 30,
                usage: (16 << 30) - (512 << 20),
                reserve: 512 << 20,
            },
            objects,
            ExecutionError::AllocationFailed,
        );
        assert_eq!(shared_heap_oom.capacity_refusal(), Some((64, 0)));
        assert!(matches!(
            shared_heap_oom,
            ExecutionError::DeviceRefused {
                required: 64,
                reading: RefusalReading::HeapReserve { heap: 1, .. },
            }
        ));

        for host_code in [vk::Result::ERROR_OUT_OF_HOST_MEMORY, vk::Result::ERROR_MEMORY_MAP_FAILED] {
            let host_oom = classify_vk_error(
                host_code,
                "vkMapMemory",
                64,
                device_reading,
                objects,
                ExecutionError::AllocationFailed,
            );
            assert!(host_oom.capacity_refusal().is_some(), "{host_oom:?}");
            assert!(matches!(
                host_oom,
                ExecutionError::DeviceRefused { required: 64, reading: RefusalReading::Host }
            ));
        }

        let too_many = classify_vk_error(
            vk::Result::ERROR_TOO_MANY_OBJECTS,
            "vkAllocateMemory",
            64,
            device_reading,
            objects,
            ExecutionError::AllocationFailed,
        );
        assert!(too_many.capacity_refusal().is_some(), "{too_many:?}");
        assert!(matches!(
            too_many,
            ExecutionError::DeviceRefused {
                required: 64,
                reading: RefusalReading::MemoryObjects { limit: 4096, held: 4096 },
            }
        ));

        let other = classify_vk_error(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "vkCreateQueryPool",
            0,
            device_reading,
            objects,
            ExecutionError::SubmissionFailed,
        );
        assert!(other.capacity_refusal().is_none(), "{other:?}");
        assert!(matches!(other, ExecutionError::SubmissionFailed(_)));
    }

    #[test]
    fn free_cap_and_trim_to_cap_retain_steady_state_prefix_and_evict_overflow_tail() {
        assert_eq!(free_cap(0), 1);
        assert_eq!(free_cap(3), 4);
        assert_eq!(free_command_cap(0), MIN_FREE_COMMANDS);
        assert_eq!(free_command_cap(MIN_FREE_COMMANDS + 5), MIN_FREE_COMMANDS + 6);
        assert_eq!(MIN_FREE_CHUNKS, MIN_FREE_COMMANDS);
        assert_eq!(free_chunk_cap(0), MIN_FREE_CHUNKS);
        assert_eq!(free_chunk_cap(32), MIN_FREE_CHUNKS);
        assert_eq!(free_chunk_cap(MIN_FREE_CHUNKS + 5), MIN_FREE_CHUNKS + 6);
        assert_eq!(TIMESTAMP_SLAB_QUERIES % 2, 0);

        let mut pool = vec![10, 20, 30, 40, 50];
        let evicted = trim_to_cap(&mut pool, free_cap(1));
        assert_eq!(pool, vec![10, 20]);
        assert_eq!(evicted, vec![30, 40, 50]);

        let none = trim_to_cap(&mut pool, free_cap(2));
        assert!(none.is_empty());
        assert_eq!(pool, vec![10, 20]);
    }

    #[test]
    fn timestamp_slabs_rollover_held_late_read_and_reclaim_overflow() {
        let mut slabs = TimestampSlabs::<u64>::new(4); // 2 slices per slab
        let mut next_pool = 100u64;
        let mut created = Vec::new();
        let alloc = |slabs: &mut TimestampSlabs<u64>, next: &mut u64, created: &mut Vec<u64>| {
            slabs
                .alloc::<()>(|count| {
                    assert_eq!(count, 4);
                    let id = *next;
                    *next += 1;
                    created.push(id);
                    Ok(id)
                })
                .unwrap()
        };

        // Allocate 5 slices -> rolls over across 3 slabs (100, 101, 102).
        let s0 = alloc(&mut slabs, &mut next_pool, &mut created);
        let s1 = alloc(&mut slabs, &mut next_pool, &mut created);
        let s2 = alloc(&mut slabs, &mut next_pool, &mut created);
        let s3 = alloc(&mut slabs, &mut next_pool, &mut created);
        let s4 = alloc(&mut slabs, &mut next_pool, &mut created);
        assert_eq!(created, vec![100, 101, 102]);
        assert_eq!(s0, (100, 0));
        assert_eq!(s1, (100, 2));
        assert_eq!(s2, (101, 0));
        assert_eq!(s3, (101, 2));
        assert_eq!(s4, (102, 0));

        // Hold s0 for a late host read while releasing every other slice.
        slabs.release(s1.0, s1.1);
        slabs.release(s2.0, s2.1);
        slabs.release(s3.0, s3.1);
        slabs.release(s4.0, s4.1);

        // Overflow slabs 101 and 102 are fully idle and reclaimed; slab 100
        // remains alive while s0 is still held.
        let mut destroyed = Vec::new();
        slabs.reclaim_overflow(|pool| destroyed.push(pool));
        assert_eq!(destroyed, vec![102, 101]);
        assert_eq!(slabs.slabs.len(), 1);
        assert_eq!(slabs.slabs[0].pool, 100);

        // Once the late read drops and retires s0, slab 100 is retained as the
        // single warm slab (zero extra destroys, reused on the next alloc).
        slabs.release(s0.0, s0.1);
        slabs.reclaim_overflow(|pool| destroyed.push(pool));
        assert_eq!(destroyed, vec![102, 101]);
        assert_eq!(slabs.slabs.len(), 1);

        let reused = alloc(&mut slabs, &mut next_pool, &mut created);
        assert_eq!(reused.0, 100);
        assert_eq!(created, vec![100, 101, 102]);
    }

    #[test]
    #[should_panic(expected = "released twice")]
    fn timestamp_slabs_rejects_duplicate_release() {
        let mut slabs = TimestampSlabs::<u64>::new(4);
        let (pool, first) = slabs.alloc::<()>(|_| Ok(1)).unwrap();
        slabs.release(pool, first);
        slabs.release(pool, first);
    }

    #[test]
    #[should_panic(expected = "unknown query pool")]
    fn timestamp_slabs_rejects_unknown_pool_release() {
        let mut slabs = TimestampSlabs::<u64>::new(4);
        let _ = slabs.alloc::<()>(|_| Ok(1)).unwrap();
        slabs.release(999, 0);
    }

    #[test]
    fn update_buffer_chunks_splits_at_vulkan_64kib_limit() {
        assert_eq!(update_buffer_chunks(0, &[]).count(), 0);

        let small = vec![0xABu8; 16];
        let chunks: Vec<_> = update_buffer_chunks(64, &small).collect();
        assert_eq!(chunks, vec![(64, small.as_slice())]);

        let exact = vec![0xCDu8; UPDATE_BUFFER_MAX_BYTES];
        let chunks: Vec<_> = update_buffer_chunks(0, &exact).collect();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], (0, exact.as_slice()));

        let large: Vec<u8> = (0..(UPDATE_BUFFER_MAX_BYTES * 2 + 16))
            .map(|i| (i % 251) as u8)
            .collect();
        let chunks: Vec<_> = update_buffer_chunks(128, &large).collect();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].0, 128);
        assert_eq!(chunks[0].1.len(), UPDATE_BUFFER_MAX_BYTES);
        assert_eq!(chunks[1].0, 128 + UPDATE_BUFFER_MAX_BYTES as u64);
        assert_eq!(chunks[1].1.len(), UPDATE_BUFFER_MAX_BYTES);
        assert_eq!(chunks[2].0, 128 + (UPDATE_BUFFER_MAX_BYTES * 2) as u64);
        assert_eq!(chunks[2].1.len(), 16);
        let reassembled: Vec<u8> = chunks.into_iter().flat_map(|(_, c)| c.iter().copied()).collect();
        assert_eq!(reassembled, large);
    }

    #[test]
    #[should_panic(expected = "dataSize")]
    fn update_buffer_chunks_rejects_unaligned_length() {
        let _ = update_buffer_chunks(0, &[1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "dstOffset")]
    fn update_buffer_chunks_rejects_unaligned_offset() {
        let _ = update_buffer_chunks(2, &[1, 2, 3, 4]);
    }

    fn test_queue(held: Vec<Held>) -> Queue {
        Queue {
            raw: vk::Queue::null(),
            next: held.last().map_or(1, |h| h.value + 1),
            last_unblocked_handed: 0,
            held: held.into(),
            waiting: None,
            refused: None,
            transient_refusals: Vec::new(),
        }
    }

    fn test_held(value: u64, gates: Vec<(vk::Semaphore, u64)>) -> Held {
        Held {
            command: vk::CommandBuffer::null(),
            value,
            waits: gates,
            device_waits: Vec::new(),
            signals: Vec::new(),
            handed: Handed::default(),
        }
    }

    #[test]
    fn release_queue_leaves_waiting_none_when_submit_fails_with_non_device_lost() {
        let gate = (vk::Semaphore::from_raw(0x1234), 1);
        let mut queue = test_queue(vec![test_held(1, vec![gate])]);
        let mut refused_value = None;

        release_queue(
            &mut queue,
            GateOpening::Signalled,
            |_| Ok(false),
            |_| Err(ExecutionError::SubmissionFailed("transient host oom".into())),
            || {},
            |queue, value, error| {
                queue.held.clear();
                queue.refused = Some((value, Refusal::Raised(error)));
                refused_value = Some(value);
            },
        );

        assert_eq!(refused_value, Some(1));
        assert!(queue.waiting.is_none(), "failed submit must not leave gate semaphore in queue.waiting");
        assert!(queue.held.is_empty());
    }

    #[test]
    fn release_queue_clears_waiting_when_raised_query_fails_with_non_device_lost() {
        let gate = (vk::Semaphore::from_raw(0x5678), 1);
        let mut queue = test_queue(vec![test_held(2, Vec::new())]);
        queue.waiting = Some((vec![gate], Handed::default(), 1));
        let mut refused_value = None;

        release_queue(
            &mut queue,
            GateOpening::Signalled,
            |_| Err(ExecutionError::SubmissionFailed("query failed".into())),
            |_| panic!("submit must not run when waiting gate query fails"),
            || {},
            |queue, value, error| {
                queue.held.clear();
                queue.refused = Some((value, Refusal::Raised(error)));
                refused_value = Some(value);
            },
        );

        assert_eq!(refused_value, Some(2));
        assert!(queue.waiting.is_none(), "failed gate query must clear queue.waiting");
    }

    #[test]
    fn release_queue_sets_waiting_only_after_submit_succeeds() {
        let gate = (vk::Semaphore::from_raw(0x9abc), 1);
        let mut queue = test_queue(vec![test_held(1, vec![gate]), test_held(2, Vec::new())]);
        let mut submitted = Vec::new();

        release_queue(
            &mut queue,
            GateOpening::Signalled,
            |gates| Ok(gates.is_empty()),
            |held| {
                submitted.push(held.value);
                Ok(())
            },
            || {},
            |_, _, _| panic!("unexpected refusal"),
        );

        assert_eq!(submitted, vec![1]);
        assert!(queue.waiting.is_some());
        assert_eq!(queue.held.len(), 1);
        assert_eq!(queue.held[0].value, 2);
    }

    #[test]
    fn release_queue_notifies_when_waiting_clears_with_empty_held() {
        let gate = (vk::Semaphore::from_raw(0xdef0), 1);
        let mut queue = test_queue(Vec::new());
        queue.waiting = Some((vec![gate], Handed::default(), 1));
        let mut notified = 0usize;

        release_queue(
            &mut queue,
            GateOpening::Signalled,
            |_| Ok(true),
            |_| panic!("no held submission to submit"),
            || notified += 1,
            |_, _, _| panic!("unexpected refusal"),
        );

        assert!(queue.waiting.is_none());
        assert!(!queue.is_host_gated());
        assert_eq!(notified, 1, "opening queue.waiting with empty queue.held must wake handover waiters");
    }

    #[test]
    fn wait_for_host_gates_open_blocks_while_waiting_or_held_and_wakes_on_release_and_loss() {
        let queue = Arc::new(Mutex::new(test_queue(Vec::new())));
        let handover = Arc::new(Condvar::new());
        let lost = Arc::new(OnceLock::<ExecutionError>::new());

        // Idle queue returns immediately.
        assert!(wait_for_host_gates_open(&queue, &handover, &lost).is_ok());

        // Parked in `queue.waiting` with empty `queue.held` blocks until opened via `release_queue`.
        let gate = (vk::Semaphore::from_raw(0x1111), 1);
        queue.lock().unwrap().waiting = Some((vec![gate], Handed::default(), 1));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let waiter = {
            let (queue, handover, lost) = (Arc::clone(&queue), Arc::clone(&handover), Arc::clone(&lost));
            std::thread::spawn(move || {
                let _ = done_tx.send(wait_for_host_gates_open(&queue, &handover, &lost));
            })
        };
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err());
        {
            let mut guard = queue.lock().unwrap();
            release_queue(
                &mut guard,
                GateOpening::Signalled,
                |_| Ok(true),
                |_| panic!("no held submission"),
                || handover.notify_all(),
                |_, _, _| panic!("unexpected refusal"),
            );
        }
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("release_queue clearing waiting must wake wait_for_host_gates_open")
                .is_ok()
        );
        waiter.join().unwrap();

        // Parked queue wakes with DeviceLost on device loss.
        queue.lock().unwrap().waiting = Some((vec![gate], Handed::default(), 1));
        let (lost_tx, lost_rx) = std::sync::mpsc::channel();
        let waiter = {
            let (queue, handover, lost) = (Arc::clone(&queue), Arc::clone(&handover), Arc::clone(&lost));
            std::thread::spawn(move || {
                let _ = lost_tx.send(wait_for_host_gates_open(&queue, &handover, &lost));
            })
        };
        assert!(lost_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err());
        {
            let _guard = queue.lock().unwrap();
            let _ = lost.set(ExecutionError::DeviceLost("lost".into()));
            handover.notify_all();
        }
        let result = lost_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("device loss must unblock wait_for_host_gates_open");
        assert!(matches!(result, Err(ExecutionError::DeviceLost(_))));
        waiter.join().unwrap();
    }

    #[test]
    fn staging_safe_to_destroy_skips_destruction_on_non_device_lost_wait_failure() {
        assert!(staging_safe_to_destroy(0, |_| panic!("zero last_value must not wait")));
        assert!(staging_safe_to_destroy(5, |v| {
            assert_eq!(v, 5);
            Ok(())
        }));
        assert!(staging_safe_to_destroy(5, |_| Err(ExecutionError::DeviceLost("lost".into()))));
        assert!(!staging_safe_to_destroy(5, |_| Err(ExecutionError::SubmissionFailed("wait failed".into()))));
    }

    #[test]
    fn clean_dirty_fence_clears_flag_only_when_both_wait_and_reset_succeed() {
        let mut dirty = false;
        assert!(clean_dirty_fence(
            &mut dirty,
            || panic!("clean fence must not wait"),
            || panic!("clean fence must not reset"),
        )
        .is_ok());
        assert!(!dirty);

        // Wait fails -> reset must not be called, flag stays dirty.
        let mut dirty = true;
        assert!(clean_dirty_fence(
            &mut dirty,
            || Err(ExecutionError::SubmissionFailed("wait failed".into())),
            || panic!("reset must not run if wait failed"),
        )
        .is_err());
        assert!(dirty);

        // Wait succeeds, reset fails -> flag stays dirty.
        let mut dirty = true;
        assert!(clean_dirty_fence(
            &mut dirty,
            || Ok(()),
            || Err(ExecutionError::SubmissionFailed("reset failed".into())),
        )
        .is_err());
        assert!(dirty);

        // Both succeed -> flag cleared.
        let mut dirty = true;
        assert!(clean_dirty_fence(&mut dirty, || Ok(()), || Ok(())).is_ok());
        assert!(!dirty);
    }

    #[test]
    fn wait_for_held_room_blocks_at_limit_and_wakes_on_release_and_loss() {
        let queue = Arc::new(Mutex::new(test_queue(vec![test_held(1, Vec::new()), test_held(2, Vec::new())])));
        let handover = Arc::new(Condvar::new());
        let lost = Arc::new(OnceLock::<ExecutionError>::new());

        // Below limit returns immediately.
        assert!(wait_for_held_room(&queue, &handover, &lost, 3).is_ok());

        // At limit blocks until an entry is drained and handover is notified.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let waiter = {
            let (queue, handover, lost) = (Arc::clone(&queue), Arc::clone(&handover), Arc::clone(&lost));
            std::thread::spawn(move || {
                let _ = done_tx.send(wait_for_held_room(&queue, &handover, &lost, 2));
            })
        };
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err());
        {
            let mut guard = queue.lock().unwrap();
            guard.held.pop_front();
            handover.notify_all();
        }
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("release must unblock wait_for_held_room")
                .is_ok()
        );
        waiter.join().unwrap();

        // At limit wakes with DeviceLost if the device is lost.
        {
            let mut guard = queue.lock().unwrap();
            guard.held.push_back(test_held(3, Vec::new()));
        }
        let (lost_tx, lost_rx) = std::sync::mpsc::channel();
        let waiter = {
            let (queue, handover, lost) = (Arc::clone(&queue), Arc::clone(&handover), Arc::clone(&lost));
            std::thread::spawn(move || {
                let _ = lost_tx.send(wait_for_held_room(&queue, &handover, &lost, 2));
            })
        };
        assert!(lost_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err());
        {
            let _guard = queue.lock().unwrap();
            let _ = lost.set(ExecutionError::DeviceLost("lost".into()));
            handover.notify_all();
        }
        let result = lost_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("device loss must unblock wait_for_held_room");
        assert!(matches!(result, Err(ExecutionError::DeviceLost(_))));
        waiter.join().unwrap();
    }

    #[test]
    fn vk_submit_oom_classifies_as_device_refused() {
        let reading = || seismic_compiler::errors::RefusalReading::HeapBudget {
            budget: 4 << 30,
            usage: (4 << 30) - (16 << 20),
        };
        let dev_oom = classify_vk_error(
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            "vkQueueSubmit2",
            0,
            reading,
            || (4096, 128),
            ExecutionError::SubmissionFailed,
        );
        assert!(matches!(
            dev_oom,
            ExecutionError::DeviceRefused {
                required: 0,
                reading: seismic_compiler::errors::RefusalReading::HeapBudget { .. }
            }
        ));
        let host_oom = classify_vk_error(
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            "vkQueueSubmit2",
            0,
            reading,
            || (4096, 128),
            ExecutionError::SubmissionFailed,
        );
        assert!(matches!(
            host_oom,
            ExecutionError::DeviceRefused {
                required: 0,
                reading: seismic_compiler::errors::RefusalReading::Host
            }
        ));
        let too_many = classify_vk_error(
            vk::Result::ERROR_TOO_MANY_OBJECTS,
            "vkCreateCommandPool",
            0,
            reading,
            || (4096, 4096),
            ExecutionError::SubmissionFailed,
        );
        assert!(matches!(
            too_many,
            ExecutionError::DeviceRefused {
                required: 0,
                reading: seismic_compiler::errors::RefusalReading::MemoryObjects {
                    limit: 4096,
                    held: 4096
                }
            }
        ));
        let lost = classify_vk_error(
            vk::Result::ERROR_DEVICE_LOST,
            "vkQueueSubmit2",
            0,
            reading,
            || (4096, 128),
            ExecutionError::SubmissionFailed,
        );
        assert!(matches!(lost, ExecutionError::DeviceLost(_)));
    }

    #[test]
    fn transient_capacity_refusal_does_not_poison_later_submissions() {
        let mut queue = test_queue(vec![test_held(5, Vec::new()), test_held(6, Vec::new())]);
        queue.next = 7;
        let err = ExecutionError::DeviceRefused {
            required: 0,
            reading: seismic_compiler::errors::RefusalReading::Host,
        };
        queue.record_transient_refusal(5, err.clone());
        assert!(queue.held.is_empty());
        assert!(queue.waiting.is_none());
        assert!(queue.refused.is_none(), "transient capacity refusal must not permanently poison Queue::refused");
        assert!(queue.refused(4).is_ok());
        assert!(matches!(queue.refused(5), Err(ExecutionError::DeviceRefused { .. })));
        assert!(matches!(queue.refused(6), Err(ExecutionError::DeviceRefused { .. })));
        assert!(queue.refused(7).is_ok(), "subsequent retry value must not inherit stale refusal");
        assert_eq!(queue.wait_target(4), 4);
        assert_eq!(queue.wait_target(5), 4);
        assert_eq!(queue.wait_target(6), 4);
        assert_eq!(queue.wait_target(7), 7);

        // Consecutive transient refusal range collapses wait_target back to the last submitted value.
        queue.next = 9;
        queue.record_transient_refusal(7, err);
        assert_eq!(queue.wait_target(8), 4);
        assert!(queue.refused(9).is_ok());
    }

    #[test]
    fn open_device_lost_classification_and_fresh_instance_recovery() {
        assert!(matches!(
            OpenError::of(ExecutionError::DeviceLost("vkQueueSubmit2: lost".into())),
            OpenError::DeviceLost(_)
        ));
        assert!(matches!(
            creation::<()>(Err(vk::Result::ERROR_DEVICE_LOST), "vkCreateDevice"),
            Err(OpenError::DeviceLost(_))
        ));

        // First attempt hits DeviceLost on cached instance; immediate retry
        // (delay 0) on a fresh instance recovers without sleeping.
        let delays = [Duration::ZERO, Duration::from_millis(100), Duration::from_millis(250)];
        let mut calls = Vec::new();
        let mut slept = Vec::new();
        let ok = recover_open_on_device_lost(
            &delays,
            |fresh| {
                calls.push(fresh);
                if !fresh {
                    Err(OpenError::DeviceLost("stale instance".into()))
                } else {
                    Ok(42usize)
                }
            },
            |d| slept.push(d),
        );
        assert_eq!(ok.unwrap(), 42);
        assert_eq!(calls, vec![false, true]);
        assert!(slept.is_empty());

        // Transient DeviceLost + Missing during WDDM adapter reset keep
        // retrying across the bounded window and recover once ready.
        let mut calls = Vec::new();
        let mut slept = Vec::new();
        let mut step = 0usize;
        let ok = recover_open_on_device_lost(
            &delays,
            |fresh| {
                calls.push(fresh);
                step += 1;
                match step {
                    1 => Err(OpenError::DeviceLost("first lost".into())),
                    2 => Err(OpenError::DeviceLost("mid reset".into())),
                    3 => Err(OpenError::Missing),
                    _ => Ok(99usize),
                }
            },
            |d| slept.push(d),
        );
        assert_eq!(ok.unwrap(), 99);
        assert_eq!(calls, vec![false, true, true, true]);
        assert_eq!(slept, vec![Duration::from_millis(100), Duration::from_millis(250)]);

        // Exhausted retries return the last DeviceLost (never masked as Missing).
        let mut slept = Vec::new();
        let mut step = 0usize;
        let err = recover_open_on_device_lost::<usize>(
            &delays,
            |_| {
                step += 1;
                match step {
                    1 => Err(OpenError::DeviceLost("first lost".into())),
                    2 => Err(OpenError::DeviceLost("second lost".into())),
                    _ => Err(OpenError::Missing),
                }
            },
            |d| slept.push(d),
        );
        assert_eq!(err, Err(OpenError::DeviceLost("second lost".into())));
        assert_eq!(slept, vec![Duration::from_millis(100), Duration::from_millis(250)]);

        // Non-DeviceLost errors on the initial attempt do not retry.
        let mut calls = Vec::new();
        let err = recover_open_on_device_lost::<usize>(
            &delays,
            |fresh| {
                calls.push(fresh);
                Err(OpenError::Missing)
            },
            |_| panic!("must not sleep on initial Missing"),
        );
        assert_eq!(err, Err(OpenError::Missing));
        assert_eq!(calls, vec![false]);
    }

    /// Regression checks for Issue #355: bounded Vulkan waits complete on the
    /// fast path with zero extra progress queries, exit immediately when
    /// another thread records device loss, reset their stall deadline while
    /// timeline progress or a host gate park is active, and trip `DeviceLost`
    /// after `stall_limit` of zero GPU progress (preventing an infinite 100%
    /// CPU spin inside `amdvlk64.dll` after a silent Windows `Kernel_141` TDR).
    #[test]
    fn poll_bounded_wait_handles_fast_path_progress_host_park_loss_and_stall() {
        let base = Instant::now();
        let chunk = Duration::from_secs(1);
        let limit = Duration::from_secs(5);

        // 1. Fast path: completes on first wait chunk without querying progress.
        let mut progress_queries = 0usize;
        let mut chunks_seen = Vec::new();
        poll_bounded_wait(
            chunk,
            limit,
            || Ok(()),
            |c| {
                chunks_seen.push(c);
                Ok(true)
            },
            || {
                progress_queries += 1;
                Ok(Some(0))
            },
            || false,
            || base,
            |_| panic!("fast path must not stall"),
        )
        .expect("fast path succeeds");
        assert_eq!(chunks_seen, vec![chunk]);
        assert_eq!(progress_queries, 0);

        // 2. Mid-wait device loss observed by another thread exits on the next chunk.
        let step = std::cell::Cell::new(0usize);
        let err = poll_bounded_wait(
            chunk,
            limit,
            || {
                if step.get() >= 2 {
                    Err(ExecutionError::DeviceLost("observed elsewhere".into()))
                } else {
                    Ok(())
                }
            },
            |_| {
                step.set(step.get() + 1);
                Ok(false)
            },
            || Ok(Some(10)),
            || false,
            || base + Duration::from_secs(step.get() as u64),
            |_| panic!("device loss must surface before stall"),
        )
        .unwrap_err();
        assert!(matches!(err, ExecutionError::DeviceLost(ref m) if m == "observed elsewhere"), "{err:?}");

        // 3. Steady forward timeline progress resets the stall deadline across
        //    more than `stall_limit` total elapsed time.
        let tick = std::cell::Cell::new(0u64);
        poll_bounded_wait(
            chunk,
            limit,
            || Ok(()),
            |_| {
                tick.set(tick.get() + 1);
                Ok(tick.get() >= 12)
            },
            || Ok(Some(tick.get() / 3)),
            || false,
            || base + Duration::from_secs(tick.get()),
            |_| panic!("forward timeline progress must never stall"),
        )
        .expect("steady progress completes");
        assert_eq!(tick.get(), 12);

        // 4. Time spent parked on an unraised host gate does not count toward
        //    the GPU stall deadline; once unparked with zero progress, stall
        //    trips after `stall_limit`.
        let tick = std::cell::Cell::new(0u64);
        let mut stalled_for = None;
        let err = poll_bounded_wait(
            chunk,
            limit,
            || Ok(()),
            |_| {
                tick.set(tick.get() + 1);
                Ok(false)
            },
            || Ok(Some(3144)),
            || tick.get() <= 10,
            || base + Duration::from_secs(tick.get()),
            |abort| match abort {
                WaitAbort::Stalled(elapsed) => {
                    stalled_for = Some(elapsed);
                    ExecutionError::DeviceLost(format!("stalled {}s", elapsed.as_secs()))
                }
                WaitAbort::Regressed { .. } => panic!("steady counter must not regress"),
            },
        )
        .unwrap_err();
        assert_eq!(tick.get(), 15, "10s parked on host gate + 5s unparked zero-progress stall");
        assert_eq!(stalled_for, Some(Duration::from_secs(5)));
        assert!(matches!(err, ExecutionError::DeviceLost(ref m) if m == "stalled 5s"), "{err:?}");

        // 5. Fence-style wait (`progress` returns `None`) trips after `stall_limit`.
        let tick = std::cell::Cell::new(0u64);
        let err = poll_bounded_wait(
            chunk,
            limit,
            || Ok(()),
            |_| {
                tick.set(tick.get() + 1);
                Ok(false)
            },
            || Ok(None),
            || false,
            || base + Duration::from_secs(tick.get()),
            |abort| match abort {
                WaitAbort::Stalled(elapsed) => {
                    ExecutionError::DeviceLost(format!("fence stalled {}s", elapsed.as_secs()))
                }
                WaitAbort::Regressed { .. } => panic!("fence wait must not regress"),
            },
        )
        .unwrap_err();
        assert_eq!(tick.get(), 5);
        assert!(matches!(err, ExecutionError::DeviceLost(ref m) if m == "fence stalled 5s"), "{err:?}");

        // 6. Post-TDR counter regression (e.g. `3144 -> 0`) immediately declares
        //    `DeviceLost` without waiting for `stall_limit`.
        let tick = std::cell::Cell::new(0u64);
        let err = poll_bounded_wait(
            chunk,
            limit,
            || Ok(()),
            |_| {
                tick.set(tick.get() + 1);
                Ok(false)
            },
            || Ok(Some(if tick.get() == 1 { 3144 } else { 0 })),
            || false,
            || base + Duration::from_secs(tick.get()),
            |abort| match abort {
                WaitAbort::Regressed { prev, current } => {
                    ExecutionError::DeviceLost(format!("regressed {prev}->{current}"))
                }
                WaitAbort::Stalled(_) => panic!("counter regression must abort before stall"),
            },
        )
        .unwrap_err();
        assert_eq!(tick.get(), 2);
        assert!(matches!(err, ExecutionError::DeviceLost(ref m) if m == "regressed 3144->0"), "{err:?}");
    }

    /// Issue #571 regression: post-completion timestamp queries never pass
    /// `VK_QUERY_RESULT_WAIT_BIT`; they return immediately on the fast path,
    /// tolerate brief post-fence visibility lag (`VK_NOT_READY`), and declare
    /// `DeviceLost` once `QUERY_RESULT_GRACE_LIMIT` expires instead of
    /// stalling 120 seconds inside RADV.
    #[test]
    fn poll_query_timestamps_handles_fast_path_grace_lag_and_ring_reset_timeout() {
        let base = Instant::now();

        // 1. Fast path: ready immediately with zero sleeps and zero clock reads.
        let mut sleeps = Vec::new();
        poll_query_timestamps_after_completion(
            QUERY_RESULT_GRACE_LIMIT,
            || Ok(()),
            || Ok(()),
            || panic!("fast path must not consult the clock"),
            |d| sleeps.push(d),
            |e| panic!("unexpected vk error: {e}"),
            |_| panic!("fast path must not time out"),
        )
        .expect("fast path succeeds");
        assert!(sleeps.is_empty());

        // 2. Brief post-fence visibility lag recovers within the grace window.
        let now = std::cell::Cell::new(base);
        let mut reads = 0usize;
        let mut sleeps = Vec::new();
        poll_query_timestamps_after_completion(
            QUERY_RESULT_GRACE_LIMIT,
            || Ok(()),
            || {
                reads += 1;
                if reads < 3 {
                    Err(vk::Result::NOT_READY)
                } else {
                    Ok(())
                }
            },
            || now.get(),
            |d| {
                sleeps.push(d);
                now.set(now.get() + d);
            },
            |e| panic!("unexpected vk error: {e}"),
            |_| panic!("brief visibility lag must recover before grace timeout"),
        )
        .expect("visibility lag recovers");
        assert_eq!(reads, 3);
        assert_eq!(
            sleeps,
            vec![
                QUERY_RESULT_INITIAL_POLL_SLEEP,
                QUERY_RESULT_INITIAL_POLL_SLEEP * 2,
            ]
        );

        // 3. Persistent VK_NOT_READY (GPU ring reset signalled fence without
        //    executing the end timestamp) trips DeviceLost once grace expires.
        let now = std::cell::Cell::new(base);
        let mut total_slept = Duration::ZERO;
        let err = poll_query_timestamps_after_completion(
            QUERY_RESULT_GRACE_LIMIT,
            || Ok(()),
            || Err(vk::Result::NOT_READY),
            || now.get(),
            |d| {
                total_slept += d;
                now.set(now.get() + d);
            },
            |e| panic!("VK_NOT_READY must route to timeout, not vk error: {e}"),
            |elapsed| {
                ExecutionError::DeviceLost(format!(
                    "VK_NOT_READY for {}ms",
                    elapsed.as_millis()
                ))
            },
        )
        .unwrap_err();
        assert_eq!(total_slept, QUERY_RESULT_GRACE_LIMIT);
        assert!(
            matches!(err, ExecutionError::DeviceLost(ref m) if m == "VK_NOT_READY for 50ms"),
            "{err:?}"
        );

        // 4. Direct VK_ERROR_DEVICE_LOST surfaces immediately without sleeping.
        let err = poll_query_timestamps_after_completion(
            QUERY_RESULT_GRACE_LIMIT,
            || Ok(()),
            || Err(vk::Result::ERROR_DEVICE_LOST),
            || panic!("direct error must not consult the clock"),
            |_| panic!("direct error must not sleep"),
            |e| ExecutionError::DeviceLost(format!("vk error: {e}")),
            |_| panic!("direct error must not time out"),
        )
        .unwrap_err();
        assert!(matches!(err, ExecutionError::DeviceLost(_)), "{err:?}");

        // 5. Real-clock bounded timing check: persistent VK_NOT_READY trips
        //    DeviceLost in < 100 ms (never blocks 120s).
        let started = Instant::now();
        let err = poll_query_timestamps_after_completion(
            QUERY_RESULT_GRACE_LIMIT,
            || Ok(()),
            || Err(vk::Result::NOT_READY),
            Instant::now,
            std::thread::sleep,
            |e| ExecutionError::SubmissionFailed(format!("{e}")),
            |elapsed| ExecutionError::DeviceLost(format!("timed out after {}ms", elapsed.as_millis())),
        )
        .unwrap_err();
        let wall = started.elapsed();
        assert!(matches!(err, ExecutionError::DeviceLost(_)), "{err:?}");
        assert!(
            wall >= QUERY_RESULT_GRACE_LIMIT && wall < Duration::from_millis(250),
            "bounded grace poll took {wall:?}"
        );
    }

    #[test]
    fn in_flight_wait_target_enforces_sliding_window() {
        assert_eq!(in_flight_wait_target(0, 0, 128), None);
        assert_eq!(in_flight_wait_target(127, 0, 128), None);
        assert_eq!(in_flight_wait_target(128, 0, 128), Some(1));
        assert_eq!(in_flight_wait_target(200, 72, 128), Some(73));
        assert_eq!(in_flight_wait_target(200, 73, 128), None);
        assert_eq!(in_flight_wait_target(10, 20, 128), None);
    }

    #[test]
    fn release_queue_tracks_last_unblocked_handed_across_host_gates() {
        let gate = (vk::Semaphore::from_raw(0x7777), 1);
        let mut queue = test_queue(vec![
            test_held(1, Vec::new()),
            test_held(2, vec![gate]),
            test_held(3, Vec::new()),
        ]);

        // Submission 1 is unblocked -> last_unblocked_handed advances to 1.
        // Submission 2 has an unraised host gate -> parked in `waiting`, does NOT
        // advance `last_unblocked_handed`. Submission 3 stays in `held`.
        release_queue(
            &mut queue,
            GateOpening::Signalled,
            |gates| Ok(gates.is_empty()),
            |_| Ok(()),
            || {},
            |_, _, _| panic!("unexpected refusal"),
        );
        assert_eq!(queue.last_unblocked_handed, 1);
        assert!(queue.waiting.is_some());
        assert_eq!(queue.held.len(), 1);

        // Gate opens -> submission 2 unblocks and submission 3 submits ->
        // last_unblocked_handed advances to 3.
        release_queue(
            &mut queue,
            GateOpening::Signalled,
            |_| Ok(true),
            |_| Ok(()),
            || {},
            |_, _, _| panic!("unexpected refusal"),
        );
        assert_eq!(queue.last_unblocked_handed, 3);
        assert!(queue.waiting.is_none());
        assert!(queue.held.is_empty());
    }

    #[test]
    fn device_handle_heap_budgets_refreshes_once_when_all_heaps_report_zero() {
        let healthy = vec![HeapBudget {
            budget: 16 << 30,
            usage: 2 << 30,
        }];
        let poisoned = vec![
            HeapBudget { budget: 0, usage: 0 },
            HeapBudget { budget: 0, usage: 0 },
        ];

        // 1. Healthy handle takes fast read path without refreshing.
        let slot = RwLock::new("healthy_v1");
        let mut refreshes = 0usize;
        let out = query_heap_budgets_with_refresh(
            &slot,
            |&state| {
                assert_eq!(state, "healthy_v1");
                healthy.clone()
            },
            |_| {
                refreshes += 1;
                Some("unexpected")
            },
        );
        assert_eq!(out, healthy);
        assert_eq!(refreshes, 0);

        // 2. Poisoned handle (all heaps budget == 0) refreshes once, swaps in
        //    the new target, and returns non-zero budgets; subsequent queries
        //    stay on the refreshed handle with zero further refreshes.
        let slot = RwLock::new("stale_v1");
        let mut refreshes = 0usize;
        let out = query_heap_budgets_with_refresh(
            &slot,
            |&state| match state {
                "stale_v1" => poisoned.clone(),
                "fresh_v2" => healthy.clone(),
                other => panic!("unexpected state {other}"),
            },
            |&stale| {
                assert_eq!(stale, "stale_v1");
                refreshes += 1;
                Some("fresh_v2")
            },
        );
        assert_eq!(out, healthy);
        assert_eq!(refreshes, 1);
        assert_eq!(*slot.read().unwrap(), "fresh_v2");

        let out_again = query_heap_budgets_with_refresh(
            &slot,
            |&state| {
                assert_eq!(state, "fresh_v2");
                healthy.clone()
            },
            |_| {
                refreshes += 1;
                Some("should_not_refresh")
            },
        );
        assert_eq!(out_again, healthy);
        assert_eq!(refreshes, 1);
    }

    #[test]
    fn match_refreshed_identity_prefers_uuid_then_luid_then_pci() {
        let pci_a = seismic_topology::PciLocation {
            domain: 0,
            bus: 0,
            device: 2,
        };
        let pci_b = seismic_topology::PciLocation {
            domain: 0,
            bus: 1,
            device: 0,
        };
        let id = DeviceHandleIdentity {
            uuid: [1; 16],
            luid: Some([2; 8]),
            pci: Some(pci_a),
        };
        let by_uuid = DeviceHandleIdentity {
            uuid: [1; 16],
            luid: Some([9; 8]),
            pci: Some(pci_b),
        };
        let by_luid = DeviceHandleIdentity {
            uuid: [8; 16],
            luid: Some([2; 8]),
            pci: Some(pci_b),
        };
        let by_pci = DeviceHandleIdentity {
            uuid: [7; 16],
            luid: Some([6; 8]),
            pci: Some(pci_a),
        };

        assert_eq!(
            match_refreshed_identity(id, &[("luid", by_luid), ("uuid", by_uuid)], |x| x.1)
                .map(|x| x.0),
            Some("uuid")
        );
        assert_eq!(
            match_refreshed_identity(id, &[("pci", by_pci), ("luid", by_luid)], |x| x.1)
                .map(|x| x.0),
            Some("luid")
        );
        assert_eq!(
            match_refreshed_identity(id, &[("pci", by_pci)], |x| x.1).map(|x| x.0),
            Some("pci")
        );
    }

    #[test]
    fn semaphore_counter_validation_rejects_silent_tdr_u64_max_and_out_of_bound_values() {
        // Valid counters within bound (and with no bound below u64::MAX).
        assert_eq!(validate_semaphore_counter(0, Some(0)), Ok(0));
        assert_eq!(validate_semaphore_counter(42, Some(42)), Ok(42));
        assert_eq!(validate_semaphore_counter(42, Some(100)), Ok(42));
        assert_eq!(validate_semaphore_counter(u64::MAX - 1, None), Ok(u64::MAX - 1));

        // Silent AMD WDDM TDR sentinel u64::MAX is always rejected, with or without a bound.
        let err_unbounded = validate_semaphore_counter(u64::MAX, None).unwrap_err();
        assert!(err_unbounded.contains("u64::MAX"), "{err_unbounded}");
        let err_bounded = validate_semaphore_counter(u64::MAX, Some(345)).unwrap_err();
        assert!(err_bounded.contains("u64::MAX"), "{err_bounded}");

        // Out-of-bound counter (even below u64::MAX) is rejected against submitted bound.
        let err_over = validate_semaphore_counter(346, Some(345)).unwrap_err();
        assert!(err_over.contains("exceeded submitted bound 345"), "{err_over}");

        // Post-vkWaitSemaphores counter validation rejects u64::MAX, out-of-bound, and regressed (< target).
        assert_eq!(validate_waited_semaphore_counter(10, 10, Some(12)), Ok(10));
        assert_eq!(validate_waited_semaphore_counter(12, 10, Some(12)), Ok(12));
        let err_wait_max = validate_waited_semaphore_counter(u64::MAX, 10, Some(12)).unwrap_err();
        assert!(err_wait_max.contains("u64::MAX"), "{err_wait_max}");
        let err_wait_over = validate_waited_semaphore_counter(13, 10, Some(12)).unwrap_err();
        assert!(err_wait_over.contains("exceeded submitted bound 12"), "{err_wait_over}");
        let err_wait_regressed = validate_waited_semaphore_counter(0, 10, Some(12)).unwrap_err();
        assert!(err_wait_regressed.contains("regressed counter 0"), "{err_wait_regressed}");
    }

    #[test]
    fn release_queue_treats_u64_max_silent_tdr_gate_query_as_device_loss() {
        let gate = (vk::Semaphore::from_raw(0x8888), 346);
        let mut queue = test_queue(vec![test_held(1, vec![gate]), test_held(2, Vec::new())]);
        queue.waiting = Some((vec![gate], Handed::default(), 1));
        queue.held.pop_front();

        let mut refused_with: Option<(u64, ExecutionError)> = None;
        release_queue(
            &mut queue,
            GateOpening::Signalled,
            |_gates| {
                // Simulate `semaphore_counter_locked` observing u64::MAX from
                // `vkGetSemaphoreCounterValue` after a silent AMD WDDM TDR.
                validate_semaphore_counter(u64::MAX, None)
                    .map(|reached| reached >= 346)
                    .map_err(ExecutionError::DeviceLost)
            },
            |_| panic!("submission must not be handed to driver after u64::MAX gate read"),
            || {},
            |queue, value, error| {
                queue.held.clear();
                queue.waiting = None;
                refused_with = Some((value, error));
            },
        );
        assert!(queue.waiting.is_none());
        assert!(queue.held.is_empty());
        let (value, error) = refused_with.expect("u64::MAX gate read must refuse the queue");
        assert_eq!(value, 2);
        assert!(matches!(error, ExecutionError::DeviceLost(_)), "{error:?}");
    }

    #[test]
    fn poll_bounded_wait_surfaces_u64_max_device_loss_from_wait_chunk_immediately() {
        let now = Instant::now();
        let err = poll_bounded_wait(
            Duration::from_millis(200),
            Duration::from_secs(30),
            || Ok(()),
            |_timeout| {
                // Simulate `wait_semaphore` seeing `VK_SUCCESS` followed by
                // `vkGetSemaphoreCounterValue == u64::MAX`.
                validate_waited_semaphore_counter(u64::MAX, 345, Some(345))
                    .map(|_| true)
                    .map_err(ExecutionError::DeviceLost)
            },
            || panic!("progress poll must not run after wait_chunk detects DeviceLost"),
            || false,
            || now,
            |_| panic!("must not abort via stall/regress"),
        )
        .unwrap_err();
        assert!(matches!(err, ExecutionError::DeviceLost(_)), "{err:?}");
    }
}
