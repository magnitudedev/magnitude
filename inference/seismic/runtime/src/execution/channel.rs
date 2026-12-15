//! Seismic runtime `RingInstance` & `RingHandle` (Gate 0B Contract 3.3–3.4).
//!
//! Manages:
//! - Globally unique `ring_instance_id` (reincarnation-safe [`ChannelRecordKey`])
//! - Cacheline-aligned atomic 64-bit [`ChannelHeaderWord`] slots
//! - Checked header transitions with independent `complete` and `followed` bits
//! - Monotonic `Release`/`Acquire` prefix publication (`ready_items`)
//! - Drain-and-reincarnation with a fresh `ring_instance_id` on epoch exhaustion
//! - Zero blocking destructors on [`RingHandle`]

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

pub use seismic_lang::program::channel::{
    ChannelAbi, ChannelHeaderWord, ChannelPackError, ChannelPlaneAbi, ChannelRecordKey,
    ChannelRecordState, PeekStatus, CHANNEL_ABI_VERSION, CHANNEL_HEADER_ALIGN_BYTES,
    CHANNEL_HEADER_BYTES,
};

use crate::api::device::DeviceInner;
use crate::api::tensor::TensorInner;
use super::reaper::{CompletionOwner, DeviceReaper, FenceSignal, LeaseHandle};

static NEXT_RING_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

fn fresh_ring_instance_id() -> u64 {
    NEXT_RING_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Single-owner per-slot reservation state shared by host `signal_record()`,
/// device `reserve_device_signal()`, and `poll_reclaim()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotOwnership {
    Free,
    Reserved { epoch: u64 },
}

enum SignalOrigin {
    Host,
    Device,
}

struct SlotControl {
    next_epoch: u64,
    ownership: SlotOwnership,
}

/// The request conveys only the producer's epoch. Once a response exists,
/// no late request can overwrite it. An unanswered request is InFlight.
#[repr(C)]
#[derive(Default)]
struct RecordWords {
    status: AtomicU64,
    request: AtomicU64,
}

const _: () = {
    assert!(std::mem::offset_of!(RecordWords, request)
        == (ChannelAbi::REQUEST_WORD * CHANNEL_HEADER_BYTES) as usize);
    assert!(std::mem::size_of::<RecordWords>() <= CHANNEL_HEADER_ALIGN_BYTES as usize);
};

impl RecordWords {
    fn observe(&self) -> Result<ChannelHeaderWord, ChannelError> {
        // The request can arrive after a terminal and must never mask it.
        // The second request read excludes reclamation between the two
        // observations when projecting an unanswered request as InFlight.
        loop {
            let epoch = self.request.load(Ordering::Acquire);
            let status = ChannelHeaderWord(self.status.load(Ordering::Acquire));
            if status.0 != 0 || epoch == 0 {
                return Ok(status);
            }
            if self.request.load(Ordering::Acquire) == epoch {
                return ChannelHeaderWord::try_pack(epoch, ChannelRecordState::InFlight, 0, false, false)
                    .map_err(ChannelError::Pack);
            }
        }
    }
}

/// 64-byte cacheline-aligned atomic record header slot preventing false sharing
/// across independent `(ring_instance_id, physical_record, epoch)` lanes.
#[repr(align(64))]
struct AlignedHeaderSlot {
    words: RecordWords,
    /// Per-slot mutex serializing `Free -> Reserved { epoch }` claim + monotonic
    /// `next_epoch` allocation across BOTH host `signal_record()` and device
    /// `reserve_device_signal()`, and epoch-verified reset to `Free` in
    /// `poll_reclaim()`, eliminating pre-signal double-reserve, ABA, and
    /// epoch-rewind races.
    control: Mutex<SlotControl>,
}

impl AlignedHeaderSlot {
    fn new() -> Self {
        Self {
            words: RecordWords::default(),
            control: Mutex::new(SlotControl {
                next_epoch: 1,
                ownership: SlotOwnership::Free,
            }),
        }
    }
}

/// Errors returned by [`RingInstance`] / [`RingHandle`] state transitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChannelError {
    InvalidAbiVersion { expected: u32, actual: u32 },
    ZeroRecordCount,
    InvalidAlignment { field: &'static str, actual: u32 },
    RecordOutOfRange { record: u32, record_count: u32 },
    RingInstanceMismatch { expected: u64, actual: u64 },
    RecordBusy { physical_record: u32 },
    ProducerUnfenced { ring_instance_id: u64 },
    EpochExhausted { ring_instance_id: u64, physical_record: u32 },
    EpochMismatch { expected: u64, actual: u64 },
    NonMonotonicPrefix { prev: u16, next: u16 },
    InvalidStateTransition { from: Option<ChannelRecordState>, to: ChannelRecordState },
    Pack(ChannelPackError),
    ActiveLeasesRemaining { count: usize },
    HeaderAllocation(String),
}

impl fmt::Display for ChannelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAbiVersion { expected, actual } => {
                write!(f, "channel ABI version mismatch: expected {expected}, got {actual}")
            }
            Self::ZeroRecordCount => {
                write!(f, "ring record_count must be > 0")
            }
            Self::InvalidAlignment { field, actual } => {
                write!(
                    f,
                    "channel ABI `{field}` alignment/stride {actual} is invalid (requires power-of-two >= {CHANNEL_HEADER_ALIGN_BYTES} or aligned stride)"
                )
            }
            Self::RecordOutOfRange {
                record,
                record_count,
            } => write!(f, "record {record} out of range (count {record_count})"),
            Self::RingInstanceMismatch { expected, actual } => {
                write!(
                    f,
                    "ring_instance_id mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ProducerUnfenced { ring_instance_id } => {
                write!(f, "ring {ring_instance_id} has an unfenced device producer")
            }
            Self::RecordBusy { physical_record } => {
                write!(f, "physical record {physical_record} is not Free")
            }
            Self::EpochExhausted {
                ring_instance_id,
                physical_record,
            } => write!(
                f,
                "epoch exhausted on ring {ring_instance_id} record {physical_record}; drain_and_reincarnate required"
            ),
            Self::EpochMismatch { expected, actual } => {
                write!(f, "epoch mismatch: expected {expected}, live {actual}")
            }
            Self::NonMonotonicPrefix { prev, next } => {
                write!(f, "ready_items regressed from {prev} to {next}")
            }
            Self::InvalidStateTransition { from, to } => {
                write!(f, "invalid channel state transition {from:?} -> {to:?}")
            }
            Self::Pack(e) => write!(f, "channel header pack error: {e:?}"),
            Self::HeaderAllocation(detail) => write!(f, "ring header allocation failed: {detail}"),
            Self::ActiveLeasesRemaining { count } => {
                write!(
                    f,
                    "cannot reincarnate ring while {count} active lease(s) remain unreclaimed"
                )
            }
        }
    }
}

impl std::error::Error for ChannelError {}

/// Immutable bindings of a live record. The reaper retains the header
/// alongside its planes without retaining the ring itself.
pub(super) struct LeasePayload {
    pub header: Arc<DeviceHeaderBacking>,
    pub planes: std::collections::HashMap<String, Arc<TensorInner>>,
}

/// A host-mapped allocation and the charges needed to reproduce it. The
/// address is published with its owner and remains valid for the ring's life.
pub(super) struct DeviceHeaderBacking {
    pub(super) tensor: Arc<TensorInner>,
    pub(super) align: u32,
    charges: crate::memory::Charges,
    base: usize,
    pub(super) stride: usize,
    record_count: usize,
}

impl DeviceHeaderBacking {
    fn allocate(count: u32, stride: u32, align: u32, charges: crate::memory::Charges) -> Result<Self, String> {
        // Ring construction guarantees a positive number of whole, aligned words.
        let bytes = u64::from(count) * u64::from(stride);
        if bytes > isize::MAX as u64 {
            return Err("ring header buffer exceeds host address space".to_owned());
        }
        let words = bytes / u64::from(CHANNEL_HEADER_BYTES);
        let repr = seismic_lang::registry::representation("u64")
            .ok_or_else(|| "missing u64 representation id for ring header buffer".to_owned())?;
        let tensor = Arc::new(
            TensorInner::shared(&charges, repr, &[words])
                .map_err(|e| format!("allocate ring header buffer ({words} u64): {e}"))?,
        );
        let address = tensor
            .host_address()
            .ok_or_else(|| "shared ring headers have no host mapping".to_owned())?;
        let base = address.as_ptr().expose_provenance();
        if !base.is_multiple_of(align as usize) {
            return Err(format!(
                "shared ring headers require {}-byte origin alignment",
                align
            ));
        }
        Ok(Self {
            tensor,
            charges,
            base,
            stride: stride as usize,
            record_count: count as usize,
            align,
        })
    }

    #[inline]
    fn words(&self, index: usize) -> &RecordWords {
        assert!(index < self.record_count);
        let address = std::ptr::with_exposed_provenance::<RecordWords>(self.base + index * self.stride);
        // SAFETY: tensor owns this zeroed shared mapping. Construction checks
        // alignment, stride and the entire range. RecordWords has only two
        // aligned atomic fields at the checked ABI offsets, valid for all bits.
        unsafe { &*address }
    }
}


// The GPU receives a private mapping on Vulkan. Its contents are observed
// only on a completed submission boundary. The host mapping remains the
// sole authority for reservation, publication, retirement and reclamation.
#[cfg(any(test, not(target_os = "macos")))]
impl RecordWords {
    fn refresh_snapshot(&self, snapshot: &Self, epoch: u64, wait: bool) -> Result<std::task::Poll<()>, String> {
        let word = self.observe().map_err(|err| err.to_string())?;
        if wait && word.epoch() == epoch && word.state() == Some(ChannelRecordState::InFlight) {
            return Ok(std::task::Poll::Pending);
        }
        // A skipped request, a stale epoch and an early terminal must all
        // reach the compiled control flow. Only the selector writes the
        // private request word. Copying it here would fabricate signals.
        snapshot.status.store(word.0, Ordering::Release);
        Ok(std::task::Poll::Ready(()))
    }

    fn retire_snapshot(&self, snapshot: &Self, epoch: u64) -> Result<(), String> {
        let word = ChannelHeaderWord(snapshot.status.load(Ordering::Acquire));
        if word.epoch() != epoch || word.state() != Some(ChannelRecordState::ProducerRetired) {
            return Ok(());
        }
        // Match the complete Ready word, including epoch, prefix and flags.
        // A duplicate retirement is harmless. Never replace a newer terminal.
        let ready = ChannelHeaderWord::try_pack(epoch, ChannelRecordState::Ready,
            word.ready_items(), word.is_followed(), word.is_complete()).map_err(|err| format!("{err:?}"))?;
        match self.status.compare_exchange(ready.0, word.0, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => Ok(()),
            Err(actual) if actual == word.0 => Ok(()),
            Err(actual) => Err(format!("Vulkan ring retirement for epoch {epoch} conflicts with status {actual:#x}")),
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub(super) struct VulkanHeader {
    host: Arc<DeviceHeaderBacking>,
    snapshot: DeviceHeaderBacking,
}

#[cfg(not(target_os = "macos"))]
impl VulkanHeader {
    pub(super) fn new(host: Arc<DeviceHeaderBacking>) -> Result<Self, String> {
        let snapshot = DeviceHeaderBacking::allocate(host.record_count as u32, host.stride as u32, host.align, host.charges.clone())?;
        Ok(Self { host, snapshot })
    }
    pub(super) fn tensor(&self) -> &Arc<TensorInner> { &self.snapshot.tensor }
    pub(super) fn check_record(&self, record: u32) -> Result<(), String> {
        if (record as usize) < self.host.record_count { Ok(()) }
        else { Err(format!("Vulkan ring record {record} exceeds {} records", self.host.record_count)) }
    }
    pub(super) fn refresh(&self, record: u32, epoch: u64, wait: bool) -> Result<std::task::Poll<()>, String> {
        self.host.words(record as usize).refresh_snapshot(self.snapshot.words(record as usize), epoch, wait)
    }
    pub(super) fn retire(&self, record: u32, epoch: u64) -> Result<(), String> {
        self.host.words(record as usize).retire_snapshot(self.snapshot.words(record as usize), epoch)
    }
    pub(super) fn signal(&self, ring: &RingInstance, record: u32, epoch: u64) -> Result<(), String> {
        self.snapshot.words(record as usize).publish_request(ring, record, epoch)
    }
}

#[cfg(any(test, not(target_os = "macos")))]
impl RecordWords {
    fn publish_request(&self, ring: &RingInstance, record: u32, epoch: u64) -> Result<(), String> {
        // A skipped selector leaves the initially zero request untouched.
        let request = self.request.swap(0, Ordering::AcqRel);
        if request == 0 { return Ok(()); }
        if request != epoch { return Err(format!("Vulkan ring signalled epoch {request}, expected {epoch}")); }
        ring.with_locked_slot(record, |control, words| {
            let actual = match control.ownership {
                SlotOwnership::Free => 0,
                SlotOwnership::Reserved { epoch } => epoch,
            };
            if actual != request {
                return Err(ChannelError::EpochMismatch { expected: request, actual });
            }
            words.request.store(request, Ordering::Release);
            Ok(())
        }).map_err(|err| err.to_string())
    }
}

/// Runtime instance of a multi-lane async `Ring`.
pub struct RingInstance {
    ring_instance_id: u64,
    record_count: u32,
    abi: ChannelAbi,
    slots: Vec<AlignedHeaderSlot>,
    reaper: Arc<DeviceReaper>,
    /// Binding is fallible and retryable. Binding and reincarnation take
    /// this lock before any slot control. Readers only need the allocation.
    bind: Mutex<()>,
    device_headers: OnceLock<Arc<DeviceHeaderBacking>>,
    /// Round-robin cursor for [`Self::reserve_device_signal`].
    next_signal_slot: AtomicUsize,
    /// Payload planes can be rebound to a different physical record on retry.
    /// An unresolved producer prevents further issue on the affected ring.
    producer_unfenced: AtomicBool,
}

impl RingInstance {
    /// Construct a new `RingInstance` with a fresh `ring_instance_id`, validating
    /// `ChannelAbi` version and cacheline alignment invariants.
    pub fn new(
        record_count: u32,
        abi: ChannelAbi,
        reaper: Arc<DeviceReaper>,
    ) -> Result<Self, ChannelError> {
        if record_count == 0 {
            return Err(ChannelError::ZeroRecordCount);
        }
        if abi.version != CHANNEL_ABI_VERSION {
            return Err(ChannelError::InvalidAbiVersion {
                expected: CHANNEL_ABI_VERSION,
                actual: abi.version,
            });
        }
        if abi.origin_align_bytes < CHANNEL_HEADER_ALIGN_BYTES
            || !abi.origin_align_bytes.is_power_of_two()
        {
            return Err(ChannelError::InvalidAlignment {
                field: "origin_align_bytes",
                actual: abi.origin_align_bytes,
            });
        }
        if abi.header_stride_bytes < CHANNEL_HEADER_ALIGN_BYTES
            || abi.header_stride_bytes % CHANNEL_HEADER_ALIGN_BYTES != 0
        {
            return Err(ChannelError::InvalidAlignment {
                field: "header_stride_bytes",
                actual: abi.header_stride_bytes,
            });
        }
        for plane in &abi.payload_planes {
            if plane.record_align_bytes == 0 || !plane.record_align_bytes.is_power_of_two() {
                return Err(ChannelError::InvalidAlignment {
                    field: "payload_plane.record_align_bytes",
                    actual: plane.record_align_bytes,
                });
            }
        }
        let slots = (0..record_count).map(|_| AlignedHeaderSlot::new()).collect();
        Ok(Self {
            ring_instance_id: fresh_ring_instance_id(),
            record_count,
            abi,
            slots,
            reaper,
            bind: Mutex::new(()),
            device_headers: OnceLock::new(),
            next_signal_slot: AtomicUsize::new(0),
            producer_unfenced: AtomicBool::new(false),
        })
    }

    fn slot(&self, record: u32) -> Result<&AlignedHeaderSlot, ChannelError> {
        self.slots
            .get(record as usize)
            .ok_or(ChannelError::RecordOutOfRange {
                record,
                record_count: self.record_count,
            })
    }

    /// Binding and draining lock in ascending record order. Neither enters
    /// the reaper or the allocator while holding a record.
    fn lock_controls(&self) -> Vec<MutexGuard<'_, SlotControl>> {
        self.slots
            .iter()
            .map(|slot| slot.control.lock().expect("ring slot control lock"))
            .collect()
    }

    /// The header selection belongs to the critical section. The callback
    /// cannot retain either reference after the slot control is released.
    fn with_locked_slot<T>(
        &self,
        record: u32,
        update: impl FnOnce(&mut SlotControl, &RecordWords) -> Result<T, ChannelError>,
    ) -> Result<T, ChannelError> {
        let slot = self.slot(record)?;
        let mut control = slot.control.lock().expect("ring slot control lock");
        let header = match self.device_headers.get() {
            Some(backing) => backing.words(record as usize),
            None => &slot.words,
        };
        update(&mut control, header)
    }

    /// Allocate the shared header buffer through the caller's ledger. This
    /// must precede device binding for devices opened in an embedded ledger.
    pub fn ensure_device_header_buffer_with_charges(
        &self,
        device: &Arc<DeviceInner>,
        charges: &crate::memory::Charges,
    ) -> Result<Arc<TensorInner>, String> {
        let charges = charges.of_device(device);
        self.bind_headers(device, || charges.clone())
    }

    pub(crate) fn device_header_tensor(
        &self,
        device: &Arc<DeviceInner>,
    ) -> Result<Arc<TensorInner>, String> {
        self.bind_headers(device, || crate::memory::Charges::tally(device))
    }

    pub(super) fn bound_headers(&self) -> &Arc<DeviceHeaderBacking> {
        self.device_headers.get().expect("header binding precedes device issue")
    }

    fn bind_headers(
        &self,
        device: &Arc<DeviceInner>,
        charges: impl FnOnce() -> crate::memory::Charges,
    ) -> Result<Arc<TensorInner>, String> {
        let existing = |backing: &DeviceHeaderBacking| {
            if Arc::ptr_eq(backing.tensor.device(), device) {
                Ok(Arc::clone(&backing.tensor))
            } else {
                Err(format!(
                    "ring {} header buffer already bound to a different device",
                    self.ring_instance_id
                ))
            }
        };
        if let Some(backing) = self.device_headers.get() {
            return existing(backing);
        }

        // Serialize fallible allocation without stalling host slot operations.
        // A waiting binder reuses the winner without minting fresh charges.
        let _bind = self.bind.lock().expect("ring header bind lock");
        if let Some(backing) = self.device_headers.get() {
            return existing(backing);
        }
        let backing = Arc::new(DeviceHeaderBacking::allocate(
            self.record_count, self.abi.header_stride_bytes, self.abi.origin_align_bytes, charges(),
        )?);
        let tensor = Arc::clone(&backing.tensor);

        // Freeze every writer in record order. The single publication moves
        // every lane to the new backing before any writer can resume.
        let _controls = self.lock_controls();
        for (index, slot) in self.slots.iter().enumerate() {
            let words = backing.words(index);
            words.request.store(slot.words.request.load(Ordering::Acquire), Ordering::Release);
            words.status.store(slot.words.status.load(Ordering::Acquire), Ordering::Release);
        }
        self.device_headers
            .set(backing)
            .unwrap_or_else(|_| unreachable!("binding is serialized"));
        Ok(tensor)
    }

    pub fn instance_id(&self) -> u64 {
        self.ring_instance_id
    }

    pub fn record_count(&self) -> u32 {
        self.record_count
    }

    pub fn abi(&self) -> &ChannelAbi {
        &self.abi
    }

    pub fn reaper(&self) -> &Arc<DeviceReaper> {
        &self.reaper
    }

    /// Observe the status or the unanswered request with acquire ordering.
    pub fn load_header(&self, physical_record: u32) -> Result<ChannelHeaderWord, ChannelError> {
        let slot = self.slot(physical_record)?;
        // A read overlapping migration can observe the local header until
        // publication. Its final value is exactly the initial mapped value.
        let header = match self.device_headers.get() {
            Some(backing) => backing.words(physical_record as usize),
            None => &slot.words,
        };
        header.observe()
    }

    /// Reserve a `Free` physical record for a GPU-signaled kernel (`ring.signal(slot, lane, epoch)`):
    /// atomically transitions the slot's single-owner state `Free -> Reserved { epoch }`,
    /// allocates the next checked monotonic epoch (`1..=MAX_EPOCH`), and registers a
    /// [`CompletionOwner`] in the [`DeviceReaper`]. A no-miss path leaves the request zero.
    pub fn reserve_device_signal(
        &self,
        pinned_allocations: Vec<Arc<dyn Any + Send + Sync>>,
    ) -> Result<(LeaseHandle, Arc<CompletionOwner>), ChannelError> {
        let count = self.record_count as usize;
        let start = self.next_signal_slot.fetch_add(1, Ordering::Relaxed) % count;
        for offset in 0..count {
            let physical_record = ((start + offset) % count) as u32;
            match self.reserve_record(physical_record, SignalOrigin::Device) {
                Ok(key) => return Ok(self.reaper.register_lease(key, pinned_allocations)),
                Err(ChannelError::RecordBusy { .. }) => continue,
                Err(error) => return Err(error),
            }
        }
        Err(ChannelError::RecordBusy {
            physical_record: start as u32,
        })
    }

    /// Bind a GPU-signaled lease's producer lifetime to an actual submission
    /// completion fence, retire the consumer handle, and attempt non-blocking
    /// reclamation (which resets the slot back to `Free` only once
    /// `producer_fence.is_complete()`).
    pub fn retire_device_signal_with_fence(
        &self,
        lease: LeaseHandle,
        producer_fence: Arc<dyn FenceSignal>,
    ) -> usize {
        assert_eq!(lease.key().ring_instance_id, self.ring_instance_id);
        lease.bind_producer_fence(producer_fence);
        lease.retire();
        self.poll_reclaim()
    }

    /// Abort a reserved GPU-signaled lease whose producer submission never
    /// launched (e.g. prepare/admission failure or retry), immediately marking
    /// the unlaunched producer drained, retiring the lease, and reclaiming the
    /// slot back to `Free`.
    pub fn abort_device_signal(&self, lease: LeaseHandle) -> usize {
        self.complete_device_signal(lease)
    }

    /// A device with uncertain progress can request even after shutdown.
    /// Fault its reserved epoch whether signalled or not. A response that
    /// already completed wins, and the lease stays pinned in either case.
    pub fn quarantine_device_signal(&self, lease: LeaseHandle) {
        let key = lease.key();
        assert_eq!(key.ring_instance_id, self.ring_instance_id);
        self.producer_unfenced.store(true, Ordering::Release);
        match self.mark_terminal(key, ChannelRecordState::Faulted) {
            Ok(_) | Err(ChannelError::InvalidStateTransition {
                from: Some(ChannelRecordState::Ready | ChannelRecordState::ProducerRetired
                    | ChannelRecordState::Faulted | ChannelRecordState::Cancelled
                    | ChannelRecordState::TimedOut),
                ..
            }) => {}
            Err(err) => panic!("invalid issued reservation {key:?}: {err}"),
        }
        lease.retire();
    }

    /// Mark an already-waited GPU-signaled lease producer-drained, retire the
    /// lease, and reclaim its shared mapped header back to `Free (0)`.
    pub fn complete_device_signal(&self, lease: LeaseHandle) -> usize {
        lease.producer(self.ring_instance_id).mark_producer_drained();
        lease.retire();
        self.poll_reclaim()
    }

    /// Reserve a `Free` physical record, allocate the next checked epoch
    /// (`1..=MAX_EPOCH`), transition `Free -> InFlight`, and register a
    /// [`CompletionOwner`] in the [`DeviceReaper`].
    pub fn signal_record(
        &self,
        physical_record: u32,
        pinned_allocations: Vec<Arc<dyn Any + Send + Sync>>,
    ) -> Result<(LeaseHandle, Arc<CompletionOwner>), ChannelError> {
        let key = self.reserve_record(physical_record, SignalOrigin::Host)?;
        Ok(self.reaper.register_lease(key, pinned_allocations))
    }

    /// Both producer kinds claim ownership and advance the epoch under the
    /// same slot lock. Never enter the reaper while holding a slot lock.
    fn reserve_record(
        &self,
        physical_record: u32,
        origin: SignalOrigin,
    ) -> Result<ChannelRecordKey, ChannelError> {
        self.with_locked_slot(physical_record, |control, header| {
            if self.producer_unfenced.load(Ordering::Acquire) {
                return Err(ChannelError::ProducerUnfenced { ring_instance_id: self.ring_instance_id });
            }
            if control.ownership != SlotOwnership::Free
                || header.request.load(Ordering::Acquire) != 0
                || header.status.load(Ordering::Acquire) != 0
            {
                return Err(ChannelError::RecordBusy { physical_record });
            }
            let epoch = control.next_epoch;
            if epoch == 0 || epoch > ChannelHeaderWord::MAX_EPOCH {
                return Err(ChannelError::EpochExhausted {
                    ring_instance_id: self.ring_instance_id,
                    physical_record,
                });
            }

            if let SignalOrigin::Host = origin {
                header.request.store(epoch, Ordering::Release);
            }
            // MAX_EPOCH occupies 48 bits. Its successor marks exhaustion.
            control.next_epoch = epoch + 1;
            control.ownership = SlotOwnership::Reserved { epoch };
            Ok(ChannelRecordKey {
                ring_instance_id: self.ring_instance_id,
                physical_record,
                epoch,
            })
        })
    }

    /// Monotonically publish a staged prefix (`ready_items`), independent
    /// `followed` bit, and `complete` bit with `Release` ordering.
    ///
    /// Enforces:
    /// - `ready_items` is monotonically non-decreasing (`next >= prev`)
    /// - `followed` is strictly independent of `complete` (a completed final
    ///   window has `complete = true, followed = false`; a non-final window has
    ///   `followed = true` under the same epoch)
    /// - only transitions from `InFlight` or `Ready` for the exact `(ring_instance_id, record, epoch)`
    pub fn publish_prefix(
        &self,
        key: ChannelRecordKey,
        ready_items: u16,
        followed: bool,
        complete: bool,
    ) -> Result<ChannelHeaderWord, ChannelError> {
        let target = if complete {
            ChannelRecordState::Ready
        } else {
            ChannelRecordState::InFlight
        };
        self.transition(key, target, |current| {
            if ready_items < current.ready_items() {
                return Err(ChannelError::NonMonotonicPrefix {
                    prev: current.ready_items(),
                    next: ready_items,
                });
            }
            if current.is_complete() {
                return Err(ChannelError::InvalidStateTransition {
                    from: current.state(),
                    to: target,
                });
            }
            ChannelHeaderWord::try_pack(key.epoch, target, ready_items, followed, complete)
                .map_err(ChannelError::Pack)
        })
    }

    /// Transition an active record to a terminal state (`TimedOut`, `Cancelled`,
    /// `Faulted`, or `ProducerRetired`) with `Release` ordering.
    pub fn mark_terminal(
        &self,
        key: ChannelRecordKey,
        terminal: ChannelRecordState,
    ) -> Result<ChannelHeaderWord, ChannelError> {
        if !matches!(
            terminal,
            ChannelRecordState::TimedOut
                | ChannelRecordState::Cancelled
                | ChannelRecordState::Faulted
                | ChannelRecordState::ProducerRetired
        ) {
            return Err(ChannelError::InvalidStateTransition {
                from: None,
                to: terminal,
            });
        }
        self.transition(key, terminal, |current| {
            ChannelHeaderWord::try_pack(
                key.epoch,
                terminal,
                current.ready_items(),
                current.is_followed(),
                current.is_complete(),
            )
            .map_err(ChannelError::Pack)
        })
    }

    fn transition(
        &self,
        key: ChannelRecordKey,
        target: ChannelRecordState,
        next: impl Fn(ChannelHeaderWord) -> Result<ChannelHeaderWord, ChannelError>,
    ) -> Result<ChannelHeaderWord, ChannelError> {
        if key.ring_instance_id != self.ring_instance_id {
            return Err(ChannelError::RingInstanceMismatch {
                expected: self.ring_instance_id,
                actual: key.ring_instance_id,
            });
        }
        self.with_locked_slot(key.physical_record, |control, words| {
            let reserved = match control.ownership {
                SlotOwnership::Free => 0,
                SlotOwnership::Reserved { epoch } => epoch,
            };
            if reserved == 0 || reserved != key.epoch {
                return Err(ChannelError::EpochMismatch { expected: key.epoch, actual: reserved });
            }
            let current = words.observe()?;
            // A terminal may precede the request. A payload may never do so.
            let early_terminal = current.0 == 0 && matches!(target,
                ChannelRecordState::TimedOut | ChannelRecordState::Cancelled | ChannelRecordState::Faulted
            );
            if !early_terminal && current.epoch() != key.epoch {
                return Err(ChannelError::EpochMismatch {
                    expected: key.epoch,
                    actual: current.epoch(),
                });
            }
            if !early_terminal && current.state() != Some(ChannelRecordState::InFlight) {
                return Err(ChannelError::InvalidStateTransition { from: current.state(), to: target });
            }
            // Host publishers serialize here. The device writes only the
            // request until Ready, after which no host update is permitted.
            let word = next(current)?;
            words.status.store(word.0, Ordering::Release);
            Ok(word)
        })
    }

    /// Non-blocking status observation (`Acquire` load) granting ZERO payload rights.
    pub fn peek(&self, key: ChannelRecordKey) -> PeekStatus {
        if key.ring_instance_id != self.ring_instance_id {
            return PeekStatus::Failed;
        }
        let Ok(word) = self.load_header(key.physical_record) else {
            return PeekStatus::Failed;
        };
        word.peek(key.epoch)
    }

    /// Poll completed `CompletionOwner`s belonging to THIS ring instance only and
    /// reset finished physical records back to `Free` with epoch verification.
    pub fn poll_reclaim(&self) -> usize {
        let reclaimed = self.reaper.poll_reclaim_for_ring(self.ring_instance_id);
        let mut count = 0usize;
        for key in reclaimed {
            debug_assert_eq!(key.ring_instance_id, self.ring_instance_id);
            self.with_locked_slot(key.physical_record, |control, words| {
                assert_eq!(control.ownership, SlotOwnership::Reserved { epoch: key.epoch });
                let request = words.request.load(Ordering::Acquire);
                let status = ChannelHeaderWord(words.status.load(Ordering::Acquire));
                assert!(request == 0 || request == key.epoch);
                assert!(status.0 == 0 || status.epoch() == key.epoch);
                // The reaper has proved producer drain and reader retirement.
                // Clear the request first so an empty status cannot resurrect it.
                words.request.store(0, Ordering::Release);
                words.status.store(0, Ordering::Release);
                control.ownership = SlotOwnership::Free;
                count += 1;
                Ok(())
            })
            .expect("reaper returned a record outside its ring");
        }
        count
    }

    /// Drain all active leases on this ring instance and reincarnate with a fresh
    /// `ring_instance_id` starting at `epoch = 1`.
    pub fn drain_and_reincarnate(&self) -> Result<RingHandle, ChannelError> {
        self.poll_reclaim();
        // Slot ownership spans both gaps where the reaper has no entry:
        // between claim and registration, and between removal and reset.
        let charges = {
            let _bind = self.bind.lock().expect("ring header bind lock");
            let controls = self.lock_controls();
            let count = controls
                .iter()
                .filter(|control| control.ownership != SlotOwnership::Free)
                .count();
            if count != 0 {
                return Err(ChannelError::ActiveLeasesRemaining { count });
            }
            self.device_headers.get().map(|backing| backing.charges.clone())
        };
        let next = RingInstance::new(
            self.record_count,
            self.abi.clone(),
            Arc::clone(&self.reaper),
        )?;
        // Preserve embedder `Charges` across epoch reincarnation so embedded-ledger
        // devices never fall back to `Charges::tally(device)` on the new instance.
        if let Some(charges) = charges {
            next.ensure_device_header_buffer_with_charges(charges.device(), &charges)
                .map_err(ChannelError::HeaderAllocation)?;
        }
        Ok(RingHandle {
            inner: Arc::new(next),
        })
    }

    #[cfg(test)]
    fn force_next_epoch_for_test(&self, physical_record: u32, epoch: u64) {
        self.slots[physical_record as usize]
            .control
            .lock()
            .expect("ring slot control lock")
            .next_epoch = epoch;
    }
}

/// Opaque, cloneable handle to a runtime-managed `Ring`.
///
/// **Zero blocking destructor:** Dropping `RingHandle` never blocks; any in-flight
/// `CompletionOwner`s remain owned by `DeviceReaper` until all fences complete.
#[derive(Clone)]
pub struct RingHandle {
    inner: Arc<RingInstance>,
}

impl RingHandle {
    pub fn new(
        record_count: u32,
        abi: ChannelAbi,
        reaper: Arc<DeviceReaper>,
    ) -> Result<Self, ChannelError> {
        Ok(Self {
            inner: Arc::new(RingInstance::new(record_count, abi, reaper)?),
        })
    }

    pub fn instance_id(&self) -> u64 {
        self.inner.instance_id()
    }

    pub fn record_count(&self) -> u32 {
        self.inner.record_count()
    }

    pub fn abi(&self) -> &ChannelAbi {
        self.inner.abi()
    }

    pub fn instance(&self) -> &Arc<RingInstance> {
        &self.inner
    }

    pub fn peek(&self, key: ChannelRecordKey) -> PeekStatus {
        self.inner.peek(key)
    }

    pub fn poll_reclaim(&self) -> usize {
        self.inner.poll_reclaim()
    }

    pub fn drain_and_reincarnate(&self) -> Result<RingHandle, ChannelError> {
        self.inner.drain_and_reincarnate()
    }
}

impl fmt::Debug for RingHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RingHandle")
            .field("instance_id", &self.instance_id())
            .field("record_count", &self.record_count())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_abi() -> ChannelAbi {
        ChannelAbi {
            version: CHANNEL_ABI_VERSION,
            header_stride_bytes: CHANNEL_HEADER_ALIGN_BYTES,
            origin_align_bytes: CHANNEL_HEADER_ALIGN_BYTES,
            streaming_items: true,
            payload_planes: vec![ChannelPlaneAbi {
                name: "landing".into(),
                record_align_bytes: 64,
                host_written: true,
            }],
        }
    }

    #[test]
    fn vulkan_record_snapshot_preserves_epoch_and_publication() {
        let ring = RingHandle::new(1, test_abi(), Arc::new(DeviceReaper::new())).unwrap();
        let host = ring.instance();
        let (lease, _) = host.reserve_device_signal(Vec::new()).unwrap();
        let key = lease.key();
        let words = &host.slots[0].words;
        let snapshot = RecordWords::default();
        let refresh = |wait| words.refresh_snapshot(&snapshot, key.epoch, wait).unwrap();
        snapshot.publish_request(host, 0, key.epoch).unwrap();
        assert!(refresh(true).is_ready());
        assert_eq!(snapshot.status.load(Ordering::Acquire), 0);
        snapshot.request.store(key.epoch + 1, Ordering::Release);
        assert!(snapshot.publish_request(host, 0, key.epoch + 1).is_err());
        assert_eq!(words.observe().unwrap().0, 0);
        snapshot.request.store(key.epoch, Ordering::Release);
        snapshot.publish_request(host, 0, key.epoch).unwrap();
        assert!(refresh(true).is_pending());
        let partial = host.publish_prefix(key, 1, true, false).unwrap();
        assert!(refresh(false).is_ready());
        assert_eq!(snapshot.status.load(Ordering::Acquire), partial.0);
        assert_eq!(snapshot.request.load(Ordering::Acquire), 0);
        assert!(refresh(true).is_pending());
        let ready = host.publish_prefix(key, 2, false, true).unwrap();
        assert!(refresh(true).is_ready());
        assert_eq!(snapshot.status.load(Ordering::Acquire), ready.0);
        let retired = ChannelHeaderWord::try_pack(key.epoch, ChannelRecordState::ProducerRetired,
            2, false, true).unwrap();
        snapshot.status.store(retired.0, Ordering::Release);
        words.retire_snapshot(&snapshot, key.epoch).unwrap();
        assert_eq!(words.observe().unwrap(), retired);
        host.complete_device_signal(lease);

        let (lease, _) = host.reserve_device_signal(Vec::new()).unwrap();
        let next = lease.key();
        let cancelled = host.mark_terminal(next, ChannelRecordState::Cancelled).unwrap();
        assert!(words.retire_snapshot(&snapshot, key.epoch).is_err());
        snapshot.request.store(next.epoch, Ordering::Release);
        snapshot.publish_request(host, 0, next.epoch).unwrap();
        assert!(words.refresh_snapshot(&snapshot, next.epoch, true).unwrap().is_ready());
        assert_eq!(snapshot.status.load(Ordering::Acquire), cancelled.0);
        host.complete_device_signal(lease);
    }

    #[test]
    fn checked_transitions_independent_complete_followed_and_monotonic_prefix() {
        let reaper = Arc::new(DeviceReaper::new());
        let ring = RingHandle::new(2, test_abi(), reaper).expect("valid ring");

        let (lease, owner) = ring
            .instance()
            .signal_record(0, Vec::new())
            .expect("signal record 0");
        let key = lease.key();
        assert_eq!(key.ring_instance_id, ring.instance_id());
        assert_eq!(key.epoch, 1);
        assert_eq!(ring.peek(key), PeekStatus::Pending);

        // Incremental prefix publish: staged = 4, followed = true, complete = false.
        let w1 = ring
            .instance()
            .publish_prefix(key, 4, true, false)
            .expect("publish prefix 4");
        assert_eq!(w1.ready_items(), 4);
        assert!(w1.is_followed());
        assert!(!w1.is_complete());
        assert_eq!(
            ring.peek(key),
            PeekStatus::Answered {
                staged: 4,
                followed: true
            }
        );

        // Non-monotonic prefix MUST be rejected.
        assert!(matches!(
            ring.instance().publish_prefix(key, 3, true, false),
            Err(ChannelError::NonMonotonicPrefix { prev: 4, next: 3 })
        ));

        // Final window: complete = true, followed = false (independent of complete!).
        let w2 = ring
            .instance()
            .publish_prefix(key, 8, false, true)
            .expect("publish final prefix");
        assert_eq!(w2.ready_items(), 8);
        assert!(w2.is_complete());
        assert!(!w2.is_followed());
        assert_eq!(
            ring.peek(key),
            PeekStatus::Answered {
                staged: 8,
                followed: false
            }
        );

        // Drain + retire + reclaim resets slot to Free.
        owner.mark_producer_drained();
        lease.retire();
        assert_eq!(ring.poll_reclaim(), 1);
        assert_eq!(
            ring.instance().load_header(0).expect("header").state(),
            Some(ChannelRecordState::Free)
        );
    }

    #[test]
    fn epoch_exhaustion_triggers_drain_and_reincarnation_with_fresh_instance_id() {
        let reaper = Arc::new(DeviceReaper::new());
        let ring = RingHandle::new(1, test_abi(), reaper).expect("valid ring");
        ring.instance()
            .force_next_epoch_for_test(0, ChannelHeaderWord::MAX_EPOCH);

        // Last legal epoch succeeds.
        let (lease, owner) = ring
            .instance()
            .signal_record(0, Vec::new())
            .expect("MAX_EPOCH succeeds");
        assert_eq!(lease.key().epoch, ChannelHeaderWord::MAX_EPOCH);

        // Cannot reincarnate while lease is still active.
        assert!(matches!(
            ring.drain_and_reincarnate(),
            Err(ChannelError::ActiveLeasesRemaining { count: 1 })
        ));

        owner.mark_producer_drained();
        lease.retire();
        assert_eq!(ring.poll_reclaim(), 1);

        // Next signal on the old ring hits EpochExhausted (never wraps to 0!).
        assert!(matches!(
            ring.instance().signal_record(0, Vec::new()),
            Err(ChannelError::EpochExhausted { .. })
        ));

        // Reincarnate -> brand-new ring_instance_id starting cleanly at epoch = 1!
        let new_ring = ring
            .drain_and_reincarnate()
            .expect("reincarnation succeeds after drain");
        assert_ne!(new_ring.instance_id(), ring.instance_id());
        let (new_lease, _) = new_ring
            .instance()
            .signal_record(0, Vec::new())
            .expect("fresh ring starts at epoch 1");
        assert_eq!(new_lease.key().epoch, 1);
        assert_eq!(new_lease.key().ring_instance_id, new_ring.instance_id());
    }

    #[test]
    fn multi_ring_shared_reaper_does_not_steal_other_rings_reclaimed_slots() {
        let shared_reaper = Arc::new(DeviceReaper::new());
        let ring_a = RingHandle::new(1, test_abi(), Arc::clone(&shared_reaper)).expect("ring A");
        let ring_b = RingHandle::new(1, test_abi(), Arc::clone(&shared_reaper)).expect("ring B");

        // Both rings signal slot 0 and become ready to reclaim.
        let (lease_a, owner_a) = ring_a.instance().signal_record(0, Vec::new()).expect("sig A");
        let (lease_b, owner_b) = ring_b.instance().signal_record(0, Vec::new()).expect("sig B");
        owner_a.mark_producer_drained();
        owner_b.mark_producer_drained();
        lease_a.retire();
        lease_b.retire();

        // Ring A polls reclaim: MUST reclaim ONLY ring A's slot and leave ring B's
        // completion owner intact in the shared reaper!
        assert_eq!(ring_a.poll_reclaim(), 1);
        assert_eq!(shared_reaper.pending_for_ring(ring_a.instance_id()), 0);
        assert_eq!(shared_reaper.pending_for_ring(ring_b.instance_id()), 1);

        // Ring B's slot 0 is still occupied until Ring B polls reclaim, and then
        // Ring B reclaims its own slot cleanly (no permanent slot leak / deadlock!).
        assert_eq!(ring_b.poll_reclaim(), 1);
        assert_eq!(shared_reaper.pending_for_ring(ring_b.instance_id()), 0);
        assert_eq!(
            ring_b.instance().load_header(0).expect("header B").state(),
            Some(ChannelRecordState::Free)
        );
        // Ring B can immediately reuse slot 0 with epoch 2.
        let (lease_b2, _) = ring_b
            .instance()
            .signal_record(0, Vec::new())
            .expect("ring B slot 0 reusable after own reclaim");
        assert_eq!(lease_b2.key().epoch, 2);
    }

    #[test]
    fn concurrent_signal_record_has_zero_epoch_rewind_and_zero_duplicate_epochs() {
        use std::collections::HashSet;
        use std::sync::Barrier;

        let reaper = Arc::new(DeviceReaper::new());
        let ring = Arc::new(RingHandle::new(1, test_abi(), reaper).expect("ring"));
        let threads = 4usize;
        let iters_per_thread = 200usize;
        let barrier = Arc::new(Barrier::new(threads));

        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let ring = Arc::clone(&ring);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let mut observed_epochs = Vec::with_capacity(iters_per_thread);
                    barrier.wait();
                    let mut last_epoch = 0u64;
                    while observed_epochs.len() < iters_per_thread {
                        match ring.instance().signal_record(0, Vec::new()) {
                            Ok((lease, owner)) => {
                                let ep = lease.key().epoch;
                                assert!(
                                    ep > last_epoch,
                                    "epoch rewound or duplicated within thread: {ep} <= {last_epoch}"
                                );
                                last_epoch = ep;
                                observed_epochs.push(ep);
                                owner.mark_producer_drained();
                                lease.retire();
                                ring.poll_reclaim();
                            }
                            Err(ChannelError::RecordBusy { .. }) => {
                                ring.poll_reclaim();
                                std::thread::yield_now();
                            }
                            Err(other) => panic!("unexpected channel error: {other}"),
                        }
                    }
                    observed_epochs
                })
            })
            .collect();

        let mut all_epochs = HashSet::new();
        for h in handles {
            for ep in h.join().expect("worker thread panicked") {
                assert!(
                    all_epochs.insert(ep),
                    "duplicate epoch {ep} observed across threads!"
                );
            }
        }
        assert_eq!(all_epochs.len(), threads * iters_per_thread);
    }

    #[test]
    fn rejects_invalid_ring_geometry_and_post_complete_publish_mutation() {
        let reaper = Arc::new(DeviceReaper::new());

        // record_count == 0 rejected.
        assert_eq!(
            RingHandle::new(0, test_abi(), Arc::clone(&reaper)).unwrap_err(),
            ChannelError::ZeroRecordCount
        );

        // Non-power-of-two origin_align_bytes rejected.
        let mut bad_origin = test_abi();
        bad_origin.origin_align_bytes = 96;
        assert_eq!(
            RingHandle::new(1, bad_origin, Arc::clone(&reaper)).unwrap_err(),
            ChannelError::InvalidAlignment {
                field: "origin_align_bytes",
                actual: 96,
            }
        );

        // Unaligned header_stride_bytes rejected.
        let mut bad_stride = test_abi();
        bad_stride.header_stride_bytes = 80;
        assert_eq!(
            RingHandle::new(1, bad_stride, Arc::clone(&reaper)).unwrap_err(),
            ChannelError::InvalidAlignment {
                field: "header_stride_bytes",
                actual: 80,
            }
        );

        // publish_prefix MUST NOT mutate ready_items or followed after complete == true.
        let ring = RingHandle::new(1, test_abi(), reaper).expect("valid ring");
        let (lease, _owner) = ring.instance().signal_record(0, Vec::new()).expect("sig");
        let key = lease.key();
        ring.instance()
            .publish_prefix(key, 4, false, true)
            .expect("complete publish");
        assert!(matches!(
            ring.instance().publish_prefix(key, 5, false, true),
            Err(ChannelError::InvalidStateTransition { .. })
        ));
        assert!(matches!(
            ring.instance().publish_prefix(key, 4, true, true),
            Err(ChannelError::InvalidStateTransition { .. })
        ));
    }

    #[test]
    fn unfenced_device_signal_preserves_ownership_and_faults_only_active_epoch() {
        for state in [
            None,
            Some(ChannelRecordState::InFlight),
            Some(ChannelRecordState::Ready),
        ] {
            let ring = RingHandle::new(2, test_abi(), Arc::new(DeviceReaper::new())).unwrap();
            let instance = ring.instance();
            let (lease, owner) = if state.is_some() {
                instance.signal_record(0, Vec::new()).unwrap()
            } else {
                instance.reserve_device_signal(Vec::new()).unwrap()
            };
            if state == Some(ChannelRecordState::Ready) {
                instance
                    .publish_prefix(lease.key(), 3, false, true)
                    .unwrap();
            }
            let before = instance.load_header(0).unwrap();
            let key = lease.key();
            instance.quarantine_device_signal(lease);
            assert!(!owner.is_producer_drained());
            assert!(owner.is_sealed_for_new_consumers());
            assert_eq!(ring.poll_reclaim(), 0);
            // A second available record must not rebind the same payload.
            assert!(matches!(
                instance.reserve_device_signal(Vec::new()),
                Err(ChannelError::ProducerUnfenced { .. })
            ));
            let after = instance.load_header(0).unwrap();
            if state == Some(ChannelRecordState::Ready) {
                assert_eq!(after, before);
            } else {
                assert_eq!(after.state(), Some(ChannelRecordState::Faulted));
                assert_eq!(after.epoch(), key.epoch);
            }
            if state.is_none() {
                // The service has already exited when this GPU store arrives.
                assert_eq!(before.0, 0);
                instance.slots[0].words.request.store(key.epoch, Ordering::Release);
                assert_eq!(instance.load_header(0).unwrap(), after);
                assert_eq!(instance.peek(key), PeekStatus::Failed);
                assert!(instance.publish_prefix(key, 1, false, true).is_err());
            }
        }
    }

    #[test]
    fn pre_signal_double_reserve_on_single_record_ring_fails_closed() {
        let reaper = Arc::new(DeviceReaper::new());
        let ring = RingHandle::new(1, test_abi(), Arc::clone(&reaper)).expect("1-record ring");

        // First device reservation leaves mapped header == 0 (pre-GPU signal),
        // but MUST claim the single-owner slot ownership state.
        let (lease1, _) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("first reserve succeeds");
        assert_eq!(lease1.key().physical_record, 0);
        assert_eq!(lease1.key().epoch, 1);
        assert_eq!(ring.instance().load_header(0).unwrap().0, 0);
        assert_eq!(reaper.pending_for_ring(ring.instance_id()), 1);

        // Second reserve before GPU signal MUST fail closed with RecordBusy
        // (never issuing two live leases for slot 0!).
        assert_eq!(
            ring.instance().reserve_device_signal(Vec::new()).err(),
            Some(ChannelError::RecordBusy { physical_record: 0 })
        );
        // Host signal_record shares the same single-owner state and MUST also fail closed.
        assert_eq!(
            ring.instance().signal_record(0, Vec::new()).err(),
            Some(ChannelError::RecordBusy { physical_record: 0 })
        );
        assert_eq!(reaper.pending_for_ring(ring.instance_id()), 1);

        // Aborting an unlaunched reservation cleanly reclaims slot 0 back to Free.
        assert_eq!(ring.instance().abort_device_signal(lease1), 1);
        assert_eq!(reaper.pending_for_ring(ring.instance_id()), 0);

        // Next reservation cleanly gets slot 0, epoch 2.
        let (lease2, _) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("second reserve succeeds after abort");
        assert_eq!(lease2.key().physical_record, 0);
        assert_eq!(lease2.key().epoch, 2);
        assert_eq!(ring.instance().abort_device_signal(lease2), 1);
    }

    #[test]
    fn prior_epoch_completion_after_rebind_and_no_miss_reclaim() {
        use super::super::reaper::AtomicFence;

        let reaper = Arc::new(DeviceReaper::new());
        let ring = RingHandle::new(1, test_abi(), Arc::clone(&reaper)).expect("1-record ring");

        // Epoch 1: reserved and retired with an in-flight submission fence.
        let (lease1, _) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("reserve epoch 1");
        let fence1 = AtomicFence::pending();
        assert_eq!(
            ring.instance().retire_device_signal_with_fence(
                lease1,
                Arc::new(fence1.clone()),
            ),
            0,
            "must NOT reclaim while submission fence is still pending"
        );

        // Attempting to rebind/reserve before prior epoch completes MUST fail closed.
        assert_eq!(
            ring.instance().reserve_device_signal(Vec::new()).err(),
            Some(ChannelError::RecordBusy { physical_record: 0 })
        );

        // Prior epoch finishes with NO miss (header stayed 0): fence completes -> poll_reclaim succeeds!
        fence1.signal_complete();
        assert_eq!(ring.poll_reclaim(), 1);
        assert_eq!(ring.instance().load_header(0).unwrap().0, 0);

        // Epoch 2 reserves cleanly; simulate GPU signaling InFlight(epoch 2) and completing later.
        let (lease2, _) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("reserve epoch 2");
        assert_eq!(lease2.key().epoch, 2);
        let fence2 = AtomicFence::pending();
        assert_eq!(
            ring.instance().retire_device_signal_with_fence(
                lease2,
                Arc::new(fence2.clone()),
            ),
            0
        );
        // Simulate GPU StoreReleaseU64 arriving before fence2 completes.
        let in_flight_2 = ChannelHeaderWord::try_pack(2, ChannelRecordState::InFlight, 0, false, false)
            .unwrap();
        ring.instance()
            .with_locked_slot(0, |_, words| {
                words.request.store(2, Ordering::Release);
                Ok(())
            })
            .unwrap();
        assert_eq!(ring.instance().load_header(0).unwrap(), in_flight_2);
        assert_eq!(ring.poll_reclaim(), 0);

        // Fence2 completes -> poll_reclaim resets mapped header back to Free (0) and releases slot.
        fence2.signal_complete();
        assert_eq!(ring.poll_reclaim(), 1);
        assert_eq!(ring.instance().load_header(0).unwrap().0, 0);
        let (lease3, _) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("reserve epoch 3");
        assert_eq!(lease3.key().epoch, 3);
        assert_eq!(ring.instance().abort_device_signal(lease3), 1);
    }

    #[test]
    fn overlapping_layers_sharing_ring_isolate_slots_and_fences() {
        use super::super::reaper::AtomicFence;

        let reaper = Arc::new(DeviceReaper::new());
        let ring = RingHandle::new(2, test_abi(), Arc::clone(&reaper)).expect("2-record ring");

        // Layer 0 and Layer 1 reserve simultaneously before either GPU kernel signals.
        let (l0_lease, l0_owner) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("layer 0 reserve");
        let (l1_lease, l1_owner) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("layer 1 reserve");
        assert_ne!(l0_lease.key().physical_record, l1_lease.key().physical_record);
        assert_eq!(reaper.pending_for_ring(ring.instance_id()), 2);

        // A third overlapping layer MUST fail closed while both slots are live.
        assert!(matches!(
            ring.instance().reserve_device_signal(Vec::new()),
            Err(ChannelError::RecordBusy { .. })
        ));

        // Bind independent submission fences to layer 0 and layer 1.
        let f0 = AtomicFence::pending();
        let f1 = AtomicFence::pending();
        assert_eq!(
            ring.instance()
                .retire_device_signal_with_fence(l0_lease, Arc::new(f0.clone())),
            0
        );
        assert_eq!(
            ring.instance()
                .retire_device_signal_with_fence(l1_lease, Arc::new(f1.clone())),
            0
        );

        // Layer 0 finishes first -> ONLY layer 0's slot is reclaimed and reusable for layer 2!
        let l0_slot = l0_owner.key.physical_record;
        let l1_slot = l1_owner.key.physical_record;
        f0.signal_complete();
        assert_eq!(ring.poll_reclaim(), 1);
        assert_eq!(reaper.pending_for_ring(ring.instance_id()), 1);

        let (l2_lease, _) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("layer 2 reuses layer 0 slot");
        assert_eq!(l2_lease.key().physical_record, l0_slot);
        assert_eq!(l2_lease.key().epoch, 2);

        // Layer 1's slot is still protected until f1 completes.
        assert!(matches!(
            ring.instance().reserve_device_signal(Vec::new()),
            Err(ChannelError::RecordBusy { .. })
        ));
        f1.signal_complete();
        assert_eq!(ring.poll_reclaim(), 1);
        let (l3_lease, _) = ring
            .instance()
            .reserve_device_signal(Vec::new())
            .expect("layer 3 reuses layer 1 slot");
        assert_eq!(l3_lease.key().physical_record, l1_slot);
        assert_eq!(l3_lease.key().epoch, 2);

        assert_eq!(ring.instance().abort_device_signal(l2_lease), 1);
        assert_eq!(ring.instance().abort_device_signal(l3_lease), 1);
    }

    #[test]
    fn ring_instance_header_allocation_succeeds_on_embedded_ledger_device() {
        use crate::artifacts::DeviceOptions;
        use crate::memory::{Entry, Store, Tally};

        struct EmbeddedStore(Tally);

        impl Store for EmbeddedStore {
            fn identity(&self) -> &seismic_topology::StoreIdentity {
                self.0.identity()
            }
            fn allocated(&self) -> u64 {
                self.0.allocated()
            }
            fn room(&self) -> u64 {
                self.0.room()
            }
            fn high_water(&self) -> u64 {
                self.0.high_water()
            }
            fn restart_high_water(&self) {
                self.0.restart_high_water()
            }
            fn own(&self) -> Arc<dyn Entry> {
                self.0.own()
            }
            fn tally(&self) -> bool {
                false
            }
        }

        let catalog = crate::devices::Devices::discover(&[]).expect("discover devices");
        let topo = catalog.topology();
        let cpu_info = topo
            .executors()
            .iter()
            .find(|d| d.backend() == seismic_topology::BackendName::Cpu)
            .expect("cpu device");
        let stores: Vec<_> = topo
            .stores()
            .iter()
            .filter_map(|s| topo.store_identity(s.id()))
            .map(|id| Arc::new(EmbeddedStore(Tally::unbounded(id))))
            .collect();
        let ledger = stores.iter().map(|s| Arc::clone(s) as Arc<dyn Store>).collect();
        let device = catalog
            .open_in(cpu_info.id(), DeviceOptions::default(), ledger)
            .expect("open CPU device in embedded ledger");

        // Sanity check: `Charges::tally(&device)` MUST panic on an embedded-ledger device.
        let dev_for_panic = Arc::clone(&device);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _ = crate::memory::Charges::tally(&dev_for_panic);
            }))
            .is_err(),
            "embedded-ledger device must forbid Charges::tally"
        );

        let charges = device.charges(|id| {
            stores
                .iter()
                .find(|s| s.identity() == id)
                .map(|s| s.own())
                .expect("store entry for identity")
        });

        let reaper = Arc::new(DeviceReaper::new());
        // Use a distinct 2 MiB header allocation. Tiny headers can reuse
        // already charged pages even after the ledger refuses new pages.
        let abi = ChannelAbi {
            header_stride_bytes: 512 * 1024,
            ..test_abi()
        };
        let ring = RingHandle::new(4, abi, reaper).unwrap();
        let bound = ring
            .instance()
            .ensure_device_header_buffer_with_charges(&device, &charges)
            .expect("pre-bind ring header buffer with explicit embedded charges");
        let fetched = ring
            .instance()
            .device_header_tensor(&device)
            .expect("device_header_tensor must hit pre-bound cache without calling Charges::tally");
        assert!(Arc::ptr_eq(&bound, &fetched));
        assert!(bound.host_address().is_some());

        // A refused allocation must leave the original mapping usable and
        // report the failure before returning an unbound replacement.
        for store in &stores {
            store.0.bound(0);
        }
        assert!(matches!(
            ring.drain_and_reincarnate(),
            Err(ChannelError::HeaderAllocation(_))
        ));
        assert!(Arc::ptr_eq(
            &bound,
            &ring.instance().device_header_tensor(&device).unwrap()
        ));
        for store in &stores {
            store.0.bound(u64::MAX);
        }

        // Epoch reincarnation MUST preserve embedder `Charges` so the reincarnated
        // ring never falls back to `Charges::tally(device)` on embedded-ledger devices!
        let reincarnated = ring
            .drain_and_reincarnate()
            .expect("drain_and_reincarnate on embedded-ledger device");
        assert_ne!(reincarnated.instance_id(), ring.instance_id());
        let re_hdr = reincarnated
            .instance()
            .device_header_tensor(&device)
            .expect("reincarnated ring must reuse preserved embedder charges");
        assert!(re_hdr.host_address().is_some());
    }

    #[test]
    fn drain_observes_reservation_before_registration() {
        let ring = RingInstance::new(1, test_abi(), Arc::new(DeviceReaper::new())).unwrap();
        let key = ring.reserve_record(0, SignalOrigin::Device).unwrap();
        assert_eq!(ring.reaper.pending_for_ring(ring.instance_id()), 0);
        assert_eq!(
            ring.drain_and_reincarnate().unwrap_err(),
            ChannelError::ActiveLeasesRemaining { count: 1 }
        );
        let (lease, _) = ring.reaper.register_lease(key, Vec::new());
        assert_eq!(ring.abort_device_signal(lease), 1);
        ring.drain_and_reincarnate().unwrap();
    }

    #[test]
    fn first_bind_serializes_reclaim_and_reuse_of_the_mapped_header() {
        let catalog = crate::devices::Devices::discover(&[]).unwrap();
        let topo = catalog.topology();
        let cpu = topo
            .executors()
            .iter()
            .find(|d| d.backend() == seismic_topology::BackendName::Cpu)
            .unwrap();
        let device = catalog.open(cpu.id()).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let ring = RingInstance::new(2, test_abi(), Arc::new(DeviceReaper::new())).unwrap();
        let (lease, owner) = ring.signal_record(0, Vec::new()).unwrap();
        let ready = ring.publish_prefix(lease.key(), 4, false, true).unwrap();
        owner.mark_producer_drained();
        lease.retire();

        // Block migration at the second lock, with the first already held.
        // Reclaim removes the first lease and queues behind migration.
        let mapped = std::thread::scope(|scope| {
            let hold = ring.slots[1].control.lock().unwrap();
            let binder = scope.spawn(|| {
                ring.ensure_device_header_buffer_with_charges(&device, &charges)
                    .unwrap()
            });
            while ring.slots[0].control.try_lock().is_ok() {
                assert!(!binder.is_finished());
                std::thread::yield_now();
            }
            let reclaim = scope.spawn(|| ring.poll_reclaim());
            while ring.reaper.pending_for_ring(ring.instance_id()) != 0 {
                assert!(!reclaim.is_finished());
                std::thread::yield_now();
            }
            assert_eq!(ring.load_header(0).unwrap(), ready);
            let other = scope.spawn(|| ring.device_header_tensor(&device).unwrap());
            drop(hold);
            let mapped = binder.join().unwrap();
            assert!(Arc::ptr_eq(&mapped, &other.join().unwrap()));
            assert_eq!(reclaim.join().unwrap(), 1);
            mapped
        });

        // Reclaim must have cleared the authoritative word, even though the
        // frozen local copy is still nonzero. Reuse then sees the device write.
        assert_eq!(ring.slots[0].words.status.load(Ordering::Acquire), ready.0);
        assert_eq!(mapped.load_acquire_u64(0).unwrap(), 0);
        let (lease, _) = ring.reserve_device_signal(Vec::new()).unwrap();
        let key = lease.key();
        assert_eq!((key.physical_record, key.epoch), (0, 2));
        let signal = ChannelHeaderWord::try_pack(
            key.epoch, ChannelRecordState::InFlight, 0, false, false,
        ).unwrap();
        let request_offset = u64::from(ChannelAbi::REQUEST_WORD * CHANNEL_HEADER_BYTES);
        assert_eq!(mapped.load_acquire_u64(request_offset).unwrap(), 0);
        mapped.store_release_u64(request_offset, key.epoch).unwrap();
        assert_eq!(ring.load_header(0).unwrap(), signal);
        let terminal = ring.mark_terminal(key, ChannelRecordState::Cancelled).unwrap();
        assert_eq!(mapped.load_acquire_u64(0).unwrap(), terminal.0);
        assert_eq!(ring.complete_device_signal(lease), 1);
        assert_eq!(mapped.load_acquire_u64(0).unwrap(), 0);
        assert_eq!(mapped.load_acquire_u64(request_offset).unwrap(), 0);
    }

    #[test]
    fn concurrent_first_bind_header_migration_never_loses_signal_record() {
        let catalog = crate::devices::Devices::discover(&[]).expect("discover devices");
        let topo = catalog.topology();
        let cpu_info = topo
            .executors()
            .iter()
            .find(|d| d.backend() == seismic_topology::BackendName::Cpu)
            .expect("cpu device");
        let device = catalog
            .open(cpu_info.id())
            .expect("open CPU device");
        let charges = crate::memory::Charges::tally(&device);

        for _ in 0..32 {
            let reaper = Arc::new(DeviceReaper::new());
            let ring = RingHandle::new(4, test_abi(), reaper).unwrap();
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let r_mig = ring.clone();
            let d_mig = Arc::clone(&device);
            let c_mig = charges.clone();
            let b_mig = Arc::clone(&barrier);

            let t_mig = std::thread::spawn(move || {
                b_mig.wait();
                r_mig
                    .instance()
                    .ensure_device_header_buffer_with_charges(&d_mig, &c_mig)
                    .expect("concurrent header bind succeeds");
            });

            barrier.wait();
            let (lease, owner) = ring
                .instance()
                .signal_record(0, Vec::new())
                .expect("concurrent signal_record succeeds");
            let key = lease.key();
            t_mig.join().expect("migration thread finished");

            let hdr = ring
                .instance()
                .load_header(key.physical_record)
                .expect("load migrated header");
            assert_eq!(hdr.epoch(), key.epoch);
            assert_eq!(hdr.state(), Some(ChannelRecordState::InFlight));
            ring.instance()
                .publish_prefix(key, 1, false, true)
                .expect("publish_prefix after concurrent migration must succeed");
            assert_eq!(ring.instance().complete_device_signal(lease), 1);
            drop(owner);
        }
    }
}
