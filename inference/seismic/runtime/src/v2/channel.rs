//! Seismic v2 runtime `RingInstance` & `RingHandle` (Gate 0B Contract 3.3–3.4).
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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub use seismic_lang::v2::channel::{
    ChannelAbiV2, ChannelHeaderWord, ChannelPackError, ChannelPlaneAbi, ChannelRecordKey,
    ChannelRecordState, PeekStatus, CHANNEL_ABI_VERSION, CHANNEL_HEADER_ALIGN_BYTES,
    CHANNEL_HEADER_BYTES,
};

use super::reaper::{CompletionOwner, DeviceReaper, LeaseHandle};

static NEXT_RING_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

fn fresh_ring_instance_id() -> u64 {
    NEXT_RING_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

/// 64-byte cacheline-aligned atomic record header slot preventing false sharing
/// across independent `(ring_instance_id, physical_record, epoch)` lanes.
#[repr(align(64))]
struct AlignedHeaderSlot {
    header: AtomicU64,
    /// Per-slot mutex serializing `Free -> InFlight` claim + monotonic
    /// `next_epoch` allocation in `signal_record()` and epoch-verified reset to
    /// `Free` in `poll_reclaim()`, eliminating ABA and epoch-rewind races.
    signal_lock: Mutex<u64>,
}

impl AlignedHeaderSlot {
    fn new() -> Self {
        Self {
            header: AtomicU64::new(0),
            signal_lock: Mutex::new(1),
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
    EpochExhausted { ring_instance_id: u64, physical_record: u32 },
    EpochMismatch { expected: u64, actual: u64 },
    NonMonotonicPrefix { prev: u16, next: u16 },
    InvalidStateTransition { from: Option<ChannelRecordState>, to: ChannelRecordState },
    Pack(ChannelPackError),
    ActiveLeasesRemaining { count: usize },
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

/// Runtime instance of a multi-lane async v2 `Ring`.
pub struct RingInstance {
    ring_instance_id: u64,
    record_count: u32,
    abi: ChannelAbiV2,
    slots: Vec<AlignedHeaderSlot>,
    reaper: Arc<DeviceReaper>,
}

impl RingInstance {
    /// Construct a new `RingInstance` with a fresh `ring_instance_id`, validating
    /// `ChannelAbiV2` version and cacheline alignment invariants.
    pub fn new(
        record_count: u32,
        abi: ChannelAbiV2,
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
        })
    }

    pub fn instance_id(&self) -> u64 {
        self.ring_instance_id
    }

    pub fn record_count(&self) -> u32 {
        self.record_count
    }

    pub fn abi(&self) -> &ChannelAbiV2 {
        &self.abi
    }

    pub fn reaper(&self) -> &Arc<DeviceReaper> {
        &self.reaper
    }

    /// Read the current raw header word with `Acquire` ordering.
    pub fn load_header(&self, physical_record: u32) -> Result<ChannelHeaderWord, ChannelError> {
        let slot = self
            .slots
            .get(physical_record as usize)
            .ok_or(ChannelError::RecordOutOfRange {
                record: physical_record,
                record_count: self.record_count,
            })?;
        Ok(ChannelHeaderWord(slot.header.load(Ordering::Acquire)))
    }

    /// Reserve a `Free` physical record, allocate the next checked epoch
    /// (`1..=MAX_EPOCH`), transition `Free -> InFlight`, and register a
    /// [`CompletionOwner`] in the [`DeviceReaper`].
    pub fn signal_record(
        &self,
        physical_record: u32,
        pinned_allocations: Vec<Arc<dyn Any + Send + Sync>>,
    ) -> Result<(LeaseHandle, Arc<CompletionOwner>), ChannelError> {
        let slot = self
            .slots
            .get(physical_record as usize)
            .ok_or(ChannelError::RecordOutOfRange {
                record: physical_record,
                record_count: self.record_count,
            })?;

        let epoch = {
            let mut next_epoch = slot.signal_lock.lock().expect("ring slot signal lock");
            let epoch = *next_epoch;
            if epoch == 0 || epoch > ChannelHeaderWord::MAX_EPOCH {
                return Err(ChannelError::EpochExhausted {
                    ring_instance_id: self.ring_instance_id,
                    physical_record,
                });
            }

            let in_flight = ChannelHeaderWord::try_pack(
                epoch,
                ChannelRecordState::InFlight,
                0,
                false,
                false,
            )
            .map_err(ChannelError::Pack)?;

            // Atomically claim Free (0) -> InFlight(epoch) while holding `signal_lock`,
            // ensuring no concurrent thread can observe a stale epoch or rewind `next_epoch`.
            slot.header
                .compare_exchange(0, in_flight.0, Ordering::AcqRel, Ordering::Acquire)
                .map_err(|_| ChannelError::RecordBusy { physical_record })?;

            // Advance next_epoch monotonically (saturating at MAX_EPOCH + 1 so subsequent
            // calls hit EpochExhausted).
            *next_epoch = epoch.saturating_add(1);
            epoch
        };

        let key = ChannelRecordKey {
            ring_instance_id: self.ring_instance_id,
            physical_record,
            epoch,
        };
        Ok(self.reaper.register_lease(key, pinned_allocations))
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
        if key.ring_instance_id != self.ring_instance_id {
            return Err(ChannelError::RingInstanceMismatch {
                expected: self.ring_instance_id,
                actual: key.ring_instance_id,
            });
        }
        let slot = self
            .slots
            .get(key.physical_record as usize)
            .ok_or(ChannelError::RecordOutOfRange {
                record: key.physical_record,
                record_count: self.record_count,
            })?;

        let target_state = if complete {
            ChannelRecordState::Ready
        } else {
            ChannelRecordState::InFlight
        };
        let next_word =
            ChannelHeaderWord::try_pack(key.epoch, target_state, ready_items, followed, complete)
                .map_err(ChannelError::Pack)?;

        loop {
            let cur_raw = slot.header.load(Ordering::Acquire);
            let cur = ChannelHeaderWord(cur_raw);
            if cur.epoch() != key.epoch {
                return Err(ChannelError::EpochMismatch {
                    expected: key.epoch,
                    actual: cur.epoch(),
                });
            }
            match cur.state() {
                Some(ChannelRecordState::InFlight | ChannelRecordState::Ready) => {}
                other => {
                    return Err(ChannelError::InvalidStateTransition {
                        from: other,
                        to: target_state,
                    });
                }
            }
            if ready_items < cur.ready_items() {
                return Err(ChannelError::NonMonotonicPrefix {
                    prev: cur.ready_items(),
                    next: ready_items,
                });
            }
            if cur.is_complete() {
                return Err(ChannelError::InvalidStateTransition {
                    from: cur.state(),
                    to: target_state,
                });
            }
            if slot
                .header
                .compare_exchange_weak(cur_raw, next_word.0, Ordering::Release, Ordering::Acquire)
                .is_ok()
            {
                return Ok(next_word);
            }
        }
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
        if key.ring_instance_id != self.ring_instance_id {
            return Err(ChannelError::RingInstanceMismatch {
                expected: self.ring_instance_id,
                actual: key.ring_instance_id,
            });
        }
        let slot = self
            .slots
            .get(key.physical_record as usize)
            .ok_or(ChannelError::RecordOutOfRange {
                record: key.physical_record,
                record_count: self.record_count,
            })?;

        loop {
            let cur_raw = slot.header.load(Ordering::Acquire);
            let cur = ChannelHeaderWord(cur_raw);
            if cur.epoch() != key.epoch {
                return Err(ChannelError::EpochMismatch {
                    expected: key.epoch,
                    actual: cur.epoch(),
                });
            }
            match cur.state() {
                Some(ChannelRecordState::InFlight | ChannelRecordState::Ready) => {}
                other => {
                    return Err(ChannelError::InvalidStateTransition {
                        from: other,
                        to: terminal,
                    });
                }
            }
            let next_word = ChannelHeaderWord::try_pack(
                key.epoch,
                terminal,
                cur.ready_items(),
                cur.is_followed(),
                cur.is_complete(),
            )
            .map_err(ChannelError::Pack)?;
            if slot
                .header
                .compare_exchange_weak(cur_raw, next_word.0, Ordering::Release, Ordering::Acquire)
                .is_ok()
            {
                return Ok(next_word);
            }
        }
    }

    /// Non-blocking status observation (`Acquire` load) granting ZERO payload rights.
    pub fn peek(&self, key: ChannelRecordKey) -> PeekStatus {
        if key.ring_instance_id != self.ring_instance_id {
            return PeekStatus::Failed;
        }
        let Some(slot) = self.slots.get(key.physical_record as usize) else {
            return PeekStatus::Failed;
        };
        let word = ChannelHeaderWord(slot.header.load(Ordering::Acquire));
        if word.epoch() != key.epoch {
            return PeekStatus::Pending;
        }
        match word.state() {
            Some(ChannelRecordState::InFlight) => {
                let staged = word.ready_items();
                let followed = word.is_followed();
                if staged > 0 || followed {
                    PeekStatus::Answered { staged, followed }
                } else {
                    PeekStatus::Pending
                }
            }
            Some(ChannelRecordState::Ready | ChannelRecordState::ProducerRetired) => {
                PeekStatus::Answered {
                    staged: word.ready_items(),
                    followed: word.is_followed(),
                }
            }
            Some(
                ChannelRecordState::TimedOut
                | ChannelRecordState::Cancelled
                | ChannelRecordState::Faulted,
            ) => PeekStatus::Failed,
            Some(ChannelRecordState::Free) | None => PeekStatus::Pending,
        }
    }

    /// Poll completed `CompletionOwner`s belonging to THIS ring instance only and
    /// reset finished physical records back to `Free` with epoch verification.
    pub fn poll_reclaim(&self) -> usize {
        let reclaimed = self.reaper.poll_reclaim_for_ring(self.ring_instance_id);
        let mut count = 0usize;
        for key in reclaimed {
            debug_assert_eq!(key.ring_instance_id, self.ring_instance_id);
            if let Some(slot) = self.slots.get(key.physical_record as usize) {
                let _lock = slot.signal_lock.lock().expect("ring slot signal lock");
                loop {
                    let cur_raw = slot.header.load(Ordering::Acquire);
                    let cur = ChannelHeaderWord(cur_raw);
                    if cur.epoch() != key.epoch {
                        break;
                    }
                    if slot
                        .header
                        .compare_exchange_weak(cur_raw, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        count += 1;
                        break;
                    }
                }
            }
        }
        count
    }

    /// Drain all active leases on this ring instance and reincarnate with a fresh
    /// `ring_instance_id` starting at `epoch = 1`.
    pub fn drain_and_reincarnate(&self) -> Result<RingHandle, ChannelError> {
        self.poll_reclaim();
        let remaining = self.reaper.pending_for_ring(self.ring_instance_id);
        if remaining > 0 {
            return Err(ChannelError::ActiveLeasesRemaining { count: remaining });
        }
        let next = RingInstance::new(
            self.record_count,
            self.abi.clone(),
            Arc::clone(&self.reaper),
        )?;
        Ok(RingHandle {
            inner: Arc::new(next),
        })
    }

    #[cfg(test)]
    fn force_next_epoch_for_test(&self, physical_record: u32, epoch: u64) {
        *self.slots[physical_record as usize]
            .signal_lock
            .lock()
            .expect("ring slot signal lock") = epoch;
    }
}

/// Opaque, cloneable handle to a runtime-managed v2 `Ring`.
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
        abi: ChannelAbiV2,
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

    pub fn abi(&self) -> &ChannelAbiV2 {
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

    fn test_abi() -> ChannelAbiV2 {
        ChannelAbiV2 {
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
}
