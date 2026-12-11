//! Seismic v2 sealed bind-time certificates (`BufferCert`) and zero-host-sync
//! `ValidatedIndexCache` (Gate 0B Contract 3.2).
//!
//! # Soundness invariants
//! 1. **Sealed / non-forgeable:** `BufferCert` wraps a private `BufferCertInner`
//!    with `pub(crate)` constructors only. External callers cannot forge certs.
//! 2. **Full geometry + multi-input `write_gen` verification:** Verifies exact
//!    `ViewGeometryKey` (allocation, offset, len, repr, shape, strides) and every
//!    participating input's `write_gen`. Any mutable bind bumps `write_gen` and
//!    invalidates cached certs.
//! 3. **Pin handoff through final consumer read:** `PinnedCertGuard` pins every
//!    participating allocation's `write_gen` at bind/submit time and hands off
//!    ownership to `ExecutionHazardPin` with zero unpinned gap until the final
//!    consumer read completes.
//! 4. **Zero host sync + execution-level failure propagation:** `GpuProducerCertified`
//!    is published ONLY on `Ok` producer submission with a checked
//!    `WriteCoverageProof` (`FullDenseRange` or `FullInjectiveMap { domain_len }`)
//!    and `ProducerCompletion::DeviceEventWithStatus`. Dependent consumers attach
//!    an execution-level success dependency on that event without host sync on the
//!    happy path; queued producer failure propagates to reject dependent consumers.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use seismic_lang::ids::StableEntryId;
use sha2::{Digest, Sha256};

pub use seismic_lang::v2::contract::{BindObligation, ViewGeometryKey, WriteCoverageProof};

// ---------------------------------------------------------------------------
// Keys, Snapshots, and Execution-Level Producer Events
// ---------------------------------------------------------------------------

/// Cryptographic digest of a concrete bind obligation evaluated at live runtime
/// extents `(obligation_kind, resolved_bound, sentinel_or_ranges)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObligationKey(pub [u8; 32]);

/// Concrete, resolved runtime form of a [`BindObligation`] (all symbolic
/// `NatExpr` bounds evaluated against live call dimensions).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ResolvedObligation {
    IndexBounds {
        bound: u64,
        absent_sentinel: Option<u64>,
    },
    RangeBounds {
        bound: u64,
    },
    SegmentDisjoint {
        bound: u64,
    },
    UniqueIndex {
        bound: u64,
        ignore_absent_sentinel: Option<u64>,
    },
    IndexValueDisjoint {
        allow_same_index: bool,
    },
    BufferByteDisjoint {
        granule_bytes: u32,
    },
    ScalarPositive,
    SelectionCapacity {
        block_rows: u64,
        bitmap_bits: u64,
    },
    NicheEnumValid {
        valid_ranges: Vec<(u64, u64)>,
    },
}

impl ObligationKey {
    /// Deterministic SHA-256 digest of a resolved runtime obligation.
    pub fn from_resolved(resolved: &ResolvedObligation) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.v2.obligation_key.v1");
        match resolved {
            ResolvedObligation::IndexBounds {
                bound,
                absent_sentinel,
            } => {
                h.update([1u8]);
                h.update(bound.to_le_bytes());
                match absent_sentinel {
                    None => h.update([0u8]),
                    Some(s) => {
                        h.update([1u8]);
                        h.update(s.to_le_bytes());
                    }
                }
            }
            ResolvedObligation::RangeBounds { bound } => {
                h.update([2u8]);
                h.update(bound.to_le_bytes());
            }
            ResolvedObligation::SegmentDisjoint { bound } => {
                h.update([3u8]);
                h.update(bound.to_le_bytes());
            }
            ResolvedObligation::UniqueIndex {
                bound,
                ignore_absent_sentinel,
            } => {
                h.update([4u8]);
                h.update(bound.to_le_bytes());
                match ignore_absent_sentinel {
                    None => h.update([0u8]),
                    Some(s) => {
                        h.update([1u8]);
                        h.update(s.to_le_bytes());
                    }
                }
            }
            ResolvedObligation::IndexValueDisjoint { allow_same_index } => {
                h.update([5u8, u8::from(*allow_same_index)]);
            }
            ResolvedObligation::BufferByteDisjoint { granule_bytes } => {
                h.update([6u8]);
                h.update(granule_bytes.to_le_bytes());
            }
            ResolvedObligation::ScalarPositive => {
                h.update([7u8]);
            }
            ResolvedObligation::SelectionCapacity {
                block_rows,
                bitmap_bits,
            } => {
                h.update([8u8]);
                h.update(block_rows.to_le_bytes());
                h.update(bitmap_bits.to_le_bytes());
            }
            ResolvedObligation::NicheEnumValid { valid_ranges } => {
                h.update([9u8]);
                h.update((valid_ranges.len() as u64).to_le_bytes());
                for (lo, hi) in valid_ranges {
                    h.update(lo.to_le_bytes());
                    h.update(hi.to_le_bytes());
                }
            }
        }
        Self(h.finalize().into())
    }
}

/// Snapshot of one participating input buffer's geometry and `write_gen` for
/// single- or multi-input relational obligations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InputGenSnapshot {
    pub geometry: ViewGeometryKey,
    pub write_gen: u64,
}

/// Device execution timeline coordinate for ordering a consumer after a GPU producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueueSeq {
    pub queue_id: u64,
    pub submit_seq: u64,
}

/// Execution-level producer completion & failure-propagation handle.
/// Zero host synchronization on the happy path; queued producer failure propagates
/// along the device execution timeline to abort dependent consumers cleanly before
/// they read uncertified data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProducerCompletion {
    /// Device-timeline completion event carrying execution-level status for
    /// dependent consumers.
    DeviceEventWithStatus {
        seq: QueueSeq,
        status_event_id: u64,
    },
}

/// Non-blocking status of a queued producer's device event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProducerEventStatus {
    /// Producer is queued/in-flight on the device timeline (happy path: zero host sync!).
    Pending,
    /// Producer completed successfully on the device timeline.
    Completed,
    /// Producer failed/faulted/cancelled; dependent consumers MUST abort.
    Failed(String),
}

/// Typed host-readable data required to discharge a [`ResolvedObligation`] on a
/// [`ValidatedIndexCache`] cache miss.
///
/// Replaces arbitrary validation closures so external callers can never mint a
/// forged [`BufferCert`] via `|| Ok(())`.
#[derive(Clone, Copy, Debug)]
pub enum HostObligationData<'a> {
    /// Single-buffer index or niche-enum values (`IndexBounds`, `UniqueIndex`, `NicheEnumValid`).
    Indices(&'a [u64]),
    /// Single-buffer `(start, end)` range pairs (`RangeBounds`, `SegmentDisjoint`).
    Ranges(&'a [(u64, u64)]),
    /// Pair of index buffers (`IndexValueDisjoint`).
    IndexPair { lhs: &'a [u64], rhs: &'a [u64] },
    /// Two buffer geometries taken directly from `inputs[0]` and `inputs[1]` (`BufferByteDisjoint`).
    BufferGeometryPair,
    /// Scalar parameter value (`ScalarPositive`).
    Scalar(u64),
    /// Per-row summed span lengths (`SelectionCapacity`).
    SelectionRowTotals(&'a [u64]),
}

/// Dispatch host-side validation over the real [`ResolvedObligation`] and bound
/// [`HostObligationData`] with zero bypass closures.
fn validate_host_obligation(
    inputs: &[InputGenSnapshot],
    obligation: &ResolvedObligation,
    data: HostObligationData<'_>,
) -> Result<(), CertValidationError> {
    match (obligation, data) {
        (
            ResolvedObligation::IndexBounds {
                bound,
                absent_sentinel,
            },
            HostObligationData::Indices(values),
        ) if inputs.len() == 1 => validate_index_bounds(values, *bound, *absent_sentinel),
        (ResolvedObligation::RangeBounds { bound }, HostObligationData::Ranges(ranges))
            if inputs.len() == 1 =>
        {
            validate_range_bounds(ranges, *bound)
        }
        (ResolvedObligation::SegmentDisjoint { bound }, HostObligationData::Ranges(ranges))
            if inputs.len() == 1 =>
        {
            validate_segment_disjoint(ranges, *bound)
        }
        (
            ResolvedObligation::UniqueIndex {
                bound,
                ignore_absent_sentinel,
            },
            HostObligationData::Indices(values),
        ) if inputs.len() == 1 => {
            validate_unique_index(values, *bound, *ignore_absent_sentinel)
        }
        (
            ResolvedObligation::IndexValueDisjoint { allow_same_index },
            HostObligationData::IndexPair { lhs, rhs },
        ) if inputs.len() == 2 => validate_index_value_disjoint(lhs, rhs, *allow_same_index),
        (
            ResolvedObligation::BufferByteDisjoint { granule_bytes },
            HostObligationData::BufferGeometryPair,
        ) if inputs.len() == 2 => {
            validate_buffer_byte_disjoint(&inputs[0].geometry, &inputs[1].geometry, *granule_bytes)
        }
        (ResolvedObligation::ScalarPositive, HostObligationData::Scalar(value)) => {
            validate_scalar_positive(value)
        }
        (
            ResolvedObligation::SelectionCapacity {
                block_rows,
                bitmap_bits,
            },
            HostObligationData::SelectionRowTotals(row_span_totals),
        ) if !inputs.is_empty() => {
            validate_selection_capacity(row_span_totals, *block_rows, *bitmap_bits)
        }
        (
            ResolvedObligation::NicheEnumValid { valid_ranges },
            HostObligationData::Indices(values),
        ) if inputs.len() == 1 => validate_niche_enum_valid(values, valid_ranges),
        _ => Err(CertValidationError::ObligationDataMismatch {
            expected_inputs: match obligation {
                ResolvedObligation::IndexBounds { .. }
                | ResolvedObligation::RangeBounds { .. }
                | ResolvedObligation::SegmentDisjoint { .. }
                | ResolvedObligation::UniqueIndex { .. }
                | ResolvedObligation::NicheEnumValid { .. } => 1,
                ResolvedObligation::IndexValueDisjoint { .. }
                | ResolvedObligation::BufferByteDisjoint { .. } => 2,
                ResolvedObligation::ScalarPositive => 0,
                ResolvedObligation::SelectionCapacity { .. } => 1,
            },
            actual_inputs: inputs.len(),
        }),
    }
}

/// Device-timeline registry tracking queued producer events and propagating
/// execution-level failures to dependent consumers without host sync on the happy path.
#[derive(Default)]
pub struct ExecutionStatusRegistry {
    next_event_id: AtomicU64,
    events: Mutex<HashMap<u64, ProducerEventRecord>>,
}

struct ProducerEventRecord {
    seq: QueueSeq,
    status: ProducerEventStatus,
    dependents: Vec<QueueSeq>,
}

impl ExecutionStatusRegistry {
    pub fn new() -> Self {
        Self {
            next_event_id: AtomicU64::new(1),
            events: Mutex::new(HashMap::new()),
        }
    }

    /// Allocate a new queued `DeviceEventWithStatus` in `Pending` state (zero host sync).
    pub(crate) fn create_pending_event(&self, seq: QueueSeq) -> ProducerCompletion {
        let status_event_id = self.next_event_id.fetch_add(1, Ordering::Relaxed);
        let mut map = self.events.lock().expect("execution status registry lock");
        map.insert(
            status_event_id,
            ProducerEventRecord {
                seq,
                status: ProducerEventStatus::Pending,
                dependents: Vec::new(),
            },
        );
        ProducerCompletion::DeviceEventWithStatus {
            seq,
            status_event_id,
        }
    }

    /// Mark a producer event completed on the device timeline.
    /// Only transitions `Pending -> Completed`; terminal states are immutable.
    pub(crate) fn mark_completed(&self, completion: ProducerCompletion) {
        let ProducerCompletion::DeviceEventWithStatus {
            seq,
            status_event_id,
        } = completion;
        let mut map = self.events.lock().expect("execution status registry lock");
        if let Some(rec) = map.get_mut(&status_event_id) {
            if rec.seq == seq && matches!(rec.status, ProducerEventStatus::Pending) {
                rec.status = ProducerEventStatus::Completed;
            }
        }
    }

    /// Record an execution failure on a producer event; immediately propagates to
    /// reject any current or future dependent consumer.
    /// Only transitions `Pending -> Failed`; never overwrites `Completed`.
    pub(crate) fn mark_failed(&self, completion: ProducerCompletion, reason: impl Into<String>) {
        let ProducerCompletion::DeviceEventWithStatus {
            seq,
            status_event_id,
        } = completion;
        let mut map = self.events.lock().expect("execution status registry lock");
        if let Some(rec) = map.get_mut(&status_event_id) {
            if rec.seq == seq && matches!(rec.status, ProducerEventStatus::Pending) {
                rec.status = ProducerEventStatus::Failed(reason.into());
            }
        }
    }

    /// Non-blocking status query (never waits for the device).
    pub fn status(&self, completion: ProducerCompletion) -> Option<ProducerEventStatus> {
        let ProducerCompletion::DeviceEventWithStatus {
            status_event_id, ..
        } = completion;
        let map = self.events.lock().expect("execution status registry lock");
        map.get(&status_event_id).map(|rec| rec.status.clone())
    }

    /// Establish an execution-level success dependency for `consumer_seq` on
    /// `completion` without host synchronization.
    ///
    /// Returns `Ok(())` when `completion` is `Pending` (queued dependency recorded)
    /// or `Completed`, and `Err(CertError::ProducerFailed { .. })` when the producer
    /// event has failed (or is unknown).
    pub fn attach_consumer_dependency(
        &self,
        completion: ProducerCompletion,
        consumer_seq: QueueSeq,
    ) -> Result<(), CertError> {
        let ProducerCompletion::DeviceEventWithStatus {
            seq,
            status_event_id,
        } = completion;
        let mut map = self.events.lock().expect("execution status registry lock");
        let Some(rec) = map.get_mut(&status_event_id) else {
            return Err(CertError::UnknownProducerEvent { status_event_id });
        };
        if rec.seq != seq {
            return Err(CertError::UnknownProducerEvent { status_event_id });
        }
        match &rec.status {
            ProducerEventStatus::Pending | ProducerEventStatus::Completed => {
                rec.dependents.push(consumer_seq);
                Ok(())
            }
            ProducerEventStatus::Failed(reason) => Err(CertError::ProducerFailed {
                status_event_id,
                reason: reason.clone(),
            }),
        }
    }

    /// Check whether a previously-attached consumer is still permitted to execute
    /// (returns `false` if the producer event faulted after submission).
    pub fn is_dependency_healthy(&self, completion: ProducerCompletion) -> bool {
        let ProducerCompletion::DeviceEventWithStatus {
            seq,
            status_event_id,
        } = completion;
        let map = self.events.lock().expect("execution status registry lock");
        matches!(
            map.get(&status_event_id),
            Some(rec)
                if rec.seq == seq
                    && matches!(
                        rec.status,
                        ProducerEventStatus::Pending | ProducerEventStatus::Completed
                    )
        )
    }
}

// ---------------------------------------------------------------------------
// Sealed BufferCert
// ---------------------------------------------------------------------------

/// Compute the total logical element count of a [`ViewGeometryKey`], checking
/// for overflow.
pub fn logical_element_count(geometry: &ViewGeometryKey) -> Option<u64> {
    let mut total: u64 = 1;
    for &dim in &geometry.shape {
        total = total.checked_mul(u64::try_from(dim).ok()?)?;
    }
    Some(total)
}

/// Verify that `coverage` proves every logical element of `geometry` was written.
pub fn verify_write_coverage(
    geometry: &ViewGeometryKey,
    coverage: WriteCoverageProof,
) -> Result<(), CertError> {
    match coverage {
        WriteCoverageProof::FullDenseRange => Ok(()),
        WriteCoverageProof::FullInjectiveMap { domain_len } => {
            let expected =
                logical_element_count(geometry).ok_or(CertError::GeometryExtentOverflow)?;
            if domain_len == expected {
                Ok(())
            } else {
                Err(CertError::IncompleteWriteCoverage {
                    domain_len,
                    expected_len: expected,
                })
            }
        }
    }
}

/// **SEALED** runtime proof that one or more bound tensor views satisfy an
/// obligation at their exact `(ViewGeometryKey, write_gen)` snapshot.
///
/// The inner enum is private and all constructors are `pub(crate)`, making it
/// impossible for code outside `seismic-runtime` to forge a certificate.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufferCert {
    inner: BufferCertInner,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum BufferCertInner {
    HostValidated {
        inputs: Vec<InputGenSnapshot>,
        obligation_key: ObligationKey,
        obligation: ResolvedObligation,
    },
    GpuProducerCertified {
        producer_entry: StableEntryId,
        producer_completion: ProducerCompletion,
        coverage: WriteCoverageProof,
        input: InputGenSnapshot,
        obligation_key: ObligationKey,
        obligation: ResolvedObligation,
    },
}

impl BufferCert {
    pub(crate) fn new_host_validated(
        inputs: Vec<InputGenSnapshot>,
        obligation_key: ObligationKey,
        obligation: ResolvedObligation,
    ) -> Self {
        Self {
            inner: BufferCertInner::HostValidated {
                inputs,
                obligation_key,
                obligation,
            },
        }
    }

    pub(crate) fn new_gpu_producer_certified(
        producer_entry: StableEntryId,
        producer_completion: ProducerCompletion,
        coverage: WriteCoverageProof,
        input: InputGenSnapshot,
        obligation_key: ObligationKey,
        obligation: ResolvedObligation,
    ) -> Result<Self, CertError> {
        verify_write_coverage(&input.geometry, coverage)?;
        Ok(Self {
            inner: BufferCertInner::GpuProducerCertified {
                producer_entry,
                producer_completion,
                coverage,
                input,
                obligation_key,
                obligation,
            },
        })
    }

    /// Resolved obligation key certified by this proof.
    pub fn obligation_key(&self) -> ObligationKey {
        match &self.inner {
            BufferCertInner::HostValidated { obligation_key, .. }
            | BufferCertInner::GpuProducerCertified { obligation_key, .. } => *obligation_key,
        }
    }

    /// Resolved obligation description certified by this proof.
    pub fn obligation(&self) -> &ResolvedObligation {
        match &self.inner {
            BufferCertInner::HostValidated { obligation, .. }
            | BufferCertInner::GpuProducerCertified { obligation, .. } => obligation,
        }
    }

    /// True if this certificate was stamped by a GPU producer (zero host sync).
    pub fn is_gpu_producer_certified(&self) -> bool {
        matches!(self.inner, BufferCertInner::GpuProducerCertified { .. })
    }

    /// Producer completion event if this is a GPU-producer certificate.
    pub fn producer_completion(&self) -> Option<ProducerCompletion> {
        match &self.inner {
            BufferCertInner::GpuProducerCertified {
                producer_completion,
                ..
            } => Some(*producer_completion),
            BufferCertInner::HostValidated { .. } => None,
        }
    }

    /// Participating input snapshots verified by this certificate.
    pub fn inputs(&self) -> &[InputGenSnapshot] {
        match &self.inner {
            BufferCertInner::HostValidated { inputs, .. } => inputs.as_slice(),
            BufferCertInner::GpuProducerCertified { input, .. } => std::slice::from_ref(input),
        }
    }

    /// Primary view geometry verified by this certificate (first participating input).
    pub fn primary_geometry(&self) -> Option<&ViewGeometryKey> {
        self.inputs().first().map(|s| &s.geometry)
    }

    /// O(1) validity check against live pinned `(ViewGeometryKey, write_gen)`
    /// snapshots, checked `WriteCoverageProof`, and execution-level success
    /// dependency on `ProducerCompletion::DeviceEventWithStatus`.
    pub fn is_valid_for(
        &self,
        live_inputs: &[InputGenSnapshot],
        required: ObligationKey,
        consumer_depends_on_success: impl Fn(ProducerCompletion) -> bool,
    ) -> bool {
        match &self.inner {
            BufferCertInner::HostValidated {
                inputs,
                obligation_key,
                ..
            } => *obligation_key == required && inputs.as_slice() == live_inputs,
            BufferCertInner::GpuProducerCertified {
                producer_completion,
                coverage,
                input,
                obligation_key,
                ..
            } => {
                *obligation_key == required
                    && live_inputs.len() == 1
                    && &live_inputs[0] == input
                    && verify_write_coverage(&input.geometry, *coverage).is_ok()
                    && consumer_depends_on_success(*producer_completion)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// WriteGenTracker, PinnedCertGuard, and ExecutionHazardPin
// ---------------------------------------------------------------------------

struct AllocationGenState {
    write_gen: u64,
    active_pins: usize,
}

struct WriteGenState {
    /// Strictly monotonic global generation counter (starts at 1; never resets to 0
    /// on eviction, preventing stale-certificate resurrection on allocation ID reuse).
    next_gen: u64,
    allocations: HashMap<u64, AllocationGenState>,
}

impl Default for WriteGenState {
    fn default() -> Self {
        Self {
            next_gen: 1,
            allocations: HashMap::new(),
        }
    }
}

impl WriteGenState {
    fn alloc_fresh_gen(&mut self) -> u64 {
        let g = self.next_gen;
        self.next_gen = g.checked_add(1).expect("write_gen overflow");
        g
    }

    fn bump_locked(&mut self, allocation_id: u64) -> Result<u64, CertError> {
        if let Some(existing) = self.allocations.get(&allocation_id) {
            if existing.active_pins > 0 {
                return Err(CertError::AllocationPinned {
                    allocation_id,
                    active_pins: existing.active_pins,
                });
            }
        }
        let next = self.alloc_fresh_gen();
        self.allocations.insert(
            allocation_id,
            AllocationGenState {
                write_gen: next,
                active_pins: 0,
            },
        );
        Ok(next)
    }
}

#[derive(Default)]
struct WriteGenTable {
    state: Mutex<WriteGenState>,
}

impl WriteGenTable {
    fn current_gen(&self, allocation_id: u64) -> u64 {
        let mut state = self.state.lock().expect("write_gen table lock");
        if let Some(existing) = state.allocations.get(&allocation_id) {
            return existing.write_gen;
        }
        let fresh = state.alloc_fresh_gen();
        state.allocations.insert(
            allocation_id,
            AllocationGenState {
                write_gen: fresh,
                active_pins: 0,
            },
        );
        fresh
    }

    fn active_pins(&self, allocation_id: u64) -> usize {
        let state = self.state.lock().expect("write_gen table lock");
        state
            .allocations
            .get(&allocation_id)
            .map_or(0, |s| s.active_pins)
    }

    fn pin_snapshots(
        self: &Arc<Self>,
        inputs: &[InputGenSnapshot],
    ) -> Result<PinnedCertGuard, CertError> {
        let mut state = self.state.lock().expect("write_gen table lock");
        // Verify every input's write_gen matches the live allocation generation
        // atomically under the lock before incrementing any pin counts.
        // Evicted or never-registered allocations report `state.next_gen` (strictly
        // greater than any issued gen), rejecting stale or zero-initialized snapshots.
        for snap in inputs {
            let live_gen = state
                .allocations
                .get(&snap.geometry.allocation_id)
                .map_or(state.next_gen, |s| s.write_gen);
            if live_gen != snap.write_gen {
                return Err(CertError::StaleWriteGen {
                    allocation_id: snap.geometry.allocation_id,
                    expected: snap.write_gen,
                    actual: live_gen,
                });
            }
        }
        let mut pinned_ids = Vec::with_capacity(inputs.len());
        for snap in inputs {
            let entry = state
                .allocations
                .get_mut(&snap.geometry.allocation_id)
                .expect("verified live allocation must exist");
            entry.active_pins += 1;
            pinned_ids.push((snap.geometry.allocation_id, entry.write_gen));
        }
        Ok(PinnedCertGuard {
            table: Arc::clone(self),
            pinned: pinned_ids,
        })
    }

    fn release_pins(&self, pinned: &[(u64, u64)]) {
        let mut state = self.state.lock().expect("write_gen table lock");
        for &(alloc_id, _) in pinned {
            if let Some(entry) = state.allocations.get_mut(&alloc_id) {
                entry.active_pins = entry
                    .active_pins
                    .checked_sub(1)
                    .expect("pinned count underflow");
            }
        }
    }
}

/// RAII generation pin held from bind-time validation through kernel submission.
///
/// Call [`Self::handoff_to_execution_hazard`] on submission to transfer the pins
/// atomically (with zero unpinned window) to [`ExecutionHazardPin`], which keeps
/// the buffers pinned through the final consumer read.
pub struct PinnedCertGuard {
    table: Arc<WriteGenTable>,
    pinned: Vec<(u64, u64)>,
}

impl PinnedCertGuard {
    /// Pinned `(allocation_id, write_gen)` pairs.
    pub fn pinned_generations(&self) -> &[(u64, u64)] {
        &self.pinned
    }

    /// Hand off all active generation pins to the device execution-hazard tracker
    /// without releasing them in between.
    pub fn handoff_to_execution_hazard(mut self) -> ExecutionHazardPin {
        let pinned = std::mem::take(&mut self.pinned);
        ExecutionHazardPin {
            table: Arc::clone(&self.table),
            pinned,
        }
    }
}

impl Drop for PinnedCertGuard {
    fn drop(&mut self) {
        if !self.pinned.is_empty() {
            self.table.release_pins(&self.pinned);
        }
    }
}

/// Execution-hazard pin holding generation locks from submission until the final
/// consumer read completes on the device.
pub struct ExecutionHazardPin {
    table: Arc<WriteGenTable>,
    pinned: Vec<(u64, u64)>,
}

impl ExecutionHazardPin {
    pub fn pinned_generations(&self) -> &[(u64, u64)] {
        &self.pinned
    }
}

impl Drop for ExecutionHazardPin {
    fn drop(&mut self) {
        if !self.pinned.is_empty() {
            self.table.release_pins(&self.pinned);
        }
    }
}

// ---------------------------------------------------------------------------
// ValidatedIndexCache
// ---------------------------------------------------------------------------

type CacheKey = (Vec<InputGenSnapshot>, ObligationKey);

/// Device-scoped cache of discharged host-buffer and GPU-producer certificates.
///
/// - Host-written index/range/enum buffers are validated ONCE per
///   `(ViewGeometryKey, write_gen, ObligationKey)`.
/// - Any mutable bind calls [`Self::bump_write_gen`], incrementing `write_gen`
///   and invalidating all cached certs for that allocation.
/// - GPU-written index buffers never trigger host readback; they carry sealed
///   `GpuProducerCertified` certs stamped ONLY on `Ok` submission with checked
///   `WriteCoverageProof` and `ProducerCompletion::DeviceEventWithStatus`.
pub struct ValidatedIndexCache {
    write_gens: Arc<WriteGenTable>,
    entries: Mutex<HashMap<CacheKey, BufferCert>>,
    status_registry: Arc<ExecutionStatusRegistry>,
}

impl fmt::Debug for ValidatedIndexCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValidatedIndexCache")
            .field("cached_entries", &self.len())
            .finish()
    }
}

impl Default for ValidatedIndexCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ValidatedIndexCache {
    pub fn new() -> Self {
        Self {
            write_gens: Arc::new(WriteGenTable::default()),
            entries: Mutex::new(HashMap::new()),
            status_registry: Arc::new(ExecutionStatusRegistry::new()),
        }
    }

    pub fn with_status_registry(status_registry: Arc<ExecutionStatusRegistry>) -> Self {
        Self {
            write_gens: Arc::new(WriteGenTable::default()),
            entries: Mutex::new(HashMap::new()),
            status_registry,
        }
    }

    pub fn status_registry(&self) -> &Arc<ExecutionStatusRegistry> {
        &self.status_registry
    }

    /// Current `write_gen` for `allocation_id`.
    pub fn current_write_gen(&self, allocation_id: u64) -> u64 {
        self.write_gens.current_gen(allocation_id)
    }

    /// Active pin count for `allocation_id`.
    pub fn active_pins(&self, allocation_id: u64) -> usize {
        self.write_gens.active_pins(allocation_id)
    }

    /// Bump `write_gen` on a mutable bind (or host write), invalidating all
    /// cached certificates referencing `allocation_id`.
    ///
    /// Fails with [`CertError::AllocationPinned`] if any consumer currently holds
    /// a [`PinnedCertGuard`] or [`ExecutionHazardPin`] on `allocation_id`.
    pub fn bump_write_gen(&self, allocation_id: u64) -> Result<u64, CertError> {
        let mut state = self.write_gens.state.lock().expect("write_gen table lock");
        let next_gen = state.bump_locked(allocation_id)?;
        let mut entries = self.entries.lock().expect("validated index cache lock");
        entries.retain(|(inputs, _), _| {
            !inputs
                .iter()
                .any(|s| s.geometry.allocation_id == allocation_id)
        });
        Ok(next_gen)
    }

    /// Pin all participating allocations' `write_gen`s and look up an existing
    /// `HostValidated` or coverage-proven, execution-dependent
    /// `GpuProducerCertified` certificate.
    pub fn pin_and_lookup(
        &self,
        inputs: &[InputGenSnapshot],
        obligation: ObligationKey,
        consumer_depends_on_success: impl Fn(ProducerCompletion) -> bool,
    ) -> Result<Option<(BufferCert, PinnedCertGuard)>, CertError> {
        let guard = self.write_gens.pin_snapshots(inputs)?;
        let key = (inputs.to_vec(), obligation);
        let entries = self.entries.lock().expect("validated index cache lock");
        let Some(cert) = entries.get(&key) else {
            return Ok(None);
        };
        if cert.is_valid_for(inputs, obligation, consumer_depends_on_success) {
            Ok(Some((cert.clone(), guard)))
        } else {
            Ok(None)
        }
    }

    /// Validate a host-written buffer (or multi-input relation) on cache miss,
    /// caching the sealed `HostValidated` certificate for subsequent O(1) hits.
    ///
    /// Dispatches internally over [`ResolvedObligation`] + [`HostObligationData`]
    /// so external callers can never supply a bypass closure. Never returns a
    /// `Pending` or `Failed` GPU-producer certificate as a host cache hit.
    ///
    /// Returns `(cert, guard, was_cache_hit)`.
    pub fn validate_or_lookup_host(
        &self,
        inputs: &[InputGenSnapshot],
        obligation: ResolvedObligation,
        data: HostObligationData<'_>,
    ) -> Result<(BufferCert, PinnedCertGuard, bool), CertError> {
        let obligation_key = ObligationKey::from_resolved(&obligation);
        let guard = self.write_gens.pin_snapshots(inputs)?;
        let key = (inputs.to_vec(), obligation_key);
        {
            let entries = self.entries.lock().expect("validated index cache lock");
            if let Some(existing) = entries.get(&key) {
                // Only HostValidated or Completed GPU certs are valid without attaching
                // a device-timeline consumer dependency. Pending/Failed GPU certs MUST
                // NEVER be returned as valid hits.
                if existing.is_valid_for(inputs, obligation_key, |completion| {
                    matches!(
                        self.status_registry.status(completion),
                        Some(ProducerEventStatus::Completed)
                    )
                }) {
                    return Ok((existing.clone(), guard, true));
                }
            }
        }
        // Cache miss: run internal obligation validator while generation pins are held.
        validate_host_obligation(inputs, &obligation, data).map_err(CertError::Validation)?;
        let cert = BufferCert::new_host_validated(inputs.to_vec(), obligation_key, obligation);
        self.insert_host_validated(cert.clone());
        Ok((cert, guard, false))
    }

    /// Record a freshly validated host buffer certificate (sealed `pub(crate)`).
    pub(crate) fn insert_host_validated(&self, cert: BufferCert) {
        let key = (cert.inputs().to_vec(), cert.obligation_key());
        let mut entries = self.entries.lock().expect("validated index cache lock");
        entries.insert(key, cert);
    }

    /// Stamp a view certified by a GPU producer ONLY on an `Ok` submission path
    /// with a checked [`WriteCoverageProof`] and [`ProducerCompletion`],
    /// atomically bumping `write_gen` for the produced allocation and invalidating
    /// prior cached certs.
    ///
    /// On `Err(err)`, marks `producer_completion` failed in the status registry
    /// and publishes NO certificate.
    pub(crate) fn record_gpu_producer_submission<E: fmt::Display>(
        &self,
        submission_result: Result<(), E>,
        producer_entry: StableEntryId,
        producer_completion: ProducerCompletion,
        coverage: WriteCoverageProof,
        geometry: ViewGeometryKey,
        obligation: ResolvedObligation,
    ) -> Result<BufferCert, CertError> {
        if let Err(err) = submission_result {
            let reason = err.to_string();
            self.status_registry
                .mark_failed(producer_completion, reason.clone());
            let ProducerCompletion::DeviceEventWithStatus {
                status_event_id, ..
            } = producer_completion;
            return Err(CertError::ProducerFailed {
                status_event_id,
                reason,
            });
        }
        if !self
            .status_registry
            .is_dependency_healthy(producer_completion)
        {
            let ProducerCompletion::DeviceEventWithStatus {
                status_event_id, ..
            } = producer_completion;
            return Err(CertError::ProducerFailed {
                status_event_id,
                reason: "producer completion event already failed or unknown".to_owned(),
            });
        }
        verify_write_coverage(&geometry, coverage)?;
        let obligation_key = ObligationKey::from_resolved(&obligation);
        let alloc_id = geometry.allocation_id;
        // Atomically bump write_gen, invalidate prior certs for `alloc_id`, and
        // stamp the new GPU-producer cert under consistent lock order (`write_gens` -> `entries`).
        let mut state = self.write_gens.state.lock().expect("write_gen table lock");
        let new_gen = state.bump_locked(alloc_id)?;
        let stamped_input = InputGenSnapshot {
            geometry,
            write_gen: new_gen,
        };
        let cert = BufferCert::new_gpu_producer_certified(
            producer_entry,
            producer_completion,
            coverage,
            stamped_input,
            obligation_key,
            obligation,
        )?;
        let mut entries = self.entries.lock().expect("validated index cache lock");
        entries.retain(|(inputs, _), _| {
            !inputs.iter().any(|s| s.geometry.allocation_id == alloc_id)
        });
        entries.insert((cert.inputs().to_vec(), cert.obligation_key()), cert.clone());
        Ok(cert)
    }

    /// Stamp a view certified by a GPU producer (sealed `pub(crate)`).
    #[allow(dead_code)]
    pub(crate) fn stamp_gpu_producer(&self, cert: BufferCert) {
        let key = (cert.inputs().to_vec(), cert.obligation_key());
        let mut entries = self.entries.lock().expect("validated index cache lock");
        entries.insert(key, cert);
    }

    /// Verify a caller-supplied (or cached) `BufferCert` for a dependent consumer
    /// at `consumer_seq`, pinning the input generations and attaching an
    /// execution-level dependency on `DeviceEventWithStatus` (zero host sync on
    /// the happy path; rejects immediately if the producer event failed).
    pub fn bind_consumer_cert(
        &self,
        cert: &BufferCert,
        live_inputs: &[InputGenSnapshot],
        required: ObligationKey,
        consumer_seq: QueueSeq,
    ) -> Result<PinnedCertGuard, CertError> {
        let guard = self.write_gens.pin_snapshots(live_inputs)?;
        if let Some(completion) = cert.producer_completion() {
            self.status_registry
                .attach_consumer_dependency(completion, consumer_seq)?;
        }
        let valid = cert.is_valid_for(live_inputs, required, |completion| {
            self.status_registry.is_dependency_healthy(completion)
        });
        if !valid {
            return Err(CertError::CertificateMismatch);
        }
        Ok(guard)
    }

    /// Evict all cached entries referencing a freed `allocation_id`.
    ///
    /// Fails with [`CertError::AllocationPinned`] if any consumer currently holds
    /// a [`PinnedCertGuard`] or [`ExecutionHazardPin`] on `allocation_id`.
    /// Because `write_gen` is globally monotonic, reusing `allocation_id` later
    /// assigns a strictly newer generation and can NEVER resurrect stale certs.
    pub fn evict_allocation(&self, allocation_id: u64) -> Result<(), CertError> {
        let mut state = self.write_gens.state.lock().expect("write_gen table lock");
        if let Some(existing) = state.allocations.get(&allocation_id) {
            if existing.active_pins > 0 {
                return Err(CertError::AllocationPinned {
                    allocation_id,
                    active_pins: existing.active_pins,
                });
            }
        }
        state.allocations.remove(&allocation_id);
        let mut entries = self.entries.lock().expect("validated index cache lock");
        entries.retain(|(inputs, _), _| {
            !inputs
                .iter()
                .any(|s| s.geometry.allocation_id == allocation_id)
        });
        Ok(())
    }

    /// Number of currently cached certificates.
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .expect("validated index cache lock")
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---------------------------------------------------------------------------
// Host-Side Validators (BindObligation Discharge)
// ---------------------------------------------------------------------------

/// Failure returned when a host-side bind obligation validator rejects input data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertValidationError {
    IndexOutOfBounds {
        index: usize,
        value: u64,
        bound: u64,
    },
    RangeOutOfBounds {
        index: usize,
        start: u64,
        end: u64,
        bound: u64,
    },
    DuplicateIndex {
        first_index: usize,
        second_index: usize,
        value: u64,
    },
    NonInjectiveFollowingBank {
        first_index: usize,
        second_index: usize,
        value: u64,
    },
    IndexValueCollision {
        lhs_index: usize,
        rhs_index: usize,
        value: u64,
    },
    SegmentOverlap {
        first: (u64, u64),
        second: (u64, u64),
    },
    InvalidNicheEnum {
        index: usize,
        value: u64,
    },
    NonPositiveScalar {
        value: u64,
    },
    SelectionCapacityExceeded {
        row: usize,
        required_bits: u64,
        bitmap_bits: u64,
    },
    BufferByteOverlap {
        allocation_id: u64,
    },
    InvalidGranuleBytes {
        granule_bytes: u32,
    },
    ByteRangeOverflow {
        allocation_id: u64,
    },
    ObligationDataMismatch {
        expected_inputs: usize,
        actual_inputs: usize,
    },
}

impl fmt::Display for CertValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexOutOfBounds {
                index,
                value,
                bound,
            } => write!(f, "index[{index}] = {value} out of bounds (bound {bound})"),
            Self::RangeOutOfBounds {
                index,
                start,
                end,
                bound,
            } => write!(
                f,
                "range[{index}] = ({start}, {end}) violates 0 <= start <= end <= {bound}"
            ),
            Self::DuplicateIndex {
                first_index,
                second_index,
                value,
            } => write!(
                f,
                "duplicate index value {value} at positions {first_index} and {second_index}"
            ),
            Self::NonInjectiveFollowingBank {
                first_index,
                second_index,
                value,
            } => write!(
                f,
                "rhs (following) index table is not injective: duplicate value {value} at {first_index} and {second_index}"
            ),
            Self::IndexValueCollision {
                lhs_index,
                rhs_index,
                value,
            } => write!(
                f,
                "index value collision: lhs[{lhs_index}] == rhs[{rhs_index}] == {value}"
            ),
            Self::SegmentOverlap { first, second } => {
                write!(
                    f,
                    "segments [{}, {}) and [{}, {}) overlap",
                    first.0, first.1, second.0, second.1
                )
            }
            Self::InvalidNicheEnum { index, value } => {
                write!(
                    f,
                    "niche enum[{index}] = {value} outside declared valid ranges"
                )
            }
            Self::NonPositiveScalar { value } => {
                write!(f, "scalar parameter must be strictly positive, got {value}")
            }
            Self::SelectionCapacityExceeded {
                row,
                required_bits,
                bitmap_bits,
            } => write!(
                f,
                "selection bitmap capacity exceeded at row {row}: need {required_bits} bits, have {bitmap_bits}"
            ),
            Self::BufferByteOverlap { allocation_id } => {
                write!(f, "buffers overlap in allocation {allocation_id}")
            }
            Self::InvalidGranuleBytes { granule_bytes } => {
                write!(f, "granule_bytes must be strictly positive, got {granule_bytes}")
            }
            Self::ByteRangeOverflow { allocation_id } => {
                write!(f, "byte range overflow in allocation {allocation_id}")
            }
            Self::ObligationDataMismatch {
                expected_inputs,
                actual_inputs,
            } => write!(
                f,
                "host obligation data does not match obligation kind or input count (expected {expected_inputs}, got {actual_inputs})"
            ),
        }
    }
}

impl std::error::Error for CertValidationError {}

/// Top-level error for certificate lookup, pinning, and GPU producer binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertError {
    Validation(CertValidationError),
    StaleWriteGen {
        allocation_id: u64,
        expected: u64,
        actual: u64,
    },
    AllocationPinned {
        allocation_id: u64,
        active_pins: usize,
    },
    GeometryExtentOverflow,
    IncompleteWriteCoverage {
        domain_len: u64,
        expected_len: u64,
    },
    ProducerFailed {
        status_event_id: u64,
        reason: String,
    },
    UnknownProducerEvent {
        status_event_id: u64,
    },
    CertificateMismatch,
}

impl fmt::Display for CertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(e) => write!(f, "bind validation failed: {e}"),
            Self::StaleWriteGen {
                allocation_id,
                expected,
                actual,
            } => write!(
                f,
                "stale write_gen on allocation {allocation_id}: expected {expected}, live {actual}"
            ),
            Self::AllocationPinned {
                allocation_id,
                active_pins,
            } => write!(
                f,
                "cannot mutate allocation {allocation_id}: {active_pins} active cert pin(s)"
            ),
            Self::GeometryExtentOverflow => write!(f, "view geometry element count overflowed u64"),
            Self::IncompleteWriteCoverage {
                domain_len,
                expected_len,
            } => write!(
                f,
                "GPU producer coverage {domain_len} does not cover full view extent {expected_len}"
            ),
            Self::ProducerFailed {
                status_event_id,
                reason,
            } => write!(f, "producer event {status_event_id} failed: {reason}"),
            Self::UnknownProducerEvent { status_event_id } => {
                write!(f, "unknown producer event {status_event_id}")
            }
            Self::CertificateMismatch => {
                write!(f, "certificate does not match live inputs or obligation")
            }
        }
    }
}

impl std::error::Error for CertError {}

/// Validate `IndexBounds`: every `x` satisfies `x < bound` or `Some(x) == absent_sentinel`.
pub fn validate_index_bounds(
    values: &[u64],
    bound: u64,
    absent_sentinel: Option<u64>,
) -> Result<(), CertValidationError> {
    for (index, &value) in values.iter().enumerate() {
        if absent_sentinel == Some(value) {
            continue;
        }
        if value >= bound {
            return Err(CertValidationError::IndexOutOfBounds {
                index,
                value,
                bound,
            });
        }
    }
    Ok(())
}

/// Validate `RangeBounds`: every `(start, end)` satisfies `0 <= start <= end <= bound`.
pub fn validate_range_bounds(ranges: &[(u64, u64)], bound: u64) -> Result<(), CertValidationError> {
    for (index, &(start, end)) in ranges.iter().enumerate() {
        if start > end || end > bound {
            return Err(CertValidationError::RangeOutOfBounds {
                index,
                start,
                end,
                bound,
            });
        }
    }
    Ok(())
}

/// Validate `UniqueIndex`: every non-absent element is `< bound` and pairwise distinct.
pub fn validate_unique_index(
    values: &[u64],
    bound: u64,
    ignore_absent_sentinel: Option<u64>,
) -> Result<(), CertValidationError> {
    let mut seen: HashMap<u64, usize> = HashMap::with_capacity(values.len());
    for (index, &value) in values.iter().enumerate() {
        if ignore_absent_sentinel == Some(value) {
            continue;
        }
        if value >= bound {
            return Err(CertValidationError::IndexOutOfBounds {
                index,
                value,
                bound,
            });
        }
        if let Some(&first_index) = seen.get(&value) {
            return Err(CertValidationError::DuplicateIndex {
                first_index,
                second_index: index,
                value,
            });
        }
        seen.insert(value, index);
    }
    Ok(())
}

/// Validate `IndexValueDisjoint` (value-set disjointness, NEVER byte-disjointness):
/// - `rhs` (`following_bank`) is injective (`rhs[i] != rhs[j]` for all `i != j`), AND
/// - when `allow_same_index == true`: `rhs[i] != lhs[j]` for all `i != j`;
/// - when `allow_same_index == false`: `rhs[i] != lhs[j]` for all `(i, j)`.
pub fn validate_index_value_disjoint(
    lhs: &[u64],
    rhs: &[u64],
    allow_same_index: bool,
) -> Result<(), CertValidationError> {
    // 1. Check `rhs` is injective.
    let mut rhs_seen: HashMap<u64, usize> = HashMap::with_capacity(rhs.len());
    for (i, &val) in rhs.iter().enumerate() {
        if let Some(&first_index) = rhs_seen.get(&val) {
            return Err(CertValidationError::NonInjectiveFollowingBank {
                first_index,
                second_index: i,
                value: val,
            });
        }
        rhs_seen.insert(val, i);
    }

    // 2. Check value-set disjointness between `lhs` and `rhs`.
    for (j, &lhs_val) in lhs.iter().enumerate() {
        if let Some(&i) = rhs_seen.get(&lhs_val) {
            if !allow_same_index || i != j {
                return Err(CertValidationError::IndexValueCollision {
                    lhs_index: j,
                    rhs_index: i,
                    value: lhs_val,
                });
            }
        }
    }
    Ok(())
}

/// Validate `SegmentDisjoint`: every `(start, end)` satisfies `0 <= start <= end <= bound`,
/// and all non-empty intervals `[start, end)` are pairwise disjoint.
pub fn validate_segment_disjoint(
    ranges: &[(u64, u64)],
    bound: u64,
) -> Result<(), CertValidationError> {
    validate_range_bounds(ranges, bound)?;
    let mut non_empty: Vec<(u64, u64)> = ranges
        .iter()
        .copied()
        .filter(|&(start, end)| start < end)
        .collect();
    non_empty.sort_unstable();
    for pair in non_empty.windows(2) {
        let first = pair[0];
        let second = pair[1];
        if first.1 > second.0 {
            return Err(CertValidationError::SegmentOverlap { first, second });
        }
    }
    Ok(())
}

/// Validate `NicheEnumValid`: every element falls within at least one inclusive
/// `(lo, hi)` valid range.
pub fn validate_niche_enum_valid(
    values: &[u64],
    valid_ranges: &[(u64, u64)],
) -> Result<(), CertValidationError> {
    for (index, &value) in values.iter().enumerate() {
        let ok = valid_ranges
            .iter()
            .any(|&(lo, hi)| value >= lo && value <= hi);
        if !ok {
            return Err(CertValidationError::InvalidNicheEnum { index, value });
        }
    }
    Ok(())
}

/// Validate `ScalarPositive`: `value > 0`.
pub fn validate_scalar_positive(value: u64) -> Result<(), CertValidationError> {
    if value == 0 {
        return Err(CertValidationError::NonPositiveScalar { value });
    }
    Ok(())
}

/// Validate `SelectionCapacity`: `block_rows > 0` and for every row,
/// `ceil_div(sum_spans(row), block_rows) <= bitmap_bits`.
pub fn validate_selection_capacity(
    row_span_totals: &[u64],
    block_rows: u64,
    bitmap_bits: u64,
) -> Result<(), CertValidationError> {
    validate_scalar_positive(block_rows)?;
    for (row, &total) in row_span_totals.iter().enumerate() {
        let required_bits = total.div_ceil(block_rows);
        if required_bits > bitmap_bits {
            return Err(CertValidationError::SelectionCapacityExceeded {
                row,
                required_bits,
                bitmap_bits,
            });
        }
    }
    Ok(())
}

fn aligned_byte_range(
    view: &ViewGeometryKey,
    granule: u64,
) -> Result<(u64, u64), CertValidationError> {
    let raw_end = view
        .byte_offset
        .checked_add(view.byte_len)
        .ok_or(CertValidationError::ByteRangeOverflow {
            allocation_id: view.allocation_id,
        })?;
    let start = (view.byte_offset / granule)
        .checked_mul(granule)
        .ok_or(CertValidationError::ByteRangeOverflow {
            allocation_id: view.allocation_id,
        })?;
    if view.byte_len == 0 {
        return Ok((start, start));
    }
    let end = raw_end
        .div_ceil(granule)
        .checked_mul(granule)
        .ok_or(CertValidationError::ByteRangeOverflow {
            allocation_id: view.allocation_id,
        })?;
    Ok((start, end))
}

/// Validate `BufferByteDisjoint` at `granule_bytes` granularity.
/// Rejects `granule_bytes == 0` and any `u64` byte-range overflow.
pub fn validate_buffer_byte_disjoint(
    a: &ViewGeometryKey,
    b: &ViewGeometryKey,
    granule_bytes: u32,
) -> Result<(), CertValidationError> {
    if granule_bytes == 0 {
        return Err(CertValidationError::InvalidGranuleBytes { granule_bytes });
    }
    let g = u64::from(granule_bytes);
    let (a_start, a_end) = aligned_byte_range(a, g)?;
    let (b_start, b_end) = aligned_byte_range(b, g)?;
    if a.allocation_id != b.allocation_id {
        return Ok(());
    }
    if a_start < b_end && b_start < a_end {
        return Err(CertValidationError::BufferByteOverlap {
            allocation_id: a.allocation_id,
        });
    }
    Ok(())
}

// Keep unused-import lints clean if HashSet is only used in tests or helpers.
#[allow(dead_code)]
fn _assert_hashset_available(_: HashSet<u64>) {}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::registry::representation;

    fn sample_geometry(alloc_id: u64, shape: Vec<usize>) -> ViewGeometryKey {
        let repr = representation("u32").expect("u32 representation");
        let elems: usize = shape.iter().product();
        ViewGeometryKey {
            allocation_id: alloc_id,
            byte_offset: 0,
            byte_len: (elems * 4) as u64,
            repr,
            shape,
            strides: vec![1],
        }
    }

    fn dummy_entry_id(byte: u8) -> StableEntryId {
        let raw = [byte; 32];
        let encoded = postcard::to_stdvec(&raw).expect("encode digest");
        postcard::from_bytes(&encoded).expect("decode StableEntryId")
    }

    #[test]
    fn validated_index_cache_hit_miss_and_mutation_invalidation() {
        let cache = ValidatedIndexCache::new();
        let geom = sample_geometry(100, vec![4]);
        let snap0 = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: cache.current_write_gen(100),
        };
        let obligation = ResolvedObligation::IndexBounds {
            bound: 8,
            absent_sentinel: None,
        };
        let key = ObligationKey::from_resolved(&obligation);

        // 1. First call is a cache miss and runs internal host validator.
        let (cert1, guard1, hit1) = cache
            .validate_or_lookup_host(
                &[snap0.clone()],
                obligation.clone(),
                HostObligationData::Indices(&[0, 3, 7, 2]),
            )
            .expect("valid host index buffer");
        assert!(!hit1);
        assert!(!cert1.is_gpu_producer_certified());
        assert_eq!(cache.active_pins(100), 1);

        // 2. While pinned, mutable bind MUST be rejected (prevents check-to-submit mutation race!).
        assert!(matches!(
            cache.bump_write_gen(100),
            Err(CertError::AllocationPinned {
                allocation_id: 100,
                active_pins: 1
            })
        ));

        // 3. Hand off guard to execution hazard pin -> remains pinned with zero gap!
        let hazard = guard1.handoff_to_execution_hazard();
        assert_eq!(cache.active_pins(100), 1);

        // 4. Second call at same (geometry, write_gen) is an O(1) cache hit!
        let (cert2, guard2, hit2) = cache
            .validate_or_lookup_host(
                &[snap0.clone()],
                obligation.clone(),
                HostObligationData::Indices(&[0, 3, 7, 2]),
            )
            .expect("cache hit");
        assert!(hit2);
        assert_eq!(cert1, cert2);
        drop(guard2);
        drop(hazard);
        assert_eq!(cache.active_pins(100), 0);

        // 5. Mutable bind bumps write_gen and invalidates cached cert!
        let old_gen = snap0.write_gen;
        let new_gen = cache
            .bump_write_gen(100)
            .expect("unpinned allocation can bump write_gen");
        assert!(new_gen > old_gen);
        assert!(cache.is_empty());

        let snap1 = InputGenSnapshot {
            geometry: geom,
            write_gen: new_gen,
        };
        assert!(!cert1.is_valid_for(&[snap1.clone()], key, |_| true));
        assert!(cache
            .pin_and_lookup(&[snap1.clone()], key, |_| true)
            .expect("pin lookup")
            .is_none());

        // Stale snapshot is rejected on pin_and_lookup.
        assert!(matches!(
            cache.pin_and_lookup(&[snap0], key, |_| true),
            Err(CertError::StaleWriteGen {
                allocation_id: 100,
                expected,
                actual,
            }) if expected == old_gen && actual == new_gen
        ));
    }

    #[test]
    fn index_value_disjoint_rejects_same_value_on_disjoint_buffers() {
        // Two completely disjoint physical buffers (allocation 1 vs allocation 2)
        // both containing [0] MUST be rejected by IndexValueDisjoint!
        let geom_a = sample_geometry(1, vec![1]);
        let geom_b = sample_geometry(2, vec![1]);
        assert!(validate_buffer_byte_disjoint(&geom_a, &geom_b, 4).is_ok());

        let err = validate_index_value_disjoint(&[0], &[0], false)
            .expect_err("[0] vs [0] on disjoint buffers must fail IndexValueDisjoint");
        assert_eq!(
            err,
            CertValidationError::IndexValueCollision {
                lhs_index: 0,
                rhs_index: 0,
                value: 0,
            }
        );

        // allow_same_index = true (e.g. previous_bank vs following_bank in gated_delta):
        // 1. following_bank must be injective (reject [0, 0]).
        assert_eq!(
            validate_index_value_disjoint(&[0, 1], &[0, 0], true),
            Err(CertValidationError::NonInjectiveFollowingBank {
                first_index: 0,
                second_index: 1,
                value: 0,
            })
        );
        // 2. following_bank[i] != previous_bank[j] for i != j (reject [0, 1] vs [1, 2]).
        assert_eq!(
            validate_index_value_disjoint(&[0, 1], &[1, 2], true),
            Err(CertValidationError::IndexValueCollision {
                lhs_index: 1,
                rhs_index: 0,
                value: 1,
            })
        );
        // 3. Valid: following_bank is injective and only matches at same index i == j.
        assert!(validate_index_value_disjoint(&[0, 1], &[0, 2], true).is_ok());
    }

    #[test]
    fn host_validators_cover_all_obligation_kinds() {
        // RangeBounds
        assert!(validate_range_bounds(&[(0, 3), (3, 3), (2, 8)], 8).is_ok());
        assert!(validate_range_bounds(&[(4, 3)], 8).is_err());
        assert!(validate_range_bounds(&[(0, 9)], 8).is_err());

        // UniqueIndex with absent sentinel
        assert!(validate_unique_index(&[1, u32::MAX as u64, 3, u32::MAX as u64], 8, Some(u32::MAX as u64)).is_ok());
        assert!(validate_unique_index(&[1, 3, 1], 8, None).is_err());

        // SegmentDisjoint
        assert!(validate_segment_disjoint(&[(4, 6), (0, 2), (2, 2), (2, 4)], 8).is_ok());
        assert!(validate_segment_disjoint(&[(0, 4), (3, 5)], 8).is_err());

        // NicheEnumValid
        assert!(validate_niche_enum_valid(&[0, 5, 10, u32::MAX as u64], &[(0, 7), (10, 15), (u32::MAX as u64, u32::MAX as u64)]).is_ok());
        assert!(validate_niche_enum_valid(&[8], &[(0, 7), (10, 15)]).is_err());

        // ScalarPositive
        assert!(validate_scalar_positive(1).is_ok());
        assert!(validate_scalar_positive(0).is_err());

        // SelectionCapacity
        assert!(validate_selection_capacity(&[0, 16, 64], 16, 4).is_ok());
        assert!(validate_selection_capacity(&[65], 16, 4).is_err());
        assert!(validate_selection_capacity(&[1], 0, 4).is_err());
    }

    #[test]
    fn gpu_producer_certified_zero_host_sync_and_failure_propagation() {
        let cache = ValidatedIndexCache::new();
        let geom = sample_geometry(42, vec![16]);
        let initial_gen = cache.current_write_gen(42);
        let obligation = ResolvedObligation::IndexBounds {
            bound: 128,
            absent_sentinel: Some(u32::MAX as u64),
        };
        let key = ObligationKey::from_resolved(&obligation);
        let producer_seq = QueueSeq {
            queue_id: 1,
            submit_seq: 10,
        };
        let consumer_seq = QueueSeq {
            queue_id: 1,
            submit_seq: 11,
        };

        // 1. Producer submits OK with Pending event (ZERO host sync!).
        let event = cache.status_registry().create_pending_event(producer_seq);
        assert_eq!(
            cache.status_registry().status(event),
            Some(ProducerEventStatus::Pending)
        );

        // Partial coverage MUST be rejected without bumping write_gen.
        assert!(matches!(
            cache.record_gpu_producer_submission::<&str>(
                Ok(()),
                dummy_entry_id(1),
                event,
                WriteCoverageProof::FullInjectiveMap { domain_len: 15 },
                geom.clone(),
                obligation.clone(),
            ),
            Err(CertError::IncompleteWriteCoverage {
                domain_len: 15,
                expected_len: 16
            })
        ));
        assert_eq!(cache.current_write_gen(42), initial_gen);

        // Full coverage atomically bumps write_gen and stamps sealed GpuProducerCertified!
        let cert = cache
            .record_gpu_producer_submission::<&str>(
                Ok(()),
                dummy_entry_id(1),
                event,
                WriteCoverageProof::FullInjectiveMap { domain_len: 16 },
                geom.clone(),
                obligation.clone(),
            )
            .expect("full coverage stamps GPU cert");
        assert!(cert.is_gpu_producer_certified());
        let produced_gen = cache.current_write_gen(42);
        assert!(produced_gen > initial_gen);
        let produced_input = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: produced_gen,
        };
        assert_eq!(cert.inputs(), std::slice::from_ref(&produced_input));

        // Consumer binds while producer event is still Pending (zero host sync!).
        let guard = cache
            .bind_consumer_cert(&cert, &[produced_input.clone()], key, consumer_seq)
            .expect("consumer attaches dependency without host sync");
        drop(guard);

        // 2. Queued producer faults -> dependent consumer is rejected!
        cache
            .status_registry()
            .mark_failed(event, "device illegal memory access");
        let consumer_seq_2 = QueueSeq {
            queue_id: 1,
            submit_seq: 12,
        };
        assert!(matches!(
            cache.bind_consumer_cert(&cert, &[produced_input.clone()], key, consumer_seq_2),
            Err(CertError::ProducerFailed { .. })
        ));
        assert!(!cache.status_registry().is_dependency_healthy(event));

        // 3. Failed producer submission NEVER publishes a cert.
        let event2 = cache.status_registry().create_pending_event(QueueSeq {
            queue_id: 1,
            submit_seq: 20,
        });
        let geom2 = sample_geometry(99, vec![8]);
        let gen2 = cache.current_write_gen(99);
        let input2 = InputGenSnapshot {
            geometry: geom2.clone(),
            write_gen: gen2,
        };
        assert!(matches!(
            cache.record_gpu_producer_submission(
                Err("launch timeout"),
                dummy_entry_id(2),
                event2,
                WriteCoverageProof::FullDenseRange,
                geom2,
                obligation,
            ),
            Err(CertError::ProducerFailed { .. })
        ));
        assert!(cache
            .pin_and_lookup(&[input2], key, |c| cache
                .status_registry()
                .is_dependency_healthy(c))
            .expect("lookup")
            .is_none());
    }

    #[test]
    fn evict_allocation_refuses_pinned_and_never_resurrects_stale_certs() {
        let cache = ValidatedIndexCache::new();
        let geom = sample_geometry(77, vec![4]);
        let gen1 = cache.current_write_gen(77);
        let snap1 = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: gen1,
        };
        let obligation = ResolvedObligation::IndexBounds {
            bound: 16,
            absent_sentinel: None,
        };
        let key = ObligationKey::from_resolved(&obligation);

        let (cert1, guard, hit) = cache
            .validate_or_lookup_host(
                &[snap1.clone()],
                obligation.clone(),
                HostObligationData::Indices(&[0, 1, 2, 3]),
            )
            .expect("host validation succeeds");
        assert!(!hit);

        // Eviction while pinned MUST fail closed with AllocationPinned.
        assert!(matches!(
            cache.evict_allocation(77),
            Err(CertError::AllocationPinned {
                allocation_id: 77,
                active_pins: 1
            })
        ));
        assert_eq!(cache.len(), 1);

        // Once unpinned, eviction succeeds and clears cache entries.
        drop(guard);
        cache.evict_allocation(77).expect("unpinned eviction succeeds");
        assert!(cache.is_empty());

        // Reusing allocation_id 77 MUST assign a strictly higher monotonic write_gen
        // (never resetting to 0 or gen1!), preventing resurrection of `cert1`.
        let gen2 = cache.current_write_gen(77);
        assert!(gen2 > gen1);
        let snap2 = InputGenSnapshot {
            geometry: geom,
            write_gen: gen2,
        };
        assert!(!cert1.is_valid_for(&[snap2], key, |_| true));
        assert!(matches!(
            cache.pin_and_lookup(&[snap1], key, |_| true),
            Err(CertError::StaleWriteGen {
                allocation_id: 77,
                expected,
                actual,
            }) if expected == gen1 && actual == gen2
        ));
    }

    #[test]
    fn failed_and_pending_gpu_certs_are_never_returned_as_host_cache_hits() {
        let cache = ValidatedIndexCache::new();
        let geom = sample_geometry(55, vec![4]);
        let obligation = ResolvedObligation::IndexBounds {
            bound: 8,
            absent_sentinel: None,
        };
        let event = cache.status_registry().create_pending_event(QueueSeq {
            queue_id: 1,
            submit_seq: 1,
        });

        let gpu_cert = cache
            .record_gpu_producer_submission::<&str>(
                Ok(()),
                dummy_entry_id(7),
                event,
                WriteCoverageProof::FullDenseRange,
                geom.clone(),
                obligation.clone(),
            )
            .expect("pending GPU cert stamped");
        let live_snap = gpu_cert.inputs()[0].clone();

        // While GPU producer is Pending, validate_or_lookup_host MUST NOT return the
        // Pending GPU cert as a cache hit; it must run real host validation and reject bad data!
        assert!(matches!(
            cache.validate_or_lookup_host(
                &[live_snap.clone()],
                obligation.clone(),
                HostObligationData::Indices(&[0, 99, 1, 2]),
            ),
            Err(CertError::Validation(CertValidationError::IndexOutOfBounds {
                index: 1,
                value: 99,
                bound: 8,
            }))
        ));

        // Mark GPU producer Failed -> STILL must NEVER return a cache hit!
        cache
            .status_registry()
            .mark_failed(event, "gpu warp fault");
        assert!(matches!(
            cache.validate_or_lookup_host(
                &[live_snap.clone()],
                obligation.clone(),
                HostObligationData::Indices(&[100]),
            ),
            Err(CertError::Validation(CertValidationError::IndexOutOfBounds {
                index: 0,
                value: 100,
                bound: 8,
            }))
        ));

        // Completed GPU producer event cannot be overwritten by mark_failed.
        let event_ok = cache.status_registry().create_pending_event(QueueSeq {
            queue_id: 1,
            submit_seq: 2,
        });
        cache.status_registry().mark_completed(event_ok);
        cache
            .status_registry()
            .mark_failed(event_ok, "late bogus failure");
        assert_eq!(
            cache.status_registry().status(event_ok),
            Some(ProducerEventStatus::Completed)
        );
    }

    #[test]
    fn buffer_byte_disjoint_rejects_u64_overflow_and_zero_granule() {
        let mut a = sample_geometry(10, vec![4]);
        let b = sample_geometry(10, vec![4]);

        // granule_bytes == 0 MUST be rejected.
        assert_eq!(
            validate_buffer_byte_disjoint(&a, &b, 0),
            Err(CertValidationError::InvalidGranuleBytes { granule_bytes: 0 })
        );

        // byte_offset + byte_len u64 overflow MUST be rejected.
        a.byte_offset = u64::MAX - 3;
        a.byte_len = 8;
        assert_eq!(
            validate_buffer_byte_disjoint(&a, &b, 8),
            Err(CertValidationError::ByteRangeOverflow { allocation_id: 10 })
        );

        // div_ceil(g) * g wraparound near u64::MAX MUST be rejected (no silent wrap to 0!).
        a.byte_offset = u64::MAX - 3;
        a.byte_len = 3; // raw_end = u64::MAX; div_ceil(8) * 8 overflows u64!
        assert_eq!(
            validate_buffer_byte_disjoint(&a, &b, 8),
            Err(CertValidationError::ByteRangeOverflow { allocation_id: 10 })
        );
    }
}
