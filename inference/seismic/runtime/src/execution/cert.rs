//! Seismic sealed bind-time certificates (`BufferCert`) and zero-host-sync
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

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::AtomicU64;
#[cfg(test)]
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use seismic_lang::ids::StableEntryId;
use sha2::{Digest, Sha256};

pub use seismic_lang::program::contract::{
    BindObligation, SlabLeaseId, ViewGeometryKey, WriteCoverageProof,
};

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
        h.update(b"seismic.obligation_key.v1");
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

impl QueueSeq {
    /// A fresh process-local identity for each direct call or step, with
    /// disjoint preceding identities reserved for its certificate handoffs.
    pub(super) fn reserve(queue_id: u64, handoffs: u64) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let count = handoffs.checked_add(1).expect("too many certificate handoffs");
        let first = super::reserve_ids(&NEXT, count);
        Self { queue_id, submit_seq: first + handoffs }
    }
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
        let status_event_id = super::reserve_ids(&self.next_event_id, 1);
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

    /// Retire a terminal (`Completed` or `Failed`) or unissued status record
    /// once no cached [`BufferCert`] references it.
    pub(crate) fn retire_event(&self, completion: ProducerCompletion) {
        let ProducerCompletion::DeviceEventWithStatus {
            seq,
            status_event_id,
        } = completion;
        let mut map = self.events.lock().expect("execution status registry lock");
        if let Some(rec) = map.get(&status_event_id) {
            if rec.seq == seq {
                map.remove(&status_event_id);
            }
        }
    }

    /// Total number of tracked producer events currently retained in this registry.
    pub fn event_count(&self) -> usize {
        self.events
            .lock()
            .expect("execution status registry lock")
            .len()
    }

    /// Number of currently `Pending` (not yet completed or failed) producer events.
    pub fn pending_event_count(&self) -> usize {
        self.events
            .lock()
            .expect("execution status registry lock")
            .values()
            .filter(|rec| matches!(rec.status, ProducerEventStatus::Pending))
            .count()
    }
}

/// Returns `true` iff `geometry` is dense row-major contiguous (no gaps or
/// broadcasting).
pub(crate) fn is_row_major_contiguous(geometry: &ViewGeometryKey) -> bool {
    if geometry.strides.len() != geometry.shape.len() {
        return false;
    }
    let mut expected: isize = 1;
    for (&dim, &stride) in geometry.shape.iter().rev().zip(geometry.strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        let Ok(dim_i) = isize::try_from(dim) else {
            return false;
        };
        let Some(next) = expected.checked_mul(dim_i) else {
            return false;
        };
        expected = next;
    }
    true
}

/// One proof relation for both the pending-step overlay and the
/// generation-pinned cache. Only whole, contiguous elements inside the
/// producer's view may borrow a per-element proof.
pub(crate) fn proof_covers(
    producer: &ViewGeometryKey,
    produced: &ResolvedObligation,
    consumer: &ViewGeometryKey,
    required: &ResolvedObligation,
) -> bool {
    use seismic_lang::registry::{dense, representation_info, RepresentationKind};
    use seismic_lang::types::DType;

    if !obligation_implies(produced, required) {
        return false;
    }
    if producer == consumer {
        return true;
    }
    if !matches!(
        required,
        ResolvedObligation::IndexBounds { .. } | ResolvedObligation::NicheEnumValid { .. }
    ) {
        return false;
    }
    // A required Index<B> uses unsigned storage. Optional indices and
    // payload enums use signed words. Only the non-negative code range
    // has identical values in both representations. In particular, no
    // sentinel or tier tag can enter through this conversion.
    if producer.repr != consumer.repr {
        let ResolvedObligation::IndexBounds {
            bound,
            absent_sentinel: None,
        } = produced
        else {
            return false;
        };
        if producer.repr != dense(DType::U32)
            || consumer.repr != dense(DType::I32)
            || *bound == 0
            || *bound > (i32::MAX as u64) + 1
        {
            return false;
        }
    }
    if producer.allocation_id != consumer.allocation_id
        || producer.slab_lease != consumer.slab_lease
        || !is_row_major_contiguous(producer)
        || !is_row_major_contiguous(consumer)
    {
        return false;
    }
    let RepresentationKind::Dense(dtype) = &representation_info(producer.repr).kind else {
        return false;
    };
    let width = u64::from(dtype.bytes());
    let valid = |view: &ViewGeometryKey| {
        logical_element_count(view).and_then(|n| n.checked_mul(width)) == Some(view.byte_len)
            && view.byte_offset.checked_add(view.byte_len).is_some()
    };
    valid(producer)
        && valid(consumer)
        && consumer
            .byte_offset
            .checked_sub(producer.byte_offset)
            .is_some_and(|delta| {
                delta % width == 0
                    && delta
                        .checked_add(consumer.byte_len)
                        .is_some_and(|end| end <= producer.byte_len)
            })
}

/// Sound logical implication between resolved obligations on the same element
/// sequence: returns `true` iff every buffer satisfying `produced` necessarily
/// satisfies `required`.
fn obligation_implies(
    produced: &ResolvedObligation,
    required: &ResolvedObligation,
) -> bool {
    if produced == required {
        return true;
    }
    match (produced, required) {
        // Non-optional `Index<B>` (`0 <= x < B`) strictly implies `Option<Index<B'>>`
        // or `Index<B'>` for any `B' >= B`.
        (
            ResolvedObligation::IndexBounds {
                bound: pb,
                absent_sentinel: None,
            },
            ResolvedObligation::IndexBounds { bound: rb, .. },
        ) => pb <= rb,
        // Non-optional `Index<B>` (`0 <= x < B`) strictly implies `NicheEnumValid`
        // whenever `[0, B - 1]` is contained in an accepted range.
        (
            ResolvedObligation::IndexBounds {
                bound: pb,
                absent_sentinel: None,
            },
            ResolvedObligation::NicheEnumValid { valid_ranges },
        ) => {
            *pb > 0
                && valid_ranges
                    .iter()
                    .any(|&(lo, hi)| lo == 0 && hi.checked_add(1).is_some_and(|b| b >= *pb))
        }
        _ => false,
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
    active_write_reservations: usize,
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

    fn bump_locked_with_exempt(
        &mut self,
        allocation_id: u64,
        exempt_pins: usize,
    ) -> Result<u64, CertError> {
        if let Some(existing) = self.allocations.get(&allocation_id) {
            debug_assert!(
                existing.active_pins >= exempt_pins,
                "invariant violated: exempt pins ({exempt_pins}) exceed active pins ({}) for allocation {allocation_id}",
                existing.active_pins
            );
            let foreign_pins = existing.active_pins.saturating_sub(exempt_pins);
            if foreign_pins > 0 {
                return Err(CertError::AllocationPinned {
                    allocation_id,
                    active_pins: foreign_pins,
                });
            }
            if existing.active_write_reservations > 0 {
                return Err(CertError::AllocationPinned {
                    allocation_id,
                    active_pins: existing.active_write_reservations,
                });
            }
        }
        let next = self.alloc_fresh_gen();
        if let Some(existing) = self.allocations.get_mut(&allocation_id) {
            existing.write_gen = next;
        } else {
            self.allocations.insert(
                allocation_id,
                AllocationGenState {
                    write_gen: next,
                    active_pins: 0,
                    active_write_reservations: 0,
                },
            );
        }
        Ok(next)
    }

    fn bump_locked(&mut self, allocation_id: u64) -> Result<u64, CertError> {
        self.bump_locked_with_exempt(allocation_id, 0)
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
                active_write_reservations: 0,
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

    /// Count how many pins in `owned_pins` belong to THIS [`WriteGenTable`] for
    /// each allocation ID. Because [`ExecutionHazardPin`] is non-forgeable and
    /// non-`Clone` and borrowed as a slice of distinct values, every counted pin
    /// is guaranteed to be a distinct active pin owned by the calling in-order
    /// step.
    fn count_owned_pins_iter<'a>(
        self: &Arc<Self>,
        owned_pins: impl IntoIterator<Item = &'a ExecutionHazardPin>,
    ) -> HashMap<u64, usize> {
        let mut counts = HashMap::new();
        for pin in owned_pins {
            if Arc::ptr_eq(&pin.table, self) {
                for &(alloc_id, _) in &pin.pinned {
                    *counts.entry(alloc_id).or_insert(0) += 1;
                }
            }
        }
        counts
    }

    fn count_owned_pins(
        self: &Arc<Self>,
        owned_pins: &[ExecutionHazardPin],
    ) -> HashMap<u64, usize> {
        self.count_owned_pins_iter(owned_pins.iter())
    }

    fn pin_allocation(self: &Arc<Self>, allocation_id: u64) -> Result<PinnedCertGuard, CertError> {
        let mut state = self.state.lock().expect("write_gen table lock");
        if let Some(existing) = state.allocations.get(&allocation_id) {
            if existing.active_write_reservations > 0 {
                return Err(CertError::AllocationPinned {
                    allocation_id,
                    active_pins: existing.active_write_reservations,
                });
            }
        }
        let write_gen = if let Some(entry) = state.allocations.get_mut(&allocation_id) {
            entry.active_pins += 1;
            entry.write_gen
        } else {
            let fresh = state.alloc_fresh_gen();
            state.allocations.insert(
                allocation_id,
                AllocationGenState {
                    write_gen: fresh,
                    active_pins: 1,
                    active_write_reservations: 0,
                },
            );
            fresh
        };
        Ok(PinnedCertGuard {
            table: Arc::clone(self),
            pinned: vec![(allocation_id, write_gen)],
        })
    }

    fn release_write_reservations(&self, reserved: &[u64]) {
        let mut state = self.state.lock().expect("write_gen table lock");
        for &alloc_id in reserved {
            if let Some(entry) = state.allocations.get_mut(&alloc_id) {
                entry.active_write_reservations = entry
                    .active_write_reservations
                    .checked_sub(1)
                    .expect("write reservation count underflow");
            }
        }
    }

    fn count_owned_pins_for(
        self: &Arc<Self>,
        owned_pins: &[ExecutionHazardPin],
        allocation_id: u64,
    ) -> usize {
        owned_pins
            .iter()
            .filter(|pin| Arc::ptr_eq(&pin.table, self))
            .flat_map(|pin| pin.pinned.iter())
            .filter(|&&(id, _)| id == allocation_id)
            .count()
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
            if let Some(existing) = state.allocations.get(&snap.geometry.allocation_id) {
                if existing.active_write_reservations > 0 {
                    return Err(CertError::AllocationPinned {
                        allocation_id: snap.geometry.allocation_id,
                        active_pins: existing.active_write_reservations,
                    });
                }
            }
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

/// RAII pre-issue write reservation held across device submission until either
/// consumed atomically by [`ValidatedIndexCache::publish_step_gpu_producers_with_reservation`]
/// on commit or released cleanly via `Drop` on abort/error.
///
/// While held, any foreign `pin_snapshots` / `pin_allocation` or competing
/// writer targeting a reserved allocation is rejected fail-closed, eliminating
/// the TOCTOU window between pre-issue exclusion check and GPU submission.
pub(crate) struct WriteReservationGuard {
    table: Arc<WriteGenTable>,
    reserved: Vec<u64>,
}

impl WriteReservationGuard {
    fn release_locked(&mut self, state: &mut WriteGenState) {
        for alloc_id in self.reserved.drain(..) {
            if let Some(entry) = state.allocations.get_mut(&alloc_id) {
                entry.active_write_reservations = entry
                    .active_write_reservations
                    .checked_sub(1)
                    .expect("write reservation count underflow");
            }
        }
    }
}

impl Drop for WriteReservationGuard {
    fn drop(&mut self) {
        if !self.reserved.is_empty() {
            self.table.release_write_reservations(&self.reserved);
        }
    }
}

// ---------------------------------------------------------------------------
// ValidatedIndexCache
// ---------------------------------------------------------------------------

type CacheKey = (Vec<InputGenSnapshot>, ObligationKey);

fn geometry_ranges_overlap(a: &ViewGeometryKey, b: &ViewGeometryKey) -> bool {
    if a.allocation_id != b.allocation_id {
        return false;
    }
    if a.byte_len == 0 && b.byte_len == 0 {
        return a.byte_offset == b.byte_offset;
    }
    let a_end = a.byte_offset.saturating_add(a.byte_len);
    let b_end = b.byte_offset.saturating_add(b.byte_len);
    a.byte_offset < b_end && b.byte_offset < a_end
}

/// True iff `existing` belongs to an older monotonic slab lease (`old < new`)
/// on an overlapping byte range of the same physical `allocation_id`.
///
/// Disjoint sibling granules on the same `PoolBlock` do NOT overlap and are
/// never pruned; same-lease subviews (`old == new`) are never pruned.
fn is_superseded_slab_geometry(existing: &ViewGeometryKey, newer: &ViewGeometryKey) -> bool {
    match (existing.slab_lease, newer.slab_lease) {
        (Some(old_lease), Some(new_lease)) => {
            old_lease < new_lease && geometry_ranges_overlap(existing, newer)
        }
        _ => false,
    }
}

struct HostShadow {
    bytes: Arc<[u8]>,
    // Stored and invalidated with the exact geometry and generation.
    present_indices: std::sync::OnceLock<u64>,
}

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
    /// Exact host-side byte shadow for small host-uploaded metadata/index buffers,
    /// keyed by `(ViewGeometryKey, write_gen)` and atomically evicted on every
    /// `bump_write_gen` / `record_gpu_producer_submission` / `evict_allocation`.
    host_shadows: Mutex<HashMap<(ViewGeometryKey, u64), HostShadow>>,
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
            host_shadows: Mutex::new(HashMap::new()),
            status_registry: Arc::new(ExecutionStatusRegistry::new()),
        }
    }

    pub fn with_status_registry(status_registry: Arc<ExecutionStatusRegistry>) -> Self {
        Self {
            write_gens: Arc::new(WriteGenTable::default()),
            entries: Mutex::new(HashMap::new()),
            host_shadows: Mutex::new(HashMap::new()),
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
        let evicted_events = {
            let mut entries = self.entries.lock().expect("validated index cache lock");
            let mut candidates = Vec::new();
            entries.retain(|(inputs, _), cert| {
                let drop_entry = inputs
                    .iter()
                    .any(|s| s.geometry.allocation_id == allocation_id);
                if drop_entry {
                    if let Some(c) = cert.producer_completion() {
                        candidates.push(c);
                    }
                }
                !drop_entry
            });
            Self::filter_unreferenced_events(&entries, candidates)
        };
        let mut shadows = self
            .host_shadows
            .lock()
            .expect("validated index cache host shadow lock");
        shadows.retain(|(geom, _), _| geom.allocation_id != allocation_id);
        drop(shadows);
        drop(state);
        self.retire_terminal_events(&evicted_events);
        Ok(next_gen)
    }

    fn filter_unreferenced_events(
        entries: &HashMap<CacheKey, BufferCert>,
        candidates: Vec<ProducerCompletion>,
    ) -> Vec<ProducerCompletion> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut unreferenced = Vec::new();
        for c in candidates {
            if unreferenced.contains(&c) {
                continue;
            }
            let still_referenced = entries
                .values()
                .any(|cert| cert.producer_completion() == Some(c));
            if !still_referenced {
                unreferenced.push(c);
            }
        }
        unreferenced
    }

    fn retire_terminal_events(&self, events: &[ProducerCompletion]) {
        for &c in events {
            if matches!(
                self.status_registry.status(c),
                Some(ProducerEventStatus::Completed | ProducerEventStatus::Failed(_))
            ) {
                self.status_registry.retire_event(c);
            }
        }
    }

    /// Record exact host bytes for a freshly host-uploaded metadata/index buffer
    /// at its live `(geometry, write_gen)` snapshot so obligation validation runs
    /// purely in CPU RAM with zero GPU->host `read_to_host()` syncs.
    ///
    /// Evicted atomically whenever `bump_write_gen`, `record_gpu_producer_submission`,
    /// or `evict_allocation` runs for `snapshot.geometry.allocation_id`.
    pub fn record_host_shadow(&self, snapshot: InputGenSnapshot, bytes: Arc<[u8]>) {
        let mut shadows = self
            .host_shadows
            .lock()
            .expect("validated index cache host shadow lock");
        if snapshot.geometry.slab_lease.is_some() {
            shadows.retain(|(existing, _), _| {
                !is_superseded_slab_geometry(existing, &snapshot.geometry)
            });
        }
        shadows.insert((snapshot.geometry, snapshot.write_gen), HostShadow {
            bytes,
            present_indices: std::sync::OnceLock::new(),
        });
    }

    /// Look up the host byte shadow for an exact `(geometry, write_gen)` snapshot.
    pub fn host_shadow(&self, snapshot: &InputGenSnapshot) -> Option<Arc<[u8]>> {
        let shadows = self
            .host_shadows
            .lock()
            .expect("validated index cache host shadow lock");
        shadows
            .get(&(snapshot.geometry.clone(), snapshot.write_gen))
            .map(|s| s.bytes.clone())
    }

    /// Count the non-sentinel words once for an observed dense index vector.
    pub(super) fn present_indices(&self, snapshot: &InputGenSnapshot) -> Option<u64> {
        let [len] = snapshot.geometry.shape.as_slice() else { return None };
        let bytes = len.checked_mul(4)?;
        let shadows = self.host_shadows.lock().expect("validated index cache host shadow lock");
        let shadow = shadows.get(&(snapshot.geometry.clone(), snapshot.write_gen))?;
        if shadow.bytes.len() != bytes || snapshot.geometry.byte_len != bytes as u64 {
            return None;
        }
        Some(*shadow.present_indices.get_or_init(|| {
            let absent = seismic_lang::program::types::ABSENT_INDEX.to_le_bytes();
            shadow.bytes.chunks_exact(4).filter(|word| *word != absent).count() as u64
        }))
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

    /// Canonical single-input lookup supporting exact hits as well as sound
    /// obligation implication (`Index<B> -> Option<Index<B'>>`, `Index<B> ->
    /// NicheEnumValid`) and dense row-major contiguous reshapes and subranges
    /// for per-element obligations.
    pub fn pin_and_lookup_resolved(
        &self,
        snapshot: &InputGenSnapshot,
        required: &ResolvedObligation,
        consumer_depends_on_success: impl Fn(ProducerCompletion) -> bool,
    ) -> Result<Option<(BufferCert, PinnedCertGuard)>, CertError> {
        let req_key = ObligationKey::from_resolved(required);
        let guard = self
            .write_gens
            .pin_snapshots(std::slice::from_ref(snapshot))?;
        let entries = self.entries.lock().expect("validated index cache lock");
        if let Some(cert) = entries.get(&(vec![snapshot.clone()], req_key)) {
            if cert.is_valid_for(
                std::slice::from_ref(snapshot),
                req_key,
                &consumer_depends_on_success,
            ) {
                return Ok(Some((cert.clone(), guard)));
            }
        }
        for ((cert_inputs, _), cert) in entries.iter() {
            if cert_inputs.len() != 1 {
                continue;
            }
            let orig = &cert_inputs[0];
            if orig.geometry.allocation_id != snapshot.geometry.allocation_id
                || orig.geometry.slab_lease != snapshot.geometry.slab_lease
                || orig.write_gen != snapshot.write_gen
            {
                continue;
            }
            if !proof_covers(&orig.geometry, cert.obligation(), &snapshot.geometry, required) {
                continue;
            }
            if cert.is_valid_for(cert_inputs, cert.obligation_key(), &consumer_depends_on_success) {
                return Ok(Some((cert.clone(), guard)));
            }
        }
        Ok(None)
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

    fn insert_cert_and_prune_superseded_leases(&self, cert: BufferCert) {
        let new_inputs = cert.inputs().to_vec();
        let has_slab_lease = new_inputs.iter().any(|s| s.geometry.slab_lease.is_some());
        let key = (new_inputs.clone(), cert.obligation_key());
        let evicted_events = {
            let mut entries = self.entries.lock().expect("validated index cache lock");
            let mut candidates = Vec::new();
            if has_slab_lease {
                entries.retain(|(inputs, _), existing_cert| {
                    let drop_entry = inputs.iter().any(|existing| {
                        new_inputs.iter().any(|newer| {
                            is_superseded_slab_geometry(&existing.geometry, &newer.geometry)
                        })
                    });
                    if drop_entry {
                        if let Some(c) = existing_cert.producer_completion() {
                            candidates.push(c);
                        }
                    }
                    !drop_entry
                });
            }
            entries.insert(key, cert);
            Self::filter_unreferenced_events(&entries, candidates)
        };
        if has_slab_lease {
            let mut shadows = self
                .host_shadows
                .lock()
                .expect("validated index cache host shadow lock");
            shadows.retain(|(existing, _), _| {
                !new_inputs
                    .iter()
                    .any(|newer| is_superseded_slab_geometry(existing, &newer.geometry))
            });
        }
        self.retire_terminal_events(&evicted_events);
    }

    /// Record a freshly validated host buffer certificate (sealed `pub(crate)`).
    pub(crate) fn insert_host_validated(&self, cert: BufferCert) {
        self.insert_cert_and_prune_superseded_leases(cert);
    }

    /// Stamp a view certified by a GPU producer ONLY on an `Ok` submission path
    /// with a checked [`WriteCoverageProof`] and [`ProducerCompletion`],
    /// atomically bumping `write_gen` for the produced allocation and invalidating
    /// prior cached certs.
    ///
    /// `owned_pins` are [`ExecutionHazardPin`]s already held by the **same
    /// in-order step** (from strictly earlier consumers on the same FIFO stream).
    /// Their pin counts are exempt from self-collision while remaining active
    /// against all external/concurrent writers until dropped.
    ///
    /// On `Err(err)`, marks `producer_completion` failed in the status registry
    /// and publishes NO certificate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_gpu_producer_submission<E: fmt::Display>(
        &self,
        submission_result: Result<(), E>,
        producer_entry: StableEntryId,
        producer_completion: ProducerCompletion,
        coverage: WriteCoverageProof,
        geometry: ViewGeometryKey,
        obligation: ResolvedObligation,
        owned_pins: &[ExecutionHazardPin],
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
        let exempt_pins = self.write_gens.count_owned_pins_for(owned_pins, alloc_id);
        // Atomically bump write_gen, invalidate prior certs for `alloc_id`, and
        // stamp the new GPU-producer cert under consistent lock order (`write_gens` -> `entries`).
        let mut state = self.write_gens.state.lock().expect("write_gen table lock");
        let new_gen = state.bump_locked_with_exempt(alloc_id, exempt_pins)?;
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
        let mut shadows = self
            .host_shadows
            .lock()
            .expect("validated index cache host shadow lock");
        shadows.retain(|(geom, _), _| geom.allocation_id != alloc_id);
        Ok(cert)
    }

    /// Atomically publish all surviving GPU-producer writes and certificates
    /// from a **just-submitted** step into the global [`ValidatedIndexCache`].
    ///
    /// `owned_pins` are the [`ExecutionHazardPin`]s owned by THIS same in-order
    /// step (which remain held in [`StepCompletion`] until device completion).
    /// Any allocation pinned only by `owned_pins` has its `write_gen` bumped
    /// in-place while preserving its active pin count so external/concurrent
    /// writers remain blocked with [`CertError::AllocationPinned`]. Any foreign
    /// pin still fails closed.
    ///
    /// Acquire a live generation pin on `allocation_id` (registering it if
    /// absent) so no concurrent step may overwrite it until the returned guard
    /// (or handed-off [`ExecutionHazardPin`]) drops. Rejects fail-closed if a
    /// conflicting [`WriteReservationGuard`] is currently held on `allocation_id`.
    pub(crate) fn pin_allocation(&self, allocation_id: u64) -> Result<PinnedCertGuard, CertError> {
        self.write_gens.pin_allocation(allocation_id)
    }

    /// Create an empty [`WriteReservationGuard`] tied to this cache, extended
    /// incrementally via [`Self::reserve_pre_issue_write_exclusion_into`].
    pub(crate) fn empty_write_reservation(&self) -> WriteReservationGuard {
        WriteReservationGuard {
            table: Arc::clone(&self.write_gens),
            reserved: Vec::new(),
        }
    }

    /// Acquire an RAII [`WriteReservationGuard`] BEFORE any device submission
    /// (or synchronous CPU execution), proving that every planned write coverage
    /// proof is valid, no foreign reader holds a pin outside `owned_pins`, and
    /// no competing writer holds a write reservation.
    pub(crate) fn reserve_pre_issue_write_exclusion<'a>(
        &self,
        written_allocs: &[u64],
        planned: &[(
            StableEntryId,
            WriteCoverageProof,
            ViewGeometryKey,
            ResolvedObligation,
        )],
        owned_pins: impl IntoIterator<Item = &'a ExecutionHazardPin>,
    ) -> Result<WriteReservationGuard, CertError> {
        let mut guard = self.empty_write_reservation();
        self.reserve_pre_issue_write_exclusion_into(&mut guard, written_allocs, planned, owned_pins)?;
        Ok(guard)
    }

    /// Extend an existing step-owned [`WriteReservationGuard`] with any newly
    /// written allocations in the next segment, preserving idempotency for
    /// allocations already reserved by THIS step while rejecting foreign pins
    /// and foreign write reservations atomically under the table lock.
    pub(crate) fn reserve_pre_issue_write_exclusion_into<'a>(
        &self,
        guard: &mut WriteReservationGuard,
        written_allocs: &[u64],
        planned: &[(
            StableEntryId,
            WriteCoverageProof,
            ViewGeometryKey,
            ResolvedObligation,
        )],
        owned_pins: impl IntoIterator<Item = &'a ExecutionHazardPin>,
    ) -> Result<(), CertError> {
        debug_assert!(
            Arc::ptr_eq(&guard.table, &self.write_gens),
            "WriteReservationGuard belongs to a different ValidatedIndexCache"
        );
        if written_allocs.is_empty() && planned.is_empty() {
            return Ok(());
        }
        for (_, coverage, geom, _) in planned {
            verify_write_coverage(geom, *coverage)?;
        }
        let mut all_written: Vec<u64> = written_allocs.to_vec();
        for (_, _, geom, _) in planned {
            if !all_written.contains(&geom.allocation_id) {
                all_written.push(geom.allocation_id);
            }
        }
        all_written.sort_unstable();
        all_written.dedup();

        let owned_counts = self.write_gens.count_owned_pins_iter(owned_pins);
        let mut state = self.write_gens.state.lock().expect("write_gen table lock");
        // 1. Validate ALL allocations before mutating any reservation count.
        for &alloc_id in &all_written {
            let already_reserved = guard.reserved.contains(&alloc_id);
            if let Some(existing) = state.allocations.get(&alloc_id) {
                let exempt = owned_counts.get(&alloc_id).copied().unwrap_or(0);
                debug_assert!(
                    existing.active_pins >= exempt,
                    "invariant violated: owned pins ({exempt}) exceed active pins ({}) for allocation {alloc_id}",
                    existing.active_pins
                );
                let foreign_pins = existing.active_pins.saturating_sub(exempt);
                if foreign_pins > 0 {
                    return Err(CertError::AllocationPinned {
                        allocation_id: alloc_id,
                        active_pins: foreign_pins,
                    });
                }
                let own_res = usize::from(already_reserved);
                let foreign_res = existing.active_write_reservations.saturating_sub(own_res);
                if foreign_res > 0 {
                    return Err(CertError::AllocationPinned {
                        allocation_id: alloc_id,
                        active_pins: foreign_res,
                    });
                }
            }
        }
        // 2. Atomically acquire write reservations for every newly covered allocation.
        for alloc_id in all_written {
            if guard.reserved.contains(&alloc_id) {
                continue;
            }
            if let Some(entry) = state.allocations.get_mut(&alloc_id) {
                entry.active_write_reservations += 1;
            } else {
                let fresh = state.alloc_fresh_gen();
                state.allocations.insert(
                    alloc_id,
                    AllocationGenState {
                        write_gen: fresh,
                        active_pins: 0,
                        active_write_reservations: 1,
                    },
                );
            }
            guard.reserved.push(alloc_id);
        }
        Ok(())
    }

    /// Publish GPU-producer certificates and invalidate written allocations,
    /// atomically consuming and releasing the step's [`WriteReservationGuard`]
    /// under the same lock that bumps `write_gen`.
    pub(crate) fn publish_step_gpu_producers_with_reservation(
        self: &Arc<Self>,
        written_allocs: &[u64],
        planned: &[(
            StableEntryId,
            WriteCoverageProof,
            ViewGeometryKey,
            ResolvedObligation,
        )],
        seq: QueueSeq,
        owned_pins: &[ExecutionHazardPin],
        mut reservation: Option<WriteReservationGuard>,
    ) -> Result<Option<StepProducerCommitGuard>, CertError> {
        if written_allocs.is_empty() && planned.is_empty() {
            drop(reservation);
            return Ok(None);
        }
        // Validate write coverage before mutating any global state or creating
        // any ExecutionStatusRegistry event.
        for (_, coverage, geom, _) in planned {
            verify_write_coverage(geom, *coverage)?;
        }

        let mut all_written: Vec<u64> = written_allocs.to_vec();
        for (_, _, geom, _) in planned {
            if !all_written.contains(&geom.allocation_id) {
                all_written.push(geom.allocation_id);
            }
        }
        all_written.sort_unstable();
        all_written.dedup();

        let owned_counts = self.write_gens.count_owned_pins(owned_pins);

        // Release our own write reservation, verify pin/reservation preconditions,
        // and bump write_gens atomically under the `write_gens -> entries -> host_shadows`
        // lock hierarchy.
        let mut state = self.write_gens.state.lock().expect("write_gen table lock");
        if let Some(ref mut guard) = reservation {
            if Arc::ptr_eq(&guard.table, &self.write_gens) {
                guard.release_locked(&mut state);
            }
        }
        for &alloc_id in &all_written {
            if let Some(existing) = state.allocations.get(&alloc_id) {
                let exempt = owned_counts.get(&alloc_id).copied().unwrap_or(0);
                debug_assert!(
                    existing.active_pins >= exempt,
                    "invariant violated: owned pins ({exempt}) exceed active pins ({}) for allocation {alloc_id}",
                    existing.active_pins
                );
                let foreign_pins = existing.active_pins.saturating_sub(exempt);
                if foreign_pins > 0 {
                    return Err(CertError::AllocationPinned {
                        allocation_id: alloc_id,
                        active_pins: foreign_pins,
                    });
                }
                if existing.active_write_reservations > 0 {
                    return Err(CertError::AllocationPinned {
                        allocation_id: alloc_id,
                        active_pins: existing.active_write_reservations,
                    });
                }
            }
        }

        let completion = if planned.is_empty() {
            None
        } else {
            Some(self.status_registry.create_pending_event(seq))
        };

        let mut new_gens: HashMap<u64, u64> = HashMap::with_capacity(all_written.len());
        for &alloc_id in &all_written {
            let exempt = owned_counts.get(&alloc_id).copied().unwrap_or(0);
            let next_gen = state.bump_locked_with_exempt(alloc_id, exempt)?;
            new_gens.insert(alloc_id, next_gen);
        }

        let evicted_events = {
            let mut entries = self.entries.lock().expect("validated index cache lock");
            let mut candidates = Vec::new();
            entries.retain(|(inputs, _), cert| {
                let drop_entry = inputs
                    .iter()
                    .any(|s| new_gens.contains_key(&s.geometry.allocation_id));
                if drop_entry {
                    if let Some(c) = cert.producer_completion() {
                        candidates.push(c);
                    }
                }
                !drop_entry
            });
            if let Some(comp) = completion {
                for (producer_entry, coverage, geom, obligation) in planned {
                    let new_gen = new_gens[&geom.allocation_id];
                    let obligation_key = ObligationKey::from_resolved(obligation);
                    let cert = BufferCert::new_gpu_producer_certified(
                        *producer_entry,
                        comp,
                        *coverage,
                        InputGenSnapshot {
                            geometry: geom.clone(),
                            write_gen: new_gen,
                        },
                        obligation_key,
                        obligation.clone(),
                    )?;
                    entries.insert((cert.inputs().to_vec(), cert.obligation_key()), cert);
                }
            }
            Self::filter_unreferenced_events(&entries, candidates)
        };

        {
            let mut shadows = self
                .host_shadows
                .lock()
                .expect("validated index cache host shadow lock");
            shadows.retain(|(geom, _), _| !new_gens.contains_key(&geom.allocation_id));
        }
        drop(state);
        self.retire_terminal_events(&evicted_events);

        Ok(completion.map(|comp| StepProducerCommitGuard {
            cache: Arc::clone(self),
            completion: comp,
            written_allocs: all_written,
            settled: false,
        }))
    }

    /// Publish GPU-producer certificates and invalidate written allocations.
    ///
    /// Called ONLY after device submission succeeds — never during
    /// `prepare_launch`. Returns a [`StepProducerCommitGuard`] tied to the
    /// step's [`StepCompletion`] so the event transitions `Pending -> Completed`
    /// on successful finish (or `Pending -> Failed` + allocation invalidation on
    /// device failure) and retires cleanly once no cached certs reference it.
    pub(crate) fn publish_step_gpu_producers(
        self: &Arc<Self>,
        written_allocs: &[u64],
        planned: &[(
            StableEntryId,
            WriteCoverageProof,
            ViewGeometryKey,
            ResolvedObligation,
        )],
        seq: QueueSeq,
        owned_pins: &[ExecutionHazardPin],
    ) -> Result<Option<StepProducerCommitGuard>, CertError> {
        self.publish_step_gpu_producers_with_reservation(
            written_allocs,
            planned,
            seq,
            owned_pins,
            None,
        )
    }

    /// Atomically advance `write_gen` and evict cached certificates and host
    /// shadows for `written_allocs` after a standalone write dispatch succeeds,
    /// consuming the pre-issue [`WriteReservationGuard`] under the same lock
    /// with zero unguarded window.
    pub(crate) fn commit_writes_with_reservation(
        self: &Arc<Self>,
        written_allocs: &[u64],
        owned_pins: &[ExecutionHazardPin],
        reservation: WriteReservationGuard,
    ) -> Result<(), CertError> {
        let _ = self.publish_step_gpu_producers_with_reservation(
            written_allocs,
            &[],
            QueueSeq {
                queue_id: 0,
                submit_seq: 0,
            },
            owned_pins,
            Some(reservation),
        )?;
        Ok(())
    }

    /// Invalidate all cached certs and host shadows for `written_allocs` after
    /// an uncertain/post-issue submission failure (publishes NO certificates).
    pub(crate) fn invalidate_after_uncertain_submit(&self, written_allocs: &[u64]) {
        self.invalidate_after_uncertain_submit_inner(written_allocs, None);
    }

    /// Invalidate all cached certs and host shadows for `written_allocs` after
    /// an uncertain/post-issue submission failure, releasing `reservation`
    /// atomically under the same `write_gens` lock AFTER advancing generations
    /// and evicting stale certs/shadows so no foreign reader can pin the
    /// pre-failure generation in between.
    pub(crate) fn invalidate_after_uncertain_submit_with_reservation(
        &self,
        written_allocs: &[u64],
        mut reservation: WriteReservationGuard,
    ) {
        self.invalidate_after_uncertain_submit_inner(written_allocs, Some(&mut reservation));
    }

    fn invalidate_after_uncertain_submit_inner(
        &self,
        written_allocs: &[u64],
        reservation: Option<&mut WriteReservationGuard>,
    ) {
        if written_allocs.is_empty() {
            if let Some(guard) = reservation {
                let mut state = self.write_gens.state.lock().expect("write_gen table lock");
                if Arc::ptr_eq(&guard.table, &self.write_gens) {
                    guard.release_locked(&mut state);
                }
            }
            return;
        }
        let mut state = self.write_gens.state.lock().expect("write_gen table lock");
        for &alloc_id in written_allocs {
            let next_gen = state.alloc_fresh_gen();
            let entry = state.allocations.entry(alloc_id).or_insert(AllocationGenState {
                write_gen: 0,
                active_pins: 0,
                active_write_reservations: 0,
            });
            entry.write_gen = next_gen;
        }
        let evicted_events = {
            let mut entries = self.entries.lock().expect("validated index cache lock");
            let mut candidates = Vec::new();
            entries.retain(|(inputs, _), cert| {
                let drop_entry = inputs
                    .iter()
                    .any(|s| written_allocs.contains(&s.geometry.allocation_id));
                if drop_entry {
                    if let Some(c) = cert.producer_completion() {
                        candidates.push(c);
                    }
                }
                !drop_entry
            });
            Self::filter_unreferenced_events(&entries, candidates)
        };
        {
            let mut shadows = self
                .host_shadows
                .lock()
                .expect("validated index cache host shadow lock");
            shadows.retain(|(geom, _), _| !written_allocs.contains(&geom.allocation_id));
        }
        // Release the write reservation AFTER bumping write_gen and evicting
        // stale certs/shadows, still under the `write_gens` lock, so no reader
        // can ever observe or pin the stale pre-failure generation.
        if let Some(guard) = reservation {
            if Arc::ptr_eq(&guard.table, &self.write_gens) {
                guard.release_locked(&mut state);
            }
        }
        drop(state);
        self.retire_terminal_events(&evicted_events);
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
        let evicted_events = {
            let mut entries = self.entries.lock().expect("validated index cache lock");
            let mut candidates = Vec::new();
            entries.retain(|(inputs, _), cert| {
                let drop_entry = inputs
                    .iter()
                    .any(|s| s.geometry.allocation_id == allocation_id);
                if drop_entry {
                    if let Some(c) = cert.producer_completion() {
                        candidates.push(c);
                    }
                }
                !drop_entry
            });
            Self::filter_unreferenced_events(&entries, candidates)
        };
        let mut shadows = self
            .host_shadows
            .lock()
            .expect("validated index cache host shadow lock");
        shadows.retain(|(geom, _), _| geom.allocation_id != allocation_id);
        drop(shadows);
        drop(state);
        self.retire_terminal_events(&evicted_events);
        Ok(())
    }

    /// Evict all cached certificates and host byte shadows referencing a
    /// retired [`SlabLeaseId`], retiring any terminal producer events that
    /// become unreferenced.
    ///
    /// Leaves `write_gens` (`allocation_id`, `write_gen`, `active_pins`,
    /// `active_write_reservations`) untouched so live sibling granules sharing
    /// the same physical `PoolBlock` keep their generation, pins, and cached
    /// certificates intact.
    pub fn evict_slab_lease(&self, slab_lease: SlabLeaseId) {
        let target = Some(slab_lease);
        let evicted_events = {
            let mut entries = self.entries.lock().expect("validated index cache lock");
            let mut candidates = Vec::new();
            entries.retain(|(inputs, _), cert| {
                let drop_entry = inputs.iter().any(|s| s.geometry.slab_lease == target);
                if drop_entry {
                    if let Some(c) = cert.producer_completion() {
                        candidates.push(c);
                    }
                }
                !drop_entry
            });
            Self::filter_unreferenced_events(&entries, candidates)
        };
        {
            let mut shadows = self
                .host_shadows
                .lock()
                .expect("validated index cache host shadow lock");
            shadows.retain(|(geom, _), _| geom.slab_lease != target);
        }
        self.retire_terminal_events(&evicted_events);
    }

    /// Number of currently cached certificates.
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .expect("validated index cache lock")
            .len()
    }

    /// Number of currently cached host byte shadows.
    pub fn host_shadow_len(&self) -> usize {
        self.host_shadows
            .lock()
            .expect("validated index cache host shadow lock")
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// RAII handle tying a submitted step's published GPU-producer certs and
/// [`ProducerCompletion`] event to [`super::step_graph::StepCompletion`].
pub(crate) struct StepProducerCommitGuard {
    cache: Arc<ValidatedIndexCache>,
    completion: ProducerCompletion,
    written_allocs: Vec<u64>,
    settled: bool,
}

impl StepProducerCommitGuard {
    /// Transition the step's producer event `Pending -> Completed`, and retire
    /// it immediately if all published certs have already been superseded.
    pub(crate) fn mark_completed(mut self) {
        self.settled = true;
        self.cache.status_registry.mark_completed(self.completion);
        let unref = {
            let entries = self.cache.entries.lock().expect("validated index cache lock");
            ValidatedIndexCache::filter_unreferenced_events(&entries, vec![self.completion])
        };
        self.cache.retire_terminal_events(&unref);
    }

    /// Transition the step's producer event `Pending -> Failed`, invalidate all
    /// allocations written by the failed step, and retire the status record.
    pub(crate) fn mark_failed(mut self, reason: &str) {
        self.settled = true;
        self.cache
            .status_registry
            .mark_failed(self.completion, reason.to_owned());
        self.cache
            .invalidate_after_uncertain_submit(&self.written_allocs);
        let unref = {
            let entries = self.cache.entries.lock().expect("validated index cache lock");
            ValidatedIndexCache::filter_unreferenced_events(&entries, vec![self.completion])
        };
        self.cache.retire_terminal_events(&unref);
    }
}

impl Drop for StepProducerCommitGuard {
    fn drop(&mut self) {
        if !self.settled {
            self.settled = true;
            self.cache.status_registry.mark_failed(
                self.completion,
                "step producer commit guard dropped before completion",
            );
            self.cache
                .invalidate_after_uncertain_submit(&self.written_allocs);
            let unref = {
                let entries = self.cache.entries.lock().expect("validated index cache lock");
                ValidatedIndexCache::filter_unreferenced_events(&entries, vec![self.completion])
            };
            self.cache.retire_terminal_events(&unref);
        }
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
            slab_lease: None,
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
    fn elementwise_proof_covers_only_whole_elements_inside_written_view() {
        let codes = ResolvedObligation::NicheEnumValid {
            valid_ranges: vec![(0, 7)],
        };
        let covers = |parent: &ViewGeometryKey, row: &ViewGeometryKey| {
            proof_covers(parent, &codes, row, &codes)
        };
        let mut parent = sample_geometry(19, vec![2, 4]);
        parent.strides = vec![4, 1];
        parent.byte_offset = 256;
        let mut row = sample_geometry(19, vec![4]);
        row.byte_offset = 272;
        assert!(covers(&parent, &row));
        assert!(!covers(&row, &parent));
        for offset in [252, 259, 276, u64::MAX - 3] {
            row.byte_offset = offset;
            assert!(!covers(&parent, &row));
        }
        row.byte_offset = 256;
        row.strides[0] = 2;
        assert!(!covers(&parent, &row));
        row.strides[0] = 1;
        row.repr = representation("i32").unwrap();
        assert!(!covers(&parent, &row));
        row.repr = parent.repr;
        row.byte_len = 4;
        assert!(!covers(&parent, &row));
    }

    #[test]
    fn signed_niche_views_require_unsigned_indices_in_the_common_code_range() {
        let mut producer = sample_geometry(25, vec![8]);
        let mut consumer = sample_geometry(25, vec![4]);
        consumer.repr = representation("i32").unwrap();
        consumer.byte_offset = 16;
        let indices = |bound| ResolvedObligation::IndexBounds {
            bound,
            absent_sentinel: None,
        };
        let optional = ResolvedObligation::IndexBounds {
            bound: 8,
            absent_sentinel: Some(u32::MAX.into()),
        };
        let slots = ResolvedObligation::NicheEnumValid {
            valid_ranges: vec![(0, 7), (u32::MAX.into(), u32::MAX.into())],
        };
        assert!(proof_covers(&producer, &indices(8), &consumer, &slots));
        assert!(proof_covers(&producer, &indices(8), &consumer, &optional));
        assert!(!proof_covers(&producer, &indices(9), &consumer, &slots));
        assert!(!proof_covers(&producer, &optional, &consumer, &optional));
        let all = ResolvedObligation::NicheEnumValid {
            valid_ranges: vec![(0, u32::MAX.into())],
        };
        assert!(proof_covers(&producer, &indices(1 << 31), &consumer, &all));
        assert!(!proof_covers(
            &producer,
            &indices((1 << 31) + 1),
            &consumer,
            &all
        ));
        consumer.byte_offset = 17;
        assert!(!proof_covers(&producer, &indices(8), &consumer, &slots));
        consumer.byte_offset = 0;
        producer.repr = representation("f32").unwrap();
        assert!(!proof_covers(&producer, &indices(8), &consumer, &slots));
    }

    #[test]
    fn cached_indices_cover_sliced_optional_consumers_only_while_pinned_and_current() {
        let cache = ValidatedIndexCache::new();
        let geometry = sample_geometry(24, vec![4]);
        let mut input = InputGenSnapshot {
            write_gen: cache.current_write_gen(geometry.allocation_id),
            geometry,
        };
        let required = ResolvedObligation::IndexBounds {
            bound: 8,
            absent_sentinel: Some(u32::MAX.into()),
        };
        drop(
            cache
                .validate_or_lookup_host(
                    std::slice::from_ref(&input),
                    ResolvedObligation::IndexBounds {
                        bound: 8,
                        absent_sentinel: None,
                    },
                    HostObligationData::Indices(&[0, 3, 7, 2]),
                )
                .unwrap(),
        );
        input.geometry = sample_geometry(24, vec![2]);
        input.geometry.byte_offset = 8;
        assert!(cache
            .pin_and_lookup_resolved(&input, &required, |_| true)
            .unwrap()
            .is_some());
        input.geometry.repr = representation("i32").unwrap();
        let (_, pin) = cache
            .pin_and_lookup_resolved(&input, &required, |_| true)
            .unwrap()
            .expect("the last two indices are covered");
        assert!(cache.bump_write_gen(24).is_err());
        drop(pin);
        input.write_gen = cache.bump_write_gen(24).unwrap();
        assert!(cache
            .pin_and_lookup_resolved(&input, &required, |_| true)
            .unwrap()
            .is_none());
    }

    #[test]
    fn optional_index_population_tracks_the_host_generation() {
        let cache = ValidatedIndexCache::new();
        let geometry = sample_geometry(100, vec![2]);
        let first = InputGenSnapshot { geometry: geometry.clone(), write_gen: cache.current_write_gen(100) };
        let bytes = |words: [i32; 2]| Arc::<[u8]>::from(words.into_iter()
            .flat_map(i32::to_le_bytes).collect::<Vec<_>>());
        assert_eq!(cache.present_indices(&first), None);
        cache.record_host_shadow(first.clone(), bytes([0, -1]));
        assert_eq!(cache.present_indices(&first), Some(1));
        let second = InputGenSnapshot { geometry, write_gen: cache.bump_write_gen(100).unwrap() };
        assert_eq!(cache.present_indices(&first), None);
        assert_eq!(cache.present_indices(&second), None);
        cache.record_host_shadow(second.clone(), bytes([0, 0]));
        assert_eq!(cache.present_indices(&second), Some(2));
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
                &[],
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
                &[],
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
                &[],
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
                &[],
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

    #[test]
    fn same_step_owned_pins_allow_in_order_mutation_while_blocking_foreign_writers() {
        let cache = Arc::new(ValidatedIndexCache::new());
        let other_cache = Arc::new(ValidatedIndexCache::new());
        let alloc_id = 8738u64;
        let geom = sample_geometry(alloc_id, vec![4]);

        let ob0 = ResolvedObligation::IndexBounds {
            bound: 4,
            absent_sentinel: None,
        };
        let key0 = ObligationKey::from_resolved(&ob0);
        let ob1 = ResolvedObligation::IndexBounds {
            bound: 8,
            absent_sentinel: None,
        };
        let key1 = ObligationKey::from_resolved(&ob1);

        // Layer 0 producer stamps cert C0 on alloc 8738.
        let ev0 = cache.status_registry().create_pending_event(QueueSeq {
            queue_id: 1,
            submit_seq: 1,
        });
        let cert0 = cache
            .record_gpu_producer_submission::<&str>(
                Ok(()),
                dummy_entry_id(10),
                ev0,
                WriteCoverageProof::FullDenseRange,
                geom.clone(),
                ob0.clone(),
                &[],
            )
            .expect("layer 0 producer stamps cert0");
        let gen0 = cache.current_write_gen(alloc_id);

        // Layer 0 consumer binds C0 and hands off to an ExecutionHazardPin held by the step.
        let mut step_pins = Vec::new();
        let snap0 = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: gen0,
        };
        let pin0 = cache
            .bind_consumer_cert(
                &cert0,
                &[snap0],
                key0,
                QueueSeq {
                    queue_id: 1,
                    submit_seq: 2,
                },
            )
            .expect("layer 0 consumer binds cert0")
            .handoff_to_execution_hazard();
        step_pins.push(pin0);
        assert_eq!(cache.active_pins(alloc_id), 1);

        // External host mutation MUST fail closed while step_pins holds the pin.
        assert!(matches!(
            cache.bump_write_gen(alloc_id),
            Err(CertError::AllocationPinned {
                allocation_id: 8738,
                active_pins: 1
            })
        ));

        // A pin from a DIFFERENT ValidatedIndexCache must NOT exempt this cache.
        let other_gen = other_cache.current_write_gen(alloc_id);
        let (_, other_guard, _) = other_cache
            .validate_or_lookup_host(
                &[InputGenSnapshot {
                    geometry: geom.clone(),
                    write_gen: other_gen,
                }],
                ob0.clone(),
                HostObligationData::Indices(&[0, 1, 2, 3]),
            )
            .expect("other cache validates");
        let other_pin = other_guard.handoff_to_execution_hazard();
        let ev_bad = cache.status_registry().create_pending_event(QueueSeq {
            queue_id: 1,
            submit_seq: 3,
        });
        assert!(matches!(
            cache.record_gpu_producer_submission::<&str>(
                Ok(()),
                dummy_entry_id(11),
                ev_bad,
                WriteCoverageProof::FullDenseRange,
                geom.clone(),
                ob1.clone(),
                &[other_pin],
            ),
            Err(CertError::AllocationPinned {
                allocation_id: 8738,
                active_pins: 1
            })
        ));

        // Same-step Layer 1 producer mutates alloc 8738 using its own step_pins -> SUCCEEDS!
        let ev1 = cache.status_registry().create_pending_event(QueueSeq {
            queue_id: 1,
            submit_seq: 4,
        });
        let cert1 = cache
            .record_gpu_producer_submission::<&str>(
                Ok(()),
                dummy_entry_id(12),
                ev1,
                WriteCoverageProof::FullDenseRange,
                geom.clone(),
                ob1.clone(),
                &step_pins,
            )
            .expect("same-step layer 1 producer must not self-collide with own pin");
        let gen1 = cache.current_write_gen(alloc_id);
        assert!(gen1 > gen0, "layer 1 mutation must advance write_gen");
        assert_eq!(
            cache.active_pins(alloc_id),
            1,
            "own pin count must be preserved after in-place write_gen bump"
        );

        // Layer 0's stale cert0 MUST be rejected at gen1; Layer 1's cert1 binds cleanly.
        let snap1 = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: gen1,
        };
        assert!(matches!(
            cache.bind_consumer_cert(
                &cert0,
                &[snap1.clone()],
                key0,
                QueueSeq {
                    queue_id: 1,
                    submit_seq: 5,
                },
            ),
            Err(CertError::CertificateMismatch)
        ));
        let pin1 = cache
            .bind_consumer_cert(
                &cert1,
                &[snap1],
                key1,
                QueueSeq {
                    queue_id: 1,
                    submit_seq: 6,
                },
            )
            .expect("layer 1 consumer binds cert1")
            .handoff_to_execution_hazard();
        step_pins.push(pin1);
        assert_eq!(cache.active_pins(alloc_id), 2);

        // Step-end publish_step_gpu_producers with own step_pins succeeds and preserves active_pins.
        let commit = cache
            .publish_step_gpu_producers(
                &[alloc_id],
                &[(
                    dummy_entry_id(12),
                    WriteCoverageProof::FullDenseRange,
                    geom.clone(),
                    ob1.clone(),
                )],
                QueueSeq {
                    queue_id: 1,
                    submit_seq: 7,
                },
                &step_pins,
            )
            .expect("publish_step_gpu_producers with own pins succeeds")
            .expect("commit guard");
        let gen2 = cache.current_write_gen(alloc_id);
        assert!(gen2 > gen1);
        assert_eq!(cache.active_pins(alloc_id), 2);

        // External bump and eviction MUST still fail closed while step_pins are held.
        assert!(matches!(
            cache.bump_write_gen(alloc_id),
            Err(CertError::AllocationPinned {
                allocation_id: 8738,
                active_pins: 2
            })
        ));
        assert!(matches!(
            cache.evict_allocation(alloc_id),
            Err(CertError::AllocationPinned {
                allocation_id: 8738,
                active_pins: 2
            })
        ));

        // If a foreign reader ALSO holds a pin on alloc 8738, publish_step_gpu_producers MUST fail closed!
        let snap2 = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: gen2,
        };
        let (_, foreign_guard) = cache
            .pin_and_lookup(std::slice::from_ref(&snap2), key1, |_| true)
            .expect("foreign pin")
            .expect("published cert1 hit");
        assert_eq!(cache.active_pins(alloc_id), 3);
        assert!(matches!(
            cache.publish_step_gpu_producers(
                &[alloc_id],
                &[],
                QueueSeq {
                    queue_id: 1,
                    submit_seq: 8,
                },
                &step_pins,
            ),
            Err(CertError::AllocationPinned {
                allocation_id: 8738,
                active_pins: 1
            })
        ));

        // Release foreign pin and complete step -> all pins cleanly released to 0.
        drop(foreign_guard);
        commit.mark_completed();
        drop(step_pins);
        assert_eq!(cache.active_pins(alloc_id), 0);
        cache
            .bump_write_gen(alloc_id)
            .expect("external bump succeeds once step finishes");
    }

    #[test]
    fn write_reservation_guard_blocks_foreign_pin_snapshots_and_releases_on_abort_and_commit() {
        let cache = Arc::new(ValidatedIndexCache::new());
        let alloc_id = 9191u64;
        let geom = sample_geometry(alloc_id, vec![4]);
        let ob = ResolvedObligation::IndexBounds {
            bound: 16,
            absent_sentinel: None,
        };
        let key = ObligationKey::from_resolved(&ob);

        // Seed a valid host cert at gen1, then release the temporary guard.
        let gen1 = cache.current_write_gen(alloc_id);
        let snap1 = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: gen1,
        };
        let (_, init_guard, _) = cache
            .validate_or_lookup_host(
                std::slice::from_ref(&snap1),
                ob.clone(),
                HostObligationData::Indices(&[0, 1, 2, 3]),
            )
            .expect("seed host cert");
        drop(init_guard);

        // 1. Acquire RAII WriteReservationGuard before submission.
        let reservation = cache
            .reserve_pre_issue_write_exclusion(&[alloc_id], &[], std::iter::empty())
            .expect("write reservation succeeds when unpinned");

        // While held, a foreign reader attempting `pin_snapshots` (via `pin_and_lookup`)
        // or `pin_allocation` MUST fail closed (closing the TOCTOU window!).
        assert!(
            matches!(
                cache.pin_and_lookup(std::slice::from_ref(&snap1), key, |_| true),
                Err(CertError::AllocationPinned {
                    allocation_id: 9191,
                    active_pins: 1
                })
            ),
            "foreign pin_snapshots MUST be rejected while WriteReservationGuard is held"
        );
        assert!(
            matches!(
                cache.pin_allocation(alloc_id),
                Err(CertError::AllocationPinned {
                    allocation_id: 9191,
                    active_pins: 1
                })
            ),
            "foreign pin_allocation MUST be rejected while WriteReservationGuard is held"
        );
        // Competing writer reservation MUST also fail closed.
        assert!(
            matches!(
                cache.reserve_pre_issue_write_exclusion(&[alloc_id], &[], std::iter::empty()),
                Err(CertError::AllocationPinned {
                    allocation_id: 9191,
                    active_pins: 1
                })
            ),
            "competing write reservation MUST fail closed"
        );

        // 2. Abort path: dropping the guard releases the reservation cleanly.
        drop(reservation);
        let (_, read_guard) = cache
            .pin_and_lookup(std::slice::from_ref(&snap1), key, |_| true)
            .expect("pin_snapshots succeeds cleanly after aborted reservation drops")
            .expect("cached cert still intact after abort");
        drop(read_guard);

        // 3. Commit path: reservation is consumed atomically by publish_step_gpu_producers_with_reservation.
        let reservation2 = cache
            .reserve_pre_issue_write_exclusion(&[alloc_id], &[], std::iter::empty())
            .expect("second write reservation succeeds");
        assert!(
            matches!(
                cache.pin_and_lookup(std::slice::from_ref(&snap1), key, |_| true),
                Err(CertError::AllocationPinned {
                    allocation_id: 9191,
                    active_pins: 1
                })
            ),
            "foreign pin_snapshots rejected before commit"
        );
        let _ = cache
            .publish_step_gpu_producers_with_reservation(
                &[alloc_id],
                &[],
                QueueSeq {
                    queue_id: 1,
                    submit_seq: 1,
                },
                &[],
                Some(reservation2),
            )
            .expect("commit atomically consumes reservation and bumps write_gen");
        let gen2 = cache.current_write_gen(alloc_id);
        assert!(gen2 > gen1, "write_gen must advance on commit");
        // After commit, new pins on the new generation succeed cleanly.
        let post_pin = cache
            .pin_allocation(alloc_id)
            .expect("pin_allocation succeeds cleanly after commit consumes reservation");
        drop(post_pin);
    }

    #[test]
    fn uncertain_submit_invalidation_with_reservation_prevents_old_gen_pin_race() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        let cache = Arc::new(ValidatedIndexCache::new());
        let alloc_id = 9292u64;
        let geom = sample_geometry(alloc_id, vec![4]);
        let ob = ResolvedObligation::IndexBounds {
            bound: 16,
            absent_sentinel: None,
        };
        let key = ObligationKey::from_resolved(&ob);

        let gen1 = cache.current_write_gen(alloc_id);
        let snap1 = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: gen1,
        };
        let (_, init_guard, _) = cache
            .validate_or_lookup_host(
                std::slice::from_ref(&snap1),
                ob.clone(),
                HostObligationData::Indices(&[0, 1, 2, 3]),
            )
            .expect("seed host cert");
        cache.record_host_shadow(snap1.clone(), Arc::from(&[0u8; 16][..]));
        drop(init_guard);

        // Acquire write reservation before uncertain submission.
        let reservation = cache
            .reserve_pre_issue_write_exclusion(&[alloc_id], &[], std::iter::empty())
            .expect("acquire write reservation");

        // Spawn a concurrent reader that hammers `pin_and_lookup` at the OLD
        // snapshot `snap1` across the entire uncertain-invalidation transition.
        // Because `invalidate_after_uncertain_submit_with_reservation` bumps
        // `write_gen` and evicts certs/shadows BEFORE releasing the reservation
        // under the same `write_gens` lock, the reader MUST NEVER succeed at
        // `gen1` (every attempt must either see `AllocationPinned` before
        // invalidation or `StaleGeneration` after invalidation).
        let barrier = Arc::new(Barrier::new(2));
        let done = Arc::new(AtomicBool::new(false));
        let reader_cache = Arc::clone(&cache);
        let reader_barrier = Arc::clone(&barrier);
        let reader_done = Arc::clone(&done);
        let reader_snap = snap1.clone();
        let reader = std::thread::spawn(move || {
            reader_barrier.wait();
            let mut saw_pinned = false;
            let mut saw_stale = false;
            while !reader_done.load(Ordering::Acquire) {
                match reader_cache.pin_and_lookup(std::slice::from_ref(&reader_snap), key, |_| true)
                {
                    Ok(Some(_)) => {
                        panic!("reader pinned stale cert at old gen1 during uncertain invalidation!")
                    }
                    Ok(None) => {
                        panic!("reader pinned old gen1 without StaleGeneration during uncertain invalidation!")
                    }
                    Err(CertError::AllocationPinned { .. }) => saw_pinned = true,
                    Err(CertError::StaleWriteGen { .. }) => {
                        saw_stale = true;
                        break;
                    }
                    Err(other) => panic!("unexpected error: {other:?}"),
                }
            }
            (saw_pinned, saw_stale)
        });

        barrier.wait();
        // Yield briefly so the reader actively contends while the reservation is held.
        std::thread::yield_now();
        cache.invalidate_after_uncertain_submit_with_reservation(&[alloc_id], reservation);
        done.store(true, Ordering::Release);
        let (_saw_pinned, _saw_stale) = reader.join().expect("reader thread");

        // Post-invalidation state: generation advanced, stale cert and host shadow evicted,
        // reservation released so fresh pins at the new generation succeed.
        let gen2 = cache.current_write_gen(alloc_id);
        assert!(gen2 > gen1, "write_gen must advance on uncertain invalidation");
        assert!(
            cache.host_shadow(&snap1).is_none(),
            "stale host shadow must be evicted"
        );
        assert!(
            matches!(
                cache.pin_and_lookup(std::slice::from_ref(&snap1), key, |_| true),
                Err(CertError::StaleWriteGen { .. })
            ),
            "old snapshot must be rejected as StaleGeneration"
        );
        let post_pin = cache
            .pin_allocation(alloc_id)
            .expect("reservation must be released after uncertain invalidation");
        drop(post_pin);
    }

    #[test]
    fn slab_lease_outstanding_fence_and_bounded_stale_retirement() {
        let cache = Arc::new(ValidatedIndexCache::new());
        let alloc_id = 777;
        let ob = ResolvedObligation::IndexBounds {
            bound: 16,
            absent_sentinel: None,
        };
        let lease1 = SlabLeaseId::new(10).unwrap();
        let mut geom1 = sample_geometry(alloc_id, vec![4]);
        geom1.slab_lease = Some(lease1);

        // Publish a Pending GPU producer cert for lease1 (simulating an in-flight fence).
        let commit = cache
            .publish_step_gpu_producers(
                &[alloc_id],
                &[(
                    dummy_entry_id(1),
                    WriteCoverageProof::FullDenseRange,
                    geom1.clone(),
                    ob.clone(),
                )],
                QueueSeq {
                    queue_id: 1,
                    submit_seq: 1,
                },
                &[],
            )
            .expect("publish lease1 gpu producer")
            .expect("commit guard");
        assert_eq!(cache.status_registry().pending_event_count(), 1);
        assert_eq!(cache.len(), 1);

        // While the fence is Pending, evicting lease1 drops its cached cert
        // without prematurely retiring the Pending status record.
        cache.evict_slab_lease(lease1);
        assert_eq!(cache.len(), 0);
        assert_eq!(
            cache.status_registry().pending_event_count(),
            1,
            "Pending producer event must remain tracked until settled"
        );

        // Once the fence completes, the unreferenced event retires immediately.
        commit.mark_completed();
        assert_eq!(cache.status_registry().pending_event_count(), 0);
        assert_eq!(
            cache.status_registry().event_count(),
            0,
            "completed unreferenced producer event must retire cleanly"
        );

        // Recycle the same (alloc_id, offset=0) across 64 monotonic leases while keeping
        // a sibling granule at offset=65536 alive. Cache and shadow counts stay O(1).
        let sib_lease = SlabLeaseId::new(11).unwrap();
        let mut geom_sib = sample_geometry(alloc_id, vec![4]);
        geom_sib.byte_offset = 65536;
        geom_sib.slab_lease = Some(sib_lease);
        let gen = cache.current_write_gen(alloc_id);
        let snap_sib = InputGenSnapshot {
            geometry: geom_sib.clone(),
            write_gen: gen,
        };
        let (_cert_sib, guard_sib, hit_sib) = cache
            .validate_or_lookup_host(
                std::slice::from_ref(&snap_sib),
                ob.clone(),
                HostObligationData::Indices(&[4, 5, 6, 7]),
            )
            .expect("validate sibling");
        assert!(!hit_sib);
        cache.record_host_shadow(snap_sib.clone(), Arc::from(&[4u8; 16][..]));
        drop(guard_sib);

        for raw in 100u64..164u64 {
            let mut geom_n = sample_geometry(alloc_id, vec![4]);
            geom_n.slab_lease = Some(SlabLeaseId::new(raw).unwrap());
            let snap_n = InputGenSnapshot {
                geometry: geom_n,
                write_gen: gen,
            };
            let (_c, g, hit) = cache
                .validate_or_lookup_host(
                    std::slice::from_ref(&snap_n),
                    ob.clone(),
                    HostObligationData::Indices(&[0, 1, 2, 3]),
                )
                .expect("validate recycled lease");
            assert!(!hit, "fresh recycled lease {raw} must miss");
            cache.record_host_shadow(snap_n, Arc::from(&[0u8; 16][..]));
            drop(g);
            assert_eq!(
                cache.len(),
                2,
                "only latest recycled lease + live sibling must remain cached"
            );
            assert_eq!(
                cache.host_shadow_len(),
                2,
                "only latest recycled lease + live sibling host shadows must remain"
            );
        }

        // Live sibling must still warm-hit and retain its host shadow.
        let (_c, g, hit) = cache
            .validate_or_lookup_host(
                std::slice::from_ref(&snap_sib),
                ob,
                HostObligationData::Indices(&[4, 5, 6, 7]),
            )
            .expect("sibling warm hit");
        assert!(hit, "live sibling granule must remain warm-cached");
        assert!(cache.host_shadow(&snap_sib).is_some());
        drop(g);
    }
}
