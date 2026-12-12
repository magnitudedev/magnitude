//! Ordered moves: byte copies between a device's allocations and 8-byte
//! word writes into them, run as device work in submission order, after the
//! work already submitted that uses their hazard domain and before the work
//! submitted after, so their submitter spends only the enqueue. A granule
//! pool's vacate is one: slabs copied into another block's granules and the
//! stores' tables repointed to them, beside the flights in flight
//! (`crate::pool`).
//!
//! | Backend | Moves |
//! |---|---|
//! | CUDA | the compute stream, after the fill stream's work they follow by what they touch (`Allocation::queue_order`): a `cuMemcpyDtoDAsync` per copy, two `cuMemsetD32Async` per word, the value carried in the call |
//! | Vulkan | one queue submission: a `vkCmdCopyBuffer` per copy and a `vkCmdUpdateBuffer` per word, the value carried in the command buffer, between barriers (`seismic_vulkan::direct::DirectBatch::transfer`) |
//! | CPU | its native work completes as it is submitted, so none is in flight: copied and written on the calling thread, as its native work runs |
//! | Metal | none formed: every storage is host-addressed, and the host copies and writes once the work using the domain has ended (host write access), the one backend whose moves wait for it |
//!
//! Moves are recorded as a writing use of their domain on the compute
//! queue: host access to it, the release of what lies in it, and native
//! work of the other queue order after them as after any native work.

use super::{IssuedWork, NativeQueue};
use crate::api::device::DeviceInner;
use crate::backends::OpenedKind;
use crate::completion::{Committed, DeviceCompletion, RouteSubmission};
use crate::driver::{Allocation, DeviceQueue};
use seismic_compiler::errors::ExecutionError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// One step of ordered moves ([`submit`]), each in its moves' hazard
/// domain: a move's copies come before its words.
pub(crate) enum MoveStep<'a> {
    /// `bytes` bytes of `source` from `source_offset` into `destination`
    /// from `destination_offset`.
    Copy { source: &'a Arc<Allocation>, source_offset: u64, destination: &'a Arc<Allocation>, destination_offset: u64, bytes: u64 },
    /// The 8-byte-aligned word at byte `offset` of `destination` set to
    /// `value`, whole: no reader ordered by the domain sees it half
    /// written.
    Word { destination: &'a Arc<Allocation>, offset: u64, value: u64 },
}

impl MoveStep<'_> {
    /// Every byte it touches lies in its allocations, and a word is
    /// aligned; else an invariant violation.
    fn check(&self, domain: &Arc<Allocation>) {
        let within = |allocation: &Arc<Allocation>, offset: u64, bytes: u64| {
            assert!(
                allocation.shares_access_with(domain),
                "invariant violated: an ordered move touches an allocation outside its hazard domain"
            );
            assert!(
                offset.checked_add(bytes).is_some_and(|end| end <= allocation.bytes()),
                "invariant violated: an ordered move of {bytes} bytes at {offset} exceeds its {}-byte allocation",
                allocation.bytes()
            );
        };
        match *self {
            Self::Copy { source, source_offset, destination, destination_offset, bytes } => {
                within(source, source_offset, bytes);
                within(destination, destination_offset, bytes);
            }
            Self::Word { destination, offset, .. } => {
                within(destination, offset, 8);
                assert!(offset % 8 == 0, "invariant violated: an ordered word at {offset} is not 8-byte aligned");
            }
        }
    }

    /// Run on the host, which addresses the storage: a copy or a word store.
    ///
    /// # Safety
    /// Nothing else accesses the bytes it writes meanwhile, but readers of
    /// a word, which read it whole.
    unsafe fn run_on_host(&self) {
        let at = |allocation: &Allocation, offset: u64| {
            let base = allocation
                .storage()
                .host_address()
                .expect("invariant violated: host-run moves touch storage the host does not address");
            // SAFETY: within the allocation, checked by `check`.
            unsafe { base.as_ptr().add(offset as usize) }
        };
        match *self {
            // SAFETY: both ranges lie in live allocations (`check`); a
            // pool's moves copy between distinct granules.
            Self::Copy { source, source_offset, destination, destination_offset, bytes } => unsafe {
                std::ptr::copy(at(source, source_offset), at(destination, destination_offset), bytes as usize)
            },
            // SAFETY: an aligned word of a live allocation, which device
            // work reads whole.
            Self::Word { destination, offset, value } => unsafe {
                AtomicU64::from_ptr(at(destination, offset).cast()).store(value, Ordering::Release)
            },
        }
    }
}

/// Pre-acquired permit held outside `Slots::slabs` and `device.native.order`:
/// - On Metal: host write permit draining device work on `domain` before
///   copying on the host.
/// - On CUDA: exclusive `HostGatedDrainGuard` ensuring no host-gated
///   `WAIT_VALUE_32` flight is active (or starts during `Slots::adopt`
///   Phases 2–4), acquired outside `device.native.order` to preserve strict
///   lock ordering.
/// - On Vulkan / CPU: empty (Vulkan enforces host-gate checks atomically
///   inside `Device::submit_with_if_unheld`).
pub(crate) struct MovePermit<'a> {
    #[cfg(target_os = "macos")]
    host: Option<crate::driver::AllocationPermit>,
    cuda_no_host_gated: Option<seismic_cuda::HostGatedDrainGuard<'a>>,
}

/// Outcome of a non-blocking move submission ([`try_submit_prepared`]).
pub(crate) enum MoveOutcome {
    /// Moves were submitted (or completed synchronously on the host).
    Submitted(Option<Arc<dyn DeviceCompletion>>),
    /// A host-gated submission is currently parked on the compute queue, so
    /// enqueueing moves now would trap an `AdoptFence` behind that gate and
    /// deadlock any gate-answering consumer calling `wait_adopted()`.
    Deferred,
}

/// Acquire any pre-submission permit needed before locking `Slots::slabs` or
/// `device.native.order`:
/// - Metal: drains device work on `domain` via `domain.acquire(true)`.
/// - CUDA: waits for active host-gated `WAIT_VALUE_32` flights via
///   `drain_host_gated_flights()`.
pub(crate) fn prepare<'a>(
    device: &'a Arc<DeviceInner>,
    domain: &Arc<Allocation>,
) -> Result<MovePermit<'a>, ExecutionError> {
    #[cfg(target_os = "macos")]
    if matches!(device.kind, OpenedKind::Metal(_)) {
        return Ok(MovePermit { host: Some(domain.acquire(true)?), cuda_no_host_gated: None });
    }
    let _ = domain;
    let cuda_no_host_gated = match &device.kind {
        OpenedKind::Cuda(opened) => Some(opened.service().drain_host_gated_flights()),
        _ => None,
    };
    Ok(MovePermit {
        #[cfg(target_os = "macos")]
        host: None,
        cuda_no_host_gated,
    })
}

/// Non-blocking variant of [`prepare`] for `Slots::adopt`: returns `Ok(None)`
/// immediately if a host-gated flight is currently parked/active on CUDA or
/// Vulkan so non-blocking pool compaction (`Pool::return_freed`) defers
/// cleanly without blocking or enqueueing behind a parked host gate.
pub(crate) fn try_prepare<'a>(
    device: &'a Arc<DeviceInner>,
    domain: &Arc<Allocation>,
) -> Result<Option<MovePermit<'a>>, ExecutionError> {
    #[cfg(target_os = "macos")]
    if matches!(device.kind, OpenedKind::Metal(_)) {
        return Ok(Some(MovePermit { host: Some(domain.acquire(true)?), cuda_no_host_gated: None }));
    }
    let _ = domain;
    match &device.kind {
        OpenedKind::Cuda(opened) => match opened.service().try_drain_host_gated_flights() {
            Some(guard) => Ok(Some(MovePermit {
                #[cfg(target_os = "macos")]
                host: None,
                cuda_no_host_gated: Some(guard),
            })),
            None => Ok(None),
        },
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            if opened.service().has_parked_host_gate() {
                return Ok(None);
            }
            Ok(Some(MovePermit { cuda_no_host_gated: None }))
        }
        OpenedKind::Cpu(_) => Ok(Some(MovePermit {
            #[cfg(target_os = "macos")]
            host: None,
            cuda_no_host_gated: None,
        })),
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => unreachable!("handled above"),
    }
}

/// Run `steps`, in order (every copy before every word), after the device
/// work submitted before that uses
/// `domain`'s hazard domain and before any submitted after (the module
/// documentation): every step's allocations lie in that domain. Never
/// waits for device work but on Metal (and active CUDA host-gated flights).
/// The moves' completion where they run on the device, which every later use
/// of the domain follows; none where they completed on return. Refused,
/// nothing run, where nothing could be issued.
///
/// # Panics
/// Where issuing failed after part of the moves was issued (each backend's
/// encoder): that part runs on, and what the moves' callers hold no longer
/// describes the domain.
pub(crate) fn submit(
    device: &Arc<DeviceInner>,
    domain: &Arc<Allocation>,
    steps: &[MoveStep<'_>],
) -> Result<Option<Arc<dyn DeviceCompletion>>, ExecutionError> {
    let permit = prepare(device, domain)?;
    submit_prepared(device, domain, steps, &permit)
}

/// Like [`submit`], using a [`MovePermit`] already obtained from [`prepare`].
pub(crate) fn submit_prepared(
    device: &Arc<DeviceInner>,
    domain: &Arc<Allocation>,
    steps: &[MoveStep<'_>],
    permit: &MovePermit<'_>,
) -> Result<Option<Arc<dyn DeviceCompletion>>, ExecutionError> {
    #[cfg(not(target_os = "macos"))]
    let mode = super::vulkan::MoveSubmitMode::Normal;
    match submit_with_mode(
        device,
        domain,
        steps,
        permit,
        #[cfg(not(target_os = "macos"))]
        mode,
    )? {
        MoveOutcome::Submitted(completion) => Ok(completion),
        MoveOutcome::Deferred => unreachable!("MoveSubmitMode::Normal never defers"),
    }
}

/// Non-blocking submission for `Slots::adopt` Phase 2 (`MoveStep::Copy`),
/// using a [`MovePermit`] obtained from [`try_prepare`]. On Vulkan, checks
/// atomically under `Device::queue()` that no host-gated submission is parked
/// before committing; returns [`MoveOutcome::Deferred`] without touching
/// `domain`'s recorded uses if a host gate parked concurrently.
pub(crate) fn try_submit_prepared(
    device: &Arc<DeviceInner>,
    domain: &Arc<Allocation>,
    steps: &[MoveStep<'_>],
    permit: &MovePermit<'_>,
) -> Result<MoveOutcome, ExecutionError> {
    submit_with_mode(
        device,
        domain,
        steps,
        permit,
        #[cfg(not(target_os = "macos"))]
        super::vulkan::MoveSubmitMode::IfUnheld,
    )
}

/// Submission for `Slots::adopt` Phase 4 (`MoveStep::Word` table repoint)
/// under the same [`MovePermit`] acquired before Phase 2. On Vulkan, skips
/// `wait_held_room` backpressure so table repoints never stall while
/// `AdoptFence` is `Pending`.
pub(crate) fn submit_words_prepared(
    device: &Arc<DeviceInner>,
    domain: &Arc<Allocation>,
    steps: &[MoveStep<'_>],
    permit: &MovePermit<'_>,
) -> Result<Option<Arc<dyn DeviceCompletion>>, ExecutionError> {
    match submit_with_mode(
        device,
        domain,
        steps,
        permit,
        #[cfg(not(target_os = "macos"))]
        super::vulkan::MoveSubmitMode::NoHeldWait,
    )? {
        MoveOutcome::Submitted(completion) => Ok(completion),
        MoveOutcome::Deferred => unreachable!("MoveSubmitMode::NoHeldWait never defers"),
    }
}

fn submit_with_mode(
    device: &Arc<DeviceInner>,
    domain: &Arc<Allocation>,
    steps: &[MoveStep<'_>],
    permit: &MovePermit<'_>,
    #[cfg(not(target_os = "macos"))] vulkan_mode: super::vulkan::MoveSubmitMode,
) -> Result<MoveOutcome, ExecutionError> {
    device.ran_work();
    for step in steps {
        step.check(domain);
    }
    assert!(
        !steps.windows(2).any(|pair| matches!(pair, [MoveStep::Word { .. }, MoveStep::Copy { .. }])),
        "invariant violated: ordered moves' copies come before their words"
    );
    #[cfg(target_os = "macos")]
    if matches!(device.kind, OpenedKind::Metal(_)) {
        assert!(permit.host.is_some(), "invariant violated: Metal moves require a host write permit");
        for step in steps {
            // SAFETY: `permit.host` excludes every other access to the domain.
            unsafe { step.run_on_host() };
        }
        return Ok(MoveOutcome::Submitted(None));
    }
    if matches!(device.kind, OpenedKind::Cuda(_)) {
        assert!(
            permit.cuda_no_host_gated.is_some(),
            "invariant violated: CUDA moves require a pre-acquired host-gated drain guard outside native.order"
        );
    }
    // Owns retirement until the moves are recorded, as a native
    // submission's: unwinding waits for issued work before releasing.
    let mut issued = IssuedWork(None);
    // Host access is excluded while the moves are encoded; device work is
    // not waited for.
    let device_permit = domain.acquire_for_device(true);
    let _order = device.native.order.lock().expect("native submission order lock is never poisoned");
    let queue = NativeQueue::Compute;
    let after = domain.queue_order(queue, true)?;
    let Some(committed) = encode_with_mode(
        device,
        &after,
        steps,
        #[cfg(not(target_os = "macos"))]
        vulkan_mode,
    )?
    else {
        drop(device_permit);
        return Ok(MoveOutcome::Deferred);
    };
    let route = issued.0.insert(Arc::new(RouteSubmission::Committed(committed)));
    let completion: Arc<dyn DeviceCompletion> = route.clone();
    domain.record_device_use(DeviceQueue::Native(queue), completion.clone(), true);
    drop(device_permit);
    drop(issued.take());
    Ok(MoveOutcome::Submitted(Some(completion)))
}

/// Like [`submit`], across steps whose allocations may belong to multiple
/// hazard domains (for example a slab store's pool domain and its fixed lent
/// region domains during step-boundary slot permutation). Acquires permits and
/// records device uses on every distinct domain in canonical
/// [`Allocation::access_identity`] order so multi-domain submissions can never
/// deadlock.
pub(crate) fn submit_multi_domain(
    device: &Arc<DeviceInner>,
    domains: &[&Arc<Allocation>],
    steps: &[MoveStep<'_>],
) -> Result<Option<Arc<dyn DeviceCompletion>>, ExecutionError> {
    if steps.is_empty() {
        return Ok(None);
    }
    let mut distinct: Vec<&Arc<Allocation>> = Vec::with_capacity(domains.len());
    for &domain in domains {
        if !distinct.iter().any(|existing| existing.shares_access_with(domain)) {
            distinct.push(domain);
        }
    }
    distinct.sort_by_key(|allocation| allocation.access_identity());
    for step in steps {
        let within = |allocation: &Arc<Allocation>, offset: u64, bytes: u64| {
            assert!(
                distinct.iter().any(|domain| allocation.shares_access_with(domain)),
                "invariant violated: a multi-domain move touches an allocation outside its declared domains"
            );
            assert!(
                offset.checked_add(bytes).is_some_and(|end| end <= allocation.bytes()),
                "invariant violated: a multi-domain move of {bytes} bytes at {offset} exceeds its {}-byte allocation",
                allocation.bytes()
            );
        };
        match *step {
            MoveStep::Copy { source, source_offset, destination, destination_offset, bytes } => {
                within(source, source_offset, bytes);
                within(destination, destination_offset, bytes);
            }
            MoveStep::Word { destination, offset, .. } => {
                within(destination, offset, 8);
                assert!(offset % 8 == 0, "invariant violated: an ordered word at {offset} is not 8-byte aligned");
            }
        }
    }
    assert!(
        !steps.windows(2).any(|pair| matches!(pair, [MoveStep::Word { .. }, MoveStep::Copy { .. }])),
        "invariant violated: ordered moves' copies come before their words"
    );
    device.ran_work();
    #[cfg(target_os = "macos")]
    if matches!(device.kind, OpenedKind::Metal(_)) {
        let mut permits = Vec::with_capacity(distinct.len());
        for domain in &distinct {
            permits.push(domain.acquire(true)?);
        }
        for step in steps {
            // SAFETY: `permits` exclude every other access to all touched domains.
            unsafe { step.run_on_host() };
        }
        drop(permits);
        return Ok(None);
    }
    let _cuda_no_host_gated = match &device.kind {
        OpenedKind::Cuda(opened) => Some(opened.service().drain_host_gated_flights()),
        _ => None,
    };
    let mut issued = IssuedWork(None);
    let permits: Vec<_> = distinct.iter().map(|domain| domain.acquire_for_device(true)).collect();
    let _order = device.native.order.lock().expect("native submission order lock is never poisoned");
    let queue = NativeQueue::Compute;
    let mut after = Vec::new();
    for domain in &distinct {
        after.extend(domain.queue_order(queue, true)?);
    }
    let route = issued.0.insert(Arc::new(RouteSubmission::Committed(encode(device, &after, steps)?)));
    let completion: Arc<dyn DeviceCompletion> = route.clone();
    for domain in &distinct {
        domain.record_device_use(DeviceQueue::Native(queue), completion.clone(), true);
    }
    drop(permits);
    drop(issued.take());
    Ok(Some(completion))
}

/// Encode `steps` on the device's compute queue, after `after` (the other
/// native queue's work they follow): refused where none of them was
/// issued.
fn encode(device: &Arc<DeviceInner>, after: &[Arc<dyn DeviceCompletion>], steps: &[MoveStep<'_>]) -> Result<Committed, ExecutionError> {
    encode_with_mode(
        device,
        after,
        steps,
        #[cfg(not(target_os = "macos"))]
        super::vulkan::MoveSubmitMode::Normal,
    )
    .map(|committed| committed.expect("MoveSubmitMode::Normal always commits"))
}

fn encode_with_mode(
    device: &Arc<DeviceInner>,
    after: &[Arc<dyn DeviceCompletion>],
    steps: &[MoveStep<'_>],
    #[cfg(not(target_os = "macos"))] vulkan_mode: super::vulkan::MoveSubmitMode,
) -> Result<Option<Committed>, ExecutionError> {
    match &device.kind {
        OpenedKind::Cpu(_) => {
            assert!(after.is_empty(), "invariant violated: the CPU runs native work on one queue");
            let start = super::trace::host_seconds();
            for step in steps {
                // SAFETY: the device permit excludes host access, and the
                // CPU's native work, complete as submitted, runs none.
                unsafe { step.run_on_host() };
            }
            Ok(Some(Committed::Cpu { outcome: Ok(()), interval: (start, super::trace::host_seconds()), launches: None }))
        }
        OpenedKind::Cuda(opened) => super::cuda::encode_moves(opened.service(), after, steps, |allocation, offset| {
            device.allocation_address(allocation, offset)
        })
        .map(Some),
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            super::vulkan::encode_moves_with(opened.service(), device.device_id(), after, steps, vulkan_mode)
        }
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => unreachable!("Metal's moves run on the host"),
    }
}
