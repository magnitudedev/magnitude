//! Device-scoped runtime ownership of streamed expert ring leases. Each
//! binding exposes its checked payload contract. Ring instances share the
//! bank's reaper, so a live lease can safely outlast a ring handle.

use std::sync::{Arc, RwLock};

use magnitude_kernels::entries;
use seismic::kernel::{ChannelAbi, ChannelError, DeviceReaper, RingHandle};

/// Default number of physical ring records per streamed expert ring protocol
/// for unit tests and single-layer fixtures. Production banks size every ring
/// via [`ring_records_for_bank`].
pub(crate) const DEFAULT_RING_RECORDS: u32 = 8;

/// Compute the physical record capacity for streamed expert rings given
/// `streamed_layers` and `in_flight_depth` (minimum 2 for A/B pipelining).
///
/// Guarantees `>= streamed_layers * in_flight_depth.max(2)`, rounded up to a
/// power of two (at least [`DEFAULT_RING_RECORDS`]), so a 40-layer or
/// 64-layer MoE with double-buffered A/B steps never wraps onto an in-use
/// physical record.
pub(crate) fn ring_records_for_bank(streamed_layers: usize, in_flight_depth: usize) -> u32 {
    let depth = in_flight_depth.max(2);
    let required = streamed_layers
        .saturating_mul(depth)
        .max(DEFAULT_RING_RECORDS as usize);
    let pow2 = required
        .checked_next_power_of_two()
        .unwrap_or(u32::MAX as usize);
    u32::try_from(pow2).unwrap_or(u32::MAX)
}

/// Which of the five `computations/routed.seismic` async ring protocols a slot
/// lease or ring handle belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RingKind {
    /// Decode file-miss landing (`FileBundle` / `routed_land`).
    FileLanding,
    /// Scratch-round incremental streaming (`RoundBundle` / `routed_round`, `routed_scratch_grids`).
    ScratchRound,
    /// CPU-sited decode offload answers (`SitePayload` / `routed_site_request`).
    CpuSite,
    /// 3-tier decode host staging wakeups (`StagePayload` / `routed_stage_host`).
    HostStage,
    /// Scratch-served step histogram requests (`ScratchAskPayload` / `routed_scratch_request`).
    ScratchAsk,
}

impl RingKind {
    pub(crate) const ALL: [Self; 5] = [
        Self::FileLanding,
        Self::ScratchRound,
        Self::CpuSite,
        Self::HostStage,
        Self::ScratchAsk,
    ];

    fn channel_abi(self) -> ChannelAbi {
        match self {
            Self::FileLanding => entries::routed_route_streamed::Entry::file_ring_abi(),
            Self::ScratchRound => entries::routed_round::Entry::round_ring_abi(),
            Self::CpuSite => entries::routed_site_request::Entry::site_ring_abi(),
            Self::HostStage => entries::routed_stage_host::Entry::stage_ring_abi(),
            Self::ScratchAsk => entries::routed_scratch_request::Entry::scratch_ring_abi(),
        }
    }
}

/// Device-scoped runtime owner of the [`DeviceReaper`] and typed
/// [`RingHandle`] set for streamed expert slots.
pub(crate) struct ExpertTransportRings {
    reaper: Arc<DeviceReaper>,
    file_landing: RwLock<RingHandle>,
    scratch_round: RwLock<RingHandle>,
    cpu_site: RwLock<RingHandle>,
    host_stage: RwLock<RingHandle>,
    scratch_ask: RwLock<RingHandle>,
}

impl ExpertTransportRings {
    /// Construct a fresh ring transport set backed by one shared
    /// [`DeviceReaper`] with `record_count` physical slots per ring.
    pub(crate) fn new(record_count: u32) -> Self {
        let records = record_count.max(1);
        let reaper = Arc::new(DeviceReaper::new());
        let make = |kind: RingKind| -> RwLock<RingHandle> {
            let handle = RingHandle::new(records, kind.channel_abi(), Arc::clone(&reaper))
                .expect("canonical RingKind ChannelAbi is valid by construction");
            RwLock::new(handle)
        };
        Self {
            file_landing: make(RingKind::FileLanding),
            scratch_round: make(RingKind::ScratchRound),
            cpu_site: make(RingKind::CpuSite),
            host_stage: make(RingKind::HostStage),
            scratch_ask: make(RingKind::ScratchAsk),
            reaper,
        }
    }

    fn slot_lock(&self, kind: RingKind) -> &RwLock<RingHandle> {
        match kind {
            RingKind::FileLanding => &self.file_landing,
            RingKind::ScratchRound => &self.scratch_round,
            RingKind::CpuSite => &self.cpu_site,
            RingKind::HostStage => &self.host_stage,
            RingKind::ScratchAsk => &self.scratch_ask,
        }
    }

    /// Clone a lightweight [`RingHandle`] for `kind` (zero blocking destructor).
    pub(crate) fn ring(&self, kind: RingKind) -> RingHandle {
        self.slot_lock(kind)
            .read()
            .expect("ring handle lock")
            .clone()
    }

    /// Non-blocking poll across all five expert streaming rings, reclaiming
    /// completed leases from [`DeviceReaper`] and resetting finished slots to
    /// `Free`.
    pub(crate) fn poll_reclaim(&self) -> usize {
        let mut reclaimed = 0usize;
        for kind in RingKind::ALL {
            reclaimed += self.ring(kind).poll_reclaim();
        }
        reclaimed
    }

    /// Drain and reincarnate ring `kind` with a fresh `ring_instance_id` on
    /// epoch exhaustion. Fails closed with [`ChannelError::ActiveLeasesRemaining`]
    /// if any lease on the current ring instance is still unreclaimed.
    pub(crate) fn drain_and_reincarnate(&self, kind: RingKind) -> Result<RingHandle, ChannelError> {
        let mut guard = self.slot_lock(kind).write().expect("ring handle lock");
        let next = guard.drain_and_reincarnate()?;
        *guard = next.clone();
        Ok(next)
    }

    /// Total unreclaimed leases currently tracked by [`DeviceReaper`].
    pub(crate) fn pending_leases(&self) -> usize {
        self.reaper.pending_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::kernel::PeekStatus;
    use crate::experts::transport::ExpertTransport;

    #[test]
    fn expert_rings_enforce_monotonic_prefix_projection_seal_and_reincarnation() {
        let transport = ExpertTransport::new_registry_only();
        let rings = transport.stream_rings();
        assert_eq!(rings.pending_leases(), 0);

        // Claim slot 0 on FileLanding ring.
        let ring = rings.ring(RingKind::FileLanding);
        let (lease, owner) = ring.instance().signal_record(0, Vec::new()).expect("signal slot 0");
        let key = lease.key();
        assert_eq!(rings.pending_leases(), 1);
        assert_eq!(ring.peek(key), PeekStatus::Pending);

        // Incremental prefix publish: staged=3, followed=true, complete=false.
        let w1 = ring.instance()
            .publish_prefix(key, 3, true, false)
            .expect("publish prefix 3");
        assert_eq!(w1.ready_items(), 3);
        assert!(w1.is_followed());
        assert!(!w1.is_complete());
        assert_eq!(
            ring.peek(key),
            PeekStatus::Answered {
                staged: 3,
                followed: true
            }
        );

        // Non-monotonic prefix must fail closed.
        assert!(matches!(
            ring.instance().publish_prefix(key, 2, true, false),
            Err(ChannelError::NonMonotonicPrefix { prev: 3, next: 2 })
        ));

        // Projection borrow succeeds while unsealed, then blocks new projections after retire.
        let proj = owner
            .try_acquire_projection()
            .expect("projection allowed before retire");
        assert_eq!(owner.active_projections(), 1);

        // Reincarnation must fail closed while active lease remains.
        assert!(matches!(
            rings.drain_and_reincarnate(RingKind::FileLanding),
            Err(ChannelError::ActiveLeasesRemaining { count: 1 })
        ));

        assert_eq!(ring.instance().complete_device_signal(lease), 0);
        assert!(owner.is_sealed_for_new_consumers());
        assert!(
            owner.try_acquire_projection().is_none(),
            "sealed lease must reject new projections"
        );
        drop(proj);
        assert_eq!(owner.active_projections(), 0);
        assert_eq!(rings.poll_reclaim(), 1);
        assert_eq!(rings.pending_leases(), 0);
    }

    #[test]
    fn routed_streaming_kernels_prepare_on_cpu_via_device_prepare_kernel() {
        let devices = seismic::Devices::discover(&[]).expect("discover devices");
        let device = crate::test_support::open_backend(&devices, seismic::BackendName::Cpu)
            .expect("open CPU backend");
        use magnitude_kernels::entries::{routed_group, routed_pass_map, routed_step};
        let precision = seismic::PrecisionContract::Exact;
        let step = device
            .prepare_kernel::<routed_step::Entry>(&routed_step::Spec {
                precision: precision.clone(),
            })
            .unwrap();
        let group = device
            .prepare_kernel::<routed_group::Entry>(&routed_group::Spec {
                precision: precision.clone(),
            })
            .unwrap();
        let map = device
            .prepare_kernel::<routed_pass_map::Entry>(&routed_pass_map::Spec { precision })
            .unwrap();
        // Preparation checks the contracts. A concrete window selects
        // each CPU executable without issuing the producer or consumer.
        use seismic::kernel::{CertifiedTensor, CompiledKernel, DirectEntry};
        use seismic::{Charges, Element, Tensor};
        fn check<E: DirectEntry>(
            kernel: &CompiledKernel<E>,
            args: &E::Args<'_>,
            dims: &[(&'static str, u64)],
        ) where
            for<'a> E::OutputArgs<'a>: Default,
        {
            assert!(kernel.formed().is_none());
            let outputs = Default::default();
            let (_, selected, _) = kernel.encode(args, Some(&outputs), dims).unwrap();
            assert_eq!(selected.prepared().entry_name(), E::ENTRY_NAME);
            assert!(!selected.launch_keys().is_empty());
        }
        let charges = Charges::tally(&device);
        let words = |element, shape: &[u64]| Tensor::zeros(&charges, element, shape).unwrap();
        check(&step, &routed_step::Args {
            front_mask: 2,
            guesses: &words(Element::u32(), &[2, 2]),
            guess_kinds: &mut words(Element::u32(), &[1]),
        }, &[]);
        check(&group, &routed_group::Args {
            first: 0,
            active_rows: 2,
            routes: CertifiedTensor::host(&words(Element::i32(), &[2, 1])),
            counts: &mut words(Element::u32(), &[2]),
            order: &mut words(Element::i32(), &[2, 2]),
            inverse: &mut words(Element::i32(), &[2, 1]),
            blocks: &mut words(Element::u32(), &[2]),
            used: &mut words(Element::u32(), &[1]),
        }, &[]);
        check(&map, &routed_pass_map::Args {
            bank_map: CertifiedTensor::host(&words(Element::i32(), &[2])),
            window: CertifiedTensor::host(&words(Element::i32(), &[2])),
            resolved: &mut words(Element::i32(), &[2]),
        }, &[("R", 1), ("S", 1)]);
        assert!(!group.bind_obligations().is_empty());
    }

    #[test]
    fn producers_sharing_a_ring_have_identical_checked_payloads() {
        for protocol in [
            RingKind::FileLanding,
            RingKind::ScratchRound,
            RingKind::CpuSite,
            RingKind::HostStage,
            RingKind::ScratchAsk,
        ] {
            assert!(
                !protocol.channel_abi().payload_planes.is_empty(),
                "{protocol:?}"
            );
        }
        assert_eq!(
            RingKind::FileLanding.channel_abi(),
            entries::routed_select_streamed::Entry::file_ring_abi()
        );
        assert_eq!(
            RingKind::ScratchRound.channel_abi(),
            entries::routed_scratch_grids::Entry::ring_abi()
        );
        assert_eq!(
            RingKind::ScratchRound.channel_abi(),
            entries::routed_seed_commit::Entry::ring_abi()
        );
    }

    #[test]
    fn routed_land_file_landing_ring_handles_40_layers_x_2_ab_steps() {
        let layers = 40usize;
        let records = ring_records_for_bank(layers, 2);
        assert!(
            records >= 80 && records.is_power_of_two(),
            "expected power-of-two >= 80 for 40 layers x 2 A/B steps, got {records}"
        );
        let transport =
            crate::experts::transport::ExpertTransport::new_with_stream_ring_records(records);
        let ring = transport.stream_rings().ring(RingKind::FileLanding);
        assert_eq!(ring.record_count(), records);

        // Reserve 40 layers for Step A + 40 layers for Step B simultaneously (80 live slots!).
        let fence_a = seismic::kernel::AtomicFence::pending();
        let fence_b = seismic::kernel::AtomicFence::pending();
        let mut step_a = Vec::with_capacity(layers);
        for _ in 0..layers {
            let (lease, _) = ring
                .instance()
                .reserve_device_signal(Vec::new())
                .expect("Step A reserve across 40 layers must never hit RecordBusy");
            step_a.push(lease);
        }
        let mut step_b = Vec::with_capacity(layers);
        for _ in 0..layers {
            let (lease, _) = ring
                .instance()
                .reserve_device_signal(Vec::new())
                .expect("Step B concurrent A/B reserve across 40 layers must never hit RecordBusy");
            step_b.push(lease);
        }
        assert_eq!(transport.stream_rings().pending_leases(), 80);

        for lease in step_a.drain(..) {
            ring.instance().retire_device_signal_with_fence(
                lease,
                Arc::new(fence_a.clone()),
            );
        }
        for lease in step_b.drain(..) {
            ring.instance().retire_device_signal_with_fence(
                lease,
                Arc::new(fence_b.clone()),
            );
        }

        // Step A completes -> all 40 Step A slots reclaim cleanly while Step B stays pending!
        fence_a.signal_complete();
        assert_eq!(transport.poll_reclaim(), layers);
        assert_eq!(transport.stream_rings().pending_leases(), layers);

        // Step C reserves another 40 layers while Step B is still in flight.
        let mut step_c = Vec::with_capacity(layers);
        for _ in 0..layers {
            let (lease, _) = ring
                .instance()
                .reserve_device_signal(Vec::new())
                .expect("Step C reserve after Step A reclaim must succeed");
            step_c.push(lease);
        }
        for lease in step_c.drain(..) {
            assert_eq!(ring.instance().abort_device_signal(lease), 1);
        }
        fence_b.signal_complete();
        assert_eq!(transport.poll_reclaim(), layers);
        assert_eq!(transport.stream_rings().pending_leases(), 0);
    }
}
