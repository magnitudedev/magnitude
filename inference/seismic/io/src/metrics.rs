//! Exact per-link and per-bus ledger accounting, lock-free seqlock
//! [`FabricMetrics`] for ~15 ns [`IoPlane::quote`] reads, and [`BusReservation`]
//! for both host-scoped and GPU-fence-bound non-IO bus load.

use crate::fabric::{BusDirection, Fabric, LinkCurve, LinkId, SharedBusId, SharedBusSpec};
use crate::fence::{TimelineObserver, TimelinePoint};
use crate::schedule::PriorityClass;
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Exact accounting ledger for one physical [`LinkId`], updated under its
/// [`crate::fabric::CoupledSetId`]'s admission lock on every state transition.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkLedger {
    pub queued_bytes_by_class: [u64; PriorityClass::COUNT],
    pub queued_ops_by_class: [u32; PriorityClass::COUNT],
    pub submitting_bytes: u64,
    pub submitting_ops: u32,
    pub in_flight_bytes_by_class: [u64; PriorityClass::COUNT],
    pub in_flight_ops_by_class: [u32; PriorityClass::COUNT],
    pub completed_bytes_by_class: [u64; PriorityClass::COUNT],
    pub completed_ops_by_class: [u64; PriorityClass::COUNT],
    pub direct_bytes: u64,
    pub bounced_bytes: u64,
    pub quarantined_ops: u64,
    pub busy_ns: u64,
    pub depth_integral_ns: u128,
    pub exposed_blocking_wait_ns: u64,
    pub hidden_overlap_ns: u64,
    pub contended_ns: u64,
}

impl LinkLedger {
    /// Total active bytes (both `Submitting` and `Issued`) across all classes.
    #[inline]
    pub fn total_in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes_by_class.iter().sum()
    }

    /// Total active ops (both `Submitting` and `Issued`) across all classes.
    #[inline]
    pub fn total_in_flight_ops(&self) -> u32 {
        self.in_flight_ops_by_class.iter().sum()
    }

    /// Total queued bytes across all classes.
    #[inline]
    pub fn total_queued_bytes(&self) -> u64 {
        self.queued_bytes_by_class.iter().sum()
    }

    /// Total queued ops across all classes.
    #[inline]
    pub fn total_queued_ops(&self) -> u32 {
        self.queued_ops_by_class.iter().sum()
    }

    /// Total completed bytes across all classes.
    #[inline]
    pub fn total_completed_bytes(&self) -> u64 {
        self.completed_bytes_by_class.iter().sum()
    }

    /// Speculative (`Prefetch + Background`) in-flight bytes.
    #[inline]
    pub fn speculative_in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes_by_class[PriorityClass::Prefetch.index()]
            + self.in_flight_bytes_by_class[PriorityClass::Background.index()]
    }

    /// Due (`Blocking + Streaming`) in-flight bytes.
    #[inline]
    pub fn due_in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes_by_class[PriorityClass::Blocking.index()]
            + self.in_flight_bytes_by_class[PriorityClass::Streaming.index()]
    }

    /// Advance busy/depth/overlap/contention integrals from `last_at` to `now`.
    pub(crate) fn advance_integrals(&mut self, last_at: &mut Instant, now: Instant) {
        let dt_ns = now.saturating_duration_since(*last_at).as_nanos();
        if now > *last_at {
            *last_at = now;
        }
        if dt_ns == 0 {
            return;
        }
        let total_ops = self.total_in_flight_ops() as u128;
        if total_ops == 0 {
            return;
        }
        let dt_u64 = dt_ns.min(u64::MAX as u128) as u64;
        self.busy_ns = self.busy_ns.saturating_add(dt_u64);
        self.depth_integral_ns = self.depth_integral_ns.saturating_add(total_ops * dt_ns);

        let blocking_in_flight = self.in_flight_ops_by_class[PriorityClass::Blocking.index()] > 0;
        let blocking_queued = self.queued_ops_by_class[PriorityClass::Blocking.index()] > 0;
        let spec_in_flight = self.in_flight_ops_by_class[PriorityClass::Prefetch.index()] > 0
            || self.in_flight_ops_by_class[PriorityClass::Background.index()] > 0;

        if blocking_in_flight || blocking_queued {
            self.exposed_blocking_wait_ns = self.exposed_blocking_wait_ns.saturating_add(dt_u64);
            if spec_in_flight {
                self.contended_ns = self.contended_ns.saturating_add(dt_u64);
            }
        } else if spec_in_flight {
            self.hidden_overlap_ns = self.hidden_overlap_ns.saturating_add(dt_u64);
        }
    }
}

/// Exact accounting ledger for one [`SharedBusId`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BusLedger {
    /// Weighted sum of active IO bytes currently in flight across links coupled to this bus.
    pub in_flight_weighted_bytes: u64,
    /// Aggregate non-IO bandwidth currently reserved (Host-Scoped + unreached Fence-Bound).
    pub reserved_bps: f64,
    /// Number of active host-scoped + fence-bound reservations on this bus.
    pub active_reservations: u32,
}

impl BusLedger {
    /// Remaining usable bandwidth (bytes/sec) on `spec` after subtracting this
    /// ledger's live non-IO `reserved_bps`. A full reservation leaves zero.
    #[inline]
    pub fn remaining_bps(&self, spec: &SharedBusSpec) -> f64 {
        bus_remaining_bps_from_rate(spec.peak_bps, self.reserved_bps)
    }
}

/// Atomic, unit-hygienic headroom snapshot for one [`LinkId`] read under its
/// `CoupledSet` admission lock. Keeps commands (QD), inventory (bytes), and
/// service rate (B/s) strictly distinct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkHeadroom {
    pub link: LinkId,
    /// Remaining queue-depth commands (`max_in_flight_ops - in_flight_ops`).
    pub available_ops: u32,
    /// Total active commands currently in flight on `link`.
    pub in_flight_ops: u32,
    /// Active + queued `Blocking` demand commands on `link`.
    pub demand_ops: u32,
    /// Remaining byte inventory below `knee_bytes` (`knee_bytes - in_flight_bytes`).
    pub available_bytes: u64,
    /// Active + queued `Blocking` demand bytes on `link`.
    pub demand_bytes: u64,
    /// Live contention-adjusted effective service rate (`B/s`).
    pub effective_bps: f64,
    /// Whether a `Blocking` op is waiting on `link` or a saturated coupled bus.
    pub coupled_blocking_waiting: bool,
    /// Whether `PriorityClass::Streaming` (writeback/reclamation) currently
    /// holds its guaranteed forward-progress credit (`in_flight[Streaming] == 0`).
    pub forward_progress_credit: bool,
}

/// Live phase-specific demand wait published on one [`LinkId`] (e.g.
/// `LINK_STORAGE_NVME` during Phase-B `pread` wait) without holding any
/// successive phase link (e.g. `LINK_COPY_H2D`) idle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveDemandPhase {
    pub link: LinkId,
    pub step: u64,
    pub layer: usize,
    pub pending_bytes: u64,
}

/// Unified idle-time horizon (in seconds) for speculative admission on any
/// fabric link (`LINK_STORAGE_NVME` or `LINK_COPY_H2D`), replacing separate
/// `DriveIdleBudget` and `LinkIdleBudget` authorities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabricHorizon {
    remaining_s: f64,
}

impl FabricHorizon {
    /// Construct a horizon from `(idle_window_s + draft_window_s - queued_s).max(0.0)`.
    ///
    /// # Panics
    /// Where any input is non-finite or negative.
    pub fn new(idle_window_s: f64, draft_window_s: f64, queued_s: f64) -> Self {
        assert!(
            idle_window_s.is_finite() && idle_window_s >= 0.0,
            "idle_window_s must be finite and non-negative, got {idle_window_s}"
        );
        assert!(
            draft_window_s.is_finite() && draft_window_s >= 0.0,
            "draft_window_s must be finite and non-negative, got {draft_window_s}"
        );
        assert!(
            queued_s.is_finite() && queued_s >= 0.0,
            "queued_s must be finite and non-negative, got {queued_s}"
        );
        Self {
            remaining_s: (idle_window_s + draft_window_s - queued_s).max(0.0),
        }
    }

    /// Remaining idle seconds available on this link over the current horizon.
    #[inline]
    pub fn remaining(&self) -> f64 {
        self.remaining_s
    }

    /// Debit `transfer_seconds` after admitting a speculative op.
    ///
    /// # Panics
    /// Where `transfer_seconds` is non-finite or negative.
    #[inline]
    pub fn consume(&mut self, transfer_seconds: f64) {
        assert!(
            transfer_seconds.is_finite() && transfer_seconds >= 0.0,
            "transfer_seconds must be finite and non-negative, got {transfer_seconds}"
        );
        self.remaining_s = (self.remaining_s - transfer_seconds).max(0.0);
    }

    /// Returns `true` when a simultaneous multi-route [`FluidRelaxationQuote`]
    /// fits within the remaining idle horizon.
    #[inline]
    pub fn fits_fluid_quote(&self, quote: &FluidRelaxationQuote) -> bool {
        quote.quote.estimated_s.is_finite() && quote.quote.estimated_s <= self.remaining_s
    }

    /// Debit the fluid-relaxation makespan of a simultaneous multi-route batch
    /// from this horizon.
    #[inline]
    pub fn consume_fluid_quote(&mut self, quote: &FluidRelaxationQuote) {
        self.consume(quote.quote.estimated_s);
    }
}

/// Lock-free snapshot of one Link's live contention metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkMetrics {
    pub in_flight_bytes: u64,
    pub queued_blocking_ops: u32,
    pub in_flight_ops: u32,
}

/// Lock-free snapshot of one SharedBus's live contention metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BusMetrics {
    /// Estimated utilization `U_bus` in `[0.0, 1.0+)` combining active IO + non-IO reservations.
    pub utilization: f64,
    /// Live non-IO reserved bandwidth (bytes/sec).
    pub reserved_bps: f64,
    /// Weighted active IO bytes on this bus.
    pub in_flight_weighted_bytes: u64,
}

/// Signed wall-time transfer quote returned by [`crate::plane::IoPlane::quote`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransferQuote {
    pub link: LinkId,
    pub bytes: u64,
    /// Estimated completion time `λ + bytes / B_eff` (seconds).
    pub estimated_s: f64,
    /// Fixed per-submission latency `λ` (seconds).
    pub latency_s: f64,
    /// Live contention-adjusted effective bandwidth `B_eff` (bytes/sec).
    pub effective_bps: f64,
    /// Maximum coupled `SharedBus` utilization `U_bus` affecting this link.
    pub bus_utilization: f64,
    /// Relative measurement uncertainty `σ`.
    pub uncertainty_rel: f64,
}

/// Composite transfer quote computed by the joint multi-bus makespan LP
/// **fluid relaxation** over live [`BusLedger`]-adjusted bus capacities and
/// per-link release times.
///
/// # Fluid-relaxation quote (not a certified physical bound)
///
/// This quote relaxes discrete packets, queue-depth limits, and hardware
/// arbitration into continuous divisible fluid flow over live remaining bus
/// capacities for scheduling and [`FabricHorizon`] admission budgeting. It is
/// **not** a certified physical lower bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidRelaxationQuote {
    /// Aggregate transfer quote (`estimated_s`, `latency_s`, `effective_bps`,
    /// `bus_utilization`, `uncertainty_rel`).
    pub quote: TransferQuote,
    /// Number of distinct positive-byte links aggregated into this fluid solve.
    pub active_link_count: usize,
    /// Number of coupled shared contention lanes (`(SharedBusId, ContentionLane)`)
    /// with `>= 2` contending links (`0` when all routes are independent).
    pub contended_lane_count: usize,
}

/// One lock-free 3-word seqlock slot using pure `AtomicU64` (100% sound under
/// Rust's memory model, zero data races, zero allocation).
struct SeqlockSlot3 {
    seq: AtomicU64,
    w0: AtomicU64,
    w1: AtomicU64,
    w2: AtomicU64,
}

impl SeqlockSlot3 {
    fn new(w0: u64, w1: u64, w2: u64) -> Self {
        Self {
            seq: AtomicU64::new(0),
            w0: AtomicU64::new(w0),
            w1: AtomicU64::new(w1),
            w2: AtomicU64::new(w2),
        }
    }

    /// Publish `(w0, w1, w2)`. Caller MUST hold the owning `CoupledSet` lock so
    /// there is strictly one writer per slot at a time.
    #[inline]
    fn write(&self, w0: u64, w1: u64, w2: u64) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.w0.store(w0, Ordering::Relaxed);
        self.w1.store(w1, Ordering::Relaxed);
        self.w2.store(w2, Ordering::Relaxed);
        fence(Ordering::Release);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free consistent read (~10–15 ns).
    #[inline]
    fn read(&self) -> (u64, u64, u64) {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let w0 = self.w0.load(Ordering::Relaxed);
            let w1 = self.w1.load(Ordering::Relaxed);
            let w2 = self.w2.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return (w0, w1, w2);
            }
            std::hint::spin_loop();
        }
    }
}

/// Directional contention lane on a [`SharedBusId`].
///
/// Every shared bus exposes two canonical directional lanes (`Tx` and `Rx`).
/// Full-duplex directions project onto one lane (`FullDuplexH2D -> Tx`,
/// `FullDuplexD2H -> Rx`), while aggregate/half-duplex directions (`Read`,
/// `Write`, `Bidirectional`) project onto BOTH `Tx` and `Rx`. Two couplings
/// contend if and only if they share the exact same `(SharedBusId, ContentionLane)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ContentionLane {
    Tx,
    Rx,
}

impl ContentionLane {
    #[inline]
    pub(crate) fn lanes_for_direction(direction: BusDirection) -> &'static [Self] {
        match direction {
            BusDirection::FullDuplexH2D => &[Self::Tx],
            BusDirection::FullDuplexD2H => &[Self::Rx],
            BusDirection::Read | BusDirection::Write | BusDirection::Bidirectional => {
                &[Self::Tx, Self::Rx]
            }
        }
    }
}

/// Canonicalized positive finite coupling weight for one distinct
/// `(SharedBusId, ContentionLane)` on a link.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CanonicalBusCoupling {
    bus_idx: usize,
    lane: ContentionLane,
    weight: f64,
}

/// Accounting shared by locked admission and lock-free quotes. Dispersion
/// describes the measurement, and cannot supply bandwidth to a full bus.
#[inline]
pub(crate) fn bus_remaining_bps_from_rate(peak_bps: f64, reserved_bps: f64) -> f64 {
    assert!(reserved_bps.is_finite() && reserved_bps >= 0.0, "invalid bus reservation");
    (peak_bps - reserved_bps).max(0.0)
}

/// Lock-free seqlock store for live [`LinkMetrics`], [`BusMetrics`], and
/// calibrated [`LinkCurve`] / [`SharedBusSpec`] parameters across the entire
/// [`Fabric`]. Each `CoupledSet` updates only its own disjoint link and bus
/// slots (zero cross-set contention).
pub struct FabricMetricsStore {
    links: Box<[SeqlockSlot3]>,
    buses: Box<[SeqlockSlot3]>,
    /// `(peak_bps, latency_s, uncertainty_rel)` per link for lock-free `quote()`.
    link_curves: Box<[SeqlockSlot3]>,
    /// `(peak_bps, uncertainty_rel, 0)` per bus for lock-free `quote()`.
    bus_specs: Box<[SeqlockSlot3]>,
    /// Canonicalized per-link aggregated bus couplings (one entry per distinct
    /// `(SharedBusId, ContentionLane)` with summed positive finite weight,
    /// sorted by `(bus_idx, lane)`).
    link_couplings: Box<[Box<[CanonicalBusCoupling]>]>,
}

impl FabricMetricsStore {
    pub fn new(fabric: &Fabric) -> Self {
        let link_couplings: Box<[Box<[CanonicalBusCoupling]>]> = fabric
            .links()
            .iter()
            .map(|l| {
                let mut agg: Vec<CanonicalBusCoupling> = Vec::new();
                for coupling in &l.couplings {
                    let weight = coupling.weight as f64;
                    let bus_idx = fabric.bus_index(coupling.bus)
                        .expect("Fabric::build validates every bus coupling");
                    for &lane in ContentionLane::lanes_for_direction(coupling.direction) {
                        if let Some(existing) = agg
                            .iter_mut()
                            .find(|c| c.bus_idx == bus_idx && c.lane == lane)
                        {
                            existing.weight += weight;
                        } else {
                            agg.push(CanonicalBusCoupling { bus_idx, lane, weight });
                        }
                    }
                }
                agg.sort_unstable_by_key(|c| (c.bus_idx, c.lane));
                agg.into_boxed_slice()
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let links = fabric
            .links()
            .iter()
            .map(|_| SeqlockSlot3::new(0, 0, 0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let buses = fabric
            .buses()
            .iter()
            .map(|_| SeqlockSlot3::new(0.0f64.to_bits(), 0.0f64.to_bits(), 0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let link_curves = fabric
            .links()
            .iter()
            .map(|l| {
                SeqlockSlot3::new(
                    l.curve.peak_bps.to_bits(),
                    l.curve.latency_s.to_bits(),
                    l.curve.uncertainty_rel.to_bits(),
                )
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let bus_specs = fabric
            .buses()
            .iter()
            .map(|b| SeqlockSlot3::new(b.peak_bps.to_bits(), b.uncertainty_rel.to_bits(), 0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            links,
            buses,
            link_curves,
            bus_specs,
            link_couplings,
        }
    }

    #[inline]
    pub(crate) fn publish_link_curve(&self, link_idx: usize, curve: &LinkCurve) {
        self.link_curves[link_idx].write(
            curve.peak_bps.to_bits(),
            curve.latency_s.to_bits(),
            curve.uncertainty_rel.to_bits(),
        );
    }

    #[inline]
    pub(crate) fn publish_bus_spec(&self, bus_idx: usize, spec: &SharedBusSpec) {
        self.bus_specs[bus_idx].write(
            spec.peak_bps.to_bits(),
            spec.uncertainty_rel.to_bits(),
            0,
        );
    }

    #[inline]
    fn read_link_curve(&self, link_idx: usize) -> (f64, f64, f64) {
        let (w0, w1, w2) = self.link_curves[link_idx].read();
        (f64::from_bits(w0), f64::from_bits(w1), f64::from_bits(w2))
    }

    #[inline]
    fn read_bus_spec(&self, bus_idx: usize) -> (f64, f64) {
        let (w0, w1, _) = self.bus_specs[bus_idx].read();
        (f64::from_bits(w0), f64::from_bits(w1))
    }

    #[inline]
    pub(crate) fn publish_link(&self, link_idx: usize, metrics: LinkMetrics) {
        self.links[link_idx].write(
            metrics.in_flight_bytes,
            u64::from(metrics.queued_blocking_ops),
            u64::from(metrics.in_flight_ops),
        );
    }

    #[inline]
    pub(crate) fn publish_bus(&self, bus_idx: usize, metrics: BusMetrics) {
        self.buses[bus_idx].write(
            metrics.utilization.to_bits(),
            metrics.reserved_bps.to_bits(),
            metrics.in_flight_weighted_bytes,
        );
    }

    #[inline]
    pub fn read_link(&self, link_idx: usize) -> LinkMetrics {
        let (in_flight_bytes, queued, active) = self.links[link_idx].read();
        LinkMetrics {
            in_flight_bytes,
            queued_blocking_ops: queued as u32,
            in_flight_ops: active as u32,
        }
    }

    #[inline]
    pub fn read_bus(&self, bus_idx: usize) -> BusMetrics {
        let (w0, w1, w2) = self.buses[bus_idx].read();
        BusMetrics {
            utilization: f64::from_bits(w0),
            reserved_bps: f64::from_bits(w1),
            in_flight_weighted_bytes: w2,
        }
    }

    /// Remaining usable bandwidth (`remaining_bps`), live utilization, and
    /// relative uncertainty for `bus_idx`, or `None` if the bus has a
    /// non-positive or non-finite peak rate. Single owner for both
    /// [`Self::quote`] and [`Self::quote_composite_links`], reading live
    /// [`BusLedger`]-published [`BusMetrics`] directly from the seqlock.
    #[inline]
    fn bus_remaining_bps(&self, bus_idx: usize) -> Option<(f64, f64, f64)> {
        let (bus_peak_bps, bus_uncertainty_rel) = self.read_bus_spec(bus_idx);
        if !bus_peak_bps.is_finite() || bus_peak_bps <= 0.0 {
            return None;
        }
        let bus_m = self.read_bus(bus_idx);
        let remaining_bps =
            bus_remaining_bps_from_rate(bus_peak_bps, bus_m.reserved_bps);
        Some((remaining_bps, bus_m.utilization, bus_uncertainty_rel))
    }

    /// Merge canonical lane lists in bus order. Multiple references to the
    /// same lane have already been aggregated, as in the quote path.
    pub(crate) fn shared_lanes(
        &self,
        first: usize,
        second: usize,
    ) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        let mut other = self.link_couplings[second].iter().peekable();
        self.link_couplings[first].iter().filter_map(move |a| {
            let key = (a.bus_idx, a.lane);
            while other.peek().is_some_and(|b| (b.bus_idx, b.lane) < key) {
                other.next();
            }
            let b = other.next_if(|b| (b.bus_idx, b.lane) == key)?;
            Some((a.bus_idx, a.weight, b.weight))
        })
    }

    /// For a single transfer, simultaneous directional demands are limited
    /// by the heavier lane. Same-lane weights were added at construction.
    /// Composite scheduling still uses both lanes independently.
    pub(crate) fn required_bus_weights(&self, link_idx: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.link_couplings[link_idx]
            .chunk_by(|a, b| a.bus_idx == b.bus_idx)
            .map(|lanes| {
                let weight = lanes.iter().map(|lane| lane.weight).fold(0.0, f64::max);
                (lanes[0].bus_idx, weight)
            })
    }

    /// Lock-free transfer quote for `bytes` on `link`, incorporating live
    /// calibrated curves, coupled `SharedBus` utilization, and non-IO reservations.
    /// Positive demand has no finite quote on an exhausted bus. A zero-byte
    /// submission requires only fixed latency, including at full reservation.
    pub fn quote(&self, fabric: &Fabric, link: LinkId, bytes: u64) -> Option<TransferQuote> {
        let link_idx = fabric.link_index(link)?;
        let (curve_peak_bps, curve_latency_s, curve_uncertainty_rel) = self.read_link_curve(link_idx);
        if !curve_peak_bps.is_finite() || curve_peak_bps <= 0.0 {
            return None;
        }

        let mut max_bus_util = 0.0f64;
        let mut bus_avail_bps = f64::INFINITY;
        let mut uncertainty_sq = curve_uncertainty_rel * curve_uncertainty_rel;

        for (bus_idx, weight) in self.required_bus_weights(link_idx) {
            let (remaining, utilization, bus_uncertainty_rel) = self.bus_remaining_bps(bus_idx)?;
            max_bus_util = max_bus_util.max(utilization);
            bus_avail_bps = bus_avail_bps.min(remaining / weight);
            uncertainty_sq += bus_uncertainty_rel * bus_uncertainty_rel;
        }

        // Reservation and release publish bus metrics without a link write.
        // Derive capacity from the live bus snapshots on every quote.
        let effective_bps = curve_peak_bps.min(bus_avail_bps);
        let estimated_s = if bytes == 0 {
            curve_latency_s
        } else {
            if effective_bps <= 0.0 {
                return None;
            }
            curve_latency_s + (bytes as f64) / effective_bps
        };
        if !estimated_s.is_finite() {
            return None;
        }

        Some(TransferQuote {
            link,
            bytes,
            estimated_s,
            latency_s: curve_latency_s,
            effective_bps,
            bus_utilization: max_bus_util,
            uncertainty_rel: uncertainty_sq.sqrt(),
        })
    }

    /// Lock-free composite **fluid-relaxation quote** across a simultaneous set
    /// of `(link, bytes)` demands, aggregating duplicate `LinkId`s and
    /// accounting for per-link rate caps, coupled multi-`SharedBusId`
    /// [`BusLedger`]-adjusted remaining capacities, and per-link release times
    /// (`release_time_s = latency_s`).
    ///
    /// # Fluid-relaxation quote (not a certified physical lower bound)
    ///
    /// When multiple positive-byte links share one or more
    /// `(SharedBusId, ContentionLane)` contention lanes, solves the joint
    /// multi-bus makespan LP **fluid relaxation** over release-time intervals
    /// (exact O(N^2) water-filling sweep for single-lane components; scale-invariant
    /// zero-Phase-1 Bland's-rule Simplex LP for multi-lane components). This is
    /// a scheduling and [`FabricHorizon`] budgeting quote, **not** a certified
    /// physical lower bound.
    ///
    /// Fails closed (returns `None`) if `demands` is empty, ANY link in
    /// `demands` is unknown or has a non-positive curve, or a positive-byte
    /// transfer has no remaining capacity on any required bus.
    pub fn quote_composite_links(
        &self,
        fabric: &Fabric,
        demands: &[(LinkId, u64)],
    ) -> Option<FluidRelaxationQuote> {
        if demands.is_empty() {
            return None;
        }
        let mut aggregated: Vec<(LinkId, u64)> = Vec::with_capacity(demands.len());
        let mut total_bytes: u64 = 0;
        for &(link, bytes) in demands {
            total_bytes = total_bytes.saturating_add(bytes);
            if let Some((_, acc)) = aggregated.iter_mut().find(|(l, _)| *l == link) {
                *acc = acc.saturating_add(bytes);
            } else {
                aggregated.push((link, bytes));
            }
        }
        if aggregated.len() == 1 {
            let (link, bytes) = aggregated[0];
            let quote = self.quote(fabric, link, bytes)?;
            return Some(FluidRelaxationQuote {
                quote,
                active_link_count: usize::from(bytes > 0),
                contended_lane_count: 0,
            });
        }

        type ContentionKey = (usize, ContentionLane);

        struct TransferDemand {
            link: LinkId,
            bytes: f64,
            release_time_s: f64,
            cap_bps: f64,
            link_estimated_s: f64,
            couplings: Vec<(ContentionKey, f64)>,
        }

        /// O(N^2) event-driven water-filling LRPT fluid-relaxation sweep for a
        /// connected component with a single shared contention lane.
        fn single_bus_makespan_s(
            transfers: &[&TransferDemand],
            bus_key: ContentionKey,
            bus_bps: f64,
        ) -> f64 {
            const MERGE_REL_EPS: f64 = 1e-15;
            const ALPHA_EPS: f64 = 1e-15;

            struct Job {
                release: f64,
                rem_solo: f64,
                bus_cap: f64,
            }

            let mut jobs: Vec<Job> = transfers
                .iter()
                .map(|tr| {
                    let w = tr
                        .couplings
                        .iter()
                        .find(|&&(b, _)| b == bus_key)
                        .map(|&(_, w)| w)
                        .unwrap_or(0.0);
                    Job {
                        release: tr.release_time_s.max(0.0),
                        rem_solo: tr.bytes / tr.cap_bps,
                        bus_cap: (w * tr.cap_bps).max(0.0),
                    }
                })
                .collect();
            jobs.sort_by(|a, b| a.release.total_cmp(&b.release));

            let n = jobs.len();
            let mut t = jobs[0].release;
            let mut next_arrival = 0usize;
            let mut active: Vec<usize> = Vec::with_capacity(n);

            let max_events = 4 * n + 16;
            for _ in 0..max_events {
                while next_arrival < n && jobs[next_arrival].release <= t {
                    if jobs[next_arrival].rem_solo > 0.0 {
                        active.push(next_arrival);
                    }
                    next_arrival += 1;
                }
                active.retain(|&idx| jobs[idx].rem_solo > 0.0);
                if active.is_empty() {
                    if next_arrival < n {
                        t = jobs[next_arrival].release;
                        continue;
                    }
                    break;
                }

                active.sort_by(|&a, &b| jobs[b].rem_solo.total_cmp(&jobs[a].rem_solo));

                struct Group {
                    start: usize,
                    end: usize,
                    solo: f64,
                    cap_sum: f64,
                    alpha: f64,
                }
                let mut groups: Vec<Group> = Vec::with_capacity(active.len());
                for (pos, &idx) in active.iter().enumerate() {
                    let s = jobs[idx].rem_solo;
                    let cap = jobs[idx].bus_cap;
                    if let Some(last) = groups.last_mut() {
                        if last.solo - s <= MERGE_REL_EPS * last.solo.max(1e-30) {
                            last.end = pos + 1;
                            last.cap_sum += cap;
                            continue;
                        }
                    }
                    groups.push(Group {
                        start: pos,
                        end: pos + 1,
                        solo: s,
                        cap_sum: cap,
                        alpha: 0.0,
                    });
                }

                let mut rem_bus = bus_bps;
                for g in &mut groups {
                    if rem_bus <= 0.0 || g.cap_sum <= 0.0 {
                        g.alpha = 0.0;
                    } else if g.cap_sum <= rem_bus {
                        g.alpha = 1.0;
                        rem_bus -= g.cap_sum;
                    } else {
                        g.alpha = rem_bus / g.cap_sum;
                        rem_bus = 0.0;
                    }
                }

                let dt_arrival = if next_arrival < n {
                    (jobs[next_arrival].release - t).max(0.0)
                } else {
                    f64::INFINITY
                };
                let mut dt = dt_arrival;
                for g in &groups {
                    if g.alpha > ALPHA_EPS {
                        dt = dt.min(g.solo / g.alpha);
                    }
                }
                for pair in groups.windows(2) {
                    let da = pair[0].alpha - pair[1].alpha;
                    if da > ALPHA_EPS {
                        let ds = (pair[0].solo - pair[1].solo).max(0.0);
                        dt = dt.min(ds / da);
                    }
                }

                let hit_arrival = next_arrival < n && dt >= dt_arrival;
                if hit_arrival {
                    t = jobs[next_arrival].release;
                } else {
                    t += dt;
                }

                let mut new_solo: Vec<f64> = Vec::with_capacity(groups.len());
                for g in &groups {
                    let next_s = if g.alpha > ALPHA_EPS {
                        let s = g.solo - g.alpha * dt;
                        if s <= MERGE_REL_EPS * g.solo.max(1e-30) {
                            0.0
                        } else {
                            s
                        }
                    } else {
                        g.solo
                    };
                    new_solo.push(next_s);
                }
                for idx in (0..groups.len().saturating_sub(1)).rev() {
                    let da = groups[idx].alpha - groups[idx + 1].alpha;
                    if da > ALPHA_EPS {
                        let dt_merge = (groups[idx].solo - groups[idx + 1].solo).max(0.0) / da;
                        if (dt_merge - dt).abs() <= MERGE_REL_EPS * dt.max(1e-30)
                            || new_solo[idx] <= new_solo[idx + 1]
                        {
                            new_solo[idx] = new_solo[idx + 1];
                        }
                    }
                }
                for (g, s_val) in groups.iter().zip(new_solo) {
                    for &job_idx in &active[g.start..g.end] {
                        jobs[job_idx].rem_solo = s_val;
                    }
                }
            }

            assert!(
                t.is_finite(),
                "invariant violated: single-bus fluid sweep produced non-finite finish_s={t}"
            );
            t
        }

        /// Joint multi-bus makespan LP **fluid relaxation** for one connected
        /// component of transfers and shared contention lanes.
        fn component_makespan_s(
            transfers: &[&TransferDemand],
            shared_buses: &[(ContentionKey, f64)],
        ) -> f64 {
            const REDUCED_COST_EPS: f64 = 1e-13;
            const PIVOT_ENTRY_EPS: f64 = 1e-15;
            const RATIO_TIE_EPS: f64 = 1e-12;

            let n = transfers.len();
            debug_assert!(n > 0 && !shared_buses.is_empty());

            if n == 1 {
                return transfers[0].link_estimated_s;
            }

            let mut ordered_buses: Vec<(ContentionKey, f64)> = shared_buses.to_vec();
            ordered_buses.sort_unstable_by_key(|&(bus_key, _)| bus_key);

            let mut ordered_transfers: Vec<&TransferDemand> = transfers.to_vec();
            ordered_transfers.sort_by(|a, b| {
                a.release_time_s
                    .to_bits()
                    .cmp(&b.release_time_s.to_bits())
                    .then_with(|| a.bytes.to_bits().cmp(&b.bytes.to_bits()))
                    .then_with(|| a.cap_bps.to_bits().cmp(&b.cap_bps.to_bits()))
                    .then_with(|| {
                        a.couplings
                            .iter()
                            .map(|&(bus, w)| (bus, w.to_bits()))
                            .cmp(b.couplings.iter().map(|&(bus, w)| (bus, w.to_bits())))
                    })
            });
            let transfers = ordered_transfers.as_slice();
            let shared_buses = ordered_buses.as_slice();

            if shared_buses.len() == 1 {
                return single_bus_makespan_s(transfers, shared_buses[0].0, shared_buses[0].1);
            }

            let mut times: Vec<f64> = transfers.iter().map(|t| t.release_time_s).collect();
            times.sort_by(f64::total_cmp);
            let mut unique_times: Vec<f64> = Vec::with_capacity(times.len());
            for t in times {
                if let Some(&last) = unique_times.last() {
                    if t - last > 1e-12 * last.max(1.0) {
                        unique_times.push(t);
                    }
                } else {
                    unique_times.push(t);
                }
            }
            let k_count = unique_times.len();
            let t_last = unique_times[k_count - 1];

            let solo_s: Vec<f64> = transfers
                .iter()
                .map(|tr| tr.bytes / tr.cap_bps)
                .collect();
            let mut max_solo_s = 0.0f64;
            for &s in &solo_s {
                max_solo_s = max_solo_s.max(s);
            }
            let n_buses = shared_buses.len();
            let mut demand_ib = vec![vec![0.0f64; n_buses]; n];
            let mut bus_total_s = vec![0.0f64; n_buses];
            let mut max_bus_s = 0.0f64;
            for (local_b, &(fabric_bus_idx, bus_bps)) in shared_buses.iter().enumerate() {
                let mut total_s = 0.0f64;
                for (i, tr) in transfers.iter().enumerate() {
                    if let Some(&(_, w)) = tr
                        .couplings
                        .iter()
                        .find(|&&(b, _)| b == fabric_bus_idx)
                    {
                        let d_ib = (w * tr.bytes) / bus_bps;
                        demand_ib[i][local_b] = d_ib;
                        total_s += d_ib;
                    }
                }
                bus_total_s[local_b] = total_s;
                max_bus_s = max_bus_s.max(total_s);
            }

            let u0 = max_solo_s.max(max_bus_s);
            if k_count == 1 || u0 <= 0.0 {
                return t_last + u0.max(0.0);
            }

            let scale_i: Vec<f64> = (0..n)
                .map(|i| {
                    let max_d = demand_ib[i]
                        .iter()
                        .copied()
                        .fold(solo_s[i], f64::max);
                    (max_d / u0).max(1e-300)
                })
                .collect();

            let mut release_interval = vec![0usize; n];
            for (i, tr) in transfers.iter().enumerate() {
                let mut r_idx = 0usize;
                for (k, &tk) in unique_times.iter().enumerate() {
                    if tk <= tr.release_time_s + 1e-12 * tr.release_time_s.max(1.0) {
                        r_idx = k;
                    } else {
                        break;
                    }
                }
                release_interval[i] = r_idx;
            }

            let mut z_col = vec![vec![None; k_count - 1]; n];
            let mut n_struct = 1usize;
            for i in 0..n {
                for k in release_interval[i]..(k_count - 1) {
                    z_col[i][k] = Some(n_struct);
                    n_struct += 1;
                }
            }

            let mut rows: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();

            // 1. Fraction conservation: sum_{k < K-1} z_{i,k} <= scale_i.
            for i in 0..n {
                if release_interval[i] + 1 < k_count {
                    let terms: Vec<(usize, f64)> = (release_interval[i]..(k_count - 1))
                        .map(|k| (z_col[i][k].unwrap(), 1.0))
                        .collect();
                    rows.push((terms, scale_i[i]));
                }
            }

            // 2. Per-link rate caps in non-final intervals.
            for i in 0..n {
                let s_i = solo_s[i];
                for k in release_interval[i]..(k_count - 1) {
                    let dt_k = (unique_times[k + 1] - unique_times[k]).max(0.0);
                    let frac_cap = dt_k / s_i.max(1e-30);
                    if frac_cap < 1.0 - 1e-12 {
                        rows.push((vec![(z_col[i][k].unwrap(), 1.0)], frac_cap * scale_i[i]));
                    }
                }
            }

            // 3. Per-bus capacity in non-final intervals.
            for local_b in 0..n_buses {
                for k in 0..(k_count - 1) {
                    let dt_k = (unique_times[k + 1] - unique_times[k]).max(0.0);
                    let mut terms: Vec<(usize, f64)> = Vec::new();
                    for i in 0..n {
                        if let Some(col) = z_col[i][k] {
                            let d_ib = demand_ib[i][local_b];
                            if d_ib > 0.0 {
                                terms.push((col, d_ib / (scale_i[i] * u0)));
                            }
                        }
                    }
                    if !terms.is_empty() {
                        rows.push((terms, dt_k / u0));
                    }
                }
            }

            // 4. Final-interval per-transfer cap.
            for i in 0..n {
                let s_norm = solo_s[i] / u0;
                let coeff = solo_s[i] / (scale_i[i] * u0);
                let rhs = (1.0 - s_norm).max(0.0);
                let mut terms = Vec::with_capacity(
                    1 + (k_count - 1).saturating_sub(release_interval[i]),
                );
                terms.push((0, 1.0));
                for k in release_interval[i]..(k_count - 1) {
                    terms.push((z_col[i][k].unwrap(), -coeff));
                }
                rows.push((terms, rhs));
            }

            // 5. Final-interval per-bus cap.
            for local_b in 0..n_buses {
                let d_total_norm = bus_total_s[local_b] / u0;
                let rhs = (1.0 - d_total_norm).max(0.0);
                let mut terms = vec![(0, 1.0)];
                for i in 0..n {
                    let d_ib = demand_ib[i][local_b];
                    if d_ib > 0.0 {
                        let coeff = d_ib / (scale_i[i] * u0);
                        for k in release_interval[i]..(k_count - 1) {
                            terms.push((z_col[i][k].unwrap(), -coeff));
                        }
                    }
                }
                rows.push((terms, rhs));
            }

            let m = rows.len();
            let slack_start = n_struct;
            let n_cols_vars = n_struct + m;
            let rhs_col = n_cols_vars;
            let cols = n_cols_vars + 1;
            let max_iters = 20_000usize.max(40 * (m + n_cols_vars));

            let mut tab = vec![0.0f64; (m + 1) * cols];
            let mut basis = vec![0usize; m];

            for (r, (terms, rhs)) in rows.into_iter().enumerate() {
                for (c, val) in terms {
                    tab[r * cols + c] += val;
                }
                tab[r * cols + rhs_col] = rhs.max(0.0);
                let mut row_norm = tab[r * cols + rhs_col].abs();
                for c in 0..n_struct {
                    row_norm = row_norm.max(tab[r * cols + c].abs());
                }
                if row_norm > 0.0 && (row_norm - 1.0).abs() > 1e-12 {
                    let inv = 1.0 / row_norm;
                    for c in 0..n_struct {
                        tab[r * cols + c] *= inv;
                    }
                    tab[r * cols + rhs_col] *= inv;
                }
                let s_col = slack_start + r;
                tab[r * cols + s_col] = 1.0;
                basis[r] = s_col;
            }

            tab[m * cols] = -1.0;

            let pivot = |tab: &mut [f64], basis: &mut [usize], p_row: usize, p_col: usize| {
                let inv_pivot = 1.0 / tab[p_row * cols + p_col];
                for c in 0..cols {
                    tab[p_row * cols + c] *= inv_pivot;
                }
                tab[p_row * cols + p_col] = 1.0;
                for r in 0..=m {
                    if r == p_row {
                        continue;
                    }
                    let factor = tab[r * cols + p_col];
                    if factor == 0.0 {
                        continue;
                    }
                    for c in 0..cols {
                        tab[r * cols + c] -= factor * tab[p_row * cols + c];
                    }
                    tab[r * cols + p_col] = 0.0;
                }
                basis[p_row] = p_col;
            };

            let mut opt_ok = false;
            for _ in 0..max_iters {
                let mut p_col = None;
                for c in 0..n_cols_vars {
                    if tab[m * cols + c] < -REDUCED_COST_EPS {
                        p_col = Some(c);
                        break;
                    }
                }
                let Some(p_col) = p_col else {
                    opt_ok = true;
                    break;
                };

                let mut p_row = None;
                let mut best_ratio = f64::INFINITY;
                let mut best_basis_var = usize::MAX;
                for r in 0..m {
                    let a = tab[r * cols + p_col];
                    if a > PIVOT_ENTRY_EPS {
                        let rhs = tab[r * cols + rhs_col].max(0.0);
                        let ratio = rhs / a;
                        let tie_tol = RATIO_TIE_EPS * (1.0 + best_ratio.min(1e12));
                        if p_row.is_none()
                            || ratio < best_ratio - tie_tol
                            || ((ratio - best_ratio).abs() <= tie_tol
                                && basis[r] < best_basis_var)
                        {
                            p_row = Some(r);
                            best_ratio = ratio;
                            best_basis_var = basis[r];
                        }
                    }
                }
                let Some(p_row) = p_row else {
                    break;
                };
                pivot(&mut tab, &mut basis, p_row, p_col);
            }
            assert!(
                opt_ok,
                "invariant violated: bounded feasible zero-Phase-1 makespan LP did not converge"
            );

            let mut z_val = vec![0.0f64; n_struct];
            for (r, &b_col) in basis.iter().enumerate() {
                if b_col < n_struct {
                    z_val[b_col] = tab[r * cols + rhs_col].max(0.0);
                }
            }

            let mut y = vec![vec![0.0f64; k_count - 1]; n];
            for i in 0..n {
                for k in release_interval[i]..(k_count - 1) {
                    if let Some(col) = z_col[i][k] {
                        let dt_k = (unique_times[k + 1] - unique_times[k]).max(0.0);
                        let cap_frac = (dt_k / solo_s[i].max(1e-30)).min(1.0);
                        y[i][k] = (z_val[col] / scale_i[i]).clamp(0.0, cap_frac);
                    }
                }
            }

            for k in 0..(k_count - 1) {
                let dt_k = (unique_times[k + 1] - unique_times[k]).max(0.0);
                if dt_k <= 0.0 {
                    for row in &mut y {
                        row[k] = 0.0;
                    }
                    continue;
                }
                let mut max_load_ratio = 1.0f64;
                for local_b in 0..n_buses {
                    let mut load_s = 0.0f64;
                    for i in 0..n {
                        load_s += demand_ib[i][local_b] * y[i][k];
                    }
                    max_load_ratio = max_load_ratio.max(load_s / dt_k);
                }
                if max_load_ratio > 1.0 {
                    let inv = 1.0 / max_load_ratio;
                    for row in &mut y {
                        row[k] *= inv;
                    }
                }
            }

            let mut rem_frac = vec![1.0f64; n];
            for i in 0..n {
                let sum_y: f64 = y[i].iter().sum();
                if sum_y > 1.0 {
                    let inv = 1.0 / sum_y;
                    for val in &mut y[i] {
                        *val *= inv;
                    }
                    rem_frac[i] = 0.0;
                } else {
                    rem_frac[i] = (1.0 - sum_y).max(0.0);
                }
            }

            let mut u_fluid = 0.0f64;
            for i in 0..n {
                u_fluid = u_fluid.max(solo_s[i] * rem_frac[i]);
            }
            for local_b in 0..n_buses {
                let mut rem_bus_s = 0.0f64;
                for i in 0..n {
                    rem_bus_s += demand_ib[i][local_b] * rem_frac[i];
                }
                u_fluid = u_fluid.max(rem_bus_s);
            }

            let finish_s = t_last + u_fluid;
            assert!(
                finish_s.is_finite(),
                "invariant violated: makespan LP produced non-finite finish_s={finish_s}"
            );
            finish_s
        }

        let mut worst: Option<TransferQuote> = None;
        let mut max_bus_util: f64 = 0.0;
        let mut max_uncertainty: f64 = 0.0;
        let mut transfers: Vec<TransferDemand> = Vec::with_capacity(aggregated.len());
        let mut lane_counts: Vec<(ContentionKey, usize)> = Vec::new();

        for &(link, bytes) in &aggregated {
            let quote = self.quote(fabric, link, bytes)?;
            max_bus_util = max_bus_util.max(quote.bus_utilization);
            max_uncertainty = max_uncertainty.max(quote.uncertainty_rel);
            let replace = match worst {
                None => true,
                Some(prev) => {
                    quote.estimated_s > prev.estimated_s
                        || ((quote.estimated_s - prev.estimated_s).abs() <= f64::EPSILON
                            && quote.effective_bps < prev.effective_bps)
                }
            };
            if replace {
                worst = Some(quote);
            }
            if bytes > 0 {
                let link_idx = fabric.link_index(link)?;
                let release_time_s = quote.latency_s.max(0.0);
                let canon = &self.link_couplings[link_idx];
                let mut couplings: Vec<(ContentionKey, f64)> = Vec::with_capacity(canon.len());
                for coupling in canon {
                    let key = (coupling.bus_idx, coupling.lane);
                    couplings.push((key, coupling.weight));
                    if let Some((_, count)) = lane_counts.iter_mut().find(|(k, _)| *k == key) {
                        *count += 1;
                    } else {
                        lane_counts.push((key, 1));
                    }
                }
                transfers.push(TransferDemand {
                    link,
                    bytes: bytes as f64,
                    release_time_s,
                    cap_bps: quote.effective_bps,
                    link_estimated_s: quote.estimated_s,
                    couplings,
                });
            }
        }

        let mut limiting = worst?;
        let mut shared_buses: Vec<(ContentionKey, f64)> = Vec::new();
        for &((bus_idx, lane), count) in &lane_counts {
            if count <= 1 {
                continue;
            }
            let (remaining_bps, _, _) = self.bus_remaining_bps(bus_idx)?;
            if !remaining_bps.is_finite() || remaining_bps <= 0.0 {
                return None;
            }
            shared_buses.push(((bus_idx, lane), remaining_bps));
        }

        let contended_lane_count = shared_buses.len();
        if !shared_buses.is_empty() {
            let coupled_transfers: Vec<&TransferDemand> = transfers
                .iter()
                .filter(|tr| {
                    tr.couplings
                        .iter()
                        .any(|&(b, _)| shared_buses.iter().any(|&(sb, _)| sb == b))
                })
                .collect();

            let n_tr = coupled_transfers.len();
            let n_bus = shared_buses.len();
            let mut visited_tr = vec![false; n_tr];
            let mut visited_bus = vec![false; n_bus];
            let mut stack_tr: Vec<usize> = Vec::new();
            let mut stack_bus: Vec<usize> = Vec::new();

            for start_tr in 0..n_tr {
                if visited_tr[start_tr] {
                    continue;
                }
                visited_tr[start_tr] = true;
                stack_tr.push(start_tr);
                let mut comp_transfers: Vec<&TransferDemand> = Vec::new();
                let mut comp_buses: Vec<(ContentionKey, f64)> = Vec::new();

                while !stack_tr.is_empty() || !stack_bus.is_empty() {
                    while let Some(ti) = stack_tr.pop() {
                        let tr = coupled_transfers[ti];
                        comp_transfers.push(tr);
                        for (bi, &(bus_key, _)) in shared_buses.iter().enumerate() {
                            if !visited_bus[bi]
                                && tr.couplings.iter().any(|&(b, _)| b == bus_key)
                            {
                                visited_bus[bi] = true;
                                stack_bus.push(bi);
                            }
                        }
                    }
                    while let Some(bi) = stack_bus.pop() {
                        let bus_entry = shared_buses[bi];
                        comp_buses.push(bus_entry);
                        let bus_key = bus_entry.0;
                        for (ti, tr) in coupled_transfers.iter().enumerate() {
                            if !visited_tr[ti]
                                && tr.couplings.iter().any(|&(b, _)| b == bus_key)
                            {
                                visited_tr[ti] = true;
                                stack_tr.push(ti);
                            }
                        }
                    }
                }

                if comp_transfers.is_empty() || comp_buses.is_empty() {
                    continue;
                }
                let mut unique_comp_buses: Vec<(ContentionKey, f64)> =
                    Vec::with_capacity(comp_buses.len());
                for &(bus_key, bus_bps) in &comp_buses {
                    let duplicate = unique_comp_buses.iter().any(|&(other_key, other_bps)| {
                        other_bps.to_bits() == bus_bps.to_bits()
                            && comp_transfers.iter().all(|tr| {
                                let w1 = tr
                                    .couplings
                                    .iter()
                                    .find(|&&(k, _)| k == bus_key)
                                    .map(|&(_, w)| w)
                                    .unwrap_or(0.0);
                                let w2 = tr
                                    .couplings
                                    .iter()
                                    .find(|&&(k, _)| k == other_key)
                                    .map(|&(_, w)| w)
                                    .unwrap_or(0.0);
                                w1.to_bits() == w2.to_bits()
                            })
                    });
                    if !duplicate {
                        unique_comp_buses.push((bus_key, bus_bps));
                    }
                }
                let comp_finish_s = component_makespan_s(&comp_transfers, &unique_comp_buses);
                if comp_finish_s > limiting.estimated_s {
                    let min_release_s = comp_transfers
                        .iter()
                        .map(|t| t.release_time_s)
                        .fold(f64::INFINITY, f64::min);
                    let limiting_link = comp_transfers
                        .iter()
                        .max_by(|a, b| a.link_estimated_s.total_cmp(&b.link_estimated_s))
                        .map(|t| t.link)
                        .unwrap_or(limiting.link);
                    limiting.link = limiting_link;
                    limiting.estimated_s = comp_finish_s;
                    limiting.latency_s = min_release_s;
                }
            }
        }

        let transfer_s = (limiting.estimated_s - limiting.latency_s).max(0.0);
        let effective_bps = if transfer_s > 0.0 && total_bytes > 0 {
            total_bytes as f64 / transfer_s
        } else {
            limiting.effective_bps
        };
        Some(FluidRelaxationQuote {
            quote: TransferQuote {
                link: limiting.link,
                bytes: total_bytes,
                estimated_s: limiting.estimated_s,
                latency_s: limiting.latency_s,
                effective_bps,
                bus_utilization: max_bus_util,
                uncertainty_rel: max_uncertainty,
            },
            active_link_count: transfers.len(),
            contended_lane_count,
        })
    }
}

/// Callback invoked when a host-scoped [`BusReservation`] drops.
pub(crate) type BusReleaseFn = Box<dyn FnOnce() + Send>;

/// Reservation of non-IO bandwidth on a [`SharedBusId`] (e.g., CPU-site expert
/// compute reading `HostDdr`, GPU SM zero-copy reading `PcieRoot` + `HostDdr`,
/// or dense GPU compute reading `UnifiedFabric`).
///
/// - **Host-Scoped (`IoPlane::reserve_bus_scoped`)**: debits on creation and
///   credits when this guard is dropped.
/// - **Fence-Bound (`IoPlane::reserve_bus_until_fence`)**: debits on creation
///   and credits ONLY when the [`TimelinePoint`] is observed reached by its
///   [`TimelineObserver`]; dropping the returned [`FenceReservationId`] or
///   returning from the host submit function does NOT credit it.
pub struct BusReservation {
    pub bus: SharedBusId,
    pub rate_bps: f64,
    on_drop: Option<BusReleaseFn>,
}

impl BusReservation {
    pub(crate) fn host_scoped(bus: SharedBusId, rate_bps: f64, on_drop: BusReleaseFn) -> Self {
        Self {
            bus,
            rate_bps,
            on_drop: Some(on_drop),
        }
    }
}

impl Drop for BusReservation {
    fn drop(&mut self) {
        if let Some(release) = self.on_drop.take() {
            release();
        }
    }
}

/// Identifier of an active GPU-fence-bound bus reservation owned by a
/// `CoupledSet` until its [`TimelinePoint`] is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceReservationId(pub u64);

/// Internal record of a fence-bound non-IO bus reservation.
pub(crate) struct FenceBusReservation {
    pub(crate) id: FenceReservationId,
    pub(crate) bus: SharedBusId,
    pub(crate) rate_bps: f64,
    pub(crate) point: TimelinePoint,
    pub(crate) observer: Arc<dyn TimelineObserver>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fabric::{
        BusCoupling, DeviceId, DomainId, FabricSpec, LinkKind, LinkSpec, NumaNodeId,
        RootComplexId, SocId, VolumeId,
    };

    fn curve(latency_s: f64, peak_bps: f64) -> LinkCurve {
        LinkCurve {
            latency_s,
            peak_bps,
            knee_bytes: 16 * 1024 * 1024,
            due_depth_bytes: 32 * 1024 * 1024,
            max_in_flight_ops: 32,
            alignment_bytes: 4096,
            uncertainty_rel: 0.05,
        }
    }

    #[test]
    fn exhausted_bus_stops_positive_quotes_until_release() {
        let bus = SharedBusId::PcieRoot(RootComplexId(0));
        let spec = SharedBusSpec { id: bus, peak_bps: 32.0, uncertainty_rel: 0.5 };
        let link = |id, weight| LinkSpec {
            id: LinkId(id),
            kind: LinkKind::CopyEngineH2D,
            src: DomainId::HostRam(NumaNodeId(0)),
            dst: DomainId::DeviceVram(DeviceId(0)),
            curve: curve(0.25, 64.0),
            couplings: vec![BusCoupling {
                bus,
                direction: BusDirection::FullDuplexH2D,
                weight,
            }],
        };
        let fabric = Fabric::build(FabricSpec {
            revision: 1,
            buses: vec![spec],
            links: vec![{
                let mut copy = link(1, 1.0);
                copy.couplings.push(BusCoupling {
                    bus,
                    direction: BusDirection::FullDuplexH2D,
                    weight: 1.0,
                });
                copy.couplings.push(BusCoupling {
                    bus,
                    direction: BusDirection::FullDuplexD2H,
                    weight: 1.0,
                });
                copy
            }, link(2, 1.0)],
        }).unwrap();
        let store = FabricMetricsStore::new(&fabric);
        let reserve = |reserved_bps| {
            store.publish_bus(0, BusMetrics {
                reserved_bps,
                utilization: reserved_bps / spec.peak_bps,
                in_flight_weighted_bytes: 0,
            });
        };
        let pair = [(LinkId(1), 1), (LinkId(2), 1)];
        let before = store.quote_composite_links(&fabric, &pair).unwrap();
        reserve(31.5);
        let partial = store.quote(&fabric, LinkId(1), 1).unwrap();
        assert_eq!(partial.effective_bps, 0.25);
        assert_eq!(partial.estimated_s, 4.25);
        for reserved_bps in [32.0, 64.0] {
            reserve(reserved_bps);
            let ledger = BusLedger { reserved_bps, ..BusLedger::default() };
            assert_eq!(ledger.remaining_bps(&spec), 0.0);
            assert!(store.quote(&fabric, LinkId(1), 1).is_none());
            assert!(store.quote_composite_links(&fabric, &pair).is_none());
            let empty = store.quote(&fabric, LinkId(2), 0).unwrap();
            assert_eq!(empty.estimated_s, 0.25);
            assert_eq!(empty.effective_bps, 0.0);
        }
        reserve(0.0);
        assert_eq!(store.quote_composite_links(&fabric, &pair).unwrap(), before);
    }

    #[test]
    fn fluid_relaxation_single_bus_water_filling_and_horizon_debit() {
        let bus = SharedBusId::PcieRoot(RootComplexId(0));
        let l_early = LinkId(1);
        let l_late = LinkId(2);
        let fabric = Fabric::build(FabricSpec {
            revision: 1,
            buses: vec![SharedBusSpec {
                id: bus,
                peak_bps: 100.0e9,
                uncertainty_rel: 0.05,
            }],
            links: vec![
                // Early link: release 0.0 s, capped at 60 GB/s (so 120 MB takes 2.0 ms solo).
                LinkSpec {
                    id: l_early,
                    kind: LinkKind::CopyEngineH2D,
                    src: DomainId::HostRam(NumaNodeId(0)),
                    dst: DomainId::DeviceVram(DeviceId(0)),
                    curve: curve(0.0, 60.0e9),
                    couplings: vec![BusCoupling {
                        bus,
                        direction: BusDirection::FullDuplexH2D,
                        weight: 1.0,
                    }],
                },
                // Late link: release 1.0 ms, capped at 80 GB/s (100 MB -> 1.25 ms solo).
                LinkSpec {
                    id: l_late,
                    kind: LinkKind::CopyEngineH2D,
                    src: DomainId::HostRam(NumaNodeId(0)),
                    dst: DomainId::DeviceVram(DeviceId(1)),
                    curve: curve(1.0e-3, 80.0e9),
                    couplings: vec![BusCoupling {
                        bus,
                        direction: BusDirection::FullDuplexH2D,
                        weight: 1.0,
                    }],
                },
            ],
        })
        .unwrap();

        let store = FabricMetricsStore::new(&fabric);
        // During [0, 1.0 ms]: early link runs at its 60 GB/s cap -> completes 60 MB, 60 MB left.
        // At t = 1.0 ms: late link arrives with 100 MB; total remaining = 160 MB on 100 GB/s bus
        // -> needs 1.6 ms after t = 1.0 ms => makespan = 2.6 ms.
        let q = store
            .quote_composite_links(&fabric, &[(l_early, 120_000_000), (l_late, 100_000_000)])
            .unwrap();
        assert_eq!(q.active_link_count, 2);
        assert_eq!(q.contended_lane_count, 1);
        assert!(
            (q.quote.estimated_s - 2.6e-3).abs() < 1e-6,
            "expected 2.6 ms fluid makespan, got {} s",
            q.quote.estimated_s
        );

        // Verify FabricHorizon integration with FluidRelaxationQuote.
        let mut horizon = FabricHorizon::new(3.0e-3, 0.0, 0.0);
        assert!(horizon.fits_fluid_quote(&q));
        horizon.consume_fluid_quote(&q);
        assert!((horizon.remaining() - 0.4e-3).abs() < 1e-6);
        assert!(!horizon.fits_fluid_quote(&q));
    }

    #[test]
    fn fluid_relaxation_multi_bus_lp_is_order_invariant_and_respects_bus_ledger_reservations() {
        let bus_ddr = SharedBusId::HostDdr(NumaNodeId(0));
        let bus_pcie = SharedBusId::PcieRoot(RootComplexId(0));
        let l_nvme = LinkId(10);
        let l_h2d = LinkId(11);
        let l_host = LinkId(12);

        let fabric = Fabric::build(FabricSpec {
            revision: 1,
            buses: vec![
                SharedBusSpec {
                    id: bus_ddr,
                    peak_bps: 100.0e9,
                    uncertainty_rel: 0.05,
                },
                SharedBusSpec {
                    id: bus_pcie,
                    peak_bps: 50.0e9,
                    uncertainty_rel: 0.05,
                },
            ],
            links: vec![
                // NVMe -> HostRam: shares HostDdr + PcieRoot, release 0.0 s.
                LinkSpec {
                    id: l_nvme,
                    kind: LinkKind::NvmeDirect,
                    src: DomainId::Storage(VolumeId(0)),
                    dst: DomainId::HostRam(NumaNodeId(0)),
                    curve: curve(0.0, 50.0e9),
                    couplings: vec![
                        BusCoupling {
                            bus: bus_ddr,
                            direction: BusDirection::Write,
                            weight: 1.0,
                        },
                        BusCoupling {
                            bus: bus_pcie,
                            direction: BusDirection::Bidirectional,
                            weight: 1.0,
                        },
                    ],
                },
                // HostRam -> VRAM: shares HostDdr + PcieRoot, release 0.5 ms.
                LinkSpec {
                    id: l_h2d,
                    kind: LinkKind::CopyEngineH2D,
                    src: DomainId::HostRam(NumaNodeId(0)),
                    dst: DomainId::DeviceVram(DeviceId(0)),
                    curve: curve(0.5e-3, 50.0e9),
                    couplings: vec![
                        BusCoupling {
                            bus: bus_ddr,
                            direction: BusDirection::Read,
                            weight: 1.0,
                        },
                        BusCoupling {
                            bus: bus_pcie,
                            direction: BusDirection::FullDuplexH2D,
                            weight: 1.0,
                        },
                    ],
                },
                // HostMemcpy: shares HostDdr (weight 2.0), release 1.0 ms.
                LinkSpec {
                    id: l_host,
                    kind: LinkKind::HostMemcpy,
                    src: DomainId::HostRam(NumaNodeId(0)),
                    dst: DomainId::HostRam(NumaNodeId(0)),
                    curve: curve(1.0e-3, 50.0e9),
                    couplings: vec![BusCoupling {
                        bus: bus_ddr,
                        direction: BusDirection::Bidirectional,
                        weight: 2.0,
                    }],
                },
            ],
        })
        .unwrap();

        let store = FabricMetricsStore::new(&fabric);
        let fwd = [
            (l_nvme, 50_000_000),
            (l_h2d, 50_000_000),
            (l_host, 50_000_000),
        ];
        let rev = [
            (l_host, 50_000_000),
            (l_h2d, 50_000_000),
            (l_nvme, 50_000_000),
        ];
        let q_fwd = store.quote_composite_links(&fabric, &fwd).unwrap();
        let q_rev = store.quote_composite_links(&fabric, &rev).unwrap();
        assert!((q_fwd.quote.estimated_s - q_rev.quote.estimated_s).abs() < 1e-12);
        assert!(q_fwd.contended_lane_count >= 2);

        // Publish a live BusLedger reservation of 50 GB/s on HostDdr -> cuts remaining
        // HostDdr bandwidth in half, strictly increasing the fluid makespan.
        let ddr_idx = fabric.bus_index(bus_ddr).unwrap();
        let ledger = BusLedger {
            in_flight_weighted_bytes: 0,
            reserved_bps: 50.0e9,
            active_reservations: 1,
        };
        assert!((ledger.remaining_bps(&fabric.buses()[ddr_idx]) - 50.0e9).abs() < 1.0);
        store.publish_bus(
            ddr_idx,
            BusMetrics {
                utilization: 0.5,
                reserved_bps: ledger.reserved_bps,
                in_flight_weighted_bytes: ledger.in_flight_weighted_bytes,
            },
        );
        let q_reserved = store.quote_composite_links(&fabric, &fwd).unwrap();
        assert!(q_reserved.quote.estimated_s > q_fwd.quote.estimated_s);
    }

    #[test]
    fn full_duplex_opposite_directions_do_not_contend() {
        let bus = SharedBusId::UnifiedFabric(SocId(0));
        let l_tx = LinkId(20);
        let l_rx = LinkId(21);
        let fabric = Fabric::build(FabricSpec {
            revision: 1,
            buses: vec![SharedBusSpec {
                id: bus,
                peak_bps: 100.0e9,
                uncertainty_rel: 0.05,
            }],
            links: vec![
                LinkSpec {
                    id: l_tx,
                    kind: LinkKind::CopyEngineH2D,
                    src: DomainId::HostRam(NumaNodeId(0)),
                    dst: DomainId::DeviceVram(DeviceId(0)),
                    curve: curve(0.0, 100.0e9),
                    couplings: vec![BusCoupling {
                        bus,
                        direction: BusDirection::FullDuplexH2D,
                        weight: 1.0,
                    }],
                },
                LinkSpec {
                    id: l_rx,
                    kind: LinkKind::CopyEngineD2H,
                    src: DomainId::DeviceVram(DeviceId(0)),
                    dst: DomainId::HostRam(NumaNodeId(0)),
                    curve: curve(0.0, 100.0e9),
                    couplings: vec![BusCoupling {
                        bus,
                        direction: BusDirection::FullDuplexD2H,
                        weight: 1.0,
                    }],
                },
            ],
        })
        .unwrap();

        let store = FabricMetricsStore::new(&fabric);
        let q = store
            .quote_composite_links(&fabric, &[(l_tx, 100_000_000), (l_rx, 100_000_000)])
            .unwrap();
        // Opposite full-duplex lanes do not contend: 100 MB at 100 GB/s = 1.0 ms (not 2.0 ms).
        assert_eq!(q.contended_lane_count, 0);
        assert!((q.quote.estimated_s - 1.0e-3).abs() < 1e-6);
    }
}
