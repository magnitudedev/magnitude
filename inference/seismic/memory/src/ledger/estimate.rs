//! A reading as the ledger estimated it, and the generic [`StoreEstimate`]
//! every admission decision and embedder policy reads.
//!
//! Zero ML-domain concepts live here: all store-physics, journal lag
//! attribution, wired/WDDM/UMA reserve headroom, and generic binary-search
//! release sizing live in this module, while domain-specific cache policies
//! operate outside ledger locks on borrowed snapshots.

use std::time::{Duration, Instant};

use seismic_topology::StoreIdentity;

use crate::observation::{DeviceGrantSample, HostSample, Lag, PressureLevel, Supply, WiredLimit};

use super::changes::Sampled;
use super::grant::Footprinted;
use super::headroom::{
    LiveIncrementalInput, StoreHeadroom, StoreHeadroomInput, StoreReserveKind, StoreReservePolicy,
};
use super::state::{FoldedReading, Read, ShortagePersistence, State};
use super::supply::{HostGrant, Observed, Reading};

/// Derive `(peak_hold, peak_half_life)` directly from the store's measured
/// competing-process pulse interval (`others_interval`) and OS counter lag
/// (`lag`): holds flat across 2 full pulse intervals so recurring OS UMA
/// pulses never oscillate, then decays smoothly with a 3x hold half-life.
fn peak_decay_window(others_interval: Option<Duration>, lag: Lag) -> (Duration, Duration) {
    let base = others_interval
        .unwrap_or_else(|| lag.release.max(lag.growth))
        .max(Duration::from_secs(1));
    let hold = base.saturating_mul(2);
    let half_life = hold.saturating_mul(3);
    (hold, half_life)
}

/// Update a time-decayed high-water pulse envelope (`peak_rise` or
/// `peak_wired_rise`):
/// - On idle settle (`settled`) or first reading, resets to `current`.
/// - On a pulse reaching or exceeding the current envelope (`current >= decayed`),
///   raises to `current` and refreshes the calm timer to `now`.
/// - While actively shrinking (`active_shrink`), holds the envelope and
///   refreshes the calm timer so a shrink never decays the pulse it answers.
/// - Over sustained calm readings (`!active_shrink`), holds flat for `peak_hold`
///   and then decays smoothly with `peak_half_life` down to `decay_floor`.
/// - A recurring pulse commensurate with the active envelope
///   (`current >= decayed / 2`) refreshes the calm timer, whereas tiny
///   background jitter (`current < decayed / 2`) never freezes the envelope.
#[allow(clippy::too_many_arguments)]
fn update_peak(
    prev: Option<(u64, Instant, Instant)>,
    current: u64,
    now: Instant,
    settled: bool,
    active_shrink: bool,
    peak_hold: Duration,
    peak_half_life: Duration,
    decay_floor: u64,
) -> (u64, Instant) {
    let Some((prev_peak, prev_peak_at, prev_at)) = prev.filter(|_| !settled) else {
        return (current, now);
    };
    if current >= prev_peak && current > 0 {
        return (current, now);
    }
    if active_shrink {
        return (prev_peak, now);
    }
    if prev_peak == 0 {
        return (0, now);
    }
    let calm = now.saturating_duration_since(prev_peak_at);
    let decayed = if calm <= peak_hold {
        prev_peak
    } else {
        let hold_end = prev_peak_at + peak_hold;
        let dt = now.saturating_duration_since(prev_at.max(hold_end));
        if dt.is_zero() || peak_half_life.is_zero() {
            prev_peak
        } else {
            let factor = 0.5_f64.powf(dt.as_secs_f64() / peak_half_life.as_secs_f64());
            let d = (prev_peak as f64 * factor).floor() as u64;
            if d < decay_floor { 0 } else { d }
        }
    };
    if current >= decayed && current > 0 {
        return (current, now);
    }
    if current >= decayed / 2 && current > 0 {
        return (decayed, now);
    }
    (decayed, prev_peak_at)
}

impl ShortagePersistence {
    pub(crate) fn observe(&mut self, at: Sampled, short: bool) {
        if short {
            self.since.get_or_insert(at);
        } else {
            self.since = None;
        }
    }

    pub(crate) fn duration_at(&self, at: Sampled) -> Option<Duration> {
        self.since.map(|since| at.at().saturating_duration_since(since.at()))
    }
}

/// The ledger's domain-agnostic estimate of one physical store at a reading's
/// instant: every figure one admission decision or embedder policy reads, the
/// entries as they stand and the reading as the journal attributes it.
#[derive(Clone, Debug)]
pub struct StoreEstimate {
    pub(crate) read: Read,
    committed: u64,
    cache: u64,
    /// What entries' holders allocated of them, and cache still releasing.
    allocated: u64,
    /// Of `allocated`, bytes wired by the OS (`Wiring::Wired`).
    wired: u64,
    /// What cache yielded and its holders have not freed yet.
    releasing: u64,
    /// Of `releasing`, what was shed to a shortage (held by no claim).
    shed: u64,
    /// A change of the process's no reading shows yet.
    pending: bool,
    /// The store's readings so far with some of the process's bytes
    /// unobserved ([`Self::unobserved_resident`]).
    unobserved_readings: u64,
    /// The store's readings so far with bytes of the process's that its
    /// use does not hold where the OS counts those out of RAM exactly.
    accounting_violations: u64,
    /// The store's readings so far with a wire count short of the process's
    /// wired bytes ([`Self::unwired_shortfall`]).
    unwired_readings: u64,
    /// Whether the boundary has recorded sustained paging harm.
    boundary_harmed: bool,
    /// Whether the boundary is currently under OS pressure.
    boundary_pressed: bool,
    /// How long a committed-over-budget shortfall has persisted, if any.
    shortage_duration: Option<Duration>,
}

impl StoreEstimate {
    /// The instant of the reading it estimates.
    pub fn at(&self) -> Sampled {
        self.read.at
    }

    /// The store's lag: the longest any change of the process's takes to
    /// show in its live figures ([`Lag`]).
    pub fn lag(&self) -> Duration {
        let lag = self.read.lag;
        lag.release.max(lag.growth)
    }

    /// Committed bytes held.
    pub fn committed(&self) -> u64 {
        self.committed
    }

    /// Cache bytes held (including pool spares).
    pub fn cache(&self) -> u64 {
        self.cache
    }

    /// What entries hold, committed and cache (yielded releasing cache excluded).
    pub fn held(&self) -> u64 {
        self.committed.saturating_add(self.cache)
    }

    /// What the process holds now in the store's room: its entries, plus what
    /// cache shed to a shortage still releases.
    pub fn held_now(&self) -> u64 {
        self.held().saturating_add(self.shed)
    }

    /// Bytes the process allocated: of what it holds, and what cache yielded
    /// that its holders have not freed yet.
    pub fn allocated(&self) -> u64 {
        self.allocated
    }

    /// Lag-reconciled own backed bytes visible to the OS at this reading's
    /// epoch (excludes unbacked promises).
    pub fn in_use(&self) -> u64 {
        self.read.in_use()
    }

    /// Bytes the process currently wires in the store.
    pub fn wired(&self) -> u64 {
        self.wired
    }

    /// What cache yielded that its holders have not freed yet.
    pub fn releasing(&self) -> u64 {
        self.releasing
    }

    /// Of releasing cache, what was shed to a shortage (held by no claim).
    pub fn shed(&self) -> u64 {
        self.shed
    }

    /// What grants' processes hold of their grants in this store's use.
    pub fn credited(&self) -> u64 {
        self.read.credited
    }

    /// The store's supply at the reading: free memory less the OS's target,
    /// clean cache and, when eligible, cold reclaimable pages; below zero
    /// where the OS has fallen below its target by more than the rest gives.
    pub fn supply(&self) -> i64 {
        self.read.supply
    }

    /// Immediate non-swapping supply (`free_beyond_target + clean_cache`),
    /// excluding swap/compressor-backed `cold_reclaimable`.
    pub fn immediate_supply(&self) -> i64 {
        self.read.immediate_supply
    }

    /// Other programs' memory at the reading: what the store uses beyond its
    /// supply and the process's own as the sample shows it.
    pub fn others(&self) -> u64 {
        self.read.others
    }

    /// The process's pageable bytes the OS reported holding outside RAM at the
    /// reading, compressed or swapped.
    pub fn nonresident(&self) -> u64 {
        self.read.nonresident
    }

    /// The process's bytes at the reading that neither what the store used
    /// held nor the OS reported outside RAM.
    pub fn unobserved_resident(&self) -> u64 {
        self.read.unobserved
    }

    /// The store's readings so far at which some of the process's bytes were
    /// unobserved where the OS gives no exact count of those out of RAM.
    pub fn unobserved_readings(&self) -> u64 {
        self.unobserved_readings
    }

    /// The store's readings so far at which bytes were unobserved where the OS
    /// counts those out of RAM exactly (macOS).
    pub fn accounting_violations(&self) -> u64 {
        self.accounting_violations
    }

    /// The wired ceiling's limit at the reading; `None` where no ceiling
    /// bounds the store.
    pub fn wired_limit(&self) -> Option<u64> {
        self.read.ceiling.map(|ceiling| ceiling.limit)
    }

    /// The bytes the OS wires machine-wide at the reading; `None` where no
    /// ceiling bounds the store.
    pub fn wire_count(&self) -> Option<u64> {
        self.read.ceiling.map(|ceiling| ceiling.wired)
    }

    /// What the process wires beyond the OS's wire count at the reading.
    pub fn unwired_shortfall(&self) -> u64 {
        self.read.unwired
    }

    /// The store's readings so far whose wire count was short of the process's
    /// wired bytes.
    pub fn unwired_readings(&self) -> u64 {
        self.unwired_readings
    }

    /// The store's structural capacity at the reading (`Reading::capacity`).
    pub fn capacity(&self) -> u64 {
        self.read.capacity
    }

    /// Total physical bytes of the store (`Reading::total`), without applying
    /// a GPU wired ceiling, bounded by any configured `user_cap`.
    pub fn host_capacity(&self) -> u64 {
        self.read
            .user_cap
            .map_or(self.read.total, |cap| self.read.total.min(cap))
    }

    /// Room in the store's own supply without the wired GPU grant ceiling:
    /// `min(user_cap, (in_use + supply).max(0)) - committed - guarantee`.
    pub fn host_room(&self) -> u64 {
        let room = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        let room = self.read.user_cap.map_or(room, |cap| room.min(cap));
        room.saturating_sub(self.committed.saturating_add(self.guarantee()))
    }

    /// What the process may hold in the store: `min(user_cap, grant, in_use + supply)`.
    pub fn budget(&self) -> u64 {
        self.read.budget()
    }

    /// What the process may hold in the store using immediate non-swapping
    /// supply alone (`free_beyond_target + clean_cache`), bounded by `grant` and `user_cap`.
    pub fn immediate_budget(&self) -> u64 {
        let room = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.immediate_supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        let base = self.read.grant.map_or(room, |grant| grant.min(room));
        self.read.user_cap.map_or(base, |cap| base.min(cap))
    }

    /// Room a new holding may take: the budget less everything held and what
    /// cache shed to a shortage still releases.
    pub fn free(&self) -> u64 {
        self.budget()
            .saturating_sub(self.held().saturating_add(self.shed))
    }

    /// Room a new pinned host holding may take: `pinned_budget` less everything
    /// held and what cache shed to a shortage still releases.
    pub fn pinned_free(&self) -> u64 {
        self.pinned_budget()
            .saturating_sub(self.held().saturating_add(self.shed))
    }

    /// Effective budget ceiling for elastic cache holdings, delegated to
    /// [`StoreReservePolicy::compute`].
    pub fn elastic_budget(&self) -> u64 {
        self.headroom(false).elastic_bank_budget
    }

    /// Hard ceiling above which external budget/supply pressure triggers
    /// elastic bank shrink ([`StoreHeadroom::elastic_bank_hold_ceiling`]):
    /// equals [`Self::elastic_budget`] on discrete/unwired/host stores, and
    /// retains the `unit`-wide hysteresis cushion below `min(immediate_budget -
    /// reclaim_band, wired_cap)` on wired unified Metal stores.
    pub fn elastic_hold_ceiling(&self) -> u64 {
        self.headroom(false).elastic_bank_hold_ceiling
    }

    /// Alias of [`Self::elastic_hold_ceiling`].
    pub fn bank_hold_ceiling(&self) -> u64 {
        self.elastic_hold_ceiling()
    }

    /// Room a new elastic cache holding may take within [`Self::elastic_budget`].
    pub fn elastic_free(&self) -> u64 {
        self.elastic_budget()
            .saturating_sub(self.held().saturating_add(self.shed))
    }

    /// Whether optional elastic caches on this store must stay strictly within
    /// immediate non-swapping supply (wired Apple Metal or unwired unified GPU
    /// host stores).
    pub fn is_elastic_immediate_store(&self) -> bool {
        self.read.ceiling.is_some() || self.is_unwired_unified_host()
    }

    /// Room an optional elastic cache holding may take without spending
    /// swap/compressor-backed `cold_reclaimable`.
    pub fn elastic_immediate_free(&self) -> u64 {
        if self.is_elastic_immediate_store() {
            self.immediate_budget()
                .saturating_sub(self.held().saturating_add(self.shed))
        } else {
            self.free()
        }
    }

    /// The one bound on a physical allocation: the bytes the budget leaves
    /// beside what the process has allocated (releasing bytes included) and
    /// credited to external grants.
    pub fn allocatable(&self) -> u64 {
        self.read.allocatable(self.allocated)
    }

    /// The speed guarantee: others' rise since the reading before.
    pub fn guarantee(&self) -> u64 {
        self.read.rise
    }

    /// High-water single-reading `guarantee` (`others` rise) observed on this
    /// store since open or the last idle settle.
    pub fn peak_guarantee(&self) -> u64 {
        self.read.peak_rise
    }

    /// Others' wired rise since the reading before.
    pub fn wired_rise(&self) -> u64 {
        self.read.wired_rise
    }

    /// Time-decayed high-water single-reading `wired_rise` observed on this
    /// store.
    pub fn peak_wired_rise(&self) -> u64 {
        self.read.peak_wired_rise
    }

    /// What the process holds past the budget less the guarantee.
    pub fn over_guarantee(&self) -> u64 {
        self.held()
            .saturating_add(self.shed)
            .saturating_add(self.guarantee())
            .saturating_sub(self.budget())
    }

    /// What a claim may take beside what is committed and the guarantee: free
    /// room and every cache, which yields to it.
    pub fn room(&self) -> u64 {
        self.budget()
            .saturating_sub(self.committed.saturating_add(self.guarantee()))
    }

    /// The boundary B: the most the process may hold, where it stands.
    pub fn cap(&self) -> Option<u64> {
        self.read.cap
    }

    /// User-configured hard ceiling (`MemoryLimits::max_bytes`), if any.
    pub fn user_cap(&self) -> Option<u64> {
        self.read.user_cap
    }

    /// Whether growth is admissible at the reading (not gated by paging harm
    /// or an open growth-step window).
    pub fn grows(&self) -> bool {
        self.read.grows
    }

    /// Whether runtime elastic bank growth is currently admitted by the
    /// store's paging harm / step-window boundary (`Boundary::admits_growth`).
    pub fn admits_growth(&self) -> bool {
        self.read.grows
    }

    /// OS memory pressure level at the latest reading, if reported.
    pub fn pressure(&self) -> Option<PressureLevel> {
        self.read.pressure
    }

    /// Whether a change of the process's is not yet shown by the reading.
    pub fn pending(&self) -> bool {
        self.pending
    }

    /// The store's pool block granularity at the reading.
    pub fn unit(&self) -> u64 {
        self.read.unit
    }

    /// The store's pool block unit at the latest reading (`State::block_unit`).
    pub fn block_unit(&self) -> u64 {
        self.read.unit
    }

    /// OS-unmanaged device-dedicated bytes folded into this reading.
    pub fn dedicated(&self) -> u64 {
        self.read.dedicated
    }

    /// OS-evicted anonymous bytes (compression/swap-out savings) at the
    /// reading.
    pub fn evicted_anon(&self) -> u64 {
        self.read.evicted_anon
    }

    /// Elastic-cache-only headroom reserved below `budget()`.
    pub fn cache_reserve(&self) -> u64 {
        self.read.cache_reserve
    }

    /// OS/container reserve preserved in immediate supply for unreclaimable
    /// pinned host allocations (`0` on device stores).
    pub fn pinned_reserve(&self) -> u64 {
        self.read.pinned_reserve
    }

    /// Single-owner headroom snapshot from [`StoreReservePolicy::compute`].
    pub fn headroom(&self, allow_critical_veto: bool) -> StoreHeadroom {
        let unclamped_room = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        let budget = self
            .read
            .grant
            .map_or(unclamped_room, |grant| grant.min(unclamped_room));
        let immediate_budget = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.immediate_supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        self.read.policy.compute(StoreHeadroomInput {
            total: self.read.total,
            capacity: self.read.capacity,
            budget,
            immediate_budget,
            others: self.read.others,
            grant: self.read.grant,
            unit: self.read.unit,
            guarantee: self.guarantee(),
            cap: self.read.cap,
            user_cap: self.read.user_cap,
            pressure: self.read.pressure,
            allow_critical_veto,
        })
    }

    /// What the process may hold in the store for unreclaimable pinned host
    /// allocations.
    pub fn pinned_budget(&self) -> u64 {
        self.headroom(false).pinned_budget
    }

    /// What a pinned host allocation may take beside committed memory and the
    /// guarantee: `pinned_budget` less committed memory and `guarantee`.
    pub fn pinned_room(&self) -> u64 {
        self.pinned_budget()
            .saturating_sub(self.committed.saturating_add(self.guarantee()))
    }

    /// Live pinned-host headroom for a fresh `sample` taken during background
    /// host-tier growth, preserving this store's OS/container reserve,
    /// `guarantee`, and any standing boundary `cap`.
    pub fn live_pinned_headroom(&self, sample: &HostSample) -> u64 {
        StoreReservePolicy::host(sample.reclaim_band, u64::MAX).live_incremental_headroom(
            LiveIncrementalInput {
                immediate_supply: Reading::host(sample).immediate_supply(),
                pressure: sample.pressure,
                allow_pressure_veto: false,
                unit: self.read.unit,
                rise: self.guarantee(),
                allocated: self.allocated,
                credited: self.read.credited,
                competing_unbacked: 0,
                extra_demand: 0,
                newly_evicted: 0,
                wired_room: None,
                grant: None,
                cap: self.read.cap,
                user_cap: self.read.user_cap.or(sample.user_cap),
                discrete_live: None,
                total: sample.total,
                others: self.read.others,
            },
        )
    }

    /// Whether this store is an unwired unified GPU host store.
    pub fn is_unwired_unified_host(&self) -> bool {
        self.read.policy.is_unwired_unified()
    }

    /// Whether this store is a wired unified GPU host store (Apple Silicon
    /// Metal `HostGrant::Wired`).
    pub fn is_wired_unified_host(&self) -> bool {
        self.read.policy.is_wired_unified()
    }

    /// Whether this store is a Windows WDDM discrete device store
    /// (`DiscreteCacheReservePolicy::WddmLocal`).
    pub fn is_wddm_local(&self) -> bool {
        self.read.policy.is_wddm_local()
    }

    /// Live incremental headroom on a Windows WDDM discrete device store,
    /// evaluated per slot from a live device query `(live_budget, live_left)`
    /// before allocating a new OS block.
    pub fn live_wddm_bank_headroom(
        &self,
        live_budget: u64,
        live_left: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        let competing_unbacked = self
            .held_now()
            .saturating_sub(self.allocated)
            .saturating_sub(self_reserved_unbacked);
        self.read
            .policy
            .live_incremental_headroom(LiveIncrementalInput {
                immediate_supply: 0,
                pressure: None,
                allow_pressure_veto: false,
                unit: self.read.unit,
                rise: self.guarantee(),
                allocated: self.allocated,
                credited: self.read.credited,
                competing_unbacked,
                extra_demand: 0,
                newly_evicted: 0,
                wired_room: None,
                grant: None,
                cap: self.read.cap,
                user_cap: self.read.user_cap,
                discrete_live: Some((live_budget, live_left)),
                total: self.read.total,
                others: self.read.others,
            })
    }

    /// Generic live incremental headroom on an unwired unified GPU host store
    /// evaluated against a fresh `sample` and optional `extra_demand` /
    /// `self_reserved_unbacked` (domain-agnostic; embedder policy computes any
    /// domain-specific `extra_demand` outside the ledger).
    pub fn live_uma_headroom(
        &self,
        sample: &HostSample,
        extra_demand: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.live_uma_headroom_with_grant(
            sample,
            None,
            extra_demand,
            self_reserved_unbacked,
        )
    }

    /// Like [`Self::live_uma_headroom`], incorporating a fresh live Vulkan
    /// unified heap grant (`device.unified_heap_headroom()`) sampled before
    /// each OS block on the resize thread:
    /// - bounds `dedicated_free` by live `device_local_left` (never adding
    ///   already-allocated dedicated VRAM into `immediate_supply`);
    /// - updates the grant ceiling to live `allocated + credited + grant.left`
    ///   (so mid-growth WDDM budget drops stop growth with 0 overshoot);
    /// - bounds single-block incremental headroom by `grant.max_block_left` so
    ///   cross-heap fragmentation stops cleanly before `block_kinds` refuses;
    /// - deducts `newly_evicted` swap growth since the last reading byte-for-byte.
    pub fn live_uma_headroom_with_grant(
        &self,
        sample: &HostSample,
        live_grant: Option<DeviceGrantSample>,
        extra_demand: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        let (dedicated_free, effective_grant, max_block_left) = match live_grant {
            Some(grant) => {
                let ded_free = self
                    .read
                    .dedicated
                    .min(grant.device_local_left.unwrap_or(grant.left));
                let live_ceiling = self
                    .allocated
                    .saturating_add(self.read.credited)
                    .saturating_add(grant.left)
                    .min(self.read.capacity);
                (ded_free, Some(live_ceiling), grant.max_block_left)
            }
            None => (self.read.dedicated_free, self.read.grant, None),
        };
        let competing_unbacked = self
            .held_now()
            .saturating_sub(self.allocated)
            .saturating_sub(self_reserved_unbacked);
        let newly_evicted = sample.evicted_anon.saturating_sub(self.read.evicted_anon);
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::UnwiredUnified {
                cache_reserve: self.read.cache_reserve,
                reclaim_band: self.read.pinned_reserve.saturating_sub(self.read.unit),
            },
            max_allocation_bytes: u64::MAX,
        };
        let headroom = policy.live_incremental_headroom(LiveIncrementalInput {
            immediate_supply: Reading::host(sample)
                .with_dedicated_free(self.read.dedicated, dedicated_free)
                .immediate_supply(),
            pressure: sample.pressure,
            allow_pressure_veto: false,
            unit: self.read.unit,
            rise: self.guarantee(),
            allocated: self.allocated,
            credited: self.read.credited,
            competing_unbacked,
            extra_demand,
            newly_evicted,
            wired_room: None,
            grant: effective_grant,
            cap: self.read.cap,
            user_cap: self.read.user_cap.or(sample.user_cap),
            discrete_live: None,
            total: self.read.total,
            others: self.read.others,
        });
        max_block_left.map_or(headroom, |max_block| headroom.min(max_block))
    }

    /// Generic live incremental headroom on a wired unified GPU host store
    /// (e.g. Apple Silicon Metal `HostGrant::Wired`), evaluated against a
    /// fresh `sample`.
    pub fn live_wired_headroom(&self, sample: &HostSample, self_reserved_unbacked: u64) -> u64 {
        let competing_unbacked = self
            .held_now()
            .saturating_sub(self.allocated)
            .saturating_sub(self_reserved_unbacked);
        let newly_evicted = sample.evicted_anon.saturating_sub(self.read.evicted_anon);
        let wired_room = match (self.read.ceiling, sample.wired) {
            (Some(ceiling), Some(wired)) => {
                let effective_limit = match wired.limit {
                    WiredLimit::OsDefault => ceiling.limit,
                    WiredLimit::Set(bytes) => bytes.min(ceiling.limit),
                };
                Some(
                    effective_limit
                        .saturating_sub(wired.wire_count)
                        .saturating_sub(ceiling.execution_reserve()),
                )
            }
            _ => None,
        };
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::WiredUnified {
                reclaim_band: sample.reclaim_band,
                wired_limit: self.read.ceiling.map_or(self.read.total, |c| c.limit),
            },
            max_allocation_bytes: u64::MAX,
        };
        policy.live_incremental_headroom(LiveIncrementalInput {
            immediate_supply: Reading::host(sample).immediate_supply(),
            pressure: sample.pressure,
            allow_pressure_veto: true,
            unit: self.read.unit,
            rise: self.guarantee(),
            allocated: self.allocated,
            credited: self.read.credited,
            competing_unbacked,
            extra_demand: 0,
            newly_evicted,
            wired_room,
            grant: self.read.grant,
            cap: self.read.cap,
            user_cap: self.read.user_cap.or(sample.user_cap),
            discrete_live: None,
            total: sample.total,
            others: self.read.others,
        })
    }

    /// Least physical release (whole multiples of `release_unit`, capped at
    /// `victim_bytes`) satisfying a monotone predicate `satisfies(released)`,
    /// or `None` when even releasing all `victim_bytes` cannot satisfy it.
    pub fn min_release_for(
        victim_bytes: u64,
        release_unit: u64,
        satisfies: impl Fn(u64) -> bool,
    ) -> Option<u64> {
        if victim_bytes == 0 || !satisfies(victim_bytes) {
            return None;
        }
        let unit = release_unit.max(1).min(victim_bytes);
        let max_units = victim_bytes.div_ceil(unit);
        let release_for = |units: u64| units.saturating_mul(unit).min(victim_bytes);
        let mut lo = 1u64;
        let mut hi = max_units;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if satisfies(release_for(mid)) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(release_for(lo))
    }

    /// Whether the boundary has recorded sustained paging harm at this reading.
    pub fn boundary_harmed(&self) -> bool {
        self.boundary_harmed
    }

    /// Whether the boundary is currently under OS pressure at this reading.
    pub fn boundary_pressed(&self) -> bool {
        self.boundary_pressed
    }

    /// How long committed memory has continuously exceeded `budget()`.
    pub fn shortage_duration(&self) -> Option<Duration> {
        self.shortage_duration
    }

    /// Bytes by which `held_now()` exceeds `budget()` (or `0` when within
    /// budget).
    pub fn over_budget(&self) -> u64 {
        self.held_now().saturating_sub(self.budget())
    }
}

impl State {
    /// The estimate of the store now; `None` before its first reading.
    pub(crate) fn estimate(&self) -> Option<StoreEstimate> {
        self.folded.map(|folded| self.estimate_at(folded.read))
    }

    /// The estimate of the store at `read`'s OS figures with what the process
    /// holds now.
    pub(crate) fn estimate_at(&self, read: Read) -> StoreEstimate {
        StoreEstimate {
            read,
            committed: self.committed,
            cache: self.cache,
            allocated: self.allocated,
            wired: self.wired,
            releasing: self.releasing,
            shed: self.releasing.saturating_sub(self.taken),
            pending: self.journal.pending(),
            unobserved_readings: self.unobserved_readings,
            accounting_violations: self.accounting_violations,
            unwired_readings: self.unwired_readings,
            boundary_harmed: self.boundary.harmed().is_some(),
            boundary_pressed: self.boundary.pressed().is_some(),
            shortage_duration: self.persistence.duration_at(read.at),
        }
    }

    /// The reading a decision is judged at: `at`, or else the latest folded
    /// reading.
    ///
    /// # Panics
    /// Where the store was never read.
    pub(crate) fn reading(&self, store: &StoreIdentity, at: Option<Read>) -> Read {
        at.or(self.folded.map(|folded| folded.read))
            .unwrap_or_else(|| {
                panic!("invariant violated: {store:?} admits before its first reading")
            })
    }

    /// The estimate at the latest reading.
    ///
    /// # Panics
    /// Where the store was never read.
    pub(crate) fn judged(&self, store: &StoreIdentity) -> StoreEstimate {
        self.estimate_at(self.reading(store, None))
    }

    /// Fold in `reading`, sampled at `at`, `events` (unconsumed OS pressure
    /// events), `after_idle` (whether the store had no readings across an
    /// unmonitored idle sleep), and `footprints` (pre-sampled outside the lock).
    pub(crate) fn read(
        &mut self,
        store: &StoreIdentity,
        at: Sampled,
        reading: Reading,
        events: u64,
        after_idle: bool,
        footprints: &Footprinted,
    ) {
        self.readings += 1;
        self.waiting = false;
        let settled = after_idle && events == 0;
        let lag = reading.lag();
        let counted_at = reading.paging().map_or(at.at(), |paging| paging.counted.at);
        let wired_at = reading.ceiling().map_or(at.at(), |ceiling| ceiling.at);
        let own = self.own();
        let visible = self.journal.visible(own, at, at.at(), lag);
        let counted = self.journal.visible(own, at, counted_at, lag);
        let wired_own = self.journal.visible(own, at, wired_at, lag).wired;
        self.journal
            .settle(at, counted_at.min(wired_at).min(at.at()), lag);
        let shown = !self.journal.pending();
        let figures = reading.supply();

        let pageable = visible.allocated.saturating_sub(visible.wired);
        let reclaimed = reading.own_reclaimed();
        let nonresident = reclaimed.map_or(0, |own| own.bytes.min(pageable));
        let resident = visible.allocated - nonresident;

        let rest_u64 = reading
            .clean_cache_supply()
            .saturating_add(self.cold_supply(&reading, figures));
        let total = reading.total();
        let supply_i128 = (i128::from(figures.free_beyond_target) + i128::from(rest_u64))
            .min(i128::from(total));
        let supply = i64::try_from(supply_i128).unwrap_or_else(|_| {
            if supply_i128 < 0 {
                i64::MIN
            } else {
                i64::MAX
            }
        });

        let used = (i128::from(total) - i128::from(supply)).clamp(0, i128::from(u64::MAX)) as u64;
        let unobserved = resident.saturating_sub(used);
        if unobserved > 0 {
            if reclaimed.is_some_and(|own| own.exact) {
                self.accounting_violations += 1;
                tracing::error!(
                    target: "seismic::memory",
                    unobserved,
                    resident,
                    used,
                    "the ledger holds bytes in RAM that the store's use does not, where the OS reports its own pages out of RAM exactly"
                );
            } else {
                self.unobserved_readings += 1;
            }
        }

        let credited = self
            .credited(store, footprints)
            .min(used.saturating_sub(resident - unobserved));
        let in_use = resident - unobserved + credited;
        let stored = reclaimed.map_or(0, |own| own.stored.min(nonresident));
        let raw_others = (used - in_use).saturating_sub(stored);

        let prev = self.folded;
        let prev_read = prev.map(|folded| folded.read);
        let unshown_growth = own.allocated.saturating_sub(visible.allocated);
        let flushed = match prev_read.filter(|_| !settled && unshown_growth > 0) {
            None => 0,
            Some(before) => {
                let risen = raw_others.saturating_sub(before.others);
                let fall = i128::from(before.supply)
                    - i128::from(supply)
                    - (i128::from(in_use) - i128::from(before.in_use()));
                let drop = u64::try_from(fall.max(0)).expect("a supply's fall fits u64");
                unshown_growth.min(risen).min(drop)
            }
        };
        let visible_allocated = visible.allocated + flushed;
        let in_use = in_use + flushed;
        let others = raw_others - flushed;

        if settled {
            self.boundary.settle_idle();
        }

        let observed_rise = match prev_read.filter(|_| !settled) {
            None => 0,
            Some(before) if !(before.shown && shown) => before.rise,
            Some(before) => {
                let risen = others.saturating_sub(before.others);
                let fall = i128::from(before.supply)
                    - i128::from(supply)
                    - (i128::from(in_use) - i128::from(before.in_use()));
                risen.min(u64::try_from(fall.max(0)).expect("a supply's fall fits u64"))
            }
        };

        if let Some(paging) = reading.paging() {
            let room = in_use.saturating_add(figures.total());
            let free = u64::try_from(figures.free_beyond_target.max(0))
                .unwrap_or(0)
                .saturating_add(reading.clean_cache_supply());
            let held = self.held_now();
            self.boundary.observe(Observed {
                paging,
                live_at: at.at(),
                reclaim_band: reading.reclaim_band(),
                others_step: observed_rise,
                allocated: counted.allocated,
                live_allocated: own.allocated,
                held,
                room,
                free,
                unit: self.unit(),
                events,
                committed: self.committed,
            });
        }

        let rise = match (prev_read.filter(|_| !settled), self.boundary.harmed()) {
            (Some(before), Some(_)) if before.shown && shown => others.saturating_sub(before.others),
            _ => observed_rise,
        };

        let mut wired_others = prev.and_then(|before| before.wired_others);
        let mut unwired = 0;
        let mut wired_rise = 0;
        let grant = match reading.grant() {
            Some(HostGrant::Wired { ceiling, left }) => {
                let (others_wired, rise) = match ceiling.wired.checked_sub(wired_own) {
                    Some(others_wired) => {
                        let judged =
                            !settled && prev_read.is_some_and(|before| before.shown) && shown;
                        let rise = wired_others
                            .filter(|_| judged)
                            .map_or(0, |before| others_wired.saturating_sub(before));
                        wired_others = Some(others_wired);
                        (others_wired, rise)
                    }
                    None => {
                        unwired = wired_own - ceiling.wired;
                        self.unwired_readings += 1;
                        (wired_others.unwrap_or(ceiling.wired), 0)
                    }
                };
                wired_rise = rise;
                let live_driver_delta = left
                    .map(|l| ceiling.limit.saturating_sub(l).saturating_sub(visible_allocated))
                    .unwrap_or(0);
                let reserve = ceiling.execution_reserve().max(live_driver_delta);
                let wired_grant = ceiling
                    .limit
                    .saturating_sub(others_wired)
                    .saturating_sub(reserve);
                let grant = match left {
                    Some(left) => {
                        let extra_reserve = reserve.saturating_sub(live_driver_delta);
                        wired_grant.min(
                            visible_allocated
                                .saturating_add(left)
                                .min(ceiling.limit)
                                .saturating_sub(extra_reserve),
                        )
                    }
                    None => wired_grant,
                };
                Some(grant)
            }
            Some(HostGrant::Limit(limit)) => Some(limit),
            Some(HostGrant::Budget { capacity, left }) => {
                Some(visible_allocated.saturating_add(left).min(capacity))
            }
            None => None,
        };

        if let Some(before) = prev_read.filter(|before| !settled && before.others != others) {
            let interval = at.at().duration_since(before.at.at());
            self.others_interval = Some(
                self.others_interval
                    .map_or(interval, |shortest| shortest.min(interval)),
            );
        }

        let paged = reading.paging().is_some();
        let unit = self.block_unit();
        let immediate_supply = reading.immediate_supply();
        let pinned_reserve = reading.pinned_reserve(unit);
        let cache_reserve = reading.cache_reserve();
        let policy = reading.reserve_policy_spec(u64::MAX);
        let (cap, grows) = (self.boundary.cap(), !paged || self.boundary.admits_growth());
        let active_shrink = self.releasing > 0;
        let now = at.at();
        let (peak_hold, peak_half_life) = peak_decay_window(self.others_interval, lag);
        let decay_floor = reading.paging().map_or(4096, |p| p.page_bytes.max(1));
        let (peak_rise, peak_rise_at) = update_peak(
            prev_read.map(|before| (before.peak_rise, before.peak_rise_at, before.at.at())),
            rise,
            now,
            settled,
            active_shrink,
            peak_hold,
            peak_half_life,
            decay_floor,
        );
        let (peak_wired_rise, peak_wired_rise_at) = update_peak(
            prev_read.map(|before| {
                (
                    before.peak_wired_rise,
                    before.peak_wired_rise_at,
                    before.at.at(),
                )
            }),
            wired_rise,
            now,
            settled,
            active_shrink,
            peak_hold,
            peak_half_life,
            decay_floor,
        );

        let read = Read {
            at,
            capacity: reading.capacity(),
            total: reading.total(),
            dedicated: reading.dedicated(),
            dedicated_free: reading.dedicated_free(),
            supply,
            immediate_supply,
            pinned_reserve,
            cache_reserve,
            policy,
            unit,
            visible: visible_allocated,
            nonresident,
            unobserved,
            credited,
            others,
            rise,
            peak_rise,
            peak_rise_at,
            wired_rise,
            peak_wired_rise,
            peak_wired_rise_at,
            grant,
            ceiling: reading.ceiling(),
            unwired,
            lag,
            shown,
            pressure: reading.paging().and_then(|p| p.pressure),
            evicted_anon: reading.paging().map_or(0, |p| p.evicted_anon),
            cap,
            user_cap: reading.user_cap(),
            grows,
        };
        self.folded = Some(FoldedReading {
            read,
            wired_others,
            answered: prev.and_then(|before| before.answered),
        });
        let committed_short = self.committed > read.budget();
        self.persistence.observe(at, committed_short);
    }

    /// The cold pages of `reading` that count as supply: available when host
    /// paging is monitored (`harm.is_some()`) and the store is not an unwired
    /// unified GPU host store. Where the OS does not isolate the process's own
    /// cold pages (`own_cold == None`), conservatively subtracts our own
    /// pageable cache bytes so we never treat our own cache as others' cold
    /// supply.
    fn cold_supply(&self, reading: &Reading, figures: Supply) -> u64 {
        let Some(paging) = reading.paging() else {
            return figures.cold_reclaimable;
        };
        if paging.harm.is_none() || reading.reserve_policy_spec(u64::MAX).is_unwired_unified() {
            return 0;
        }
        match paging.own_cold {
            Some(_) => figures.cold_reclaimable.min(paging.cold),
            None => {
                let own_idle = self.cache.min(self.allocated.saturating_sub(self.wired));
                figures.cold_reclaimable.saturating_sub(own_idle)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_decay_window_derives_from_others_interval() {
        let lag = Lag {
            release: Duration::from_secs(1),
            growth: Duration::from_secs(1),
        };
        let (hold, half_life) = peak_decay_window(Some(Duration::from_secs(4)), lag);
        assert_eq!(hold, Duration::from_secs(8));
        assert_eq!(half_life, Duration::from_secs(24));
    }

    #[test]
    fn update_peak_decays_through_small_jitter_while_holding_commensurate_pulses() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let t0 = Instant::now();
        let hold = Duration::from_secs(2);
        let half_life = Duration::from_secs(6);
        let floor = 4096;

        let (p0, at0) = update_peak(None, 2 * GIB, t0, false, false, hold, half_life, floor);
        assert_eq!(p0, 2 * GIB);

        let (mut p, mut at, mut prev_t) = (p0, at0, t0);
        for sec in 1..=20 {
            let now = t0 + Duration::from_secs(sec);
            let (next_p, next_at) = update_peak(
                Some((p, at, prev_t)),
                2 * MIB,
                now,
                false,
                false,
                hold,
                half_life,
                floor,
            );
            p = next_p;
            at = next_at;
            prev_t = now;
        }
        assert!(p <= 260 * MIB, "small jitter must not freeze peak: {p}");

        let (p_rec, at_rec) = update_peak(
            Some((2 * GIB, t0, t0 + Duration::from_secs(1))),
            GIB,
            t0 + Duration::from_secs(2),
            false,
            false,
            hold,
            half_life,
            floor,
        );
        assert_eq!(p_rec, 2 * GIB);
        assert_eq!(at_rec, t0 + Duration::from_secs(2));
    }

    #[test]
    fn min_release_for_binary_searches_monotone_predicate() {
        const MIB: u64 = 1 << 20;
        // Need at least 25 MiB released in 8 MiB steps out of 64 MiB -> 32 MiB.
        assert_eq!(
            StoreEstimate::min_release_for(64 * MIB, 8 * MIB, |r| r >= 25 * MIB),
            Some(32 * MIB)
        );
        // Unsatisfiable -> None.
        assert_eq!(
            StoreEstimate::min_release_for(64 * MIB, 8 * MIB, |r| r >= 65 * MIB),
            None
        );
        // Zero victim -> None.
        assert_eq!(StoreEstimate::min_release_for(0, 8 * MIB, |_| true), None);
    }
}
