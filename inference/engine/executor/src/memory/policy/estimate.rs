//! Pure ML elastic bank economics over borrowed
//! [`seismic::memory::ledger::StoreEstimate`] and
//! [`seismic::memory::ledger::StoreSnapshot`] values.
//!
//! Zero ledger locks and zero mutable store state: every budget, headroom,
//! growth-room, hold-room, and binary-searched release formula runs purely over
//! borrowed snapshots.

use seismic::memory::ledger::{
    EntryClass, LiveIncrementalInput, OwnerId, StoreEstimate, StoreReserveKind, StoreReservePolicy,
    StoreSnapshot, Value,
};
use seismic::HostSample;

use super::vocabulary::{CacheKind, PoolClass};

/// Optional victim-specific marginal bank values supplied by the ML expert
/// bank controller when comparing bank growth against `GraphSlots` or `Prefix`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BankMarginals {
    pub graph_slots: Option<Value>,
    pub prefix: Option<Value>,
}

/// Direct ML naming extensions on [`StoreEstimate`] for store-physics figures
/// that need no snapshot scan.
pub trait EstimateExt {
    /// Effective budget ceiling for elastic bank holdings (`elastic_budget`).
    fn bank_budget(&self) -> u64;

    /// Room a new elastic bank holding may take within [`Self::bank_budget`].
    fn bank_free(&self) -> u64;

    /// Live incremental headroom for `BankTier::Bank` growth on a wired unified
    /// GPU host store (Apple Silicon Metal).
    fn live_wired_bank_headroom(&self, sample: &HostSample, self_reserved_unbacked: u64) -> u64;
}

impl EstimateExt for StoreEstimate {
    fn bank_budget(&self) -> u64 {
        self.elastic_budget()
    }

    fn bank_free(&self) -> u64 {
        self.elastic_free()
    }

    fn live_wired_bank_headroom(&self, sample: &HostSample, self_reserved_unbacked: u64) -> u64 {
        self.live_wired_headroom(sample, self_reserved_unbacked)
    }
}

/// Pure ML bank economics projected from a borrowed [`StoreSnapshot`] and
/// [`StoreEstimate`] outside all ledger locks.
#[derive(Clone, Copy, Debug)]
pub struct BankEconomics<'a> {
    estimate: &'a StoreEstimate,
    cache_of: [u64; CacheKind::ALL.len()],
    bank_spare: u64,
    bank_value: Value,
    graph_slots_yield_to_bank: bool,
    prefix_yields_to_bank: bool,
    releasable_prefix: u64,
}

impl<'a> BankEconomics<'a> {
    /// Project bank economics from a borrowed `snapshot` (using its embedded
    /// [`StoreEstimate`]) for `(owner, rank)` with default marginals.
    /// Returns `None` if `snapshot` has no folded reading yet.
    pub fn from_snapshot(snapshot: &'a StoreSnapshot, owner: OwnerId, rank: u32) -> Option<Self> {
        Self::from_snapshot_with_marginals(snapshot, owner, rank, BankMarginals::default())
    }

    /// Project bank economics from a borrowed `snapshot` (using its embedded
    /// [`StoreEstimate`]) for `(owner, rank)` with explicit victim `marginals`.
    pub fn from_snapshot_with_marginals(
        snapshot: &'a StoreSnapshot,
        owner: OwnerId,
        rank: u32,
        marginals: BankMarginals,
    ) -> Option<Self> {
        let estimate = snapshot.estimate()?;
        Some(Self::from_snapshot_with_estimate(
            snapshot, estimate, owner, rank, marginals,
        ))
    }

    /// Project bank economics from a borrowed `snapshot` and an explicit
    /// `estimate` (for example a pinned `room_after` estimate) for `(owner, rank)`.
    pub fn from_snapshot_with_estimate(
        snapshot: &'a StoreSnapshot,
        estimate: &'a StoreEstimate,
        owner: OwnerId,
        rank: u32,
        marginals: BankMarginals,
    ) -> Self {
        let mut cache_of = [0u64; CacheKind::ALL.len()];
        let mut bank_max: Option<Value> = None;
        let mut graph_slots_max: Option<Value> = None;
        let mut prefix_max: Option<Value> = None;

        for entry in &snapshot.entries {
            if entry.bytes == 0 || entry.class.owner() != owner {
                continue;
            }
            match entry.class {
                EntryClass::Cache(_, rc) => {
                    if let Some(kind) = CacheKind::from_reclaim_class(rc) {
                        cache_of[kind.index()] =
                            cache_of[kind.index()].saturating_add(entry.bytes);
                        match kind {
                            CacheKind::Bank => {
                                bank_max =
                                    Some(bank_max.map_or(entry.value, |cur| cur.max(entry.value)));
                            }
                            CacheKind::GraphSlots => {
                                graph_slots_max = Some(
                                    graph_slots_max
                                        .map_or(entry.value, |cur| cur.max(entry.value)),
                                );
                            }
                            CacheKind::Prefix => {
                                prefix_max = Some(
                                    prefix_max.map_or(entry.value, |cur| cur.max(entry.value)),
                                );
                            }
                            _ => {}
                        }
                    }
                }
                EntryClass::Pool(_) => {
                    cache_of[CacheKind::Spare.index()] =
                        cache_of[CacheKind::Spare.index()].saturating_add(entry.bytes);
                }
                EntryClass::Committed(_) => {}
            }
        }

        let bank_spare = snapshot.spare_of(PoolClass::Records(rank).pool_id(owner));
        let bank_value = bank_max.unwrap_or(Value::NONE);
        let graph_slots_yield_to_bank =
            cache_kind_yields_to_bank(marginals.graph_slots.or(bank_max), graph_slots_max);
        let prefix_yields_to_bank =
            cache_kind_yields_to_bank(marginals.prefix.or(bank_max), prefix_max);
        let releasable_prefix = snapshot.releasable_bytes(|entry| {
            matches!(
                entry.class,
                EntryClass::Cache(tag, rc)
                    if tag.owner == owner && CacheKind::from_reclaim_class(rc) == Some(CacheKind::Prefix)
            )
        });

        Self {
            estimate,
            cache_of,
            bank_spare,
            bank_value,
            graph_slots_yield_to_bank,
            prefix_yields_to_bank,
            releasable_prefix,
        }
    }

    /// Underlying borrowed store estimate.
    pub fn estimate(&self) -> &'a StoreEstimate {
        self.estimate
    }

    /// Cache bytes of `kind` held across the store.
    pub fn cache_of(&self, kind: CacheKind) -> u64 {
        self.cache_of[kind.index()]
    }

    /// Effective budget ceiling for elastic bank holdings.
    pub fn bank_budget(&self) -> u64 {
        self.estimate.bank_budget()
    }

    /// Room a new elastic bank holding may take within [`Self::bank_budget`].
    pub fn bank_free(&self) -> u64 {
        self.estimate.bank_free()
    }

    /// Free granules in this owner/rank's records pool (`PoolClass::Records(rank)`).
    pub fn bank_spare(&self) -> u64 {
        self.bank_spare
    }

    /// Highest live per-byte [`Value`] of held `CacheKind::Bank` entries.
    pub fn bank_value(&self) -> Value {
        self.bank_value
    }

    /// Whether `CacheKind::GraphSlots` yields to `CacheKind::Bank` growth.
    pub fn graph_slots_yield_to_bank(&self) -> bool {
        self.graph_slots_yield_to_bank
    }

    /// Whether `CacheKind::Prefix` yields to `CacheKind::Bank` growth.
    pub fn prefix_yields_to_bank(&self) -> bool {
        self.prefix_yields_to_bank
    }

    /// Maximum net bytes evicting `CacheKind::Prefix` can release from `held()`.
    pub fn releasable_prefix(&self) -> u64 {
        self.releasable_prefix
    }

    /// Current bank/table/bank-spare holdings.
    fn bank_held(&self) -> u64 {
        self.cache_of(CacheKind::Bank)
            .saturating_add(self.cache_of(CacheKind::Table))
            .saturating_add(self.bank_spare)
    }

    /// Non-bank cache bytes (`GraphSlots`, `Prefix`) that currently yield to
    /// `CacheKind::Bank` under the per-byte value comparison.
    pub fn yielding_cache(&self) -> u64 {
        let graph_slots = if self.graph_slots_yield_to_bank {
            self.cache_of(CacheKind::GraphSlots)
        } else {
            0
        };
        let prefix = if self.prefix_yields_to_bank {
            self.releasable_prefix
        } else {
            0
        };
        graph_slots.saturating_add(prefix)
    }

    /// Holdings competing with the elastic bank against `bank_budget()` /
    /// `pinned_budget()` / `cap()`.
    pub fn held_non_yielding(&self) -> u64 {
        self.estimate.held().saturating_sub(self.yielding_cache())
    }

    /// Portion of `planned_prefill_reserve` not yet physically held in
    /// non-yielding `CacheKind::GraphSlots` on this store.
    pub fn unallocated_prefill_reserve(&self, planned_prefill_reserve: u64) -> u64 {
        if self.graph_slots_yield_to_bank {
            planned_prefill_reserve
        } else {
            planned_prefill_reserve.saturating_sub(self.cache_of(CacheKind::GraphSlots))
        }
    }

    /// Room available to elastic bank growth under `rise` (host supply pulse)
    /// and `wired_rise` (wired ceiling pulse), treating `reclaimed_cache`
    /// non-bank cache bytes as available to the bank.
    fn room_for_growth_with(&self, rise: u64, wired_rise: u64, reclaimed_cache: u64) -> u64 {
        if self.estimate.wired_limit().is_some() {
            let budget = self.bank_budget().saturating_sub(rise.max(wired_rise));
            self.room_in_with(budget, 0, reclaimed_cache)
        } else {
            self.room_in_with(self.bank_budget(), rise, reclaimed_cache)
        }
    }

    fn room_for_growth(&self, rise: u64, wired_rise: u64) -> u64 {
        self.room_for_growth_with(rise, wired_rise, self.yielding_cache())
    }

    fn gate_growth(&self, room: u64) -> u64 {
        if self.estimate.grows() {
            room
        } else {
            room.min(self.bank_held())
        }
    }

    fn room_in(&self, budget: u64, reserve: u64) -> u64 {
        self.room_in_with(budget, reserve, self.yielding_cache())
    }

    fn room_in_with(&self, budget: u64, reserve: u64, reclaimed_cache: u64) -> u64 {
        let bank = self.bank_held().saturating_add(reclaimed_cache);
        let beside = self
            .estimate
            .committed()
            .saturating_add(self.estimate.cache().saturating_sub(bank))
            .saturating_add(self.estimate.shed());
        let room = budget.saturating_sub(beside.saturating_add(reserve));
        self.estimate
            .cap()
            .map_or(room, |cap| room.min(cap.saturating_sub(beside)))
    }

    /// Room the store leaves the bank and its records pool's spare granules
    /// before growth's harm/step gate.
    pub fn import_room(&self) -> u64 {
        self.room_for_growth(self.estimate.guarantee(), self.estimate.wired_rise())
    }

    /// Total elastic bank room for `BankHolding::Experts` during one-shot
    /// post-startup settlement (`settle_bank_after_startup` /
    /// `settle_device_bank_sync`):
    /// - uses ungated load-import room (`import_room` / `unwired_uma_import_room`)
    ///   because startup settlement is the deferred load-time import (guarded
    ///   per OS block on the resize thread) and runs right after
    ///   `settled_read_after(..., true)` before runtime `Boundary::admits_growth`
    ///   opens;
    /// - deducts already-claimed `CacheKind::Table` records (which
    ///   `Ledger::backing` does not reclaim for `Experts`) and
    ///   `device_growth_reserve` (parked head/component bytes);
    /// - on unified host stores (both wired Metal and unwired UMA), preserves
    ///   `unallocated_prefill_reserve(prefill_idle_class_bytes)` so startup
    ///   never overshoots into Request 1's prefill arena only to evict slots
    ///   and lose `RunStage::Resident` on the very first prompt.
    pub fn startup_bank_room(
        &self,
        prefill_idle_class_bytes: u64,
        device_growth_reserve: u64,
    ) -> u64 {
        let table = self.cache_of(CacheKind::Table);
        if self.estimate.is_unwired_unified_host() {
            self.unwired_uma_import_room(
                prefill_idle_class_bytes.max(device_growth_reserve),
                0,
            )
            .saturating_sub(table)
        } else if self.estimate.is_wired_unified_host() {
            self.import_room()
                .saturating_sub(table)
                .saturating_sub(self.unallocated_prefill_reserve(prefill_idle_class_bytes))
                .saturating_sub(device_growth_reserve)
        } else {
            self.import_room()
                .saturating_sub(table)
                .saturating_sub(device_growth_reserve)
        }
    }

    /// Room the store leaves the bank for holding already-resident slots
    /// without subtracting the transient `guarantee` derivative.
    pub fn hold_room(&self) -> u64 {
        self.hold_room_with(self.yielding_cache())
    }

    /// Counterfactual [`Self::hold_room`] if `reclaimed_cache` bytes of
    /// non-bank cache yield to the bank.
    pub fn hold_room_with(&self, reclaimed_cache: u64) -> u64 {
        self.room_in_with(self.bank_budget(), 0, reclaimed_cache)
    }

    /// Runtime growth target for an elastic bank.
    pub fn target(&self) -> u64 {
        self.gate_growth(self.import_room())
    }

    /// Runtime growth room for an elastic bank, reserving the time-decayed
    /// `peak_guarantee` and `peak_wired_rise` envelopes.
    pub fn grow_room(&self) -> u64 {
        let rise = self.estimate.guarantee().max(self.estimate.peak_guarantee());
        let wired_rise = self
            .estimate
            .wired_rise()
            .max(self.estimate.peak_wired_rise());
        self.gate_growth(self.room_for_growth(rise, wired_rise))
    }

    // -----------------------------------------------------------------------
    // Pinned host-tier economics
    // -----------------------------------------------------------------------

    pub fn pinned_budget(&self) -> u64 {
        self.estimate.pinned_budget()
    }

    pub fn pinned_free(&self) -> u64 {
        self.estimate.pinned_free()
    }

    pub fn pinned_room(&self) -> u64 {
        self.estimate.pinned_room()
    }

    pub fn pinned_import_room(&self) -> u64 {
        self.room_in(self.pinned_budget(), self.estimate.guarantee())
    }

    pub fn pinned_hold_room(&self) -> u64 {
        self.pinned_hold_room_with(self.yielding_cache())
    }

    pub fn pinned_hold_room_with(&self, reclaimed_cache: u64) -> u64 {
        self.room_in_with(self.pinned_budget(), 0, reclaimed_cache)
    }

    pub fn pinned_target(&self) -> u64 {
        self.gate_growth(self.pinned_import_room())
    }

    pub fn pinned_grow_room(&self) -> u64 {
        let rise = self.estimate.guarantee().max(self.estimate.peak_guarantee());
        self.gate_growth(self.room_in(self.pinned_budget(), rise))
    }

    pub fn live_pinned_headroom(&self, sample: &HostSample) -> u64 {
        self.estimate.live_pinned_headroom(sample)
    }

    // -----------------------------------------------------------------------
    // Unwired UMA & live headroom economics
    // -----------------------------------------------------------------------

    /// Single-owner unwired-UMA incremental headroom over borrowed estimate
    /// figures (optionally counterfactual with `evicted_cache` and
    /// `evicts_graph_slots`).
    #[allow(clippy::too_many_arguments)]
    fn unwired_uma_incremental_headroom(
        &self,
        immediate_supply: i64,
        rise: u64,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
        evicted_cache: u64,
        evicts_graph_slots: bool,
    ) -> u64 {
        let held = self.bank_held();
        let clamped = evicted_cache.min(self.estimate.cache().saturating_sub(held));
        let allocated_before = self.estimate.allocated();
        let physical = clamped.min(allocated_before);
        let allocated = allocated_before.saturating_sub(physical);
        let held_now = self.estimate.held_now().saturating_sub(clamped);
        let supply = immediate_supply.saturating_add(i64::try_from(physical).unwrap_or(i64::MAX));

        let competing_unbacked = held_now
            .saturating_sub(allocated)
            .saturating_sub(self_reserved_unbacked);

        let unallocated_prefill = if evicts_graph_slots {
            let gs_after = self.cache_of(CacheKind::GraphSlots).saturating_sub(clamped);
            planned_prefill_reserve.saturating_sub(gs_after)
        } else if evicted_cache > 0 {
            // Counterfactual `bank_growth_room` treats retained GraphSlots as
            // non-yielding against `prefill_reserve`.
            planned_prefill_reserve.saturating_sub(self.cache_of(CacheKind::GraphSlots))
        } else {
            self.unallocated_prefill_reserve(planned_prefill_reserve)
        };
        let extra_demand = unallocated_prefill.saturating_add(remaining_non_bank_load);

        let cache_reserve = self.estimate.cache_reserve();
        let unit = self.estimate.unit();
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::UnwiredUnified {
                cache_reserve,
                reclaim_band: self.estimate.pinned_reserve().saturating_sub(unit),
            },
            max_allocation_bytes: u64::MAX,
        };
        // `elastic_budget()` is invariant under cache eviction and equals
        // `min(budget - cache_reserve, immediate_budget - cache_reserve - unit, grant - cache_reserve - unit)`.
        let effective_grant = self
            .estimate
            .is_unwired_unified_host()
            .then(|| {
                self.estimate
                    .elastic_budget()
                    .saturating_add(cache_reserve)
                    .saturating_add(unit)
            });

        policy.live_incremental_headroom(LiveIncrementalInput {
            immediate_supply: supply,
            pressure: self.estimate.pressure(),
            allow_pressure_veto: false,
            unit,
            rise,
            allocated,
            credited: self.estimate.credited(),
            competing_unbacked,
            extra_demand,
            newly_evicted: 0,
            wired_room: None,
            grant: effective_grant,
            cap: self.estimate.cap(),
            user_cap: self.estimate.user_cap(),
            discrete_live: None,
            total: self.estimate.host_capacity(),
            others: self.estimate.others(),
        })
    }

    /// Total non-displacing settlement room on an unwired unified host store.
    pub fn unwired_uma_settlement_room(&self) -> u64 {
        self.estimate.cache().saturating_add(
            self.unwired_uma_incremental_headroom(
                self.estimate.immediate_supply(),
                self.estimate.guarantee(),
                0,
                0,
                0,
                0,
                false,
            ),
        )
    }

    /// Total elastic bank room at load import on an unwired unified host store.
    pub fn unwired_uma_import_room(
        &self,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
    ) -> u64 {
        self.bank_held().saturating_add(
            self.unwired_uma_incremental_headroom(
                self.estimate.immediate_supply(),
                self.estimate.guarantee(),
                planned_prefill_reserve,
                remaining_non_bank_load,
                0,
                0,
                false,
            ),
        )
    }

    /// Total elastic bank growth room for runtime derivation on an unwired
    /// unified host store.
    pub fn unwired_uma_grow_room(
        &self,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
    ) -> u64 {
        let rise = self.estimate.guarantee().max(self.estimate.peak_guarantee());
        let room = self.bank_held().saturating_add(
            self.unwired_uma_incremental_headroom(
                self.estimate.immediate_supply(),
                rise,
                planned_prefill_reserve,
                remaining_non_bank_load,
                0,
                0,
                false,
            ),
        );
        self.gate_growth(room)
    }

    /// Live incremental headroom for `BankTier::Bank` growth on an unwired
    /// unified GPU host store evaluated against a fresh `sample`.
    pub fn live_uma_bank_headroom(
        &self,
        sample: &HostSample,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.live_uma_bank_headroom_with_grant(
            sample,
            None,
            planned_prefill_reserve,
            remaining_non_bank_load,
            self_reserved_unbacked,
        )
    }

    /// Like [`Self::live_uma_bank_headroom`], incorporating a fresh live
    /// Vulkan unified heap grant (`device.unified_heap_headroom()`) sampled
    /// before each OS block on the resize thread.
    pub fn live_uma_bank_headroom_with_grant(
        &self,
        sample: &HostSample,
        live_grant: Option<seismic::memory::Grant>,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        let extra_demand = self
            .unallocated_prefill_reserve(planned_prefill_reserve)
            .saturating_add(remaining_non_bank_load);
        self.estimate.live_uma_headroom_with_grant(
            sample,
            live_grant,
            extra_demand,
            self_reserved_unbacked,
        )
    }

    /// Live incremental headroom for `BankTier::Bank` growth on a wired unified
    /// GPU host store (Apple Silicon Metal).
    pub fn live_wired_bank_headroom(
        &self,
        sample: &HostSample,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.estimate
            .live_wired_headroom(sample, self_reserved_unbacked)
    }

    // -----------------------------------------------------------------------
    // Counterfactual bank growth room & binary-searched prefix release
    // -----------------------------------------------------------------------

    /// Additional admissible bytes available to elastic bank growth above
    /// current bank/table/bank-spare holdings if `reclaimed_cache` bytes of
    /// non-bank cache (`GraphSlots` or `Prefix`) were evicted.
    pub fn bank_growth_room(
        &self,
        reclaimed_cache: u64,
        evicts_graph_slots: bool,
        prefill_reserve: u64,
    ) -> u64 {
        if !self.estimate.grows() {
            return 0;
        }
        let held = self.bank_held();
        let rise = self.estimate.guarantee().max(self.estimate.peak_guarantee());
        let total = if self.estimate.is_unwired_unified_host() {
            held.saturating_add(self.unwired_uma_incremental_headroom(
                self.estimate.immediate_supply(),
                rise,
                prefill_reserve,
                0,
                0,
                reclaimed_cache,
                evicts_graph_slots,
            ))
        } else {
            let wired_rise = self
                .estimate
                .wired_rise()
                .max(self.estimate.peak_wired_rise());
            self.room_for_growth_with(rise, wired_rise, reclaimed_cache)
        };
        total.saturating_sub(held)
    }

    /// Additional admissible bytes available to pinned host-tier bank growth
    /// above current bank/table/bank-spare holdings if `reclaimed_cache` bytes
    /// of non-bank cache were evicted, preserving unallocated `prefill_reserve`.
    pub fn pinned_bank_growth_room(
        &self,
        reclaimed_cache: u64,
        evicts_graph_slots: bool,
        prefill_reserve: u64,
    ) -> u64 {
        if !self.estimate.grows() {
            return 0;
        }
        let held = self.bank_held();
        let rise = self.estimate.guarantee().max(self.estimate.peak_guarantee());
        let unallocated_prefill = if evicts_graph_slots {
            prefill_reserve
        } else {
            self.unallocated_prefill_reserve(prefill_reserve)
        };
        self.room_in_with(self.pinned_budget(), rise, reclaimed_cache)
            .saturating_sub(unallocated_prefill)
            .saturating_sub(held)
    }

    /// Least physical release (whole multiples of `release_unit`, capped at
    /// `victim_bytes`) of non-`GraphSlots` cache (`Prefix`) whose admissible
    /// [`Self::bank_growth_room`] reaches `needed_growth`, or `None` when even
    /// releasing all `victim_bytes` cannot fund `needed_growth`.
    pub fn min_prefix_release(
        &self,
        needed_growth: u64,
        victim_bytes: u64,
        release_unit: u64,
        prefill_reserve: u64,
    ) -> Option<u64> {
        if needed_growth == 0 {
            return None;
        }
        StoreEstimate::min_release_for(victim_bytes, release_unit, |released| {
            self.bank_growth_room(released, false, prefill_reserve) >= needed_growth
        })
    }

    /// Least physical release (whole multiples of `release_unit`, capped at
    /// `victim_bytes`) of non-`GraphSlots` cache (`Prefix`) whose counterfactual
    /// [`Self::hold_room_with`] reaches `target_above_floor`, or `None` when
    /// even releasing all `victim_bytes` cannot cover `target_above_floor`.
    pub fn min_prefix_hold_release(
        &self,
        target_above_floor: u64,
        victim_bytes: u64,
        release_unit: u64,
    ) -> Option<u64> {
        if target_above_floor == 0 {
            return None;
        }
        StoreEstimate::min_release_for(victim_bytes, release_unit, |released| {
            self.hold_room_with(released) >= target_above_floor
        })
    }
}

fn cache_kind_yields_to_bank(bank: Option<Value>, target: Option<Value>) -> bool {
    match (bank, target) {
        (Some(bank), Some(target)) => target <= bank,
        (None, Some(target)) => target == Value::NONE,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_memory::ledger::Ledgers;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use seismic::memory::Wiring;
    use seismic::memory::ledger::{
        AdmitIntent, AdmitOutcome, CacheReclaimer, Reading, Reclaim, ReclaimError,
        ReclaimOutcome, ReliefBoundary, StoreRequirement,
    };
    use seismic::{ColdPages, Counted, HostSample, Lag, Supply};
    use seismic::{PhysicalIdentity, StoreIdentity};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    struct NoopReclaimer;
    impl CacheReclaimer for NoopReclaimer {
        fn reclaim(
            &self,
            _need: u64,
            _boundary: ReliefBoundary,
        ) -> Result<ReclaimOutcome, ReclaimError> {
            Ok(ReclaimOutcome::AtFloor)
        }
    }

    fn host_sample(now: Instant, total: u64, free: u64) -> HostSample {
        HostSample {
            at: now,
            page_bytes: 4096,
            total,
            supply: Supply {
                free_beyond_target: free as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: Counted {
                at: now,
                lag: Duration::ZERO,
            },
            cold: ColdPages::default(),
            evicted_anon: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            lag: Lag {
                release: Duration::ZERO,
                growth: Duration::ZERO,
            },
            user_reserve: 0,
            user_cap: None,
        }
    }

    #[test]
    fn bank_growth_room_and_min_prefix_release_over_borrowed_snapshot() {
        let now = Instant::now();
        let ledgers = Ledgers::scripted(move || now);
        let owner = ledgers.mint_owner();
        let store = StoreIdentity::DeviceMemory(PhysicalIdentity::Registry(1));
        let ledger = ledgers.ledger(store.clone());

        // Discrete 10 GiB device with 0 reserve.
        let reading = Reading::device(
            10 * GIB,
            10 * GIB,
            Lag {
                release: Duration::ZERO,
                growth: Duration::ZERO,
            },
        );
        ledger.read(ledger.sampled(now), reading);

        // Hold 6 GiB committed load.
        let group = ledgers.group([store.clone()]);
        let load_req = StoreRequirement::committed(
            store.clone(),
            super::super::vocabulary::CommittedKind::Load.owner_tag(owner),
            6 * GIB,
        );
        let _load = match ledger.change(|k| {
            group.admit(&k.claims(), AdmitIntent::new(owner, vec![load_req]))
        }) {
            AdmitOutcome::Admitted(claim) => claim,
            _ => panic!("load must admit"),
        };

        // Hold 2 GiB elastic bank (value = 20s / 2 GiB) and 2 GiB prefix cache (value = 5s / 2 GiB).
        let reclaimer: Arc<dyn CacheReclaimer> = Arc::new(NoopReclaimer);
        let bank_cache = ledger
            .cache(
                CacheKind::Bank.owner_tag(owner),
                CacheKind::Bank.reclaim_class(),
                2 * GIB,
                &[],
                Value::per_byte(20.0, NonZeroU64::new(2 * GIB).unwrap()),
                Reclaim::Backed(Arc::downgrade(&reclaimer)),
            )
            .expect("bank cache fits");

        let prefix_cache = ledger
            .cache(
                CacheKind::Prefix.owner_tag(owner),
                CacheKind::Prefix.reclaim_class(),
                2 * GIB,
                &[],
                Value::per_byte(5.0, NonZeroU64::new(2 * GIB).unwrap()),
                Reclaim::Backed(Arc::downgrade(&reclaimer)),
            )
            .expect("prefix cache fits");

        // Capture immutable snapshot; all policy runs outside ledger locks.
        let snap = ledger.snapshot();
        let econ = BankEconomics::from_snapshot(&snap, owner, 0).expect("reading folded");

        assert_eq!(econ.bank_budget(), 10 * GIB);
        assert_eq!(econ.bank_free(), 0);
        assert_eq!(econ.cache_of(CacheKind::Bank), 2 * GIB);
        assert_eq!(econ.cache_of(CacheKind::Prefix), 2 * GIB);
        assert_eq!(econ.releasable_prefix(), 2 * GIB);
        assert!(econ.prefix_yields_to_bank(), "lower-value prefix yields to bank");

        // With 0 bytes reclaimed, bank cannot grow beyond its 2 GiB holding.
        assert_eq!(econ.bank_growth_room(0, false, 0), 0);
        // Reclaiming 512 MiB of prefix opens exactly 512 MiB of bank growth room.
        assert_eq!(econ.bank_growth_room(512 * MIB, false, 0), 512 * MIB);
        // Reclaiming all 2 GiB of prefix opens 2 GiB of bank growth room.
        assert_eq!(econ.bank_growth_room(2 * GIB, false, 0), 2 * GIB);

        // `min_prefix_release` binary-searches in `release_unit` (256 MiB) steps:
        // needing 300 MiB rounds up to 2 * 256 MiB = 512 MiB.
        assert_eq!(
            econ.min_prefix_release(300 * MIB, 2 * GIB, 256 * MIB, 0),
            Some(512 * MIB)
        );
        // Needing more than available victim bytes (3 GiB > 2 GiB) returns None.
        assert_eq!(
            econ.min_prefix_release(3 * GIB, 2 * GIB, 256 * MIB, 0),
            None
        );

        // Also check `min_prefix_hold_release`: holding 2.5 GiB above floor requires releasing 512 MiB.
        assert_eq!(
            econ.min_prefix_hold_release(2 * GIB + 512 * MIB, 2 * GIB, 256 * MIB),
            Some(512 * MIB)
        );
        drop((bank_cache, prefix_cache));
    }

    #[test]
    fn pinned_bank_growth_room_respects_prefill_reserve_and_pinned_budget() {
        let now = Instant::now();
        let ledgers = Ledgers::scripted(move || now);
        let owner = ledgers.mint_owner();
        let ledger = ledgers.ledger(StoreIdentity::HostRam);

        // 16 GiB host RAM, 8 GiB free, 0 reclaim_band.
        let sample = host_sample(now, 16 * GIB, 8 * GIB);
        ledger.read(ledger.sampled(now), Reading::host(&sample));

        let reclaimer: Arc<dyn CacheReclaimer> = Arc::new(NoopReclaimer);
        // Value GraphSlots higher than bank so they do NOT yield to bank.
        let gs = ledger
            .cache(
                CacheKind::GraphSlots.owner_tag(owner),
                CacheKind::GraphSlots.reclaim_class(),
                1 * GIB,
                &[],
                Value::per_byte(100.0, NonZeroU64::new(1 * GIB).unwrap()),
                Reclaim::Backed(Arc::downgrade(&reclaimer)),
            )
            .expect("graph slots fit");

        let bank = ledger
            .cache(
                CacheKind::Bank.owner_tag(owner),
                CacheKind::Bank.reclaim_class(),
                2 * GIB,
                &[],
                Value::per_byte(10.0, NonZeroU64::new(2 * GIB).unwrap()),
                Reclaim::Backed(Arc::downgrade(&reclaimer)),
            )
            .expect("bank fits");
        // Back 2 GiB so `allocated` is non-zero.
        let ch = bank.entry().change();
        bank.entry().took(&ch, 2 * GIB, Wiring::Pageable);
        drop(ch);

        let snap = ledger.snapshot();
        let econ = BankEconomics::from_snapshot(&snap, owner, 0).expect("reading folded");
        assert!(!econ.graph_slots_yield_to_bank());
        // With 1 GiB non-yielding GraphSlots already held, a 1.5 GiB prefill reserve
        // has only 512 MiB unallocated.
        assert_eq!(econ.unallocated_prefill_reserve(1 * GIB + 512 * MIB), 512 * MIB);
        // If GraphSlots are evicted (`evicts_graph_slots = true`), the full 1.5 GiB
        // prefill reserve is unallocated and must be preserved.
        let room_keeping_gs = econ.pinned_bank_growth_room(0, false, 1 * GIB + 512 * MIB);
        let room_evicting_gs = econ.pinned_bank_growth_room(1 * GIB, true, 1 * GIB + 512 * MIB);
        assert_eq!(
            room_keeping_gs, room_evicting_gs,
            "evicting 1 GiB GraphSlots frees 1 GiB room but unallocates 1 GiB of prefill reserve"
        );
        drop((gs, bank));
    }
}
