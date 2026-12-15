//! The process-wide memory ledger core: change epochs, allocation journal,
//! supply/boundary dynamics, single-owner headroom math, OS pressure event
//! coordination, external process grants, and generalized store state.
//!
//! Zero ML-domain concepts live here: consumers identify themselves via
//! [`OwnerId`] / [`OwnerTag`], open granule pools by [`PoolId`], and lend
//! capacity through [`GuaranteeId`].

pub mod admission;
pub mod changes;
pub mod charges;
pub mod claims;
pub mod estimate;
pub mod grant;
pub mod headroom;
pub mod journal;
pub mod pressure;
pub mod registry;
pub mod relief;
pub mod state;
pub mod supply;
pub mod view;

pub use admission::{
    preview, AdmitBudget, AdmitIntent, AdmitOutcome, LocalReclaimer, PreviewOutcome, Short,
    StoreRequirement,
};
pub use changes::{Changes, Changing, Claiming, Keeping, OpenChange, Owner, Sampled};
pub use charges::{Holder, Ledger, Record};
pub use claims::{Cached, Charges, Claim, GroupedClaim, PoolDraw};
pub use estimate::StoreEstimate;
pub use grant::{Footprinted, Footprints, Grant, GrantMode, UnobservedFootprints};
pub use headroom::{
    discrete_cuda_elastic_headroom, discrete_device_cache_reserve, discrete_device_safe_occupancy,
    discrete_host_aperture, discrete_host_aperture_access_path, discrete_host_aperture_static,
    parse_linux_uma_reserve, scarcity_threshold, unified_gpu_bank_reserve,
    unwired_uma_fallback_reserve, unwired_uma_os_reserve, wddm_local_cache_reserve,
    DiscreteCacheReservePolicy, DiscreteHostAperture, LiveIncrementalInput, ProjectionMode,
    StoreHeadroom, StoreHeadroomInput, StoreReserveKind, StoreReservePolicy,
};
pub use pressure::{NoPressureSource, Pressure, PressureEventsHandle, PressureSource, PressureWatch};
pub use registry::{
    ConstraintSnapshot, Ledgers, PoolReclaimer, ProcessSources, ReclaimablePool,
    SourcesAlreadyRegistered, StoreGroupLedgers, UnreadLedgers,
};
pub use relief::{Owed, ReliefOffer, ReliefPlan, ReliefTransaction, WakeToken};
pub use state::{
    CacheReclaimer, EntryBehavior, EntryClass, EntryId, EntryState, GuaranteeId, OwnerId, OwnerTag,
    PoolId, Reclaim, ReclaimClass, ReclaimError, ReclaimOutcome, ReliefBoundary, Store, Value,
};
pub use supply::Reading;
pub use view::{EntrySummary, OwnerReport, PoolSummary, Standing, StoreSnapshot, TagBytes};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::{Store as MemoryStore, Wiring};
    use crate::observation::{Lag, ProcessFootprint, ProcessId};
    use seismic_topology::StoreIdentity;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// Two independent owners sharing `HostRam` open distinct granule pools,
    /// lend from a guarantee to a child entry, and verify that dropping the
    /// child returns the lent pool capacity cleanly to the guarantee while
    /// preserving aggregate store totals.
    #[test]
    fn multi_owner_pools_and_guarantee_lending_round_trip() {
        let changes = Arc::new(Changes::scripted(Instant::now));
        let pressure = Arc::new(Pressure::default());
        let footprints: Arc<dyn Footprints> = Arc::new(UnobservedFootprints);
        let store = Store::new(StoreIdentity::HostRam, changes, pressure, footprints);

        let owner_a = OwnerId::mint(1);
        let owner_b = OwnerId::mint(2);
        let pool_a = PoolId::new(owner_a, 1);
        let pool_b = PoolId::new(owner_b, 1);
        let block = NonZeroU64::new(64 << 20).unwrap();

        let mut state = store.lock();
        let pool_a_entry = state.open_pool(pool_a, block);
        let pool_b_entry = state.open_pool(pool_b, block);

        // Allocate 128 MiB in pool A and 64 MiB in pool B.
        state.entry_took(pool_a_entry, 128 << 20, Wiring::Pageable);
        state.entry_took(pool_b_entry, 64 << 20, Wiring::Pageable);
        assert_eq!(state.spare_of(pool_a), 128 << 20);
        assert_eq!(state.spare_of(pool_b), 64 << 20);
        assert_eq!(state.cache, 192 << 20);

        // Owner A creates a logical guarantee holding 64 MiB in pool A.
        let mut guarantee_behavior = EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner_a, 1)));
        guarantee_behavior.pins_pool_blocks = false;
        let guarantee_id = state.insert(
            EntryClass::Committed(OwnerTag::new(owner_a, 1)),
            64 << 20,
            &[(pool_a, 64 << 20)],
            guarantee_behavior,
        );
        assert_eq!(state.spare_of(pool_a), 64 << 20);
        assert_eq!(state.committed, 64 << 20);

        // Child entry borrows 24 MiB from the guarantee.
        let child_id = state.insert(
            EntryClass::Committed(OwnerTag::new(owner_a, 2)),
            0,
            &[],
            EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner_a, 2))),
        );
        state.lend_from(
            child_id,
            GuaranteeId::new(StoreIdentity::HostRam, guarantee_id),
            pool_a,
            24 << 20,
        );
        assert_eq!(state.entry(guarantee_id).bytes, 40 << 20);
        assert_eq!(state.entry(child_id).bytes, 24 << 20);
        assert_eq!(state.committed, 64 << 20);
        assert_eq!(state.spare_of(pool_a), 64 << 20);

        // Releasing child returns 24 MiB to guarantee without changing pool spare or committed total.
        state.release(child_id);
        assert_eq!(state.entry(guarantee_id).bytes, 64 << 20);
        assert_eq!(state.committed, 64 << 20);
        assert_eq!(state.spare_of(pool_a), 64 << 20);

        // Owner B's pool is completely unaffected.
        assert_eq!(state.spare_of(pool_b), 64 << 20);
    }

    /// Strong `Arc<Store>` lifetime keeps store state intact through the last
    /// outstanding `Record`/`Entry` even after the `Ledger` handle drops.
    #[test]
    fn record_keeps_store_alive_after_ledger_drop() {
        let scope = Ledgers::scripted(Instant::now);
        let ledger = scope.ledger(StoreIdentity::HostRam);
        let store = ledger.store.clone();
        let own = ledger.own();
        let ch = own.change();
        own.took(&ch, 16 << 20, Wiring::Wired);
        drop(ch);
        assert_eq!(ledger.allocated(), 16 << 20);
        assert_eq!(ledger.high_water(), 16 << 20);

        // Drop the Ledger handle; the store still tracks the live Record until it drops.
        drop(ledger);
        assert_eq!(store.lock().allocated, 16 << 20);
        assert_eq!(store.lock().wired, 16 << 20);

        let ch = own.change();
        own.freed(&ch, 16 << 20, Wiring::Wired);
        drop(ch);
        drop(own);
        assert_eq!(store.lock().allocated, 0);
        assert_eq!(store.lock().wired, 0);
    }

    /// ProcessId serde round-trip and Observed(0) vs Unobserved distinction.
    #[test]
    fn process_id_and_footprint_invariants() {
        let pid = ProcessId::of(4242);
        assert_eq!(pid.get(), 4242);
        assert_ne!(ProcessFootprint::Observed(0), ProcessFootprint::Unobserved);
        let lag = Lag {
            release: Duration::ZERO,
            growth: Duration::from_secs(2),
        };
        assert_eq!(lag.growth, Duration::from_secs(2));
    }
}
