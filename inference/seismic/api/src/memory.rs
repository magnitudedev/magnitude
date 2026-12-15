pub use crate::Charges;
pub use seismic_runtime::memory::host_page;
pub use seismic_runtime::memory::{
    AllocationFailure, Backed, BackedCharge, CarvableCharge, Carved, Change, Charge, Charging,
    DeviceSample, DiscoveryPressureSource, DropInChange, Entry, Grant, HostBlock,
    NoBlockingAllocationGuard, PageSize, Refused, ScopedDrop, Store, SystemFootprints, Tally,
    Wiring, assert_blocking_allocation_allowed, enter_no_blocking_allocation, init_process_sources,
};

/// Store admission, claims and immutable observations for embedding policies.
pub mod ledger {
    pub use seismic_runtime::memory::ledger::{
        AdmitBudget, AdmitIntent, AdmitOutcome, CacheReclaimer, Cached, Changes, Changing, Claim,
        Claiming, EntryBehavior, EntryClass, EntryId, Footprints, Grant, GrantMode, GuaranteeId,
        Keeping, LiveIncrementalInput, LocalReclaimer, OpenChange, Owner, OwnerId, OwnerReport,
        OwnerTag, PoolDraw, PoolId, PoolReclaimer, PoolSummary, PressureWatch, PreviewOutcome,
        Reading, Reclaim, ReclaimClass, ReclaimError, ReclaimOutcome, ReclaimablePool,
        ReliefBoundary, ReliefOffer, Sampled, Short, Standing, StoreEstimate, StoreRequirement,
        StoreReserveKind, StoreReservePolicy, StoreSnapshot, Value, WakeToken,
    };
    pub use seismic_runtime::memory::ledger::{
        DiscreteCacheReservePolicy, ProjectionMode, StoreHeadroomInput,
        discrete_cuda_elastic_headroom, discrete_device_cache_reserve,
        discrete_device_safe_occupancy, discrete_host_aperture, discrete_host_aperture_access_path,
        discrete_host_aperture_static, unified_gpu_bank_reserve, unwired_uma_os_reserve,
        wddm_local_cache_reserve,
    };
    pub use seismic_runtime::memory::ledger::{MemoryScope, ScopedGroup, StoreAccount};
}

#[cfg(feature = "fixtures")]
pub use seismic_runtime::memory::DeviceGrant;
pub use seismic_runtime::memory::{StoreReadings, aperture_absolute_limit, own_lag};

impl crate::Device {
    /// Physical store selected for this contract at device open.
    pub fn placed_store(&self, contract: crate::Contract) -> crate::StoreIdentity {
        self.inner.placed_store(contract)
    }

    /// Read the ledger views reached by this device using one stamped sample.
    pub fn read_memory(
        &self,
        sample: &DeviceSample,
        own: &ledger::StoreAccount,
        host: &ledger::StoreAccount,
        after_idle: bool,
    ) -> StoreReadings {
        sample.read_memory(&self.inner, own, host, after_idle)
    }
}

#[cfg(feature = "fixtures")]
pub use seismic_runtime::memory::process_ledgers;

impl crate::Device {
    pub fn memory_group(&self, scope: &ledger::MemoryScope) -> ledger::ScopedGroup {
        scope.open(&self.inner)
    }
}
