//! Pure ML memory policy over borrowed [`seismic::memory::ledger::StoreSnapshot`]
//! and [`seismic::memory::ledger::StoreEstimate`] values.
//!
//! Zero live store state and zero ledger locks live here:
//! - [`vocabulary`]: ML domain kinds (`CommittedKind`, `CacheKind`, `PoolClass`,
//!   `Need`, `LoadShape`, `StoreShape`, `RequestRows`, `size`) and bijective
//!   mappings to/from `seismic::memory::ledger` identifiers (`OwnerTag`,
//!   `PoolId`, `GuaranteeId`, `ReclaimClass`, `OwnerReport`).
//! - [`estimate`]: pure elastic bank economics (`BankEconomics`, `EstimateExt`)
//!   over borrowed `StoreEstimate` / `StoreSnapshot`.
//! - [`admission`]: pure ML eligibility, protection, victim ranking,
//!   `free_for`, `preemptible_by_value`, relief planning, and `ReliefOffer`
//!   construction over borrowed `StoreSnapshot`.

pub mod admission;
pub mod estimate;
pub mod vocabulary;

#[allow(unused_imports)]
pub use admission::{
    free_for, plan_relief, preemptible_by_value, rank_cache_victims, relief_offer_for_owner,
    relief_offers_from_snapshot, Frees, HoldingKind, PolicyReliefPlan, RankedVictim, Relief,
};
#[allow(unused_imports)]
pub use estimate::{BankEconomics, BankMarginals, EstimateExt};
#[allow(unused_imports)]
pub use vocabulary::{
    next_serving_request_id, request_slot_guarantee, size, CacheKind, CommittedKind, GrantRole,
    LoadShape, Need, OwnerReportExt, PoolClass, RequestRows, StoreShape, Value, ValueExt,
    WARMUP_REQUEST_ID,
};
