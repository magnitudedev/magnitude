//! The expert bank's size in one store, derived from the store's ledger.
//!
//! The bank is cache: it holds whatever room no committed claim, no other
//! cache and the speed guarantee hold, between its floor
//! and the slot count past which the measured miss curve saves nothing.
//! The ledger's estimate gives that room (`Estimate::target`), and
//! [`shared_targets`] divides it among a store's holdings, recomputed at
//! every reading; nothing of it is stored, so a reading after memory frees
//! derives the larger bank whatever came before. The block is the one
//! threshold, both ways ([`held_target`]): the bank grows once the room
//! holds a block more than it holds, and shrinks once it holds a block more
//! than the room, so a move of the room within a block (others' jitter)
//! resizes nothing. [`bank_move`] turns a target and the slots held into
//! the one resize a store may run.

use crate::domain::BankHolding;
use crate::memory::ledger::{DeviceLedgers, Estimate};
use crate::planning::BankTier;

/// Facts of one store's bank for one load: its floor and ceiling from the
/// plan, the granule pool's block and the miss curve's saturation. None of
/// them is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankShape {
    /// The granule pool's block: the least resize either way, and the unit
    /// for shedding `owed` bytes.
    block_bytes: u64,
    /// The slots one decode step holds at once, held as committed memory
    /// (`CommittedKind::BankFloor`), never cache.
    floor_slots: u64,
    /// The most slots the bank may hold: the plan's ceiling, or fewer where
    /// the measured miss curve stops falling sooner, as a slot past it
    /// saves nothing and so takes no room.
    saturation_slots: u64,
}

impl BankShape {
    /// The shape of a bank of `floor` to `ceiling` slots (the plan's, its
    /// structure's most), growing by `block_bytes`, bounded by `bound` slots
    /// (its ceiling, or fewer where a tier holds nothing beside a whole device
    /// bank): it holds at most the lesser of the two.
    ///
    /// # Panics
    /// Where the floor lies past the ceiling: a plan that is no bank.
    pub fn new(block_bytes: u64, floor: u64, ceiling: u64, bound: u64) -> Self {
        assert!(floor <= ceiling, "invariant violated: a bank floor of {floor} slots past its ceiling of {ceiling}");
        Self { block_bytes, floor_slots: floor, saturation_slots: ceiling.min(bound).max(floor) }
    }

    /// The granule pool's block: the least resize either way, so a target
    /// moves what the holding holds only once it lies a block from it
    /// ([`held_target`]).
    pub fn block_bytes(&self) -> u64 {
        self.block_bytes
    }

    /// The shape of a host tier of at most `ceiling` host slots, growing by
    /// `block_bytes`, bounded by `bound`, beside a device bank that is
    /// `whole` ([`crate::planning::ExpertBankPlan::whole_at`]). A host tier
    /// serves only the experts the device lacks: while the device holds
    /// every expert it holds none, however much host RAM is free.
    pub fn host(block_bytes: u64, ceiling: u64, bound: u64, whole: bool) -> Self {
        let bound = match whole {
            true => 0,
            false => bound,
        };
        Self::new(block_bytes, 0, ceiling, bound)
    }

    pub fn floor_slots(&self) -> u64 {
        self.floor_slots
    }

    pub fn saturation_slots(&self) -> u64 {
        self.saturation_slots
    }
}

/// The most slots in `[from, to]` whose charge beyond `from`'s fits `room`,
/// `charge` the bank's charge at a slot count (its resident charge, which
/// rises in steps where a slot crosses its storage's granule, and never
/// falls): what a load's plan sizes its bank by beside what it commits,
/// and what the bank's target is at every reading.
///
/// # Panics
/// Where `from` lies past `to`. A charge that fails fails the search.
pub fn slots_within<E>(room: u64, (from, to): (u64, u64), charge: &dyn Fn(u64) -> Result<u64, E>) -> Result<u64, E> {
    assert!(from <= to, "invariant violated: slots from {from} past {to}");
    let admitted = charge(from)?.saturating_add(room);
    // The charge never falls with more slots: the last count within it.
    let (mut fits, mut over) = (from, to + 1);
    while over - fits > 1 {
        let middle = fits + (over - fits) / 2;
        match charge(middle)? <= admitted {
            true => fits = middle,
            false => over = middle,
        }
    }
    Ok(fits)
}

/// The slots a holding of `shape` holds within `room` bytes above its
/// floor, as `charge` holds slots ([`slots_within`]), within
/// `[floor, saturation]`: its floor where the room holds no step.
pub fn target_slots(room: u64, shape: &BankShape, charge: &dyn Fn(u64) -> u64) -> u64 {
    slots_within(room, (shape.floor_slots, shape.saturation_slots), &|slots| Ok::<_, std::convert::Infallible>(charge(slots)))
        .unwrap_or_else(|never| match never {})
}

fn import_slots_in_estimate<E>(
    estimate: &Estimate,
    (floor, ceiling): (u64, u64),
    prefill_idle_class_bytes: u64,
    remaining_non_bank_load: u64,
    charge: &dyn Fn(u64) -> Result<u64, E>,
) -> Result<u64, E> {
    assert!(floor <= ceiling, "invariant violated: slots from {floor} past {ceiling}");
    let room = if estimate.is_unwired_unified_host() {
        estimate.unwired_uma_import_room(prefill_idle_class_bytes, remaining_non_bank_load)
    } else {
        estimate.import_room().saturating_sub(remaining_non_bank_load)
    };
    if ceiling == floor {
        return Ok(floor);
    }
    // Check the `whole` (`ceiling`) endpoint first: exact candidate demand can
    // drop at `whole` when tail decode-stage scratch disappears.
    if charge(ceiling)? <= room {
        return Ok(ceiling);
    }
    // Search strictly partial candidates `(floor, ceiling)` directly against
    // `room`, falling back to mandatory `floor` if no optional slot fits
    // (never raising the optional limit to `charge(floor)` when `floor` itself
    // exceeds `room`).
    if floor + 1 >= ceiling || charge(floor + 1)? > room {
        return Ok(floor);
    }
    let (mut fits, mut over) = (floor + 1, ceiling);
    while over - fits > 1 {
        let middle = fits + (over - fits) / 2;
        match charge(middle)? <= room {
            true => fits = middle,
            false => over = middle,
        }
    }
    Ok(fits)
}

/// Largest bank slot count in `[plan.floor(), plan.ceiling]` whose exact
/// incremental `demand(slots)` mapped onto `BankTier::Bank` fits the bank
/// store's import room, retaining mandatory `plan.floor()` handling when no
/// optional slot above the floor fits.
///
/// On unwired unified host stores (`Estimate::is_unwired_unified_host`),
/// prices the full `demand(slots)` (including deferred bank floor, elastic
/// records, shared decode stage, layout, placed allocations, slab tables, and
/// pooled tables) against
/// `Estimate::unwired_uma_import_room(prefill, remaining_non_bank_load)` so
/// optional bank slots never spend `cache_reserve`, `unit`, `guarantee`,
/// competing unbacked claims, unclaimed non-bank load bytes (such as vision
/// weights or unclaimed head upload peak), or `prefill_idle_class_bytes`.
/// On discrete and wired stores, bounds `import_room()` by
/// `remaining_non_bank_load` without reserving `prefill_idle_class_bytes`,
/// since elastic bank slots yield synchronously at prefill admission and
/// regrow into released `IdleClass` memory during decode.
pub fn import_slots_with_demand<E>(
    at_load: &crate::memory::ledger::LoadEstimate,
    ledgers: &DeviceLedgers,
    device: &seismic::Device,
    plan: &crate::planning::ExpertBankPlan,
    remaining_non_bank_load: u64,
    demand: &dyn Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
) -> Result<u64, E> {
    let estimate = at_load.of(BankTier::Bank);
    let charge = |slots: u64| Ok(ledgers.placed_in(device, demand(slots)?, BankTier::Bank));
    import_slots_in_estimate(
        estimate,
        (plan.floor(), plan.ceiling),
        plan.prefill_idle_class_bytes,
        remaining_non_bank_load,
        &charge,
    )
}

/// The experts' slots a load imports its bank `plan` at, `floor` the
/// import's weights with the bank at its floor: [`import_target`] in the
/// bank's store at the load's estimate `at_load`
/// (`memory::ledger::DeviceReading::room_after`), of what those weights
/// place there beside every claim the store's ledger holds (the
/// allocations after the import claimed before it, the load's request slot
/// among them), held at most at the plan's ceiling so headroom freed between
/// initial planning and post-import bank growth is claimed immediately.
pub fn import_slots(
    at_load: &crate::memory::ledger::LoadEstimate,
    ledgers: &DeviceLedgers,
    device: &seismic::Device,
    plan: &crate::planning::ExpertBankPlan,
    floor: crate::memory::ClaimDemand,
) -> u64 {
    let shape = BankShape::new(plan.tier_block_bytes(BankTier::Bank), plan.floor(), plan.ceiling, plan.ceiling);
    let charge = |slots| plan.resident_charge(slots).expect("invariant violated: a bank plan charges every size within its ceiling");
    let estimate = at_load.of(BankTier::Bank);
    let beside = ledgers.placed_in(device, floor, BankTier::Bank);
    if estimate.is_unwired_unified_host() {
        let room = estimate.unwired_uma_import_room(plan.prefill_idle_class_bytes, beside);
        return target_slots(room, &shape, &charge);
    }
    import_target(estimate, beside, &shape, &charge)
}

/// The host tier's slots a load imports its bank `plan` at, in `[0, plan.host_slots]`,
/// bounded by post-sealing pinned host room beside `floor` (the import's weights at
/// `host_slots = 0`, i.e. the landing reserve floor).
pub fn import_host_slots(
    at_load: &crate::memory::ledger::LoadEstimate,
    ledgers: &DeviceLedgers,
    device: &seismic::Device,
    plan: &crate::planning::ExpertBankPlan,
    floor: crate::memory::ClaimDemand,
) -> u64 {
    if plan.host_slots == 0 || !plan.tiered() {
        return 0;
    }
    let shape = BankShape::new(plan.tier_block_bytes(BankTier::Host), 0, plan.host_slots, plan.host_slots);
    let charge = |slots| plan.host_charge(slots).expect("invariant violated: a bank plan charges every host size within its ceiling");
    let beside = ledgers.placed_in(device, floor, BankTier::Host);
    target_slots(at_load.of(BankTier::Host).pinned_import_room().saturating_sub(beside), &shape, &charge)
}

/// The host tier's slots in `[0, plan.host_slots]` admitted by a fresh
/// post-domain `HostRam` reading (`host_estimate`): `pinned_import_room()`
/// excludes swap-backed `cold_reclaimable` pages, preserves the OS/container
/// clean-page-cache reserve (`pinned_reserve`) and `guarantee`, and excludes
/// committed host holdings and uncharged post-domain process RSS folded into
/// `others`, so clamping here before `back_host_to` prevents over-committing
/// pinned host storage when domain allocation drops live `HostRam` supply.
pub fn clamped_host_slots(
    host_estimate: &Estimate,
    plan: &crate::planning::ExpertBankPlan,
) -> u64 {
    clamped_host_slots_for_share(host_estimate, plan, 1, 0)
}

/// Single-owner host-slot sizing within live `HostRam` pinned import room up to
/// `ceiling` host slots, partitioning evenly across `shared_host_ranks`
/// concurrent ranks in one process while withholding `extra_host_reserve`
/// (e.g. unbound lazy drafter/vision host upload staging) and one host-slot
/// margin per concurrent peer.
fn host_slots_for_share_up_to(
    host_estimate: &Estimate,
    plan: &crate::planning::ExpertBankPlan,
    ceiling: u64,
    shared_host_ranks: usize,
    extra_host_reserve: u64,
) -> u64 {
    if ceiling == 0 || !plan.tiered() {
        return 0;
    }
    let shape = BankShape::new(plan.tier_block_bytes(BankTier::Host), 0, ceiling, ceiling);
    let charge = |slots| {
        plan.host_charge(slots)
            .expect("invariant violated: a bank plan charges every host size within its ceiling")
    };
    let share = shared_host_import_room(
        host_estimate,
        plan.prefill_idle_host_bytes,
        plan.host_charge(1).unwrap_or(0),
        shared_host_ranks,
        extra_host_reserve,
    );
    target_slots(share, &shape, &charge)
}

/// Like [`clamped_host_slots`], partitioning live `HostRam` pinned import room
/// evenly across `shared_host_ranks` concurrent ranks in one process while
/// withholding `extra_host_reserve` (e.g. unbound lazy drafter/vision host
/// upload staging) and one host-slot margin per concurrent peer so `P >= 2`
/// parallel host-backing threads never oversubscribe cgroup / physical RAM.
pub fn clamped_host_slots_for_share(
    host_estimate: &Estimate,
    plan: &crate::planning::ExpertBankPlan,
    shared_host_ranks: usize,
    extra_host_reserve: u64,
) -> u64 {
    host_slots_for_share_up_to(
        host_estimate,
        plan,
        plan.host_slots,
        shared_host_ranks,
        extra_host_reserve,
    )
}

/// Total host coverage slots (`pinned HostTier + pageable HostOverflow`) in
/// `[0, plan.host_ceiling()]` admitted by live `HostRam` headroom (excluding
/// driver-imposed pinned host apertures like Linux Vulkan 50% GTT or Windows
/// WDDM 50% `SharedSystemMemory`, which already bounded `plan.host_slots`
/// during `MemoryBudget::live_ledger`).
pub fn overflow_host_slots_for_share(
    host_estimate: &Estimate,
    plan: &crate::planning::ExpertBankPlan,
    shared_host_ranks: usize,
    extra_host_reserve: u64,
) -> u64 {
    host_slots_for_share_up_to(
        host_estimate,
        plan,
        plan.host_ceiling().unwrap_or(0),
        shared_host_ranks,
        extra_host_reserve,
    )
}

pub(crate) fn shared_host_import_room(
    host_estimate: &Estimate,
    prefill_idle_host_bytes: u64,
    slot_bytes: u64,
    shared_host_ranks: usize,
    extra_host_reserve: u64,
) -> u64 {
    let reserve = host_estimate
        .unallocated_prefill_reserve(prefill_idle_host_bytes)
        .saturating_add(extra_host_reserve);
    let room = host_estimate.pinned_import_room().saturating_sub(reserve);
    if shared_host_ranks > 1 {
        let concurrent_margin = slot_bytes.saturating_mul((shared_host_ranks - 1) as u64);
        room.saturating_sub(concurrent_margin) / shared_host_ranks as u64
    } else {
        room
    }
}

/// The experts' target a load's import holds, `beside` the bytes the
/// import (its bank at its floor) places in the bank's store: the target as a
/// reading of the store derives it once they are held (`Estimate::import_room`,
/// held by [`target_slots`]), so a load imports what its first reading keeps.
pub fn import_target(estimate: &Estimate, beside: u64, shape: &BankShape, charge: &dyn Fn(u64) -> u64) -> u64 {
    target_slots(estimate.import_room().saturating_sub(beside), shape, charge)
}

/// The slots a holding of `shape` holding `at` slots keeps given distinct
/// hold and grow rooms (`hold_room`, `grow_room` bytes above its floor),
/// owing claims or shortage relief `owed` bytes, and `external_over` bytes
/// by which the store's total holdings exceed its live budget or pressure
/// cap (`estimate.held().saturating_sub(min(budget, cap))`), as `charge`
/// holds slots:
/// - when `owed == 0` and `external_over == 0`, the holding NEVER shrinks on
///   transient OS/cache (`OtherCache`) room jitter (only structural
///   `at > saturation_slots` shrinks);
/// - when `external_over > 0` (e.g. a falling GPU grant or pressure cap
///   below `held`), physical relief fires toward `fits_hold` once the deficit
///   reaches `block_bytes`;
/// - when `owed > 0` (in-process claims or persistent shortage relief),
///   shedding fires immediately at exact `block_bytes` granularity, and any
///   overlap with `external_over` is spent once (`held.min(sheds)`), never
///   double-released;
/// - growth is judged against `grow_room`, leaving `guarantee` headroom free
///   before claiming new slots.
pub fn held_target_with_pressure(
    hold_room: u64,
    grow_room: u64,
    at: u64,
    owed: u64,
    external_over: u64,
    shape: &BankShape,
    charge: &dyn Fn(u64) -> u64,
) -> u64 {
    held_target_with_pressure_gated(hold_room, grow_room, at, owed, external_over, true, shape, charge)
}

#[allow(clippy::too_many_arguments)]
fn held_target_with_pressure_gated(
    hold_room: u64,
    grow_room: u64,
    at: u64,
    owed: u64,
    external_over: u64,
    allow_grow: bool,
    shape: &BankShape,
    charge: &dyn Fn(u64) -> u64,
) -> u64 {
    let block = shape.block_bytes.max(1);
    let floor_charge = charge(shape.floor_slots);
    let above_floor = charge(at).saturating_sub(floor_charge);
    let fits_hold = target_slots(hold_room, shape, charge);
    let fits_grow = target_slots(grow_room, shape, charge);
    let pressure_shrink = external_over > 0 && fits_hold < at && above_floor.saturating_sub(hold_room) >= block;
    let should_shrink = at > shape.saturation_slots || pressure_shrink;
    let gain = charge(fits_grow).saturating_sub(charge(at));
    let should_grow = allow_grow && owed == 0 && external_over == 0 && !should_shrink && fits_grow > at && gain >= block;
    let held = if at > shape.saturation_slots {
        shape.saturation_slots.min(if pressure_shrink { fits_hold } else { shape.saturation_slots })
    } else if pressure_shrink {
        fits_hold
    } else if should_grow {
        fits_grow
    } else {
        at
    };
    if owed == 0 {
        return held;
    }
    let left = above_floor.saturating_sub(owed.div_ceil(block).saturating_mul(block));
    let sheds = slots_within(left, (shape.floor_slots, at), &|slots| Ok::<_, std::convert::Infallible>(charge(slots)))
        .unwrap_or_else(|never| match never {});
    held.min(sheds)
}

/// [`held_target_with_pressure`] with `external_over = 0` (no budget/cap
/// violation: never shrinks opportunistically when `owed == 0`).
pub fn held_target_in(
    hold_room: u64,
    grow_room: u64,
    at: u64,
    owed: u64,
    shape: &BankShape,
    charge: &dyn Fn(u64) -> u64,
) -> u64 {
    held_target_with_pressure(hold_room, grow_room, at, owed, 0, shape, charge)
}

/// The slots a holding of `shape` holding `at` slots keeps within a single
/// `room` bytes above its floor, owing claims `owed` bytes, as `charge` holds
/// slots ([`held_target_in`]).
pub fn held_target(room: u64, at: u64, owed: u64, shape: &BankShape, charge: &dyn Fn(u64) -> u64) -> u64 {
    held_target_in(room, room, at, owed, shape, charge)
}

/// The targets of one store's bank holdings sharing its `hold_room` and
/// `grow_room` under `external_over` bytes of budget/cap excess, each with
/// the slots it holds now and what it owes claims/shortage, in the order
/// given: each keeps what [`held_target_with_pressure`] keeps of the room
/// those before it leave.
pub fn shared_targets_with_pressure(
    hold_room: u64,
    grow_room: u64,
    external_over: u64,
    holdings: &[(BankShape, u64, u64, &dyn Fn(u64) -> u64)],
) -> Vec<u64> {
    shared_targets_with_pressure_gated(hold_room, grow_room, external_over, true, holdings)
}

fn shared_targets_with_pressure_gated(
    hold_room: u64,
    grow_room: u64,
    external_over: u64,
    allow_grow: bool,
    holdings: &[(BankShape, u64, u64, &dyn Fn(u64) -> u64)],
) -> Vec<u64> {
    let (mut left_hold, mut left_grow) = (hold_room, grow_room);
    holdings
        .iter()
        .map(|(shape, at, owed, charge)| {
            let target =
                held_target_with_pressure_gated(left_hold, left_grow, *at, *owed, external_over, allow_grow, shape, *charge);
            let used = charge(target) - charge(shape.floor_slots);
            left_hold = left_hold.saturating_sub(used);
            left_grow = left_grow.saturating_sub(used);
            target
        })
        .collect()
}

/// The targets of one store's bank holdings sharing its `hold_room` and
/// `grow_room` with `external_over = 0`, delegating to [`shared_targets_with_pressure`].
pub fn shared_targets_bounded(hold_room: u64, grow_room: u64, holdings: &[(BankShape, u64, u64, &dyn Fn(u64) -> u64)]) -> Vec<u64> {
    shared_targets_with_pressure(hold_room, grow_room, 0, holdings)
}

/// The targets of one store's bank holdings sharing a single `room`, delegating
/// to [`shared_targets_bounded`].
pub fn shared_targets(room: u64, holdings: &[(BankShape, u64, u64, &dyn Fn(u64) -> u64)]) -> Vec<u64> {
    shared_targets_bounded(room, room, holdings)
}

/// A bank holding as its derived target reads it: the tier whose store it
/// lies in, its size now, what it owes claims that took its cache
/// (`BankCache::owed`), its shape and its charge at any size
/// (`ElasticBank::targets`).
pub struct HoldingTarget<'a> {
    pub holding: BankHolding,
    pub tier: BankTier,
    pub at: u64,
    pub owed: u64,
    pub prefill_reserve: u64,
    /// Optional device-side non-device-local host-tier heap headroom (e.g.
    /// Vulkan Heap 1 / Windows WDDM shared GPU memory) bounding this holding
    /// alongside its ledger store (`None` for device-local or unified holdings).
    pub device_headroom: Option<seismic::HostTierHeadroom>,
    pub shape: BankShape,
    pub charge: Box<dyn Fn(u64) -> u64 + 'a>,
}

/// Single-owner live physical headroom and reserve-excess guard for
/// `BankTier::Bank` holdings (`HoldingTarget::device_headroom`):
/// - Returns `None` while `records_releasing` is `true` (fenced async drops
///   are already returning `bank_spare` blocks to the OS, Issue #614) so
///   transient returning blocks never trigger a cascading shrink.
/// - Computes `excess` as the maximum of ledger physical reserve overshoot
///   (`estimate.bank_reserve_excess()`) and any live WDDM DXGI reserve
///   deficit (`wddm_local_cache_reserve(live.budget) - live.left`).
/// - When `excess > 0`, returns `available = 0, excess` so growth is strictly
///   forbidden while live physical residency breaches the store's reserve
///   ceiling and `derive_with_device_reserve` shrinks the bank by `excess`
///   (respecting the standard `block_bytes` hysteresis).
/// - When `excess == 0` and non-releasing `bank_spare > 0` (or a live WDDM
///   DXGI reading is available), bounds `available` by genuine physical
///   headroom plus immediately reclaimable yielding cache
///   (`limit - physical_resident - rise + yielding_cache + releasable_spare`),
///   preventing post-shrink multi-pool `bank_spare` fragmentation from
///   oscillating back into doomed growth attempts.
pub fn bank_physical_headroom(
    estimate: &Estimate,
    records_releasing: bool,
    live_device_local: Option<seismic::DeviceLocalHeadroom>,
) -> Option<seismic::HostTierHeadroom> {
    if records_releasing {
        return None;
    }
    let ceiling = estimate.bank_hold_ceiling();
    let limit = estimate.cap().map_or(ceiling, |cap| ceiling.min(cap));
    let ledger_excess = estimate.bank_reserve_excess();
    let live_wddm = if estimate.is_wddm_local() {
        live_device_local.map(|live| {
            let reserve = crate::memory::supply::wddm_local_cache_reserve(live.budget);
            (live.left, reserve)
        })
    } else {
        None
    };
    let live_excess = live_wddm.map_or(0, |(left, reserve)| reserve.saturating_sub(left));
    let excess = ledger_excess.max(live_excess);
    if excess > 0 {
        return Some(seismic::HostTierHeadroom {
            available: 0,
            excess,
        });
    }
    if estimate.bank_spare() == 0
        && live_wddm.is_none()
        && estimate.physical_resident() <= estimate.held_now()
    {
        return None;
    }
    let rise = estimate.guarantee().max(estimate.peak_guarantee());
    let reclaimable = estimate
        .yielding_cache()
        .saturating_add(estimate.releasable_spare());
    let occupied = estimate.physical_resident().max(estimate.held_now());
    let ledger_avail = limit
        .saturating_sub(occupied)
        .saturating_sub(rise)
        .saturating_add(reclaimable);
    let available = match live_wddm {
        Some((left, reserve)) => {
            let unbacked = estimate
                .held_now()
                .saturating_sub(estimate.physical_resident());
            let live_avail = left
                .saturating_sub(reserve)
                .saturating_sub(unbacked)
                .saturating_sub(rise)
                .saturating_add(reclaimable);
            ledger_avail.min(live_avail)
        }
        None => ledger_avail,
    };
    Some(seismic::HostTierHeadroom {
        available,
        excess: 0,
    })
}

/// Each of `targets` with its derived target, read from `ledgers` now: in
/// each store, the room its estimate leaves the bank's cache
/// (`Estimate::target`), shared by the store's holdings in `targets'`
/// order ([`shared_targets`]). The one derivation that following the
/// targets and reporting them read.
pub fn derive<'t>(ledgers: &DeviceLedgers, targets: &'t [HoldingTarget<'t>]) -> Vec<(&'t HoldingTarget<'t>, u64)> {
    derive_with_device_reserve(ledgers, targets, 0)
}

/// Like [`derive`], reserving `device_growth_reserve` bytes of device-store
/// growth headroom (e.g. a drafter head temporarily parked in host RAM so the
/// elastic bank does not blindly expand into the parked drafter's VRAM
/// footprint while leaving `hold_room` untouched).
pub fn derive_with_device_reserve<'t>(
    ledgers: &DeviceLedgers,
    targets: &'t [HoldingTarget<'t>],
    device_growth_reserve: u64,
) -> Vec<(&'t HoldingTarget<'t>, u64)> {
    let mut stores: Vec<seismic::StoreIdentity> = Vec::new();
    for target in targets {
        let store = ledgers.of(target.tier).store();
        if !stores.contains(&store) {
            stores.push(store);
        }
    }
    stores
        .into_iter()
        .flat_map(|store| {
            let members: Vec<&'t HoldingTarget<'t>> = targets.iter().filter(|target| ledgers.of(target.tier).store() == store).collect();
            let estimate = ledgers.of(members[0].tier).estimate();
            let pinned = members.iter().all(|target| target.tier == BankTier::Host);
            let total_above_floor: u64 = members
                .iter()
                .map(|target| {
                    (target.charge)(target.at)
                        .saturating_sub((target.charge)(target.shape.floor_slots))
                })
                .sum();
            let (hold_room, grow_room, external_over) = if pinned {
                let budget = estimate.pinned_budget();
                let limit = estimate.cap().map_or(budget, |cap| budget.min(cap));
                let planned = members.iter().map(|target| target.prefill_reserve).max().unwrap_or(0);
                let unallocated_prefill = estimate.unallocated_prefill_reserve(planned);
                let mut hold_room = estimate.pinned_hold_room();
                let mut grow_room = estimate.pinned_grow_room().saturating_sub(unallocated_prefill);
                let mut external_over = estimate.held_non_yielding().saturating_sub(limit);
                if let Some(device_room) = members.iter().find_map(|target| target.device_headroom) {
                    let device_grow = total_above_floor
                        .saturating_add(device_room.available.saturating_sub(unallocated_prefill));
                    grow_room = grow_room.min(device_grow);
                    if device_room.excess > 0 {
                        let device_hold = total_above_floor.saturating_sub(device_room.excess);
                        hold_room = hold_room.min(device_hold);
                        external_over = external_over.max(device_room.excess);
                    }
                }
                (hold_room, grow_room, external_over)
            } else {
                let hold_ceiling = estimate.bank_hold_ceiling();
                let limit = estimate.cap().map_or(hold_ceiling, |cap| hold_ceiling.min(cap));
                let mut hold_room = estimate.hold_room();
                let mut grow_room = if estimate.is_unwired_unified_host() {
                    let planned = members.iter().map(|target| target.prefill_reserve).max().unwrap_or(0);
                    estimate.unwired_uma_grow_room(planned, 0)
                } else {
                    estimate.grow_room()
                }
                .saturating_sub(device_growth_reserve);
                let mut external_over = estimate.held_non_yielding().saturating_sub(limit);
                if let Some(device_room) = members.iter().find_map(|target| target.device_headroom) {
                    let device_grow = total_above_floor
                        .saturating_add(device_room.available.saturating_sub(device_growth_reserve));
                    grow_room = grow_room.min(device_grow);
                    if device_room.excess > 0 {
                        let device_hold = total_above_floor.saturating_sub(device_room.excess);
                        hold_room = hold_room.min(device_hold);
                        external_over = external_over.max(device_room.excess);
                    }
                }
                (hold_room, grow_room, external_over)
            };
            // A sub-block deficit (`0 < deficit < block`) sheds a whole block
            // only when the store's physical bank holdings actually exceed
            // `hold_room` (e.g. a driver commit took bytes beside the
            // guarantee); when `total_above_floor <= hold_room`, sub-block
            // in-flight shortage dips keep the bank's slots intact.
            let tight = total_above_floor > hold_room;
            let shapes: Vec<(BankShape, u64, u64, &dyn Fn(u64) -> u64)> = members
                .iter()
                .map(|target| {
                    let block = target.shape.block_bytes.max(1);
                    let owed = if target.owed >= block || tight { target.owed } else { 0 };
                    (target.shape, target.at, owed, &*target.charge)
                })
                .collect();
            let slots = shared_targets_with_pressure_gated(
                hold_room,
                grow_room,
                external_over,
                estimate.admits_growth(),
                &shapes,
            );
            members.into_iter().zip(slots).collect::<Vec<_>>()
        })
        .collect()
}

/// A bank holding's derived target in its store, beside what it holds now,
/// in its own units (slots, or a table's records).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivedTarget {
    pub holding: crate::BankHolding,
    pub store: seismic::StoreIdentity,
    pub held: u64,
    pub target: u64,
    /// Its pool's block ([`BankShape::block_bytes`]): the least it shrinks by.
    pub block: u64,
}

/// The one resize a holding runs toward its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankMove {
    Grow { to: u64 },
    Shrink { to: u64 },
}

/// The resize toward `target` from `held` slots, the target a block or
/// more away wherever it differs ([`held_target`]).
pub fn bank_move(target: u64, held: u64) -> Option<BankMove> {
    match target.cmp(&held) {
        std::cmp::Ordering::Less => Some(BankMove::Shrink { to: target }),
        std::cmp::Ordering::Equal => None,
        std::cmp::Ordering::Greater => Some(BankMove::Grow { to: target }),
    }
}

#[cfg(test)]
mod tests;
