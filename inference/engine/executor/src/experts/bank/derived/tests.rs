//! The bank's sizes from a store's room: the slots a room holds, how a
//! store's holdings share it, and the one resize toward a target. The room
//! itself is the ledger's estimate (`Estimate::target`), tested with it.

use super::*;

/// Flash Next q4's slot on the laptop's 64 GB M4 Max: 148,111,360 bytes
/// over every layer (its 131→132 growth).
const SLOT: u64 = 148_111_360;

/// Flash Next's bank on the laptop: a floor, the 226 slots its counts were
/// derived up to as its saturation, and a block of one slot (the
/// reservation's step).
fn shape() -> BankShape {
    BankShape::new(SLOT, 8, 226, 226)
}

/// The laptop's bank's charge: a slot's bytes each.
fn charge(slots: u64) -> u64 {
    slots * SLOT
}

/// Cache claims of the process took is the ledger's fact, not the room's
/// movement: a bank owing a claim a third of a slot (blocks of one slot)
/// sheds a whole slot though its room moved by less than a block, sheds two
/// for a slot and a third, and grows by none while it owes; owing nothing,
/// the same room keeps its slots.
#[test]
fn a_bank_sheds_what_claims_took_in_whole_blocks() {
    let room = (132 - 8) * SLOT;
    assert_eq!(held_target(room - SLOT / 3, 132, SLOT / 3, &shape(), &charge), 131, "a third of a slot owed");
    assert_eq!(held_target(room - SLOT / 3, 132, 0, &shape(), &charge), 132, "the same room, nothing owed: a shortage's yield");
    assert_eq!(held_target(room, 132, SLOT + SLOT / 3, &shape(), &charge), 130, "a slot and a third");
    assert_eq!(held_target(room + 10 * SLOT, 132, 1, &shape(), &charge), 131, "no growth while it owes a byte");
    let block = BankShape::new(4 * SLOT, 8, 226, 226);
    assert_eq!(held_target(room, 132, 1, &block, &charge), 128, "a block of four slots for a byte");
    assert_eq!(held_target(0, 9, SLOT, &shape(), &charge), 8, "never below the floor");
}

/// The block is the one threshold both ways under external pressure: a bank of
/// 132 slots in blocks of four grows once its room holds a block more, and
/// shrinks once external budget/cap pressure leaves it a block short, while
/// holding steady when `owed == 0` and `external_over == 0`.
#[test]
fn the_bank_moves_by_a_block_either_way() {
    let block = BankShape::new(4 * SLOT, 8, 226, 226);
    let room = |slots: u64| (slots - 8) * SLOT;
    let held_grow = |r| held_target(r, 132, 0, &block, &charge);
    assert_eq!(held_grow(room(132)), 132);
    assert_eq!(held_grow(room(135) + SLOT / 2), 132, "short of a block above");
    assert_eq!(held_grow(room(136)), 136, "a block above");
    assert_eq!(held_grow(room(128)), 132, "without owed or external pressure, holds steady");
    let held_pressure = |r| held_target_with_pressure(r, r, 132, 0, 4 * SLOT, &block, &charge);
    assert_eq!(held_pressure(room(129) + 1), 132, "short of a block below");
    assert_eq!(held_pressure(room(128)), 128, "a block below under pressure: to what the room fits");
    assert_eq!(held_pressure(room(120) + SLOT / 3), 120);
    assert_eq!(bank_move(132, 132), None);
    assert_eq!(bank_move(128, 132), Some(BankMove::Shrink { to: 128 }));
    assert_eq!(bank_move(136, 132), Some(BankMove::Grow { to: 136 }));
}

/// The laptop's bank in blocks of one slot: others' jitter of a third of a
/// slot for a reading lowers the room by less than a block, so the bank
/// holds; under real external pressure of a full block, it sheds one slot.
#[test]
fn a_room_moving_within_a_block_resizes_nothing() {
    let room = (132 - 8) * SLOT;
    for jitter in [SLOT / 3, SLOT - 1, 0] {
        assert_eq!(bank_move(held_target_with_pressure(room - jitter, room - jitter, 132, 0, jitter, &shape(), &charge), 132), None, "{jitter} bytes of others' rise");
    }
    assert_eq!(held_target_with_pressure(room - SLOT, room - SLOT, 132, 0, SLOT, &shape(), &charge), 131, "a whole block's external pressure");
}

/// A charge in steps (slots crossing their storage's granule, two slots a
/// step here): the room holds a slot count only where its whole step fits,
/// as the plan sizes its bank and the target reads it, by one function.
#[test]
fn slots_fit_where_their_charge_step_fits() {
    let stepped = |slots: u64| Ok::<_, std::convert::Infallible>(slots.div_ceil(2) * 2 * SLOT);
    let within = |room| slots_within(room, (8, 226), &stepped).unwrap_or_else(|never| match never {});
    assert_eq!(within(0), 8);
    assert_eq!(within(SLOT), 8, "half a step");
    assert_eq!(within(2 * SLOT), 10);
    assert_eq!(within(u64::MAX / 2), 226, "every slot");
}

/// The bank never passes its plan's ceiling, whatever the miss curve says,
/// nor where its misses stop falling below it.
#[test]
fn the_bank_holds_at_most_its_ceiling_or_saturation() {
    assert_eq!(BankShape::new(SLOT, 8, 226, 300).saturation_slots(), 226, "the ceiling");
    assert_eq!(BankShape::new(SLOT, 8, 226, 140).saturation_slots(), 140, "the curve");
    assert_eq!(BankShape::new(SLOT, 8, 226, 4).saturation_slots(), 8, "never below the floor");
    // A host tier serves what the device lacks, and keeps the slots of its
    // plan beside a device bank whole only for now.
    assert_eq!(BankShape::host(SLOT, 256, 0, 0).saturation_slots(), 0, "a device bank planned whole");
    assert_eq!(BankShape::host(SLOT, 256, 256, 0).saturation_slots(), 256, "a device short of experts");
    assert_eq!(BankShape::host(SLOT, 256, 0, 200).saturation_slots(), 200, "whole past its plan");
    assert_eq!(BankShape::host(SLOT, 128, 0, 200).saturation_slots(), 128, "the ceiling");
}

/// A bank grows all the way to its structural ceiling whenever room allows
/// and shrinks cleanly under external pressure — never capped by a shallow
/// intermediate slot count.
#[test]
fn the_bank_grows_to_its_ceiling_and_shrinks_to_room() {
    let room = |slots: u64| (slots - 8) * SLOT;
    let full = BankShape::new(SLOT, 8, 226, 226);
    assert_eq!(held_target(room(200), 126, 0, &full, &charge), 200, "grows into newly available room");
    assert_eq!(held_target(room(300), 126, 0, &full, &charge), 226, "grows up to ceiling");
    assert_eq!(held_target_with_pressure(room(100), room(100), 200, 0, 100 * SLOT, &full, &charge), 100, "shrinks to tighter room under pressure");
    assert_eq!(held_target(room(226), 100, 0, &full, &charge), 226, "regrows to ceiling after shrink");
}

/// One store's holdings, each at its floor, share its room in their order:
/// the first takes what its slots fit, the next what is left, each at least
/// its floor.
#[test]
fn a_stores_holdings_share_its_room_in_order() {
    let table = |records: u64| records * (SLOT / 4);
    let holdings: [(BankShape, u64, u64, &dyn Fn(u64) -> u64); 2] = [(shape(), 8, 0, &charge), (BankShape::new(SLOT / 4, 2, 40, 40), 2, 0, &table)];
    assert_eq!(shared_targets(0, &holdings), vec![8, 2], "floors");
    assert_eq!(shared_targets(10 * SLOT + SLOT / 2, &holdings), vec![18, 4], "the bank's ten slots, then the table's two records");
    assert_eq!(shared_targets(u64::MAX / 2, &holdings), vec![226, 40], "both saturated");
}

/// A load imports what its first reading keeps: on the laptop's 64 GB with
/// others holding 40 GB and the load's in-process figure of half a GB held,
/// an import whose weights, floor and later allocations place 7 GB in the
/// store imports the experts' target beside them ([`import_target`]); once
/// the load holds them (the slots past its floor as the bank's cache), the
/// first reading derives that same target, so the load resizes nothing.
/// The load is idle, so its in-process figure counts in neither: nothing
/// grows in process until a sequence is admitted.
#[test]
fn a_load_imports_what_its_first_reading_keeps() {
    use crate::memory::ledger::{CacheKind, Ledgers, LoadShape};
    use crate::memory::supply::Reading;
    use std::time::{Duration, Instant};
    const GB: u64 = 1_000_000_000;
    const TOTAL: u64 = 64 << 30;
    let now = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(LoadShape { stores: Vec::new() }));
    let _pool = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(SLOT).unwrap()).blocks;
    let (start, others, beside) = (Instant::now(), 40 * GB, 7 * GB);
    // The OS shows free what neither other programs nor the load's
    // allocations hold.
    let read = |reading: u32, allocated: u64| {
        let at = ledger.sampled(start + Duration::from_millis(100) * reading);
        ledger.read(at, Reading::device(TOTAL, TOTAL - others - allocated, now));
    };
    read(1, 0);
    let imported = import_target(&ledger.estimate(), beside, &shape(), &charge);
    assert!(shape().floor_slots() < imported && imported < shape().saturation_slots(), "{imported} slots");
    let held = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, beside)).expect("the import's claims fit");
    ledger.change(|_| { let entry = held.entry(); entry.take(&entry.change(), beside, seismic::memory::Wiring::Pageable) }).expect("the import's own bytes");
    let cache = charge(imported) - charge(shape().floor_slots());
    let _cache = ledger.cached(CacheKind::Bank, cache).expect("the import's room holds its cache");
    read(2, beside + cache);
    let room = ledger.estimate().target();
    assert_eq!(target_slots(room, &shape(), &charge), imported, "the first reading keeps the import");
    assert_eq!(bank_move(held_target(room, imported, 0, &shape(), &charge), imported), None, "and resizes nothing");
}

/// A transient rise spike (`guarantee > 0`) lowers `grow_room` by `2x` (`budget`
/// drop + `guarantee`) while `hold_room` drops only once (`budget` drop): a
/// resident bank never shrinks on the transient `2x` derivative kick and holds
/// through two-thirds-block app jitter; an actual 1-slot external drop sheds
/// 1 slot, not 2.
#[test]
fn asymmetric_hold_room_stops_guarantee_derivative_kick_oscillation() {
    let base = (132 - 8) * SLOT;
    let jitter = SLOT * 2 / 3;
    let hold_room = base - jitter;
    let grow_room = base - 2 * jitter;
    assert_eq!(held_target_with_pressure(grow_room, grow_room, 132, 0, 2 * jitter, &shape(), &charge), 130, "symmetric target over-shrinks by 2x");
    assert_eq!(held_target_with_pressure(hold_room, grow_room, 132, 0, jitter, &shape(), &charge), 132, "hold_room absorbs single-block jitter");
    assert_eq!(held_target_with_pressure(base - SLOT, base - 2 * SLOT, 132, 0, SLOT, &shape(), &charge), 131, "actual 1-slot drop sheds 1 slot, not 2");
}

/// Reproduces `f92704` on a 64 GiB Linux discrete-GPU host: at import time
/// `HostRam` supply (~59.84 GB) fits 135 planned host slots (384 MB each),
/// but subsequent domain allocation adds ~4 GB of uncharged process RSS plus
/// host floor/tables, dropping live `HostRam` `import_room()` below the 135-slot
/// charge. Re-clamping against the fresh post-domain reading shrinks the
/// host-tier target cleanly into live `import_room()`, never over-committing
/// past `HostRam` budget, and clamps all the way to 0 when post-domain supply
/// is exhausted.
#[test]
fn host_tier_target_clamps_to_post_domain_host_ram_supply() {
    use crate::memory::ledger::{CacheKind, CommittedKind, Ledgers, LoadShape};
    use crate::memory::supply::Reading;
    use std::time::{Duration, Instant};

    const MB: u64 = 1_000_000;
    const GB: u64 = 1_000_000_000;
    const TOTAL: u64 = 67_300 * MB;
    const HOST_SLOT: u64 = 384 * MB;
    const HOST_FLOOR: u64 = 3 * GB;
    const PLANNED_HOST_SLOTS: u64 = 135;

    let now = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(LoadShape { stores: Vec::new() }));
    let _pool = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(HOST_SLOT).unwrap()).blocks;
    let start = Instant::now();
    let host_charge = |slots: u64| HOST_FLOOR + slots * HOST_SLOT;
    let host_shape = BankShape::new(HOST_SLOT, 0, PLANNED_HOST_SLOTS, PLANNED_HOST_SLOTS);

    // 1. Pre-domain import reading: 59.84 GB supply (7.46 GB other/OS).
    let at_import = ledger.sampled(start);
    ledger.read(at_import, Reading::device(TOTAL, 59_840 * MB, now));
    let imported_slots = import_target(&ledger.estimate(), HOST_FLOOR, &host_shape, &host_charge);
    assert_eq!(imported_slots, PLANNED_HOST_SLOTS, "pre-domain reading fits all 135 planned host slots");

    // Claim committed host floor and hold the planned host-tier backing as
    // `CacheKind::Bank` (matching `ExpertBank::open` -> `open_host`).
    let floor_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, HOST_FLOOR))
        .expect("host floor fits");
    ledger
        .change(|_| {
            let entry = floor_claim.entry();
            entry.take(&entry.change(), HOST_FLOOR, seismic::memory::Wiring::Pageable)
        })
        .expect("host floor allocates");
    let planned_backing = PLANNED_HOST_SLOTS * HOST_SLOT;
    let _backing_cache = ledger.cache(CacheKind::Bank, planned_backing, crate::memory::ledger::Reclaim::Unbacked).expect("backing cache fits at import");

    // 2. Post-domain reading: domain allocation added ~8 GB of uncharged host
    //    RSS (bound graphs, CUDA driver host state, heap) beyond the 3 GB
    //    committed floor, leaving 48.35 GB live supply.
    let at_domain = ledger.sampled(start + Duration::from_secs(5));
    ledger.read(at_domain, Reading::device(TOTAL, 48_350 * MB, now));
    let post_domain = ledger.estimate();
    let clamped = target_slots(post_domain.import_room(), &host_shape, &host_charge);
    assert!(
        clamped < PLANNED_HOST_SLOTS,
        "post-domain clamp must drop below planned {PLANNED_HOST_SLOTS} slots, got {clamped}"
    );
    assert!(
        host_charge(clamped) - HOST_FLOOR <= post_domain.import_room(),
        "clamped host slots ({clamped}) must fit live post-domain import_room ({})",
        post_domain.import_room()
    );
    assert_eq!(clamped, (post_domain.import_room() / HOST_SLOT).min(PLANNED_HOST_SLOTS));

    // 3. Exhausted post-domain supply clamps cleanly to 0 host slots (floor only).
    let at_exhausted = ledger.sampled(start + Duration::from_secs(10));
    ledger.read(at_exhausted, Reading::device(TOTAL, 100 * MB, now));
    let clamped_zero = target_slots(ledger.estimate().pinned_import_room(), &host_shape, &host_charge);
    assert_eq!(clamped_zero, 0, "exhausted post-domain host supply clamps to 0 host slots");
}

/// On a 64 GiB Linux host (`Reading::host`), `Estimate::pinned_room()`,
/// `Estimate::pinned_import_room()` (used by `clamped_host_slots` and
/// `import_host_slots`), `Estimate::pinned_target()` (used by `derived::derive`),
/// and `Estimate::live_pinned_headroom()` (used by per-slot `grow_by_slots_gated`)
/// all agree via the single owner and preserve the 2 GiB OS/container clean-cache
/// reserve without counting swap-backed `cold_reclaimable`.
#[test]
fn pinned_host_budget_clamping_and_per_slot_guard_agree_on_64g_linux_container() {
    use crate::memory::ledger::{CommittedKind, Ledgers, LoadShape, PoolClass};
    use crate::memory::supply::Reading;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 64 * GIB;
    const CGROUP_FLOOR: u64 = 2 * GIB; // swap-enabled 64 GiB Linux cgroup oom_floor
    const RECLAIM_BAND: u64 = 64 * MIB; // Linux 64 GiB zone (high - low)
    const HOST_SLOT: u64 = 384 * MIB;
    const HOST_FLOOR: u64 = 3 * GIB;
    const PINNED_OS_REMAINING: u64 = 8 * GIB - CGROUP_FLOOR; // 6 GiB remaining -> 8 GiB total
    const RESERVE: u64 = PINNED_OS_REMAINING + RECLAIM_BAND + HOST_SLOT;

    let t0 = Instant::now();
    let sample = seismic::HostSample {
        at: t0,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply {
            free_beyond_target: (36 * GIB) as i64,
            clean_cache: 4 * GIB,
            cold_reclaimable: 12 * GIB,
        },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at: t0, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 12 * GIB, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: CGROUP_FLOOR,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
    let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(HOST_SLOT).unwrap());
    ledger.read(ledger.sampled(t0), Reading::host(&sample));

    // Claim and allocate the 3 GiB committed host floor.
    let floor_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, HOST_FLOOR))
        .expect("host floor fits");
    ledger
        .change(|_| {
            let entry = floor_claim.entry();
            entry.take(&entry.change(), HOST_FLOOR, seismic::memory::Wiring::Pageable)
        })
        .expect("host floor allocates");

    // Post-floor sample: OS free dropped by HOST_FLOOR (36 -> 33 GiB).
    let t1 = t0 + Duration::from_secs(1);
    let post_floor = seismic::HostSample {
        at: t1,
        counted: seismic::Counted { at: t1, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: (33 * GIB) as i64,
            clean_cache: 4 * GIB,
            cold_reclaimable: 12 * GIB,
        },
        ..sample
    };
    ledger.read(ledger.sampled(t1), Reading::host(&post_floor));
    let est = ledger.estimate();

    // Expected pinned room above committed floor:
    // immediate_supply (33 + 4 = 37 GiB) - reserve (448 MiB).
    // Note: 12 GiB cold_reclaimable is excluded, and derived reserve is preserved.
    let expected_room = 37 * GIB - RESERVE;
    assert_eq!(est.pinned_reserve(), RESERVE);
    assert_eq!(est.pinned_room(), expected_room);
    assert_eq!(est.pinned_import_room(), expected_room);
    assert_eq!(est.live_pinned_headroom(&post_floor), expected_room);

    // Clamped host slots and per-slot guard agree on the exact slot count.
    let host_charge = |slots: u64| HOST_FLOOR + slots * HOST_SLOT;
    let host_shape = BankShape::new(HOST_SLOT, 0, 133, 133);
    let clamped = target_slots(est.pinned_import_room(), &host_shape, &host_charge);
    assert_eq!(clamped, expected_room / HOST_SLOT);
    assert!(clamped * HOST_SLOT <= est.live_pinned_headroom(&post_floor));
    assert!((clamped + 1) * HOST_SLOT > est.live_pinned_headroom(&post_floor));
}

/// Reserving `head_upload_peak_bytes` (e.g. 450 MiB on Qwen3.8 + MTP) as a
/// committed `CommittedKind::Upload` claim on `HostRam` BEFORE sizing elastic
/// host-tier slots (`import_host_slots` / `clamped_host_slots`) guarantees the
/// host tier leaves that room untouched, so releasing the reserve right before
/// `bind_head()` admits the 450 MiB drafter head upload with zero shortfall.
#[test]
fn head_upload_reserve_prevents_host_tier_from_starving_drafter_upload() {
    use crate::memory::ledger::{CommittedKind, Ledgers, LoadShape, PoolClass};
    use crate::memory::supply::Reading;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 16 * GIB;
    const RECLAIM_BAND: u64 = 64 * MIB;
    const HOST_SLOT: u64 = 64 * MIB;
    const HOST_FLOOR: u64 = 2 * GIB;
    const HEAD_UPLOAD_PEAK: u64 = 450 * MIB; // 471_859_200 B on Qwen3.8 + MTP

    let t0 = Instant::now();
    let sample = seismic::HostSample {
        at: t0,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply {
            free_beyond_target: (6 * GIB) as i64,
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at: t0, lag: Duration::ZERO },
        cold: seismic::ColdPages::default(),
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let scope = Ledgers::new();
    let host = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
    let _pool = host.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(HOST_SLOT).unwrap());
    host.read(host.sampled(t0), Reading::host(&sample));

    // Commit the host tier's floor (landing reserve) and reserve `HEAD_UPLOAD_PEAK`
    // BEFORE sizing elastic host-tier slots.
    let _floor = host
        .change(|keeping| host.claim_at(&keeping.claims(), None, CommittedKind::Load, HOST_FLOOR))
        .expect("host floor fits");
    let head_upload_reserve = host
        .change(|keeping| host.claim_at(&keeping.claims(), None, CommittedKind::Upload, HEAD_UPLOAD_PEAK))
        .expect("head upload reserve fits");

    let host_charge = |slots: u64| HOST_FLOOR + slots * HOST_SLOT;
    let host_shape = BankShape::new(HOST_SLOT, 0, 256, 256);
    let room_with_reserve = host.estimate().pinned_import_room();
    let slots_with_reserve = target_slots(room_with_reserve, &host_shape, &host_charge);

    // Claim those elastic host-tier slots on HostRam.
    let host_tier_bytes = host_charge(slots_with_reserve) - HOST_FLOOR;
    let _host_tier = host
        .change(|keeping| host.claim_at(&keeping.claims(), None, CommittedKind::Load, host_tier_bytes))
        .expect("sized host tier fits beside head upload reserve");

    // Release the pre-claimed reserve right before `bind_head()` and verify the
    // 450 MiB drafter upload claim succeeds immediately.
    host.change(|_| drop(head_upload_reserve));
    let bind_head_upload = host
        .change(|keeping| host.claim_at(&keeping.claims(), None, CommittedKind::Upload, HEAD_UPLOAD_PEAK))
        .expect("bind_head upload must succeed after releasing head_upload_reserve");
    assert_eq!(bind_head_upload.bytes(), HEAD_UPLOAD_PEAK);

    // Once `bind_head()` drops its transient upload staging buffer, post-bind
    // `begin_host_backing()` recovers the full 450 MiB for host-tier slots.
    host.change(|_| drop(bind_head_upload));
    assert!(
        host.estimate().pinned_import_room() >= room_with_reserve + HEAD_UPLOAD_PEAK - host_tier_bytes,
        "freeing transient head upload buffer returns its room to post-bind host backing",
    );
}

/// Reproduces F-047 on `cliqa-r3-cuda` (30.97 GiB physical RAM, 0 swap,
/// 2.49 GiB CMA, `qwen3.8-flash-next:gguf:q2` with 337 planned host slots at
/// 67.33 MB/slot = 22.69 GB): once Linux discovery excludes CMA and reserves
/// the swapless host floor (`2.58 GiB`), both `clamped_host_slots` and per-slot
/// `live_pinned_headroom` bound the host tier strictly below 337 slots and stop
/// before non-CMA RAM is exhausted.
#[test]
fn tight_ram_swapless_cma_host_clamps_and_guards_host_tier_below_oom() {
    use crate::memory::ledger::{Ledgers, LoadShape, PoolClass};
    use crate::memory::supply::Reading;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const TOTAL: u64 = 33_258_901_504; // 30.97 GiB
    const SWAPLESS_FLOOR: u64 = TOTAL / 12; // 2.58 GiB swapless host oom_floor
    const RECLAIM_BAND: u64 = 30_547_968; // 29.13 MiB zone (high - low)
    const HOST_SLOT: u64 = 67_326_669; // 22,689,087,488 / 337
    const POOL_BLOCK: u64 = 64 * MIB;
    const PLANNED_SLOTS: u64 = 337;
    const LANDING_FLOOR: u64 = 197_132_288;
    const PINNED_OS_REMAINING: u64 = (TOTAL / 8) - SWAPLESS_FLOOR;
    const RESERVE: u64 = PINNED_OS_REMAINING + RECLAIM_BAND + POOL_BLOCK;

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
    let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap());

    // Post-warmup on cliqa-r3-cuda AFTER excluding 2.49 GiB CMA and reserving
    // 2.58 GiB swapless host floor (instead of the old 24.96 GB raw supply):
    // immediate non-CMA supply above swapless floor is ~19.68 GB (~18.33 GiB).
    let t0 = Instant::now();
    let post_warmup = seismic::HostSample {
        at: t0,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply {
            free_beyond_target: -2_000_000_000, // non-CMA free below 2.58 GiB swapless floor
            clean_cache: 21_680_000_000,        // non-CMA clean file cache
            cold_reclaimable: 0,
        },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at: t0, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: SWAPLESS_FLOOR,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    ledger.read(ledger.sampled(t0), Reading::host(&post_warmup));
    let landing = ledger
        .change(|keeping| {
            ledger.claim_at(
                &keeping.claims(),
                None,
                crate::memory::ledger::CommittedKind::Load,
                LANDING_FLOOR,
            )
        })
        .expect("landing fits");
    ledger
        .change(|_| {
            let entry = landing.entry();
            entry.take(&entry.change(), LANDING_FLOOR, seismic::memory::Wiring::Pageable)
        })
        .expect("landing allocates");

    let est = ledger.estimate();
    let host_charge = |slots: u64| LANDING_FLOOR + slots * HOST_SLOT;
    let host_shape = BankShape::new(POOL_BLOCK, 0, PLANNED_SLOTS, PLANNED_SLOTS);
    let clamped = target_slots(est.pinned_import_room(), &host_shape, &host_charge);

    assert!(
        clamped < PLANNED_SLOTS,
        "30.97 GiB swapless CMA host must clamp below all 337 planned slots (got {clamped})"
    );
    assert!(
        clamped >= 250,
        "clamped host tier should still utilize available non-CMA RAM (~280-290 slots, got {clamped})"
    );
    assert!(
        clamped * HOST_SLOT + RESERVE <= (21_680_000_000 - 2_000_000_000),
        "clamped host tier must leave swapless floor + pinned_reserve intact"
    );

    // Once per-slot backing drains clean_cache down to the swapless floor,
    // live_pinned_headroom drops to 0 and halts growth before OOM.
    let near_floor = seismic::HostSample {
        at: t0 + Duration::from_secs(10),
        supply: seismic::Supply {
            free_beyond_target: -2_500_000_000,
            clean_cache: 2_500_000_000 + RESERVE - 1,
            cold_reclaimable: 0,
        },
        ..post_warmup
    };
    assert_eq!(est.live_pinned_headroom(&near_floor), 0);
}

/// Decisive paired safety test (zero magic deadbands):
/// (a) Jittering `OtherCache` (e.g. `178 <-> 746 MiB` on macOS UMA DeepSeek
///     `Table 0`, or `±350 MiB` on `319 MiB` GLM slots) with `owed == 0` and
///     `held <= budget` produces **zero** releases on both `Experts` and `Table`.
/// (b) With `owed == 0`, a falling GPU wired grant / budget below `held`
///     fires physical relief cleanly, and when an overlapping in-process claim
///     (`owed > 0`) arrives mid-shrink, each physical release is spent once
///     (never double-released).
#[test]
fn other_cache_jitter_never_shrinks_while_falling_grant_relieves_without_double_shed() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use crate::memory::supply::Reading;
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1024 * 1024;
    const POOL_BLOCK: u64 = 16 * MIB;
    const DS_SLOT: u64 = 352 * MIB;
    const TABLE_BLOCK: u64 = 10 * MIB;
    const TOTAL: u64 = 48 * 1024 * MIB;

    let now = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let init_sample = seismic::HostSample {
        at: start,
        page_bytes: 16_384,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target: (40 * 1024 * MIB) as i64, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 0,
        counted: seismic::Counted { at: start, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: now,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let (ledgers, _init) = DeviceLedgers::unified_in(&scope, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
        .read_granted(&Sample::scripted(scope.changes(), init_sample), DeviceGrant::Host);
    let ledger = ledgers.device().clone();
    let _records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;
    let _state_pool = ledger.pool_block(PoolClass::HistoryState, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    let mut tick = 1u32;
    let mut read_host_supply = |free_beyond_target: i64| {
        tick += 1;
        let t = start + Duration::from_millis(100) * tick;
        let sample = seismic::HostSample {
            at: t,
            supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
            counted: seismic::Counted { at: t, lag: Duration::ZERO },
            ..init_sample
        };
        ledger.read(ledger.sampled(t), Reading::host(&sample));
    };

    // Start with plenty of headroom: 40 GiB available.
    read_host_supply((40 * 1024 * MIB) as i64);
    let experts_at = 58u64;
    let table_at = 23u64;
    let experts_floor = 10u64;
    let table_floor = 1u64;
    let experts_above = (experts_at - experts_floor) * DS_SLOT;
    let table_above = (table_at - table_floor) * TABLE_BLOCK;
    let floor_bytes = experts_floor * DS_SLOT + table_floor * TABLE_BLOCK;

    let floor_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, floor_bytes))
        .expect("floor fits");
    ledger
        .change(|_| {
            let e = floor_claim.entry();
            e.take(&e.change(), floor_bytes, seismic::memory::Wiring::Pageable)
        })
        .expect("floor allocates");
    let _experts_cache = ledger.cached(CacheKind::Bank, experts_above).expect("experts fit");
    let _table_cache = ledger.cached(CacheKind::Table, table_above).expect("table fits");

    let make_targets = |owed_experts: u64, owed_table: u64| -> Vec<HoldingTarget<'static>> {
        vec![
            HoldingTarget {
                holding: BankHolding::Experts,
                tier: BankTier::Bank,
                at: experts_at,
                owed: owed_experts,
                prefill_reserve: 0,
            device_headroom: None,
                shape: BankShape::new(POOL_BLOCK, experts_floor, 128, 128),
                charge: Box::new(|slots| slots * DS_SLOT),
            },
            HoldingTarget {
                holding: BankHolding::Table { table: 0 },
                tier: BankTier::Bank,
                at: table_at,
                owed: owed_table,
                prefill_reserve: 0,
            device_headroom: None,
                shape: BankShape::new(TABLE_BLOCK, table_floor, 23, 23),
                charge: Box::new(|records| records * TABLE_BLOCK),
            },
        ]
    };

    // (a) Jitter OtherCache (`CacheKind::Prefix`) between 178 MiB and 746 MiB
    // while `held <= budget` (`supply == 0`, zero external pressure, zero
    // extra room to grow) and `owed == 0`: ZERO releases on Experts or Table 0.
    for round in 0..6u32 {
        let other_bytes = if round % 2 == 0 { 178 * MIB } else { 746 * MIB };
        // Two readings at 2 GiB settle `guarantee == 0` so `other` is admitted,
        // then `supply = 0` keeps `budget == in_use == held`.
        read_host_supply((2 * 1024 * MIB) as i64);
        read_host_supply((2 * 1024 * MIB) as i64);
        let other = ledger.cached(CacheKind::Prefix, other_bytes).expect("other cache fits");
        read_host_supply(0);
        let targets = make_targets(0, 0);
        let derived = derive(&ledgers, &targets);
        assert_eq!(derived[0].1, experts_at, "OtherCache jitter must not shrink Experts on round {round}");
        assert_eq!(derived[1].1, table_at, "OtherCache jitter must not shrink Table 0 on round {round}");
        drop(other);
    }

    // (b) Falling budget/grant below `held` with `owed == 0`: physical relief MUST fire!
    // Drop host supply by 2 GiB below `in_use` so `budget = held - 2 GiB < held`.
    let short_by = 2 * 1024 * MIB;
    read_host_supply(-(short_by as i64));
    assert!(
        ledger.estimate().held() > ledger.estimate().budget(),
        "test setup: held ({}) must exceed budget ({})",
        ledger.estimate().held(),
        ledger.estimate().budget()
    );
    let targets_pressure = make_targets(0, 0);
    let derived_pressure = derive(&ledgers, &targets_pressure);
    let shrunk_experts = derived_pressure[0].1;
    assert!(
        shrunk_experts < experts_at,
        "falling budget below held with owed == 0 must fire physical relief (got {shrunk_experts} vs {experts_at})"
    );

    // Now an overlapping in-process claim (`owed = 1 slot = 352 MiB`) arrives
    // mid-shrink while the 2 GiB budget deficit is still active: the physical
    // release is spent ONCE (`held.min(sheds)`), never subtracting 1 slot on
    // top of the already-deeper 2 GiB pressure shrink.
    let targets_overlap = make_targets(DS_SLOT, 0);
    let derived_overlap = derive(&ledgers, &targets_overlap);
    assert_eq!(
        derived_overlap[0].1, shrunk_experts,
        "overlapping claim smaller than active pressure shrink must not double-release"
    );
}

/// Regression test for macOS UMA `guarantee` `81 <-> 82` ping-pong (`26d147` on
/// `m5-pro-01` GLM-5.3, 48 GB unified memory):
/// - Bank at `81` slots (`319 MB` per slot, `8 MB` pool block), `supply = 372 MB`,
///   `guarantee = 0` -> grows `81 -> 82` (`+319 MB`, leaving `53 MB` supply).
/// - `126 ms` later: `others` pulses `+190 MB`, `supply` dips to `-13.8 MB`
///   (`budget < held`, `external_over = 13.8 MB > 0`, `guarantee = 190 MB`) ->
///   shrinks `82 -> 81` (`-319 MB`).
/// - `1.2 s` later and across repeated `guarantee: 0 <-> 190 MB` toggles with
///   `supply` returning to `385 MB`: `grow_room()` preserves `peak_guarantee`
///   (`190 MB`), so `385 - 190 = 195 MB < 319 MB` -> **zero** resizes after
///   settling.
/// - Once genuine supply rises to `550 MB` (`>= 319 + 190 MB`), growth `81 -> 82`
///   succeeds and survives the next `190 MB` pulse without shrinking.
/// - OOM safety remains 100% intact for `owed > 0` and genuine `external_over > 0`.
#[test]
fn uma_guarantee_pulse_never_oscillates_bank_slots() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use crate::memory::supply::Reading;
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1_000_000;
    const TOTAL: u64 = 48_000 * MB;
    const WORKING_SET: u64 = 46_000 * MB;
    const SLOT_BYTES: u64 = 319 * MB;
    const POOL_BLOCK: u64 = 8 * MB;
    const FLOOR_SLOTS: u64 = 8;
    const CEILING_SLOTS: u64 = 128;
    const PULSE: u64 = 190 * MB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let sample_at = |at: Instant, free_beyond_target: i64, own_wired: u64| seismic::HostSample {
        at,
        page_bytes: 16_384,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 0,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: own_wired + 500 * MB,
            at,
        }),
        harm: None,
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    // Total held at 81 slots = 40.941 GB (17.654 GB committed + 73*319 MB bank cache).
    // `ledger.cached()` is pageable, so `wire_count` counts `committed_bytes` + 500 MB others_wired.
    let bank_above_81 = (81 - FLOOR_SLOTS) * SLOT_BYTES;
    let committed_bytes = 40_941 * MB - bank_above_81;
    let init_supply = (40_941 + 372) * MB;

    let init = sample_at(start, init_supply as i64, 0);
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
        .read_granted(&Sample::scripted(scope.changes(), init), DeviceGrant::Wired { working_set: WORKING_SET, left: None });
    let ledger = ledgers.device().clone();
    let records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    let base_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_bytes))
        .expect("committed fits");
    ledger
        .change(|_| base_claim.entry().take(&base_claim.entry().change(), committed_bytes, seismic::memory::Wiring::Wired))
        .expect("committed wired");
    let mut bank_cache = Some(ledger.cached(CacheKind::Bank, bank_above_81).expect("81 slots fit"));
    let mut at_slots = 81u64;
    let mut t = start;

    let read_supply = |t: &mut Instant, dt_ms: u64, supply_bytes: i64| {
        *t += Duration::from_millis(dt_ms);
        let s = sample_at(*t, supply_bytes, committed_bytes);
        ledger.read(ledger.sampled(*t), Reading::unified(&s, WORKING_SET));
    };

    let target_for = |slots: u64, owed: u64| {
        let targets = vec![HoldingTarget {
            holding: BankHolding::Experts,
            tier: BankTier::Bank,
            at: slots,
            owed,
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS),
            charge: Box::new(|s| s * SLOT_BYTES),
        }];
        derive(&ledgers, &targets)[0].1
    };

    // Settle two calm readings at 81 slots with supply = 372 MB, guarantee = 0.
    read_supply(&mut t, 100, 372 * MB as i64);
    read_supply(&mut t, 100, 372 * MB as i64);
    assert_eq!(ledger.estimate().guarantee(), 0);
    assert_eq!(ledger.estimate().peak_guarantee(), 0);

    // 1. Initial growth 81 -> 82 (+319 MB, leaving 53 MB supply).
    assert_eq!(target_for(at_slots, 0), 82, "initial calm 372 MB supply admits 81 -> 82");
    let extra = ledger.cached(CacheKind::Bank, SLOT_BYTES).expect("slot 82 fits");
    at_slots = 82;
    read_supply(&mut t, 100, 53 * MB as i64);

    // 2. 126 ms later: others pulse by +190 MB (176.2 MB -> -13.8 MB), dropping
    //    budget below held (`external_over = 13.8 MB > 0`, `guarantee = 190 MB`).
    read_supply(&mut t, 100, 176_200_000);
    read_supply(&mut t, 126, -13_800_000);
    assert_eq!(ledger.estimate().guarantee(), PULSE, "pulse sets guarantee to 190 MB");
    assert_eq!(ledger.estimate().peak_guarantee(), PULSE);
    assert_eq!(target_for(at_slots, 0), 81, "negative supply (-13.8 MB) must shrink 82 -> 81");
    drop(extra);
    ledger.change(|_| records_pool.freed(&records_pool.change(), SLOT_BYTES, seismic::memory::Wiring::Pageable));
    at_slots = 81;

    // 3. 1.2 s later and across 10 cycles of guarantee toggling 0 <-> 190 MB
    //    (supply toggling 385 MB <-> 195 MB): ZERO oscillations after settling.
    let mut resizes = 0u64;
    for cycle in 0..10u32 {
        // Down-swing: others recede -> guarantee == 0, supply == 385 MB.
        read_supply(&mut t, 1200, 385 * MB as i64);
        assert_eq!(ledger.estimate().guarantee(), 0, "cycle {cycle}: guarantee toggles back to 0");
        assert_eq!(ledger.estimate().peak_guarantee(), PULSE);
        let next = target_for(at_slots, 0);
        if next != at_slots {
            resizes += 1;
        }
        assert_eq!(next, 81, "cycle {cycle}: transient guarantee == 0 must not regrow 81 -> 82");

        // Up-swing: others pulse +190 MB -> guarantee == 190 MB, supply == 195 MB.
        read_supply(&mut t, 126, (385 - 190) * MB as i64);
        assert_eq!(ledger.estimate().guarantee(), PULSE, "cycle {cycle}: guarantee toggles to 190 MB");
        let next = target_for(at_slots, 0);
        if next != at_slots {
            resizes += 1;
        }
        assert_eq!(next, 81, "cycle {cycle}: 190 MB pulse at 81 slots leaves 195 MB > 0, no shrink");
    }
    assert_eq!(resizes, 0, "zero oscillations after settling at 81 slots");

    // 4. Genuine memory freed: supply rises to 550 MB (>= 319 MB + 190 MB).
    //    Bank grows 81 -> 82 and survives the next 190 MB pulse without shrinking.
    read_supply(&mut t, 500, 550 * MB as i64);
    assert_eq!(target_for(at_slots, 0), 82, "genuine 550 MB supply survives 190 MB pulse and grows 81 -> 82");
    let _slot82 = ledger.cached(CacheKind::Bank, SLOT_BYTES).expect("slot 82 fits");
    at_slots = 82;
    read_supply(&mut t, 100, (550 - 319) * MB as i64);
    read_supply(&mut t, 126, (550 - 319 - 190) * MB as i64);
    assert_eq!(ledger.estimate().guarantee(), PULSE);
    assert_eq!(target_for(at_slots, 0), 82, "slot 82 survives 190 MB pulse with +41 MB supply left");

    // 5. OOM safety: owed > 0 sheds immediately, and genuine external_over > 0 shrinks immediately.
    assert_eq!(target_for(at_slots, POOL_BLOCK), 81, "owed > 0 still sheds immediately");
    read_supply(&mut t, 100, -(500 * MB as i64));
    assert!(target_for(at_slots, 0) < 82, "genuine external_over > 0 still shrinks immediately");

    drop(bank_cache.take());
}

/// `shared_targets_with_pressure` / `held_target_with_pressure` is O(log ceiling),
/// staying well under 100 µs per call even at `ceiling = 512`.
#[test]
fn derive_at_ceiling_512_is_sub_100us() {
    let shape = BankShape::new(SLOT, 8, 512, 512);
    let host_shape = BankShape::host(SLOT, 512, 512, 0);
    let room = 256 * SLOT;
    let holdings: [(BankShape, u64, u64, &dyn Fn(u64) -> u64); 2] = [
        (shape, 137, 0, &charge),
        (host_shape, 282, 0, &charge),
    ];
    let started = std::time::Instant::now();
    for _ in 0..100 {
        let targets = shared_targets_with_pressure(room, room, 0, &holdings);
        assert_eq!(targets[0], 264);
    }
    let per_call = started.elapsed() / 100;
    assert!(
        per_call < std::time::Duration::from_micros(100),
        "derived target evaluation at ceiling=512 took {per_call:?} per call"
    );
}

/// Regression test for DGX Spark GB10 (`sparky`) `320 <-> 323` multi-slot UMA
/// oscillation:
/// - Bank at `323` slots (`230 MB` per slot), Linux UMA `others` pulses by
///   `+700 MB` (~3 slots), shrinking `323 -> 320`.
/// - Across 10 cycles of recurring 3-slot pulses (`0 <-> 700 MB` every 2 s):
///   without a 1-slot `max_pulse` clamp, `peak_rise` reserves the full 700 MB
///   pulse so **zero** `320 <-> 323` oscillations occur.
/// - A genuine exogenous memory release (`+1.5 GB`) regrows immediately without
///   waiting for peak decay.
/// - Over sustained calm readings (`rise == 0`, zero active shrink, > 10 s hold
///   + 30 s half-life), `peak_rise` decays smoothly toward 0 so a one-time
///   spike never permanently pins memory.
#[test]
fn multi_slot_uma_pulse_never_oscillates_and_decays_after_sustained_calm() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use crate::memory::supply::Reading;
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1_000_000;
    const TOTAL: u64 = 128_000 * MB;
    const SLOT_BYTES: u64 = 230 * MB;
    const POOL_BLOCK: u64 = 8 * MB;
    const FLOOR_SLOTS: u64 = 8;
    const CEILING_SLOTS: u64 = 384;
    const PULSE_3_SLOTS: u64 = 700 * MB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let sample_at = |at: Instant, free_beyond_target: i64| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 0,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let bank_above_323 = (323 - FLOOR_SLOTS) * SLOT_BYTES;
    let committed_bytes = 20_000 * MB;
    let init_supply = (committed_bytes + bank_above_323 + 100 * MB) as i64;

    let (ledgers, _) = DeviceLedgers::unified_in(&scope, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
        .read_granted(&Sample::scripted(scope.changes(), sample_at(start, init_supply)), DeviceGrant::Host);
    let ledger = ledgers.device().clone();
    let records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    let base_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_bytes))
        .expect("committed fits");
    ledger
        .change(|_| base_claim.entry().take(&base_claim.entry().change(), committed_bytes, seismic::memory::Wiring::Pageable))
        .expect("committed allocates");
    let bank_320 = ledger.cached(CacheKind::Bank, (320 - FLOOR_SLOTS) * SLOT_BYTES).expect("320 slots fit");
    let bank_top3 = Some(ledger.cached(CacheKind::Bank, 3 * SLOT_BYTES).expect("top 3 slots fit"));
    let mut at_slots = 323u64;
    let mut t = start;

    let read_supply = |t: &mut Instant, dt: Duration, supply_bytes: i64| {
        *t += dt;
        let s = sample_at(*t, supply_bytes);
        ledger.read(ledger.sampled(*t), Reading::host(&s));
    };

    let target_for = |slots: u64| {
        let targets = vec![HoldingTarget {
            holding: BankHolding::Experts,
            tier: BankTier::Bank,
            at: slots,
            owed: 0,
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS),
            charge: Box::new(|s| s * SLOT_BYTES),
        }];
        derive(&ledgers, &targets)[0].1
    };

    // Settle calm at 323 slots with 100 MB supply.
    read_supply(&mut t, Duration::from_millis(200), 100 * MB as i64);
    read_supply(&mut t, Duration::from_millis(200), 100 * MB as i64);
    assert_eq!(target_for(at_slots), 323);

    // 1. Linux UMA pulses +700 MB (~3 slots): supply drops 100 MB -> -600 MB.
    //    Bank must shrink 323 -> 320.
    read_supply(&mut t, Duration::from_millis(200), -(600 * MB as i64));
    assert_eq!(ledger.estimate().guarantee(), PULSE_3_SLOTS);
    assert_eq!(ledger.estimate().peak_guarantee(), PULSE_3_SLOTS);
    assert_eq!(target_for(at_slots), 320, "700 MB pulse must shrink 323 -> 320");
    drop(bank_top3);
    ledger.change(|_| records_pool.freed(&records_pool.change(), 3 * SLOT_BYTES, seismic::memory::Wiring::Pageable));
    at_slots = 320;

    // 2. Across 10 cycles of recurring 3-slot pulses (supply 790 MB <-> 90 MB
    //    every 2 s): ZERO 320 <-> 323 oscillations!
    let mut resizes = 0u64;
    for cycle in 0..10u32 {
        read_supply(&mut t, Duration::from_secs(2), 790 * MB as i64);
        assert_eq!(ledger.estimate().guarantee(), 0, "cycle {cycle}: calm down-swing");
        assert_eq!(ledger.estimate().peak_guarantee(), PULSE_3_SLOTS, "cycle {cycle}: full 3-slot pulse stays reserved");
        let next = target_for(at_slots);
        if next != at_slots {
            resizes += 1;
        }
        assert_eq!(next, 320, "cycle {cycle}: must not regrow into 3-slot pulse band");

        read_supply(&mut t, Duration::from_millis(200), 90 * MB as i64);
        assert_eq!(ledger.estimate().guarantee(), PULSE_3_SLOTS, "cycle {cycle}: 3-slot pulse recurs");
        let next = target_for(at_slots);
        if next != at_slots {
            resizes += 1;
        }
        assert_eq!(next, 320, "cycle {cycle}: 320 slots survive 700 MB pulse");
    }
    assert_eq!(resizes, 0, "zero 320 <-> 323 oscillations across 10 multi-slot pulse cycles");

    // 3. Sustained calm (2 s derived hold + 6 s half-life for 400 ms pulse interval)
    //    at supply = 790 MB: peak_rise holds flat through 2 s, then decays smoothly
    //    so a one-time spike never permanently pins memory.
    read_supply(&mut t, Duration::from_secs(2), 790 * MB as i64);
    assert_eq!(ledger.estimate().guarantee(), 0);
    assert_eq!(ledger.estimate().peak_guarantee(), PULSE_3_SLOTS, "held flat through 2 s derived calm hold window");
    assert_eq!(target_for(at_slots), 320);
    read_supply(&mut t, Duration::from_secs(6), 790 * MB as i64);
    let half = ledger.estimate().peak_guarantee();
    assert!(
        (340 * MB..=360 * MB).contains(&half),
        "after one 6 s half-life past hold window, 700 MB peak must decay to ~350 MB, got {half}"
    );
    assert!(target_for(at_slots) > 320, "decayed peak frees room to regrow after sustained calm");

    // 4. Genuine exogenous memory release (+1.5 GB -> supply = 1.59 GB) right
    //    after a fresh 700 MB pulse regrows immediately without waiting for decay.
    read_supply(&mut t, Duration::from_millis(200), 90 * MB as i64);
    assert_eq!(ledger.estimate().peak_guarantee(), PULSE_3_SLOTS);
    read_supply(&mut t, Duration::from_secs(1), 1_590 * MB as i64);
    assert_eq!(ledger.estimate().peak_guarantee(), PULSE_3_SLOTS);
    assert_eq!(target_for(at_slots), 323, "genuine exogenous release regrows immediately");

    drop(bank_320);
}

/// Regression test for Linux UMA (`sparky`) compaction floor vs `cold_reclaimable`:
/// - On an unwired unified GPU host store (`DeviceGrant::HostLimit` / `HostBudget`,
///   e.g. Linux unified CUDA), `Reading::cache_reserve()` reserves
///   `unified_gpu_bank_reserve` (`/proc/zoneinfo` `high + min_free_kbytes`) plus
///   one `pool_block` unit cushion in `immediate_supply` (`free_beyond_target +
///   clean_cache`) for elastic bank sizing (`import_room`, `hold_room`, `grow_room`)
///   so `cuMemAlloc` never pushes into Linux synchronous `compact_zone` / direct
///   reclaim stalls.
/// - `cold_reclaimable` (swap/inactive pages) is excluded from elastic bank
///   growth on unwired unified GPU host stores: when immediate `free_beyond_target`
///   is below `cache_reserve + unit`, the bank must not grow into `cold_reclaimable`.
#[test]
fn linux_uma_bank_reserves_compaction_floor_and_excludes_cold_reclaimable() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1_000_000;
    const TOTAL: u64 = 130_000 * MB;
    const SLOT_BYTES: u64 = 333 * MB;
    const POOL_BLOCK: u64 = 333 * MB;
    const RECLAIM_BAND: u64 = 130 * MB;
    const FLOOR_SLOTS: u64 = 10;
    const CEILING_SLOTS: u64 = 450;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let sample = |at: Instant, free_beyond_target: i64, cold_reclaimable: u64| seismic::HostSample {
        at,
        page_bytes: 4_096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: cold_reclaimable, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: None,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let bank_at = 300u64;
    let charge = |slots: u64| slots * SLOT_BYTES;
    let bank_bytes = charge(bank_at) - charge(FLOOR_SLOTS);
    let committed_bytes = 5_000 * MB;
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let probe_sample = sample(start, 0, 0);
    let expected_reserve = crate::memory::supply::unified_gpu_bank_reserve(
        probe_sample.reclaim_band,
        probe_sample.page_bytes,
        TOTAL,
    );
    let effective_floor = expected_reserve + POOL_BLOCK;
    let below_floor = effective_floor.saturating_sub(POOL_BLOCK / 2);

    // Start with exact free_beyond_target = committed + bank + below_floor and
    // cold_reclaimable = 0 so `others` stays constant (guarantee == 0,
    // peak_rise == 0) across s0 -> s1.
    let s0 = Sample::scripted(
        scope.changes(),
        sample(start, (committed_bytes + bank_bytes + below_floor) as i64, 0),
    );
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape)
        .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let ledger = ledgers.device().clone();
    let _records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    let bank_shape = BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);

    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_bytes))
        .expect("committed fits");
    ledger
        .change(|_| committed.entry().take(&committed.entry().change(), committed_bytes, seismic::memory::Wiring::Pageable))
        .expect("committed allocated");
    let bank_entry = ledger.cached(CacheKind::Bank, bank_bytes).expect("bank fits");

    // 1. Immediate supply < `unified_gpu_bank_reserve + unit`: `derive` refuses
    //    to grow below the compaction floor + unit cushion.
    let s1 = Sample::scripted(scope.changes(), sample(start + Duration::from_secs(1), below_floor as i64, 0));
    ledgers.read_granted(&s1, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    assert_eq!(ledger.estimate().cache_reserve(), expected_reserve);
    let targets = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: bank_at,
        owed: 0,
        prefill_reserve: 0,
            device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(
        derive(&ledgers, &targets)[0].1,
        bank_at,
        "must not grow below unified GPU compaction floor + unit cushion"
    );

    // 2. Once immediate supply rises above effective_floor + 1 slot, growth
    //    proceeds cleanly by 1 slot.
    let s2 = Sample::scripted(
        scope.changes(),
        sample(
            start + Duration::from_secs(2),
            (effective_floor + SLOT_BYTES + POOL_BLOCK / 2) as i64,
            0,
        ),
    );
    ledgers.read_granted(&s2, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    assert_eq!(
        derive(&ledgers, &targets)[0].1,
        bank_at + 1,
        "must grow by 1 slot once immediate supply exceeds compaction floor + unit + 1 slot"
    );

    // 3. DGX Spark compaction scenario: immediate free_beyond_target is below
    //    effective_floor while cold_reclaimable = 5.10 GB. Elastic bank growth
    //    must NOT consume cold_reclaimable (which triggers 2.6-10.5s Linux
    //    compact_zone / direct-reclaim stalls on cuMemAlloc).
    let s3 = Sample::scripted(
        scope.changes(),
        sample(start + Duration::from_secs(3), below_floor as i64, 5_100 * MB),
    );
    ledgers.read_granted(&s3, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est3 = ledger.estimate();
    assert_eq!(
        derive(&ledgers, &targets)[0].1,
        bank_at,
        "unwired unified GPU bank must exclude cold_reclaimable so cuMemAlloc never triggers Linux compaction"
    );
    assert_eq!(
        est3.pinned_import_room(),
        (bank_bytes + below_floor)
            .saturating_sub(RECLAIM_BAND + POOL_BLOCK)
            .saturating_sub(est3.guarantee()),
        "pinned host bank path must still exclude cold_reclaimable (and respect guarantee on immediate-supply drop)"
    );

    drop(bank_entry);
    drop(committed);
}

/// On an unwired unified GPU host store (`DeviceGrant::HostLimit`, e.g. Linux
/// CUDA UMA on DGX Spark GB10):
/// - Both `derive` and `Estimate::live_uma_bank_headroom` reserve the
///   unallocated portion of `prefill_idle_class_bytes` (`planned - GraphSlots`)
///   plus `cache_reserve` + `unit` + `guarantee` in `immediate_supply` (never
///   counting `cold_reclaimable`), so pre-warmup bank growth cannot drain RAM
///   needed to open the settled `pass=P` prompt group.
/// - Once `CacheKind::GraphSlots` already holds `prefill_idle_class_bytes`,
///   `unallocated_prefill` drops to 0 (zero double-counting).
/// - Wired Metal (`DeviceGrant::Wired`) reports `is_unwired_unified_host() == false`.
#[test]
fn linux_uma_bank_guard_reserves_unallocated_prefill_without_double_counting() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1_000_000;
    const TOTAL: u64 = 130_000 * MB;
    const SLOT_BYTES: u64 = 404 * MB;
    const POOL_BLOCK: u64 = 404 * MB;
    const RECLAIM_BAND: u64 = 130 * MB;
    const PREFILL_IDLE: u64 = 1_632 * MB;
    const FLOOR_SLOTS: u64 = 10;
    const CEILING_SLOTS: u64 = 450;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let sample = |at: Instant, free_beyond_target: i64, cold_reclaimable: u64| seismic::HostSample {
        at,
        page_bytes: 4_096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: cold_reclaimable, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: None,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let bank_at = 250u64;
    let charge = |slots: u64| slots * SLOT_BYTES;
    let bank_bytes = charge(bank_at) - charge(FLOOR_SLOTS);
    let committed_bytes = 5_000 * MB;
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let probe = sample(start, 0, 0);
    let expected_reserve = crate::memory::supply::unified_gpu_bank_reserve(probe.reclaim_band, probe.page_bytes, TOTAL);
    let base_floor = expected_reserve + POOL_BLOCK;

    // 2.00 GB free (matching 9ab706 block-1 at `loaded`): enough above
    // `base_floor` for ~3 slots, but BELOW `base_floor + PREFILL_IDLE`.
    let tight_free = base_floor + PREFILL_IDLE - SLOT_BYTES / 2;
    let s0 = Sample::scripted(scope.changes(), sample(start, (committed_bytes + bank_bytes + tight_free) as i64, 0));
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape.clone())
        .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let ledger = ledgers.device().clone();
    let bank_shape = BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);
    let _records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;
    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_bytes))
        .expect("committed fits");
    ledger
        .change(|_| committed.entry().take(&committed.entry().change(), committed_bytes, seismic::memory::Wiring::Pageable))
        .expect("committed allocated");
    // 0. Initial import (`import_target` with `beside = PREFILL_IDLE`, matching
    //    `import_slots` on an unwired unified host store): even with zero
    //    subsequent resize calls, initial import refuses to consume
    //    `PREFILL_IDLE` and stops at `bank_at` instead of `bank_at + 4`.
    let at_import = ledger.estimate();
    assert!(at_import.is_unwired_unified_host());
    let imported_with_reserve = import_target(&at_import, PREFILL_IDLE, &bank_shape, &charge);
    let imported_without_reserve = import_target(&at_import, 0, &bank_shape, &charge);
    assert!(
        imported_with_reserve < imported_without_reserve,
        "initial unwired UMA import must reserve prefill_idle_class_bytes ({imported_with_reserve} < {imported_without_reserve})"
    );
    assert_eq!(imported_with_reserve, bank_at);

    let bank_entry = ledger.cached(CacheKind::Bank, bank_bytes).expect("bank fits");

    // 1. Pre-warmup (`GraphSlots == 0`): `derive` and `live_uma_bank_headroom`
    //    must refuse to grow into `PREFILL_IDLE` even though `tight_free`
    //    exceeds `base_floor + 3 * SLOT_BYTES`.
    let s1_host = sample(start + Duration::from_secs(1), tight_free as i64, 0);
    let s1 = Sample::scripted(scope.changes(), s1_host.clone());
    ledgers.read_granted(&s1, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est1 = ledger.estimate();
    assert!(est1.is_unwired_unified_host());
    let targets = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: bank_at,
        owed: 0,
        prefill_reserve: PREFILL_IDLE,
        device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(derive(&ledgers, &targets)[0].1, bank_at, "must not grow into unallocated prefill_idle_class_bytes");
    assert!(
        est1.live_uma_bank_headroom(&s1_host, PREFILL_IDLE, 0, 0) < SLOT_BYTES,
        "live_uma_bank_headroom must stop growth before draining unallocated prefill_idle_class_bytes"
    );

    // 2. With `base_floor + PREFILL_IDLE + SLOT_BYTES` free, exactly 1 slot fits.
    let ample_free = base_floor + PREFILL_IDLE + SLOT_BYTES;
    let s2_host = sample(start + Duration::from_secs(2), ample_free as i64, 0);
    let s2 = Sample::scripted(scope.changes(), s2_host.clone());
    ledgers.read_granted(&s2, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est2 = ledger.estimate();
    assert_eq!(derive(&ledgers, &targets)[0].1, bank_at + 1, "must grow by 1 slot above prefill reserve");
    assert_eq!(est2.live_uma_bank_headroom(&s2_host, PREFILL_IDLE, 0, 0), SLOT_BYTES);

    // 3. Once `GraphSlots` holds retained `PREFILL_IDLE` (higher value than
    //    `Bank`, so `!graph_slots_yield_to_bank()` and `GraphSlots` is excluded
    //    from available room), the single-owner helper credits retained
    //    `GraphSlots` against `PREFILL_IDLE` with zero double-counting. Two
    //    readings after the allocation close the paging-harm step window
    //    (`grows == true`).
    let graph_slots = ledger.cached(CacheKind::GraphSlots, PREFILL_IDLE).expect("graph slots fit");
    bank_entry.value(crate::memory::ledger::Value::per_byte(1.0, NonZeroU64::new(1).unwrap()));
    graph_slots.value(crate::memory::ledger::Value::per_byte(2.0, NonZeroU64::new(1).unwrap()));
    let after_open_free = base_floor + SLOT_BYTES;
    let s3_open = Sample::scripted(scope.changes(), sample(start + Duration::from_secs(3), after_open_free as i64, 0));
    ledgers.read_granted(&s3_open, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let s3_host = sample(start + Duration::from_secs(4), after_open_free as i64, 0);
    let s3 = Sample::scripted(scope.changes(), s3_host.clone());
    ledgers.read_granted(&s3, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est3 = ledger.estimate();
    assert!(!est3.graph_slots_yield_to_bank());
    assert_eq!(est3.cache_of(CacheKind::GraphSlots), PREFILL_IDLE);
    assert_eq!(est3.live_uma_bank_headroom(&s3_host, PREFILL_IDLE, 0, 0), SLOT_BYTES);
    assert_eq!(derive(&ledgers, &targets)[0].1, bank_at + 1, "must not double-count already-held GraphSlots");

    // 4. With `GraphSlots` released again and 5 GB swap-backed `cold_reclaimable`,
    //    both `derive` and `live_uma_bank_headroom` still exclude `cold_reclaimable`.
    drop(graph_slots);
    let s4_host = sample(start + Duration::from_secs(5), tight_free as i64, 5_000 * MB);
    let s4 = Sample::scripted(scope.changes(), s4_host.clone());
    ledgers.read_granted(&s4, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est4 = ledger.estimate();
    assert_eq!(derive(&ledgers, &targets)[0].1, bank_at, "must exclude cold_reclaimable");
    assert!(est4.live_uma_bank_headroom(&s4_host, PREFILL_IDLE, 0, 0) < SLOT_BYTES);

    // 5. Wired Metal (`DeviceGrant::Wired`) is NOT an unwired unified host store.
    let scope_metal = Ledgers::new();
    let s_metal = Sample::scripted(scope_metal.changes(), sample(start, (20_000 * MB) as i64, 0));
    let (metal_ledgers, _) = DeviceLedgers::unified_in(&scope_metal, shape)
        .read_granted(&s_metal, DeviceGrant::Wired { working_set: 36_000 * MB, left: Some(20_000 * MB) });
    assert!(!metal_ledgers.device().estimate().is_unwired_unified_host());

    drop(bank_entry);
    drop(committed);
}

/// Discriminator test for single-owner unwired-UMA HostRam-ledger admission
/// (`mehtb4`): replays `c3ac2b` block-1's `420 -> 421` (`394 MB` block) growth
/// with an outstanding unbacked head/DSpark + `186 MB` `DraftOutput` shortlist
/// commitment, checking both sides of the `394 MB` threshold, `GraphSlots`
/// yield-to-bank non-double-crediting, instantaneous `PressureLevel::Critical`
/// non-zeroing, and live `evicted_anon` swap deduction across
/// `unwired_uma_import_room`, `derive`, and `live_uma_bank_headroom`.
#[test]
fn unwired_uma_single_owner_admission_420_to_421_with_shortlist_graph_yield_and_swap_eviction() {
    use crate::memory::ledger::{
        CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample, Value,
    };
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1_000_000;
    const TOTAL: u64 = 130_663 * MB;
    const AVG_SLOT_BYTES: u64 = 270 * MB;
    const SLOT_BYTES: u64 = 394 * MB;
    const POOL_BLOCK: u64 = 394 * MB;
    const RECLAIM_BAND: u64 = 130 * MB;
    const PREFILL_IDLE: u64 = 1_632 * MB;
    const SHORTLIST_BYTES: u64 = 186 * MB;
    const HEAD_BASE_BYTES: u64 = 734 * MB;
    const OUTSTANDING_HEAD: u64 = HEAD_BASE_BYTES + SHORTLIST_BYTES;
    const FLOOR_SLOTS: u64 = 10;
    const BANK_AT: u64 = 420;
    const CEILING_SLOTS: u64 = 434;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let mk_sample = |at: Instant, free_beyond_target: i64, pressure: Option<seismic::PressureLevel>| seismic::HostSample {
        at,
        page_bytes: 4_096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    // Up to `BANK_AT` (420), average bank charge is ~270 MB/slot (~113.4 GB);
    // each marginal growth step above 420 (e.g. `420 -> 421` in `c3ac2b` B1)
    // allocates a `394 MB` OS block.
    let charge = |slots: u64| {
        if slots <= BANK_AT {
            slots * AVG_SLOT_BYTES
        } else {
            BANK_AT * AVG_SLOT_BYTES + (slots - BANK_AT) * SLOT_BYTES
        }
    };
    let bank_bytes = charge(BANK_AT) - charge(FLOOR_SLOTS);
    let committed_target = 5_000 * MB;
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let probe = mk_sample(start, 0, Some(seismic::PressureLevel::Normal));
    let expected_reserve = crate::memory::supply::unified_gpu_bank_reserve(probe.reclaim_band, probe.page_bytes, TOTAL);
    let base_floor = expected_reserve + POOL_BLOCK;

    let below_free = base_floor + OUTSTANDING_HEAD + PREFILL_IDLE + SLOT_BYTES - 1;
    let s0 = Sample::scripted(
        scope.changes(),
        mk_sample(
            start,
            (committed_target + bank_bytes + below_free) as i64,
            Some(seismic::PressureLevel::Normal),
        ),
    );
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape)
        .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let ledger = ledgers.device().clone();
    let bank_shape = BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);
    let _records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    // Backed target weights + 420 bank slots, PLUS an outstanding UNBACKED
    // `head_upload_reserve` (including the 186 MB `DraftOutput` shortlist)
    // claimed on the ledger before physical backing faults into OS free RAM.
    let target_committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_target))
        .expect("target committed fits");
    ledger
        .change(|_| {
            target_committed
                .entry()
                .take(&target_committed.entry().change(), committed_target, seismic::memory::Wiring::Pageable)
        })
        .expect("target committed backed");
    let bank_entry = ledger.cached(CacheKind::Bank, bank_bytes).expect("420 bank slots fit");
    let head_reserve_with_shortlist = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, OUTSTANDING_HEAD))
        .expect("head reserve with shortlist claimed");

    let targets = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: BANK_AT,
        owed: 0,
        prefill_reserve: PREFILL_IDLE,
        device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];

    // Close the paging-harm step window after initial bank allocation (`grows == true`).
    let s_settle = mk_sample(start + Duration::from_millis(500), below_free as i64, Some(seismic::PressureLevel::Normal));
    ledgers.read_granted(&Sample::scripted(scope.changes(), s_settle), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });

    // 1. 1 byte BELOW the 394 MB threshold (with outstanding head + 186 MB
    //    shortlist unbacked on the ledger): all three single-owner entry points
    //    must refuse `420 -> 421`.
    let s1_host = mk_sample(start + Duration::from_secs(1), below_free as i64, Some(seismic::PressureLevel::Normal));
    ledgers.read_granted(&Sample::scripted(scope.changes(), s1_host.clone()), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est1 = ledger.estimate();
    assert_eq!(est1.live_uma_bank_headroom(&s1_host, PREFILL_IDLE, 0, 0), SLOT_BYTES - 1);
    assert_eq!(target_slots(est1.unwired_uma_import_room(PREFILL_IDLE, 0), &bank_shape, &charge), BANK_AT);
    assert_eq!(derive(&ledgers, &targets)[0].1, BANK_AT, "1 B below 394 MB must refuse 420 -> 421");

    // 2. Exact 394 MB threshold: all three single-owner entry points admit `420 -> 421`.
    let exact_free = base_floor + OUTSTANDING_HEAD + PREFILL_IDLE + SLOT_BYTES;
    let s2_host = mk_sample(start + Duration::from_secs(2), exact_free as i64, Some(seismic::PressureLevel::Normal));
    ledgers.read_granted(&Sample::scripted(scope.changes(), s2_host.clone()), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est2 = ledger.estimate();
    assert_eq!(est2.live_uma_bank_headroom(&s2_host, PREFILL_IDLE, 0, 0), SLOT_BYTES);
    assert_eq!(target_slots(est2.unwired_uma_import_room(PREFILL_IDLE, 0), &bank_shape, &charge), BANK_AT + 1);
    assert_eq!(derive(&ledgers, &targets)[0].1, BANK_AT + 1, "exact 394 MB must admit 420 -> 421");

    // 3. Releasing the 186 MB shortlist from the unbacked commitment turns the
    //    `below_free` sample into an admitted `420 -> 421` grow.
    drop(head_reserve_with_shortlist);
    let head_reserve_no_shortlist = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, HEAD_BASE_BYTES))
        .expect("head reserve without shortlist claimed");
    let s3_host = mk_sample(start + Duration::from_secs(3), below_free as i64, Some(seismic::PressureLevel::Normal));
    ledgers.read_granted(&Sample::scripted(scope.changes(), s3_host.clone()), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est3 = ledger.estimate();
    assert_eq!(
        est3.live_uma_bank_headroom(&s3_host, PREFILL_IDLE, 0, 0),
        SLOT_BYTES - 1 + SHORTLIST_BYTES - est3.guarantee()
    );
    assert_eq!(derive(&ledgers, &targets)[0].1, BANK_AT + 1, "eliding 186 MB shortlist frees room for 420 -> 421");

    // 4. GraphSlots yield-to-bank: when `GraphSlots` has lower value than `Bank`
    //    (`graph_slots_yield_to_bank() == true`), retained `GraphSlots` backing
    //    must NOT be credited against `PREFILL_IDLE` (cannot be counted as both
    //    reclaimable and retained).
    drop(head_reserve_no_shortlist);
    let graph_slots = ledger.cached(CacheKind::GraphSlots, PREFILL_IDLE).expect("graph slots fit");
    bank_entry.value(Value::per_byte(2.0, NonZeroU64::new(1).unwrap()));
    graph_slots.value(Value::per_byte(1.0, NonZeroU64::new(1).unwrap()));
    let after_gs_free = base_floor + SLOT_BYTES;
    for step in 4..=5 {
        let sh = mk_sample(start + Duration::from_secs(step), after_gs_free as i64, Some(seismic::PressureLevel::Normal));
        ledgers.read_granted(&Sample::scripted(scope.changes(), sh), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    }
    let est_yield = ledger.estimate();
    assert!(est_yield.graph_slots_yield_to_bank(), "lower-value GraphSlots must yield to Bank");
    let s_yield_host = mk_sample(start + Duration::from_secs(5), after_gs_free as i64, Some(seismic::PressureLevel::Normal));
    assert_eq!(
        est_yield.live_uma_bank_headroom(&s_yield_host, PREFILL_IDLE, 0, 0),
        0,
        "yielding GraphSlots must not be credited against PREFILL_IDLE"
    );
    assert_eq!(derive(&ledgers, &targets)[0].1, BANK_AT, "yielding GraphSlots must prevent 420 -> 421");

    // 5. Instantaneous `PressureLevel::Critical` with abundant free RAM does NOT
    //    collapse unwired UMA admissible capacity to 0 (sustained stalls are
    //    confirmed in `experts::bank::resize`), whereas live anonymous swap growth
    //    (`evicted_anon`) deducts byte-for-byte so swap-out never fabricates
    //    phantom free headroom.
    drop(graph_slots);
    let abundant_free = base_floor + PREFILL_IDLE + 4 * SLOT_BYTES;
    let s_crit_host = mk_sample(start + Duration::from_secs(6), abundant_free as i64, Some(seismic::PressureLevel::Critical));
    ledgers.read_granted(&Sample::scripted(scope.changes(), s_crit_host.clone()), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est_crit = ledger.estimate();
    let expected_abundant = 4 * SLOT_BYTES - est_crit.guarantee();
    assert_eq!(
        est_crit.live_uma_bank_headroom(&s_crit_host, PREFILL_IDLE, 0, 0),
        expected_abundant,
        "instantaneous Critical tick must not collapse abundant unwired UMA capacity to 0"
    );
    assert!(
        target_slots(est_crit.unwired_uma_import_room(PREFILL_IDLE, 0), &bank_shape, &charge) > BANK_AT,
        "instantaneous Critical tick must not zero unwired UMA import capacity"
    );
    assert!(
        derive(&ledgers, &targets)[0].1 > BANK_AT,
        "instantaneous Critical tick with abundant supply must not zero derive capacity"
    );
    let mut s_swapped = s_crit_host.clone();
    s_swapped.evicted_anon = 4 * SLOT_BYTES;
    assert_eq!(
        est_crit.live_uma_bank_headroom(&s_swapped, PREFILL_IDLE, 0, 0),
        0,
        "live anonymous swap growth (newly_evicted) must cancel phantom free headroom"
    );

    drop(bank_entry);
    drop(target_committed);
}

/// Discriminator for the `served::grow` -> `uma_bank_guard` -> settle sequence
/// on an unwired unified host store:
/// - with exact 1-block room free, `derive` admits `420 -> 421`;
/// - after `served::grow` reserves the unbacked 1-block growth claim on the
///   ledger, `live_uma_bank_headroom` credits ONLY THIS growth's own unbacked
///   claim (`self_reserved_unbacked`) so the guard does not self-refuse;
/// - any competing unrelated unbacked claim on the ledger is still deducted
///   and refuses the growth.
#[test]
fn unwired_uma_guard_credits_own_claim_without_hiding_competing_unbacked() {
    use crate::memory::ledger::{
        CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample,
    };
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1024 * 1024;
    const TOTAL: u64 = 128_000 * MB;
    const POOL_BLOCK: u64 = 394 * MB;
    const SLOT_BYTES: u64 = 394 * MB;
    const AVG_SLOT_BYTES: u64 = 270 * MB;
    const PREFILL_IDLE: u64 = 2_160 * MB;
    const BANK_AT: u64 = 420;
    const FLOOR_SLOTS: u64 = 12;
    const CEILING_SLOTS: u64 = 512;
    const RECLAIM_BAND: u64 = 128 * MB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let mk_sample = |at: Instant, free_beyond_target: i64| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let charge = |slots: u64| {
        if slots <= BANK_AT {
            slots * AVG_SLOT_BYTES
        } else {
            BANK_AT * AVG_SLOT_BYTES + (slots - BANK_AT) * SLOT_BYTES
        }
    };
    let bank_bytes = charge(BANK_AT) - charge(FLOOR_SLOTS);
    let committed_target = 5_000 * MB;
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let probe = mk_sample(start, 0);
    let expected_reserve = crate::memory::supply::unified_gpu_bank_reserve(probe.reclaim_band, probe.page_bytes, TOTAL);
    let base_floor = expected_reserve + POOL_BLOCK;
    let one_block_free = base_floor + PREFILL_IDLE + SLOT_BYTES;

    let s0 = Sample::scripted(scope.changes(), mk_sample(start, (committed_target + bank_bytes + one_block_free) as i64));
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape)
        .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let ledger = ledgers.device().clone();
    let bank_shape = BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);
    let _records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    let target_committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_target))
        .expect("target committed fits");
    ledger
        .change(|_| {
            target_committed
                .entry()
                .take(&target_committed.entry().change(), committed_target, seismic::memory::Wiring::Pageable)
        })
        .expect("target committed backed");
    let bank_entry = ledger.cached(CacheKind::Bank, bank_bytes).expect("420 bank slots fit");

    let targets = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: BANK_AT,
        owed: 0,
        prefill_reserve: PREFILL_IDLE,
        device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];

    for step in 1..=2 {
        let sh = mk_sample(start + Duration::from_secs(step), one_block_free as i64);
        ledgers.read_granted(&Sample::scripted(scope.changes(), sh), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    }
    assert_eq!(derive(&ledgers, &targets)[0].1, BANK_AT + 1, "exact 1 block free admits 420 -> 421");

    // `served::grow` reserves the unbacked 1-block growth claim before backing begins.
    let growth_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, SLOT_BYTES))
        .expect("served::grow reserves 1-block growth claim");
    let s_guard = mk_sample(start + Duration::from_secs(2), one_block_free as i64);
    let est_claimed = ledger.estimate();
    assert_eq!(
        est_claimed.live_uma_bank_headroom(&s_guard, PREFILL_IDLE, 0, SLOT_BYTES),
        SLOT_BYTES,
        "guard must credit THIS growth's own unbacked claim and admit the 1 free block"
    );
    assert_eq!(
        est_claimed.live_uma_bank_headroom(&s_guard, PREFILL_IDLE, 0, 0),
        0,
        "without self_reserved_unbacked credit, the same unbacked claim is deducted"
    );

    // Competing unrelated unbacked claim (1 MB): guard must still deduct it.
    let competing_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, MB))
        .expect("competing unrelated unbacked claim fits");
    let est_competing = ledger.estimate();
    assert_eq!(
        est_competing.live_uma_bank_headroom(&s_guard, PREFILL_IDLE, 0, SLOT_BYTES),
        SLOT_BYTES - MB,
        "guard must still deduct competing unrelated unbacked claims while crediting its own claim"
    );
    drop(competing_claim);
    drop(growth_claim);
    drop(bank_entry);
    drop(target_committed);
}

/// Discriminator for `cap_room` under a binding pressure `cap` with abundant
/// physical supply and a required `PREFILL_IDLE` next-pass reserve: `cap_room`
/// must subtract `unallocated_prefill` (and `remaining_non_bank_load`) just
/// like `grant_room`.
#[test]
fn unwired_uma_binding_cap_reserves_unallocated_prefill_under_abundant_supply() {
    use crate::memory::ledger::{
        CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample,
    };
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1024 * 1024;
    const TOTAL: u64 = 128_000 * MB;
    const POOL_BLOCK: u64 = 394 * MB;
    const SLOT_BYTES: u64 = 394 * MB;
    const AVG_SLOT_BYTES: u64 = 270 * MB;
    const PREFILL_IDLE: u64 = 2_160 * MB;
    const BANK_AT: u64 = 420;
    const FLOOR_SLOTS: u64 = 12;
    const CEILING_SLOTS: u64 = 512;
    const RECLAIM_BAND: u64 = 128 * MB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let mk_sample = |at: Instant, free_beyond_target: i64, pressure: Option<seismic::PressureLevel>| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let charge = |slots: u64| {
        if slots <= BANK_AT {
            slots * AVG_SLOT_BYTES
        } else {
            BANK_AT * AVG_SLOT_BYTES + (slots - BANK_AT) * SLOT_BYTES
        }
    };
    let bank_bytes = charge(BANK_AT) - charge(FLOOR_SLOTS);
    let committed_target = 5_000 * MB;
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let probe = mk_sample(start, 0, Some(seismic::PressureLevel::Normal));
    let expected_reserve = crate::memory::supply::unified_gpu_bank_reserve(probe.reclaim_band, probe.page_bytes, TOTAL);
    let base_floor = expected_reserve + POOL_BLOCK;
    let temp_drafter_a_bytes = 2 * SLOT_BYTES;
    let temp_drafter_b_bytes = base_floor + PREFILL_IDLE + 2 * SLOT_BYTES;
    let temp_cache_bytes = temp_drafter_a_bytes + temp_drafter_b_bytes;

    let scarce_free = RECLAIM_BAND;
    let s0 = Sample::scripted(
        scope.changes(),
        mk_sample(
            start,
            (committed_target + bank_bytes + temp_cache_bytes + scarce_free) as i64,
            Some(seismic::PressureLevel::Normal),
        ),
    );
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape)
        .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let ledger = ledgers.device().clone();
    let bank_shape = BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);
    let _records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    let target_committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_target))
        .expect("target committed fits");
    ledger
        .change(|_| {
            target_committed
                .entry()
                .take(&target_committed.entry().change(), committed_target, seismic::memory::Wiring::Pageable)
        })
        .expect("target committed backed");
    let bank_entry = ledger.cached(CacheKind::Bank, bank_bytes).expect("420 bank slots fit");
    let temp_drafter_a = ledger.cached(CacheKind::Drafter, temp_drafter_a_bytes).expect("temp drafter a fits");
    let temp_drafter_b = ledger.cached(CacheKind::Drafter, temp_drafter_b_bytes).expect("temp drafter b fits");

    // Latch and tighten binding `cap` under real scarcity (`free <= scarcity_threshold`)
    // with `PressureLevel::Warn` until `cap - allocated_after <= 2 * SLOT_BYTES`,
    // then drop both temporary entries (own release never self-lifts `cap`).
    let allocated_after = committed_target + bank_bytes;
    let mut tick = 1u64;
    let latched_cap = loop {
        let s_warn = mk_sample(start + Duration::from_secs(tick), scarce_free as i64, Some(seismic::PressureLevel::Warn));
        ledger.pressure_event();
        ledgers.read_granted(&Sample::scripted(scope.changes(), s_warn), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
        tick += 1;
        if let Some(cap) = ledger.estimate().cap() {
            if cap.saturating_sub(allocated_after) <= 2 * SLOT_BYTES {
                break cap;
            }
        }
        assert!(tick <= 32, "pressure under scarcity must tighten binding cap within 2 * SLOT_BYTES");
    };
    drop(temp_drafter_a);
    drop(temp_drafter_b);

    let post_release_free = scarce_free + temp_cache_bytes;
    for offset in 0..2u64 {
        let sh = mk_sample(start + Duration::from_secs(tick + offset), post_release_free as i64, Some(seismic::PressureLevel::Normal));
        ledgers.read_granted(&Sample::scripted(scope.changes(), sh), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    }
    let targets = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: BANK_AT,
        owed: 0,
        prefill_reserve: 0,
            device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];
    let est_cap = ledger.estimate();
    assert_eq!(est_cap.cap(), Some(latched_cap), "own release must keep binding cap latched");
    let s_cap = mk_sample(start + Duration::from_secs(tick + 1), post_release_free as i64, Some(seismic::PressureLevel::Normal));
    let cap_margin = latched_cap.saturating_sub(est_cap.allocated());
    assert!(
        cap_margin >= SLOT_BYTES,
        "precondition: cap - allocated ({cap_margin}) must fit 1 block without prefill_reserve"
    );
    // Pick a required next-pass reserve that leaves `SLOT_BYTES - 1` under
    // `latched_cap` while physical `post_release_free` still has abundant room
    // (`>= SLOT_BYTES`) beyond `base_floor + required_prefill`.
    let required_prefill = cap_margin - (SLOT_BYTES - 1);
    assert!(
        post_release_free >= base_floor + required_prefill + SLOT_BYTES,
        "precondition: physical supply ({post_release_free}) must exceed base_floor + required_prefill + SLOT_BYTES"
    );
    let targets_with_prefill = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: BANK_AT,
        owed: 0,
        prefill_reserve: required_prefill,
        device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(
        est_cap.live_uma_bank_headroom(&s_cap, required_prefill, 0, 0),
        SLOT_BYTES - 1,
        "binding cap must subtract unallocated_prefill even with abundant physical supply"
    );
    assert_eq!(
        target_slots(est_cap.unwired_uma_import_room(required_prefill, 0), &bank_shape, &charge),
        BANK_AT,
        "import room must respect binding cap minus unallocated_prefill"
    );
    assert_eq!(
        derive(&ledgers, &targets_with_prefill)[0].1,
        BANK_AT,
        "derive must respect binding cap minus unallocated_prefill"
    );
    assert_eq!(
        derive(&ledgers, &targets)[0].1,
        BANK_AT + 1,
        "without required_prefill, the same binding cap admits 420 -> 421"
    );

    drop(bank_entry);
    drop(target_committed);
}

/// Discriminator for `Estimate::unwired_uma_settlement_room`:
/// - a nonempty `PoolClass::Records` spare block at zero incremental headroom
///   is counted ONCE (already in `self.cache()` via `State::count(Holding::Pool(_))`,
///   never double-counted with `bank_spare`);
/// - a transient `PressureLevel::Critical` tick with abundant `immediate_supply`
///   does not zero out admissible capacity (neither settlement room nor live
///   headroom); sustained stalls are confirmed separately in `resize.rs`.
#[test]
fn unwired_uma_settlement_room_counts_records_spare_once_and_survives_critical_tick() {
    use crate::memory::ledger::{
        DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample,
    };
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1024 * 1024;
    const TOTAL: u64 = 128_000 * MIB;
    const SPARE_BLOCK: u64 = 2 * MIB;
    const RECLAIM_BAND: u64 = 128 * MIB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let mk_sample = |at: Instant, free_beyond_target: i64, pressure: Option<seismic::PressureLevel>| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let probe = mk_sample(start, 0, Some(seismic::PressureLevel::Normal));
    let expected_reserve = crate::memory::supply::unified_gpu_bank_reserve(probe.reclaim_band, probe.page_bytes, TOTAL);
    let base_floor = expected_reserve + SPARE_BLOCK;

    let s0 = Sample::scripted(
        scope.changes(),
        mk_sample(start, (SPARE_BLOCK + base_floor) as i64, Some(seismic::PressureLevel::Normal)),
    );
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape)
        .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let ledger = ledgers.device().clone();
    let pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SPARE_BLOCK).unwrap());
    // Back one 2 MiB Records block directly via the pool's entry so it sits
    // spare in `PoolClass::Records` (`bank_spare == SPARE_BLOCK` and already
    // counted in `self.cache()`).
    ledger
        .change(|_| {
            pool.blocks
                .take(&pool.blocks.change(), SPARE_BLOCK, seismic::memory::Wiring::Pageable)
        })
        .expect("2 MiB records spare block backed");

    // Zero incremental headroom (`free == base_floor`): settlement room must
    // equal `SPARE_BLOCK` (2 MiB), never `2 * SPARE_BLOCK` (4 MiB).
    let s_zero = mk_sample(start + Duration::from_secs(1), base_floor as i64, Some(seismic::PressureLevel::Normal));
    ledgers.read_granted(&Sample::scripted(scope.changes(), s_zero), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est_zero = ledger.estimate();
    assert_eq!(est_zero.cache(), SPARE_BLOCK, "Records spare block is already in self.cache()");
    assert_eq!(
        est_zero.unwired_uma_settlement_room(),
        SPARE_BLOCK,
        "unwired_uma_settlement_room must count Records spare block once, not twice"
    );

    // Transient `PressureLevel::Critical` tick with abundant free RAM (`base_floor + 1024 MiB`):
    // admissible capacity stays intact across both settlement room and live headroom
    // (sustained stalls are confirmed in the resize guard with zero allocation in flight).
    let abundant_extra = 1024 * MIB;
    let s_crit = mk_sample(
        start + Duration::from_secs(2),
        (base_floor + abundant_extra) as i64,
        Some(seismic::PressureLevel::Critical),
    );
    ledgers.read_granted(&Sample::scripted(scope.changes(), s_crit.clone()), DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
    let est_crit = ledger.estimate();
    assert_eq!(
        est_crit.unwired_uma_settlement_room(),
        SPARE_BLOCK + abundant_extra,
        "transient Critical tick must not zero out mandatory settlement room"
    );
    assert_eq!(est_crit.live_uma_bank_headroom(&s_crit, 0, 0, 0), abundant_extra);

    drop(pool);
}

/// Discriminator for `import_slots_with_demand` (`m5v857`) on unwired UMA with
/// nonzero table/layout/placed-allocation bytes across BOTH deferred
/// (`defer_bank_floor == true`) and preclaimed (`defer_bank_floor == false`)
/// bank floors, while retaining mandatory floor handling when room < floor.
#[test]
fn unwired_uma_import_slots_with_demand_prices_tables_and_layout_for_deferred_and_preclaimed_floors() {
    use crate::memory::ledger::{
        CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample,
    };
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1024 * 1024;
    const TOTAL: u64 = 128_000 * MIB;
    const POOL_BLOCK: u64 = 394 * MIB;
    const SLOT_BYTES: u64 = 394 * MIB;
    const FLOOR_SLOTS: u64 = 10;
    const CEILING_SLOTS: u64 = 434;
    const FLOOR_RECORDS: u64 = 2_500 * MIB;
    const TABLE_AND_LAYOUT: u64 = 420 * MIB;
    const SHARED_STAGE: u64 = 128 * MIB;
    const PREFILL_IDLE: u64 = 2_094 * MIB;
    const RECLAIM_BAND: u64 = 128 * MIB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let start = Instant::now();
    let mk_sample = |at: Instant, free_beyond_target: i64| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let probe = mk_sample(start, 0);
    let expected_reserve = crate::memory::supply::unified_gpu_bank_reserve(probe.reclaim_band, probe.page_bytes, TOTAL);
    let base_floor = expected_reserve + POOL_BLOCK;

    // 1. Deferred bank floor (`defer_bank_floor == true`): `delta(slots)` carries
    //    `FLOOR_RECORDS + TABLE_AND_LAYOUT + SHARED_STAGE + (slots - floor) * SLOT_BYTES`.
    let deferred_delta = |slots: u64| {
        Ok::<_, std::convert::Infallible>(
            FLOOR_RECORDS
                + TABLE_AND_LAYOUT
                + SHARED_STAGE
                + slots.saturating_sub(FLOOR_SLOTS) * SLOT_BYTES,
        )
    };
    let need_one_above_floor = FLOOR_RECORDS + TABLE_AND_LAYOUT + SHARED_STAGE + SLOT_BYTES;
    {
        let scope = Ledgers::new();
        let free_below = base_floor + PREFILL_IDLE + need_one_above_floor - 1;
        let s0 = Sample::scripted(scope.changes(), mk_sample(start, free_below as i64));
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
        let ledger = ledgers.device().clone();
        let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap());
        ledgers.read_granted(
            &Sample::scripted(scope.changes(), mk_sample(start + Duration::from_millis(500), free_below as i64)),
            DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 },
        );

        let est_below = ledger.estimate();
        assert_eq!(
            import_slots_in_estimate(&est_below, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, 0, &deferred_delta).unwrap(),
            FLOOR_SLOTS,
            "deferred floor: 1 B below (floor + tables/layout + stage + 1 slot) must stop at floor"
        );

        let free_exact = base_floor + PREFILL_IDLE + need_one_above_floor;
        let s1 = Sample::scripted(scope.changes(), mk_sample(start + Duration::from_secs(1), free_exact as i64));
        ledgers.read_granted(&s1, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
        let est_exact = ledger.estimate();
        assert_eq!(
            import_slots_in_estimate(&est_exact, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, 0, &deferred_delta).unwrap(),
            FLOOR_SLOTS + 1,
            "deferred floor: exact threshold must admit floor + 1"
        );

        // Unclaimed `remaining_non_bank_load` (e.g. planned head/vision weights
        // or unclaimed head upload peak) must reduce unwired-UMA imported slots
        // by the exact planned bytes so `loaded` preserves `prefill_idle_class_bytes`
        // and the OS reserve intact.
        assert_eq!(
            import_slots_in_estimate(&est_exact, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, 1, &deferred_delta).unwrap(),
            FLOOR_SLOTS,
            "remaining_non_bank_load=1 B must reduce admitted slots from floor+1 to floor"
        );

        // Mandatory floor retention when `room < floor_bytes`: still returns `FLOOR_SLOTS`.
        let free_tight = base_floor + PREFILL_IDLE + FLOOR_RECORDS / 2;
        let s2 = Sample::scripted(scope.changes(), mk_sample(start + Duration::from_secs(2), free_tight as i64));
        ledgers.read_granted(&s2, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
        let est_tight = ledger.estimate();
        assert_eq!(
            import_slots_in_estimate(&est_tight, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, 0, &deferred_delta).unwrap(),
            FLOOR_SLOTS,
            "deferred floor: room below floor_bytes must still retain mandatory floor"
        );
    }

    // 2. Preclaimed bank floor (`defer_bank_floor == false`): `FLOOR_RECORDS` is
    //    already held unbacked on `ledgers`, so `delta(slots)` carries only
    //    `TABLE_AND_LAYOUT + SHARED_STAGE + (slots - floor) * SLOT_BYTES`.
    let preclaimed_delta = |slots: u64| {
        Ok::<_, std::convert::Infallible>(
            TABLE_AND_LAYOUT + SHARED_STAGE + slots.saturating_sub(FLOOR_SLOTS) * SLOT_BYTES,
        )
    };
    {
        let scope = Ledgers::new();
        let free_below = base_floor + PREFILL_IDLE + need_one_above_floor - 1;
        let s0 = Sample::scripted(scope.changes(), mk_sample(start, free_below as i64));
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
        let ledger = ledgers.device().clone();
        let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap());
        let preclaimed_floor = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, FLOOR_RECORDS))
            .expect("preclaimed floor fits");
        ledgers.read_granted(
            &Sample::scripted(scope.changes(), mk_sample(start + Duration::from_millis(500), free_below as i64)),
            DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 },
        );

        let est_below = ledger.estimate();
        assert_eq!(
            import_slots_in_estimate(&est_below, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, 0, &preclaimed_delta).unwrap(),
            FLOOR_SLOTS,
            "preclaimed floor: 1 B below (tables/layout + stage + 1 slot) must stop at floor"
        );

        let free_exact = base_floor + PREFILL_IDLE + need_one_above_floor;
        let s1 = Sample::scripted(scope.changes(), mk_sample(start + Duration::from_secs(1), free_exact as i64));
        ledgers.read_granted(&s1, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
        let est_exact = ledger.estimate();
        assert_eq!(
            import_slots_in_estimate(&est_exact, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, 0, &preclaimed_delta).unwrap(),
            FLOOR_SLOTS + 1,
            "preclaimed floor: exact threshold must admit floor + 1"
        );
        drop(preclaimed_floor);
    }

    // 3. `mbyx78` search-endpoint discriminators:
    //    - Non-monotone drop at `whole` endpoint (`[100, 110, 98]` under `room = 105` -> returns `whole`);
    //    - Over-budget mandatory floor (`[110, 110, 120]` under `room = 105` -> returns `floor`, NOT `floor + 1`).
    {
        let scope = Ledgers::new();
        let room_target = 105 * MIB;
        let free_for_105 = base_floor + PREFILL_IDLE + room_target;
        let s0 = Sample::scripted(scope.changes(), mk_sample(start, free_for_105 as i64));
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&s0, DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 });
        let ledger = ledgers.device().clone();
        let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap());
        ledgers.read_granted(
            &Sample::scripted(scope.changes(), mk_sample(start + Duration::from_millis(500), free_for_105 as i64)),
            DeviceGrant::HostLimit { limit: TOTAL, dedicated: 0 },
        );
        let est = ledger.estimate();
        assert_eq!(est.unwired_uma_import_room(PREFILL_IDLE, 0), room_target);

        let whole_drop = |slots: u64| -> Result<u64, std::convert::Infallible> {
            Ok(match slots {
                10 => 100 * MIB,
                11 => 110 * MIB,
                12 => 98 * MIB,
                _ => unreachable!(),
            })
        };
        assert_eq!(
            import_slots_in_estimate(&est, (10, 12), PREFILL_IDLE, 0, &whole_drop).unwrap(),
            12,
            "non-monotone whole endpoint [100, 110, 98] under room=105 must select whole (12)"
        );

        let over_budget_floor = |slots: u64| -> Result<u64, std::convert::Infallible> {
            Ok(match slots {
                10 => 110 * MIB,
                11 => 110 * MIB,
                12 => 120 * MIB,
                _ => unreachable!(),
            })
        };
        assert_eq!(
            import_slots_in_estimate(&est, (10, 12), PREFILL_IDLE, 0, &over_budget_floor).unwrap(),
            10,
            "over-budget floor [110, 110, 120] under room=105 must stop at mandatory floor (10), not 11"
        );
    }
}

/// On non-unwired stores (discrete VRAM `DeviceGrant::Own` and wired unified
/// `DeviceGrant::Wired`), elastic bank slots yield synchronously at prefill
/// admission and regrow into freed `IdleClass` memory during decode:
/// - `import_slots_in_estimate` must NOT withhold `prefill_idle_class_bytes`,
///   while continuing to charge `remaining_non_bank_load`.
/// - `derive` must regrow into freed `IdleClass` headroom even when free room
///   is below `prefill_idle_class_bytes`, matching `Estimate::bank_growth_room`
///   on the exact same ledger snapshot.
#[test]
fn discrete_and_wired_stores_do_not_withhold_prefill_idle_class_and_match_bank_growth_room() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample, Value};
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MB: u64 = 1_000_000;
    const SLOT_BYTES: u64 = 96 * MB;
    const POOL_BLOCK: u64 = 96 * MB;
    const PREFILL_IDLE: u64 = 1_802 * MB;
    const REMAINING_LOAD: u64 = 250 * MB;
    const FLOOR_SLOTS: u64 = 10;
    const BANK_AT: u64 = 66;
    const CEILING_SLOTS: u64 = 100;
    const COMMITTED_BYTES: u64 = 4_000 * MB;
    // Strictly below `PREFILL_IDLE` (1,802 MB), reproducing post-prefill decode
    // headroom on 12 GB discrete CUDA after `IdleClass` release.
    const FREE_AFTER_RELEASE: u64 = 1_400 * MB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let start = Instant::now();
    let charge = |slots: u64| slots * SLOT_BYTES;
    let charge_ok = |slots: u64| Ok::<_, std::convert::Infallible>(charge(slots));
    let bank_bytes = charge(BANK_AT) - charge(FLOOR_SLOTS);
    let total_used = COMMITTED_BYTES + bank_bytes;
    let bank_shape = BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);

    let mk_host = |at: Instant, free: u64, wired: Option<seismic::WiredFigures>| seismic::HostSample {
        at,
        page_bytes: 4_096,
        total: 36_000 * MB,
        supply: seismic::Supply { free_beyond_target: free as i64, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 64 * MB,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: None,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let wired_at = |at: Instant, wire_count: u64| {
        Some(seismic::WiredFigures { limit: seismic::WiredLimit::OsDefault, wire_count, at })
    };

    // For `DeviceGrant::Own`, `free` is reported directly beyond all live
    // device memory (`total_used`). For `DeviceGrant::Wired`, host RAM has
    // ample free space (`25 GB`) so the Metal `working_set` (`total_used +
    // FREE_AFTER_RELEASE`) is the binding ceiling; `ledger.cached` does not
    // call `take`, so `visible_allocated == COMMITTED_BYTES` and live `left`
    // is `working_set - COMMITTED_BYTES` (`bank_bytes + FREE_AFTER_RELEASE`).
    // In both cases, free headroom above `COMMITTED_BYTES + bank_bytes` is
    // `<= FREE_AFTER_RELEASE < PREFILL_IDLE`.
    const HOST_FREE_WIRED: u64 = 25_000 * MB;
    let cases: [(&str, bool, DeviceGrant, DeviceGrant, u64, u64, Option<seismic::WiredFigures>, Option<seismic::WiredFigures>); 2] = [
        (
            "discrete DeviceGrant::Own",
            true,
            DeviceGrant::Own { capacity: total_used + FREE_AFTER_RELEASE, free: total_used + FREE_AFTER_RELEASE, cache_reserve: 0, reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed },
            DeviceGrant::Own { capacity: total_used + FREE_AFTER_RELEASE, free: FREE_AFTER_RELEASE, cache_reserve: 0, reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed },
            total_used + FREE_AFTER_RELEASE,
            FREE_AFTER_RELEASE,
            None,
            None,
        ),
        (
            "wired DeviceGrant::Wired",
            false,
            DeviceGrant::Wired { working_set: total_used + FREE_AFTER_RELEASE, left: Some(total_used + FREE_AFTER_RELEASE) },
            DeviceGrant::Wired { working_set: total_used + FREE_AFTER_RELEASE, left: Some(bank_bytes + FREE_AFTER_RELEASE) },
            HOST_FREE_WIRED,
            HOST_FREE_WIRED - COMMITTED_BYTES,
            wired_at(start, 0),
            wired_at(start + Duration::from_secs(1), COMMITTED_BYTES),
        ),
    ];

    for (label, is_discrete, import_grant, decode_grant, s0_free, s1_free, s0_wired, s1_wired) in cases {
        let scope = Ledgers::new();
        let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
        let s0 = Sample::scripted(scope.changes(), mk_host(start, s0_free, s0_wired));
        let unread = if is_discrete {
            DeviceLedgers::discrete_in(&scope, shape)
        } else {
            DeviceLedgers::unified_in(&scope, shape)
        };
        let (ledgers, _) = unread.read_granted(&s0, import_grant);
        let ledger = ledgers.device().clone();
        let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap());

        let committed = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED_BYTES))
            .expect("committed fits");
        let wiring = if is_discrete {
            seismic::memory::Wiring::Pageable
        } else {
            seismic::memory::Wiring::Wired
        };
        ledger
            .change(|_| committed.entry().take(&committed.entry().change(), COMMITTED_BYTES, wiring))
            .expect("committed allocated");

        let est_import = ledger.estimate();
        assert!(!est_import.is_unwired_unified_host(), "{label}: must take non-unwired branch");

        // 1. Import: `prefill_idle_class_bytes` is NOT withheld, while
        //    `remaining_non_bank_load` remains charged.
        let with_prefill = import_slots_in_estimate(&est_import, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, 0, &charge_ok).unwrap();
        let without_prefill = import_slots_in_estimate(&est_import, (FLOOR_SLOTS, CEILING_SLOTS), 0, 0, &charge_ok).unwrap();
        let with_remaining =
            import_slots_in_estimate(&est_import, (FLOOR_SLOTS, CEILING_SLOTS), PREFILL_IDLE, REMAINING_LOAD, &charge_ok).unwrap();
        assert_eq!(with_prefill, without_prefill, "{label}: import must not withhold prefill_idle_class_bytes");
        assert!(with_prefill > BANK_AT, "{label}: import should admit slots beyond BANK_AT ({with_prefill})");
        assert!(
            with_remaining < with_prefill,
            "{label}: import must still charge remaining_non_bank_load ({with_remaining} < {with_prefill})"
        );

        // 2. Decode: hold `BANK_AT` slots with `FREE_AFTER_RELEASE < PREFILL_IDLE`
        //    and `GraphSlots` yielding to `Bank`; `derive` must regrow and match
        //    `Estimate::bank_growth_room` from the exact same ledger snapshot.
        let bank_entry = ledger.cached(CacheKind::Bank, bank_bytes).expect("bank fits");
        let gs_entry = ledger.cached(CacheKind::GraphSlots, 0).expect("graph slots fits");
        bank_entry.value(Value::recompute(10.0, 1, NonZeroU64::new(bank_bytes).unwrap()));
        gs_entry.value(Value::NONE);

        let s1 = Sample::scripted(scope.changes(), mk_host(start + Duration::from_secs(1), s1_free, s1_wired));
        ledgers.read_granted(&s1, decode_grant);
        // One settled follow-up reading closes the initial allocation's growth
        // step window (`Boundary::admits_growth() == true`) on paged stores.
        let s2_wired = s1_wired.map(|w| seismic::WiredFigures { at: start + Duration::from_secs(2), ..w });
        let s2 = Sample::scripted(scope.changes(), mk_host(start + Duration::from_secs(2), s1_free, s2_wired));
        ledgers.read_granted(&s2, decode_grant);
        let est_decode = ledger.estimate();
        assert!(est_decode.graph_slots_yield_to_bank(), "{label}: GraphSlots should yield to Bank during decode");

        let targets = [HoldingTarget {
            holding: BankHolding::Experts,
            tier: BankTier::Bank,
            at: BANK_AT,
            owed: 0,
            prefill_reserve: PREFILL_IDLE,
        device_headroom: None,
            shape: bank_shape,
            charge: Box::new(charge),
        }];
        let derived = derive(&ledgers, &targets)[0].1;
        let from_growth_room = slots_within(
            est_decode.bank_growth_room(0, false, PREFILL_IDLE),
            (BANK_AT, CEILING_SLOTS),
            &charge_ok,
        )
        .unwrap();
        assert!(
            derived > BANK_AT,
            "{label}: decode derive must regrow into freed IdleClass room even when free ({FREE_AFTER_RELEASE}) < prefill_reserve ({PREFILL_IDLE})"
        );
        assert_eq!(
            derived, from_growth_room,
            "{label}: derive ({derived}) and Estimate::bank_growth_room ({from_growth_room}) must agree on the same snapshot"
        );

        drop(gs_entry);
        drop(bank_entry);
        drop(committed);
    }
}

/// Regression test for BUG-045 (Windows WDDM stuck at 100% GPU):
/// - A 24 GiB discrete WDDM GPU loads a model at 100% GPU (`20.0 GiB` held <=
///   `23.0 GiB` `WddmLocal::safe_occupancy`).
/// - Desktop apps / KV context press into the WDDM safety band, leaving
///   `free = 512 MiB` (`budget = 20.5 GiB > held = 20.0 GiB`).
/// - Because `held (20.0 GiB) > bank_budget (19.5 GiB)`, `derived::derive()`
///   must shrink cleanly down to `bank_budget()` BEFORE WDDM evicts VRAM into
///   shared system memory, instead of computing `external_over = held - budget = 0`
///   and staying stuck at 100% GPU forever.
/// - After shrinking to `bank_budget()`, repeated sub-block jitter and
///   recurring external pulses must NOT oscillate slots.
/// - Yielding non-bank cache (`GraphSlots` with lower value than `Bank`) must
///   neither trigger false bank shrink nor block bank growth into its room.
#[test]
fn discrete_pressure_bank_shrinks_against_bank_budget_without_oscillation() {
    use crate::memory::ledger::{
        CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample, Value,
    };
    use crate::memory::supply::{wddm_local_cache_reserve, DiscreteCacheReservePolicy};
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const VRAM: u64 = 24 * GIB;
    const COMMITTED: u64 = 5 * GIB;
    const SLOT_BYTES: u64 = 256 * MIB;
    const POOL_BLOCK: u64 = 256 * MIB;
    const FLOOR_SLOTS: u64 = 4;
    const CEILING_SLOTS: u64 = 64; // 64 * 256 MiB = 16 GiB total bank -> 4*256M floor + 60*256M = 15 GiB cache -> 20 GiB held

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let host_at = |at: Instant| seismic::HostSample {
        at,
        page_bytes: 4_096,
        total: 64 * GIB,
        supply: seismic::Supply { free_beyond_target: (32 * GIB) as i64, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 0,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let grant_with_free = |free: u64| DeviceGrant::Own {
        capacity: VRAM,
        free,
        cache_reserve: wddm_local_cache_reserve(VRAM),
        reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
    };

    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
        .read_granted(&Sample::scripted(scope.changes(), host_at(start)), grant_with_free(VRAM));
    let ledger = ledgers.device().clone();
    let records_pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(POOL_BLOCK).unwrap()).blocks;

    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED))
        .expect("committed fits");
    ledger
        .change(|_| committed.entry().take(&committed.entry().change(), COMMITTED, seismic::memory::Wiring::Pageable))
        .expect("committed backed");
    let bank_above = (CEILING_SLOTS - FLOOR_SLOTS) * SLOT_BYTES; // 15 GiB
    let bank_entry = ledger.cached(CacheKind::Bank, bank_above).expect("100% GPU bank fits");
    let total_held = COMMITTED + bank_above; // 20 GiB <= 23 GiB solo WddmLocal safe_occupancy
    assert!(total_held <= DiscreteCacheReservePolicy::WddmLocal.safe_occupancy(VRAM, 0));

    let shape = BankShape::new(POOL_BLOCK, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);
    let target_for = |slots: u64| {
        let targets = [HoldingTarget {
            holding: BankHolding::Experts,
            tier: BankTier::Bank,
            at: slots,
            owed: 0,
            prefill_reserve: 0,
            device_headroom: None,
            shape,
            charge: Box::new(|s| s * SLOT_BYTES),
        }];
        derive(&ledgers, &targets)[0].1
    };

    // 1. Calm at 100% GPU with 2.8 GiB already used by desktop apps (`free = 1.2 GiB`,
    //    `budget = 21.2 GiB`, `bank_budget = 20.2 GiB >= held = 20.0 GiB`): stays at 64 slots.
    let baseline_external = 2 * GIB + 800 * MIB;
    let mut t = start + Duration::from_secs(1);
    ledgers.read_granted(
        &Sample::scripted(scope.changes(), host_at(t)),
        grant_with_free(VRAM - total_held - baseline_external),
    );
    assert_eq!(target_for(CEILING_SLOTS), CEILING_SLOTS);

    // 2. Desktop apps / DWM claim +700 MiB more (`external = 3.5 GiB`, `free = 512 MiB > 0`,
    //    `budget = 20.5 GiB > held = 20.0 GiB`), pushing `bank_budget = 20.5 GiB - 1.0 GiB =
    //    19.5 GiB < held = 20.0 GiB`! `derive()` MUST shrink cleanly down to `bank_budget()`
    //    instead of staying stuck at 100% GPU.
    let external = 3 * GIB + 512 * MIB;
    let live_free = VRAM - total_held - external; // 512 MiB
    t += Duration::from_secs(1);
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_at(t)), grant_with_free(live_free));
    let est = ledger.estimate();
    assert!(est.free() >= 512 * MIB, "budget still exceeds held by 512 MiB");
    assert!(est.held() < est.budget(), "held < budget reproduces BUG-045 precondition");
    assert!(est.held() > est.bank_budget(), "held exceeds safe discrete bank_budget");
    let shrunk_to = target_for(CEILING_SLOTS);
    assert!(
        shrunk_to < CEILING_SLOTS,
        "discrete bank must shrink when held exceeds bank_budget() even while held < budget() (got {shrunk_to})"
    );
    let expected_slots = target_slots(est.hold_room(), &shape, &|s| s * SLOT_BYTES);
    assert_eq!(shrunk_to, expected_slots);

    // 3. Apply the shrink and verify zero shrink/grow oscillation under
    //    sub-block jitter and recurring external pulses.
    let released_bytes = (CEILING_SLOTS - shrunk_to) * SLOT_BYTES;
    drop(bank_entry);
    ledger.change(|_| records_pool.freed(&records_pool.change(), bank_above, seismic::memory::Wiring::Pageable));
    let remaining_bank = (shrunk_to - FLOOR_SLOTS) * SLOT_BYTES;
    let bank_entry = ledger.cached(CacheKind::Bank, remaining_bank).expect("shrunk bank fits");
    let held_after = COMMITTED + remaining_bank;
    assert_eq!(total_held - held_after, released_bytes);

    let mut resizes = 0u64;
    for cycle in 0..8u32 {
        // Sub-block jitter (+128 MiB < 256 MiB block) and release back to baseline.
        let ext = if cycle % 2 == 0 { external + 128 * MIB } else { external };
        t += Duration::from_secs(1);
        ledgers.read_granted(&Sample::scripted(scope.changes(), host_at(t)), grant_with_free(VRAM - held_after - ext));
        let next = target_for(shrunk_to);
        if next != shrunk_to {
            resizes += 1;
        }
    }
    assert_eq!(resizes, 0, "settled discrete bank must not oscillate under sub-block jitter");

    // 4. Lower-value yielding `GraphSlots` that pushes raw `held > bank_budget`
    //    while `committed + bank <= bank_budget` must NOT falsely shrink `Bank`
    //    or block `Bank` from regrowing into the yielding `GraphSlots` once
    //    external VRAM frees up and the earlier spike's `peak_rise` decays.
    //    Advance past `peak_hold + peak_half_life` decay so `peak_rise` clears.
    for _ in 0..3 {
        t += Duration::from_secs(120);
        ledgers.read_granted(
            &Sample::scripted(scope.changes(), host_at(t)),
            grant_with_free(VRAM - held_after),
        );
    }
    let gs_bytes = 3 * GIB + 768 * MIB;
    let graph_slots = ledger.cached(CacheKind::GraphSlots, gs_bytes).expect("graph slots fit");
    bank_entry.value(Value::per_byte(10.0, NonZeroU64::new(1).unwrap()));
    graph_slots.value(Value::per_byte(1.0, NonZeroU64::new(1).unwrap()));
    t += Duration::from_secs(1);
    ledgers.read_granted(
        &Sample::scripted(scope.changes(), host_at(t)),
        grant_with_free(VRAM - held_after - gs_bytes),
    );
    let est_yield = ledger.estimate();
    assert!(est_yield.graph_slots_yield_to_bank());
    assert!(
        est_yield.held() > est_yield.bank_budget(),
        "test setup: raw held ({}) must exceed bank_budget ({}) because of yielding GraphSlots",
        est_yield.held(),
        est_yield.bank_budget(),
    );
    assert!(
        est_yield.held_non_yielding() <= est_yield.bank_budget(),
        "test setup: non-yielding holdings ({}) stay within bank_budget ({})",
        est_yield.held_non_yielding(),
        est_yield.bank_budget(),
    );
    let grown = target_for(shrunk_to);
    assert!(
        grown > shrunk_to,
        "yielding GraphSlots must not block discrete Bank growth into its reclaimed room (got {grown} vs {shrunk_to})"
    );

    drop(graph_slots);
    drop(bank_entry);
    drop(committed);
}

/// BUG-056 regression test: when a drafter head is temporarily parked in host
/// RAM, `derive_with_device_reserve` subtracts the parked drafter's device
/// footprint from device `grow_room` (leaving `hold_room` untouched) so the
/// elastic `Experts` bank does not blindly expand into the parked drafter's
/// VRAM, while still growing into any genuine surplus above the reserve and
/// never spuriously shrinking already-held slots.
#[test]
fn parked_drafter_device_reserve_blocks_blind_bank_growth_without_shrinking_held_slots() {
    use crate::memory::ledger::{CacheKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1024 * 1024;
    const TOTAL: u64 = 32_768 * MIB;
    const SLOT_BYTES: u64 = 1024 * MIB;
    const PARKED_DRAFTER: u64 = 3072 * MIB;
    const FLOOR_SLOTS: u64 = 2;
    const CEILING_SLOTS: u64 = 16;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let host_sample = |at: Instant| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply { free_beyond_target: (16_384 * MIB) as i64, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 128 * MIB,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: None,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let own_grant = |free: u64| DeviceGrant::Own {
        capacity: TOTAL,
        free,
        cache_reserve: 0,
        reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
    };

    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let s0 = Sample::scripted(scope.changes(), host_sample(start));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape).read_granted(&s0, own_grant(3300 * MIB));
    let _pool = ledgers
        .device()
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT_BYTES).unwrap());
    let bank_shape = BankShape::new(SLOT_BYTES, FLOOR_SLOTS, CEILING_SLOTS, CEILING_SLOTS);
    let charge = |slots: u64| slots * SLOT_BYTES;

    // 1. `free = 3300 MiB` (just enough to cover `PARKED_DRAFTER = 3072 MiB`
    //    plus 228 MiB slack): unreserved `derive` would expand `2 -> 5`,
    //    whereas `derive_with_device_reserve(..., PARKED_DRAFTER)` holds at 2.
    let at1 = start + Duration::from_secs(1);
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_sample(at1)), own_grant(3300 * MIB));
    let targets_at_floor = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: FLOOR_SLOTS,
        owed: 0,
        prefill_reserve: 0,
            device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];
    assert!(
        derive(&ledgers, &targets_at_floor)[0].1 > FLOOR_SLOTS,
        "sanity: without parked-drafter reserve, free VRAM would grow the bank"
    );
    assert_eq!(
        derive_with_device_reserve(&ledgers, &targets_at_floor, PARKED_DRAFTER)[0].1,
        FLOOR_SLOTS,
        "with parked-drafter reserve, bank must not blindly expand into parked drafter VRAM"
    );

    // 2. Genuine surplus beyond `PARKED_DRAFTER` (`free = 5200 MiB` ->
    //    `5200 - 3072 = 2128 MiB` -> 2 extra slots): bank still grows `2 -> 4`.
    let at2 = start + Duration::from_secs(2);
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_sample(at2)), own_grant(5200 * MIB));
    assert_eq!(
        derive_with_device_reserve(&ledgers, &targets_at_floor, PARKED_DRAFTER)[0].1,
        FLOOR_SLOTS + 2,
        "genuine surplus above parked-drafter reserve must still allow bank growth"
    );

    // 3. Existing slots above floor (`at = 4`, holding 2048 MiB of `CacheKind::Bank`)
    //    with `free = 500 MiB` must NOT spuriously shrink when reserve is set
    //    because `hold_room` is unaffected.
    let bank_cache = ledgers.device().cached(CacheKind::Bank, 2 * SLOT_BYTES).expect("bank cache fits");
    let at3 = start + Duration::from_secs(3);
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_sample(at3)), own_grant(500 * MIB));
    let targets_above_floor = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: FLOOR_SLOTS + 2,
        owed: 0,
        prefill_reserve: 0,
            device_headroom: None,
        shape: bank_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(
        derive_with_device_reserve(&ledgers, &targets_above_floor, PARKED_DRAFTER)[0].1,
        FLOOR_SLOTS + 2,
        "parked-drafter growth reserve must leave hold_room untouched and never spuriously shrink held slots"
    );
    drop(bank_cache);
}

/// Regression for issue #402: on a discrete GPU with a linked host tier,
/// `derive` must reserve unallocated `prefill_idle_host_bytes` against BOTH the
/// `HostRam` ledger (`pinned_grow_room`) and any separate driver-bounded
/// host-tier heap (`device_headroom.available`, e.g. Vulkan Heap 1 / WDDM
/// shared GPU memory), avoid double-subtracting once `CacheKind::GraphSlots`
/// physically holds the prompt-group host bytes, and shrink cleanly when
/// `device_headroom.excess` exceeds a host block (tightening Heap 1 budget).
#[test]
fn linked_host_tier_derive_reserves_prefill_host_headroom_and_shrinks_on_heap_excess() {
    use crate::memory::ledger::{CacheKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use seismic::HostTierHeadroom;
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const HOST_SLOT: u64 = 64 * MIB;
    const CEILING: u64 = 256;
    const PREFILL_HOST: u64 = 256 * MIB;

    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let scope = Ledgers::new();
    let start = Instant::now();
    let host_sample = |at: Instant| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: 32 * GIB,
        supply: seismic::Supply {
            free_beyond_target: (24 * GIB) as i64,
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 128 * MIB,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: Some(0) },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: None,
        psi_stall_us: None,
        lag,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let own_grant = DeviceGrant::Own {
        capacity: 4 * GIB,
        free: 2 * GIB,
        cache_reserve: 0,
        reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
    };
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let s0 = Sample::scripted(scope.changes(), host_sample(start));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape).read_granted(&s0, own_grant);
    let _host_pool = ledgers
        .host()
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(HOST_SLOT).unwrap());
    let at1 = start + Duration::from_secs(1);
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_sample(at1)), own_grant);

    // Hold 100 host slots (6.4 GiB) on the host ledger.
    let held_slots = 100u64;
    let host_bank = ledgers
        .host()
        .cached(CacheKind::Bank, held_slots * HOST_SLOT)
        .expect("host bank cache fits");
    let host_shape = BankShape::host(HOST_SLOT, CEILING, CEILING, 0);
    let charge = |slots: u64| slots * HOST_SLOT;

    // 1. Vulkan Heap 1 has 300 MiB available: without `prefill_reserve` that
    //    would grow 100 -> 104 (+256 MiB, leaving only 44 MiB on Heap 1). With
    //    `prefill_reserve = 256 MiB`, only 44 MiB (< 1 host slot) remains for
    //    growth so the host tier stays at 100 slots, preserving >= 256 MiB on
    //    Heap 1 for prompt-group opening!
    let targets_with_prefill = [HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: held_slots,
        owed: 0,
        prefill_reserve: PREFILL_HOST,
        device_headroom: Some(HostTierHeadroom {
            available: 300 * MIB,
            excess: 0,
        }),
        shape: host_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(
        derive(&ledgers, &targets_with_prefill)[0].1,
        held_slots,
        "host tier must not grow into unallocated prefill_idle_host_bytes on Vulkan Heap 1"
    );

    // 2. When Heap 1 has 400 MiB available beside 256 MiB prefill reserve,
    //    400 - 256 = 144 MiB admits +2 slots (100 -> 102), still leaving
    //    >= 272 MiB (>= 256 MiB) on Heap 1.
    let targets_with_surplus = [HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: held_slots,
        owed: 0,
        prefill_reserve: PREFILL_HOST,
        device_headroom: Some(HostTierHeadroom {
            available: 400 * MIB,
            excess: 0,
        }),
        shape: host_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(
        derive(&ledgers, &targets_with_surplus)[0].1,
        held_slots + 2,
        "surplus above prefill_idle_host_bytes must still allow host tier growth"
    );

    // 3. Once `CacheKind::GraphSlots` physically holds `PREFILL_HOST` on the
    //    host ledger:
    //    - while unvalued (yielding to bank), `unallocated_prefill` remains
    //      `PREFILL_HOST` so bank growth cannot evict GraphSlots and drain Heap 1;
    //    - once valued above Bank (`!graph_slots_yield_to_bank()`),
    //      `unallocated_prefill` drops to 0 so `device_headroom.available = 140 MiB`
    //      (which already reflects the warm GraphSlots blocks on Heap 1) is not
    //      double-subtracted.
    let gs = ledgers
        .host()
        .cached(CacheKind::GraphSlots, PREFILL_HOST)
        .expect("graph slots cache fits");
    let targets_warm_gs = [HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: held_slots,
        owed: 0,
        prefill_reserve: PREFILL_HOST,
        device_headroom: Some(HostTierHeadroom {
            available: 140 * MIB,
            excess: 0,
        }),
        shape: host_shape,
        charge: Box::new(charge),
    }];
    assert!(ledgers.host().estimate().graph_slots_yield_to_bank());
    assert_eq!(
        derive(&ledgers, &targets_warm_gs)[0].1,
        held_slots,
        "yielding GraphSlots must still withhold prefill_idle_host_bytes"
    );
    host_bank.value(crate::memory::ledger::Value::per_byte(1.0, NonZeroU64::new(1).unwrap()));
    gs.value(crate::memory::ledger::Value::per_byte(2.0, NonZeroU64::new(1).unwrap()));
    let at2 = start + Duration::from_secs(2);
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_sample(at2)), own_grant);
    let at3 = start + Duration::from_secs(3);
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_sample(at3)), own_grant);
    assert!(!ledgers.host().estimate().graph_slots_yield_to_bank());
    assert_eq!(
        derive(&ledgers, &targets_warm_gs)[0].1,
        held_slots + 2,
        "warm non-yielding GraphSlots must not double-subtract prefill_idle_host_bytes"
    );
    drop(gs);

    // 4. When external pressure tightens Vulkan Heap 1 below current usage +
    //    submit_reserve (`excess = 256 MiB >= HOST_SLOT`), `derive` shrinks
    //    the host tier cleanly by 4 slots (100 -> 96) instead of pinning it at
    //    `host`! Sub-block jitter (`excess = 32 MiB < HOST_SLOT`) does not thrash.
    let targets_jitter = [HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: held_slots,
        owed: 0,
        prefill_reserve: PREFILL_HOST,
        device_headroom: Some(HostTierHeadroom {
            available: 0,
            excess: 32 * MIB,
        }),
        shape: host_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(
        derive(&ledgers, &targets_jitter)[0].1,
        held_slots,
        "sub-block Heap 1 excess must not cause shrink thrashing"
    );
    let targets_tightened = [HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: held_slots,
        owed: 0,
        prefill_reserve: PREFILL_HOST,
        device_headroom: Some(HostTierHeadroom {
            available: 0,
            excess: 256 * MIB,
        }),
        shape: host_shape,
        charge: Box::new(charge),
    }];
    assert_eq!(
        derive(&ledgers, &targets_tightened)[0].1,
        held_slots - 4,
        "tightened Heap 1 budget (excess >= host_block) must shrink host tier"
    );
    drop(host_bank);
}

/// Multi-GPU sharded ranks (`P >= 2`) share one host RAM pool while running
/// parallel `begin_host_backing` loops. `shared_host_import_room` (backing
/// `clamped_host_slots_for_share`) partitions live `pinned_import_room()`
/// evenly across `shared_host_ranks` while withholding `extra_host_reserve`
/// (unbound lazy drafter/vision upload peak) and `(P - 1)` concurrent-peer
/// slot margins so `P` ranks never oversubscribe a Linux cgroup memory limit.
#[test]
fn shared_host_import_room_partitions_pinned_room_across_sharded_ranks() {
    use crate::memory::ledger::{Ledgers, LoadShape, PoolClass};
    use crate::memory::supply::Reading;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 240 * GIB;
    const RECLAIM_BAND: u64 = 128 * MIB;
    const HOST_SLOT: u64 = 1094 * MIB; // ~1.07 GiB per 63-layer Ergo streamed EP host slot
    const EXTRA_DRAFTER_RESERVE: u64 = 6_500 * MIB; // ~6.35 GiB DSpark BF16 upload peak

    let t0 = Instant::now();
    let sample = seismic::HostSample {
        at: t0,
        page_bytes: 4096,
        total: TOTAL,
        supply: seismic::Supply {
            free_beyond_target: (208 * GIB) as i64,
            clean_cache: 4 * GIB,
            cold_reclaimable: 0,
        },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at: t0, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
    let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(HOST_SLOT).unwrap());
    ledger.read(ledger.sampled(t0), Reading::host(&sample));
    let est = ledger.estimate();

    let host_shape = BankShape::new(HOST_SLOT, 0, 52, 52);
    let host_charge = |slots: u64| slots * HOST_SLOT;

    // Single rank gets the full pinned room (uncapped at ceiling 52).
    let single_room = shared_host_import_room(&est, 0, HOST_SLOT, 1, 0);
    assert_eq!(single_room, est.pinned_import_room());
    assert_eq!(target_slots(single_room, &host_shape, &host_charge), 52);

    // 4 sharded ranks share pinned_import_room() minus DSpark upload peak and 3 concurrent peer slots.
    let per_rank_room = shared_host_import_room(&est, 0, HOST_SLOT, 4, EXTRA_DRAFTER_RESERVE);
    let per_rank_slots = target_slots(per_rank_room, &host_shape, &host_charge);
    assert!(
        per_rank_slots > 0 && per_rank_slots < 52,
        "4-rank share must clamp below unpartitioned 52-slot ceiling (got {per_rank_slots})"
    );
    let total_4_ranks = 4 * per_rank_slots * HOST_SLOT;
    assert!(
        total_4_ranks + EXTRA_DRAFTER_RESERVE + 3 * HOST_SLOT <= est.pinned_import_room(),
        "4 ranks ({total_4_ranks}) + drafter reserve ({EXTRA_DRAFTER_RESERVE}) + peer margin must fit within pinned_import_room ({})",
        est.pinned_import_room()
    );
    // And adding 1 extra slot per rank would breach that budget.
    assert!(
        4 * (per_rank_slots + 1) * HOST_SLOT + EXTRA_DRAFTER_RESERVE + 3 * HOST_SLOT > est.pinned_import_room(),
        "clamping should pack as tightly as safely possible"
    );
}

/// Regression for #383 / #532: when `Boundary::admits_growth()` is false (e.g.
/// an open 1 s macOS `host_statistics64` growth step window), `Experts` must
/// never steal `CacheKind::Table` bytes from the shared `gate_growth` pool to
/// ratchet forward while growth is gated.
#[test]
fn gated_growth_never_lets_experts_steal_table_cache() {
    use crate::memory::ledger::{
        CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample,
    };
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 32 * GIB;
    const WIRED_LIMIT: u64 = 24 * GIB;
    const SLOT_BYTES: u64 = 72 * MIB;
    const TABLE_BLOCK: u64 = 2 * MIB;
    const TABLE_SLOTS: u64 = 192; // 384 MiB resident StoredTable
    const EXPERTS_AT: u64 = 100;
    const EXPERTS_SAT: u64 = 256;

    let t0 = Instant::now();
    let mac_lag = Duration::from_secs(1);
    let mk_host = |counted_at: Instant, live_at: Instant, free: u64, wired: u64| seismic::HostSample {
        at: live_at,
        page_bytes: 16384,
        total: TOTAL,
        supply: seismic::Supply {
            free_beyond_target: free as i64,
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 512 * MIB,
        counted: seismic::Counted { at: counted_at, lag: mac_lag },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::Set(WIRED_LIMIT),
            wire_count: wired,
            at: live_at,
        }),
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let scope = Ledgers::new();
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let s0 = Sample::scripted(scope.changes(), mk_host(t0, t0, 22 * GIB, 2 * GIB));
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape).read_granted(
        &s0,
        DeviceGrant::Wired { working_set: WIRED_LIMIT, left: Some(20 * GIB) },
    );
    let ledger = ledgers.device().clone();
    let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT_BYTES).unwrap());

    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 4 * GIB))
        .expect("committed fits");
    ledger
        .change(|_| committed.entry().take(&committed.entry().change(), 4 * GIB, seismic::memory::Wiring::Wired))
        .expect("committed wired");

    let experts_bytes = EXPERTS_AT * SLOT_BYTES;
    let table_bytes = TABLE_SLOTS * TABLE_BLOCK;
    let bank_entry = ledger.cached(CacheKind::Bank, experts_bytes).expect("bank fits");
    let table_entry = ledger.cached(CacheKind::Table, table_bytes).expect("table fits");

    // Take one reading with live_allocated > previous to open `Boundary::step`,
    // flipping `admits_growth()` to false inside the 1 s counter cache window.
    let s1 = Sample::scripted(
        scope.changes(),
        mk_host(t0, t0 + Duration::from_millis(50), 14 * GIB, 10 * GIB),
    );
    ledgers.read_granted(&s1, DeviceGrant::Wired { working_set: WIRED_LIMIT, left: Some(12 * GIB) });
    let est = ledger.estimate();
    assert!(!est.admits_growth(), "precondition: growth must be gated while step window is open");

    let targets = [
        HoldingTarget {
            holding: BankHolding::Experts,
            tier: BankTier::Bank,
            at: EXPERTS_AT,
            owed: 0,
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(SLOT_BYTES, 6, EXPERTS_SAT, EXPERTS_SAT),
            charge: Box::new(|slots| slots * SLOT_BYTES),
        },
        HoldingTarget {
            holding: BankHolding::Table { table: 0 },
            tier: BankTier::Bank,
            at: TABLE_SLOTS,
            owed: 0,
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(TABLE_BLOCK, 6, TABLE_SLOTS, TABLE_SLOTS),
            charge: Box::new(|slots| slots * TABLE_BLOCK),
        },
    ];
    let derived = derive(&ledgers, &targets);
    assert_eq!(
        derived[0].1, EXPERTS_AT,
        "Experts must not steal CacheKind::Table (384 MiB) while Boundary::admits_growth() is false"
    );
    assert_eq!(derived[1].1, TABLE_SLOTS);

    drop(table_entry);
    drop(bank_entry);
    drop(committed);
}

/// Regression for #532 / #383 on Apple Silicon Metal (`WiredUnified`):
/// 1. `Estimate::startup_bank_room` reserves both `prefill_idle_class_bytes`
///    and already-claimed `CacheKind::Table` records so startup settlement never
///    overshoots into Request 1's prefill arena.
/// 2. Small-granularity holdings (`Table`, 2 MiB block) packed near
///    `bank_budget` stay completely stable under ±20 MiB macOS `others_wired`
///    jitter inside the `unit`-wide `[bank_budget, bank_hold_ceiling]`
///    hysteresis band, while genuine external pressure past `bank_hold_ceiling`
///    shrinks cleanly back down to `bank_budget`.
#[test]
fn wired_unified_hold_ceiling_absorbs_wired_jitter_for_small_tables_and_startup_reserves_prefill() {
    use crate::memory::ledger::{
        CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample,
    };
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 32 * GIB;
    const WIRED_LIMIT: u64 = 24 * GIB;
    const RECLAIM_BAND: u64 = 512 * MIB;
    const SLOT_BYTES: u64 = 72 * MIB;
    const TABLE_BLOCK: u64 = 2 * MIB;
    const EXPERTS_FLOOR: u64 = 6;
    const TABLE_FLOOR: u64 = 6;
    const PREFILL_IDLE: u64 = 440 * MIB;
    const COMMITTED_BYTES: u64 = 3 * GIB + EXPERTS_FLOOR * SLOT_BYTES + TABLE_FLOOR * TABLE_BLOCK;

    let t0 = Instant::now();
    let mk_host = |at: Instant, free: u64, wired: u64| seismic::HostSample {
        at,
        page_bytes: 16384,
        total: TOTAL,
        supply: seismic::Supply {
            free_beyond_target: free as i64,
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::Set(WIRED_LIMIT),
            wire_count: wired,
            at,
        }),
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let scope = Ledgers::new();
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let s0 = Sample::scripted(scope.changes(), mk_host(t0, 22 * GIB, 2 * GIB));
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape).read_granted(
        &s0,
        DeviceGrant::Wired { working_set: WIRED_LIMIT, left: None },
    );
    let ledger = ledgers.device().clone();
    let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT_BYTES).unwrap());

    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED_BYTES))
        .expect("committed fits");
    ledger
        .change(|_| committed.entry().take(&committed.entry().change(), COMMITTED_BYTES, seismic::memory::Wiring::Wired))
        .expect("committed wired");

    let table_slots: u64 = 192;
    let table_above_floor = (table_slots - TABLE_FLOOR) * TABLE_BLOCK;
    let table_entry = ledger.cached(CacheKind::Table, table_above_floor).expect("table fits");

    // 1. `startup_bank_room` reserves both `CacheKind::Table` and `PREFILL_IDLE` on WiredUnified.
    let est0 = ledger.estimate();
    assert!(est0.is_wired_unified_host());
    assert_eq!(
        est0.startup_bank_room(PREFILL_IDLE, 0),
        est0.import_room()
            .saturating_sub(table_above_floor)
            .saturating_sub(PREFILL_IDLE),
        "startup_bank_room on WiredUnified must reserve Table + unallocated prefill_idle_class_bytes"
    );

    // 2. Pack `Experts` + `Table` cleanly within the initial grant, then shift
    //    macOS `others_wired` so `bank_budget = held_total - 24 MiB` while
    //    `bank_hold_ceiling = held_total + 48 MiB`: `held_total` sits 24 MiB
    //    above `bank_budget` yet inside the `SLOT_BYTES`-wide Schmitt-trigger
    //    hysteresis band, so neither `Experts` nor tiny 2 MiB `Table` shrinks.
    let experts_at = 200u64;
    let experts_above_floor = (experts_at - EXPERTS_FLOOR) * SLOT_BYTES;
    let bank_entry = ledger.cached(CacheKind::Bank, experts_above_floor).expect("bank fits");
    let held_total = COMMITTED_BYTES + experts_above_floor + table_above_floor;

    let t1 = t0 + Duration::from_secs(1);
    let jitter_ceiling = held_total + SLOT_BYTES - 24 * MIB;
    let jitter_wire_count = COMMITTED_BYTES + (WIRED_LIMIT - RECLAIM_BAND - jitter_ceiling);
    let s1 = Sample::scripted(scope.changes(), mk_host(t1, 18 * GIB, jitter_wire_count));
    ledgers.read_granted(&s1, DeviceGrant::Wired { working_set: WIRED_LIMIT, left: None });
    let t2 = t0 + Duration::from_secs(2);
    let s2 = Sample::scripted(scope.changes(), mk_host(t2, 18 * GIB, jitter_wire_count));
    ledgers.read_granted(&s2, DeviceGrant::Wired { working_set: WIRED_LIMIT, left: None });
    let est_jitter = ledger.estimate();
    assert!(
        held_total > est_jitter.bank_budget(),
        "precondition: held ({held_total}) exceeds bank_budget ({}) under jitter",
        est_jitter.bank_budget()
    );
    assert!(
        held_total <= est_jitter.bank_hold_ceiling(),
        "precondition: held ({held_total}) stays inside bank_hold_ceiling ({}) Schmitt band",
        est_jitter.bank_hold_ceiling()
    );

    let targets = [
        HoldingTarget {
            holding: BankHolding::Experts,
            tier: BankTier::Bank,
            at: experts_at,
            owed: 0,
            prefill_reserve: PREFILL_IDLE,
            device_headroom: None,
            shape: BankShape::new(SLOT_BYTES, 6, 256, 256),
            charge: Box::new(|slots| slots * SLOT_BYTES),
        },
        HoldingTarget {
            holding: BankHolding::Table { table: 0 },
            tier: BankTier::Bank,
            at: table_slots,
            owed: 0,
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(TABLE_BLOCK, 6, 224, 224),
            charge: Box::new(|slots| slots * TABLE_BLOCK),
        },
    ];
    let derived_jitter = derive(&ledgers, &targets);
    assert_eq!(derived_jitter[0].1, experts_at, "Experts must stay at rest under 24 MiB wired jitter");
    assert_eq!(
        derived_jitter[1].1, table_slots,
        "2 MiB Table must stay at rest under 24 MiB wired jitter inside bank_hold_ceiling band"
    );

    // 3. Genuine external wired spike past `bank_hold_ceiling`:
    //    `held_total > bank_hold_ceiling` -> shrinks cleanly back down to `bank_budget`.
    let t3 = t0 + Duration::from_secs(3);
    let pressure_ceiling = held_total - 48 * MIB;
    let pressure_wire_count = COMMITTED_BYTES + (WIRED_LIMIT - RECLAIM_BAND - pressure_ceiling);
    let s3 = Sample::scripted(scope.changes(), mk_host(t3, 18 * GIB, pressure_wire_count));
    ledgers.read_granted(&s3, DeviceGrant::Wired { working_set: WIRED_LIMIT, left: None });
    let est_pressure = ledger.estimate();
    assert!(
        held_total > est_pressure.bank_hold_ceiling(),
        "precondition: genuine external spike exceeds bank_hold_ceiling"
    );
    let derived_pressure = derive(&ledgers, &targets);
    assert!(
        derived_pressure[1].1 < table_slots,
        "genuine external wired pressure past bank_hold_ceiling must shrink Table cleanly (got {})",
        derived_pressure[1].1
    );

    drop(bank_entry);
    drop(table_entry);
    drop(committed);
}

/// Issue #421 / #460 regression: on discrete GPUs with a driver-capped pinned
/// host aperture (Linux Vulkan 50% GTT, Windows WDDM 50% `SharedSystemMemory`),
/// `MemoryBudget::live_ledger` already caps `plan.host_slots` at the pinned
/// aperture (or even `0` when the aperture is saturated). `clamped_host_slots_for_share`
/// must stay bounded by `plan.host_slots` for pinned `HostTier`, while
/// `overflow_host_slots_for_share` must size total host coverage up to
/// `plan.host_ceiling_at(plan.slots)` within live `HostRam` headroom so pageable
/// `HostOverflow` actually activates instead of staying permanently disabled.
#[test]
fn overflow_host_slots_exceeds_aperture_capped_plan_host_slots_up_to_host_ceiling() {
    use crate::memory::ledger::{Ledgers, LoadShape, PoolClass};
    use crate::memory::supply::Reading;
    use crate::planning::fixtures::{qwen4exp_fixture_definition_of, streamed_experts_manifest};
    use crate::planning::{BankSubstrate, FlightDepth, HostTier};
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const EXPERTS: u64 = 128;
    const VRAM_SLOTS: u64 = 48;
    const GTT_CAPPED_SLOTS: u64 = 64;

    let definition = qwen4exp_fixture_definition_of(3, EXPERTS);
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection { head: false, vision: false };
    let resident = crate::ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Vulkan),
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let substrate = BankSubstrate::new(
        seismic::BackendName::Vulkan,
        seismic::NativeAllocations::EXACT,
        HostTier::Linked,
    );
    let partial = resident
        .with_expert_bank(&definition, VRAM_SLOTS, None, 1, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let mut plan = partial.expert_bank().unwrap().clone();
    plan.host_slots = GTT_CAPPED_SLOTS;
    assert_eq!(plan.host_ceiling(), Some(EXPERTS));
    let useful = plan.host_ceiling_at(plan.slots).unwrap();
    let between = (GTT_CAPPED_SLOTS + useful) / 2;
    assert!(GTT_CAPPED_SLOTS < between && between < useful, "{useful} host slots are useful beside {VRAM_SLOTS}");
    let full_charge = plan.host_charge(EXPERTS).unwrap();
    let floor_charge = plan.host_charge(0).unwrap();
    let full_above_floor = full_charge - floor_charge;

    let make_estimate = |free_bytes: u64| {
        let t0 = Instant::now();
        let total = free_bytes.max(64 * GIB);
        let sample = seismic::HostSample {
            at: t0,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: free_bytes as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 64 * MIB,
            counted: seismic::Counted { at: t0, lag: Duration::ZERO },
            cold: seismic::ColdPages { machine: 0, own: None },
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let scope = Ledgers::new();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let block = plan.tier_block_bytes(BankTier::Host).max(4096);
        let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(block).unwrap());
        ledger.read(ledger.sampled(t0), Reading::host(&sample));
        ledger.estimate()
    };

    // 1. Abundant HostRam: pinned HostTier stays capped at `plan.host_slots` (64),
    //    while pageable HostOverflow reaches every useful slot.
    let abundant = make_estimate(full_above_floor + 12 * GIB);
    assert_eq!(clamped_host_slots_for_share(&abundant, &plan, 1, 0), GTT_CAPPED_SLOTS);
    assert_eq!(
        overflow_host_slots_for_share(&abundant, &plan, 1, 0),
        useful,
        "overflow_host_slots_for_share must reach every useful slot past aperture-capped plan.host_slots"
    );

    // 2. Partial HostRam (room for `between` slots above the 8 GiB OS working-set reserve):
    //    overflow sizes strictly between `plan.host_slots` (64) and the useful slots.
    let target_above_floor = plan.host_charge(between).unwrap() - floor_charge;
    let partial_ram = make_estimate(target_above_floor + 8 * GIB + 64 * MIB + plan.tier_block_bytes(BankTier::Host));
    assert_eq!(clamped_host_slots_for_share(&partial_ram, &plan, 1, 0), GTT_CAPPED_SLOTS);
    let overflow_partial = overflow_host_slots_for_share(&partial_ram, &plan, 1, 0);
    assert!(
        overflow_partial >= between && overflow_partial < useful,
        "expected overflow_partial in [{between}, {useful}), got {overflow_partial}"
    );

    // 3. Even when pinned GTT aperture is saturated (`plan.host_slots == 0`),
    //    `overflow_host_slots_for_share` still covers every useful slot.
    let mut zero_plan = plan.clone();
    zero_plan.host_slots = 0;
    assert_eq!(clamped_host_slots_for_share(&abundant, &zero_plan, 1, 0), 0);
    assert_eq!(
        overflow_host_slots_for_share(&abundant, &zero_plan, 1, 0),
        useful,
        "zero pinned host_slots must still admit every useful HostOverflow slot"
    );

    let floor = plan.floor();
    let opened = partial.with_load_slots(floor, 0).unwrap();
    let opened = opened.expert_bank().unwrap();
    assert!(opened.slots < VRAM_SLOTS && opened.host_ceiling_at(opened.slots).unwrap() > useful);
    assert_eq!(overflow_host_slots_for_share(&abundant, opened, 1, 0), useful, "a load opened at its floor covers what its planned bank lacks");
}

/// Issue #614 regression: when `Experts` shrinks and its freed granules sit
/// transiently in `bank_spare` awaiting async pool block return, `Table` must
/// NOT suffer a cascading shrink just because `held() = non_spare + bank_spare`
/// temporarily exceeds `bank_hold_ceiling()` / `cap()`.
#[test]
fn issue_614_returning_bank_spare_does_not_cascade_shrink_table() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 48 * GIB;
    const WIRED_LIMIT: u64 = 38 * GIB;
    const RECLAIM_BAND: u64 = 512 * MIB;
    const SLOT_BYTES: u64 = 128 * MIB;
    const TABLE_BLOCK: u64 = 4 * MIB;
    const COMMITTED_BYTES: u64 = 7 * GIB;

    let scope = Ledgers::new();
    let shape = Arc::new(LoadShape { stores: Vec::new() });
    let t0 = Instant::now();
    let mk_host = |at: Instant, free: u64, wire_count: u64| seismic::HostSample {
        at,
        page_bytes: 16_384,
        total: TOTAL,
        supply: seismic::Supply {
            free_beyond_target: free as i64,
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 0, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: Some(seismic::OwnReclaimed::NONE),
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::Set(WIRED_LIMIT),
            wire_count,
            at,
        }),
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let s0 = Sample::scripted(scope.changes(), mk_host(t0, 26 * GIB, 2 * GIB));
    let (ledgers, _) = DeviceLedgers::unified_in(&scope, shape).read_granted(
        &s0,
        DeviceGrant::Wired { working_set: WIRED_LIMIT, left: None },
    );
    let ledger = ledgers.device().clone();
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT_BYTES).unwrap())
        .blocks;

    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED_BYTES))
        .expect("committed fits");
    ledger
        .change(|_| committed.entry().take(&committed.entry().change(), COMMITTED_BYTES, seismic::memory::Wiring::Wired))
        .expect("committed wired");

    // Experts shrunk from 132 -> 100 slots: 100 slots live in Bank, 32 slots (4 GiB)
    // sit transiently in `bank_spare` awaiting pool return, and Table holds 100 records (400 MiB).
    let experts_floor = 8u64;
    let experts_at = 100u64;
    let experts_above = (experts_at - experts_floor) * SLOT_BYTES;
    let returning_spare = 32 * SLOT_BYTES;
    let table_floor = 3u64;
    let table_at = 100u64;
    let table_above = (table_at - table_floor) * TABLE_BLOCK;

    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, experts_above))
        .expect("bank fits");
    ledger
        .change(|_| {
            records_pool.take(
                &records_pool.change(),
                experts_above + returning_spare,
                seismic::memory::Wiring::Wired,
            )
        })
        .expect("records pool allocated");
    let bank_entry = bank_claim.into_backed_cache(CacheKind::Bank, crate::memory::ledger::Reclaim::Unbacked);
    let table_entry = ledger.cached(CacheKind::Table, table_above).expect("table fits");

    // Available budget matches live holdings (COMMITTED + experts_above + table_above + RECLAIM_BAND),
    // so `held()` (which includes 4 GiB `bank_spare`) sits above `bank_hold_ceiling()`,
    // while `held_non_yielding()` stays cleanly within `bank_hold_ceiling()`.
    let live_held = COMMITTED_BYTES + experts_above + table_above;
    let t1 = t0 + Duration::from_secs(1);
    let free_after = 128 * MIB;
    let s1 = Sample::scripted(
        scope.changes(),
        mk_host(t1, free_after, COMMITTED_BYTES + experts_above + returning_spare),
    );
    ledgers.read_granted(&s1, DeviceGrant::Wired { working_set: WIRED_LIMIT, left: None });

    let est = ledger.estimate();
    assert_eq!(est.bank_spare(), returning_spare);
    assert!(
        est.held() > est.bank_hold_ceiling(),
        "precondition: raw held ({}) exceeds bank_hold_ceiling ({}) due to returning bank_spare",
        est.held(),
        est.bank_hold_ceiling()
    );
    assert!(
        est.held_non_yielding() <= est.bank_hold_ceiling(),
        "held_non_yielding ({}) must exclude returning bank_spare so Table is not crushed (ceiling={})",
        est.held_non_yielding(),
        est.bank_hold_ceiling()
    );
    let _ = live_held;

    let targets = [
        HoldingTarget {
            holding: BankHolding::Experts,
            tier: BankTier::Bank,
            at: experts_at,
            owed: 0,
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(SLOT_BYTES, experts_floor, 256, 256),
            charge: Box::new(|s| s * SLOT_BYTES),
        },
        HoldingTarget {
            holding: BankHolding::Table { table: 0 },
            tier: BankTier::Bank,
            at: table_at,
            owed: 0,
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(TABLE_BLOCK, table_floor, 121, 121),
            charge: Box::new(|s| s * TABLE_BLOCK),
        },
    ];
    let derived = derive(&ledgers, &targets);
    assert_eq!(derived[0].1, experts_at, "Experts stays at post-shrink target");
    assert_eq!(
        derived[1].1, table_at,
        "Table must NOT cascade-shrink while Experts' returning blocks sit in bank_spare"
    );

    drop(table_entry);
    drop(bank_entry);
    drop(committed);
}

/// Issue #413 Bug #2 regression: exact telemetry reproduction of WDDM VidMm
/// headroom exhaustion with non-releasing multi-pool `bank_spare` fragmentation
/// (`inference.log` lines 19687-19739):
/// 1. Sub-block WDDM dip (`req 2`, `live_left = 1022 MB < wddm_reserve = 1074 MB`,
///    deficit = 52 MB < block): forbids growth (`177 -> 180` blocked) without
///    thrash-shrinking.
/// 2. Reserve breach (`req 3`, `live_left = 921 MB < wddm_reserve = 1074 MB`,
///    deficit = 153 MB >= block) with 400 MiB non-releasing `bank_spare`:
///    shrinks cleanly (`177 -> 173`) instead of attempting doomed growth!
/// 3. Post-shrink steady state (`173` slots, `live_left = 1116 MB >= 1074 MB`,
///    300 MiB residual `bank_spare`): holds rock-steady at `173` with zero
///    grow/shrink oscillation!
/// 4. Mid-interval live DXGI snapback (`device_local_headroom` drops below
///    `wddm_reserve` before the next ledger reading): immediately triggers shrink.
/// 5. Fenced async block release (`records_releasing = true`): returns `None`,
///    preserving Issue #614 zero-cascade behavior.
#[test]
fn issue_413_bug2_wddm_vidmm_reserve_breach_with_bank_spare_shrinks_and_never_oscillates() {
    use crate::memory::ledger::{CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample};
    use crate::memory::supply::DiscreteCacheReservePolicy;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 16 * GIB;
    const WDDM_RESERVE: u64 = 1024 * MIB; // 1,073,741,824
    const SLOT_BYTES: u64 = 46 * MIB; // matches Qwen4-35B-A3B iq3_xxs (~45.8 MiB/slot)
    const BLOCK_BYTES: u64 = 128 * MIB;
    const FLOOR: u64 = 0;
    const CEILING: u64 = 256;

    let scope = Ledgers::new();
    let shape = Arc::new(LoadShape { stores: Vec::new() });
    let t0 = Instant::now();
    let mk_host = |at: Instant| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: 64 * GIB,
        supply: seismic::Supply { free_beyond_target: (32 * GIB) as i64, clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 0,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages::default(),
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: None,
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let s0 = Sample::scripted(scope.changes(), mk_host(t0));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape).read_granted(
        &s0,
        DeviceGrant::Own {
            capacity: TOTAL,
            free: 14 * GIB,
            cache_reserve: WDDM_RESERVE,
            reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
        },
    );
    let ledger = ledgers.device().clone();
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK_BYTES).unwrap())
        .blocks;

    // req 3 layout: committed = 4.39 GB, bank = 177 slots (~8.14 GB),
    // persistent multi-pool bank_spare = 400 MiB -> total allocated = ~12.93 GB.
    let committed_bytes = 4_394_503_856u64;
    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, committed_bytes))
        .expect("committed fits");
    ledger
        .change(|_| committed.entry().take(&committed.entry().change(), committed_bytes, seismic::memory::Wiring::Pageable))
        .expect("committed allocated");

    let at_177 = 177u64;
    let bank_bytes = at_177 * SLOT_BYTES;
    let bank_spare = 400 * MIB;
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, bank_bytes))
        .expect("bank fits");
    ledger
        .change(|_| records_pool.take(&records_pool.change(), bank_bytes + bank_spare, seismic::memory::Wiring::Pageable))
        .expect("records pool allocated");
    let mut bank_entry = bank_claim.into_backed_cache(CacheKind::Bank, crate::memory::ledger::Reclaim::Unbacked);

    let read_live_left = |at: Instant, live_left: u64| {
        let s = Sample::scripted(scope.changes(), mk_host(at));
        ledgers.read_granted(
            &s,
            DeviceGrant::Own {
                capacity: TOTAL,
                free: live_left,
                cache_reserve: WDDM_RESERVE,
                reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
            },
        );
    };

    // Case 1 (req 2, line 19690): sub-block dip `live_left = 1,022,144,512`
    // (51.6 MB < 128 MiB block). Must hold at 177 (NO shrink thrash AND NO
    // doomed 177 -> 180 growth!).
    let req2_left = 1_022_144_512u64;
    read_live_left(t0 + Duration::from_secs(1), req2_left);
    let est_req2 = ledger.estimate();
    assert_eq!(est_req2.bank_spare(), bank_spare);
    assert_eq!(est_req2.bank_reserve_excess(), WDDM_RESERVE - req2_left);
    let room_req2 = bank_physical_headroom(&est_req2, false, None).expect("excess > 0");
    assert_eq!(room_req2.available, 0);
    assert_eq!(room_req2.excess, WDDM_RESERVE - req2_left);
    let targets_req2 = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: at_177,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: Some(room_req2),
        shape: BankShape::new(BLOCK_BYTES, FLOOR, CEILING, CEILING),
        charge: Box::new(|s| s * SLOT_BYTES),
    }];
    let derived_req2 = derive(&ledgers, &targets_req2);
    assert_eq!(
        derived_req2[0].1, at_177,
        "sub-block WDDM dip (52 MB < 128 MiB block) must hold steady at 177 without shrinking or attempting doomed 177 -> 180 growth"
    );

    // Case 2 (req 3, line 19702): `live_left = 920,956,928` (152.8 MB >= 128 MiB
    // block) with 400 MiB `bank_spare`. Old code saw `external_over == 0` and
    // tried to GROW `177 -> 180`; fixed code MUST SHRINK cleanly so
    // `live_left >= wddm_reserve`!
    let req3_left = 920_956_928u64;
    let req3_deficit = WDDM_RESERVE - req3_left; // 152,784,896
    read_live_left(t0 + Duration::from_secs(2), req3_left);
    let est_req3 = ledger.estimate();
    assert_eq!(est_req3.bank_reserve_excess(), req3_deficit);
    let room_req3 = bank_physical_headroom(&est_req3, false, None).expect("excess > 0");
    assert_eq!(room_req3.available, 0);
    assert_eq!(room_req3.excess, req3_deficit);
    let targets_req3 = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: at_177,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: Some(room_req3),
        shape: BankShape::new(BLOCK_BYTES, FLOOR, CEILING, CEILING),
        charge: Box::new(|s| s * SLOT_BYTES),
    }];
    let derived_req3 = derive(&ledgers, &targets_req3);
    let target_after_req3 = derived_req3[0].1;
    assert!(
        target_after_req3 < at_177,
        "req 3 WDDM breach (153 MB >= 128 MiB block) MUST shrink bank below 177, got {target_after_req3}"
    );
    let freed_by_shrink = (at_177 - target_after_req3) * SLOT_BYTES;
    assert!(
        freed_by_shrink >= req3_deficit,
        "shrink ({at_177} -> {target_after_req3}, freeing {freed_by_shrink} B) must cover full WDDM deficit ({req3_deficit} B)"
    );

    // Case 3 (post-shrink non-oscillation): apply the shrink `177 -> target_after_req3`,
    // leaving `live_left = req3_left + freed_by_shrink >= wddm_reserve` (+32 MiB
    // margin) AND residual 300 MiB `bank_spare`. Next derive MUST hold steady
    // at `target_after_req3` (NO ping-pong regrowth into `bank_spare`!).
    let shrunk_bytes = target_after_req3 * SLOT_BYTES;
    let residual_spare = 300 * MIB;
    let pool_drop = (bank_bytes + bank_spare) - (shrunk_bytes + residual_spare);
    bank_entry.shrink_to(shrunk_bytes);
    ledger.change(|_| records_pool.freed(&records_pool.change(), pool_drop, seismic::memory::Wiring::Pageable));
    // Advance past peak_rise decay so calm steady-state headroom reflects
    // exact `post_shrink_left - WDDM_RESERVE = 42 MiB` (excluding `bank_spare`).
    let post_shrink_left = WDDM_RESERVE + 42 * MIB;
    read_live_left(t0 + Duration::from_secs(3), post_shrink_left);
    read_live_left(t0 + Duration::from_secs(120), post_shrink_left);
    let est_post = ledger.estimate();
    assert_eq!(est_post.bank_reserve_excess(), 0);
    assert_eq!(est_post.bank_spare(), residual_spare);
    assert_eq!(est_post.peak_guarantee(), 0);
    let room_post = bank_physical_headroom(&est_post, false, None).expect("bank_spare > 0 bounds growth");
    assert_eq!(room_post.excess, 0);
    assert_eq!(
        room_post.available,
        42 * MIB,
        "available physical growth room must exclude non-releasing bank_spare (300 MiB)"
    );
    let targets_post = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: target_after_req3,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: Some(room_post),
        shape: BankShape::new(BLOCK_BYTES, FLOOR, CEILING, CEILING),
        charge: Box::new(|s| s * SLOT_BYTES),
    }];
    let derived_post = derive(&ledgers, &targets_post);
    assert_eq!(
        derived_post[0].1, target_after_req3,
        "post-shrink bank with 42 MiB true headroom and 300 MiB residual bank_spare must hold steady (zero oscillation)"
    );

    // Case 4 (live WDDM DXGI snapback between readings): ledger reading still
    // shows `post_shrink_left >= wddm_reserve`, yet live DXGI reports
    // `live_left = 800 MiB < 1024 MiB` (`excess = 224 MiB >= block`). Must shrink!
    let live_snap = seismic::DeviceLocalHeadroom {
        budget: 14 * GIB,
        left: 800 * MIB,
    };
    let room_snap = bank_physical_headroom(&est_post, false, Some(live_snap)).expect("live DXGI excess");
    assert_eq!(room_snap.available, 0);
    assert_eq!(room_snap.excess, WDDM_RESERVE - 800 * MIB);
    let targets_snap = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: target_after_req3,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: Some(room_snap),
        shape: BankShape::new(BLOCK_BYTES, FLOOR, CEILING, CEILING),
        charge: Box::new(|s| s * SLOT_BYTES),
    }];
    let derived_snap = derive(&ledgers, &targets_snap);
    assert!(
        derived_snap[0].1 < target_after_req3,
        "live DXGI snapback below wddm_reserve must shrink immediately even before next ledger read"
    );

    // Case 5 (Issue #614 safety): while `records_releasing == true`,
    // `bank_physical_headroom` returns `None` so returning blocks never
    // trigger a cascading shrink.
    assert!(
        bank_physical_headroom(&est_req3, true, Some(live_snap)).is_none(),
        "records_releasing == true must suppress physical excess shrink (Issue #614)"
    );

    drop(bank_entry);
    drop(committed);
}

/// Regression test for Bug #10 Part 1: `bank_physical_headroom` must align
/// with `State::entry_take` when unbacked committed claims (`held_now >
/// physical_resident`, e.g. `win-a10` 24 GiB WDDM with reserved-not-yet-
/// allocated request/prefill slots) exceed `physical_resident`:
/// 1. `ledger_avail` uses `occupied = max(physical_resident, held_now)`, NOT
///    `physical_resident` alone.
/// 2. `live_wddm` deducts `unbacked = held_now - physical_resident` from
///    `live_avail`.
/// 3. Activates whenever `physical_resident > held_now` even if `bank_spare == 0`
///    and `live_wddm.is_none()`.
/// 4. `derive_with_device_reserve` subtracts `device_growth_reserve` from
///    `device_room.available` consistently.
#[test]
fn bank_physical_headroom_bounds_by_held_now_when_unbacked_exceeds_physical_resident() {
    use crate::memory::ledger::{
        CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass,
        Reclaim, Sample,
    };
    use crate::memory::supply::{wddm_local_cache_reserve, DiscreteCacheReservePolicy};
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    // Exact `win-a10` 24 GiB WDDM discrete GPU envelope.
    const TOTAL: u64 = 24 * GIB;
    const WDDM_BUDGET: u64 = 22 * GIB;
    let wddm_reserve = wddm_local_cache_reserve(WDDM_BUDGET);
    const BLOCK_BYTES: u64 = 16 * MIB;
    const SLOT_BYTES: u64 = 16 * MIB;

    let t0 = Instant::now();
    let scope = Ledgers::new();
    let shape = Arc::new(LoadShape { stores: Vec::new() });
    let mk_host = |at: Instant| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: 64 * GIB,
        supply: seismic::Supply {
            free_beyond_target: (32 * GIB) as i64,
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages::default(),
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: None,
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    let s0 = Sample::scripted(scope.changes(), mk_host(t0));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape.clone()).read_granted(
        &s0,
        DeviceGrant::Own {
            capacity: TOTAL,
            free: WDDM_BUDGET,
            cache_reserve: wddm_reserve,
            reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
        },
    );
    let ledger = ledgers.device().clone();
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK_BYTES).unwrap())
        .blocks;

    // Physically allocated: 16 GiB model/load + 4 GiB bank = 20 GiB resident,
    // leaving 2 GiB below WDDM_BUDGET (1 GiB above `wddm_reserve`), plus
    // 1 GiB of unbacked committed claims (`held_now = 21 GiB > physical_resident = 20 GiB`).
    let load_phys = 16 * GIB;
    let bank_phys = 4 * GIB;
    let unbacked_committed = 1 * GIB;
    let load_claim = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, load_phys))
        .expect("load fits");
    ledger
        .change(|_| load_claim.entry().take(&load_claim.entry().change(), load_phys, seismic::memory::Wiring::Pageable))
        .expect("load allocates");
    let unbacked_claim = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Arena, unbacked_committed))
        .expect("unbacked claim fits");
    let bank_claim = ledger
        .change(|k| ledger.backing(&k.claims(), PoolClass::PRIMARY_RECORDS, bank_phys))
        .expect("bank fits");
    ledger
        .change(|_| records_pool.take(&records_pool.change(), bank_phys, seismic::memory::Wiring::Pageable))
        .expect("bank allocates");
    let bank_entry = bank_claim.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);

    let phys_left = WDDM_BUDGET - (load_phys + bank_phys);
    let read_wddm = |at: Instant| {
        let s = Sample::scripted(scope.changes(), mk_host(at));
        ledgers.read_granted(
            &s,
            DeviceGrant::Own {
                capacity: TOTAL,
                free: phys_left,
                cache_reserve: wddm_reserve,
                reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
            },
        );
    };
    read_wddm(t0 + Duration::from_secs(1));
    read_wddm(t0 + Duration::from_secs(120));

    let est = ledger.estimate();
    assert_eq!(est.physical_resident(), load_phys + bank_phys);
    assert_eq!(est.held_now(), load_phys + bank_phys + unbacked_committed);
    assert!(est.held_now() > est.physical_resident());

    // 1 & 2. With live DXGI reporting `left = 2 GiB`, deducting `unbacked = 1 GiB`
    //        leaves `available == phys_left - wddm_reserve - unbacked - rise`
    //        (matching `State::entry_take`).
    let live_dxgi = seismic::DeviceLocalHeadroom {
        budget: WDDM_BUDGET,
        left: phys_left,
    };
    let room = bank_physical_headroom(&est, false, Some(live_dxgi))
        .expect("live WDDM bounds headroom");
    assert_eq!(room.excess, 0);
    let expected_avail = phys_left
        .saturating_sub(wddm_reserve)
        .saturating_sub(unbacked_committed)
        .saturating_sub(est.guarantee().max(est.peak_guarantee()));
    assert_eq!(
        room.available, expected_avail,
        "bank_physical_headroom must deduct unbacked held_now - physical_resident from both ledger_avail and live_avail"
    );

    // 4. `derive_with_device_reserve` applies `device_growth_reserve` consistently
    //    to `device_room.available`.
    drop(unbacked_claim);
    read_wddm(t0 + Duration::from_secs(180));
    let est_free = ledger.estimate();
    let room_free = bank_physical_headroom(&est_free, false, Some(live_dxgi))
        .expect("live WDDM room");
    assert!(room_free.available >= 512 * MIB, "headroom available once unbacked claim drops");
    let at_slots = bank_phys / SLOT_BYTES;
    let reserve = room_free.available;
    let targets = [HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: at_slots,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: Some(room_free),
        shape: BankShape::new(BLOCK_BYTES, 1, at_slots + 64, at_slots + 64),
        charge: Box::new(|s| s * SLOT_BYTES),
    }];
    let derived = derive_with_device_reserve(&ledgers, &targets, reserve);
    assert_eq!(
        derived[0].1, at_slots,
        "device_growth_reserve must bound device_room.available in derive_with_device_reserve"
    );

    // 3. Non-WDDM store with `bank_spare == 0` and `live_wddm == None`, where
    //    `physical_resident > held_now` (yielded `taken` releasing cache whose
    //    physical bytes have not yet been freed while the taker already freed),
    //    STILL activates `bank_physical_headroom`.
    let scope_nw = Ledgers::new();
    let s_nw = Sample::scripted(scope_nw.changes(), mk_host(t0));
    let (non_wddm, _) = DeviceLedgers::discrete_in(&scope_nw, shape).read_granted(
        &s_nw,
        DeviceGrant::Own {
            capacity: WDDM_BUDGET,
            free: WDDM_BUDGET,
            cache_reserve: 512 * MIB,
            reserve_policy: DiscreteCacheReservePolicy::Fixed,
        },
    );
    let nw_ledger = non_wddm.device().clone();
    // Hold `WDDM_BUDGET - 512 MiB` logically committed (unbacked, so
    // `allocatable` keeps headroom) + `512 MiB` physically allocated backed
    // cache (`GraphSlots`) so `held_now == WDDM_BUDGET` (`free == 0`).
    let nw_fill_bytes = WDDM_BUDGET - 512 * MIB;
    let nw_fill = nw_ledger
        .change(|k| nw_ledger.claim_at(&k.claims(), None, CommittedKind::Load, nw_fill_bytes))
        .expect("nw fill fits");
    let releasing_claim = nw_ledger
        .change(|k| nw_ledger.claim_at(&k.claims(), None, CommittedKind::GroupClass, 512 * MIB))
        .expect("releasing claim fits");
    let releasing_entry = releasing_claim.entry();
    nw_ledger
        .change(|_| releasing_entry.take(&releasing_entry.change(), 512 * MIB, seismic::memory::Wiring::Pageable))
        .expect("releasing entry allocates");
    let reclaimer = crate::memory::ledger::LocalReclaimer::new(|_, _| {
        Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
    });
    let releasing_cache = releasing_claim.into_cache(
        CacheKind::GraphSlots,
        Reclaim::Backed(
            Arc::downgrade(&reclaimer) as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
        ),
    );
    // `taker.entry().take(512 MiB)` sees `free == 0` and yields
    // `releasing_cache` with `taken = true` (`releasing = 512 MiB`, `shed = 0`).
    let taker = nw_ledger
        .change(|k| nw_ledger.claim_at(&k.claims(), None, CommittedKind::Arena, 0))
        .expect("0-byte taker fits");
    nw_ledger
        .change(|_| taker.entry().take(&taker.entry().change(), 512 * MIB, seismic::memory::Wiring::Pageable))
        .expect("taker yields releasing_cache with taken = true");
    nw_ledger.change(|_| taker.entry().freed(&taker.entry().change(), 512 * MIB, seismic::memory::Wiring::Pageable));
    drop(taker);
    drop(nw_fill);

    let nw_est = nw_ledger.estimate();
    assert_eq!(nw_est.bank_spare(), 0);
    assert!(
        nw_est.physical_resident() > nw_est.held_now(),
        "precondition: physical_resident ({}) > held_now ({})",
        nw_est.physical_resident(),
        nw_est.held_now()
    );
    assert!(
        bank_physical_headroom(&nw_est, false, None).is_some(),
        "bank_physical_headroom must activate when physical_resident > held_now even with bank_spare == 0"
    );

    nw_ledger.change(|_| releasing_entry.freed(&releasing_entry.change(), 512 * MIB, seismic::memory::Wiring::Pageable));
    drop(releasing_cache);
    drop(bank_entry);
    ledger.change(|_| records_pool.freed(&records_pool.change(), bank_phys, seismic::memory::Wiring::Pageable));
    drop(load_claim);
}
