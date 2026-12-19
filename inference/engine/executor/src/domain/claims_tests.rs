//! Committed claims: what a load takes, and what it never sets aside.

use super::super::fixtures::{bank_backends, banked_chain, NO_LAG};
use crate::memory::supply::Reading;

/// A load holds no prompt group's class: its groups hold one place until
/// one opens with chunks behind it (memory-failures items 7, 27, 50),
/// whatever pass its plan holds.
#[test]
fn a_load_holds_one_place_until_a_group_opens() {
    for backend in bank_backends() {
        let (domain, _bindings) = banked_chain(backend, 4, 3);
        assert_eq!(domain.group_places().get(), 1, "{backend:?}: no class is held as the load starts");
        assert!(committed_of(&domain, crate::memory::ledger::CommittedKind::GroupClass).is_empty(), "{backend:?}");
    }
}

/// The committed entries of `domain`'s device ledger of `kind`.
fn committed_of<F: crate::domain::ProgramFamily>(
    domain: &crate::domain::ExecutorDomain<F>,
    kind: crate::memory::ledger::CommittedKind,
) -> Vec<u64> {
    use crate::memory::ledger::Holding;
    domain
        .resources
        .ledgers()
        .device()
        .entries()
        .into_iter()
        .filter(|entry| entry.holding == Holding::Committed(kind))
        .map(|entry| entry.bytes)
        .collect()
}

/// A load commits its arena on the device's ledger as it starts, before
/// any prompt or bank growth (memory-failures items 22, 33, 50): one claim
/// holding what its graph scratch charged, so a bank sized from the ledger
/// afterwards can never take the room places run in.
#[test]
fn a_load_commits_its_arena_before_any_prompt() {
    for backend in bank_backends() {
        let (domain, _bindings) = banked_chain(backend, 4, 3);
        let arena = committed_of(&domain, crate::memory::ledger::CommittedKind::Arena);
        let (claim, allocated, _) = domain.arena_terms();
        assert!(
            matches!(arena.as_slice(), [bytes] if *bytes > 0 && *bytes == claim) && claim == allocated,
            "{backend:?}: the arena's claims {arena:?}, {allocated} bytes of them allocated"
        );
    }
}

/// The `position`th one-row prompt chunk of request 90.
fn chunk(position: usize) -> crate::Operation {
    crate::Operation::Forward {
        request: crate::RequestId(90),
        kind: crate::WorkKind::Prefill,
        tokens: vec![crate::TokenId(1)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        front: Vec::new(),
        chain: None,
        committed: 1,
        prime: None,
    }
}

/// A group opening with `planned` chunks planned behind its first: the
/// places its class holds, and the class's committed claims on the
/// device's ledger.
fn opened<F: crate::domain::ProgramFamily>(
    domain: &mut crate::domain::ExecutorDomain<F>,
    bindings: &mut crate::StateBindings,
    planned: usize,
) -> (usize, Vec<u64>) {
    domain.plan_successors((1..=planned).map(chunk).collect());
    domain.open_group(bindings, &[chunk(0)]).unwrap();
    (domain.group_places().get(), committed_of(domain, crate::memory::ledger::CommittedKind::GroupClass))
}

use crate::memory::ledger::{CacheKind, Holding};

/// A group opening where room allows claims its class as it opens (design
/// §2: an optional committed claim, never reserved ahead): a place for
/// each of its chunks, whatever their rows, at most the three its pass
/// holds, committed on the ledger; its close keeps both its graph slots and
/// warm group buffers in `IdleClass` (`CacheKind::GraphSlots`) so the next
/// group reuses them in place with zero alloc/free thrash until real memory
/// pressure reclaims them.
#[test]
fn a_group_claims_its_places_as_it_opens_and_frees_them_as_it_closes() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        let mut high_water_idle = 0u64;
        for (planned, places) in [(0, 1), (1, 2), (2, 3), (5, 3)] {
            let (held, claims) = opened(&mut domain, &mut bindings, planned);
            assert_eq!(held, places, "{backend:?}: {planned} chunks behind the first");
            assert_eq!(!claims.is_empty(), places > 1, "{backend:?}: {planned} chunks behind: {claims:?}");
            assert!(claims.iter().all(|bytes| *bytes > 0), "{backend:?}: {claims:?}");
            let total_claims: u64 = claims.iter().sum();
            domain.close_group().unwrap();
            assert_eq!(domain.group_places().get(), 1, "{backend:?}: the close frees the group's active places");
            assert!(committed_of(&domain, crate::memory::ledger::CommittedKind::GroupClass).is_empty(), "{backend:?}: and its committed claim");
            if places > 1 {
                high_water_idle = high_water_idle.max(total_claims);
                assert_eq!(idle_cache(&domain), high_water_idle, "{backend:?}: the whole warm class idles as GraphSlots cache");
            } else {
                assert_eq!(idle_cache(&domain), high_water_idle, "{backend:?}");
            }
        }
        // Reopening with <= held places reuses the warm class with zero new
        // device allocations (no alloc/free thrash across prefill/decode turns).
        let allocated_before = domain.resources.ledgers().device().estimate().allocated();
        let (held, _) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(held, 3, "{backend:?}: warm class reused at full width");
        assert_eq!(
            domain.resources.ledgers().device().estimate().allocated(),
            allocated_before,
            "{backend:?}: reopening warm class allocates 0 new bytes"
        );
        domain.close_group().unwrap();
    }
}

/// The idle graph slots' cache on `domain`'s device ledger.
fn idle_cache<F: crate::domain::ProgramFamily>(domain: &crate::domain::ExecutorDomain<F>) -> u64 {
    domain
        .resources
        .ledgers()
        .device()
        .entries()
        .into_iter()
        .filter(|entry| entry.holding == Holding::Cache(CacheKind::GraphSlots))
        .map(|entry| entry.bytes)
        .sum()
}

/// A closed group's idle slots a claim takes cache of in process are
/// released as the load frees what the ledger took (`release_yielded`):
/// their release begins, and once it ends their cache is gone.
#[test]
fn idle_slots_a_claim_takes_are_released_with_what_yielded() {
    use crate::memory::ledger::{Frees, Relief, ReliefBoundary};
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let (places, _) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(places, 3, "{backend:?}");
        domain.close_group().unwrap();
        assert!(idle_cache(&domain) > 0, "{backend:?}: the closed class idles as cache");
        assert!(!domain.idle_class.taken(), "{backend:?}");
        // In-flight relief logically yields the idle slots' cache so `release_yielded` frees it.
        let ledger = domain.resources.ledgers().device().clone();
        let need = ledger.estimate().cache();
        let plan = ledger.plan_relief(need, Relief::CacheOnly, Frees::Room).expect("cache covers idle slots");
        ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight));
        assert!(domain.idle_class.taken(), "{backend:?}: the relief took the idle slots' cache");
        assert_eq!(
            domain.release_yielded(&mut bindings, crate::CompletionWake::new(|| {})).unwrap(),
            crate::domain::Yielded::Pending,
            "{backend:?}: the slots' release begins"
        );
        while domain.advance_slot_release().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(idle_cache(&domain), 0, "{backend:?}: the released slots' cache is gone");
        assert!(!domain.idle_class.taken(), "{backend:?}");
    }
}

/// A claim that took the cache of a closed group's idle slots, all of
/// which a release let go meanwhile: where the backend still holds memory
/// of the cache's entry (the CPU's idle page blocks, which return as their
/// holder goes), the next release of what yielded lets the cache go as a
/// change of its own, under the process's rule, which a record outside one
/// breaks; where the slots' free returned every byte they held (each Metal
/// buffer freed whole), the cache holds nothing and nothing is taken.
#[test]
fn a_taken_idle_cache_with_no_slot_left_goes_in_a_change() {
    use crate::memory::ledger::{Frees, Relief, ReliefBoundary};
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let (places, _) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(places, 3, "{backend:?}");
        domain.close_group().unwrap();
        let ledger = domain.resources.ledgers().device().clone();
        let need = ledger.estimate().cache();
        let plan = ledger.plan_relief(need, Relief::CacheOnly, Frees::Room).expect("cache covers idle slots");
        ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight));
        assert!(domain.idle_class.taken(), "{backend:?}: the relief took the idle slots' cache");
        // The slots are released apart from their cache, which stays taken.
        assert!(domain.resources.release_idle_slots(Vec::new(), None, crate::CompletionWake::new(|| {})), "{backend:?}");
        while domain.advance_slot_release().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let lent = domain.idle_class.taken();
        assert!(lent || idle_cache(&domain) == 0, "{backend:?}: no slot idles, and its cache lends nothing and holds nothing");
        let changes = domain.resources.ledgers().changes().clone();
        changes.strict();
        let expected = match lent {
            true => crate::domain::Yielded::Released { released: 0, returned: 0 },
            false => crate::domain::Yielded::Nothing,
        };
        assert_eq!(
            domain.release_yielded(&mut bindings, crate::CompletionWake::new(|| {})).unwrap(),
            expected,
            "{backend:?}: nothing left to release, a cache still lending is let go at once"
        );
        assert_eq!(idle_cache(&domain), 0, "{backend:?}: the cache is let go");
    }
}

/// A group opening while a closed group's idle slots are being released
/// claims its whole class: the released slots are not its, their cache
/// goes with their release, allocated until it ends, and none of it is
/// counted twice.
#[test]
fn a_group_opening_during_a_slot_release_claims_its_whole_class() {
    use crate::memory::ledger::{Frees, Relief, ReliefBoundary};
    let graph_slots = |domain: &crate::domain::ExecutorDomain<_>| -> u64 {
        domain.resources.ledgers().device().entries().into_iter().filter(|entry| entry.holding == Holding::Cache(CacheKind::GraphSlots)).map(|entry| entry.releasing).sum()
    };
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let (places, first) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(places, 3, "{backend:?}");
        domain.close_group().unwrap();
        let idle = idle_cache(&domain);
        assert!(idle > 0, "{backend:?}");
        let ledger = domain.resources.ledgers().device().clone();
        let need = ledger.estimate().cache();
        let plan = ledger.plan_relief(need, Relief::CacheOnly, Frees::Room).expect("cache covers idle slots");
        ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight));
        assert_eq!(
            domain.release_yielded(&mut bindings, crate::CompletionWake::new(|| {})).unwrap(),
            crate::domain::Yielded::Pending,
            "{backend:?}"
        );
        assert_eq!(graph_slots(&domain), idle, "{backend:?}: the taken slots stay allocated while they release");
        let (places, claims) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(places, 3, "{backend:?}");
        assert_eq!(claims, first, "{backend:?}: the class claims every slot it grows again");
        while domain.advance_slot_release().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(graph_slots(&domain), 0, "{backend:?}: freed with the release");
    }
}

/// A group whose class takes a closed group's idle slots up again and
/// grows past them, where free room is short of that growth: its claim
/// yields cache, and the idle slots, worth nothing, would yield first. They
/// are the class's own: committed before its growth is claimed, the claim
/// never takes them (it panicked as the class turned them committed, "idle
/// slots' cache taken in process as their class opens"). The group runs
/// with what yields beside them, and the slots stay whole, idle again where
/// it gets nothing.
#[test]
fn a_class_opening_short_of_room_never_takes_its_own_idle_slots() {
    use crate::memory::ledger::PoolClass;
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        let (places, _) = opened(&mut domain, &mut bindings, 1);
        assert_eq!(places, 2, "{backend:?}");
        domain.close_group().unwrap();
        let idle = idle_cache(&domain);
        assert!(idle > 0, "{backend:?}: the closed class idles as cache");
        // A class of three places grows a place's slots past the idle two.
        let device = domain.domain.device().clone();
        let demand = super::class_demand(&domain.execution, &domain.resources, &*domain.family, &device, 3, None).unwrap();
        let (grows, _) = domain.resources.ledgers().placed(&device, demand);
        assert!(grows > 0, "{backend:?}: a third place grows slots");
        // Another holding takes every byte of free room, none of the cache:
        // the most the ledger backs from free room alone.
        let ledger = domain.resources.ledgers().device().clone();
        let backs = |bytes| ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, bytes)).is_ok();
        let (mut low, mut high) = (0u64, 1u64 << 50);
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if backs(mid) {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        let room = ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, low)).unwrap();
        // And the spare granules, which yield before the idle slots: the
        // growth's claim then yields the idle slots, worth nothing, before
        // the bank.
        let spare = ledger.estimate().cache_of(CacheKind::Spare);
        let (granules, _) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), crate::memory::ledger::CommittedKind::Scratch, std::num::NonZeroU64::MIN, spare));
        assert_eq!(idle_cache(&domain), idle, "{backend:?}: the room and spare granules alone were taken");
        let (places, claims) = opened(&mut domain, &mut bindings, 2);
        assert!(!domain.idle_class.taken(), "{backend:?}: the class's claim took none of its own slots");
        match places {
            1 => assert_eq!(idle_cache(&domain), idle, "{backend:?}: unopened, the slots idle whole"),
            _ => assert!(idle_cache(&domain) == 0 && !claims.is_empty(), "{backend:?}: opened, the class holds its slots: {claims:?}"),
        }
        drop((room, granules));
    }
}

/// A group opening where nothing yields runs with one place: its class is
/// optional, never preempting a sequence and never refused.
#[test]
fn a_group_opens_with_one_place_where_nothing_yields() {
    use crate::memory::ledger::CommittedKind;
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        // Yield the initial idle state slab first so multi-slab VMM blocks
        // (e.g. CUDA 2 MiB blocks holding a single 64 KiB slab) do not release
        // new free room during `open_group`'s own `yield_state()`.
        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let ledger = domain.resources.ledgers().device().clone();
        // Another holding takes every byte that yields at once.
        let (_all, _) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::Scratch, std::num::NonZeroU64::new(1).unwrap(), u64::MAX));
        let (held, claims) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(held, 1, "{backend:?}: no room, one place");
        assert!(claims.is_empty(), "{backend:?}: {claims:?}");
    }
}

/// A drafted sequence's state claim reaches its position, the rows the
/// group advances it and its drafter's draft depth, the most speculative
/// rows its head adds; an undrafted one's, its position and rows.
#[test]
fn a_drafted_sequences_claim_covers_its_draft_depth() {
    use crate::PlannedMethod;
    let mtp = PlannedMethod::Mtp { greedy_proposals: 3, sampled_proposals: 2, widths: crate::DraftWidths::Adaptive };
    assert_eq!(mtp.draft_rows(), 3);
    assert_eq!(super::claimed_through(40, 5, mtp), 40 + 5 + 3);
    assert_eq!(super::claimed_through(40, 5, PlannedMethod::Plain), 40 + 5);
}

/// A drafted domain's provision claims each sequence's state through its
/// position, the rows the group advances it and the draft depth, sized
/// over the history domains of both its stores: an MTP head's own beside
/// the target's.
#[test]
fn a_drafted_domains_provision_claims_through_its_draft_depth_in_both_stores() {
    use super::super::fixtures::{fixture_over, limits, tiny_definition, tiny_manifest};
    use crate::memory::ledger::LoadShape;
    let definition = crate::planning::fixtures::with_mtp_head(tiny_definition());
    let manifest = tiny_manifest(&definition);
    let method = crate::PlannedMethod::Mtp { greedy_proposals: 2, sampled_proposals: 1, widths: crate::DraftWidths::Adaptive };
    let (mut domain, mut bindings) =
        fixture_over(definition, manifest, limits(2, 1, false), method, None, false, crate::platform::DeviceRequest::Automatic);
    let request = crate::RequestId(7);
    domain.install_input(request, magnitude_family_contracts::PreparedModelInput::continuation_only()).unwrap();
    assert!(domain.open_served(&mut bindings, request, None).unwrap().is_empty());
    let rows = 2;
    let prefill = crate::Operation::Forward {
        request,
        kind: crate::WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); rows],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        front: Vec::new(),
        chain: None,
        committed: rows,
        prime: None,
    };
    domain.provision(&mut bindings, &[prefill], None).unwrap();
    let through = (rows + method.draft_rows()) as u64;
    let state = &domain.resident(request).unwrap().claim;
    assert_eq!(state.through(), through, "the claim reaches the rows and the draft depth");
    let shape = LoadShape::of(&domain.execution);
    let resources = domain.execution.resources();
    let head = resources.head_state().expect("an MTP head keeps its own history");
    let domains = shape.stores.iter().map(|store| store.domains.len()).collect::<Vec<_>>();
    assert_eq!(domains, [resources.target_state().history.len(), head.history.len()], "both stores' domains");
    let context = resources.target_state().context_rows as u64;
    assert_eq!(state.rows(), context + method.draft_rows() as u64, "the served open reserved the whole context, draft depth and all");
    assert_eq!(state.bytes(), shape.state_bytes(state.rows()), "the reservation holds both stores' pages through its rows");
}

/// A reservation draws on what the request slot holds first and gives
/// back exactly what it drew as it closes; one opened beside it draws what
/// is left, and the rest from free room.
#[test]
fn a_reservation_draws_the_slot_first_and_gives_back_what_it_drew() {
    use super::super::fixtures::{fixture_over, limits, tiny_definition, tiny_manifest};
    use crate::memory::ledger::CommittedKind;
    let (mut domain, mut bindings) = fixture_over(
        tiny_definition(),
        tiny_manifest(&tiny_definition()),
        limits(2, 1, false),
        crate::PlannedMethod::Plain,
        None,
        false,
        crate::platform::DeviceRequest::Automatic,
    );
    let (first, second) = (crate::RequestId(1), crate::RequestId(2));
    let [slot] = committed_of(&domain, CommittedKind::RequestSlot)[..] else { panic!("one request slot") };
    for request in [first, second] {
        domain.install_input(request, magnitude_family_contracts::PreparedModelInput::continuation_only()).unwrap();
        assert!(domain.open_served(&mut bindings, request, None).unwrap().is_empty());
    }
    let reserved = domain.resident(first).unwrap().claim.bytes();
    assert_eq!(domain.resident(second).unwrap().claim.bytes(), reserved, "both reserved their whole requests");
    let drawn = slot.min(reserved);
    let left = slot - drawn;
    assert_eq!(committed_of(&domain, CommittedKind::RequestSlot), [left - left.min(reserved)], "each drew what the slot held, the first first");
    domain.close(second).unwrap();
    assert_eq!(committed_of(&domain, CommittedKind::RequestSlot), [left], "the second gave back what it drew");
    domain.close(first).unwrap();
    assert_eq!(committed_of(&domain, CommittedKind::RequestSlot), [slot], "the first gave back the rest");
}

/// An open refused for room holds nothing and yields nothing: the retained
/// prefixes' cache is the same after it, and it opens once room frees.
#[test]
fn an_open_refused_short_keeps_the_prefix_cache() {
    use super::super::fixtures::{fixture_over, limits, tiny_definition, tiny_manifest};
    use crate::memory::ledger::{CacheKind, CommittedKind};
    let (mut domain, mut bindings) = fixture_over(
        tiny_definition(),
        tiny_manifest(&tiny_definition()),
        limits(2, 1, false),
        crate::PlannedMethod::Plain,
        None,
        false,
        crate::platform::DeviceRequest::Automatic,
    );
    let (holder, refused) = (crate::RequestId(1), crate::RequestId(2));
    for request in [holder, refused] {
        domain.install_input(request, magnitude_family_contracts::PreparedModelInput::continuation_only()).unwrap();
    }
    assert!(domain.open_served(&mut bindings, holder, None).unwrap().is_empty());
    let ledger = domain.resources.ledgers().device().clone();
    let _prefix = ledger.cache(CacheKind::Prefix, 4096, crate::memory::ledger::Reclaim::Unbacked).expect("the prefix fits");
    let (room, _) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::Scratch, std::num::NonZeroU64::new(1).unwrap(), u64::MAX));
    // Also claim any in-pool spare slabs already backed inside `holder`'s live
    // multi-slab VMM block (e.g. CUDA 2 MiB block holding a single 64 KiB slab),
    // which non-pooled `Scratch` cannot reclaim but another `PoolClass::HistoryState`
    // request could otherwise sub-allocate in place.
    let state_spare = ledger.estimate().cache_of(CacheKind::Spare);
    let state_pin = (state_spare > 0).then(|| {
        ledger
            .change(|keeping| ledger.claim(&keeping.claims(), crate::memory::ledger::Need::RequestSlot { bytes: state_spare }))
            .expect("pin remaining in-pool state spare slabs")
    });
    assert!(
        matches!(domain.open_served(&mut bindings, refused, None), Err(crate::domain::DomainError::Capacity(_))),
        "nothing is left for a second request"
    );
    assert!(domain.resident(refused).is_none(), "a refused open holds nothing");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), 4096, "a refused open yields no prefix");
    drop((state_pin, room));
    assert!(domain.open_served(&mut bindings, refused, None).unwrap().is_empty(), "it opens once room frees");
}

/// A component's import, made under its claim and marked allocated, is the
/// process's memory at the next reading, never others': a 1 GB head import
/// with the bank at its floor and free room under 1 GB raises no guarantee
/// and unloads nothing.
#[test]
fn an_imports_bytes_are_never_others_memory() {
    use crate::memory::{ClaimDemand, ledger::CommittedKind};
    const GB: u64 = 1 << 30;
    for backend in bank_backends() {
        // The bank's one committed row is its floor: it holds no cache.
        let (domain, _bindings) = banked_chain(backend, 4, 1);
        let ledger = domain.resources.ledgers().device();
        let start = std::time::Instant::now();
        let others = GB;
        let total = ledger.estimate().committed() + ledger.estimate().cache() + GB + GB / 2 + others;
        let read = |tick: u32| {
            let process = ledger.estimate().allocated();
            let at = start + std::time::Duration::from_millis(100) * tick;
            ledger.read(ledger.sampled(at), Reading::device(total, total - others - process, NO_LAG));
        };
        read(1);
        read(2);
        assert_eq!(ledger.estimate().cache(), ledger.estimate().cache_of(CacheKind::Spare), "{backend:?}: the bank is at its floor");
        let guarantee = ledger.estimate().guarantee();
        let changes = domain.resources.ledgers().changes().clone();
        let import = changes
            .change(|keeping| domain.claim_growth(&keeping.claims(), CommittedKind::Component, ClaimDemand { device: GB, ..Default::default() }))
            .expect("the import fits");
        import.made();
        read(3);
        let after = ledger.estimate();
        assert_eq!(after.others(), others, "{backend:?}: the import read as others' memory");
        assert!(after.free() < GB, "{backend:?}: free room is under the import");
        assert_eq!(after.guarantee(), guarantee, "{backend:?}: the import raised the guarantee");
        assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none_or(|shortage| !shortage.response.unload), "{backend:?}: the import unloads the model");
        drop(import);
    }
}

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// A store's ledger, read at 64 GiB total and `available`, `at` ms after
/// `epoch`, one instant fixed per test: the readings' spacing is the
/// scripted one, whatever the host's load does between them.
fn read_at(ledger: &crate::memory::ledger::Ledger, epoch: std::time::Instant, available: u64, at: u64) {
    ledger.read(ledger.sampled(epoch + std::time::Duration::from_millis(at)), Reading::device(64 * GIB, available, NO_LAG));
}

/// A load's ledger with 1 GiB free beside the bank at its floor, a
/// request of more than 800 MiB reserved from its slot, and the stores'
/// slabs as the load started: the slot and the reservation, the floor's
/// claim with the records pool's entry that allocates its granules and
/// the state pool's entry, and the slabs.
fn grown_rows() -> (
    crate::memory::ledger::Ledgers,
    crate::memory::ledger::Ledger,
    (crate::memory::ledger::Claim, std::sync::Arc<dyn seismic::memory::Entry>, std::sync::Arc<dyn seismic::memory::Entry>),
    (crate::memory::ledger::Claim, crate::memory::ledger::Reservation),
    super::StateSlabs,
    std::time::Instant,
) {
    use crate::memory::ledger::{LoadShape, Need};
    let component = magnitude_state::ComponentDescriptor::new(
        magnitude_state::LayerRef::Target(0),
        magnitude_state::CodecSpec::dense(seismic::DType::F32, 1024, 1024),
        1,
    )
    .expect("a component");
    let domains = vec![magnitude_state::HistoryDomainLayout::Token { components: vec![component] }];
    let shape = std::sync::Arc::new(LoadShape { stores: vec![crate::memory::ledger::StoreShape::paged(domains, 1 << 20, 16)] });
    // Its changes are stamped at the epoch, before every scripted reading
    // after the first: on the process's clock, a change made more than a
    // reading's offset after the epoch (a loaded host) postdates that
    // reading, which then counts the change's bytes as not yet read.
    let epoch = std::time::Instant::now();
    let scope = crate::memory::ledger::Ledgers::scripted(move || epoch);
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape);
    read_at(&ledger, epoch, 2 * GIB, 0);
    let records = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(GIB).expect("a block")).blocks;
    let pool = ledger.pool_block(crate::memory::ledger::PoolClass::HistoryState, std::num::NonZeroU64::new(16 * MIB).expect("a block")).blocks;
    let floor = ledger.change(|keeping| ledger.claim(&keeping.claims(), Need::BankFloor { bytes: GIB })).expect("the floor fits");
    ledger.change(|_| { let entry = &records; entry.take(&entry.change(), GIB, seismic::memory::Wiring::Pageable) }).expect("the pool backs the floor");
    read_at(&ledger, epoch, GIB, 1);
    assert_eq!(ledger.estimate().free(), GIB, "1 GiB free beside the bank at its floor");
    let sequence = crate::RequestId(1);
    let rows = (1..).map(|pages: u64| pages * 1024).find(|rows| ledger.bytes(&Need::Request { sequence, rows: *rows }) >= 800 * MIB).expect("a history past 800 MiB");
    let slot = ledger.change(|keeping| ledger.claim(&keeping.claims(), Need::RequestSlot { bytes: ledger.bytes(&Need::Request { sequence, rows }) })).expect("the slot fits");
    let reservation = ledger.change(|keeping| ledger.reserve(&keeping.claims(), &slot, sequence, rows)).expect("the request draws its slot");
    (scope, ledger, (floor, records, pool), (slot, reservation), super::StateSlabs::default(), epoch)
}

/// A state growth's slabs are the request's reservation: with 1 GiB free
/// and the bank at its floor, an 800 MiB growth past its rows is held
/// whole, its rows by their reservation and only the slab's rounding past
/// them anew, as spare, never the rows' bytes twice.
#[test]
fn a_state_growth_is_not_admitted_beside_its_own_rows() {
    use crate::memory::ledger::CacheKind;
    let (_scope, ledger, (_floor, _records, pool), (slot, rows), mut slabs, _epoch) = grown_rows();
    let committed = slot.bytes() + rows.bytes();
    ledger.change(|_| slabs.settle(&ledger, (0, 0, 0, committed), (0, 0, 0, 0)));
    let growth = rows.bytes() + 16 * MIB;
    ledger.change(|keeping| slabs.reserve(&keeping.claims(), &ledger, growth, 0)).expect("the growth past the rows fits free room");
    ledger.change(|_| { let entry = &pool; entry.take(&entry.change(), growth, seismic::memory::Wiring::Pageable) }).expect("the pool backs the growth");
    ledger.change(|_| slabs.settle(&ledger, (growth, rows.bytes(), rows.bytes(), committed), (0, 0, 0, 0)));
    assert_eq!(ledger.estimate().cache_of(CacheKind::Spare), 16 * MIB, "only the slab's excess is held anew");
    // A second growth past rows already backed is all spare, and refused
    // past free room.
    assert!(ledger.change(|keeping| slabs.reserve(&keeping.claims(), &ledger, GIB, 0)).is_err());
}

/// After a reading, a request's state bytes are the process's own, never
/// other programs' memory: allocating them moves others nothing.
#[test]
fn a_sequences_state_is_never_read_as_others_memory() {
    let (_scope, ledger, (_floor, _records, pool), (slot, rows), mut slabs, epoch) = grown_rows();
    let others = ledger.estimate().others();
    let committed = slot.bytes() + rows.bytes();
    ledger.change(|_| slabs.settle(&ledger, (0, 0, 0, committed), (0, 0, 0, 0)));
    let growth = rows.bytes() + 16 * MIB;
    ledger.change(|keeping| slabs.reserve(&keeping.claims(), &ledger, growth, 0)).expect("the growth fits");
    ledger.change(|_| { let entry = &pool; entry.take(&entry.change(), growth, seismic::memory::Wiring::Pageable) }).expect("the pool backs the growth");
    ledger.change(|_| slabs.settle(&ledger, (growth, rows.bytes(), rows.bytes(), committed), (0, 0, 0, 0)));
    read_at(&ledger, epoch, GIB - growth, 2);
    assert_eq!(ledger.estimate().others(), others, "the state's bytes read as the process's own");
    // Closed, its rows' slab bytes stay the process's: the slot's room.
    drop(rows);
    ledger.change(|_| slabs.settle(&ledger, (growth, 0, 0, slot.bytes()), (0, 0, 0, 0)));
    read_at(&ledger, epoch, GIB - growth, 3);
    assert_eq!(ledger.estimate().others(), others, "a closed request's slabs read as the process's own");
}

/// When `claim_group_class` hits a capacity refusal after partially allocating
/// slots, fitting each claim and idling the non-zero claims into `IdleClass`
/// converts them to `CacheKind::GraphSlots` instead of stranding them as
/// `CommittedKind::GroupClass`.
#[test]
fn partial_group_class_refusal_idles_allocated_claims_as_graph_slots() {
    use crate::memory::ledger::{CacheKind, CommittedKind};
    let (_scope, ledger, _pools, _res, _slabs, _epoch) = grown_rows();
    let before_allocated = ledger.estimate().allocated();
    let partial = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, 128 * MIB))
        .expect("room for group class");
    let unallocated = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, 64 * MIB))
        .expect("room for second store claim");
    // Simulate partial allocation of 32 MiB on the first claim and 0 on the second.
    ledger
        .change(|_| partial.entry().take(&partial.entry().change(), 32 * MIB, seismic::memory::Wiring::Pageable))
        .expect("partial allocation admitted");
    let mut idle_class = super::IdleClass::default();
    let noop_dev = crate::memory::ledger::LocalReclaimer::new(|_, _| Ok(crate::memory::ledger::ReclaimOutcome::AtFloor));
    let noop_host = crate::memory::ledger::LocalReclaimer::new(|_, _| Ok(crate::memory::ledger::ReclaimOutcome::AtFloor));
    idle_class.attach_reclaimers(ledger.store(), noop_dev, noop_host);
    ledger.change(|_| {
        let mut claims = vec![partial, unallocated];
        claims.iter_mut().for_each(crate::memory::ledger::Claim::fit_allocated);
        let allocated: Vec<_> = claims.into_iter().filter(|claim| claim.bytes() > 0).collect();
        assert_eq!(allocated.len(), 1, "zero-byte unallocated claim drops without idling");
        idle_class.idle(None, allocated);
    });
    let est = ledger.estimate();
    assert_eq!(est.cache_of(CacheKind::GraphSlots), 32 * MIB, "partially allocated slots idle as GraphSlots cache");
    assert_eq!(est.allocated(), before_allocated + 32 * MIB);
    let released = idle_class.release();
    assert_eq!(released.len(), 1);
    ledger.change(|_| {
        let cached = &released[0];
        cached.entry().freed(&cached.entry().change(), 32 * MIB, seismic::memory::Wiring::Pageable);
    });
    drop(released);
    assert_eq!(ledger.estimate().cache_of(CacheKind::GraphSlots), 0);
}

/// When the elastic bank holds slots above its floor and free VRAM alone cannot
/// cover a merged prompt group's `class_demand`, `open_group` /
/// `claim_group_class` synchronously reclaims elastic bank slabs back to the
/// OS/driver to preserve merged `group_places` instead of collapsing to `1`,
/// and subsequent bank growth (`PoolClass::Records`) never cannibalizes warm
/// `CacheKind::GraphSlots`.
#[test]
fn open_group_reclaims_elastic_bank_and_bank_growth_preserves_warm_graph_slots() {
    use crate::domain::ProgramFamily;
    use crate::memory::ledger::{CacheKind, PoolClass};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        // Yield the initial idle state slab so multi-slab VMM blocks (CUDA 2 MiB,
        // Vulkan 22 MiB) do not leave un-reclaimable `Pool(State)` spare that
        // would cause `_spare_pin` to fall through and reclaim a bank slot early.
        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while (domain.resources.releasing_slots() || domain.state_pools().any(|pool| pool.releasing()))
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let _ = domain.advance_slot_release();
            let _ = domain.advance_state_pool_release();
        }
        let _ = domain.advance_slot_release();
        let _ = domain.advance_state_pool_release();
        let ledger = domain.resources.ledgers().device().clone();
        let device = domain.domain.device().clone();
        let demand = super::class_demand(&domain.execution, &domain.resources, &*domain.family, &device, 3, None).unwrap();
        let (on_device, _) = domain.resources.ledgers().placed(&device, demand);
        assert!(on_device > 0, "{backend:?}: 3-place class requires device bytes");

        let slots_before = domain.family.expert_bank().expect("banked fixture").slots();
        let bank_cache_before = ledger.estimate().cache_of(CacheKind::Bank);
        assert!(slots_before > 1 && bank_cache_before > 0, "{backend:?}: bank starts above floor");

        // Drain reclaimable spare granules, then tighten the device budget via
        // a synthetic reading so free room is zero while leaving all elastic
        // bank slots untouched (unlike `claim_at(..., Scratch, free_now)`,
        // which crosses discrete CUDA's `admission_reserve_ceiling` and
        // proactively reclaims `CacheKind::Bank` before `open_group` runs).
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let est = ledger.estimate();
        let held_now = est.budget().saturating_sub(est.free());
        let target_budget = held_now.max(est.allocated());
        let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
        ledger.read(
            ledger.sampled(at),
            Reading::device(target_budget, target_budget.saturating_sub(est.allocated()), NO_LAG),
        );
        assert_eq!(
            domain.family.expert_bank().expect("banked fixture").slots(),
            slots_before,
            "{backend:?}: tightening budget must leave bank slots untouched before open_group",
        );
        assert!(
            ledger.estimate().free() < on_device,
            "{backend:?}: free room ({}) must be below class_demand ({on_device})",
            ledger.estimate().free(),
        );

        let (places, claims) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(places, 3, "{backend:?}: open_group reclaimed elastic bank slots instead of collapsing to 1");
        assert!(!claims.is_empty(), "{backend:?}");
        let slots_after = domain.family.expert_bank().expect("banked fixture").slots();
        assert!(
            slots_after < slots_before,
            "{backend:?}: elastic bank slots must shrink synchronously ({slots_before} -> {slots_after})"
        );

        // Closing the group keeps the warm class in `CacheKind::GraphSlots`;
        // a subsequent elastic bank growth (`PoolClass::Records`) must NEVER
        // cannibalize `CacheKind::GraphSlots`.
        domain.close_group().unwrap();
        let warm_idle = idle_cache(&domain);
        assert!(warm_idle > 0, "{backend:?}: warm class idles as GraphSlots");
        let _ = ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, warm_idle));
        assert!(
            !domain.idle_class.taken(),
            "{backend:?}: bank growth must never cannibalize warm GraphSlots"
        );
        assert_eq!(idle_cache(&domain), warm_idle, "{backend:?}: warm GraphSlots remain intact");
    }
}

/// When an elastic bank is already wholly resident (`all_whole_published()`),
/// `open_group` has zero streaming misses to amortize: under tight headroom
/// where multi-place chaining (`places > 1`) would otherwise evict
/// `CacheKind::Bank`, `claim_group_class` steps down `places` instead of
/// shrinking the bank out of `RunStage::Resident`.
#[test]
fn open_group_whole_bank_preserves_bank_slots_under_pressure() {
    use crate::domain::ProgramFamily;
    use crate::memory::ledger::CacheKind;

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while (domain.resources.releasing_slots() || domain.state_pools().any(|pool| pool.releasing()))
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let _ = domain.advance_slot_release();
            let _ = domain.advance_state_pool_release();
        }
        let _ = domain.advance_slot_release();
        let _ = domain.advance_state_pool_release();

        crate::domain::fixtures::fake_bank(&domain).set_all_whole(true);

        let ledger = domain.resources.ledgers().device().clone();
        let slots_before = domain.family.expert_bank().expect("banked fixture").slots();
        let bank_cache_before = ledger.estimate().cache_of(CacheKind::Bank);
        assert!(slots_before > 1 && bank_cache_before > 0, "{backend:?}: bank starts above floor");

        // Tighten device headroom via a synthetic reading so multi-place
        // chaining would have to evict `CacheKind::Bank`, without triggering
        // proactive discrete-reserve reclaim during test setup.
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let est = ledger.estimate();
        let held_now = est.budget().saturating_sub(est.free());
        let target_budget = held_now.max(est.allocated());
        let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
        ledger.read(
            ledger.sampled(at),
            Reading::device(target_budget, target_budget.saturating_sub(est.allocated()), NO_LAG),
        );
        assert_eq!(
            domain.family.expert_bank().expect("banked fixture").slots(),
            slots_before,
            "{backend:?}: tightening budget must leave whole bank slots untouched before open_group",
        );

        let (places, claims) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(
            places, 1,
            "{backend:?}: whole bank skips optional multi-place GroupClass instead of evicting bank slots"
        );
        assert!(claims.is_empty(), "{backend:?}: no GroupClass claim should evict whole bank");
        assert!(
            domain.group_class.is_none(),
            "{backend:?}: whole bank skips optional multi-place GroupClass instead of evicting bank slots"
        );
        assert_eq!(
            domain.family.expert_bank().expect("banked fixture").slots(),
            slots_before,
            "{backend:?}: whole bank slots must remain untouched"
        );
    }
}

/// Regression test (RTX 5090 NemoChonk V3 Root Cause B):
/// When an elastic expert bank is 100% resident (`all_whole_published() == true`)
/// on a store with a discrete reserve band (`admission_reserve_ceiling() < budget()`):
/// 1. `fitting_prefill_rows` excludes `CacheKind::Bank` and measures against
///    `admission_reserve_ceiling()`, stepping down `512 -> 256` instead of
///    overshooting into bank eviction.
/// 2. `claim_group_class` for a shrinkable 1-place prefill (`> VERIFY_ROWS`)
///    refuses (`Err(DomainError::Capacity)`) with ZERO `CacheKind::Bank`
///    evictions instead of calling `claim_at` and kicking the bank out of
///    `RunStage::Resident`, and `smaller_prefill_rows` steps down cleanly to
///    the bucket that fits below `admission_reserve_ceiling()`.
/// 3. Streamed/partial banks (`all_whole_published() == false`) are unaffected.
#[test]
fn whole_bank_resident_defends_bank_below_admission_reserve_ceiling_in_fitting_and_claim() {
    use crate::domain::ProgramFamily;
    use crate::memory::ledger::CacheKind;

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        let per_row: u64 = 256 * 1024; // 512 rows = 128 MiB, 256 rows = 64 MiB, 16 rows = 0
        domain.with_family_mut(|f| f.prefill_arena_bytes_per_row = per_row);

        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while (domain.resources.releasing_slots() || domain.state_pools().any(|pool| pool.releasing()))
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let _ = domain.advance_slot_release();
            let _ = domain.advance_state_pool_release();
        }
        let _ = domain.advance_slot_release();
        let _ = domain.advance_state_pool_release();

        let ledger = domain.resources.ledgers().device().clone();
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );

        let slots_before = domain.family.expert_bank().expect("banked fixture").slots();
        let bank_cache = ledger.estimate().cache_of(CacheKind::Bank);
        assert!(slots_before > 1 && bank_cache > 0, "{backend:?}: bank starts above floor");

        // Open a real discrete reserve band (`admission_reserve_ceiling() < budget()`)
        // and fill committed occupancy to `admission_reserve_ceiling() - 80 MiB`
        // so reserve-bounded room is ~80 MiB (fits 256-row = 64 MiB, rejects
        // 512-row = 128 MiB) while `est.free()` is still >> 128 MiB!
        let est0 = ledger.estimate();
        let base = est0.held_now().max(est0.physical_resident());
        let desired_reserve_room: u64 = 70 * 1024 * 1024;
        let probe_total = base.saturating_add(4 * 1024 * 1024 * 1024);
        let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
        crate::domain::fixtures::read_device_with_pressure_reserve(&domain, probe_total, at);
        let probe_est = ledger.estimate();
        assert!(
            probe_est.admission_reserve_ceiling() < probe_est.budget(),
            "{backend:?}: discrete reserve policy must open admission_reserve_ceiling < budget"
        );
        let filler_bytes = probe_est
            .admission_reserve_ceiling()
            .saturating_sub(probe_est.held_now().max(probe_est.physical_resident()))
            .saturating_sub(desired_reserve_room);
        let _filler = crate::domain::fixtures::take_committed_pageable(&domain, filler_bytes);
        let est = ledger.estimate();
        let actual_reserve_room = est
            .admission_reserve_ceiling()
            .saturating_sub(est.held_now().max(est.physical_resident()));
        assert!(
            actual_reserve_room >= 64 * 1024 * 1024 && actual_reserve_room < 128 * 1024 * 1024,
            "{backend:?}: reserve room ({actual_reserve_room}) must sit between 64 MiB and 128 MiB"
        );
        assert!(
            est.free() > 128 * 1024 * 1024,
            "{backend:?}: free room ({}) must exceed 128 MiB so only admission_reserve_ceiling bounds 512 rows",
            est.free()
        );

        let make_prefill = |rows: usize| crate::Operation::Forward {
            request: crate::RequestId(91),
            kind: crate::WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); rows],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            chain: None,
            committed: rows,
            prime: None,
        };

        // 1. Mark bank 100% resident (`all_whole_published() == true`):
        //    `fitting_prefill_rows(512)` must step down to 256 (not 512).
        crate::domain::fixtures::fake_bank(&domain).set_all_whole(true);
        assert_eq!(
            domain.fitting_prefill_rows(512),
            256,
            "{backend:?}: whole-bank fitting_prefill_rows must exclude CacheKind::Bank and respect admission_reserve_ceiling"
        );

        // 2. Attempting to open a 512-row prefill class directly must refuse with
        //    `DomainError::Capacity` and evict ZERO bank slots, and
        //    `smaller_prefill_rows` must step cleanly to 256.
        let op_512 = [make_prefill(512)];
        let err = domain
            .open_group(&mut bindings, &op_512)
            .expect_err("512-row prefill above admission_reserve_ceiling must refuse rather than evict whole bank");
        let available = match err {
            crate::DomainError::Capacity(cap) => cap.available,
            other => panic!("{backend:?}: expected Capacity refusal, got {other:?}"),
        };
        assert_eq!(
            domain.family.expert_bank().expect("banked fixture").slots(),
            slots_before,
            "{backend:?}: whole bank must suffer ZERO evictions on oversized prefill refusal"
        );
        assert_eq!(
            domain.smaller_prefill_rows(&op_512, available),
            Some(256),
            "{backend:?}: reactive ShrinkPrefill must step 512 -> 256"
        );

        // 3. Opening the stepped-down 256-row prefill succeeds with ZERO bank evictions.
        domain
            .open_group(&mut bindings, &[make_prefill(256)])
            .expect("256-row prefill within admission_reserve_ceiling must succeed");
        assert_eq!(
            domain.family.expert_bank().expect("banked fixture").slots(),
            slots_before,
            "{backend:?}: 256-row prefill must preserve 100% resident bank"
        );
        domain.close_group().unwrap();
        domain.release_idle_class_now().unwrap();

        // 4. Control: streamed/partial bank (`all_whole_published() == false`) is
        //    unaffected and may reclaim bank cache for a 512-row prefill when
        //    `free + bank_cache >= 128 MiB`.
        crate::domain::fixtures::fake_bank(&domain).set_all_whole(false);
        if est.free().saturating_add(bank_cache) >= 128 * 1024 * 1024 {
            assert_eq!(
                domain.fitting_prefill_rows(512),
                512,
                "{backend:?}: streamed/partial bank keeps full 512-row fitting"
            );
        }
    }
}

/// Regression test (RTX 5090 NemoChonk V3 Root Cause C):
/// When a warm `IdleClass` holds a 1-place prefill arena and a subsequent
/// prompt group upgrades `places` (e.g. `1 -> 3`), `open_group_capped` must
/// release `IdleClass` BEFORE claiming the multi-place class so `old + new`
/// are never double-counted on the ledger (preventing spurious bank eviction).
#[test]
fn open_group_releases_idle_class_on_places_upgrade_without_double_counting() {
    use crate::domain::ProgramFamily;
    use crate::memory::ledger::CacheKind;

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
        let per_row: u64 = 64 * 1024; // 64 rows -> 4 MiB 1-place arena
        domain.with_family_mut(|f| f.prefill_arena_bytes_per_row = per_row);

        domain.shrink_state(&mut bindings, crate::CompletionWake::new(|| {})).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while (domain.resources.releasing_slots() || domain.state_pools().any(|pool| pool.releasing()))
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let _ = domain.advance_slot_release();
            let _ = domain.advance_state_pool_release();
        }
        let _ = domain.advance_slot_release();
        let _ = domain.advance_state_pool_release();

        let prefill_64 = crate::Operation::Forward {
            request: crate::RequestId(92),
            kind: crate::WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            chain: None,
            committed: 64,
            prime: None,
        };

        // 1. Open a 1-place prefill class (no planned successors) and close into IdleClass.
        domain.open_group(&mut bindings, &[prefill_64.clone()]).unwrap();
        assert_eq!(domain.group_places().get(), 1);
        domain.close_group().unwrap();
        assert_eq!(
            domain.idle_class.held_places().map(std::num::NonZeroUsize::get),
            Some(1),
            "{backend:?}: 1-place prefill class must idle in IdleClass"
        );
        let idle_bytes = domain.idle_class.bytes();

        // 2. Compute exact 3-place demand and tighten budget so
        //    `reserve_room_before_release + idle_bytes` fits 3 places cleanly,
        //    while `reserve_room_before_release` alone (if `idle_class` were NOT
        //    released first) would double-count `idle_bytes + on_device_3` and
        //    evict `CacheKind::Bank`!
        let ledger = domain.resources.ledgers().device().clone();
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let device = domain.domain.device().clone();
        let demand_3 =
            super::class_demand(&domain.execution, &domain.resources, &*domain.family, &device, 3, None).unwrap();
        let (on_device_3, _) = domain.resources.ledgers().placed(&device, demand_3);
        assert!(on_device_3 > 0, "{backend:?}: 3-place class needs device bytes");

        let est = ledger.estimate();
        let reserve_band = est.budget().saturating_sub(est.admission_reserve_ceiling());
        let base_without_idle = est
            .held_now()
            .max(est.physical_resident())
            .saturating_sub(idle_bytes);
        let target_budget = base_without_idle
            .saturating_add(on_device_3)
            .saturating_add(reserve_band);
        let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
        for tick in 0..2u64 {
            let est = ledger.estimate();
            let sample_at = at + std::time::Duration::from_millis(100 * tick);
            ledger.read(
                ledger.sampled(sample_at),
                Reading::device(target_budget, target_budget.saturating_sub(est.allocated()), NO_LAG),
            );
        }

        let slots_before = domain.family.expert_bank().expect("banked fixture").slots();
        // 3. Upgrade 1 -> 3 places: must release 1-place IdleClass first, open 3 places
        //    without double-counting, and leave bank slots untouched.
        let (places, claims) = opened(&mut domain, &mut bindings, 2);
        assert_eq!(places, 3, "{backend:?}: 1 -> 3 upgrade must open full 3 places after releasing IdleClass");
        assert!(!claims.is_empty(), "{backend:?}");
        assert_eq!(
            domain.idle_class.held_places(),
            None,
            "{backend:?}: 1-place IdleClass must be released before upgrading to 3 places"
        );
        assert_eq!(
            domain.family.expert_bank().expect("banked fixture").slots(),
            slots_before,
            "{backend:?}: releasing 1-place IdleClass before 1 -> 3 upgrade must prevent spurious bank eviction"
        );
    }
}
