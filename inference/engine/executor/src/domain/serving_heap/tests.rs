//! The bank's derived target on a reservation-backed bank, read from its
//! device's ledger at each boundary.

use super::Followed;
use crate::domain::fixtures::{bank_backends, bank_row, banked, NO_LAG};
use crate::domain::{BankResized, BankStep};
use crate::memory::ledger::{Ledger, Relief};
use crate::memory::supply::Reading;
use std::time::{Duration, Instant};

/// The store's capacity.
const TOTAL: u64 = 1 << 40;

/// What other programs hold, unchanged at every reading: their rise
/// between readings is no part of the guarantee here.
const OTHERS: u64 = 1 << 38;

fn wake() -> crate::CompletionWake {
    crate::CompletionWake::new(|| {})
}

/// A reading at `at` showing free what neither other programs nor the
/// process's allocations hold.
fn read(ledger: &Ledger, at: Instant) {
    let available = TOTAL - OTHERS - ledger.estimate().allocated();
    ledger.read(ledger.sampled(at), Reading::device(TOTAL, available, NO_LAG));
}

/// Item 9, the laptop's failure, on the ledger: a bank at its full target,
/// a prompt's claim taking room so the target falls and the bank shrinks,
/// then the claim freed. At the next boundary the target is the full bank
/// again and the bank grows back to it. On main a settle released the bank
/// for the prompt and nothing grew it back.
#[test]
fn the_bank_regrows_to_its_target_once_a_prompts_claim_is_freed() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let at = |reading: u32| start + Duration::from_millis(100) * reading;
        // Two readings of the same others: no rise between them, so the
        // guarantee holds only the load's own growth.
        read(&ledger, at(1));
        read(&ledger, at(2));
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Holds, "{backend:?}: the bank holds its full target");
        // The prompt's claim takes room from the bank's cache: synchronous bank
        // reclaim shrinks the bank below its 4-slot target before admitting the claim.
        let room = ledger.estimate().target();
        let prompt = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, room - row * 3 / 2)).expect("the prompt's claim fits");
        let shrunk = crate::domain::ElasticBank::slots(crate::domain::fixtures::fake_bank(&domain));
        assert!(shrunk < 4, "{backend:?}: synchronous reclaim shrank the bank below 4 (got {shrunk})");
        // The prompt ends: its claim is freed, and the next boundary grows
        // the bank back to its full 4-slot target.
        drop(prompt);
        read(&ledger, at(4));
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)), "{backend:?}");
        let grown = loop {
            if let Some((resized, _)) = domain.advance_expert_bank(wake()).unwrap() {
                break resized;
            }
        };
        assert!(matches!(grown, BankResized::Grown { from, to: 4, .. } if from == shrunk), "{backend:?}: {grown:?}");
        read(&ledger, at(5));
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Holds, "{backend:?}: the full bank again");
    }
}

/// The cache worth less than the bank's, which yields before it: spare
/// granules and idle graph slots.
fn cheaper_than_the_bank(ledger: &Ledger) -> u64 {
    use crate::memory::ledger::CacheKind;
    let estimate = ledger.estimate();
    estimate.cache_of(CacheKind::Spare) + estimate.cache_of(CacheKind::GraphSlots)
}

/// A claim that takes less than one granule of the bank's cache (its
/// granule a slot here) synchronously reclaims one whole slot before
/// returning the claim, so the claim's allocation is admitted immediately
/// without waiting for a separate async shrink.
#[test]
fn a_claim_taking_under_a_granule_of_the_bank_sheds_a_slot_and_then_allocates() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        // Yield the initial idle state slab so multi-slab VMM blocks (CUDA 2 MiB)
        // do not leave un-reclaimable `Pool(State)` spare that would cause
        // `free + spare` to reclaim a bank slot before the sub-slot claim.
        domain.shrink_state(&mut bindings, wake()).unwrap();
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let at = |reading: u32| start + Duration::from_millis(100) * reading;
        read(&ledger, at(1));
        read(&ledger, at(2));
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Holds, "{backend:?}: the bank holds its full target");
        let estimate = ledger.estimate();
        assert_eq!(estimate.guarantee(), 0, "{backend:?}: no rise: every free byte is a claim's");
        let free = estimate.free();
        let spare = estimate.cache_of(crate::memory::ledger::CacheKind::Spare);
        let room = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, free + spare)).expect("free room and spare cache");
        ledger.change(|_| { let entry = room.entry(); entry.take(&entry.change(), free, seismic::memory::Wiring::Pageable) }).unwrap_or_else(|refused| panic!("{backend:?}: free room allocates: {refused}"));
        let bank = || ledger.estimate().cache_of(crate::memory::ledger::CacheKind::Bank);
        let before = bank();
        let slots_before = crate::domain::ElasticBank::slots(crate::domain::fixtures::fake_bank(&domain));
        let bytes = row / 2;
        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, bytes))
            .unwrap_or_else(|err| {
                panic!(
                    "{backend:?}: the bank's cache synchronously reclaims a slot for the claim: {err:?} (row={row} free={free} spare={spare} before={before} slots_before={slots_before} now_est={:?})",
                    ledger.estimate()
                )
            });
        assert_eq!(before - bank(), row, "{backend:?}: one whole bank slot reclaimed for the sub-slot claim");
        assert_eq!(crate::domain::ElasticBank::slots(crate::domain::fixtures::fake_bank(&domain)), slots_before - 1, "{backend:?}: bank shrank by 1 slot");
        let allocate = || ledger.change(|_| { let entry = claim.entry(); entry.take(&entry.change(), bytes, seismic::memory::Wiring::Pageable) });
        allocate().unwrap_or_else(|refused| panic!("{backend:?}: the reclaimed slot admits the claim immediately: {refused}"));
    }
}

/// Cache a shortage takes in-flight to fit the budget as others move owes no
/// claim: a logical yield of half a slot (under the bank's block) to the
/// room's own movement keeps the bank as it is, its threshold judging it as it
/// judges the room, as the Metal gate's steady decode needs.
#[test]
fn a_shortages_yield_under_a_block_keeps_the_bank() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let at = |reading: u32| start + Duration::from_millis(100) * reading;
        read(&ledger, at(1));
        read(&ledger, at(2));
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Holds, "{backend:?}: the bank holds its full target");
        // Cache worth no more than the bank's yields first; past it, half a
        // slot of the bank's (in-flight logical yield, below one block).
        let bank = || ledger.estimate().cache_of(crate::memory::ledger::CacheKind::Bank);
        let before = bank();
        let plan = ledger.plan_relief(cheaper_than_the_bank(&ledger) + row / 2, Relief::CacheOnly, crate::memory::ledger::Frees::Room).expect("the cache covers the shortage");
        ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight));
        let fell = before - bank();
        assert!(fell > 0 && fell < row, "{backend:?}: the shortage took {fell} bytes of the bank's cache, under a block");
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Holds, "{backend:?}: within a block, the bank keeps its slots");
    }
}

/// The load's own commit never spends the guarantee, the room the bank's
/// target leaves for others' rise: a bank at its target, then bytes a
/// driver took for the load past the free room beside the guarantee (the
/// Vulkan gate's growth sized to the room, then the load's own commit, 0.9
/// MB over budget less the guarantee and held there by the block
/// threshold), leave the free room at the guarantee, the bank's cache
/// yielding for them, and the bank sheds what they took though it is under
/// a block, then holds.
#[test]
fn the_loads_own_commit_never_spends_the_guarantee() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let at = |reading: u32| start + Duration::from_millis(100) * reading;
        read(&ledger, at(1));
        read(&ledger, at(2));
        read(&ledger, at(3));
        // The bank follows its target beside the guarantee.
        let mut reading = 4;
        loop {
            match domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap() {
                Followed::Holds => break,
                Followed::Shrank(BankStep::Begun(_)) | Followed::Grew(BankStep::Begun(_)) => while domain.advance_expert_bank(wake()).unwrap().is_none() {},
                other => panic!("{backend:?}: the bank follows its target at once: {other:?}"),
            }
            read(&ledger, at(reading));
            reading += 1;
            assert!(reading < 16, "{backend:?}: the bank settles on its target");
        }
        let estimate = ledger.estimate();
        assert!(estimate.free() >= estimate.guarantee(), "{backend:?}: the bank leaves the guarantee free");
        // Drain cheaper-than-bank cache (`Spare` + `GraphSlots`) first so the
        // bank cannot regrow into it after shedding a slot for the load's commit.
        let cheaper = cheaper_than_the_bank(&ledger);
        if cheaper > 0 {
            if let Some(plan) = ledger.plan_relief(cheaper, Relief::CacheOnly, crate::memory::ledger::Frees::Room) {
                ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight));
            }
        }
        let estimate = ledger.estimate();
        // The room beside the guarantee (leaving 1 byte for the load's claim)
        // held; then a driver takes half a slot for the load, never refused.
        let _room = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, (estimate.free() - estimate.guarantee()).saturating_sub(1))).expect("the room beside the guarantee");
        let bank = || ledger.estimate().cache_of(crate::memory::ledger::CacheKind::Bank);
        let before = bank();
        let commit = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, 1)).expect("a byte");
        ledger.change(|_| { let entry = commit.entry(); entry.took(&entry.change(), row * 3 / 4, seismic::memory::Wiring::Pageable) });
        assert!(before - bank() > 0 && before - bank() < row, "{backend:?}: the bank's cache gave the commit under a block");
        let estimate = ledger.estimate();
        assert!(estimate.free() >= estimate.guarantee(), "{backend:?}: the bank's cache gave way, the guarantee unspent");
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Shrank(BankStep::Begun(crate::planning::BankTier::Bank)), "{backend:?}: the bank sheds what the load took of it");
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        read(&ledger, at(reading));
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Holds, "{backend:?}: and holds");
        let estimate = ledger.estimate();
        assert!(estimate.free() >= estimate.guarantee(), "{backend:?}: within budget less the guarantee");
    }
}

/// A drafted domain with an idle drafter of 4 KiB held as cache, and
/// optionally a resident `holder` (`RequestId(1)`) occupying the request slot.
fn holding_an_idle_drafter(
    test: &str,
    open_holder: bool,
) -> (
    std::path::PathBuf,
    Box<crate::domain::ExecutorDomain>,
    crate::domain::StateBindings,
    Ledger,
) {
    use crate::memory::ledger::CacheKind;
    let (directory, _, mut domain, mut bindings) = crate::domain::fixtures::loaded::drafted(test);
    for request in [crate::RequestId(1), crate::RequestId(2)] {
        domain.install_input(request, magnitude_family_contracts::PreparedModelInput::continuation_only()).unwrap();
    }
    if open_holder {
        assert!(domain.open_served(&mut bindings, crate::RequestId(1), None).unwrap().is_empty());
    }
    let ledger = domain.resources.ledgers().device().clone();
    let claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Component, 4096))
        .expect("the drafter fits");
    ledger
        .change(|_| claim.entry().take(&claim.entry().change(), 4096, seismic::memory::Wiring::Pageable))
        .expect("the drafter allocates");
    domain.head_component.mark_bound(vec![claim]);
    let device_store = ledger.store();
    domain.head_component.idle(CacheKind::Drafter, &device_store);
    (directory, domain, bindings, ledger)
}

/// An open keeps the idle optional components in its change's keep phase,
/// before its reservation claims; refused short of room, they idle again
/// as they were, whole, and the open holds nothing.
#[test]
fn an_open_refused_short_idles_the_components_it_kept() {
    use crate::memory::ledger::{CacheKind, CommittedKind};
    let (directory, mut domain, mut bindings, ledger) = holding_an_idle_drafter("refused-open-idles-kept", true);
    let (room, _) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::Scratch, std::num::NonZeroU64::MIN, u64::MAX));
    assert!(
        matches!(domain.open_served(&mut bindings, crate::RequestId(2), None), Err(crate::domain::DomainError::Capacity(_))),
        "nothing is left for a second request"
    );
    assert!(domain.resident(crate::RequestId(2)).is_none(), "a refused open holds nothing");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Drafter), 4096, "the drafter idles whole as it was");
    assert!(domain.head_component.has_idle_cache() && !domain.head_component.idle_taken());
    drop(room);
    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// After an exogenous supply drop shrinks the bank, subsequent room recovery
/// regrows immediately from the ledger's valuation alone (zero cooldown
/// hysteresis).
#[test]
fn bank_regrows_immediately_from_ledger_valuation_after_shrink() {
    use crate::domain::ProgramFamily as _;
    let read_host = |ledger: &Ledger, free_beyond_target: i64, at: Instant| {
        let sample = seismic::HostSample {
            at,
            page_bytes: 16 * 1024,
            total: TOTAL,
            supply: seismic::Supply { free_beyond_target, clean_cache: 0, cold_reclaimable: 0 },
            reclaim_band: 0,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: NO_LAG,
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        ledger.read(ledger.sampled(at), Reading::host(&sample));
    };
    let pending_move = |d: &crate::domain::ExecutorDomain<crate::domain::fixtures::TestFamily>| {
        let bank = d.family.expert_bank().expect("bank");
        d.next_bank_move(bank).unwrap()
    };
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let mut t = Instant::now();
        read_host(&ledger, row as i64, t);
        // Settle the initial device-to-host fixture reading's pulse envelope
        // before injecting the exogenous deficit.
        t += Duration::from_secs(600);
        read_host(&ledger, row as i64, t);
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Holds, "{backend:?}");

        // Exogenous deficit (-2.5 rows) drops hold_room -> bank shrinks below 4 slots.
        t += Duration::from_millis(100);
        read_host(&ledger, -((row * 5 / 2) as i64), t);
        assert_eq!(domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(), Followed::Shrank(BankStep::Begun(crate::planning::BankTier::Bank)), "{backend:?}");
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        let shrunk_to = domain.family.expert_bank().expect("bank").slots();
        assert!(shrunk_to < 4, "{backend:?}: shrunk_to={shrunk_to}");

        // As soon as room recovers past the 3.5-row pulse envelope (100 ms later),
        // the bank regrows immediately from the ledger's valuation without cooldown hysteresis.
        t += Duration::from_millis(100);
        read_host(&ledger, (row * 6) as i64, t);
        assert!(
            matches!(
                pending_move(&domain),
                Some((crate::BankHolding::Experts, crate::experts::derived::BankMove::Grow { to })) if to > shrunk_to
            ),
            "{backend:?}: regrows immediately past shrunk_to={shrunk_to} without hysteresis"
        );
    }
}

/// A component an earlier claim took part of is no longer whole: the next
/// open keeps none of it and unloads it whole.
#[test]
fn an_open_unloads_a_component_an_earlier_claim_took() {
    use crate::memory::ledger::{CacheKind, Frees, Relief};
    let (directory, mut domain, mut bindings, ledger) = holding_an_idle_drafter("open-unloads-taken", false);
    let plan = ledger.plan_relief(1, Relief::CacheOnly, Frees::Room).expect("the drafter yields");
    assert_eq!(ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight)).yielded, 1);
    assert!(domain.head_component.idle_taken(), "relief took the drafter's cache");
    assert!(domain.open_served(&mut bindings, crate::RequestId(2), None).unwrap().is_empty(), "it opens");
    assert!(!domain.head_component.has_idle_cache(), "the drafter is unloaded whole");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Drafter), 0);
    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// Opening a text-only request (no images) must leave an idle vision encoder
/// as warm evictable `CacheKind::Vision` so relief can unload it under VRAM
/// pressure while the text-only request is resident.
#[test]
fn text_only_open_leaves_vision_idle_and_evictable_under_pressure() {
    use crate::memory::ledger::{CacheKind, Frees, Relief};
    let (directory, mut domain, mut bindings, ledger) =
        holding_an_idle_drafter("text-only-vision-evictable", false);
    let vision_weights = ledger
        .cached(CacheKind::Vision, 8192)
        .expect("vision cache fits");
    // Open a text-only request (`images.is_empty()`): `vision_idle()` remains true
    // even while the text-only request is resident, whereas `optional_idle()` is false.
    assert!(domain.open_served(&mut bindings, crate::RequestId(2), None).unwrap().is_empty());
    assert!(!domain.optional_idle(), "resident request makes optional_idle() false");
    assert!(domain.vision_idle(), "text-only resident request keeps vision_idle() true");
    assert_eq!(
        ledger.estimate().cache_of(CacheKind::Vision),
        8192,
        "text-only open leaves CacheKind::Vision evictable instead of pinning it"
    );
    let plan = ledger
        .plan_relief(8192, Relief::CacheOnly, Frees::Room)
        .expect("CacheKind::Vision is evictable while a text-only request is resident");
    assert_eq!(
        ledger
            .change(|keeping| ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::Idle))
            .yielded,
        8192
    );
    drop(vision_weights);
    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// A pass the host builds runs up to the regime's depth: no request
/// fronts before a pass is timed, whether the bank is partial or whole.
#[test]
fn a_built_pass_fronts_nothing_before_a_pass_is_timed() {
    use crate::RequestId;
    let requests = [RequestId(1), RequestId(2), RequestId(3)];
    for whole in [false, true] {
        let pricing = super::TwoRowPricing {
            measured: None,
            prices: crate::domain::fixtures::load_costs(None).prices,
            depth: 1,
            rows: crate::CHAINED_ROWS,
            verifies: 3,
            whole,
            yielded: false,
            overhead: None,
        };
        assert_eq!(
            pricing.built(&requests, &requests).unwrap(),
            crate::FrontPass::Built { form: crate::BuiltForm::Front, depths: std::collections::BTreeMap::new() },
            "whole={whole}"
        );
    }
}

/// Whole-bank and zero-miss partial-bank loads price verify passes against
/// plain decode on resident compute, verify stand rates, and verify turn
/// overhead, and transition seamlessly to and from streamed front passes as
/// the bank shrinks or grows.
#[test]
fn whole_bank_and_zero_miss_loads_price_verify_passes_and_transition_cleanly() {
    use crate::RequestId;
    use magnitude_cost_model::{Form, Needed, PathTerm, Terms, Waste};
    let requests = [RequestId(1)];
    let prices = crate::domain::fixtures::load_costs(None).prices;
    let compute = |seconds: f64| Terms { compute: seconds, drive: 0., link: 0., cpu: 0., memory: 0. };
    let mut plain_terms = [None; crate::experts::DEPTHS];
    plain_terms[0] = Some(compute(0.032));
    let zero_miss = crate::experts::Measured {
        layers: 48,
        depth: 0,
        verifying: false,
        terms: plain_terms,
        verify_terms: [None; crate::experts::DEPTHS],
        verify_samples: [0; crate::experts::DEPTHS],
        plain_streak: 0,
        plain_reprobe_interval: crate::experts::PLAIN_REPROBE_INTERVAL,
        plain_confirmed_probes: 0,
        verify_streak: 0,
        verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
        verify_reprobe_active: false,
        paths: None,
        stall: None,
        front_stall: [None; crate::experts::DEPTHS - 1],
        verify_stall: [None; crate::experts::DEPTHS - 1],
        needed: [[None; crate::experts::DEPTHS]; 2],
        stand: None,
        accepts: [None; crate::experts::DEPTHS - 1],
        fresh: [None; crate::experts::DEPTHS - 1],
        held: None,
    };
    let pricing = |measured: crate::experts::Measured, whole: bool, verifies: usize, overhead: Option<f64>| super::TwoRowPricing {
        measured: Some(measured),
        prices: prices.clone(),
        depth: 1,
        rows: crate::CHAINED_ROWS,
        verifies,
        whole,
        yielded: false,
        overhead: overhead.map(magnitude_cost_model::VerifyOverhead::fixed),
    };

    // 1. Whole bank after the first plain pass: no misses, no shadows yet ->
    //    regime chooses Verify (never Front), built pass clamps to depth 1
    //    (running + 1) because the previous pass was a front/plain pass.
    let whole_initial = pricing(zero_miss.clone(), true, 4, None);
    let regime = whole_initial.regime(1, 1).unwrap().expect("whole bank prices after first pass");
    assert_eq!(regime.depth, 0, "whole bank never runs front rows");
    assert!(matches!(regime.pass, Form::Verify(d) if d >= 1), "whole bank chooses Verify: {:?}", regime.pass);
    assert_eq!(
        whole_initial.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built { form: crate::BuiltForm::Verify, depths: std::collections::BTreeMap::from([(RequestId(1), 1)]) }
    );

    // 2. Whole bank after a verify pass with high acceptance and measured turn
    //    overhead: unclamped verify depth > 1.
    let mut high_accept = zero_miss.clone();
    high_accept.depth = 1;
    high_accept.verifying = true;
    high_accept.verify_terms[1] = Some(compute(0.034));
    high_accept.accepts = [Some(0.9); crate::experts::DEPTHS - 1];
    let whole_verifying = pricing(high_accept.clone(), true, 4, Some(0.005));
    let built = whole_verifying.built(&requests, &requests).unwrap();
    match built {
        crate::FrontPass::Built { form: crate::BuiltForm::Verify, depths } => {
            let depth = depths.get(&RequestId(1)).copied().unwrap_or(0);
            assert!(depth > 1 && depth <= 4, "expected verify depth in 2..=4, got {depth}");
        }
        other => panic!("expected BuiltForm::Verify, got {other:?}"),
    }

    // 3. Whole bank with low acceptance and turn overhead falls back to plain
    //    decode (Front(0), empty depths -> BuiltForm::Plain).
    let mut low_accept = high_accept.clone();
    low_accept.accepts = [Some(0.05); crate::experts::DEPTHS - 1];
    let whole_low = pricing(low_accept, true, 4, Some(0.020));
    let regime = whole_low.regime(1, 1).unwrap().expect("whole bank prices at low acceptance");
    assert_eq!(regime.pass, Form::Front(0));
    assert_eq!(
        whole_low.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built { form: crate::BuiltForm::Plain, depths: std::collections::BTreeMap::new() }
    );

    // 4. Whole bank with verifies == 0 produces plain decode.
    let whole_no_verify = pricing(zero_miss.clone(), true, 0, None);
    assert_eq!(
        whole_no_verify.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built { form: crate::BuiltForm::Plain, depths: std::collections::BTreeMap::new() }
    );

    // 5. Partial bank with zero misses over the window also prices Verify
    //    instead of returning None.
    let partial_zero_miss = pricing(high_accept.clone(), false, 4, Some(0.005));
    let regime = partial_zero_miss.regime(1, 1).unwrap().expect("zero-miss partial bank prices");
    assert_eq!(regime.depth, 0);
    assert!(matches!(regime.pass, Form::Verify(_)), "{:?}", regime.pass);

    // 6. Streamed <-> whole transition: drive-bound partial bank chooses
    //    Front(k), and once whole == true it immediately ignores stale
    //    streaming misses and chooses Verify.
    let drive = PathTerm {
        seconds: 1e-3,
        wasted: Waste { front: vec![Some(0.); crate::experts::DEPTHS], verify: vec![Some(0.); crate::experts::DEPTHS] },
    };
    let needed_row: [Option<Needed>; crate::experts::DEPTHS] =
        std::array::from_fn(|k| Some(Needed::Executed(245. - 4. * k as f64)));
    let mut streamed = high_accept;
    streamed.paths = Some(vec![drive]);
    streamed.needed = [needed_row, needed_row];
    streamed.stand = Some(0.95);
    let partial_drive = pricing(streamed.clone(), false, 4, Some(0.005));
    let regime = partial_drive.regime(1, 1).unwrap().expect("drive-bound partial bank prices");
    assert!(matches!(regime.pass, Form::Front(d) if d >= 1), "drive-bound partial bank fronts: {:?}", regime.pass);
    let grown_whole = pricing(streamed, true, 4, Some(0.005));
    let regime = grown_whole.regime(1, 1).unwrap().expect("grown whole bank prices");
    assert_eq!(regime.depth, 0, "whole bank drops stale streaming misses");
    assert!(regime.regime.paths.is_empty(), "whole bank clears path terms");
    assert!(matches!(regime.pass, Form::Verify(d) if d >= 1), "whole bank verifies: {:?}", regime.pass);
}

/// A whole banked domain still returns `TwoRowPricing` so verify passes are
/// priced instead of trapping the load in 0-draft plain decode.
#[test]
fn a_whole_banked_domain_prices_two_row_passes() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        crate::domain::fixtures::measure_load(&mut domain, &mut bindings);
        let pricing = domain
            .two_row_pricing()
            .unwrap()
            .expect("a whole banked domain prices two-row passes");
        assert!(pricing.whole, "{backend:?}: 4/4 bank is whole");
    }
}

fn discrete_ledgers(at: Instant) -> (Ledger, Ledger) {
    use crate::memory::ledger::{Ledgers, LoadShape};
    let scope = Ledgers::new();
    let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
    let device = scope.ledger(seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([1; 16])), shape.clone());
    let host = scope.ledger(seismic::StoreIdentity::HostRam, shape);
    device.read(device.sampled(at), Reading::device(TOTAL, TOTAL - OTHERS, NO_LAG));
    host.read(host.sampled(at), Reading::device(TOTAL, TOTAL - OTHERS, NO_LAG));
    (device, host)
}

/// A sub-noise partial grow on `BankHolding::Experts` (`gained < min_partial`)
/// must not shadow an eligible grow on `BankHolding::Host`, and shrink-before-grow
/// priority across holdings is preserved.
#[test]
fn sub_noise_experts_grow_does_not_starve_host_grow() {
    use crate::domain::BankHolding;
    use crate::experts::derived::{BankMove, BankShape, HoldingTarget};
    use crate::planning::BankTier;

    let slot_bytes: u64 = 16 << 20;
    let block_bytes: u64 = 2 << 20;

    // sat_charge = 512 * 16 MiB = 8 GiB -> sat_charge / 64 = 128 MiB = min_partial.
    // Growing Experts 100 -> 101 gains 16 MiB (< 128 MiB) while still below saturation (512).
    let experts = HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: 100,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 8, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let host_target = HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: 146,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 0, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };

    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };
    let no_pause = [0.0; BankTier::COUNT];
    let no_idle = [0u64; BankTier::COUNT];

    // Before a resize pause is observed, any >= 1-block growth is admitted
    // (no arbitrary 256 MiB / sat_charge/64 suppression).
    assert_eq!(
        super::select_bank_move(&[(&experts, 101)], ledger_of, &[None; BankTier::COUNT], &no_pause, &no_idle, false, t0),
        Some((BankHolding::Experts, BankMove::Grow { to: 101 })),
    );

    // Value the bank at 0.001 s per MiB (16 MiB gained = 0.016 s saved).
    let bank_cache = device
        .cache(
            crate::memory::ledger::CacheKind::Bank,
            100 * slot_bytes,
            crate::memory::ledger::Reclaim::Unbacked,
        )
        .expect("bank fits");
    bank_cache.value(crate::memory::ledger::Value::per_byte(
        100.0 * 0.016,
        std::num::NonZeroU64::new(100 * slot_bytes).unwrap(),
    ));
    // With a 0.05 s resize pause (> 0.016 s saved), 1-slot Experts grow is
    // suppressed and Host is selected instead of returning None.
    let mut high_pause = [0.0; BankTier::COUNT];
    high_pause[BankTier::Bank.index()] = 0.05;
    assert_eq!(
        super::select_bank_move(&[(&experts, 101)], ledger_of, &[None; BankTier::COUNT], &high_pause, &no_idle, false, t0),
        None,
    );
    assert_eq!(
        super::select_bank_move(&[(&experts, 101), (&host_target, 512)], ledger_of, &[None; BankTier::COUNT], &high_pause, &no_idle, false, t0),
        Some((BankHolding::Host, BankMove::Grow { to: 512 })),
    );
    // With a 0.005 s resize pause (< 0.016 s saved), even a 1-slot partial grow
    // is admitted because its ledger-valued savings exceed the pause cost.
    let mut low_pause = [0.0; BankTier::COUNT];
    low_pause[BankTier::Bank.index()] = 0.005;
    assert_eq!(
        super::select_bank_move(&[(&experts, 101)], ledger_of, &[None; BankTier::COUNT], &low_pause, &no_idle, false, t0),
        Some((BankHolding::Experts, BankMove::Grow { to: 101 })),
    );
    // Shrink on a later holding still beats an eligible grow on an earlier holding.
    assert_eq!(
        super::select_bank_move(&[(&experts, 512), (&host_target, 100)], ledger_of, &[None; BankTier::COUNT], &no_pause, &no_idle, false, t0),
        Some((BankHolding::Host, BankMove::Shrink { to: 100 })),
    );
}

/// A `GrowthRefusal` latch on `BankTier::Bank` suppresses repeated allocator
/// growth retries until memory on that store is released or `free`/`budget`
/// genuinely increases by at least one block unit, while never starving
/// `BankTier::Host` growth.
#[test]
fn growth_refusal_latches_store_until_release_or_room_grows_without_starving_other_tier() {
    use crate::domain::{BankHolding, GrowthRefusal};
    use crate::experts::derived::{BankMove, BankShape, HoldingTarget};
    use crate::memory::ledger::CommittedKind;
    use crate::planning::BankTier;

    let slot_bytes: u64 = 16 << 20;
    let block_bytes: u64 = 8 << 20;
    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    // Hold one committed claim and allocate its bytes so we can test releasing allocated bytes later.
    let held = device
        .change(|keeping| device.claim_at(&keeping.claims(), None, CommittedKind::Arena, block_bytes))
        .expect("committed claim fits");
    device
        .change(|_| held.entry().take(&held.entry().change(), block_bytes, seismic::memory::Wiring::Pageable))
        .expect("take committed bytes");
    // Refresh device reading with `free = TOTAL - OTHERS - block_bytes`.
    let t1 = t0 + Duration::from_millis(50);
    device.read(device.sampled(t1), Reading::device(TOTAL, TOTAL - OTHERS - block_bytes, NO_LAG));
    let est = device.estimate();
    let mut refused = [None; BankTier::COUNT];
    refused[BankTier::Bank.index()] = Some(GrowthRefusal::record(None, &est, BankTier::Bank, 57, 0, t1));

    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };
    let experts = HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: 57,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 8, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let host_target = HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: 98,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 0, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };

    let no_pause = [0.0; BankTier::COUNT];
    let no_idle = [0u64; BankTier::COUNT];
    // Unchanged store: Experts growth is latched (no retry spam).
    assert_eq!(super::select_bank_move(&[(&experts, 512)], ledger_of, &refused, &no_pause, &no_idle, false, t1), None);
    // Sub-unit jitter (< block_bytes) still stays latched.
    let t2 = t1 + Duration::from_millis(50);
    device.read(device.sampled(t2), Reading::device(TOTAL, TOTAL - OTHERS - block_bytes + (block_bytes - 1), NO_LAG));
    assert_eq!(super::select_bank_move(&[(&experts, 512)], ledger_of, &refused, &no_pause, &no_idle, false, t2), None);
    // Host on BankTier::Host is NOT starved while BankTier::Bank is latched.
    assert_eq!(
        super::select_bank_move(&[(&experts, 512), (&host_target, 512)], ledger_of, &refused, &no_pause, &no_idle, false, t2),
        Some((BankHolding::Host, BankMove::Grow { to: 512 })),
    );

    // Budget/free rising by >= one block unit opens the latch.
    let t3 = t2 + Duration::from_millis(50);
    device.read(device.sampled(t3), Reading::device(TOTAL, TOTAL - OTHERS, NO_LAG));
    assert_eq!(
        super::select_bank_move(&[(&experts, 512)], ledger_of, &refused, &no_pause, &no_idle, false, t3),
        Some((BankHolding::Experts, BankMove::Grow { to: 512 })),
    );

    // Reset reading back to refusal baseline, then release >= block_bytes of own allocation.
    let t4 = t3 + Duration::from_millis(50);
    device.read(device.sampled(t4), Reading::device(TOTAL, TOTAL - OTHERS - block_bytes, NO_LAG));
    assert_eq!(super::select_bank_move(&[(&experts, 512)], ledger_of, &refused, &no_pause, &no_idle, false, t4), None);
    device.change(|_| {
        held.entry().freed(&held.entry().change(), block_bytes, seismic::memory::Wiring::Pageable);
        drop(held);
    });
    assert_eq!(
        super::select_bank_move(&[(&experts, 512)], ledger_of, &refused, &no_pause, &no_idle, false, t4),
        Some((BankHolding::Experts, BankMove::Grow { to: 512 })),
    );
}

/// A `GrowthRefusal` latch on `BankTier::Bank` must NOT deadlock `IdleClass`
/// (`CacheKind::GraphSlots`) release when `GraphSlots` yields to `Bank` and
/// `grow_expert_bank` will actually release `IdleClass` (`target_bytes > free_headroom`):
/// - While `GraphSlots` is valued above `Bank` (`!graph_slots_yield_to_bank()`),
///   the refusal latch stays closed.
/// - Once `Bank` outvalues `GraphSlots` (`graph_slots_yield_to_bank() == true`)
///   and `IdleClass` holds buffers (`idle_class_bytes > 0`) with `target_bytes > free_headroom`,
///   `allow_bank_grow` admits `BankHolding::Experts` so `grow_expert_bank` can
///   release `IdleClass`, while auxiliary `BankHolding::Table` (which never
///   evicts `IdleClass`) and `idle_class_bytes == 0` stay latched.
#[test]
fn growth_refusal_breaks_on_yielding_graph_slots_without_deadlocking_idle_class() {
    use crate::domain::{BankHolding, GrowthRefusal};
    use crate::experts::derived::{BankMove, BankShape, HoldingTarget};
    use crate::memory::ledger::{CacheKind, Value};
    use crate::planning::BankTier;

    let slot_bytes: u64 = 16 << 20;
    let block_bytes: u64 = 8 << 20;
    let idle_bytes: u64 = 2 * block_bytes;
    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    // Keep free room (`block_bytes` = 8 MiB) after `bank_cache` + `graph_slots`
    // strictly below the 11-slot growth target (176 MiB) so `grow_expert_bank`
    // will actually release `IdleClass`.
    let available = block_bytes + idle_bytes + block_bytes;
    let t1 = t0 + Duration::from_millis(50);
    device.read(device.sampled(t1), Reading::device(TOTAL, available, NO_LAG));
    let t2 = t1 + Duration::from_millis(50);
    device.read(device.sampled(t2), Reading::device(TOTAL, available, NO_LAG));

    // Hold a CacheKind::Bank entry and a retired IdleClass (CacheKind::GraphSlots)
    // entry >= block_bytes. Initially GraphSlots is valued higher than Bank so it
    // does not yield.
    let bank_cache = device
        .cache(CacheKind::Bank, block_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("bank cache fits");
    let graph_slots = device
        .cache(CacheKind::GraphSlots, idle_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("graph slots cache fits");
    bank_cache.value(Value::recompute(0.001, 1, std::num::NonZeroU64::new(block_bytes).unwrap()));
    graph_slots.value(Value::recompute(1.0, 1, std::num::NonZeroU64::new(idle_bytes).unwrap()));

    let est = device.estimate();
    assert!(!est.graph_slots_yield_to_bank(), "precondition: higher-value GraphSlots must not yield");
    let mut refused = [None; BankTier::COUNT];
    refused[BankTier::Bank.index()] = Some(GrowthRefusal::record(None, &est, BankTier::Bank, 64, idle_bytes, t2));

    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };
    let experts = HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: 64,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 8, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let table = HoldingTarget {
        holding: BankHolding::Table { table: 0 },
        tier: BankTier::Bank,
        at: 1,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 1, 8, 8),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let no_pause = [0.0; BankTier::COUNT];
    let mut idle_dev = [0u64; BankTier::COUNT];
    idle_dev[BankTier::Bank.index()] = idle_bytes;
    let no_idle = [0u64; BankTier::COUNT];

    // Non-yielding GraphSlots: latch remains closed.
    assert_eq!(super::select_bank_move(&[(&experts, 75)], ledger_of, &refused, &no_pause, &idle_dev, false, t2), None);

    // Once decode values Bank above retired GraphSlots, GraphSlots yields to Bank:
    // Experts breaks the latch so grow_expert_bank can release IdleClass, while
    // auxiliary Table (which never releases IdleClass) and idle_class_bytes == 0
    // remain latched.
    bank_cache.value(Value::recompute(10.0, 1, std::num::NonZeroU64::new(block_bytes).unwrap()));
    assert!(device.estimate().graph_slots_yield_to_bank(), "precondition: lower-value GraphSlots yields to Bank");
    assert_eq!(
        super::select_bank_move(&[(&table, 8)], ledger_of, &refused, &no_pause, &idle_dev, false, t2),
        None,
        "auxiliary Table must not break growth_refused via yielding GraphSlots"
    );
    assert_eq!(
        super::select_bank_move(&[(&experts, 75)], ledger_of, &refused, &no_pause, &no_idle, false, t2),
        None,
        "zero IdleClass bytes must not break growth_refused"
    );
    assert_eq!(
        super::select_bank_move(&[(&experts, 75)], ledger_of, &refused, &no_pause, &idle_dev, false, t2),
        Some((BankHolding::Experts, BankMove::Grow { to: 75 })),
        "actionable yielding GraphSlots must break growth_refused for Experts so IdleClass release is never deadlocked"
    );

    drop(graph_slots);
    drop(bank_cache);
}

/// Regression for retry spin on unchanged `free` with yielding caches:
/// 1. With unchanged `64 MiB` free, `16 MiB` yielding `GraphSlots`, `8 MiB` unit,
///    and a `16 MiB` target (`<= free_headroom`), `grow_expert_bank` would skip
///    `IdleClass` release, so `allow_bank_grow` MUST stay latched (zero spin).
/// 2. With yielding `CacheKind::Prefix` (`16 MiB`) and `GraphSlots == 0`, even
///    when `target_bytes > free_headroom`, `grow_expert_bank` never releases
///    `Prefix`, so `allow_bank_grow` MUST stay latched (zero spin).
#[test]
fn growth_refusal_does_not_spin_when_yielding_graph_slots_or_prefix_cannot_trigger_release() {
    use crate::domain::{BankHolding, GrowthRefusal};
    use crate::experts::derived::{BankShape, HoldingTarget};
    use crate::memory::ledger::{CacheKind, Value};
    use crate::planning::BankTier;

    let slot_bytes: u64 = 16 << 20;
    let block_bytes: u64 = 8 << 20;
    let free_bytes: u64 = 64 << 20;
    let yielding_bytes: u64 = 16 << 20;
    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    // Size `available` so that after holding `bank_cache` (8 MiB) and
    // `graph_slots` (16 MiB), `est.bank_free()` is exactly `64 MiB`.
    let available = free_bytes + block_bytes + yielding_bytes;
    let t1 = t0 + Duration::from_millis(50);
    device.read(device.sampled(t1), Reading::device(TOTAL, available, NO_LAG));
    let t2 = t1 + Duration::from_millis(50);
    device.read(device.sampled(t2), Reading::device(TOTAL, available, NO_LAG));

    let bank_cache = device
        .cache(CacheKind::Bank, block_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("bank cache fits");
    let graph_slots = device
        .cache(CacheKind::GraphSlots, yielding_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("graph slots cache fits");
    bank_cache.value(Value::recompute(10.0, 1, std::num::NonZeroU64::new(block_bytes).unwrap()));
    graph_slots.value(Value::recompute(0.001, 1, std::num::NonZeroU64::new(yielding_bytes).unwrap()));

    let est = device.estimate();
    assert!(est.graph_slots_yield_to_bank(), "precondition: GraphSlots yields to Bank");
    assert_eq!(est.bank_free(), free_bytes);

    let mut refused = [None; BankTier::COUNT];
    refused[BankTier::Bank.index()] = Some(GrowthRefusal::record(None, &est, BankTier::Bank, 64, 0, t2));
    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };
    let experts = HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: 64,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 8, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let no_pause = [0.0; BankTier::COUNT];
    let mut idle_dev = [0u64; BankTier::COUNT];
    idle_dev[BankTier::Bank.index()] = yielding_bytes;

    // Case 1: 16 MiB target fits in 64 MiB free_headroom -> grow_expert_bank
    // skips IdleClass release -> latch MUST stay closed (zero retry spin).
    assert_eq!(
        super::select_bank_move(&[(&experts, 65)], ledger_of, &refused, &no_pause, &idle_dev, false, t2),
        None,
        "16 MiB target fitting in 64 MiB free must not reopen growth_refused via yielding GraphSlots"
    );

    // Case 2: yielding Prefix (16 MiB) with GraphSlots == 0 must never reopen
    // growth_refused even when target_bytes (176 MiB) > free_headroom (64 MiB),
    // because grow_expert_bank only releases IdleClass (GraphSlots).
    drop(graph_slots);
    let prefix = device
        .cache(CacheKind::Prefix, yielding_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("prefix cache fits");
    prefix.value(Value::recompute(0.001, 1, std::num::NonZeroU64::new(yielding_bytes).unwrap()));
    assert!(device.estimate().prefix_yields_to_bank(), "precondition: Prefix yields to Bank");
    assert_eq!(device.estimate().cache_of(CacheKind::GraphSlots), 0);
    assert_eq!(
        super::select_bank_move(&[(&experts, 75)], ledger_of, &refused, &no_pause, &idle_dev, false, t2),
        None,
        "yielding Prefix with no GraphSlots must not reopen growth_refused"
    );

    drop(prefix);
    drop(bank_cache);
}

/// Regression for WDDM live-contention sawtooth (`BUG-3B-1`) and post-release
/// regrowth stall (`BUG-3B-2`):
/// 1. When a bank hits `DeviceRefused` at WDDM's ceiling budget (e.g. 8 GiB),
///    then WDDM briefly dips budget causing a shrink (`32 -> 17` slots, freeing
///    own bank bytes) and snaps budget right back to 8 GiB: re-baselining
///    `GrowthRefusal` preserves the high-water budget watermark and active
///    backoff so `select_bank_move` does NOT sawtooth back into the refused cliff.
/// 2. Once the exponential probe backoff (`4s -> 8s -> 16s`) elapses, a single
///    probe is admitted even when WDDM's per-process budget ceiling stays flat
///    after an external process exits (so recovery is never deadlocked).
/// 3. Consecutive refusals double backoff up to `MAX_REFUSAL_BACKOFF` (`16s`),
///    while `effective_grow_pause_seconds` decays exponentially so a transient
///    WDDM stall never permanently freezes partial regrowth.
#[test]
fn growth_refusal_suppresses_wddm_sawtooth_and_recovers_via_backoff_probe_with_pause_decay() {
    use crate::domain::{
        effective_grow_pause_seconds, BankHolding, GrowthRefusal, INITIAL_REFUSAL_BACKOFF,
        MAX_REFUSAL_BACKOFF,
    };
    use crate::experts::derived::{BankMove, BankShape, HoldingTarget};
    use crate::memory::ledger::CacheKind;
    use crate::planning::BankTier;

    let slot_bytes: u64 = 16 << 20;
    let block_bytes: u64 = 8 << 20;
    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };

    // Open the device records pool so `CacheKind::Bank` holds valid backing accounting
    // across readings, holding 32 slots (512 MiB) when allocator refuses growth at WDDM ceiling.
    let _records_pool = device.pool_block(
        crate::memory::ledger::PoolClass::Records(0),
        std::num::NonZeroU64::new(block_bytes).unwrap(),
    );
    let mut bank_cache = device
        .cache(CacheKind::Bank, 32 * slot_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("32 slots fit");
    let t1 = t0 + Duration::from_millis(50);
    let ceiling_avail = TOTAL - OTHERS;
    device.read(device.sampled(t1), Reading::device(TOTAL, ceiling_avail, NO_LAG));

    let mut refused = [None; BankTier::COUNT];
    refused[BankTier::Bank.index()] = Some(GrowthRefusal::record(None, &device.estimate(), BankTier::Bank, 32, 0, t1));
    assert_eq!(refused[BankTier::Bank.index()].unwrap().backoff, INITIAL_REFUSAL_BACKOFF);

    // WDDM dips budget briefly; bank shrinks 32 -> 17 slots (releasing 15 slots
    // of its own cache, including async spare-granule return) while standing
    // refusal keeps its high-water budget and `non_bank_held` invariant.
    let t2 = t1 + Duration::from_millis(500);
    device.read(device.sampled(t2), Reading::device(TOTAL, ceiling_avail / 2, NO_LAG));
    bank_cache.shrink_to(17 * slot_bytes);
    refused[BankTier::Bank.index()]
        .as_mut()
        .unwrap()
        .note_shrink(&device.estimate(), BankTier::Bank);

    // 500 ms later WDDM snaps budget right back to its 8 GiB ceiling while our
    // bank sits at 17 slots: MUST stay latched (zero sawtooth!).
    let t3 = t2 + Duration::from_millis(500);
    device.read(device.sampled(t3), Reading::device(TOTAL, ceiling_avail, NO_LAG));
    let experts = HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: 17,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 8, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let no_pause = [0.0; BankTier::COUNT];
    let no_idle = [0u64; BankTier::COUNT];
    assert_eq!(
        super::select_bank_move(&[(&experts, 57)], ledger_of, &refused, &no_pause, &no_idle, false, t3),
        None,
        "WDDM budget snap-back after bank's own shrink must not trigger sawtooth regrowth"
    );

    // Still latched just before backoff expires.
    let just_before = t1 + INITIAL_REFUSAL_BACKOFF - Duration::from_millis(10);
    assert_eq!(
        super::select_bank_move(&[(&experts, 57)], ledger_of, &refused, &no_pause, &no_idle, false, just_before),
        None,
    );

    // Once INITIAL_REFUSAL_BACKOFF elapses, a single probe is admitted even
    // though WDDM's budget ceiling stayed flat (allows post-hog recovery).
    let at_probe = t1 + INITIAL_REFUSAL_BACKOFF;
    assert_eq!(
        super::select_bank_move(&[(&experts, 57)], ledger_of, &refused, &no_pause, &no_idle, false, at_probe),
        Some((BankHolding::Experts, BankMove::Grow { to: 57 })),
        "backoff expiry must admit a recovery probe on flat per-process budget APIs"
    );

    // Consecutive refusals double backoff up to MAX_REFUSAL_BACKOFF (4s -> 8s -> 16s -> 16s).
    let r2 = GrowthRefusal::record(refused[BankTier::Bank.index()], &device.estimate(), BankTier::Bank, 17, 0, at_probe);
    assert_eq!(r2.backoff, INITIAL_REFUSAL_BACKOFF * 2);
    let r3 = GrowthRefusal::record(Some(r2), &device.estimate(), BankTier::Bank, 17, 0, at_probe + r2.backoff);
    assert_eq!(r3.backoff, MAX_REFUSAL_BACKOFF);
    let r4 = GrowthRefusal::record(Some(r3), &device.estimate(), BankTier::Bank, 17, 0, at_probe + r2.backoff + r3.backoff);
    assert_eq!(r4.backoff, MAX_REFUSAL_BACKOFF);

    // A transient 2.0 s grow pause decays exponentially with 10 s half-life so
    // it can never permanently self-latch partial regrowth.
    let p0 = effective_grow_pause_seconds(Some((2.0, t0)), t0);
    let p10 = effective_grow_pause_seconds(Some((2.0, t0)), t0 + Duration::from_secs(10));
    let p20 = effective_grow_pause_seconds(Some((2.0, t0)), t0 + Duration::from_secs(20));
    assert!((p0 - 2.0).abs() < 1e-6);
    assert!((p10 - 1.0).abs() < 1e-6);
    assert!((p20 - 0.5).abs() < 1e-6);

    drop(bank_cache);
}

/// Regression for the synchronous-reclaim stop race:
/// 1. A bank growth begins while the bank holds 2 slots.
/// 2. Before `advance_expert_bank()` runs, synchronous bank reclaim stops the
///    running growth (`BankResized::Stopped { preempted: true, .. }`) and frees
///    1 slot down to floor.
/// 3. `advance_expert_bank()` later consumes the `Stopped` outcome: because
///    `preempted == true`, `growth_refused` MUST NOT be latched, and the next
///    `follow_cache_targets()` retries growth immediately.
#[test]
fn growth_refusal_not_latched_when_synchronous_reclaim_stops_growth_before_advance() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::CommittedKind;
    use crate::planning::BankTier;

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 2);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let at = |reading: u32| start + Duration::from_millis(100) * reading;
        read(&ledger, at(1));
        read(&ledger, at(2));

        // Price growth so the bank wants to grow from 2 -> 4 slots, and begin
        // the growth (stays in-flight in `FakeResize::Prepared`).
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        assert_eq!(
            domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
            Followed::Grew(BankStep::Begun(BankTier::Bank)),
            "{backend:?}: growth should begin"
        );

        // Trigger synchronous bank reclaim while the growth is still in flight:
        // claim all free room + 1 slot from the bank so `FakeBankReclaimer::reclaim`
        // stops the running growth into `Stopped { preempted: true }` and frees
        // 1 slot down to floor.
        let est = ledger.estimate();
        let claim_bytes = est.free().saturating_sub(est.guarantee()) + row;
        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, claim_bytes))
            .expect("claim triggers synchronous bank reclaim");
        assert_eq!(
            crate::domain::ElasticBank::slots(crate::domain::fixtures::fake_bank(&domain)),
            1,
            "{backend:?}: synchronous reclaim must shrink bank to floor"
        );
        // Release the transient claim BEFORE advancing the stopped growth so
        // `advance_expert_bank()` sees the post-reclaim free balance.
        drop(claim);

        // Consume the `Stopped { preempted: true }` outcome via `advance_expert_bank()`.
        let (resized, _) = domain
            .advance_expert_bank(wake())
            .unwrap()
            .expect("stopped growth reported on advance");
        assert!(
            matches!(resized, BankResized::Stopped { holding: crate::domain::BankHolding::Experts, preempted: true, .. }),
            "{backend:?}: expected preempted Stopped, got {resized:?}"
        );
        assert!(
            domain.growth_refused[BankTier::Bank.index()].is_none(),
            "{backend:?}: preempted Stopped outcome after synchronous reclaim must not latch growth_refused"
        );

        // Without any further reading or free-memory change, the very next
        // `follow_cache_targets()` must retry growth immediately.
        assert_eq!(
            domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
            Followed::Grew(BankStep::Begun(BankTier::Bank)),
            "{backend:?}: bank must retry growth immediately after preempted Stopped"
        );
    }
}

/// Hard load-phase barrier invariant (Pillar 3):
/// While the expert bank is in `BankPhase::Loading` (before `domain.seal_load`),
/// elastic growth via `follow_cache_targets` is refused (`BankStep::Deferred`)
/// and zero extra slots are allocated; once `domain.seal_load(LoadComplete)`
/// transitions the bank to `BankPhase::Serving`, growth begins immediately.
#[test]
fn load_phase_barrier_refuses_elastic_bank_growth_until_seal_load() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::planning::BankTier;

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 1);
        crate::domain::fixtures::fake_bank(&domain).set_loading();
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let at = |reading: u32| start + Duration::from_millis(100) * reading;
        read(&ledger, at(1));
        read(&ledger, at(2));

        price_growth(&mut domain, &mut bindings, misses_at(1, 10));
        assert_eq!(
            domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
            Followed::Grew(BankStep::Deferred),
            "{backend:?}: elastic bank growth must be deferred while in BankPhase::Loading"
        );
        assert_eq!(
            crate::domain::ElasticBank::slots(crate::domain::fixtures::fake_bank(&domain)),
            1,
            "{backend:?}: bank must stay at floor before seal_load"
        );

        domain.seal_load(crate::LoadComplete::sealed());
        assert_eq!(
            domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
            Followed::Grew(BankStep::Begun(BankTier::Bank)),
            "{backend:?}: elastic bank growth must succeed immediately after seal_load"
        );
    }
}

/// While requests are active (`!self.requests.is_empty()`), `BankHolding::Host`
/// growth is deferred so a yielding host-tier resize never sleeps across active
/// decode (holding `resize_held.runs() == true` and poisoning `launch_epoch()`),
/// without starving `BankHolding::Experts` VRAM growth or `BankHolding::Host`
/// shrinks. Once the domain is idle (`self.requests.is_empty()`), host-tier
/// growth proceeds normally.
#[test]
fn host_growth_defers_while_serving_without_starving_experts_or_poisoning_launch_epoch() {
    use crate::domain::{BankHolding, ProgramFamily as _};
    use crate::experts::derived::{BankMove, BankShape, HoldingTarget};
    use crate::planning::BankTier;

    let slot_bytes: u64 = 16 << 20;
    let block_bytes: u64 = 2 << 20;
    let experts = HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: 58,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 8, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let host_target = HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: 340,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 0, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };
    let no_pause = [0.0; BankTier::COUNT];
    let no_refusal = [None; BankTier::COUNT];
    let no_idle = [0u64; BankTier::COUNT];

    // While serving, Host growth runs live alongside serving (never starved at
    // host_slots=0); Host shrinks still win unconditionally.
    assert_eq!(
        super::select_bank_move(&[(&host_target, 341)], ledger_of, &no_refusal, &no_pause, &no_idle, true, t0),
        Some((BankHolding::Host, BankMove::Grow { to: 341 })),
    );
    assert_eq!(
        super::select_bank_move(&[(&experts, 128), (&host_target, 341)], ledger_of, &no_refusal, &no_pause, &no_idle, true, t0),
        Some((BankHolding::Experts, BankMove::Grow { to: 128 })),
    );
    assert_eq!(
        super::select_bank_move(&[(&experts, 128), (&host_target, 300)], ledger_of, &no_refusal, &no_pause, &no_idle, true, t0),
        Some((BankHolding::Host, BankMove::Shrink { to: 300 })),
    );
    // When idle (`serving == false`), Host growth is selected.
    assert_eq!(
        super::select_bank_move(&[(&host_target, 341)], ledger_of, &no_refusal, &no_pause, &no_idle, false, t0),
        Some((BankHolding::Host, BankMove::Grow { to: 341 })),
    );

    // End-to-end on ExecutorDomain with a tiered bank:
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 2);
        crate::domain::fixtures::host_tier(&mut domain, 4);
        let device_ledger = domain.resources.ledgers().device().clone();
        let host_ledger = domain.resources.ledgers().host().clone();
        let start = Instant::now();
        let at = |i: u32| start + Duration::from_millis(100) * i;
        read(&device_ledger, at(1));
        read(&device_ledger, at(2));
        if host_ledger.store() != device_ledger.store() {
            read(&host_ledger, at(1));
            read(&host_ledger, at(2));
        }

        // Install an active request (`!self.requests.is_empty()`).
        domain
            .install_input(
                crate::RequestId(1),
                magnitude_family_contracts::PreparedModelInput::continuation_only(),
            )
            .unwrap();

        // Experts VRAM growth runs immediately while serving.
        assert_eq!(
            domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
            Followed::Grew(BankStep::Begun(BankTier::Bank)),
            "{backend:?}: Experts VRAM growth must proceed while serving"
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        assert_eq!(domain.family.expert_bank().unwrap().slots(), 4, "{backend:?}: Experts reached target");

        // Now Experts is at target (4/4) and Host is still below target (0/4):
        // Host grows live while Request 1 is active instead of starving.
        read(&device_ledger, at(3));
        if host_ledger.store() != device_ledger.store() {
            read(&host_ledger, at(3));
        }
        assert_eq!(
            domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
            Followed::Grew(BankStep::Begun(BankTier::Host)),
            "{backend:?}: Host growth must begin live while request is active"
        );
        // A new request arriving does NOT preempt running Host growth.
        domain
            .install_input(
                crate::RequestId(2),
                magnitude_family_contracts::PreparedModelInput::continuation_only(),
            )
            .unwrap();
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        assert!(
            domain.family.expert_bank().unwrap().host_slots() > 0,
            "{backend:?}: Host grew while serving"
        );
    }
}

/// Post-domain settled baseline (`read_after(..., true)`, as called before
/// `family.begin_host_backing` in `ExecutorDomain::with_family`) absorbs one-time uncharged load/warm-up
/// host overhead into `others` and `pinned_budget()` without poisoning
/// `guarantee()` (`read.rise`), so `pinned_import_room()` and
/// `live_pinned_headroom()` do not double-subtract warm-up overhead.
/// Subsequent serving-time rises (`after_idle = false`) still set `guarantee()`.
#[test]
fn post_warmup_settled_read_absorbs_load_overhead_without_poisoning_pinned_headroom() {
    use crate::memory::ledger::{Ledgers, LoadShape, PoolClass};
    use std::num::NonZeroU64;
    use std::sync::Arc;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL_64G: u64 = 62 * GIB;
    const CGROUP_FLOOR: u64 = 4 * GIB;
    const RECLAIM_BAND: u64 = 64 * MIB;
    const BLOCK: u64 = 130 * MIB;
    const PINNED_OS_REMAINING: u64 = (TOTAL_64G / 8) - CGROUP_FLOOR;
    const RESERVE: u64 = PINNED_OS_REMAINING + RECLAIM_BAND + BLOCK;
    const WARMUP_UNCHANGED_RSS: u64 = 5_583_413_248; // 5.20 GiB observed in 7aa835

    let sample_at = |at: Instant, free_beyond_target: i64, clean_cache: u64| seismic::HostSample {
        at,
        page_bytes: 4096,
        total: TOTAL_64G,
        supply: seismic::Supply { free_beyond_target, clean_cache, cold_reclaimable: 0 },
        reclaim_band: RECLAIM_BAND,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages::default(),
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: NO_LAG,
        applied_floor: CGROUP_FLOOR,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };

    let scope = Ledgers::new();
    let host = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
    let _pool = host.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK).unwrap());

    // Opening read before model load / warm-up.
    let t0 = Instant::now();
    let s0 = sample_at(t0, (48 * GIB) as i64, 9 * GIB);
    host.read(host.sampled(t0), Reading::host(&s0));

    // Model load + warm-up adds 5.20 GiB of uncharged host/driver RSS.
    // Settled post-warm-up baseline read (`after_idle = true`) absorbs it into
    // `others` and `pinned_budget()` with `guarantee() == 0`.
    let t1 = t0 + Duration::from_secs(5);
    let s1 = sample_at(t1, (48 * GIB) as i64 - WARMUP_UNCHANGED_RSS as i64, 9 * GIB);
    let post_warmup = host.read_after(host.sampled(t1), Reading::host(&s1), true);
    assert_eq!(post_warmup.guarantee(), 0, "one-time warm-up RSS must not poison guarantee");
    assert_eq!(post_warmup.others(), 5 * GIB + WARMUP_UNCHANGED_RSS);
    let expected_post_warmup_imm = (48 * GIB - WARMUP_UNCHANGED_RSS) + 9 * GIB;
    assert_eq!(post_warmup.pinned_import_room(), expected_post_warmup_imm - RESERVE);

    // Late in host-tier backing: free_beyond_target = -3.02 GiB (cgroup_floor
    // already subtracted), clean_cache = +8.55 GiB -> immediate_supply = +5.53 GiB.
    let t2 = t1 + Duration::from_secs(5);
    let late = sample_at(t2, -3_245_690_880, 9_185_488_896);
    let expected_late_imm = (9_185_488_896_i64 - 3_245_690_880_i64) as u64;
    assert_eq!(
        post_warmup.live_pinned_headroom(&late),
        expected_late_imm - RESERVE,
        "live_pinned_headroom must expose immediate_supply - pinned_reserve without double-subtracting warm-up RSS"
    );

    // During live serving (`after_idle = false`), a genuine 1 GiB competing-process
    // rise still sets `guarantee() == 1 GiB` and is preserved by `live_pinned_headroom`.
    let t3 = t2 + Duration::from_secs(2);
    let s3 = sample_at(t3, (47 * GIB) as i64 - WARMUP_UNCHANGED_RSS as i64, 9 * GIB);
    let serving = host.read(host.sampled(t3), Reading::host(&s3));
    assert_eq!(serving.guarantee(), GIB);
    assert_eq!(serving.live_pinned_headroom(&late), expected_late_imm - RESERVE - GIB);
}

#[test]
fn release_yielded_never_returns_pending_without_active_async_release() {
    let (mut domain, mut bindings) = crate::domain::fixtures::fixture(None);
    let yielded = domain
        .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
        .unwrap();
    if matches!(yielded, crate::domain::Yielded::Pending) {
        assert!(
            domain.releasing_slots(),
            "Yielded::Pending requires an active async release that will wake the owner"
        );
    } else {
        assert!(!domain.releasing_slots());
    }
}

/// A slow `Verify(15)` turn on a banked draft head (`2 ms + 15 * 15 ms = 227 ms`)
/// must NOT poison `TwoRowPricing` into collapsing to `Front(0)`: depth-scaled
/// `VerifyOverhead` prices `Verify(2..=5)` at `2 ms + k * 15 ms` and chooses
/// `BuiltForm::Verify` at `k in 2..=5`.
#[test]
fn two_row_pricing_scales_verify_overhead_with_depth_instead_of_collapsing_to_front0() {
    use crate::RequestId;
    use magnitude_cost_model::{Form, Terms, VerifyOverhead};
    let requests = [RequestId(1)];
    let prices = crate::domain::fixtures::load_costs(None).prices;
    let compute = |seconds: f64| Terms { compute: seconds, drive: 0., link: 0., cpu: 0., memory: 0. };
    let mut terms = [None; crate::experts::DEPTHS];
    let mut verify_terms = [None; crate::experts::DEPTHS];
    for k in 0..crate::experts::DEPTHS {
        let secs = 0.060 + 0.005 * k as f64;
        terms[k] = Some(compute(secs));
        if k > 0 {
            verify_terms[k] = Some(compute(secs));
        }
    }
    let accepts_vals = [0.85, 0.80, 0.75, 0.70, 0.65, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05];
    let mut accepts = [None; crate::experts::DEPTHS - 1];
    for (slot, &val) in accepts.iter_mut().zip(&accepts_vals) {
        *slot = Some(val);
    }
    let measured = crate::experts::Measured {
        layers: 48,
        depth: 15.min(crate::experts::DEPTHS - 1),
        verifying: true,
        terms,
        verify_terms,
        verify_samples: [crate::experts::MIN_VERIFY_SAMPLES; crate::experts::DEPTHS],
        plain_streak: 0,
        plain_reprobe_interval: crate::experts::PLAIN_REPROBE_INTERVAL,
        plain_confirmed_probes: 0,
        verify_streak: 0,
        verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
        verify_reprobe_active: false,
        paths: None,
        stall: None,
        front_stall: [None; crate::experts::DEPTHS - 1],
        verify_stall: [None; crate::experts::DEPTHS - 1],
        needed: [[None; crate::experts::DEPTHS]; 2],
        stand: Some(0.85),
        accepts,
        fresh: [None; crate::experts::DEPTHS - 1],
        held: None,
    };
    let pricing = |overhead: VerifyOverhead| super::TwoRowPricing {
        measured: Some(measured.clone()),
        prices: prices.clone(),
        depth: 1,
        rows: crate::CHAINED_ROWS,
        verifies: crate::experts::DEPTHS - 1,
        whole: true,
        yielded: false,
        overhead: Some(overhead),
    };

    // Flat 227 ms scalar collapses to Front(0).
    let flat = pricing(VerifyOverhead::fixed(0.227));
    assert_eq!(flat.regime(1, 1).unwrap().unwrap().pass, Form::Front(0));

    // Depth-scaled `2 ms + k * 15 ms` selects Verify(2..=5).
    let scaled = pricing(VerifyOverhead { fixed: 0.002, per_step: 0.015 });
    let front_regime = scaled.regime(1, 1).unwrap().unwrap();
    assert!(
        matches!(front_regime.pass, Form::Verify(k) if (2..=5).contains(&k)),
        "expected Verify(2..=5), got {:?}",
        front_regime.pass
    );
    match scaled.built(&requests, &requests).unwrap() {
        crate::FrontPass::Built { form: crate::BuiltForm::Verify, depths } => {
            let depth = depths.get(&RequestId(1)).copied().unwrap_or(0);
            assert!((2..=5).contains(&depth), "expected depth in 2..=5, got {depth}");
        }
        other => panic!("expected BuiltForm::Verify, got {other:?}"),
    }
}

/// A freshly retained KV prefix (`hits == 0`) has already paid its prefill cost
/// and must receive a non-zero recompute value (`hits.max(1)`), so memory relief
/// evicts lower-value `Bank` cache before touching the active conversation's
/// prefix cache.
#[test]
fn freshly_retained_zero_hit_prefix_is_valued_ahead_of_lower_value_bank_slot() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::{CacheKind, Frees, Relief, ReliefBoundary};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        // Price both the bank's decode savings and the load's prefill rate,
        // and record one decode step so the bank has a positive (non-zero) value.
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.served_round(true);

        // Hold a freshly retained prefix in `state_slabs` (`CacheKind::Prefix`).
        let prefix_bytes = domain.retained_entry_bytes();
        assert!(prefix_bytes > 0, "{backend:?}: retained prefix entry has non-zero bytes");
        ledger.change(|_| domain.state_slabs.settle(&ledger, (prefix_bytes, prefix_bytes, 0, 0), (0, 0, 0, 0)));
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes, "{backend:?}");

        // Value caches with a freshly retained prefix (`hits == 0`).
        domain
            .value_cache(Some(super::PrefixValuation::from_tokens_hits(10_000, 0)))
            .unwrap();

        // Relief past cheaper cache (Spare/GraphSlots) by half a bank slot must
        // take from the lower-value Bank and leave the zero-hit Prefix untouched.
        let bank_before = ledger.estimate().cache_of(CacheKind::Bank);
        assert!(bank_before >= row, "{backend:?}: bank holds cache above floor");
        let need = cheaper_than_the_bank(&ledger) + row / 2;
        let plan = ledger
            .plan_relief(need, Relief::CacheOnly, Frees::Room)
            .expect("cache covers the relief");
        ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));

        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_bytes,
            "{backend:?}: freshly retained zero-hit prefix must not be evicted before lower-value bank"
        );
        assert_eq!(domain.prefix_owed(), 0, "{backend:?}: prefix owes nothing");
        assert!(
            ledger.estimate().cache_of(CacheKind::Bank) < bank_before,
            "{backend:?}: lower-value bank yields before freshly retained prefix"
        );
    }
}

/// When measured verify compute pushes `Regime::pass()` to `Form::Front(0)`,
/// `TwoRowPricing::built` chooses `BuiltForm::Plain` while `!reprobe_due` and
/// re-probes `Verify(1)` once `Passes`'s exponential-backoff schedule sets
/// `reprobe_due = true`.
#[test]
fn slow_verify_falls_back_to_plain_and_reprobes_when_due() {
    use crate::RequestId;
    use magnitude_cost_model::{Form, Terms};
    let requests = [RequestId(1)];
    let prices = crate::domain::fixtures::load_costs(None).prices;
    let compute = |seconds: f64| Terms { compute: seconds, drive: 0., link: 0., cpu: 0., memory: 0. };
    let mut terms = [None; crate::experts::DEPTHS];
    terms[0] = Some(compute(0.030));
    let mut verify_terms = [None; crate::experts::DEPTHS];
    verify_terms[1] = Some(compute(0.200));
    let mut verify_samples = [0; crate::experts::DEPTHS];
    verify_samples[1] = crate::experts::MIN_VERIFY_SAMPLES;
    let mut measured = crate::experts::Measured {
        layers: 48,
        depth: 0,
        verifying: false,
        terms,
        verify_terms,
        verify_samples,
        plain_streak: 0,
        plain_reprobe_interval: crate::experts::PLAIN_REPROBE_INTERVAL,
        plain_confirmed_probes: 0,
        verify_streak: 0,
        verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
        verify_reprobe_active: false,
        paths: None,
        stall: None,
        front_stall: [None; crate::experts::DEPTHS - 1],
        verify_stall: [None; crate::experts::DEPTHS - 1],
        needed: [[None; crate::experts::DEPTHS]; 2],
        stand: None,
        accepts: [Some(0.85); crate::experts::DEPTHS - 1],
        fresh: [None; crate::experts::DEPTHS - 1],
        held: None,
    };
    let make_pricing = |measured: crate::experts::Measured| super::TwoRowPricing {
        measured: Some(measured),
        prices: prices.clone(),
        depth: 1,
        rows: crate::CHAINED_ROWS,
        verifies: 4,
        whole: true,
        yielded: false,
        overhead: None,
    };

    // 1. Proven slow 200 ms Verify(1) -> regime chooses Plain (`Form::Front(0)`)
    //    while `plain_streak < plain_reprobe_interval`.
    let locked = make_pricing(measured.clone());
    assert_eq!(locked.regime(1, 1).unwrap().unwrap().pass, Form::Front(0));
    assert_eq!(
        locked.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built { form: crate::BuiltForm::Plain, depths: std::collections::BTreeMap::new() }
    );

    // 2. Once `plain_streak` reaches `plain_reprobe_interval`, `built()`
    //    re-probes `Verify(1)` so a transient spike cannot permanently lock out
    //    drafting.
    measured.plain_streak = crate::experts::PLAIN_REPROBE_INTERVAL;
    let reprobing = make_pricing(measured);
    assert_eq!(
        reprobing.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built { form: crate::BuiltForm::Verify, depths: std::collections::BTreeMap::from([(RequestId(1), 1)]) }
    );
}

/// A whole banked domain holds every expert in VRAM and never reads storage, so
/// `two_row_pricing()` must succeed even when `StorageCosts` (`experts.read`)
/// is Pending/Unavailable. Conversely, when `two_row_pricing()` is `None` (e.g.
/// partial bank without measured `StorageCosts`), `front_pass()` must emit
/// `BuiltForm::Plain` rather than launching a dead depth-0 front head chain.
#[test]
fn whole_bank_prices_without_storage_costs_and_unpriced_front_pass_is_plain() {
    use crate::RequestId;
    use crate::assessment::{CostWalk, PendingPrices, PointRequest, Priced};
    let measure_without_read = |domain: &mut crate::domain::ExecutorDomain<crate::domain::fixtures::TestFamily>,
                                bindings: &mut crate::domain::StateBindings| {
        let pending = || PendingPrices::standing(PointRequest::Costs(CostWalk::Required));
        let experts = domain.family.bank.is_some().then(|| crate::ExpertMeasures {
            lines: Priced::Measured(std::sync::Arc::from([])),
            read: Priced::Pending(pending()),
            pass: Priced::Pending(pending()),
            tier_copy: Priced::Measured(None),
            convert: Priced::Measured(None),
        });
        let costs = crate::domain::fixtures::load_costs(domain.expert_bank_plan());
        domain
            .measure_load(crate::LoadMeasures { costs: Ok(costs), experts }, bindings)
            .unwrap();
    };

    for backend in bank_backends() {
        // 1. Whole bank (4/4) with Pending StorageCosts still returns TwoRowPricing.
        let (mut whole_domain, mut whole_bindings) = banked(backend, 4, 4);
        measure_without_read(&mut whole_domain, &mut whole_bindings);
        let pricing = whole_domain
            .two_row_pricing()
            .unwrap()
            .expect("whole bank must price two-row passes without disk StorageCosts");
        assert!(pricing.whole, "{backend:?}: 4/4 bank is whole");

        // 2. Partial bank (2/4 committed) with Pending StorageCosts returns None from
        //    two_row_pricing() and BuiltForm::Plain (not dead Front depth 0) from front_pass().
        let (mut partial_domain, mut partial_bindings) = banked(backend, 4, 2);
        measure_without_read(&mut partial_domain, &mut partial_bindings);
        assert!(
            partial_domain.two_row_pricing().unwrap().is_none(),
            "{backend:?}: partial bank waits for StorageCosts"
        );
        let req = [RequestId(1)];
        assert_eq!(
            partial_domain.front_pass(&req, &req).unwrap(),
            crate::FrontPass::Built {
                form: crate::BuiltForm::Plain,
                depths: std::collections::BTreeMap::new(),
            },
            "{backend:?}: unpriced front_pass must emit Plain, never dead Front depth 0"
        );
    }
}

/// On a whole bank where Pass 1 left an inflated `T(0)` baseline (locking
/// `Regime::pass()` into slower `Verify`), reaching `verify_reprobe_interval`
/// forces a `BuiltForm::Plain` re-measure; and when `Plain` is confirmed faster,
/// `TwoRowPricing::built()` obeys the backed-off `plain_reprobe_interval` rather
/// than re-probing every 16 passes.
#[test]
fn verify_streak_reprobes_plain_and_plain_reprobe_obeys_backed_off_interval() {
    use crate::RequestId;
    use magnitude_cost_model::{Form, Terms};
    let requests = [RequestId(1)];
    let prices = crate::domain::fixtures::load_costs(None).prices;
    let compute = |seconds: f64| Terms { compute: seconds, drive: 0., link: 0., cpu: 0., memory: 0. };

    // 1. Inflated T(0) = 60 ms locks whole bank into slower Verify (~49.2 ms/tok).
    let mut terms = [None; crate::experts::DEPTHS];
    terms[0] = Some(compute(0.060));
    let mut verify_terms = [None; crate::experts::DEPTHS];
    let mut verify_samples = [0; crate::experts::DEPTHS];
    for k in 1..crate::experts::DEPTHS {
        verify_terms[k] = Some(compute(0.050 + 0.005 * k as f64));
        verify_samples[k] = crate::experts::MIN_VERIFY_SAMPLES;
    }
    let mut measured = crate::experts::Measured {
        layers: 48,
        depth: 1,
        verifying: true,
        terms,
        verify_terms,
        verify_samples,
        plain_streak: 0,
        plain_reprobe_interval: crate::experts::PLAIN_REPROBE_INTERVAL,
        plain_confirmed_probes: 0,
        verify_streak: crate::experts::VERIFY_REPROBE_INTERVAL - 1,
        verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
        verify_reprobe_active: false,
        paths: None,
        stall: None,
        front_stall: [None; crate::experts::DEPTHS - 1],
        verify_stall: [None; crate::experts::DEPTHS - 1],
        needed: [[None; crate::experts::DEPTHS]; 2],
        stand: None,
        accepts: [Some(0.30); crate::experts::DEPTHS - 1],
        fresh: [None; crate::experts::DEPTHS - 1],
        held: None,
    };
    let make_pricing = |measured: crate::experts::Measured| super::TwoRowPricing {
        measured: Some(measured),
        prices: prices.clone(),
        depth: 1,
        rows: crate::CHAINED_ROWS,
        verifies: 4,
        whole: true,
        yielded: false,
        overhead: Some(magnitude_cost_model::VerifyOverhead::fixed(0.009)),
    };
    // Before verify_reprobe_interval: Regime chooses Verify (locked in over inflated 60 ms T(0)).
    let before = make_pricing(measured.clone());
    assert!(
        matches!(before.regime(1, 1).unwrap().unwrap().pass, Form::Verify(d) if d >= 1),
        "inflated 60 ms T(0) must lock regime into Verify"
    );
    assert!(matches!(
        before.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built { form: crate::BuiltForm::Verify, .. }
    ));
    // At verify_reprobe_interval: built() forces BuiltForm::Plain and Pass 1 allows
    // pipelining Pass 2 behind it (`breaks_plain_continuation == false`).
    measured.verify_streak = crate::experts::VERIFY_REPROBE_INTERVAL;
    let remeasure = make_pricing(measured.clone());
    assert_eq!(
        remeasure.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built {
            form: crate::BuiltForm::Plain,
            depths: std::collections::BTreeMap::new(),
        }
    );
    assert!(
        !remeasure.breaks_plain_continuation(1).unwrap(),
        "Pass 1 of verify_reprobe must allow pipelining Pass 2 behind it"
    );
    // Once Pass 1 completes (`verify_reprobe_active == true`), Pass 2 still builds
    // Plain while breaking further pipelining until Pass 2's measurement settles.
    measured.verify_streak = 0;
    measured.verify_reprobe_active = true;
    let remeasure_pass2 = make_pricing(measured.clone());
    assert_eq!(
        remeasure_pass2.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built {
            form: crate::BuiltForm::Plain,
            depths: std::collections::BTreeMap::new(),
        }
    );
    assert!(
        remeasure_pass2.breaks_plain_continuation(1).unwrap(),
        "Pass 2 of verify_reprobe must not queue Pass 3 before T(0) refreshes"
    );
    measured.verify_reprobe_active = false;

    // 2. Once refreshed to true T(0) = 45 ms (< 49.2 ms), Plain wins; with
    //    backed-off plain_reprobe_interval = 128, streak = 64 stays Plain.
    measured.terms[0] = Some(compute(0.045));
    measured.depth = 0;
    measured.verifying = false;
    measured.verify_streak = 0;
    measured.plain_streak = crate::experts::PLAIN_REPROBE_INTERVAL;
    measured.plain_reprobe_interval = crate::experts::PLAIN_REPROBE_INTERVAL * 2;
    let settled = make_pricing(measured.clone());
    assert_eq!(settled.regime(1, 1).unwrap().unwrap().pass, Form::Front(0));
    assert_eq!(
        settled.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built {
            form: crate::BuiltForm::Plain,
            depths: std::collections::BTreeMap::new(),
        }
    );
    measured.plain_streak = crate::experts::PLAIN_REPROBE_INTERVAL * 2;
    let backed_off_reprobe = make_pricing(measured);
    assert_eq!(
        backed_off_reprobe.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built {
            form: crate::BuiltForm::Verify,
            depths: std::collections::BTreeMap::from([(RequestId(1), 1)]),
        }
    );
    assert!(
        backed_off_reprobe.breaks_plain_continuation(1).unwrap(),
        "plain_reprobe_due must break pipelined plain continuation"
    );
    assert!(
        !settled.breaks_plain_continuation(1).unwrap(),
        "settled plain regime before reprobe interval must keep pipelining"
    );
    assert!(
        before.breaks_plain_continuation(1).unwrap(),
        "verify-preferring regime must break pipelined plain continuation"
    );
}

/// Owner #3 acceptance test: `Shadows` depth is observational coverage, NEVER
/// launch feasibility. When `rows = CHAINED_ROWS (16)` is feasible while
/// `Shadows` only observed `decode_rows = 8` (or `4`), `TwoRowPricing::regime()`
/// must return `Ok(Some(FrontRegime))` covering all 16 feasible depths, report
/// exact `observational_coverage_depths`, and supply explicit unmeasured priors
/// (`Needed::Shadow(last_observed)`, `wasted = None`, `stall = None`) for legal
/// widths beyond learned shadow depth instead of suppressing the regime.
#[test]
fn owner3_legal_width_beyond_learned_shadow_depth_receives_explicit_prior_never_none() {
    use magnitude_cost_model::{Needed, PathTerm, Terms, Waste};
    let prices = crate::domain::fixtures::load_costs(None).prices;
    for observed_depth in [8usize, 4usize] {
        let mut terms = [None; crate::experts::DEPTHS];
        terms[0] = Some(Terms { compute: 0.045, drive: 0.015, link: 0., cpu: 0., memory: 0. });
        let mut needed = [[None; crate::experts::DEPTHS]; 2];
        for d in 0..observed_depth {
            needed[0][d] = Some(Needed::Executed(10.0 - 0.5 * d as f64));
            needed[1][d] = Some(Needed::Shadow(10.0 - 0.25 * d as f64));
        }
        let drive = PathTerm {
            seconds: 0.0018,
            wasted: Waste {
                front: vec![Some(0.001); crate::experts::DEPTHS],
                verify: vec![Some(0.001); crate::experts::DEPTHS],
            },
        };
        let measured = crate::experts::Measured {
            layers: 40,
            depth: 0,
            verifying: false,
            terms,
            verify_terms: [None; crate::experts::DEPTHS],
            verify_samples: [0; crate::experts::DEPTHS],
            plain_streak: 0,
            plain_reprobe_interval: crate::experts::PLAIN_REPROBE_INTERVAL,
            plain_confirmed_probes: 0,
            verify_streak: 0,
            verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
            verify_reprobe_active: false,
            paths: Some(vec![drive]),
            stall: Some(0.0018),
            front_stall: [None; crate::experts::DEPTHS - 1],
            verify_stall: [None; crate::experts::DEPTHS - 1],
            needed,
            stand: Some(0.85),
            accepts: [Some(0.85); crate::experts::DEPTHS - 1],
            fresh: [Some(4.0); crate::experts::DEPTHS - 1],
            held: None,
        };
        let pricing = super::TwoRowPricing {
            measured: Some(measured),
            prices: prices.clone(),
            depth: 1,
            rows: crate::CHAINED_ROWS,
            verifies: 15,
            whole: false,
            yielded: false,
            overhead: None,
        };
        let front_regime = pricing
            .regime(1, 1)
            .unwrap()
            .expect("regime must never suppress legal widths beyond learned shadow depth");
        assert_eq!(front_regime.observational_coverage_depths, observed_depth);
        assert_eq!(front_regime.regime.resident.len(), crate::CHAINED_ROWS);
        assert_eq!(front_regime.regime.needed.front.len(), crate::CHAINED_ROWS);
        assert_eq!(front_regime.regime.needed.verify.len(), crate::CHAINED_ROWS);
        assert_eq!(front_regime.regime.paths[0].wasted.front.len(), crate::CHAINED_ROWS);
        assert_eq!(front_regime.regime.paths[0].wasted.verify.len(), crate::CHAINED_ROWS);
        // Depths beyond observed shadow coverage receive explicit unmeasured
        // `Needed::Shadow(last_observed)` and `wasted = None`.
        let last_front_misses = 10.0 - 0.5 * (observed_depth - 1) as f64;
        for d in observed_depth..crate::CHAINED_ROWS {
            assert_eq!(front_regime.regime.needed.front[d], Needed::Shadow(last_front_misses));
            assert_eq!(front_regime.regime.paths[0].wasted.front[d], None);
            assert_eq!(front_regime.regime.paths[0].wasted.verify[d], None);
        }
        // Legal widths beyond learned shadow depth remain priceable.
        let prior = front_regime.regime.verify_prior(15);
        assert_eq!(prior.len(), 16);
        assert!(prior.iter().all(|&s| s.is_finite() && s > 0.0));
    }
}

/// Immediately after a prompt group closes (`prompt_groups == 1`, `decode_steps == 0`),
/// `value_cache()` must value `CacheKind::Bank` over the workload prior's expected
/// decode steps per prompt rather than `0`, so warm `CacheKind::GraphSlots`
/// (`IdleClass`) with non-trivial CUDA rebuild cost yields to decode bank regrowth
/// instead of stranding prefill compute buffers for the entire decode.
#[test]
fn idle_graph_slots_yield_to_bank_at_decode_start_after_prompt_group() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::{CacheKind, CommittedKind};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        // Price the bank's decode savings, leaving `served.decode_steps == 0`.
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        assert_eq!(domain.served.borrow().decode_steps, 0, "{backend:?}: before decode starts");

        // Simulate a prompt group closing into `IdleClass` (`CacheKind::GraphSlots`)
        // with a positive rebuild cost (`1 ms` for `64 MiB` = `~16 ms/GB`):
        // before this fix (`decode_steps == 0` -> `Bank` valued at `Value::NONE`),
        // ANY positive `IdleClass` rebuild cost permanently blocked `graph_slots_yield_to_bank`.
        let idle_bytes = 64 * (1 << 20);
        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, idle_bytes))
            .expect("claim idle graph slots");
        ledger
            .change(|_| claim.entry().take(&claim.entry().change(), idle_bytes, seismic::memory::Wiring::Pageable))
            .expect("allocate idle graph slots");
        ledger.change(|_| domain.idle_class.idle(None, [claim]));
        domain.idle_class.record_rebuild(0.001, false);
        domain.served.borrow_mut().prompt_groups = 1;

        domain.value_cache(None).unwrap();
        let entries = ledger.entries();
        let bank_vals: Vec<_> = entries
            .iter()
            .filter(|e| matches!(e.holding, crate::memory::ledger::Holding::Cache(CacheKind::Bank)))
            .map(|e| (e.bytes, e.value))
            .collect();
        let gs_vals: Vec<_> = entries
            .iter()
            .filter(|e| matches!(e.holding, crate::memory::ledger::Holding::Cache(CacheKind::GraphSlots)))
            .map(|e| (e.bytes, e.value))
            .collect();
        assert!(
            ledger.estimate().graph_slots_yield_to_bank(),
            "{backend:?}: idle GraphSlots must yield to Bank at decode start (bank={bank_vals:?}, gs={gs_vals:?}, prior_steps={:?})",
            domain.prior().map(|p| p.decode_steps())
        );
        let released = domain.idle_class.release();
        for cached in &released {
            let bytes = cached.bytes();
            ledger.change(|_| cached.entry().freed(&cached.entry().change(), bytes, seismic::memory::Wiring::Pageable));
        }
        drop(released);
    }
}

/// Device-tier `Experts` growth must defer while an async `IdleClass`
/// `release_idle_slots` worker is still running, even when current `est.free()`
/// already covers a partial growth step — preventing `bank.grow` from racing
/// retiring prompt-group buffers and fragmenting growth into a smaller step.
#[test]
fn device_bank_growth_defers_while_async_slot_release_is_in_flight() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 2);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let started = domain.resources.release_idle_slots(
            Vec::new(),
            Some(Box::new(move || {
                let _ = gate_rx.recv();
            })),
            crate::CompletionWake::new(move || {
                let _ = done_tx.send(());
            }),
        );
        assert!(started, "{backend:?}: retired closure starts async release worker");
        assert!(domain.resources.releasing_slots(), "{backend:?}");

        // Even with ample free room for growth (`2 -> 4`), device-tier bank growth
        // defers while the async slot/buffer release is in flight.
        let step = domain
            .follow_cache_targets(
                &mut bindings,
                crate::CompletionWake::new(|| {}),
                crate::CompletionWake::new(|| {}),
            )
            .unwrap();
        assert_eq!(step, Followed::Grew(BankStep::Deferred), "{backend:?}");

        // Once the release worker finishes and is consumed, bank growth proceeds.
        let _ = gate_tx.send(());
        done_rx.recv_timeout(Duration::from_secs(5)).expect("release worker finishes");
        assert!(domain.advance_slot_release().is_some(), "{backend:?}");
        assert!(!domain.resources.releasing_slots(), "{backend:?}");

        let step = domain
            .follow_cache_targets(
                &mut bindings,
                crate::CompletionWake::new(|| {}),
                crate::CompletionWake::new(|| {}),
            )
            .unwrap();
        assert!(
            matches!(step, Followed::Grew(BankStep::Begun(_))),
            "{backend:?}: bank growth begins once async slot release completes, got {step:?}"
        );
    }
}

/// Host-tier `BankHolding::Host` growth must evict yielding `IdleClass`
/// (`CacheKind::GraphSlots`) on the host ledger just like device-tier
/// `BankHolding::Experts` does on the device ledger: setting
/// `wants_idle_class_gap` when not quiet and releasing `IdleClass` when quiet.
#[test]
fn host_bank_growth_evicts_yielding_idle_graph_slots() {
    use crate::memory::ledger::{CacheKind, CommittedKind};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let host_ledger = domain.resources.ledgers().host().clone();
        let device_ledger = domain.resources.ledgers().device().clone();
        if host_ledger.store() == device_ledger.store() {
            continue;
        }

        // Configure a host tier at 0 slots (ceiling = 3 GiB, 1 byte/slot in FakeBank)
        // inside a 4 GiB host budget and hold 2 GiB of yielding `IdleClass`
        // (`CacheKind::GraphSlots`) so growing Host 0 -> 3 GiB cannot fit without
        // evicting `GraphSlots`.
        let gib = 1u64 << 30;
        super::super::fixtures::host_tier(&mut domain, 3 * gib);
        let start = Instant::now();
        // Give device ample room so Experts holds at 4/4, and give host 4 GiB total
        // budget so growing Host 0 -> 3 GiB requires releasing the 2 GiB
        // `GraphSlots` held in `IdleClass`.
        read(&device_ledger, start + Duration::from_millis(100));
        read(&device_ledger, start + Duration::from_millis(200));
        let read_host = |at: Instant| {
            let available = (4 * gib).saturating_sub(host_ledger.estimate().allocated());
            host_ledger.read(host_ledger.sampled(at), Reading::device(4 * gib, available, NO_LAG));
        };
        read_host(start + Duration::from_millis(100));
        read_host(start + Duration::from_millis(200));

        let idle_bytes = 2 * gib;
        let claim = host_ledger
            .change(|keeping| host_ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, idle_bytes))
            .expect("claim host idle graph slots");
        let entry = claim.entry();
        host_ledger
            .change(|_| entry.take(&entry.change(), idle_bytes, seismic::memory::Wiring::Pageable))
            .expect("allocate host idle graph slots");
        host_ledger.change(|_| domain.idle_class.idle(None, [claim]));
        read_host(start + Duration::from_millis(300));
        assert_eq!(host_ledger.estimate().cache_of(CacheKind::GraphSlots), idle_bytes);
        assert!(host_ledger.estimate().graph_slots_yield_to_bank(), "unvalued GraphSlots yields to host Bank");

        // 1. While the bank is NOT in a gap (`quiet() == None`), growing the host
        //    tier defers and requests a quiet gap (`wants_idle_class_gap == true`).
        super::super::fixtures::fake_bank(&domain)
            .steps
            .store(1, std::sync::atomic::Ordering::Relaxed);
        let step = domain
            .follow_cache_targets(
                &mut bindings,
                crate::CompletionWake::new(|| {}),
                crate::CompletionWake::new(|| {}),
            )
            .unwrap();
        assert_eq!(step, Followed::Grew(BankStep::Deferred));
        assert!(
            domain.wants_idle_class_gap.get(),
            "host-tier growth blocked on non-quiet bank must set wants_idle_class_gap"
        );
        assert_eq!(domain.idle_class.bytes(), idle_bytes, "IdleClass must remain intact while not quiet");

        // 2. Once the bank is quiet (`steps == 0`), `follow_cache_targets` clears
        //    `wants_idle_class_gap`, releases `IdleClass` (synchronously when no
        //    recorded graph slots or retired group buffers exist), and immediately
        //    begins growing `BankHolding::Host` into the freed host room.
        host_ledger.change(|_| entry.freed(&entry.change(), idle_bytes, seismic::memory::Wiring::Pageable));
        super::super::fixtures::fake_bank(&domain)
            .steps
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let step = domain
            .follow_cache_targets(
                &mut bindings,
                crate::CompletionWake::new(|| {}),
                crate::CompletionWake::new(|| {}),
            )
            .unwrap();
        assert_eq!(
            step,
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Host)),
            "host-tier bank growth begins immediately after synchronous IdleClass release"
        );
        assert!(!domain.wants_idle_class_gap.get(), "wants_idle_class_gap must clear once IdleClass detaches");
        assert_eq!(domain.idle_class.bytes(), 0, "IdleClass must be released");
    }
}

/// WholeForm::Bank + MTP width selection with high acceptance (~95%):
/// 1. With clean unobserved `fresh = [None; ...]` (no corrupt `0.0` prefix from
///    empty whole-bank route reads), `TwoRowPricing::regime()` extrapolates
///    unmeasured deeper verify depths smoothly and expands `K` past `2..3`
///    whenever wider `K` lowers `ms/tok` over `K=0` and `K=2..3`.
/// 2. Under `whole -> partial` (when streaming miss cost returns) or when
///    per-depth survival drops, the exact same `TwoRowPricing` narrows `K`.
#[test]
fn whole_bank_mtp_expands_without_empty_fresh_cliff_and_narrows_on_partial_or_drop() {
    use magnitude_cost_model::{Form, Needed, PathTerm, Terms, VerifyOverhead, Waste};
    let prices = crate::domain::fixtures::load_costs(None).prices;
    let compute = |seconds| Terms { compute: seconds, drive: 0., link: 0., cpu: 0., memory: 0. };

    // Measured compute through k=3 (modeled on sparky/M4 Pro Qwen3.8 Q2):
    // k=0: 31.6 ms, k=1: 38.3 ms, k=2: 50.3 ms, k=3: 50.5 ms;
    // overhead: 5.2 ms fixed + 3.0 ms/step; ~95% conditional acceptance on 1..=3.
    let mut terms = [None; crate::experts::DEPTHS];
    terms[0] = Some(compute(0.0316));
    let mut verify_terms = [None; crate::experts::DEPTHS];
    verify_terms[1] = Some(compute(0.0383));
    verify_terms[2] = Some(compute(0.0503));
    verify_terms[3] = Some(compute(0.0505));
    let mut verify_samples = [0u64; crate::experts::DEPTHS];
    verify_samples[1] = 4;
    verify_samples[2] = 4;
    verify_samples[3] = 20;
    let mut accepts = [None; crate::experts::DEPTHS - 1];
    accepts[0] = Some(0.98);
    accepts[1] = Some(0.98);
    accepts[2] = Some(0.95);

    let base_measured = crate::experts::Measured {
        layers: 48,
        depth: 3,
        verifying: true,
        terms,
        verify_terms,
        verify_samples,
        plain_streak: 0,
        plain_reprobe_interval: crate::experts::PLAIN_REPROBE_INTERVAL,
        plain_confirmed_probes: 0,
        verify_streak: 0,
        verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
        verify_reprobe_active: false,
        paths: None,
        stall: None,
        front_stall: [None; crate::experts::DEPTHS - 1],
        verify_stall: [None; crate::experts::DEPTHS - 1],
        needed: [[None; crate::experts::DEPTHS]; 2],
        stand: None,
        accepts,
        fresh: [None; crate::experts::DEPTHS - 1],
        held: None,
    };

    let make_pricing = |measured: crate::experts::Measured, whole: bool| super::TwoRowPricing {
        measured: Some(measured),
        prices: prices.clone(),
        depth: 4096,
        rows: crate::CHAINED_ROWS,
        verifies: 15,
        whole,
        yielded: false,
        overhead: Some(VerifyOverhead { fixed: 0.0052, per_step: 0.0030 }),
    };

    // 1. Clean unobserved `fresh = [None; ...]`: smooth scaling, expands past k=3!
    let clean = make_pricing(base_measured.clone(), true)
        .regime(1, 1)
        .unwrap()
        .expect("clean whole-bank regime");
    let Form::Verify(clean_k) = clean.pass else {
        panic!("expected Verify on high-acceptance whole bank, got {:?}", clean.pass);
    };
    assert!(
        clean_k >= 5,
        "clean whole-bank MTP with 95% acceptance must expand past k=3, got k={clean_k} (vtime 1..=7: {:?})",
        (1..=7).map(|k| clean.regime.verify_time(k)).collect::<Vec<_>>()
    );
    assert!(
        clean.regime.verify_time(clean_k) < clean.regime.verify_time(3)
            && clean.regime.verify_time(clean_k) < clean.regime.time(0),
        "chosen wider k={clean_k} must strictly beat both k=3 and plain k=0 in ms/tok"
    );

    // 2. Acceptance drop at depth 3 (e.g. hard passage -> 5% at depth 3):
    //    same scorer immediately narrows K back down.
    let mut dropped = base_measured.clone();
    dropped.accepts[2] = Some(0.05);
    let dropped_regime = make_pricing(dropped, true).regime(1, 1).unwrap().unwrap();
    let Form::Verify(dropped_k) = dropped_regime.pass else {
        panic!("expected Verify on partial acceptance drop, got {:?}", dropped_regime.pass);
    };
    assert!(
        dropped_k <= 2,
        "acceptance drop at depth 3 must narrow K to <=2, got k={dropped_k}"
    );

    // 3. `whole -> partial` transition (streaming miss cost returns):
    //    heavy drive miss cost per additional verify row narrows K relative to whole bank.
    let mut partial = base_measured;
    let mut needed = [[None; crate::experts::DEPTHS]; 2];
    for d in 0..crate::experts::DEPTHS {
        needed[0][d] = Some(Needed::Executed(40.0));
        needed[1][d] = Some(Needed::Shadow(40.0));
    }
    partial.needed = needed;
    partial.paths = Some(vec![PathTerm {
        seconds: 0.0025, // 100 ms/tok drive-bound
        wasted: Waste {
            front: vec![Some(0.0); crate::experts::DEPTHS],
            verify: vec![Some(0.0); crate::experts::DEPTHS],
        },
    }]);
    partial.stall = Some(0.0025);
    let partial_regime = make_pricing(partial, false).regime(1, 1).unwrap().unwrap();
    assert!(
        partial_regime.pass.depth() < clean_k,
        "whole -> partial with heavy miss cost must narrow depth below whole-bank k={clean_k}, got {:?}",
        partial_regime.pass
    );
}

/// On discrete GPUs (`host.store() != device.store()`), releasing or opening
/// past an idle drafter whose cache relief took parks its weights into host RAM
/// (under a `CommittedKind::Component` host claim) instead of unloading them,
/// so later restoration via `bind_component(Head)` needs zero disk re-import
/// and releases the host claim. When host RAM cannot admit the park or on
/// unified memory (`host.store() == device.store()`), both paths fall back
/// cleanly to unloading the drafter.
#[test]
fn discrete_gpu_parks_taken_idle_drafter_to_host_and_falls_back_cleanly() {
    use crate::domain::{ProgramFamily as _, ReservationLane};
    use crate::memory::ledger::{CacheKind, Frees, ReliefBoundary};

    let (directory, _, mut domain, mut bindings) =
        crate::domain::fixtures::loaded::drafted("discrete-parks-taken-idle-drafter");

    let unified_ledgers = domain.resources.ledgers().clone();
    let device_ledger = unified_ledgers.device().clone();

    let take_idle_drafter = |domain: &mut crate::domain::ExecutorDomain, device_ledger: &Ledger| -> u64 {
        domain.idle_optional();
        let cached = device_ledger.estimate().cache_of(CacheKind::Drafter);
        assert!(cached > 0, "bound drafter must idle as CacheKind::Drafter");
        let total_cache = device_ledger.estimate().cache().max(cached);
        let plan = device_ledger
            .plan_relief(total_cache, Relief::CacheOnly, Frees::Room)
            .expect("idle drafter yields to relief");
        let relieved = device_ledger.change(|keeping| {
            device_ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle)
        });
        assert!(relieved.reclaimed > 0, "idle relief must synchronously reclaim the idle drafter cache");
        cached
    };

    // 1. Discrete GPU (`host.store() != device.store()`), `ReliefBoundary::Idle`:
    //    synchronously parks the idle drafter into host RAM inside `execute`,
    //    frees device weights, unbinds the family, holds a host claim, and restores cleanly.
    let (split_ledgers, host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.family.head_is_bound());
    assert!(domain.head_component.imported());
    let own_bytes = domain.head_component.own_bytes().unwrap();
    assert!(own_bytes > 0, "real MTP head has non-zero resident weight bytes");
    domain.served.borrow_mut().drafter = 7;

    domain.set_test_ledgers(split_ledgers.clone());
    take_idle_drafter(&mut domain, &device_ledger);
    assert!(domain.head_component.is_parked(), "idle drafter must be synchronously parked in host RAM");
    assert!(!domain.head_component.imported(), "parking must release device weight allocations");
    assert!(!domain.family.head_is_bound(), "parking must unbind the drafter on the family");
    assert!(!domain.head_component.has_idle_cache(), "idle cache must be dropped once parked");
    assert_eq!(device_ledger.estimate().cache_of(CacheKind::Drafter), 0);
    assert_eq!(domain.served.borrow().drafter, 7, "parking preserves drafter served count");
    assert!(
        host_ledger.estimate().committed() >= own_bytes,
        "host ledger must hold the parked drafter claim ({} >= {own_bytes})",
        host_ledger.estimate().committed()
    );

    // Restoring from parked rebinds the drafter and frees the host claim
    // (restore `unified_ledgers` for `bind_component`'s `Machine::Still` host grant read).
    domain.set_test_ledgers(unified_ledgers.clone());
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.family.head_is_bound());
    assert!(domain.head_component.imported());
    assert!(!domain.head_component.is_parked());
    assert_eq!(host_ledger.estimate().committed(), 0, "restoring drops the host park claim");

    // 2. Discrete GPU, `InFlight` logical yield -> `open_state_at` (`open_served`):
    //    parks the logically-taken idle drafter into host RAM before opening the incoming request.
    domain.set_test_ledgers(split_ledgers);
    domain.idle_optional();
    let total_cache = device_ledger.estimate().cache();
    let plan = device_ledger
        .plan_relief(total_cache, Relief::CacheOnly, Frees::Room)
        .expect("idle drafter yields to in-flight relief");
    let relieved = device_ledger.change(|keeping| {
        device_ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight)
    });
    assert!(relieved.yielded > 0 && domain.head_component.idle_taken());
    domain
        .install_input(crate::RequestId(1), magnitude_family_contracts::PreparedModelInput::continuation_only())
        .unwrap();
    assert!(domain.open_served(&mut bindings, crate::RequestId(1), None).unwrap().is_empty());
    assert!(domain.head_component.is_parked(), "open_state_at must park a taken idle drafter on discrete GPUs");
    assert!(!domain.head_component.imported());
    assert!(host_ledger.estimate().committed() >= own_bytes);
    domain.close(crate::RequestId(1)).unwrap();

    // 3. Discrete GPU with full host RAM (`free = 0`): falls back cleanly to
    //    synchronously unloading the idle drafter and leaves zero host claim.
    domain.set_test_ledgers(unified_ledgers.clone());
    domain.bind_component(ReservationLane::Head).unwrap();
    assert_eq!(host_ledger.estimate().committed(), 0);
    let (tight_host_ledgers, tight_host) = unified_ledgers.with_split_host_store(1 << 30, 0);
    domain.set_test_ledgers(tight_host_ledgers);
    take_idle_drafter(&mut domain, &device_ledger);
    assert!(!domain.head_component.is_parked(), "full host RAM must fall back to unloading");
    assert!(!domain.head_component.imported());
    assert!(!domain.head_component.has_idle_cache());
    assert_eq!(domain.served.borrow().drafter, 0, "unloading resets drafter served count");
    assert_eq!(tight_host.estimate().committed(), 0);

    // 4. Unified store (`host.store() == device.store()`): never parks,
    //    falls back cleanly to synchronously unloading the idle drafter.
    domain.set_test_ledgers(unified_ledgers);
    domain.bind_component(ReservationLane::Head).unwrap();
    take_idle_drafter(&mut domain, &device_ledger);
    assert!(!domain.head_component.is_parked());
    assert!(!domain.head_component.imported());
    assert!(!domain.head_component.has_idle_cache());

    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// `vision_idle()` must track pending image encodings rather than whether any
/// resident request carried images in its prompt:
/// - While an image has not yet reconciled into `image_features`, `vision_idle()`
///   is `false` and `vision_component` stays `Bound`.
/// - Once all images of every resident request have been encoded and installed
///   into `image_features`, `reconcile(PendingPayload::Encode)` immediately
///   transitions `vision_component` to evictable `CacheKind::Vision` and
///   `vision_idle()` returns `true` even while the multimodal request remains
///   resident for text prefill and decode.
#[test]
fn vision_idle_releases_after_encode_reconciles_while_request_remains_resident() {
    use crate::domain::{
        FeatureRef, Outcome, PendingOperationOutcome, PendingPayload, PhysicalDecision,
        ProgramFamily as _, ReservationLane, Timed, WorkKind,
    };
    use crate::memory::ledger::CacheKind;
    use crate::Operation;
    use magnitude_artifacts::{
        BoundaryRule, InputLayout, InputSpan,
        media::{DType, PreparedTensor},
    };
    use magnitude_family_contracts::{
        PreparedModelInput, PreparedVisionInput, TokenId, TokenPlan, VisionPositionBlend,
        VisionSpatialControls,
    };

    let (directory, definition, mut domain, mut bindings) =
        crate::domain::fixtures::loaded::drafted_with_vision("vision-idle-after-encode");
    let device_ledger = domain.resources.ledgers().device().clone();

    let make_image = || {
        let pixels = PreparedTensor::new(
            "pixel_values".into(),
            DType::F32,
            vec![4, 24],
            vec![0; 4 * 24 * 4],
        )
        .unwrap();
        let spatial = VisionSpatialControls::new(
            (0..4).collect(),
            vec![[0, 0]; 4],
            Some(VisionPositionBlend {
                indices: std::array::from_fn(|_| vec![0; 4]),
                coefficients: std::array::from_fn(|_| vec![0.25; 4]),
            }),
            Vec::new(),
        )
        .unwrap();
        PreparedVisionInput::new(&definition, [1, 2, 2], pixels, spatial).unwrap()
    };
    let placements = [(1usize, "img-a"), (3usize, "img-b")];
    let count = 5usize;
    let mut tokens = vec![TokenId(1); count];
    let spans = placements
        .iter()
        .map(|&(start, identity)| {
            tokens[start] = TokenId(2);
            InputSpan {
                start,
                end: start + 1,
                identity: identity.into(),
                boundaries: BoundaryRule::Causal,
                language_history: false,
            }
        })
        .collect();
    let input = PreparedModelInput::new(
        &definition,
        TokenPlan::new(tokens, InputLayout::new(count, spans).unwrap()).unwrap(),
        (0..count as i32).map(|position| [position; 3]).collect(),
        count,
        (0..=count).collect(),
        placements
            .iter()
            .map(|&(_, identity)| (identity.to_owned(), make_image()))
            .collect(),
    )
    .unwrap();

    let req = crate::RequestId(1);
    domain.install_input(req, input).unwrap();
    let encodes = domain.open_served(&mut bindings, req, None).unwrap();
    assert_eq!(encodes.len(), 2, "2-image prompt opens 2 Encode operations");

    domain.bind_component(ReservationLane::Vision).unwrap();
    assert!(domain.family.vision_is_bound());
    assert!(!domain.vision_idle(), "2 unencoded images keep vision_idle() false");
    domain.idle_optional();
    assert!(
        !domain.vision_component.has_idle_cache(),
        "pending image encodes prevent idling vision_component"
    );

    let encode_images: Vec<_> = encodes
        .into_iter()
        .map(|op| match op {
            Operation::Encode { image, .. } => image,
            other => panic!("expected Encode operation, got {other:?}"),
        })
        .collect();

    let resource_id = domain.resource_identity().clone();
    let make_outcome = |image: crate::ImageRef| PendingOperationOutcome {
        request: req,
        outcome: Outcome::Encode {
            features: FeatureRef::logical(
                resource_id.clone(),
                1,
                definition.decoder.hidden as usize,
            )
            .unwrap(),
        },
        payload: PendingPayload::Encode { image },
        rows: 0,
        committed_rows: 0,
        kind: WorkKind::Prefill,
        physical_duration: Duration::ZERO,
        timed: Timed::Settled,
    };

    // After reconciling the first image, one image still awaits encoding.
    domain
        .reconcile(make_outcome(encode_images[0].clone()), PhysicalDecision::rows(0))
        .unwrap();
    assert!(!domain.vision_idle(), "1 remaining unencoded image keeps vision_idle() false");
    assert!(!domain.vision_component.has_idle_cache());

    // After reconciling the second image, `vision_idle()` immediately becomes
    // true and `vision_component` transitions to evictable `CacheKind::Vision`
    // while the multimodal request remains resident for text prefill & decode.
    domain
        .reconcile(make_outcome(encode_images[1].clone()), PhysicalDecision::rows(0))
        .unwrap();
    assert!(domain.resident(req).is_some(), "request remains resident after vision encode");
    assert!(!domain.optional_idle(), "resident request keeps optional_idle() false");
    assert!(
        domain.vision_idle(),
        "once all images are installed in image_features, vision_idle() must be true"
    );
    assert!(
        domain.vision_component.has_idle_cache(),
        "reconcile(Encode) must immediately idle vision_component once vision_idle() is true"
    );
    assert!(
        device_ledger.estimate().cache_of(CacheKind::Vision) > 0,
        "idled vision_component must be reclaimable as CacheKind::Vision during text prefill/decode"
    );

    domain.close(req).unwrap();
    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// Demand-triggered `Head` XOR `Vision` residency under tight device VRAM:
/// - On a discrete GPU (`host.store() != device.store()`), when device VRAM
///   holds `Head` OR `Vision` individually but not both simultaneously,
///   `bind_component(Vision)` reversibly parks `Head` into host RAM (holding a
///   host claim and releasing device VRAM), and once `vision_idle()` is true
///   `bind_component(Head)` parks `Vision` (if host RAM has room; otherwise
///   unloads `Vision`) and restores `Head` from host RAM, and vice versa.
/// - On unified memory (`host.store() == device.store()`), neither component
///   parks to host RAM; each demand-unloads the opposing component cleanly and
///   re-imports on demand.
#[test]
fn head_and_vision_mutually_exclude_via_host_park_on_discrete_and_unload_on_unified() {
    use crate::domain::{ProgramFamily as _, ReservationLane};
    use crate::memory::ledger::CommittedKind;

    let (directory, _, mut domain, _bindings) =
        crate::domain::fixtures::loaded::drafted_with_vision("head-xor-vision");

    let unified_ledgers = domain.resources.ledgers().clone();
    let device_ledger = unified_ledgers.device().clone();

    // Probe real resident weight bytes of each component by binding once on
    // ample memory, then unloading both before shaping the tight VRAM ceiling.
    domain.bind_component(ReservationLane::Head).unwrap();
    let head_own = domain.head_component.own_bytes().unwrap();
    domain.bind_component(ReservationLane::Vision).unwrap();
    let vision_own = domain.vision_component.own_bytes().unwrap();
    assert!(head_own > 0, "fixture MTP head has non-zero resident weight bytes");
    assert!(vision_own > 0, "fixture vision projector has non-zero resident weight bytes");
    domain.unload_component(crate::domain::OptionalComponent::Drafter, ());
    domain.unload_component(crate::domain::OptionalComponent::Vision, ());

    // Exact per-component peak needed to bind each component alone (weights +
    // upload peak + binding constants), plus a small margin strictly smaller
    // than `min(head_own, vision_own)` so both cannot coexist simultaneously.
    let head_consts = domain
        .head_component
        .loader()
        .unwrap()
        .binding_constant_allocations()
        .unwrap()
        .into_iter()
        .sum::<u64>();
    let vision_consts = domain
        .vision_component
        .loader()
        .unwrap()
        .binding_constant_allocations()
        .unwrap()
        .into_iter()
        .sum::<u64>();
    let margin = head_own.min(vision_own) / 2;
    let head_peak = domain.execution.resources().bytes().head_weights
        + domain.execution.load().head_upload_peak_bytes()
        + head_consts;
    let vision_peak = domain.execution.resources().bytes().vision_weights
        + domain.execution.load().vision_upload_peak_bytes()
        + vision_consts;

    // Helper: claim a temporary filler on `device_ledger` leaving only
    // `keep_free` bytes free so the target component cannot fit beside the
    // currently bound opposing component, but DOES fit once it is evicted.
    let fill_device_to_leave = |keep_free: u64| {
        let free_now = device_ledger.estimate().free();
        let take = free_now.saturating_sub(keep_free);
        assert!(take > 0, "test machine must have enough free memory to shape tight VRAM budget");
        device_ledger
            .change(|keeping| {
                device_ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, take)
            })
            .expect("filler claim fits")
    };

    // 1. Discrete GPU (`host.store() != device.store()`):
    //    Bind `Head` first, then constrain VRAM so `Vision` cannot fit beside
    //    `Head` (`free < vision_peak`), while `free + head_own >= vision_peak`.
    let (split_ledgers, host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);
    domain.set_test_ledgers(split_ledgers.clone());

    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.family.head_is_bound());
    assert!(!domain.family.vision_is_bound());

    let filler_for_vision =
        fill_device_to_leave((vision_peak + margin).saturating_sub(head_own).min(vision_peak - 1));
    assert!(
        device_ledger.estimate().free() < vision_peak,
        "sanity: Vision cannot fit alongside bound Head"
    );

    // `bind_component(Vision)` must park `Head` to host RAM and bind `Vision`.
    domain.bind_component(ReservationLane::Vision).unwrap();
    drop(filler_for_vision);
    assert!(domain.family.vision_is_bound(), "Vision bound after parking Head");
    assert!(domain.vision_component.imported());
    assert!(!domain.family.head_is_bound(), "Head unbound while Vision is bound");
    assert!(domain.head_component.is_parked(), "discrete GPU parks Head to host RAM");
    assert!(!domain.head_component.imported(), "parked Head releases device weights");
    assert!(
        host_ledger.estimate().committed() >= head_own,
        "host ledger holds parked Head ({} >= {head_own})",
        host_ledger.estimate().committed()
    );

    // With `vision_idle() == true`, shape VRAM so restoring `Head` (`head_own +
    // head_consts`) cannot fit beside `Vision`, forcing `Vision` to park to
    // host RAM (since host has ample free RAM) while restoring `Head`.
    assert!(domain.vision_idle());
    let head_restore_peak = head_own + head_consts;
    let filler_for_head = fill_device_to_leave(
        (head_restore_peak + margin)
            .saturating_sub(vision_own)
            .min(head_restore_peak - 1),
    );
    domain.bind_component(ReservationLane::Head).unwrap();
    drop(filler_for_head);
    assert!(domain.family.head_is_bound(), "Head restored from host RAM");
    assert!(domain.head_component.imported());
    assert!(!domain.head_component.is_parked());
    assert!(!domain.family.vision_is_bound(), "Vision evicted when Head restored");
    assert!(domain.vision_component.is_parked(), "Vision parked to host RAM when host RAM is free");
    assert!(!domain.vision_component.imported());
    assert!(
        host_ledger.estimate().committed() >= vision_own,
        "host ledger holds parked Vision ({} >= {vision_own})",
        host_ledger.estimate().committed()
    );

    // Switching back to `Vision` restores `Vision` from parked host RAM and
    // parks `Head` back to host RAM.
    let vision_restore_peak = vision_own + vision_consts;
    let filler_for_vision_restore = fill_device_to_leave(
        (vision_restore_peak + margin)
            .saturating_sub(head_own)
            .min(vision_restore_peak - 1),
    );
    domain.bind_component(ReservationLane::Vision).unwrap();
    drop(filler_for_vision_restore);
    assert!(domain.family.vision_is_bound(), "Vision restored from parked host RAM");
    assert!(!domain.vision_component.is_parked());
    assert!(domain.head_component.is_parked(), "Head parked back to host RAM");
    assert!(host_ledger.estimate().committed() >= head_own);

    // Tight host RAM (`free = 0`): `bind_component(Head)` falls back cleanly to
    // unloading `Vision` (instead of parking it) while still restoring `Head`.
    let (tight_host_ledgers, tight_host) = unified_ledgers.with_split_host_store(1 << 30, 0);
    domain.set_test_ledgers(tight_host_ledgers);
    let filler_tight_host = fill_device_to_leave(
        (head_restore_peak + margin)
            .saturating_sub(vision_own)
            .min(head_restore_peak - 1),
    );
    domain.bind_component(ReservationLane::Head).unwrap();
    drop(filler_tight_host);
    assert!(domain.family.head_is_bound());
    assert!(!domain.head_component.is_parked());
    assert!(!domain.family.vision_is_bound());
    assert!(
        !domain.vision_component.is_parked() && !domain.vision_component.imported(),
        "tight host RAM falls back to unloading Vision instead of parking"
    );
    assert_eq!(tight_host.estimate().committed(), 0);
    assert_eq!(host_ledger.estimate().committed(), 0, "restoring Head released its prior host claim");

    // 2. Unified memory (`host.store() == device.store()`):
    //    `bind_component(Vision)` unloads `Head` cleanly (never parks), and
    //    `bind_component(Head)` unloads `Vision` cleanly (never parks).
    domain.set_test_ledgers(unified_ledgers);
    let filler_uma_vision =
        fill_device_to_leave((vision_peak + margin).saturating_sub(head_own).min(vision_peak - 1));
    domain.bind_component(ReservationLane::Vision).unwrap();
    drop(filler_uma_vision);
    assert!(domain.family.vision_is_bound());
    assert!(!domain.family.head_is_bound());
    assert!(
        !domain.head_component.is_parked() && !domain.head_component.imported(),
        "unified memory unloads Head instead of parking"
    );

    let filler_uma_head =
        fill_device_to_leave((head_peak + margin).saturating_sub(vision_own).min(head_peak - 1));
    domain.bind_component(ReservationLane::Head).unwrap();
    drop(filler_uma_head);
    assert!(domain.family.head_is_bound());
    assert!(!domain.family.vision_is_bound());
    assert!(
        !domain.vision_component.is_parked() && !domain.vision_component.imported(),
        "unified memory unloads Vision instead of parking"
    );

    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// Idle optional components are valued from their measured import+bind time
/// (even without streamed `expert_measures`), with at least one use credited
/// so freshly loaded components are never treated as zero-cost cache.
#[test]
fn idle_drafter_valued_from_measured_import_seconds() {
    use crate::memory::ledger::{CacheKind, Holding, Value};
    let (directory, mut domain, _bindings, ledger) = holding_an_idle_drafter("idle-drafter-import-seconds", false);
    domain.served.borrow_mut().drafter_import_seconds = 4.8;
    domain.value_cache(None).unwrap();
    let drafter_value = ledger
        .entries()
        .into_iter()
        .find(|entry| entry.holding == Holding::Cache(CacheKind::Drafter))
        .expect("idle drafter entry")
        .value;
    let expected = Value::recompute(4.8, 1, std::num::NonZeroU64::new(4096).unwrap());
    assert_eq!(drafter_value, expected, "drafter cache must reflect measured import seconds");
    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

#[test]
fn served_surrender_rate_scales_proportionally_across_class_sizes() {
    let mut served = super::Served::default();
    assert_eq!(served.graph_slots_surrender_seconds_for(1_000_000_000, true), None);
    assert_eq!(served.graph_slots_surrender_seconds_for(1_000_000_000, false), None);

    // Observe surrender at `1 GB` (`0.1 s`), then value at `1 GB` and `2 GB`:
    // - Discrete CUDA (`scale_by_bytes = true`) scales proportionally (`0.1 s -> 0.2 s`).
    // - Non-discrete (`scale_by_bytes = false`) preserves raw `0.1 s` verbatim.
    let bytes_1 = 1_000_000_000_u64;
    let bytes_2 = 2 * bytes_1;
    served.record_graph_slots_surrender(0.1, bytes_1);

    let cuda_1 = served.graph_slots_surrender_seconds_for(bytes_1, true).unwrap();
    let cuda_2 = served.graph_slots_surrender_seconds_for(bytes_2, true).unwrap();
    assert!((cuda_1 - 0.1).abs() < 1e-12, "expected 0.1s at 1 GB on discrete CUDA, got {cuda_1}");
    assert!((cuda_2 - 0.2).abs() < 1e-12, "expected 0.2s at 2 GB on discrete CUDA, got {cuda_2}");

    let fallback_1 = served.graph_slots_surrender_seconds_for(bytes_1, false).unwrap();
    let fallback_2 = served.graph_slots_surrender_seconds_for(bytes_2, false).unwrap();
    assert!((fallback_1 - 0.1).abs() < 1e-12, "expected raw 0.1s at 1 GB on non-discrete, got {fallback_1}");
    assert!((fallback_2 - 0.1).abs() < 1e-12, "expected raw 0.1s preserved at 2 GB on non-discrete, got {fallback_2}");

    // Zero-byte detach: byte-scaled rate returns None while raw preserves observed seconds.
    served.record_graph_slots_surrender(0.05, 0);
    assert_eq!(served.graph_slots_surrender_s_per_byte(), None);
    assert!((served.graph_slots_surrender_raw_seconds().unwrap() - 0.05).abs() < 1e-12);
}

/// Across multiple prompt groups (`prompt_groups = 1, 2, 4`) with proportional
/// `decode_steps`, `value_idle_class` must scale `CacheKind::GraphSlots` by
/// `prompt_groups` alongside `CacheKind::Bank`'s multi-step horizon, instead of
/// pinning `GraphSlots` at `uses = 1` so `Bank` unconditionally evicts warm
/// `GraphSlots` after the first prompt (preventing prompt-to-prompt slot thrash).
#[test]
fn idle_graph_slots_do_not_yield_to_bank_across_multiple_prompts() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::CommittedKind;

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        // Price marginal bank savings at low value relative to a heavy
        // `IdleClass` rebuild cost so prompt 1 keeps `GraphSlots` ahead of
        // extra `Bank` slots.
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        let idle_bytes = 64 * (1 << 20);
        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, idle_bytes))
            .expect("claim idle graph slots");
        ledger
            .change(|_| claim.entry().take(&claim.entry().change(), idle_bytes, seismic::memory::Wiring::Pageable))
            .expect("allocate idle graph slots");
        ledger.change(|_| domain.idle_class.idle(None, [claim]));
        domain.idle_class.record_rebuild(5.0, false);

        let steps_per_prompt = domain.prior().unwrap().decode_steps().max(1);
        for prompt_groups in [1u64, 2, 4] {
            domain.served.borrow_mut().prompt_groups = prompt_groups;
            domain.served.borrow_mut().decode_steps = prompt_groups * steps_per_prompt;
            domain.value_cache(None).unwrap();
            assert!(
                !ledger.estimate().graph_slots_yield_to_bank(),
                "{backend:?}: GraphSlots valuation must scale with prompt_groups={prompt_groups} and never yield to Bank across prompts"
            );
        }

        let released = domain.idle_class.release();
        for cached in &released {
            let bytes = cached.bytes();
            ledger.change(|_| cached.entry().freed(&cached.entry().change(), bytes, seismic::memory::Wiring::Pageable));
        }
        drop(released);
    }
}

/// Partial and full ledger takes move `IdleClass` bytes from `bytes` to
/// `releasing` before `release_yielded` or `release_idle_class_now` detaches
/// the group. Surrender measurement must record the full detached device bytes
/// (`bytes + releasing`) so a full take never erases the learned rate and a
/// partial take never overstates `s_per_byte`, while zero-device-byte detaches
/// preserve any prior sample.
#[test]
fn idle_graph_slots_surrender_records_full_detached_bytes_across_partial_and_full_takes() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::domain::serving_heap::Yielded;
    use crate::memory::ledger::{CacheKind, CommittedKind, Frees, ReliefBoundary};

    let idle_bytes = 64 * (1 << 20);
    let places = std::num::NonZeroUsize::new(1).unwrap();
    let yield_graph_slots = |ledger: &Ledger, bytes: u64| {
        let excluded = [CacheKind::Spare, CacheKind::Bank];
        let plan = ledger
            .plan_relief(bytes, Relief::CacheExcluding(&excluded), Frees::Room)
            .expect("relief plan covers IdleClass GraphSlots");
        ledger.change(|keeping| {
            ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight)
        });
    };

    for backend in bank_backends() {
        let setup_case = || {
            let (mut domain, mut bindings) = banked(backend, 4, 4);
            domain.shrink_state(&mut bindings, wake()).unwrap();
            domain.with_family_mut(|f| f.release_group_retired = true);
            let ledger = domain.resources.ledgers().device().clone();
            let start = Instant::now();
            read(&ledger, start + Duration::from_millis(100));
            read(&ledger, start + Duration::from_millis(200));
            // Price bank slots well above IdleClass and attach held group places.
            price_growth(&mut domain, &mut bindings, misses_at(2, 1000));
            let claim = ledger
                .change(|keeping| {
                    ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, idle_bytes)
                })
                .expect("claim idle graph slots");
            ledger
                .change(|_| {
                    claim.entry().take(
                        &claim.entry().change(),
                        idle_bytes,
                        seismic::memory::Wiring::Pageable,
                    )
                })
                .expect("allocate idle graph slots");
            ledger.change(|_| domain.idle_class.idle(Some(places), [claim]));
            domain.idle_class.record_rebuild(0.0001, false);
            domain.value_cache(None).unwrap();
            domain.served.borrow_mut().record_graph_slots_surrender(0.5, idle_bytes);
            (domain, bindings, ledger)
        };

        // 1. 75% partial ledger take before `release_yielded`: must record full
        // `idle_bytes` (never the remaining 25% `idle_bytes / 4`, which would 4x-overstate).
        {
            let (mut domain, mut bindings, ledger) = setup_case();
            let device_store = ledger.store();
            let take_75 = idle_bytes * 3 / 4;
            yield_graph_slots(&ledger, take_75);
            assert_eq!(domain.idle_class.bytes_in(&device_store), idle_bytes - take_75);
            assert_eq!(domain.idle_class.detached_bytes_in(&device_store), idle_bytes);
            assert!(matches!(
                domain.release_yielded(&mut bindings, wake()).unwrap(),
                Yielded::Pending
            ));
            let rate_after_partial = domain
                .served
                .borrow()
                .graph_slots_surrender_s_per_byte()
                .expect("partial take preserves s/byte");
            assert_eq!(
                domain.served.borrow().graph_slots_surrender.map(|(bytes, _)| bytes),
                Some(idle_bytes),
                "{backend:?}: 75% take must record full detached bytes, not remaining 25%"
            );
            let raw_partial = domain.served.borrow().graph_slots_surrender_raw_seconds().unwrap();
            assert!(raw_partial < 0.05, "{backend:?}: release_yielded must update raw seconds");
            if raw_partial > 0.0 {
                let implied_bytes = raw_partial / rate_after_partial;
                assert!(
                    (implied_bytes - idle_bytes as f64).abs() <= 1.0,
                    "{backend:?}: rate must reflect full {idle_bytes}, implied {implied_bytes}"
                );
            }
        }

        // 2. 100% full ledger take before `release_yielded`: `idle_class.bytes_in`
        // drops to 0, yet `detached_bytes` must record full `idle_bytes` so a prior
        // CUDA rate is updated accurately rather than zeroed to `None`.
        {
            let (mut domain, mut bindings, ledger) = setup_case();
            let device_store = ledger.store();
            yield_graph_slots(&ledger, idle_bytes);
            assert_eq!(domain.idle_class.bytes_in(&device_store), 0);
            assert_eq!(domain.idle_class.detached_bytes_in(&device_store), idle_bytes);
            assert!(matches!(
                domain.release_yielded(&mut bindings, wake()).unwrap(),
                Yielded::Pending
            ));
            assert!(
                domain.served.borrow().graph_slots_surrender_s_per_byte().is_some(),
                "{backend:?}: 100% full take must never erase s/byte to None"
            );
            assert_eq!(
                domain.served.borrow().graph_slots_surrender.map(|(bytes, _)| bytes),
                Some(idle_bytes),
                "{backend:?}: 100% take must record full detached bytes"
            );
            assert!(domain.served.borrow().graph_slots_surrender_raw_seconds().unwrap() < 0.05);
        }

        // 3. `release_idle_class_now` after a 75% partial take must measure and
        // record full detached device bytes, and a subsequent zero-device-byte
        // detach must preserve a prior good surrender rate.
        {
            let (mut domain, _bindings, ledger) = setup_case();
            let take_75 = idle_bytes * 3 / 4;
            yield_graph_slots(&ledger, take_75);
            domain.release_idle_class_now().unwrap();
            assert!(domain.served.borrow().graph_slots_surrender_s_per_byte().is_some());
            assert_eq!(
                domain.served.borrow().graph_slots_surrender.map(|(bytes, _)| bytes),
                Some(idle_bytes),
                "{backend:?}: release_idle_class_now must record full detached bytes"
            );
            assert!(domain.served.borrow().graph_slots_surrender_raw_seconds().unwrap() < 0.05);

            domain.served.borrow_mut().record_graph_slots_surrender(0.5, idle_bytes);
            let prior_rate = domain.served.borrow().graph_slots_surrender_s_per_byte();
            ledger.change(|_| domain.idle_class.idle(Some(places), std::iter::empty()));
            domain.release_idle_class_now().unwrap();
            assert_eq!(domain.served.borrow().graph_slots_surrender_s_per_byte(), prior_rate);
            assert_eq!(domain.served.borrow().graph_slots_surrender, Some((idle_bytes, 0.5)));
        }
    }
}

/// Evicting `IdleClass` (`CacheKind::GraphSlots`) on the `grow_expert_bank_to`
/// path must detach held places via `release_idle_class_slots` and record
/// `graph_slots_surrender` identically to `release_yielded`.
#[test]
fn grow_expert_bank_evicting_idle_graph_slots_records_surrender() {
    use crate::domain::fixtures::{misses_by, price_growth};
    use crate::memory::ledger::CommittedKind;
    let chunk = |position: usize| crate::Operation::Forward {
        request: crate::RequestId(91),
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
    };

    for backend in bank_backends() {
        let (mut domain, mut bindings) = crate::domain::fixtures::banked_chain(backend, 4, 2);
        if matches!(
            domain.shrink_state(&mut bindings, wake()).unwrap().slots,
            crate::domain::SlotRelease::Began | crate::domain::SlotRelease::Running
        ) {
            while domain.advance_slot_release().is_none() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        domain.with_family_mut(|f| f.release_group_retired = true);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        // Open and close a real 3-place prompt group so `IdleClass` holds real
        // allocated `GraphSlots` buffers whose drop physically frees memory
        // when `GraphSlotsReclaimer` runs synchronously during bank growth.
        domain.plan_successors(vec![chunk(1), chunk(2)]);
        domain.open_group(&mut bindings, &[chunk(0)]).unwrap();
        domain.close_group().unwrap();
        let idle_bytes = domain.idle_class.bytes();
        let device_idle_bytes = ledger.estimate().cache_of(crate::memory::ledger::CacheKind::GraphSlots);
        assert!(idle_bytes > 0 && device_idle_bytes > 0, "{backend:?}: closed group must idle real graph slots");
        domain.idle_class.record_rebuild(1e-12, false);

        // Claim enough active `Load` memory so `free < row` (forcing even a
        // 1-slot `2 -> 3` growth to invoke `GraphSlotsReclaimer`), while
        // `free + device_idle_bytes >= row` so freeing `IdleClass` admits `2 -> 3`.
        let leave_free = row.saturating_sub((device_idle_bytes / 2).max(1));
        let filler_bytes = ledger
            .estimate()
            .free()
            .saturating_sub(ledger.estimate().guarantee())
            .saturating_sub(leave_free);
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("claim load filler leaving free < growth target");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("allocate load filler");
        read(&ledger, start + Duration::from_millis(300));

        assert_eq!(domain.served.borrow().graph_slots_surrender_raw_seconds(), None);
        price_growth(&mut domain, &mut bindings, misses_by(10, &[(1, 4), (2, 4), (3, 4)]));
        domain.value_cache(None).unwrap();
        assert!(
            ledger.estimate().graph_slots_yield_to_bank(),
            "{backend:?}: GraphSlots must yield to Bank before grow eviction"
        );

        let step = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(
            matches!(step, Followed::Grew(BankStep::Begun(_))),
            "{backend:?}: uniform synchronous GraphSlotsReclaimer must free IdleClass and begin grow immediately ({step:?}, idle_bytes={}, places={:?}, est={:?})",
            domain.idle_class.bytes(),
            domain.idle_class.held_places(),
            ledger.estimate(),
        );
        assert!(
            domain.served.borrow().graph_slots_surrender_raw_seconds().is_some(),
            "{backend:?}: synchronous GraphSlots eviction must record graph_slots_surrender raw seconds (idle_bytes={}, places={:?}, est={:?})",
            domain.idle_class.bytes(),
            domain.idle_class.held_places(),
            ledger.estimate(),
        );
        assert!(
            domain.served.borrow().graph_slots_surrender_s_per_byte().is_some(),
            "{backend:?}: synchronous GraphSlots eviction must record graph_slots_surrender s/byte"
        );
        assert_eq!(domain.idle_class.bytes(), 0, "{backend:?}: IdleClass synchronously freed");
        drop(filler);
    }
}

/// Regression test for Issue #409:
/// When `pressure_cache_reserve = true` opens a gap between `bank_budget()` and
/// `budget()`, and the expert bank already fills `bank_budget()` while a cold
/// `CacheKind::Prefix` or cold `IdleClass` (`CacheKind::GraphSlots`) sits in
/// `budget() - bank_budget()`:
/// 1. `value_cache()` MUST price the retention counterfactual (`hold_without` ->
///    `current`) continuously instead of collapsing marginal value to
///    `Value::NONE` (`with_victim_room == 0`).
/// 2. Cold `Prefix` yields to `Bank`, `bank_prefix_deficit() > 0`, and
///    `follow_cache_targets()` MUST NOT shrink the bank.
/// 3. Hot `Prefix` (outvaluing `Bank`) stays `prefix_yields_to_bank == false`,
///    shrinking the bank once with zero oscillation.
/// 4. Cold `IdleClass` (`GraphSlots`) above `bank_budget()` stays
///    `graph_slots_yield_to_bank == true` and is released by
///    `follow_cache_targets()` while the bank holds steady (`Followed::Holds`).
#[test]
fn continuous_marginal_valuation_prevents_bank_budget_thrash_with_prefix_and_idle_class() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();

        // Ensure decode price is populated (`misses_at`) BEFORE sizing the
        // filler claim so `measure_load` cannot shift `committed` afterward
        // (e.g. Vulkan post-measure reservation release).
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.served.borrow_mut().decode_steps = 500;

        // Give the store a `pressure_cache_reserve = true` reading where
        // `bank_budget()` is strictly smaller than `budget()`, and fill
        // `bank_budget()` up to the current 4-slot bank so `bank_free() < row`
        // while `free() = budget() - held_now() >= 2 * row`.
        let total = 8 * (1u64 << 30);
        let read_wddm = |at: Instant| {
            let alloc = ledger.estimate().allocated();
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, total.saturating_sub(alloc), NO_LAG)
                    .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
            );
        };
        read_wddm(start + Duration::from_millis(100));
        read_wddm(start + Duration::from_millis(200));

        let filler_bytes = ledger
            .estimate()
            .bank_free()
            .saturating_sub(row / 4);
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("filler claim fits bank_budget");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");
        read_wddm(start + Duration::from_millis(300));

        // Park a cold Prefix cache (`2 * row`) inside the
        // `budget() - bank_budget()` reserve band so `held_now > bank_budget`.
        let prefix_bytes = row * 2;
        assert!(
            ledger.estimate().free() >= prefix_bytes,
            "{backend:?}: reserve band must hold test prefix"
        );
        let prefix = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix fits in budget - bank_budget");
        let cold_val = crate::memory::ledger::Value::recompute(
            0.000_001,
            1,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        );
        prefix.value(cold_val);

        domain.value_cache(None).unwrap();
        let est = ledger.estimate();
        assert!(
            est.held_now() > est.bank_budget(),
            "{backend:?}: held_now ({}) must exceed bank_budget ({})",
            est.held_now(),
            est.bank_budget()
        );
        assert!(
            est.prefix_yields_to_bank(),
            "{backend:?}: cold Prefix above bank_budget must continue yielding to full Bank (no Value::NONE cliff)"
        );
        let step = domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap();
        assert_eq!(
            step,
            Followed::Holds,
            "{backend:?}: bank must NOT shrink when yielding cold Prefix sits above bank_budget (est={est:?}, row={row})"
        );

        // Now value Prefix higher than Bank: Prefix stops yielding and Bank
        // shrinks cleanly.
        let hot_val = crate::memory::ledger::Value::recompute(
            1_000_000.0,
            100,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        );
        prefix.value(hot_val);
        domain.value_cache(None).unwrap();
        assert!(
            !ledger.estimate().prefix_yields_to_bank(),
            "{backend:?}: hot Prefix must NOT yield to Bank"
        );
        drop(prefix);

        // Now place a low-rebuild-cost `IdleClass` (`GraphSlots`, `2 * row`)
        // inside `budget() - bank_budget()` beside the full 4-slot bank
        // (admitted while budget had room, then pushed into the reserve band
        // when DXGI tightens `budget` back to `total`).
        domain.with_family_mut(|f| f.release_group_retired = true);
        let wide_total = total + prefix_bytes;
        let alloc_before_idle = ledger.estimate().allocated();
        ledger.read(
            ledger.sampled(start + Duration::from_millis(350)),
            Reading::device(wide_total, wide_total.saturating_sub(alloc_before_idle), NO_LAG)
                .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
        );
        let idle_claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, prefix_bytes))
            .expect("idle graph slots fit inside wide bank_budget");
        ledger
            .change(|_| idle_claim.entry().take(&idle_claim.entry().change(), prefix_bytes, seismic::memory::Wiring::Pageable))
            .expect("idle graph slots allocate");
        ledger.change(|_| {
            domain
                .idle_class
                .idle(Some(std::num::NonZeroUsize::new(1).unwrap()), [idle_claim]);
        });
        domain.idle_class.record_rebuild(0.000_01, false);
        read_wddm(start + Duration::from_millis(400));

        domain.value_cache(None).unwrap();
        assert!(
            ledger.estimate().graph_slots_yield_to_bank(),
            "{backend:?}: cold IdleClass above bank_budget must continue yielding to full Bank"
        );
        let followed = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert_eq!(
            followed,
            Followed::Holds,
            "{backend:?}: bank must hold steady instead of shrinking when IdleClass yields above bank_budget"
        );
        assert_eq!(domain.idle_class.bytes(), 0, "{backend:?}: over-budget IdleClass synchronously reclaimed");
        assert!(
            ledger.estimate().held_now() <= ledger.estimate().bank_budget(),
            "{backend:?}: reclaiming over-budget IdleClass returns held_now within bank_budget"
        );

        drop(filler);
    }
}

/// Non-convex `Streamed -> Resident` coalition recovery: when an elastic bank
/// whose ceiling reaches `whole` (`plan.whole_at(plan.ceiling)`) sits 2 slots
/// short of `whole` and both `GraphSlots` (1 slot) and `Prefix` (1 slot) are
/// held simultaneously, pricing the combined eviction across the
/// `Streamed -> Resident` cliff ensures both caches yield so the bank recovers
/// to 100% resident instead of deadlocking below `max_slots`.
#[test]
fn streamed_to_resident_coalition_elevates_graph_slots_and_prefix_together() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();

        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.served.borrow_mut().decode_steps = 500;
        domain.served.borrow_mut().prompt_groups = 1;

        let total = 8 * (1u64 << 30);
        let read_dev = |at: Instant| {
            let alloc = ledger.estimate().allocated();
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, total.saturating_sub(alloc), NO_LAG),
            );
        };
        read_dev(start + Duration::from_millis(100));
        read_dev(start + Duration::from_millis(200));

        let preexisting_spare = ledger.estimate().cache_of(CacheKind::Spare);
        let prefix_bytes = row + preexisting_spare;
        let keep_free = row + prefix_bytes + row / 4;
        let filler_bytes = ledger.estimate().bank_free().saturating_sub(keep_free);
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("filler claim fits");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");
        read_dev(start + Duration::from_millis(300));

        let prefix = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix fits");
        prefix.value(crate::memory::ledger::Value::recompute(
            0.000_001,
            1,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        ));

        domain.with_family_mut(|f| f.release_group_retired = true);
        let idle_claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, row))
            .expect("idle graph slots fit");
        ledger
            .change(|_| idle_claim.entry().take(&idle_claim.entry().change(), row, seismic::memory::Wiring::Pageable))
            .expect("idle graph slots allocate");
        ledger.change(|_| {
            domain
                .idle_class
                .idle(Some(std::num::NonZeroUsize::new(1).unwrap()), [idle_claim]);
        });
        domain.idle_class.record_rebuild(0.000_01, false);
        read_dev(start + Duration::from_millis(400));

        domain.value_cache(None).unwrap();
        let est = ledger.estimate();
        assert!(
            est.graph_slots_yield_to_bank(),
            "{backend:?}: coalition pricing must yield cold GraphSlots to unlock whole bank"
        );
        assert!(
            est.prefix_yields_to_bank(),
            "{backend:?}: coalition pricing must yield cold Prefix to unlock whole bank"
        );

        // Now add a second GraphSlots claim so GraphSlots alone (`2 * row`)
        // unlocks `whole` (`prefix_needed == 0`), and make `Prefix` warm enough
        // to beat its own non-whole marginal value: coalition must NOT falsely
        // elevate `prefix_val` when `GraphSlots` alone already reaches `whole`.
        let extra_gs = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, row))
            .expect("second idle graph slots claim fits");
        ledger
            .change(|_| extra_gs.entry().take(&extra_gs.entry().change(), row, seismic::memory::Wiring::Pageable))
            .expect("second idle graph slots allocate");
        ledger.change(|_| {
            domain.idle_class.idle(None, [extra_gs]);
        });
        // Warm Prefix beats its own 1-slot streamed marginal gain; if coalition
        // wrongly credited `Streamed -> Resident` to Prefix despite
        // `prefix_needed == 0`, this assertion would fail.
        prefix.value(crate::memory::ledger::Value::recompute(
            100.0,
            1,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        ));
        read_dev(start + Duration::from_millis(500));
        domain.value_cache(None).unwrap();
        let est_gs_alone = ledger.estimate();
        assert!(
            est_gs_alone.graph_slots_yield_to_bank(),
            "{backend:?}: GraphSlots alone unlocking whole must still yield"
        );
        assert!(
            !est_gs_alone.prefix_yields_to_bank(),
            "{backend:?}: warm Prefix must NOT be elevated by coalition when GraphSlots alone unlocks whole"
        );

        drop(prefix);
        drop(filler);
    }
}

#[test]
fn growth_releases_idle_class_ignores_state_pool_spare() {
    use crate::domain::BankHolding;
    use crate::memory::ledger::{CacheKind, PoolClass, Reclaim, Value};
    use crate::planning::BankTier;

    let t0 = Instant::now();
    let (device, _host) = discrete_ledgers(t0);
    let mib = 1u64 << 20;
    let _state_pool = device.pool_block(PoolClass::HistoryState, std::num::NonZeroU64::new(16 * mib).unwrap());
    let _records_pool = device.pool_block(PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(16 * mib).unwrap());
    device.read(device.sampled(t0 + Duration::from_millis(10)), Reading::device(256 * mib, 256 * mib, NO_LAG));
    device.read(device.sampled(t0 + Duration::from_millis(20)), Reading::device(256 * mib, 256 * mib, NO_LAG));

    // Hold 128 MiB of `PoolClass::HistoryState` spare slabs + 32 MiB of yielding
    // `GraphSlots` + 80 MiB of `Bank` cache, leaving only 16 MiB `bank_free`
    // and `bank_spare == 0`.
    let state_backing = device
        .change(|keeping| device.backing(&keeping.claims(), PoolClass::HistoryState, 128 * mib))
        .expect("state backing fits");
    let _state_spare = device.change(|_| state_backing.into_backed_cache(CacheKind::Spare, Reclaim::Unbacked));
    let bank = device
        .cache(CacheKind::Bank, 80 * mib, Reclaim::Unbacked)
        .expect("bank fits");
    let gs = device
        .cache(CacheKind::GraphSlots, 32 * mib, Reclaim::Unbacked)
        .expect("graph slots fit");
    bank.value(Value::recompute(10.0, 1, std::num::NonZeroU64::new(80 * mib).unwrap()));
    gs.value(Value::recompute(0.001, 1, std::num::NonZeroU64::new(32 * mib).unwrap()));

    let est = device.estimate();
    assert_eq!(est.bank_spare(), 0, "state pool spare must not count as bank_spare");
    assert_eq!(est.cache_of(CacheKind::Spare), 128 * mib);
    assert_eq!(est.bank_free(), 16 * mib);
    assert!(
        super::growth_releases_idle_class(BankHolding::Experts, BankTier::Bank, 32 * mib, &est, 32 * mib),
        "32 MiB growth exceeding 16 MiB bank_free (with bank_spare == 0) must release IdleClass even when 128 MiB of State spare exists"
    );
}

/// Regression test for Issue #409 (mid-chain partial growth clamp):
/// When `derived::derive` credits yielding `Reclaim::Deferred` `CacheKind::Prefix`
/// into `grow_room` (targeting `2 -> 5`), yet `Prefix` has not been evicted at
/// this boundary (e.g. mid-chain decode), `follow_cache_targets` MUST clamp
/// growth to the immediately admissible headroom inside `bank_budget()` (`2 -> 4`)
/// instead of letting `Ledger::backing` refuse `2 -> 5` and stranding the bank
/// at `2` slots for the entire decode.
#[test]
fn grow_expert_bank_clamps_to_immediate_bank_budget_when_deferred_prefix_remains() {
    use crate::domain::fixtures::{misses_by, price_growth};
    use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 2);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let total = 8 * (1u64 << 30);
        let read_wddm = |at: Instant| {
            let alloc = ledger.estimate().allocated();
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, total.saturating_sub(alloc), NO_LAG)
                    .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
            );
        };
        read_wddm(start + Duration::from_millis(100));
        read_wddm(start + Duration::from_millis(200));

        // Leave `2 * row` free inside `bank_budget()` plus `1 * row` of
        // releasable `Prefix` above any pre-existing pinned multi-granule state
        // pool spare (e.g. Vulkan 64 MiB blocks), whose reclaimer reports
        // `AtFloor` (simulating a pinned/shared slab), so `grow_room` targets
        // `2 -> 5` (`3 * row`) while immediate headroom admits `2 -> 4` (`2 * row`).
        let pinned_prefix = crate::memory::ledger::LocalReclaimer::new(|_, _| {
            Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
        });
        let prefix_bytes = row + ledger.estimate().cache_of(CacheKind::Spare);
        let prefix = ledger
            .cache(
                CacheKind::Prefix,
                prefix_bytes,
                Reclaim::Backed(
                    std::sync::Arc::downgrade(&pinned_prefix)
                        as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
                ),
            )
            .expect("prefix fits");
        prefix.value(Value::recompute(0.000_001, 1, std::num::NonZeroU64::new(prefix_bytes).unwrap()));
        let filler_bytes = ledger.estimate().bank_free().saturating_sub(row * 2);
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("filler fits");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");
        read_wddm(start + Duration::from_millis(300));

        price_growth(&mut domain, &mut bindings, misses_by(10, &[(1, 4), (3, 4)]));
        domain.served.borrow_mut().decode_steps = 500;
        domain.value_cache(None).unwrap();
        assert!(ledger.estimate().prefix_yields_to_bank());

        let step = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(
            matches!(step, Followed::Grew(BankStep::Begun(_))),
            "{backend:?}: must begin clamped 2 -> 4 growth instead of stranding at 2 ({step:?})"
        );
        for _ in 0..16 {
            if domain.advance_expert_bank(wake()).unwrap().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            domain.expert_residency().unwrap().unwrap().slots,
            4,
            "{backend:?}: clamped growth must land cleanly at 4 slots inside bank_budget"
        );
        assert!(
            ledger.estimate().held_now() <= ledger.estimate().bank_budget(),
            "{backend:?}: held_now must stay within bank_budget"
        );

        drop(prefix);
        drop(filler);
    }
}

/// Regression test for idling an optional component whose binding claim holds
/// an intentional unallocated runtime-scratch reserve (`fit_allocated_with_reserve`,
/// e.g. Inkling 2 RNN DSpark per-graph I/O headroom):
/// - `idle_optional()` must NOT panic in `Claim::into_cache`; it shrinks the
///   binding claim to its physically allocated bytes while entering `IdleCache`.
/// - Re-opening a request keeps the cached drafter and re-establishes the full
///   `reserved_floor` on the binding claim (taking back free/cache room if
///   needed), while a refused open (`idle_kept`) preserves the floor for the
///   next open.
#[test]
fn idle_optional_strips_and_restores_binding_runtime_scratch_reserve() {
    use crate::memory::ledger::{CacheKind, CommittedKind};

    let (directory, _, mut domain, mut bindings) =
        crate::domain::fixtures::loaded::drafted("idle-optional-binding-reserve");
    let ledger = domain.resources.ledgers().device().clone();

    const ALLOC: u64 = 16 * 1024;
    const RESERVE: u64 = 24 * 1024;
    const FLOOR: u64 = ALLOC + RESERVE;

    let mut binding_claim = ledger
        .change(|keeping| {
            ledger.claim_at(
                &keeping.claims(),
                None,
                CommittedKind::Component,
                FLOOR + 8 * 1024,
            )
        })
        .expect("binding claim fits");
    let entry = binding_claim.entry();
    ledger
        .change(|_| entry.take(&entry.change(), ALLOC, seismic::memory::Wiring::Pageable))
        .expect("initial binding allocation fits");
    let kept = binding_claim.fit_allocated_with_reserve(RESERVE);
    assert_eq!(kept, RESERVE);
    assert_eq!(binding_claim.bytes(), FLOOR);
    assert_eq!(binding_claim.allocated_bytes(), ALLOC);
    assert_eq!(binding_claim.reserved_floor(), FLOOR);

    domain.head_component.mark_bound(vec![binding_claim]);

    // Idling must strip the unallocated reserve so CacheKind::Drafter only
    // caches physically allocated memory, without panicking in `into_cache`.
    domain.idle_optional();
    assert_eq!(
        ledger.estimate().cache_of(CacheKind::Drafter),
        ALLOC,
        "idle drafter cache must hold only physically allocated bytes"
    );
    assert_eq!(
        domain.head_component.idle_binding_floors().expect("drafter idled"),
        vec![FLOOR],
        "idle cache must remember the stripped reservation floor"
    );

    // Install requests after idling so `self.requests` was empty during `idle_optional()`.
    for req in [crate::RequestId(1), crate::RequestId(2)] {
        domain
            .install_input(
                req,
                magnitude_family_contracts::PreparedModelInput::continuation_only(),
            )
            .unwrap();
    }

    // Opening a request succeeds, activates the drafter, and restores the full
    // `FLOOR` reserve onto the exact `Entry` shared with `BoundRnnDraft`.
    assert!(domain.open_served(&mut bindings, crate::RequestId(1), None).unwrap().is_empty());
    let (bytes, allocated, floor) = domain.head_component.bound_binding_first_stats();
    assert_eq!(bytes, FLOOR, "binding claim must restore full floor");
    assert_eq!(allocated, ALLOC);
    assert_eq!(floor, FLOOR, "reserved_floor must be restored on activate");

    // Lazy runtime allocation inside the restored reserve succeeds on the same Entry.
    ledger
        .change(|_| entry.take(&entry.change(), RESERVE, seismic::memory::Wiring::Pageable))
        .expect("lazy runtime scratch allocates cleanly inside restored reserve");
    assert_eq!(domain.head_component.bound_binding_first_stats().1, FLOOR);

    // Free the temporary scratch allocation back to `ALLOC`; `reserved_floor` keeps `FLOOR`.
    ledger.change(|_| entry.freed(&entry.change(), RESERVE, seismic::memory::Wiring::Pageable));
    let (bytes, allocated, _) = domain.head_component.bound_binding_first_stats();
    assert_eq!(bytes, FLOOR);
    assert_eq!(allocated, ALLOC);

    // Rollback on a refused second open (`idle_kept`) must preserve `binding_floors`:
    // idle the slot while RequestId(1) holds the pre-reserved request slot, fill
    // remaining free room, and verify a refused open of RequestId(2) keeps `FLOOR`.
    let device_store = ledger.store();
    domain.head_component.idle(CacheKind::Drafter, &device_store);
    let (filler, _) = ledger.change(|keeping| {
        ledger.claim_units(&keeping.claims(), CommittedKind::Scratch, std::num::NonZeroU64::MIN, u64::MAX)
    });
    assert!(
        matches!(
            domain.open_served(&mut bindings, crate::RequestId(2), None),
            Err(crate::domain::DomainError::Capacity(_))
        ),
        "second open fails with request_slot occupied and remaining room filled"
    );
    assert_eq!(
        domain.head_component.idle_binding_floors().expect("drafter still idle after refused open"),
        vec![FLOOR],
        "idle_kept rollback must preserve binding_floors"
    );
    drop(filler);

    // Freeing all allocations through the entry cleanly shuts down.
    ledger.change(|_| entry.freed(&entry.change(), ALLOC, seismic::memory::Wiring::Pageable));
    drop(entry);
    drop(domain);
    let _ = directory;
}

/// Regression test (BUG-T4-2): once decode steps have been observed
/// (`decode_steps > 0`), `value_cache` must price `CacheKind::Bank` over the
/// observed `decode_steps` rather than pinning to `prompt_groups * prior.decode_steps()`
/// (`context / 2`), and must price `CacheKind::Prefix`'s marginal bank
/// counterfactual on a commensurate per-prompt horizon (`bank_uses / prompt_groups`)
/// so retained multi-turn prefixes are not wiped as `prompt_groups` grows.
#[test]
fn observed_decode_steps_and_per_prompt_prefix_horizon_prevent_bank_sawtooth() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        // Price bank step savings.
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        // 1. Hold `IdleClass` (`GraphSlots`) with a realistic 0.5 s rebuild cost
        //    and fill free room so growing the bank would require evicting
        //    `IdleClass` (or `Prefix`).
        let idle_bytes = row * 2;
        let prefix_bytes = row;
        let fill_bytes = ledger
            .estimate()
            .bank_free()
            .saturating_sub(idle_bytes + prefix_bytes);
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, fill_bytes))
            .expect("filler fits");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), fill_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");

        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, idle_bytes))
            .expect("idle class claim fits");
        ledger
            .change(|_| claim.entry().take(&claim.entry().change(), idle_bytes, seismic::memory::Wiring::Pageable))
            .expect("idle class allocates");
        ledger.change(|_| domain.idle_class.idle(None, [claim]));
        domain.idle_class.record_rebuild(0.5, false);

        // With 10 prompt groups and only 50 observed decode steps total
        // (5 steps/prompt, far below `10 * prior.decode_steps()`), `IdleClass`
        // must NOT yield to `Bank`.
        domain.served.borrow_mut().prompt_groups = 10;
        domain.served.borrow_mut().decode_steps = 50;
        domain.value_cache(None).unwrap();
        assert!(
            !ledger.estimate().graph_slots_yield_to_bank(),
            "{backend:?}: warm IdleClass must not yield when observed decode_steps is small"
        );

        // 2. Compare `Prefix` (`hits = 1`) against per-prompt `prefix_bank_uses`
        //    (`decode_steps / prompt_groups = 5` steps/prompt) as `prompt_groups`
        //    grows large (`100` prompts, `500` total decode steps -> still `5`
        //    steps/prompt). Even as cumulative `decode_steps` scales 10x, a
        //    fresh Turn-1 prefix's marginal comparison must stay invariant per
        //    prompt and never yield simply because many prior prompts ran.
        let prefix = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix fits");
        // Measure the bank's single-step per-byte savings (`bank_value` at
        // `prompt_groups = 1, decode_steps = 1`).
        domain.served.borrow_mut().prompt_groups = 1;
        domain.served.borrow_mut().decode_steps = 1;
        domain.value_cache(None).unwrap();
        let single_step_per_byte = ledger.estimate().bank_value().seconds_per_byte();
        assert!(single_step_per_byte > 0.0, "{backend:?}: bank must save positive seconds/byte per step");

        // At 20x single-step per-byte savings, a fresh Turn-1 Prefix beats
        // 5 steps/prompt (`prompt_groups = 100, decode_steps = 500`) even
        // though cumulative `500 * single_step_per_byte` would falsely evict it!
        prefix.value(crate::memory::ledger::Value::recompute(
            single_step_per_byte * (prefix_bytes as f64) * 20.0,
            1,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        ));
        domain.served.borrow_mut().prompt_groups = 100;
        domain.served.borrow_mut().decode_steps = 500;
        domain.value_cache(None).unwrap();
        assert!(
            !ledger.estimate().prefix_yields_to_bank(),
            "{backend:?}: fresh Turn-1 Prefix must be compared against per-prompt bank uses (5), not cumulative (500)"
        );

        // Conversely, a cold Prefix worth only 1x single-step per-byte savings
        // DOES yield to 5 steps/prompt (`prompt_groups = 100, decode_steps = 500`).
        prefix.value(crate::memory::ledger::Value::recompute(
            single_step_per_byte * (prefix_bytes as f64),
            1,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        ));
        domain.value_cache(None).unwrap();
        assert!(
            ledger.estimate().prefix_yields_to_bank(),
            "{backend:?}: cold Prefix worth < 5 steps/prompt must still yield to Bank"
        );

        let released = domain.idle_class.release();
        for cached in &released {
            let bytes = cached.bytes();
            ledger.change(|_| cached.entry().freed(&cached.entry().change(), bytes, seismic::memory::Wiring::Pageable));
        }
        drop(released);
        drop(prefix);
        ledger.change(|_| filler.entry().freed(&filler.entry().change(), fill_bytes, seismic::memory::Wiring::Pageable));
        drop(filler);
    }
}

/// Speculative multi-row decode rounds (`decode_rows > decode_steps`) must scale
/// `CacheKind::Bank`'s `bank_uses` in `value_cache` proportionally to evaluated
/// decode rows rather than under-counting each 8-row verify round as 1 step.
#[test]
fn speculative_decode_rows_scale_bank_valuation() {
    use crate::domain::fixtures::{misses_at, price_growth};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 4);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.served.borrow_mut().prompt_groups = 1;
        domain.served.borrow_mut().decode_steps = 10;
        domain.served.borrow_mut().decode_rows = 10;
        domain.value_cache(None).unwrap();
        let plain_per_byte = ledger.estimate().bank_value().seconds_per_byte();
        assert!(plain_per_byte > 0.0, "{backend:?}: bank must have positive value");

        domain.served.borrow_mut().decode_rows = 80;
        domain.value_cache(None).unwrap();
        let spec_per_byte = ledger.estimate().bank_value().seconds_per_byte();
        let ratio = spec_per_byte / plain_per_byte;
        assert!(
            (ratio - 8.0).abs() < 1e-6,
            "{backend:?}: 8x speculative decode_rows must scale bank valuation 8x (got ratio {ratio:.4})"
        );
    }
}

/// Regression for #416: `VisionGraphPool` idle slots must:
/// 1. Release idle slots from other patch classes in `provision_vision` before
///    growing a different class (no cross-class accumulation across images).
/// 2. Transition to evictable `CacheKind::GraphSlots` and reclaim cleanly via
///    `make_gs_reclaimer` even when prompt-group `IdleClass` is empty.
/// 3. Re-commit warm same-class slots in place without leaking or double-growing.
/// 4. Drain cleanly when `OptionalComponent::Vision` is unloaded or reclaimed.
#[test]
fn vision_graph_pool_releases_prior_classes_and_reclaims_idle_slots_without_idle_class() {
    use crate::domain::{OptionalComponent, ReservationLane};
    use crate::memory::ledger::{CacheKind, CommittedKind};

    let (directory, _, mut domain, _bindings) =
        crate::domain::fixtures::loaded::drafted_with_vision("vision-graph-pool-lifecycle");
    let device_ledger = domain.resources.ledgers().device().clone();
    let base_committed = device_ledger.estimate().committed();

    // Verify `IdleClass` is empty throughout this test so `make_gs_reclaimer`
    // must reclaim `VisionGraphPool` on its own without returning `AtFloor`.
    assert!(domain.idle_class.held_places().is_none());
    assert!(!domain.idle_class.taken());

    // 1. Provision patch class 4, then idle it -> `CacheKind::GraphSlots`.
    domain.provision_vision(4).unwrap();
    {
        let pool = domain.resources.vision_graph().expect("fixture has vision graph pool");
        assert_eq!(pool.available_workspace(4), 1);
        assert_eq!(pool.available_output(4), 1);
        assert!(pool.has_idle_slots());
    }
    domain.idle_vision_slots();
    let class4_cached = device_ledger.estimate().cache_of(CacheKind::GraphSlots);
    assert!(
        class4_cached > 0,
        "idled VisionGraphPool class 4 slots must be accounted as evictable CacheKind::GraphSlots"
    );

    // 2. Provisioning the same class re-commits its warm cached slots in place
    //    (no duplicate slot growth, cache drops back to 0 while committed).
    domain.provision_vision(4).unwrap();
    {
        let pool = domain.resources.vision_graph().expect("vision graph pool");
        assert_eq!(pool.available_workspace(4), 1);
        assert_eq!(pool.available_output(4), 1);
    }
    assert_eq!(
        device_ledger.estimate().cache_of(CacheKind::GraphSlots),
        0,
        "re-provisioning the same class keeps its warm slots committed in place"
    );
    domain.idle_vision_slots();
    assert_eq!(device_ledger.estimate().cache_of(CacheKind::GraphSlots), class4_cached);

    // 3. Provisioning a different patch class (16) immediately releases class 4's
    //    idle workspace/output slots so cycling image sizes never accumulates VRAM.
    domain.provision_vision(16).unwrap();
    {
        let pool = domain.resources.vision_graph().expect("vision graph pool");
        assert_eq!(
            pool.available_workspace(4),
            0,
            "class 4 idle workspace must be released before growing class 16"
        );
        assert_eq!(
            pool.available_output(4),
            0,
            "class 4 idle output must be released before growing class 16"
        );
        assert_eq!(pool.available_workspace(16), 1);
        assert_eq!(pool.available_output(16), 1);
    }
    domain.idle_vision_slots();
    let class16_cached = device_ledger.estimate().cache_of(CacheKind::GraphSlots);
    assert!(class16_cached > 0);
    assert_eq!(
        device_ledger.estimate().committed(),
        base_committed,
        "all idle vision graph slots are in CacheKind::GraphSlots, not leaked in CommittedKind::Component"
    );

    // 4. Synchronous ledger pressure with an EMPTY `IdleClass` must reclaim
    //    `VisionGraphPool` slots via `make_gs_reclaimer` instead of hitting `AtFloor`.
    let free_before = device_ledger.estimate().free();
    let need = free_before + class16_cached;
    let pressure_claim = device_ledger
        .change(|keeping| {
            device_ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, need)
        })
        .expect("ledger admission must synchronously reclaim idle VisionGraphPool slots even when IdleClass is empty");
    {
        let pool = domain.resources.vision_graph().expect("vision graph pool");
        assert!(!pool.has_idle_slots(), "reclaimer must drain all idle VisionGraphPool slots");
        assert_eq!(pool.available_workspace(16), 0);
        assert_eq!(pool.available_output(16), 0);
    }
    assert_eq!(device_ledger.estimate().cache_of(CacheKind::GraphSlots), 0);
    drop(pressure_claim);

    // 5. Unloading `OptionalComponent::Vision` drains idle `VisionGraphPool` slots
    //    whether they are currently cached or committed.
    domain.bind_component(ReservationLane::Vision).unwrap();
    domain.provision_vision(16).unwrap();
    domain.idle_optional();
    assert!(device_ledger.estimate().cache_of(CacheKind::Vision) > 0);
    assert!(device_ledger.estimate().cache_of(CacheKind::GraphSlots) > 0);

    // First verify unload_component(Vision) drains both vision weights and graph slots.
    domain.unload_component(OptionalComponent::Vision, ());
    {
        let pool = domain.resources.vision_graph().expect("vision graph pool");
        assert!(!pool.has_idle_slots(), "unload_component(Vision) must drain idle VisionGraphPool slots");
    }
    assert_eq!(device_ledger.estimate().cache_of(CacheKind::Vision), 0);
    assert_eq!(device_ledger.estimate().cache_of(CacheKind::GraphSlots), 0);
    assert_eq!(device_ledger.estimate().committed(), base_committed);

    // 6. Re-bind vision, provision committed (non-idled) slots, idle only the
    //    vision component, and verify synchronous reclaim of `CacheKind::Vision`
    //    also drains idle `VisionGraphPool` slots cleanly.
    domain.bind_component(ReservationLane::Vision).unwrap();
    domain.provision_vision(4).unwrap();
    domain.idle_optional();
    let vision_cache = device_ledger.estimate().cache_of(CacheKind::Vision);
    let slots_cache = device_ledger.estimate().cache_of(CacheKind::GraphSlots);
    assert!(vision_cache > 0 && slots_cache > 0);
    let reclaim_need = device_ledger.estimate().free() + slots_cache + vision_cache;
    let reclaim_claim = device_ledger
        .change(|keeping| {
            device_ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, reclaim_need)
        })
        .expect("reclaiming both GraphSlots and Vision caches frees full vision footprint");
    assert!(!domain.vision_component.imported());
    assert!(!domain.resources.vision_graph().unwrap().has_idle_slots());
    assert_eq!(device_ledger.estimate().cache_of(CacheKind::Vision), 0);
    assert_eq!(device_ledger.estimate().cache_of(CacheKind::GraphSlots), 0);
    drop(reclaim_claim);
    assert_eq!(device_ledger.estimate().committed(), base_committed);

    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// Regression for Fix 2: parking the drafter for `ParkReason::Prefill` reserves
/// its footprint (`parked_bytes() > 0`) from elastic expert-bank growth, while
/// `ParkReason::RuntimeYield` (`yield_drafter_for_bank`) reserves `0` bytes so
/// the elastic bank immediately grows into the freed VRAM/UMA.
#[test]
fn runtime_yield_park_reserves_zero_vram_unlike_prefill_park() {
    use super::ParkReason;
    use crate::domain::ReservationLane;

    let (directory, _, mut domain, mut bindings) =
        crate::domain::fixtures::loaded::drafted_with_vision("runtime-yield-park-reason");

    domain.bind_component(ReservationLane::Head).unwrap();
    let head_bytes = domain.head_component.own_bytes().unwrap();
    assert!(head_bytes > 0, "bound drafter must report non-zero weight bytes");
    assert_eq!(domain.head_component.parked_bytes(), 0);

    // Park with `ParkReason::Prefill`: must reserve the drafter's footprint.
    let parked = domain
        .head_component
        .park_to_host(None, ParkReason::Prefill)
        .unwrap();
    assert!(parked.is_some());
    assert_eq!(
        domain.head_component.parked_bytes(),
        head_bytes,
        "Prefill park must reserve drafter bytes from elastic bank growth"
    );

    // Re-park with `ParkReason::RuntimeYield`: must reserve 0 bytes so the
    // elastic bank can grow into the freed device memory immediately.
    let (parked_comp, reason) = domain.head_component.take_parked().expect("parked head");
    assert_eq!(reason, ParkReason::Prefill);
    domain
        .head_component
        .put_parked(parked_comp, ParkReason::RuntimeYield);
    assert!(domain.head_component.is_parked());
    assert_eq!(
        domain.head_component.parked_bytes(),
        0,
        "RuntimeYield park must reserve 0 bytes so expert bank expands immediately"
    );

    // Restoring from `RuntimeYield` park returns the head to bound cleanly.
    let (restored_comp, reason) = domain.head_component.take_parked().expect("parked head");
    assert_eq!(reason, ParkReason::RuntimeYield);
    domain
        .head_component
        .put_parked(restored_comp, ParkReason::RuntimeYield);
    let _ = &mut bindings;

    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// Regression for Fix 1/2 pipelining: `plain_continuation_blocked` must NEVER
/// consult `TwoRowPricing` on a non-fronting load (`!self.fronts()`, e.g.
/// DFlash2 or adaptive non-fronting MTP), even when `head_store.is_some()`.
#[test]
fn plain_continuation_not_blocked_on_non_fronting_drafter() {
    let (directory, _, domain, _bindings) =
        crate::domain::fixtures::loaded::drafted_with_vision("non-fronting-continuation");
    assert!(domain.head_store.is_some(), "fixture has an attached drafter head");
    assert!(!domain.fronts(), "fixture is a non-fronting load");
    assert!(
        !domain.plain_continuation_blocked(1).unwrap(),
        "non-fronting load must never block pipelined plain decode continuations"
    );

    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// Regression for #517: runtime drafter Trigger A (sustained plain decode) must
/// also fire on dense models (`expert_bank().is_none()`), parking/unloading the
/// drafter so subsequent prefills skip target feature fusion and head KV
/// injection, and re-opening at idle once the backed-off re-probe interval
/// elapses.
#[test]
fn dense_model_trigger_a_yields_drafter_and_reprobes_at_idle() {
    use super::{DrafterYieldSignal, RUNTIME_YIELD_PLAIN_STREAK, RUNTIME_YIELD_REPROBE_BASE_STEPS};
    use crate::domain::{ProgramFamily, ReservationLane};

    let (directory, _, mut domain, mut bindings) =
        crate::domain::fixtures::loaded::drafted_with_vision("dense-trigger-a-yield");

    assert!(domain.family.expert_bank().is_none(), "fixture must be a dense model without an expert bank");
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.head_component.is_bound_or_idle());
    assert!(!domain.drafter_is_runtime_yielded());

    // Below the streak threshold, the drafter stays resident.
    domain.served.borrow_mut().decode_steps = RUNTIME_YIELD_PLAIN_STREAK;
    let below = DrafterYieldSignal {
        plain_streak: RUNTIME_YIELD_PLAIN_STREAK - 1,
        draft_streak: 0,
        draft_tps: None,
        plain_seconds: None,
    };
    assert!(
        !domain.evaluate_drafter_yield(&mut bindings, Some(below), None).unwrap(),
        "plain streak below threshold must not yield drafter"
    );
    assert!(domain.head_component.is_bound_or_idle());

    // Sustained plain decode yields the drafter on dense models too.
    let sustained = DrafterYieldSignal {
        plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
        draft_streak: 0,
        draft_tps: None,
        plain_seconds: None,
    };
    assert!(
        domain.evaluate_drafter_yield(&mut bindings, Some(sustained), None).unwrap(),
        "Trigger A must yield the drafter on dense models once plain_streak reaches threshold"
    );
    assert!(domain.drafter_is_runtime_yielded());
    assert!(
        !domain.head_component.is_bound_or_idle(),
        "yielded drafter must be parked or unloaded, not resident"
    );
    assert_eq!(domain.head_component.parked_bytes(), 0);

    // Before the re-probe interval elapses, idle check keeps the drafter yielded.
    domain.maybe_open_drafter_reprobe_at_idle();
    assert!(domain.drafter_is_runtime_yielded());

    // Once `decode_steps` reaches the backed-off re-probe window at idle, the
    // yield clears so the next request can re-probe drafting.
    domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
    domain.maybe_open_drafter_reprobe_at_idle();
    assert!(
        !domain.drafter_is_runtime_yielded(),
        "idle re-probe window must clear runtime yield once decode_steps elapses"
    );

    drop(domain);
    let _ = std::fs::remove_dir_all(directory);
}

/// Regression for #532 / #383: partial `BankHolding::Table` growth (`to < sat`)
/// must gain at least `max(table_block_bytes, est.block_unit())` so ±2–20 MiB
/// wired jitter never fires synchronous `resize_table` calls (`28 -> 29`),
/// while full table saturation (`to == sat`) or gains `>= block_unit` admit
/// immediately.
#[test]
fn partial_table_growth_requires_store_block_unit_while_saturation_admits() {
    use crate::domain::BankHolding;
    use crate::experts::derived::{BankMove, BankShape, HoldingTarget};
    use crate::memory::ledger::PoolClass;
    use crate::planning::BankTier;

    const MIB: u64 = 1 << 20;
    const TABLE_BLOCK: u64 = 2 * MIB;
    const STORE_UNIT: u64 = 72 * MIB;

    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    let _pool = device.pool_block(
        PoolClass::PRIMARY_RECORDS,
        std::num::NonZeroU64::new(STORE_UNIT).unwrap(),
    );
    let t1 = t0 + Duration::from_millis(50);
    device.read(device.sampled(t1), Reading::device(TOTAL, TOTAL / 2, NO_LAG));
    assert_eq!(device.estimate().block_unit(), STORE_UNIT);

    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };
    let table_partial = HoldingTarget {
        holding: BankHolding::Table { table: 0 },
        tier: BankTier::Bank,
        at: 28,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(TABLE_BLOCK, 6, 224, 224),
        charge: Box::new(|slots| slots * TABLE_BLOCK),
    };
    let no_refusal = [None; BankTier::COUNT];
    let no_pause = [0.0; BankTier::COUNT];
    let no_idle = [0u64; BankTier::COUNT];

    // Active serving defers synchronous `Table` growth even when >= block_unit or saturating.
    assert_eq!(
        super::select_bank_move(&[(&table_partial, 64)], ledger_of, &no_refusal, &no_pause, &no_idle, true, t1),
        None,
        "synchronous Table growth must be deferred while requests are actively serving"
    );

    // At idle (`serving = false`), sub-unit partial table growth (`28 -> 29`, `28 -> 35`) is suppressed.
    assert_eq!(
        super::select_bank_move(&[(&table_partial, 29)], ledger_of, &no_refusal, &no_pause, &no_idle, false, t1),
        None,
        "2 MiB partial table growth below store block_unit must be suppressed"
    );
    assert_eq!(
        super::select_bank_move(&[(&table_partial, 35)], ledger_of, &no_refusal, &no_pause, &no_idle, false, t1),
        None,
        "14 MiB partial table growth below store block_unit must be suppressed"
    );

    // Partial table growth >= store block_unit (`28 -> 64` = 72 MiB) admits cleanly at idle.
    assert_eq!(
        super::select_bank_move(&[(&table_partial, 64)], ledger_of, &no_refusal, &no_pause, &no_idle, false, t1),
        Some((BankHolding::Table { table: 0 }, BankMove::Grow { to: 64 })),
        "partial table growth >= store block_unit must admit at idle"
    );

    // Full saturation (`to == sat`, even with < block_unit remaining) admits cleanly at idle.
    let table_near_sat = HoldingTarget {
        holding: BankHolding::Table { table: 0 },
        tier: BankTier::Bank,
        at: 220,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(TABLE_BLOCK, 6, 224, 224),
        charge: Box::new(|slots| slots * TABLE_BLOCK),
    };
    assert_eq!(
        super::select_bank_move(&[(&table_near_sat, 224)], ledger_of, &no_refusal, &no_pause, &no_idle, false, t1),
        Some((BankHolding::Table { table: 0 }, BankMove::Grow { to: 224 })),
        "full table saturation must admit at idle even when remaining gap < store block_unit"
    );
}

/// Regression test (#413): Trigger B memory-rent counterfactual must NEVER
/// hallucinate faster plain decode from an uncalibrated `t_model_with` below
/// `1 / draft_tps` for a negligible `+1 slot` growth (`192 -> 193`), must
/// persist rejections across `bank_regime_epoch` changes caused by drafter
/// park/restore (keying on `structural_epoch` + slot envelope), and must still
/// admit genuine large bank-growth wins.
#[test]
fn counterfactual_rejects_uncalibrated_tiny_growth_and_persists_rejection() {
    use super::{CounterfactualRejection, counterfactual_predicted_plain_tps};

    // Exact #413 Req 5 failure: drafting at 85.4 tok/s (`t_draft = 11.71 ms`),
    // `signal_plain_seconds = None`, uncalibrated `t_model_with = 10.98 ms`,
    // `+1 slot` (`192 -> 193`) gives `t_model_without = 10.95 ms` (0.3% gain).
    assert!(
        counterfactual_predicted_plain_tps(1, 192, 193, 85.4, None, 0.01098, 0.01095, None).is_none(),
        "tiny +1 slot modeled gain must never fire counterfactual when plain_seconds is unmeasured"
    );

    // Even with a stale `plain_seconds` faster than `t_draft_tok` from another
    // workload, a tiny +1 slot modeled gain must not fire Trigger B (Trigger A
    // owns plain-beats-draft at current_slots).
    assert!(
        counterfactual_predicted_plain_tps(1, 192, 193, 85.4, Some(0.0105), 0.01098, 0.01095, None).is_none(),
        "tiny +1 slot modeled gain must not fire Trigger B even with stale plain_seconds"
    );

    // Genuine tight partial bank: freeing the drafter grows `20 -> 60` slots
    // and cuts modeled step time by 30% (`0.050 -> 0.035`). Must fire!
    let pred = counterfactual_predicted_plain_tps(1, 20, 60, 25.0, None, 0.050, 0.035, None);
    assert!(pred.is_some(), "genuine 30% modeled bank-growth win must trigger counterfactual");
    assert!(pred.unwrap() > 25.0 / 0.95);

    // After a trial for `(structural_epoch=1, slots_before=20, target_slots=60)`
    // reverts with measured plain = 20 tok/s (0.050 s), the same or smaller
    // envelope MUST stay rejected in `structural_epoch = 1` (regardless of
    // bank_regime_epoch bumps from park/restore).
    let rejected = Some(CounterfactualRejection {
        structural_epoch: 1,
        slots_before: 20,
        target_slots: 60,
        measured_plain_seconds: 0.050,
    });
    assert!(
        counterfactual_predicted_plain_tps(1, 20, 60, 25.0, None, 0.050, 0.035, rejected).is_none(),
        "rejected counterfactual envelope must not re-fire in the same structural_epoch"
    );
    assert!(
        counterfactual_predicted_plain_tps(1, 22, 60, 25.0, None, 0.050, 0.035, rejected).is_none(),
        "narrower envelope within rejected structural_epoch must stay rejected"
    );
    // A structural regime transition (e.g. cold SSD -> warm RAM) clears the rejection.
    assert!(
        counterfactual_predicted_plain_tps(2, 20, 60, 25.0, None, 0.050, 0.035, rejected).is_some(),
        "new structural_epoch must allow re-evaluation"
    );
}

/// Regression for issue #382: `TwoRowPricing::built()` must honor
/// `verify_reprobe` when `Regime::pass()` chooses `Form::Front(k >= 1)`,
/// allowing a sustained multi-row front streak to reprobe `BuiltForm::Plain`
/// and escape a stale cold-start `Plain(0)` baseline.
#[test]
fn front_depth_regime_honors_verify_reprobe_to_plain() {
    use crate::RequestId;
    use magnitude_cost_model::{Form, Needed, PathTerm, Terms, Waste};

    let prices = crate::domain::fixtures::load_costs(None).prices;
    let compute = |s: f64| Terms { compute: s, drive: 0.0, link: 0.0, cpu: 0.0, memory: 0.0 };
    let path = PathTerm {
        seconds: 0.0002,
        wasted: Waste {
            front: vec![Some(0.0); crate::experts::DEPTHS],
            verify: vec![Some(0.0); crate::experts::DEPTHS],
        },
    };
    let mut front_needed = [None; crate::experts::DEPTHS];
    let mut verify_needed = [None; crate::experts::DEPTHS];
    for d in 0..crate::experts::DEPTHS {
        // Stale cold-start Front(0..3) = 150 misses vs warm Front(3) = 80 misses.
        let m = if d < 3 { 150.0 } else { 80.0 };
        front_needed[d] = Some(Needed::Executed(m));
        verify_needed[d] = Some(Needed::Executed(m));
    }
    let mut terms = [None; crate::experts::DEPTHS];
    terms[0] = Some(compute(0.008));
    terms[3] = Some(compute(0.012));
    let mut measured = crate::experts::Measured {
        layers: 40,
        depth: 3,
        verifying: false,
        terms,
        verify_terms: [None; crate::experts::DEPTHS],
        verify_samples: [0; crate::experts::DEPTHS],
        plain_streak: 0,
        plain_reprobe_interval: crate::experts::PLAIN_REPROBE_INTERVAL,
        plain_confirmed_probes: 0,
        verify_streak: crate::experts::VERIFY_REPROBE_INTERVAL - 1,
        verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
        verify_reprobe_active: false,
        paths: Some(vec![path]),
        stall: Some(0.0),
        front_stall: [Some(0.0); crate::experts::DEPTHS - 1],
        verify_stall: [Some(0.0); crate::experts::DEPTHS - 1],
        needed: [front_needed, verify_needed],
        stand: Some(0.5),
        accepts: [Some(0.2); crate::experts::DEPTHS - 1],
        fresh: [Some(0.5); crate::experts::DEPTHS - 1],
        held: Some(0.35),
    };
    let make_pricing = |m: crate::experts::Measured| super::TwoRowPricing {
        measured: Some(m),
        prices: prices.clone(),
        depth: 0,
        rows: 8,
        whole: false,
        verifies: 3,
        overhead: Some(magnitude_cost_model::VerifyOverhead::fixed(0.015)),
        yielded: false,
    };
    let requests = [RequestId(1)];

    // Before reprobe threshold: regime selects Front(3) over stale Front(0).
    let before = make_pricing(measured.clone());
    assert_eq!(before.regime(1, 1).unwrap().unwrap().pass, Form::Front(3));
    assert_eq!(
        before.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built {
            form: crate::BuiltForm::Front,
            depths: std::collections::BTreeMap::from([(RequestId(1), 3)]),
        }
    );

    // At VERIFY_REPROBE_INTERVAL: built() forces BuiltForm::Plain(0) to refresh Front(0).
    measured.verify_streak = crate::experts::VERIFY_REPROBE_INTERVAL;
    let reprobe = make_pricing(measured);
    assert_eq!(
        reprobe.built(&requests, &requests).unwrap(),
        crate::FrontPass::Built {
            form: crate::BuiltForm::Plain,
            depths: std::collections::BTreeMap::new(),
        }
    );
}

/// Regression for issue #382: `DecodePriceCache` refreshes every step during
/// warmup (`live_steps < 16`) and on any `measures_generation` or `bank_slots`
/// change, while refreshing on a bounded logarithmic cadence in steady state.
#[test]
fn decode_price_cache_cadence_and_invalidation() {
    use magnitude_cost_model::{DecodePrice, ExpertLines, FormSeconds, ReadLine, StreamedLayers};

    let lines = ExpertLines::reference(4_000_000);
    let streamed = StreamedLayers::new(vec![64; 4], 4, std::sync::Arc::from(vec![lines; 4]));
    let read = ReadLine::new(1e-4, 1.0 / 4e9).unwrap();
    let price = DecodePrice::prior(streamed, 1.0, read, FormSeconds { resident: 0.005, streamed: 0.007 });

    let mut cache = super::super::DecodePriceCache {
        measures_generation: 1,
        bank_slots: 16,
        live_steps: 4,
        price: Some(price),
        steps: Vec::new(),
    };
    assert!(cache.is_fresh(1, 16, 4));
    assert!(!cache.is_fresh(1, 16, 5), "warmup steps < 16 must refresh immediately");
    assert!(!cache.is_fresh(2, 16, 4), "measures_generation change must invalidate");
    assert!(!cache.is_fresh(1, 17, 4), "bank_slots change must invalidate");

    // Steady-state logarithmic cadence at live_steps = 100 (stride = (100 / 8).clamp(1, 16) = 12).
    cache.live_steps = 100;
    assert!(cache.is_fresh(1, 16, 100));
    assert!(cache.is_fresh(1, 16, 111));
    assert!(!cache.is_fresh(1, 16, 112), "must refresh once delta reaches stride");
    assert!(!cache.is_fresh(1, 16, 50), "live_steps reset must invalidate");
}

/// Regression for #632: when real observed prefill throughput is substantially
/// slower than the optimistic short-depth resident prior (`Served::record_prefill`),
/// `value_cache` must price `CacheKind::Prefix` using the observed prefill rate
/// so deep/streamed prefixes are not undervalued by 10x+.
#[test]
fn observed_prefill_rate_prices_prefix_above_optimistic_resident_prior() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::CacheKind;

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 4);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.served_round(true);

        let prefix_bytes = domain.retained_entry_bytes();
        assert!(prefix_bytes > 0);
        ledger.change(|_| domain.state_slabs.settle(&ledger, (prefix_bytes, prefix_bytes, 0, 0), (0, 0, 0, 0)));

        let valuation = super::PrefixValuation::from_tokens_hits(10_000, 0);
        domain.value_cache(Some(valuation)).unwrap();
        let val_from_prior = ledger
            .entries()
            .into_iter()
            .find(|e| e.holding == crate::memory::ledger::Holding::Cache(CacheKind::Prefix))
            .expect("prefix entry")
            .value
            .seconds_per_byte();
        assert!(val_from_prior > 0.0);

        // Record a real deep/streamed prefill running 10x slower than the prior.
        let prior_tps = domain
            .serving_prior()
            .unwrap()
            .expect("prior")
            .prefill_tokens_per_s;
        let slow_seconds = 10_000.0 / (prior_tps / 10.0);
        domain.served.borrow_mut().record_prefill(10_000, slow_seconds);

        domain.value_cache(Some(valuation)).unwrap();
        let val_from_observed = ledger
            .entries()
            .into_iter()
            .find(|e| e.holding == crate::memory::ledger::Holding::Cache(CacheKind::Prefix))
            .expect("prefix entry")
            .value
            .seconds_per_byte();

        assert!(
            val_from_observed >= val_from_prior * 9.0,
            "{backend:?}: observed 10x slower prefill must raise prefix value ~10x \
             (prior={val_from_prior:.3e}, observed={val_from_observed:.3e})"
        );
    }
}

/// Issue #413 Bug #2 end-to-end `ExecutorDomain::follow_cache_targets`
/// regression: when WDDM `live_left` drops below `wddm_reserve` by >= 1 bank
/// block while non-releasing `bank_spare` and an `AtFloor` (pinned) yielding
/// `Prefix` sit in VRAM:
/// 1. `follow_cache_targets()` MUST NOT skip reclamation or attempt doomed
///    bank growth (`Followed::Grew`);
/// 2. It MUST shrink the bank (`Followed::Shrank(BankStep::Begun(_))`) so
///    `live_left` returns `>= wddm_reserve`;
/// 3. Subsequent `follow_cache_targets()` calls MUST hold steady
///    (`Followed::Holds`) with zero grow/shrink oscillation.
#[test]
fn issue_413_bug2_follow_cache_targets_shrinks_on_wddm_breach_and_never_oscillates() {
    use crate::domain::fixtures::{misses_at, price_growth};
    use crate::memory::ledger::{CacheKind, CommittedKind, LocalReclaimer, Reclaim, ReclaimOutcome, Value};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let total = 8 * (1u64 << 30);
        let wddm_reserve = crate::memory::supply::wddm_local_cache_reserve(total);
        let read_wddm_with_others = |at: Instant, others: u64| {
            let alloc = ledger.estimate().allocated();
            let free = total.saturating_sub(others).saturating_sub(alloc);
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, free, NO_LAG)
                    .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
            );
        };
        read_wddm_with_others(start + Duration::from_millis(100), 0);
        read_wddm_with_others(start + Duration::from_millis(200), 0);

        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.served.borrow_mut().decode_steps = 500;

        // Park a pinned (`AtFloor`) cold Prefix cache (`2 * row`) + committed
        // baseline filling `bank_budget()`.
        let pinned_prefix = LocalReclaimer::new(|_, _| Ok(ReclaimOutcome::AtFloor));
        let prefix_bytes = row * 2;
        let prefix = ledger
            .cache(
                CacheKind::Prefix,
                prefix_bytes,
                Reclaim::Backed(
                    std::sync::Arc::downgrade(&pinned_prefix)
                        as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
                ),
            )
            .expect("prefix fits");
        prefix.value(Value::recompute(
            0.000_001,
            1,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        ));

        let filler_bytes = ledger.estimate().bank_free();
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("filler fits bank_budget");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");

        // Now tighten WDDM `live_left` to exactly `wddm_reserve - 2 * row`
        // (simulating DXGI budget tightening / exogenous VRAM rise pushing
        // `live_left < wddm_reserve` while pinned cold Prefix remains).
        let breach_others = total
            .saturating_sub(ledger.estimate().allocated())
            .saturating_sub(wddm_reserve.saturating_sub(2 * row));
        read_wddm_with_others(start + Duration::from_millis(300), breach_others);
        domain.value_cache(None).unwrap();
        let pre = ledger.estimate();
        assert!(
            pre.supply() < wddm_reserve as i64,
            "{backend:?}: precondition live_left ({}) must be below wddm_reserve ({wddm_reserve})",
            pre.supply()
        );
        assert!(
            pre.bank_reserve_excess() >= row,
            "{backend:?}: precondition bank_reserve_excess ({}) must be >= 1 block ({row})",
            pre.bank_reserve_excess()
        );

        let step = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(
            matches!(step, Followed::Shrank(BankStep::Begun(_))),
            "{backend:?}: WDDM reserve breach >= 1 block MUST shrink bank instead of holding or growing ({step:?})"
        );
        for _ in 0..16 {
            if domain.advance_expert_bank(wake()).unwrap().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        read_wddm_with_others(start + Duration::from_millis(400), breach_others);
        let post = ledger.estimate();
        assert_eq!(
            post.bank_reserve_excess(),
            0,
            "{backend:?}: post-shrink bank_reserve_excess must drop to 0 (supply={}, wddm_reserve={wddm_reserve})",
            post.supply()
        );
        assert!(
            post.supply() >= crate::memory::supply::wddm_local_cache_reserve(post.budget()) as i64,
            "{backend:?}: post-shrink live_left ({}) must be >= wddm_reserve ({})",
            post.supply(),
            crate::memory::supply::wddm_local_cache_reserve(post.budget())
        );

        // Repeated follow_cache_targets calls once `live_left >= wddm_reserve`
        // and no unbacked prefix sits over `bank_budget` must hold steady
        // (`Followed::Holds`) with zero grow/shrink oscillation.
        drop(prefix);
        read_wddm_with_others(start + Duration::from_millis(500), breach_others);
        domain.value_cache(None).unwrap();
        for _ in 0..3 {
            let next = domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap();
            assert_eq!(
                next,
                Followed::Holds,
                "{backend:?}: post-shrink bank must hold steady with zero grow/shrink oscillation"
            );
        }

        drop(filler);
    }
}

/// Regression for Bench Regression #1 (`MTP-front` `external_signal == None`
/// on partial-bank hosts) AND strict preservation of #649:
/// 1. When `pricing.regime(1, 1)?` is `None` (`shadow_depths == 0`), Trigger A
///    MUST NOT yield and MUST advance `reprobe_opened_at_steps` so plain steps
///    accumulated while waiting for `Shadows` never count toward yield.
/// 2. When `verify_samples.sum() < MIN_VERIFY_SAMPLES` (untested or 1-sample
///    cold outlier), Trigger A MUST NOT yield.
/// 3. When `front_regime.pass` is `Form::Verify(_)` or `plain_reprobe_due()` or
///    a `FrontEntry::Verify` -> `Operation::Head` verify turn is open for an
///    active request, Trigger A MUST NOT yield.
/// 4. `#649` preserved: once verify is empirically proven slow
///    (`verify_samples >= MIN_VERIFY_SAMPLES`) and `Regime` picks `Form::Front(0)`
///    with `plain_streak == RUNTIME_YIELD_PLAIN_STREAK (32)` (`< PLAIN_REPROBE_INTERVAL = 64`),
///    Trigger A yields cleanly!
#[test]
fn mtp_front_partial_bank_trigger_a_guards_and_preserves_649_yield() {
    use super::RUNTIME_YIELD_PLAIN_STREAK;
    use crate::domain::ReservationLane;
    use crate::domain::fixtures::{banked_drafted, fake_bank, loaded, misses_at, price_growth};
    use magnitude_cost_model::{Form, Needed, PathTerm, Terms, Waste};

    // Borrow a real `ComponentLoader<ResidentHead>` from the drafted fixture so
    // `head_component.loader().is_some()` and `yield_drafter_for_bank` execute
    // the full production path on our partial-bank `TestFamily` domain.
    let (directory, _, mut head_fixture, _) = loaded::drafted("mtp-front-trigger-a-guards");
    let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 2);
    let ledger = domain.resources.ledgers().device().clone();
    let start = Instant::now();
    read(&ledger, start + Duration::from_millis(100));
    read(&ledger, start + Duration::from_millis(200));
    price_growth(&mut domain, &mut bindings, misses_at(2, 10));
    domain.detach_reclaimers();
    head_fixture.detach_reclaimers();
    std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
    // Swapping in `head_fixture`'s `Unbound` `OptionalSlot` leaves the head
    // unbound on `domain`; keep `TestFamily::head_bound` synchronized so
    // `bind_component(ReservationLane::Head)` actually imports and binds it.
    domain.family.head_bound.set(false);
    domain.attach_reclaimers();
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.head_component.is_bound_or_idle());
    assert!(domain.family.head_bound.get());
    assert!(
        !domain.two_row_pricing().unwrap().unwrap().whole,
        "fixture must be a partial expert bank (2/4 slots)"
    );

    let compute = |s: f64| Terms { compute: s, drive: 0.0, link: 0.0, cpu: 0.0, memory: 0.0 };
    let path = PathTerm {
        seconds: 0.0002,
        wasted: Waste {
            front: vec![Some(0.0); crate::experts::DEPTHS],
            verify: vec![Some(0.0); crate::experts::DEPTHS],
        },
    };
    let make_measured = |shadow_ready: bool,
                         verify_samples_1: u64,
                         verify_compute_1: f64,
                         plain_streak: u64,
                         plain_reprobe_interval: u64| {
        let mut terms = [None; crate::experts::DEPTHS];
        terms[0] = Some(compute(0.015));
        let mut verify_terms = [None; crate::experts::DEPTHS];
        let mut verify_samples = [0u64; crate::experts::DEPTHS];
        if verify_samples_1 > 0 {
            verify_terms[1] = Some(compute(verify_compute_1));
            verify_samples[1] = verify_samples_1;
        }
        let mut needed = [[None; crate::experts::DEPTHS]; 2];
        if shadow_ready {
            needed[0][0] = Some(Needed::Shadow(40.0));
            needed[1][0] = Some(Needed::Shadow(40.0));
        }
        crate::experts::Measured {
            layers: 48,
            depth: 0,
            verifying: false,
            terms,
            verify_terms,
            verify_samples,
            plain_streak,
            plain_reprobe_interval,
            plain_confirmed_probes: 0,
            verify_streak: 0,
            verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
            verify_reprobe_active: false,
            paths: Some(vec![path.clone()]),
            stall: Some(0.0),
            front_stall: [Some(0.0); crate::experts::DEPTHS - 1],
            verify_stall: [None; crate::experts::DEPTHS - 1],
            needed,
            stand: Some(0.80),
            accepts: [Some(0.80); crate::experts::DEPTHS - 1],
            fresh: [Some(3.0); crate::experts::DEPTHS - 1],
            held: Some(0.5),
        }
    };

    // Case 1: `shadow_depths == 0` -> `pricing.regime(1, 1)` is `None`.
    // Must NOT yield even with `plain_streak == 32`, and MUST advance
    // `reprobe_opened_at_steps` so waiting for Shadows never banks yield credit.
    domain.served.borrow_mut().decode_steps = RUNTIME_YIELD_PLAIN_STREAK;
    fake_bank(&domain).set_measured(Some(make_measured(
        false,
        0,
        0.200,
        RUNTIME_YIELD_PLAIN_STREAK,
        crate::experts::PLAIN_REPROBE_INTERVAL,
    )));
    assert!(
        domain.two_row_pricing().unwrap().unwrap().regime(1, 1).unwrap().is_none(),
        "precondition: shadow_depths == 0 produces regime == None"
    );
    assert!(
        !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
        "regime == None while waiting for Shadows must NEVER yield drafter"
    );
    assert_eq!(
        domain.drafter_yield.reprobe_opened_at_steps(), RUNTIME_YIELD_PLAIN_STREAK,
        "regime == None must advance reprobe_opened_at_steps"
    );

    // Advance 32 fresh steps after Shadows comes online.
    domain.served.borrow_mut().decode_steps = RUNTIME_YIELD_PLAIN_STREAK * 2;

    // Case 2: Shadows ready (`shadow_depths == 1`), but verify unproven
    // (`verify_samples == 1 < MIN_VERIFY_SAMPLES`) -> MUST NOT yield.
    fake_bank(&domain).set_measured(Some(make_measured(
        true,
        crate::experts::MIN_VERIFY_SAMPLES - 1,
        0.200,
        RUNTIME_YIELD_PLAIN_STREAK,
        crate::experts::PLAIN_REPROBE_INTERVAL,
    )));
    assert!(
        !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
        "unproven drafter (verify_samples < MIN_VERIFY_SAMPLES) must NEVER yield"
    );

    // Case 3: Verify proven FAST (20 ms, high acceptance) so `regime.pass == Form::Verify(1)`
    // even while stale `plain_streak == 32` -> MUST NOT yield.
    fake_bank(&domain).set_measured(Some(make_measured(
        true,
        crate::experts::MIN_VERIFY_SAMPLES,
        0.020,
        RUNTIME_YIELD_PLAIN_STREAK,
        crate::experts::PLAIN_REPROBE_INTERVAL,
    )));
    assert!(
        matches!(
            domain.two_row_pricing().unwrap().unwrap().regime(1, 1).unwrap().unwrap().pass,
            Form::Verify(_)
        ),
        "precondition: fast proven verify selects Form::Verify"
    );
    assert!(
        !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
        "Form::Verify regime must NEVER fire Trigger A"
    );

    // Case 4: Verify proven SLOW (`Form::Front(0)`), but `plain_reprobe_due()` is
    // true (`plain_streak >= plain_reprobe_interval`) -> MUST NOT yield mid-reprobe.
    fake_bank(&domain).set_measured(Some(make_measured(
        true,
        crate::experts::MIN_VERIFY_SAMPLES,
        0.200,
        RUNTIME_YIELD_PLAIN_STREAK,
        RUNTIME_YIELD_PLAIN_STREAK,
    )));
    assert_eq!(
        domain.two_row_pricing().unwrap().unwrap().regime(1, 1).unwrap().unwrap().pass,
        Form::Front(0),
        "precondition: slow proven verify selects Form::Front(0)"
    );
    assert!(
        !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
        "mid-reprobe (plain_reprobe_due) must NEVER fire Trigger A"
    );

    // Case 5: Active request mid-reanchor (`verify_turns` open for RequestId(1)) ->
    // MUST NOT yield mid-transition `FrontEntry::Verify` -> `Operation::Head`.
    let req = crate::RequestId(1);
    domain
        .install_input(req, magnitude_family_contracts::PreparedModelInput::continuation_only())
        .unwrap();
    assert!(domain.open_served(&mut bindings, req, None).unwrap().is_empty());
    domain.verify_turns.begin(Instant::now(), Some((0, 0)), 0, vec![req]);
    fake_bank(&domain).set_measured(Some(make_measured(
        true,
        crate::experts::MIN_VERIFY_SAMPLES,
        0.200,
        RUNTIME_YIELD_PLAIN_STREAK,
        crate::experts::PLAIN_REPROBE_INTERVAL,
    )));
    assert!(
        !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
        "open verify turn (mid-reanchor) for active request must NEVER fire Trigger A"
    );
    domain.host_idle();
    domain.close(req).unwrap();

    // Case 6 (#649 preservation): Genuinely slow proven verify (`verify_samples >= 2`,
    // `Form::Front(0)`, `plain_streak == 32 < PLAIN_REPROBE_INTERVAL = 64`, not mid-reanchor)
    // -> Trigger A yields cleanly!
    assert!(
        domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
        "#649: genuinely slower drafting with proven verify_samples >= MIN_VERIFY_SAMPLES must yield at plain_streak == 32"
    );
    assert!(domain.drafter_is_runtime_yielded());
    assert!(!domain.head_component.is_bound_or_idle());
    assert!(!domain.family.head_bound.get());

    drop(domain);
    drop(head_fixture);
    let _ = std::fs::remove_dir_all(directory);
}

/// Regression for Track 2 (Root Causes 1 & 2):
/// A `whole` (`RunStage::Resident`) bank that looked healthy on the previous
/// `value_cache()` call MUST NOT publish `Some(Value::NONE)` for its marginal
/// values. When a subsequent budget drop / `other_cache` rise pushes holdings
/// over `bank_hold_ceiling()`, `follow_cache_targets()` (`reclaim_over_bank_ceiling`)
/// must reclaim `GraphSlots`, `Table`, and cold `Prefix` BEFORE dropping a
/// single live `Experts` slot.
#[test]
fn resident_bank_defends_against_budget_drop_by_reclaiming_graph_slots_table_and_cold_prefix_first() {
    use crate::domain::fixtures::{banked_of, fixture_with_state_block_granules, limits, misses_at, price_growth, tiny_definition};
    use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

    for backend in bank_backends() {
        let mut def = tiny_definition();
        def.decoder.context_limit = 131_072; // 128K context (`prior.decode_steps() = 65_536`)
        let base = fixture_with_state_block_granules(
            def,
            limits(512, 1, false),
            crate::platform::DeviceRequest::Backend(backend),
            1,
        );
        // Whole resident bank (`current == ceiling == 4`).
        let (mut domain, mut bindings) = banked_of(base, backend, 4, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let total = 8 * (1u64 << 30);

        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.served.borrow_mut().prompt_groups = 1;
        domain.served.borrow_mut().decode_steps = 100;

        let read_with_others = |at: Instant, others: u64| {
            let alloc = ledger.estimate().allocated();
            let free = total.saturating_sub(others).saturating_sub(alloc);
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, free, NO_LAG).with_cache_reserve(row * 4),
            );
        };
        read_with_others(start + Duration::from_millis(100), 0);
        read_with_others(start + Duration::from_millis(200), 0);

        // Hold idle `GraphSlots` (1 row), `Table` (1 row), and cold `Prefix` (1 row)
        // while plenty of budget headroom exists (`free_base >= ceiling && hold_without >= current`).
        domain.with_family_mut(|f| f.release_group_retired = true);
        let gs_claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, row))
            .expect("gs fits");
        ledger
            .change(|_| gs_claim.entry().take(&gs_claim.entry().change(), row, seismic::memory::Wiring::Pageable))
            .expect("gs allocates");
        ledger.change(|_| {
            domain
                .idle_class
                .idle(Some(std::num::NonZeroUsize::new(1).unwrap()), [gs_claim]);
        });
        domain.idle_class.record_rebuild(0.000_01, false);

        let table_slot: std::sync::Arc<std::sync::Mutex<Option<crate::memory::ledger::Cached>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let table_slot_r = table_slot.clone();
        let table_reclaimer = crate::memory::ledger::LocalReclaimer::new(move |_, _| {
            if let Some(entry) = table_slot_r.lock().unwrap().take() {
                let bytes = entry.bytes();
                drop(entry);
                Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(bytes))
            } else {
                Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
            }
        });
        let table = ledger
            .cache(
                CacheKind::Table,
                row,
                Reclaim::Backed(
                    std::sync::Arc::downgrade(&table_reclaimer)
                        as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
                ),
            )
            .expect("table fits");
        *table_slot.lock().unwrap() = Some(table);

        let prefix_slot: std::sync::Arc<std::sync::Mutex<Option<crate::memory::ledger::Cached>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let prefix_slot_r = prefix_slot.clone();
        let prefix_reclaimer = crate::memory::ledger::LocalReclaimer::new(move |_, _| {
            if let Some(entry) = prefix_slot_r.lock().unwrap().take() {
                let bytes = entry.bytes();
                drop(entry);
                Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(bytes))
            } else {
                Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
            }
        });
        let cold_prefix = ledger
            .cache(
                CacheKind::Prefix,
                row,
                Reclaim::Backed(
                    std::sync::Arc::downgrade(&prefix_reclaimer)
                        as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
                ),
            )
            .expect("cold prefix fits");
        cold_prefix.value(Value::per_byte(50.0e-9 * row as f64, std::num::NonZeroU64::new(row).unwrap()));
        *prefix_slot.lock().unwrap() = Some(cold_prefix);

        // Value caches while healthy (plenty of room): must NOT publish `Some(Value::NONE)`.
        domain.value_cache(None).unwrap();
        let healthy = ledger.estimate();
        assert!(
            healthy.graph_slots_yield_to_bank(),
            "{backend:?}: healthy whole-resident bank must defend against low-value GraphSlots instead of publishing Value::NONE"
        );
        assert!(
            healthy.prefix_yields_to_bank(),
            "{backend:?}: healthy whole-resident bank must defend against cold Prefix instead of publishing Value::NONE"
        );

        // Now drop budget sharply via external `others` rise so `held_now`
        // exceeds `bank_hold_ceiling()` by `releasable_spare + 2.5 * row`
        // (requiring `Spare`, `GraphSlots`, `Table`, AND `cold_prefix`, with
        // `0.5 * row` headroom remaining after all reclaim) WITHOUT calling
        // `value_cache()` again.
        let held_now = healthy.held_now();
        let drop_bytes = healthy
            .releasable_spare()
            .saturating_add(row * 2)
            .saturating_add(row / 2);
        let target_ceiling = held_now.saturating_sub(drop_bytes);
        let mut others = healthy.bank_hold_ceiling().saturating_sub(target_ceiling);
        read_with_others(start + Duration::from_millis(300), others);
        let after_read = ledger.estimate();
        let actual_over = after_read.held_now().saturating_sub(after_read.bank_hold_ceiling());
        if actual_over < drop_bytes {
            others = others.saturating_add(drop_bytes - actual_over);
            read_with_others(start + Duration::from_millis(400), others);
        }
        let after_drop = ledger.estimate();
        let dev_over = after_drop.held_now().saturating_sub(after_drop.bank_hold_ceiling());
        assert!(
            dev_over > healthy.releasable_spare().saturating_add(row * 2),
            "{backend:?}: test precondition requires over-ceiling excess ({dev_over}) > spare + 2*row so GraphSlots, Table, and Prefix are all needed"
        );

        // `follow_cache_targets()` MUST reclaim `GraphSlots`, `Table`, and cold
        // `Prefix` (and NOT shrink `Experts`!).
        let followed = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert_eq!(
            followed,
            Followed::Holds,
            "{backend:?}: whole-resident bank must NOT shrink when GraphSlots/Table/cold Prefix cover the budget drop (followed={followed:?})"
        );
        assert_eq!(
            domain.idle_class.bytes(),
            0,
            "{backend:?}: GraphSlots must be reclaimed first before shrinking Experts"
        );
        assert!(
            table_slot.lock().unwrap().is_none(),
            "{backend:?}: Table on unified device store must be reclaimed before shrinking Experts"
        );
        assert!(
            prefix_slot.lock().unwrap().is_none(),
            "{backend:?}: cold Prefix must be reclaimed before shrinking Experts"
        );
        assert_eq!(
            crate::domain::ElasticBank::slots(crate::domain::fixtures::fake_bank(&domain)),
            4,
            "{backend:?}: live whole-resident ExpertBank must retain all 4/4 slots"
        );
        drop((table_slot, prefix_slot, table_reclaimer, prefix_reclaimer));
    }
}

/// Regression for Track 2 (Root Cause 3):
/// On a realistic 128K-context `RunStage::Resident` bank, an unhit Turn-1
/// prefix (`chance = 0.5`) must NOT outvalue live SSD-backed `Experts` or cause
/// `plan_relief()` / `reclaim_over_bank_ceiling()` to evict `Experts` to SSD.
#[test]
fn unhit_turn1_prefix_does_not_evict_live_resident_expert_bank() {
    use crate::domain::fixtures::{banked_of, fixture_with_state_block_granules, limits, misses_at, price_growth, tiny_definition};
    use crate::memory::ledger::{CacheKind, Frees, Relief, ReliefBoundary};

    for backend in bank_backends() {
        let mut def = tiny_definition();
        def.decoder.context_limit = 131_072; // 128K context
        let base = fixture_with_state_block_granules(
            def,
            limits(512, 1, false),
            crate::platform::DeviceRequest::Backend(backend),
            1,
        );
        let (mut domain, mut bindings) = banked_of(base, backend, 4, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        // Realistic Turn 1: 1 prompt group, 100 decode steps.
        domain.served.borrow_mut().prompt_groups = 1;
        domain.served.borrow_mut().decode_steps = 100;

        // Retain an unhit Turn-1 prefix (`chance = 0.5`, 4096 tokens).
        let prefix_bytes = domain.retained_entry_bytes();
        assert!(prefix_bytes > 0);
        ledger.change(|_| domain.state_slabs.settle(&ledger, (prefix_bytes, prefix_bytes, 0, 0), (0, 0, 0, 0)));
        let unhit_turn1 = super::PrefixValuation {
            entry_expected_tokens: 4096.0 * 0.5,
            min_history_chance: 0.5,
            total_history_tokens: 4096,
            min_history_path_tokens: 4096,
            entries: 1,
        };
        domain.value_cache(Some(unhit_turn1)).unwrap();

        let est = ledger.estimate();
        assert_eq!(
            est.cache_of(CacheKind::Prefix),
            prefix_bytes,
            "{backend:?}: test precondition requires retained Turn-1 Prefix cache in ledger"
        );
        assert!(
            est.prefix_yields_to_bank(),
            "{backend:?}: unhit Turn-1 prefix (chance=0.5) must yield to live 128K RunStage::Resident ExpertBank (bank_val={:?})",
            est.bank_value()
        );

        // Pit `CacheKind::Prefix` directly against `CacheKind::Bank` in
        // `plan_relief`: requesting half a prefix entry MUST evict the unhit
        // Turn-1 Prefix BEFORE touching live Resident `Bank`!
        let bank_before = est.cache_of(CacheKind::Bank);
        let need = (prefix_bytes / 2).max(1).min(row / 2);
        let plan = ledger
            .plan_relief(
                need,
                Relief::CacheExcluding(&[
                    CacheKind::Spare,
                    CacheKind::GraphSlots,
                    CacheKind::Table,
                    CacheKind::Drafter,
                    CacheKind::Vision,
                ]),
                Frees::Room,
            )
            .expect("Prefix + Bank covers relief");
        let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight));
        assert_eq!(owed.yielded, need, "{backend:?}: relief plan must yield the full requested bytes");

        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Bank),
            bank_before,
            "{backend:?}: live RunStage::Resident ExpertBank must stay untouched while unhit Turn-1 Prefix yields to relief"
        );
        assert!(
            domain.prefix_owed() >= need && ledger.estimate().cache_of(CacheKind::Prefix) == prefix_bytes - need,
            "{backend:?}: unhit Turn-1 Prefix must yield before live ExpertBank (owed={}, remaining={})",
            domain.prefix_owed(),
            ledger.estimate().cache_of(CacheKind::Prefix),
        );
    }
}

/// Regression for the `slots=511` vs `max_slots=512` split-brain on UMA:
    /// when `all_whole_published()` is `true` at `slots < max_slots`, the
    /// domain MUST treat the bank as whole-resident across
    /// `is_bank_whole_resident`, `is_partial_expert_bank`, `two_row_pricing`,
    /// `streamed_verify_prior`, and `value_cache` whole-resident defense.
    #[test]
    fn all_whole_published_below_max_slots_keeps_whole_resident_defense() {
        use crate::domain::ProgramFamily;
        use crate::domain::fixtures::{banked_of, fake_bank, fixture_with_state_block_granules, limits, misses_at, price_growth, tiny_definition};
        use crate::memory::ledger::{CacheKind, Reclaim, Value};

        let backend = seismic::BackendName::Cpu;
        let mut def = tiny_definition();
        def.decoder.context_limit = 131_072;
        let base = fixture_with_state_block_granules(
            def,
            limits(512, 1, false),
            crate::platform::DeviceRequest::Backend(backend),
            1,
        );
        // `current = 3 < ceiling = 4` (mirrors `slots=511 < max_slots=512`),
        // then mark `all_whole_published() == true`.
        let (mut domain, mut bindings) = banked_of(base, backend, 4, 3);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let total = 8 * (1u64 << 30);
        let read_with_others = |at: Instant, others: u64| {
            let alloc = ledger.estimate().allocated();
            let free = total.saturating_sub(others).saturating_sub(alloc);
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, free, NO_LAG).with_cache_reserve(row * 4),
            );
        };
        read_with_others(start + Duration::from_millis(100), 0);
        read_with_others(start + Duration::from_millis(200), 0);
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.served.borrow_mut().decode_steps = 100;

        // Before `all_whole_published`, 3/4 is partial.
        assert!(!domain.is_bank_whole_resident(domain.family.expert_bank().unwrap()));
        assert!(!domain.two_row_pricing().unwrap().unwrap().whole);

        // Once rehome publishes `all_whole_published() == true` at 3/4 slots,
        // whole-residency must hold consistently everywhere.
        fake_bank(&domain).set_all_whole(true);
        assert!(domain.is_bank_whole_resident(domain.family.expert_bank().unwrap()));
        assert!(!domain.is_partial_expert_bank());
        assert!(domain.two_row_pricing().unwrap().unwrap().whole);
        assert!(domain.streamed_verify_prior(1).unwrap().is_none());

        // Whole-resident defense must value the bank above a cold prefix.
        let prefix_slot: std::sync::Arc<std::sync::Mutex<Option<crate::memory::ledger::Cached>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let prefix_slot_r = prefix_slot.clone();
        let prefix_reclaimer = crate::memory::ledger::LocalReclaimer::new(move |_, _| {
            if let Some(entry) = prefix_slot_r.lock().unwrap().take() {
                let bytes = entry.bytes();
                drop(entry);
                Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(bytes))
            } else {
                Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
            }
        });
        let cold_prefix = ledger
            .cache(
                CacheKind::Prefix,
                row,
                Reclaim::Backed(
                    std::sync::Arc::downgrade(&prefix_reclaimer)
                        as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
                ),
            )
            .expect("cold prefix fits");
        cold_prefix.value(Value::per_byte(50.0e-9 * row as f64, std::num::NonZeroU64::new(row).unwrap()));
        *prefix_slot.lock().unwrap() = Some(cold_prefix);

        domain.value_cache(None).unwrap();
        assert!(
            ledger.estimate().prefix_yields_to_bank(),
            "all_whole_published bank at slots < max_slots must still defend against cold Prefix"
        );
    }

    /// Regression for the `yield -> grow to whole -> forced_restore -> shrink`
    /// oscillation loop:
    /// 1. Yielding the drafter on a partial bank and then reaching
    ///    `all_whole_published() == true` (which bumps `structural_regime_epoch`
    ///    while `host_tier_regime_epoch` stays unchanged) MUST NOT trigger
    ///    `forced_restore` at idle.
    /// 2. Advancing `decode_steps` past `RUNTIME_YIELD_REPROBE_BASE_STEPS` MUST
    ///    NOT open a speculative re-probe when the drafter does not fit beside
    ///    the live `Whole` bank (would smash `RunStage::Resident` back to SSD).
    /// 3. Once external headroom frees up so the drafter fits beside the `Whole`
    ///    bank, idle re-probe opens cleanly.
    /// 4. On a partial bank, an external `host_tier_regime_epoch` bump (tiered
    ///    host tier finishing warmup) DOES reset backoff and open idle re-probe.
    #[test]
    fn drafter_yield_does_not_oscillate_on_partial_to_whole_and_protects_whole_bank() {
        use super::{DrafterYieldSignal, RUNTIME_YIELD_PLAIN_STREAK, RUNTIME_YIELD_REPROBE_BASE_STEPS};
        use crate::domain::ReservationLane;
        use crate::domain::fixtures::{banked_drafted, fake_bank, loaded, misses_at, price_growth};

        let (directory, _, mut head_fixture, _) = loaded::drafted("drafter-yield-whole-no-oscillation");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 3);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.head_component.is_bound_or_idle());

        // 1. Trigger A yields the drafter at idle on the partial bank.
        domain.served.borrow_mut().decode_steps = RUNTIME_YIELD_PLAIN_STREAK;
        let sustained = DrafterYieldSignal {
            plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
            draft_streak: 0,
            draft_tps: None,
            plain_seconds: None,
        };
        assert!(domain.evaluate_drafter_yield(&mut bindings, Some(sustained), None).unwrap());
        assert!(domain.drafter_is_runtime_yielded());

        // 2. Bank reaches `all_whole_published` and bumps `structural_regime_epoch`,
        //    while `host_tier_regime_epoch` remains 0 (no separate host tier warmup).
        fake_bank(&domain).set_all_whole(true);
        fake_bank(&domain).set_structural_regime_epoch(2);
        assert!(
            domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
            "partial -> whole structural_regime_epoch bump must NOT force-restore yielded drafter"
        );
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            domain.drafter_is_runtime_yielded(),
            "idle boundary right after rehome to all_whole must keep drafter yielded"
        );

        // 3. Even after `RUNTIME_YIELD_REPROBE_BASE_STEPS`, if headroom is too
        //    tight for the drafter beside the `Whole` bank (cap == held_now),
        //    speculative idle re-probe must NOT smash `Whole` back to `Partial`.
        let drafter_bytes = domain.head_component.own_bytes().unwrap_or(0);
        if drafter_bytes > 0 {
            let held = ledger.estimate().held_now();
            ledger.read(
                ledger.sampled(start + Duration::from_millis(300)),
                Reading::device(held, 0, NO_LAG),
            );
            domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
            domain.maybe_open_drafter_reprobe_at_idle();
            assert!(
                domain.drafter_is_runtime_yielded(),
                "speculative re-probe must stay closed when restoring drafter would shrink a Whole bank"
            );

            // Once headroom opens up so the drafter fits alongside the Whole bank,
            // speculative idle re-probe opens cleanly.
            read(&ledger, start + Duration::from_millis(400));
            domain.maybe_open_drafter_reprobe_at_idle();
            assert!(
                !domain.drafter_is_runtime_yielded(),
                "speculative re-probe must open once drafter fits beside Whole bank"
            );
        }

        // 4. On a partial bank, an external `host_tier_regime_epoch` bump DOES
        //    immediately invalidate a cold-regime yield and open idle re-probe.
        fake_bank(&domain).set_all_whole(false);
        domain.bind_component(ReservationLane::Head).unwrap();
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_PLAIN_STREAK;
        assert!(domain.evaluate_drafter_yield(&mut bindings, Some(sustained), None).unwrap());
        assert!(domain.drafter_is_runtime_yielded());
        fake_bank(&domain).set_host_tier_regime_epoch(1);
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "external tiered host-tier warmup must immediately open idle re-probe on partial bank"
        );

        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Regression for GitHub Issue #704 (Part 1, `aa95f5b26`):
    /// On a partial streamed MoE bank (`slots < ceiling`, `!all_whole_published()`)
    /// with a warm host-RAM tier covering evicted VRAM slots, crossing
    /// `bank_hold_ceiling()` (`lo_slots < current` in `marginal_for`) MUST price
    /// `CacheKind::Prefix` eviction defense on the commensurate per-turn horizon
    /// (`prefix_bank_uses`) — NEVER `prior.decode_steps()` (`context_limit / 2` =
    /// `98,304` steps at 192K), which inflated partial bank valuation by ~100x
    /// and wiped deep active prefix caches. Conversely, a whole-resident bank
    /// (`all_whole_published() == true`) MUST still engage `prior.decode_steps()`
    /// whole-resident defense so cold/moderate prefixes yield before breaking
    /// `RunStage::Resident`.
    ///
    /// Uses the lightweight `banked_routed_fixture` (no large-context Cranelift
    /// JIT) so this test executes in well under 1 second.
    #[test]
    fn partial_streamed_bank_uses_per_turn_prefix_horizon_while_whole_bank_keeps_prior_defense() {
        use crate::domain::ProgramFamily;
        use crate::domain::fixtures::{banked_routed_fixture, fake_bank, misses_uniform_layers};
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

        // 192K context (`prior.decode_steps() = 98,304`), 4-layer 16-expert/layer
        // routed MoE (64 total slots): partial bank at `floor + 4` VRAM slots
        // and full warm HostTier slots (zero SSD spill on VRAM slot eviction).
        let (mut domain, mut bindings) = banked_routed_fixture(196_608, 4, 16, 4);
        let plan = domain
            .expert_bank_plan()
            .expect("banked_routed_fixture carries a real ExpertBankPlan");
        let slots = domain.family.expert_bank().unwrap().slots();
        let max_slots = plan.max_slots();
        assert!(plan.tiered(), "HostTier::Linked plan must be tiered");
        assert!(
            slots > plan.floor() && !plan.whole_at(slots),
            "slots ({slots}) must sit strictly between floor ({}) and whole ceiling ({max_slots})",
            plan.floor()
        );
        assert_eq!(domain.family.expert_bank().unwrap().host_slots(), max_slots);

        let plan_floor_charge = plan.resident_charge(plan.floor()).unwrap();
        let plan_cur_charge = plan.resident_charge(slots).unwrap();
        let plan_above_floor = plan_cur_charge.saturating_sub(plan_floor_charge);
        let plan_slot_bytes = plan_cur_charge
            .saturating_sub(plan.resident_charge(slots - 1).unwrap())
            .max(1);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        crate::domain::fixtures::count_decode(&mut domain, misses_uniform_layers(4, 16, 10));
        let costs = crate::domain::fixtures::load_costs(domain.expert_bank_plan());
        let experts = Some(crate::ExpertMeasures {
            lines: crate::assessment::Priced::Measured(std::sync::Arc::from([])),
            read: crate::assessment::Priced::Measured(crate::domain::fixtures::READ),
            pass: crate::assessment::Priced::Pending(crate::assessment::PendingPrices::standing(
                crate::assessment::PointRequest::Costs(crate::assessment::CostWalk::Required),
            )),
            tier_copy: crate::assessment::Priced::Measured(Some(crate::assessment::TierCopyCosts {
                blocks: 8,
                whole_seconds: 0.001,
                stall_share: 0.1,
                transfer: magnitude_cost_model::ReadLine::new(1e-5, 1e-10).unwrap(),
                back: magnitude_cost_model::ReadLine::new(1e-5, 1e-10).unwrap(),
                concurrent_host_byte_seconds: None,
                concurrent_dma_byte_seconds: None,
                routed_zerocopy_byte_seconds: None,
            })),
            convert: crate::assessment::Priced::Measured(None),
        });
        domain
            .measure_load(crate::LoadMeasures { costs: Ok(costs), experts }, &mut bindings)
            .unwrap();

        // Realistic per-turn decode count (`prefix_bank_uses = 100` vs
        // `prior.decode_steps() = 98,304` -> ~983x horizon gap).
        domain.served.borrow_mut().prompt_groups = 1;
        domain.served.borrow_mut().decode_steps = 100;

        // Open a discrete reserve band and size committed filler so:
        // - WITHOUT `Prefix`, `hold_room_v >= plan_above_floor` (`hi_slots == slots`),
        // - WITH `Prefix` (`2 * plan_slot_bytes`), `hold_room_0 == plan_above_floor - plan_slot_bytes`
        //   (`lo_slots == slots - 1 < current` in `marginal_for`).
        let total = 8 * (1u64 << 30);
        let read_wddm = |at: Instant| {
            let alloc = ledger.estimate().allocated();
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, total.saturating_sub(alloc), NO_LAG)
                    .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
            );
        };
        read_wddm(start + Duration::from_millis(100));
        read_wddm(start + Duration::from_millis(200));

        // Take committed filler up to `bank_free - plan_slot_bytes` (never
        // touching `CacheKind::Bank` so `slots` stays intact at `floor + 4`),
        // then size `Prefix` inside the `budget - bank_budget` reserve band so
        // `hold_room_with(0) == plan_above_floor - plan_slot_bytes`
        // (`lo_slots < current` and `hi_slots >= current` in `marginal_for`).
        let est0 = ledger.estimate();
        let filler_bytes = est0.bank_free().saturating_sub(plan_slot_bytes);
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("filler fits bank_free without touching Bank");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");
        read_wddm(start + Duration::from_millis(300));
        assert_eq!(
            domain.family.expert_bank().unwrap().slots(),
            slots,
            "filler must leave all {slots} partial bank slots intact"
        );

        // Measure the bank's per-byte value at 100 observed steps, then create
        // an active multi-turn `Prefix` worth 20x that per-turn value (far above
        // `100` steps of partial streamed savings, yet ~50x BELOW the `98,304`-step
        // `prior.decode_steps()` whole-resident defense!).
        domain.value_cache(None).unwrap();
        let pre_prefix_est = ledger.estimate();
        let per_turn_bank_spb = pre_prefix_est.bank_value().seconds_per_byte();
        assert!(
            per_turn_bank_spb > 0.0,
            "partial bank must price positive per-byte savings at 100 steps"
        );

        let prefix_bytes = pre_prefix_est
            .hold_room_with(0)
            .saturating_sub(plan_above_floor.saturating_sub(plan_slot_bytes))
            .max(plan_slot_bytes.saturating_mul(2));
        // Price `Prefix` at 20x the partial bank's per-turn (`100`-step)
        // marginal value over `prefix_bytes`: cleanly ABOVE the partial bank's
        // 100-step horizon, yet cleanly BELOW the whole-resident bank's
        // `prior.decode_steps()` (`98,304`-step) defense!
        let step_saved_full = {
            let plan_now = domain.expert_bank_plan().unwrap();
            let host_now = domain.family.expert_bank().unwrap().host_slots();
            let lo = plan_now.held_slots_runtime(plan_now.floor(), host_now);
            let hi = plan_now.held_slots_runtime(slots, host_now);
            let at_lo = domain.decode_step_seconds(&lo).unwrap().unwrap();
            let at_hi = domain.decode_step_seconds(&hi).unwrap().unwrap();
            (at_lo - at_hi).max(0.0)
        };
        assert!(step_saved_full > 0.0, "partial bank slots must save decode step time");
        let per_turn_over_prefix_spb = (step_saved_full * 100.0) / prefix_bytes as f64;
        let prefix = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix fits inside budget");
        prefix.value(Value::per_byte(
            per_turn_over_prefix_spb * 20.0 * prefix_bytes as f64,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        ));

        // 1. Partial streamed bank over `bank_hold_ceiling()` (`lo_slots < current`):
        //    must stay on per-turn `prefix_bank_uses` (100), so active `Prefix`
        //    OUTVALUES the partial bank and is NOT wiped.
        domain.value_cache(None).unwrap();
        let partial_est = ledger.estimate();
        assert!(
            partial_est.hold_room_with(0) < plan_above_floor
                && partial_est.hold_room_with(prefix_bytes) >= plan_above_floor,
            "test precondition: Prefix must push hold_room below plan_above_floor so lo_slots < current and hi_slots >= current"
        );
        assert!(
            !partial_est.prefix_yields_to_bank(),
            "Issue #704 Part 1: partial streamed bank over bank_hold_ceiling() must use per-turn prefix_bank_uses, not prior.decode_steps() (bank_val={:?})",
            partial_est.bank_value()
        );

        // 2. Whole-resident bank (`all_whole_published() == true`) in the exact
        //    same over-ceiling geometry: `defending_whole` MUST engage
        //    `prior.decode_steps()` (`98,304`), so `Prefix` yields to defend
        //    `RunStage::Resident`.
        fake_bank(&domain).set_all_whole(true);
        domain.value_cache(None).unwrap();
        let whole_est = ledger.estimate();
        assert!(
            whole_est.prefix_yields_to_bank(),
            "whole-resident bank over bank_hold_ceiling() must retain prior.decode_steps() eviction defense (bank_val={:?})",
            whole_est.bank_value()
        );

        // 3. Verify the exact >100x horizon separation between partial streamed
        //    (`prefix_bank_uses = 100`) and whole-resident (`prior.decode_steps()
        //    = 98,304`) bank defense valuations.
        assert!(
            whole_est.bank_value().seconds_per_byte()
                > partial_est.bank_value().seconds_per_byte() * 100.0,
            "whole-resident defense ({:?}) must exceed partial per-turn valuation ({:?}) by >100x at 192K context",
            whole_est.bank_value(),
            partial_est.bank_value()
        );

        drop(prefix);
        drop(filler);
    }

    /// Regression for GitHub Issue #704 (comment #7944158604):
    /// After sustained multi-turn decoding (15K+ lifetime cumulative
    /// `decode_steps` / `decode_rows` on a partial streamed MoE bank),
    /// `bank.value(...)` MUST stay on the commensurate per-turn horizon
    /// (`prefix_bank_uses = bank_uses / max(prompt_groups, requests)`), never
    /// unbounded lifetime `bank_uses`. Otherwise `plan_relief_excluding` and
    /// `reclaim_candidates` compare lifetime-inflated `Bank.entry.value`
    /// against per-entry `CacheKind::Prefix` and silently wipe active prefixes
    /// ahead of partial `Bank` even when per-turn `bank_marginal_prefix < prefix_val`.
    #[test]
    fn partial_bank_high_cumulative_decode_steps_yields_ahead_of_active_prefix_in_relief_and_reclaim() {
        use crate::domain::ProgramFamily;
        use crate::domain::fixtures::{banked_routed_fixture, misses_uniform_layers};
        use crate::memory::ledger::{CacheKind, CommittedKind, Frees, Reclaim, Relief, ReliefBoundary, Value};

        let (mut domain, mut bindings) = banked_routed_fixture(196_608, 4, 16, 4);
        let plan = domain
            .expert_bank_plan()
            .expect("banked_routed_fixture carries a real ExpertBankPlan");
        let slots = domain.family.expert_bank().unwrap().slots();
        assert!(slots > plan.floor() && !plan.whole_at(slots));

        let plan_floor_charge = plan.resident_charge(plan.floor()).unwrap();
        let plan_cur_charge = plan.resident_charge(slots).unwrap();
        let plan_above_floor = plan_cur_charge.saturating_sub(plan_floor_charge);
        let plan_slot_bytes = plan_cur_charge
            .saturating_sub(plan.resident_charge(slots - 1).unwrap())
            .max(1);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        crate::domain::fixtures::count_decode(&mut domain, misses_uniform_layers(4, 16, 10));
        let costs = crate::domain::fixtures::load_costs(domain.expert_bank_plan());
        let experts = Some(crate::ExpertMeasures {
            lines: crate::assessment::Priced::Measured(std::sync::Arc::from([])),
            read: crate::assessment::Priced::Measured(crate::domain::fixtures::READ),
            pass: crate::assessment::Priced::Pending(crate::assessment::PendingPrices::standing(
                crate::assessment::PointRequest::Costs(crate::assessment::CostWalk::Required),
            )),
            tier_copy: crate::assessment::Priced::Measured(Some(crate::assessment::TierCopyCosts {
                blocks: 8,
                whole_seconds: 0.001,
                stall_share: 0.1,
                transfer: magnitude_cost_model::ReadLine::new(1e-5, 1e-10).unwrap(),
                back: magnitude_cost_model::ReadLine::new(1e-5, 1e-10).unwrap(),
                concurrent_host_byte_seconds: None,
                concurrent_dma_byte_seconds: None,
                routed_zerocopy_byte_seconds: None,
            })),
            convert: crate::assessment::Priced::Measured(None),
        });
        domain
            .measure_load(crate::LoadMeasures { costs: Ok(costs), experts }, &mut bindings)
            .unwrap();

        let total = 8 * (1u64 << 30);
        let read_wddm = |at: Instant| {
            let alloc = ledger.estimate().allocated();
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, total.saturating_sub(alloc), NO_LAG)
                    .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
            );
        };
        read_wddm(start + Duration::from_millis(100));
        read_wddm(start + Duration::from_millis(200));

        // 1. Measure single-turn partial bank per-byte value at 500 steps/turn.
        {
            let mut s = domain.served.borrow_mut();
            s.prompt_groups = 1;
            s.requests = 1;
            s.decode_steps = 500;
            s.decode_rows = 500;
        }
        domain.value_cache(None).unwrap();
        let per_turn_bank_spb = ledger.estimate().bank_value().seconds_per_byte();
        assert!(per_turn_bank_spb > 0.0, "partial bank must have positive per-turn value");

        // 2. Simulate sustained multi-turn decoding: 30 turns (only 1 multi-place
        //    prompt_group opened; 29 short prefix-hit follow-ups counted via
        //    `requests`) totaling 15,000 lifetime decode steps (`prefix_bank_uses = 500`).
        {
            let mut s = domain.served.borrow_mut();
            s.prompt_groups = 1;
            s.requests = 30;
            s.decode_steps = 15_000;
            s.decode_rows = 15_000;
        }

        // Fill free room without crossing `bank_free` (so all partial `Bank`
        // slots stay intact) while placing an active `Prefix` inside the
        // reserve band (`lo_slots < current` in `marginal_for`) worth 5x
        // per-turn bank value (clearly ABOVE per-turn 500 steps, yet 6x BELOW
        // inflated lifetime 15,000 steps!).
        let filler_bytes = ledger.estimate().bank_free().saturating_sub(plan_slot_bytes);
        let filler = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("filler fits bank_free without touching Bank");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");
        read_wddm(start + Duration::from_millis(300));
        let pre_prefix_est = ledger.estimate();
        let prefix_bytes = pre_prefix_est
            .hold_room_with(0)
            .saturating_sub(plan_above_floor.saturating_sub(plan_slot_bytes))
            .max(plan_slot_bytes.saturating_mul(2));
        let prefix = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix fits");
        let prefix_val = Value::per_byte(
            per_turn_bank_spb * 5.0 * prefix_bytes as f64,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        );
        prefix.value(prefix_val);

        domain.value_cache(None).unwrap();
        let est = ledger.estimate();
        let bank_before = est.cache_of(CacheKind::Bank);
        assert!(
            bank_before >= plan_slot_bytes,
            "precondition: partial Bank must stay intact (bank_before={bank_before}, slot={plan_slot_bytes})"
        );
        assert!(
            !est.prefix_yields_to_bank(),
            "active Prefix worth 5x per-turn bank must not yield after 15K lifetime decode steps (bank_val={:?}, prefix_val={:?})",
            est.bank_value(),
            prefix_val,
        );
        assert!(
            est.bank_value().seconds_per_byte() <= per_turn_bank_spb * 1.01,
            "partial bank entry.value must stay on per-turn prefix_bank_uses (500), not lifetime bank_uses (15,000): got {:?} vs per-turn {:?}",
            est.bank_value(),
            per_turn_bank_spb,
        );

        // 3. `plan_relief_excluding` MUST yield partial `Bank` ahead of `Prefix`.
        let need = plan_slot_bytes.min(bank_before / 2).max(1);
        let relief_plan = ledger
            .plan_relief(
                need,
                Relief::CacheExcluding(&[
                    CacheKind::Spare,
                    CacheKind::GraphSlots,
                    CacheKind::Table,
                    CacheKind::Drafter,
                    CacheKind::Vision,
                ]),
                Frees::Room,
            )
            .expect("Bank + Prefix covers relief");
        assert!(
            !relief_plan.yields_graph_slots_or_prefix(),
            "plan_relief_excluding must yield partial Bank before active Prefix after 15K lifetime decode steps"
        );
        let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), relief_plan, ReliefBoundary::InFlight));
        assert_eq!(owed.yielded, need);
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_bytes,
            "active Prefix must remain 100% untouched by plan_relief_excluding"
        );
        assert!(
            ledger.estimate().cache_of(CacheKind::Bank) < bank_before,
            "partial Bank must absorb the relief ahead of active Prefix"
        );

        // 4. `reclaim_candidates` (via `claim_at` exceeding remaining free room)
        //    MUST also yield partial `Bank` ahead of `Prefix`.
        let est_before_claim = ledger.estimate();
        let prefix_before_claim = est_before_claim.cache_of(CacheKind::Prefix);
        let bank_before_claim = est_before_claim.cache_of(CacheKind::Bank);
        let claim_need = est_before_claim
            .free()
            .saturating_add((plan_slot_bytes / 2).min(bank_before_claim / 2).max(1));
        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, claim_need))
            .expect("claim_at reclaims partial Bank");
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_before_claim,
            "reclaim_candidates must spare active Prefix and take partial Bank first"
        );
        assert!(
            ledger.estimate().cache_of(CacheKind::Bank) < bank_before_claim,
            "partial Bank must yield to claim_at ahead of active Prefix"
        );

        drop(claim);
        drop(prefix);
        ledger.change(|_| filler.entry().freed(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable));
        drop(filler);
    }

    /// Under bank hold-ceiling pressure (`held_now > bank_hold_ceiling`) where
    /// `reclaim_over_bank_ceiling` would otherwise detach warm `IdleClass`
    /// (`CacheKind::GraphSlots`) or evict retained `CacheKind::Prefix`, a
    /// resident runtime-yieldable optional drafter MUST be yielded FIRST,
    /// leaving both `IdleClass` and `Prefix` untouched when freeing the drafter
    /// clears the deficit.
    #[test]
    fn reclaim_over_bank_ceiling_yields_optional_drafter_before_idle_class_and_prefix() {
        use crate::domain::ReservationLane;
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, Reclaim, Value};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("pressure-yield-before-idle-class-and-prefix");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 3);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        // Attach a real non-zero-byte adaptive drafter and bind it (`Bound`).
        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0, "bound drafter must hold non-zero device bytes");
        assert!(domain.drafter_is_runtime_yieldable());

        // Populate a real warm `IdleClass` (`CacheKind::GraphSlots`) with real
        // allocated device bytes AND a `Prefix` cache on the device ledger,
        // valued ABOVE `Bank` (non-yielding hot caches) so
        // `reclaim_over_bank_ceiling` spares them, shrinks elastic `Bank` to
        // `floor`, and yields the optional drafter to clear the remaining
        // over-ceiling deficit cleanly.
        let gs_bytes = (drafter_bytes / 2).max(4096);
        let prefix_bytes = (drafter_bytes / 4).max(4096);
        let gs_claim = ledger
            .change(|keeping| {
                ledger.claim_at(
                    &keeping.claims(),
                    None,
                    crate::memory::ledger::CommittedKind::GroupClass,
                    gs_bytes,
                )
            })
            .expect("gs fits");
        ledger
            .change(|_| {
                gs_claim.entry().take(
                    &gs_claim.entry().change(),
                    gs_bytes,
                    seismic::memory::Wiring::Pageable,
                )
            })
            .expect("gs allocates");
        ledger.change(|_| {
            domain
                .idle_class
                .idle(Some(std::num::NonZeroUsize::new(1).unwrap()), [gs_claim]);
        });
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        domain.idle_class.record_rebuild(1.0e12, false);
        domain.served.borrow_mut().prompt_groups = 10;
        let prefix_cache = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix cache fits");
        prefix_cache.value(Value::per_byte(
            1.0e12,
            std::num::NonZeroU64::new(1).unwrap(),
        ));
        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();
        assert_eq!(
            domain.idle_class.bytes(),
            gs_bytes,
            "precondition: IdleClass must hold non-zero allocated device GraphSlots bytes"
        );
        assert!(
            !ledger.estimate().graph_slots_yield_to_bank(),
            "precondition: hot GraphSlots must not yield to Bank"
        );
        assert!(
            !ledger.estimate().prefix_yields_to_bank(),
            "precondition: hot Prefix must not yield to Bank"
        );
        assert!(domain.idle_class.held_places().is_some());

        // Tighten device VRAM cap past BOTH elastic `CacheKind::Bank` above
        // `floor` AND half of `drafter_bytes` so after shrinking elastic `Bank`
        // to `floor`, remaining over-ceiling pressure yields the drafter
        // without touching `IdleClass` or `Prefix`.
        let held_before = ledger.estimate().held_now();
        let bank_cache = ledger.estimate().cache_of(CacheKind::Bank);
        let tight_total = held_before
            .saturating_sub(bank_cache)
            .saturating_sub((drafter_bytes / 2).max(1));
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(tight_total, 0, NO_LAG),
        );
        assert!(
            ledger.estimate().held_now() > ledger.estimate().bank_hold_ceiling(),
            "precondition: holdings must exceed bank_hold_ceiling"
        );

        let _ = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();

        assert!(
            domain.drafter_is_runtime_yielded(),
            "optional drafter must be runtime-yielded under bank hold-ceiling pressure"
        );
        assert!(
            !domain.head_component.is_bound_or_idle(),
            "yielded drafter must be parked or unloaded, not resident"
        );
        assert_eq!(
            domain.head_component.parked_bytes(),
            0,
            "pressure-yielded drafter must use ParkReason::RuntimeYield (0 reserved VRAM)"
        );
        assert_eq!(
            domain.served.borrow().idle_class_evictions,
            0,
            "IdleClass must suffer ZERO detaches when yielding the drafter covers the pressure"
        );
        assert!(
            domain.idle_class.held_places().is_some(),
            "warm IdleClass must remain intact after drafter pressure yield"
        );
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_bytes,
            "retained Prefix cache must suffer ZERO evictions when yielding the drafter covers the pressure"
        );

        drop(prefix_cache);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Under a real memory shortage at an idle boundary
    /// (`read_memory_at_boundary(Some(&mut bindings), ...)`), a resident
    /// runtime-yieldable optional drafter MUST be yielded BEFORE `IdleClass`
    /// (`CacheKind::GraphSlots`) or `CacheKind::Prefix` is evicted.
    #[test]
    fn read_memory_shortage_yields_optional_drafter_before_idle_class_and_prefix() {
        use crate::domain::ReservationLane;
        use crate::domain::fixtures::{banked_drafted, loaded};
        use crate::memory::ledger::{CacheKind, Reclaim};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("shortage-yields-drafter-before-prefix");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 3);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        crate::domain::fixtures::price_growth(
            &mut domain,
            &mut bindings,
            crate::domain::fixtures::misses_at(2, 10),
        );

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);

        let gs_bytes = (drafter_bytes / 2).max(4096);
        let prefix_bytes = (drafter_bytes / 4).max(4096);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes = gs_bytes;
        });
        let warm_op = crate::operation::Operation::Forward {
            request: crate::operation::RequestId::admitted(),
            kind: crate::operation::WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[warm_op]).unwrap();
        domain.close_group().unwrap();
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let prefix_cache = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix cache fits");
        prefix_cache.value(crate::memory::ledger::Value::NONE);
        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();

        // Trigger a `FloorShort` reading (`budget < committed`) whose deficit is
        // strictly smaller than `drafter_bytes` so yielding the drafter alone
        // resolves the shortage without touching `GraphSlots` or `Prefix`.
        let committed_now = ledger.estimate().committed();
        let short_budget = committed_now.saturating_sub(drafter_bytes / 2);
        let held_now = ledger.estimate().held_now();
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(short_budget, 0, NO_LAG),
        );
        assert!(
            ledger.shortage_would_evict_graph_slots_or_prefix(&std::collections::BTreeSet::new()),
            "precondition: FloorShort with GraphSlots/Prefix must flag shortage_would_evict_graph_slots_or_prefix (held={held_now}, committed={committed_now}, short_budget={short_budget})"
        );
        let freed = domain
            .yield_drafter_under_pressure(&mut bindings, "test shortage")
            .unwrap();
        assert!(freed >= drafter_bytes);
        assert!(domain.drafter_is_runtime_yielded());
        assert!(domain.idle_class.held_places().is_some());
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);
        assert!(
            ledger.estimate().committed() <= short_budget,
            "yielding drafter must bring committed ({}) within short_budget ({short_budget})",
            ledger.estimate().committed()
        );

        drop(prefix_cache);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// When ample VRAM headroom exists, the optional drafter MUST stay resident
    /// and active (zero false yields). After a pressure yield, idle re-probe
    /// MUST stay closed while VRAM remains tight (preventing oscillation), and
    /// open cleanly once headroom returns, allowing re-bind without leaked VRAM.
    #[test]
    fn optional_drafter_stays_resident_without_pressure_and_reprobes_only_with_headroom() {
        use super::RUNTIME_YIELD_REPROBE_BASE_STEPS;
        use crate::domain::ReservationLane;
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("pressure-yield-no-false-yield-no-oscillation");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 3);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);

        // 1. Ample headroom: `follow_cache_targets` and `read_memory_at_boundary`
        //    keep the drafter resident and bound (zero false yields).
        let _ = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        let _ = domain
            .read_memory_at_boundary(
                Some(&mut bindings),
                false,
                &std::collections::BTreeSet::new(),
            )
            .unwrap();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "ample headroom must NEVER falsely yield the optional drafter"
        );
        assert!(domain.head_component.is_bound_or_idle());

        // 2. Pressure yield frees the drafter cleanly and `provision` refuses
        //    head-requiring operations while runtime-yielded.
        let held_before = ledger.estimate().held_now();
        let freed = domain
            .yield_drafter_under_pressure(&mut bindings, "test pressure")
            .unwrap();
        assert!(freed >= drafter_bytes);
        assert!(domain.drafter_is_runtime_yielded());
        let head_op = crate::operation::Operation::Head {
            request: crate::operation::RequestId::admitted(),
            phase: crate::HeadPhase::Generation,
            tokens: vec![crate::TokenId(1)],
            conditioning: crate::FeatureRows::new(vec![0u8; 4].into(), 1).unwrap().into(),
            position: 0,
            proposals: Vec::new(),
            form: crate::DraftForm::Chained,
        };
        assert!(
            domain.provision(&mut bindings, &[head_op], None).is_err(),
            "provision must refuse Head operations while drafter is runtime-yielded"
        );

        // 3. Even past `RUNTIME_YIELD_REPROBE_BASE_STEPS`, while VRAM remains
        //    too tight to fit the drafter without pressure, idle re-probe MUST
        //    stay closed (zero oscillation).
        let held_after = ledger.estimate().held_now();
        assert!(held_after < held_before, "yielding drafter must reduce held_now");
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(held_after, 0, NO_LAG),
        );
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            domain.drafter_is_runtime_yielded(),
            "pressure-yielded drafter must NOT oscillate back while VRAM remains tight"
        );

        // 4. Once headroom opens up, idle re-probe opens cleanly and re-binding
        //    succeeds with clean VRAM accounting.
        read(&ledger, start + Duration::from_millis(400));
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "idle re-probe must open once device headroom fits drafter without pressure"
        );
        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.head_component.is_bound_or_idle());
        assert_eq!(
            ledger.estimate().shed(),
            0,
            "no leaked shed bytes after yield + restore"
        );

        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Explicitly user-pinned `DraftWidths::Fixed(_)` drafters (non-fronting)
    /// MUST NOT be runtime-yielded under memory pressure.
    #[test]
    fn fixed_draft_policy_is_not_runtime_yieldable_under_pressure() {
        use crate::domain::ReservationLane;
        use crate::domain::fixtures::{
            banked_of, fixture_over, limits, loaded, tiny_definition, tiny_manifest,
        };
        use crate::platform::DeviceRequest;

        let (directory, _, mut head_fixture, _) = loaded::drafted("fixed-drafter-preserved");
        let definition = crate::planning::fixtures::with_mtp_head(tiny_definition());
        let manifest = tiny_manifest(&definition);
        let fixed_method = crate::PlannedMethod::Mtp {
            greedy_proposals: 1,
            sampled_proposals: 1,
            widths: crate::DraftWidths::Fixed(1),
        };
        let base = fixture_over(
            definition,
            manifest,
            limits(2, 1, false),
            fixed_method,
            None,
            false,
            DeviceRequest::Backend(seismic::BackendName::Cpu),
        );
        let (mut domain, mut bindings) = banked_of(base, seismic::BackendName::Cpu, 4, 3);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();

        assert!(
            !domain.drafter_is_runtime_yieldable(),
            "explicit DraftWidths::Fixed drafter must NOT be runtime-yieldable"
        );
        let freed = domain
            .yield_drafter_under_pressure(&mut bindings, "test fixed")
            .unwrap();
        assert_eq!(
            freed, 0,
            "yield_drafter_under_pressure must be a no-op for Fixed drafters"
        );
        assert!(!domain.drafter_is_runtime_yielded());
        assert!(domain.head_component.is_bound_or_idle());

        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// When `open_group` faces memory pressure that would evict retained
    /// `CacheKind::Prefix` while an adaptive optional drafter is actively
    /// `Bound` (with resident requests open), `open_group` MUST yield the
    /// optional drafter FIRST, avoiding `Prefix` eviction and `IdleClass`
    /// detach while opening `group_class` cleanly.
    #[test]
    fn open_group_pressure_yields_bound_optional_drafter_before_idle_class_detach() {
        use crate::domain::ReservationLane;
        use crate::domain::fixtures::{banked_drafted, loaded};
        use crate::memory::ledger::{CacheKind, CommittedKind};
        use crate::operation::{Operation, RequestId, WorkKind};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("open-group-yields-bound-drafter-before-idle-class");
        // Bank at `floor` (`committed = 1`, `CacheKind::Bank == 0`) so post-bank-floor
        // pressure must yield the Bound optional drafter BEFORE evicting `Prefix`.
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 1);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        crate::domain::fixtures::price_growth(
            &mut domain,
            &mut bindings,
            crate::domain::fixtures::misses_at(2, 10),
        );

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);

        // Open a resident request so `head_component` is `Bound` (`!optional_idle()`).
        let req = RequestId::admitted();
        domain
            .install_input(
                req,
                magnitude_family_contracts::PreparedModelInput::continuation_only(),
            )
            .unwrap();
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        domain.open_state(unchained, req, None, 2).unwrap();
        assert!(
            domain.head_component.is_bound(),
            "drafter must be actively Bound while request is open"
        );

        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let prefix_bytes = (drafter_bytes / 2).max(4096);
        let prefix = ledger
            .cache(
                CacheKind::Prefix,
                prefix_bytes,
                crate::memory::ledger::Reclaim::Unbacked,
            )
            .expect("prefix fits");
        prefix.value(crate::memory::ledger::Value::NONE);
        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();
        let arena_bytes = (drafter_bytes / 2).max(4096);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes = arena_bytes;
        });

        // Tighten device budget so `free + releasable_spare < arena_bytes` while
        // `free + drafter_bytes >= arena_bytes` (with valued `Bank` > `Prefix`
        // so `Prefix` would be evicted first without yielding the drafter, even
        // when un-reclaimable `bank_spare` sits in `Holding::Pool(Records)`).
        let held_now = ledger.estimate().held_now();
        let tight_budget = held_now.saturating_add(drafter_bytes / 8);
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(tight_budget, 0, NO_LAG),
        );
        assert!(
            ledger.claim_would_evict_graph_slots_or_prefix(
                CommittedKind::GroupClass,
                arena_bytes,
                true,
                false,
            )
            .is_some(),
            "precondition: GroupClass claim would evict Prefix without drafter yield"
        );

        // Opening a non-primed prefill group (> VERIFY_ROWS so prefill arena is
        // required) yields the Bound drafter FIRST, preserves Prefix with ZERO
        // evictions, and opens `group_class` cleanly.
        let op = Operation::Forward {
            request: req,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[op]).unwrap();
        assert!(
            domain.drafter_is_runtime_yielded(),
            "open_group must yield Bound optional drafter BEFORE evicting Prefix"
        );
        assert!(
            domain.group_class.is_some(),
            "open_group must succeed cleanly after drafter yield"
        );
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_bytes,
            "Prefix cache must suffer ZERO evictions when drafter yield provides the room"
        );
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);

        domain.close_group().unwrap();
        domain.close(req).unwrap();
        drop(prefix);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Regression for GitHub Issue #789:
    /// 1. Pressure yield (`reclaim_over_bank_ceiling("bank hold ceiling")`) parks
    ///    the adaptive drafter (`ParkReason::RuntimeYield`, 0 VRAM reserve) on a
    ///    partial expert bank.
    /// 2. `follow_cache_targets()` grows the elastic partial bank into the freed
    ///    headroom right up to `bank_hold_ceiling`.
    /// 3. At an idle boundary past `next_reprobe_at_steps`,
    ///    `maybe_open_drafter_reprobe_at_idle()` credits reclaimable elastic
    ///    bank slots above `floor`, opens re-probe, and records
    ///    `restore_bank_reclaim_bytes`.
    /// 4. Restoring the drafter via `bind_component(ReservationLane::Head)`
    ///    reclaims `Bank` first BEFORE `claim_growth` so warm `IdleClass`
    ///    (`GraphSlots`) and `Prefix` suffer ZERO evictions (even when `Bank`
    ///    outvalues both), `held_now` stays `<= bank_hold_ceiling`, and the next
    ///    `follow_cache_targets()` does NOT immediately re-trip
    ///    `reclaim_over_bank_ceiling("bank hold ceiling")`.
    /// 5. Non-pressure Trigger A `ParkReason::RuntimeYield` restore on a partial
    ///    bank follows the same bank-first restore path without evicting
    ///    `GraphSlots` / `Prefix` or re-tripping `reclaim_over_bank_ceiling`.
    #[test]
    fn pressure_yielded_drafter_restores_on_partial_bank_growth_without_evicting_protected_caches() {
        use super::{DrafterYieldSignal, RUNTIME_YIELD_PLAIN_STREAK, RUNTIME_YIELD_REPROBE_BASE_STEPS};
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("issue-789-partial-bank-pressure-restore");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 8, 3);
        let row = bank_row(&domain);
        let unified_ledgers = domain.resources.ledgers().clone();
        let ledger = unified_ledgers.device().clone();
        let (split_ledgers, host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.set_test_ledgers(split_ledgers.clone());

        domain.bind_component(ReservationLane::Head).unwrap();
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0, "bound drafter must hold non-zero device bytes");
        assert!(domain.drafter_is_runtime_yieldable());

        // Populate warm `IdleClass` (`GraphSlots`) and retained `Prefix` worth
        // strictly less than `CacheKind::Bank`.
        let gs_bytes = (drafter_bytes / 2).max(4096);
        let prefix_bytes = (drafter_bytes / 4).max(4096);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes = gs_bytes;
        });
        let warm_op = crate::operation::Operation::Forward {
            request: crate::operation::RequestId::admitted(),
            kind: crate::operation::WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[warm_op]).unwrap();
        domain.close_group().unwrap();
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let prefix_cache = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix cache fits");
        prefix_cache.value(Value::NONE);
        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();
        assert!(ledger.estimate().graph_slots_yield_to_bank());
        assert!(ledger.estimate().prefix_yields_to_bank());
        assert!(domain.idle_class.held_places().is_some());

        let fill_to_leave_below_ceiling = |keep_below_ceiling: u64| {
            let est = ledger.estimate();
            let ceiling = est.bank_hold_ceiling();
            let limit = est.cap().map_or(ceiling, |cap| ceiling.min(cap));
            let room = limit.saturating_sub(est.held_now());
            let take = room.saturating_sub(keep_below_ceiling);
            assert!(
                take > 0,
                "fixture must have headroom to shape ceiling (room={room}, keep={keep_below_ceiling})"
            );
            ledger
                .change(|keeping| {
                    ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, take)
                })
                .expect("filler claim fits")
        };

        let start = Instant::now();
        // 1. Pressure yield parks the drafter in host RAM
        //    (`ParkReason::RuntimeYield`, 0 VRAM reserve) while sparing
        //    `IdleClass` and `Prefix`.
        let freed = domain
            .yield_drafter_under_pressure(&mut bindings, "test bank hold ceiling")
            .unwrap();
        assert!(freed >= drafter_bytes);
        let _ = start;
        assert!(domain.drafter_is_runtime_yielded());
        assert!(domain.drafter_yield.is_pressure_yielded());
        assert!(
            domain.head_component.is_parked(),
            "discrete split-host pressure yield must park drafter to host RAM"
        );
        assert_eq!(domain.head_component.parked_bytes(), 0);
        assert!(host_ledger.estimate().committed() > 0);
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert!(domain.idle_class.held_places().is_some());
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

        // 2. Release transient pressure (advancing `TestClock` past the
        //    tight reading so `StillHost` folds its full grant) and allow the
        //    elastic partial bank to grow into the freed headroom (`3 -> 5`
        //    slots, still partial `< 8`), then pin `held_now` right at
        //    `bank_hold_ceiling` (`0` free room) using a committed filler so
        //    `settled_read_after` inside `bind_component` sees zero free room.
        crate::domain::fixtures::clock(&domain).set(60_000_000_000);
        domain
            .memory
            .borrow()
            .settled_read_after(domain.resources.ledgers(), true);
        let growth_filler = fill_to_leave_below_ceiling(2 * row);
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
            "partial bank must grow into freed headroom"
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        let slots_after_growth = domain.family.expert_bank().unwrap().slots();
        assert_eq!(slots_after_growth, 5, "bank grew 3 -> 5 slots (still partial)");
        drop(growth_filler);

        let pinned_at_ceiling = fill_to_leave_below_ceiling(0);
        domain.value_cache(None).unwrap();
        assert_eq!(
            ledger.estimate().held_now(),
            ledger.estimate().bank_hold_ceiling(),
            "precondition: held_now pinned right at bank_hold_ceiling after bank growth"
        );
        assert!(ledger.estimate().graph_slots_yield_to_bank());
        assert!(ledger.estimate().prefix_yields_to_bank());

        // 3. Before `next_reprobe_at_steps`, re-probe stays closed. Once past
        //    `next_reprobe_at_steps`, idle boundary credits elastic bank growth,
        //    opens re-probe, and records `restore_bank_reclaim_bytes`.
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            domain.drafter_is_runtime_yielded(),
            "re-probe must stay closed before next_reprobe_at_steps"
        );
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "idle boundary past next_reprobe_at_steps must reopen re-probe when partial bank grew into drafter footprint"
        );
        assert!(
            domain.drafter_yield.restore_bank_reclaim_bytes() >= drafter_bytes,
            "restore_bank_reclaim_bytes ({}) must cover drafter_bytes ({drafter_bytes})",
            domain.drafter_yield.restore_bank_reclaim_bytes()
        );

        // 4. Restoring the parked drafter shrinks `Bank` BEFORE `claim_growth`
        //    so warm `IdleClass` (`GraphSlots`) and `Prefix` suffer ZERO
        //    evictions, and `held_now <= bank_hold_ceiling`.
        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.family.head_is_bound());
        assert!(!domain.head_component.is_parked());
        assert_eq!(host_ledger.estimate().committed(), 0);
        let slots_after_restore = domain.family.expert_bank().unwrap().slots();
        assert!(
            slots_after_restore < slots_after_growth,
            "restoring drafter must shrink partial bank ({slots_after_growth} -> {slots_after_restore})"
        );
        assert_eq!(
            domain.served.borrow().idle_class_evictions,
            0,
            "IdleClass must suffer ZERO evictions when restoring drafter into bank growth"
        );
        assert!(domain.idle_class.held_places().is_some());
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_bytes,
            "retained Prefix must suffer ZERO evictions when restoring drafter into bank growth"
        );
        assert_eq!(
            domain.drafter_yield.restore_bank_reclaim_bytes(),
            0,
            "restore_bank_reclaim_bytes must be cleared once head is bound"
        );
        assert!(
            ledger.estimate().held_now() <= ledger.estimate().bank_hold_ceiling(),
            "held_now ({}) must land at or below bank_hold_ceiling ({})",
            ledger.estimate().held_now(),
            ledger.estimate().bank_hold_ceiling()
        );

        // 5. Immediate next flight boundary MUST NOT re-trip
        //    `reclaim_over_bank_ceiling("bank hold ceiling")`.
        let _ = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "next flight boundary after restore must NOT immediately re-yield drafter"
        );
        assert!(domain.head_component.is_bound_or_idle());
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

        // 6. Non-pressure Trigger A `ParkReason::RuntimeYield` restore on a
        //    partial bank also reclaims bank growth first without evicting
        //    `IdleClass` / `Prefix` or re-tripping `reclaim_over_bank_ceiling`.
        drop(pinned_at_ceiling);
        let slots_before_trigger_a = domain.family.expert_bank().unwrap().slots();
        domain.served.borrow_mut().decode_steps = domain
            .drafter_yield
            .reprobe_opened_at_steps()
            .saturating_add(RUNTIME_YIELD_PLAIN_STREAK);
        let sustained = DrafterYieldSignal {
            plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
            draft_streak: 0,
            draft_tps: None,
            plain_seconds: None,
        };
        assert!(
            domain
                .evaluate_drafter_yield(&mut bindings, Some(sustained), None)
                .unwrap(),
            "Trigger A must yield drafter at idle on sustained plain decode"
        );
        assert!(domain.drafter_is_runtime_yielded());
        assert!(!domain.drafter_yield.is_pressure_yielded());
        assert!(domain.head_component.is_parked());
        let _ = slots_before_trigger_a;

        let growth_filler_2 = fill_to_leave_below_ceiling(2 * row);
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        let slots_after_trigger_a_growth = domain.family.expert_bank().unwrap().slots();
        assert_eq!(slots_after_trigger_a_growth, slots_before_trigger_a + 2);
        drop(growth_filler_2);

        let pinned_at_ceiling_2 = fill_to_leave_below_ceiling(0);
        domain.value_cache(None).unwrap();
        domain.served.borrow_mut().decode_steps =
            domain.drafter_yield.next_reprobe_at_steps().unwrap();
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(!domain.drafter_is_runtime_yielded());
        assert!(domain.drafter_yield.restore_bank_reclaim_bytes() >= drafter_bytes);

        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.family.head_is_bound());
        assert!(
            domain.family.expert_bank().unwrap().slots() < slots_after_trigger_a_growth,
            "non-pressure RuntimeYield restore must also shrink partial bank first"
        );
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert!(domain.idle_class.held_places().is_some());
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);
        assert_eq!(domain.drafter_yield.restore_bank_reclaim_bytes(), 0);
        let _ = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(!domain.drafter_is_runtime_yielded());

        drop(pinned_at_ceiling_2);
        drop(prefix_cache);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Negative cases for #789 (zero oscillation):
    /// 1. When KV / `Prefix` / `GraphSlots` (not `Bank`) occupy the freed room,
    ///    `elastic_bank_growth_since_yield` is `0` and
    ///    `drafter_fits_without_pressure()` stays `false`.
    /// 2. Even when `Bank` grows partially, if remaining non-bank pressure
    ///    exceeds the credited bank growth (e.g. `held_now > limit` or deficit
    ///    exceeds `bank_growth_releasable`), `drafter_fits_without_pressure()`
    ///    stays `false` and idle re-probe remains closed.
    #[test]
    fn pressure_yielded_drafter_stays_closed_when_non_bank_pressure_grew() {
        use super::RUNTIME_YIELD_REPROBE_BASE_STEPS;
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("issue-789-negative-non-bank-pressure");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 8, 3);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);

        let freed = domain
            .yield_drafter_under_pressure(&mut bindings, "test non-bank pressure")
            .unwrap();
        assert!(freed >= drafter_bytes);
        assert!(domain.drafter_yield.is_pressure_yielded());

        // Case 1: `Prefix` + committed KV fill the freed room while `Bank` stays
        // at 3 slots -> `elastic_bank_growth_since_yield == 0` -> stays yielded.
        let prefix = ledger
            .cache(CacheKind::Prefix, drafter_bytes, Reclaim::Unbacked)
            .expect("prefix fits");
        prefix.value(Value::NONE);
        let kv_growth = ledger
            .change(|keeping| {
                ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, drafter_bytes)
            })
            .expect("kv fits");
        let held_now = ledger.estimate().held_now();
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(held_now, 0, NO_LAG),
        );
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
        assert!(!domain.drafter_fits_without_pressure());
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            domain.drafter_is_runtime_yielded(),
            "must stay yielded when standing non-bank pressure (Prefix/KV) exceeds limit"
        );

        // Case 2: Bank grows 3 -> 4 slots, AND non-bank pressure ALSO grew so
        // `held_now` exceeds `bank_hold_ceiling` (remaining deficit exceeds
        // credited bank growth clamped to `drafter_bytes`) -> MUST stay closed.
        read(&ledger, start + Duration::from_millis(400));
        let ceiling_room = ledger
            .estimate()
            .bank_hold_ceiling()
            .saturating_sub(ledger.estimate().held_now());
        let cap_filler = ledger
            .change(|keeping| {
                ledger.claim_at(
                    &keeping.claims(),
                    None,
                    CommittedKind::Scratch,
                    ceiling_room.saturating_sub(row),
                )
            })
            .expect("filler fits");
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        assert_eq!(domain.family.expert_bank().unwrap().slots(), 4);
        drop(cap_filler);

        let held_after_bank_grow = ledger.estimate().held_now();
        // Tighten ceiling below `held_after_bank_grow` by `drafter_bytes / 2`
        // so even crediting full `drafter_bytes` of bank growth leaves a
        // standing non-bank deficit (`held_now - drafter_bytes + drafter_bytes > limit`).
        ledger.read(
            ledger.sampled(start + Duration::from_millis(500)),
            Reading::device(
                held_after_bank_grow.saturating_sub((drafter_bytes / 2).max(1)),
                0,
                NO_LAG,
            ),
        );
        assert!(
            domain.reclaimable_elastic_bank_bytes(domain.drafter_restore_bytes(), true) > 0,
            "precondition: elastic bank above floor is non-zero"
        );
        assert!(
            !domain.drafter_fits_without_pressure(),
            "remaining non-bank deficit exceeding bank growth must keep drafter_fits_without_pressure false"
        );
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            domain.drafter_is_runtime_yielded(),
            "partial bank growth with standing non-bank deficit must NEVER oscillate"
        );

        drop(kv_growth);
        drop(prefix);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Empirical Trigger A/B yields (`pressure_yielded == false`) protect a
    /// `Whole` expert bank (`slots == ceiling` or `all_whole_published()`) from
    /// being smashed back to `Partial` when restoring the drafter does not fit
    /// beside `Whole`, whereas `pressure_yielded == true` credits reclaimable
    /// elastic `CacheKind::Bank` slots above `floor` so temporary pressure
    /// never permanently locks out a drafter.
    #[test]
    fn pressure_yielded_drafter_never_credits_whole_bank_growth() {
        use super::{DrafterYieldSignal, RUNTIME_YIELD_PLAIN_STREAK, RUNTIME_YIELD_REPROBE_BASE_STEPS};
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, fake_bank, loaded, misses_at, price_growth};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("issue-789-whole-bank-protected");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 3);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);

        // Empirical Trigger A yield (`pressure_yielded == false`) at idle.
        domain.served.borrow_mut().decode_steps = RUNTIME_YIELD_PLAIN_STREAK;
        let sustained = DrafterYieldSignal {
            plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
            draft_streak: 0,
            draft_tps: None,
            plain_seconds: None,
        };
        assert!(
            domain
                .evaluate_drafter_yield(&mut bindings, Some(sustained), None)
                .unwrap()
        );
        assert!(domain.drafter_is_runtime_yielded());
        assert!(!domain.drafter_yield.is_pressure_yielded());

        // Grow bank 3 -> 4 (reaches `ceiling == 4`, unlocking `Whole`!).
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        assert_eq!(domain.family.expert_bank().unwrap().slots(), 4);
        assert!(domain.is_bank_whole_resident(domain.family.expert_bank().unwrap()));

        // Pin cap at `held_now`: for non-pressure empirical yield, `Whole` bank
        // credits `0` (`allow_whole = false`) and idle re-probe MUST stay closed.
        let held_whole = ledger.estimate().held_now();
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(held_whole, 0, NO_LAG),
        );
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
        assert_eq!(
            domain.reclaimable_elastic_bank_bytes(domain.drafter_restore_bytes(), false),
            0,
            "non-pressure Whole bank guard must credit 0 elastic bank reclaim"
        );
        assert!(!domain.drafter_fits_beside_whole_bank());
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            domain.drafter_is_runtime_yielded(),
            "empirical Trigger A/B idle re-probe must stay closed when bank unlocked Whole without extra headroom"
        );

        // Also verify `all_whole_published` protection explicitly and that
        // `reclaim_bank_growth_for_drafter_restore` never shrinks a `Whole` bank
        // when `allows_whole_bank == false`.
        fake_bank(&domain).set_all_whole(true);
        domain.drafter_yield.set_reprobing_for_test(drafter_bytes, false);
        domain.reclaim_bank_growth_for_drafter_restore(drafter_bytes);
        assert_eq!(
            domain.family.expert_bank().unwrap().slots(),
            4,
            "reclaim_bank_growth_for_drafter_restore must NEVER shrink a Whole bank when allows_whole_bank is false"
        );
        assert_eq!(domain.drafter_yield.restore_bank_reclaim_bytes(), 0);

        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Bank shrink-then-regrow baseline and `HostTier` regime epoch advance:
    /// 1. Yield at `slots = 4` -> bank shrinks to `2` -> regrows to `4`:
    ///    `current_slots <= slots_at_yield` while non-bank pressure stands stays closed.
    /// 2. Bank regrows past `4` to `6`: credits growth above `4` (not above `2`)
    ///    and reopens re-probe cleanly.
    /// 3. `HostTier` regime epoch advance resets `backoff = 0` and
    ///    `next_reprobe_at_steps = decode_steps`: stays closed under standing
    ///    non-bank pressure, and immediately opens re-probe (before
    ///    `RUNTIME_YIELD_REPROBE_BASE_STEPS`) once partial bank growth covers
    ///    the drafter footprint.
    #[test]
    fn pressure_yielded_drafter_bank_shrink_regrow_and_host_tier_epoch_advance() {
        use super::RUNTIME_YIELD_REPROBE_BASE_STEPS;
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, fake_bank, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, CommittedKind};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("issue-789-shrink-regrow-and-host-tier-epoch");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 8, 4);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);

        // 1. Pressure yield at `slots = 4`.
        domain
            .yield_drafter_under_pressure(&mut bindings, "test shrink-regrow")
            .unwrap();
        assert!(domain.drafter_yield.is_pressure_yielded());

        // Shrink bank `4 -> 2` synchronously via ledger reclaim, then regrow
        // back to `4` (same slot count as when yielded).
        let reclaimed = ledger.reclaim_kinds(
            2 * row,
            crate::memory::ledger::ReliefBoundary::Idle,
            |ck| ck == CacheKind::Bank,
        );
        assert!(reclaimed >= 2 * row);
        assert_eq!(domain.family.expert_bank().unwrap().slots(), 2);

        let room_for_4 = ledger
            .estimate()
            .bank_hold_ceiling()
            .saturating_sub(ledger.estimate().held_now())
            .saturating_sub(2 * row);
        let filler_4 = ledger
            .change(|keeping| {
                ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, room_for_4)
            })
            .expect("filler fits");
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        assert_eq!(domain.family.expert_bank().unwrap().slots(), 4);
        drop(filler_4);

        // Under standing non-bank pressure (`held_now > bank_hold_ceiling`),
        // `drafter_fits_without_pressure` MUST stay `false` even with elastic
        // bank slots above floor (zero oscillation).
        let held_at_4 = ledger.estimate().held_now();
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(
                held_at_4.saturating_sub((drafter_bytes / 2).max(1)),
                0,
                NO_LAG,
            ),
        );
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
        assert!(!domain.drafter_fits_without_pressure());
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(domain.drafter_is_runtime_yielded());

        // 2. HostTier epoch advance while non-bank pressure still stands:
        //    resets `backoff = 0` and `next_reprobe_at_steps = decode_steps`,
        //    but keeps re-probe closed until headroom/bank-growth returns.
        domain.drafter_yield.backoff = 3;
        let step_before_epoch = domain.served.borrow().decode_steps;
        domain
            .drafter_yield
            .set_next_reprobe_at_steps_for_test(step_before_epoch + 1000);
        fake_bank(&domain).set_host_tier_regime_epoch(1);
        domain.maybe_open_drafter_reprobe_at_idle();
        assert_eq!(domain.drafter_yield.backoff, 0, "HostTier epoch advance must reset backoff");
        assert_eq!(
            domain.drafter_yield.next_reprobe_at_steps(),
            Some(step_before_epoch),
            "HostTier epoch advance must arm immediate next_reprobe_at_steps"
        );
        assert!(
            domain.drafter_is_runtime_yielded(),
            "HostTier epoch advance must not open re-probe while non-bank pressure stands"
        );

        // 3. Now bank grows (`4 -> 6`, still partial)
        //    and cap pins at `held_now`. Even with `next_reprobe_at_steps` far
        //    in the future, a new `HostTier` epoch advance immediately opens
        //    re-probe with `restore_bank_reclaim_bytes > 0`!
        read(&ledger, start + Duration::from_millis(400));
        let room_for_6 = ledger
            .estimate()
            .bank_hold_ceiling()
            .saturating_sub(ledger.estimate().held_now())
            .saturating_sub(2 * row);
        let filler_6 = ledger
            .change(|keeping| {
                ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, room_for_6)
            })
            .expect("filler fits");
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        assert_eq!(domain.family.expert_bank().unwrap().slots(), 6);
        drop(filler_6);

        let held_at_6 = ledger.estimate().held_now();
        ledger.read(
            ledger.sampled(start + Duration::from_millis(500)),
            Reading::device(held_at_6, 0, NO_LAG),
        );
        domain.drafter_yield.backoff = 2;
        let armed = domain.served.borrow().decode_steps + RUNTIME_YIELD_REPROBE_BASE_STEPS * 4;
        domain.drafter_yield.set_next_reprobe_at_steps_for_test(armed);
        assert!(
            domain.reclaimable_elastic_bank_bytes(domain.drafter_restore_bytes(), true)
                >= drafter_bytes
        );
        fake_bank(&domain).set_host_tier_regime_epoch(2);
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "HostTier epoch advance + partial bank growth must immediately open idle re-probe"
        );
        assert_eq!(
            domain.drafter_yield.backoff, 1,
            "backoff resets to 0 on HostTier epoch advance then increments to 1 on speculative reprobe"
        );
        assert!(domain.drafter_yield.restore_bank_reclaim_bytes() >= drafter_bytes);

        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Regression test for live 12 GB `#789` Run 1 gap:
    /// When a banked model has `prefill_idle_class_bytes > 0` while idle
    /// short turns hold a smaller `IdleClass` (`extra_prefill_reserve() > 0`),
    /// an elastic partial bank on a discrete GPU expands right up to
    /// `bank_hold_ceiling` — absorbing BOTH the yielded drafter footprint AND
    /// the unallocated `extra_prefill_reserve()` headroom.
    ///
    /// Verify:
    /// 1. `drafter_fits_without_pressure()` credits elastic bank bytes up to
    ///    `drafter_bytes + extra_prefill_reserve()` and returns `true`.
    /// 2. `maybe_open_drafter_reprobe_at_idle()` opens re-probe with
    ///    `restore_bank_reclaim_bytes >= drafter_bytes + extra_prefill_reserve()`.
    /// 3. Restoring the parked drafter via `bind_component(ReservationLane::Head)`
    ///    reclaims `Bank` first so `held_now <= limit - extra_prefill_reserve()`,
    ///    `IdleClass` and `Prefix` suffer ZERO evictions, and the immediate next
    ///    flight boundary does not re-yield the drafter.
    #[test]
    fn pressure_yielded_drafter_restores_with_extra_prefill_reserve_when_partial_bank_fills_ceiling() {
        use super::RUNTIME_YIELD_REPROBE_BASE_STEPS;
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{
            banked_routed_drafted_fixture, loaded, misses_uniform_layers, price_growth,
        };
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("issue-789-extra-prefill-reserve-restore");
        let (mut domain, mut bindings) = banked_routed_drafted_fixture(8192, 4, 16, 4);
        let row = bank_row(&domain);
        let unified_ledgers = domain.resources.ledgers().clone();
        let ledger = unified_ledgers.device().clone();
        let (split_ledgers, host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.set_test_ledgers(split_ledgers);

        domain.bind_component(ReservationLane::Head).unwrap();
        price_growth(&mut domain, &mut bindings, misses_uniform_layers(4, 16, 10));
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);
        assert!(domain.drafter_is_runtime_yieldable());

        // Warm small `IdleClass` + retained `Prefix`, and configure a larger
        // planned `prefill_idle_class_bytes` so `extra_prefill_reserve() > 0`.
        let gs_bytes = (drafter_bytes / 2).max(4096);
        let prefix_bytes = (drafter_bytes / 4).max(4096);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes = gs_bytes;
        });
        let warm_op = crate::operation::Operation::Forward {
            request: crate::operation::RequestId::admitted(),
            kind: crate::operation::WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[warm_op]).unwrap();
        domain.close_group().unwrap();
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let prefix_cache = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix cache fits");
        prefix_cache.value(Value::NONE);

        let extra_prefill_target = drafter_bytes.saturating_mul(2);
        let held_idle = domain.idle_class.bytes();
        domain.set_test_prefill_idle_class_bytes(held_idle.saturating_add(extra_prefill_target));
        assert_eq!(domain.extra_prefill_reserve(), extra_prefill_target);

        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();
        assert!(ledger.estimate().graph_slots_yield_to_bank());
        assert!(ledger.estimate().prefix_yields_to_bank());

        let fill_to_leave_below_ceiling = |keep_below_ceiling: u64| {
            let est = ledger.estimate();
            let ceiling = est.bank_hold_ceiling();
            let limit = est.cap().map_or(ceiling, |cap| ceiling.min(cap));
            let room = limit.saturating_sub(est.held_now());
            let take = room.saturating_sub(keep_below_ceiling);
            assert!(
                take > 0,
                "fixture must have headroom to shape ceiling (room={room}, keep={keep_below_ceiling})"
            );
            ledger
                .change(|keeping| {
                    ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, take)
                })
                .expect("filler claim fits")
        };

        let start = Instant::now();
        let slots_at_yield = domain.family.expert_bank().unwrap().slots();
        let freed = domain
            .yield_drafter_under_pressure(&mut bindings, "test extra prefill reserve")
            .unwrap();
        assert!(freed >= drafter_bytes);
        let _ = start;
        assert!(domain.drafter_is_runtime_yielded());
        assert!(domain.drafter_yield.is_pressure_yielded());
        assert!(domain.head_component.is_parked());
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

        // Clear pressure and grow partial bank strictly past `slots_at_yield`,
        // then pin `held_now` right at `bank_hold_ceiling` (0 free room).
        crate::domain::fixtures::clock(&domain).set(60_000_000_000);
        domain
            .memory
            .borrow()
            .settled_read_after(domain.resources.ledgers(), true);
        let growth_slots = 4u64;
        let growth_filler = fill_to_leave_below_ceiling(growth_slots * row);
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        let slots_after_growth = domain.family.expert_bank().unwrap().slots();
        assert!(
            slots_after_growth > slots_at_yield
                && !domain.is_bank_whole_resident(domain.family.expert_bank().unwrap()),
            "bank must grow strictly past yielded_bank_slots ({slots_at_yield}) while remaining partial (got {slots_after_growth})"
        );
        drop(growth_filler);

        let pinned_at_ceiling = fill_to_leave_below_ceiling(0);
        domain.value_cache(None).unwrap();
        assert_eq!(
            ledger.estimate().held_now(),
            ledger.estimate().bank_hold_ceiling(),
            "precondition: partial bank absorbed headroom right up to bank_hold_ceiling"
        );

        let extra_prefill = domain.extra_prefill_reserve();
        assert_eq!(extra_prefill, extra_prefill_target);
        assert!(
            domain.drafter_fits_without_pressure(),
            "elastic partial-bank growth must satisfy drafter_fits_without_pressure even when extra_prefill_reserve ({extra_prefill}) > 0"
        );

        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "idle boundary must open re-probe when partial bank absorbed drafter + extra_prefill_reserve"
        );
        let expected_reclaim = drafter_bytes.saturating_add(extra_prefill);
        assert!(
            domain.drafter_yield.restore_bank_reclaim_bytes() >= expected_reclaim,
            "restore_bank_reclaim_bytes ({}) must cover drafter_bytes + extra_prefill_reserve ({expected_reclaim})",
            domain.drafter_yield.restore_bank_reclaim_bytes()
        );

        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.family.head_is_bound());
        assert!(!domain.head_component.is_parked());
        assert_eq!(host_ledger.estimate().committed(), 0);
        assert!(
            domain.family.expert_bank().unwrap().slots() < slots_after_growth,
            "restore must shrink partial bank first"
        );
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert!(domain.idle_class.held_places().is_some());
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);
        assert_eq!(domain.drafter_yield.restore_bank_reclaim_bytes(), 0);
        let est_after = ledger.estimate();
        let limit_after = est_after
            .cap()
            .map_or(est_after.bank_hold_ceiling(), |cap| est_after.bank_hold_ceiling().min(cap));
        assert!(
            est_after.held_now() <= limit_after.saturating_sub(domain.extra_prefill_reserve()),
            "held_now ({}) must land at or below limit - extra_prefill_reserve ({})",
            est_after.held_now(),
            limit_after.saturating_sub(domain.extra_prefill_reserve()),
        );

        let _ = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(!domain.drafter_is_runtime_yielded());
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

        drop(pinned_at_ceiling);
        drop(prefix_cache);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Regression test for live 12 GB `#789` Run 3 gap:
    /// When pressure yield occurred during a transient spike with
    /// `held_before > bank_hold_ceiling`, post-yield partial-bank growth back
    /// up to `bank_hold_ceiling` can be strictly smaller than
    /// `drafter_bytes + extra_prefill_reserve()` (`current_slots > yielded_bank_slots`
    /// by only a small delta), while the partial bank still holds ample elastic
    /// slots above `plan.floor()`.
    ///
    /// Verify:
    /// 1. Under standing non-bank pressure (`held_now > limit`), even with
    ///    `extra_prefill_reserve() > 0` and ample elastic slots above `floor`,
    ///    `drafter_fits_without_pressure()` stays `false` (zero oscillation).
    /// 2. Once pressure clears (`held_now <= limit`) and the bank grew modestly
    ///    past `yielded_bank_slots` (`growth < drafter_bytes + extra_prefill_reserve`),
    ///    crediting elastic slots above `floor` up to
    ///    `drafter_bytes + extra_prefill_reserve()` lets `maybe_open_drafter_reprobe_at_idle()`
    ///    open and `bind_component(ReservationLane::Head)` restore cleanly without
    ///    evicting `IdleClass` or `Prefix`.
    #[test]
    fn pressure_yielded_drafter_restores_after_over_ceiling_yield_with_modest_bank_growth_above_floor() {
        use super::RUNTIME_YIELD_REPROBE_BASE_STEPS;
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{
            banked_routed_drafted_fixture, loaded, misses_uniform_layers, price_growth,
        };
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("issue-789-over-ceiling-modest-growth-restore");
        // Start with 8 elastic slots above `floor` (out of 32 max) so bank
        // holds ample reclaimable slots above `floor` even after modest
        // post-yield growth.
        let (mut domain, mut bindings) = banked_routed_drafted_fixture(8192, 4, 32, 8);
        let row = bank_row(&domain);
        let unified_ledgers = domain.resources.ledgers().clone();
        let ledger = unified_ledgers.device().clone();
        let (split_ledgers, host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.set_test_ledgers(split_ledgers);

        domain.bind_component(ReservationLane::Head).unwrap();
        price_growth(&mut domain, &mut bindings, misses_uniform_layers(4, 32, 10));
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);

        let gs_bytes = (drafter_bytes / 2).max(4096);
        let prefix_bytes = (drafter_bytes / 4).max(4096);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes = gs_bytes;
        });
        let warm_op = crate::operation::Operation::Forward {
            request: crate::operation::RequestId::admitted(),
            kind: crate::operation::WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[warm_op]).unwrap();
        domain.close_group().unwrap();
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let prefix_cache = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix cache fits");
        prefix_cache.value(Value::NONE);

        // Configure `extra_prefill_reserve` so `+1` slot of growth is strictly
        // smaller than `drafter_bytes + extra_prefill_reserve`, while the full
        // elastic band above `floor` easily covers it.
        let slots_at_yield = domain.family.expert_bank().unwrap().slots();
        let (plan_floor, plan_one_slot, plan_above_floor) = {
            let plan = domain.expert_bank_plan().unwrap();
            let floor = plan.floor();
            let one = plan
                .resident_charge(slots_at_yield + 1)
                .unwrap()
                .saturating_sub(plan.resident_charge(slots_at_yield).unwrap());
            let above = plan
                .resident_charge(slots_at_yield + 1)
                .unwrap()
                .saturating_sub(plan.resident_charge(floor).unwrap());
            (floor, one, above)
        };
        let extra_prefill_target = plan_one_slot.saturating_mul(4).max(drafter_bytes.saturating_mul(2));
        let total_needed = drafter_bytes.saturating_add(extra_prefill_target);
        assert!(
            plan_one_slot.saturating_mul(2) < total_needed,
            "precondition: modest 1-2 slot planned growth ({}) must be strictly smaller than drafter + extra_prefill ({total_needed})",
            plan_one_slot.saturating_mul(2),
        );
        assert!(
            plan_above_floor >= total_needed && ledger.estimate().cache_of(CacheKind::Bank) >= total_needed,
            "precondition: elastic slots above floor ({plan_above_floor} plan / {} bank cache) must cover {total_needed}",
            ledger.estimate().cache_of(CacheKind::Bank),
        );
        domain.set_test_prefill_idle_class_bytes(
            domain.idle_class.bytes().saturating_add(extra_prefill_target),
        );
        assert_eq!(domain.extra_prefill_reserve(), extra_prefill_target);

        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();
        assert!(ledger.estimate().graph_slots_yield_to_bank());
        assert!(ledger.estimate().prefix_yields_to_bank());

        let fill_to_leave_below_ceiling = |keep_below_ceiling: u64| {
            let est = ledger.estimate();
            let ceiling = est.bank_hold_ceiling();
            let limit = est.cap().map_or(ceiling, |cap| ceiling.min(cap));
            let room = limit.saturating_sub(est.held_now());
            let take = room.saturating_sub(keep_below_ceiling);
            assert!(
                take > 0,
                "fixture must have headroom to shape ceiling (room={room}, keep={keep_below_ceiling})"
            );
            ledger
                .change(|keeping| {
                    ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, take)
                })
                .expect("filler claim fits")
        };

        // 1. Pressure yield parks drafter at `slots_at_yield`.
        let start = Instant::now();
        let freed = domain
            .yield_drafter_under_pressure(&mut bindings, "test over-ceiling modest growth")
            .unwrap();
        assert!(freed >= drafter_bytes);
        assert!(domain.drafter_is_runtime_yielded());
        assert!(domain.drafter_yield.is_pressure_yielded());
        assert!(domain.head_component.is_parked());

        // 2. Pressure clears; bank grows ONLY +1 slot above `slots_at_yield`
        //    (strictly less than `drafter_bytes + extra_prefill_reserve`), filling
        //    up to `bank_hold_ceiling`.
        crate::domain::fixtures::clock(&domain).set(60_000_000_000);
        domain
            .memory
            .borrow()
            .settled_read_after(domain.resources.ledgers(), true);
        let growth_filler = fill_to_leave_below_ceiling(2 * row);
        assert_eq!(
            domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap(),
            Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
        );
        while domain.advance_expert_bank(wake()).unwrap().is_none() {}
        let slots_after_growth = domain.family.expert_bank().unwrap().slots();
        let actual_growth_since_yield = {
            let plan = domain.expert_bank_plan().unwrap();
            plan.resident_charge(slots_after_growth)
                .unwrap()
                .saturating_sub(plan.resident_charge(slots_at_yield).unwrap())
        };
        assert!(
            slots_after_growth > slots_at_yield && actual_growth_since_yield < total_needed,
            "bank must grow modestly past yielded_bank_slots ({slots_at_yield} -> {slots_after_growth}) with post-yield growth ({actual_growth_since_yield}) < drafter + extra_prefill ({total_needed})"
        );
        drop(growth_filler);

        let pinned_at_ceiling = fill_to_leave_below_ceiling(0);
        domain.value_cache(None).unwrap();
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;

        // 3. Standing non-bank pressure (`held_now > limit`) with `extra_prefill_reserve > 0`
        //    MUST still keep `drafter_fits_without_pressure()` false (zero oscillation).
        let held_pinned = ledger.estimate().held_now();
        ledger.read(
            ledger.sampled(start + Duration::from_secs(61)),
            Reading::device(
                held_pinned.saturating_sub((drafter_bytes / 2).max(1)),
                0,
                NO_LAG,
            ),
        );
        assert!(
            ledger.estimate().held_now() > ledger.estimate().bank_hold_ceiling(),
            "precondition: tightened reading must place held_now above bank_hold_ceiling"
        );
        assert!(
            !domain.drafter_fits_without_pressure(),
            "standing non-bank pressure above limit must keep drafter_fits_without_pressure false even with extra_prefill_reserve > 0"
        );
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(domain.drafter_is_runtime_yielded());

        // 4. Once standing pressure clears (`held_now == bank_hold_ceiling`),
        //    modest +1 slot bank growth with ample elastic slots above `floor`
        //    opens idle re-probe and restores cleanly without evicting caches.
        crate::domain::fixtures::clock(&domain).set(120_000_000_000);
        domain
            .memory
            .borrow()
            .settled_read_after(domain.resources.ledgers(), true);
        drop(pinned_at_ceiling);
        let pinned_clean = fill_to_leave_below_ceiling(0);
        domain.value_cache(None).unwrap();
        assert_eq!(
            ledger.estimate().held_now(),
            ledger.estimate().bank_hold_ceiling()
        );
        assert!(
            domain.drafter_fits_without_pressure(),
            "modest bank growth above yielded_bank_slots with ample elastic slots above floor must fit"
        );

        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(!domain.drafter_is_runtime_yielded());
        assert!(
            domain.drafter_yield.restore_bank_reclaim_bytes() >= total_needed,
            "restore_bank_reclaim_bytes ({}) must cover drafter + extra_prefill ({total_needed})",
            domain.drafter_yield.restore_bank_reclaim_bytes()
        );

        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.family.head_is_bound());
        assert!(!domain.head_component.is_parked());
        assert_eq!(host_ledger.estimate().committed(), 0);
        let slots_after_restore = domain.family.expert_bank().unwrap().slots();
        assert!(
            slots_after_restore < slots_after_growth && slots_after_restore >= plan_floor,
            "restore must shrink partial bank within [floor={plan_floor}, {slots_after_growth}), got {slots_after_restore}"
        );
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert!(domain.idle_class.held_places().is_some());
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);
        assert_eq!(domain.drafter_yield.restore_bank_reclaim_bytes(), 0);
        let est_after = ledger.estimate();
        let limit_after = est_after
            .cap()
            .map_or(est_after.bank_hold_ceiling(), |cap| est_after.bank_hold_ceiling().min(cap));
        assert!(
            est_after.held_now() <= limit_after.saturating_sub(domain.extra_prefill_reserve()),
            "held_now ({}) must land at or below limit - extra_prefill_reserve ({})",
            est_after.held_now(),
            limit_after.saturating_sub(domain.extra_prefill_reserve()),
        );

        let _ = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(!domain.drafter_is_runtime_yielded());
        assert_eq!(domain.served.borrow().idle_class_evictions, 0);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

        drop(pinned_clean);
        drop(prefix_cache);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Regression for GitHub Issue #793 (Part 1 — structural Trigger A &
    /// `bank_slots_after_drafter_yield` bugs on partial-bank `MTP-front` loads):
    /// 1. `bank_slots_after_drafter_yield` MUST NOT hallucinate slots via
    ///    `freed_bytes.max(room_with_yield)` when the store is at/over ceiling
    ///    or `!admits_growth()`.
    /// 2. Mid-request, `bank_slots_after_drafter_yield` MUST NOT credit
    ///    non-yielding `GraphSlots`/`Prefix` caches toward `Whole` (or when
    ///    those caches alone would already reach `Whole` without the drafter).
    /// 3. Mid-request on `TwoRowPricing` (`external_signal == None`), Trigger A
    ///    MUST NOT irreversibly kill drafting at `plain_streak == 32` before
    ///    `TwoRowPricing` gets a live `plain_reprobe` at `PLAIN_REPROBE_INTERVAL`
    ///    (`plain_confirmed_probes >= MIN_MID_REQUEST_YIELD_PROBES`), so a
    ///    single warm `Verify(1)` probe (whose `plain_reprobe_interval` bumped
    ///    `64 -> 128`) can never authorize an irreversible mid-request unload;
    ///    once multi-probe plain dominance is confirmed AND freeing the drafter
    ///    genuinely gains `>= freed_bytes / 2` slots (or unlocks `Whole`),
    ///    mid-request Trigger A yields cleanly.
    #[test]
    fn issue_793_mtp_front_mid_request_trigger_a_honest_slots_and_reprobe_confirmation() {
        use super::{
            DrafterYieldSignal, MIN_MID_REQUEST_YIELD_PROBES, RUNTIME_YIELD_DRAFT_STREAK,
            RUNTIME_YIELD_PLAIN_STREAK, RUNTIME_YIELD_REPROBE_BASE_STEPS,
        };
        use crate::domain::{ProgramFamily, ReservationLane};
        use crate::domain::fixtures::{banked_routed_fixture, fake_bank, loaded, misses_uniform_layers, price_growth};
        use crate::memory::ledger::{CacheKind, Value};
        use magnitude_cost_model::{Form, Needed, PathTerm, Terms, Waste};

        let (directory, _, mut head_fixture, _) = loaded::drafted("issue-793-trigger-a");
        // Partial expert bank with a real `ExpertBankPlan` whose ceiling is `Whole`.
        let (mut domain, mut bindings) = banked_routed_fixture(16_384, 4, 8, 4);
        let plan = domain
            .expert_bank_plan()
            .expect("banked_routed_fixture carries a real ExpertBankPlan")
            .clone();
        let current_slots = domain.family.expert_bank().unwrap().slots();
        let max_slots = plan.max_slots();
        assert!(plan.whole_at(plan.ceiling), "precondition: bank ceiling is Whole ({max_slots} slots)");
        assert!(
            current_slots > plan.floor() && !plan.whole_at(current_slots),
            "precondition: bank starts strictly partial ({current_slots}/{max_slots})"
        );

        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_uniform_layers(4, 8, 10));
        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.head_component.is_bound_or_idle());

        let drafter_bytes = domain.head_component.own_bytes().unwrap();
        assert!(drafter_bytes > 0);
        let cur_charge = plan.resident_charge(current_slots).unwrap();
        let whole_charge = plan.resident_charge(plan.ceiling).unwrap();
        let slot_gap_to_whole = whole_charge.saturating_sub(cur_charge);
        let one_slot = plan.resident_charge(current_slots + 1).unwrap().saturating_sub(cur_charge);
        assert!(slot_gap_to_whole > 0 && one_slot > 0);

        // Open an active request so we are strictly mid-request (`!requests.is_empty()`).
        let req = crate::RequestId(793);
        domain
            .install_input(req, magnitude_family_contracts::PreparedModelInput::continuation_only())
            .unwrap();
        assert!(domain.open_served(&mut bindings, req, None).unwrap().is_empty());

        let compute = |s: f64| Terms { compute: s, drive: 0.0, link: 0.0, cpu: 0.0, memory: 0.0 };
        let path = PathTerm {
            seconds: 0.0002,
            wasted: Waste {
                front: vec![Some(0.0); crate::experts::DEPTHS],
                verify: vec![Some(0.0); crate::experts::DEPTHS],
            },
        };
        let make_measured =
            |plain_streak: u64, plain_reprobe_interval: u64, plain_confirmed_probes: u32| {
                let mut terms = [None; crate::experts::DEPTHS];
                terms[0] = Some(compute(0.015));
                let mut verify_terms = [None; crate::experts::DEPTHS];
                let mut verify_samples = [0u64; crate::experts::DEPTHS];
                verify_terms[1] = Some(compute(0.200));
                verify_samples[1] = crate::experts::MIN_VERIFY_SAMPLES;
                let mut needed = [[None; crate::experts::DEPTHS]; 2];
                needed[0][0] = Some(Needed::Shadow(40.0));
                needed[1][0] = Some(Needed::Shadow(40.0));
                crate::experts::Measured {
                    layers: 4,
                    depth: 0,
                    verifying: false,
                    terms,
                    verify_terms,
                    verify_samples,
                    plain_streak,
                    plain_reprobe_interval,
                    plain_confirmed_probes,
                    verify_streak: 0,
                    verify_reprobe_interval: crate::experts::VERIFY_REPROBE_INTERVAL,
                    verify_reprobe_active: false,
                    paths: Some(vec![path.clone()]),
                    stall: Some(0.0),
                    front_stall: [Some(0.0); crate::experts::DEPTHS - 1],
                    verify_stall: [Some(0.0); crate::experts::DEPTHS - 1],
                    needed,
                    stand: Some(0.80),
                    accepts: [Some(0.80); crate::experts::DEPTHS - 1],
                    fresh: [Some(3.0); crate::experts::DEPTHS - 1],
                    held: Some(0.5),
                }
            };

        // Helper: set device budget cleanly to `target_budget` with `others == 0`
        // (so `rise == peak_rise == 0` regardless of unallocated reservations).
        let set_budget = |at: Instant, target_budget: u64| {
            let alloc = ledger.estimate().allocated();
            let avail = target_budget.saturating_sub(alloc);
            let total = target_budget.max(alloc);
            ledger.read(ledger.sampled(at), Reading::device(total, avail, NO_LAG));
        };

        // 1. Store at/over ceiling (`bank_growth_room_after_release == 0`) with
        //    a large non-yielding Prefix cache held mid-request:
        //    `bank_slots_after_drafter_yield` MUST NOT hallucinate slots past
        //    `current_slots` and MUST NOT credit non-yielding Prefix toward Whole.
        let prefix_bytes = slot_gap_to_whole.saturating_mul(2);
        let prefix = ledger
            .cached(CacheKind::Prefix, prefix_bytes)
            .expect("prefix fits");
        prefix.value(Value::per_byte(
            1e9,
            std::num::NonZeroU64::new(prefix_bytes).unwrap(),
        )); // valued above Bank -> does NOT yield!
        let held_now = ledger.estimate().held_now();
        // Tighten budget below `held_now - drafter_bytes` so freeing the drafter
        // still leaves zero growth room (store over ceiling by 2x drafter_bytes).
        let tight_budget = held_now.saturating_sub(drafter_bytes.saturating_mul(2));
        set_budget(start + Duration::from_millis(300), tight_budget);
        assert!(
            !ledger.estimate().prefix_yields_to_bank(),
            "precondition: high-value Prefix does not yield to Bank"
        );
        let slots_over_ceiling = domain.bank_slots_after_drafter_yield(&plan, current_slots, drafter_bytes);
        assert!(
            slots_over_ceiling <= current_slots,
            "over-ceiling store with non-yielding Prefix must NEVER hallucinate growth slots (got {slots_over_ceiling}, cur={current_slots})"
        );
        assert!(
            !plan.whole_at(slots_over_ceiling),
            "non-yielding Prefix mid-request must NEVER falsely claim Whole"
        );

        // Even after multi-probe plain confirmation (`plain_confirmed_probes == 2`),
        // when releasing the drafter is strictly over ceiling and yields no
        // net slot gain, Trigger A must NOT kill the drafter mid-request.
        domain.served.borrow_mut().decode_steps = RUNTIME_YIELD_PLAIN_STREAK * 2;
        fake_bank(&domain).set_measured(Some(make_measured(
            RUNTIME_YIELD_PLAIN_STREAK,
            crate::experts::PLAIN_REPROBE_INTERVAL * 4,
            MIN_MID_REQUEST_YIELD_PROBES,
        )));
        assert_eq!(
            domain.two_row_pricing().unwrap().unwrap().regime(1, 1).unwrap().unwrap().pass,
            Form::Front(0)
        );
        assert!(
            !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
            "mid-request Trigger A must NOT yield when drafter frees 0 net slots (over ceiling / non-yielding Prefix)"
        );
        assert!(!domain.drafter_is_runtime_yielded());

        // 2. Yielding Prefix coalition guard:
        //    (a) If yielding Prefix ALONE already reaches Whole (without the
        //        drafter), a small drafter MUST NOT be credited with unlocking Whole.
        let held_with_prefix = ledger.estimate().held_now();
        set_budget(start + Duration::from_millis(350), held_with_prefix);
        // Mark Prefix as yielding (Value::NONE < Bank value).
        prefix.value(Value::NONE);
        ledger.set_bank_marginal_values(
            None,
            Some(Value::per_byte(
                1.0,
                std::num::NonZeroU64::new(1).unwrap(),
            )),
        );
        assert!(ledger.estimate().prefix_yields_to_bank());
        // Tiny 1-byte hypothetical drafter: Prefix alone (2x gap) already reaches Whole!
        let tiny_slots = domain.bank_slots_after_drafter_yield(&plan, current_slots, 1);
        assert!(
            !plan.whole_at(tiny_slots),
            "when yielding Prefix alone already unlocks Whole, a tiny drafter must NOT claim Whole (got {tiny_slots})"
        );
        drop(prefix);

        //    (b) Genuine Whole-cliff coalition: Prefix is half the gap and drafter
        //        is the remaining half -> neither alone reaches Whole, together they do!
        let half_gap = slot_gap_to_whole / 2;
        let other_half = slot_gap_to_whole.saturating_sub(half_gap);
        if half_gap > 0 && other_half > 0 {
            read(&ledger, start + Duration::from_millis(360));
            let half_prefix = ledger
                .cached(CacheKind::Prefix, half_gap)
                .expect("half prefix fits");
            half_prefix.value(Value::NONE);
            let _extra_committed = ledger
                .change(|keeping| {
                    ledger.claim_at(
                        &keeping.claims(),
                        None,
                        crate::memory::ledger::CommittedKind::Load,
                        other_half,
                    )
                })
                .expect("committed fits");
            let exact = ledger.estimate().held_now();
            set_budget(start + Duration::from_millis(375), exact);
            let coalition_slots = domain.bank_slots_after_drafter_yield(&plan, current_slots, other_half);
            assert!(
                plan.whole_at(coalition_slots),
                "genuine Whole-cliff coalition where drafter is strictly required must reach Whole (got {coalition_slots}/{max_slots})"
            );
            drop(half_prefix);
            drop(_extra_committed);
        }

        // 3. Give the store exact room so freeing the bound drafter genuinely
        //    grows the bank (zero free room before yield, full `drafter_bytes`
        //    of real growth room after yield).
        let held_after_drop = ledger.estimate().held_now();
        set_budget(start + Duration::from_millis(400), held_after_drop);
        let growth_probe = drafter_bytes.max(one_slot);
        let slots_with_real_room = domain.bank_slots_after_drafter_yield(&plan, current_slots, growth_probe);
        assert!(
            slots_with_real_room > current_slots,
            "bound committed drafter release with exact budget must honestly convert into bank slots (got {slots_with_real_room}, cur={current_slots})"
        );

        // 4. Mid-request BEFORE multi-probe plain dominance:
        //    (a) 0 probes (`plain_reprobe_interval == 64`, `plain_confirmed_probes == 0`)
        //    (b) Single warm `Verify(1)` probe (Run 1 / Run 3 failure sequence:
        //        `plain_reprobe_interval == 128`, `plain_confirmed_probes == 1`,
        //        `plain_streak == 35`).
        //    In BOTH cases mid-request `TwoRowPricing` Trigger A MUST NOT kill
        //    the drafter during an active stream.
        fake_bank(&domain).set_measured(Some(make_measured(
            RUNTIME_YIELD_PLAIN_STREAK,
            crate::experts::PLAIN_REPROBE_INTERVAL,
            0,
        )));
        assert!(
            !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
            "mid-request Trigger A must wait for multi-probe confirmation (0 probes)"
        );
        fake_bank(&domain).set_measured(Some(make_measured(
            35,
            crate::experts::PLAIN_REPROBE_INTERVAL * 2,
            1,
        )));
        assert!(
            !domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
            "mid-request Trigger A must NOT yield after a single warm Verify(1) probe (interval=128, confirmed=1)"
        );
        assert!(!domain.drafter_is_runtime_yielded());

        // 5. Once multi-probe plain dominance IS confirmed (`plain_confirmed_probes == 2`)
        //    AND freeing the drafter genuinely converts >= 50% of `freed_bytes`
        //    into bank slots (or unlocks `Whole`), Trigger A yields cleanly!
        let slots_for_actual_drafter = domain.bank_slots_after_drafter_yield(&plan, current_slots, drafter_bytes);
        let baseline_slots = super::ExecutorDomain::<crate::domain::fixtures::TestFamily>::bank_slots_in_release(
            &ledger.estimate(),
            &plan,
            current_slots,
            0,
            0,
            false,
        );
        let expected_mid_yield = (plan.whole_at(slots_for_actual_drafter) && !plan.whole_at(baseline_slots))
            || (slots_for_actual_drafter > baseline_slots
                && (plan.resident_charge(slots_for_actual_drafter).unwrap()
                    - plan.resident_charge(baseline_slots).unwrap())
                    .saturating_mul(2)
                    >= drafter_bytes);
        fake_bank(&domain).set_measured(Some(make_measured(
            RUNTIME_YIELD_PLAIN_STREAK,
            crate::experts::PLAIN_REPROBE_INTERVAL * 4,
            MIN_MID_REQUEST_YIELD_PROBES,
        )));
        assert_eq!(
            domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
            expected_mid_yield,
            "multi-probe confirmed mid-request Trigger A must match honest slot-gain admission"
        );

        // If `drafter_bytes` in the tiny test fixture was smaller than 1 bank
        // slot, closing the request (idle boundary) still yields cleanly (#649).
        if !expected_mid_yield {
            domain.close(req).unwrap();
            assert!(
                domain.evaluate_drafter_yield(&mut bindings, None, None).unwrap(),
                "idle boundary still yields cleanly even when drafter_bytes < 1 bank slot (#649)"
            );
        } else {
            domain.close(req).unwrap();
        }
        assert!(domain.drafter_is_runtime_yielded());
        let first_yield_steps = domain.served.borrow().decode_steps;
        assert_eq!(
            domain.drafter_yield.next_reprobe_at_steps(),
            Some(first_yield_steps + RUNTIME_YIELD_REPROBE_BASE_STEPS),
            "initial yield schedules reprobe at base 512 steps"
        );

        // 6. Bug 3 regression: `drafter_yield.backoff` increments on idle
        //    re-probe (`0 -> 1 -> 2`), and MUST reset back to `0` after
        //    sustained winning drafting (`draft_streak >= RUNTIME_YIELD_DRAFT_STREAK`
        //    fresh steps since re-probe opened) so a later yield schedules
        //    `+512` rather than ratcheting permanently to `1024 -> 2048 -> 4096`.
        read(&ledger, start + Duration::from_millis(500));
        domain.served.borrow_mut().decode_steps =
            domain.drafter_yield.next_reprobe_at_steps().unwrap();
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(!domain.drafter_is_runtime_yielded());
        assert_eq!(domain.drafter_yield.backoff, 1, "first idle reprobe bumps backoff 0 -> 1");
        domain.bind_component(ReservationLane::Head).unwrap();

        // Simulate a 2nd yield without sustained winning drafting: backoff stays 1
        // so next_reprobe_at_steps backs off to +1024.
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_PLAIN_STREAK;
        assert!(
            domain
                .evaluate_drafter_yield(
                    &mut bindings,
                    Some(DrafterYieldSignal {
                        plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
                        draft_streak: 0,
                        draft_tps: None,
                        plain_seconds: Some(0.015),
                    }),
                    None,
                )
                .unwrap()
        );
        let second_yield_steps = domain.served.borrow().decode_steps;
        assert_eq!(
            domain.drafter_yield.next_reprobe_at_steps(),
            Some(second_yield_steps + RUNTIME_YIELD_REPROBE_BASE_STEPS * 2),
            "repeated unprofitable yield backs off to 1024 steps"
        );

        // Re-probe opens at idle (`backoff: 1 -> 2`).
        read(&ledger, start + Duration::from_millis(600));
        domain.served.borrow_mut().decode_steps =
            domain.drafter_yield.next_reprobe_at_steps().unwrap();
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(!domain.drafter_is_runtime_yielded());
        assert_eq!(domain.drafter_yield.backoff, 2);
        domain.bind_component(ReservationLane::Head).unwrap();

        // A stale `draft_streak` BEFORE `RUNTIME_YIELD_DRAFT_STREAK` fresh steps
        // have elapsed since re-probe opened must NOT prematurely reset backoff.
        assert!(
            !domain
                .evaluate_drafter_yield(
                    &mut bindings,
                    Some(DrafterYieldSignal {
                        plain_streak: 0,
                        draft_streak: RUNTIME_YIELD_DRAFT_STREAK,
                        draft_tps: Some(42.5),
                        plain_seconds: Some(0.028),
                    }),
                    None,
                )
                .unwrap()
        );
        assert_eq!(
            domain.drafter_yield.backoff, 2,
            "backoff must not reset before RUNTIME_YIELD_DRAFT_STREAK fresh steps since reprobe"
        );

        // Once sustained winning drafting runs (`>= RUNTIME_YIELD_DRAFT_STREAK`
        // fresh decode steps, e.g. Run 2's 1,457 MTP rounds) without Trigger B
        // yielding, `backoff` resets cleanly to `0`.
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_DRAFT_STREAK;
        assert!(
            !domain
                .evaluate_drafter_yield(
                    &mut bindings,
                    Some(DrafterYieldSignal {
                        plain_streak: 0,
                        draft_streak: RUNTIME_YIELD_DRAFT_STREAK,
                        draft_tps: Some(42.5),
                        plain_seconds: Some(0.028),
                    }),
                    None,
                )
                .unwrap()
        );
        assert_eq!(
            domain.drafter_yield.backoff, 0,
            "sustained winning drafting must reset drafter_yield.backoff to 0"
        );

        // A subsequent yield starts fresh at base 512 steps (not 2048/4096).
        domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_PLAIN_STREAK;
        assert!(
            domain
                .evaluate_drafter_yield(
                    &mut bindings,
                    Some(DrafterYieldSignal {
                        plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
                        draft_streak: 0,
                        draft_tps: None,
                        plain_seconds: Some(0.015),
                    }),
                    None,
                )
                .unwrap()
        );
        let post_reset_yield_steps = domain.served.borrow().decode_steps;
        assert_eq!(
            domain.drafter_yield.next_reprobe_at_steps(),
            Some(post_reset_yield_steps + RUNTIME_YIELD_REPROBE_BASE_STEPS),
            "yield after sustained winning drafting must start fresh at 512 steps"
        );

        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// O8-B5 Sub-Bug 1:
    /// When an elastic MoE expert bank holds shrinkable `CacheKind::Bank` slots
    /// above `floor` that outvalue warm `IdleClass` (`GraphSlots`) or older
    /// `Prefix` entries, runtime memory pressure (`reclaim_over_bank_ceiling`,
    /// `open_group`, `grant_state_growth`, and OS `Pressure` shortage in
    /// `read_memory_at_boundary`) MUST shrink elastic `CacheKind::Bank` slots
    /// above `floor` FIRST instead of prematurely killing a 2-3x drafter via
    /// `yield_drafter_under_pressure` (`ParkReason::RuntimeYield`, 512..4096 steps).
    #[test]
    fn o8_b5_subbug1_shrinkable_bank_above_floor_prevents_premature_drafter_yield() {
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};
        use crate::operation::{Operation, RequestId, WorkKind};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("o8-b5-subbug1-bank-before-drafter-yield");
        // 8 max slots, 5 resident (`floor = 1` -> 4 shrinkable elastic slots).
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 8, 5);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);
        assert!(domain.drafter_is_runtime_yieldable());

        // Warm `IdleClass` (`GraphSlots`) with real allocated device bytes +
        // low-value `Prefix` so both yield to `CacheKind::Bank` in ledger
        // `(Value, CacheKind)` order.
        let gs_bytes = (drafter_bytes / 2).max(4096);
        let prefix_bytes = (drafter_bytes / 4).max(4096);
        let gs_claim = ledger
            .change(|keeping| {
                ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, gs_bytes)
            })
            .expect("gs fits");
        ledger
            .change(|_| {
                gs_claim.entry().take(
                    &gs_claim.entry().change(),
                    gs_bytes,
                    seismic::memory::Wiring::Pageable,
                )
            })
            .expect("gs allocates");
        ledger.change(|_| {
            domain
                .idle_class
                .idle(Some(std::num::NonZeroUsize::new(1).unwrap()), [gs_claim]);
        });
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        assert_eq!(domain.idle_class.bytes(), gs_bytes);
        let prefix_cache = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix cache fits");
        prefix_cache.value(Value::NONE);
        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();
        assert!(ledger.estimate().graph_slots_yield_to_bank());
        assert!(ledger.estimate().prefix_yields_to_bank());
        assert!(
            ledger.estimate().cache_of(CacheKind::Bank) >= row * 3,
            "precondition: ample shrinkable elastic bank slots above floor"
        );

        // 1A. Over-ceiling pressure in `follow_cache_targets` (`reclaim_over_bank_ceiling`)
        //     exceeding yielding caches (while `Bank` above `floor` covers the
        //     non-yielding excess): MUST reclaim yielding `IdleClass` first (avoiding
        //     an idle bank shrink->regrow sawtooth), then shrink elastic `Bank` above
        //     `floor` cleanly via `next_bank_move`, and keep the drafter ALIVE!
        let slots_before_1a = domain.family.expert_bank().unwrap().slots();
        let held_before_1a = ledger.estimate().held_now();
        let deficit_1a = gs_bytes.saturating_add(prefix_bytes).saturating_add(row);
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(held_before_1a.saturating_sub(deficit_1a), 0, NO_LAG),
        );
        assert!(ledger.estimate().held_now() > ledger.estimate().bank_hold_ceiling());
        let followed_1a = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(
            matches!(followed_1a, Followed::Shrank(_)),
            "Sub-Bug 1A: non-yielding excess must shrink Bank cleanly via next_bank_move (got {followed_1a:?})"
        );
        let _ = domain.advance_expert_bank(wake()).unwrap();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "Sub-Bug 1A: follow_cache_targets must shrink elastic Bank above floor instead of killing drafter"
        );
        assert!(domain.head_component.is_bound_or_idle());
        assert!(
            domain.family.expert_bank().unwrap().slots() < slots_before_1a,
            "Sub-Bug 1A: elastic Bank must shrink above floor to absorb non-yielding over-ceiling pressure"
        );
        assert_eq!(
            domain.idle_class.bytes(),
            0,
            "Sub-Bug 1A: yielding IdleClass must be reclaimed before shrinking Bank so next_bank_move cannot sawtooth"
        );
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

        // 1B. `open_group` mandatory 1-place claim when `Bank` above `floor` covers
        //     the new arena: MUST shrink Bank and keep Bound drafter ALIVE!
        read(&ledger, start + Duration::from_millis(400));
        let req = RequestId::admitted();
        domain
            .install_input(
                req,
                magnitude_family_contracts::PreparedModelInput::continuation_only(),
            )
            .unwrap();
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        domain.open_state(unchained, req, None, 2).unwrap();
        assert!(domain.head_component.is_bound());
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        // Require a larger 1-place arena than `IdleClass` so `open_group` claims fresh bytes.
        let arena_bytes = (gs_bytes * 2).min(row);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes = arena_bytes;
        });
        domain.value_cache(None).unwrap();
        let slots_before_1b = domain.family.expert_bank().unwrap().slots();
        assert!(
            ledger.estimate().cache_of(CacheKind::Bank) >= arena_bytes,
            "precondition: elastic Bank covers arena_bytes"
        );
        let held_1b = ledger.estimate().held_now();
        ledger.read(
            ledger.sampled(start + Duration::from_millis(500)),
            Reading::device(held_1b.saturating_add(arena_bytes / 4), 0, NO_LAG),
        );
        assert!(
            ledger.claim_would_evict_graph_slots_or_prefix(
                CommittedKind::GroupClass,
                arena_bytes,
                true,
                false,
            )
            .is_some(),
            "precondition: ledger Value ordering touches Prefix before Bank"
        );
        let op = Operation::Forward {
            request: req,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[op]).unwrap();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "Sub-Bug 1B: open_group must shrink elastic Bank above floor instead of killing Bound drafter"
        );
        assert!(domain.head_component.is_bound());
        assert!(domain.group_class.is_some());
        assert!(
            domain.family.expert_bank().unwrap().slots() < slots_before_1b,
            "Sub-Bug 1B: elastic Bank must shrink above floor to cover GroupClass claim"
        );
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

        // 1C. OS memory `Pressure` shortage in `read_memory_at_boundary` while
        //     shrinkable `CacheKind::Bank` sits above `floor` and outvalues
        //     `GraphSlots`/`Prefix`: MUST shrink elastic `Bank` above `floor`
        //     first and keep drafter ALIVE!
        domain.close_group().unwrap();
        domain.close(req).unwrap();
        let slots_before_1c = domain.family.expert_bank().unwrap().slots();
        assert!(
            ledger.estimate().cache_of(CacheKind::Bank) >= row,
            "precondition 1C: at least 1 shrinkable bank slot remains above floor"
        );
        // Trigger `Cause::Pressure(Warn)` via a host sample whose `held > cap`
        // deficit is covered by shrinking 1 bank slot.
        let now_1c = Instant::now() + Duration::from_secs(60);
        let est_1c = ledger.estimate();
        let total_1c = est_1c.held_now().saturating_add(row * 4);
        let make_host_sample = |at: Instant, free_beyond: i64, pressure: seismic::PressureLevel| {
            seismic::HostSample {
                at,
                page_bytes: 4096,
                total: total_1c,
                supply: seismic::Supply {
                    free_beyond_target: free_beyond,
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
                harm: Some(seismic::Harm { machine: 0, own: 0 }),
                pressure: Some(pressure),
                psi_stall_us: None,
                lag: NO_LAG,
                applied_floor: 0,
                user_reserve: 0,
                user_cap: None,
                commit_headroom: None,
            }
        };
        let s_norm = make_host_sample(now_1c, (row * 4) as i64, seismic::PressureLevel::Normal);
        ledger.read(ledger.sampled(now_1c), Reading::host(&s_norm));
        let s_warn = make_host_sample(
            now_1c + Duration::from_secs(1),
            0,
            seismic::PressureLevel::Warn,
        );
        ledger.read(
            ledger.sampled(now_1c + Duration::from_secs(1)),
            Reading::host(&s_warn),
        );
        if matches!(
            ledger.standing(),
            Some(crate::memory::ledger::Standing::Shortage(
                crate::memory::shortage::Cause::Pressure(_)
            ))
        ) {
            let _ = domain
                .read_memory_at_boundary(
                    Some(&mut bindings),
                    false,
                    &std::collections::BTreeSet::new(),
                )
                .unwrap();
            assert!(
                !domain.drafter_is_runtime_yielded(),
                "Sub-Bug 1C: read_memory_at_boundary under Pressure must shrink elastic Bank above floor instead of killing drafter"
            );
            assert!(domain.head_component.is_bound_or_idle());
            assert!(
                domain.family.expert_bank().unwrap().slots() < slots_before_1c,
                "Sub-Bug 1C: elastic Bank must shrink above floor to relieve Pressure shortage"
            );
            assert_eq!(domain.served.borrow().idle_class_evictions, 0);
            assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);
        }

        drop(prefix_cache);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn a_claim_past_the_reserve_shrinks_the_bank_by_all_it_lacks_and_keeps_the_drafter() {
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};
        use crate::operation::{Operation, RequestId, WorkKind};

        let (directory, _, mut head_fixture, _) = loaded::drafted("claimed-room-before-drafter-yield");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 8, 7);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();

        let request = RequestId::admitted();
        domain
            .install_input(request, magnitude_family_contracts::PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        domain.open_state(unchained, request, None, 2).unwrap();
        domain.with_family_mut(|family| family.prefill_arena_bytes = row);
        let prefix = ledger.cache(CacheKind::Prefix, row, Reclaim::Unbacked).expect("prefix fits");
        prefix.value(Value::NONE);
        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();

        let _claimed = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 4 * row))
            .expect("the claim fits");
        let held = ledger.estimate().held_now();
        let reserve = 6 * row;
        let total = held - 2 * row + reserve;
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(total, total - ledger.estimate().allocated(), NO_LAG).with_cache_reserve(reserve),
        );
        let ceiling = ledger.estimate().admission_reserve_ceiling();
        assert!(ledger.estimate().held_now() > ceiling, "the claims stand past the reserve");
        assert!(ledger.estimate().physical_resident() + row <= ceiling, "the allocations leave room for the arena");
        assert!(
            ledger
                .claim_would_evict_graph_slots_or_prefix(CommittedKind::GroupClass, row, true, false)
                .is_some_and(|lacked| lacked > row),
            "the arena lacks more than its own bytes and the prefix goes first",
        );
        let slots = domain.family.expert_bank().unwrap().slots();

        let prefill = Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[prefill]).unwrap();
        assert!(domain.group_class.is_some());
        assert!(!domain.drafter_is_runtime_yielded(), "the bank had the room the claim lacked");
        assert!(domain.family.expert_bank().unwrap().slots() < slots);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), row);

        drop(prefix);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Regression for Bug #4 (idle `256 <-> 255` expert-bank shrink/regrow sawtooth
    /// when a runtime-yieldable drafter, a full expert bank, and yielding
    /// `GraphSlots`/`Prefix` sit slightly above `bank_hold_ceiling`):
    /// 1. At idle (`follow_cache_targets`), `reclaim_over_bank_ceiling` MUST
    ///    reclaim yielding `GraphSlots` / cold `Prefix` (`Value <= Value(Bank)`)
    ///    cleanly WITHOUT shrinking `CacheKind::Bank` into a shrink->regrow
    ///    sawtooth and WITHOUT yielding the drafter.
    /// 2. Subsequent idle `follow_cache_targets` cycles MUST hold steady
    ///    (`Followed::Holds`, zero shrinks, zero grows).
    /// 3. PR #1020's core invariant MUST remain intact: when a real active
    ///    prompt's `open_group` claim pushes past `admission_reserve_ceiling()`
    ///    and threatens retained `Prefix`, `open_group` still shrinks elastic
    ///    `CacheKind::Bank` above `floor` by all the claim lacks and keeps the
    ///    drafter alive.
    #[test]
    fn idle_bank_ceiling_reclaims_yielding_cache_without_bank_sawtooth_and_preserves_drafter() {
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};
        use crate::operation::{Operation, RequestId, WorkKind};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("idle-bank-ceiling-no-sawtooth-with-drafter");
        let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 8, 8);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.drafter_is_runtime_yieldable());

        // Hold backed warm `IdleClass` (`GraphSlots`) with real allocated
        // device bytes + backed cold `Prefix` that both yield to
        // `CacheKind::Bank` (`Value <= Value(Bank)`).
        let gs_bytes = row;
        let prefix_bytes = row;
        let gs_claim = ledger
            .change(|keeping| {
                ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, gs_bytes)
            })
            .expect("gs fits");
        ledger
            .change(|_| {
                gs_claim.entry().take(
                    &gs_claim.entry().change(),
                    gs_bytes,
                    seismic::memory::Wiring::Pageable,
                )
            })
            .expect("gs allocates");
        ledger.change(|_| {
            domain
                .idle_class
                .idle(Some(std::num::NonZeroUsize::new(1).unwrap()), [gs_claim]);
        });
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        assert_eq!(domain.idle_class.bytes(), gs_bytes);
        assert_eq!(ledger.estimate().cache_of(CacheKind::GraphSlots), gs_bytes);

        let cold_prefix_slot: std::sync::Arc<std::sync::Mutex<Option<crate::memory::ledger::Cached>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let cold_prefix_slot_r = cold_prefix_slot.clone();
        let cold_prefix_reclaimer = crate::memory::ledger::LocalReclaimer::new(move |_, _| {
            if let Some(entry) = cold_prefix_slot_r.lock().unwrap().take() {
                let bytes = entry.bytes();
                drop(entry);
                Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(bytes))
            } else {
                Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
            }
        });
        let cold_prefix = ledger
            .cache(
                CacheKind::Prefix,
                prefix_bytes,
                Reclaim::Backed(
                    std::sync::Arc::downgrade(&cold_prefix_reclaimer)
                        as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
                ),
            )
            .expect("cold prefix fits");
        cold_prefix.value(Value::NONE);
        *cold_prefix_slot.lock().unwrap() = Some(cold_prefix);

        domain.served.borrow_mut().decode_steps = 100;
        domain.value_cache(None).unwrap();
        assert!(ledger.estimate().graph_slots_yield_to_bank());
        assert!(ledger.estimate().prefix_yields_to_bank());
        assert_eq!(domain.family.expert_bank().unwrap().slots(), 8);

        // Push `held_now` slightly (sub-slot `row / 8`) over `bank_hold_ceiling`
        // while `held_non_yielding <= bank_hold_ceiling`, reproducing the exact
        // idle `69493026` condition (`2 MiB` over `bank_hold_ceiling` with
        // yielding `other_cache` alongside a full bank + resident drafter).
        let held_before = ledger.estimate().held_now();
        let small_over = (row / 8).max(1);
        let reserve = 4 * row;
        let total = held_before - small_over + reserve;
        ledger.read(
            ledger.sampled(start + Duration::from_millis(300)),
            Reading::device(total, total.saturating_sub(ledger.estimate().allocated()), NO_LAG)
                .with_cache_reserve(reserve),
        );
        assert_eq!(
            ledger
                .estimate()
                .held_now()
                .saturating_sub(ledger.estimate().bank_hold_ceiling()),
            small_over,
            "precondition: holdings sit slightly above bank_hold_ceiling"
        );
        assert!(
            ledger.estimate().held_non_yielding() <= ledger.estimate().bank_hold_ceiling(),
            "precondition: non-yielding holdings fit inside bank_hold_ceiling"
        );

        // Run multiple consecutive idle `follow_cache_targets` cycles: MUST NOT
        // shrink `Bank`, MUST NOT regrow `Bank`, MUST keep drafter alive, and
        // MUST reclaim yielding cache so holdings stay `<= bank_hold_ceiling`.
        for cycle in 0..5 {
            let followed = domain
                .follow_cache_targets(&mut bindings, wake(), wake())
                .unwrap();
            assert_eq!(
                followed,
                Followed::Holds,
                "idle cycle {cycle} must hold steady without bank shrink/regrow sawtooth (got {followed:?})"
            );
            assert_eq!(
                domain.family.expert_bank().unwrap().slots(),
                8,
                "idle cycle {cycle} must retain all 8/8 bank slots"
            );
            assert!(
                !domain.drafter_is_runtime_yielded(),
                "idle cycle {cycle} must keep drafter resident"
            );
            assert!(domain.head_component.is_bound_or_idle());
            assert!(
                ledger.estimate().held_now() <= ledger.estimate().bank_hold_ceiling(),
                "idle cycle {cycle} must bring holdings at or below bank_hold_ceiling"
            );
        }
        assert!(
            cold_prefix_slot.lock().unwrap().is_none() || domain.idle_class.bytes() == 0,
            "yielding Prefix or GraphSlots must be reclaimed to clear bank_hold_ceiling"
        );

        // Verify PR #1020's core invariant is still 100% preserved: when an active
        // prompt's `open_group` claim pushes past `admission_reserve_ceiling()`
        // and threatens retained `Prefix`, `open_group` shrinks elastic `Bank`
        // above `floor` instead of yielding the drafter.
        let request = RequestId::admitted();
        domain
            .install_input(
                request,
                magnitude_family_contracts::PreparedModelInput::continuation_only(),
            )
            .unwrap();
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        domain.open_state(unchained, request, None, 2).unwrap();
        domain.with_family_mut(|f| f.prefill_arena_bytes = row);
        let retained_prefix = ledger
            .cache(CacheKind::Prefix, row, Reclaim::Unbacked)
            .expect("retained prefix fits");
        retained_prefix.value(Value::NONE);
        domain.value_cache(None).unwrap();

        let _claimed = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 2 * row))
            .expect("filler claim fits");
        let held_claim = ledger.estimate().held_now();
        let reserve_claim = 6 * row;
        let total_claim = held_claim - row + reserve_claim;
        ledger.read(
            ledger.sampled(start + Duration::from_millis(400)),
            Reading::device(
                total_claim,
                total_claim.saturating_sub(ledger.estimate().allocated()),
                NO_LAG,
            )
            .with_cache_reserve(reserve_claim),
        );
        assert!(
            ledger
                .claim_would_evict_graph_slots_or_prefix(CommittedKind::GroupClass, row, true, false)
                .is_some(),
            "precondition: active open_group claim threatens Prefix"
        );
        let prefill = Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            prime: None,
            chain: None,
            committed: 64,
        };
        domain.open_group(&mut bindings, &[prefill]).unwrap();
        assert!(domain.group_class.is_some());
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "PR #1020 invariant: active claim must shrink Bank instead of yielding drafter"
        );
        assert!(
            domain.family.expert_bank().unwrap().slots() < 8,
            "PR #1020 invariant: elastic Bank must shrink above floor to cover active claim"
        );
        assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), row);

        drop(retained_prefix);
        drop(_claimed);
        drop((cold_prefix_slot, cold_prefix_reclaimer));
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// O8-B5 Sub-Bug 2:
    /// A wide multi-place prefill `GroupClass` (`open_group oversized_under_pressure`
    /// or `open_group claim` for optional `target_places > 1`) MUST NEVER permanently
    /// yield a resident decode drafter (`ParkReason::RuntimeYield`, 512..4096 steps);
    /// it must step down `places` / resize oversized `IdleClass` cleanly and keep
    /// the decode drafter resident!
    #[test]
    fn o8_b5_subbug2_prefill_open_group_never_permanently_yields_decode_drafter() {
        use crate::domain::ReservationLane;
        use crate::domain::fixtures::{
            banked_of, fixture_over, limits, loaded, misses_at, price_growth, tiny_definition,
            tiny_manifest,
        };
        use crate::memory::ledger::{CacheKind, Reclaim, Value};
        use crate::operation::{Operation, RequestId, WorkKind};

        let (directory, _, mut head_fixture, _) =
            loaded::drafted("o8-b5-subbug2-prefill-preserves-drafter");
        let definition = crate::planning::fixtures::with_mtp_head(tiny_definition());
        let manifest = tiny_manifest(&definition);
        let method = crate::PlannedMethod::Mtp {
            greedy_proposals: 1,
            sampled_proposals: 1,
            widths: crate::DraftWidths::Adaptive,
        };
        let base = fixture_over(
            definition,
            manifest,
            limits(2, 3, false),
            method,
            None,
            false,
            crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        );
        // Start with bank at `floor` (`committed = 1`) so bank shrink cannot mask
        // whether `open_group` steps down `places` vs kills the drafter.
        let (mut domain, mut bindings) = banked_of(base, seismic::BackendName::Cpu, 4, 1);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        read(&ledger, start + Duration::from_millis(100));
        read(&ledger, start + Duration::from_millis(200));
        price_growth(&mut domain, &mut bindings, misses_at(2, 10));

        domain.detach_reclaimers();
        head_fixture.detach_reclaimers();
        std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
        domain.family.head_bound.set(false);
        domain.attach_reclaimers();
        domain.bind_component(ReservationLane::Head).unwrap();
        let drafter_bytes = domain
            .head_component
            .resident_device_bytes(&ledger.store());
        assert!(drafter_bytes > 0);
        assert!(domain.drafter_is_runtime_yieldable());

        // 2A. `open_group oversized_under_pressure`:
        //     Hold a warm 2-place `IdleClass` (`32 MiB`), then tighten VRAM so
        //     2-place no longer fits while 1-place (`4 MiB`) fits cleanly.
        //     `open_group` MUST resize `IdleClass` `2 -> 1` and KEEP the drafter alive!
        let per_row: u64 = 64 * 1024; // 64 rows -> 4 MiB 1-place arena
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes_per_row = per_row;
            f.prefill_arena_bytes = 32 * 1024 * 1024; // 32 MiB 2-place arena
            f.release_group_retired = true;
        });
        let make_prefill = |position: usize| Operation::Forward {
            request: RequestId(205),
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 64],
            position,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            chain: None,
            committed: 64,
            prime: None,
        };
        domain.plan_successors(vec![make_prefill(64)]);
        domain.open_group(&mut bindings, &[make_prefill(0)]).unwrap();
        assert_eq!(domain.group_places().get(), 2);
        domain.close_group().unwrap();
        assert_eq!(
            domain.idle_class.held_places().map(std::num::NonZeroUsize::get),
            Some(2)
        );
        let oversized_idle_bytes = domain.idle_class.bytes();

        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let est = ledger.estimate();
        let held_now = est.budget().saturating_sub(est.free());
        // Leave `8 MiB` of free headroom (enough for a lean 1-place `4 MiB`
        // arena, strictly below the oversized 2-place arena).
        let target_budget = held_now.max(est.allocated()).saturating_add(8 * 1024 * 1024);
        // Timestamp strictly AFTER `bind_component`'s `settled_read_after`!
        let now_2a = Instant::now() + Duration::from_secs(60);
        ledger.read(
            ledger.sampled(now_2a),
            Reading::device(
                target_budget,
                target_budget.saturating_sub(est.allocated()),
                NO_LAG,
            ),
        );
        // Make fresh 2-place strictly exceed BOTH `idle_arena_now` (`32 MiB`, so
        // `can_reuse_idle` is false) AND `multi_place_device_room + drafter_bytes`
        // so `target_places` steps down `2 -> 1` (`oversized_under_pressure = true`).
        let room_2a = domain.multi_place_device_room(false, false);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes = room_2a
                .max(32 * 1024 * 1024)
                .saturating_add(drafter_bytes)
                .saturating_add(16 * 1024 * 1024);
        });
        domain.plan_successors(vec![make_prefill(192)]);
        domain.open_group(&mut bindings, &[make_prefill(128)]).unwrap();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "Sub-Bug 2A: open_group oversized_under_pressure must step down IdleClass instead of permanently killing decode drafter"
        );
        assert!(domain.head_component.is_bound_or_idle());
        assert_eq!(domain.group_places().get(), 1);
        domain.close_group().unwrap();
        assert!(
            domain.idle_class.held_places().map(std::num::NonZeroUsize::get) == Some(1)
                && domain.idle_class.held_arena_bytes() < 32 * 1024 * 1024,
            "Sub-Bug 2A: lean 1-place IdleClass must replace oversized 2-place 32 MiB arena (oversized_idle_bytes={oversized_idle_bytes})"
        );

        // 2B. `open_group claim` for optional multi-place (`target_places = 2`,
        //     `min_places = 1`) where 2-place arena would evict low-value `Prefix`
        //     while 1-place arena fits without touching `Prefix` or drafter:
        //     MUST step down `target_places` `2 -> 1` and keep drafter ALIVE!
        read(&ledger, now_2a + Duration::from_secs(10));
        let _ = domain.release_idle_class_now();
        ledger.reclaim_kinds(
            u64::MAX,
            crate::memory::ledger::ReliefBoundary::Idle,
            |kind| kind == CacheKind::Spare,
        );
        let one_place_arena = 4 * 1024 * 1024;
        let two_place_arena = 16 * 1024 * 1024;
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes_per_row = one_place_arena / 64;
            f.prefill_arena_bytes = two_place_arena;
        });
        let prefix_bytes = 12 * 1024 * 1024;
        let prefix = ledger
            .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
            .expect("prefix fits");
        prefix.value(Value::NONE);
        // Set free room = `one_place_arena + 1 MiB` (enough for 1-place without
        // touching `Prefix`, while 2-place fits in `multi_place_device_room` ONLY
        // by evicting `Prefix`!).
        let est2 = ledger.estimate();
        let headroom = one_place_arena + 1024 * 1024;
        let total2 = est2.held_now().saturating_add(headroom);
        ledger.read(
            ledger.sampled(now_2a + Duration::from_secs(20)),
            Reading::device(total2, total2.saturating_sub(est2.allocated()), NO_LAG),
        );
        domain.plan_successors(vec![make_prefill(320)]);
        domain.open_group(&mut bindings, &[make_prefill(256)]).unwrap();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "Sub-Bug 2B: optional multi-place prefill claim must step down places instead of permanently killing decode drafter"
        );
        assert!(domain.head_component.is_bound_or_idle());
        assert_eq!(
            domain.group_places().get(),
            1,
            "Sub-Bug 2B: optional 2-place prefill that would evict Prefix must step down to 1 place"
        );
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_bytes,
            "Sub-Bug 2B: stepping down 2 -> 1 place must leave Prefix intact"
        );
        domain.close_group().unwrap();

        // 2C. Discrete split-host GPU with `parks_drafter_for_prefill == true`
        //     and `Bank` at `floor`: mandatory 1-place prefill arena that would
        //     evict `Prefix` MUST temporarily park the drafter with
        //     `ParkReason::Prefill` (reserving VRAM for immediate decode restore,
        //     ZERO 512..4096-step `RuntimeYield` lockout!) while sparing `Prefix`.
        let unified_ledgers = domain.resources.ledgers().clone();
        let (split_ledgers, host_ledger) =
            unified_ledgers.with_split_host_store(1 << 30, 1 << 30);
        domain.set_test_ledgers(split_ledgers);
        domain.set_test_parks_drafter_for_prefill(true);
        let _ = domain.release_idle_class_now();
        let arena_2c = (drafter_bytes / 2).max(4096);
        domain.with_family_mut(|f| {
            f.prefill_arena_bytes_per_row = 0;
            f.prefill_arena_bytes = arena_2c;
        });
        let est3 = ledger.estimate();
        let tight_2c = est3.held_now().saturating_add(arena_2c / 2);
        ledger.read(
            ledger.sampled(now_2a + Duration::from_secs(30)),
            Reading::device(
                tight_2c,
                tight_2c.saturating_sub(est3.allocated()),
                NO_LAG,
            ),
        );
        assert!(
            ledger.claim_would_evict_graph_slots_or_prefix(
                crate::memory::ledger::CommittedKind::GroupClass,
                arena_2c,
                true,
                false,
            )
            .is_some(),
            "precondition 2C: mandatory 1-place prefill would evict Prefix without parking drafter"
        );
        domain.open_group(&mut bindings, &[make_prefill(384)]).unwrap();
        assert!(
            !domain.drafter_is_runtime_yielded(),
            "Sub-Bug 2C: discrete prefill with parks_drafter_for_prefill must NOT permanently RuntimeYield the drafter"
        );
        assert!(
            domain.head_component.is_parked(),
            "Sub-Bug 2C: drafter must be temporarily parked in host RAM for prefill"
        );
        assert!(
            domain.head_component.parked_bytes() > 0,
            "Sub-Bug 2C: prefill park must use ParkReason::Prefill (non-zero VRAM reserve) so bank cannot steal its room"
        );
        assert!(host_ledger.estimate().committed() > 0);
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            prefix_bytes,
            "Sub-Bug 2C: temporary ParkReason::Prefill must leave Prefix untouched"
        );
        domain.close_group().unwrap();
        drop(prefix);
        drop(domain);
        drop(head_fixture);
        let _ = std::fs::remove_dir_all(directory);
    }

    /// O8-B5 Sub-Bug 3:
    /// After a memory-pressure yield (`YieldReason::Pressure`, `ParkReason::RuntimeYield`
    /// reserving 0 VRAM bytes), the elastic expert bank expands into the freed VRAM
    /// (reaching `Whole` on 24/32 GB or filling `Partial` right up to `bank_hold_ceiling`
    /// even with zero post-yield slot growth). At idle restore past
    /// `next_reprobe_at_steps`:
    /// - 3A: `Whole` bank growth into freed VRAM MUST NOT permanently lock out a
    ///   pressure-yielded drafter; re-probe opens and `bind_component` shrinks
    ///   bank slots above `floor` cleanly without evicting `IdleClass` or `Prefix`.
    /// - 3B: `Partial` bank with zero post-yield slot growth, zero standing
    ///   pressure (`held_now <= bank_hold_ceiling`), and ample pre-existing
    ///   elastic bank slots above `floor` MUST NOT lock out restore.
    #[test]
    fn o8_b5_subbug3_pressure_yielded_drafter_never_locked_out_by_whole_or_partial_bank_growth() {
        use super::RUNTIME_YIELD_REPROBE_BASE_STEPS;
        use crate::domain::{ProgramFamily as _, ReservationLane};
        use crate::domain::fixtures::{banked_drafted, loaded, misses_at, price_growth};
        use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

        // --- 3A: `Whole` bank growth after `pressure_yielded` ---
        {
            let (directory, _, mut head_fixture, _) =
                loaded::drafted("o8-b5-subbug3a-whole-bank-unlock-no-lockout");
            let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 4, 3);
            let unified_ledgers = domain.resources.ledgers().clone();
            let ledger = unified_ledgers.device().clone();
            let (split_ledgers, host_ledger) =
                unified_ledgers.with_split_host_store(1 << 30, 1 << 30);

            domain.detach_reclaimers();
            head_fixture.detach_reclaimers();
            std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
            domain.family.head_bound.set(false);
            domain.attach_reclaimers();
            domain.set_test_ledgers(split_ledgers);

            domain.bind_component(ReservationLane::Head).unwrap();
            price_growth(&mut domain, &mut bindings, misses_at(2, 10));
            let drafter_bytes = domain
                .head_component
                .resident_device_bytes(&ledger.store());
            assert!(drafter_bytes > 0);

            // Warm `IdleClass` + `Prefix` to prove restore shrinks `Bank` first without evicting them.
            let gs_bytes = (drafter_bytes / 2).max(4096);
            let prefix_bytes = (drafter_bytes / 4).max(4096);
            domain.with_family_mut(|f| {
                f.prefill_arena_bytes = gs_bytes;
            });
            let warm_op = crate::operation::Operation::Forward {
                request: crate::operation::RequestId::admitted(),
                kind: crate::operation::WorkKind::Prefill,
                tokens: vec![crate::TokenId(1); 64],
                position: 0,
                conditioning: None,
                demand: crate::batching::Demand::NONE,
                select: Vec::new(),
                front: Vec::new(),
                prime: None,
                chain: None,
                committed: 64,
            };
            domain.open_group(&mut bindings, &[warm_op]).unwrap();
            domain.close_group().unwrap();
            ledger.reclaim_kinds(
                u64::MAX,
                crate::memory::ledger::ReliefBoundary::Idle,
                |kind| kind == CacheKind::Spare,
            );
            let prefix_cache = ledger
                .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
                .expect("prefix fits");
            prefix_cache.value(Value::NONE);
            domain.served.borrow_mut().decode_steps = 100;
            domain.value_cache(None).unwrap();

            // Pressure yield (`pressure_yielded = true`).
            domain
                .yield_drafter_under_pressure(&mut bindings, "test whole bank lockout")
                .unwrap();
            assert!(domain.drafter_is_runtime_yielded());
            assert!(domain.drafter_yield.is_pressure_yielded());
            assert!(domain.head_component.is_parked());

            // Elastic bank expands into freed VRAM and reaches `Whole` (`3 -> 4`).
            assert_eq!(
                domain
                    .follow_cache_targets(&mut bindings, wake(), wake())
                    .unwrap(),
                Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
            );
            while domain.advance_expert_bank(wake()).unwrap().is_none() {}
            assert_eq!(domain.family.expert_bank().unwrap().slots(), 4);
            assert!(domain.is_bank_whole_resident(domain.family.expert_bank().unwrap()));

            // Pin `held_now` right at `bank_hold_ceiling` (`0` free room — 24/32 GB VRAM).
            let ceiling = ledger.estimate().bank_hold_ceiling();
            let limit = ledger
                .estimate()
                .cap()
                .map_or(ceiling, |cap| ceiling.min(cap));
            let take = limit.saturating_sub(ledger.estimate().held_now());
            let _pinned = (take > 0).then(|| {
                ledger
                    .change(|keeping| {
                        ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, take)
                    })
                    .expect("pin filler fits")
            });
            domain.value_cache(None).unwrap();
            assert_eq!(
                ledger.estimate().held_now(),
                ledger.estimate().bank_hold_ceiling()
            );

            // Past `next_reprobe_at_steps`: MUST NOT be permanently locked out!
            domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
            domain.maybe_open_drafter_reprobe_at_idle();
            assert!(
                !domain.drafter_is_runtime_yielded(),
                "Sub-Bug 3A: pressure_yielded drafter MUST NOT be permanently locked out when bank grew to Whole"
            );
            assert!(
                domain.drafter_yield.restore_bank_reclaim_bytes() >= drafter_bytes,
                "Sub-Bug 3A: restore must budget elastic bank reclaim covering drafter_bytes"
            );

            // Restoring the drafter shrinks `Bank` cleanly without evicting `IdleClass` / `Prefix`.
            domain.bind_component(ReservationLane::Head).unwrap();
            assert!(domain.family.head_is_bound());
            assert!(!domain.head_component.is_parked());
            assert_eq!(host_ledger.estimate().committed(), 0);
            assert!(
                domain.family.expert_bank().unwrap().slots() < 4,
                "Sub-Bug 3A: restoring pressure-yielded drafter must shrink Whole bank back above floor"
            );
            assert_eq!(domain.served.borrow().idle_class_evictions, 0);
            assert!(domain.idle_class.held_places().is_some());
            assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

            drop(_pinned);
            drop(prefix_cache);
            drop(domain);
            drop(head_fixture);
            let _ = std::fs::remove_dir_all(directory);
        }

        // --- 3B: `Partial` bank with zero post-yield growth and ample slots above `floor` ---
        {
            let (directory, _, mut head_fixture, _) =
                loaded::drafted("o8-b5-subbug3b-partial-bank-preexisting-slots-no-lockout");
            let (mut domain, mut bindings) = banked_drafted(seismic::BackendName::Cpu, 8, 4);
            let row = bank_row(&domain);
            let ledger = domain.resources.ledgers().device().clone();
            let start = Instant::now();
            read(&ledger, start + Duration::from_millis(100));
            read(&ledger, start + Duration::from_millis(200));
            price_growth(&mut domain, &mut bindings, misses_at(2, 10));

            domain.detach_reclaimers();
            head_fixture.detach_reclaimers();
            std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
            domain.family.head_bound.set(false);
            domain.attach_reclaimers();
            domain.bind_component(ReservationLane::Head).unwrap();
            let drafter_bytes = domain
                .head_component
                .resident_device_bytes(&ledger.store());
            assert!(drafter_bytes > 0);

            // Pressure yield at `slots = 4` (`floor = 1` -> 3 elastic slots above floor).
            domain
                .yield_drafter_under_pressure(&mut bindings, "test partial pre-existing slots")
                .unwrap();
            assert!(domain.drafter_yield.is_pressure_yielded());

            // Bank shrinks `4 -> 2` during pressure, then regrows `2 -> 4` once
            // pressure clears (`current_slots == 4`, same as at yield).
            let reclaimed = ledger.reclaim_kinds(
                2 * row,
                crate::memory::ledger::ReliefBoundary::Idle,
                |ck| ck == CacheKind::Bank,
            );
            assert!(reclaimed >= 2 * row);
            assert_eq!(domain.family.expert_bank().unwrap().slots(), 2);

            let room_for_4 = ledger
                .estimate()
                .bank_hold_ceiling()
                .saturating_sub(ledger.estimate().held_now())
                .saturating_sub(2 * row);
            let filler_4 = ledger
                .change(|keeping| {
                    ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, room_for_4)
                })
                .expect("filler fits");
            assert_eq!(
                domain
                    .follow_cache_targets(&mut bindings, wake(), wake())
                    .unwrap(),
                Followed::Grew(BankStep::Begun(crate::planning::BankTier::Bank)),
            );
            while domain.advance_expert_bank(wake()).unwrap().is_none() {}
            assert_eq!(domain.family.expert_bank().unwrap().slots(), 4);
            drop(filler_4);

            // Pin `held_now == bank_hold_ceiling` (zero standing pressure, 0 free room,
            // 3 elastic slots above floor >= drafter_bytes).
            let held_at_4 = ledger.estimate().held_now();
            ledger.read(
                ledger.sampled(start + Duration::from_millis(300)),
                Reading::device(held_at_4, 0, NO_LAG),
            );
            domain.served.borrow_mut().decode_steps += RUNTIME_YIELD_REPROBE_BASE_STEPS;
            assert!(
                domain.drafter_fits_without_pressure(),
                "Sub-Bug 3B: drafter_fits_without_pressure must credit pre-existing elastic bank slots above floor when standing pressure cleared"
            );
            domain.maybe_open_drafter_reprobe_at_idle();
            assert!(
                !domain.drafter_is_runtime_yielded(),
                "Sub-Bug 3B: idle re-probe must open using pre-existing elastic bank slots above floor"
            );

            drop(domain);
            drop(head_fixture);
            let _ = std::fs::remove_dir_all(directory);
        }
    }

/// Regression test for Bug #10 Part 4: when `IdleClass` (`GraphSlots`) was
/// ALREADY yielding at refusal time (`idle_class_yielded == true`),
/// `select_bank_move` must stay latched (forbidding the `true -> true` 70 ms
/// per-token retry spin), while still reopening on a genuine `false -> true`
/// valuation flip and isolating store-scoped `idle_class_bytes` per tier.
#[test]
fn growth_refusal_does_not_spin_when_idle_class_was_already_yielding_at_refusal() {
    use crate::domain::{BankHolding, GrowthRefusal};
    use crate::experts::derived::{BankMove, BankShape, HoldingTarget};
    use crate::memory::ledger::{CacheKind, CommittedKind, Value};
    use crate::planning::BankTier;

    let slot_bytes: u64 = 16 << 20;
    let block_bytes: u64 = 8 << 20;
    let idle_bytes: u64 = 2 * block_bytes;
    let t0 = Instant::now();
    let (device, host) = discrete_ledgers(t0);
    let available = block_bytes + idle_bytes + block_bytes;
    let t1 = t0 + Duration::from_millis(50);
    device.read(device.sampled(t1), Reading::device(TOTAL, available, NO_LAG));
    let t2 = t1 + Duration::from_millis(50);
    device.read(device.sampled(t2), Reading::device(TOTAL, available, NO_LAG));

    let bank_cache = device
        .cache(CacheKind::Bank, block_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("bank cache fits");
    let graph_slots = device
        .cache(CacheKind::GraphSlots, idle_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("graph slots cache fits");
    // GraphSlots is ALREADY yielding to Bank when refusal is recorded!
    bank_cache.value(Value::recompute(10.0, 1, std::num::NonZeroU64::new(block_bytes).unwrap()));
    graph_slots.value(Value::recompute(0.001, 1, std::num::NonZeroU64::new(idle_bytes).unwrap()));
    let est = device.estimate();
    assert!(est.graph_slots_yield_to_bank());

    let mut refused = [None; BankTier::COUNT];
    refused[BankTier::Bank.index()] = Some(GrowthRefusal::record(
        None,
        &est,
        BankTier::Bank,
        64,
        idle_bytes,
        t2,
    ));
    assert!(refused[BankTier::Bank.index()].unwrap().idle_class_yielded);

    let ledger_of = |tier| match tier {
        BankTier::Bank => &device,
        BankTier::Host => &host,
    };
    let experts = HoldingTarget {
        holding: BankHolding::Experts,
        tier: BankTier::Bank,
        at: 64,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 8, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    let no_pause = [0.0; BankTier::COUNT];
    let mut idle_dev = [0u64; BankTier::COUNT];
    idle_dev[BankTier::Bank.index()] = idle_bytes;

    // `true -> true`: MUST stay latched even though `target_bytes > free_headroom`
    // and `idle_bytes > 0`!
    assert_eq!(
        super::select_bank_move(&[(&experts, 75)], ledger_of, &refused, &no_pause, &idle_dev, false, t2),
        None,
        "true -> true yielding GraphSlots must stay latched (no 70 ms retry spin)"
    );

    // Store-scoping check: device `IdleClass` bytes (`idle_dev[Bank] > 0`,
    // `idle_dev[Host] == 0`) must NEVER reopen a `BankTier::Host` refusal even
    // if `Host` has `idle_class_yielded == false` and yielding `GraphSlots`.
    // Pin host `pinned_free()` below the 11-slot (176 MiB) target so
    // `growth_releases_idle_class` genuinely depends on host-store `IdleClass`.
    let host_bank = host
        .cache(CacheKind::Bank, block_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("host bank fits");
    let host_graph = host
        .cache(CacheKind::GraphSlots, idle_bytes, crate::memory::ledger::Reclaim::Unbacked)
        .expect("host graph fits");
    let host_filler_bytes = host.estimate().pinned_free().saturating_sub(block_bytes);
    let host_filler = host
        .change(|k| host.claim_at(&k.claims(), None, CommittedKind::Load, host_filler_bytes))
        .expect("host filler fits");
    host_bank.value(Value::recompute(10.0, 1, std::num::NonZeroU64::new(block_bytes).unwrap()));
    host_graph.value(Value::recompute(0.001, 1, std::num::NonZeroU64::new(idle_bytes).unwrap()));
    refused[BankTier::Host.index()] = Some(GrowthRefusal::record(
        None,
        &host.estimate(),
        BankTier::Host,
        64,
        0,
        t2,
    ));
    let host_target = HoldingTarget {
        holding: BankHolding::Host,
        tier: BankTier::Host,
        at: 64,
        owed: 0,
        prefill_reserve: 0,
        device_headroom: None,
        shape: BankShape::new(block_bytes, 0, 512, 512),
        charge: Box::new(move |slots| slots * slot_bytes),
    };
    assert_eq!(
        super::select_bank_move(&[(&host_target, 75)], ledger_of, &refused, &no_pause, &idle_dev, false, t2),
        None,
        "device-store IdleClass bytes must not unlock a Host-tier GrowthRefusal"
    );

    // Genuine `false -> true` valuation flip on Host with Host-store IdleClass
    // bytes DOES reopen the latch once `idle_host[Host] > 0`.
    let mut idle_host = [0u64; BankTier::COUNT];
    idle_host[BankTier::Host.index()] = idle_bytes;
    assert_eq!(
        super::select_bank_move(&[(&host_target, 75)], ledger_of, &refused, &no_pause, &idle_host, false, t2),
        Some((BankHolding::Host, BankMove::Grow { to: 75 })),
        "false -> true valuation flip with same-store IdleClass bytes must still reopen latch"
    );

    drop(host_filler);
    drop(host_graph);
    drop(host_bank);
    drop(graph_slots);
    drop(bank_cache);
}

/// Regression test for Bug #10 Part 3: `grow_expert_bank` clamped fallback must:
/// 1. First clamp to `immediate_headroom + idle_bytes_in_store` when full `to`
///    deferred on an `AtFloor` `Prefix` reclaimer while yielding `IdleClass`
///    (`GraphSlots`) exists in the same store, so `AtFloor` `Prefix` never
///    strands yielding `IdleClass`.
/// 2. Never add non-fungible `bank_spare()` into `immediate_headroom` on the
///    fallback clamp.
#[test]
fn grow_expert_bank_clamped_fallback_ignores_non_fungible_bank_spare_and_reclaims_idle_class_past_at_floor_prefix() {
    use crate::domain::fixtures::{misses_by, price_growth};
    use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, ReclaimOutcome, Value};

    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 6, 2);
        let row = bank_row(&domain);
        let ledger = domain.resources.ledgers().device().clone();
        let start = Instant::now();
        let total = 8 * (1u64 << 30);
        let read_wddm = |at: Instant| {
            let alloc = ledger.estimate().allocated();
            ledger.read(
                ledger.sampled(at),
                Reading::device(total, total.saturating_sub(alloc), NO_LAG)
                    .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
            );
        };
        read_wddm(start + Duration::from_millis(100));
        read_wddm(start + Duration::from_millis(200));

        // 1. Hold 1 * row of retired `IdleClass` (`GraphSlots`, yielding to Bank)
        //    + 1 * row of pinned `AtFloor` `Prefix` (also yielding to Bank) +
        //    `1 * row` of free room inside `bank_budget()`.
        //    Total derived target = `2 -> 5` (`3 * row`: 1 free + 1 IdleClass + 1 Prefix).
        //    Full `to = 5` defers because `Prefix` returns `AtFloor`; clamped
        //    fallback MUST try `immediate_headroom + idle_bytes_in_store` (`2 -> 4`,
        //    `2 * row`) and reclaim `IdleClass` instead of stranding at `3` (`1 * row`)!
        let idle_claim = ledger
            .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::GroupClass, row))
            .expect("idle claim fits");
        ledger
            .change(|_| idle_claim.entry().take(&idle_claim.entry().change(), row, seismic::memory::Wiring::Pageable))
            .expect("idle allocates");
        domain.idle_class.idle(None, vec![idle_claim]);
        domain.value_idle_class();

        let pinned_prefix = crate::memory::ledger::LocalReclaimer::new(|_, _| {
            Ok(ReclaimOutcome::AtFloor)
        });
        let prefix_bytes = row + ledger.estimate().cache_of(CacheKind::Spare);
        let prefix = ledger
            .cache(
                CacheKind::Prefix,
                prefix_bytes,
                Reclaim::Backed(
                    std::sync::Arc::downgrade(&pinned_prefix)
                        as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
                ),
            )
            .expect("prefix fits");
        prefix.value(Value::recompute(0.000_001, 1, std::num::NonZeroU64::new(prefix_bytes).unwrap()));

        let filler_bytes = ledger.estimate().bank_free().saturating_sub(row);
        let filler = ledger
            .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, filler_bytes))
            .expect("filler fits");
        ledger
            .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
            .expect("filler allocates");
        read_wddm(start + Duration::from_millis(300));

        price_growth(&mut domain, &mut bindings, misses_by(10, &[(1, 4), (3, 4)]));
        domain.served.borrow_mut().decode_steps = 500;
        domain.value_cache(None).unwrap();
        assert!(ledger.estimate().prefix_yields_to_bank());
        assert!(ledger.estimate().graph_slots_yield_to_bank());
        assert_eq!(domain.idle_class.bytes_in(&ledger.store()), row);

        let step = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(
            matches!(step, Followed::Grew(BankStep::Begun(_))),
            "{backend:?}: must reclaim yielding IdleClass past AtFloor Prefix and begin 2 -> 4 ({step:?})"
        );
        for _ in 0..16 {
            if domain.advance_expert_bank(wake()).unwrap().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            domain.expert_residency().unwrap().unwrap().slots,
            4,
            "{backend:?}: clamped fallback must reclaim IdleClass and land at 4 slots (1 free + 1 IdleClass), not strand at 3"
        );
        assert_eq!(
            domain.idle_class.bytes_in(&ledger.store()),
            0,
            "{backend:?}: yielding IdleClass must have been reclaimed"
        );

        // 2. With 0 immediate headroom, 0 IdleClass, and only an AtFloor Prefix,
        //    even if `bank_spare()` were non-zero, `grow_expert_bank` fallback
        //    must NOT try to grow past `limit - max(held_now, physical_resident)`.
        assert_eq!(ledger.estimate().bank_free(), 0);
        let step_none = domain
            .follow_cache_targets(&mut bindings, wake(), wake())
            .unwrap();
        assert!(
            !matches!(step_none, Followed::Grew(BankStep::Begun(_))),
            "{backend:?}: zero immediate headroom with only AtFloor Prefix must not begin doomed growth ({step_none:?})"
        );

        drop(prefix);
        drop(filler);
    }
}

/// Dense (non-banked) resident models on Windows WDDM (`WddmLocal`) must also
/// run over-ceiling relief in `follow_cache_targets()` when DWM/apps squeeze
/// live DXGI headroom below `wddm_local_cache_reserve`: yielding any
/// runtime-yieldable optional `Drafter` before touching warm `GraphSlots` or
/// `Prefix`, and then reclaiming `GraphSlots` / `Prefix` if pressure persists.
/// Non-WDDM dense models (e.g. Linux `Fixed`) must not falsely evict caches
/// when sitting inside `budget()`.
#[test]
fn wddm_dense_resident_follow_cache_targets_reclaims_caches_and_yields_drafter() {
    use crate::domain::ReservationLane;
    use crate::domain::family::ProgramFamily;
    use crate::domain::fixtures::{limits, loaded, unbanked_dflash_fixture};
    use crate::memory::ledger::{CacheKind, CommittedKind, Reclaim, Value};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 16 * GIB;

    let (directory, _, mut head_fixture, _) = loaded::drafted("wddm-dense-resident-relief");
    let (mut domain, mut bindings) = unbanked_dflash_fixture(limits(64, 1, false), 5);
    assert!(
        domain.family.expert_bank().is_none(),
        "precondition: dense resident fixture must carry no expert bank"
    );

    let ledger = domain.resources.ledgers().device().clone();
    let start = Instant::now() + Duration::from_secs(1);
    let read_wddm = |at: Instant, live_budget: u64| {
        let alloc = ledger.estimate().allocated();
        let free = live_budget.saturating_sub(alloc);
        ledger.read(
            ledger.sampled(at),
            Reading::device(TOTAL, free, NO_LAG)
                .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
        );
    };
    read_wddm(start + Duration::from_millis(100), TOTAL);
    read_wddm(start + Duration::from_millis(200), TOTAL);

    // Attach and bind a real non-zero-byte runtime-yieldable drafter.
    domain.detach_reclaimers();
    head_fixture.detach_reclaimers();
    std::mem::swap(&mut domain.head_component, &mut head_fixture.head_component);
    domain.family.head_bound.set(false);
    domain.attach_reclaimers();
    domain.bind_component(ReservationLane::Head).unwrap();
    let drafter_bytes = domain
        .head_component
        .resident_device_bytes(&ledger.store());
    assert!(drafter_bytes > 0);
    assert!(domain.drafter_is_runtime_yieldable());

    // Populate warm `IdleClass` (`GraphSlots`) and `Prefix` caches, plus
    // committed weights bringing total holdings right to the WDDM safe ceiling.
    let gs_bytes = (drafter_bytes / 2).max(4096);
    let prefix_bytes = (drafter_bytes / 2).max(4096);
    domain.with_family_mut(|f| {
        f.prefill_arena_bytes = gs_bytes;
    });
    let warm_op = crate::operation::Operation::Forward {
        request: crate::operation::RequestId::admitted(),
        kind: crate::operation::WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); 64],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        front: Vec::new(),
        prime: None,
        chain: None,
        committed: 64,
    };
    domain.open_group(&mut bindings, &[warm_op]).unwrap();
    domain.close_group().unwrap();
    let prefix_holder: std::rc::Rc<std::cell::RefCell<Option<crate::memory::ledger::Cached>>> =
        std::rc::Rc::new(std::cell::RefCell::new(None));
    let prefix_weak = std::rc::Rc::downgrade(&prefix_holder);
    let prefix_reclaimer: std::sync::Arc<dyn crate::memory::ledger::CacheReclaimer> =
        crate::memory::ledger::LocalReclaimer::new(move |_need, boundary| {
        if boundary == crate::memory::ledger::ReliefBoundary::InFlight {
            return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
        }
        let Some(slot) = prefix_weak.upgrade() else {
            return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
        };
        let freed = slot.borrow_mut().take().map_or(0, |c| c.bytes());
        Ok(if freed > 0 {
            crate::memory::ledger::ReclaimOutcome::Reclaimed(freed)
        } else {
            crate::memory::ledger::ReclaimOutcome::AtFloor
        })
    });
    let prefix_cache = ledger
        .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Backed(std::sync::Arc::downgrade(&prefix_reclaimer)))
        .expect("prefix cache fits");
    prefix_cache.value(Value::recompute(
        10.0,
        1,
        std::num::NonZeroU64::new(prefix_bytes).unwrap(),
    ));
    *prefix_holder.borrow_mut() = Some(prefix_cache);
    let filler_bytes = ledger
        .estimate()
        .wddm_resident_budget()
        .saturating_sub(ledger.estimate().held_now());
    let filler = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, filler_bytes))
        .expect("filler fits wddm_resident_budget");
    ledger
        .change(|_| filler.entry().take(&filler.entry().change(), filler_bytes, seismic::memory::Wiring::Pageable))
        .expect("filler allocates");
    read_wddm(start + Duration::from_millis(300), TOTAL);
    assert_eq!(ledger.estimate().wddm_resident_reserve_excess(), 0);
    assert!(domain.idle_class.held_places().is_some());

    // 1. Negative control: non-WDDM (`Fixed` 512 MiB elastic reserve) dense
    //    model sitting above `bank_hold_ceiling` but inside `budget()` must NOT
    //    evict `Drafter`, `GraphSlots`, or `Prefix`.
    let held_now = ledger.estimate().held_now();
    ledger.read(
        ledger.sampled(start + Duration::from_millis(350)),
        Reading::device(
            TOTAL,
            (held_now + 256 * MIB).saturating_sub(ledger.estimate().allocated()),
            NO_LAG,
        )
        .with_cache_reserve(512 * MIB)
        .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::Fixed),
    );
    assert_eq!(
        domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
        Followed::Holds
    );
    assert!(
        !domain.drafter_is_runtime_yielded(),
        "non-WDDM dense model inside budget() must not yield drafter"
    );
    assert!(
        domain.idle_class.held_places().is_some(),
        "non-WDDM dense model inside budget() must not evict IdleClass"
    );
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), prefix_bytes);

    // 2a. WDDM DWM squeeze (`drafter_bytes / 2` over dense WDDM resident ceiling):
    //     yields the optional drafter FIRST while keeping warm `IdleClass` and `Prefix`.
    let wddm_reserve = crate::memory::supply::wddm_local_resident_reserve(TOTAL);
    let mild_squeeze = held_now
        .saturating_sub((drafter_bytes / 2).max(1))
        .saturating_add(wddm_reserve);
    read_wddm(start + Duration::from_millis(400), mild_squeeze);
    assert!(ledger.estimate().held_now() > ledger.estimate().wddm_resident_budget());
    assert_eq!(
        domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
        Followed::Holds
    );
    assert!(
        domain.drafter_is_runtime_yielded(),
        "dense WDDM model must yield optional drafter under WDDM over-ceiling pressure"
    );
    assert!(
        domain.idle_class.held_places().is_some(),
        "yielding optional drafter alone should spare warm IdleClass"
    );
    assert_eq!(
        ledger.estimate().cache_of(CacheKind::Prefix),
        prefix_bytes,
        "yielding optional drafter alone should spare retained Prefix"
    );

    // 2b. Deeper WDDM squeeze after drafter is yielded: reclaims any remaining
    //     `Spare`, `GraphSlots`, and `Prefix`, and keeps
    //     `drafter_fits_without_pressure() == false`.
    let est_after_drafter = ledger.estimate();
    let held_after_drafter = est_after_drafter.held_now();
    let spare_after_drafter = est_after_drafter.cache_of(CacheKind::Spare);
    let gs_actual = est_after_drafter.cache_of(CacheKind::GraphSlots);
    let deep_squeeze = held_after_drafter
        .saturating_sub(
            spare_after_drafter
                .saturating_add(gs_actual.max(gs_bytes))
                .saturating_add(prefix_bytes),
        )
        .saturating_add(wddm_reserve);
    let after_yield = Instant::now().max(start) + Duration::from_secs(2);
    read_wddm(after_yield, deep_squeeze);
    assert!(ledger.estimate().held_now() > ledger.estimate().wddm_resident_budget());
    assert_eq!(
        domain.follow_cache_targets(&mut bindings, wake(), wake()).unwrap(),
        Followed::Holds
    );
    assert_eq!(
        ledger.estimate().cache_of(CacheKind::Prefix),
        0,
        "dense WDDM model must reclaim Prefix under sustained WDDM squeeze"
    );
    assert!(
        !domain.drafter_fits_without_pressure(),
        "dense WDDM drafter restore probe must respect WDDM resident ceiling (zero oscillation)"
    );

    drop(filler);
    drop(prefix_holder);
    drop(prefix_reclaimer);
    drop(head_fixture);
    drop(directory);
}
