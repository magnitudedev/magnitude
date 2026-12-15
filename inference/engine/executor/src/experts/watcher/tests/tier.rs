use crate::experts::layout::RouteHeader;
use super::*;

/// A refill after the last step ended graces its victims through a step the
/// device is past, which no later retirement of the frontier reaches until
/// the next step: they are ready at once.
#[test]
fn a_refill_past_the_last_step_leaves_no_grace() {
    let harness = layered("refill-past", EXPERTS, 12, 3, 4 + 4);
    harness.demand_step(4);
    // The store starts empty: the refill's one victim is the demand's
    // landing, which residency must have retired, kept and no longer its
    // request's answer, so its grace ends with the step it answered.
    harness.retired();
    harness.tier_ready();
    let mut state = residency::lock(&harness.watcher.state);
    let mut grants = Vec::new();
    for expert in 0..EXPERTS {
        if let crate::experts::host_records::Claim::Taken(grant) = state.core.directory.claim_landing(0, expert, 0, crate::experts::host_records::Taking::Out, crate::experts::host_records::Refuses) {
            grants.push(grant);
        }
        if state.core.directory.refill_short() {
            break;
        }
    }
    assert!(state.core.directory.refill_short(), "the claims left the reserve short");
    state.refill_tier();
    assert!(!state.core.directory.refill_short(), "the refill made the reserve");
    assert_eq!(state.core.directory.host(0).graced(), 0, "graced through a step the device is past");
}

/// A host tier with a record for every expert keeps every expert its
/// steps' misses land, each record's bytes its expert's from the file: once
/// two steps have missed every expert, a step's route names nothing
/// absent, every choice the bank lacks served from the tier, and the tier
/// keeps them all, with no reserve unmapped. No expert can then be absent:
/// the next gap sets the layer's resolved word, its group not whole, so its
/// landing launch and the wait's park are left out of every step.
#[test]
fn a_tier_of_every_expert_keeps_every_expert_its_misses_land() {
    // No staging beyond a request's own, so the cover reads nothing and
    // every expert lands by a miss.
    let harness = lending("complete", EXPERTS, 2, 1, STAGING, DECODE, EXPERTS as u32, Placer::Tier, false);
    for experts in [[0, 1, 2, 3], [4, 5, 6, 7]] {
        harness.request(&experts).complete().unwrap();
    }
    harness.tiering(0, &(0..EXPERTS).collect::<Vec<_>>());
    let step = harness.step();
    let sources = harness.route_at(&step, 0, &[1, 5, 7]);
    assert!(sources.iter().all(|&source| source < -1), "every choice served from the tier: {sources:?}");
    step.complete().unwrap();
    assert!((0..EXPERTS).all(|expert| harness.in_tier(0, expert).is_some()), "the tier keeps every expert");
    let policy = &harness.layers[0].5;
    until(policy, magnitude_kernels::entries::constants::POLICY_RESOLVED as usize, 1);
    assert_eq!(policy.load(magnitude_kernels::entries::constants::POLICY_WHOLE as usize), 0, "a bank of two records is not whole");
}

/// A host tier with a record for every expert is covered from the bank's
/// open on, before any step, each record's bytes its expert's from the
/// file: a step's route then names nothing absent, every choice the bank
/// lacks served from the tier.
#[test]
fn a_tier_of_every_expert_is_covered_before_any_step() {
    // Staging records beyond the demand reserve and a layer's hints, which
    // the cover reads into.
    let harness = lending("covered", EXPERTS, 2, 1, 3 * STAGING, DECODE, EXPERTS as u32, Placer::Tier, false);
    harness.tiering(0, &(0..EXPERTS).collect::<Vec<_>>());
    let step = harness.step();
    let sources = harness.route_at(&step, 0, &[1, 5, 7]);
    assert!(sources.iter().all(|&source| source < -1), "every choice served from the tier: {sources:?}");
    step.complete().unwrap();
}

/// On unified memory (`Placer::Bank`), a group whose records cover every
/// expert outside lent records (such as a 100%-resident draft group inside a
/// partial multi-group bank) is covered from the bank's open on, before any
/// step, reaching `POLICY_RESOLVED == 1` so serving never suffers exposed
/// cold-storage misses on already-allocated resident slots.
#[test]
fn a_bank_group_of_every_expert_is_covered_before_any_step() {
    let harness = lending("bank-covered", EXPERTS, EXPERTS as u64, 1, 3 * STAGING, DECODE, EXPERTS as u32, Placer::Bank, false);
    harness.watcher.shared().wait_covered().expect("cover completes on Placer::Bank");
    let policy = &harness.layers[0].5;
    until(policy, magnitude_kernels::entries::constants::POLICY_RESOLVED as usize, 1);
    let step = harness.step();
    let sources = harness.route_at(&step, 0, &[1, 5, 7]);
    assert!(sources.iter().all(|&source| source < -1), "every choice served from the covered bank: {sources:?}");
    step.complete().unwrap();
}

/// A traffic hold cancels the cover's reads no worker has taken
/// (`Prefetch::cancel_cover`), so it waits only for the reads that run: it
/// turns quiet while the cover's queue stands behind others, each cancelled
/// read freeing its staging record. The cover, paused rather than ended,
/// reads its experts again once the hold ends.
#[test]
fn a_traffic_hold_cancels_the_covers_queued_reads() {
    let _alone = alone();
    // The line stands before the bank opens, so every cover read queues
    // behind it.
    let ahead = Ahead::queue("cover-hold-ahead");
    let harness = lending("cover-hold", EXPERTS, 2, 1, 3 * STAGING, DECODE, EXPERTS as u32, Placer::Tier, false);
    let shared = harness.watcher.shared().clone();
    let outstanding = || residency::lock(&harness.watcher.state).prefetch.outstanding();
    eventually("the cover never read ahead", outstanding);
    let hold = shared.hold_traffic();
    shared.wait_traffic_quiet().unwrap();
    assert!(!outstanding(), "every cover read queued was cancelled");
    assert_eq!(shared.cover(), crate::ExpertCover { begun: 1, reading: true }, "the hold pauses the cover");
    drop(hold);
    ahead.finish();
    harness.tiering(0, &(0..EXPERTS).collect::<Vec<_>>());
    eventually("the cover never ended", || !shared.cover().reading);
    assert_eq!(shared.cover().begun, 1, "one cover, paused and resumed");
}

/// A resize asked of residency cancels the cover's reads no worker has
/// taken (`Prefetch::cancel_cover`) whatever it asks, not only a traffic
/// hold: a shrink of the bank, which waits for the reads that run, is
/// answered while the cover's queue still stands behind others, never
/// after the queue drains. The cover, paused rather than ended, reads its
/// experts again once the line moves.
#[test]
fn a_resize_ask_cancels_the_covers_queued_reads() {
    let _alone = alone();
    // The line stands before the bank opens, so every cover read queues
    // behind it.
    let ahead = Ahead::queue("cover-resize-ahead");
    let harness = lending("cover-resize", EXPERTS, 2, 1, 3 * STAGING, DECODE, EXPERTS as u32, Placer::Tier, false);
    let shared = harness.watcher.shared().clone();
    let outstanding = || residency::lock(&harness.watcher.state).prefetch.outstanding();
    eventually("the cover never read ahead", outstanding);
    let asking = shared.clone();
    let shrink = std::thread::spawn(move || asking.shrink(Evicting::Landed, Candidates::one(1, vec![1]), None).map(drop));
    eventually("the shrink waited for the cover's queued reads", || shrink.is_finished());
    shrink.join().unwrap().expect("the shrink is planned");
    assert!(shared.cover().reading, "the ask pauses the cover");
    ahead.finish();
    harness.tiering(0, &(0..EXPERTS).collect::<Vec<_>>());
    eventually("the cover never ended", || !shared.cover().reading);
    assert_eq!(shared.cover().begun, 1, "one cover, paused and resumed");
}

/// End-to-end `HostOverflow` integration test (#460, #377): when pinned
/// `HostTier` is capped below total experts and pageable `HostOverflow` holds
/// the remaining capacity, idle warming populates `HostOverflow` round-robin
/// across layers without clogging pinned `HostTier`'s empty slots or flipping
/// full-tier cover state, and a demand miss for an overflow-resident expert
/// restores directly from pageable RAM with zero SSD reads, byte-exact payload,
/// and strict `HostTier ⊥ HostOverflow` disjointness.
#[test]
fn host_overflow_idle_warms_and_restores_demand_without_ssd_reads() {
    // 2 layers of `EXPERTS` (= 16 experts total), staging = `3 * STAGING`
    // (= 12, leaving cover room beyond demand reserve), pinned HostTier = 14
    // (> 12 reserve -> 2 kept slots, and < 16 total -> partial `!covers()`),
    // HostOverflow = 16 entries warmed round-robin across both layers while idle.
    let harness = lending("overflow-e2e", EXPERTS, 1, 2, 3 * STAGING, DECODE, 14, Placer::Tier, false);
    let shared = harness.watcher.shared().clone();
    eventually("initial partial tier settles cover=false", || !shared.cover().reading);
    let cover_before = shared.cover();
    shared.overflow().set_capacities(&[2 * EXPERTS]);
    shared.events().notify();

    // Wait until idle warming fills pageable HostOverflow across both layers.
    eventually("idle warmup populates HostOverflow beyond pinned HostTier", || {
        shared.overflow().held_entries() >= 2 * EXPERTS
    });
    // Pinned HostTier remains unclogged and cover state never flips.
    assert!(
        (0..2).all(|l| (0..EXPERTS).all(|e| harness.in_tier(l, e).is_none())),
        "HostOverflow idle warming must leave partial pinned HostTier empty for real prefill/decode seeding"
    );
    assert_eq!(
        shared.cover(),
        cover_before,
        "HostOverflow idle warming must never flip full-tier cover state or bump regime_epoch"
    );

    let e0 = (0..EXPERTS)
        .find(|&e| shared.overflow().contains((0, e)))
        .expect("layer 0 must be warmed in HostOverflow");
    let e1 = (0..EXPERTS)
        .find(|&e| shared.overflow().contains((1, e)))
        .expect("layer 1 must be warmed in HostOverflow");

    let _ = shared.overflow().take_request_summary();

    // Issue a real 2-layer decode demand step for overflow-resident experts:
    // Look::post skips NVMe read_demand and Decode::resume restores directly
    // from HostOverflow into pinned HostTier.
    let step = harness.step();
    harness.request_at(&step, 0, &[e0]);
    harness.request_at(&step, 1, &[e1]);
    step.complete().unwrap();

    let summary_after = shared.overflow().take_request_summary();
    assert!(
        summary_after.hits >= 2 && summary_after.bytes_saved > 0,
        "demand misses for overflow-resident experts must hit HostOverflow with 0 SSD reads: {summary_after:?}"
    );
    assert!(
        harness.in_tier(0, e0).is_some() && harness.in_tier(1, e1).is_some(),
        "restored experts must now be mapped in pinned HostTier"
    );
    assert!(
        !shared.overflow().contains((0, e0)) && !shared.overflow().contains((1, e1)),
        "restored experts must be removed from HostOverflow to keep HostTier ⊥ HostOverflow"
    );
    // Verify restored payload bytes match the stored file bytes exactly.
    harness.tiering(0, &[e0]);
    harness.tiering(1, &[e1]);
}

/// End-to-end eviction capture + zero-SSD restore test (#460, #377): when
/// pinned `HostTier` evicts a cold `Host::Kept` expert via `refill_tier`,
/// `capture_to_overflow` saves its converted bytes into `HostOverflow`, and a
/// subsequent demand request restores it from RAM with zero SSD reads and
/// byte-exact payload.
#[test]
fn host_overflow_captures_evicted_tier_record_and_restores_without_ssd_reads() {
    // 1 layer of `EXPERTS` (= 8) experts, staging = `STAGING` (= 4, so idle
    // warming has 0 room and every entry in HostOverflow comes strictly from
    // eviction capture!), pinned HostTier = `STAGING + 2` (= 6: 4 reserve + 2
    // kept), HostOverflow = 4 entries.
    let harness = lending("overflow-evict", EXPERTS, 1, 1, STAGING, DECODE, (STAGING + 2) as u32, Placer::Tier, false);
    let shared = harness.watcher.shared().clone();
    shared.overflow().set_capacities(&[4]);

    // Populate pinned HostTier via sequential demand requests exceeding its 2
    // non-reserve kept slots so `refill_tier` evicts early experts and captures
    // them into `HostOverflow`.
    harness.request(&[0, 1]).complete().unwrap();
    harness.request(&[2, 3]).complete().unwrap();
    harness.request(&[4, 5]).complete().unwrap();
    harness.request(&[6, 7]).complete().unwrap();

    // At least one evicted expert must now live in HostOverflow (absent from
    // pinned HostTier) via `capture_to_overflow`.
    let captured = (0..EXPERTS)
        .find(|&e| harness.in_tier(0, e).is_none() && shared.overflow().contains((0, e)))
        .expect("evicted HostTier expert must be captured into HostOverflow");

    let _ = shared.overflow().take_request_summary();
    harness.request(&[captured]).complete().unwrap();

    let summary = shared.overflow().take_request_summary();
    assert!(
        summary.hits >= 1 && summary.bytes_saved > 0,
        "re-demanding evicted expert must hit HostOverflow with 0 SSD reads: {summary:?}"
    );
    assert!(
        harness.in_tier(0, captured).is_some(),
        "restored expert must be mapped in pinned HostTier"
    );
    harness.tiering(0, &[captured]);
}

/// A host tier whose records keep every expert only with its lent records
/// leaves its layer unresolved: a prompt group's claim of a lent record
/// unmaps its expert mid-flight, so the decode step chained behind the group
/// finds it absent and requests the file, which a resolved layer's watcher
/// takes for an invariant violation and ends serving on ("step N requested
/// the file at layer L, whose experts cannot be absent").
#[test]
fn a_decode_step_behind_a_prompt_group_claiming_the_lent_records_is_served() {
    // Eight experts: six tier records beyond the conveyor's two lent ones,
    // which the misses land into once the six are taken.
    let harness = lending("lent-complete", EXPERTS, 2, 1, 3 * STAGING, Conveying::of(2), EXPERTS as u32 - 2, Placer::Tier, false);
    for experts in [[0, 1, 2, 3], [4, 5, 6, 7]] {
        harness.request(&experts).complete().unwrap();
    }
    harness.tiering(0, &(0..EXPERTS).collect::<Vec<_>>());
    let shared = harness.watcher.shared();
    // The turn that landed the last publishes the policy words next.
    std::thread::sleep(Duration::from_millis(50));
    let lent = (0..EXPERTS).filter(|&expert| harness.in_tier(0, expert).is_some_and(|record| record < 2)).collect::<Vec<_>>();
    assert_eq!(lent.len(), 2, "the misses kept two experts in the lent records");
    let mut steps = begin_as(&shared, &[(StepRoute::Grouped, LaunchWork::Prompt), (StepRoute::Decode, LaunchWork::Generation)], true).unwrap();
    let decode = steps.pop().unwrap().decoding([row(1000, None)].into_iter(), 0);
    steps.push(decode);
    harness.scratch(&steps[0], 0, &lent);
    eventually("the group never claimed the lent records", || lent.iter().all(|&expert| harness.in_tier(0, expert).is_none()));
    harness.request_at(&steps[1], 0, &lent);
    for step in steps {
        step.complete().unwrap();
    }
}

/// The host keeps a reserve of ready tier records: once landings leave
/// fewer ready than the staging records, it unmaps its kept records, first
/// in taking order (banked copies, then held alone, the least ranked: here
/// the least recently read, as no read yet carries), until the ready and the unmapped make the reserve, and no
/// more. The watcher learns a landing, and keeps the reserve, as it serves
/// a running step, so it takes only from the landings that have settled:
/// the two that leave the reserve short land after two settled ones. A
/// later step's route finds the kept ones in the tier map and the tier
/// serves them, requesting nothing.
#[test]
fn the_tier_keeps_a_reserve_of_ready_records() {
    let harness = hosted("tier-reserve", 4, STAGING + 2);
    let map = &harness.host.maps[0];
    harness.request(&[0, 1]).complete().unwrap();
    eventually("the first landings never settled", || harness.in_tier(0, 0).is_some() && harness.in_tier(0, 1).is_some());
    eventually("step 1 was never ranked", || harness.watcher.shared().telemetry.fed_all());
    // Two more landings push the store past its 2-record reserve, so refill
    // unmaps exactly two records and keeps two ready (refill's horizon ranking
    // order is directly tested by `a_tier_refill_evicts_by_its_own_horizon`).
    let step2 = harness.request(&[2, 3]);
    eventually("the reserve never unmapped two records", || {
        (0..4).filter(|&expert| map.load(expert) == -1).count() == 2
    });
    std::thread::sleep(Duration::from_millis(20));
    let (unmapped, survivors): (Vec<usize>, Vec<usize>) = (0..4).partition(|&expert| map.load(expert) == -1);
    assert_eq!(unmapped.len(), 2, "exactly two records are unmapped: {unmapped:?}");
    assert_eq!(survivors.len(), 2, "the reserve unmaps no more: {survivors:?}");
    assert!(survivors.iter().all(|&expert| harness.in_tier(0, expert).is_some()), "the reserve unmaps no more");
    step2.complete().unwrap();
    let step = harness.step();
    assert!(!harness.ask_at(&step, 0, &survivors), "the tier serves both");
    step.complete().unwrap();
    assert_eq!(harness.watcher.shared().costs().layers[0].hosted, 2);
}

/// Where the host places into the one store, every landing of an expert
/// (a demand's, a hint's, one revived from staging) claims it
/// through the store's records (`HostRecords::claim`), so no two land it
/// at once and a demand that finds one in flight waits for it: a store
/// short of every expert, whose reserve unmaps what the misses land while
/// staging keeps their bytes, under a run of steps each missing
/// experts drawn across the layer, answers every miss and fails no step.
/// The interleavings are the threads'; the claim's rule itself is
/// `host_records`' `a_claim_takes_a_record_only_for_a_lacked_expert`.
#[test]
fn every_landing_of_an_expert_claims_it_once_in_the_one_store() {
    let harness = lending("claims", EXPERTS, 6, 1, STAGING, DECODE, 6, Placer::Bank, false);
    // A fixed generator, so a failure replays.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..400 {
        let mut experts = Vec::new();
        while experts.len() < 3 {
            let expert = (next() % EXPERTS as u64) as usize;
            if !experts.contains(&expert) {
                experts.push(expert);
            }
        }
        let step = harness.request(&experts);
        if let Some(verdict) = harness.verdict(0, step.sequence()) {
            assert_eq!(verdict, Answer::Answered, "a miss failed");
        }
        step.complete().unwrap();
    }
}

/// A request waiting while the keeper's turn runs takes residency between
/// two of its jobs (`Residency::tend`), and finds it as at a turn's end.
/// Under a traffic hold beside the idle load, the turn's refill takes
/// victims the tier kept (graced through steps the device is past,
/// so ready at once), and its promotions find the hold in force: the
/// request, taking the lock after them, reads holdings already published
/// without the victims. It begins a step while it holds the
/// lock, which ends the hold's effect: the turn's hastening, after it,
/// reads the hold as it stands, so it hastens and leaves the traffic not
/// quiet, as the running step asks.
#[test]
fn a_request_between_a_turns_jobs_finds_residency_as_at_a_turns_end() {
    let harness = layered("turn-handoff", EXPERTS, 12, 3, 4 + 4);
    harness.demand_step(4);
    harness.tier_ready();
    let shared = harness.watcher.shared().clone();
    let state = harness.watcher.state.clone();
    let _hold = shared.hold_traffic();
    shared.wait_traffic_quiet().unwrap();
    // Claims that leave the reserve short, so the turn's refill graces
    // victims; kept until the turn ends.
    let grants = std::cell::RefCell::new(Vec::new());
    // What the tier keeps, alone or a banked copy not yet given up: the
    // refill's victims are either, banked ones first.
    let kept = |state: &residency::Residency| {
        let directory = &state.core.directory;
        (0..state.core.layers.len()).map(|layer| (0..EXPERTS).filter(|&expert| directory.in_tier(layer, expert)).count()).collect::<Vec<_>>()
    };
    let claimed = std::cell::RefCell::new(Vec::new());
    let short = |state: &mut residency::Residency, _: &mut residency::Turn, _: Option<&super::super::link::Copier>, _: Option<&crate::experts::directory::MissCurve>| {
        for expert in 0..EXPERTS {
            if let crate::experts::host_records::Claim::Taken(grant) = state.core.directory.claim_landing(0, expert, 0, crate::experts::host_records::Taking::Out, crate::experts::host_records::Refuses) {
                grants.borrow_mut().push(grant);
            }
            if state.core.directory.refill_short() {
                break;
            }
        }
        assert!(state.core.directory.refill_short(), "the claims left the reserve short");
        state.publish_held();
        *claimed.borrow_mut() = kept(state);
        true
    };
    // The request: waiting once the refill's and the promotions' jobs have
    // run, it takes the lock as the latter gives way, reads the holdings
    // and begins a step, before the hastening.
    let request = std::cell::RefCell::new(None);
    let wait = |held: &mut residency::Residency, _: &mut residency::Turn, _: Option<&super::super::link::Copier>, _: Option<&crate::experts::directory::MissCurve>| {
        assert_ne!(kept(held), *claimed.borrow(), "the refill took no victim the tier kept");
        let (requested, shared) = (state.clone(), shared.clone());
        let records = harness.layers.iter().map(|layer| layer.4.clone()).collect::<Vec<_>>();
        // Its own count, not any holder's: the load's request service is
        // counted too while it looks, and a turn that gave way to it alone
        // would run the hastening before this request begins its step.
        let counted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let waits = counted.clone();
        let thread = std::thread::spawn(move || {
            let held = residency::lock_counted(&requested, || waits.store(true, std::sync::atomic::Ordering::Release));
            let directory = &held.core.directory;
            let layers = 0..held.core.layers.len();
            let found = (layers.clone().map(|layer| directory.held_count(layer)).collect::<Vec<_>>(), layers.map(|layer| directory.alone(layer)).collect::<Vec<_>>());
            let step = begin(&shared, &[StepRoute::Decode], false).unwrap().pop().unwrap().decoding([row(1000, None)].into_iter(), 0);
            // Its route chooses nothing at every layer, published before
            // the lock is released, as a route publishes before any read.
            let base = (step.sequence() % WORDS.flight) as usize * WORDS.routing_words() as usize;
            for record in &records {
                record.store(base + RouteHeader::COUNT as usize, 0);
                record.store(base + RouteHeader::SEQUENCE as usize, super::super::steps::low_word(step.sequence()));
            }
            (shared.telemetry.holdings(), found, step)
        });
        eventually("the request never waited for residency", || counted.load(std::sync::atomic::Ordering::Acquire));
        *request.borrow_mut() = Some(thread);
        true
    };
    let turn = residency::Residency::TURN;
    residency::Residency::turn(&state, &[&short, turn[0], turn[1], &wait, turn[2], turn[3], turn[4]], None, None);
    let quiet = shared.traffic_quiet.load(std::sync::atomic::Ordering::Acquire);
    let (published, found, step) = request.into_inner().expect("the request ran").join().unwrap();
    assert_eq!(published, found, "the request read holdings the refill left unpublished");
    assert!(!quiet, "the turn called the traffic quiet while a step ran");
    drop(grants);
    step.complete().unwrap();
}

/// Background host-tier backing (`yield_active_steps == true`) proceeds
/// immediately before any step has ever run, debounces across the short gap
/// between consecutive decode steps (without acquiring while a burst is
/// active), acquires once the post-step idle window elapses, and incurs no
/// further debounce on subsequent slabs while continuously idle.
#[test]
fn backing_slot_debounces_after_step_end() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let debounce = crate::experts::watcher::BACKING_IDLE_DEBOUNCE;
    let harness = layered("backing-debounce", EXPERTS, 12, 3, 4 + 4);
    let shared = harness.watcher.shared().clone();
    let stop = Arc::new(AtomicBool::new(false));

    // 1. Before any step has run, backing_slot acquires immediately.
    let t0 = Instant::now();
    let slot = shared.backing_slot(&stop, true);
    assert!(slot.is_some(), "expected immediate backing slot before any step");
    assert!(
        t0.elapsed() < debounce / 2,
        "backing_slot must not wait for debounce before any step has run (elapsed {:?})",
        t0.elapsed()
    );
    drop(slot);

    // 2. Immediately after a step ends, backing_slot waits out the debounce
    //    window; if a new step starts within the window, it stays parked until
    //    that step ends and the full debounce window elapses continuously idle.
    let step1 = harness.step();
    drop(step1);

    let (tx, rx) = std::sync::mpsc::channel();
    let shared_bg = shared.clone();
    let stop_bg = stop.clone();
    let handle = std::thread::spawn(move || {
        let slot = shared_bg.backing_slot(&stop_bg, true);
        let acquired = slot.is_some().then(Instant::now);
        drop(slot);
        let _ = tx.send(acquired);
    });

    std::thread::sleep(debounce / 5);
    assert!(
        rx.try_recv().is_err(),
        "backing_slot must not acquire during the post-step debounce window"
    );

    // Next decode token arrives within the debounce window.
    let step2 = harness.step();
    std::thread::sleep(debounce + Duration::from_millis(20));
    assert!(
        rx.try_recv().is_err(),
        "backing_slot must stay parked while a new step is active"
    );

    let ended = Instant::now();
    drop(step2);

    let acquired_at = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("backing_slot must acquire after post-step idle debounce")
        .expect("backing_slot returned None without stop");
    handle.join().expect("backing_slot thread panicked");
    let waited = acquired_at.saturating_duration_since(ended);
    assert!(
        waited + Duration::from_millis(5) >= debounce,
        "backing_slot acquired too early after step2 ended: waited {waited:?}, debounce {debounce:?}"
    );

    // 3. Subsequent slabs while still continuously idle acquire immediately
    //    with no per-slab debounce penalty.
    let t1 = Instant::now();
    let slot2 = shared.backing_slot(&stop, true);
    assert!(slot2.is_some(), "expected immediate subsequent backing slot while idle");
    assert!(
        t1.elapsed() < debounce / 2,
        "subsequent slab while idle must not re-debounce (elapsed {:?})",
        t1.elapsed()
    );
    drop(slot2);
}

/// Overlapping `BackingSlot` guards (e.g. concurrent `BankTier::Bank` and
/// `BankTier::Host` growths on separate storage threads) must keep
/// `traffic_quiet()` false until every active guard has dropped.
#[test]
fn backing_slot_guards_keep_traffic_quiet_blocked_until_all_drop() {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let harness = layered("backing-slot-count", EXPERTS, 12, 3, 4 + 4);
    let shared = harness.watcher.shared();
    let stop = AtomicBool::new(false);

    // Acquire two overlapping backing slot guards before holding traffic.
    let slot_a = shared.backing_slot(&stop, false).expect("first backing slot");
    let slot_b = shared.backing_slot(&stop, false).expect("second overlapping backing slot");

    let _hold = shared.hold_traffic();
    // Wait briefly for the watcher turn to acknowledge the hold (`traffic_quiet`
    // flag set on the watcher side), while our backing guards still block quiet.
    let settle_until = Instant::now() + Duration::from_millis(50);
    while Instant::now() < settle_until {
        assert!(!shared.traffic_quiet(), "traffic must not report quiet while two backing slots are active");
        std::thread::sleep(Duration::from_millis(5));
    }

    // Dropping the first guard must NOT unblock traffic_quiet while the second
    // guard is still held.
    drop(slot_a);
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !shared.traffic_quiet(),
        "traffic must stay unquiet after one guard drops while another backing slot is still active"
    );

    // Dropping the second guard lets `wait_traffic_quiet()` complete immediately.
    drop(slot_b);
    shared
        .wait_traffic_quiet()
        .expect("traffic must become quiet once all backing slot guards drop");
    assert!(shared.traffic_quiet());
}

#[test]
fn configure_owned_experts_marks_mirror_policy_dirty_and_syncs_policy_dev() {

    let harness = hosted_mirrored("ep-mirror-policy", 4, STAGING + 2);
    let mirror = harness
        .watcher
        .shared()
        .mirror
        .as_ref()
        .expect("hosted_mirrored attaches a DeviceTableMirror");

    let read_policy_dev = || -> Vec<i32> {
        mirror
            .policy_dev(0)
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    mirror.sync_initial().unwrap();
    assert_eq!(mirror.sync().unwrap(), 0, "steady state after sync_initial must copy 0 tables");

    harness.watcher.configure_owned_experts(Some((1, 4))).unwrap();
    assert_eq!(
        mirror.sync().unwrap(),
        1,
        "configure_owned_experts must mark mirror policy dirty for discrete VRAM sync"
    );
    let words = read_policy_dev();
    assert_eq!(words[magnitude_kernels::entries::constants::POLICY_OWN_MASKED as usize], 1);
    assert_eq!(words[magnitude_kernels::entries::constants::POLICY_OWN_START as usize], 1);
    assert_eq!(words[magnitude_kernels::entries::constants::POLICY_OWN_END as usize], 4);
    assert_eq!(mirror.sync().unwrap(), 0);

    harness.watcher.configure_owned_experts(None).unwrap();
    assert_eq!(
        mirror.sync().unwrap(),
        1,
        "clearing EP ownership must mark mirror policy dirty again"
    );
    let words = read_policy_dev();
    assert_eq!(words[magnitude_kernels::entries::constants::POLICY_OWN_MASKED as usize], 0);
    assert_eq!(words[magnitude_kernels::entries::constants::POLICY_OWN_START as usize], 0);
    assert_eq!(words[magnitude_kernels::entries::constants::POLICY_OWN_END as usize], 0);
}
