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
    until(policy, constants::POLICY_RESOLVED as usize, 1);
    assert_eq!(policy.load(constants::POLICY_WHOLE as usize), 0, "a bank of two records is not whole");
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
    until(policy, constants::POLICY_RESOLVED as usize, 1);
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

/// A host tier short of a record for every expert reads nothing ahead of
/// use: there is no expert it must keep, so it fills by its misses and
/// hints, and its records stay ready for them.
#[test]
fn a_tier_short_of_every_expert_reads_nothing_ahead_of_use() {
    // Two layers' 16 experts in one group, its tier of 15 records.
    let harness = lending("not-covered", EXPERTS, 2, 2, 3 * STAGING, DECODE, 15, Placer::Tier, false);
    std::thread::sleep(Duration::from_millis(50));
    let kept = (0..2).flat_map(|layer| (0..EXPERTS).map(move |expert| (layer, expert)));
    let tiered = kept.filter(|&(layer, expert)| harness.in_tier(layer, expert).is_some()).count();
    assert_eq!(tiered, 0, "no expert is kept before a request");
    let resolved = |layer: usize| harness.layers[layer].5.load(constants::POLICY_RESOLVED as usize);
    let absentable = "a tier short of every expert leaves its layers' experts absentable";
    assert_eq!((resolved(0), resolved(1)), (0, 0), "{absentable}");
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
                record.store(base + constants::RING_COUNT as usize, 0);
                record.store(base + constants::RING_SEQUENCE as usize, super::super::steps::low_word(step.sequence()));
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
