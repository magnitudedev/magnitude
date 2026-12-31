use super::*;
use super::super::resize::Evicting;

/// The records of group 0's host tier a shrink may not evict now: in
/// flight, held, or lent (`Directory::host_evictions`).
fn unevictable(harness: &Harness) -> Vec<u32> {
    let state = residency::lock(&harness.watcher.state);
    let directory = &state.core.directory;
    let evictable = directory.host_evictions(0, 0);
    directory.host(0).backed().filter(|record| !evictable.contains(record)).collect()
}

/// A shrink keeps the most recently read experts where their bytes are and
/// evicts the rest, moving nothing: each evicted expert's record is a hole
/// from the first step not yet begun, while the steps before still read it
/// there. Its owner finds what each layer holds published as the shrink is
/// answered. A regrowth backs the holes again beside a running step, and
/// the next seeding takes them.
#[test]
fn a_resize_between_flights_keeps_the_most_recent_experts() {
    let harness = prompted("resize", EXPERTS, 4);
    // Seeds take the free records in order, the higher expert first: 4 and
    // 3 records 0 and 1, then 2 and 1 records 2 and 3; a decode step then
    // reads 1 and 2 in the bank.
    assert_eq!(harness.seeded(0, &[3, 4]), [(4, 0), (3, 1)]);
    assert_eq!(harness.seeded(0, &[1, 2]), [(2, 2), (1, 3)]);
    let shared = harness.watcher.shared();
    let read = harness.request(&[1, 2]);
    assert!(!harness.layer.1.requested(read.sequence(), 0), "the bank serves both");
    let sequence = read.sequence();
    read.complete().unwrap();
    // Its reads rank once residency has recorded its completion and the
    // ranking's stack is fed them.
    eventually("the read was never recorded", || shared.costs().completed.as_ref().is_some_and(|(s, _)| *s >= sequence));
    eventually("the read was never ranked", || shared.telemetry.fed_all());
    drop(harness.step());
    // Experts 4 and 3, least recently read, leave records 0 and 1; 2 and 1
    // stay in records 2 and 3.
    let evicted = shared.shrink(Evicting::Bank, Candidates::one(2, vec![2]), None).unwrap().expect("the shrink evicts beside no step");
    let mut records = evicted.records[0].clone();
    records.sort();
    assert_eq!((evicted.slots, records), (2, vec![0, 1]));
    let map = &harness.layer.0;
    let mapped = || (1..=4).map(|expert| map.held(expert).map_or(-1, |record| record as i32)).collect::<Vec<_>>();
    assert_eq!(mapped(), [3, 2, -1, -1], "evicted, the kept where their bytes are");
    let next = sequence + 2;
    assert_eq!(
        (map.resolve(4, next - 1), map.resolve(4, next)),
        (Some(0), None),
        "evicted from the first step not yet begun, read where it was by the step before"
    );
    assert_eq!(shared.holdings().0, [2], "the evictions are published as the shrink is answered");
    assert_eq!(shared.costs().records, [2]);
    assert_eq!(shared.held(), [vec![1, 2]]);
    // A regrowth backs the holes, which the next seeds take; it joins
    // beside a running step, at the watcher's next pass.
    let running = harness.step();
    shared.join(super::Join::Bank { records: vec![vec![0, 1]], ready_at: 0 });
    shared.joins.wait_taken();
    drop(running);
    assert_eq!(shared.costs().records, [4]);
    assert_eq!(harness.seeded(0, &[5, 6]), [(6, 0), (5, 1)]);
}

/// A device bank's shrink lands beside a running chain, at residency's
/// next turn, not at the chain's end, and moves nothing: the bank's records
/// allow holes, so the records it evicts are exactly those of the experts
/// it evicts, which leave the map for the steps not yet begun while the
/// running step still reads them, and every kept expert stays where its
/// bytes are. Four experts promoted into
/// a device bank of four records beside its host tier, a decode step
/// running, the bank shrunk to two.
#[test]
fn a_device_banks_shrink_lands_beside_a_running_chain() {
    let harness = promoting("running-device-shrink", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = harness.watcher.shared();
    let map = &harness.layer.0;
    let before = (0..4).map(|expert| map.held(expert)).collect::<Vec<_>>();
    let running = harness.step();
    let evicted = shared
        .shrink(Evicting::Bank, Candidates::one(2, vec![2]), None)
        .unwrap()
        .expect("a device bank shrinks beside a running chain");
    let kept = (0..4).filter(|&expert| map.held(expert).is_some()).collect::<Vec<_>>();
    assert_eq!(kept.len(), 2, "the bank keeps two experts");
    for &expert in &kept {
        assert_eq!(map.held(expert), before[expert], "a kept expert stays where its bytes are");
    }
    let gone = (0..4).filter(|expert| !kept.contains(expert)).collect::<Vec<_>>();
    let mut records = evicted.records[0].clone();
    records.sort();
    let mut held = gone.iter().map(|&expert| before[expert].expect("every expert was promoted") as u32).collect::<Vec<_>>();
    held.sort();
    assert_eq!(records, held, "the evicted records are those of the evicted experts");
    for &expert in &gone {
        assert_eq!(map.resolve(expert, running.sequence()), before[expert], "the running step still reads an evicted expert");
        assert_eq!(map.held(expert), None, "no step not yet begun reads an evicted expert");
    }
    assert_eq!(shared.costs().records, [2]);
    drop(harness.route_at(&running, 0, &[]));
    running.complete().unwrap();
}

/// A device bank's shrink lands beside a real running chain, the chain its
/// running step begins: the experts none of the chain's requests routed at
/// their layer leave the map from the chain's first step, so its steps still
/// to decide their hits resolve them a miss, and the bank keeps the rest
/// where their bytes are.
#[test]
fn a_device_banks_shrink_lands_beside_its_running_chain() {
    let harness = promoting("running-chain-shrink", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = harness.watcher.shared();
    let map = &harness.layer.0;
    let before = (0..4).map(|expert| map.held(expert)).collect::<Vec<_>>();
    let running = harness.prompt_step();
    let chain = running.scratch_group().expect("the running chain is scratch-served");
    let evicted = shared
        .shrink(Evicting::Bank, Candidates::one(2, vec![2]), Some(chain))
        .unwrap()
        .expect("a device bank shrinks beside its running chain");
    let kept = (0..4).filter(|&expert| map.held(expert).is_some()).collect::<Vec<_>>();
    assert_eq!(kept.len(), 2, "the bank keeps two experts");
    for &expert in &kept {
        assert_eq!(map.held(expert), before[expert], "a kept expert stays where its bytes are");
    }
    let gone = (0..4).filter(|expert| !kept.contains(expert)).collect::<Vec<_>>();
    assert_eq!(evicted.records[0].len(), gone.len(), "the evicted records are those of the evicted experts");
    for &expert in &gone {
        assert_eq!(map.resolve(expert, running.sequence()), None, "an expert the chain never routed leaves from its first step");
        assert_eq!(map.held(expert), None, "no step not yet begun reads an evicted expert");
    }
    assert_eq!(shared.costs().records, [2]);
    harness.scratch(&running, 0, &[]);
    running.complete().unwrap();
}

/// The placed parts' words a group's places hold are handed over between
/// flights alone (`Shared::place`): from then on the watcher reads each
/// place's scratch flags from the new words and the telemetry reads each
/// group's reads from them.
#[test]
fn a_groups_places_are_served_from_the_words_handed_over_between_flights() {
    let mut harness = layered_over("place", EXPERTS, 12, 2, STAGING, WHOLE);
    let shared = Arc::clone(harness.watcher.shared());
    let device = cpu();
    let words = |count: u64| cpu_words(&device, count, 0);
    let flags = [words(EXPERTS as u64), words(EXPERTS as u64)];
    let reads = harness
        .layers
        .iter()
        .map(|_| words(crate::FlightDepth::PIPELINED.steps(PLACES) * EXPERTS as u64))
        .collect::<Vec<_>>();
    let placed = || PlacedWords {
        flags: flags.to_vec(),
        layers: reads.iter().map(|reads| PlacedLayerWords { group_reads: reads.clone(), stride: EXPERTS }).collect(),
    };
    let running = harness.step();
    assert!(shared.place(placed()).is_err(), "no hand-off while a step runs");
    drop(running);
    shared.place(placed()).unwrap();
    // The harness plays the device through the handed-over words.
    let [first, second] = flags;
    (harness.flags, harness.second) = (first, second);
    harness.reads = reads;
    let steps = harness.group(&[StepRoute::Grouped; 2]);
    assert_eq!(harness.converted(&steps[0], 0, &[0, 1]).concat().len(), 2);
    assert_eq!(harness.converted(&steps[1], 0, &[1, 2]).concat(), [2], "each place served");
    for step in steps {
        step.complete().unwrap();
    }
    let steps = begin(&shared, &[StepRoute::Grouped; 2], false).unwrap();
    let record = steps[0].group_reads().unwrap();
    harness.reads[1].store((record * 2 + 1) * EXPERTS + 6, 1);
    for step in steps {
        step.complete().unwrap();
    }
    assert!(shared.telemetry.group_union(1), "the group's reads, read from the new words");
    let state = residency::lock(&harness.watcher.state);
    let reuse = state.core.directory.reuse_now();
    assert!(
        reuse.rank(1, 6, crate::experts::horizon::Tier::COMPUTE, crate::experts::horizon::Reader::Move, None)
            > reuse.rank(1, 0, crate::experts::horizon::Tier::COMPUTE, crate::experts::horizon::Reader::Move, None),
        "expert 6 ranked above unrouted experts from the handed-over group_reads words"
    );
}

/// A host tier's shrink keeps the records a prompt group the device is past
/// still holds claimed in place: a group whose step ended while its
/// conveyor's reads were still in flight (held, `Conveyor::hold_reads`)
/// holds its lender's records until those reads end, and the shrink, asked
/// between flights meanwhile, answers without waiting for them. Once the
/// reads end, the group clears and its claims return.
#[test]
fn a_host_shrink_answers_beside_a_past_prompt_group_still_clearing() {
    let harness = hosted_prompted("shrink-clearing", 12, 1, 16);
    let hold = |held: bool| residency::lock(&harness.watcher.state).scratch.conveyor.hold_reads(held);
    hold(true);
    let step = harness.prompt_step();
    harness.publish(&step, 0, &[4, 5]);
    eventually("the group's reads were never submitted", || {
        residency::lock(&harness.watcher.state).scratch.conveyor.reads_in_flight() > 0
    });
    drop(step);
    let claimed = || {
        let state = residency::lock(&harness.watcher.state);
        let directory = &state.core.directory;
        directory.host(0).backed().filter(|&record| directory.lent_claimed(0, crate::experts::directory::HostRecord(record))).collect::<Vec<_>>()
    };
    let held = claimed();
    assert!(!held.is_empty(), "the group holds its lender's records claimed");
    let shared = harness.watcher.shared().clone();
    let shrink = std::thread::spawn(move || shared.shrink(Evicting::Landed, Candidates::one(12, vec![12]), None));
    eventually("the shrink never answered while the group cleared", || shrink.is_finished());
    shrink.join().unwrap().expect("the shrink is served");
    assert_eq!(claimed(), held, "the claimed records stayed in place");
    hold(false);
    harness.watcher.shared().events().notify();
    eventually("the group never cleared once its reads ended", || claimed().is_empty());
    assert_eq!(harness.watcher.shared().life.ended(), None, "the watcher serves on");
}

/// A host tier's shrink asked with a landing in flight answers at once,
/// evicting around the landing's record: a demand read queued behind others
/// has taken a ready record of the seven, so a shrink toward one record
/// evicts the six others, and the read ends into the record kept for it
/// once the reads ahead do.
#[test]
fn a_host_shrink_asked_with_a_landing_in_flight_answers_at_once() {
    let _alone = alone();
    let harness = layered("shrink-landing", EXPERTS, 4, 1, 4);
    for expert in 0..3 {
        harness.request(&[expert]).complete().unwrap();
    }
    harness.tier_ready();
    // The landing ends past its request, so it leaves flight the moment it
    // ends, kept (`HostRecords::answering`): it must stay queued behind the
    // line until the shrink is served, so the line is held, its workers
    // released only by `finish` below (`Ahead::held`).
    let ahead = Ahead::held("shrink-landing-ahead");
    let served = || harness.watcher.shared().costs().layers[0].unanticipated;
    let before = served();
    let step = harness.step();
    assert!(harness.ask_at(&step, 0, &[5]));
    eventually("the demand never took a record", || !unevictable(&harness).is_empty());
    eventually("the request was never served", || served() > before);
    harness.layer.1.answer(step.sequence(), 0, true);
    drop(step);
    let landing = match unevictable(&harness)[..] {
        [record] => record,
        ref records => panic!("the landing's record alone is in flight, not {records:?}"),
    };
    let shared = harness.watcher.shared().clone();
    let candidates = Candidates { shallowest: 6, deepest: 1, records: Box::new(|slots| vec![slots]) };
    let shrink = std::thread::spawn(move || shared.shrink(Evicting::Landed, candidates, None));
    eventually("the shrink never answered beside the landing", || shrink.is_finished());
    let evicted = shrink.join().unwrap().expect("the shrink is served").expect("an eviction keeps the landing");
    assert_eq!(evicted.slots, 1, "the deepest candidate, around the landing");
    assert!(!evicted.records[0].contains(&landing), "the landing's record is kept");
    assert_eq!(residency::lock(&harness.watcher.state).core.directory.host(0).records(), 1);
    ahead.finish();
    // At 1 record (< reserve 4), `refill_tier` immediately unmaps the landed
    // record back into the ready reserve once residency settles its landing:
    // its bytes are whole in `landing` and `landing` leaves flight.
    eventually("the landing never ended in the record kept for it", || {
        residency::lock(&harness.watcher.state).core.directory.host_evictions(0, 0) == [landing]
            && (0..3).all(|kind| harness.tiered(kind, landing as i32) == (100 * kind + 5) as u8)
    });
    assert_eq!(harness.watcher.shared().life.ended(), None, "the watcher serves on");
}

/// A host tier's shrink asked right after a growth, with a landing in
/// flight, answers at once at the size it grew from, evicting around the
/// landing. Beside seven records, three kept and the reserve's four ready,
/// grown by one, a demand read queued behind others takes the lowest ready
/// record, 3, and a shrink back to seven evicts another at once.
#[test]
fn a_host_shrink_right_after_a_growth_answers_beside_its_landings() {
    let _alone = alone();
    let harness = layered("shrink-grown", EXPERTS, 4, 1, 4);
    for expert in 0..3 {
        harness.request(&[expert]).complete().unwrap();
    }
    harness.tier_ready();
    let shared = harness.watcher.shared().clone();
    let step = harness.step();
    shared.join(super::Join::Landed { records: vec![vec![7]], views: vec![harness.host.views(8)], ready_at: 0 });
    shared.joins.wait_taken();
    drop(step);
    // The landing held in flight until the shrink is served, as in
    // `a_host_shrink_asked_with_a_landing_in_flight_answers_at_once`.
    let ahead = Ahead::held("shrink-grown-ahead");
    let served = || harness.watcher.shared().costs().layers[0].unanticipated;
    let before = served();
    let step = harness.step();
    assert!(harness.ask_at(&step, 0, &[5]));
    eventually("the demand never took a record", || !unevictable(&harness).is_empty());
    eventually("the request was never served", || served() > before);
    harness.layer.1.answer(step.sequence(), 0, true);
    drop(step);
    assert_eq!(unevictable(&harness), [3], "the landing took the lowest ready record");
    let candidates = Candidates { shallowest: 7, deepest: 7, records: Box::new(|slots| vec![slots]) };
    let shrink = std::thread::spawn(move || shared.shrink(Evicting::Landed, candidates, None));
    eventually("the shrink never answered beside the landing", || shrink.is_finished());
    let evicted = shrink.join().unwrap().expect("the shrink is served").expect("the eviction answers, not deferred");
    assert_eq!(evicted.slots, 7, "back to the size it grew from");
    assert!(!evicted.records[0].contains(&3), "the landing's record is kept");
    assert_eq!(residency::lock(&harness.watcher.state).core.directory.host(0).records(), 7);
    ahead.finish();
    eventually("the landing never ended in the record kept for it", || harness.in_tier(0, 5) == Some(3));
    assert_eq!(harness.watcher.shared().life.ended(), None, "the watcher serves on");
}

/// A growth that makes the host tier cover every expert joins at once and
/// starts the cover's reads, which queue behind every step's: the growth
/// never waits on them, and the tier is covered once they end.
#[test]
fn a_growth_covering_the_tier_joins_at_once_and_starts_its_reads() {
    let _alone = alone();
    let harness = lending("cover-grown", EXPERTS, 2, 1, 3 * STAGING, DECODE, EXPERTS as u32 - 1, Placer::Tier, false);
    let shared = harness.watcher.shared().clone();
    std::thread::sleep(Duration::from_millis(50));
    assert!((0..EXPERTS).all(|expert| harness.in_tier(0, expert).is_none()), "a tier short of every expert reads none ahead of use");
    let ahead = Ahead::queue("cover-grown-ahead");
    shared.join(super::Join::Landed { records: vec![vec![EXPERTS as u32 - 1]], views: vec![harness.host.views(EXPERTS as u32)], ready_at: 0 });
    shared.joins.wait_taken();
    assert_eq!(residency::lock(&harness.watcher.state).core.directory.host(0).records(), EXPERTS as u32, "the growth joined");
    eventually("the covered tier never read ahead", || residency::lock(&harness.watcher.state).prefetch.outstanding());
    assert_eq!(harness.watcher.shared().life.ended(), None, "the watcher serves on");
    ahead.finish();
    harness.tiering(0, &(0..EXPERTS).collect::<Vec<_>>());
}

/// A host tier's shrink on an idle load answers at once beside a demand
/// landing whose step has ended: the step's wait gave up on the read
/// queued behind others and the step ended, so the device is past the
/// request, and no step follows; the read then lands, kept rather than
/// its request's outstanding answer, so nothing is in flight and the
/// shrink evicts down to its deepest candidate.
#[test]
fn a_host_shrink_on_an_idle_load_answers_beside_a_landing_its_step_passed() {
    let _alone = alone();
    // 7 tier records with reserve 3: 3 incumbents plus the landing leave 3 ready
    // records (== reserve), so `refill_tier` does not evict the landed record.
    let harness = lending("shrink-idle", EXPERTS, 4, 1, 3, DECODE, 7, Placer::Tier, false);
    for expert in 0..3 {
        harness.request(&[expert]).complete().unwrap();
    }
    harness.tier_ready();
    // The demand read, as urgent as the line's, is taken only once `finish`
    // below ends the hold, after the step is given up.
    let ahead = Ahead::held("shrink-idle-ahead");
    let served = || harness.watcher.shared().costs().layers[0].unanticipated;
    let before = served();
    let step = harness.step();
    assert!(harness.ask_at(&step, 0, &[5]));
    eventually("the demand never took a record", || !unevictable(&harness).is_empty());
    eventually("the request was never served", || served() > before);
    harness.layer.1.answer(step.sequence(), 0, true);
    drop(step);
    ahead.finish();
    eventually("the landing never ended in its record", || harness.in_tier(0, 5) == Some(3));
    eventually("the landing past its request was left in flight", || unevictable(&harness).is_empty());
    let shared = harness.watcher.shared().clone();
    let candidates = Candidates { shallowest: 6, deepest: 1, records: Box::new(|slots| vec![slots]) };
    let evicted = shared.shrink(Evicting::Landed, candidates, None).expect("the shrink is served").expect("the eviction answers, not deferred");
    assert_eq!(evicted.slots, 1, "the deepest candidate");
    assert_eq!(residency::lock(&harness.watcher.state).core.directory.host(0).records(), 1);
    assert_eq!(harness.watcher.shared().life.ended(), None, "the watcher serves on");
}

/// A host tier grows by its records and the views that address them,
/// joined beside a running step, and its new record is the next a landing
/// takes: beside a tier of its reserve and one record more, every one lent
/// (so the grown record is the lowest ready past them), which expert 0
/// keeps (none unmapped, so none graced), expert 1 from the file lands into
/// the grown record, its bytes there once landed.
#[test]
fn a_host_tier_grows_by_its_records_alone() {
    let harness = lending("host-grow", EXPERTS, 4, 1, STAGING, Conveying::of(u64::from(STAGING) + 1), 0, Placer::Tier, false);
    harness.request(&[0]).complete().unwrap();
    let shared = harness.watcher.shared();
    let step = harness.step();
    shared.join(super::Join::Landed { records: vec![vec![STAGING + 1]], views: vec![harness.host.views(STAGING + 2)], ready_at: 0 });
    shared.joins.wait_taken();
    drop(step);
    let step = harness.request(&[1]);
    let grown = STAGING as i32 + 1;
    assert_eq!(harness.answer(0, step.sequence(), 0), (grown, Some(Answer::Answered)), "the grown record");
    // Residency maps the landing as it learns it, which may follow the answer.
    eventually("expert 1 never mapped to the grown record", || harness.in_tier(0, 1) == Some(grown));
    assert!(harness.in_tier(0, 0).is_some(), "expert 0 kept");
    step.complete().unwrap();
}

/// An eviction from the one store beside a running prompt group is
/// answered at once and moves nothing: each expert the evicted records kept
/// is unmapped from the group's first step, but one a request of the group
/// already routed at a layer whose hits it decided, which its later passes
/// there still resolve as that request's hit did, until the first step not
/// yet begun. The answer names that layer, whose passes the store's
/// storage is released after. The group's later requests read the evicted
/// experts as cold ones, from its conveyor, and nothing lands in an evicted
/// record. Asked once a later group began, whose steps decided their hits
/// by the map before it, it evicts nothing. Two layers of eight experts in
/// a store of fifteen records, its bottom eight lent, decode steps'
/// misses keeping seven in records 8 to 14, each landing into the lowest
/// ready past the lent ones; the shrink to the lent eight evicts every
/// kept one.
#[test]
fn an_eviction_beside_a_running_group_drops_all_it_has_not_decided() {
    const CUT: usize = 8;
    let harness = lending("running-cut", EXPERTS, 8, 2, 8, WHOLE, 7, Placer::Bank, false);
    let shared = harness.watcher.shared().clone();
    let layers = &harness.layers;
    let kept = || {
        (0..2)
            .flat_map(|layer| (0..EXPERTS).filter_map(move |expert| Some((layer, expert, layers[layer].0.held(expert)?))))
            .collect::<Vec<_>>()
    };
    // Layer 0's 0 and 1 and layer 1's 0 and 1 into records 8 to 11, then
    // layer 0's 2 and layer 1's 2 into 12 and 13, then layer 0's 3 into 14.
    let misses: [[&[usize]; 2]; 3] = [[&[0, 1], &[0, 1]], [&[2], &[2]], [&[3], &[]]];
    for routes in misses {
        let step = harness.step();
        for (layer, experts) in routes.into_iter().enumerate() {
            harness.request_at(&step, layer, experts);
        }
        step.complete().unwrap();
    }
    eventually("the misses never landed", || kept().len() == 7);
    let past = kept();
    let &(_, routed, at) = past.iter().find(|&&(layer, ..)| layer == 0).expect("the misses keep a layer 0 expert");
    // A step before the group, which reads the store as the misses left it.
    let before = begin(&shared, &[StepRoute::Decode], false).unwrap().pop().unwrap();
    let earlier = before.sequence();
    drop(before);
    let steps = harness.group(&[StepRoute::Grouped; 2]);
    let chain = steps[0].scratch_group().expect("the group is scratch-served");
    let (first, last) = (chain.first(), chain.last());
    // Step 0 routes `routed` at layer 0, a hit its pass reads in place.
    assert!(harness.scratch(&steps[0], 0, &[routed]).concat().is_empty(), "a hit is read in place");
    let candidates = Candidates { shallowest: 15, deepest: CUT, records: Box::new(|slots| vec![slots]) };
    let evicted = shared.shrink(Evicting::Landed, candidates, Some(chain)).unwrap().expect("the eviction keeps every record in flight");
    assert_eq!((evicted.slots, evicted.decided), (CUT, Some(0)), "the deepest candidate, its hits decided at layer 0");
    let mut records = evicted.records[0].clone();
    records.sort();
    assert_eq!(records, (CUT as u32..15).collect::<Vec<_>>(), "every kept record is evicted");
    assert_eq!(residency::lock(&harness.watcher.state).core.directory.host(0).records(), CUT as u32);
    let map = |layer: usize| &layers[layer].0;
    assert_eq!(map(0).resolve(routed, last), Some(at), "the group's later passes read its decided hit");
    assert_eq!(map(0).held(routed), None, "no step begun after the group reads it");
    for &(layer, expert, record) in past.iter().filter(|&&(layer, expert, _)| (layer, expert) != (0, routed)) {
        assert_eq!(map(layer).resolve(expert, earlier), Some(record), "a step before the group still reads it");
        assert_eq!(map(layer).resolve(expert, first), None, "no step of the group reads it");
    }
    // Step 1 reads a dropped layer 0 expert as a cold one, and both steps
    // every dropped one of layer 1.
    let dropped = |of: usize| past.iter().filter(|&&(layer, expert, _)| layer == of && expert != routed).map(|&(_, expert, _)| expert).collect::<Vec<_>>();
    let cold = |experts: &[usize]| experts.iter().map(|&expert| expert as i32).collect::<Vec<_>>();
    let (zero, one) = (dropped(0), dropped(1));
    assert_eq!(Harness::experts(&harness.scratch(&steps[1], 0, &[&[routed][..], &zero].concat()).concat()), cold(&zero));
    assert_eq!(Harness::experts(&harness.scratch(&steps[0], 1, &one).concat()), cold(&one));
    harness.scratch(&steps[1], 1, &[]);
    for step in steps {
        step.complete().unwrap();
    }
    assert!(kept().iter().all(|&(.., record)| !records.contains(&(record as u32))), "nothing lands in an evicted record");
    // A later group begun beside the chain: nothing is evicted.
    let chain = harness.group(&[StepRoute::Grouped; 2]);
    let later = begin(&shared, &[StepRoute::Decode], false).unwrap();
    let candidates = Candidates { shallowest: CUT, deepest: CUT, records: Box::new(|slots| vec![slots]) };
    let evicted = shared.shrink(Evicting::Landed, candidates, chain[0].scratch_group()).unwrap();
    assert!(evicted.is_none(), "a group began after the chain");
    assert_eq!(residency::lock(&harness.watcher.state).core.directory.host(0).records(), CUT as u32);
    drop((later, chain));
    assert_eq!(shared.life.ended(), None, "the watcher serves on");
}

/// A bank imported whole into the one store whose shrink evicts only the
/// tier's reserve keeps every expert at its home (and every home slab
/// backed): both layers keep `POLICY_WHOLE == 1` because `homes[layer]` is a
/// per-record slab view over `[home .. home + E)`.
///
/// Conversely, when a shrink evicts experts from layer 1 (home 8..16) while
/// layer 0 (home 0..8) overlaps the lender zone `[0..4)`, layer 1 loses
/// `POLICY_WHOLE` and layer 0 loses `POLICY_WHOLE` only because its home
/// overlaps `[0..lent)` while `!every`; a third layer (home 16..24, disjoint
/// from `[0..4)`) keeps `POLICY_WHOLE == 1` and `POLICY_RESOLVED == 1`!
#[test]
fn a_cut_of_a_whole_banks_reserve_keeps_resident_layers_whole() {
    const RESERVE: u32 = 8;
    let conveying = Conveying::of(4);
    let tier = 2 * EXPERTS as u32 + RESERVE;
    let harness = lending_bank("whole-reserve-cut", EXPERTS, 2 * EXPERTS as u64, 2, STAGING, conveying, tier, Placer::Bank, false, 0, true);
    let whole = |layer: usize| harness.layers[layer].5.load(constants::POLICY_WHOLE as usize);
    assert!((0..2).all(|layer| whole(layer) == 1), "a bank imported whole is resident");
    let shared = harness.watcher.shared().clone();
    let candidates = Candidates { shallowest: 20, deepest: 20, records: Box::new(|slots| vec![slots]) };
    let evicted = shared.shrink(Evicting::Landed, candidates, None).expect("the shrink is served").expect("the eviction answers, not deferred");
    assert_eq!(evicted.slots, 20);
    assert!(evicted.records[0].iter().all(|&record| record >= 2 * EXPERTS as u32), "only the reserve is evicted");
    {
        let state = residency::lock(&harness.watcher.state);
        let directory = &state.core.directory;
        assert!(directory.group_whole(0) && directory.group_at_home(0), "the shrink kept every expert at its home");
    }
    assert!((0..2).all(|layer| whole(layer) == 1), "cutting only the reserve keeps every home slab backed and whole");
    assert_eq!(shared.life.ended(), None, "the watcher serves on");
}

/// Evicting a single expert from one layer in a multi-layer pooled one-store
/// bank clears `POLICY_WHOLE` and `POLICY_RESOLVED` ONLY for the partial layer
/// (and any layer whose home range overlaps `[0 .. lent)`), while all other
/// layers that still hold every expert at home keep `POLICY_WHOLE == 1` and
/// `POLICY_RESOLVED == 1`!
#[test]
fn evicting_one_layer_in_a_pooled_bank_keeps_disjoint_whole_layers_resident() {
    let conveying = Conveying::of(4);
    // 4 layers of 8 experts each = 32 records, bottom 4 lent (`0..4`, inside layer 0's home `0..8`).
    // Reserve is 2, K = 2 (`reserve + K = 4`), so 1 partial layer (7 records) leaves >= 4 evictable records.
    let total = 4 * EXPERTS as u32;
    let harness = lending_bank("per-layer-shrink", EXPERTS, total as u64, 4, STAGING, conveying, total, Placer::Bank, false, 0, true);
    let whole = |layer: usize| harness.layers[layer].5.load(constants::POLICY_WHOLE as usize);
    let resolved = |layer: usize| harness.layers[layer].5.load(constants::POLICY_RESOLVED as usize);
    assert!((0..4).all(|layer| whole(layer) == 1 && resolved(layer) == 1), "all 4 layers start whole");

    // Touch layers 0, 1, 2 so layer 3 is coldest and evicted first by the shrink.
    let step = harness.step();
    for layer in 0..3 {
        harness.route_at(&step, layer, &(0..EXPERTS).collect::<Vec<_>>());
    }
    step.complete().unwrap();

    // Shrink by 1 record below `total` (evicting 1 expert from the coldest layer, layer 3).
    // Note: `lending_bank` adds `conveying` (4) to the initial `tier` capacity, so
    // shrinking to `total - 1` evicts those 4 spare records plus 1 expert of layer 3.
    let shared = harness.watcher.shared().clone();
    let target = (total - 1) as usize;
    let candidates = Candidates { shallowest: target, deepest: target, records: Box::new(|slots| vec![slots]) };
    let evicted = shared.shrink(Evicting::Landed, candidates, None).expect("shrink served").expect("shrink answered");
    assert_eq!(evicted.slots, target);
    assert!(evicted.records[0].len() >= 1);

    // Wait for policy publication:
    // Because all layers started whole (`POLICY_WHOLE == 1`, so no routing
    // record was fed), ranks are tied and the shrink evicts from layer 0.
    // With `target = 31`, `lent = 4`, `usable = 27`, `min_evictable = reserve (4) + 2*K (4) = 8`,
    // layers 1 and 2 (`16` records, leaving `27 - 16 = 11 >= 8` evictable records)
    // keep `POLICY_WHOLE == 1` and `POLICY_RESOLVED == 1`, while layer 3 is
    // kept unprotected so demand/refill never starve behind a prompt lease.
    eventually("per-layer policy did not converge", || {
        whole(0) == 0 && whole(1) == 1 && whole(2) == 1 && whole(3) == 0
    });
    assert_eq!((resolved(0), resolved(1), resolved(2), resolved(3)), (0, 1, 1, 0));
    assert_eq!(shared.life.ended(), None, "the watcher serves on");
}

/// On a partial pooled one-store bank (`Placer::Bank`), a layer that happens to
/// hold all `E` of its experts at non-home records (`POLICY_WHOLE == 0`) must
/// keep `POLICY_RESOLVED == 0` because another layer's miss can still evict its
/// records mid-flight — ensuring `routed_land` and `routed_hint_route` /
/// `HintGate` remain active.
#[test]
fn partial_pooled_store_keeps_policy_resolved_clear_for_non_home_full_layer() {
    // 2 layers of 8 experts each = 16 experts, but store only holds 14 records
    // (partial bank, never whole).
    let harness = lending("partial-resolved", EXPERTS, 14, 2, STAGING, DECODE, 14, Placer::Bank, false);
    let whole = |layer: usize| harness.layers[layer].5.load(constants::POLICY_WHOLE as usize);
    let resolved = |layer: usize| harness.layers[layer].5.load(constants::POLICY_RESOLVED as usize);

    // Land all 8 experts of layer 1 (records will be assigned sequentially from 0..8,
    // NOT layer 1's home 8..16), while layer 0 remains empty.
    let step = harness.step();
    harness.request_at(&step, 0, &[]);
    harness.request_at(&step, 1, &[0, 1, 2, 3]);
    step.complete().unwrap();
    let step = harness.step();
    harness.request_at(&step, 0, &[]);
    harness.request_at(&step, 1, &[4, 5, 6, 7]);
    step.complete().unwrap();
    harness.tier_ready();

    // Verify layer 1 holds all 8 experts in the one store, yet group 0 is incomplete.
    eventually("layer 1 holds all experts", || {
        (0..EXPERTS).all(|e| harness.layers[1].0.held(e).is_some())
    });
    assert_eq!((whole(0), whole(1)), (0, 0), "neither layer is whole at home");
    assert_eq!(
        (resolved(0), resolved(1)),
        (0, 0),
        "POLICY_RESOLVED must stay 0 on a partial pooled store so hints and routed_land stay active"
    );
}
/// Admission is decided once at the claim (design §3.7, §6): a landing
/// whose step has ended before its read arrives still lands into the
/// record it claimed and stays kept there without being tested again,
/// even when its expert ranks below the tier's incumbents.
#[test]
fn a_landing_keeps_its_claimed_record() {
    let _alone = alone();
    // 7 tier records with reserve 3: 3 incumbents plus the landing leave 3 ready
    // records (== reserve), so `refill_tier` does not evict the landed record.
    let harness = lending("landing-keeps", EXPERTS, 4, 1, 3, DECODE, 7, Placer::Tier, false);
    for _ in 0..5 {
        for expert in 0..3 {
            harness.request(&[expert]).complete().unwrap();
        }
    }
    harness.tier_ready();
    let ahead = Ahead::held("landing-keeps-ahead");
    let served = || harness.watcher.shared().costs().layers[0].unanticipated;
    let before = served();
    let step = harness.step();
    assert!(harness.ask_at(&step, 0, &[5]));
    eventually("the demand never took a record", || !unevictable(&harness).is_empty());
    eventually("the request was never served", || served() > before);
    // The step gives up and ends while the read is still held; once it
    // arrives, it lands into its claimed record (3) without re-testing.
    harness.layer.1.answer(step.sequence(), 0, true);
    drop(step);
    ahead.finish();
    eventually("the landing never kept its claimed record", || harness.in_tier(0, 5) == Some(3));
    eventually("the landing past its request was left in flight", || unevictable(&harness).is_empty());
    assert!((0..3).all(|expert| harness.in_tier(0, expert).is_some()), "incumbents stay kept");
    assert_eq!(harness.watcher.shared().life.ended(), None, "the watcher serves on");
}

/// Attempting to acquire a `Pool` or `SlabTensor` allocation lock (or call
/// `Pool::grow`) while holding `residency` panics immediately, preventing
/// lock-order deadlocks against a device parked on the host answer path.
#[test]
fn entering_pool_or_slab_lock_while_holding_residency_panics() {
    let harness = prompted("no-blocking-alloc-guard", EXPERTS, 4);
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let charges = seismic::Charges::tally(&device);
    let regions = [seismic::SlabRegion { element: seismic::Element::i32(), row_shape: vec![16] }];
    let slabs = crate::experts::bank::pooled_slabs(&charges, seismic::Contract::Shared, 1, 4, &regions, 2).unwrap();
    let pool = slabs.pool().clone();

    fn assert_no_blocking_alloc_panic(label: &str, f: impl FnOnce() + std::panic::UnwindSafe) {
        let err = std::panic::catch_unwind(f).expect_err(&format!("{label} must panic under residency"));
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(msg.contains("no-blocking-allocation scope"), "{label} panicked with unexpected message: {msg}");
    }

    {
        let _held = residency::lock(&harness.watcher.state);
        assert_no_blocking_alloc_panic("Pool::free_granules", std::panic::AssertUnwindSafe(|| {
            let _ = pool.free_granules();
        }));
        assert_no_blocking_alloc_panic("Pool::grow", std::panic::AssertUnwindSafe(|| {
            let _ = pool.grow();
        }));
        assert_no_blocking_alloc_panic("SlabTensor::add_slab", std::panic::AssertUnwindSafe(|| {
            let _ = slabs.add_slab(seismic::SlabFill::Unwritten);
        }));
    }

    // Outside residency, pool and slab operations succeed normally.
    assert!(pool.grow().is_ok());
    assert_eq!(slabs.add_slab(seismic::SlabFill::Unwritten).unwrap(), 0);
}

/// `Promotions` (including into bank records rejoined via `Join::Bank`) and
/// `Requests` (decode and scratch) never enter driver or pool allocation locks
/// while holding `residency` or on the host answer path.
#[test]
fn promotions_and_requests_never_enter_blocking_allocation() {
    let harness = promoting("no-blocking-alloc-ok", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = harness.watcher.shared();
    let evicted = shared
        .shrink(Evicting::Bank, Candidates::one(2, vec![2]), None)
        .unwrap()
        .expect("shrink evicts two records");
    let rejoined: Vec<usize> = evicted.records[0].iter().map(|&r| r as usize).collect();
    shared.join(super::Join::Bank { records: vec![rejoined], ready_at: 0 });
    shared.joins.wait_taken();
    // Promote new experts into the rejoined records (resolved on demand from
    // `Group::bank`) and serve a decode request.
    harness.promoted(0, &[4, 5]);
    harness.request(&[4, 5]).complete().unwrap();
    assert_eq!(shared.life.ended(), None, "serving never tripped the no-blocking-allocation guard");
}

/// Regression test for F-048: a live bank growth whose slab-table repoint was
/// queued on the device compute stream behind an already-running step
/// (`ready_at = next_unbegun()`) must NOT hand the newly backed records to
/// promotions or prompt seeds while that step is still running (otherwise the
/// running step reads/writes `pool.absent` and leaves the newly claimed
/// `SlabFill::Unwritten` granule containing raw VRAM garbage). Once the
/// running step ends and `frontier` reaches `ready_at`, the pending records
/// become free immediately and serve subsequent promotions and requests.
#[test]
fn device_repointed_bank_growth_waits_for_in_flight_step_before_serving() {
    let harness = promoting("deferred-bank-repoint", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = harness.watcher.shared();
    let evicted = shared
        .shrink(Evicting::Bank, Candidates::one(2, vec![2]), None)
        .unwrap()
        .expect("shrink evicts two records");
    let rejoined: Vec<usize> = evicted.records[0].iter().map(|&r| r as usize).collect();

    // Begin a running step ahead of the simulated `moves::submit` table repoint
    // and land fresh host-tier experts while it is in flight.
    let running = harness.step();
    harness.request_at(&running, 0, &[4, 5]);
    let ready_at = shared.steps.next_unbegun();
    assert!(ready_at > shared.steps.frontier(), "running step keeps frontier strictly below next_unbegun");

    // Rejoin the evicted records with `ready_at`: counted immediately as backed
    // storage, but kept `Record::Pending` so no promotion or seed takes them
    // while `running` is still executing ahead of `moves::submit`.
    shared.join(super::Join::Bank { records: vec![rejoined], ready_at });
    shared.joins.wait_taken();
    std::thread::sleep(std::time::Duration::from_millis(30));
    assert_eq!(shared.costs().records, [4], "pending records count as backed storage");
    assert_eq!(shared.held()[0].len(), 2, "pending records must not be promoted into while running step is in flight");

    // Ending `running` advances `frontier` to `ready_at`, immediately releasing
    // the pending records to `Record::Free` so promotions fill all 4 records.
    running.complete().unwrap();
    eventually("pending bank records promoted once running step ended", || shared.held()[0].len() == 4);
    assert_eq!(shared.life.ended(), None);
}

/// Regression test: a slow `Telemetry::shadow_while` (`Shadows::read_log`)
/// backlog on `expert-shadows` must never block `expert-residency` from
/// picking up `ResizeHandoff` (`Shared::shrink`). Before decoupling shadows
/// onto their own thread, holding `telemetry.shadows` while `shadows_needed`
/// was true stalled `expert-residency` indefinitely (`plan_picked` freeze).
#[test]
fn shrink_never_waits_for_shadow_simulation() {
    let harness = promoting("shrink-decoupled-from-shadows", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = harness.watcher.shared();

    // Enable shadow logging just as `two_row_pricing` -> `bank.measured()` does,
    // and hold `telemetry.shadows` to model a long `Shadows::read_log` batch.
    let _ = shared.telemetry.measured();
    let _busy_shadows = shared.telemetry.lock_shadows();

    // Complete a decode step so `expert-residency` runs `feed()` and wakes
    // `expert-shadows` (which blocks on `_busy_shadows`).
    harness.request(&[0, 1]).complete().unwrap();
    eventually("decode step fed", || shared.telemetry.fed_all());

    // `Shared::shrink` must still be picked up and served immediately by
    // `expert-residency` without waiting for `_busy_shadows` to release.
    let evicted = shared
        .shrink(Evicting::Bank, Candidates::one(2, vec![2]), None)
        .unwrap()
        .expect("shrink evicts two records while shadows are busy");
    assert_eq!(evicted.slots, 2);
    assert_eq!(evicted.records[0].len(), 2);
    assert_eq!(shared.life.ended(), None);
}

/// Regression test: a pending `ResizeHandoff` (`Shared::shrink`) must preempt
/// `Residency::learn_told` (a large `Told` inbox backlog) and any remaining
/// jobs in `Residency::turn`, keeping `Trip::picked` sub-millisecond even when
/// thousands of `Told` events are queued.
#[test]
fn shrink_preempts_pending_told_backlog_and_remaining_turn_jobs() {
    let harness = promoting("shrink-preempts-told", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = harness.watcher.shared();

    // Hold residency briefly while flooding `inbox` with 500 `Told::DraftWindow`
    // events and posting a shrink on a helper thread so `resizing.is_pending()`
    // is already true when `expert-residency` wakes for its next turn.
    let shrink_shared = shared.clone();
    let shrink_thread = {
        let _hold = residency::lock(&harness.watcher.state);
        for _ in 0..500 {
            shared.tell(crate::experts::interest::Told::DraftWindow { estimated_seconds: 0.001 });
        }
        let handle = std::thread::spawn(move || {
            shrink_shared
                .shrink(Evicting::Bank, Candidates::one(2, vec![2]), None)
                .unwrap()
                .expect("shrink evicts two records")
        });
        // Wait until `Shared::ask` has marked `resizing.is_pending()`.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !shared.resizing.is_pending() {
            assert!(std::time::Instant::now() < deadline, "shrink never posted pending flag");
            std::thread::yield_now();
        }
        handle
    };

    let evicted = shrink_thread.join().expect("shrink thread");
    assert_eq!(evicted.slots, 2);
    assert_eq!(evicted.records[0].len(), 2);
    assert!(
        evicted.trip.picked < std::time::Duration::from_millis(200),
        "shrink should preempt Told backlog immediately, picked in {:?}",
        evicted.trip.picked
    );
    assert_eq!(shared.life.ended(), None);
}

/// Regression test: `Shared::place` (`Ask::Place`, `ask.waits() == true`) and
/// `Shared::hold_traffic` / `wait_traffic_quiet` must complete promptly when
/// `Directory` holds either a `Moving::Queued` promotion or an unposted
/// `Back { batch: None }` write-back. Previously `LinkMover::cancel_unbegun`
/// only cancelled staging batches, and `LinkMover::advance` short-circuited
/// under `held` / pending `Ask::Place` without unpromoting queued promotions
/// or posting queued write-backs, leaving `Directory::moving()` permanently
/// true and deadlocking `Residency::resize`.
#[test]
fn place_completes_with_queued_promotion_and_unposted_write_back() {
    use crate::experts::directory::WriteBack;
    use magnitude_cost_model::Terms;

    let harness = promoting("place-drains-link-queues", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    // Land expert 4 into the host tier so a promotion can be queued from it.
    harness.request(&[4]).complete().unwrap();
    eventually("expert 4 landed in host tier", || {
        residency::lock(&harness.watcher.state).core.directory.in_tier(0, 4)
    });

    let shared = Arc::clone(harness.watcher.shared());
    let device = cpu();
    let words = |count: u64| cpu_words(&device, count, 0);
    let flags = [words(EXPERTS as u64), words(EXPERTS as u64)];
    let reads = harness
        .layers
        .iter()
        .map(|_| words(crate::FlightDepth::PIPELINED.steps(PLACES) * EXPERTS as u64))
        .collect::<Vec<_>>();
    let placed = || PlacedWords {
        flags: flags.to_vec(),
        layers: reads.iter().map(|reads| PlacedLayerWords { group_reads: reads.clone(), stride: EXPERTS }).collect(),
    };

    // --- Case 1: `Moving::Queued` promotion stranded when `Ask::Place` arrives ---
    // Evict one bank slot and rejoin it while holding residency, then queue a
    // `Moving::Queued` promotion without posting it to `Copier`.
    let evicted = shared
        .shrink(Evicting::Bank, Candidates::one(3, vec![3]), None)
        .unwrap()
        .expect("shrink evicts one bank record");
    let rejoined: Vec<usize> = evicted.records[0].iter().map(|&r| r as usize).collect();

    let place_thread = {
        let mut state = residency::lock(&harness.watcher.state);
        let core = &mut state.core;
        core.directory.grow(0, rejoined, 0);
        let asked = core.steps.unbegun_beside_frontier(|_, at| core.directory.promotions_with(at, 1, |_, _| true));
        assert!(
            !asked.promotions.is_empty() && !core.directory.queued().is_empty(),
            "expected a Moving::Queued promotion before Ask::Place"
        );
        assert!(core.directory.moving());

        let place_shared = shared.clone();
        let placed_words = placed();
        let handle = std::thread::spawn(move || place_shared.place(placed_words));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !shared.resizing.is_pending() {
            assert!(std::time::Instant::now() < deadline, "Ask::Place never marked resizing pending");
            std::thread::yield_now();
        }
        handle
    };
    place_thread
        .join()
        .expect("place thread did not panic")
        .expect("Ask::Place must complete promptly with Moving::Queued promotion");
    assert_eq!(shared.life.ended(), None);

    // --- Case 2: unposted `Back { batch: None }` write-back when `Ask::Place` arrives ---
    // Ensure all 4 bank records are populated, price write-backs so evicting a
    // banked expert queues a `Back { batch: None }`, then send `Ask::Place`
    // while the write-back is still unposted.
    eventually("bank refilled to 4 records", || shared.held()[0].len() == 4);
    // Shrink host tier by 1 record (`8 -> 7 < EXPERTS`) so `tier.covers()` is
    // false and `surrender_banked` frees host copies of banked experts before
    // Case 2 tests write-back eviction.
    let _ = shared
        .shrink(Evicting::Landed, Candidates::one((TIER - 1) as usize, vec![(TIER - 1) as usize]), None)
        .unwrap();

    let place_thread = {
        let mut state = residency::lock(&harness.watcher.state);
        let wb = WriteBack {
            terms: Terms { compute: 1.0, drive: 4.0, link: 1.0, cpu: 0.0, memory: 0.0 },
            drive: 1.0,
            link: 0.0,
            demand_stall: 0.0,
        };
        let core = &mut state.core;
        core.directory.price_write_backs(0, Some(wb));
        core.steps.unbegun(|at| core.directory.surrender_banked(at));
        core.directory.retire_graces(crate::experts::directory::Point::whole(u64::MAX, 0, u64::MAX), &core.steps);
        // Evict one banked record under residency lock: because write-back pays
        // and the host tier has room, `directory.evict` releases the record
        // into `Back { batch: None }` without submitting it to `Copier`.
        let victim_slot = (0..4)
            .find(|&slot| {
                matches!(
                    core.directory.bank_record(0, slot),
                    Some(crate::experts::records::Record::Held((0, expert)))
                        if core.directory.located(0, expert) == crate::experts::host_records::Located::Lacked
                )
            })
            .expect("at least one banked record lacks a host-tier copy after surrender_banked");
        let evicted = core.steps.unbegun_beside_frontier(|_, at| core.directory.evict(&[vec![victim_slot]], |_, _| None, |_| at.into(), at));
        assert!(!evicted, "victim whose write-back pays holds its record until written back");
        assert!(
            !core.directory.backs_queued().is_empty(),
            "expected an unposted Back {{ batch: None }} before Ask::Place"
        );
        assert!(core.directory.moving());

        let place_shared = shared.clone();
        let placed_words = placed();
        let handle = std::thread::spawn(move || place_shared.place(placed_words));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !shared.resizing.is_pending() {
            assert!(std::time::Instant::now() < deadline, "Ask::Place never marked resizing pending");
            std::thread::yield_now();
        }
        handle
    };
    place_thread
        .join()
        .expect("place thread did not panic")
        .expect("Ask::Place must post queued write-backs and complete promptly");
    assert_eq!(shared.life.ended(), None);

    // --- Case 3: `Residency::rings` must not restart promotions/prefetch while
    //     `self.asked` holds a waiting `Ask::Place` (even after `resizing.is_pending()`
    //     clears when `expert-residency` takes the ask). ---
    {
        let mut state = residency::lock(&harness.watcher.state);
        let core = &mut state.core;
        let wb = WriteBack {
            terms: Terms { compute: 1.0, drive: 4.0, link: 1.0, cpu: 0.0, memory: 0.0 },
            drive: 1.0,
            link: 0.0,
            demand_stall: 0.0,
        };
        core.directory.price_write_backs(0, Some(wb));
        // Install an `Ask::Place` directly in `state.asked` (simulating
        // `expert-residency` having taken it and cleared `resizing.is_pending()`),
        // then call `state.rings(...)` with `freed = true` and a live copier.
        let asked = super::super::resize::Asked::taken((
            super::super::resize::Ask::Place(placed()),
            std::time::Instant::now(),
        ));
        state.asked = Some(asked);
        let before_moving = state.core.directory.moving();
        let before_outstanding = state.prefetch.outstanding();
        let served = vec![0; state.core.layers.len()];
        let progressed = state.rings(&shared, &served, true, None);
        assert!(!progressed, "rings() must not spin when paused on self.asked with nothing settling");
        assert_eq!(state.core.directory.moving(), before_moving);
        assert_eq!(state.prefetch.outstanding(), before_outstanding);
        state.asked = None;
    }
}

/// Regression test: `Residency::turn()` exiting early via `learn()` ->
/// `resize()` MUST still publish both `traffic_quiet` and `cover` via
/// `TurnGuard::drop` -> `publish_liveness()` so concurrent
/// `wait_traffic_quiet()` and `wait_covered()` callers never deadlock.
#[test]
fn resize_early_return_publishes_traffic_quiet_and_cover_liveness() {
    let harness = lending("resize-publishes-liveness", EXPERTS, 4, 1, 3, DECODE, 7, Placer::Tier, true);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = Arc::clone(harness.watcher.shared());

    // Force `cover().reading == true` to simulate an active cover cancelled
    // inside `Residency::resize()` before `turn()` returns early.
    shared.publish_cover(true);
    assert!(shared.cover().reading);

    let _hold = shared.hold_traffic();
    assert!(!shared.traffic_quiet(), "hold_traffic resets traffic_quiet to false");

    // Issue `Ask::Place` while traffic is held: `Residency::learn()` serves
    // `resize()` and returns early from `Residency::turn()`. `TurnGuard::drop`
    // MUST still call `publish_liveness()` so `wait_traffic_quiet()` unblocks
    // immediately (and `wait_covered()` unblocks whenever `cover_pending()` is
    // false).
    let device = cpu();
    let words = |count: u64| cpu_words(&device, count, 0);
    let flags = [words(EXPERTS as u64), words(EXPERTS as u64)];
    let reads = harness
        .layers
        .iter()
        .map(|_| words(crate::FlightDepth::PIPELINED.steps(PLACES) * EXPERTS as u64))
        .collect::<Vec<_>>();
    let placed = PlacedWords {
        flags: flags.to_vec(),
        layers: reads.iter().map(|reads| PlacedLayerWords { group_reads: reads.clone(), stride: EXPERTS }).collect(),
    };
    shared.place(placed).expect("Ask::Place completes");

    let quiet_shared = shared.clone();
    let quiet_thread = std::thread::spawn(move || quiet_shared.wait_traffic_quiet());
    quiet_thread
        .join()
        .expect("wait_traffic_quiet thread did not panic")
        .expect("wait_traffic_quiet must unblock after resize early return");
    assert!(shared.traffic_quiet());
    // Also verify `cover().reading` was published to `false` by `TurnGuard`
    // once `cover_pending()` is false.
    let cover_shared = shared.clone();
    let cover_thread = std::thread::spawn(move || cover_shared.wait_covered());
    cover_thread
        .join()
        .expect("wait_covered thread did not panic")
        .expect("wait_covered must unblock after resize early return");
    assert!(!shared.cover().reading);
}

/// Regression test: `Ask::Place` must drain `self.releasing` even when
/// `copier == None` AND must transition permanently quarantined releasing
/// slots into `Record::Quarantined` (out of `self.releasing` / `moving()`) in
/// a single turn instead of deadlocking forever.
#[test]
fn resize_place_drains_releasing_slots_without_copier_and_with_quarantine() {
    use crate::experts::transport::{DestSlot, SlotReuse};

    let harness = promoting("place-no-copier-quarantine", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = Arc::clone(harness.watcher.shared());
    let device = cpu();
    let words = |count: u64| cpu_words(&device, count, 0);
    let flags = [words(EXPERTS as u64), words(EXPERTS as u64)];
    let reads = harness
        .layers
        .iter()
        .map(|_| words(crate::FlightDepth::PIPELINED.steps(PLACES) * EXPERTS as u64))
        .collect::<Vec<_>>();
    let placed = PlacedWords {
        flags: flags.to_vec(),
        layers: reads.iter().map(|reads| PlacedLayerWords { group_reads: reads.clone(), stride: EXPERTS }).collect(),
    };

    // Under residency lock, release two held bank slots (no write-back,
    // `back: None`), quarantine slot 1 in `ExpertTransport`, then run
    // `Residency::resize(..., copier = None)` directly to assert single-turn
    // termination without a copier.
    let mut state = residency::lock(&harness.watcher.state);
    let released = {
        let core = &mut state.core;
        core.steps
            .unbegun_beside_frontier(|_, at| core.directory.replenish_demand_free(0, 2, at, |_| true))
    };
    assert!(released >= 1, "expected at least one stamped-unmap releasing slot");
    assert!(state.core.directory.moving(), "releasing slot marks directory moving");

    // Quarantine every currently releasing slot in transport so `can_reuse_slot`
    // is permanently false.
    let quarantined_slots: Vec<DestSlot> = (0..4)
        .filter(|&slot| {
            matches!(
                state.core.directory.bank_record(0, slot),
                Some(crate::experts::records::Record::Releasing { .. })
            )
        })
        .map(|slot| DestSlot { group: 0, slot })
        .collect();
    assert!(!quarantined_slots.is_empty());
    shared.transport.quarantine_slots(&quarantined_slots);
    for &dest in &quarantined_slots {
        assert!(!shared.transport.can_reuse_slot(dest));
        shared.transport.with_slot_reuse_status(|check| {
            assert_eq!(check(dest), SlotReuse::Quarantined);
        });
    }

    // Run `Residency::resize` with `copier == None` for `Ask::Place`: MUST
    // drain the quarantined releasing slot(s) into `Record::Quarantined` and
    // answer `Ask::Place` in 1 step (returning `None`, not `Some(asked)`).
    let asked = super::super::resize::Asked::taken((
        super::super::resize::Ask::Place(placed),
        std::time::Instant::now(),
    ));
    let still_waiting = state.resize(asked, None);
    assert!(
        still_waiting.is_none(),
        "Ask::Place with copier == None and quarantined releasing slots must complete in 1 step"
    );
    assert!(!state.core.directory.moving(), "quarantined slots must not keep directory moving");
    for dest in quarantined_slots {
        assert_eq!(
            state.core.directory.bank_record(dest.group, dest.slot),
            Some(crate::experts::records::Record::Quarantined),
            "quarantined releasing slot must transition to Record::Quarantined (never Free)"
        );
    }
    // Discard the owed answer since we invoked `resize` directly in-lock.
    let _ = std::mem::take(&mut state.owed);
}

#[test]
fn shrink_under_traffic_hold_drains_queued_writeback_via_wait_traffic_quiet_and_succeeds_on_retry() {
    use crate::experts::directory::WriteBack;
    use magnitude_cost_model::Terms;

    let harness = promoting("reclaim-writeback-retry", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = Arc::clone(harness.watcher.shared());

    // Shrink host tier by 1 record (`8 -> 7 < EXPERTS`) so `tier.covers()` is
    // false and `surrender_banked` leaves banked experts without host copies,
    // causing the first bank shrink to queue write-backs.
    let _ = shared
        .shrink(Evicting::Landed, Candidates::one((TIER - 1) as usize, vec![(TIER - 1) as usize]), None)
        .unwrap();
    {
        let mut state = residency::lock(&harness.watcher.state);
        let wb = WriteBack {
            terms: Terms { compute: 1.0, drive: 4.0, link: 1.0, cpu: 0.0, memory: 0.0 },
            drive: 1.0,
            link: 0.0,
            demand_stall: 0.0,
        };
        let core = &mut state.core;
        core.directory.price_write_backs(0, Some(wb));
        core.steps.unbegun(|at| core.directory.surrender_banked(at));
        core.directory.retire_graces(crate::experts::directory::Point::whole(u64::MAX, 0, u64::MAX), &core.steps);
    }

    // Mirror `ExpertBank::reclaim`: hold traffic, wait quiet, loop while
    // `ShrinkOutcome::WritingBack` drains multi-record write-back batches.
    let _hold = shared.hold_traffic();
    shared.wait_traffic_quiet().unwrap();
    let mut writeback_batches = 0usize;
    let evicted = loop {
        match shared
            .shrink_outcome(Evicting::Bank, Candidates::one(2, vec![2]), None)
            .unwrap()
        {
            super::super::ShrinkOutcome::Evicted(evicted) => break evicted,
            super::super::ShrinkOutcome::WritingBack => {
                writeback_batches += 1;
                shared.wait_traffic_quiet().unwrap();
            }
            super::super::ShrinkOutcome::Unavailable | super::super::ShrinkOutcome::AtFloor => {
                panic!("unexpected ShrinkOutcome::Unavailable/AtFloor while evicting 2 bank records");
            }
        }
    };
    assert!(
        writeback_batches >= 1,
        "expected at least one ShrinkOutcome::WritingBack batch before eviction"
    );
    assert_eq!(evicted.slots, 2);
    assert_eq!(evicted.records[0].len(), 2);
}

#[test]
fn serve_evict_distinguishes_transient_pin_from_permanent_quarantine() {
    use crate::experts::transport::DestSlot;

    let harness = promoting("evict-pin-vs-quarantine", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = Arc::clone(harness.watcher.shared());

    let _hold = shared.hold_traffic();
    shared.wait_traffic_quiet().unwrap();

    // 1. Transiently pin all 4 bank slots via transport hit pins: eviction
    //    down to 2 slots cannot run right now, so `serve_evict` MUST classify
    //    this as `ShrinkOutcome::Unavailable` (transient), NOT `AtFloor`.
    let mut pins = shared.transport.pin_hit_records(0, &[0, 1, 2, 3]);
    let outcome = shared
        .shrink_outcome(Evicting::Bank, Candidates::one(2, vec![2]), None)
        .unwrap();
    assert!(
        matches!(outcome, super::super::ShrinkOutcome::Unavailable),
        "transiently pinned slots must report ShrinkOutcome::Unavailable"
    );
    crate::experts::transport::HitRecordLease::release_all(&shared.transport, &mut pins);

    // 2. Permanently quarantine 3 of the 4 bank slots: at most 1 slot can ever
    //    be evicted, so target 2 (needs 2 evictions) can NEVER succeed and
    //    `serve_evict` MUST report `ShrinkOutcome::AtFloor` (never spinning).
    shared
        .transport
        .quarantine_slots(&[
            DestSlot { group: 0, slot: 0 },
            DestSlot { group: 0, slot: 1 },
            DestSlot { group: 0, slot: 2 },
        ]);
    let outcome = shared
        .shrink_outcome(Evicting::Bank, Candidates::one(2, vec![2]), None)
        .unwrap();
    assert!(
        matches!(outcome, super::super::ShrinkOutcome::AtFloor),
        "permanently quarantined slots blocking all candidates must report ShrinkOutcome::AtFloor"
    );
}

#[test]
fn sync_reclaim_evict_step_retries_transient_pin_and_evicts_once_unpinned() {
    let harness = promoting("sync-reclaim-transient-pin", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = Arc::clone(harness.watcher.shared());

    let _hold = shared.hold_traffic();
    shared.wait_traffic_quiet().unwrap();

    // Pin all 4 slots transiently and release them from a background thread
    // shortly after `sync_reclaim_evict_step` begins retrying.
    let mut pins = shared.transport.pin_hit_records(0, &[0, 1, 2, 3]);
    let notify_shared = Arc::clone(&shared);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(12));
        crate::experts::transport::HitRecordLease::release_all(&notify_shared.transport, &mut pins);
        notify_shared.events().notify();
    });

    let (mut wb_retries, mut wait_quiet_ms, mut shrink_ms) = (0u32, 0.0f64, 0.0f64);
    let step = crate::experts::bank::sync_reclaim_evict_step(
        &shared,
        Evicting::Bank,
        || Ok(Candidates::one(2, vec![2])),
        crate::experts::bank::SYNC_RECLAIM_UNAVAILABLE_RETRIES,
        crate::experts::bank::SYNC_RECLAIM_UNAVAILABLE_WAIT_STEP,
        &mut wb_retries,
        &mut wait_quiet_ms,
        &mut shrink_ms,
    )
    .unwrap();
    releaser.join().unwrap();

    match step {
        crate::experts::bank::SyncEvictStep::Evicted(evicted) => {
            assert_eq!(evicted.slots, 2);
            assert_eq!(evicted.records[0].len(), 2);
        }
        other => panic!("expected SyncEvictStep::Evicted after transient pin cleared, got {other:?}"),
    }
}

#[test]
fn sync_reclaim_evict_step_returns_pending_bounded_when_pin_persists_and_at_floor_immediately_when_quarantined() {
    use crate::experts::transport::DestSlot;

    let harness = promoting("sync-reclaim-bounded-pending", 4, TIER);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = Arc::clone(harness.watcher.shared());

    let _hold = shared.hold_traffic();
    shared.wait_traffic_quiet().unwrap();

    // Case 1: Transient pin remains held across the bounded retry budget ->
    // MUST terminate promptly with `SyncEvictStep::Pending` (NEVER `AtFloor`
    // and NEVER infinite busy-spin).
    let mut pins = shared.transport.pin_hit_records(0, &[0, 1, 2, 3]);
    let (mut wb_retries, mut wait_quiet_ms, mut shrink_ms) = (0u32, 0.0f64, 0.0f64);
    let started = std::time::Instant::now();
    let step = crate::experts::bank::sync_reclaim_evict_step(
        &shared,
        Evicting::Bank,
        || Ok(Candidates::one(2, vec![2])),
        3,
        std::time::Duration::from_millis(2),
        &mut wb_retries,
        &mut wait_quiet_ms,
        &mut shrink_ms,
    )
    .unwrap();
    let elapsed = started.elapsed();
    assert!(
        matches!(step, crate::experts::bank::SyncEvictStep::Pending),
        "persisting transient pin must report SyncEvictStep::Pending, got {step:?}"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "bounded retry must not hang or spin unboundedly (took {elapsed:?})"
    );
    crate::experts::transport::HitRecordLease::release_all(&shared.transport, &mut pins);

    // Case 2: Permanently quarantined slots block all candidates -> MUST
    // return `SyncEvictStep::AtFloor` immediately on the very first attempt
    // with zero retry wait.
    shared
        .transport
        .quarantine_slots(&[
            DestSlot { group: 0, slot: 0 },
            DestSlot { group: 0, slot: 1 },
            DestSlot { group: 0, slot: 2 },
        ]);
    let (mut wb2, mut wait2, mut shrink2) = (0u32, 0.0f64, 0.0f64);
    let step = crate::experts::bank::sync_reclaim_evict_step(
        &shared,
        Evicting::Bank,
        || Ok(Candidates::one(2, vec![2])),
        16,
        std::time::Duration::from_millis(50),
        &mut wb2,
        &mut wait2,
        &mut shrink2,
    )
    .unwrap();
    assert!(
        matches!(step, crate::experts::bank::SyncEvictStep::AtFloor),
        "permanently quarantined slots must report SyncEvictStep::AtFloor immediately, got {step:?}"
    );
    assert_eq!(wait2, 0.0, "AtFloor must not incur any retry wait");
}

#[test]
fn deferred_lock_preserves_owed_records_until_publish_lock_drops() {
    let harness = prompted("deferred-drop", EXPERTS, 4);
    let records = Records::new(vec![None], RECORD).unwrap();

    {
        let mut state = residency::lock_deferred(&harness.watcher.state);
        state.owed.deferred_records.push(records);
    }
    {
        let state = residency::lock_deferred(&harness.watcher.state);
        assert_eq!(
            state.owed.deferred_records.len(),
            1,
            "lock_deferred (publish_on_drop = false) must retain deferred_records across drop"
        );
    }
    {
        let state = residency::lock(&harness.watcher.state);
        assert_eq!(state.owed.deferred_records.len(), 1);
    }
    {
        let state = residency::lock_deferred(&harness.watcher.state);
        assert!(
            state.owed.deferred_records.is_empty(),
            "publish_on_drop = true must drain and drop deferred_records outside the lock"
        );
    }
}

/// On an unmapped unified bank (`Placer::Bank` with `Group::tier == None`, as
/// on 3-heap Windows Radeon 780M where `bank_stores` lives in `DeviceOnly`),
/// `Cover` stays inactive, `Join::Landed` joins directory slots without
/// `tier_views`, and `Evicting::Landed` shrinks cleanly without touching `tier`.
#[test]
fn unmapped_bank_handles_join_cover_and_shrink_without_tier_views() {
    let harness = lending("unmapped-bank", EXPERTS, u64::from(TIER), 2, STAGING, DECODE, TIER, Placer::Bank, false);
    let shared = harness.watcher.shared().clone();
    {
        let mut state_guard = residency::lock(&harness.watcher.state);
        let state = &mut *state_guard;
        for group in &mut state.core.groups {
            group.tier = None;
        }
        assert!(!state.core.has_tier());
        assert!(!state.prefetch.covering(&state.core));
        state.prefetch.cover(&mut state.core, &state.shared, true, |_| false);
        assert!(!state.prefetch.covering(&state.core));
    }

    // Grow directory records via Join::Landed with empty views (as Stores::records is skipped).
    shared.join(super::Join::Landed {
        records: vec![vec![TIER, TIER + 1]],
        views: Vec::new(),
        ready_at: 0,
    });
    shared.joins.wait_taken();

    // Evicting::Landed shrinks without forming TierTensor views.
    let candidates = Candidates::one(2, vec![2]);
    let evicted = shared
        .shrink(Evicting::Landed, candidates, None)
        .expect("unmapped bank shrink succeeds")
        .expect("eviction completes immediately");
    assert_eq!(evicted.slots, 2);
}

/// Regression test (#421): `Shared::wake_residency()` must notify `events`
/// without closing `ResizeHandoff`, so subsequent `shrink_outcome` asks succeed
/// cleanly; and `Shared::stop_serving()` (closing `ResizeHandoff` without
/// setting `life.ended()`) must make `ask_locked` return `Err` instead of
/// hanging forever on `Resize::Closed`.
#[test]
fn wake_residency_keeps_resize_handoff_open_and_stop_serving_fails_fast() {
    let harness = lending("wake-residency-and-close", EXPERTS, 4, 1, 3, DECODE, 7, Placer::Tier, true);
    harness.promoted(0, &[0, 1, 2, 3]);
    let shared = Arc::clone(harness.watcher.shared());

    let seen_before = shared.events().seen();
    shared.wake_residency();
    assert!(
        shared.events().seen() > seen_before,
        "wake_residency must advance the load's events counter to wake expert-residency"
    );

    // A shrink ask after `wake_residency()` must succeed without deadlocking.
    let shrink_shared = shared.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let res = shrink_shared.shrink_outcome(Evicting::Bank, Candidates::one(2, vec![2]), None);
        let _ = tx.send(res.map(|o| o.into_evicted().map(|e| e.slots)));
    });
    let slots = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("shrink_outcome must not deadlock after wake_residency()")
        .expect("shrink_outcome succeeds")
        .expect("shrink evicts to 2 slots");
    handle.join().expect("shrink thread joined");
    assert_eq!(slots, 2);

    // `stop_serving()` closes `ResizeHandoff` without setting `life.ended()`.
    // A subsequent resize ask must fail fast with `Err` instead of blocking.
    shared.stop_serving();
    assert_eq!(shared.life.ended(), None);
    let closed_shared = shared.clone();
    let (tx2, rx2) = std::sync::mpsc::channel();
    let handle2 = std::thread::spawn(move || {
        let res = closed_shared.shrink_outcome(Evicting::Bank, Candidates::one(1, vec![1]), None);
        let _ = tx2.send(res.is_err());
    });
    let errored = rx2
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("shrink_outcome must fail fast on Resize::Closed after stop_serving()");
    handle2.join().expect("closed shrink thread joined");
    assert!(errored, "shrink_outcome on closed ResizeHandoff must return Err");
}

/// Regression test (#413): `Ask::BeginRehome` (`ask.waits() == true`) must call
/// `self.events().notify()` after `between_flights` posts the ask; otherwise a
/// sleeping `expert-residency` thread never wakes at idle and deadlocks into
/// the 5-second watchdog `SIGABRT`.
#[test]
fn begin_rehome_wakes_sleeping_residency_without_deadlock() {
    let harness = lending("begin-rehome-wakes-idle", EXPERTS, 4, 1, 3, DECODE, 7, Placer::Tier, true);
    let shared = Arc::clone(harness.watcher.shared());

    // Give `expert-residency` time to settle into its idle `events.wait(seen)`.
    std::thread::sleep(std::time::Duration::from_millis(50));

    let rehome_shared = shared.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let res = rehome_shared.run_rehome_transaction(|_plans, _committed| Ok(()));
        let _ = tx.send(res.map(|_| ()));
    });
    rx.recv_timeout(std::time::Duration::from_secs(2))
        .expect("begin_rehome must wake sleeping expert-residency instead of deadlocking")
        .expect("begin_rehome succeeds at idle");
    handle.join().expect("begin_rehome thread joined");
}

/// Regression test for the `BankTier::Host` shrink hole panic
/// (`source.rs:193: record X of Y is a hole`): shrinking `Evicting::Landed`
/// while a decode step is still in flight must:
/// 1. Report `Evicted::release_at > shared.frontier()` so `ExpertBank` keeps
///    evicted pooled slabs backed until every step `< release_at` has ended;
/// 2. Defer fixed `Records` view stripping (`deferred_tier_views`) until
///    `frontier() >= release_at` so concurrent CPU-site `Records::hold` calls
///    never observe an evicted record as a hole while the step still runs.
#[test]
fn host_shrink_during_running_step_preserves_evicted_records_until_frontier_passes() {
    use crate::experts::source::RecordStore;

    struct PooledStore {
        store: Arc<seismic::SlabTensor>,
        region: usize,
    }

    impl RecordStore for PooledStore {
        fn view(&self, record: u64) -> Option<seismic::Tensor> {
            self.store.slab_region(record as usize, self.region).unwrap()
        }

        fn holds(&self, record: u64) -> bool {
            self.store.is_backed(record as usize)
        }

        fn count(&self) -> u64 {
            self.store.capacity() as u64
        }
    }

    // Part A: Fixed `Records` (harness default) — `address_tier` hole removal
    // must defer until the running step ends (`frontier() >= release_at`).
    {
        let harness = lending("host-shrink-running-fixed", EXPERTS, 4, 1, 3, DECODE, 7, Placer::Tier, false);
        for expert in 0..3 {
            harness.request(&[expert]).complete().unwrap();
        }
        harness.tier_ready();
        let shared = Arc::clone(harness.watcher.shared());

        let running = harness.step();
        let step_seq = running.sequence();
        assert_eq!(shared.frontier(), step_seq);

        let candidates = Candidates { shallowest: 5, deepest: 4, records: Box::new(|slots| vec![slots]) };
        let evicted = shared
            .shrink(Evicting::Landed, candidates, None)
            .expect("host shrink succeeds")
            .expect("host shrink evicts records");
        assert!(
            !evicted.records[0].is_empty(),
            "expected at least one evicted host record"
        );
        assert!(
            evicted.release_at > step_seq,
            "release_at ({}) must lie past the running step ({step_seq})",
            evicted.release_at
        );
        assert!(
            shared.frontier() < evicted.release_at,
            "frontier ({}) must trail release_at ({}) while step {step_seq} still runs",
            shared.frontier(),
            evicted.release_at
        );

        // Every evicted record must still be holdable on the tier `Records`
        // (matching `SiteRecords::weights` -> `Records::hold`) while `running`
        // is still in flight.
        let tier_records: Vec<crate::experts::source::Records> = {
            let state = residency::lock(&harness.watcher.state);
            assert!(
                !state.deferred_tier_views.is_empty(),
                "fixed tier view hole removal must be deferred while step runs"
            );
            state.core.groups[0]
                .tier
                .as_ref()
                .expect("Placer::Tier has tier tensors")
                .iter()
                .map(|t| t.records.clone())
                .collect()
        };
        for &rec in &evicted.records[0] {
            for records in &tier_records {
                let held = records.hold(u64::from(rec));
                assert!(!held.as_ptr().is_null());
            }
        }

        // Complete the running step: frontier advances past `release_at` and
        // `Residency::retire` drains `deferred_tier_views`.
        drop(harness.route_at(&running, 0, &[]));
        running.complete().unwrap();
        assert!(
            shared.frontier() >= evicted.release_at,
            "frontier ({}) must reach release_at ({}) once step completes",
            shared.frontier(),
            evicted.release_at
        );
        eventually("deferred_tier_views did not drain after step ended", || {
            let mut state = residency::lock(&harness.watcher.state);
            state.retire();
            state.deferred_tier_views.is_empty()
        });
        let updated_records = {
            let state = residency::lock(&harness.watcher.state);
            state.core.groups[0].tier.as_ref().unwrap()[0].records.clone()
        };
        for &rec in &evicted.records[0] {
            assert!(
                !updated_records.holds(u64::from(rec)),
                "evicted record {rec} becomes a hole only after frontier >= release_at"
            );
        }
    }

    // Part B: Pooled `Records` over a real `SlabTensor` (the exact production
    // `BankTier::Host` -> `source.rs:193` CPU-site path) — `release_at` gates
    // `free_slabs` until `frontier() >= release_at`, so `Records::hold` stays
    // valid throughout the in-flight step and only frees afterward.
    {
        const TIER_SLOTS: usize = 7;
        let harness = lending("host-shrink-running-pooled", EXPERTS, 4, 1, 3, DECODE, TIER_SLOTS as u32, Placer::Tier, false);
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let tier_count = {
            let state = residency::lock(&harness.watcher.state);
            state.core.groups[0].tier.as_ref().expect("Placer::Tier has tier").len()
        };
        let record_i32s = RECORD / 4;
        let regions: Vec<seismic::SlabRegion> = (0..tier_count)
            .map(|_| seismic::SlabRegion { element: seismic::Element::i32(), row_shape: vec![record_i32s] })
            .collect();
        let layout = seismic::SlabLayout::for_regions(1, TIER_SLOTS as u64, &regions).unwrap();
        let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
        let pool = seismic::Pool::open(&seismic::PoolCharges::one(&charges), seismic::Contract::Shared, granule, TIER_SLOTS as u64 * granule).unwrap();
        let store = Arc::new(seismic::SlabTensor::in_pool(&charges, &pool, 1, TIER_SLOTS as u64, &regions).unwrap());
        assert_eq!(store.add_slabs(TIER_SLOTS, seismic::SlabFill::Zeroed).unwrap(), (0..TIER_SLOTS).collect::<Vec<_>>());

        let pooled_records: Vec<crate::experts::source::Records> = (0..tier_count)
            .map(|region| {
                crate::experts::source::Records::pooled(
                    Arc::new(PooledStore { store: Arc::clone(&store), region }),
                    RECORD,
                )
            })
            .collect();
        {
            let mut state = residency::lock(&harness.watcher.state);
            let pooled_tier: Vec<TierTensor> = pooled_records
                .iter()
                .map(|records| TierTensor::new(records.clone(), seismic::Element::i32(), seismic::Element::i32(), [1, record_i32s], RECORD).unwrap())
                .collect();
            state.core.groups[0].tier = Some(pooled_tier);
        }

        for expert in 0..3 {
            harness.request(&[expert]).complete().unwrap();
        }
        harness.tier_ready();
        let shared = Arc::clone(harness.watcher.shared());

        let running = harness.step();
        let candidates = Candidates { shallowest: 5, deepest: 4, records: Box::new(|slots| vec![slots]) };
        let evicted = shared
            .shrink(Evicting::Landed, candidates, None)
            .expect("host shrink succeeds")
            .expect("host shrink evicts records");
        let evicted_slots: Vec<usize> = evicted.records[0].iter().map(|&r| r as usize).collect();
        assert!(!evicted_slots.is_empty());

        // Frontier has not reached `release_at`: bank defers `free_slabs`, so
        // `Records::hold` on every evicted record succeeds without hitting
        // `source.rs:193: record X is a hole`.
        assert!(shared.frontier() < evicted.release_at);
        for &slot in &evicted_slots {
            for records in &pooled_records {
                let held = records.hold(slot as u64);
                assert!(!held.as_ptr().is_null());
            }
        }

        // Once the in-flight step completes, `frontier() >= release_at` and
        // releasing the slabs via `free_slabs` is safe.
        drop(harness.route_at(&running, 0, &[]));
        running.complete().unwrap();
        assert!(shared.frontier() >= evicted.release_at);
        assert_eq!(store.free_slabs(&evicted_slots).unwrap(), evicted_slots.len());
        for &slot in &evicted_slots {
            assert!(!pooled_records[0].holds(slot as u64));
        }
    }
}
