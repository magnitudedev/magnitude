use super::*;

/// A front row's skips beyond the read-ahead window are held, never
/// dropped: with room beyond the demand reserve for one read ahead, a ring
/// of three skipped experts reads the first at once and each of the others
/// as the read before it frees its records, in the ring's order, so every
/// one lands for the next step's exact row.
#[test]
fn a_full_front_window_drops_nothing_and_reads_the_most_urgent_first() {
    let harness = layered("front-window", EXPERTS, 12, 2, WORDS.choices as u32 + 1);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();
    let skipped = [5, 6, 7];
    assert!(skipped.iter().all(|&expert| harness.in_tier(0, expert).is_none()), "the tier holds a skipped expert before its skip");
    let step = harness.two_row_step();
    harness.front_at(&step, 0, &skipped.map(|expert| expert as i32));
    // Each lands before the one ranked after it is read.
    eventually("a held skip was never read", || {
        let mut landed = [false; 3];
        for (at, expert) in skipped.into_iter().enumerate().rev() {
            landed[at] = harness.in_tier(0, expert).is_some();
        }
        assert!(landed.windows(2).all(|pair| pair[0] || !pair[1]), "a skip landed before one ranked ahead of it: {landed:?}");
        landed.iter().all(|&landed| landed)
    });
    drop(step);
}

/// A front row's read whose layer the next step has routed without
/// requesting it is cancelled as that step's front ring there shows the
/// pass, before the step ends: behind a line of demand reads, which no read
/// ahead passes, it ends only so, and holds the drive no longer, nor its
/// records.
#[test]
fn a_front_read_whose_layer_has_passed_is_cancelled_at_the_pass() {
    let _alone = alone();
    let harness = layered("front-passed", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();
    let ahead = Ahead::queue("front-passed-ahead");
    let fronts = || {
        let inbound = residency::lock(&harness.watcher.state).prefetch.describe();
        inbound.split("front ").nth(1).and_then(|rest| rest.split(',').next()).map(|count| count.parse::<usize>().unwrap())
    };
    let step = harness.two_row_step();
    harness.front_at(&step, 0, &[5]);
    eventually("the skip was never read ahead", || fronts() == Some(1));
    harness.route_at(&step, 0, &[]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
    // The next step routes layer 0 without requesting the skip, and its
    // front ring there shows it; it has not ended.
    let next = harness.two_row_step();
    harness.route_at(&next, 0, &[]);
    harness.front_at(&next, 0, &[]);
    eventually("the passed skip's read was never cancelled", || fronts() == Some(0));
    ahead.finish();
    harness.route_at(&next, 1, &[]);
    next.complete().unwrap();
}

/// A front row's read lands protected for the next step's exact row at its
/// layer (`is_future_read`): the reserve's refill unmaps older kept records
/// before it while its target `(step, layer)` is still ahead, so it stays for
/// the next step's exact row. Here `step` skips `(1, 5)` at layer 1, and
/// `next`'s misses at layer 0 trigger a refill that unmaps older kept records
/// while keeping `(1, 5)` ready for `next`'s layer 1.
#[test]
fn a_landed_front_read_outlasts_every_older_kept_record() {
    let harness = layered("front-ranked", EXPERTS, 12, 2, 4 + 4);
    // Older kept records: a step's misses before the skip, most of layer
    // 0's among them, so the next step's misses there are few.
    let seeding = harness.step();
    harness.request_at(&seeding, 0, &[0, 1, 2, 3]);
    harness.request_at(&seeding, 1, &[0, 1, 2]);
    seeding.complete().unwrap();
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();
    let older = (0..2)
        .flat_map(|layer| (0..EXPERTS).map(move |expert| (layer, expert)))
        .filter(|&(layer, expert)| harness.in_tier(layer, expert).is_some())
        .collect::<Vec<_>>();
    let step = harness.two_row_step();
    harness.front_at(&step, 1, &[5]);
    harness.tiering(1, &[5]);
    harness.route_at(&step, 0, &[]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
    harness.retired();
    harness.tier_ready();
    assert!(
        harness.in_tier(1, 5).is_some(),
        "the skip must stay protected across step retirement before next begins"
    );
    let lacking = (0..EXPERTS).filter(|&expert| harness.in_tier(0, expert).is_none()).take(WORDS.choices as usize).collect::<Vec<_>>();
    assert!(!lacking.is_empty(), "{lacking:?}");
    let next = harness.step();
    harness.request_at(&next, 0, &lacking);
    // Wait for `refill_tier` to unmap victims into `Host::Graced` without
    // demanding `graced() == 0` while `next` is still live before layer 1
    // (layer-1 graces cannot retire until `next` passes layer 1).
    eventually("the refill never completed", || !residency::lock(&harness.watcher.state).core.directory.refill_short());
    let unmapped = older.iter().filter(|&&(layer, expert)| harness.in_tier(layer, expert).is_none()).count();
    assert!(unmapped > 0, "the refill unmapped nothing older: {older:?}");
    assert!(harness.in_tier(1, 5).is_some(), "the skip was unmapped before {} older records still kept", older.len() - unmapped);
    harness.route_at(&next, 1, &[5]);
    next.complete().unwrap();
    harness.tier_ready();
}

/// A front row's names resolve against the exact row of the step they were
/// for once that step completes (`Ledger::resolve`), never before: a name it
/// did not choose counts against the ahead row's precision for its rank,
/// at which the row's next names are published.
#[test]
fn a_front_rows_names_calibrate_its_row_once_their_step_completes() {
    use crate::experts::interest::{Combination, Look, Row, Source};
    let harness = layered("front-calibrated", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();
    let key = Combination { nearest: Look::of(Source::Ahead(Row { index: 0, front: Some(crate::GuessKind::Chained) })), rank: 0, looks: 1 };
    let precision = || residency::lock(&harness.watcher.state).ledger.rate(0, key);
    let step = harness.two_row_step();
    let before = residency::lock(&harness.watcher.state).prefetch.front_read(0);
    harness.front_at(&step, 0, &[5]);
    eventually("the front ring was never read", || residency::lock(&harness.watcher.state).prefetch.front_read(0) != before);
    harness.route_at(&step, 0, &[]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
    assert_eq!(precision(), 1., "no outcome before the step it named completes: its bound");
    // The next step's exact row chooses another expert there.
    // It is the request's next pass, which binds the names to its step.
    let next = harness.begun().decoding([row(1000, None)].into_iter(), 0);
    harness.route_at(&next, 0, &[3]);
    harness.route_at(&next, 1, &[]);
    next.complete().unwrap();
    eventually("the step's outcomes were never learned", || precision() == 0.);
}

/// The front inbound reads of a harness's prefetch (`Prefetch::describe`).
fn fronts(harness: &Harness) -> Option<usize> {
    let inbound = residency::lock(&harness.watcher.state).prefetch.describe();
    inbound.split("front ").nth(1).and_then(|rest| rest.split(',').next()).map(|count| count.parse::<usize>().unwrap())
}

/// A verdict that a pass's guess did not stand (`Shared::decided`, which
/// the domain tells as it reconciles the pass, `ElasticBank::decided`)
/// drops the names of its request's rows past the wrong guess: the read of
/// one that no worker has begun is cancelled, and ends holding no drive nor
/// records, while the exact step it was named for has not even run.
#[test]
fn a_wrong_guess_cancels_the_unbegun_read_of_its_names() {
    use crate::operation::{RequestId, Rows, TokenId};
    use crate::{AheadVerdict, Guess, GuessKind};

    let _alone = alone();
    let harness = layered("front-wrong", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();
    let ahead = Ahead::queue("front-wrong-ahead");
    let step = harness.two_row_step();
    let sequence = step.sequence();
    harness.front_at(&step, 0, &[5]);
    eventually("the skip was never read ahead", || fronts(&harness) == Some(1));
    harness.route_at(&step, 0, &[]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
    // Its pass's verdict: its front row's guess, 7, was not the truth, 8.
    let pass = Rows::front(vec![Guess { token: TokenId(7), kind: GuessKind::Chained }], 0);
    harness.watcher.shared().decided(sequence, RequestId(1), &AheadVerdict::new(&pass, &[TokenId(8), TokenId(9)]));
    eventually("the wrong guess's read was never cancelled", || fronts(&harness) == Some(0));
    ahead.finish();
    assert_eq!(harness.in_tier(0, 5), None, "the cancelled read landed nothing");
}

/// Evicting a request's state or closing it tells the expert bank
/// (`ExecutorDomain::release_state` / `ExecutorDomain::close` ->
/// `ElasticBank::closed`), dropping its unbound ahead names and cancelling
/// their unbegun reads.
#[test]
fn evicting_or_closing_a_request_cancels_the_unbegun_read_of_its_names() {
    use crate::domain::fixtures::{bank_backends, banked, with_fake_bank_mut};
    use crate::operation::RequestId;
    use magnitude_family_contracts::PreparedModelInput;

    let _alone = alone();
    for evict in [true, false] {
        let label = if evict { "front-evict" } else { "front-close" };
        let harness = layered(label, EXPERTS, 12, 2, 4 + 4);
        harness.demand_step(4);
        harness.staging_free();
        harness.tier_ready();
        let (mut domain, mut bindings) = banked(bank_backends()[0], 4, 4);
        let shared = harness.watcher.shared().clone();
        with_fake_bank_mut(&mut domain, |bank| {
            bank.on_closed = Some(Box::new(move |request| {
                shared.closed(request);
            }));
        });
        let request = RequestId(1);
        domain.install_input(request, PreparedModelInput::continuation_only()).unwrap();
        domain.open_state(domain.unchained(&mut bindings).expect("no chain is under way"), request, None, 0).unwrap();

        let ahead = Ahead::queue(&format!("{label}-ahead"));
        let step = harness.two_row_step();
        harness.front_at(&step, 0, &[5]);
        eventually("the skip was never read ahead", || fronts(&harness) == Some(1));
        if evict {
            domain.release_state(&[request]).unwrap();
        } else {
            domain.close(request).unwrap();
        }
        eventually("the request's ahead read was never cancelled", || fronts(&harness) == Some(0));
        ahead.finish();
        harness.route_at(&step, 0, &[]);
        harness.route_at(&step, 1, &[]);
        step.complete().unwrap();
        assert_eq!(harness.in_tier(0, 5), None, "{label}: the cancelled read landed nothing");
    }
}

/// On a two-row pass that never parks on a demand miss, reading a later
/// layer's front ring proves the device is past earlier layers' passes:
/// kept records unmapped into `Host::Graced` at layer 0 retire to ready as
/// layer 1's front ring is read, so front-row skips beyond the initial
/// ready reserve read ahead and land during the pass rather than waiting
/// for the step to end.
#[test]
fn a_non_parking_pass_retires_graced_tier_records_from_its_rings() {
    use crate::experts::horizon::{Reader, Tier};

    let harness = lending("front-ring-retire", EXPERTS, 4, 2, WORDS.choices as u32 + 1, DECODE, 11, Placer::Tier, false);
    // Seed layer 0's four incumbents across two steps (`[0, 1]` then `[2, 3]`)
    // and layer 1's `[0, 1]` on the second step, followed by one decay step
    // routing the unseen skips `[4, 5, 6, 7]` (layer 0) and `[2, 3]` (layer 1)
    // without fetching them. That leaves all six incumbents kept with zero
    // carryover prefetch and a strict `Tier::HOST` (`V + H`) ranking order:
    // `(0, 0..4)` (1/3 steps) < `(1, 0..2)` (1/2 steps) < skips (certain
    // `p = 1.0` uses), so layer 0's four skips grace all four layer-0
    // incumbents first and layer 1's front ring retires them mid-step.
    let seed_0 = harness.step();
    harness.request_at(&seed_0, 0, &[0, 1]);
    harness.route_at(&seed_0, 1, &[]);
    seed_0.complete().unwrap();
    harness.staging_free();
    harness.retired();
    harness.tier_ready();
    let seed_1 = harness.step();
    harness.request_at(&seed_1, 0, &[2, 3]);
    harness.request_at(&seed_1, 1, &[0, 1]);
    seed_1.complete().unwrap();
    harness.staging_free();
    harness.retired();
    harness.tier_ready();
    eventually("decode history never ranked", || harness.watcher.shared().telemetry.fed_all());
    harness.tier_ready();
    let decay = harness.step();
    let next_step_sequence = decay.sequence() + 1;
    harness.route_at(&decay, 0, &[4, 5, 6, 7]);
    harness.route_at(&decay, 1, &[2, 3]);
    decay.complete().unwrap();
    harness.staging_free();
    harness.retired();
    harness.tier_ready();
    eventually("decode history never ranked", || harness.watcher.shared().telemetry.fed_all());
    harness.tier_ready();

    // With 11 tier records and reserve 5 (demand 4 + 1 ahead), 6 unprotected
    // incumbents stay kept (four at layer 0 ranked below both `(1, 0..2)` and
    // the skips' certain uses, and `(1, 0..2)` ranked below layer 1's skips)
    // and 5 records are ready. Skipping `[4, 5, 6, 7]` at layer 0 lands all 4
    // and graces layer 0's four incumbents, leaving only 1 ready record;
    // reading layer 1's front ring of `[2, 3]` advances residency past layer 0,
    // retiring those 4 graced records to ready while `step` still runs so
    // `(1, 3)` claims a record and lands mid-step.
    let (counts, diag, l1_kept, l0_lacked, l1_lacked, victims, rank_checks) = {
        let state = residency::lock(&harness.watcher.state);
        let directory = &state.core.directory;
        let host = directory.host(0);
        let counts = (host.records(), host.reserve(), host.ready());
        let l0_all: Vec<_> = (0..EXPERTS).filter(|&e| directory.in_tier(0, e)).collect();
        let l1_all: Vec<_> = (0..EXPERTS).filter(|&e| directory.in_tier(1, e)).collect();
        let diag = format!(
            "graced={} l0={l0_all:?} l1={l1_all:?} inbound={}",
            host.graced(),
            state.prefetch.describe(),
        );
        let l1_kept = directory.in_tier(1, 0) && directory.in_tier(1, 1);
        let l0_lacked = (4..8).all(|expert| !directory.in_tier(0, expert));
        let l1_lacked = (2..4).all(|expert| !directory.in_tier(1, expert));
        let victims: Vec<usize> = (0..EXPERTS).filter(|&expert| directory.in_tier(0, expert)).collect();
        let reuse = directory.reuse_now();
        let mut rank_checks = Vec::new();
        for &victim in &victims {
            let victim_rank = reuse.rank(0, victim, Tier::HOST, Reader::Move, None);
            for skip in 4..8 {
                let skip_rank = reuse.rank_of(0, skip, reuse.expected_with(0, skip, Tier::HOST, next_step_sequence + 1, 1.0));
                rank_checks.push((0, victim, skip, victim_rank, skip_rank));
            }
            for l1 in 0..2 {
                let l1_rank = reuse.rank(1, l1, Tier::HOST, Reader::Move, None);
                rank_checks.push((0, victim, l1, victim_rank, l1_rank));
            }
        }
        for l1 in 0..2 {
            let l1_rank = reuse.rank(1, l1, Tier::HOST, Reader::Move, None);
            for skip in 2..4 {
                let skip_rank = reuse.rank_of(1, skip, reuse.expected_with(1, skip, Tier::HOST, next_step_sequence + 1, 1.0));
                rank_checks.push((1, l1, skip, l1_rank, skip_rank));
            }
        }
        (counts, diag, l1_kept, l0_lacked, l1_lacked, victims, rank_checks)
    };
    assert_eq!(counts, (11, 5, 5), "record counts before the pass ({diag})");
    assert!(l1_kept, "layer 1's incumbents kept");
    assert!(l0_lacked, "layer 0's skips lacked");
    assert!(l1_lacked, "layer 1's skips lacked");
    assert_eq!(victims.len(), 4, "four layer-0 incumbents kept before the pass: {victims:?}");
    for (layer, victim, other, victim_rank, other_rank) in rank_checks {
        assert!(
            victim_rank < other_rank,
            "incumbent ({layer}, {victim}) ({victim_rank:?}) must rank below ({other}) ({other_rank:?})"
        );
    }
    let step = harness.two_row_step();
    assert_eq!(step.sequence(), next_step_sequence);
    harness.front_at(&step, 0, &[4, 5, 6, 7]);
    eventually("layer 0's fourth skip never landed", || harness.in_tier(0, 7).is_some());
    harness.front_at(&step, 1, &[2, 3]);
    eventually("graced tier records never retired from ring progress during the pass", || {
        harness.in_tier(1, 3).is_some()
    });
    harness.route_at(&step, 0, &[]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
}

/// Goal A Deletion Gate: with zero layer-hint machinery compiled, a
/// `FrontRows`-only name published to `NameLedger`
/// (`When::Pass { request, pass: P + 1 }`) launches a `Prefetch::read_ahead`
/// during `Told::DraftWindow`, and `Prefetch::want` at `P + 1` adopts that
/// exact same in-flight read once.
#[test]
fn front_rows_read_ahead_launches_in_draft_window_and_want_adopts_once() {
    use crate::experts::interest::{Lineage, Name, Row, Source, Told, When};
    use crate::experts::watcher::At;
    use crate::{GuessKind, RequestId};
    use std::num::NonZeroU8;

    let _alone = alone();
    let harness = layered("front-draft-window-adopt", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();

    // Hold the drive queue so the read ahead launched during `DraftWindow`
    // stays in flight until `P + 1` arrives and calls `Prefetch::want`.
    let ahead = Ahead::queue("front-draft-window-queue");

    // Pass P completes on request 1 (pass 1).
    let pass_p = harness.two_row_step();
    let pass_p_seq = pass_p.sequence();
    harness.route_at(&pass_p, 0, &[]);
    harness.route_at(&pass_p, 1, &[]);
    pass_p.complete().unwrap();
    harness.retired();

    // Publish a FrontRows-only name for `When::Pass { request: 1, pass: 2 }`
    // and open `Told::DraftWindow`.
    {
        let mut state = residency::lock(&harness.watcher.state);
        let name = Name {
            source: Source::Ahead(Row { index: 0, front: Some(GuessKind::Head) }),
            when: When::Pass { request: RequestId(1), pass: 2, estimate: pass_p_seq + 1 },
            rank: 0,
            from: At::whole(pass_p_seq, 0),
            candidate: true,
            lineage: Some(Lineage { request: RequestId(1), row: 1, guessed: NonZeroU8::MIN }),
        };
        state.ledger.publish(0, 5, name, Instant::now());
    }
    harness.watcher.shared().tell(Told::DraftWindow { estimated_seconds: 1.0 });

    // `Prefetch::read_ahead` launches during `DraftWindow`.
    eventually("front-rows read ahead never launched in DraftWindow", || {
        harness.watcher.shared().costs().front.reads == 1
    });

    // Pass P + 1 begins and requests expert 5 at layer 0: `Prefetch::want`
    // adopts that exact same in-flight read once without issuing a second read.
    let pass_p1 = harness.two_row_step();
    let before_unanticipated = harness.watcher.shared().costs().layers[0].unanticipated;
    harness.request_at(&pass_p1, 0, &[5]);
    let (record, verdict) = harness.answer(0, pass_p1.sequence(), 0);
    assert_eq!(verdict, Some(Answer::Answered));
    assert_eq!(harness.in_tier(0, 5), Some(record));
    harness.route_at(&pass_p1, 1, &[]);
    pass_p1.complete().unwrap();

    let costs = harness.watcher.shared().costs();
    assert_eq!(costs.front.reads, 1, "only the single DraftWindow read ahead was issued");
    assert_eq!(costs.layers[0].reading, 1, "Prefetch::want adopted the in-flight read once");
    assert_eq!(costs.layers[0].unanticipated, before_unanticipated, "adopted read is not an unanticipated demand read");
    ahead.finish();
}

/// Design A mixed `(1 + K + F)` decode step: `STEP_FRONT` marks ONLY the `F`
/// tail row(s), so `1 + K` exact+acceptable rows stay on the demand path while
/// `F`-only misses are excluded from immediate demand routing (`exact`).
#[test]
fn mixed_verify_and_front_step_withholds_f_only_rows_from_demand() {
    use crate::experts::watcher::steps::AheadOf;

    let harness = layered("mixed-kf-front", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();

    // Build a mixed 3-row decode step: row 0 = exact, row 1 = acceptable (K=1), row 2 = front (F=1).
    let rows = [
        row(1000, None),
        row(1001, Some(AheadOf::new(1, 1, 0))),
        row(1002, Some(AheadOf::new(1, 1, 1))),
    ];
    let step = harness.begun().decoding(rows.into_iter(), 0);
    // Bit 0 (exact) and bit 1 (acceptable K=1) are NOT front; bit 2 (front F=1) IS front!
    assert_eq!(step.front(), 1 << 2, "only the F tail row sets STEP_FRONT");
    harness.route_at(&step, 0, &[]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
}

/// Real `Prefetch::derive()` regression test for compute-bound idle-NVMe hosts:
/// With an UNTRAINED predictor (cold-start `p = 1.0` prior, `Class::Expected`),
/// when an unbegun retained read `A` already consumes the remaining compute
/// window (`t_read = 2.0 ms > 1.8 ms` remaining window), `derive()` must retain
/// `A` and refuse to issue a second `Class::Expected` read `B` (no `B` ticket
/// in `inbound`), while genuine due/demand reads still proceed normally.
#[test]
fn derive_retains_unbegun_read_and_refuses_second_speculative_issue_when_window_exhausted() {
    use magnitude_cost_model::{PathAdmission, ReadLine, Terms};

    let _alone = alone();
    let harness = layered("derive-window-exhaustion", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();

    // Compute-bound GB10-like regime (`!drive_binds() && !drive_exceeds_compute()`):
    // 2 layers with `compute = 3.6 ms` -> 1 remaining layer gives `1.8 ms` window.
    // `line` has `2.0 ms` floor per read so a single retained unbegun read `A`
    // (`2.0 ms`) already exhausts the `1.8 ms` remaining window.
    let line = ReadLine::new(2.0e-3, 1.0 / 4.9e9).expect("valid drive line");
    let admission = PathAdmission::drive(
        Terms { compute: 3.6e-3, drive: 0.5e-3, link: 0.0, cpu: 0.0, memory: 0.0 },
        Some(line),
        Some(0.5e-3),
        None,
    );
    harness.watcher.shared.telemetry.set_test_admission(Some(admission));

    // Hold reads unbegun on the drive queue so `A` stays unbegun while `B` is offered.
    // Predictor is intentionally UNTRAINED (cold-start `p = 1.0` `Class::Expected`).
    let ahead = Ahead::queue("derive-window-exhaustion-ahead");
    let step = harness.two_row_step();
    harness.front_at(&step, 0, &[5]);
    eventually("retained read A was never queued", || {
        residency::lock(&harness.watcher.state).prefetch.has_inbound((0, 5))
    });

    // Offer both retained `A` (expert 5) and absent `B` (expert 6) at layer 0
    // on the same step, then run `derive()` directly while `A` is unbegun and
    // already exhausts the 1.8 ms remaining compute window.
    harness.front_at(&step, 0, &[5, 6]);
    let (has_a, has_b) = {
        let mut guard = residency::lock(&harness.watcher.state);
        let state = &mut *guard;
        let _ = state.prefetch.derive_for_test(&mut state.core, &mut state.ledger, &harness.watcher.shared, None);
        (state.prefetch.has_inbound((0, 5)), state.prefetch.has_inbound((0, 6)))
    };

    assert!(has_a, "retained unbegun read A must remain in inbound");
    assert!(
        !has_b,
        "derive() must not issue Class::Expected read B (even with untrained p=1.0 prior) when retained unbegun A exhausts the 1.8 ms window"
    );

    // Genuine due/demand read for expert 6 still proceeds normally once the
    // drive queue is released.
    ahead.finish();
    harness.request_at(&step, 0, &[6]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
    assert!(
        harness.in_tier(0, 6).is_some(),
        "genuine due/demand read for expert 6 must still proceed and land"
    );
}

/// Regression test for Issue #657: on boundary-parked backends (`parks.kept()`,
/// Vulkan/RADV), `Prefetch::read_rings` must NOT poll `BankPart::Front`
/// mid-dispatch before `DecodeFront` completes its visibility boundary
/// (`Parks::decode_front_visible`).
///
/// Reproduces the exact RADV cross-cache-line torn-read hazard:
/// - Step 1 had row 5 as a front row and completed `DecodeFront` at layer 1.
/// - Step 2 is a hybrid `(1 + 5 + 1)` pass where row 5 is an acceptable row
///   and row 6 is a front row.
/// - While step 2's `DecodeFront` at layer 1 is still in flight
///   (`decode_front_visible(1) == step 1 < step 2`), cache line 0
///   (`RING_SEQUENCE = step 2`, `RING_COUNT`, `RING_GUESSES` with row 6
///   `Chained` and row 5 `0`) becomes host-visible before cache line 1+
///   (`entries[1].HINT_ROW`, still holding stale row 5 from step 1).
/// - Without the boundary-parked visibility gate, `Prefetch::name` panics at
///   `prefetch.rs:1930`: `step <seq>'s front ring at layer 1 names row 5, an acceptable row`.
/// - With the gate, `rings()` withholds reading step 2's uncommitted ring and
///   preserves `seen[1]`, then reads step 2 cleanly once `DecodeFront` finishes
///   and advances `decode_front_visible(1)` to step 2.
#[test]
fn boundary_parked_front_ring_withholds_uncommitted_torn_write_and_reads_once_visible() {
    use crate::experts::watcher::steps::{AheadOf, low_word};

    let harness = layered("issue-657-boundary-front-ring", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();

    // Hold residency across the test so background `expert-requests` does not
    // race with our deterministic `state.rings(...)` calls.
    let shared = harness.watcher.shared.clone();
    shared.parks.set_kept_for_test(true);

    // Step 1: pure front pass of depth 5 (row 0 = exact, rows 1..=5 = front).
    let step1_rows = [
        row(1000, None),
        row(1001, Some(AheadOf::new(1, 0, 0))),
        row(1002, Some(AheadOf::new(1, 0, 1))),
        row(1003, Some(AheadOf::new(1, 0, 2))),
        row(1004, Some(AheadOf::new(1, 0, 3))),
        row(1005, Some(AheadOf::new(1, 0, 4))),
    ];
    let step1 = harness.begun().decoding(step1_rows.into_iter(), 0);
    assert_eq!(step1.front() & (1 << 5), 1 << 5);
    let ring = &harness.layers[1].6;
    for (idx, expert) in [5i32, 6].into_iter().enumerate() {
        let entry = constants::HINT_ENTRY(idx as u64) as usize;
        ring.store(entry + constants::HINT_EXPERT as usize, expert);
        ring.store(entry + constants::HINT_RANK as usize, 0);
        ring.store(entry + constants::HINT_ROW as usize, 5);
        ring.store(entry + constants::HINT_WEIGHT as usize, 0);
    }
    ring.store(constants::RING_COUNT as usize, 2);
    ring.store(constants::RING_GUESSES as usize, guesses(&step1));
    ring.store(constants::RING_SEQUENCE as usize, low_word(step1.sequence()));
    shared.parks.mark_decode_front_visible(0, step1.sequence());
    shared.parks.mark_decode_front_visible(1, step1.sequence());

    {
        let mut state = residency::lock(&harness.watcher.state);
        let served = vec![0; state.core.layers.len()];
        let _ = state.rings(&shared, &served, false, None);
    }
    harness.route_at(&step1, 0, &[]);
    harness.route_at(&step1, 1, &[]);
    step1.complete().unwrap();

    // Step 2: hybrid (1 + 5 + 1) verify+front pass: rows 1..=5 are acceptable, row 6 is front.
    let step2_rows = [
        row(1006, None),
        row(1007, Some(AheadOf::new(1, 5, 0))),
        row(1008, Some(AheadOf::new(1, 5, 1))),
        row(1009, Some(AheadOf::new(1, 5, 2))),
        row(1010, Some(AheadOf::new(1, 5, 3))),
        row(1011, Some(AheadOf::new(1, 5, 4))),
        row(1012, Some(AheadOf::new(1, 5, 5))),
    ];
    let step2 = harness.begun().decoding(step2_rows.into_iter(), 0);
    assert_eq!(step2.front(), 1 << 6);

    // Hold residency across the torn-write simulation so the background
    // `expert-requests` thread cannot race with our deterministic `rings()` call.
    {
        let mut state = residency::lock(&harness.watcher.state);
        // Simulate mid-dispatch cross-cache-line skew while DecodeFront(1, step2)
        // is still in flight (`decode_front_visible(1)` is still `step1`):
        // - entry 0 (cache line 0) and header (`RING_SEQUENCE = step2`, `RING_COUNT = 2`,
        //   `RING_GUESSES` with row 6 Chained, row 5 = 0) are already visible;
        // - entry 1 (cache line 1+) still holds stale `HINT_ROW = 5` from step 1!
        let e0 = constants::HINT_ENTRY(0) as usize;
        ring.store(e0 + constants::HINT_EXPERT as usize, 5);
        ring.store(e0 + constants::HINT_RANK as usize, 0);
        ring.store(e0 + constants::HINT_ROW as usize, 6);
        ring.store(e0 + constants::HINT_WEIGHT as usize, 0);
        ring.store(constants::RING_COUNT as usize, 2);
        ring.store(constants::RING_GUESSES as usize, guesses(&step2));
        ring.store(constants::RING_SEQUENCE as usize, low_word(step2.sequence()));

        // Before our fix, this panics at prefetch.rs:1930:
        // "step <step2>'s front ring at layer 1 names row 5, an acceptable row".
        let served = vec![0; state.core.layers.len()];
        let _ = state.rings(&shared, &served, false, None);
        assert_ne!(
            state.prefetch.front_read(1),
            low_word(step2.sequence()),
            "uncommitted mid-flight front ring must not advance seen[1]"
        );

        // Now DecodeFront(1, step2) finishes: entry 1 lands with row 6 and the
        // completion boundary advances `decode_front_visible(1)` to `step2`.
        let e1 = constants::HINT_ENTRY(1) as usize;
        ring.store(e1 + constants::HINT_EXPERT as usize, 6);
        ring.store(e1 + constants::HINT_RANK as usize, 0);
        ring.store(e1 + constants::HINT_ROW as usize, 6);
        ring.store(e1 + constants::HINT_WEIGHT as usize, 0);
        shared.parks.mark_decode_front_visible(0, step2.sequence());
        shared.parks.mark_decode_front_visible(1, step2.sequence());

        let _ = state.rings(&shared, &served, false, None);
        assert_eq!(
            state.prefetch.front_read(1),
            low_word(step2.sequence()),
            "committed front ring must be read once DecodeFront(1, step2) is visible"
        );
    }

    harness.route_at(&step2, 0, &[]);
    harness.route_at(&step2, 1, &[]);
    step2.complete().unwrap();
}

/// Regression test for `Residency::rings` + `learn_told`: when `resizing.is_pending()`
/// blocks `learn_told()` from draining `Told::Began`, `rings()` must not resolve
/// newly read front rings against a ledger that has not yet learned that step
/// (which would panic at `prefetch.rs:1928`: "which is no ahead row").
#[test]
fn rings_does_not_resolve_unlearned_step_while_resizing_blocks_learn_told() {
    use crate::experts::watcher::steps::low_word;

    let harness = layered("rings-resizing-unlearned", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();

    let shared = harness.watcher.shared.clone();
    // Hold residency lock so the background `expert-requests` thread does not
    // drain `Told::Began` before we simulate a pending resize.
    let mut state = residency::lock(&harness.watcher.state);
    let step = harness.two_row_step();
    harness.front_at(&step, 0, &[5]);

    // Mark a resize pending so `learn_told()` exits early without draining `Told::Began`.
    shared.resizing.set_pending_for_test(true);
    let served = vec![0; state.core.layers.len()];
    let _ = state.rings(&shared, &served, false, None);
    assert_ne!(
        state.prefetch.front_read(0),
        low_word(step.sequence()),
        "ring must not be consumed while resizing blocks learn_told"
    );

    // Clear pending resize: next `rings()` drains `Told::Began` and resolves cleanly.
    shared.resizing.set_pending_for_test(false);
    let _ = state.rings(&shared, &served, false, None);
    assert_eq!(
        state.prefetch.front_read(0),
        low_word(step.sequence()),
        "ring must be resolved once learn_told drains Told::Began"
    );
    drop(state);

    harness.route_at(&step, 0, &[]);
    harness.route_at(&step, 1, &[]);
    step.complete().unwrap();
}

/// Regression test for pipelined backward-reordering on boundary-parked
/// backends (`parks.kept()`, Vulkan): if step 1 completed `DecodeFront(1)` but
/// was not yet read when pipelined step 2 already passed layer 0
/// (`decode_front_visible(0) == step 2 > step 1`), step 2 may already be
/// overwriting `streamed.front[1]` entries before `RING_SEQUENCE = 0` reaches
/// host RAM. `read_rings` must withhold reading step 1's non-quiescent ring
/// and wait for step 2's `DecodeFront(1)` completion boundary instead.
#[test]
fn boundary_parked_front_ring_withholds_stale_step_once_next_step_reaches_layer() {
    use crate::experts::watcher::steps::{AheadOf, low_word};

    let harness = layered("issue-657-pipelined-overwrite", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    harness.staging_free();
    harness.tier_ready();

    let shared = harness.watcher.shared.clone();
    shared.parks.set_kept_for_test(true);

    let mut state = residency::lock(&harness.watcher.state);
    // Step 1: 2-row front pass (row 0 = exact, row 1 = front).
    let step1 = harness.two_row_step();
    // Step 2 (pipelined behind step 1): 4-row front pass (row 0 = exact, rows 1..=3 = front).
    let step2_rows = [
        row(1010, None),
        row(1011, Some(AheadOf::new(1, 0, 0))),
        row(1012, Some(AheadOf::new(1, 0, 1))),
        row(1013, Some(AheadOf::new(1, 0, 2))),
    ];
    let step2 = harness.begun().decoding(step2_rows.into_iter(), 0);

    // Step 1 completed layer 1, and step 2 has ALREADY completed layer 0 and
    // entered layer 1 (overwriting entry 0 with step 2's row 3 — out of bounds
    // for step 1's 2-row launch! — while cache line 0 still shows RING_SEQUENCE = step 1).
    shared.parks.mark_decode_front_visible(0, step2.sequence());
    shared.parks.mark_decode_front_visible(1, step1.sequence());
    let ring = &harness.layers[1].6;
    let e0 = constants::HINT_ENTRY(0) as usize;
    ring.store(e0 + constants::HINT_EXPERT as usize, 5);
    ring.store(e0 + constants::HINT_RANK as usize, 0);
    ring.store(e0 + constants::HINT_ROW as usize, 3);
    ring.store(e0 + constants::HINT_WEIGHT as usize, 0);
    ring.store(constants::RING_COUNT as usize, 1);
    ring.store(constants::RING_GUESSES as usize, guesses(&step1));
    ring.store(constants::RING_SEQUENCE as usize, low_word(step1.sequence()));

    let served = vec![0; state.core.layers.len()];
    // Must NOT read step 1 while step 2 has already passed layer 0 (would panic
    // in Ledger::row because row 3 is past step 1's 2 rows!).
    let _ = state.rings(&shared, &served, false, None);
    assert_eq!(
        state.prefetch.front_read(1),
        0,
        "non-quiescent layer 1 ring must be withheld once step 2 passed layer 0"
    );

    // Step 2 completes DecodeFront(1): now layer 1 is quiescent for step 2.
    ring.store(constants::RING_GUESSES as usize, guesses(&step2));
    ring.store(constants::RING_SEQUENCE as usize, low_word(step2.sequence()));
    shared.parks.mark_decode_front_visible(1, step2.sequence());

    let _ = state.rings(&shared, &served, false, None);
    assert_eq!(
        state.prefetch.front_read(1),
        low_word(step2.sequence()),
        "layer 1 ring must be read cleanly once step 2 completes DecodeFront(1)"
    );
    drop(state);

    harness.route_at(&step1, 0, &[]);
    harness.route_at(&step1, 1, &[]);
    step1.complete().unwrap();
    harness.route_at(&step2, 0, &[]);
    harness.route_at(&step2, 1, &[]);
    step2.complete().unwrap();
}
