use super::*;

/// Where the host addresses the scratch, the slots no pass reads before
/// an expert's round carry it, at no conveyor record: the served layer's
/// experts take the slots of experts it never converts, and the next
/// layer's, read while it is served (a wavefront: step 0's front at layer
/// 1 before step 1's rounds at layer 0), never one the served layer
/// converts into, which its pass reads. Each round converts its experts
/// from the slots their bytes were read into. A conveyor of one round's
/// records.
#[test]
fn the_next_layers_experts_borrow_no_slot_the_served_layer_converts() {
    let conveying = Conveying::of(ROUND_RECORDS).lending_scratch();
    let harness = lending("lend-next", EXPERTS, 12, 2, STAGING, conveying, TIER, Placer::Bank, false);
    let steps = harness.group(&[StepRoute::Grouped; 2]);
    harness.publish(&steps[0], 0, &[0, 1]);
    harness.publish(&steps[1], 0, &[2]);
    // Slot 2 converts only at step 1, after step 0's experts.
    let first = harness.rounds_checked(&steps[0], 0).concat();
    // Each expert's round follows its read's landing, in no set order.
    let mut lent = Harness::from_slots(&first);
    lent.sort_unstable();
    assert_eq!(lent, [(0, 2), (1, 3)]);
    harness.publish(&steps[0], 1, &[4, 5]);
    assert_eq!(Harness::experts(&harness.rounds_checked(&steps[1], 0).concat()), [2]);
    harness.publish(&steps[1], 1, &[]);
    let next = harness.rounds_checked(&steps[0], 1).concat();
    assert_eq!(Harness::experts(&next), [4, 5]);
    // Slots 0 to 2 hold what layer 0's passes read while layer 1's experts
    // are read.
    let lent = Harness::from_slots(&next);
    assert!(!lent.is_empty() && lent.iter().all(|&(_, slot)| slot > 2), "{next:?}");
    harness.rounds(&steps[1], 1);
    for step in steps {
        step.complete().unwrap();
    }
}

/// A slot an earlier step of the group converts into is never lent to a
/// later step's expert: the earlier step's pass reads it. A slot a later
/// step converts into is lent to an earlier step's expert, whose round
/// converts it out first. A conveyor of one round's records.
#[test]
fn a_later_steps_experts_borrow_no_slot_an_earlier_step_converts() {
    let conveying = Conveying::of(ROUND_RECORDS).lending_scratch();
    let harness = lending("lend-steps", EXPERTS, 12, 1, STAGING, conveying, TIER, Placer::Bank, false);
    let steps = harness.group(&[StepRoute::Grouped; 2]);
    harness.publish(&steps[0], 0, &[0, 1, 2]);
    harness.publish(&steps[1], 0, &[3, 4, 5]);
    let first = harness.rounds_checked(&steps[0], 0).concat();
    // Each expert's round follows its read's landing, in no set order.
    let mut lent = Harness::from_slots(&first);
    lent.sort_unstable();
    assert_eq!(lent, [(0, 3), (1, 4), (2, 5)]);
    let second = harness.rounds_checked(&steps[1], 0).concat();
    assert_eq!(Harness::experts(&second), [3, 4, 5]);
    // Step 1 converts each of 3 to 5 into its own slot once step 0's
    // experts are converted out; none borrows one of slots 0 to 2.
    assert!(Harness::from_slots(&second).iter().all(|&(_, slot)| slot > 2), "{second:?}");
    for step in steps {
        step.complete().unwrap();
    }
}

/// Where no slot is free outright, an expert borrows the slot of one its
/// own step converts later, which is not yet read: its rounds put that
/// slot's expert in a round after the borrower's. All eight experts cold
/// at one step, a conveyor of one round's records.
#[test]
fn a_borrowed_slots_expert_converts_in_a_later_round() {
    let conveying = Conveying::of(ROUND_RECORDS).lending_scratch();
    let harness = lending("lend-composed", EXPERTS, 12, 1, STAGING, conveying, TIER, Placer::Bank, false);
    let step = harness.prompt_step();
    let cold = (0..EXPERTS).collect::<Vec<_>>();
    harness.publish(&step, 0, &cold);
    let rounds = harness.rounds_checked(&step, 0);
    assert_eq!(Harness::experts(&rounds.concat()), (0..EXPERTS as i32).collect::<Vec<_>>());
    let lent = Harness::from_slots(&rounds.concat());
    assert!(!lent.is_empty(), "no slot was lent: {rounds:?}");
    let round_of = |expert: i32| rounds.iter().position(|round| round.iter().any(|&(_, listed)| listed == expert)).unwrap();
    for (expert, slot) in lent {
        assert!(round_of(slot) > round_of(expert), "expert {slot} converts into the slot expert {expert} is converted from: {rounds:?}");
    }
    step.complete().unwrap();
}

/// With `windows > 1` (`window_slots = 4`, `window_count = 2`), `lendable_slot`
/// lends unused scratch slots `0..window_slots` across windows using `expert % lw`
/// indexing, while never lending a slot that an earlier window in the same tier
/// converts into.
#[test]
fn windowed_prefill_lends_unused_scratch_slots_with_modulo_indexing() {
    let conveying = Conveying::of(ROUND_RECORDS).lending_scratch();
    let harness = lending_windowed(
        "lend-windowed",
        EXPERTS,
        12,
        1,
        STAGING,
        conveying,
        TIER,
        Placer::Bank,
        false,
        0,
        false,
        4,
    );
    let step = harness.prompt_step();
    // Window 0 converts expert 0 (slot 0); window 1 converts experts 4, 5 (slots 0, 1).
    // Slots 1, 2, 3 are never written in window 0, so both window 0 and window 1
    // can borrow unused scratch slots without colliding with slot 0.
    harness.publish(&step, 0, &[0, 4, 5]);
    let w0 = harness.rounds_window_listed(&step, 0, 0);
    let w1 = harness.rounds_window_listed(&step, 0, 1);
    assert_eq!(Harness::experts(&w0), [0], "window 0 converts expert 0 into slot 0");
    assert_eq!(Harness::experts(&w1), [0, 1], "window 1 converts experts 4, 5 into slots 0, 1");
    let lent_w0 = Harness::from_slots(&w0);
    let lent_w1 = Harness::from_slots(&w1);
    assert!(!lent_w0.is_empty() || !lent_w1.is_empty(), "expected scratch-slot lending with windows > 1: w0={w0:?} w1={w1:?}");
    for &(_, slot) in &lent_w1 {
        assert_ne!(slot, 0, "window 1 must not borrow slot 0 written by window 0: w1={w1:?}");
    }
    step.complete().unwrap();
}

/// Issue #676 state-machine guard: when a unified-memory (`Placer::Bank`)
/// prompt group starts with a partial `lease_records` (e.g. `compute_lease_records`
/// sees `max_missing = 1` across layers and leases only `conveyor_records(1)`,
/// then earlier layers seed and demote >= 2 experts of a later layer),
/// `Scratch::claim_scratch` must extend the partial lease to at least
/// `opened.cold.len().min(round_records).min(conveyor.records())` conveyor
/// records. Leasing only 1 conveyor record deadlocks a single-round window
/// (`round_records >= 2`, zero lendable scratch slots) with expert 0
/// `State::Listed` and expert 1 stuck `Deferred` forever.
#[test]
fn partial_lease_extension_leases_full_round_of_conveyor_records() {
    use crate::experts::conveyor::LentPool;

    // 3 distinct stacks (layers 0, 1, 2) sharing one unified store:
    // - `lent = EXPERTS + ROUND_RECORDS` (`[0..EXPERTS)` scratch, `[EXPERTS..lent)` conveyor)
    // - `tier = 22 + STAGING` non-lent records so 22 experts fit kept at once
    //   (layers 0 and 1 keep 7 each = 14, layer 2 keeps all 8 = 22; 0 free kept slots).
    let lent = EXPERTS + ROUND_RECORDS as usize;
    let conveying = Conveying {
        conveyed: ROUND_RECORDS,
        lent,
        bytes: RECORD,
        scratch: true,
    };
    let tier = 22 + STAGING;
    let harness = lending_windowed_passes_with_stacks_and_transport(
        "partial-lease-round",
        EXPERTS,
        u64::from(tier + lent as u32),
        3,
        3,
        STAGING,
        conveying,
        tier,
        Placer::Bank,
        false,
        0,
        false,
        EXPERTS,
        1,
        None,
    );
    {
        let mut state = residency::lock(&harness.watcher.state);
        // Set realistic unified-memory lending geometry: scratch at `[0..EXPERTS)`
        // and conveyor records at `[EXPERTS..EXPERTS + ROUND_RECORDS)`, enabling
        // demand-derived partial leasing in `compute_lease_records`.
        state.scratch.conveyor.carrier.lending.pools = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: EXPERTS as u64 * RECORD,
                conveyor: RECORD,
            })
            .collect();
        state.scratch.conveyor.carrier.lending.scratch = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: 0,
                conveyor: RECORD,
            })
            .collect();
    }

    // Warmup 1: seed layer 2 (all 8 experts) first so its records are the oldest
    // kept records in the store.
    {
        let warm2 = harness.prompt_step();
        let all: Vec<usize> = (0..EXPERTS).collect();
        harness.publish(&warm2, 0, &[]);
        let _ = harness.rounds_checked_compact(&warm2, 0);
        harness.publish(&warm2, 1, &[]);
        let _ = harness.rounds_checked_compact(&warm2, 1);
        harness.publish(&warm2, 2, &all);
        let _ = harness.rounds_checked_compact(&warm2, 2);
        let _ = harness.commit_seeds(&warm2, 2);
        warm2.complete().unwrap();
        eventually("warmup layer 2 seeds mapped", || {
            all.iter().all(|&e| harness.layers[2].0.held(e).is_some())
        });
    }
    // Warmup 2: seed layers 0 and 1 (`[1..8]`, 7 each = 14) on a later step so
    // layers 0 and 1 are strictly newer than layer 2; all 22 non-lent kept slots
    // are now full (layers 0 & 1 missing only expert 0; layer 2 missing none).
    {
        let warm01 = harness.prompt_step();
        let seven: Vec<usize> = (1..EXPERTS).collect();
        harness.publish(&warm01, 0, &seven);
        let _ = harness.rounds_checked_compact(&warm01, 0);
        let _ = harness.commit_seeds(&warm01, 0);
        harness.publish(&warm01, 1, &seven);
        let _ = harness.rounds_checked_compact(&warm01, 1);
        let _ = harness.commit_seeds(&warm01, 1);
        harness.publish(&warm01, 2, &[]);
        let _ = harness.rounds_checked_compact(&warm01, 2);
        warm01.complete().unwrap();
        eventually("warmup layers 0 and 1 seeds mapped", || {
            seven.iter().all(|&e| harness.layers[0].0.held(e).is_some())
                && seven.iter().all(|&e| harness.layers[1].0.held(e).is_some())
        });
    }

    // Prompt under test:
    // - At group start, `stack_missing = [1, 1, 0]` (`max_missing = 1`), so
    //   `compute_lease_records` leases ONLY `conveyor_records(1)` and compact
    //   scratch slot `0` (NOT `EXPERTS + 1`).
    // - Layer 0 routes missing expert `0` and seeds it (evicting 1 oldest kept
    //   expert from layer 2).
    // - Layer 1 routes missing expert `0` and seeds it (evicting a 2nd oldest
    //   kept expert from layer 2).
    // - Layer 2 routes ALL 8 experts: >= 2 evicted experts are now cold in a
    //   single-round window with zero lendable scratch slots, so `claim_scratch`
    //   MUST extend `lease_records` to `conveyor_records(ROUND_RECORDS)` and
    //   compact scratch slots `0..cold.len()` to complete Round 0 without deadlocking.
    let step = harness.prompt_step();
    harness.publish(&step, 0, &[0]);
    let l0 = harness.rounds_checked_compact(&step, 0);
    assert_eq!(l0.iter().map(|&(e, _)| e).collect::<Vec<_>>(), [0]);
    let _ = harness.commit_seeds(&step, 0);
    harness.publish(&step, 1, &[0]);
    let l1 = harness.rounds_checked_compact(&step, 1);
    assert_eq!(l1.iter().map(|&(e, _)| e).collect::<Vec<_>>(), [0]);
    let _ = harness.commit_seeds(&step, 1);
    let all: Vec<usize> = (0..EXPERTS).collect();
    harness.publish(&step, 2, &all);
    let layer2_listed = harness.rounds_checked_compact(&step, 2);
    assert!(
        layer2_listed.len() >= ROUND_RECORDS as usize,
        "layer 2 must exercise >= ROUND_RECORDS ({ROUND_RECORDS}) demoted cold experts under partial lease, got {layer2_listed:?}"
    );
    step.complete().unwrap();
}

/// Regression for M2 Pro `126/128` conveyor lease avalanche: when `Placer::Bank`
/// UMA misses only 1 expert per layer at scattered high expert indices (e.g.
/// expert 5 in layer 0, expert 7 in layer 1) while `0..lent` holds resident
/// experts, compact scratch remapping (`0..max_missing`) must lease only
/// `O(missing)` records (`<< lent`) instead of colliding `expert % lw` across
/// `0..lent` and evicting the entire lent zone.
#[test]
fn compact_scratch_partial_lease_avoids_full_lent_avalanche_on_small_miss() {
    use crate::experts::conveyor::LentPool;

    // 4 stacks × 8 experts = 32 total experts; 30 bank records total (`lent = 10`
    // for 8 scratch slots + 2 conveyor records, `tier = 20 + STAGING` non-lent).
    // Seed 30/32 experts (missing only expert 5 of layer 0 and expert 7 of layer 1),
    // filling all 10 lent records `[0..10)` with resident kept experts!
    // Under old `expert % lw`, missing expert 5 + expert 7 collide with lent
    // records 5 and 7, evicting their resident owners and cascading across `0..10`.
    // Under compact scratch slots, only compact slot 0 + conveyor record 8 are
    // initially needed, keeping the vast majority of `0..10` resident.
    let lent = EXPERTS + ROUND_RECORDS as usize; // 10
    let conveying = Conveying {
        conveyed: ROUND_RECORDS,
        lent,
        bytes: RECORD,
        scratch: true,
    };
    let tier = 20 + STAGING;
    let harness = lending_windowed_passes_with_stacks_and_transport(
        "compact-small-miss",
        EXPERTS,
        u64::from(tier + lent as u32),
        4,
        4,
        STAGING,
        conveying,
        tier,
        Placer::Bank,
        false,
        0,
        false,
        EXPERTS,
        1,
        None,
    );
    {
        let mut state = residency::lock(&harness.watcher.state);
        state.scratch.conveyor.carrier.lending.pools = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: EXPERTS as u64 * RECORD,
                conveyor: RECORD,
            })
            .collect();
        state.scratch.conveyor.carrier.lending.scratch = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: 0,
                conveyor: RECORD,
            })
            .collect();
    }

    // Populate 30/32 experts across all 4 stacks via decode demand steps
    // (missing only high-index expert 5 of layer 0 and expert 7 of layer 1).
    // Decode steps place directly across ALL 30 bank records including `[0..10)`
    // (`0..lent`), matching the M2 Pro 126/128 resident state after load/shrink.
    let l0_keep: Vec<usize> = (0..EXPERTS).filter(|&e| e != 5).collect();
    let l1_keep: Vec<usize> = (0..EXPERTS).filter(|&e| e != 7).collect();
    let all: Vec<usize> = (0..EXPERTS).collect();
    for &(layer, list) in &[(0usize, &l0_keep), (1, &l1_keep), (2, &all), (3, &all)] {
        for chunk in list.chunks(2) {
            let s = harness.step();
            for l in 0..4 {
                if l == layer {
                    harness.request_at(&s, l, chunk);
                } else {
                    harness.route_at(&s, l, &[]);
                }
            }
            s.complete().unwrap();
        }
    }
    eventually("30 of 32 experts resident (including 0..lent)", || {
        let kept = (0..4usize)
            .map(|l| (0..EXPERTS).filter(|&e| harness.layers[l].0.held(e).is_some()).count())
            .sum::<usize>();
        kept == 30
    });

    // Now run a prompt routing all experts across all 4 layers.
    let step = harness.prompt_step();
    harness.publish(&step, 0, &all);
    let l0 = harness.rounds_checked_compact(&step, 0);
    // Check that the partial lease stayed compact (`<< lent = 10`) and active!
    let (leased_len, compact) = {
        let state = residency::lock(&harness.watcher.state);
        (
            state.scratch.lease_records_len_for_test(),
            state.scratch.compact_scratch_for_test(),
        )
    };
    assert!(compact, "small miss on Placer::Bank must activate compact scratch leasing");
    assert!(
        leased_len.is_some_and(|n| n < lent),
        "compact scratch lease must stay strictly smaller than full lent ({lent}), got {leased_len:?}"
    );
    assert!(
        l0.iter().any(|&(expert, slot)| expert == 5 && slot < 3),
        "missing high-index expert 5 must be remapped into a compact low scratch slot, got {l0:?}"
    );
    for layer in 1..4 {
        harness.publish(&step, layer, &all);
        let _ = harness.rounds_checked_compact(&step, layer);
    }
    step.complete().unwrap();
}

/// Issue #606 regression: on unified-memory `Placer::Bank` with in-kernel
/// parking (`parks.kept() == false`, Metal `MTLStorageModeShared` bank),
/// `Scratch::lease()` must skip CPU `memcpy` relocation whenever an earlier
/// step `< serving.group.first()` is still live, instead unmapping lent
/// records cleanly from `serving.group.first()` onward so earlier live GPU
/// steps keep reading their slots without CPU writes overwriting victims or
/// racing against active command buffers.
#[test]
fn bank_skips_cpu_relocation_while_earlier_step_is_live() {
    let conveying = Conveying::of(4);
    let lent = conveying.lent;
    let tier = 8 + STAGING;
    let harness = lending_windowed_passes_with_stacks_and_transport(
        "bank-earlier-live",
        EXPERTS,
        u64::from(tier + lent as u32),
        2,
        2,
        STAGING,
        conveying,
        tier,
        Placer::Bank,
        false,
        0,
        false,
        EXPERTS,
        1,
        None,
    );
    assert!(
        !harness.watcher.shared().parks.kept(),
        "test must exercise Placer::Bank with Parking::InKernels (Metal mode)"
    );

    // Fill all 8 non-lent slots `lent..total` (`4..12`) with layer 0 experts
    // first (making them colder), then fill lent slots `0..lent` (`0..4`) with
    // newer (hotter) layer 1 experts.
    for chunk in (0..EXPERTS).collect::<Vec<_>>().chunks(2) {
        let s = harness.step();
        harness.request_at(&s, 0, chunk);
        harness.route_at(&s, 1, &[]);
        s.complete().unwrap();
    }
    eventually("all 8 layer 0 experts resident in non-lent slots", || {
        (0..EXPERTS).all(|e| harness.layers[0].0.held(e).is_some())
    });
    for chunk in (0..EXPERTS).collect::<Vec<_>>().chunks(2) {
        let s = harness.step();
        harness.route_at(&s, 0, &[]);
        harness.request_at(&s, 1, chunk);
        s.complete().unwrap();
    }
    eventually("all 8 layer 1 experts resident (spilling into lent slots 0..lent)", || {
        (0..EXPERTS).all(|e| harness.layers[1].0.held(e).is_some())
    });
    let layer0_slots: Vec<(usize, usize)> = (0..EXPERTS)
        .map(|e| (e, harness.layers[0].0.held(e).expect("layer 0 resident")))
        .collect();
    let kept_in_lent: Vec<(usize, usize)> = (0..EXPERTS)
        .filter_map(|e| harness.layers[1].0.held(e).filter(|&slot| slot < lent).map(|slot| (e, slot)))
        .collect();
    assert!(
        !kept_in_lent.is_empty(),
        "expected hotter layer 1 experts inside 0..lent ({lent}) before prompt lease"
    );

    // Keep an earlier step live across the prompt group's `Scratch::lease()`.
    let earlier = harness.step();
    let prompt = harness.prompt_step();
    let probe: Vec<usize> = kept_in_lent.iter().map(|&(e, _)| e).collect();
    harness.publish(&prompt, 0, &[]);
    eventually("prompt group layer 0 published and lease ran while earlier step is live", || {
        let state = residency::lock(&harness.watcher.state);
        state.scratch.conveyor.serving.is_some()
    });

    // While `earlier` is still live, none of the hotter lent experts may be
    // CPU-relocated over the colder layer 0 victims in `lent..total`, and every
    // layer 0 expert must stay mapped at its original slot for `earlier`.
    for &(expert, old_slot) in &kept_in_lent {
        let current = harness.layers[1].0.held(expert);
        assert!(
            current.is_none() || current == Some(old_slot),
            "layer 1 expert {expert} (was in lent slot {old_slot}) must not be CPU-relocated to {current:?} while earlier step is live"
        );
        assert_eq!(
            harness.layers[1].0.resolve(expert, earlier.sequence()),
            Some(old_slot),
            "earlier live step must still resolve layer 1 expert {expert} at slot {old_slot}"
        );
    }
    for &(expert, old_slot) in &layer0_slots {
        assert_eq!(
            harness.layers[0].0.held(expert),
            Some(old_slot),
            "layer 0 victim expert {expert} at slot {old_slot} must not be evicted/overwritten while earlier step is live"
        );
    }

    // Complete `earlier` and finish `prompt` cleanly (publishing layer 1 only
    // after layer 0's rounds, matching real device order).
    harness.route_at(&earlier, 0, &[]);
    harness.route_at(&earlier, 1, &[]);
    earlier.complete().unwrap();
    let _ = harness.rounds(&prompt, 0);
    harness.publish(&prompt, 1, &probe);
    let _ = harness.rounds(&prompt, 1);
    prompt.complete().unwrap();
}

/// Issue #606 regression (conveyor live-lease overwrite + deadlock freedom):
/// On `Placer::Bank` (Metal unified memory), when an earlier step
/// `< serving.group.first()` is still live:
/// 1. Leasing must NOT immediately transition lent records still mapped to that
///    earlier step into `Host::Claimed`, and `admits_conveyor` / `convey()` must
///    NOT submit any conveyor `pread` over those live `MTLBuffer` bytes.
/// 2. Once the earlier step retires (`earlier.complete()`), `Host::Pending`
///    drains cleanly to `Host::Claimed`, conveyor reads run, and the prompt
///    group finishes with zero deadlock.
#[test]
fn bank_earlier_live_blocks_conveyor_overwrite_until_earlier_step_retires() {
    use crate::experts::directory::HostRecord;

    let conveying = Conveying::of(4);
    let lent = conveying.lent;
    let tier = 8 + STAGING;
    let harness = lending_windowed_passes_with_stacks_and_transport(
        "bank-earlier-conveyor",
        EXPERTS,
        u64::from(tier + lent as u32),
        2,
        2,
        STAGING,
        conveying,
        tier,
        Placer::Bank,
        false,
        0,
        false,
        EXPERTS,
        1,
        None,
    );

    // Fill `lent..total` with layer 1 experts first, then spill layer 0 experts
    // into lent slots `0..lent` so layer 0 itself immediately demands conveyor
    // reads once `prompt` publishes layer 0.
    for chunk in (0..EXPERTS).collect::<Vec<_>>().chunks(2) {
        let s = harness.step();
        harness.route_at(&s, 0, &[]);
        harness.request_at(&s, 1, chunk);
        s.complete().unwrap();
    }
    eventually("all 8 layer 1 experts resident", || {
        (0..EXPERTS).all(|e| harness.layers[1].0.held(e).is_some())
    });
    for chunk in (0..EXPERTS).collect::<Vec<_>>().chunks(2) {
        let s = harness.step();
        harness.request_at(&s, 0, chunk);
        harness.route_at(&s, 1, &[]);
        s.complete().unwrap();
    }
    eventually("all 8 layer 0 experts resident (spilling into 0..lent)", || {
        (0..EXPERTS).all(|e| harness.layers[0].0.held(e).is_some())
    });
    let kept_in_lent: Vec<(usize, usize)> = (0..EXPERTS)
        .filter_map(|e| harness.layers[0].0.held(e).filter(|&slot| slot < lent).map(|slot| (e, slot)))
        .collect();
    assert!(
        !kept_in_lent.is_empty(),
        "expected layer 0 resident experts inside 0..lent ({lent})"
    );
    let probe: Vec<usize> = kept_in_lent.iter().map(|&(e, _)| e).collect();

    // Keep an earlier step live while `prompt` publishes layer 0 demanding `probe`.
    let earlier = harness.step();
    let prompt = harness.prompt_step();
    harness.publish(&prompt, 0, &probe);
    eventually("prompt layer 0 published and unmapped lent records for prompt", || {
        probe
            .iter()
            .all(|&e| harness.layers[0].0.resolve(e, prompt.sequence()).is_none())
    });

    // While `earlier` is still live:
    // - every lent slot previously mapped to `earlier` stays mapped for `earlier`,
    // - NONE of those slots may be `Host::Claimed`,
    // - the conveyor MUST NOT admit or submit any read over `0..lent`.
    let (awaiting, reads_in_flight, slot_states) = {
        let state = residency::lock(&harness.watcher.state);
        let lender = state.scratch.conveyor.lending().group;
        let slot_states: Vec<(usize, usize, bool, bool)> = kept_in_lent
            .iter()
            .map(|&(expert, old_slot)| {
                (
                    expert,
                    old_slot,
                    state.core.directory.lent_claimed(lender, HostRecord(old_slot as u32)),
                    state.scratch.conveyor.state(0, expert).is_some(),
                )
            })
            .collect();
        (
            state.scratch.awaiting_lease(&state.core),
            state.scratch.conveyor.reads_in_flight(),
            slot_states,
        )
    };
    assert!(awaiting, "prompt group must await lease while earlier step is live");
    for (expert, old_slot, claimed, in_conveyor) in slot_states {
        assert_eq!(
            harness.layers[0].0.resolve(expert, earlier.sequence()),
            Some(old_slot),
            "earlier live step must still resolve expert {expert} at slot {old_slot}"
        );
        assert!(
            !claimed,
            "lent slot {old_slot} still mapped to earlier live step must NOT be Host::Claimed"
        );
        assert!(
            !in_conveyor,
            "conveyor must not start reading expert {expert} into live lent slot {old_slot}"
        );
    }
    assert_eq!(
        reads_in_flight, 0,
        "zero conveyor preads may run over lent slots while earlier step is live"
    );

    // Retire `earlier`: lease must unblock automatically and `prompt` must
    // complete both layers with intact conveyor bytes and zero deadlock.
    harness.route_at(&earlier, 0, &[]);
    harness.route_at(&earlier, 1, &[]);
    earlier.complete().unwrap();

    eventually("all lent slots become Host::Claimed once earlier step retires", || {
        let state = residency::lock(&harness.watcher.state);
        let lender = state.scratch.conveyor.lending().group;
        kept_in_lent
            .iter()
            .all(|&(_, slot)| state.core.directory.lent_claimed(lender, HostRecord(slot as u32)))
    });
    let listed = harness.rounds_checked(&prompt, 0).concat();
    let mut got: Vec<i32> = Harness::experts(&listed);
    got.sort_unstable();
    let mut want: Vec<i32> = probe.iter().map(|&e| e as i32).collect();
    want.sort_unstable();
    assert_eq!(got, want, "all demoted layer 0 experts converted cleanly after earlier step retired");
    harness.publish(&prompt, 1, &[]);
    let _ = harness.rounds(&prompt, 1);
    prompt.complete().unwrap();
}

/// Issue #606 regression (mid-group `claim_scratch` lease extension on `Placer::Bank`):
/// When a prompt group starts with a partial compact lease leaving `Host::Kept`
/// residents mapped inside `0..seeded_from`, live steps in `serving.group` read
/// those records as hits. If mid-group `claim_scratch` later extends
/// `lease_records` to include one of those `Host::Kept` records while
/// `serving.group` is still live, it must NOT immediately transition that
/// record into `Host::Claimed` / conveyor-overwritable (nor CPU-relocate it);
/// once `serving.group` retires, deferred `Host::Pending` records drain cleanly.
#[test]
fn bank_mid_group_claim_scratch_does_not_mark_live_kept_records_overwritable() {
    use crate::experts::conveyor::LentPool;
    use crate::experts::directory::HostRecord;

    // 3 stacks × 8 experts = 24 total experts; `lent = 10` (`[0..8)` scratch,
    // `[8..10)` conveyor), `tier = 10 + STAGING` -> 24 total backed bank records
    // (`0..10` lent, `10..24` non-lent). Populating 23/24 experts (missing only
    // layer 0 expert 5) leaves `reserve = min(STAGING, lacked) = 1` ready slot
    // in `10..24` and fills ALL 10 records `0..10` with `Host::Kept` residents!
    let lent = EXPERTS + ROUND_RECORDS as usize; // 10
    let conveying = Conveying {
        conveyed: ROUND_RECORDS,
        lent,
        bytes: RECORD,
        scratch: true,
    };
    let tier = 10 + STAGING;
    let harness = lending_windowed_passes_with_stacks_and_transport(
        "bank-mid-group-claim",
        EXPERTS,
        u64::from(tier + lent as u32),
        3,
        3,
        STAGING,
        conveying,
        tier,
        Placer::Bank,
        false,
        0,
        false,
        EXPERTS,
        1,
        None,
    );
    {
        let mut state = residency::lock(&harness.watcher.state);
        state.scratch.conveyor.carrier.lending.pools = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: EXPERTS as u64 * RECORD,
                conveyor: RECORD,
            })
            .collect();
        state.scratch.conveyor.carrier.lending.scratch = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: 0,
                conveyor: RECORD,
            })
            .collect();
    }

    // Populate 23 of 24 experts (missing only layer 0 expert 5), filling ALL
    // records in `0..10` with `Host::Kept` residents.
    let l0_keep: Vec<usize> = (0..EXPERTS).filter(|&e| e != 5).collect();
    let all: Vec<usize> = (0..EXPERTS).collect();
    for &(layer, list) in &[(0usize, &l0_keep), (1, &all), (2, &all)] {
        for chunk in list.chunks(2) {
            let s = harness.step();
            for l in 0..3 {
                if l == layer {
                    harness.request_at(&s, l, chunk);
                } else {
                    harness.route_at(&s, l, &[]);
                }
            }
            s.complete().unwrap();
        }
    }
    eventually("23 of 24 experts resident (filling all 0..lent)", || {
        let kept = (0..3usize)
            .map(|l| (0..EXPERTS).filter(|&e| harness.layers[l].0.held(e).is_some()).count())
            .sum::<usize>();
        kept == 23
    });

    // Start prompt group and serve layer 0 under compact partial leasing
    // (`serving.group` is now mid-group with `!may_evict`, having taken hits
    // in unleased `0..lent` records).
    let prompt = harness.prompt_step();
    harness.publish(&prompt, 0, &all);
    let _ = harness.rounds_checked_compact(&prompt, 0);

    // Record which lent records in `0..lent` are still unleased `Host::Kept`
    // after layer 0 (readable by live `prompt`), and unmap 3 non-lent layer-1
    // experts so layer 1 arrives at `claim_scratch` with 3 cold experts needing
    // a mid-group lease extension into those `Host::Kept` records in `0..lent`.
    let (compact, initial_lease_len, unleased_kept, unleased_ready_in_lent, demoted_count) = {
        let mut state = residency::lock(&harness.watcher.state);
        let compact = state.scratch.compact_scratch_for_test();
        let initial_len = state.scratch.lease_records_len_for_test().unwrap_or(lent);
        let lender = state.scratch.conveyor.lending().group;
        let kept: Vec<u32> = (0..lent as u32)
            .filter(|&r| {
                !state.core.directory.lent_claimed(lender, HostRecord(r))
                    && state.core.directory.host_kept_at(lender, r).is_some()
            })
            .collect();
        let ready_in_lent = (0..lent as u32)
            .filter(|&r| {
                !state.core.directory.lent_claimed(lender, HostRecord(r))
                    && state.core.directory.host_kept_at(lender, r).is_none()
            })
            .count();
        let mut demoted = 0usize;
        for expert in 0..EXPERTS {
            if let Some(rec) = harness.layers[1].0.resolve(expert, prompt.sequence()) {
                if rec >= lent {
                    state.core.directory.host_mut_for_test(lender).unmap_from_for_test(
                        (1, expert),
                        rec as u32,
                        prompt.sequence(),
                    );
                    demoted += 1;
                    if demoted == 3 {
                        break;
                    }
                }
            }
        }
        (compact, initial_len, kept, ready_in_lent, demoted)
    };
    assert!(compact, "small miss on Placer::Bank must start with compact partial lease");
    assert!(initial_lease_len < lent, "partial lease must leave unleased records in 0..lent");
    assert!(!unleased_kept.is_empty(), "expected unleased Host::Kept residents inside 0..lent");
    assert!(
        demoted_count > unleased_ready_in_lent + 1,
        "need enough layer-1 misses ({demoted_count}) to exceed both initial lease and {unleased_ready_in_lent} ready lent slots"
    );

    // Publish layer 1 and arrive at layer 1 round 0 so `claim_scratch` extends
    // `lease_records` mid-group into `unleased_kept`.
    harness.publish(&prompt, 1, &all);
    harness.layers[1]
        .2
        .request(prompt.sequence(), magnitude_kernels::constants::ROUND_LANE(0));

    eventually("mid-group claim_scratch extended lease_records", || {
        let state = residency::lock(&harness.watcher.state);
        state
            .scratch
            .lease_records_len_for_test()
            .is_some_and(|len| len > initial_lease_len)
    });

    // While `prompt` is still live, NONE of the newly extended `Host::Kept`
    // records may enter `Host::Claimed` (overwritable by conveyor/scratch).
    let (awaiting, claimed_kept) = {
        let state = residency::lock(&harness.watcher.state);
        let lender = state.scratch.conveyor.lending().group;
        let claimed_kept: Vec<u32> = unleased_kept
            .iter()
            .copied()
            .filter(|&r| state.core.directory.lent_claimed(lender, HostRecord(r)))
            .collect();
        (state.scratch.awaiting_lease(&state.core), claimed_kept)
    };
    assert!(
        awaiting,
        "mid-group extension into live Host::Kept records must await retirement"
    );
    assert!(
        claimed_kept.is_empty(),
        "mid-group extended records {claimed_kept:?} still readable by live prompt group must NOT be Host::Claimed"
    );

    // Retiring `prompt` must cleanly clear the prompt group and drain deferred
    // `Host::Pending` records back to `Host::Ready` (zero leaked records).
    drop(prompt);
    eventually("prompt group cleared and deferred pending records drained", || {
        let state = residency::lock(&harness.watcher.state);
        let lender = state.scratch.conveyor.lending().group;
        state.scratch.conveyor.serving.is_none()
            && state.core.directory.host(lender).claimed() == 0
    });
}

/// Issues #807 / #847 regression:
/// 1. During an active `Placer::Bank` compact partial lease, `Residency::refill_tier()`
///    must NOT evict `Host::Kept` residents from later layers (which would force
///    mid-group `claim_scratch` to extend into unleased `0..lent` records and
///    stall behind `LeaseBarrier`).
/// 2. On `!tier_copy_dma` (Metal), `Scratch::finish()` must increment
///    `served_windows` so `describe()` reports `served 1/1` (not misleading
///    `served 0/1`) and `describe_tables()` reports per-layer `rounds=req/ans`.
#[test]
fn bank_compact_lease_skips_refill_eviction_and_reports_served_windows_and_rounds() {
    use crate::experts::conveyor::LentPool;

    let lent = EXPERTS + ROUND_RECORDS as usize; // 10
    let conveying = Conveying {
        conveyed: ROUND_RECORDS,
        lent,
        bytes: RECORD,
        scratch: true,
    };
    let tier = 10 + STAGING;
    let harness = lending_windowed_passes_with_stacks_and_transport(
        "bank-compact-refill-served",
        EXPERTS,
        u64::from(tier + lent as u32),
        3,
        3,
        STAGING,
        conveying,
        tier,
        Placer::Bank,
        false,
        0,
        false,
        EXPERTS,
        1,
        None,
    );
    {
        let mut state = residency::lock(&harness.watcher.state);
        state.scratch.conveyor.carrier.lending.pools = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: EXPERTS as u64 * RECORD,
                conveyor: RECORD,
            })
            .collect();
        state.scratch.conveyor.carrier.lending.scratch = (0..3)
            .map(|_| LentPool {
                record: RECORD,
                offset: 0,
                conveyor: RECORD,
            })
            .collect();
    }

    let l0_keep: Vec<usize> = (0..EXPERTS).filter(|&e| e != 5).collect();
    let all: Vec<usize> = (0..EXPERTS).collect();
    for &(layer, list) in &[(0usize, &l0_keep), (1, &all), (2, &all)] {
        for chunk in list.chunks(2) {
            let s = harness.step();
            for l in 0..3 {
                if l == layer {
                    harness.request_at(&s, l, chunk);
                } else {
                    harness.route_at(&s, l, &[]);
                }
            }
            s.complete().unwrap();
        }
    }
    eventually("23 of 24 experts resident before compact prompt", || {
        (0..3usize)
            .map(|l| (0..EXPERTS).filter(|&e| harness.layers[l].0.held(e).is_some()).count())
            .sum::<usize>()
            == 23
    });

    let prompt = harness.prompt_step();
    harness.publish(&prompt, 0, &all);
    let _ = harness.rounds_checked_compact(&prompt, 0);

    {
        let mut state = residency::lock(&harness.watcher.state);
        assert!(
            state.scratch.has_compact_lease(),
            "small miss on Placer::Bank must activate a compact partial lease"
        );
        let lender = state.scratch.conveyor.lending().group;
        let kept_before = (0..tier)
            .filter(|&r| state.core.directory.host_kept_at(lender, r).is_some())
            .count();
        assert!(
            state.core.directory.refill_short(),
            "test setup must have refill_short() == true so refill_tier() would otherwise evict"
        );
        // Even if `refill_tier()` runs mid-group (e.g. triggered by a cut-in
        // decode step), it must not evict `Host::Kept` residents during an
        // active compact lease on `Placer::Bank`.
        let _ = state.refill_tier();
        let kept_after = (0..tier)
            .filter(|&r| state.core.directory.host_kept_at(lender, r).is_some())
            .count();
        assert_eq!(
            kept_after, kept_before,
            "refill_tier must preserve Host::Kept hits while Placer::Bank compact lease is active"
        );

        let desc = state.scratch.describe();
        assert!(
            desc.contains("layer 0: taken 1, served 1/1"),
            "finished non-DMA window must report served 1/1 in describe(), got: {desc}"
        );
        let tables = state.scratch.describe_tables(&state.core);
        assert!(
            tables.contains("layer 0:") && tables.contains("rounds="),
            "describe_tables must report per-layer round counters, got: {tables}"
        );
    }

    // Remaining layers must complete without mid-group extension deadlock.
    for layer in 1..3 {
        harness.publish(&prompt, layer, &all);
        let _ = harness.rounds_checked_compact(&prompt, layer);
    }
    prompt.complete().unwrap();
}
