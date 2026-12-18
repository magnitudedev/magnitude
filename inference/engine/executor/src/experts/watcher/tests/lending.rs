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
        let _ = harness.rounds_checked(&warm2, 0);
        harness.publish(&warm2, 1, &[]);
        let _ = harness.rounds_checked(&warm2, 1);
        harness.publish(&warm2, 2, &all);
        let _ = harness.rounds_checked(&warm2, 2);
        let s2 = harness.commit_seeds(&warm2, 2);
        warm2.complete().unwrap();
        eventually("warmup layer 2 seeds mapped", || {
            s2.iter().all(|&(e, r)| harness.layers[2].0.held(e as usize) == Some(r as usize))
        });
    }
    // Warmup 2: seed layers 0 and 1 (`[1..8]`, 7 each = 14) on a later step so
    // layers 0 and 1 are strictly newer than layer 2; all 22 non-lent kept slots
    // are now full (layers 0 & 1 missing only expert 0; layer 2 missing none).
    {
        let warm01 = harness.prompt_step();
        let seven: Vec<usize> = (1..EXPERTS).collect();
        harness.publish(&warm01, 0, &seven);
        let _ = harness.rounds_checked(&warm01, 0);
        let s0 = harness.commit_seeds(&warm01, 0);
        harness.publish(&warm01, 1, &seven);
        let _ = harness.rounds_checked(&warm01, 1);
        let s1 = harness.commit_seeds(&warm01, 1);
        harness.publish(&warm01, 2, &[]);
        let _ = harness.rounds_checked(&warm01, 2);
        warm01.complete().unwrap();
        eventually("warmup layers 0 and 1 seeds mapped", || {
            s0.iter().all(|&(e, r)| harness.layers[0].0.held(e as usize) == Some(r as usize))
                && s1.iter().all(|&(e, r)| harness.layers[1].0.held(e as usize) == Some(r as usize))
        });
    }

    // Prompt under test:
    // - At group start, `stack_missing = [1, 1, 0]` (`max_missing = 1`), so
    //   `compute_lease_records` leases ONLY `conveyor_records(1)` (record `EXPERTS`,
    //   NOT `EXPERTS + 1`).
    // - Layer 0 routes missing expert `0` and seeds it (evicting 1 oldest kept
    //   expert from layer 2).
    // - Layer 1 routes missing expert `0` and seeds it (evicting a 2nd oldest
    //   kept expert from layer 2).
    // - Layer 2 routes ALL 8 experts: >= 2 evicted experts are now cold in a
    //   single-round window with zero lendable scratch slots, so `claim_scratch`
    //   MUST extend `lease_records` to `conveyor_records(ROUND_RECORDS)` to
    //   complete Round 0 without deadlocking.
    let step = harness.prompt_step();
    harness.publish(&step, 0, &[0]);
    assert_eq!(Harness::experts(&harness.rounds_checked(&step, 0).concat()), [0]);
    let _ = harness.commit_seeds(&step, 0);
    harness.publish(&step, 1, &[0]);
    assert_eq!(Harness::experts(&harness.rounds_checked(&step, 1).concat()), [0]);
    let _ = harness.commit_seeds(&step, 1);
    let all: Vec<usize> = (0..EXPERTS).collect();
    harness.publish(&step, 2, &all);
    let layer2_listed = harness.rounds_checked(&step, 2).concat();
    assert!(
        layer2_listed.len() >= ROUND_RECORDS as usize,
        "layer 2 must exercise >= ROUND_RECORDS ({ROUND_RECORDS}) demoted cold experts under partial lease, got {layer2_listed:?}"
    );
    step.complete().unwrap();
}
