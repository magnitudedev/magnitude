use super::*;

/// A step's time runs from the later of its begin and the last step's end:
/// a gap between steps (a client's, a tool call's) is no step's time, so it
/// never reads as idle volume.
#[test]
fn a_gap_between_steps_is_no_steps_time() {
    let harness = layered("gap", EXPERTS, 12, 2, 4 + 4);
    harness.demand_step(4);
    std::thread::sleep(Duration::from_millis(300));
    let began = Instant::now();
    harness.demand_step(5);
    let (seconds, step) = (harness.watcher.shared().costs().completed.expect("a step completed").1.seconds, began.elapsed());
    assert!(seconds <= step.as_secs_f64(), "the step's time ({seconds} s) took in the gap: it ran {step:?}");
}

/// `ShardedMeshExecutor` prepares `StepRoute::Decode` steps via
/// `prepare_mesh_bank_step` (calling `ExpertStep::decoding` with each
/// sequence's distinct `RequestId`) so `horizon`'s clock ring registers the
/// step before `step.complete()` runs, interleaved sequences stay isolated in
/// per-request watcher state, `refuse()` releases its ring entry cleanly, and
/// `closed(request_id)` retires per-request state on release.
#[test]
fn mesh_decode_bank_step_registers_on_horizon_clock_and_completes() {
    let harness = harness("mesh-decode-complete", EXPERTS, 2);
    let req_a = crate::operation::RequestId(101);
    let req_b = crate::operation::RequestId(102);

    // 1. Interleaved generation decode steps for distinct sequences A and B:
    //    both register on horizon clock with their own RequestId and complete.
    let step_a = crate::mesh::sharded::prepare_mesh_bank_step(
        harness.begun(),
        crate::experts::StepRoute::Decode,
        req_a,
        64,
        &[42],
    );
    harness.request_at(&step_a, 0, &[0, 1]);
    step_a
        .complete()
        .expect("prepared mesh decode step A must complete without horizon panic");

    let step_b = crate::mesh::sharded::prepare_mesh_bank_step(
        harness.begun(),
        crate::experts::StepRoute::Decode,
        req_b,
        12,
        &[77],
    );
    harness.request_at(&step_b, 0, &[2, 3]);
    step_b
        .complete()
        .expect("prepared mesh decode step B must complete without horizon panic");

    // 2. Later-rank refusal: `refuse()` releases the registered clock ring entry
    //    cleanly so a subsequent retry for the same RequestId completes cleanly.
    let refused = crate::mesh::sharded::prepare_mesh_bank_step(
        harness.begun(),
        crate::experts::StepRoute::Decode,
        req_a,
        65,
        &[43],
    );
    refused
        .refuse()
        .expect("refused prepared decode step must release clock entry cleanly");

    let retry = crate::mesh::sharded::prepare_mesh_bank_step(
        harness.begun(),
        crate::experts::StepRoute::Decode,
        req_a,
        65,
        &[43],
    );
    harness.request_at(&retry, 0, &[0, 1]);
    retry
        .complete()
        .expect("retried decode step after refusal must complete cleanly");

    // 3. Releasing sequences retires per-request state in the watcher cleanly.
    harness.watcher.shared().closed(req_a);
    harness.watcher.shared().closed(req_b);
}

/// A counted decode is live at its launches' rows and context: a decode of
/// four-row launches (a verify's) counts its steps at four rows, each its
/// rows' mean context, and its requests as single rows' (every step here
/// misses, so a row's share is `1 − (1 − 1)^¼ = 1`); a step not counted
/// (a warm-up's) is not.
#[test]
fn a_counted_decode_is_live_at_its_launches_rows_and_context() {
    let harness = harness("live", EXPERTS, 2);
    let warm = harness.begun().decoding([row(10, None); 4].into_iter(), 0);
    harness.request_at(&warm, 0, &[0, 1]);
    warm.complete().unwrap();
    assert_eq!(harness.watcher.shared().live(), None, "a warm-up's step is not counted");
    let steps = 6u64;
    for position in 0..steps {
        // Two experts a launch, cycling through every expert: each misses.
        let first = (2 * (position as usize + 1)) % EXPERTS;
        let step = harness.begun().decoding([row(1000 + position, None); 4].into_iter(), 0).recorded(Recording);
        harness.request_at(&step, 0, &[first, first + 1]);
        step.complete().unwrap();
    }
    let shared = harness.watcher.shared();
    eventually("the decode reads were never ranked", || shared.telemetry.fed_all());
    let live = shared.live().expect("a counted decode");
    assert_eq!((live.steps, live.rows), (steps, 4.));
    // Each launch's context is its rows' positions plus one.
    assert_eq!(live.depth, 1001 + (steps as u32 - 1) / 2);
    assert_eq!(live.layers.len(), 1);
}

/// A counted decode with front rows counts its exact rows alone
/// (`RoutingRecord::exact`): a launch of an exact row and a front row (the
/// next position's, as its pass places it) reads its exact row's choice
/// alone and counts one row at its exact row's context.
#[test]
fn a_counted_decode_counts_its_exact_rows_alone() {
    let harness = harness("exact", EXPERTS, 2);
    let routed = || {
        let costs = harness.watcher.shared().costs();
        let (_, step) = costs.completed.expect("a step completed");
        step.experts[0].routed.as_ref().expect("a decode step's routing").experts.clone()
    };
    let steps = 4u64;
    for position in 0..steps {
        let exact = (2 * position as usize) % EXPERTS;
        let paired = harness.begun().decoding([row(1000 + position, None), row(1001 + position, front_row())].into_iter(), 0).recorded(Recording);
        harness.request_at(&paired, 0, &[exact, exact + 1]);
        paired.complete().unwrap();
        assert_eq!(routed(), [exact], "the exact row's choice alone");
    }
    let shared = harness.watcher.shared();
    eventually("the decode reads were never ranked", || shared.telemetry.fed_all());
    let live = shared.live().expect("a counted decode");
    assert_eq!((live.steps, live.rows), (steps, 1.));
    assert_eq!(live.depth, 1001 + (steps as u32 - 1) / 2);
}

/// A short prompt dispatched on `StepRoute::Decode` with `LaunchWork::Prompt`
/// must not advance `horizon::Clock` or mutate `History::live` / `decode_count`,
/// leaving decode telemetry and clock progression strictly generation-only.
#[test]
fn short_prompt_via_decode_route_does_not_advance_clock_or_mutate_live() {
    use crate::experts::horizon::Tokens;

    let harness = harness("short-prompt-decode", EXPERTS, 2);
    let shared = harness.watcher.shared();

    let prompt = begin_as(shared, &[(StepRoute::Decode, LaunchWork::Prompt)], false)
        .unwrap()
        .pop()
        .unwrap()
        .decoding([row(0, None), row(1, None)].into_iter(), 0)
        .recorded(Recording);
    harness.request_at(&prompt, 0, &[0, 1]);
    prompt.complete().unwrap();

    assert_eq!(
        shared.time().lock().clock.through_latest(),
        Tokens::ZERO,
        "a LaunchWork::Prompt step on StepRoute::Decode must not advance horizon::Clock"
    );
    eventually("telemetry drained", || shared.telemetry.fed_all());
    assert_eq!(
        shared.live(),
        None,
        "a LaunchWork::Prompt step on StepRoute::Decode must not mutate History::live"
    );

    // A genuine generation step advances the clock by 1.0 and counts 1 decode step.
    let gen_step = harness.begun().decoding([row(100, None)].into_iter(), 0).recorded(Recording);
    harness.request_at(&gen_step, 0, &[2, 3]);
    gen_step.complete().unwrap();

    assert_eq!(shared.time().lock().clock.through_latest(), Tokens::new(1.0));
    eventually("generation step ranked", || shared.telemetry.fed_all());
    let live = shared.live().expect("generation step is counted");
    assert_eq!((live.steps, live.rows), (1, 1.));

    // A subsequent short prompt leaves both the clock and live decode counts untouched.
    let prompt_after = begin_as(&shared, &[(StepRoute::Decode, LaunchWork::Prompt)], false)
        .unwrap()
        .pop()
        .unwrap()
        .decoding([row(0, None); 4].into_iter(), 0)
        .recorded(Recording);
    harness.request_at(&prompt_after, 0, &[4, 5]);
    prompt_after.complete().unwrap();

    assert_eq!(
        shared.time().lock().clock.through_latest(),
        Tokens::new(1.0),
        "subsequent prompt step must not advance horizon::Clock"
    );
    eventually("telemetry drained after second prompt", || shared.telemetry.fed_all());
    let live_after = shared.live().expect("generation live decode preserved");
    assert_eq!(
        (live_after.steps, live_after.rows),
        (1, 1.),
        "subsequent prompt step must not mutate live steps or rows"
    );
}

/// With two prompt groups in flight, the watcher counts the second's first
/// request before the owner completes the first's last step: that step's
/// acknowledgement went with its group, so its completion counts nothing
/// and never finds a group gone; the second group's own acknowledgement
/// still counts its compute.
#[test]
fn a_groups_acknowledgement_goes_with_its_group() {
    use super::steps::{CompletedRoute, CompletedStep, StepTiming};
    use super::telemetry::GroupLayer;
    use crate::experts::directory::Point;
    let harness = prompted("acknowledged", EXPERTS, 4);
    let telemetry = &harness.watcher.shared().telemetry;
    // Group A of steps 1 and 2, its last request served whole.
    let last = Point::whole(1, 0, 2);
    telemetry.group(last, 2, GroupLayer::default());
    telemetry.served_whole(Some((last, Instant::now(), true)));
    // Group B of steps 3 and 4 counted, then A's last step completes.
    let next = Point::whole(3, 0, 3);
    telemetry.group(next, 4, GroupLayer::default());
    telemetry.complete_step(&harness.watcher.shared().steps, 2, CompletedStep { work: LaunchWork::Prompt, begun: Instant::now(), resized: false, timing: StepTiming::timed_now(), route: CompletedRoute::Grouped }, &|_| (0, 0, Duration::ZERO), None).expect("no reads, no line");
    telemetry.served_whole(Some((next, Instant::now(), true)));
    telemetry.arrived(3, Instant::now());
    let group = harness.watcher.shared().costs().group.expect("group B is counted");
    assert_eq!((group.first, group.layers[0].computed), (3, 1));
}

/// Queued `ExecutedStep`s read `(epoch, now)` under `Telemetry::shadows` when
/// drained rather than capturing a detached `(epoch, now)` at step completion:
/// advancing `bank_epoch` via resizes between step completion and
/// `Telemetry::shadow()` never regresses `Shadows::deltas`'s window epoch.
#[test]
fn shadow_executed_never_regresses_epoch_across_resizes() {
    use crate::experts::horizon::Tier;
    let harness = harness("shadow-epoch", EXPERTS, 2);
    let shared = harness.watcher.shared();
    // Enable shadow tracking (as regime pricing does).
    let _ = shared.telemetry.measured();

    // Run enough decode steps for `Shadows` to advance past its behind-buffer
    // and populate `U_shadow(0)`, while interspersing bank resizes that bump
    // `bank_epoch` rapidly (the exact sequence that previously left
    // `ExecutedStep` carrying a stale epoch behind `Shadows::deltas`).
    for position in 0..16u64 {
        let first = (2 * position as usize) % EXPERTS;
        let step = harness.begun().decoding([row(position, None)].into_iter(), 0);
        harness.request_at(&step, 0, &[first, first + 1]);
        step.complete().unwrap();
        // Bump `bank_epoch` multiple times right after step completion,
        // before/alongside `expert-residency`'s `telemetry.shadow()` turn.
        {
            let mut times = shared.time().lock();
            times.resized(0, Tier::COMPUTE, 2);
            times.resized(0, Tier::COMPUTE, 2);
        }
        shared.telemetry.feed();
        shared.telemetry.shadow();
    }
    eventually("the decode reads were never ranked", || shared.telemetry.fed_all());
    assert!(shared.time().lock().bank_epoch() >= 13, "bank_epoch advanced across resizes");
    assert!(shared.life.ended().is_none(), "expert-residency must not panic on epoch ordering");
    assert!(shared.telemetry.measured().is_some(), "regime pricing reads measured shadow gaps");
}

/// Cold `Timed::Untimed` passes (graph recording / cold prep / resize) must not
/// enter `Passes`, and a depth-0 pass with a chained front head launch behind
/// it (`finish_front`) must time `T(0)` to `target_ended` (excluding front-head
/// latency), while a `depth >= 1` front pass still includes its full duration
/// through `now`.
#[test]
fn untimed_cold_pass_is_excluded_and_depth_zero_excludes_front_head_latency() {
    use super::steps::StepTiming;
    use crate::experts::AheadOf;

    let harness = harness("step-timing", EXPERTS, EXPERTS as u64);
    let shared = harness.watcher.shared();

    // 1. Cold `Timed::Untimed` depth-0 pass must not populate `Passes`.
    let cold = harness.begun().decoding([row(0, None)].into_iter(), 0);
    harness.route_at(&cold, 0, &[]);
    std::thread::sleep(Duration::from_millis(25));
    cold.complete_with(StepTiming::untimed()).unwrap();
    assert!(
        shared.telemetry.measured().is_none(),
        "untimed cold pass must not poison Passes"
    );

    // 2. Warm depth-0 pass where target finishes quickly (~5 ms) and a chained
    //    `finish_front` waits an extra 40 ms: `T(0)` must measure only the ~5 ms
    //    target time (`target_ended`), NOT the 45 ms including `finish_front`.
    let depth0 = harness.begun().decoding([row(1, None)].into_iter(), 0);
    harness.route_at(&depth0, 0, &[]);
    std::thread::sleep(Duration::from_millis(5));
    let target_ended = Instant::now();
    std::thread::sleep(Duration::from_millis(40));
    depth0
        .complete_with(StepTiming::measured(target_ended, true, true))
        .unwrap();
    let after_depth0 = shared
        .telemetry
        .measured()
        .expect("warm depth-0 pass populates Passes");
    let t0 = after_depth0.terms[0].expect("depth 0 compute").compute;
    assert!(
        t0 < 0.030,
        "depth-0 T(0) must exclude the 40 ms finish_front delay, got {t0:.4}s"
    );

    // 3. Warm depth-1 front pass (`Front(1)`): front passes genuinely execute
    //    `Target + FrontHead` on every step, so `T(1)` times through `now`.
    let front_ahead = AheadOf::new(1, 0, 0);
    let depth1 = harness
        .begun()
        .decoding([row(2, None), row(3, Some(front_ahead))].into_iter(), 0);
    harness.route_at(&depth1, 0, &[]);
    std::thread::sleep(Duration::from_millis(5));
    let target_ended = Instant::now();
    std::thread::sleep(Duration::from_millis(35));
    depth1
        .complete_with(StepTiming::measured(target_ended, true, true))
        .unwrap();
    let after_depth1 = shared
        .telemetry
        .measured()
        .expect("warm depth-1 pass populates Passes");
    let t1 = after_depth1.terms[1].expect("depth 1 compute").compute;
    assert!(
        t1 >= 0.030,
        "depth-1 front pass T(1) must include full chained front-head time, got {t1:.4}s"
    );
}

/// Bug 3a/3b regression:
/// - A `Timed::Untimed` step must NEVER enqueue `pending_executed` into `Shadows`.
/// - The first target decode step immediately after `LaunchWork::Prompt` (when
///   prefill churned the bank) is excluded from `Passes` and `Shadows::executed`
///   so a 3x cold-bank spike never poisons pricing, while still feeding routes
///   to `Reuse`/`Shadows` so the second decode step records cleanly.
#[test]
fn post_prompt_first_decode_and_untimed_steps_never_poison_passes_or_shadows() {
    use super::steps::StepTiming;

    let harness = harness("post-prompt-cold", EXPERTS, 2);
    let shared = harness.watcher.shared();
    shared.telemetry.enable_shadows();

    // 1. Prompt step completes (`LaunchWork::Prompt`) -> arms post-prompt guard.
    let prompt = begin_as(shared, &[(StepRoute::Decode, LaunchWork::Prompt)], false)
        .unwrap()
        .pop()
        .unwrap()
        .decoding([row(0, None), row(1, None)].into_iter(), 0);
    harness.request_at(&prompt, 0, &[0, 1]);
    prompt.complete().unwrap();

    // 2. First decode step right after prompt: must NOT enter `Passes`, but
    //    MUST still feed `Shadows::log`.
    let cold_step = harness.begun().decoding([row(0, None)].into_iter(), 0);
    harness.request_at(&cold_step, 0, &[0, 1]);
    cold_step.complete().unwrap();
    shared.telemetry.feed();
    shared.telemetry.shadow();
    assert!(
        shared.telemetry.measured().is_none(),
        "first decode step after LaunchWork::Prompt must be excluded from Passes"
    );

    // 3. Untimed decode step: must NOT enter `Passes` or `Shadows::executed`,
    //    still feeds `Shadows::log` so progressive depth-0 shadow activates!
    let untimed_step = harness.begun().decoding([row(1, None)].into_iter(), 0);
    harness.request_at(&untimed_step, 0, &[2, 3]);
    untimed_step.complete_with(StepTiming::untimed()).unwrap();
    shared.telemetry.feed();
    shared.telemetry.shadow();
    assert!(
        shared.telemetry.measured().is_none(),
        "untimed decode step must not enter Passes"
    );

    // 4. Steady-state decode step: populates `Passes`, and progressive `Shadows`
    //    already has depth-0 shadow populated from steps 1 & 2!
    let warm_step = harness.begun().decoding([row(2, None)].into_iter(), 0);
    harness.request_at(&warm_step, 0, &[0, 1]);
    warm_step.complete().unwrap();
    shared.telemetry.feed();
    shared.telemetry.shadow();
    let measured = shared
        .telemetry
        .measured()
        .expect("steady-state decode step populates Passes");
    assert_eq!(measured.plain_streak, 1, "only the warm step counted into plain_streak");
    assert!(
        measured.needed[0][0].is_some() && measured.needed[1][0].is_some(),
        "progressive shadows populated depth 0 within 2 decode steps: {:?}",
        measured.needed
    );
}
