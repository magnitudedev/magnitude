//! Controlled completion tests for the production execution domain.

use super::fixtures::*;
use super::*;
use crate::{
    ResourceLimits,
    completion::CompletionWake,
    platform,
    programs::{CompletedHeadWork, CompletedVisionWork},
};
use crate::operators::attention::tests::selected::{self, CompressedForm};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn forward(request: RequestId, position: usize) -> Operation {
    Operation::Forward {
        request,
        kind: WorkKind::Replay,
        tokens: vec![crate::TokenId(1)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    }
}

/// Make `request` resident on fresh state with no prompt rows.
fn open<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    bindings: &mut StateBindings,
    request: RequestId,
) {
    domain
        .install_input(request, PreparedModelInput::continuation_only())
        .unwrap();
    assert!(
        domain
            .open_served(bindings, request, None)
            .unwrap()
            .is_empty()
    );
}

/// Reserve and submit one target group; the flight takes the bindings.
fn submit_reserved_target<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    mut bindings: StateBindings,
    operations: Vec<Operation>,
) -> TargetFlight<F> {
    let resources = domain
        .reserve(&mut bindings, &operations)
        .unwrap()
        .into_resources();
    let ReservedResources::Target(reservation) = resources else {
        panic!("target operation produced another reservation lane")
    };
    domain
        .submit_target(bindings, &operations, reservation)
        .unwrap_or_else(|failure| panic!("target submission failed: {}", failure.error()))
}

/// Finish a target flight with one outcome.
fn finish_one<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    flight: TargetFlight<F>,
) -> (PendingOperationOutcome, StateBindings) {
    let (mut pending, bindings) = domain.finish_target(flight).unwrap();
    (pending.pop().unwrap(), bindings)
}

fn prefill(request: RequestId, position: usize) -> Operation {
    Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    }
}

/// Submit and reconcile a prefill chunk at 0 whose planned next chunk is
/// queued behind it: the returned bindings hold that lookahead.
fn queue_lookahead(
    domain: &mut ExecutorDomain<TestFamily>,
    bindings: StateBindings,
    request: RequestId,
) -> StateBindings {
    domain.plan_successors(vec![prefill(request, 1)]);
    let flight = submit_reserved_target(domain, bindings, vec![prefill(request, 0)]);
    let (pending, bindings) = finish_one(domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert_eq!(domain.queue.len(), 1, "the next chunk is queued");
    bindings
}

#[test]
fn ready_target_can_abort_then_reconcile() {
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(1);
    open(&mut domain, &mut bindings, request);
    let mut flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 0)]);
    assert!(flight.completion().is_complete());
    assert!(domain.resume_state(request).is_err());
    let (pending, bindings) = finish_one(&mut domain, flight);
    domain.abort(pending).unwrap();
    assert_eq!(domain.resume_state(request).unwrap().target.position(), 0);
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 0)]);
    let (pending, _) = finish_one(&mut domain, flight);
    assert!(
        domain
            .reconcile(pending, PhysicalDecision::rows(1))
            .is_ok()
    );
    assert_eq!(domain.resume_state(request).unwrap().target.position(), 1);
}

/// A domain is made on a reading taken after everything its load
/// allocated: a reading taken right after it is made shows its ledgers
/// nothing they had not seen.
#[test]
fn a_domain_is_made_on_a_reading_taken_after_its_loads_allocations() {
    let (domain, _bindings) = fixture(None);
    let shown = |domain: &ExecutorDomain<TestFamily>| {
        let ledgers = domain.resources.ledgers();
        [ledgers.device().estimate().others(), ledgers.host().estimate().others()]
    };
    let made = shown(&domain);
    assert!(domain.memory.borrow().read_at_event(domain.resources.ledgers()).is_some(), "no change of ours stands beside the sample");
    assert_eq!(shown(&domain), made, "a reading taken after the domain was made showed its ledgers more");
}

/// A launch is charged the host work since the flight before it finished
/// when that flight carried its request: a round's host time is part of its
/// cost. Time the owner spent idle, or a flight of other requests, is
/// charged to no launch. Where the service starts is an order, so each
/// charge is bounded by instants the test takes around it, whatever the
/// machine's load: one charged from the turn before it spans the gap the
/// test slept there, and one charged from its submission fits within its
/// own step, which excludes that gap.
#[test]
fn a_launch_is_charged_its_requests_host_turn_but_not_idle_time() {
    let (mut domain, mut bindings) = fixture(None);
    let gap = std::time::Duration::from_millis(20);
    let (first, second) = (RequestId(70), RequestId(71));
    open(&mut domain, &mut bindings, first);
    open(&mut domain, &mut bindings, second);
    // A step's charge, and the time from just before its submission to
    // just after its finish.
    let step = |domain: &mut ExecutorDomain<TestFamily>,
                bindings: StateBindings,
                request: RequestId,
                position: usize| {
        let before = std::time::Instant::now();
        let flight = submit_reserved_target(domain, bindings, vec![forward(request, position)]);
        let (pending, bindings) = finish_one(domain, flight);
        let within = before.elapsed();
        let duration = pending.physical_duration();
        domain
            .reconcile(pending, PhysicalDecision::rows(1))
            .unwrap();
        (duration, within, bindings)
    };
    let (_, _, bindings) = step(&mut domain, bindings, first, 0);
    std::thread::sleep(gap);
    let (charged, _, bindings) = step(&mut domain, bindings, first, 1);
    assert!(charged >= gap, "the host turn of its own request: {charged:?}");
    std::thread::sleep(gap);
    let (other, within, bindings) = step(&mut domain, bindings, second, 0);
    assert!(other <= within, "another request's turn: {other:?}, its step {within:?}");
    std::thread::sleep(gap);
    domain.host_idle();
    let (idle, within, _) = step(&mut domain, bindings, second, 1);
    assert!(idle <= within, "after the owner idled: {idle:?}, its step {within:?}");
}

/// The host's turn after a verify pass is what the regime prices a verify
/// pass's overhead `O` by: the flight that ran one opens the turn as it
/// finishes, and the next launch of its request times it, so the pricing
/// carries a measured overhead. A launch of no verify pass opens none.
/// The fixture runs no selecting launch, so the replay stands in for the
/// verify pass, marked as `submit_target` marks one
/// (`ExecutorDomain::verify_pass`).
#[test]
fn a_verify_pass_times_the_host_turn_its_overhead_prices() {
    let backend = bank_backends()[0];
    let (mut domain, mut bindings) = banked(backend, 4, 4);
    let request = RequestId(72);
    open(&mut domain, &mut bindings, request);
    let step = |domain: &mut ExecutorDomain<TestFamily>, bindings: StateBindings, position: usize, verifies: bool| {
        let mut flight = submit_reserved_target(domain, bindings, vec![forward(request, position)]);
        assert!(!flight.work.verifies, "a replay is no verify pass");
        flight.work.verifies = verifies;
        let (pending, bindings) = finish_one(domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        bindings
    };
    let bindings = step(&mut domain, bindings, 0, false);
    let bindings = step(&mut domain, bindings, 1, false);
    let bank = domain.family.expert_bank().unwrap();
    assert_eq!(domain.verify_turns.overhead(bank.regime_epoch(), bank.bank_epoch()), None, "no verify pass ran");
    let bindings = step(&mut domain, bindings, 2, true);
    let bank = domain.family.expert_bank().unwrap();
    assert_eq!(domain.verify_turns.overhead(bank.regime_epoch(), bank.bank_epoch()), None, "the turn is open until the next launch");
    step(&mut domain, bindings, 3, false);
    let bank = domain.family.expert_bank().unwrap();
    assert!(domain.verify_turns.overhead(bank.regime_epoch(), bank.bank_epoch()).is_some(), "the next launch timed the verify pass's turn");
    if let Some(pricing) = domain.two_row_pricing().unwrap() {
        assert!(pricing.overhead.is_some());
    }
}

/// A verify pass is known by its form: rows verified past its exact row,
/// or, on a load that fronts, a selecting decode entering no head behind
/// it, however few rows its chain left it; a front pass enters the head.
#[test]
fn a_verify_pass_is_known_by_its_form() {
    let (domain, _bindings) = fixture(None);
    let select = |position| crate::SelectSpec {
        sampling: crate::Sampling::Greedy,
        seed: 1,
        position,
        domain: 0,
        mask: None,
        shaping: crate::Shaping::default(),
        history: None,
    };
    let pass = |kind, tokens: usize, demand, chain| Operation::Forward {
        request: RequestId(1),
        kind,
        tokens: vec![crate::TokenId(1); tokens],
        position: 4,
        conditioning: None,
        demand,
        select: (0..tokens).map(|row| select(4 + row)).collect(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain,
    };
    let select_only = crate::batching::Demand::SELECT;
    let verify_demand = crate::batching::Demand::SELECT | crate::batching::Demand::FEATURES;
    assert!(domain.verify_pass(&pass(WorkKind::Verify, 3, select_only, None)));
    assert_eq!(domain.verify_pass(&pass(WorkKind::Decode, 1, verify_demand, None)), domain.fronts());
    assert!(!domain.verify_pass(&pass(WorkKind::Decode, 1, select_only, None)));
    assert!(!domain.verify_pass(&pass(WorkKind::Decode, 1, verify_demand, Some(crate::ChainEntry { position: 5 }))));
    assert!(!domain.verify_pass(&forward(RequestId(1), 0)));
    // On non-fronting loads (e.g. DFlash2/DSpark), plain decode keeps
    // `Demand::FEATURES` enabled (`taps() == true`), so it must NOT be
    // classified as an untimed `FrontEntry::Verify` re-anchor pass; only a
    // fronting load's 1-row feature-demanding transition is `verify_reanchor`.
    assert_eq!(domain.is_verify_reanchor(false, false, true), domain.fronts());
    assert!(!domain.is_verify_reanchor(true, false, true));
    assert!(!domain.is_verify_reanchor(false, true, true));
    assert!(!domain.is_verify_reanchor(false, false, false));
}

/// The owner's own work between flights (memory observation, and what it
/// releases or grows) serves no request: a launch is charged its request's
/// host turn without it. The owner's span is long against the request's
/// own host work, so a charge that kept it would exceed both together.
#[test]
fn a_launch_is_not_charged_the_owners_work_in_its_requests_host_turn() {
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(72);
    open(&mut domain, &mut bindings, request);
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 0)]);
    let (pending, bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    let own = std::time::Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let own = own.elapsed();
    let owner = std::time::Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(100));
    let owner = owner.elapsed();
    domain.owner_worked(owner);
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 1)]);
    let (pending, _) = finish_one(&mut domain, flight);
    let charged = pending.physical_duration();
    assert!(charged >= own, "the request's own host work: {charged:?}");
    assert!(charged < own + owner, "the owner's work is no launch's: {charged:?}, owner {owner:?}");
}

/// A request that stops continuing its queued step discards it, and waiting
/// for that step is part of its next launch: the switch away from plain
/// decoding costs the round that makes it.
#[test]
fn a_launch_that_discards_its_requests_lookahead_is_charged_the_wait() {
    let (mut domain, mut bindings) = fixture_with(None, true, true);
    let gap = std::time::Duration::from_millis(60);
    let request = RequestId(72);
    open(&mut domain, &mut bindings, request);
    let bindings = queue_lookahead(&mut domain, bindings, request);
    std::thread::sleep(gap);
    // A replay row is not the queued prefill step: submitting it discards
    // that step first.
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 1)]);
    let (pending, _) = finish_one(&mut domain, flight);
    assert!(domain.queue.is_empty(), "the queued step was discarded");
    assert!(
        pending.physical_duration() >= gap,
        "the wait and the host turn before it: {:?}",
        pending.physical_duration()
    );
}

/// A queued step's service starts where its predecessor's ends, once the
/// predecessor's results are read: pipelined flights charge the time they
/// overlap once, so a chain's durations add up to no more than its span.
#[test]
fn a_queued_step_is_charged_from_where_its_predecessor_ends() {
    let (mut domain, mut bindings) = fixture_with(None, true, true);
    let request = RequestId(73);
    open(&mut domain, &mut bindings, request);
    domain.plan_successors(vec![prefill(request, 1)]);
    let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
    let began = flight.work.runnable;
    let (first, bindings) = finish_one(&mut domain, flight);
    let first_duration = first.physical_duration();
    assert_eq!(domain.queue.len(), 1, "the next chunk is queued");
    domain
        .reconcile(first, PhysicalDecision::rows(1))
        .unwrap();
    let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 1)]);
    assert_eq!(
        flight.work.runnable,
        began + first_duration,
        "the claimed step starts where its predecessor ends"
    );
    let (second, _) = finish_one(&mut domain, flight);
    let span = began.elapsed();
    assert!(
        first_duration + second.physical_duration() <= span,
        "{first_duration:?} + {:?} exceeds the chain's span {span:?}",
        second.physical_duration()
    );
}

/// Growth changes bindings: every entry that can grow resolves a queued
/// lookahead first, then commits the slab.
#[test]
fn growth_orphans_a_queued_lookahead_then_grows() {
    let (mut domain, mut bindings) = fixture_with(None, true, true);
    let request = RequestId(60);
    open(&mut domain, &mut bindings, request);
    let mut bindings = queue_lookahead(&mut domain, bindings, request);
    let head = domain.head_store.clone().unwrap();
    let history = head.sole_history_domain().unwrap();
    let committed = head.committed_rows(history);
    let demand = [RowDemand {
        domain: history,
        rows: head.free_rows(history) + 1,
    }];
    { let mut unchained = domain.unchained(&mut bindings).unwrap(); domain.provision_open(&mut unchained).unwrap(); }
    assert!(
        domain.queue.is_empty(),
        "the growing entry orphaned the lookahead"
    );
    domain
        .grant_state_growth(&mut bindings, true, &demand, &[], 0)
        .unwrap();
    assert!(head.committed_rows(history) > committed);
    // The orphaned step changed no accepted state.
    assert_eq!(domain.resume_state(request).unwrap().target.position(), 1);
}

/// A queued lookahead reserves the rows after its request's history, so that
/// history's last page reads as blocked by another. Drafter work for the same
/// request, which does not claim the lookahead, must resolve it before any
/// layout question: it provisions without relocating, and the lookahead is
/// gone. (Regression: relocation planned against the lookahead's rows, then
/// orphaned it and failed with "only a blocked last page is relocated".)
#[test]
fn drafter_work_resolves_its_requests_lookahead_before_provisioning() {
    let (mut domain, mut bindings) = fixture_with(None, true, true);
    let request = RequestId(61);
    open(&mut domain, &mut bindings, request);
    let mut bindings = queue_lookahead(&mut domain, bindings, request);
    assert!(
        !domain.target_state(request).unwrap().blocked_tails().is_empty(),
        "the lookahead's rows read as another history's"
    );
    let draft = Operation::Head {
        request,
        phase: crate::HeadPhase::Generation,
        tokens: vec![crate::TokenId(1)],
        conditioning: crate::FeatureRows::new(vec![0u8; 4].into(), 1).unwrap().into(),
        position: 1,
        proposals: Vec::new(),
        form: crate::DraftForm::Chained,
    };
    // The fixture has no drafter weights, so provisioning ends at loading the
    // head component: after the lookahead and every relocation are resolved.
    match domain.provision(&mut bindings, &[draft], None) {
        Ok(()) => {}
        Err(DomainError::Input(detail)) if detail == "head component is disabled" => {}
        Err(error) => panic!("provisioning drafter work failed: {error}"),
    }
    assert!(
        domain.queue.is_empty(),
        "drafter work resolved the lookahead"
    );
    assert!(domain.target_state(request).unwrap().blocked_tails().is_empty());
}

/// [`chained`] on the device `Automatic` prefers, priced ([`measure_load`])
/// where `priced`.
fn chain_load(priced: bool) -> Fixture {
    let (mut domain, mut bindings) = chained(platform::DeviceRequest::Automatic);
    if priced {
        measure_load(&mut domain, &mut bindings);
    }
    (domain, bindings)
}

/// [`chain_load`], priced.
fn chain_fixture() -> Fixture {
    chain_load(true)
}

/// Reserve and submit a group that must claim the front queued step.
fn submit_claimed(
    domain: &mut ExecutorDomain<TestFamily>,
    mut bindings: StateBindings,
    operations: Vec<Operation>,
) -> TargetFlight<TestFamily> {
    let reservation = domain.reserve(&mut bindings, &operations).unwrap();
    let ReservedResources::Target(reservation @ TargetGraphReservation::Claim(_)) =
        reservation.into_resources()
    else {
        panic!("the group does not claim the queued step")
    };
    domain
        .submit_target(bindings, &operations, reservation)
        .unwrap_or_else(|failure| panic!("claim failed: {}", failure.error()))
}

/// A group of no operations opens no chain and provisions nothing, whatever
/// chain capacity the load has.
#[test]
fn an_empty_group_provisions_nothing_on_a_chaining_load() {
    let (mut domain, mut bindings) = chain_fixture();
    domain.provision(&mut bindings, &[], None).unwrap();
    assert!(domain.queue.is_empty());
}

/// A lone prompt chunk opens a chain of the planned chunks continuing it,
/// within the capacity; its holder claims each queued chunk in turn. The
/// chain holds its holder's state until its last chunk publishes it whole.
#[test]
fn a_prompt_chunk_opens_a_chain_its_holder_claims() {
    let (mut domain, mut bindings) = chain_fixture();
    let request = RequestId(80);
    open(&mut domain, &mut bindings, request);
    // Four chunks are planned: the chain takes the capacity's three.
    domain.plan_successors((1..4).map(|position| prefill(request, position)).collect());
    let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
    assert_eq!(domain.queue.len(), 2, "the chain queues two chunks");
    let (pending, mut bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert_eq!(domain.group_places().get(), 3, "the chain runs within its group's places");
    for position in 1..3 {
        assert_eq!(domain.chain_holder(), Some(request));
        assert!(domain.resume_state(request).is_err(), "the chain holds the state");
        let flight = submit_claimed(&mut domain, bindings, vec![prefill(request, position)]);
        let (pending, returned) = finish_one(&mut domain, flight);
        bindings = returned;
        domain
            .reconcile(pending, PhysicalDecision::rows(1))
            .unwrap();
    }
    assert!(domain.queue.is_empty());
    assert_eq!(domain.chain_holder(), None);
    let state = domain.resume_state(request).unwrap().target;
    let token = magnitude_state::HistoryDomainId(0);
    assert_eq!((state.position(), state.history_ranges(token).len()), (3, 1));
    // Once the chain ends, its group's class is freed.
    assert_eq!(domain.group_places().get(), 1, "the chain's close frees its places");
    super::fixtures::shrink_settled(&mut domain, &mut bindings);
}

/// An open while another request's prompt chain is under way, between its
/// chunks (the scheduler's `make_resident` of a second agent request,
/// whose open provisions the target and orphans the queue), finds the
/// queue chained: it gets no [`Unchained`] token and waits, holding
/// nothing, and the chain runs on. Once the chain's last chunk lands, the
/// same open succeeds.
#[test]
fn an_open_during_a_chain_waits_for_its_end() {
    let (mut domain, mut bindings) = chain_fixture();
    let (holder, waiting) = (RequestId(80), RequestId(82));
    open(&mut domain, &mut bindings, holder);
    domain.install_input(waiting, PreparedModelInput::continuation_only()).unwrap();
    domain.plan_successors((1..3).map(|position| prefill(holder, position)).collect());
    let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(holder, 0)]);
    let (pending, mut bindings) = finish_one(&mut domain, flight);
    domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
    for position in 1..3 {
        assert_eq!(domain.chain_holder(), Some(holder));
        assert!(domain.unchained(&mut bindings).is_none(), "the open waits while the chain is under way");
        assert!(domain.resident(waiting).is_none(), "a waiting open holds nothing");
        let flight = submit_claimed(&mut domain, bindings, vec![prefill(holder, position)]);
        let (pending, returned) = finish_one(&mut domain, flight);
        bindings = returned;
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
    }
    assert_eq!(domain.chain_holder(), None);
    let unchained = domain.unchained(&mut bindings).expect("the chain ended: the queue is free");
    let rows = domain.execution.resources().target_state().context_rows as u64;
    assert!(domain.open_state(unchained, waiting, None, rows).unwrap().is_empty(), "the open succeeds once the chain ends");
    assert!(domain.resident(waiting).is_some());
}

/// A prompt group's places are the plan's: where the plan holds its
/// groups' class (a chain of three places), a group opening with four
/// chunks takes three places, banked or not, priced or not; a plan of one
/// place holds no class, and its group takes none more.
#[test]
fn a_group_takes_the_places_its_plan_holds() {
    for backend in bank_backends() {
        let chained_bank = |priced: bool| {
            let (mut domain, mut bindings) = banked_chain(backend, 4, 3);
            if priced {
                measure_load(&mut domain, &mut bindings);
            }
            (domain, bindings)
        };
        assert_eq!(group_places_opened(chained_bank(true)), 3, "{backend:?}: the group holds its chunks' places");
        assert_eq!(group_places_opened(chained_bank(false)), 3, "{backend:?}: the plan's places need no price");
        assert_eq!(group_places_opened(banked(backend, 4, 3)), 1, "{backend:?}: a plan of one place holds no class");
    }
    assert_eq!(group_places_opened(chain_load(true)), 3, "a load without a bank holds its plan's places");
    assert_eq!(group_places_opened(chain_load(false)), 3, "the plan's places need no price");
    assert_eq!(group_places_opened(fixture_with(None, false, false)), 1, "a plan of one place holds no class");
}

/// A prompt chunk's readout exports at most its final row, so the places a
/// group's class holds beyond the floor's, once a group opens with chunks
/// behind it, are charged what that exports, whatever the load's widest
/// export; the launch pool's floor holds the widest.
#[test]
fn a_groups_places_hold_what_a_prompt_chunk_exports() {
    let load = |exported| {
        let limits = ResourceLimits {
            exported_logits_rows: exported,
            ..limits(2, 3, false)
        };
        let (mut domain, mut bindings) =
            fixture_of(tiny_definition(), limits, None, false, platform::DeviceRequest::Automatic);
        let operations = group_opening(&mut domain, &mut bindings);
        domain.open_group(&mut bindings, &operations).unwrap();
        assert_eq!(domain.group_places().get(), 3, "the group holds its chain's places");
        let floor = domain.resources.target_readout_graph(usize::MAX).committed_bytes().unwrap();
        let places = domain.resources.target_readout_graph(1).committed_bytes().unwrap();
        (floor, places)
    };
    let ((narrow_floor, narrow_places), (wide_floor, wide_places)) = (load(1), load(2));
    assert!(wide_floor > narrow_floor, "the floor's readout holds the widest export");
    assert_eq!(wide_places, narrow_places);
}

/// A prompt chunk plans the rest of its group behind it, or without chains
/// the one chunk a pipelined successor runs.
#[test]
fn a_prompt_chunk_plans_the_rest_of_its_group() {
    for (fixture, planned) in [(chain_fixture(), 2), (fixture_with(None, true, false), 1)] {
        let (mut domain, _) = fixture;
        let mut counted = None;
        domain
            .plan_prompt(None, true, true, |chunks| {
                counted = Some(chunks);
                Ok::<_, ()>(Vec::new())
            })
            .unwrap();
        assert_eq!(counted, Some(planned));
    }
}

/// A pipelined successor, which other work orphans, is planned only for a
/// request the device serves alone; a chain behind its round's last group,
/// whose holder the scheduler selects first, regardless.
#[test]
fn only_a_chain_is_planned_beside_other_work() {
    for (fixture, planned) in [(chain_fixture(), 2), (fixture_with(None, true, false), 0)] {
        let (mut domain, _) = fixture;
        let mut counted = None;
        domain
            .plan_prompt(None, false, true, |chunks| {
                counted = Some(chunks);
                Ok::<_, ()>(Vec::new())
            })
            .unwrap();
        assert_eq!(counted, Some(planned));
    }
}

/// A group with another of its round submitted after it opens no chain, which
/// that group would orphan: it plans no chunk behind it.
#[test]
fn no_chain_opens_behind_a_group_its_round_follows() {
    let (mut domain, _) = chain_fixture();
    let mut counted = None;
    domain
        .plan_prompt(None, false, false, |chunks| {
            counted = Some(chunks);
            Ok::<_, ()>(Vec::new())
        })
        .unwrap();
    assert_eq!(counted, Some(0));
}

/// While decode waits, a load that chains plans the rest of a group of the
/// size rule's chunks: a rule of one plans none behind the chunk, so decode
/// waits behind that one chunk alone.
#[test]
fn a_waiting_group_of_one_plans_no_chunk_behind() {
    let (mut domain, _) = chain_fixture();
    for (waiting, planned) in [(1, 0), (2, 1), (3, 2)] {
        domain.with_family_mut(|f| f.waiting = waiting);
        let mut counted = None;
        domain
            .plan_prompt(Some(0.5), true, true, |chunks| {
                counted = Some(chunks);
                Ok::<_, ()>(Vec::new())
            })
            .unwrap();
        assert_eq!(counted, Some(planned), "a rule of {waiting}");
    }
}

/// A chain ends one way, concluded: whatever ends it (another group's
/// provision, a group of its holder's that is not its queued chunk, its
/// holder ending or closing), its queued launches are waited for and
/// dropped, and its holder keeps the state its reconciled chunks reached,
/// never evicted.
#[test]
fn a_chain_concludes_at_what_its_holder_reconciled_whatever_ends_it() {
    let (mut domain, mut bindings) = chain_fixture();
    let request = RequestId(81);
    open(&mut domain, &mut bindings, request);
    let held = |domain: &mut ExecutorDomain<TestFamily>, bindings: StateBindings, at: usize| {
        domain.plan_successors(vec![prefill(request, at + 1), prefill(request, at + 2)]);
        let flight = submit_reserved_target(domain, bindings, vec![prefill(request, at)]);
        let (pending, bindings) = finish_one(domain, flight);
        domain
            .reconcile(pending, PhysicalDecision::rows(1))
            .unwrap();
        assert_eq!((domain.queue.len(), domain.chain_holder()), (2, Some(request)));
        bindings
    };
    let concluded = |domain: &mut ExecutorDomain<TestFamily>, at: usize, how: &str| {
        assert!(domain.queue.is_empty(), "{how}");
        assert_eq!(domain.chain_holder(), None, "{how}");
        assert_eq!(domain.resume_state(request).unwrap().target.position(), at, "{how}: the holder keeps its reconciled state");
    };
    // Another request's group concludes it.
    let mut bindings = held(&mut domain, bindings, 0);
    domain.provision(&mut bindings, &[forward(RequestId(99), 1)], None).unwrap();
    concluded(&mut domain, 1, "another group");
    // The holder's own group that is not the queued chunk (a replay row)
    // concludes it, and provisions from where it reached.
    let mut bindings = held(&mut domain, bindings, 1);
    domain.provision(&mut bindings, &[forward(request, 2)], None).unwrap();
    concluded(&mut domain, 2, "the holder's other group");
    // A holder that ended concludes it.
    let bindings = held(&mut domain, bindings, 2);
    domain.conclude_chain().unwrap();
    concluded(&mut domain, 3, "an ended holder");
    // One that closes drops it, its launches resolved with the queue.
    let mut bindings = held(&mut domain, bindings, 3);
    domain.close(request).unwrap();
    assert_eq!(domain.chain_holder(), None);
    super::fixtures::shrink_settled(&mut domain, &mut bindings);
    assert!(domain.queue.is_empty());
}

/// A chunk of a chain whose outcome is aborted (its request stopped, or its
/// step interrupted) ends the chain, which cannot run past it: the chain
/// concludes with the chunks reconciled before it, its holder's state the
/// one they reached, which a prefix cache keeps; the chunk's own rows are
/// dropped. The first chunk aborted returns the state the chain opened
/// from. Either way the holder runs on from that state.
#[test]
fn an_aborted_chunk_concludes_its_chain_at_the_chunks_reconciled_before_it() {
    for aborted in 0..3 {
        let (mut domain, mut bindings) = chain_fixture();
        let request = RequestId(83);
        open(&mut domain, &mut bindings, request);
        domain.plan_successors(vec![prefill(request, 1), prefill(request, 2)]);
        let mut flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
        let mut position = 0;
        let bindings = loop {
            let (pending, returned) = finish_one(&mut domain, flight);
            if position == aborted {
                domain.abort(pending).unwrap();
                break returned;
            }
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
            flight = submit_claimed(&mut domain, returned, vec![prefill(request, position + 1)]);
            position += 1;
        };
        assert!(domain.queue.is_empty(), "chunk {aborted} aborted");
        assert_eq!(domain.chain_holder(), None, "chunk {aborted} aborted");
        let state = domain.resume_state(request).unwrap().target;
        assert_eq!(state.position(), aborted, "chunk {aborted} aborted: the state its reconciled chunks reached");
        assert_eq!(domain.group_places().get(), 1, "chunk {aborted} aborted: its group's class is freed");
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, aborted)]);
        let (pending, mut bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        assert_eq!(domain.resume_state(request).unwrap().target.position(), aborted + 1, "chunk {aborted} aborted");
        super::fixtures::shrink_settled(&mut domain, &mut bindings);
    }
}

/// A claimed chunk carries its chain's state until its outcome returns it:
/// a chain concluded while that outcome is outstanding (its holder ended, or
/// another group changed bindings) leaves its holder's state with the
/// outcome, which, reconciled, publishes the chunk's rows with the chain's,
/// and, aborted, the chain's alone.
#[test]
fn a_chunk_outstanding_as_its_chain_concludes_returns_its_holders_state() {
    for (aborted, another_group) in [(false, false), (false, true), (true, false), (true, true)] {
        let how = format!("aborted {aborted}, concluded by another group {another_group}");
        let (mut domain, mut bindings) = chain_fixture();
        let request = RequestId(85);
        open(&mut domain, &mut bindings, request);
        domain.plan_successors(vec![prefill(request, 1), prefill(request, 2)]);
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
        let (pending, bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        let flight = submit_claimed(&mut domain, bindings, vec![prefill(request, 1)]);
        let (pending, mut bindings) = finish_one(&mut domain, flight);
        match another_group {
            true => domain.provision(&mut bindings, &[forward(RequestId(99), 1)], None).unwrap(),
            false => domain.conclude_chain().unwrap(),
        }
        assert!(domain.queue.is_empty(), "{how}");
        assert_eq!(domain.chain_holder(), None, "{how}");
        match aborted {
            true => domain.abort(pending).unwrap(),
            false => domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap(),
        }
        let reached = if aborted { 1 } else { 2 };
        assert_eq!(domain.resume_state(request).unwrap().target.position(), reached, "{how}");
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, reached)]);
        let (pending, mut bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        assert_eq!(domain.resume_state(request).unwrap().target.position(), reached + 1, "{how}");
        super::fixtures::shrink_settled(&mut domain, &mut bindings);
    }
}

/// Spare state slabs owed to the ledger wait while a held chain is under way
/// between its chunks (releasing them orphans queued steps), then release once
/// the chain ends. The slabs a closed request's long history backed are spare
/// beside a request that reserves only its few rows and a launch ahead: a
/// reservation's slabs are what backs it, so spare is what no reservation
/// holds.
#[test]
fn spare_slabs_owed_wait_for_a_held_chain_and_release_once_it_ends() {
    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 2048;
    let (mut domain, mut bindings) = super::fixtures::fixture_of(
        definition,
        super::fixtures::limits(512, 3, false),
        None,
        false,
        crate::platform::DeviceRequest::Automatic,
    );
    super::fixtures::measure_load(&mut domain, &mut bindings);
    let (other, request) = (RequestId(80), RequestId(81));
    open(&mut domain, &mut bindings, other);
    for chunk in 0..4 {
        let step = Operation::Forward {
            request: other,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 512],
            position: chunk * 512,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let flight = submit_reserved_target(&mut domain, bindings, vec![step]);
        let (pending, next) = finish_one(&mut domain, flight);
        bindings = next;
        domain
            .reconcile(pending, PhysicalDecision { accepted_rows: 512, ahead: crate::AheadVerdict::default() })
            .unwrap();
    }
    domain.close(other).unwrap();

    // The request opens about to write its three rows, not its context.
    domain.install_input(request, PreparedModelInput::continuation_only()).unwrap();
    let unchained = domain.unchained(&mut bindings).expect("no chain is under way");
    assert!(domain.open_state(unchained, request, None, 3).unwrap().is_empty());
    let backed = domain.target_store.backed_slab_bytes();
    let reserved = domain.resident(request).unwrap().claim.bytes() + domain.request_slot.bytes();
    assert!(backed > reserved, "the closed history's slabs, {backed} bytes, exceed the {reserved} the request and the slot hold");
    domain.plan_successors(vec![prefill(request, 1), prefill(request, 2)]);
    let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
    let (pending, mut bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision { accepted_rows: 1, ahead: crate::AheadVerdict::default() })
        .unwrap();
    assert_eq!((domain.queue.len(), domain.chain_holder()), (2, Some(request)));
    let ledger = domain.resources.ledgers().device().clone();
    let spare = ledger.estimate().cache_of(crate::memory::ledger::CacheKind::Spare);
    assert!(spare > 0, "closed request's slabs must register as CacheKind::Spare");
    let plan = ledger
        .plan_relief(spare, crate::memory::ledger::Relief::CacheOnly, crate::memory::ledger::Frees::RequestState)
        .expect("spare cache covers relief plan");
    let _owed = ledger.change(|keeping| {
        ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight)
    });
    assert!(domain.state_slabs.spare_owed() > 0);

    assert_eq!(
        domain
            .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
            .unwrap(),
        super::Yielded::Nothing
    );
    assert_eq!((domain.queue.len(), domain.chain_holder()), (2, Some(request)));
    assert!(domain.state_slabs.spare_owed() > 0);

    domain.conclude_chain().unwrap();
    assert_eq!(domain.chain_holder(), None);
    assert!(matches!(
        domain
            .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
            .unwrap(),
        super::Yielded::Released { released, .. } if released > 0
    ));
    assert_eq!(domain.state_slabs.spare_owed(), 0);
}

/// `open_group` preserves warm `CacheKind::Spare` slabs when uncached room
/// already covers its full-width `GroupClass` device claim (avoiding needless
/// OS unmap/remap thrash across turns), and yields them before
/// `claim_group_class` runs `admit_units` when uncached room is short so
/// `places` does not step down needlessly.
#[test]
fn open_group_yields_spare_slabs_only_when_uncached_room_is_short() {
    use crate::memory::ledger::{CacheKind, CommittedKind};

    let setup = || {
        let mut definition = super::fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
            definition,
            super::fixtures::limits(512, 3, false),
            crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
            1,
        );
        let (other, request) = (RequestId(802), RequestId(803));
        open(&mut domain, &mut bindings, other);
        for chunk in 0..8 {
            let step = Operation::Forward {
                request: other,
                kind: WorkKind::Prefill,
                tokens: vec![crate::TokenId(1); 512],
                position: chunk * 512,
                conditioning: None,
                demand: crate::batching::Demand::NONE,
                select: Vec::new(),
                committed: 512,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let flight = submit_reserved_target(&mut domain, bindings, vec![step]);
            let (pending, next) = finish_one(&mut domain, flight);
            bindings = next;
            domain
                .reconcile(
                    pending,
                    PhysicalDecision { accepted_rows: 512, ahead: crate::AheadVerdict::default() },
                )
                .unwrap();
        }
        domain.close(other).unwrap();
        domain
            .install_input(request, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = domain.unchained(&mut bindings).expect("no chain is under way");
        assert!(domain.open_state(unchained, request, None, 3).unwrap().is_empty());
        domain.plan_successors(vec![prefill(request, 1), prefill(request, 2)]);
        (domain, bindings, request)
    };

    // 1. Plenty of uncached room: `open_group` opens full width without
    //    evicting warm spare slabs.
    {
        let (mut domain, mut bindings, request) = setup();
        let ledger = domain.resources.ledgers().device().clone();
        let spare_before = ledger.estimate().cache_of(CacheKind::Spare);
        let backed_before = domain.target_store.backed_slab_bytes();
        assert!(spare_before > 0, "closed request's slabs must register as CacheKind::Spare");

        domain.open_group(&mut bindings, &[prefill(request, 0)]).unwrap();
        assert_eq!(domain.group_places().get(), 3, "group opens at full width");
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Spare),
            spare_before,
            "open_group must preserve warm CacheKind::Spare when uncached room covers GroupClass"
        );
        assert_eq!(
            domain.target_store.backed_slab_bytes(),
            backed_before,
            "open_group must not shrink warm spare slabs when uncached room covers GroupClass"
        );
    }

    // 2. Uncached room short of `on_device` while `Spare` covers the deficit:
    //    `open_group` yields spare slabs so `GroupClass` still opens at full width.
    {
        let (mut domain, mut bindings, request) = setup();
        let ledger = domain.resources.ledgers().device().clone();
        let device = domain.domain.device().clone();
        let demand = super::state::class_demand(
            &domain.execution,
            &domain.resources,
            &*domain.family,
            &device,
            3,
            None,
        )
        .unwrap();
        let (on_device, _) = domain.resources.ledgers().placed(&device, demand);
        let est = ledger.estimate();
        let spare_before = est.cache_of(CacheKind::Spare);
        let backed_before = domain.target_store.backed_slab_bytes();
        assert!(on_device > 0 && spare_before > 0, "test requires non-zero demand ({on_device}) and spare ({spare_before})");

        let uncached = est.free().saturating_sub(est.guarantee()).min(est.allocatable());
        // Leave uncached room strictly below `on_device` while keeping enough
        // total room (`keep + spare_before`) to cover 16 KiB-page macOS CPU
        // alignment overhead once `CacheKind::Spare` is synchronously yielded.
        let short = spare_before.min(on_device).div_ceil(4);
        let keep = on_device - short;
        assert!(uncached > keep, "fixture uncached room ({uncached}) must exceed keep ({keep})");
        let pin_bytes = uncached - keep;
        let pin = ledger
            .change(|keeping| {
                ledger
                    .claim_at(&keeping.claims(), None, CommittedKind::Scratch, pin_bytes)
                    .expect("pin uncached room below on_device")
            });
        ledger
            .change(|_| pin.entry().take(&pin.entry().change(), pin_bytes, seismic::memory::Wiring::Pageable))
            .expect("physically back scratch pin");
        let est_pinned = ledger.estimate();
        assert!(
            est_pinned.free().saturating_sub(est_pinned.guarantee()).min(est_pinned.allocatable()) < on_device,
            "pinned uncached room must be below on_device ({on_device})"
        );
        assert_eq!(est_pinned.cache_of(CacheKind::Spare), spare_before);

        domain.open_group(&mut bindings, &[prefill(request, 0)]).unwrap();
        assert_eq!(
            domain.group_places().get(),
            3,
            "open_group must yield CacheKind::Spare to preserve full width when uncached room is short"
        );
        assert!(
            domain.target_store.backed_slab_bytes() < backed_before,
            "open_group must shrink spare slabs when uncached room is short"
        );
        assert!(
            ledger.estimate().cache_of(CacheKind::Spare) < spare_before,
            "yielded spare slabs must drop from CacheKind::Spare"
        );

        ledger.change(|_| {
            pin.entry().freed(&pin.entry().change(), pin_bytes, seismic::memory::Wiring::Pageable);
        });
        drop(pin);
    }
}

/// Synchronous `CacheKind::Spare` reclaim (`make_spare_reclaimer`) triggered
/// during ledger relief (e.g. `open_group`, `grant_state_growth`, or
/// `provision_output`) MUST preserve every slab backing live requests'
/// reservations and next steps — only reclaiming genuinely surplus slabs
/// beyond `shrink_next_steps` — so `can_reserve` never observes
/// `StateRows { available: 0 }` immediately after `open_state` / `provision`.
#[test]
fn spare_reclaimer_preserves_live_request_reserved_slabs() {
    use crate::memory::ledger::{CacheKind, CommittedKind};

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 4096;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(512, 3, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        1,
    );
    // First create genuinely surplus `CacheKind::Spare` slabs via a closed
    // request so `make_spare_reclaimer` is guaranteed to run under pressure.
    let (other, request) = (RequestId(804), RequestId(805));
    open(&mut domain, &mut bindings, other);
    for chunk in 0..4 {
        let fill = Operation::Forward {
            request: other,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 512],
            position: chunk * 512,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let flight = submit_reserved_target(&mut domain, bindings, vec![fill]);
        let (pending, next) = finish_one(&mut domain, flight);
        bindings = next;
        domain
            .reconcile(
                pending,
                PhysicalDecision { accepted_rows: 512, ahead: crate::AheadVerdict::default() },
            )
            .unwrap();
    }
    domain.close(other).unwrap();

    domain
        .install_input(request, PreparedModelInput::continuation_only())
        .unwrap();
    let unchained = domain.unchained(&mut bindings).expect("no chain is under way");
    assert!(domain.open_state(unchained, request, None, 512).unwrap().is_empty());

    let step = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); 512],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 512,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.provision(&mut bindings, &[step.clone()], None).unwrap();
    let reqs = domain.requirements(&[step]).unwrap();
    domain
        .can_reserve(&reqs)
        .expect("provisioned request's backed slabs cover its first step");

    // Force synchronous `CacheKind::Spare` reclaim via ledger pressure while
    // `request` is live (mirroring `grant_state_growth(head)` / `provision_output`
    // / `open_group` triggering `make_spare_reclaimer` on tight VRAM).
    let ledger = domain.resources.ledgers().device().clone();
    let est = ledger.estimate();
    let spare = est.cache_of(CacheKind::Spare);
    assert!(spare > 0, "closed request's surplus slabs must register as CacheKind::Spare");
    let uncached = est.free().saturating_sub(est.guarantee()).min(est.allocatable());
    let ask = uncached.saturating_add(spare);
    let _ = ledger.change(|keeping| {
        ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, ask)
    });

    // Live request's provisioned slabs MUST still be backed (`free_rows >= 512`),
    // never wiped out to `available: 0`.
    domain
        .can_reserve(&reqs)
        .expect("synchronous CacheKind::Spare reclaim must not unback live request's provisioned slabs");
}

/// When `yield_state` releases granules inside a partially-occupied
/// multi-granule state pool block that cannot empty or vacate right now
/// (`pool.owed() > 0 && !pool.releasing()`), `release_yielded` must NOT report
/// `Yielded::Pending`: nothing async is in flight, so reporting `Pending`
/// strands an idle owner on an unwakeable memory wait. Instead it reports
/// `Yielded::Released` for the freed granules (and `Yielded::Nothing` once no
/// further cache is owed), leaving `releasing_slots()` false.
#[test]
fn release_yielded_does_not_return_pending_when_state_pool_owed_cannot_vacate() {
    use crate::memory::ledger::{CacheKind, Frees, Relief};
    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 2048;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(512, 1, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        16,
    );
    assert!(
        domain.state_pool().block_bytes() >= domain.state_pool().granule() * 16,
        "test requires multi-granule state pool blocks"
    );
    let (other, request) = (RequestId(800), RequestId(801));
    open(&mut domain, &mut bindings, other);
    for chunk in 0..4 {
        let step = Operation::Forward {
            request: other,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 512],
            position: chunk * 512,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let flight = submit_reserved_target(&mut domain, bindings, vec![step]);
        let (pending, next) = finish_one(&mut domain, flight);
        bindings = next;
        domain
            .reconcile(pending, PhysicalDecision { accepted_rows: 512, ahead: crate::AheadVerdict::default() })
            .unwrap();
    }
    domain.close(other).unwrap();

    // Open a lone live request occupying a granule inside the same block as
    // the closed request's spare slabs so the block cannot empty or vacate.
    domain.install_input(request, PreparedModelInput::continuation_only()).unwrap();
    let unchained = domain.unchained(&mut bindings).expect("no chain is under way");
    assert!(domain.open_state(unchained, request, None, 3).unwrap().is_empty());
    let ledger = domain.resources.ledgers().device().clone();
    let spare = ledger.estimate().cache_of(CacheKind::Spare);
    assert!(spare > 0, "closed request's slabs must register as CacheKind::Spare");
    let plan = ledger
        .plan_relief(spare, Relief::CacheOnly, Frees::RequestState)
        .expect("spare cache covers relief plan");
    let _owed = ledger.change(|keeping| {
        ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight)
    });
    assert!(domain.state_slabs.spare_owed() > 0, "spare slabs must be owed");

    let yielded = domain
        .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
        .unwrap();
    assert!(
        domain.state_pool().owed() > 0 && !domain.state_pool().releasing(),
        "live request pins the partially-occupied block so pool.owed()={} > 0 with releasing()={}",
        domain.state_pool().owed(),
        domain.state_pool().releasing(),
    );
    assert!(
        matches!(yielded, super::Yielded::Released { released, returned: 0 } if released > 0),
        "must report Yielded::Released (not Yielded::Pending) when nothing async is in flight: {yielded:?}"
    );
    assert!(
        !domain.releasing_slots(),
        "releasing_slots() must be false when no async release is in flight"
    );
    assert_eq!(
        domain
            .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
            .unwrap(),
        super::Yielded::Nothing,
        "subsequent release_yielded must return Nothing, not Pending"
    );
}

/// When `state_slabs.spare_owed() > 0` comes from the uncommitted tail of a
/// live sequence's backed slab (so neither store has shrinkable slabs nor can
/// any state pool return or vacate a block), `release_yielded` must return
/// `Yielded::Nothing` WITHOUT concluding the queue — preserving pipelined
/// `Queue::Successor` steps instead of orphaning them on every flight boundary.
#[test]
fn release_yielded_preserves_pipelined_successor_when_state_pool_owed_cannot_vacate() {
    use crate::memory::ledger::{CacheKind, Frees, Relief};
    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 2048;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(16, 1, true),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        16,
    );
    let request = RequestId(811);
    open(&mut domain, &mut bindings, request);

    // Queue a pipelined `Queue::Successor` at position 0 -> 1. Slab 0 is live
    // (unshrinkable) and pins its multi-granule pool block (`!can_return_freed`),
    // while `state_slabs.spare_owed() > 0` models unvacatable spare debt left
    // after a prior relief pass.
    let mut bindings = queue_lookahead(&mut domain, bindings, request);
    assert_eq!(domain.queued_steps(), 1, "pipelined step must queue its successor");

    let ledger = domain.resources.ledgers().device().clone();
    let granule = domain.state_pool().granule();
    ledger.change(|_| domain.state_slabs.settle(&ledger, (granule, 0, 0, 0), (0, 0, 0, 0)));
    let spare = ledger.estimate().cache_of(CacheKind::Spare);
    assert!(spare >= granule, "state_slabs spare entry must register as CacheKind::Spare");
    let plan = ledger
        .plan_relief(spare, Relief::CacheOnly, Frees::RequestState)
        .expect("spare cache covers relief plan");
    let _owed = ledger.change(|keeping| {
        ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight)
    });
    assert!(domain.state_slabs.spare_owed() > 0, "spare slabs must be owed");
    assert!(
        !domain.state_pool().can_return_freed(),
        "live slab 0 pins its block with no returnable/vacatable pool block"
    );

    // Calling `release_yielded` at the flight boundary must NOT orphan the
    // queued successor when neither store nor pool can release anything.
    let yielded = domain
        .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
        .unwrap();
    assert_eq!(yielded, super::Yielded::Nothing);
    assert_eq!(
        domain.queued_steps(),
        1,
        "release_yielded must preserve Queue::Successor when spare_owed cannot shrink or vacate"
    );
}

/// Pipelined decode (`Behind::Continuation`) must pause for a single quiet gap
/// while `wants_idle_class_gap` is set with non-empty `IdleClass`, and resume
/// pipelining immediately once the gap flag clears or `IdleClass` is released.
#[test]
fn queueable_pauses_decode_continuation_for_idle_class_gap() {
    use crate::memory::ledger::CommittedKind;
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(812);
    open(&mut domain, &mut bindings, request);

    let ledger = domain.resources.ledgers().device().clone();
    let idle_bytes = 64 * (1 << 20);
    let claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, idle_bytes))
        .expect("claim idle graph slots");
    ledger
        .change(|_| claim.entry().take(&claim.entry().change(), idle_bytes, seismic::memory::Wiring::Pageable))
        .expect("allocate idle graph slots");
    ledger.change(|_| domain.idle_class.idle(None, [claim]));

    let ops = vec![forward(request, 0)];
    let flight = submit_reserved_target(&mut domain, bindings, ops.clone());
    let chained_next = Operation::Forward {
        request,
        kind: WorkKind::Decode,
        tokens: vec![crate::TokenId(1)],
        position: 1,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: Some(crate::ChainEntry { position: 1 }),
    };

    domain.wants_idle_class_gap.set(true);
    assert!(
        !domain
            .can_queue(&flight.work, &ops, queue::Behind::Continuation { operations: vec![chained_next.clone()] })
            .unwrap(),
        "decode continuation must pause one step while wants_idle_class_gap is set with non-empty IdleClass"
    );

    // Non-continuation `NextChunk` prefill must NOT be paused by `wants_idle_class_gap`.
    assert!(
        domain
            .can_queue(&flight.work, &ops, queue::Behind::NextChunk { operations: vec![prefill(request, 1)] })
            .unwrap(),
        "NextChunk prefill must still queue behind prefill"
    );

    // Clearing the gap flag restores normal decode pipelining.
    domain.wants_idle_class_gap.set(false);
    assert!(
        domain
            .can_queue(&flight.work, &ops, queue::Behind::Continuation { operations: vec![chained_next] })
            .unwrap(),
        "decode continuation must resume once wants_idle_class_gap clears"
    );

    let (pending, _bindings) = finish_one(&mut domain, flight);
    domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();

    let released = domain.idle_class.release();
    for cached in &released {
        let bytes = cached.bytes();
        ledger.change(|_| cached.entry().freed(&cached.entry().change(), bytes, seismic::memory::Wiring::Pageable));
    }
    drop(released);
}

/// Yielding `CacheKind::Spare` slabs during `owner.provision() -> relieve()`
/// must NOT close an active prompt group's `group_class` into `idle_class`
/// (`CacheKind::GraphSlots`). Otherwise `relieve()` mistakes the current
/// group's own mandatory `GroupClass` for evictable cache, detaches it to the
/// async release worker (`Yielded::Pending`), wakes the request on completion,
/// re-allocates the same `GroupClass`, and livelocks forever.
#[test]
fn yield_state_preserves_open_group_class_during_relief() {
    use crate::memory::ledger::{CacheKind, Frees, Relief};
    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 2048;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(512, 3, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        16,
    );
    let (other, request) = (RequestId(810), RequestId(811));
    open(&mut domain, &mut bindings, other);
    for chunk in 0..4 {
        let step = Operation::Forward {
            request: other,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 512],
            position: chunk * 512,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let flight = submit_reserved_target(&mut domain, bindings, vec![step]);
        let (pending, next) = finish_one(&mut domain, flight);
        bindings = next;
        domain
            .reconcile(pending, PhysicalDecision { accepted_rows: 512, ahead: crate::AheadVerdict::default() })
            .unwrap();
    }

    // Open a second request occupying the same state block as `other` while
    // `other` is still live, and open its prompt group class (`group_class = Some(...)`).
    // Then close `other` so its slabs become `CacheKind::Spare` AFTER `open_group`
    // (mirroring a prompt group holding an open `group_class` when relief runs).
    domain.install_input(request, PreparedModelInput::continuation_only()).unwrap();
    let unchained = domain.unchained(&mut bindings).expect("no chain is under way");
    assert!(domain.open_state(unchained, request, None, 3).unwrap().is_empty());
    let prefill = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); 512],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 512,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let next_chunk = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); 512],
        position: 512,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 512,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.plan_successors(vec![next_chunk]);
    domain.open_group(&mut bindings, &[prefill]).unwrap();
    assert!(domain.group_class.is_some(), "open_group must hold active group_class");
    domain.close(other).unwrap();

    // Take CacheKind::Spare via ledger relief, then invoke `release_yielded`.
    let ledger = domain.resources.ledgers().device().clone();
    let spare = ledger.estimate().cache_of(CacheKind::Spare);
    assert!(spare > 0, "closed request's slabs must register as CacheKind::Spare");
    let plan = ledger
        .plan_relief(spare, Relief::CacheOnly, Frees::RequestState)
        .expect("spare cache covers relief plan");
    let _owed = ledger.change(|keeping| {
        ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight)
    });
    assert!(domain.state_slabs.spare_owed() > 0);

    let _ = domain
        .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
        .unwrap();
    assert!(
        domain.group_class.is_some(),
        "yield_state must preserve active group_class instead of closing it into IdleClass"
    );
    assert!(
        domain.idle_class.held_places().is_none() && !domain.idle_class.taken(),
        "active group_class must not leak into IdleClass as evictable GraphSlots cache"
    );
}

/// Importing an unbound optional component (`Head` / `Vision`) must release
/// any warm `IdleClass` (or open `group_class`) before entering the import
/// change so transient `head_upload_peak_bytes` / `vision_upload_peak_bytes`
/// never stacks on top of `GraphSlots` VRAM, and `provision()` must bind
/// required optional components BEFORE `open_group()` opens `group_class`.
#[test]
fn provision_binds_unbound_head_before_opening_group_class() {
    let (_directory, _, mut domain, mut bindings) =
        super::fixtures::loaded::drafted_chaining("provision_binds_head_before_group", 8, 6);
    assert!(!domain.family.head_is_bound(), "head starts lazily unbound");

    let request = RequestId(812);
    open(&mut domain, &mut bindings, request);
    let make_chunk = |position: usize, prime: Option<Priming>| Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(1)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime,
        front: Vec::new(),
        chain: None,
    };

    // Seed a warm `IdleClass` from an earlier unprimed prompt group.
    let unprimed_0 = make_chunk(0, None);
    let unprimed_1 = make_chunk(1, None);
    domain.plan_successors(vec![unprimed_1]);
    domain.open_group(&mut bindings, &[unprimed_0]).unwrap();
    assert!(domain.group_class.is_some());
    domain.close_group().unwrap();
    assert!(domain.idle_class.held_places().is_some(), "closed group populates IdleClass");

    // Calling `bind_component(Head)` with ample free VRAM preserves warm
    // `IdleClass` instead of unconditionally dropping it; when VRAM is tight,
    // `GraphSlotsReclaimer` reclaims `IdleClass` synchronously during import.
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.family.head_is_bound(), "head is bound after bind_component");
    assert!(
        domain.idle_class.held_places().is_some(),
        "bind_component must preserve warm IdleClass when free VRAM suffices"
    );

    // Unload the head again and verify `provision()` on a primed prompt group
    // binds the head BEFORE opening `group_class`, leaving BOTH bound and open.
    domain.unbind(super::OptionalComponent::Drafter);
    domain.head_component.unload();
    assert!(!domain.family.head_is_bound());

    let primed_0 = make_chunk(
        0,
        Some(Priming {
            tokens: vec![TokenId(1)],
            position: 0,
            boundary: false,
            draft_from: 0,
        }),
    );
    let primed_1 = make_chunk(1, None);
    domain.plan_successors(vec![primed_1]);
    domain.provision(&mut bindings, &[primed_0], None).unwrap();
    assert!(domain.family.head_is_bound(), "provision binds required head");
    assert!(
        domain.group_class.is_some(),
        "open_group runs after bind_component so group_class stays open"
    );
}

/// Watching an async state-pool release keeps `releasing_slots()` true until
/// `advance_state_pool_release()` consumes its completion (even when the pool
/// transitions to idle right before `wake_on_release` runs).
#[test]
fn watch_state_pool_release_keeps_releasing_slots_true_until_advanced() {
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    let (mut domain, _bindings) = super::fixtures::fixture(None);
    assert!(!domain.releasing_slots());
    let woke = Arc::new(AtomicBool::new(false));
    let woke_cb = Arc::clone(&woke);
    domain.watch_state_pool_release(crate::CompletionWake::new(move || {
        woke_cb.store(true, Ordering::Release);
    }));
    assert!(woke.load(Ordering::Acquire), "idle pool fires wake_on_release immediately");
    assert!(
        domain.releasing_slots(),
        "releasing_slots() stays true until the owner consumes completion and advances its epoch"
    );
    assert!(
        domain.advance_state_pool_release(),
        "advance_state_pool_release() observes the finished watch"
    );
    assert!(!domain.releasing_slots(), "releasing_slots() clears after consumption");
    assert!(!domain.advance_state_pool_release(), "second advance reports no new completion");
}

/// A rejected chain returns every launch: the domain restores the first's
/// accepted state, and the launches behind it return their rows as they
/// drop.
#[test]
fn a_rejected_chain_returns_every_launch() {
    let (mut domain, mut bindings) = chain_fixture();
    let request = RequestId(82);
    open(&mut domain, &mut bindings, request);
    domain.plan_successors(vec![prefill(request, 1), prefill(request, 2)]);
    let operations = vec![prefill(request, 0)];
    let ReservedResources::Target(reservation) = domain
        .reserve(&mut bindings, &operations)
        .unwrap()
        .into_resources()
    else {
        panic!("a forward reserves the target lane")
    };
    REJECTED.with(|rejected| rejected.set(Some(0)));
    let failure = domain.submit_target(bindings, &operations, reservation);
    assert!(matches!(failure, Err(SubmitFailure::Failed(_))));
    assert_eq!(REJECTED.with(|rejected| rejected.take()), Some(3));
    assert_eq!(domain.resume_state(request).unwrap().target.position(), 0);
}

/// A history's next rows in its partly used last page need no free page: a
/// store whose every page is referenced still reserves them.
#[test]
fn in_place_rows_reserve_without_a_free_page() {
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(10);
    open(&mut domain, &mut bindings, request);
    let accept =
        |domain: &mut ExecutorDomain<TestFamily>, bindings: StateBindings, position| {
            let flight = submit_reserved_target(domain, bindings, vec![forward(request, position)]);
            let (pending, bindings) = finish_one(domain, flight);
            domain
                .reconcile(pending, PhysicalDecision::rows(1))
                .unwrap();
            bindings
        };
    let mut bindings = accept(&mut domain, bindings, 0);
    // Hold every other page of the backed slabs with one-row histories.
    let store = domain.target_store.clone();
    let mut held = Vec::new();
    while store
        .history_domains()
        .any(|history| store.free_rows(history) != 0)
    {
        let advance = OwnedStateAdvance::begin(store.create().unwrap(), 1)
            .ok()
            .unwrap();
        let OwnedAdvanceResolution::Committed(filler) = advance.commit_all().ok().unwrap() else {
            panic!("a one-row advance commits");
        };
        held.push(filler);
    }
    for position in 1..4 {
        bindings = accept(&mut domain, bindings, position);
    }
    assert!(
        store
            .history_domains()
            .all(|history| store.free_rows(history) == 0)
    );
    assert_eq!(domain.resume_state(request).unwrap().target.position(), 4);
}

/// Continuing a checkpoint relocates a tail another request extended. The
/// reservation must describe the new layout rather than demand a second page.
#[test]
fn reservation_recomputes_row_demand_after_shared_tail_relocation() {
    let (mut domain, mut bindings) = fixture(None);
    let source = RequestId(71);
    open(&mut domain, &mut bindings, source);
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(source, 0)]);
    let (pending, mut bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    let checkpoint = domain.resume_state(source).unwrap();
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(source, 1)]);
    let (pending, returned) = finish_one(&mut domain, flight);
    bindings = returned;
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    let copy = RequestId(72);
    domain
        .install_input(copy, PreparedModelInput::continuation_only())
        .unwrap();
    domain
        .open_served(&mut bindings, copy, Some(&checkpoint))
        .unwrap();
    assert!(!domain.target_state(copy).unwrap().blocked_tails().is_empty());
    let operations = [forward(copy, 1)];
    let before = domain.requirements(&operations).unwrap();
    assert!(before.state_demand.iter().any(|demand| demand.rows > 0));
    let reservation = domain.reserve(&mut bindings, &operations).unwrap();
    assert!(
        reservation
            .requirements
            .state_demand
            .iter()
            .all(|demand| demand.rows == 0)
    );
}

/// Two requests continuing one checkpoint share its partial last page, whose
/// free rows either could grow into. One launch advancing both relocates one
/// tail first and grows the other in place. (Regression #237: neither tail
/// read as blocked, the first advance took the rows, and the second failed
/// with "target state capacity changed after availability check".)
#[test]
fn one_launch_advances_two_continuations_of_a_shared_tail() {
    let (mut domain, mut bindings) = fixture(None);
    let source = RequestId(81);
    open(&mut domain, &mut bindings, source);
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(source, 0)]);
    let (pending, mut bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    let checkpoint = domain.resume_state(source).unwrap();
    let copies = [RequestId(82), RequestId(83)];
    for copy in copies {
        domain
            .install_input(copy, PreparedModelInput::continuation_only())
            .unwrap();
        domain
            .open_served(&mut bindings, copy, Some(&checkpoint))
            .unwrap();
    }
    for copy in copies {
        assert!(!domain.target_state(copy).unwrap().blocked_tails().is_empty());
    }
    let flight = submit_reserved_target(
        &mut domain,
        bindings,
        copies.iter().map(|&copy| forward(copy, 1)).collect(),
    );
    let (pending, _bindings) = domain.finish_target(flight).unwrap();
    assert_eq!(pending.len(), 2);
    for outcome in pending {
        domain
            .reconcile(outcome, PhysicalDecision::rows(1))
            .unwrap();
    }
    for copy in copies {
        assert_eq!(domain.resume_state(copy).unwrap().target.position(), 2);
    }
}

/// A cancelled completed request aborts and the bindings return; a device
/// failure is returned as an error that consumes them.
#[test]
fn pending_target_request_cancellation_aborts_then_device_failure_consumes_the_bindings() {
    let control = PendingControl::default();
    let (mut domain, mut bindings) = fixture(Some(control.clone()));
    let request = RequestId(2);
    open(&mut domain, &mut bindings, request);
    let mut flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 0)]);
    assert!(!flight.completion().is_complete());
    assert!(domain.resume_state(request).is_err());
    let woke = Arc::new(AtomicBool::new(false));
    let observed = woke.clone();
    flight.completion().notify(CompletionWake::new(move || {
        observed.store(true, Ordering::SeqCst)
    }));
    assert!(!woke.load(Ordering::SeqCst));
    control.resolve(Ok(()));
    assert!(woke.load(Ordering::SeqCst));
    let (pending, _bindings) = finish_one(&mut domain, flight);
    domain.abort(pending).unwrap();
    assert_eq!(domain.resume_state(request).unwrap().target.position(), 0);
    let failed = PendingControl::default();
    let (mut failed_domain, mut bindings) = fixture(Some(failed.clone()));
    let failed_request = RequestId(3);
    open(&mut failed_domain, &mut bindings, failed_request);
    let flight = submit_reserved_target(
        &mut failed_domain,
        bindings,
        vec![forward(failed_request, 0)],
    );
    failed.resolve(Err(crate::DeviceError::Execution(
        "injected target failure".into(),
    )));
    assert!(matches!(
        failed_domain.finish_target(flight),
        Err(DomainError::Device(_))
    ));
    assert!(failed_domain.resume_state(failed_request).is_err());
}

/// What the domain's ledgers count it allocated in every store it
/// reaches: the process's one count of its memory.
fn charged<F: ProgramFamily>(domain: &ExecutorDomain<F>) -> u64 {
    let ledgers = domain.resources.ledgers();
    let device = ledgers.device().estimate().allocated();
    match ledgers.device().store() == ledgers.host().store() {
        true => device,
        false => device + ledgers.host().estimate().allocated(),
    }
}

/// Released state backing leaves the ledgers' count.
#[test]
fn fresh_memory_observation_reads_released_state_backing() {
    let (mut domain, mut bindings) = fixture(None);
    let before = charged(&domain);
    let released = super::fixtures::shrink_settled(&mut domain, &mut bindings);
    assert!(released > 0);
    assert!(before - charged(&domain) >= released);
}

/// A tier copy whose grid the device refuses is the caller's error and
/// changes nothing: the bank keeps the copy costs it took before, grid and
/// price, and the domain the measures it priced by.
#[test]
fn a_refused_tier_copy_changes_neither_its_grid_nor_its_price() {
    let backend = bank_backends()[0];
    let (mut domain, mut bindings) = banked(backend, 4, 4);
    let prices = load_costs(domain.expert_bank_plan()).prices;
    let measures = |blocks| crate::LoadMeasures {
        costs: Ok(crate::LoadCosts { prices: prices.clone() }),
        experts: Some(crate::ExpertMeasures {
            lines: crate::assessment::Priced::Measured(std::sync::Arc::from([])),
            read: crate::assessment::Priced::Pending(crate::assessment::PendingPrices::standing(crate::assessment::PointRequest::Costs(crate::assessment::CostWalk::Required))),
            pass: crate::assessment::Priced::Pending(crate::assessment::PendingPrices::standing(crate::assessment::PointRequest::Costs(crate::assessment::CostWalk::Required))),
            tier_copy: crate::assessment::Priced::Measured(Some(crate::assessment::TierCopyCosts {
                blocks,
                whole_seconds: 0.001,
                stall_share: 0.1,
                transfer: magnitude_cost_model::ReadLine::new(1e-5, 1e-10).unwrap(),
                back: magnitude_cost_model::ReadLine::new(1e-5, 1e-10).unwrap(),
                concurrent_host_byte_seconds: None,
                concurrent_dma_byte_seconds: None,
                routed_zerocopy_byte_seconds: None,
            })),
            convert: crate::assessment::Priced::Measured(None),
        }),
    };
    domain.measure_load(measures(8), &mut bindings).unwrap();
    domain.with_family_mut(|f| f.bank.as_mut().unwrap().refuse_tier_copy = true);
    let refused = domain.measure_load(measures(16), &mut bindings).unwrap_err();
    assert!(matches!(refused, DomainError::Invariant(_)), "{refused}");
    let bank = domain.family.bank.as_ref().unwrap();
    assert_eq!(bank.tier_copy.lock().unwrap().as_ref().map(|costs| costs.blocks), Some(8));
    let kept = domain.expert_measures().unwrap().tier_copy.measured().cloned().flatten().map(|costs| costs.blocks);
    assert_eq!(kept, Some(8));
}

/// A growth step's target is the largest commitment whose bytes are within
/// its store's room, up to where the record's misses stop falling: one step
/// reaches the lesser of the two, never past either, and a holding at
/// either has none. Bytes by reservation granules, as a record tensor's
/// charge rises, find the same target an exhaustive search finds.
#[test]
fn a_growth_step_reaches_the_room_or_the_saturation_and_never_past_either() {
    let target = |saturation, room, bytes: &dyn Fn(u64) -> u64| {
        crate::planning::growth_target(2, saturation, room, |to| Ok::<_, ()>(bytes(to))).unwrap()
    };
    // Ten bytes a slot beyond 2 slots.
    let slots = |to: u64| (to - 2) * 10;
    assert_eq!(target(40, 1_000, &slots), Some(40), "the saturation binds");
    assert_eq!(target(40, 109, &slots), Some(12), "the room binds");
    assert_eq!(target(40, 110, &slots), Some(13), "a step takes all of its room");
    assert_eq!(target(2, 1_000, &slots), None, "saturated");
    assert_eq!(target(40, 9, &slots), None, "not one slot fits");
    let granules = |to: u64| ((to - 2) * 10).div_ceil(32) * 32;
    for bytes in [&slots as &dyn Fn(u64) -> u64, &granules] {
        for saturation in 0..48 {
            for room in 0..400 {
                let largest = (3..=saturation).filter(|&to| bytes(to) <= room).max();
                assert_eq!(target(saturation, room, bytes), largest, "saturation {saturation}, room {room}");
            }
        }
    }
}

/// Before the load counted a decode step its bank is priced on the generic
/// model alone (`DecodePrice::prior`): it grows at once, in one resize to
/// every slot the prior's misses justify.
#[test]
fn the_bank_grows_on_the_prior_before_a_decode_is_counted() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 1);
        measure_load(&mut domain, &mut bindings);
        assert!(domain.family.expert_bank().unwrap().live().is_none(), "no decode counted");
        assert_eq!(domain.grow_settled(unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
        assert!(matches!(finish(&mut domain), crate::BankResized::Grown { from: 1, to: 4, .. }), "one growth to every slot the prior justifies");
    }
}

/// Regrowth after a shrink is one growth: the shrink takes the bank down
/// in one resize, and the growth takes it back in one resize, not a slot a
/// reading.
#[test]
fn regrowth_is_one_growth() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        // Each step's reads hit a bank of the 4 rows and no fewer.
        price_growth(&mut domain, &mut bindings, misses_at(3, 100));
        let shrunk = domain.shrink_expert_bank_to(&mut bindings, crate::BankHolding::Experts, 1, unwatched()).unwrap();
        assert_eq!(shrunk, BankStep::Begun(crate::planning::BankTier::Bank));
        assert!(matches!(finish(&mut domain), crate::BankResized::Shrunk { from: 4, to: 1, .. }), "one shrink");
        assert_eq!(domain.grow_settled(unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
        assert!(matches!(finish(&mut domain), crate::BankResized::Grown { from: 1, to: 4, .. }), "one growth back");
    }
}

/// A wake no one waits on.
fn unwatched() -> CompletionWake {
    CompletionWake::new(|| {})
}

/// The flight boundaries of a running resize, until it finishes.
fn finish(domain: &mut ExecutorDomain<TestFamily>) -> crate::BankResized {
    loop {
        if let Some((finished, _)) = domain.advance_expert_bank(unwatched()).unwrap() {
            return finished;
        }
    }
}






/// A launch's duration prices the draft width only where no expert bank
/// resize ran across it: one with none is timed as before; one a growth
/// began across, or submitted while that growth runs, is not, so a resize
/// changes no drafting policy.
#[test]
fn a_launch_a_bank_resize_ran_across_is_not_timed() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 2);
        price_growth(&mut domain, &mut bindings, misses_at(3, 100));
        let request = RequestId(90);
        open(&mut domain, &mut bindings, request);
        let step = |domain: &mut ExecutorDomain<TestFamily>, bindings, position, during: &dyn Fn(&mut ExecutorDomain<TestFamily>)| {
            let flight = submit_reserved_target(domain, bindings, vec![forward(request, position)]);
            during(domain);
            let (pending, bindings) = finish_one(domain, flight);
            let timed = pending.launch_duration().is_some();
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
            (timed, bindings)
        };
        let quiet = |_: &mut ExecutorDomain<TestFamily>| {};
        // The first launch records its graphs.
        let (_, bindings) = step(&mut domain, bindings, 0, &quiet);
        let (timed, bindings) = step(&mut domain, bindings, 1, &quiet);
        assert!(timed, "a launch nothing ran across is timed");
        let grow = |domain: &mut ExecutorDomain<TestFamily>| {
            assert_eq!(domain.grow_settled(unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
        };
        let (timed, bindings) = step(&mut domain, bindings, 2, &grow);
        assert!(!timed, "a growth began across it");
        let (timed, bindings) = step(&mut domain, bindings, 3, &quiet);
        assert!(!timed, "submitted while the growth runs");
        assert!(matches!(finish(&mut domain), crate::BankResized::Grown { to: 4, .. }));
        let (timed, _) = step(&mut domain, bindings, 4, &quiet);
        assert!(timed, "timed again once the growth finished");
    }
}

/// A launch's duration says whether the expert bank's cover read beside it:
/// one with the cover reading at its submission and finish is timed as
/// covering, one a cover read began or ended across is not timed, and one
/// with no cover read beside it is settled.
#[test]
fn a_launch_says_whether_the_banks_cover_read_beside_it() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 2);
        let request = RequestId(91);
        open(&mut domain, &mut bindings, request);
        let step = |domain: &mut ExecutorDomain<TestFamily>,
                    bindings,
                    position,
                    during: &dyn Fn(&ExecutorDomain<TestFamily>)| {
            let flight = submit_reserved_target(domain, bindings, vec![forward(request, position)]);
            during(domain);
            let (pending, bindings) = finish_one(domain, flight);
            let duration = pending.launch_duration();
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
            (duration.map(|duration| duration.covering), bindings)
        };
        let quiet = |_: &ExecutorDomain<TestFamily>| {};
        let cover = |reading: bool| {
            move |domain: &ExecutorDomain<TestFamily>| domain.family.bank.as_ref().unwrap().cover_reads(reading)
        };
        // The first launch records its graphs.
        let (_, bindings) = step(&mut domain, bindings, 0, &quiet);
        let (timed, bindings) = step(&mut domain, bindings, 1, &quiet);
        assert_eq!(timed, Some(false), "{backend:?}: no cover read beside it");
        let (timed, bindings) = step(&mut domain, bindings, 2, &cover(true));
        assert_eq!(timed, None, "{backend:?}: a cover read began across it");
        let (timed, bindings) = step(&mut domain, bindings, 3, &quiet);
        assert_eq!(timed, Some(true), "{backend:?}: the cover read beside it");
        let (timed, bindings) = step(&mut domain, bindings, 4, &cover(false));
        assert_eq!(timed, None, "{backend:?}: the cover ended across it");
        let (timed, _) = step(&mut domain, bindings, 5, &quiet);
        assert_eq!(timed, Some(false), "{backend:?}: settled again");
    }
}

/// A growth decided while a step runs waits for no gap: its slots join at a
/// boundary steps still run at, and it finishes there.
#[test]
fn a_growth_decided_mid_flight_joins_beside_the_running_steps() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 2);
        price_growth(&mut domain, &mut bindings, misses_at(3, 100));
        domain.family.bank.as_ref().unwrap().running_steps(1);
        assert_eq!(domain.grow_settled(unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
        assert!(domain.advance_expert_bank(unwatched()).unwrap().is_none(), "joined while a step runs");
        assert_eq!(domain.expert_bank_slots(), Some(4));
        assert!(matches!(finish(&mut domain), crate::BankResized::Grown { to: 4, .. }));
    }
}

/// A shrink whose queue drained with a step still running is deferred, not
/// refused: nothing begins, and the next boundary in a gap begins it.
#[test]
fn a_shrink_with_a_step_still_running_is_deferred_to_the_gap() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let shrink = |domain: &mut ExecutorDomain<TestFamily>, bindings: &mut StateBindings| {
            domain.shrink_expert_bank_to(bindings, crate::BankHolding::Experts, 3, unwatched()).unwrap()
        };
        domain.family.bank.as_ref().unwrap().running_steps(1);
        assert_eq!(shrink(&mut domain, &mut bindings), BankStep::Deferred);
        assert_eq!(domain.expert_bank_slots(), Some(4));
        domain.family.bank.as_ref().unwrap().running_steps(0);
        assert_eq!(shrink(&mut domain, &mut bindings), BankStep::Begun(crate::planning::BankTier::Bank));
        assert!(matches!(finish(&mut domain), crate::BankResized::Shrunk { to: 3, .. }));
    }
}

/// A shrink decided while a prompt chain is under way (at a reading
/// between its chunks) is deferred, never orphaning the chunks its
/// holder claims; once the chain ends it begins.
#[test]
fn a_shrink_during_a_chain_is_deferred_to_its_end() {
    for backend in bank_backends() {
        // The prompt's group takes its plan's places and chains them
        // (`a_group_takes_the_places_its_plan_holds`).
        let (mut domain, mut bindings) = banked_chain(backend, 4, 4);
        measure_load(&mut domain, &mut bindings);
        let request = RequestId(80);
        open(&mut domain, &mut bindings, request);
        domain.plan_successors((1..4).map(|position| prefill(request, position)).collect());
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
        let (pending, mut bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        assert_eq!(domain.chain_holder(), Some(request), "{backend:?}");
        let shrink = |domain: &mut ExecutorDomain<TestFamily>, bindings: &mut StateBindings| {
            domain.shrink_expert_bank_to(bindings, crate::BankHolding::Experts, 3, unwatched()).unwrap()
        };
        assert_eq!(shrink(&mut domain, &mut bindings), BankStep::Deferred, "{backend:?}");
        assert_eq!(domain.chain_holder(), Some(request), "{backend:?}: the chain keeps its chunks");
        assert_eq!(domain.expert_bank_slots(), Some(4));
        domain.conclude_chain().unwrap();
        assert_eq!(shrink(&mut domain, &mut bindings), BankStep::Begun(crate::planning::BankTier::Bank), "{backend:?}");
        assert!(matches!(finish(&mut domain), crate::BankResized::Shrunk { to: 3, .. }));
    }
}

/// A one-row decode at `position` that selects its next token on the device.
fn decode(request: RequestId, position: usize) -> Operation {
    Operation::Forward {
        request,
        kind: WorkKind::Decode,
        tokens: vec![crate::TokenId(1)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::SELECT,
        select: vec![crate::SelectSpec {
            sampling: crate::Sampling::Greedy,
            seed: 1,
            position,
            domain: 0,
            mask: None,
            shaping: crate::Shaping::default(),
            history: None,
        }],
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    }
}

/// Pipelined decode queues each slot's next row behind a step only while
/// every slot has one: a step filling a sequence's last context row ends
/// that request, so nothing is queued behind it, whatever room its
/// neighbours have. Queueing it anyway asked the state for a successor past
/// the context, which faulted a run of four sequences decoding to the
/// context its longest one was sized to.
#[test]
fn no_decode_is_queued_past_a_sequences_context() {
    let (domain, _) = fixture_with(None, true, false);
    let context = domain.execution.resources().target_state().context_rows;
    let (near, far) = (RequestId(1), RequestId(2));
    match domain.behind(&[decode(near, context - 2), decode(far, context - 4)]) {
        queue::Behind::Continuation { operations } => {
            let positions = operations
                .iter()
                .map(|operation| match operation {
                    Operation::Forward { position, .. } => *position,
                    _ => unreachable!("a continuation is a forward"),
                })
                .collect::<Vec<_>>();
            assert_eq!(positions, [context - 1, context - 3]);
        }
        _ => panic!("a step with room in every slot queues its continuation"),
    }
    assert!(matches!(
        domain.behind(&[decode(near, context - 1), decode(far, context - 3)]),
        queue::Behind::Nothing
    ));
}

/// Under pipelined decode a growth breaks no lookahead: it waits for no gap,
/// so a successor queues behind each flight while it runs, as without one.
#[test]
fn a_growth_keeps_the_pipelined_lookahead() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_with(backend, 4, 2, true);
        let request = RequestId(80);
        open(&mut domain, &mut bindings, request);
        domain.plan_successors(vec![prefill(request, 1)]);
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
        let (pending, mut bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        assert_eq!(domain.queue.len(), 1, "with no growth, the next chunk queues");
        // A growth begun while that chunk runs.
        price_growth(&mut domain, &mut bindings, misses_at(3, 100));
        domain.family.bank.as_ref().unwrap().running_steps(1);
        assert_eq!(domain.grow_settled(unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
        domain.plan_successors(vec![prefill(request, 2)]);
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 1)]);
        let (pending, _) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        assert_eq!(domain.queue.len(), 1, "a successor queues beside a running growth");
        assert!(matches!(finish(&mut domain), crate::BankResized::Grown { to: 4, .. }));
        assert_eq!(domain.resume_state(request).unwrap().target.position(), 2, "the request ran on unaffected");
    }
}

/// A holding updated while a bank shrink releases: the release falls off
/// the owner's thread, once the device work before it completes, and an
/// observation a claim takes meanwhile reads the lower charge before any
/// advance reports it. The update still classifies within the charge (the
/// holding read after it), so no request fails because the bank
/// resized; every byte stays classified.
#[test]
fn a_holding_update_beside_a_shrinks_release_classifies_within_the_charge() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let row = bank_row(&domain);
        let optional = seismic::Tensor::zeros(&seismic::Charges::tally(domain.domain.device()), seismic::Element::bool(), &[row]).unwrap();
        domain.with_family_mut(|f| f.optional = Some(optional));
        assert_eq!(domain.shrink_expert_bank_by(&mut bindings, 1, unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
        // The first advance installs; the release is the bank's own thread's.
        assert!(domain.advance_expert_bank(unwatched()).unwrap().is_none());
        domain.family.bank.as_ref().unwrap().release_now();
        // A claim's observation, which no holding follows.
        domain.memory.borrow_mut().refresh().unwrap();
        assert!(matches!(finish(&mut domain), crate::BankResized::Shrunk { from: 4, to: 3, released, .. } if released == row));
    }
}

/// A shrink reaches the family's bank: each step begins at one boundary,
/// installs at the next and is credited exactly what Seismic stopped
/// charging once released, and at the floor a step begins none. A growth
/// step backs what it claimed, the claim then returned.
#[test]
fn an_expert_bank_shrink_credits_what_seismic_releases() {
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        let row = bank_row(&domain);
        let before = charged(&domain);
        for slots in [3, 2, 1] {
            assert_eq!(domain.shrink_expert_bank_by(&mut bindings, 1, unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
            assert!(domain.advance_expert_bank(unwatched()).unwrap().is_none(), "installed, not yet released");
            assert_eq!(
                domain.shrink_expert_bank_by(&mut bindings, 1, unwatched()).unwrap(),
                BankStep::Running,
                "one resize at a time"
            );
            assert!(matches!(
                domain.advance_expert_bank(unwatched()).unwrap(),
                Some((crate::BankResized::Shrunk { from, to: at, released, .. }, _)) if at == slots && from == slots + 1 && released == row
            ));
            let residency = domain.expert_residency().unwrap().unwrap();
            assert_eq!((residency.slots, residency.disk_bytes), (slots, 4 - slots));
        }
        assert_eq!(domain.shrink_expert_bank_by(&mut bindings, 1, unwatched()).unwrap(), BankStep::AtLimit);
        assert_eq!(before - charged(&domain), 3 * row);
        // A growth step, priced on the measured resident step, backs exactly
        // what it claimed, the holding following: one step to every row, where
        // the record's misses stop falling.
        price_growth(&mut domain, &mut bindings, misses_at(3, 100));
        assert_eq!(domain.grow_settled(unwatched()).unwrap(), BankStep::Begun(crate::planning::BankTier::Bank));
        assert!(matches!(finish(&mut domain), crate::BankResized::Grown { from: 1, to: 4, grown, .. } if grown == 3 * row));
        assert_eq!(domain.grow_settled(unwatched()).unwrap(), BankStep::AtLimit);
        assert_eq!(charged(&domain), before);
    }
}

/// A failed head or vision flight returns its device error, and its
/// bindings go with it.
#[test]
fn pending_head_and_vision_device_failures_consume_the_bindings() {
    let failure = |lane: &'static str| {
        crate::DeviceError::Execution(format!("failed pending {lane} submission"))
    };

    let (mut head_domain, bindings) = fixture(None);
    let head_control = PendingControl::default();
    let now = Instant::now();
    let mut head = HeadFlight {
        requests: Vec::new(),
        steps: 0,
        submission: PendingFailureSubmission::<CompletedHeadWork>::new(head_control.clone()).into(),
        started: now,
        phases: (now, now, now),
        epoch: None,
        launch_trace: None,
        bindings,
    };
    assert!(!head.completion().is_complete());
    head_control.resolve(Err(failure("head")));
    assert!(matches!(
        head_domain.finish_head(head),
        Err(DomainError::Device(_))
    ));

    let (mut vision_domain, bindings) = fixture(None);
    let vision_control = PendingControl::default();
    let mut vision = VisionFlight {
        request: RequestId(41),
        image: ImageRef::new(vision_domain.resource_identity().clone(), 1).unwrap(),
        submission: PendingFailureSubmission::<CompletedVisionWork>::new(vision_control.clone()),
        started: Instant::now(),
        epoch: None,
        bindings,
    };
    assert!(!vision.completion().is_complete());
    vision_control.resolve(Err(failure("vision")));
    assert!(matches!(
        vision_domain.finish_vision(vision),
        Err(DomainError::Device(_))
    ));
}

#[test]
fn completed_head_and_vision_request_cancellation_restores_or_drops() {
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(50);
    open(&mut domain, &mut bindings, request);

    // A head advance is independent from the accepted target lane. The target
    // state remaining resident must not be mistaken for a conflicting owner.
    let head_source = domain.target_state(request).unwrap().checkpoint().fork();
    let head_advance = OwnedStateAdvance::begin(head_source, 1).ok().unwrap();
    domain
        .abort(PendingOperationOutcome {
            request,
            outcome: Outcome::Head {
                proposals: Vec::new(),
                confidence: None,
            },
            payload: PendingPayload::Head {
                advance: Some(head_advance),
            },
            rows: 1,
            committed_rows: 0,
            kind: WorkKind::Decode,
            physical_duration: Duration::ZERO,
            timed: Timed::Settled,
        })
        .unwrap();
    assert_eq!(domain.target_state(request).unwrap().position(), 0);
    assert_eq!(domain.take_head_state(request).unwrap().position(), 0);

    // Vision output is stateless until reconciliation installs it. Cancelling
    // the request simply drops the retained feature claim.
    let image = ImageRef::new(domain.resource_identity().clone(), 1).unwrap();
    let vision_features = FeatureRef::logical(
        domain.resource_identity().clone(),
        1,
        domain.definition.decoder.hidden as usize,
    )
    .unwrap();
    domain
        .abort(PendingOperationOutcome {
            request,
            outcome: Outcome::Encode {
                features: vision_features,
            },
            payload: PendingPayload::Encode { image },
            rows: 0,
            committed_rows: 0,
            kind: WorkKind::Prefill,
            physical_duration: Duration::ZERO,
            timed: Timed::Settled,
        })
        .unwrap();
    assert_eq!(domain.target_state(request).unwrap().position(), 0);
}

/// The tiny model with a minimal vision description: 2 x 2 patches of two
/// frames (24-wide patch rows), 2 x 2 cells, a 4 x 4 position table. Only
/// input preparation reads it; the domain encodes nothing here.
fn vision_definition() -> ModelDefinition {
    use magnitude_family_contracts::{
        ActivationDType, CellReduction, PositionSampling, VisionDescription, VisionMerger,
        VisionPositions, VisionPreprocessing, VisionResampling, VisionResize, VisionStem,
        WeightDescriptor,
    };
    let stored = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
    let mut definition = tiny_definition();
    definition.vision = Some(Box::new(VisionDescription {
        activation_dtype: ActivationDType::BF16,
        hidden: 128,
        output_hidden: definition.decoder.hidden,
        preprocessing: VisionPreprocessing {
            resize: VisionResize::PixelBounds {
                min_pixels: 16,
                max_pixels: 64,
            },
            resampling: VisionResampling::Bicubic,
            mean: [0.5; 3],
            std: [0.5; 3],
            channels: 3,
            patch: 2,
            merge: 2,
        },
        stem: VisionStem::Patch {
            frames: vec![
                stored("patch.0", &[128, 3, 2, 2]),
                stored("patch.1", &[128, 3, 2, 2]),
            ],
            bias: None,
            positions: Some(VisionPositions {
                table: stored("position", &[16, 128]),
                sampling: PositionSampling::AlignedCorners { side: 4 },
            }),
            norm: None,
            registers: None,
            register_positions: None,
        },
        window: None,
        blocks: Vec::new(),
        merger: VisionMerger {
            norm: None,
            reduction: CellReduction::Concatenate,
            padding: Default::default(),
            standardize: None,
            projection_norm: None,
            stages: Vec::new(),
            feed_forward: None,
            output_norm: None,
            framing: None,
        },
    }));
    definition
}

/// A prompt of `count` `TEXT` rows with images placed at the given rows,
/// each named by identity. Every image is one 2 x 2-patch cell, so one
/// media row.
fn vision_input(placements: &[(usize, &str)], count: usize) -> PreparedModelInput {
    use magnitude_artifacts::{
        BoundaryRule, InputLayout, InputSpan,
        media::{DType, PreparedTensor},
    };
    use magnitude_family_contracts::{
        PreparedVisionInput, TokenPlan, VisionPositionBlend, VisionSpatialControls,
    };
    let definition = vision_definition();
    let image = || {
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
    let mut tokens = vec![TEXT; count];
    let spans = placements
        .iter()
        .map(|&(start, identity)| {
            tokens[start] = MEDIA;
            InputSpan {
                start,
                end: start + 1,
                identity: identity.into(),
                boundaries: BoundaryRule::Causal,
                language_history: false,
            }
        })
        .collect();
    PreparedModelInput::new(
        &definition,
        TokenPlan::new(tokens, InputLayout::new(count, spans).unwrap()).unwrap(),
        (0..count as i32).map(|position| [position; 3]).collect(),
        count,
        (0..=count).collect(),
        placements
            .iter()
            .map(|&(_, identity)| (identity.to_owned(), image()))
            .collect(),
    )
    .unwrap()
}

/// An image encodes its declared cells within its device's bound, across
/// launches; one whose rows attend each other in the decoder fits one launch.
#[test]
fn an_image_encodes_its_declared_cells_and_one_launch_when_bidirectional() {
    use magnitude_family_contracts::{MediaRowAttention, Operator, VisionResize};
    let any = crate::MAX_IMAGE_CELLS;
    assert_eq!(crate::image_cell_limit(&tiny_definition(), 2, any).unwrap(), 0);
    let mut definition = vision_definition();
    assert_eq!(crate::image_cell_limit(&definition, 2, any).unwrap(), 4);
    let vision = definition.vision.as_deref_mut().unwrap();
    vision.preprocessing.resize = VisionResize::PixelBounds {
        min_pixels: 16,
        max_pixels: 1 << 30,
    };
    assert_eq!(
        crate::image_cell_limit(&definition, 512, any).unwrap(),
        crate::MAX_IMAGE_CELLS
    );
    for block in &mut definition.decoder.blocks {
        for sublayer in &mut block.sublayers {
            if let Operator::Attention(attention) = &mut sublayer.op {
                attention.media_rows = MediaRowAttention::Bidirectional;
            }
        }
    }
    assert_eq!(crate::image_cell_limit(&definition, 512, any).unwrap(), 512);
}

/// A CPU encodes an image in one launch it completes during its submission:
/// its images are bounded to [`crate::CPU_IMAGE_CELLS`], a GPU's to
/// [`crate::MAX_IMAGE_CELLS`].
#[test]
fn a_cpu_encodes_fewer_image_cells_than_a_gpu() {
    use magnitude_family_contracts::VisionResize;
    use seismic::BackendName;
    assert!(crate::CPU_IMAGE_CELLS < crate::MAX_IMAGE_CELLS);
    let mut definition = vision_definition();
    definition.vision.as_deref_mut().unwrap().preprocessing.resize = VisionResize::PixelBounds {
        min_pixels: 16,
        max_pixels: 1 << 30,
    };
    for (backend, cells) in [
        (BackendName::Cpu, crate::CPU_IMAGE_CELLS),
        (BackendName::Metal, crate::MAX_IMAGE_CELLS),
        (BackendName::Cuda, crate::MAX_IMAGE_CELLS),
        (BackendName::Vulkan, crate::MAX_IMAGE_CELLS),
    ] {
        assert_eq!(crate::max_image_cells(backend), cells, "{backend:?}");
        assert_eq!(
            crate::image_cell_limit(&definition, 512, crate::max_image_cells(backend)).unwrap(),
            cells,
            "{backend:?}"
        );
    }
}

const TEXT: crate::TokenId = crate::TokenId(5);
const MEDIA: crate::TokenId = crate::TokenId(9);

/// The image each encode names, in order.
fn encoded_images(operations: &[Operation]) -> Vec<ImageRef> {
    operations
        .iter()
        .map(|operation| match operation {
            Operation::Encode { image, .. } => image.clone(),
            _ => panic!("opening a request yields only encodes"),
        })
        .collect()
}

/// Install `image`'s encoder output (one feature row per cell) as a
/// reconciled encode, and return it.
fn reconcile_encode<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    request: RequestId,
    image: ImageRef,
) -> FeatureRef {
    let tensor = Tensor::zeros(
        &seismic::Charges::tally(domain.domain.device()),
        seismic::Element::f32(),
        &[
            (image.patches() / 4) as u64,
            domain.definition.decoder.hidden,
        ],
    )
    .unwrap();
    let features = domain.domain.publish_features(tensor, Vec::new()).unwrap();
    domain
        .reconcile(
            PendingOperationOutcome {
                request,
                outcome: Outcome::Encode {
                    features: features.clone(),
                },
                payload: PendingPayload::Encode { image },
                rows: 0,
                committed_rows: 0,
                kind: WorkKind::Prefill,
                physical_duration: Duration::ZERO,
                timed: Timed::Settled,
            },
            PhysicalDecision::rows(0),
        )
        .unwrap();
    features
}

/// Where each conditioning slice of the prompt rows from `position` reads
/// from: its destination row, source features, and source row range.
fn placements<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    request: RequestId,
    position: usize,
) -> Vec<(usize, FeatureRef, usize, usize)> {
    let tokens = domain.requests[&request].input.tokens()[position..].to_vec();
    let (_, slices) = domain.input_rows(request, position, &tokens).unwrap();
    slices
        .into_iter()
        .map(|slice| {
            (
                slice.destination,
                slice.source.features,
                slice.source.start,
                slice.source.count,
            )
        })
        .collect()
}

/// One image placed twice in one prompt is one image: it is admitted,
/// encoded once, and both placements read its features. A distinct image
/// between them keeps its own encode.
#[test]
fn a_repeated_image_is_encoded_once_and_placed_at_every_occurrence() {
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(60);
    domain
        .install_input(
            request,
            vision_input(&[(1, "repeated"), (3, "other"), (5, "repeated")], 7),
        )
        .unwrap();
    assert_eq!(domain.requests[&request].images.len(), 2);

    let images = encoded_images(&domain.open_served(&mut bindings, request, None).unwrap());
    let [first, second] = images.as_slice() else {
        panic!("two distinct images form two encodes, not three")
    };
    assert_ne!(first, second);
    let features =
        [first, second].map(|image| reconcile_encode(&mut domain, request, image.clone()));
    let repeated_features = if domain.requests[&request].images["repeated"] == *first {
        &features[0]
    } else {
        &features[1]
    };
    let placed = placements(&domain, request, 0);
    assert_eq!(placed.len(), 3);
    assert_eq!(
        placed
            .iter()
            .map(|(row, _, start, count)| (*row, *start, *count))
            .collect::<Vec<_>>(),
        vec![(1, 0, 1), (3, 0, 1), (5, 0, 1)]
    );
    assert!(placed[0].1 == *repeated_features && placed[2].1 == *repeated_features);
    assert!(placed[1].1 != *repeated_features);
}

/// `request_needs_vision_encode` returns `true` only when opening/resuming at
/// `from` will actually emit an `Operation::Encode`, so cached image spans
/// fully behind the resumed prefix position do not over-protect `CacheKind::Vision`.
#[test]
fn request_needs_vision_encode_skips_cached_image_spans() {
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(601);
    // Image "img-1" placed at row 2 (span [2..3)) in an 8-row prompt.
    domain
        .install_input(request, vision_input(&[(2, "img-1")], 8))
        .unwrap();

    // Fresh open (from = None, position = 0): image span [2..3) requires encode.
    assert!(domain.request_needs_vision_encode(request, None));

    // Build a ResumeState from a separate request to test resume positions.
    let helper = RequestId(602);
    domain
        .install_input(helper, vision_input(&[(2, "img-1")], 8))
        .unwrap();
    let encodes = domain.open_served(&mut bindings, helper, None).unwrap();
    assert_eq!(encodes.len(), 1);
    let state = domain.resume_state(helper).unwrap();

    // Resuming at or past span.end (position == 3): no encode needed -> Vision evictable.
    assert!(
        !domain.request_needs_vision_encode(request, Some((&state, 3))),
        "cached image span fully before resume position must not require vision encode"
    );
    // Resuming at span.start (position == 2): image span [2..3) still needs encode.
    assert!(
        domain.request_needs_vision_encode(request, Some((&state, 2))),
        "uncached image span at resume position must require vision encode"
    );
}

/// A later turn re-sends the conversation, so an image from an earlier turn
/// placed again is a repeat within the new prompt. Resuming past the first
/// placement encodes the image once more for the remaining placement only.
#[test]
fn an_image_repeated_across_turns_resumes_and_encodes_its_remaining_placement() {
    let (mut domain, mut bindings) = fixture(None);

    // Turn one: prefill the whole prompt, then take its resume state.
    let first = RequestId(61);
    domain
        .install_input(first, vision_input(&[(1, "shared")], 3))
        .unwrap();
    let [encode] = encoded_images(&domain.open_served(&mut bindings, first, None).unwrap())
        .try_into()
        .unwrap_or_else(|_| panic!("one image forms one encode"));
    reconcile_encode(&mut domain, first, encode);
    let prefill_rows = |position: usize, tokens: Vec<crate::TokenId>| Operation::Forward {
        request: first,
        kind: WorkKind::Prefill,
        committed: tokens.len(),
        tokens,
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    for (position, tokens) in [(0, vec![TEXT, MEDIA]), (2, vec![TEXT])] {
        let rows = tokens.len();
        let flight =
            submit_reserved_target(&mut domain, bindings, vec![prefill_rows(position, tokens)]);
        let (pending, returned) = finish_one(&mut domain, flight);
        domain
            .reconcile(
                pending,
                PhysicalDecision::rows(rows),
            )
            .unwrap();
        bindings = returned;
    }
    let resume = domain.resume_state(first).unwrap();
    assert_eq!(resume.position(), 3);

    // Turn two: the same image again after the resumed prefix.
    let second = RequestId(62);
    domain
        .install_input(second, vision_input(&[(1, "shared"), (4, "shared")], 6))
        .unwrap();
    let [encode] = encoded_images(
        &domain
            .open_served(&mut bindings, second, Some(&resume))
            .unwrap(),
    )
    .try_into()
    .unwrap_or_else(|_| panic!("the unresumed placement forms one encode"));
    let features = reconcile_encode(&mut domain, second, encode);
    let placed = placements(&domain, second, 3);
    let [(row, source, start, count)] = placed.as_slice() else {
        panic!("one placement past the resumed position")
    };
    assert_eq!((*row, *start, *count), (1, 0, 1));
    assert!(*source == features);
}

/// Publishing target output must not synchronously wait for head completion.
/// Its second flight keeps the completion wake and preserves device failures.
#[test]
fn deferred_priming_keeps_pending_completion_and_reports_device_failure() {
    let (domain, bindings) = fixture(None);
    let control = PendingControl::default();
    let mut flight = PrimingCompletionFlight {
        work: PrimingFlight {
            request: RequestId(88),
            submission: PendingFailureSubmission::new(control.clone()).into(),
            continuation: PrimingContinuation::Ordinary,
        },
        target_end: 1,
        bindings,
    };
    assert!(!flight.completion().is_complete());
    let woke = Arc::new(AtomicBool::new(false));
    let observed = woke.clone();
    flight.completion().notify(CompletionWake::new(move || {
        observed.store(true, Ordering::SeqCst);
    }));
    assert!(!woke.load(Ordering::SeqCst));
    control.resolve(Err(crate::DeviceError::Execution(
        "deferred entry failed".into(),
    )));
    assert!(woke.load(Ordering::SeqCst));
    assert!(flight.completion().is_complete());
    let mut domain = domain;
    assert!(matches!(
        domain.finish_priming(flight),
        Err(DomainError::Device(_))
    ));
    assert!(
        domain.host_turn.is_none(),
        "failed deferred priming must not arm host_turn"
    );
}

/// Form real owned state advances and a checked head launch, with controlled
/// completion instead of numerical kernels. This fixture borrows the plain
/// model's readout pool for the head's leases; no graph consumes those buffers.
/// The target has two final prompt rows and the head has their one known
/// successor. The scheduler's final-prompt detection is outside this fixture.
fn target_with_pending_priming(
    request: RequestId,
) -> (
    Box<ExecutorDomain<TestFamily>>,
    TargetFlight<TestFamily>,
    PendingControl,
) {
    let (mut domain, mut bindings) = fixture_on(
        None,
        false,
        true,
        platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
    );
    open(&mut domain, &mut bindings, request);
    let mut operation = prefill(request, 0);
    if let Operation::Forward {
        tokens, committed, ..
    } = &mut operation
    {
        tokens.push(TokenId(2));
        *committed = 2;
    }
    // Target submission precedes its head submission, just as in production.
    // This controlled target is already ready and has returned its workspace.
    let mut flight = submit_reserved_target(&mut domain, bindings, vec![operation]);
    let control = attach_pending_priming(&mut domain, &mut flight, request, TokenId(2));
    (domain, flight, control)
}

/// Attach to `flight`, `request`'s target chunk, a checked head launch
/// entering `token` after the request's drafter state, with controlled
/// completion: the chunk's drafter entry, still running.
fn attach_pending_priming(
    domain: &mut ExecutorDomain<TestFamily>,
    flight: &mut TargetFlight<TestFamily>,
    request: RequestId,
    token: TokenId,
) -> PendingControl {
    let advance = TentativeAdvance::Accepted(
        OwnedStateAdvance::begin(domain.take_head_state(request).unwrap(), 1)
            .ok()
            .unwrap(),
    );
    let slot = domain
        .head_slot(request, &[token], 0, &[], &advance, 0)
        .unwrap();
    let batch = crate::batching::ValidatedHeadBatch::from_slots(
        &[slot],
        domain.definition.decoder.vocabulary as usize,
        domain.head_class_limits(),
    )
    .unwrap();
    let row_bytes = domain.head_conditioning_bytes();
    let conditioning = FeatureRows::new(vec![0u8; row_bytes].into(), 1).unwrap();
    // The launch pool: only it holds any launch's projected rows.
    let pool = domain.resources.target_readout_graph(usize::MAX);
    let inputs = crate::HeadLaunchInputs::new(
        batch,
        vec![advance],
        crate::HeadConditioning::Rows(vec![conditioning]),
        true,
        pool.acquire_workspace().unwrap(),
        pool.acquire_output().unwrap(),
    );
    let launch = ValidatedHeadLaunch::new(
        inputs,
        domain.head_store.as_ref().unwrap(),
        domain.resource_identity(),
        row_bytes,
    )
    .unwrap_or_else(|(_, error)| panic!("controlled head launch: {error}"));
    let (core, workspace, output) = launch.into_submission_parts();
    let control = PendingControl::default();
    let head = ControlledHeadSubmission::Work(PendingSubmission {
        completion: PendingCompletion(control.clone()),
        core,
        workspace: (workspace, output),
        output: crate::programs::HeadOutput {
            selected: crate::programs::HeadSelected::Causal,
            landed_reads: Vec::new(),
            expert_steps: Vec::new(),
        },
    });
    assert!(flight.work.priming.is_none());
    flight.work.priming = Some(PrimingFlight {
        request,
        submission: head,
        continuation: PrimingContinuation::Ordinary,
    });
    control
}

fn publish_before_priming(
    domain: &mut ExecutorDomain<TestFamily>,
    flight: TargetFlight<TestFamily>,
) -> (PendingOperationOutcome, PrimingCompletionFlight<TestFamily>) {
    let (outcomes, continuation) = domain.finish_target_for_publication(flight, true).unwrap();
    let [pending] = outcomes
        .try_into()
        .unwrap_or_else(|_| panic!("one target outcome"));
    let TargetContinuation::Priming(mut priming) = continuation else {
        panic!("the pending head must retain the binding right");
    };
    assert!(!priming.completion().is_complete());
    assert!(
        domain.host_turn.is_none(),
        "detached priming flight must clear host_turn until finish_priming completes"
    );
    (pending, priming)
}

#[test]
fn deferred_priming_commits_after_target_publication_and_releases_leases() {
    let request = RequestId(93);
    let (mut domain, flight, control) = target_with_pending_priming(request);
    let held_outputs = domain.resources.target_readout_graph(usize::MAX).available_output();
    let (pending, mut priming) = publish_before_priming(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(2))
        .unwrap();
    assert_eq!(domain.target_state(request).unwrap().position(), 2);
    assert!(domain.head_state(request).is_none());
    assert!(
        domain.resume_state(request).is_err(),
        "no half-resolved checkpoint"
    );
    assert!(
        domain.release_state(&[request]).is_err(),
        "no eviction before head completion"
    );
    assert_eq!(
        domain.resources.target_readout_graph(usize::MAX).available_output(),
        held_outputs
    );
    let woke = Arc::new(AtomicBool::new(false));
    let observed = woke.clone();
    priming.completion().notify(CompletionWake::new(move || {
        observed.store(true, Ordering::SeqCst);
    }));
    control.resolve(Ok(()));
    assert!(woke.load(Ordering::SeqCst));
    let before_finish = Instant::now();
    let (finished, mut bindings) = domain.finish_priming(priming).unwrap();
    let after_finish = Instant::now();
    assert_eq!(finished, request);
    assert!(
        domain.host_turn.is_some(),
        "completed deferred priming must reopen host_turn"
    );
    let started = domain.service_start(&[request], after_finish);
    assert!(started >= before_finish && started <= after_finish);
    let checkpoint = domain.resume_state(request).unwrap();
    assert_eq!(checkpoint.target.position(), 2);
    assert_eq!(checkpoint.head.as_ref().unwrap().position(), 1);
    assert_eq!(
        domain.resources.target_readout_graph(usize::MAX).available_output(),
        held_outputs + 1
    );
    // The returned binding right is usable only after the second flight ends.
    { let mut unchained = domain.unchained(&mut bindings).unwrap(); domain.provision_open(&mut unchained).unwrap(); }
    domain.close(request).unwrap();
}

/// A chunk opening a chain whose drafter entry finishes after the chunk
/// publishes: the entry commits with the chunk, whose state the chain under
/// way holds, so the drafter follows the chunks queued behind it and the
/// holder claims each of them. An entry aborted for want of an accepted
/// target state would leave the drafter trailing the chain, and the
/// holder's next primed chunk, no longer the queued one, would orphan it.
#[test]
fn a_deferred_entry_commits_with_the_chain_its_chunk_opens() {
    let request = RequestId(95);
    let (mut domain, mut bindings) = fixture_of(
        tiny_definition(),
        limits(2, 3, false),
        None,
        true,
        platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
    );
    // A load chains once it is priced (`chain_load`).
    measure_load(&mut domain, &mut bindings);
    open(&mut domain, &mut bindings, request);
    domain.plan_successors(vec![prefill(request, 1), prefill(request, 2)]);
    let mut flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
    assert_eq!(domain.queue.len(), 2, "the chain queues two chunks");
    let control = attach_pending_priming(&mut domain, &mut flight, request, TokenId(1));
    let (pending, priming) = publish_before_priming(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert_eq!(domain.chain_holder(), Some(request));
    control.resolve(Ok(()));
    let (_, mut bindings) = domain.finish_priming(priming).unwrap();
    assert_eq!(domain.head_state(request).unwrap().position(), 1, "the entry committed with its chunk");
    for position in 1..3 {
        let flight = submit_claimed(&mut domain, bindings, vec![prefill(request, position)]);
        let (pending, returned) = finish_one(&mut domain, flight);
        bindings = returned;
        domain
            .reconcile(pending, PhysicalDecision::rows(1))
            .unwrap();
    }
    assert_eq!(domain.chain_holder(), None);
    let checkpoint = domain.resume_state(request).unwrap();
    assert_eq!(checkpoint.target.position(), 3);
    assert_eq!(checkpoint.head.as_ref().unwrap().position(), 1);
    { let mut unchained = domain.unchained(&mut bindings).unwrap(); domain.provision_open(&mut unchained).unwrap(); }
    domain.close(request).unwrap();
}

#[test]
fn deferred_priming_aborts_when_its_target_chunk_is_rejected() {
    let request = RequestId(94);
    let (mut domain, flight, control) = target_with_pending_priming(request);
    let (pending, priming) = publish_before_priming(&mut domain, flight);
    domain.abort(pending).unwrap();
    assert_eq!(domain.target_state(request).unwrap().position(), 0);
    assert!(domain.resume_state(request).is_err());
    control.resolve(Ok(()));
    let before_finish = Instant::now();
    let (_, bindings) = domain.finish_priming(priming).unwrap();
    let after_finish = Instant::now();
    assert!(
        domain.host_turn.is_some(),
        "rejected target whose deferred priming aborted cleanly still reopens host_turn"
    );
    let started = domain.service_start(&[request], after_finish);
    assert!(started >= before_finish && started <= after_finish);
    let checkpoint = domain.resume_state(request).unwrap();
    assert_eq!(checkpoint.target.position(), 0);
    assert_eq!(checkpoint.head.as_ref().unwrap().position(), 0);
    // Aborting releases the tentative rows and leaves the target reusable.
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 0)]);
    let (pending, _) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    domain.close(request).unwrap();
}

/// Cancellation at the executor boundary must wait to close resident state.
/// The scheduler's cancel control itself is not exercised by this domain test.
#[test]
fn deferred_priming_prevents_cancelled_request_retirement_until_completion() {
    let request = RequestId(95);
    let (mut domain, flight, control) = target_with_pending_priming(request);
    let (pending, priming) = publish_before_priming(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(2))
        .unwrap();
    assert_eq!(
        domain.close(request).unwrap_err(),
        "request has unresolved work"
    );
    assert!(domain.requests.contains_key(&request));
    assert_eq!(domain.target_state(request).unwrap().position(), 2);
    control.resolve(Ok(()));
    let (_, mut bindings) = domain.finish_priming(priming).unwrap();
    domain.close(request).unwrap();
    assert!(!domain.requests.contains_key(&request));
    // Retirement leaves both stores usable by a different request.
    let next = RequestId(96);
    open(&mut domain, &mut bindings, next);
    let fresh = domain.resume_state(next).unwrap();
    assert_eq!(fresh.target.position(), 0);
    assert_eq!(fresh.head.as_ref().unwrap().position(), 0);
    domain.close(next).unwrap();
}

#[test]
fn deferred_priming_service_start_uses_post_priming_turn_for_matching_target_and_head() {
    // Same request's next target launch (e.g. Round-1 PLD verify) consumes the
    // real post-priming turn rather than the pre-priming target completion.
    {
        let request = RequestId(97);
        let (mut domain, flight, control) = target_with_pending_priming(request);
        let (pending, priming) = publish_before_priming(&mut domain, flight);
        domain
            .reconcile(pending, PhysicalDecision::rows(2))
            .unwrap();
        assert!(domain.host_turn.is_none());
        control.resolve(Ok(()));
        let before_finish = Instant::now();
        let (_, bindings) = domain.finish_priming(priming).unwrap();
        let after_finish = Instant::now();
        assert!(domain.host_turn.is_some());
        let next_flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 2)]);
        assert!(next_flight.work.runnable >= before_finish);
        assert!(next_flight.work.runnable <= after_finish);
        let (next_pending, _) = finish_one(&mut domain, next_flight);
        domain
            .reconcile(next_pending, PhysicalDecision::rows(1))
            .unwrap();
        domain.close(request).unwrap();
    }
    // A foreign request ignores the primed request's post-priming turn and
    // starts at its own submission timestamp.
    {
        let request = RequestId(98);
        let foreign = RequestId(100);
        let (mut domain, flight, control) = target_with_pending_priming(request);
        let (pending, priming) = publish_before_priming(&mut domain, flight);
        domain
            .reconcile(pending, PhysicalDecision::rows(2))
            .unwrap();
        control.resolve(Ok(()));
        let (_, _bindings) = domain.finish_priming(priming).unwrap();
        assert!(domain.host_turn.is_some());
        let foreign_submitted = Instant::now();
        assert_eq!(
            domain.service_start(&[foreign], foreign_submitted),
            foreign_submitted
        );
        domain.close(request).unwrap();
    }
    // Same request's next head launch (e.g. Round-1 neural draft) also consumes
    // the post-priming turn via `service_start`, bracketed by `[before_finish, after_finish]`.
    {
        let request = RequestId(99);
        let (mut domain, flight, control) = target_with_pending_priming(request);
        let (pending, priming) = publish_before_priming(&mut domain, flight);
        domain
            .reconcile(pending, PhysicalDecision::rows(2))
            .unwrap();
        assert!(domain.host_turn.is_none());
        control.resolve(Ok(()));
        let before_finish = Instant::now();
        let (_, _bindings) = domain.finish_priming(priming).unwrap();
        let after_finish = Instant::now();
        let head_submitted = Instant::now();
        let head_start = domain.service_start(&[request], head_submitted);
        assert!(head_start >= before_finish);
        assert!(head_start <= after_finish);
        domain.close(request).unwrap();
    }
}

#[test]
fn boundary_features_commit_fork_and_abort_with_numerical_state() {
    let (mut domain, mut bindings) = fixture(None);
    let request = RequestId(91);
    open(&mut domain, &mut bindings, request);
    let first = domain.allocate_boundary().unwrap();
    let attach = |pending: &mut PendingOperationOutcome, boundary: &FeatureRef| {
        let aggregate =
            FeatureRef::logical(boundary.domain().clone(), 1, boundary.allocation().width())
                .unwrap()
                .with_boundary(boundary.clone())
                .unwrap();
        pending.outcome = Outcome::Forward {
            rows: vec![RowResult {
                features: Some(aggregate),
                ..RowResult::default()
            }],
            guesses: Vec::new(),
        };
    };
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 0)]);
    let (mut pending, mut bindings) = finish_one(&mut domain, flight);
    attach(&mut pending, &first);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    let checkpoint = domain.resume_state(request).unwrap();
    assert!(
        checkpoint
            .boundary
            .as_ref()
            .unwrap()
            .same_allocation(&first)
    );
    let fork = RequestId(92);
    domain
        .install_input(fork, PreparedModelInput::continuation_only())
        .unwrap();
    domain
        .open_served(&mut bindings, fork, Some(&checkpoint))
        .unwrap();
    domain.release_state(&[request]).unwrap();
    assert!(domain.resident(request).is_none());
    assert!(
        domain
            .resident(fork)
            .unwrap()
            .boundary
            .as_ref()
            .unwrap()
            .same_allocation(&first)
    );
    let second = domain.allocate_boundary().unwrap();
    for invalid in [false, true] {
        let flight = submit_reserved_target(&mut domain, bindings, vec![forward(fork, 1)]);
        let (mut pending, returned) = finish_one(&mut domain, flight);
        bindings = returned;
        attach(&mut pending, &second);
        if invalid {
            assert!(
                domain
                    .reconcile(pending, PhysicalDecision::rows(0))
                    .is_err()
            );
        } else {
            domain.abort(pending).unwrap();
        }
        let restored = domain.resume_state(fork).unwrap();
        assert_eq!(restored.position(), 1);
        assert!(restored.boundary.as_ref().unwrap().same_allocation(&first));
    }
    let flight = submit_reserved_target(&mut domain, bindings, vec![forward(fork, 1)]);
    let (mut pending, _) = finish_one(&mut domain, flight);
    attach(&mut pending, &second);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert!(
        domain
            .resume_state(fork)
            .unwrap()
            .boundary
            .as_ref()
            .unwrap()
            .same_allocation(&second)
    );
    assert!(
        checkpoint
            .boundary
            .as_ref()
            .unwrap()
            .same_allocation(&first)
    );
}

/// A forward of `values` at `position`, every row committed.
fn feed(request: RequestId, position: usize, values: &[u32]) -> Operation {
    Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: values.iter().map(|value| crate::TokenId(*value)).collect(),
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: values.len(),
        prime: None,
        front: Vec::new(),
        chain: None,
    }
}

fn token_values(tokens: &[crate::TokenId]) -> Vec<u32> {
    tokens.iter().map(|token| token.0).collect()
}

/// A request's tokens follow its sequence as its state does: an aborted
/// step's tokens give way to the forward fed again at its position, and a
/// sequence resumed from another's state holds that state's tokens and feeds
/// on from them, leaving its source's unchanged.
#[test]
fn token_history_follows_rollback_and_fork() {
    let (mut domain, mut bindings) = fixture(None);
    let source = RequestId(81);
    open(&mut domain, &mut bindings, source);
    // The fixture launches at most two rows.
    let flight = submit_reserved_target(&mut domain, bindings, vec![feed(source, 0, &[10, 11])]);
    let (pending, returned) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(2))
        .unwrap();
    let flight = submit_reserved_target(&mut domain, returned, vec![feed(source, 2, &[12])]);
    let (pending, returned) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    // A step past the accepted rows is fed, then aborted.
    let flight = submit_reserved_target(&mut domain, returned, vec![feed(source, 3, &[20, 21])]);
    let (pending, returned) = finish_one(&mut domain, flight);
    domain.abort(pending).unwrap();
    assert_eq!(domain.resume_state(source).unwrap().position(), 3);
    assert_eq!(
        token_values(domain.preceding_tokens(source, 3, 2).unwrap()),
        [11, 12]
    );
    let flight = submit_reserved_target(&mut domain, returned, vec![feed(source, 3, &[40])]);
    let (pending, mut bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert_eq!(
        token_values(domain.preceding_tokens(source, 4, 2).unwrap()),
        [12, 40]
    );
    // Nothing is known past the fed tokens.
    assert!(domain.preceding_tokens(source, 5, 2).is_err());

    let checkpoint = domain.resume_state(source).unwrap();
    let copy = RequestId(82);
    domain
        .install_input(copy, PreparedModelInput::continuation_only())
        .unwrap();
    domain
        .open_served(&mut bindings, copy, Some(&checkpoint))
        .unwrap();
    assert_eq!(
        token_values(domain.preceding_tokens(copy, 4, 8).unwrap()),
        [10, 11, 12, 40]
    );
    let flight = submit_reserved_target(&mut domain, bindings, vec![feed(copy, 4, &[50])]);
    let (pending, _) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert_eq!(
        token_values(domain.preceding_tokens(copy, 5, 2).unwrap()),
        [40, 50]
    );
    assert!(domain.preceding_tokens(source, 5, 1).is_err());
}

#[test]
fn a_forward_replaces_the_tokens_at_and_after_its_position() {
    use super::input::TokenHistory;
    let tokens = |values: &[u32]| values.iter().map(|value| crate::TokenId(*value)).collect::<Vec<_>>();
    let mut history = TokenHistory::default();
    history.feed(0, &tokens(&[1, 2, 3, 4])).unwrap();
    // A verification's rejected rows are fed again from the first rejected.
    history.feed(2, &tokens(&[9])).unwrap();
    assert_eq!(token_values(history.before(3).unwrap()), [1, 2, 9]);
    assert!(history.before(4).is_err());
    // No forward follows tokens never fed.
    assert!(history.feed(5, &tokens(&[7])).is_err());
    let resumed = TokenHistory::starting(history.before(2).unwrap());
    assert_eq!(token_values(resumed.before(2).unwrap()), [1, 2]);
}

/// The host's rows for a step (`NGramHash::rows` over the request's token
/// history) equal the rows the device's `ngram_rows` names from the step's
/// tokens and the bank's token window: through a prefill chunk, a
/// verification of which only some rows are accepted, and the decode that
/// continues from the tape version. Both rules: raw ids cut at a boundary
/// (qwen4exp's), and mapped ids with a fill and no boundary (DeepSeek
/// V4.1's).
#[test]
fn host_rows_from_the_token_history_equal_the_device_rows() {
    use magnitude_family_contracts::{NGramHash, NGramMedia};
    use magnitude_kernels::ngram_rows;
    use seismic::{BackendName, Element, NativeSpecialization, SlabRegion, Tensor};
    let raw = NGramHash {
        context: 2,
        heads_per_order: 8,
        multipliers: vec![(i64::MAX as u64 / 248_320) | 1, 1_000_003, (1 << 41) + 17],
        sizes: (0..16).map(|head| 20_000_003 + 2 * head).collect(),
        offsets: (0..16).map(|head| head * 20_000_040).collect(),
        token_map: None,
        fill: 7,
        boundary: Some(7),
        media: NGramMedia::Hashed,
    };
    let mapped = NGramHash {
        token_map: Some((0..64u32).map(|token| (token * 5 + 3) % 41).collect()),
        fill: 3,
        boundary: None,
        media: NGramMedia::Blocking,
        ..raw.clone()
    };
    let (context, heads) = (2u64, 16usize);
    let tape = 3u64;
    let (banks, slab_banks) = (4u64, 2u64);
    let catalog = seismic::Devices::discover(&[]).unwrap();
    let devices = [BackendName::Metal, BackendName::Cuda, BackendName::Vulkan, BackendName::Cpu]
        .into_iter()
        .filter(|&backend| crate::test_support::available(&catalog, backend))
        .map(|backend| {
            crate::test_support::open_backend(&catalog, backend)
                .unwrap_or_else(|error| panic!("an available {backend:?} executor opens: {error}"))
        })
        .collect::<Vec<_>>();
    let ints = |charges: &seismic::Charges, shape: &[u64], values: &[i32]| {
        Tensor::from_host(
            charges,
            Element::i32(),
            shape,
            &values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let words = |charges: &seismic::Charges, values: &[u64]| {
        Tensor::from_host(
            charges,
            Element::u64(),
            &[values.len() as u64],
            &values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let tokens = |values: &[u32]| values.iter().map(|value| crate::TokenId(*value)).collect::<Vec<_>>();
    // (position, tokens, the version read (bank, tape rows), stop, the bank
    // published, rows accepted).
    let steps: [(usize, Vec<u32>, (i32, i32), i32, i32, usize); 3] = [
        (0, vec![3, 7, 7, 12, 40, 41, 7, 9, 13], (0, 0), 9, 1, 9),
        (9, vec![22, 7, 31, 5], (1, 0), 1, 2, 2),
        (11, vec![17], (2, 1), 1, 3, 1),
    ];
    for (device, hash) in devices.iter().flat_map(|device| [(device, &raw), (device, &mapped)]) {
        let backend = device.backend().as_str();
        let charges = seismic::Charges::tally(device);
        let slabs = crate::experts::pooled_slabs(
            &charges,
            seismic::Contract::DeviceOnly,
            slab_banks,
            banks,
            &[SlabRegion {
                element: Element::u32(),
                row_shape: vec![context + tape, 1],
            }],
            1,
        )
        .unwrap();
        for slab in 0..banks.div_ceil(slab_banks) {
            assert_eq!(slabs.add_slab(seismic::SlabFill::Zeroed).unwrap(), slab as usize);
            slabs
                .region_rows(0, slab * slab_banks, slab_banks)
                .unwrap()
                .write_from_host(&vec![0u8; (slab_banks * (context + tape) * 4) as usize])
                .unwrap();
        }
        let mut window = slabs.logical_region(0).unwrap();
        let implementation = seismic::generated::native_implementation::<ngram_rows::Entry>(&device)
            .unwrap()
            .unwrap();
        // The statics the backend declares, of the rule's one owner.
        let statics = crate::planning::NGramRowRule::of(hash, false)
            .statics()
            .into_iter()
            .filter(|(name, _)| implementation.statics.iter().any(|declared| declared == name))
            .fold(NativeSpecialization::new(), |statics, (name, value)| {
                statics.with_static(name, value)
            });
        let kernel = ngram_rows::native_for_device(
            &device,
            &implementation.default_specialization(&statics).unwrap(),
        )
        .unwrap();
        let map = hash.token_map.as_deref().unwrap_or(&[]);
        let boundary = hash.boundary.map(|token| token as i32).into_iter().collect::<Vec<_>>();
        let mut history = super::input::TokenHistory::default();
        for (position, fed, (source, taped), stop, target, accepted) in &steps {
            let fed = tokens(fed);
            let preceding = history
                .before(*position)
                .unwrap()
                .iter()
                .rev()
                .take(context as usize)
                .rev()
                .map(|token| u64::from(token.0))
                .collect::<Vec<_>>();
            let host = hash.rows(&preceding, &fed.iter().map(|token| u64::from(token.0)).collect::<Vec<_>>());
            let rows = fed.len();
            let result = kernel
                .call(&charges, ngram_rows::Args {
                    tokens: &ints(
                        &charges,
                        &[rows as u64, 2],
                        &fed.iter().flat_map(|token| [token.0 as i32, 0]).collect::<Vec<_>>(),
                    ),
                    multipliers: &words(&charges, &hash.multipliers),
                    sizes: &words(&charges, &hash.sizes),
                    offsets: &words(&charges, &hash.offsets),
                    map: &Tensor::from_host(
                        &charges,
                        Element::u32(),
                        &[map.len() as u64],
                        &map.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>(),
                    )
                    .unwrap(),
                    boundary: &ints(&charges, &[boundary.len() as u64], &boundary),
                    media_mask: &ints(&charges, &[0], &[]),
                    segments: &ints(&charges, &[2, 2], &[0, rows as i32, rows as i32, rows as i32]),
                    stop: &ints(&charges, &[1], &[*stop]),
                    previous_bank: &ints(&charges, &[1], &[*source]),
                    previous_tape: &ints(&charges, &[1], &[*taped]),
                    following_bank: &ints(&charges, &[1], &[*target]),
                    window: &mut window,
                    fill: hash.fill as i32,
                    slab_banks: slab_banks as u32,
                })
                .unwrap()
                .value;
            let device_rows = result
                .read_to_host()
                .unwrap()
                .chunks_exact(8)
                .map(|pair| u64::from(u32::from_le_bytes(pair[..4].try_into().unwrap())))
                .collect::<Vec<_>>();
            assert_eq!(device_rows.len(), rows * heads);
            assert_eq!(device_rows, host, "{backend}: step at {position}");
            // The step's tokens are fed; the next forward follows the
            // accepted ones.
            history.feed(*position, &fed).unwrap();
            history.before(position + accepted).unwrap();
        }
    }
}

/// A stored table of 4096 IQ4_NL rows 160 wide whose step 1 named row 1 for
/// batch slot 0 and row 3500 for slot 1, read after the artifact was cut
/// short under the open table: slot 1's row could not be read. The table
/// file's path, to remove, and the step's read.
fn failed_table_read(name: &str) -> (std::path::PathBuf, crate::programs::StoredRead) {
    use crate::stored_table::{StepRows, StoredTable};
    const ROWS: u64 = 4096;
    const ROW_BYTES: u64 = 90;
    let path = std::env::temp_dir().join(format!(
        "magnitude-domain-table-{name}-{}.bin",
        std::process::id()
    ));
    std::fs::write(&path, vec![0x11u8; (ROWS * ROW_BYTES) as usize]).unwrap();
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu)
        .unwrap();
    // The host store's pool, a granule the table's one record of 64 slots.
    let resident = seismic::Element::named("iq4g32s@rows16").unwrap();
    let slab = seismic::SlabLayout::for_regions(64, 64, &[seismic::SlabRegion { element: resident, row_shape: vec![160] }]).unwrap();
    let granule = slab.slab_bytes.next_multiple_of(slab.slab_alignment);
    let entry: Arc<dyn seismic::memory::Entry> = Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
    let pool = seismic::Pool::open(&seismic::PoolCharges::one(&device.charges_in(seismic::Contract::Shared, entry)), seismic::Contract::Shared, granule, 2 * granule).unwrap();
    let table = Arc::new(
        StoredTable::new(
            &seismic::Charges::tally(&device),
            &magnitude_family_contracts::WeightDescriptor::stored("ngram", [ROWS, 160]),
            seismic::Element::named("gguf_iq4_nl").unwrap(),
            resident,
            ROWS,
            160,
            crate::stored_table::StoredSlots::Whole { pool, records: 1, record_rows: 64 },
            crate::planning::DirectoryForm::Hashed,
            vec![crate::stored_table::RowRange {
                source: seismic_io::Reader::open(&path, seismic_io::CachePolicy::Uncached).unwrap(),
                first: 0,
                bytes: ROW_BYTES as usize,
            }],
            None,
        )
        .unwrap(),
    );
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(2048 * ROW_BYTES)
        .unwrap();
    let step = table
        .queue(StepRows::Known(vec![vec![1], vec![3500]]))
        .unwrap();
    assert!(step.gate.wait_signalled(step.value, std::time::Duration::from_secs(10)).unwrap());
    // The device read the step's rows.
    step.read.reach(step.value).unwrap();
    (path, crate::programs::StoredRead::new(table, step.value))
}

/// Spec §7.3: a step whose stored-table rows could not be read for one of
/// its two sequences fails that sequence alone, with its typed error. Its
/// outputs are discarded and its accepted state returns, as an orphan's;
/// it is poisoned, so its next step fails too though that step reads
/// nothing that failed, until it closes. The other sequence commits both
/// steps.
#[test]
fn a_table_read_failure_fails_only_the_sequence_that_named_the_rows() {
    let (mut domain, mut bindings) = fixture(None);
    let (kept, failed) = (RequestId(91), RequestId(92));
    open(&mut domain, &mut bindings, kept);
    open(&mut domain, &mut bindings, failed);
    let (path, read) = failed_table_read("poison");
    STORED_READS.with(|reads| reads.borrow_mut().push(read));
    let mut bindings = bindings;
    for (step, position) in [(0, 0usize), (1, 1)] {
        let flight = submit_reserved_target(
            &mut domain,
            bindings,
            vec![feed(kept, position, &[10 + step]), feed(failed, 0, &[20])],
        );
        let (pending, returned) = domain.finish_target(flight).unwrap();
        bindings = returned;
        assert_eq!(pending.len(), 2);
        for pending in pending {
            if pending.request() == kept {
                assert!(matches!(pending.outcome(), Outcome::Forward { .. }));
                domain
                    .reconcile(pending, PhysicalDecision::rows(1))
                    .unwrap();
            } else {
                let Outcome::WeightReadFailed(error) = pending.outcome() else {
                    panic!("step {step}: the failed sequence's outcome is not its failure");
                };
                assert!(error.detail.contains("3500"), "{error}");
                assert!(matches!(
                    domain.reconcile(pending, PhysicalDecision::rows(1)),
                    Err(DomainError::WeightRead(_))
                ));
            }
        }
        assert_eq!(domain.resume_state(kept).unwrap().position(), position + 1);
        assert_eq!(domain.resume_state(failed).unwrap().position(), 0);
    }
    // Closing the sequence clears its poison.
    domain.close(failed).unwrap();
    open(&mut domain, &mut bindings, failed);
    let flight = submit_reserved_target(&mut domain, bindings, vec![feed(failed, 0, &[20])]);
    let (pending, _) = finish_one(&mut domain, flight);
    assert!(matches!(pending.outcome(), Outcome::Forward { .. }));
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    std::fs::remove_file(path).unwrap();
}

/// A step whose expert reads failed fails the sequences of that step
/// alone, with the one read-failure error, and the next request succeeds:
/// its sequences commit nothing of the failed step, and a sequence opened
/// after it runs.
#[test]
fn an_expert_read_failure_fails_only_its_steps_sequences() {
    let (mut domain, mut bindings) = fixture(None);
    let (first, second, later) = (RequestId(81), RequestId(82), RequestId(83));
    open(&mut domain, &mut bindings, first);
    open(&mut domain, &mut bindings, second);
    EXPERT_STEPS.with(|steps| {
        steps.borrow_mut().push_back(Some(crate::experts::ExpertStep::failed(
            "expert record at 4096 of 1572864 bytes in model file 0: failed to fill whole buffer",
        )));
    });
    let flight = submit_reserved_target(
        &mut domain,
        bindings,
        vec![feed(first, 0, &[10]), feed(second, 0, &[20])],
    );
    let (pending, mut bindings) = domain.finish_target(flight).unwrap();
    assert_eq!(pending.len(), 2);
    for pending in pending {
        let Outcome::WeightReadFailed(error) = pending.outcome() else {
            panic!("a sequence of the failed step did not fail");
        };
        assert!(error.detail.contains("failed to fill"), "{error}");
        assert!(matches!(
            domain.reconcile(pending, PhysicalDecision::rows(1)),
            Err(DomainError::WeightRead(_))
        ));
    }
    assert_eq!(domain.resume_state(first).unwrap().position(), 0);
    open(&mut domain, &mut bindings, later);
    let flight = submit_reserved_target(&mut domain, bindings, vec![feed(later, 0, &[30])]);
    let (pending, _) = finish_one(&mut domain, flight);
    assert!(matches!(pending.outcome(), Outcome::Forward { .. }));
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
}

/// The planning fixture with its attention selecting one block of four rows
/// past the dense limit, by an indexer of two 64-wide heads, over a 64-token
/// context: its keys each block's mean under an RMS norm (Qwen4exp's), or
/// where `gated` each token's key LayerNorm-ed with a bias and the block's
/// softmax-gated with a per-place term (GLM-5.3's).
fn selected_definition(gated: bool) -> ModelDefinition {
    use magnitude_family_contracts::{
        HeadNorm, HeadWeights, HistoryReads, Indexer, IndexerInput, IndexerKeys, IndexerQuery,
        LayerNorm, Operator, Pool, PoolNorm, PooledRows, RmsNorm, RowRounding, Selection,
        WeightDescriptor,
    };
    let mut definition = tiny_definition();
    definition.decoder.context_limit = 64;
    let Operator::Attention(attention) = &mut definition.decoder.blocks[0].sublayers[0].op else {
        panic!("the fixture's mixer is attention");
    };
    let hidden = definition.decoder.hidden;
    let norm = |name: &str| RmsNorm {
        weight: WeightDescriptor::stored(name, vec![64]),
        epsilon: 1e-6,
    };
    attention.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads: 2,
        width: 64,
        query: IndexerQuery {
            input: IndexerInput::Hidden,
            pre_norm: None,
            projection: WeightDescriptor::stored("indexer_q", vec![128, hidden]),
            norm: HeadNorm::Rms(norm("indexer_q_norm")),
            rounding: RowRounding::None,
        },
        keys: IndexerKeys::Pooled(PooledRows {
            rate: 4,
            projection: WeightDescriptor::stored("indexer_k", vec![64, hidden]),
            pool: match gated {
                false => Pool::Mean,
                true => Pool::SoftmaxGated {
                    gate: WeightDescriptor::stored("indexer_k_gate", vec![64, hidden]),
                    position: Some(WeightDescriptor::stored("indexer_k_place", vec![4, 64])),
                },
            },
            norm: match gated {
                false => PoolNorm::Pooled(norm("indexer_k_norm")),
                true => PoolNorm::Token {
                    norm: LayerNorm {
                        weight: WeightDescriptor::stored("indexer_k_norm", vec![64]),
                        epsilon: 1e-6,
                    },
                    bias: WeightDescriptor::stored("indexer_k_bias", vec![64]),
                },
            },
            rounding: RowRounding::None,
        }),
        head_weights: HeadWeights::Uniform,
        scale: 0.125,
        top: 1,
        candidates: magnitude_family_contracts::Candidates::All,
    })));
    definition
}

/// A selected read's launches carry its indexer's histories as the state
/// holds them: every row reads the raw keys of the three positions before
/// it and the blocks complete before it, writes its raw key and the block
/// it completes; a commit of an accepted prefix keeps the blocks that prefix
/// completes, so a rollback across a block boundary continues as a straight
/// run does. The graphs of every class (the indexer, the Segments decode,
/// the WorkList prefill) prepare and seal on the device. Each key form:
/// a mean's raw keys and a gated pool's normed keys beside their gate
/// scores keep one Window row per pending token alike.
#[test]
fn selected_histories_follow_blocks_across_rollback() {
    use magnitude_state::HistoryDomainId;
    const RAW: HistoryDomainId = HistoryDomainId(1);
    const BLOCKS: HistoryDomainId = HistoryDomainId(2);
    for gated in [false, true] {
        let (mut domain, mut bindings) = fixture_of(
            selected_definition(gated),
            limits(16, 1, false),
            None,
            false,
            platform::DeviceRequest::Automatic,
        );
        let blocks = |domain: &ExecutorDomain<TestFamily>, request| {
            domain
                .resume_state(request)
                .unwrap()
                .target
                .history_ranges(BLOCKS)
                .iter()
                .map(|(_, rows)| rows)
                .sum::<usize>()
        };
        let source = RequestId(91);
        open(&mut domain, &mut bindings, source);
        // Ten prompt rows complete blocks 0 and 1.
        let tokens = (0..10).collect::<Vec<u32>>();
        let flight = submit_reserved_target(&mut domain, bindings, vec![feed(source, 0, &tokens)]);
        let (pending, bindings) = finish_one(&mut domain, flight);
        domain
            .reconcile(pending, PhysicalDecision::rows(10))
            .unwrap();
        assert_eq!(blocks(&domain, source), 2);
        // Six rows from 10 complete blocks 2 and 3, then roll back whole: the
        // history keeps blocks 0 and 1.
        let flight = submit_reserved_target(
            &mut domain,
            bindings,
            vec![feed(source, 10, &[20, 21, 22, 23, 24, 25])],
        );
        let (pending, bindings) = finish_one(&mut domain, flight);
        domain.abort(pending).unwrap();
        assert_eq!(domain.resume_state(source).unwrap().position(), 10);
        assert_eq!(blocks(&domain, source), 2);
        // Two other rows from 10 (positions 10, 11) complete block 2 alone.
        let flight = submit_reserved_target(&mut domain, bindings, vec![feed(source, 10, &[40, 41])]);
        let (pending, bindings) = finish_one(&mut domain, flight);
        domain
            .reconcile(pending, PhysicalDecision::rows(2))
            .unwrap();
        assert_eq!(domain.resume_state(source).unwrap().position(), 12);
        assert_eq!(blocks(&domain, source), 3);
        // The raw keys of positions 9..12 remain for the next block.
        let checkpoint = domain.resume_state(source).unwrap();
        assert_eq!(
            checkpoint
                .target
                .history_ranges(RAW)
                .iter()
                .map(|(_, rows)| rows)
                .sum::<usize>(),
            3
        );
        // Single decode rows continue past the dense limit, completing block 3.
        let mut bindings = bindings;
        for (position, token) in (12..16).zip(30..) {
            let flight = submit_reserved_target(&mut domain, bindings, vec![feed(source, position, &[token])]);
            let (pending, returned) = finish_one(&mut domain, flight);
            domain
                .reconcile(pending, PhysicalDecision::rows(1))
                .unwrap();
            bindings = returned;
        }
        assert_eq!(blocks(&domain, source), 4);
    }
}

/// A causal head (entry rows, no proposals) has no selection to pad a
/// drafting slot with, so it never shares a launch with a drafting head;
/// chained drafts of unequal widths pad together and do. (Regression: a
/// concurrent request's catch-up entry joined a peer's draft and failed both
/// with "a causal head in a drafting batch has no selection".)
#[test]
fn causal_heads_launch_apart_from_chained_drafts() {
    let definition = crate::planning::fixtures::with_mtp_head(tiny_definition());
    let manifest = tiny_manifest(&definition);
    let method = crate::PlannedMethod::Mtp {
        greedy_proposals: 3,
        sampled_proposals: 3,
        widths: crate::DraftWidths::Adaptive,
    };
    let (domain, _bindings) = fixture_over(
        definition,
        manifest,
        limits(8, 1, false),
        method,
        None,
        false,
        platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
    );
    let select = SelectSpec {
        sampling: crate::Sampling::Greedy,
        seed: 0,
        position: 0,
        domain: 0,
        mask: None,
        shaping: crate::Shaping::default(),
        history: None,
    };
    let head = |request: u64, proposals: usize| Operation::Head {
        request: RequestId(request),
        phase: crate::HeadPhase::Generation,
        tokens: vec![crate::TokenId(1)],
        conditioning: crate::FeatureRows::new(vec![0u8; 4].into(), 1).unwrap().into(),
        position: 1,
        proposals: vec![select.clone(); proposals],
        form: crate::DraftForm::Chained,
    };
    assert!(!domain.shares_launch(&[head(1, 0)], &head(2, 2)));
    assert!(domain.shares_launch(&[head(1, 0)], &head(2, 0)));
    assert!(domain.shares_launch(&[head(1, 1)], &head(2, 3)));
}

/// V4.1's compressed layer forms (`attention::tests::selected::compressed`:
/// a Full layer with its rounded window, ratio-2 pooled source and indexer,
/// and a Reuse layer; or a ratio-1 Full layer whose indexer produces a
/// candidate pool, and a Reindex layer restricted to it) run on Metal, CUDA
/// and the CPU, wherever available: every graph binds every state plane and
/// control it declares, through a prompt ending in a pending row, an
/// advance from it completing groups, and a decode completing a group from
/// its pending row. (A Plain load plans no draft rows, so it verifies no
/// rejected tail; that rollback is the state crate's
/// `a_rejected_verify_keeps_the_accepted_prefix_partial_group`.)
#[test]
fn compressed_layers_bind_their_state_on_the_device() {
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    for backend in [
        seismic::BackendName::Metal,
        seismic::BackendName::Cuda,
        seismic::BackendName::Cpu,
    ]
    .into_iter()
    .filter(|&backend| crate::test_support::available(&catalog, backend))
    {
        for form in [CompressedForm::FullAndReuse, selected::SMALL_POOL] {
            compressed_layers_bind_their_state_on(backend, form);
        }
    }
}

fn compressed_layers_bind_their_state_on(backend: seismic::BackendName, form: CompressedForm) {
    let (definition, manifest) = selected::compressed(form);
    let (mut domain, mut bindings) = fixture_over(
        definition,
        manifest,
        limits(16, 1, false),
        crate::PlannedMethod::Plain,
        None,
        false,
        platform::DeviceRequest::Backend(backend),
    );
    let source = RequestId(93);
    open(&mut domain, &mut bindings, source);
    // The group counts below are rate 2's; at rate 1 every row is complete,
    // and from 5 rows on the pool of 2 blocks of 2 units excludes some.
    // Five prompt rows: groups 0 and 1 complete, position 4 pending.
    let flight = submit_reserved_target(&mut domain, bindings, vec![feed(source, 0, &[1, 2, 3, 4, 5])]);
    let (pending, bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(5))
        .unwrap();
    // Two rows from 5 complete group 2 (position 5) from the pending row
    // and leave position 6 pending.
    let flight = submit_reserved_target(&mut domain, bindings, vec![feed(source, 5, &[6, 7])]);
    let (pending, bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(2))
        .unwrap();
    assert_eq!(domain.resume_state(source).unwrap().position(), 7);
    // A decode at 7 completes group 3 from the pending row.
    let flight = submit_reserved_target(&mut domain, bindings, vec![feed(source, 7, &[9])]);
    let (pending, _) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert_eq!(domain.resume_state(source).unwrap().position(), 8);
}

/// A two-row pass selects its front row too: its readout projects both
/// rows, so its reservation takes the readout slot of the class that holds
/// two (a slot of the one-row class runs no two-row readout graph).
#[test]
fn a_two_row_pass_projects_its_front_row() {
    let spec = |position| SelectSpec {
        sampling: crate::Sampling::Greedy,
        seed: 0,
        position,
        domain: 0,
        mask: None,
        shaping: crate::Shaping::default(),
        history: None,
    };
    // A chained pass at 10: its exact row, then its front row.
    let paired = Operation::Forward {
        request: RequestId(1),
        kind: WorkKind::Decode,
        front: vec![crate::FrontRow { select: spec(11), kind: crate::FrontKind::Host(crate::GuessKind::Chained) }],
        chain: Some(crate::ChainEntry { position: 10 }),
        tokens: vec![crate::TokenId(7), crate::TokenId(8)],
        position: 10,
        conditioning: None,
        demand: crate::batching::Demand::SELECT | crate::batching::Demand::DEVICE_FEATURES,
        select: vec![spec(10)],
        committed: 1,
        prime: None,
    };
    paired.validate().unwrap();
    assert_eq!((paired.selected_rows(), projected_rows(std::slice::from_ref(&paired))), (2, 2));
}

/// A pass that ran rows ahead in an expert bank's step tells the bank its
/// verdict by that step as its outcome is reconciled, and its discard as
/// its outcome is aborted; a pass of no rows ahead tells it nothing. A load
/// banking no experts reconciles a verdict all the same.
///
/// The domain routes a verdict by the rows a pass runs ahead, whatever they
/// read out, and the controlled fixture plans no readout, while every pass
/// the product runs ahead selects (a front row its guess, a verification
/// every row). So the pass judged here is one of an acceptable row reading
/// nothing out, on a drafting load: only planned draft rows run ahead
/// as acceptable rows.
#[test]
fn a_reconciled_verdict_reaches_the_expert_bank_by_its_step() {
    let request = RequestId(1);
    // A pass at `position` of its exact row and one acceptable row.
    let ahead = |position| Operation::Forward {
        request,
        kind: WorkKind::Decode,
        tokens: vec![crate::TokenId(1), crate::TokenId(2)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let rows = crate::Rows::verify(vec![crate::TokenId(2)]);
    // Its exact row selects 3, rejecting the acceptable row: one row accepted.
    let verdict = crate::AheadVerdict::new(&rows, &[crate::TokenId(3), crate::TokenId(5)]);
    let decided = |verdict: &crate::AheadVerdict| PhysicalDecision { accepted_rows: 1, ahead: verdict.clone() };
    // The next flight runs in a step of its own, whose sequence is returned.
    let stepped = || {
        let step = crate::experts::ExpertStep::unwatched();
        let sequence = step.sequence();
        EXPERT_STEPS.with(|steps| steps.borrow_mut().push_back(Some(step)));
        sequence
    };
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked_drafted(backend, 4, 4);
        open(&mut domain, &mut bindings, request);
        let judged = stepped();
        let flight = submit_reserved_target(&mut domain, bindings, vec![ahead(0)]);
        let (pending, bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, decided(&verdict)).unwrap();
        stepped();
        let flight = submit_reserved_target(&mut domain, bindings, vec![forward(request, 1)]);
        let (pending, bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        let discarded = stepped();
        let flight = submit_reserved_target(&mut domain, bindings, vec![ahead(2)]);
        let (pending, _) = finish_one(&mut domain, flight);
        domain.abort(pending).unwrap();
        let bank = domain.family.bank.as_ref().unwrap();
        assert_eq!(*bank.decided.lock().unwrap(), [(judged, request, verdict.clone())], "{backend:?}");
        assert_eq!(*bank.discarded.lock().unwrap(), [(discarded, request)], "{backend:?}");
        assert_eq!(domain.resume_state(request).unwrap().target.position(), 2, "{backend:?}");
    }
    let (mut domain, mut bindings) = drafted_on(platform::DeviceRequest::Automatic);
    open(&mut domain, &mut bindings, request);
    let flight = submit_reserved_target(&mut domain, bindings, vec![ahead(0)]);
    let (pending, _) = finish_one(&mut domain, flight);
    domain.reconcile(pending, decided(&verdict)).unwrap();
    assert_eq!(domain.resume_state(request).unwrap().target.position(), 1);
}

/// Evicting a request's state or closing it tells the expert bank none of its
/// passes will come (`ElasticBank::closed`), and succeeds all the same on a
/// load that banks no experts.
#[test]
fn evicting_or_closing_a_request_reaches_the_expert_bank() {
    let [evicted, closed] = [RequestId(1), RequestId(2)];
    for backend in bank_backends() {
        let (mut domain, mut bindings) = banked(backend, 4, 4);
        open(&mut domain, &mut bindings, evicted);
        open(&mut domain, &mut bindings, closed);
        domain.release_state(&[evicted]).unwrap();
        domain.close(closed).unwrap();
        let told = domain.family.bank.as_ref().unwrap().closed.lock().unwrap().clone();
        assert_eq!(told, [evicted, closed], "{backend:?}");
    }
    let (mut domain, mut bindings) = fixture(None);
    open(&mut domain, &mut bindings, evicted);
    open(&mut domain, &mut bindings, closed);
    domain.release_state(&[evicted]).unwrap();
    domain.close(closed).unwrap();
}

/// Every reading answered by `MemoryProbe::answer` — including readings taken
/// beside a running chain (`running_pressure`) — emits a `memory read` trace
/// record at `MEMORY_TRACE` carrying the exact generation stored in
/// `answered.generations`.
#[test]
fn memory_probe_answer_emits_memory_read_trace_for_every_answered_generation() {
    use std::sync::{Arc, Mutex};

    struct Capture(Arc<Mutex<Vec<u64>>>);

    struct Visitor {
        message: Option<String>,
        generation: Option<u64>,
    }

    impl tracing::field::Visit for Visitor {
        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            if field.name() == "generation" {
                self.generation = Some(value);
            }
        }
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.message = Some(value.to_owned());
            }
        }
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.message = Some(format!("{value:?}"));
            }
        }
    }

    impl tracing::Subscriber for Capture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == crate::MEMORY_TRACE
        }
        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if event.metadata().target() != crate::MEMORY_TRACE {
                return;
            }
            let mut visitor = Visitor { message: None, generation: None };
            event.record(&mut visitor);
            if visitor.message.as_deref() == Some("memory read") {
                if let Some(generation) = visitor.generation {
                    self.0.lock().unwrap().push(generation);
                }
            }
        }
        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    let (domain, _bindings) = fixture(None);
    let seen = Arc::new(Mutex::new(Vec::new()));
    crate::test_support::with_test_tracing_subscriber(Capture(seen.clone()), || {
        let probe = domain.memory_probe();
        assert!(probe.read(None, false));
        drop(probe.answer(
            &std::collections::BTreeSet::new(),
            crate::memory::ledger::ReliefBoundary::Idle,
            Vec::new,
        ));
    });
    let recorded: Vec<u64> = domain.answered.borrow().generations.iter().map(|(_, g)| *g).collect();
    assert!(!recorded.is_empty());
    let traced = seen.lock().unwrap().clone();
    assert_eq!(traced, recorded, "every answered generation must have a matching memory read record");
}

/// Which operations share a launch has one owner
/// ([`ExecutorDomain::shares_launch`]), the scheduler's grouping and every
/// reservation alike. A chained decode pass (as one parked on memory, which
/// rejoins a later round whatever that round's passes are) never joins an
/// unchained one, nor a chained launch at its rows; a launch that holds
/// either is refused as input before anything is reserved.
#[test]
fn a_chained_pass_shares_a_launch_only_with_chained_passes_within_their_rows() {
    let (domain, _) = fixture(None);
    let pass = |id: u64, chained: bool| Operation::Forward {
        request: RequestId(id),
        kind: WorkKind::Decode,
        tokens: vec![crate::TokenId(1)],
        position: 1,
        conditioning: None,
        demand: if chained {
            crate::batching::Demand::SELECT | crate::batching::Demand::DEVICE_FEATURES
        } else {
            crate::batching::Demand::SELECT | crate::batching::Demand::FEATURES
        },
        select: vec![crate::SelectSpec {
            sampling: crate::Sampling::Greedy,
            seed: 0,
            position: 1,
            domain: 0,
            mask: None,
            shaping: crate::Shaping::default(),
            history: None,
        }],
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: chained.then_some(crate::ChainEntry { position: 1 }),
    };
    assert!(domain.shares_launch(&[pass(1, false)], &pass(2, false)));
    assert!(!domain.shares_launch(&[pass(1, false)], &pass(2, true)));
    assert!(!domain.shares_launch(&[pass(1, true)], &pass(2, false)));
    assert!(!domain.shares_launch(&[pass(1, false)], &pass(1, false)), "one operation a request");
    // Each chained pass enters its one selected row.
    let rows = domain.chained_rows();
    let chained = (0..=rows as u64).map(|id| pass(id, true)).collect::<Vec<_>>();
    for index in 1..rows {
        assert!(domain.shares_launch(&chained[..index], &chained[index]), "pass {index} of {rows}");
    }
    assert!(!domain.shares_launch(&chained[..rows], &chained[rows]), "a chained launch's rows are {rows}");
    for launch in [vec![pass(1, false), pass(2, true)], vec![pass(1, true), pass(2, false)], chained] {
        assert!(matches!(domain.requirements(&launch), Err(DomainError::Input(_))), "{launch:?}");
    }
}

/// Regression test for owner-thread self-deadlock during in-flight memory relief:
/// calling `ExecutorDomain::read_memory(..., ReliefBoundary::InFlight)` (as
/// `observe_memory(None, ...)` does while a flight is active) or
/// `MemoryProbe::running_pressure` under an external shortage MUST NOT invoke a
/// synchronous `Reclaim::Backed` reclaimer (whose real `BankReclaimer::reclaim`
/// blocks in `wait_traffic_quiet()` waiting for active steps to go idle).
/// Instead, logical yields are recorded so `running_pressure` reports the
/// bank's shed bytes and the subsequent idle boundary releases cleanly.
#[test]
fn in_flight_read_memory_and_running_pressure_defer_backed_reclaimer_until_idle() {
    use crate::memory::ledger::{CacheKind, CacheReclaimer, Cached, Reclaim, ReclaimError, ReliefBoundary};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct GuardedReclaimer {
        in_flight: Arc<AtomicBool>,
        calls: Arc<AtomicUsize>,
        piece: std::sync::Mutex<Option<Cached>>,
    }

    impl CacheReclaimer for GuardedReclaimer {
        fn reclaim(
            &self,
            need: u64,
            boundary: crate::memory::ledger::ReliefBoundary,
        ) -> Result<crate::memory::ledger::ReclaimOutcome, ReclaimError> {
            assert_ne!(
                boundary,
                crate::memory::ledger::ReliefBoundary::InFlight,
                "Reclaim::Backed must never run at InFlight boundary"
            );
            assert!(
                !self.in_flight.load(Ordering::Acquire),
                "Reclaim::Backed must never run during in-flight read_memory or running_pressure"
            );
            self.calls.fetch_add(1, Ordering::AcqRel);
            let mut guard = self.piece.lock().unwrap();
            let Some(cached) = guard.as_mut() else {
                return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
            };
            let cut = cached.bytes().min(need);
            if cut == 0 {
                return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
            }
            drop(cached.split(cut, CacheKind::Bank));
            Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(cut))
        }
    }

    // Start the fake bank at its floor (1 slot = 0 fake-bank cache bytes) so
    // our `Reclaim::Backed` entry is the sole `CacheKind::Bank` entry on the
    // device ledger.
    let (domain, _bindings) = banked(seismic::BackendName::Cpu, 4, 1);
    let ledger = domain.resources.ledgers().device().clone();
    let in_flight = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));

    let extra_bank_bytes = (4 * bank_row(&domain)).min(ledger.estimate().free() / 4);
    assert!(extra_bank_bytes > 0, "device ledger must have free room for test bank cache");
    let reclaimer = Arc::new(GuardedReclaimer {
        in_flight: in_flight.clone(),
        calls: calls.clone(),
        piece: std::sync::Mutex::new(None),
    });
    let weak = Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>;
    let backed_piece = ledger
        .cached_with(CacheKind::Bank, extra_bank_bytes, Reclaim::Backed(weak))
        .expect("backed bank cache fits");
    backed_piece.value(crate::memory::ledger::Value::NONE);
    *reclaimer.piece.lock().unwrap() = Some(backed_piece);

    let press = super::fixtures::press(&domain);
    let bank = domain.family.expert_bank().expect("banked fixture has an expert bank");

    // Helper: press other programs so `budget` drops below `committed` by
    // `non_bank_cache + short_by` (`FloorShort`), forcing relief to shed
    // `short_by` bytes from our `Reclaim::Backed` `CacheKind::Bank` entry.
    // `Press::take` holds bytes on top of `StillHost`'s baseline host snapshot
    // (never replacing baseline `others`), so incremental pressure adds to
    // `press.held()`, not `est.others()`.
    let press_into_bank = |short_by: u64| {
        let est = ledger.estimate();
        let non_bank_cache = est.cache().saturating_sub(est.cache_of(CacheKind::Bank));
        let headroom = est.budget().saturating_sub(est.committed());
        let deficit = est.committed().saturating_sub(est.budget());
        let target_over = non_bank_cache + short_by;
        let extra = headroom + target_over.saturating_sub(deficit);
        press.take(press.held().saturating_add(extra));
    };

    // 1. In-flight `read_memory`: shortage yields our `Reclaim::Backed` piece
    //    logically without invoking `reclaim`.
    let shed_1 = (extra_bank_bytes / 4).max(1);
    let piece_before_1 = reclaimer.piece.lock().unwrap().as_ref().unwrap().bytes();
    press_into_bank(shed_1);
    let reading = domain
        .read_memory(false, &std::collections::BTreeSet::new(), ReliefBoundary::InFlight)
        .expect("in-flight read_memory succeeds");
    assert!(matches!(reading, super::MemoryReading::Read(_)));
    assert_eq!(calls.load(Ordering::Acquire), 0, "in-flight read_memory must not call backed reclaimer");
    let piece_after_1 = reclaimer.piece.lock().unwrap().as_ref().unwrap().bytes();
    assert!(
        piece_after_1 < piece_before_1,
        "in-flight read_memory must logically yield the backed piece ({piece_before_1} -> {piece_after_1})"
    );

    // 2. `MemoryProbe::running_pressure` beside an active chain: reports shed
    //    bytes from the backed piece without calling `reclaim`.
    let shed_2 = (extra_bank_bytes / 4).max(1);
    let piece_before_2 = piece_after_1;
    press_into_bank(shed_2);
    let probe = domain.memory_probe();
    let running = probe.running_pressure(bank);
    assert_eq!(calls.load(Ordering::Acquire), 0, "running_pressure must not call backed reclaimer");
    assert!(
        running.is_some_and(|p| p.bytes > 0),
        "running_pressure must report bank cache yielded logically, got {running:?}"
    );
    let piece_after_2 = reclaimer.piece.lock().unwrap().as_ref().unwrap().bytes();
    assert!(
        piece_after_2 < piece_before_2,
        "running_pressure must logically yield the backed piece ({piece_before_2} -> {piece_after_2})"
    );

    // 3. Once the flight ends (Idle boundary), `read_memory(..., ReliefBoundary::Idle)`
    //    invokes the backed reclaimer cleanly and releases synchronously.
    in_flight.store(false, Ordering::Release);
    assert!(piece_after_2 > 0, "backed piece must retain bytes for idle reclaim check");
    press_into_bank(piece_after_2.min(extra_bank_bytes / 4).max(1));
    let idle_reading = domain
        .read_memory(false, &std::collections::BTreeSet::new(), ReliefBoundary::Idle)
        .expect("idle read_memory succeeds");
    assert!(matches!(idle_reading, super::MemoryReading::Read(_)));
    assert!(
        calls.load(Ordering::Acquire) >= 1,
        "idle read_memory must invoke backed reclaimer synchronously"
    );

    press.release();
    reclaimer.piece.lock().unwrap().take();
}

/// Chained prompt chunks whose first chunk enters no drafter rows (`prime.tokens`
/// empty, as in DFlash2 chunk 0) must still admit and reserve their deferred
/// drafter state advances at queue admission (`build_chain`), pinning their
/// slabs across reclaim/shrink before claim, and falling back to unpipelined
/// execution when capacity fits `prime` but falls short of a closing chunk's
/// `front` successor (`successor(1)`).
#[test]
fn chained_primed_chunks_admit_deferred_head_and_survive_reclaim() {
    let primed_chunk = |request: RequestId, position: usize, prime_pos: usize, prime_tokens: Vec<TokenId>, boundary: bool, closing_chain: bool| {
        Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![TokenId(1)],
            position,
            conditioning: None,
            demand: crate::batching::Demand::FEATURES,
            select: Vec::new(),
            committed: 1,
            prime: Some(crate::operation::Priming {
                position: prime_pos,
                tokens: prime_tokens,
                boundary,
                draft_from: position,
            }),
            front: Vec::new(),
            chain: closing_chain.then(|| crate::operation::ChainEntry { position }),
        }
    };

    let make_drafted = || {
        let definition = crate::planning::fixtures::with_mtp_head(tiny_definition());
        let manifest = super::fixtures::tiny_manifest(&definition);
        let method = crate::PlannedMethod::Mtp {
            greedy_proposals: 1,
            sampled_proposals: 1,
            widths: crate::DraftWidths::Adaptive,
        };
        fixture_over(
            definition,
            manifest,
            limits(2, 6, false),
            method,
            None,
            false,
            platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        )
    };

    let (mut domain, mut bindings) = make_drafted();
    measure_load(&mut domain, &mut bindings);

    // 1. Empty chunk-0 prime + chained chunks 1 & 2 + in-flight relief between
    //    chunk 0 and chunk 1: previously panicked at `claim_queued` with
    //    "0 bytes are available" because `head_store` slabs were backed but
    //    never admitted or pinned at queue admission.
    {
        let request = RequestId(96);
        open(&mut domain, &mut bindings, request);
        let c0 = primed_chunk(request, 0, 0, Vec::new(), true, false);
        let c1 = primed_chunk(request, 1, 0, vec![TokenId(1)], true, false);
        let c2 = primed_chunk(request, 2, 1, vec![TokenId(2)], true, false);
        domain.plan_successors(vec![c1.clone(), c2.clone()]);
        let flight0 = submit_reserved_target(&mut domain, bindings, vec![c0]);
        assert_eq!(domain.queue.len(), 2, "both primed chunks must queue with admitted DeferredHead");
        let (pending0, returned) = finish_one(&mut domain, flight0);
        bindings = returned;
        domain.reconcile(pending0, PhysicalDecision::rows(1)).unwrap();

        // Step-boundary memory relief between prediction and claim: pinned
        // DeferredHead slabs must survive intact and remain claimable.
        domain
            .read_memory(false, &std::collections::BTreeSet::new(), crate::memory::ledger::ReliefBoundary::InFlight)
            .unwrap();

        for chunk in [c1, c2] {
            let flight = submit_claimed(&mut domain, bindings, vec![chunk]);
            let (pending, returned) = finish_one(&mut domain, flight);
            bindings = returned;
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        assert_eq!(domain.chain_holder(), None);
        let checkpoint = domain.resume_state(request).unwrap();
        assert_eq!(checkpoint.target.position(), 3);
        assert_eq!(checkpoint.head.as_ref().unwrap().position(), 2);
        {
            let mut unchained = domain.unchained(&mut bindings).unwrap();
            domain.provision_open(&mut unchained).unwrap();
        }
        domain.close(request).unwrap();
    }

    // 2. Closing chunk whose `front` successor (`successor(1)`) requires a
    //    2nd head graph workspace beyond the 1-place floor: `claim_slots`
    //    must refuse BEFORE popping the flight or taking states, and the
    //    subsequent unpipelined path matches an unchained run's state & ledger.
    {
        let run_case = |domain: &mut ExecutorDomain<TestFamily>,
                        mut bindings: StateBindings,
                        request: RequestId,
                        queue_closing: bool|
         -> (StateBindings, usize, usize, u64) {
            open(domain, &mut bindings, request);
            let c0 = primed_chunk(request, 0, 0, Vec::new(), true, false);
            let c1_closing = primed_chunk(request, 1, 0, vec![TokenId(1)], true, true);
            if queue_closing {
                domain.plan_successors(vec![c1_closing.clone()]);
            }
            let flight0 = submit_reserved_target(domain, bindings, vec![c0]);
            let (pending0, mut bindings) = finish_one(domain, flight0);
            domain.reconcile(pending0, PhysicalDecision::rows(1)).unwrap();
            domain
                .read_memory(false, &std::collections::BTreeSet::new(), crate::memory::ledger::ReliefBoundary::InFlight)
                .unwrap();
            // `c1_closing` needs 2 head workspaces (priming + front), whereas
            // the 1-place head graph has only 1, so `claim_slots` must refuse
            // without panicking and leave the chain cleanly concludable.
            assert!(
                domain.claim_slots(std::slice::from_ref(&c1_closing)).is_none(),
                "closing chunk requiring 2 head workspaces must not claim on a 1-slot head graph"
            );
            // Retry unpipelined: `provision` concludes the chain cleanly and
            // grows state slabs (stopping only at `TestFamily`'s absent head
            // weight loader), then target work finishes matching unchained.
            let c1_retry = primed_chunk(request, 1, 0, vec![TokenId(1)], true, false);
            match domain.provision(&mut bindings, std::slice::from_ref(&c1_retry), None) {
                Ok(()) => {}
                Err(DomainError::Input(detail)) if detail == "head component is disabled" => {}
                Err(error) => panic!("provisioning fallback retry failed: {error}"),
            }
            assert!(domain.queue.is_empty() && domain.chain_holder().is_none());
            let flight1 = submit_reserved_target(domain, bindings, vec![prefill(request, 1)]);
            let (pending1, mut bindings) = finish_one(domain, flight1);
            domain.reconcile(pending1, PhysicalDecision::rows(1)).unwrap();
            let checkpoint = domain.resume_state(request).unwrap();
            let (t_pos, h_pos, bytes) = (
                checkpoint.target.position(),
                checkpoint.head.as_ref().unwrap().position(),
                domain.committed_state_bytes(),
            );
            {
                let mut unchained = domain.unchained(&mut bindings).unwrap();
                domain.provision_open(&mut unchained).unwrap();
            }
            domain.close(request).unwrap();
            (bindings, t_pos, h_pos, bytes)
        };
        let (returned, t1, h1, b1) = run_case(&mut domain, bindings, RequestId(97), true);
        let (_returned, t2, h2, b2) = run_case(&mut domain, returned, RequestId(98), false);
        assert_eq!((t1, h1, b1), (t2, h2, b2), "chained fallback retry must match unchained state & ledger");
    }

    // 3. Enabled-head native fixture with actual state-page shortage
    //    (`Error::Capacity` from `HistoryDomain::admission`) where a closing
    //    chunk's `prime` fits the last row of the last free page while its
    //    closing `front` successor (`entry.successor(1)`) hits `Error::Capacity`.
    //    `build_chain` must shorten to the admitted prefix without aborting `c0`,
    //    the admitted prefix executes, and after releasing competing rows,
    //    submitting the very same closing primed operation matches an unchained
    //    reference in target position, head position, and committed state ledger.
    {
        let (directory, _, mut domain, mut bindings) =
            super::fixtures::loaded::drafted_chaining("deferred_head_capacity_shortage", 8, 6);
        domain.bind_component(ReservationLane::Head).unwrap();
        let real_chunk = |request: RequestId,
                          position: usize,
                          prime_pos: usize,
                          prime_tokens: Vec<TokenId>,
                          select_out: bool,
                          closing_chain: bool| {
            Operation::Forward {
                request,
                kind: WorkKind::Prefill,
                tokens: if prime_tokens.is_empty() {
                    vec![TokenId(1)]
                } else {
                    prime_tokens.clone()
                },
                position,
                conditioning: None,
                demand: if select_out && closing_chain {
                    crate::batching::Demand::SELECT | crate::batching::Demand::DEVICE_FEATURES
                } else if select_out {
                    crate::batching::Demand::SELECT | crate::batching::Demand::FEATURES
                } else {
                    crate::batching::Demand::FEATURES
                },
                select: if select_out {
                    vec![crate::SelectSpec {
                        sampling: crate::Sampling::Greedy,
                        seed: 1,
                        position,
                        domain: 0,
                        mask: None,
                        shaping: crate::Shaping::default(),
                        history: None,
                    }]
                } else {
                    Vec::new()
                },
                committed: 1,
                prime: Some(crate::operation::Priming {
                    position: prime_pos,
                    tokens: prime_tokens,
                    boundary: true,
                    draft_from: position,
                }),
                front: Vec::new(),
                chain: closing_chain.then(|| crate::operation::ChainEntry { position }),
            }
        };

        // Drain `head_store` to 0 free pages with competing requests, then release 1 page.
        let mut competing_ids = Vec::new();
        let mut competing_advances = Vec::new();
        for idx in 0..64u64 {
            let cid = RequestId(200 + idx);
            open(&mut domain, &mut bindings, cid);
            let adv = match domain.head_state(cid).unwrap().successor(1) {
                Err(magnitude_state::Error::Unbacked) => {
                    let demands = domain.head_state(cid).unwrap().demands(1);
                    domain
                        .grant_state_growth(&mut bindings, true, &demands, &[], 1)
                        .unwrap();
                    domain.head_state(cid).unwrap().successor(1)
                }
                other => other,
            };
            match adv {
                Ok(advance) => {
                    competing_ids.push(cid);
                    competing_advances.push(advance);
                }
                Err(magnitude_state::Error::Capacity { .. }) => {
                    domain.close(cid).unwrap();
                    break;
                }
                Err(other) => panic!("unexpected head_store error while draining pages: {other}"),
            }
        }
        assert!(
            !competing_advances.is_empty(),
            "expected competing requests to fill head_store to capacity"
        );
        competing_advances.pop();

        let holder = RequestId(100);
        open(&mut domain, &mut bindings, holder);
        let mut page_rows = 1usize;
        for k in 1..=6usize {
            match domain.head_state(holder).unwrap().successor(k) {
                Ok(_probe) => page_rows = k,
                Err(magnitude_state::Error::Capacity { .. }) => break,
                Err(other) => panic!("unexpected probe error: {other}"),
            }
        }
        assert!(
            (1..=6).contains(&page_rows),
            "expected page_rows in 1..=6 for context_limit=8, got {page_rows}"
        );
        // `c0` has empty prime; `prefix` uses `page_rows - 1` rows in the last
        // free page; `closing_with_front` takes the last row for `prime` (1 token)
        // so its `front` (`entry.successor(1)`) crosses into an exhausted page and
        // hits `Error::Capacity`.
        let c0 = real_chunk(holder, 0, 0, Vec::new(), false, false);
        let prefix: Vec<Operation> = (0..page_rows - 1)
            .map(|i| real_chunk(holder, 1 + i, i, vec![TokenId(1 + i as u32)], false, false))
            .collect();
        let closing_with_front = real_chunk(
            holder,
            page_rows,
            page_rows - 1,
            vec![TokenId(100)],
            true,
            true,
        );
        domain.plan_successors(prefix.clone());
        let ReservedResources::Target(reservation0) = domain
            .reserve(&mut bindings, std::slice::from_ref(&c0))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let mut planned = prefix.clone();
        planned.push(closing_with_front);
        domain.plan_successors(planned);
        let flight0 = domain
            .submit_target(bindings, std::slice::from_ref(&c0), reservation0)
            .unwrap_or_else(|failure| panic!("c0 must not abort when closing front hits Error::Capacity: {}", failure.error()));
        assert_eq!(
            domain.queue.len(),
            prefix.len(),
            "Error::Capacity on closing front successor must shorten the chain to admitted prefix"
        );
        // Execute the admitted prefix `[c0, prefix...]`.
        let (pending0, returned) = finish_one(&mut domain, flight0);
        bindings = returned;
        domain.reconcile(pending0, PhysicalDecision::rows(1)).unwrap();
        for chunk in &prefix {
            let reservation = domain.reserve(&mut bindings, std::slice::from_ref(chunk)).unwrap();
            let ReservedResources::Target(claim @ TargetGraphReservation::Claim(_)) =
                reservation.into_resources()
            else {
                panic!("admitted prefix chunk must claim queued step");
            };
            let flight = domain
                .submit_target(bindings, std::slice::from_ref(chunk), claim)
                .unwrap_or_else(|failure| panic!("prefix claim failed: {}", failure.error()));
            let (pending, returned) = finish_one(&mut domain, flight);
            bindings = returned;
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        assert_eq!(domain.chain_holder(), None);
        assert_eq!(domain.target_state(holder).unwrap().position(), page_rows);
        assert_eq!(domain.head_state(holder).unwrap().position(), page_rows - 1);

        // Release competing rows and close competing requests, then submit the
        // closing primed operation (`SELECT | FEATURES` + `prime: Some(...)`)
        // end-to-end on the enabled-head native fixture.
        drop(competing_advances);
        for cid in competing_ids {
            domain.close(cid).unwrap();
        }
        let closing_primed = real_chunk(
            holder,
            page_rows,
            page_rows - 1,
            vec![TokenId(100)],
            true,
            false,
        );
        let flight_close = submit_reserved_target(&mut domain, bindings, vec![closing_primed]);
        let (pending_close, mut bindings) = finish_one(&mut domain, flight_close);
        domain.reconcile(pending_close, PhysicalDecision::rows(1)).unwrap();
        let chained_state = (
            domain.target_state(holder).unwrap().position(),
            domain.head_state(holder).unwrap().position(),
            domain.committed_state_bytes(),
        );
        assert_eq!(chained_state.0, page_rows + 1);
        assert_eq!(chained_state.1, page_rows);
        {
            let mut unchained = domain.unchained(&mut bindings).unwrap();
            domain.provision_open(&mut unchained).unwrap();
        }
        domain.close(holder).unwrap();

        // Unchained reference on the exact same `[c0, prefix..., closing_primed]` operations.
        let reference = RequestId(101);
        open(&mut domain, &mut bindings, reference);
        let ref_c0 = real_chunk(reference, 0, 0, Vec::new(), false, false);
        let ref_prefix: Vec<Operation> = (0..page_rows - 1)
            .map(|i| real_chunk(reference, 1 + i, i, vec![TokenId(1 + i as u32)], false, false))
            .collect();
        let ref_closing = real_chunk(reference, page_rows, page_rows - 1, vec![TokenId(100)], true, false);
        for op in std::iter::once(ref_c0)
            .chain(ref_prefix)
            .chain(std::iter::once(ref_closing))
        {
            let flight = submit_reserved_target(&mut domain, bindings, vec![op]);
            let (pending, returned) = finish_one(&mut domain, flight);
            bindings = returned;
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        let unchained_state = (
            domain.target_state(reference).unwrap().position(),
            domain.head_state(reference).unwrap().position(),
            domain.committed_state_bytes(),
        );
        {
            let mut unchained = domain.unchained(&mut bindings).unwrap();
            domain.provision_open(&mut unchained).unwrap();
        }
        domain.close(reference).unwrap();

        assert_eq!(
            chained_state, unchained_state,
            "shortened chain + identical closing primed retry must match unchained target, head, and state ledger"
        );

        // Re-plan the exact same `closing_chain = true` operation behind an
        // eligible predecessor on the same domain now that competition is
        // released: it must be admitted with its `front` (`deferred_head.front`)
        // and claimable as a queued step.
        let replanned = RequestId(102);
        open(&mut domain, &mut bindings, replanned);
        let rp_c0 = real_chunk(replanned, 0, 0, Vec::new(), false, false);
        let rp_closing = real_chunk(replanned, 1, 0, vec![TokenId(100)], true, true);
        domain.plan_successors(vec![rp_closing.clone()]);
        let rp_flight0 = submit_reserved_target(&mut domain, bindings, vec![rp_c0]);
        assert_eq!(
            domain.queue.len(),
            1,
            "closing_chain=true operation must be admitted with its front once competition is released"
        );
        let (rp_pending0, returned) = finish_one(&mut domain, rp_flight0);
        bindings = returned;
        domain.reconcile(rp_pending0, PhysicalDecision::rows(1)).unwrap();
        let reservation = domain.reserve(&mut bindings, std::slice::from_ref(&rp_closing)).unwrap();
        assert!(
            matches!(reservation.into_resources(), ReservedResources::Target(TargetGraphReservation::Claim(_))),
            "replanned closing_chain=true chunk must claim queued step with its front"
        );
        // Conclude the chain and execute the closing chunk unchained on this
        // non-fronting CPU fixture so state/ledger stay clean on close.
        let rp_close_exec = real_chunk(replanned, 1, 0, vec![TokenId(100)], true, false);
        domain.provision(&mut bindings, std::slice::from_ref(&rp_close_exec), None).unwrap();
        let rp_flight1 = submit_reserved_target(&mut domain, bindings, vec![rp_close_exec]);
        let (rp_pending1, returned) = finish_one(&mut domain, rp_flight1);
        bindings = returned;
        domain.reconcile(rp_pending1, PhysicalDecision::rows(1)).unwrap();
        assert_eq!(domain.chain_holder(), None);
        assert_eq!(domain.target_state(replanned).unwrap().position(), 2);
        assert_eq!(domain.head_state(replanned).unwrap().position(), 1);
        {
            let mut unchained = domain.unchained(&mut bindings).unwrap();
            domain.provision_open(&mut unchained).unwrap();
        }
        domain.close(replanned).unwrap();

        drop(bindings);
        drop(domain);
        let _ = std::fs::remove_dir_all(&directory);
    }
}

/// QA Bugs A & B regression test:
/// When `plan_relief_excluding` / `execute_relief` yields `CacheKind::Prefix`
/// (`Reclaim::Deferred`, inside `PoolClass::HistoryState`), `state.yields` moves
/// bytes from `state_pool.allocated` into `state_pool.releasing` (`shed`).
/// After the prefix is evicted and `settle_state()` moves its slabs to spare
/// (`spare_owed() == 0`), `release_yielded()` MUST still invoke `yield_state()`
/// (because `pool_releasing(PoolClass::HistoryState) > 0`), return any freed blocks,
/// AND reconcile any unreleasable residual (e.g. granules sitting in
/// partially-occupied blocks) back into `state_pool.allocated` so `shed`
/// NEVER leaks across turns and `Estimate::free()` never shrinks monotonically.
/// Also verifies per-entry `releasing_taken` isolation when another entry
/// (such as `CacheKind::GraphSlots`) holds `taken` bytes concurrently.
#[test]
fn prefix_and_pool_state_relief_reconciles_releasing_without_shed_leak() {
    use crate::memory::ledger::{CacheKind, CommittedKind, Frees, PoolClass, Relief, Value};

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 4096;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(512, 1, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        16,
    );
    assert!(
        domain.state_pool().block_bytes() >= domain.state_pool().granule() * 16,
        "test requires multi-granule state pool blocks so a live slab pins a partial block"
    );

    let (prefix_req, live_req) = (RequestId(910), RequestId(911));
    open(&mut domain, &mut bindings, prefix_req);
    for chunk in 0..4 {
        let step = Operation::Forward {
            request: prefix_req,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); 512],
            position: chunk * 512,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let flight = submit_reserved_target(&mut domain, bindings, vec![step]);
        let (pending, next) = finish_one(&mut domain, flight);
        bindings = next;
        domain
            .reconcile(pending, PhysicalDecision { accepted_rows: 512, ahead: crate::AheadVerdict::default() })
            .unwrap();
    }
    let retained_prefix = domain.resume_state(prefix_req).expect("prefix resume state");
    domain.close(prefix_req).unwrap();

    // Pin block 0 with a tiny live request so the prefix's slabs sit inside
    // a partially-occupied block that cannot vacate to the OS.
    domain.install_input(live_req, PreparedModelInput::continuation_only()).unwrap();
    let unchained = domain.unchained(&mut bindings).expect("unchained");
    assert!(domain.open_state(unchained, live_req, None, 3).unwrap().is_empty());
    domain.settle_state();

    let ledger = domain.resources.ledgers().device().clone();
    let prefix_bytes = ledger.estimate().cache_of(CacheKind::Prefix);
    assert!(prefix_bytes > 0, "retained prefix slabs must register as CacheKind::Prefix");
    domain.state_slabs.value_prefix(Value::NONE);

    // Also hold a concurrent `taken` releasing entry (`CacheKind::GraphSlots`)
    // to prove reconciling `PoolClass::HistoryState` preserves other entries' `taken`.
    let gs_bytes = 64 << 10;
    let gs_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, gs_bytes))
        .expect("claim graph slots");
    ledger
        .change(|_| gs_claim.entry().take(&gs_claim.entry().change(), gs_bytes, seismic::memory::Wiring::Pageable))
        .expect("allocate graph slots");
    let gs_reclaimer = crate::memory::ledger::LocalReclaimer::new(|_, _| Ok(crate::memory::ledger::ReclaimOutcome::AtFloor));
    let gs_cache = ledger.change(|_| {
        gs_claim.into_cache(
            CacheKind::GraphSlots,
            crate::memory::ledger::Reclaim::Backed(
                std::sync::Arc::downgrade(&gs_reclaimer) as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
            ),
        )
    });
    let free_before_gs_take = ledger.estimate().free();
    assert_eq!(ledger.pool_releasing(PoolClass::HistoryState), 0);
    assert_eq!(ledger.estimate().releasing(), 0);

    // Plan relief taking `CacheKind::Prefix` logically at `InFlight` (where
    // synchronous `PrefixReclaimer` defers), excluding `CacheKind::Spare` and
    // `CacheKind::GraphSlots`, so `spare_owed()` stays 0 while
    // `pool_releasing(PoolClass::HistoryState)` becomes `prefix_bytes`.
    let plan = ledger
        .plan_relief(
            prefix_bytes,
            Relief::CacheExcluding(&[CacheKind::Spare, CacheKind::GraphSlots]),
            Frees::RequestState,
        )
        .expect("prefix covers relief plan");
    let owed = ledger.change(|keeping| {
        ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::InFlight)
    });
    assert!(owed.yielded > 0);
    assert!(domain.prefix_owed() > 0, "prefix must be owed after relief");
    assert!(
        ledger.pool_releasing(PoolClass::HistoryState) > 0,
        "yielding CacheKind::Prefix must mark PoolClass::HistoryState releasing"
    );

    // Evict the retained prefix and settle slabs (exact `evict_owed_prefixes`
    // sequence): `prefix_owed()` drops to 0 and `spare_owed()` stays 0!
    drop(retained_prefix);
    domain.settle_state();
    assert_eq!(domain.prefix_owed(), 0);
    assert_eq!(
        domain.state_slabs.spare_owed(),
        0,
        "prefix eviction leaves spare_owed() == 0; release_yielded must check pool_releasing(State)"
    );

    // `release_yielded` must still invoke `yield_state()` and reconcile
    // any partial-block residual so `pool_releasing(State) == 0` and
    // `shed == 0`.
    let yielded = domain
        .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
        .unwrap();
    assert!(
        matches!(yielded, super::Yielded::Released { released, .. } if released > 0),
        "release_yielded must shrink evicted prefix slabs even when spare_owed == 0, got {yielded:?}"
    );
    assert_eq!(
        ledger.pool_releasing(PoolClass::HistoryState),
        0,
        "PoolClass::HistoryState releasing must be reconciled to 0 (no shed leak)"
    );
    assert_eq!(ledger.estimate().releasing(), 0, "no leaked releasing bytes");
    assert_eq!(ledger.estimate().shed(), 0, "shed must be 0 after release_yielded");
    assert!(
        ledger.estimate().free() >= free_before_gs_take,
        "Estimate::free() must not shrink across prefix relief ({} < {free_before_gs_take})",
        ledger.estimate().free()
    );

    // Repeated relief attempts across turns must not monotonically drain `free()`.
    let free_stable = ledger.estimate().free();
    for _ in 0..3 {
        let yielded = domain
            .release_yielded(&mut bindings, crate::CompletionWake::new(|| {}))
            .unwrap();
        assert_eq!(yielded, super::Yielded::Nothing);
        assert_eq!(ledger.pool_releasing(PoolClass::HistoryState), 0);
        assert_eq!(ledger.estimate().shed(), 0);
        assert_eq!(ledger.estimate().free(), free_stable);
    }

    // Verify per-entry `releasing_taken` isolation: reconcile `PoolClass::HistoryState`
    // while `gs_cache` holds a concurrent entry without corrupting `shed`.
    let _gs_taker = ledger.change(|keeping| {
        let claiming = keeping.claims();
        let free = ledger.estimate().free();
        let filler = (free > 0).then(|| {
            ledger
                .claim_at(&claiming, None, CommittedKind::Scratch, free)
                .expect("fill free room")
        });
        let taken = ledger.claim_at(&claiming, None, CommittedKind::Scratch, gs_bytes);
        (filler, taken)
    });
    drop(_gs_taker);
    drop(gs_cache);
    assert_eq!(ledger.pool_releasing(PoolClass::HistoryState), 0);
    assert_eq!(ledger.estimate().shed(), 0);
    domain.close(live_req).unwrap();
}

/// Regression for issue #378 (Bug B runtime): on a `Window` history model with
/// a wide `chain_capacity`, when physical memory cannot hold both the full
/// chain's `GroupClass` AND all its unslid tentative `Window` state slabs,
/// `open_group()` must step `places` down so `provision()` succeeds without
/// failing `grant_state_growth` or leaking `CommittedKind::GroupClass`, and
/// the long prompt executes smoothly across bounded chains as the window slides.
#[test]
fn window_domain_long_prompt_steps_down_chain_places_when_tentative_slabs_exceed_room() {
    use crate::memory::ledger::CommittedKind;
    use magnitude_family_contracts::{
        HistoryRows, HistorySource, Operator, RowProducer, TokenDomain,
    };

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 8192;
    for block in &mut definition.decoder.blocks {
        for sublayer in &mut block.sublayers {
            if let Operator::Attention(attn) = &mut sublayer.op {
                for src in &mut attn.history {
                    if let HistorySource {
                        rows: HistoryRows::Own(RowProducer::Projected(projected)),
                        ..
                    } = src
                    {
                        projected.domain = TokenDomain::Window { tokens: 128 };
                    }
                }
            }
        }
    }
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(512, 16, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        1,
    );
    let request = RequestId(902);
    domain
        .install_input(request, PreparedModelInput::continuation_only())
        .unwrap();
    let unchained = domain.unchained(&mut bindings).expect("no chain is under way");
    domain.open_state(unchained, request, None, 8192).unwrap();

    let make_chunk = |position: usize| Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); 512],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 512,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let all_chunks: Vec<_> = (0..16).map(|i| make_chunk(i * 512)).collect();
    domain.plan_successors(all_chunks[1..].to_vec());

    // Measure how much state pool growth 16 chained chunks need vs 2 chunks.
    let full_growth = domain
        .min_chained_state_alloc_bytes(&mut bindings, &all_chunks[..1], 16)
        .unwrap();
    let small_growth = domain
        .min_chained_state_alloc_bytes(&mut bindings, &all_chunks[..1], 2)
        .unwrap();
    assert!(
        full_growth > small_growth,
        "16 chained Window(128) chunks must demand more state pool blocks than 2 chunks ({full_growth} vs {small_growth})"
    );

    // Constrain free ledger room via a temporary Scratch claim so `small_growth`
    // fits (with room for 1-place or small chain) while `full_growth` does not.
    let ledger = domain.resources.ledgers().device().clone();
    let free = ledger.estimate().allocatable();
    let keep_room = small_growth.saturating_add(full_growth.saturating_sub(small_growth) / 4);
    let _pin = (free > keep_room).then(|| {
        ledger.change(|keeping| {
            ledger
                .claim_at(&keeping.claims(), None, CommittedKind::Scratch, free - keep_room)
                .expect("pin memory to bound free room")
        })
    });

    // `provision()` must step `places` down below 16 and succeed cleanly!
    domain.provision(&mut bindings, &all_chunks[..1], None).unwrap();
    let chosen_places = domain.group_places().get();
    assert!(
        chosen_places < 16,
        "open_group must step places down below 16 when tentative Window slabs exceed room (got {chosen_places})"
    );
    domain.close_unchained_group().unwrap();
    assert!(domain.group_class.is_none());
    drop(_pin);
    domain.close(request).unwrap();
}

/// BUG-056 regression test (`domain_tests`):
/// 1. When a drafter head is parked to host RAM via `serving_heap` eviction on
///    a discrete GPU and VRAM holds elastic `CacheKind::Bank` above floor such
///    that `free + Bank >= drafter_bytes`, restoring the parked drafter
///    synchronously reclaims `CacheKind::Bank` and rebinds cleanly.
/// 2. When VRAM shrinks below `drafter_bytes` even with `CacheKind::Bank`
///    included (e.g. a long prompt's KV cache), `provision()` for `Operation::Head`
///    returns `DomainError::Capacity(DeviceMemory)` WITHOUT thrashing
///    `CacheKind::Bank` and leaves the drafter safely parked in host RAM
///    (`head_is_parked() == true`), while plain target-only `Operation::Forward`
///    provisions, runs, and reconciles cleanly with zero error.
/// 3. Once VRAM frees up (long request closes), `bind_component(Head)` restores
///    the parked drafter cleanly from host RAM and drops the host park claim.
#[test]
fn parked_drafter_restore_reclaims_bank_or_preserves_parked_for_target_only_decode() {
    use crate::memory::ledger::{CacheKind, CommittedKind, Frees, Relief};

    let (directory, _definition, mut domain, mut bindings) =
        super::fixtures::loaded::drafted("bug056-parked-drafter-restore");
    let unified_ledgers = domain.resources.ledgers().clone();
    let device_ledger = unified_ledgers.device().clone();
    let (split_ledgers, host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);

    let greedy = |position| crate::SelectSpec {
        sampling: crate::Sampling::Greedy,
        seed: 1,
        position,
        domain: 0,
        mask: None,
        shaping: crate::Shaping::default(),
        history: None,
    };

    let park_via_serving_heap = |domain: &mut ExecutorDomain<NativeFamily>, _bindings: &mut StateBindings| {
        domain.idle_optional();
        let cached = device_ledger.estimate().cache_of(CacheKind::Drafter);
        assert!(cached > 0, "idle drafter must hold CacheKind::Drafter before eviction");
        let plan = device_ledger
            .plan_relief(
                cached,
                Relief::CacheExcluding(&[
                    CacheKind::Spare,
                    CacheKind::GraphSlots,
                    CacheKind::Prefix,
                    CacheKind::Table,
                    CacheKind::Bank,
                    CacheKind::Vision,
                ]),
                Frees::Room,
            )
            .expect("relief plan takes idle drafter");
        let relieved = device_ledger.change(|keeping| {
            device_ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::Idle)
        });
        assert!(relieved.reclaimed > 0, "idle relief synchronously parks idle drafter");
        assert!(domain.head_is_parked(), "evicted drafter must park to host RAM");
        assert!(!domain.head_is_bound(), "parked drafter must be unbound on device");
    };

    // Start bound and measure the drafter's resident device footprint.
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.head_is_bound());
    let own_bytes = domain.head_component.own_bytes().unwrap();
    assert!(own_bytes > 0);

    // 1. Park drafter via `serving_heap` eviction, hold `CacheKind::Bank` above
    //    floor, and leave `free < own_bytes` while `free + Bank >= own_bytes + headroom`.
    //    Restoring the parked drafter must synchronously reclaim `CacheKind::Bank`
    //    and rebind cleanly.
    let _records_pool = device_ledger.pool_block(
        crate::memory::ledger::PoolClass::PRIMARY_RECORDS,
        std::num::NonZeroU64::new(own_bytes).unwrap(),
    );
    domain.set_test_ledgers(split_ledgers.clone());
    park_via_serving_heap(&mut domain, &mut bindings);
    assert_eq!(domain.parked_drafter_bytes(), own_bytes);

    domain.set_test_ledgers(unified_ledgers.clone());
    // Hold enough reclaimable `CacheKind::Bank` above floor to cover restored
    // drafter weights plus binding constants/qualification buffers on both
    // 4 KiB Linux and 16 KiB macOS pages while `free` alone stays below `own_bytes`.
    let bank_bytes = own_bytes * 4;
    let bank_piece = device_ledger
        .cached(CacheKind::Bank, bank_bytes)
        .expect("backed bank cache fits");
    bank_piece.value(crate::memory::ledger::Value::NONE);

    // Helper to pin logical `free` down to `keep` even when macOS's 1 s
    // `host_statistics64` release lag leaves `credited > 0` (`free > allocatable`).
    let pin_free_to = |keep: u64, msg: &str| {
        let mut pins = Vec::new();
        loop {
            let est = device_ledger.estimate();
            let over = est.free().saturating_sub(keep);
            if over == 0 {
                break;
            }
            let chunk = over.min(est.allocatable().max(1));
            let claim = device_ledger.change(|keeping| {
                device_ledger
                    .claim_at(&keeping.claims(), None, CommittedKind::Load, chunk)
                    .expect(msg)
            });
            pins.push(claim);
        }
        pins
    };

    // Pin VRAM so `free` alone is strictly below `own_bytes`, forcing reclaim of `CacheKind::Bank`.
    let keep_free = own_bytes / 2;
    assert!(device_ledger.estimate().free() > keep_free);
    let pin_reclaimable = pin_free_to(keep_free, "pin memory to force bank reclaim on restore");
    assert!(device_ledger.estimate().free() < own_bytes);

    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.head_is_bound(), "parked drafter must restore by reclaiming CacheKind::Bank");
    assert!(!domain.head_is_parked(), "restored drafter leaves parked state");
    assert_eq!(domain.parked_drafter_bytes(), 0);
    assert!(
        device_ledger.estimate().cache_of(CacheKind::Bank) < bank_bytes,
        "restore must reclaim CacheKind::Bank when free < drafter_bytes"
    );
    assert_eq!(host_ledger.estimate().committed(), 0, "restore drops host park claim");
    drop(pin_reclaimable);
    drop(bank_piece);

    // 2. Re-park the drafter, then constrain VRAM so `free + Bank < own_bytes`
    //    (simulating an active long-context prompt whose KV leaves VRAM short
    //    of `drafter_bytes` even at bank floor).
    domain.set_test_ledgers(split_ledgers.clone());
    park_via_serving_heap(&mut domain, &mut bindings);

    domain.set_test_ledgers(unified_ledgers.clone());
    let request = RequestId(956);
    domain
        .install_input(request, PreparedModelInput::continuation_only())
        .unwrap();
    assert!(domain.open_served(&mut bindings, request, None).unwrap().is_empty());

    let small_bank = own_bytes / 4;
    let bank_piece_short = device_ledger
        .cached(CacheKind::Bank, small_bank)
        .expect("small bank cache fits");
    bank_piece_short.value(crate::memory::ledger::Value::NONE);

    let keep_short = own_bytes / 2; // `keep_short + small_bank = 0.75 * own_bytes < own_bytes`
    let pin_short = pin_free_to(keep_short, "pin memory below drafter_bytes");
    let bank_before_provision = device_ledger.estimate().cache_of(CacheKind::Bank);
    assert!(bank_before_provision > 0, "bank cache must remain non-empty before provision");

    // Attempting to provision an optional `Operation::Head` (or primed target
    // forward) must fail with `DeviceMemory` capacity WITHOUT thrashing
    // `CacheKind::Bank`, and must keep the drafter parked in host RAM.
    let primed_forward = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(1), TokenId(2)],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::FEATURES | crate::batching::Demand::SELECT,
        select: vec![greedy(1)],
        committed: 2,
        prime: Some(crate::Priming {
            tokens: vec![TokenId(2)],
            boundary: true,
            position: 0,
            draft_from: 2,
        }),
        front: Vec::new(),
        chain: None,
    };
    let head_err = domain
        .provision(&mut bindings, std::slice::from_ref(&primed_forward), None)
        .expect_err("primed forward must refuse DeviceMemory when free + Bank < drafter_bytes");
    assert!(
        matches!(head_err, DomainError::Capacity(ref c) if c.resource == ResourceKind::DeviceMemory),
        "expected DeviceMemory capacity error, got {head_err:?}"
    );
    assert!(domain.head_is_parked(), "refused restore must keep drafter safely parked in host RAM");
    assert!(!domain.head_is_bound(), "drafter must remain unbound after refused restore");
    assert_eq!(
        device_ledger.estimate().cache_of(CacheKind::Bank),
        bank_before_provision,
        "fast-fail admission must not thrash CacheKind::Bank when free + Bank < drafter_bytes"
    );

    // Target-only plain `Operation::Forward` (graceful fallback) must provision,
    // execute, and reconcile cleanly while the drafter stays parked!
    let plain_forward = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(1), TokenId(2)],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::SELECT,
        select: vec![greedy(1)],
        committed: 2,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.provision(&mut bindings, std::slice::from_ref(&plain_forward), None).unwrap();
    let flight = submit_reserved_target(&mut domain, bindings, vec![plain_forward]);
    let (pending, returned) = finish_one(&mut domain, flight);
    bindings = returned;
    domain.reconcile(pending, PhysicalDecision::rows(2)).unwrap();
    assert_eq!(domain.target_state(request).unwrap().position(), 2);
    assert!(domain.head_is_parked(), "drafter stays parked through target-only step");

    // 3. Request closes and VRAM frees up: parked drafter restores cleanly from host RAM.
    domain.close(request).unwrap();
    drop(pin_short);
    drop(bank_piece_short);
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.head_is_bound(), "drafter must restore cleanly once VRAM frees up");
    assert!(!domain.head_is_parked());
    assert_eq!(host_ledger.estimate().committed(), 0);

    drop(bindings);
    drop(domain);
    let _ = std::fs::remove_dir_all(&directory);
}

/// Regression for BUG-003: restoring a parked drafter head from host RAM during
/// `provision()` (`bind_component(Head)`) — and synchronous ledger reclaim
/// parking an idle drafter head — are one-time component lifecycle transitions,
/// never steady-state per-round host work. Neither may leak into the next
/// launch's `physical_duration()` / `launch_duration()` (`draft_ms` / `verify_ms`
/// / `plain_ms`), while steady-state launches with an already-bound head must
/// continue charging their own request's host turn.
#[test]
fn parked_drafter_restore_and_reclaim_never_charge_into_launch_duration() {
    use crate::domain::serving_heap::{
        DrafterYieldSignal, RUNTIME_YIELD_PLAIN_STREAK, RUNTIME_YIELD_REPROBE_BASE_STEPS,
    };
    use crate::memory::ledger::{CacheKind, Frees, Relief};

    let (directory, _definition, mut domain, mut bindings) =
        super::fixtures::loaded::drafted("bug003-restore-not-charged-to-draft-ms");
    let unified_ledgers = domain.resources.ledgers().clone();
    let device_ledger = unified_ledgers.device().clone();
    let (split_ledgers, _host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);

    let greedy = |position| crate::SelectSpec {
        sampling: crate::Sampling::Greedy,
        seed: 1,
        position,
        domain: 0,
        mask: None,
        shaping: crate::Shaping::default(),
        history: None,
    };

    // 1. Bind head, then runtime-yield it to host RAM via Trigger A (just like
    //    a discrete GPU parking DFlash2 after a low-acceptance request).
    domain.set_test_ledgers(split_ledgers.clone());
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.head_is_bound());
    for _ in 0..RUNTIME_YIELD_PLAIN_STREAK {
        domain.served_round(true);
    }
    let yielded = domain
        .evaluate_drafter_yield(
            &mut bindings,
            Some(DrafterYieldSignal {
                plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
                draft_streak: 0,
                draft_tps: None,
                plain_seconds: None,
            }),
            None,
        )
        .unwrap();
    assert!(yielded, "Trigger A yields resident drafter");
    assert!(domain.head_is_parked(), "yielded drafter parks to host RAM on split ledgers");
    assert!(!domain.head_is_bound());

    // 2. Open the re-probe window at idle (head remains parked until the next
    //    request's first head operation provisions it).
    for _ in 0..RUNTIME_YIELD_REPROBE_BASE_STEPS {
        domain.served_round(true);
    }
    domain.maybe_open_drafter_reprobe_at_idle();
    assert!(!domain.drafter_is_runtime_yielded());
    assert!(domain.head_is_parked(), "head stays parked until reprobe head op provisions");

    // 3. New request runs target prefill (`Operation::Forward`), which finishes
    //    and opens `host_turn` for this request.
    let request = RequestId(957);
    domain
        .install_input(request, PreparedModelInput::continuation_only())
        .unwrap();
    assert!(domain.open_served(&mut bindings, request, None).unwrap().is_empty());
    let prefill = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(1), TokenId(2)],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::SELECT,
        select: vec![greedy(1)],
        committed: 2,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.provision(&mut bindings, std::slice::from_ref(&prefill), None).unwrap();
    let target_flight = submit_reserved_target(&mut domain, bindings, vec![prefill]);
    let (target_pending, returned) = finish_one(&mut domain, target_flight);
    bindings = returned;
    domain.reconcile(target_pending, PhysicalDecision::rows(2)).unwrap();
    assert!(domain.host_turn.is_some(), "finished target flight opens host_turn");

    // 4. Simulate slow work before/during parked drafter restore: `provision()`
    //    restores the parked head from host RAM (`bind_component(Head)`), which
    //    must drop the pre-bind `host_turn` so none of the gap or restore time
    //    is charged into the head flight's `physical_duration()` / `launch_duration()`.
    let gap = std::time::Duration::from_millis(80);
    std::thread::sleep(gap);
    let epoch_before_restore = domain.component_lifecycle_epoch();
    let row_bytes = domain.head_conditioning_bytes();
    let head_op = Operation::Head {
        request,
        phase: crate::HeadPhase::Generation,
        tokens: vec![TokenId(2)],
        conditioning: crate::FeatureRows::new(vec![0u8; row_bytes].into(), 1).unwrap().into(),
        position: 0,
        proposals: vec![greedy(1)],
        form: crate::DraftForm::Chained,
    };
    domain.provision(&mut bindings, std::slice::from_ref(&head_op), None).unwrap();
    assert!(domain.head_is_bound(), "provision restored parked drafter head");
    assert!(!domain.head_is_parked());
    assert!(
        domain.component_lifecycle_epoch() > epoch_before_restore,
        "restoring parked drafter must advance component_lifecycle_epoch"
    );
    assert!(domain.host_turn.is_none(), "bind_component must interrupt open host_turn");

    let reserved = domain.reserve(&mut bindings, std::slice::from_ref(&head_op)).unwrap().into_resources();
    let crate::ReservedResources::Head(workspace, output, advances) = reserved else {
        panic!("head operation reserves head lane");
    };
    let head_flight = domain
        .submit_head(bindings, std::slice::from_ref(&head_op), workspace, output, advances)
        .unwrap_or_else(|failure| panic!("submit_head failed: {}", failure.error()));
    let (mut head_pendings, returned) = domain.finish_head(head_flight).unwrap();
    bindings = returned;
    let head_pending = head_pendings.pop().expect("one head outcome");
    let restored_duration = head_pending.physical_duration();
    assert!(
        restored_duration < gap,
        "restored head launch must not include pre-bind/restore gap ({restored_duration:?} >= {gap:?})"
    );
    if let Some(launch) = head_pending.launch_duration() {
        assert!(
            launch.duration < gap,
            "launch_duration must not include pre-bind/restore gap ({:?} >= {gap:?})",
            launch.duration
        );
    }
    domain.reconcile(head_pending, PhysicalDecision::rows(1)).unwrap();

    // 5. Steady-state check: with the head already bound (`needs_bind == false`),
    //    a genuine request host turn before the next head launch IS still charged.
    let steady_gap = std::time::Duration::from_millis(25);
    std::thread::sleep(steady_gap);
    let head_op_2 = Operation::Head {
        request,
        phase: crate::HeadPhase::Generation,
        tokens: vec![TokenId(3)],
        conditioning: crate::FeatureRows::new(vec![0u8; row_bytes].into(), 1).unwrap().into(),
        position: 1,
        proposals: vec![greedy(2)],
        form: crate::DraftForm::Chained,
    };
    domain.provision(&mut bindings, std::slice::from_ref(&head_op_2), None).unwrap();
    let reserved = domain.reserve(&mut bindings, std::slice::from_ref(&head_op_2)).unwrap().into_resources();
    let crate::ReservedResources::Head(workspace, output, advances) = reserved else {
        panic!("head operation reserves head lane");
    };
    let head_flight_2 = domain
        .submit_head(bindings, std::slice::from_ref(&head_op_2), workspace, output, advances)
        .unwrap_or_else(|failure| panic!("second submit_head failed: {}", failure.error()));
    let (mut head_pendings_2, returned) = domain.finish_head(head_flight_2).unwrap();
    bindings = returned;
    let head_pending_2 = head_pendings_2.pop().expect("second head outcome");
    assert!(
        head_pending_2.physical_duration() >= steady_gap,
        "steady-state bound head launch must still charge its request's host turn ({:?} < {steady_gap:?})",
        head_pending_2.physical_duration()
    );
    domain.reconcile(head_pending_2, PhysicalDecision::rows(1)).unwrap();

    // 6. Synchronous ledger reclaim parking an idle drafter head (without calling
    //    `bind_component` or clearing `host_turn`) must still invalidate any open
    //    `host_turn` via `component_lifecycle_epoch`, so the next launch never
    //    charges park time.
    let epoch_before_reclaim = domain.component_lifecycle_epoch();
    assert!(domain.host_turn.is_some(), "finished head flight opened host_turn");
    std::thread::sleep(gap);
    domain
        .head_component
        .idle(CacheKind::Drafter, &device_ledger.store());
    let cached = device_ledger.estimate().cache_of(CacheKind::Drafter);
    assert!(cached > 0, "idle drafter holds CacheKind::Drafter");
    let plan = device_ledger
        .plan_relief(
            cached,
            Relief::CacheExcluding(&[
                CacheKind::Spare,
                CacheKind::GraphSlots,
                CacheKind::Prefix,
                CacheKind::Table,
                CacheKind::Bank,
                CacheKind::Vision,
            ]),
            Frees::Room,
        )
        .expect("relief plan takes idle drafter");
    let relieved = device_ledger.change(|keeping| {
        device_ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::Idle)
    });
    assert!(relieved.reclaimed > 0, "synchronous reclaim parks idle drafter");
    assert!(domain.head_is_parked());
    assert!(
        domain.host_turn.is_some(),
        "synchronous ledger reclaim does not hold &mut domain to clear host_turn"
    );
    assert!(
        domain.component_lifecycle_epoch() > epoch_before_reclaim,
        "synchronous reclaim parking drafter must advance component_lifecycle_epoch"
    );
    let decode = Operation::Forward {
        request,
        kind: WorkKind::Decode,
        tokens: vec![TokenId(3)],
        position: 2,
        conditioning: None,
        demand: crate::batching::Demand::SELECT,
        select: vec![greedy(2)],
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.provision(&mut bindings, std::slice::from_ref(&decode), None).unwrap();
    let decode_flight = submit_reserved_target(&mut domain, bindings, vec![decode]);
    let (decode_pending, returned) = finish_one(&mut domain, decode_flight);
    bindings = returned;
    assert!(
        decode_pending.physical_duration() < gap,
        "launch after synchronous drafter park must not include park gap ({:?} >= {gap:?})",
        decode_pending.physical_duration()
    );
    domain.reconcile(decode_pending, PhysicalDecision::rows(1)).unwrap();

    domain.close(request).unwrap();
    drop(bindings);
    drop(domain);
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn shares_launch_enforces_target_row_slot_selection_and_logits_bounds() {
    let select = SelectSpec {
        sampling: crate::Sampling::Greedy,
        seed: 0,
        position: 0,
        domain: 0,
        mask: None,
        shaping: crate::Shaping::default(),
        history: None,
    };
    let make_forward = |request: u64, rows: usize, selects: usize, logits: bool| Operation::Forward {
        request: RequestId(request),
        kind: if rows > 1 && selects <= 1 {
            WorkKind::Prefill
        } else {
            WorkKind::Decode
        },
        tokens: vec![TokenId(1); rows],
        position: 0,
        conditioning: None,
        demand: if logits {
            crate::batching::Demand::LOGITS
        } else if selects > 0 {
            crate::batching::Demand::SELECT
        } else {
            crate::batching::Demand::NONE
        },
        select: vec![select.clone(); selects],
        committed: rows,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let test_limits = ResourceLimits {
        max_launch_rows: 4,
        max_prefill_rows: 4,
        max_launch_slots: 3,
        max_selected_rows: 2,
        max_drafting_slots: 2,
        exported_logits_rows: 2,
        ..limits(4, 1, false)
    };
    let (domain, _bindings) = fixture_of(
        tiny_definition(),
        test_limits,
        None,
        false,
        platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
    );

    // Row limit (4): 4 + 1 = 5 rejected; lone 5 rejected.
    assert!(domain.shares_launch(&[], &make_forward(1, 4, 0, false)));
    assert!(!domain.shares_launch(&[], &make_forward(1, 5, 0, false)));
    assert!(!domain.shares_launch(&[make_forward(1, 4, 0, false)], &make_forward(2, 1, 0, false)));
    assert!(domain.shares_launch(&[make_forward(1, 2, 0, false)], &make_forward(2, 2, 0, false)));

    // Slot limit (3): 3 slots admitted, 4th rejected.
    let s1 = make_forward(1, 1, 0, false);
    let s2 = make_forward(2, 1, 0, false);
    let s3 = make_forward(3, 1, 0, false);
    let s4 = make_forward(4, 1, 0, false);
    assert!(domain.shares_launch(&[s1.clone(), s2.clone()], &s3));
    assert!(!domain.shares_launch(&[s1, s2, s3], &s4));

    // Selection limit (2): 2 selected admitted, 3rd rejected.
    let sel1 = make_forward(1, 1, 1, false);
    let sel2 = make_forward(2, 1, 1, false);
    let sel3 = make_forward(3, 1, 1, false);
    assert!(domain.shares_launch(std::slice::from_ref(&sel1), &sel2));
    assert!(!domain.shares_launch(&[sel1, sel2], &sel3));

    // Exported logits limit (2): 2 projected admitted, 3rd rejected.
    let log1 = make_forward(1, 1, 0, true);
    let log2 = make_forward(2, 1, 0, true);
    let log3 = make_forward(3, 1, 0, true);
    assert!(domain.shares_launch(std::slice::from_ref(&log1), &log2));
    assert!(!domain.shares_launch(&[log1, log2], &log3));
}

#[test]
fn shares_launch_enforces_head_launch_class_bounds_for_dspark_mtp_and_injection() {
    let select = SelectSpec {
        sampling: crate::Sampling::Greedy,
        seed: 0,
        position: 0,
        domain: 0,
        mask: None,
        shaping: crate::Shaping::default(),
        history: None,
    };
    let head = |request: u64, tokens: usize, proposals: usize, form: crate::DraftForm| Operation::Head {
        request: RequestId(request),
        phase: crate::HeadPhase::Generation,
        tokens: vec![TokenId(1); tokens],
        conditioning: crate::FeatureRows::new(vec![0u8; tokens * 4].into(), tokens)
            .unwrap()
            .into(),
        position: 1,
        proposals: vec![select.clone(); proposals],
        form,
    };

    // Exact #488 reproduction: banked DSpark with proposals = 5, block_rows(5) = 5, VERIFY_ROWS = 16.
    // slots = 1 (5 <= 16) and slots = 2 (10 <= 16) admitted; 3rd slot (row_class(3) = 4 -> 20 > 16) rejected.
    let dspark_limits = ResourceLimits {
        max_launch_rows: 32,
        max_prefill_rows: 32,
        max_launch_slots: 8,
        max_selected_rows: 16,
        max_drafting_slots: 8,
        ..limits(32, 1, false)
    };
    let (dspark, _bindings) = banked_dspark_fixture(dspark_limits, 5);
    assert!(dspark.draft_has_bank(), "banked DSpark fixture must expose draft_has_bank");
    let d1 = head(1, 1, 5, crate::DraftForm::Block);
    let d2 = head(2, 1, 5, crate::DraftForm::Block);
    let d3 = head(3, 1, 5, crate::DraftForm::Block);
    assert!(dspark.shares_launch(&[], &d1));
    assert!(dspark.shares_launch(std::slice::from_ref(&d1), &d2));
    assert!(
        !dspark.shares_launch(&[d1.clone(), d2.clone()], &d3),
        "banked DSpark must reject 3rd drafting slot (row_class(3)*5 = 20 > VERIFY_ROWS = 16)"
    );
    // Sibling 3: injection-only Operation::Head exceeding max_launch_rows or max_launch_slots.
    let inj1 = head(1, 17, 0, crate::DraftForm::Block);
    let inj2 = head(2, 16, 0, crate::DraftForm::Block);
    assert!(dspark.shares_launch(&[], &inj1));
    assert!(
        !dspark.shares_launch(&[inj1], &inj2),
        "injection-only Head launch exceeding max_launch_rows (33 > 32) must be rejected"
    );
    let eight_inj: Vec<Operation> = (1..=8)
        .map(|id| head(id, 1, 0, crate::DraftForm::Block))
        .collect();
    assert!(dspark.shares_launch(&eight_inj[..7], &eight_inj[7]));
    assert!(
        !dspark.shares_launch(&eight_inj, &head(9, 1, 0, crate::DraftForm::Block)),
        "injection-only Head launch exceeding max_launch_slots (9 > 8) must be rejected"
    );

    // Sibling 1: unbanked wide-block DFlash (block_rows(5) = 6, max_launch_rows = 16).
    // slots = 1 (6 <= 16) and slots = 2 (12 <= 16) admitted; 3rd slot (row_class(3) = 4 -> 24 > 16) rejected.
    let wide_limits = ResourceLimits {
        max_launch_rows: 16,
        max_prefill_rows: 16,
        max_launch_slots: 4,
        max_selected_rows: 8,
        max_drafting_slots: 4,
        ..limits(16, 1, false)
    };
    let (dflash, _bindings) = unbanked_dflash_fixture(wide_limits, 5);
    assert!(!dflash.draft_has_bank());
    assert!(dflash.shares_launch(std::slice::from_ref(&d1), &d2));
    assert!(!dflash.shares_launch(&[d1, d2], &d3));

    // Sibling 2: banked embedded causal MTP head (HeadSublayer banked -> entry_rows capped at VERIFY_ROWS = 16).
    let mtp_limits = ResourceLimits {
        max_launch_rows: 32,
        max_prefill_rows: 32,
        max_launch_slots: 8,
        max_selected_rows: 8,
        max_drafting_slots: 8,
        ..limits(32, 1, false)
    };
    let (mtp, _bindings) = banked_mtp_fixture(mtp_limits, 3);
    assert!(mtp.head_has_bank(), "banked MTP fixture must expose head_has_bank");
    // 4 slots × 4 entry tokens = 16 entry rows (<= VERIFY_ROWS = 16) admitted; adding 5th slot -> 20 entry rows (row_class = 32 > 16) rejected.
    let m1 = head(1, 4, 3, crate::DraftForm::Chained);
    let m2 = head(2, 4, 3, crate::DraftForm::Chained);
    let m3 = head(3, 4, 3, crate::DraftForm::Chained);
    let m4 = head(4, 4, 3, crate::DraftForm::Chained);
    let m5 = head(5, 4, 3, crate::DraftForm::Chained);
    assert!(mtp.shares_launch(&[m1.clone(), m2.clone(), m3.clone()], &m4));
    assert!(
        !mtp.shares_launch(&[m1, m2, m3, m4], &m5),
        "banked MTP drafting launch with entry_rows > VERIFY_ROWS (16) must be rejected"
    );
    // Causal-only (proposals = 0) on the same banked MTP head still admits > VERIFY_ROWS up to max_launch_rows.
    assert!(mtp.shares_launch(
        &[head(1, 16, 0, crate::DraftForm::Chained)],
        &head(2, 16, 0, crate::DraftForm::Chained),
    ));
    assert!(!mtp.shares_launch(
        &[head(1, 16, 0, crate::DraftForm::Chained)],
        &head(2, 17, 0, crate::DraftForm::Chained),
    ));
}

/// Regression (T4 P=1 multi-turn): a continuation opened from an earlier
/// checkpoint has its partial last page blocked by a longer retained checkpoint
/// in `PrefixCache`. When `relocate_store_tails` calls `grant_state_growth`
/// under tight memory, synchronous `CacheKind::Prefix` reclaim evicts that
/// longer checkpoint, unblocking the tail before `OwnedTailRelocation::prepare`.
/// Re-reading `blocked_tails()` after growth skips the now-unnecessary
/// relocation instead of failing with `"only a blocked last page is relocated"`.
#[test]
fn relocate_tails_handles_synchronous_prefix_eviction_during_growth() {
    use crate::memory::ledger::{CacheKind, Value};

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 512;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(128, 2, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        1,
    );
    let history = domain.target_store.sole_history_domain().unwrap();
    let slab_rows = domain.target_store.committed_rows(history).max(1);
    let slabs_per_block = (domain.state_pool().block_bytes() / domain.state_pool().granule().max(1)).max(1) as usize;
    // Fill block 0 (except 1 row off a page boundary) for `mid`, open `turn2`
    // at `mid` while block 1 still has room, then let `turn1` fill block 1 up
    // to `context_limit == 2 * slabs_per_block * slab_rows` for `full` so
    // `free_rows == 0`, `free_granules == 0`, and no surplus block exists
    // beyond `full` (forcing `grant_state_growth` to reclaim `CacheKind::Prefix`).
    let mid_pos = slabs_per_block * slab_rows - 1;
    let full_pos = 2 * slabs_per_block * slab_rows;
    assert_eq!(full_pos, 512);

    let advance_to = |domain: &mut ExecutorDomain<TestFamily>,
                      mut bindings: StateBindings,
                      req: RequestId,
                      mut pos: usize,
                      target: usize|
     -> StateBindings {
        while pos < target {
            let step_rows = (target - pos).min(128);
            let step = Operation::Forward {
                request: req,
                kind: WorkKind::Prefill,
                tokens: vec![crate::TokenId(1); step_rows],
                position: pos,
                conditioning: None,
                demand: crate::batching::Demand::NONE,
                select: Vec::new(),
                committed: step_rows,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let flight = submit_reserved_target(domain, bindings, vec![step]);
            let (pending, next) = finish_one(domain, flight);
            bindings = next;
            domain
                .reconcile(
                    pending,
                    PhysicalDecision {
                        accepted_rows: step_rows,
                        ahead: crate::AheadVerdict::default(),
                    },
                )
                .unwrap();
            pos += step_rows;
        }
        bindings
    };

    let turn1 = RequestId(950);
    open(&mut domain, &mut bindings, turn1);
    bindings = advance_to(&mut domain, bindings, turn1, 0, mid_pos);
    let mid = domain.resume_state(turn1).expect("mid checkpoint");
    // Advance `turn1` by 1 row first so `turn1` takes the remainder of `mid`'s
    // partial last page in place (blocking `turn2`'s tail once `turn2` opens).
    bindings = advance_to(&mut domain, bindings, turn1, mid_pos, mid_pos + 1);

    // Turn 2 resumes at `mid` while block 1 still has room for its opening
    // reservation, then `turn1` fills the rest of block 1 up to `context_limit`
    // without allocating a third physical block.
    let turn2 = RequestId(951);
    domain
        .install_input(turn2, PreparedModelInput::continuation_only())
        .unwrap();
    {
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        assert!(
            domain
                .open_state(unchained, turn2, Some(&mid), mid_pos as u64)
                .unwrap()
                .is_empty()
        );
    }
    drop(mid);

    bindings = advance_to(&mut domain, bindings, turn1, mid_pos + 1, full_pos);
    let full = domain.resume_state(turn1).expect("full checkpoint");
    domain.close(turn1).unwrap();

    // Register `full` as the sole evictable retained prefix.
    let cached = std::rc::Rc::new(std::cell::RefCell::new(Some(full)));
    let evictor_slot = cached.clone();
    domain.register_prefix_evictor(std::rc::Rc::new(move || evictor_slot.borrow_mut().take().is_some()));
    domain.settle_state();

    assert!(
        !domain.target_state(turn2).unwrap().blocked_tails().is_empty(),
        "precondition: Turn 2's partial last page must be blocked by retained `full`"
    );
    assert_eq!(
        domain.target_store.free_rows(history),
        0,
        "precondition: no free pages remain, so relocation growth must allocate a slab"
    );
    assert_eq!(
        domain.state_pool().free_granules(),
        0,
        "precondition: no free pool granules remain, so relocation growth must allocate a physical block"
    );
    let ledger = domain.resources.ledgers().device().clone();
    // Drain any non-prefix caches (e.g. `IdleClass` / `GraphSlots` left warm
    // by Turn 1's prefills) so `CacheKind::Prefix` is the sole reclaimable
    // cache when `grant_state_growth` runs under zero allocatable room.
    ledger.reclaim_kinds(
        u64::MAX,
        crate::memory::ledger::ReliefBoundary::Idle,
        |kind| kind != CacheKind::Prefix,
    );
    assert!(
        ledger.estimate().cache_of(CacheKind::Prefix) > 0,
        "precondition: `full`'s slabs must register as CacheKind::Prefix"
    );
    assert_eq!(
        ledger.estimate().cache(),
        ledger.estimate().cache_of(CacheKind::Prefix),
        "precondition: CacheKind::Prefix must be the sole reclaimable cache"
    );
    domain.state_slabs.value_prefix(Value::NONE);

    // Tighten physical budget to `allocated` (`allocatable == 0`), matching
    // tight 12 GB VRAM so `grant_state_growth` inside `relocate_tails` must
    // synchronously reclaim `CacheKind::Prefix` (evicting `full`).
    let alloc = ledger.estimate().allocated();
    let total = ledger.estimate().budget().max(alloc);
    let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ledger.read(
        ledger.sampled(at),
        crate::memory::supply::Reading::device(total, 0, NO_LAG),
    );
    assert_eq!(
        ledger.estimate().allocatable(),
        0,
        "precondition: physical allocatable room must be zero"
    );

    let next_step = vec![forward(turn2, mid_pos)];
    domain
        .provision(&mut bindings, &next_step, None)
        .expect("provision must succeed when synchronous prefix eviction unblocks the tail");
    assert!(
        cached.borrow().is_none(),
        "synchronous prefix reclaim should have evicted `full`"
    );
    assert!(
        domain.target_state(turn2).unwrap().blocked_tails().is_empty(),
        "Turn 2's tail must be unblocked after provision"
    );
    let flight = submit_reserved_target(&mut domain, bindings, next_step);
    let (pending, _bindings) = finish_one(&mut domain, flight);
    domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
    assert_eq!(domain.resume_state(turn2).unwrap().target.position(), mid_pos + 1);
}

/// Companion regression: when `full` sits inside a multi-granule state pool
/// block pinned by `turn2`, synchronous `CacheKind::Prefix` reclaim evicts
/// `full` (unblocking `turn2`'s partial last page and freeing in-slab pages)
/// without returning a whole block to the OS. `relocate_store_tails` must
/// recognize the tail is now unblocked instead of failing with `Capacity`.
#[test]
fn relocate_tails_succeeds_when_prefix_eviction_unblocks_inside_pinned_block() {
    use crate::memory::ledger::{CacheKind, Value};

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 1024;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(256, 2, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        4,
    );
    let history = domain.target_store.sole_history_domain().unwrap();
    let slab_rows = domain.target_store.committed_rows(history).max(1);
    let slabs_per_block = (domain.state_pool().block_bytes() / domain.state_pool().granule().max(1)).max(1) as usize;
    assert!(
        slabs_per_block >= 4,
        "precondition: multi-granule state pool block required"
    );
    // `mid` pins slab 0 of block 0 at row 1 (off a page boundary); `turn2`
    // opens at `mid` while block 0 still has room, then `turn1` fills every
    // remaining slab of block 0 up to `context_limit == slabs_per_block * slab_rows`
    // so `free_rows == 0`, `free_granules == 0`, and zero surplus block 1 exists,
    // while evicting `full` cannot vacate block 0.
    let mid_pos = 1usize;
    let full_pos = slabs_per_block * slab_rows;
    assert_eq!(full_pos, 1024);

    let advance_to = |domain: &mut ExecutorDomain<TestFamily>,
                      mut bindings: StateBindings,
                      req: RequestId,
                      mut pos: usize,
                      target: usize|
     -> StateBindings {
        while pos < target {
            let step_rows = (target - pos).min(256);
            let step = Operation::Forward {
                request: req,
                kind: WorkKind::Prefill,
                tokens: vec![crate::TokenId(1); step_rows],
                position: pos,
                conditioning: None,
                demand: crate::batching::Demand::NONE,
                select: Vec::new(),
                committed: step_rows,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let flight = submit_reserved_target(domain, bindings, vec![step]);
            let (pending, next) = finish_one(domain, flight);
            bindings = next;
            domain
                .reconcile(
                    pending,
                    PhysicalDecision {
                        accepted_rows: step_rows,
                        ahead: crate::AheadVerdict::default(),
                    },
                )
                .unwrap();
            pos += step_rows;
        }
        bindings
    };

    let turn1 = RequestId(952);
    open(&mut domain, &mut bindings, turn1);
    bindings = advance_to(&mut domain, bindings, turn1, 0, mid_pos);
    let mid = domain.resume_state(turn1).expect("mid checkpoint");
    // Advance `turn1` by 1 row first so `turn1` takes the remainder of `mid`'s
    // partial last page in place (blocking `turn2`'s tail once `turn2` opens).
    bindings = advance_to(&mut domain, bindings, turn1, mid_pos, mid_pos + 1);

    let turn2 = RequestId(953);
    let page_rows = domain.target_store.history_page_rows(history);
    domain
        .install_input(turn2, PreparedModelInput::continuation_only())
        .unwrap();
    {
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        assert!(
            domain
                .open_state(unchained, turn2, Some(&mid), page_rows as u64)
                .unwrap()
                .is_empty()
        );
    }
    drop(mid);

    bindings = advance_to(&mut domain, bindings, turn1, mid_pos + 1, full_pos);
    let full = domain.resume_state(turn1).expect("full checkpoint");
    domain.close(turn1).unwrap();

    let cached = std::rc::Rc::new(std::cell::RefCell::new(Some(full)));
    let evictor_slot = cached.clone();
    domain.register_prefix_evictor(std::rc::Rc::new(move || evictor_slot.borrow_mut().take().is_some()));
    domain.settle_state();

    assert!(!domain.target_state(turn2).unwrap().blocked_tails().is_empty());
    assert_eq!(domain.target_store.free_rows(history), 0);
    assert_eq!(domain.state_pool().free_granules(), 0);
    let ledger = domain.resources.ledgers().device().clone();
    ledger.reclaim_kinds(
        u64::MAX,
        crate::memory::ledger::ReliefBoundary::Idle,
        |kind| kind != CacheKind::Prefix,
    );
    assert!(ledger.estimate().cache_of(CacheKind::Prefix) > 0);
    assert_eq!(ledger.estimate().cache(), ledger.estimate().cache_of(CacheKind::Prefix));
    domain.state_slabs.value_prefix(Value::NONE);

    // Tighten budget to `held_now` (`free == 0`), matching realistic tight
    // VRAM where committed + prefix fills the budget: `pool_shortfall` is at
    // most `CacheKind::Prefix` (3 granules), so `try_admit` invokes
    // `make_prefix_reclaimer`, evicting `full` inside pinned block 0.
    let est = ledger.estimate();
    let held_now = est.budget().saturating_sub(est.free());
    let supply_free = held_now.saturating_sub(est.allocated());
    let total = est.budget().max(held_now);
    let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ledger.read(
        ledger.sampled(at),
        crate::memory::supply::Reading::device(total, supply_free, NO_LAG),
    );
    assert_eq!(ledger.estimate().free(), 0);

    let next_step = vec![forward(turn2, mid_pos)];
    domain
        .provision(&mut bindings, &next_step, None)
        .expect("provision must succeed once prefix eviction unblocks turn2 inside block 0");
    assert!(cached.borrow().is_none());
    assert!(domain.target_state(turn2).unwrap().blocked_tails().is_empty());
    let flight = submit_reserved_target(&mut domain, bindings, next_step);
    let (pending, _bindings) = finish_one(&mut domain, flight);
    domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
    assert_eq!(domain.resume_state(turn2).unwrap().target.position(), mid_pos + 1);
}

/// Sibling regression in `grant_state_growth`: when a fresh request needs a
/// slab under zero allocatable room and synchronous `CacheKind::Prefix` reclaim
/// evicts a retained prefix inside a pinned multi-granule block (freeing pages
/// inside the existing block without returning a whole block to the OS),
/// `grant_state_growth` must re-evaluate `store_growth_alloc_bytes` after
/// `reserve` fails and satisfy the demand from the freed in-block slabs.
#[test]
fn grant_state_growth_reuses_slabs_freed_by_prefix_eviction_inside_pinned_block() {
    use crate::memory::ledger::{CacheKind, Value};

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 1024;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(256, 2, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        4,
    );
    let history = domain.target_store.sole_history_domain().unwrap();
    let slab_rows = domain.target_store.committed_rows(history).max(1);
    let slabs_per_block = (domain.state_pool().block_bytes() / domain.state_pool().granule().max(1)).max(1) as usize;
    assert!(slabs_per_block >= 4);

    // Advance `turn1` to an aligned page boundary inside slab 0, open `turn2`
    // there while block 0 still has room, then let `turn1` fill every slab of
    // block 0 up to `context_limit == slabs_per_block * slab_rows` so `turn2`
    // pins slab 0 while `full` holds slabs `1..slabs_per_block` as
    // `CacheKind::Prefix` with zero surplus block 1 allocated.
    let page_rows = domain.target_store.history_page_rows(history);
    let full_pos = slabs_per_block * slab_rows;
    assert_eq!(full_pos, 1024);
    let advance_to = |domain: &mut ExecutorDomain<TestFamily>,
                      mut bindings: StateBindings,
                      req: RequestId,
                      mut pos: usize,
                      target: usize|
     -> StateBindings {
        while pos < target {
            let step_rows = (target - pos).min(256);
            let step = Operation::Forward {
                request: req,
                kind: WorkKind::Prefill,
                tokens: vec![crate::TokenId(1); step_rows],
                position: pos,
                conditioning: None,
                demand: crate::batching::Demand::NONE,
                select: Vec::new(),
                committed: step_rows,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let flight = submit_reserved_target(domain, bindings, vec![step]);
            let (pending, next) = finish_one(domain, flight);
            bindings = next;
            domain
                .reconcile(
                    pending,
                    PhysicalDecision {
                        accepted_rows: step_rows,
                        ahead: crate::AheadVerdict::default(),
                    },
                )
                .unwrap();
            pos += step_rows;
        }
        bindings
    };

    let turn1 = RequestId(954);
    open(&mut domain, &mut bindings, turn1);
    bindings = advance_to(&mut domain, bindings, turn1, 0, page_rows);
    let at_page = domain.resume_state(turn1).expect("page-aligned checkpoint");

    let turn2 = RequestId(955);
    domain
        .install_input(turn2, PreparedModelInput::continuation_only())
        .unwrap();
    {
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        assert!(
            domain
                .open_state_at(unchained, turn2, Some((&at_page, page_rows)), page_rows as u64)
                .unwrap()
                .is_empty()
        );
    }
    drop(at_page);

    bindings = advance_to(&mut domain, bindings, turn1, page_rows, full_pos);
    let full = domain.resume_state(turn1).expect("full checkpoint");
    domain.close(turn1).unwrap();

    let cached = std::rc::Rc::new(std::cell::RefCell::new(Some(full)));
    let evictor_slot = cached.clone();
    domain.register_prefix_evictor(std::rc::Rc::new(move || evictor_slot.borrow_mut().take().is_some()));
    domain.settle_state();

    assert!(
        domain.target_state(turn2).unwrap().blocked_tails().is_empty(),
        "precondition: aligned boundary has no blocked tail"
    );
    assert_eq!(domain.target_store.free_rows(history), 0);
    assert_eq!(domain.state_pool().free_granules(), 0);
    let ledger = domain.resources.ledgers().device().clone();
    ledger.reclaim_kinds(
        u64::MAX,
        crate::memory::ledger::ReliefBoundary::Idle,
        |kind| kind != CacheKind::Prefix,
    );
    assert!(ledger.estimate().cache_of(CacheKind::Prefix) > 0);
    assert_eq!(ledger.estimate().cache(), ledger.estimate().cache_of(CacheKind::Prefix));
    domain.state_slabs.value_prefix(Value::NONE);

    let est = ledger.estimate();
    let held_now = est.budget().saturating_sub(est.free());
    let supply_free = held_now.saturating_sub(est.allocated());
    let total = est.budget().max(held_now);
    let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ledger.read(
        ledger.sampled(at),
        crate::memory::supply::Reading::device(total, supply_free, NO_LAG),
    );
    assert_eq!(ledger.estimate().free(), 0);

    let demand = [RowDemand {
        domain: history,
        rows: page_rows,
    }];
    domain
        .grant_state_growth(&mut bindings, false, &demand, &[], 0)
        .expect("grant_state_growth must succeed using pages freed inside pinned block 0");
    assert!(cached.borrow().is_none());
    assert!(domain.target_store.free_rows(history) >= demand[0].rows);
}

/// Regression (#556): when a finished long-context turn retains prefix slabs
/// beyond `RequestSlot` while `bank_free == 0` (tight VRAM), `StateSlabs::settle`
/// must STILL register those already-allocated pool slabs as `CacheKind::Prefix`
/// (with `make_prefix_reclaimer`) instead of stranding them in `Holding::Pool`
/// as un-reclaimable `dev_spare_cache`, AND a mandatory 1-place `open_group`
/// (`claim_group_class`, `places == min_places == 1`) must synchronously reclaim
/// `CacheKind::Prefix` (and spend guarantee room if needed) instead of refusing
/// with `claim_group_class ledger admission refused`.
#[test]
fn settle_under_zero_bank_free_registers_prefix_and_mandatory_open_group_reclaims_it() {
    use crate::memory::ledger::{CacheKind, Value};

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 65536;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(512, 2, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        1,
    );
    let history = domain.target_store.sole_history_domain().unwrap();
    let slab_rows = domain.target_store.committed_rows(history).max(1);
    let target_rows = slab_rows * 6;

    // 1. Run Turn 1 across multiple state slabs so `backed > RequestSlot`, then
    //    retain a prefix checkpoint and close Turn 1 under `bank_free == 0`.
    let turn1 = RequestId(960);
    open(&mut domain, &mut bindings, turn1);
    let mut pos = 0usize;
    while pos < target_rows {
        let step_rows = (target_rows - pos).min(512);
        let step = Operation::Forward {
            request: turn1,
            kind: WorkKind::Prefill,
            tokens: vec![crate::TokenId(1); step_rows],
            position: pos,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            committed: step_rows,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let flight = submit_reserved_target(&mut domain, bindings, vec![step]);
        let (pending, next) = finish_one(&mut domain, flight);
        bindings = next;
        domain
            .reconcile(
                pending,
                PhysicalDecision {
                    accepted_rows: step_rows,
                    ahead: crate::AheadVerdict::default(),
                },
            )
            .unwrap();
        pos += step_rows;
    }
    let retained = domain.resume_state(turn1).expect("retained checkpoint");
    let cached = std::rc::Rc::new(std::cell::RefCell::new(Some(retained)));
    let evictor_slot = cached.clone();
    domain.register_prefix_evictor(std::rc::Rc::new(move || evictor_slot.borrow_mut().take().is_some()));

    // Tighten budget BEFORE closing Turn 1 so `bank_free() == 0` when
    // `domain.close(turn1)` runs `StateSlabs::settle` (matching a tight 24 GiB
    // GPU with a discrete cache reserve band).
    let ledger = domain.resources.ledgers().device().clone();
    let reserve = 128 * 1024 * 1024;
    let est_before = ledger.estimate();
    let budget_tight = est_before.allocated().saturating_add(reserve / 2);
    let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ledger.read(
        ledger.sampled(at),
        crate::memory::supply::Reading::device(budget_tight, budget_tight.saturating_sub(est_before.allocated()), NO_LAG)
            .with_cache_reserve(reserve)
            .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::Fixed),
    );
    assert_eq!(ledger.estimate().bank_free(), 0, "precondition: bank_free must be 0");

    // Close Turn 1 and detach any warm IdleClass, then drain genuine unreferenced
    // spare slabs so only retained prefix slabs remain in VRAM.
    domain.close(turn1).unwrap();
    domain.release_idle_class_now().unwrap();
    domain.settle_state();
    ledger.reclaim_kinds(
        u64::MAX,
        crate::memory::ledger::ReliefBoundary::Idle,
        |kind| kind == CacheKind::Spare,
    );
    domain.settle_state();

    let after_close = ledger.estimate();
    assert!(
        after_close.cache_of(CacheKind::Prefix) > 0,
        "StateSlabs::settle under bank_free==0 must register retained prefix slabs as CacheKind::Prefix (got prefix={}, spare={})",
        after_close.cache_of(CacheKind::Prefix),
        after_close.cache_of(CacheKind::Spare),
    );
    assert_eq!(
        after_close.cache_of(CacheKind::Spare),
        0,
        "retained prefix slabs must not strand in Holding::Pool as un-reclaimable dev_spare_cache"
    );
    domain.state_slabs.value_prefix(Value::NONE);

    // Configure a mandatory 1-place elastic prefill arena matching a production
    // model's prompt-group requirement (`on_device > 0` for `places = 1`).
    let prefix_before = after_close.cache_of(CacheKind::Prefix);
    domain.with_family_mut(|f| f.prefill_arena_bytes = prefix_before);

    // 2. Open Turn 2 and require a mandatory 1-place prefill group (`512` rows >
    //    `VERIFY_ROWS`) while uncached `free()` is strictly smaller than the
    //    group's device demand (so ONLY reclaiming `CacheKind::Prefix` lets
    //    `claim_group_class` succeed).
    //    Restore non-reserve headroom while opening Turn 2's initial state slab
    //    so proactive discrete-reserve admission reclaim (`#413`) does not
    //    evict Turn 1's retained `CacheKind::Prefix` before `open_group` runs;
    //    the reading below then tightens `free() < on_device <= free() + prefix`.
    let at_open = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let open_alloc = ledger.estimate().allocated();
    let open_budget = open_alloc.saturating_add(reserve * 2);
    ledger.read(
        ledger.sampled(at_open),
        crate::memory::supply::Reading::device(open_budget, open_budget.saturating_sub(open_alloc), NO_LAG),
    );
    let turn2 = RequestId(961);
    domain
        .install_input(turn2, PreparedModelInput::continuation_only())
        .unwrap();
    {
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        assert!(domain.open_state(unchained, turn2, None, 1).unwrap().is_empty());
    }
    let prefill_op = Operation::Forward {
        request: turn2,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(2); 512],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 512,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let device = domain.domain.device().clone();
    let demand = super::state::class_demand(
        &domain.execution,
        &domain.resources,
        &*domain.family,
        &device,
        1,
        Some(512),
    )
    .unwrap();
    let (on_device, _) = domain.resources.ledgers().placed(&device, demand);
    let est = ledger.estimate();
    let prefix_before = est.cache_of(CacheKind::Prefix);
    assert!(on_device > 0 && prefix_before > 0);

    // Set budget so `free < on_device` while `free + prefix_before >= on_device`.
    let held_now = est.budget().saturating_sub(est.free());
    let base = held_now.max(est.allocated());
    let target_budget = base
        .saturating_sub(prefix_before)
        .saturating_add(on_device)
        .saturating_add(64 * 1024);
    let supply_free = target_budget.saturating_sub(est.allocated());
    let at2 = std::time::Instant::now() + std::time::Duration::from_secs(20);
    ledger.read(
        ledger.sampled(at2),
        crate::memory::supply::Reading::device(target_budget.max(est.allocated()), supply_free, NO_LAG),
    );
    assert!(
        ledger.estimate().free() < on_device,
        "precondition: uncached free ({}) must be below 1-place on_device ({on_device})",
        ledger.estimate().free()
    );

    domain
        .open_group(&mut bindings, &[prefill_op])
        .expect("mandatory 1-place open_group must synchronously reclaim CacheKind::Prefix");
    assert!(
        cached.borrow().is_none(),
        "mandatory 1-place open_group must invoke prefix_evictor to reclaim CacheKind::Prefix"
    );
    assert!(
        domain.group_class.is_some(),
        "open_group must succeed and hold active group_class after prefix reclaim"
    );
    domain.close(turn2).unwrap();
}

/// Issue #556 (Root Cause #6 + undersized `IdleClass` upgrade):
/// 1. `fitting_prefill_rows(2048)` keeps full `2048` when device room suffices,
///    steps down to the largest sealed row bucket (`1024`, `512`, ...) that
///    fits when room is tight, and floors at `VERIFY_ROWS` (`16`, 0 arena)
///    when room is smaller than the smallest prefill bucket.
/// 2. `smaller_prefill_rows` returns a strictly smaller bucket on a mandatory
///    1-place prefill capacity refusal and `None` at `<= VERIFY_ROWS`.
/// 3. Upgrading a warm undersized `IdleClass` (e.g. `64`-row arena) to a
///    larger bucket (`512`-row arena) releases the old `IdleClass` BEFORE
///    claiming the new arena so `free + old_arena >= new_arena` succeeds even
///    when `free < new_arena`.
#[test]
fn fitting_prefill_rows_steps_down_to_sealed_bucket_and_upgrades_idle_arena_without_doubling() {
    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 2048;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(2048, 1, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        1,
    );
    let per_row: u64 = 256 * 1024; // 256 KiB/row -> 2048=512 MiB, 1024=256 MiB, 512=128 MiB, 64=16 MiB, 32=8 MiB
    domain.with_family_mut(|f| f.prefill_arena_bytes_per_row = per_row);

    let ledger = domain.resources.ledgers().device().clone();
    let set_free = |target_free: u64, tick: u64| {
        let est = ledger.estimate();
        let held_now = est.budget().saturating_sub(est.free());
        let base = held_now.max(est.allocated());
        let budget = base.saturating_add(target_free);
        let supply_free = budget.saturating_sub(est.allocated());
        let at = std::time::Instant::now() + std::time::Duration::from_secs(tick);
        ledger.read(
            ledger.sampled(at),
            crate::memory::supply::Reading::device(budget, supply_free, NO_LAG),
        );
    };

    // 1. Plenty of room (> 512 MiB): preserves full 2048 rows (zero regression).
    set_free(600 * 1024 * 1024, 10);
    assert_eq!(domain.fitting_prefill_rows(2048), 2048);

    // 2. Tight room (350 MiB < 512 MiB for 2048, >= 256 MiB for 1024): steps to 1024.
    set_free(350 * 1024 * 1024, 20);
    assert_eq!(domain.fitting_prefill_rows(2048), 1024);

    // 3. Very tight room (140 MiB): steps to 512 (128 MiB).
    set_free(140 * 1024 * 1024, 30);
    assert_eq!(domain.fitting_prefill_rows(2048), 512);

    // 4. Razor-tight room (4 MiB < 8 MiB for 32): steps to VERIFY_ROWS (16, 0 arena).
    set_free(4 * 1024 * 1024, 40);
    assert_eq!(
        domain.fitting_prefill_rows(2048),
        magnitude_kernels::constants::VERIFY_ROWS as usize
    );

    // 5. Reactive `smaller_prefill_rows` on a refused 1024-row prefill op.
    let req = RequestId(970);
    let make_op = |rows: usize| Operation::Forward {
        request: req,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); rows],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: rows,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    set_free(140 * 1024 * 1024, 50);
    assert_eq!(
        domain.smaller_prefill_rows(&[make_op(1024)], 140 * 1024 * 1024),
        Some(512)
    );
    assert_eq!(
        domain.smaller_prefill_rows(
            &[make_op(magnitude_kernels::constants::VERIFY_ROWS as usize)],
            4 * 1024 * 1024,
        ),
        None
    );

    // 6. Undersized warm `IdleClass` upgrade without `old + new` VRAM doubling:
    //    open 64-row arena (16 MiB), close into `IdleClass`, tighten budget so
    //    `free < 128 MiB` while `free + 16 MiB >= 128 MiB`, then open 512-row
    //    arena (128 MiB) -> must release warm 16 MiB `IdleClass` first and succeed.
    domain
        .install_input(req, PreparedModelInput::continuation_only())
        .unwrap();
    {
        let unchained = domain.unchained(&mut bindings).expect("unchained");
        assert!(domain.open_state(unchained, req, None, 64).unwrap().is_empty());
    }
    set_free(200 * 1024 * 1024, 60);
    domain.open_group(&mut bindings, &[make_op(64)]).unwrap();
    domain.close_group().unwrap();
    assert_eq!(domain.idle_class.held_arena_bytes(), 64 * per_row);

    // Hold a 16 MiB fake allocation on the ledger? No — `IdleClass` holds a
    // `CacheKind::GraphSlots` claim for 16 MiB (its `fit_allocated` is 0 on
    // `TestFamily` because `TestFamily::hold_group` allocates no real tensor,
    // so verify `idle_class` is released when upgrading from 64 -> 512).
    set_free(128 * 1024 * 1024 + 64 * 1024, 70);
    domain.open_group(&mut bindings, &[make_op(512)]).unwrap();
    assert_eq!(
        domain.group_class.as_ref().expect("upgraded group_class").arena_bytes,
        512 * per_row
    );
    assert_eq!(
        domain.idle_class.held_places(),
        None,
        "undersized warm IdleClass must be released before upgrading arena"
    );
    domain.close(req).unwrap();
}

/// Issue #568 Pillar 3 (Runtime `max_allocation_bytes` governance):
/// `ExecutorDomain::fitting_prefill_rows_for_room` must enforce
/// `arena <= device.info().limits().max_allocation.bytes()` even when total
/// `device_room` is unlimited, stepping down to the largest bucket whose arena
/// fits a single allocation (and flooring at `VERIFY_ROWS` when even 32 rows
/// would exceed `max_allocation_bytes`).
#[test]
fn fitting_prefill_rows_enforces_max_allocation_bytes_even_with_unlimited_room() {
    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 2048;
    let (mut domain, _bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(2048, 1, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        1,
    );
    let max_alloc = domain.domain.device().info().limits().max_allocation.bytes();
    assert!(max_alloc < u64::MAX, "CPU max_allocation must be finite ({max_alloc})");

    // 512 * per_row <= max_alloc < 576 * per_row (next row_class above 512).
    let per_row_512 = max_alloc / 550;
    assert!(512u64.saturating_mul(per_row_512) <= max_alloc);
    assert!(576u64.saturating_mul(per_row_512) > max_alloc);
    domain.with_family_mut(|f| f.prefill_arena_bytes_per_row = per_row_512);
    assert_eq!(
        domain.fitting_prefill_rows_for_room(2048, u64::MAX, true),
        512,
        "unlimited device_room must still step down to 512 when larger buckets exceed max_allocation"
    );

    // Even 32 rows exceeds max_alloc -> floors at VERIFY_ROWS (16, 0 arena).
    let per_row_huge = max_alloc / 10;
    assert!(32u64.saturating_mul(per_row_huge) > max_alloc);
    domain.with_family_mut(|f| f.prefill_arena_bytes_per_row = per_row_huge);
    assert_eq!(
        domain.fitting_prefill_rows_for_room(2048, u64::MAX, true),
        magnitude_kernels::constants::VERIFY_ROWS as usize,
        "when even 32 rows exceeds max_allocation, must floor cleanly at VERIFY_ROWS"
    );
}

/// Closing or evicting a request referenced by a pipelined `Queue::Successor`
/// must conclude/orphan the successor first so `queue` becomes empty,
/// `queue_pinned` clears, and its `ExpertStep` completes (`steps_idle() == true`)
/// instead of stranding a running step behind a retired/dormant request.
/// Refused calls (in-flight predecessor or invalid peer in `release_state`)
/// must leave the queued successor intact.
#[test]
fn close_and_release_state_conclude_queued_successor_and_free_running_steps() {
    // 1. `close(request)` concludes a pending `Queue::Successor` and completes
    //    its `ExpertStep` so `steps_idle()` returns `true`.
    {
        let (mut domain, mut bindings) = fixture_with(None, true, false);
        let request = RequestId(980);
        open(&mut domain, &mut bindings, request);

        let successor_step = crate::experts::ExpertStep::unwatched();
        let steps_idle = successor_step.idle_probe();
        assert!(!steps_idle(), "live unwatched ExpertStep holds Steps::running == 1");
        EXPERT_STEPS.with(|steps| {
            let mut q = steps.borrow_mut();
            q.clear();
            q.push_back(None);
            q.push_back(Some(successor_step));
        });
        let _bindings = queue_lookahead(&mut domain, bindings, request);
        assert_eq!(domain.queued_steps(), 1);
        assert!(domain.queue_pinned.get());
        assert!(!steps_idle(), "queued successor keeps Steps::running == 1 until orphaned");

        domain.close(request).unwrap();
        assert!(domain.queue.is_empty(), "close() must conclude Queue::Successor");
        assert!(!domain.queue_pinned.get(), "close() must clear queue_pinned");
        assert!(steps_idle(), "close() must orphan Queue::Successor so steps_idle() becomes true");
    }

    // 2. `close(request)` while predecessor flight is still in flight refuses
    //    without disturbing `Queue::Successor`.
    {
        let control = PendingControl::default();
        let (mut domain, mut bindings) = fixture_with(Some(control.clone()), true, false);
        let request = RequestId(981);
        open(&mut domain, &mut bindings, request);
        domain.plan_successors(vec![prefill(request, 1)]);
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(request, 0)]);
        assert_eq!(domain.queued_steps(), 1);
        let err = domain.close(request).unwrap_err();
        assert!(err.contains("unresolved work"), "unexpected error: {err}");
        assert_eq!(domain.queued_steps(), 1, "refused close() must preserve Queue::Successor");
        control.resolve(Ok(()));
        let (pending, _bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        domain.close(request).unwrap();
        assert!(domain.queue.is_empty());
    }

    // 3. `release_state(&[request])` concludes `Queue::Successor`, while an
    //    atomically rejected `release_state(&[request, missing])` preserves it.
    {
        let (mut domain, mut bindings) = fixture_with(None, true, false);
        let request = RequestId(982);
        let missing = RequestId(983);
        open(&mut domain, &mut bindings, request);

        let successor_step = crate::experts::ExpertStep::unwatched();
        let steps_idle = successor_step.idle_probe();
        EXPERT_STEPS.with(|steps| {
            let mut q = steps.borrow_mut();
            q.clear();
            q.push_back(None);
            q.push_back(Some(successor_step));
        });
        let _bindings = queue_lookahead(&mut domain, bindings, request);
        assert!(!steps_idle());

        let err = domain.release_state(&[request, missing]).unwrap_err();
        assert!(err.contains("no installed input"), "unexpected error: {err}");
        assert_eq!(
            domain.queued_steps(),
            1,
            "rejected release_state must not conclude Queue::Successor"
        );
        assert!(!steps_idle());

        domain.release_state(&[request]).unwrap();
        assert!(domain.queue.is_empty(), "release_state() must conclude Queue::Successor");
        assert!(!domain.queue_pinned.get());
        assert!(steps_idle(), "release_state() must release Steps::running");
    }

    // 4. Multi-request batch `[R1, R2]`: closing `R1` concludes the shared
    //    `Queue::Successor` before dropping `R1`'s state, while `R2` remains
    //    resident and can continue cleanly.
    {
        let (mut domain, mut bindings) = fixture_with(None, true, false);
        let (r1, r2) = (RequestId(984), RequestId(985));
        open(&mut domain, &mut bindings, r1);
        open(&mut domain, &mut bindings, r2);
        domain.plan_successors(vec![prefill(r1, 1), prefill(r2, 1)]);
        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(r1, 0), prefill(r2, 0)]);
        assert_eq!(domain.queued_steps(), 1);
        let (outcomes, bindings) = domain.finish_target(flight).unwrap();
        for pending in outcomes {
            domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        }
        assert_eq!(domain.queued_steps(), 1);

        domain.close(r1).unwrap();
        assert!(domain.queue.is_empty(), "closing R1 must conclude shared Queue::Successor");
        assert_eq!(domain.resume_state(r2).unwrap().target.position(), 1);

        let flight = submit_reserved_target(&mut domain, bindings, vec![prefill(r2, 1)]);
        let (pending, _bindings) = finish_one(&mut domain, flight);
        domain.reconcile(pending, PhysicalDecision::rows(1)).unwrap();
        assert_eq!(domain.resume_state(r2).unwrap().target.position(), 2);
        domain.close(r2).unwrap();
    }
}

/// Regression test for the `ReclaimOutcome::Pending` livelock in
/// `Service::make_resident -> ExecutorDomain::open_state_at`:
/// when a pending `Queue::Successor` holds an active `ExpertStep`
/// (`steps_idle() == false`) and a new request's `open_state_at()` fails
/// `device().reserve(...)` with `DomainError::Capacity(_)`, `open_state_at()`
/// must have concluded `Queue::Successor` BEFORE `reserve()` so synchronous
/// `CacheKind::Bank` (`SyncReclaim`) relief observes `steps_idle() == true`
/// and reclaims bank bytes instead of returning `Pending` forever.
#[test]
fn open_state_at_concludes_queued_successor_before_capacity_refusal() {
    use crate::memory::ledger::{CacheKind, Relief};
    use std::sync::Arc;

    let (mut domain, mut bindings) = banked_with(seismic::BackendName::Cpu, 4, 4, true);
    let r1 = RequestId(990);
    let r2 = RequestId(991);
    open(&mut domain, &mut bindings, r1);

    let successor_step = crate::experts::ExpertStep::unwatched();
    let steps_idle: Arc<dyn Fn() -> bool + Send + Sync> = Arc::new(successor_step.idle_probe());
    domain
        .family
        .bank
        .as_ref()
        .expect("banked fixture holds FakeBank")
        .set_steps_idle_probe(Arc::clone(&steps_idle));
    EXPERT_STEPS.with(|steps| {
        let mut q = steps.borrow_mut();
        q.clear();
        q.push_back(None);
        q.push_back(Some(successor_step));
    });
    let mut bindings = queue_lookahead(&mut domain, bindings, r1);
    assert_eq!(domain.queued_steps(), 1);
    assert!(domain.queue_pinned.get());
    assert!(!steps_idle(), "queued successor must hold Steps::running == 1");

    // Tighten device budget so free == 0 while `CacheKind::Bank` holds 3
    // reclaimable slots above its 1-slot floor.
    let ledger = domain.resources.ledgers().device().clone();
    assert!(
        ledger.estimate().cache_of(CacheKind::Bank) > 0,
        "banked fixture must hold reclaimable CacheKind::Bank above floor"
    );
    let est = ledger.estimate();
    let held_now = est.budget().saturating_sub(est.free());
    let budget = held_now.max(est.allocated());
    let supply_free = budget.saturating_sub(est.allocated());
    let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ledger.read(
        ledger.sampled(at),
        crate::memory::supply::Reading::device(budget, supply_free, NO_LAG),
    );
    assert_eq!(ledger.estimate().free(), 0, "device must have zero free room before Bank relief");

    // Sanity check: while `Queue::Successor` is un-orphaned (`!steps_idle()`),
    // `SyncReclaim` reports `Pending` and frees 0 bytes (reproducing the livelock).
    let exhausted = std::collections::BTreeSet::new();
    let pre_plan = domain
        .plan_relief_excluding(ResourceKind::RequestState, 1, Relief::CacheOnly, &exhausted)
        .expect("Bank cache covers relief plan");
    let pre_owed = domain.execute_relief(pre_plan);
    assert!(
        pre_owed.pending && pre_owed.reclaimed == 0,
        "before open_state_at concludes Queue::Successor, SyncReclaim must report Pending: {pre_owed:?}"
    );

    // Attempt to open `r2` with rows that require reclaiming `CacheKind::Bank`.
    domain
        .install_input(r2, PreparedModelInput::continuation_only())
        .unwrap();
    let open_rows = domain.execution.resources().target_state().context_rows as u64;
    let open_err = {
        let unchained = domain.unchained(&mut bindings).expect("no active chain");
        domain
            .open_state_at(unchained, r2, None, open_rows)
            .expect_err("zero free room must return Capacity until Bank relief runs")
    };
    let DomainError::Capacity(capacity) = open_err else {
        panic!("expected DomainError::Capacity, got {open_err:?}");
    };

    // Core invariant: even though `reserve()` failed with `Capacity`,
    // `open_state_at()` concluded `Queue::Successor` first so `steps_idle()` is
    // now `true` and `queue_pinned` is `false`.
    assert!(
        domain.queue.is_empty(),
        "open_state_at() must conclude Queue::Successor before reserve() can fail with Capacity"
    );
    assert!(!domain.queue_pinned.get());
    assert!(
        steps_idle(),
        "open_state_at() must orphan Queue::Successor so SyncReclaim sees steps_idle() == true"
    );

    // Synchronous Bank relief now succeeds instead of livelocking in `Pending`.
    let plan = domain
        .plan_relief_excluding(capacity.resource, capacity.lacks(), Relief::CacheOnly, &exhausted)
        .expect("Bank cache covers the capacity shortfall");
    let owed = domain.execute_relief(plan);
    assert!(
        !owed.pending && owed.reclaimed > 0,
        "SyncReclaim must reclaim synchronously once Queue::Successor is concluded: {owed:?}"
    );

    // Retrying `open_state_at` for `r2` now succeeds!
    {
        let unchained = domain.unchained(&mut bindings).expect("no active chain");
        domain
            .open_state_at(unchained, r2, None, open_rows)
            .expect("open_state_at must succeed after synchronous Bank reclaim");
    }

    domain.close(r2).unwrap();
    domain.close(r1).unwrap();
}

/// Regression for issue #675: after runtime drafter yield unloads (UMA) or
/// parks (discrete GPU) the optional drafter head and the idle re-probe window
/// opens (`drafter_is_runtime_yielded() == false` while `!head_is_bound()`), a
/// multi-chunk prompt whose leading chunks skip the drafter's prefill window
/// (`prime: None`) and whose closing chunk seeds the drafter (`prime: Some(...)`)
/// must NOT chain the primed chunk while the head is unbound. Instead:
/// - leading unprimed chunks still chain together cleanly;
/// - the chain stops before the primed closing chunk so `provision()` binds or
///   restores the drafter head before `submit_target()` launches priming (never
///   panicking at `family.rs:1228: head was bound before submission`).
#[test]
fn runtime_drafter_yield_reprobe_multi_chunk_prompt_seeding_rebinds_head() {
    use crate::domain::serving_heap::{
        DrafterYieldSignal, RUNTIME_YIELD_PLAIN_STREAK, RUNTIME_YIELD_REPROBE_BASE_STEPS,
    };

    let run_repro = |label: &str, split_host: bool| {
        let (directory, _definition, mut domain, mut bindings) =
            super::fixtures::loaded::drafted_chaining(label, 8, 6);
        if split_host {
            let unified_ledgers = domain.resources.ledgers().clone();
            let (split_ledgers, _host_ledger) =
                unified_ledgers.with_split_host_store(1 << 30, 1 << 30);
            domain.set_test_ledgers(split_ledgers);
        }

        // 1. Bind the drafter head, then trigger Trigger A runtime drafter yield.
        domain.bind_component(ReservationLane::Head).unwrap();
        assert!(domain.head_is_bound());
        for _ in 0..RUNTIME_YIELD_PLAIN_STREAK {
            domain.served_round(true);
        }
        let yielded = domain
            .evaluate_drafter_yield(
                &mut bindings,
                Some(DrafterYieldSignal {
                    plain_streak: RUNTIME_YIELD_PLAIN_STREAK,
                    draft_streak: 0,
                    draft_tps: None,
                    plain_seconds: None,
                }),
                None,
            )
            .unwrap();
        assert!(yielded, "{label}: Trigger A must yield resident drafter");
        assert!(domain.drafter_is_runtime_yielded());
        assert!(!domain.head_is_bound(), "{label}: yielded drafter must be unbound");
        assert_eq!(
            domain.head_is_parked(),
            split_host,
            "{label}: discrete GPU parks to host RAM; UMA unloads"
        );

        // 2. Open the idle re-probe window: `drafter_is_runtime_yielded()` clears
        //    while the drafter head remains unbound until the next request needs it.
        for _ in 0..RUNTIME_YIELD_REPROBE_BASE_STEPS {
            domain.served_round(true);
        }
        domain.maybe_open_drafter_reprobe_at_idle();
        assert!(!domain.drafter_is_runtime_yielded());
        assert!(!domain.head_is_bound());

        // 3. Next request runs a 3-chunk prefill:
        //    - chunk 0 & chunk 1 are outside the drafter window (`prime: None`),
        //    - chunk 2 seeds the drafter at prompt end (`prime: Some(non-empty)`).
        let request = RequestId(675);
        open(&mut domain, &mut bindings, request);
        let unprimed = |position: usize| Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![TokenId(1)],
            position,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            committed: 1,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let chunk0 = unprimed(0);
        let chunk1 = unprimed(1);
        let chunk2_primed = Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![TokenId(2), TokenId(3)],
            position: 2,
            conditioning: None,
            demand: crate::batching::Demand::FEATURES,
            select: Vec::new(),
            committed: 2,
            prime: Some(Priming {
                tokens: vec![TokenId(3)],
                position: 0,
                boundary: false,
                draft_from: 4,
            }),
            front: Vec::new(),
            chain: None,
        };

        // Plan both successors ahead of chunk 0 (exact scheduler `plan_prompt` flow).
        domain.plan_successors(vec![chunk1.clone(), chunk2_primed.clone()]);
        domain
            .provision(&mut bindings, std::slice::from_ref(&chunk0), None)
            .unwrap();
        let flight0 = submit_reserved_target(&mut domain, bindings, vec![chunk0]);
        assert_eq!(
            domain.queued_steps(),
            1,
            "{label}: unprimed chunk 1 must still chain behind chunk 0, stopping before primed chunk 2 while head is unbound"
        );
        let (pending0, returned) = finish_one(&mut domain, flight0);
        bindings = returned;
        domain.reconcile(pending0, PhysicalDecision::rows(1)).unwrap();

        // Chunk 1 claims the queued step with the drafter still unbound.
        domain
            .provision(&mut bindings, std::slice::from_ref(&chunk1), None)
            .unwrap();
        let flight1 = submit_reserved_target(&mut domain, bindings, vec![chunk1]);
        let (pending1, returned) = finish_one(&mut domain, flight1);
        bindings = returned;
        domain.reconcile(pending1, PhysicalDecision::rows(1)).unwrap();
        assert!(
            !domain.head_is_bound(),
            "{label}: unprimed chunks 0..2 must not prematurely bind the drafter"
        );

        // Chunk 2 (prompt-end seeding) must bind/restore the drafter in `provision()`
        // and submit + finish priming cleanly without panicking in `submit_head`.
        domain
            .provision(&mut bindings, std::slice::from_ref(&chunk2_primed), None)
            .unwrap();
        assert!(
            domain.head_is_bound(),
            "{label}: provision of primed closing chunk must re-bind the drafter head"
        );
        assert!(!domain.head_is_parked());
        let flight2 = submit_reserved_target(&mut domain, bindings, vec![chunk2_primed]);
        let (pending2, returned) = finish_one(&mut domain, flight2);
        bindings = returned;
        domain.reconcile(pending2, PhysicalDecision::rows(2)).unwrap();
        let checkpoint = domain.resume_state(request).unwrap();
        assert_eq!(checkpoint.target.position(), 4);
        assert_eq!(checkpoint.head.as_ref().unwrap().position(), 1);

        domain.close(request).unwrap();
        drop(bindings);
        drop(domain);
        let _ = std::fs::remove_dir_all(&directory);
    };

    run_repro("issue675-uma-unloaded", false);
    run_repro("issue675-discrete-parked", true);
}

/// Defense-in-depth for issue #675:
/// 1. `claim_slots()` must refuse a queued primed chunk whenever `!head_is_bound()`
///    so `provision()` concludes the stale chain and re-binds the head before
///    submission instead of taking the claim fast-path.
/// 2. `provision()` for an operation requiring the head must promote an
///    `OptionalSlotState::Idle` drafter (`has_idle_cache() == true`) back to
///    `Bound` so subsequent ledger claims inside `open_group()` /
///    `provision_after_open()` can never synchronously reclaim and unbind it.
/// 3. Restoring a parked drafter head while a warm `IdleClass` is held for a
///    primed prefill chunk that needs a prefill arena must preserve the open
///    `group_class` instead of closing it back into `IdleClass`.
#[test]
fn issue675_head_binding_invariants_across_claim_idle_and_parked_restore() {
    let (directory, _definition, mut domain, mut bindings) =
        super::fixtures::loaded::drafted_chaining("issue675-invariants", 8, 4);
    let unified_ledgers = domain.resources.ledgers().clone();
    let (split_ledgers, _host_ledger) = unified_ledgers.with_split_host_store(1 << 30, 1 << 30);
    domain.set_test_ledgers(split_ledgers);

    // 1. Queue a primed chunk while head IS bound, then unbind the head directly:
    //    `claim_slots` must return `None` and `provision` must conclude the chain
    //    and re-bind the head before submission succeeds.
    domain.bind_component(ReservationLane::Head).unwrap();
    assert!(domain.head_is_bound());
    let req1 = RequestId(676);
    open(&mut domain, &mut bindings, req1);
    let c0 = Operation::Forward {
        request: req1,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(1)],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let c1_primed = Operation::Forward {
        request: req1,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(2), TokenId(3)],
        position: 1,
        conditioning: None,
        demand: crate::batching::Demand::FEATURES,
        select: Vec::new(),
        committed: 2,
        prime: Some(Priming {
            tokens: vec![TokenId(3)],
            position: 0,
            boundary: false,
            draft_from: 3,
        }),
        front: Vec::new(),
        chain: None,
    };
    domain.plan_successors(vec![c1_primed.clone()]);
    domain
        .provision(&mut bindings, std::slice::from_ref(&c0), None)
        .unwrap();
    let f0 = submit_reserved_target(&mut domain, bindings, vec![c0]);
    assert_eq!(domain.queued_steps(), 1, "bound head allows chaining primed chunk 1");
    let (p0, returned) = finish_one(&mut domain, f0);
    bindings = returned;
    domain.reconcile(p0, PhysicalDecision::rows(1)).unwrap();
    assert!(
        domain.claim_slots(std::slice::from_ref(&c1_primed)).is_some(),
        "primed queued chunk is claimable while head stays bound"
    );

    // Unbind the head out from under the queued primed chunk.
    domain.unbind(super::OptionalComponent::Drafter);
    domain.head_component.unload();
    assert!(!domain.head_is_bound());
    assert!(
        domain.claim_slots(std::slice::from_ref(&c1_primed)).is_none(),
        "claim_slots must refuse a queued primed chunk when head is unbound"
    );
    domain
        .provision(&mut bindings, std::slice::from_ref(&c1_primed), None)
        .unwrap();
    assert!(
        domain.head_is_bound(),
        "provision must conclude stale chain and re-bind head"
    );
    let f1 = submit_reserved_target(&mut domain, bindings, vec![c1_primed]);
    let (p1, returned) = finish_one(&mut domain, f1);
    bindings = returned;
    domain.reconcile(p1, PhysicalDecision::rows(2)).unwrap();
    domain.close(req1).unwrap();

    // 2. Idle the bound drafter head, then provision a primed chunk without
    //    going through `open_state_at`'s keep path: `bind_component` must
    //    promote `head_component` from `Idle` back to `Bound` so subsequent
    //    claims cannot reclaim it.
    domain.idle_optional();
    assert!(domain.head_is_bound());
    assert!(domain.head_component.has_idle_cache());
    let req2 = RequestId(677);
    domain
        .install_input(req2, PreparedModelInput::continuation_only())
        .unwrap();
    // Open resident state while `head_component` is manually re-idled afterward
    // to exercise `bind_component`'s direct idle activation guard.
    assert!(domain.open_served(&mut bindings, req2, None).unwrap().is_empty());
    let device_store = domain.resources.ledgers().device().store();
    domain
        .head_component
        .idle(crate::memory::ledger::CacheKind::Drafter, &device_store);
    assert!(domain.head_component.has_idle_cache());
    let primed_req2 = Operation::Forward {
        request: req2,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(1), TokenId(2)],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::FEATURES,
        select: Vec::new(),
        committed: 2,
        prime: Some(Priming {
            tokens: vec![TokenId(2)],
            position: 0,
            boundary: false,
            draft_from: 2,
        }),
        front: Vec::new(),
        chain: None,
    };
    domain
        .provision(&mut bindings, std::slice::from_ref(&primed_req2), None)
        .unwrap();
    assert!(domain.head_is_bound());
    assert!(
        !domain.head_component.has_idle_cache(),
        "provision must activate an Idle head component back to Bound"
    );
    domain.close(req2).unwrap();

    // 3. Seed a warm `IdleClass`, park the drafter to host RAM, then provision
    //    a primed chunk requiring a prefill arena: `bind_component_preserving_group`
    //    must keep `group_class` open AND restore the parked head.
    let req3 = RequestId(678);
    open(&mut domain, &mut bindings, req3);
    let make_seed = |position: usize| Operation::Forward {
        request: req3,
        kind: WorkKind::Prefill,
        tokens: vec![TokenId(1)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.plan_successors(vec![make_seed(1)]);
    domain.open_group(&mut bindings, &[make_seed(0)]).unwrap();
    domain.close_group().unwrap();
    assert!(domain.idle_class.held_places().is_some());

    let changes = domain.resources.ledgers().changes().clone();
    let parked = changes
        .change(|keeping| {
            domain.evict_optional_component(
                &keeping.claims(),
                super::OptionalComponent::Drafter,
                super::ParkPolicy::PreferPark,
            )
        })
        .unwrap();
    assert!(parked && domain.head_is_parked() && !domain.head_is_bound());

    // Promote warm `IdleClass` into `group_class` and restore the parked drafter
    // with `bind_component_preserving_group` (the exact path `provision()` takes
    // when `operations_need_prefill_arena` is true): BOTH `head_is_bound()` and
    // `group_class.is_some()` must hold afterward.
    domain.plan_successors(vec![make_seed(1)]);
    domain.open_group(&mut bindings, &[make_seed(0)]).unwrap();
    assert!(domain.group_class.is_some());
    domain
        .bind_component_preserving_group(ReservationLane::Head)
        .unwrap();
    assert!(domain.head_is_bound(), "parked drafter restored");
    assert!(!domain.head_is_parked());
    assert!(
        domain.group_class.is_some(),
        "restoring parked drafter over promoted group_class must preserve open group_class"
    );

    domain.close(req3).unwrap();
    drop(bindings);
    drop(domain);
    let _ = std::fs::remove_dir_all(&directory);
}

/// Regression for Track 2 + FIX-5 (`8d6466b7c`):
/// Calling `open_group()` while a speculative `Queue::Successor` is pending
/// (holding a live unwatched `ExpertStep` with `queue_pinned == true`) must
/// conclude/orphan the successor BEFORE checking `quiet()` or calling
/// `claim_group_class` (`admit_units`), so `queue` becomes empty,
/// `queue_pinned` clears, and `steps_idle()` becomes `true`.
#[test]
fn open_group_concludes_queued_successor_and_frees_running_steps() {
    let (mut domain, mut bindings) = fixture_of(
        tiny_definition(),
        limits(64, 1, true),
        None,
        false,
        platform::DeviceRequest::Automatic,
    );
    domain.with_family_mut(|f| f.prefill_arena_bytes = 64 * 1024);
    let r1 = RequestId(985);
    let r2 = RequestId(986);
    open(&mut domain, &mut bindings, r1);
    open(&mut domain, &mut bindings, r2);

    let successor_step = crate::experts::ExpertStep::unwatched();
    let steps_idle = successor_step.idle_probe();
    EXPERT_STEPS.with(|steps| {
        let mut q = steps.borrow_mut();
        q.clear();
        q.push_back(None);
        q.push_back(Some(successor_step));
    });
    bindings = queue_lookahead(&mut domain, bindings, r1);
    assert_eq!(domain.queued_steps(), 1);
    assert!(domain.queue_pinned.get());
    assert!(!steps_idle(), "queued successor holds Steps::running == 1");

    // Opening a prefill group (> VERIFY_ROWS) for `r2` must conclude `r1`'s
    // speculative `Queue::Successor` first so `queue_pinned` clears and
    // `steps_idle()` is true.
    let prefill_r2 = Operation::Forward {
        request: r2,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1); 32],
        position: 0,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 32,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.open_group(&mut bindings, &[prefill_r2]).unwrap();
    assert!(domain.queue.is_empty(), "open_group must conclude Queue::Successor");
    assert!(!domain.queue_pinned.get(), "open_group must clear queue_pinned");
    assert!(steps_idle(), "open_group must orphan Queue::Successor so steps_idle() becomes true");

    let _ = domain.close_group();
    domain.close(r2).unwrap();
    domain.close(r1).unwrap();
}

/// Regression for #879: a separate drafter whose own embedding table is
/// streamed (`Holding::Streamed` -> `DeviceTable`, whose directory, landing
/// staging, and notice live in `Contract::Shared` host-mapped memory on
/// discrete GPUs) must claim its `ClaimDemand` across both device and host
/// stores rather than flattening `device + shared` into a device-only claim.
/// Otherwise `ExecutorDomain::idle_optional()` panics in `Claim::into_cache`
/// (`claims.rs:605`) with the exact `shared` byte shortfall on the device claim.
#[test]
fn discrete_streamed_draft_embedding_component_idles_into_cache_without_shortfall() {
    use crate::domain::fixtures::loaded;
    use crate::memory::ledger::CacheKind;
    use crate::PlannedMethod;
    use magnitude_artifacts::{
        Package,
        gguf::{Encoding, TensorDescriptor},
    };
    use magnitude_family_contracts::{
        BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftFusion, DraftMask,
        DraftMethod, ResidualForm, RmsNorm, TapPoint, TokenId, WeightDescriptor,
    };
    use magnitude_state::KvCodec;
    use seismic::BackendName;

    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let backend = if crate::test_support::available(&catalog, BackendName::Cuda) {
        BackendName::Cuda
    } else {
        BackendName::Cpu
    };

    let vocab = crate::streamed_table::STREAMED_TABLE_ROWS + 256;
    let mut definition = crate::planning::fixtures::fixture_definition();
    let hidden = definition.decoder.hidden;
    definition.decoder.vocabulary = vocab;
    definition.decoder.entry.embedding.shape = vec![vocab, hidden];
    definition.decoder.exit.output.shape = vec![vocab, hidden];
    let norm = |name: &str| RmsNorm {
        weight: WeightDescriptor::stored(name, &[hidden]),
        epsilon: 1e-6,
    };
    definition.draft = Some(DraftDefinition {
        method: DraftMethod::DFlash,
        convolutions: None,
        taps: vec![TapPoint::Exit],
        fusion: DraftFusion::Linear {
            projection: WeightDescriptor::stored("draft_fusion", &[hidden, hidden]),
            norm: norm("draft_fusion_norm"),
        },
        context_projections: None,
        embedding: DraftEmbedding::Own(WeightDescriptor::stored(
            "draft_token_embd",
            &[vocab, hidden],
        )),
        output: None,
        embedding_scale: 1.0,
        residual: ResidualForm::Single,
        blocks: definition.decoder.blocks.clone(),
        block_attention: vec![BlockAttention::Bidirectional],
        output_norm: norm("draft_output_norm"),
        logit_softcap: Some(0.1),
        block_size: 2,
        mask: DraftMask::Token(TokenId(0)),
        layout: BlockLayout::MaskSlots,
        input_basis: None,
    });
    definition.validate().unwrap();

    let target_manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let draft = definition.draft.as_ref().unwrap();
    let mut draft_offset = 0u64;
    let draft_tensors: Vec<TensorDescriptor> = crate::operators::draft::fusion_weights(draft)
        .into_iter()
        .chain(crate::operators::draft::draft_weights(draft).unwrap())
        .map(|(_, descriptor)| {
            let nbytes = descriptor.shape.iter().product::<u64>() * 2;
            let tensor = TensorDescriptor {
                name: descriptor.name.clone(),
                shape: descriptor.shape.clone(),
                encoding: Encoding::F16,
                offset: draft_offset,
                nbytes,
            };
            draft_offset += nbytes;
            tensor
        })
        .collect();

    let directory = std::env::temp_dir().join(format!(
        "magnitude-streamed-draft-idle-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let target_path = directory.join("target.gguf");
    let draft_path = directory.join("draft.gguf");
    loaded::write_gguf_tensors(&target_manifest.target.tensors, &target_path, &|_| None);
    loaded::write_gguf_tensors(&draft_tensors, &draft_path, &|_| None);

    let package = Arc::new(
        Package::open_without_projector(&target_path)
            .unwrap()
            .with_draft(&draft_path)
            .unwrap(),
    );
    definition.artifact_identity = package.manifest().identity;
    let definition = Rc::new(definition);

    let method = PlannedMethod::DFlash {
        proposals: 1,
        widths: crate::DraftWidths::Adaptive,
    };
    let (mut domain, _bindings, _, _) = loaded::load_read(&loaded::LoadRequest {
        catalog: &catalog,
        definition: &definition,
        package: &package,
        backend,
        limits: loaded::limits(4, false, 1, 0),
        banked: loaded::Banked::Resident,
        method,
        codec: KvCodec::Dense,
        machine: loaded::Machine::Live,
        pass: None,
    });

    let head_demand = domain.execution.load().weight_demands().unwrap()[1];
    assert!(head_demand.device > 0, "streamed draft has device weights");
    assert!(
        head_demand.shared > 0,
        "streamed draft embedding must place DeviceTable directory/landing/notice in shared memory"
    );

    domain.bind_component(ReservationLane::Head).unwrap();
    // Before the fix, on discrete GPUs (`has_separate_host()`), `import_component`
    // over-claimed `head_demand.shared` on the device ledger while `DeviceTable`
    // allocated those bytes on the host ledger, panicking here in `Claim::into_cache`.
    domain.idle_optional();

    let ledgers = domain.resources.ledgers().clone();
    if ledgers.has_separate_host() {
        assert!(
            ledgers.host().estimate().cache_of(CacheKind::Drafter) >= head_demand.shared,
            "idle drafter host cache must hold at least its shared DeviceTable bytes ({} >= {})",
            ledgers.host().estimate().cache_of(CacheKind::Drafter),
            head_demand.shared,
        );
    }
    assert!(
        ledgers.device().estimate().cache_of(CacheKind::Drafter) >= head_demand.device,
        "idle drafter device cache must hold at least its device weight bytes"
    );

    domain.unload_component(OptionalComponent::Drafter, ());
    assert_eq!(ledgers.device().estimate().cache_of(CacheKind::Drafter), 0);
    assert_eq!(ledgers.host().estimate().cache_of(CacheKind::Drafter), 0);

    drop(domain);
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn grant_state_growth_shortfall_reports_request_state_for_peer_preemption() {
    use crate::memory::ledger::Relief;

    let mut definition = super::fixtures::tiny_definition();
    definition.decoder.context_limit = 1024;
    let (mut domain, mut bindings) = super::fixtures::fixture_with_state_block_granules(
        definition,
        super::fixtures::limits(256, 2, false),
        crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        4,
    );
    let history = domain.target_store.sole_history_domain().unwrap();
    let slab_rows = domain.target_store.committed_rows(history).max(1);
    let slabs_per_block =
        (domain.state_pool().block_bytes() / domain.state_pool().granule().max(1)).max(1) as usize;

    let req1 = RequestId(961);
    let req2 = RequestId(962);
    open(&mut domain, &mut bindings, req1);
    open(&mut domain, &mut bindings, req2);

    // Drain every cache entry and set live physical free bytes to 0 so the next
    // state block growth in `grant_state_growth` refuses with `Short`.
    let ledger = domain.resources.ledgers().device().clone();
    ledger.reclaim_kinds(
        u64::MAX,
        crate::memory::ledger::ReliefBoundary::Idle,
        |_| true,
    );
    let est = ledger.estimate();
    let total = est.budget().max(est.allocated());
    let at = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ledger.read(
        ledger.sampled(at),
        crate::memory::supply::Reading::device(total, 0, NO_LAG),
    );
    assert_eq!(ledger.estimate().free(), 0);

    // Request growth past block 0 (`(slabs_per_block + 2) * slab_rows`) forces a new block.
    let demand = vec![RowDemand {
        domain: history,
        rows: (slabs_per_block + 2) * slab_rows,
    }];
    let err = domain
        .grant_state_growth(&mut bindings, false, &demand, &[], 0)
        .expect_err("zero physical free room must refuse state block growth");
    let DomainError::Capacity(capacity) = err else {
        panic!("expected DomainError::Capacity, got {err:?}");
    };
    assert_eq!(
        capacity.resource,
        ResourceKind::RequestState,
        "grant_state_growth must report ResourceKind::RequestState so scheduler withdraws/preempts round peers (got {capacity:?})"
    );
    let evictable = std::collections::BTreeSet::from([req2]);
    let plan = domain
        .plan_relief(capacity.resource, 1, Relief::CacheAndRequests(&evictable))
        .expect("RequestState relief must plan preemption of concurrent peer req2");
    assert!(
        plan.preempt().contains(&req2),
        "expected relief plan to preempt req2, got {:?}",
        plan.preempt()
    );
}

#[test]
fn mongrelkv_hydration_decouples_prefix_span_from_short_continuation_prompt() {
    use magnitude_family_contracts::{HistoryRows, Operator, ProjectedRows, TokenDomain, TokenPlan};
    use magnitude_state::mongrelkv::{
        encode_mkkv_v1_with_options, load_and_verify_page, KvQuantKind, MkkvLayer, MkkvPage,
        MongrelKvConfig, MongrelKvScope, PageLoadRequest, PageSourceInput,
    };

    // Build a 24-block sparse global-only + SWA Bolt-like decoder ({5,11,17,23} global,
    // all other 20 blocks SWA window=512).
    let mut def = tiny_definition();
    let base_block = def.decoder.blocks[0].clone();
    def.decoder.blocks.clear();
    for block_idx in 0..24usize {
        let mut block = base_block.clone();
        if !matches!(block_idx, 5 | 11 | 17 | 23) {
            for sublayer in &mut block.sublayers {
                if let Operator::Attention(attn) = &mut sublayer.op {
                    for src in &mut attn.history {
                        if let HistoryRows::Own(magnitude_family_contracts::RowProducer::Projected(
                            proj,
                        )) = &mut src.rows
                        {
                            proj.domain = TokenDomain::Window { tokens: 512 };
                        }
                    }
                }
            }
        }
        def.decoder.blocks.push(block);
    }
    let (mut domain, mut bindings) = fixture_of(
        def,
        limits(2, 1, false),
        None,
        false,
        platform::DeviceRequest::Automatic,
    );
    let n_tokens = 4u32;

    // Synthesize a valid sparse global-only MKKV v1 page (fa_5_11_17_23) matching the
    // decoder's global layers.
    let mut layers = Vec::new();
    let mut n_kv_heads = 0u16;
    for (block_idx, block) in domain.definition.decoder.blocks.iter().enumerate() {
        if !matches!(block_idx, 5 | 11 | 17 | 23) {
            continue;
        }
        for sublayer in &block.sublayers {
            if let Operator::Attention(attn) = &sublayer.op {
                if let HistoryRows::Own(magnitude_family_contracts::RowProducer::Projected(
                    ProjectedRows { .. },
                )) = attn.fresh().rows
                {
                    let kv_heads = attn.kv_heads as u16;
                    let head_dim = attn.width as u16;
                    n_kv_heads = kv_heads;
                    let n_el = (n_tokens as usize) * (kv_heads as usize) * (head_dim as usize);
                    let mut k_data = Vec::with_capacity(n_el * 2);
                    let mut v_data = Vec::with_capacity(n_el * 2);
                    for _ in 0..n_el {
                        k_data.extend_from_slice(&0x3E80u16.to_le_bytes()); // +0.25 in BF16
                        v_data.extend_from_slice(&0xBF00u16.to_le_bytes()); // -0.50 in BF16
                    }
                    layers.push(MkkvLayer {
                        layer_id: block_idx as u16,
                        is_global: true,
                        head_dim,
                        quant: None,
                        k_data,
                        v_data,
                        k_scales_f16: Vec::new(),
                        v_scales_f16: Vec::new(),
                    });
                }
            }
        }
    }
    assert_eq!(layers.len(), 4, "fixture decoder must have 4 global layers");
    let page_bytes = encode_mkkv_v1_with_options(
        &MkkvPage {
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads,
            is_mixed_v2: false,
            layers,
        },
        false,
    )
    .expect("encode fixture MKKV page");
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    let payload = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::InlineBytes {
                page_bytes: &page_bytes,
                manifest_json: None,
                raw_bytes: None,
            },
            tenant_id: "exec-e2e",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .expect("verify fixture MKKV payload");

    // Short user continuation prompt (2 tokens) with hydrated page longer than prompt (4 >= 2)
    // and ZERO placeholder tokens!
    let request = RequestId(991);
    let user_tokens = vec![crate::TokenId(7), crate::TokenId(9)];
    let prepared = PreparedModelInput::new(
        &domain.definition,
        TokenPlan::new(
            user_tokens.clone(),
            magnitude_artifacts::InputLayout::new(user_tokens.len(), Vec::new()).unwrap(),
        )
        .unwrap(),
        vec![[0, 0, 0], [1, 1, 1]],
        user_tokens.len(),
        vec![0, 1, 2],
        BTreeMap::new(),
    )
    .unwrap();
    domain.install_input(request, prepared).unwrap();

    assert!(domain.hydration_contract.borrow().is_none());
    let unchained = domain.unchained(&mut bindings).unwrap();
    let (resident_pos, encodes) = domain
        .open_state_with_mongrelkv(unchained, request, None, user_tokens.len() as u64, Some(&payload))
        .expect("short continuation prompt (len=2) after 4-token hydrated page must succeed");
    assert!(encodes.is_empty());
    assert_eq!(resident_pos, n_tokens as usize);
    assert!(
        domain.hydration_contract.borrow().is_some(),
        "HydrationTargetContract must be cached on ExecutorDomain after first hydrated open"
    );

    // Continuation prefill runs ALL 2 user suffix tokens at logical positions [4, 6)!
    let prefill_op = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: user_tokens.clone(),
        position: resident_pos,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: user_tokens.len(),
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let flight = submit_reserved_target(&mut domain, bindings, vec![prefill_op]);
    let (pending, bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(user_tokens.len()))
        .unwrap();
    assert_eq!(
        domain.resume_state(request).unwrap().target.position(),
        (n_tokens as usize) + user_tokens.len(),
        "hydrated prefix (4) + full user continuation prompt (2) must advance to position 6"
    );

    // Follow-on decode step at logical position 6 advances cleanly to position 7.
    let decode_op = Operation::Forward {
        request,
        kind: WorkKind::Decode,
        tokens: vec![crate::TokenId(11)],
        position: (n_tokens as usize) + user_tokens.len(),
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let flight = submit_reserved_target(&mut domain, bindings, vec![decode_op]);
    let (pending, _bindings) = finish_one(&mut domain, flight);
    domain
        .reconcile(pending, PhysicalDecision::rows(1))
        .unwrap();
    assert_eq!(
        domain.resume_state(request).unwrap().target.position(),
        (n_tokens as usize) + user_tokens.len() + 1
    );
}

#[test]
fn mongrelkv_pure_gqa_isolated_prefix_slab_reuse_and_warmup() {
    use magnitude_family_contracts::{HistoryRows, Operator, ProjectedRows, TokenPlan};
    use magnitude_state::mongrelkv::{
        encode_mkkv_v1_with_options, load_and_verify_page, KvQuantKind, MkkvLayer, MkkvPage,
        MongrelKvConfig, MongrelKvScope, PageLoadRequest, PageSourceInput,
    };

    let def = tiny_definition();
    let (mut domain, mut bindings) = fixture_of(
        def,
        limits(2, 1, false),
        None,
        false,
        platform::DeviceRequest::Automatic,
    );
    // Issue 11: warmup_mongrelkv pre-derives HydrationTargetContract & initializes DMA transfer.
    assert!(domain.hydration_contract.borrow().is_none());
    domain.warmup_mongrelkv();
    assert!(domain.hydration_contract.borrow().is_some());

    let n_tokens = 4u32;
    let mut layer_specs = Vec::new();
    let mut n_kv_heads = 0u16;
    for (block_idx, block) in domain.definition.decoder.blocks.iter().enumerate() {
        for sublayer in &block.sublayers {
            if let Operator::Attention(attn) = &sublayer.op {
                if let HistoryRows::Own(magnitude_family_contracts::RowProducer::Projected(
                    ProjectedRows { .. },
                )) = attn.fresh().rows
                {
                    let kv_heads = attn.kv_heads as u16;
                    let head_dim = attn.width as u16;
                    n_kv_heads = kv_heads;
                    layer_specs.push((block_idx as u16, head_dim));
                }
            }
        }
    }
    let mut page_bytes = Vec::new();
    page_bytes.extend_from_slice(b"MKKV");
    page_bytes.extend_from_slice(&1u16.to_le_bytes());
    page_bytes.push(8u8); // scope_id = 8 (generic_global)
    page_bytes.push(0u8); // BF16
    page_bytes.extend_from_slice(&0u16.to_le_bytes());
    page_bytes.extend_from_slice(&n_kv_heads.to_le_bytes());
    page_bytes.extend_from_slice(&n_tokens.to_le_bytes());
    page_bytes.extend_from_slice(&(layer_specs.len() as u16).to_le_bytes());
    page_bytes.extend_from_slice(&0u16.to_le_bytes());
    for &(lid, head_dim) in &layer_specs {
        let dlen = n_tokens * u32::from(n_kv_heads) * u32::from(head_dim) * 2;
        page_bytes.extend_from_slice(&lid.to_le_bytes());
        page_bytes.extend_from_slice(&head_dim.to_le_bytes());
        page_bytes.push(1u8);
        page_bytes.push(0u8);
        page_bytes.extend_from_slice(&dlen.to_le_bytes());
        page_bytes.extend_from_slice(&dlen.to_le_bytes());
        page_bytes.extend_from_slice(&0u32.to_le_bytes());
        page_bytes.extend_from_slice(&0u32.to_le_bytes());
        let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (head_dim as usize);
        for _ in 0..n_el {
            page_bytes.extend_from_slice(&0x3E80u16.to_le_bytes());
        }
        for _ in 0..n_el {
            page_bytes.extend_from_slice(&0xBF00u16.to_le_bytes());
        }
    }
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    let payload_a = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::InlineBytes {
                page_bytes: &page_bytes,
                manifest_json: None,
                raw_bytes: None,
            },
            tenant_id: "tenant-alpha",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();

    let make_input = |def: &magnitude_family_contracts::ModelDefinition, toks: Vec<crate::TokenId>| {
        PreparedModelInput::new(
            def,
            TokenPlan::new(
                toks.clone(),
                magnitude_artifacts::InputLayout::new(toks.len(), Vec::new()).unwrap(),
            )
            .unwrap(),
            (0..toks.len()).map(|i| [i as i32; 3]).collect(),
            toks.len(),
            (0..=toks.len()).collect(),
            BTreeMap::new(),
        )
        .unwrap()
    };

    // Request 1 hydrates page for tenant-alpha -> retains 1 isolated pure-GQA prefix slab.
    let req1 = RequestId(1001);
    let inp1 = make_input(&domain.definition, vec![crate::TokenId(5), crate::TokenId(6)]);
    domain.install_input(req1, inp1).unwrap();
    let unchained = domain.unchained(&mut bindings).unwrap();
    let (pos1, _) = domain
        .open_state_with_mongrelkv(unchained, req1, None, 2, Some(&payload_a))
        .unwrap();
    assert_eq!(pos1, n_tokens as usize);
    assert_eq!(domain.isolated_mongrel_prefix_slab_count(), 1);
    let stats_after_req1 = domain.target_store.mongrelkv_device_cache_stats();
    domain.close(req1).unwrap();

    // Request 2 for same tenant-alpha hits the retained isolated prefix slab directly
    // (zero hydration / zero additional device cache misses or hits!).
    let req2 = RequestId(1002);
    let inp2 = make_input(&domain.definition, vec![crate::TokenId(8), crate::TokenId(9)]);
    domain.install_input(req2, inp2).unwrap();
    let unchained = domain.unchained(&mut bindings).unwrap();
    let (pos2, _) = domain
        .open_state_with_mongrelkv(unchained, req2, None, 2, Some(&payload_a))
        .unwrap();
    assert_eq!(pos2, n_tokens as usize);
    let stats_after_req2 = domain.target_store.mongrelkv_device_cache_stats();
    assert_eq!(
        stats_after_req2.device_cache_misses, stats_after_req1.device_cache_misses,
        "isolated prefix slab hit must skip re-hydration completely"
    );
    assert_eq!(
        stats_after_req2.device_cache_hits, stats_after_req1.device_cache_hits,
        "isolated prefix slab hit must fork retained checkpoint directly without touching device cache"
    );
    domain.close(req2).unwrap();

    // Explicit invalidation clears retained isolated prefix slabs & device cache cleanly.
    domain.invalidate_mongrelkv_caches();
    assert_eq!(domain.isolated_mongrel_prefix_slab_count(), 0);
}
