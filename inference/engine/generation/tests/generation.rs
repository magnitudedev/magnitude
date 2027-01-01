use magnitude_executor::{
    FeatureReader, FeatureRef, FeatureRows, FeatureSpan, FrontGrant, LaunchDuration, Operation, Outcome,
    ResourceDomainId, Selected,
};
use magnitude_generation::{
    BoundaryRule, CheckpointCompatibility, Constraint, DFlash, Demand, DevicePriming,
    EndOfGeneration, FinishReason, Generation, InputLayout, InputSpan, Method, MethodCheckpoint,
    MethodCheckpointError, MethodChoice, MethodEffects, MethodRequirements, MethodState, Mtp,
    Options, OutputToken, PrefixReuse, Propose, ReasoningBudget, RequestId, RoundForward,
    RoundStart, Sampling, SelectSpec, SelectionLogprobs, Shaping, StartedRound, TokenId,
    Verification, WorkKind,
};
use std::{
    cell::RefCell,
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex},
};

fn feature(id: u64) -> FeatureRef {
    thread_local! { static FEATURES: RefCell<HashMap<u64, FeatureRef>> = RefCell::new(HashMap::new()); }
    FEATURES.with(|features| {
        features
            .borrow_mut()
            .entry(id)
            .or_insert_with(|| {
                FeatureRef::logical(
                    ResourceDomainId::new(format!("generation-{id}")).unwrap(),
                    32,
                    4,
                )
                .unwrap()
            })
            .clone()
    })
}

thread_local! { static BOUNDARY_ROWS: RefCell<HashMap<FeatureRef, usize>> = RefCell::new(HashMap::new()); }
/// Reads row `r` of feature `id` as the four bytes `[id, r, 0, 0]`.
struct Rows;

impl FeatureReader for Rows {
    fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
        let id = span
            .features
            .domain()
            .as_str()
            .strip_prefix("generation-")
            .and_then(|id| id.parse::<u8>().ok())
            .ok_or("unknown test feature")?;
        let offset = BOUNDARY_ROWS.with(|rows| rows.borrow().get(&span.features).copied().unwrap_or(0));
        let bytes = (span.start + offset..span.start + offset + span.count)
            .flat_map(|row| [id, row as u8, 0, 0])
            .collect::<Vec<_>>();
        FeatureRows::new(bytes.into(), span.count).map_err(|error| error.to_string())
    }
}

/// The (feature id, row) of every row, in order.
fn row_ids(rows: &magnitude_executor::HeadFeatures) -> Vec<(u8, u8)> {
    rows.host()
        .expect("expected host feature rows")
        .bytes()
        .chunks_exact(4)
        .map(|row| (row[0], row[1]))
        .collect()
}

fn options() -> Options {
    Options {
        max_tokens: 8,
        output_capacity: 4,
        context_limit: 32,
        vocabulary: 100,
        stop_tokens: BTreeSet::from([TokenId(99)]),
        suppressed_tokens: BTreeSet::new(),
        sampling: Sampling::Greedy,
        shaping: Shaping {
            temperature: 0.0,
            ..Default::default()
        },
        seed: 42,
        forced_quantum: 4,
        logprobs: false,
        method: MethodChoice::Plain,
        end_of_generation: EndOfGeneration::Stop,
        reasoning_budget: None,
    }
}

/// A generation made resident on fresh numerical state.
fn resident(mut generation: Generation) -> Generation {
    generation.resume_at(None).unwrap();
    generation
}

fn generation(constraint: Option<Box<dyn Constraint>>) -> Generation {
    resident(
        Generation::new(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            options(),
            constraint,
        )
        .unwrap(),
    )
}

/// Start a target round, checking it against the bound computed before it
/// started.
fn start(generation: Generation, allowance: usize) -> StartedRound {
    let bound = generation.publication_bound(allowance).unwrap();
    match generation.start_round(RequestId(1), allowance, FrontGrant::UpTo(0)) {
        Ok(RoundStart::Target(round)) => {
            assert!(round.round_publication_bound() <= bound);
            round
        }
        Ok(RoundStart::Method(..)) => panic!("expected a target round"),
        Err((_, error)) => panic!("{error}"),
    }
}

/// Start a round that returns method (drafter) work.
fn draft(generation: Generation, allowance: usize) -> (Generation, Vec<Operation>) {
    match generation.start_round(RequestId(1), allowance, FrontGrant::UpTo(0)) {
        Ok(RoundStart::Method(generation, operations)) => (generation, operations),
        Ok(RoundStart::Target(_)) => panic!("expected method work"),
        Err((_, error)) => panic!("{error}"),
    }
}

fn resolve(
    round: StartedRound,
    samples: &[u32],
    features: Option<FeatureRef>,
) -> (Generation, Vec<Operation>) {
    resolve_reading(round, samples, Vec::new(), features)
}

fn resolve_reading(
    round: StartedRound,
    samples: &[u32],
    logprobs: Vec<SelectionLogprobs>,
    features: Option<FeatureRef>,
) -> (Generation, Vec<Operation>) {
    let features = features.map(|features| {
        if round.round_forward().prime.as_ref().is_some_and(|prime| prime.boundary) {
            let boundary = FeatureRef::logical(features.domain().clone(), 1, 4).unwrap();
            BOUNDARY_ROWS.with(|rows| rows.borrow_mut().insert(boundary.clone(), round.round_forward().tokens.len() - 1));
            features.with_boundary(boundary).unwrap()
        } else { features }
    });
    let samples = samples.iter().copied().map(TokenId).collect::<Vec<_>>();
    let transition = round
        .prepare_round_transition(RequestId(1), &samples, logprobs, Vec::new(), features, &mut Rows)
        .unwrap();
    let (generation, effects) = round.commit(transition);
    (generation, effects.operations)
}

fn forward(round: &StartedRound) -> RoundForward {
    round.round_forward().clone()
}

fn prefill(generation: Generation, selected: u32) -> Generation {
    let allowance = generation.prompt().len();
    let round = start(generation, allowance);
    assert_eq!(round.round_forward().kind, WorkKind::Prefill);
    assert_eq!(round.round_forward().tokens, [TokenId(1), TokenId(2)]);
    assert_eq!(round.round_forward().selects.len(), 1);
    let (generation, effects) = resolve(round, &[selected], None);
    assert!(effects.is_empty());
    generation
}

#[derive(Clone)]
struct Grammar {
    accepted: Vec<TokenId>,
    forced: Vec<TokenId>,
    reject: Option<TokenId>,
}

impl Constraint for Grammar {
    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
    fn mask(&self) -> Result<Arc<[u32]>, String> {
        Ok(vec![u32::MAX; 4].into())
    }
    fn position(&self) -> usize {
        self.accepted.len()
    }
    fn stage(&self, tokens: &[TokenId]) -> Result<Box<dyn Constraint>, String> {
        if tokens.iter().any(|token| Some(*token) == self.reject) {
            return Err("grammar rejected token".into());
        }
        let mut accepted = self.accepted.clone();
        accepted.extend_from_slice(tokens);
        Ok(Box::new(Self {
            accepted,
            forced: self.forced.clone(),
            reject: self.reject,
        }))
    }
    fn forced(&self, limit: usize) -> Result<Vec<TokenId>, String> {
        Ok(self
            .forced
            .iter()
            .skip(self.accepted.len())
            .take(limit)
            .copied()
            .collect())
    }
}

#[test]
fn prefill_chunks_and_decode_share_the_round_protocol() {
    let first = start(generation(None), 1);
    assert_eq!(first.round_forward().kind, WorkKind::Prefill);
    assert!(first.round_forward().selects.is_empty());
    let (generation, _) = resolve(first, &[], None);
    assert_eq!(generation.resident_position(), 1);
    assert!(generation.generated().is_empty());

    let final_prefill = start(generation, 1);
    assert_eq!(final_prefill.round_forward().selects.len(), 1);
    let (generation, _) = resolve(final_prefill, &[10], None);
    let decode = start(generation, 4);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
    assert_eq!(decode.round_forward().tokens, [TokenId(10)]);
    let (generation, _) = resolve(decode, &[11], None);
    assert_eq!(generation.generated(), [TokenId(10), TokenId(11)]);
}

/// A prompt chunk plans the chunks after it, each following the one before:
/// at most the number asked, none past the stop, and none after the chunk
/// that selects the first token.
#[test]
fn a_prompt_chunk_plans_the_chunks_after_it() {
    let prompt = (1..=10).map(TokenId).collect::<Vec<_>>();
    let generation = resident(
        Generation::new(prompt, InputLayout::new(10, vec![]).unwrap(), options(), None).unwrap(),
    );
    let first = start(generation, 2);
    let spans = |planned: Vec<Operation>| {
        planned
            .into_iter()
            .map(|operation| match operation {
                Operation::Forward {
                    position,
                    tokens,
                    select,
                    ..
                } => (position, tokens.len(), select.len()),
                other => panic!("a planned chunk is a forward: {other:?}"),
            })
            .collect::<Vec<_>>()
    };
    let plan = |stop, chunks| spans(first.planned_prefill(RequestId(1), 3, stop, chunks).unwrap());
    assert_eq!(plan(None, 2), [(2, 3, 0), (5, 3, 0)]);
    // The last chunk selects the first token; nothing is planned past it.
    assert_eq!(plan(None, 8), [(2, 3, 0), (5, 3, 0), (8, 2, 1)]);
    assert_eq!(plan(Some(6), 8), [(2, 3, 0), (5, 1, 0)]);
    assert!(plan(None, 0).is_empty());
}

#[test]
fn a_request_reading_log_probabilities_publishes_each_selection_with_its_own() {
    let generation = resident(
        Generation::new(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            Options { logprobs: true, ..options() },
            Some(Box::new(Grammar {
                accepted: vec![],
                forced: vec![TokenId(10), TokenId(11)],
                reject: None,
            })),
        )
        .unwrap(),
    );
    let read = |selected| SelectionLogprobs { selected, top: vec![(TokenId(10), -0.5)] };
    let prefill = start(generation, 2);
    assert!(prefill.round_forward().demand.contains(Demand::LOGPROBS));
    assert!(prefill
        .prepare_round_transition(RequestId(1), &[TokenId(10)], Vec::new(), Vec::new(), None, &mut Rows)
        .is_err());
    let transition = prefill
        .prepare_round_transition(RequestId(1), &[TokenId(10)], vec![read(-0.25)], Vec::new(), None, &mut Rows)
        .unwrap();
    let (mut generation, _) = prefill.commit(transition);
    assert_eq!(
        generation.take(4).unwrap(),
        [OutputToken { index: 0, token: TokenId(10), logprobs: Some(read(-0.25)) }]
    );
}

#[test]
fn forced_prefill_and_decode_are_committed_rounds_without_selection() {
    let generation = generation(Some(Box::new(Grammar {
        accepted: vec![],
        forced: vec![TokenId(10), TokenId(11), TokenId(12)],
        reject: None,
    })));
    let prefill = start(generation, 2);
    assert!(prefill.round_forward().selects.is_empty());
    let (mut generation, _) = resolve(prefill, &[], None);
    generation.take(4).unwrap();
    let forced = start(generation, 4);
    assert_eq!(forced.round_forward().kind, WorkKind::Decode);
    assert!(forced.round_forward().selects.is_empty());
    assert_eq!(forced.round_forward().tokens, [TokenId(10), TokenId(11)]);
    let (generation, _) = resolve(forced, &[], None);
    assert_eq!(
        generation.generated(),
        [TokenId(10), TokenId(11), TokenId(12)]
    );
}

#[test]
fn forced_runs_include_the_first_stop_and_never_commit_rows_past_it() {
    let generation = generation(Some(Box::new(Grammar {
        accepted: vec![],
        forced: vec![TokenId(10), TokenId(99), TokenId(12)],
        reject: None,
    })));
    let (mut generation, _) = resolve(start(generation, 2), &[], None);
    generation.take(4).unwrap();

    let forced = start(generation, 4);
    assert_eq!(forced.round_forward().tokens, [TokenId(10)]);
    assert_eq!(forced.round_forward().committed, 1);
    let (generation, _) = resolve(forced, &[], None);
    assert_eq!(generation.generated(), [TokenId(10), TokenId(99)]);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(generation.resident_position(), 3);
}

#[test]
fn output_credit_and_stop_refuse_the_next_round() {
    let mut generation = prefill(generation(None), 10);
    for token in [11, 12, 13] {
        (generation, _) = resolve(start(generation, 1), &[token], None);
    }
    // Full output refuses a round, and the refusal returns the generation.
    assert!(generation.publication_bound(1).is_err());
    let Err((mut generation, _)) = generation.start_round(RequestId(1), 1, FrontGrant::UpTo(0)) else {
        panic!("full output refuses a round")
    };
    assert_eq!(generation.take(4).unwrap().len(), 4);
    let (generation, _) = resolve(start(generation, 1), &[99], None);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Stop));
    assert!(generation.publication_bound(1).is_err());
    assert!(generation.start_round(RequestId(1), 1, FrontGrant::UpTo(0)).is_err());
}

#[test]
fn prepared_transition_does_not_change_live_generation_until_commit() {
    let generation = generation(Some(Box::new(Grammar {
        accepted: vec![],
        forced: vec![],
        reject: Some(TokenId(12)),
    })));
    let round = start(generation, 2);
    assert!(
        round
            .prepare_round_transition(RequestId(1), &[TokenId(12)], Vec::new(), Vec::new(), None, &mut Rows)
            .is_err()
    );
    assert_eq!(round.generation().finish_reason(), None);
    assert_eq!(round.generation().resident_position(), 0);

    let prepared = round
        .prepare_round_transition(RequestId(1), &[TokenId(10)], Vec::new(), Vec::new(), None, &mut Rows)
        .unwrap();
    assert_eq!(prepared.decision().accepted_rows, 2);
    drop(prepared);
    assert_eq!(round.generation().resident_position(), 0);
    assert!(round.generation().generated().is_empty());

    let prepared = round
        .prepare_round_transition(RequestId(1), &[TokenId(10)], Vec::new(), Vec::new(), None, &mut Rows)
        .unwrap();
    let (generation, effects) = round.commit(prepared);
    assert!(effects.operations.is_empty());
    assert_eq!(generation.generated(), [TokenId(10)]);
    assert_eq!(generation.resident_position(), 2);
}

/// A started round round-trips: start, prepare and commit return the
/// generation, which starts the next round from the committed state.
#[test]
fn a_started_round_commits_back_into_its_generation() {
    let round = start(generation(None), 2);
    assert_eq!(round.generation().resident_position(), 0);
    let prepared = round
        .prepare_round_transition(RequestId(1), &[TokenId(10)], Vec::new(), Vec::new(), None, &mut Rows)
        .unwrap();
    let (generation, effects) = round.commit(prepared);
    assert!(effects.operations.is_empty());
    assert_eq!(generation.resident_position(), 2);
    assert_eq!(generation.accepted_position(), 3);
    assert_eq!(generation.generated(), [TokenId(10)]);
    assert_eq!(generation.output_len(), 1);
    assert!(generation.method_checkpoint().is_ok());
    let decode = start(generation, 1);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
    assert_eq!(decode.round_forward().tokens, [TokenId(10)]);
}

#[test]
fn cancellation_reconciles_the_round_without_committing_or_publishing_it() {
    let generation = start(generation(None), 2).cancel();
    assert_eq!(generation.resident_position(), 0);
    assert!(generation.generated().is_empty());
    assert_eq!(generation.finish_reason(), Some(FinishReason::Cancelled));
    assert!(generation.start_round(RequestId(1), 1, FrontGrant::UpTo(0)).is_err());
}

#[test]
fn failure_discards_the_round_and_finishes_failed() {
    let generation = start(prefill(generation(None), 10), 1).fail();
    assert_eq!(generation.resident_position(), 2);
    assert_eq!(generation.generated(), [TokenId(10)]);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Failed));
}

#[test]
fn eviction_discards_suspended_work_and_replays_through_rounds() {
    let mut generation = prefill(generation(None), 10);
    generation.take(4).unwrap();
    let generation = start(generation, 1).evicted().unwrap();
    assert!(!generation.is_resident());
    let Err((mut generation, _)) = generation.start_round(RequestId(1), 1, FrontGrant::UpTo(0)) else {
        panic!("a non-resident generation starts no round")
    };
    generation.resume_at(None).unwrap();
    for _ in 0..2 {
        let replay = start(generation, 1);
        assert_eq!(replay.round_forward().kind, WorkKind::Replay);
        (generation, _) = resolve(replay, &[], None);
    }
    assert_eq!(generation.resident_position(), 2);
    assert_eq!(generation.generated(), [TokenId(10)]);
    let decode = start(generation, 1);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
}

/// Evicting a started round rewinds exactly as evicting its generation
/// between rounds: to the numerical prefix held before the round, keeping
/// accepted history and output.
#[test]
fn evicting_a_started_round_rewinds_to_its_numerical_prefix() {
    let between = {
        let mut generation = prefill(generation(None), 10);
        generation.evicted().unwrap();
        generation
    };
    let started = start(prefill(generation(None), 10), 1).evicted().unwrap();
    for generation in [&between, &started] {
        assert!(!generation.is_resident());
        assert_eq!(generation.resident_position(), 2);
        assert_eq!(generation.accepted_position(), 3);
        assert_eq!(generation.resume_bound(), 3);
        assert_eq!(generation.generated(), [TokenId(10)]);
        assert_eq!(generation.output_len(), 1);
        assert_eq!(generation.finish_reason(), None);
    }
    let mut generation = started;
    generation.resume_at(None).unwrap();
    // Replay stops at the two consumed prompt rows; the accepted successor
    // remains the next decode's input.
    let replay = start(generation, 4);
    assert_eq!(replay.round_forward().kind, WorkKind::Replay);
    assert_eq!(replay.round_forward().tokens, [TokenId(1), TokenId(2)]);
    let (generation, _) = resolve(replay, &[], None);
    assert_eq!(forward(&start(generation, 1)).tokens, [TokenId(10)]);
}

#[test]
fn eviction_resumes_from_a_retained_prefix_and_replays_the_rest() {
    let mut generation = prefill(generation(None), 10);
    let checkpoint = generation.method_checkpoint().unwrap();
    generation.evicted().unwrap();
    // Accepted input includes the sampled successor, while the numerical
    // prefix still ends at the two consumed prompt rows. The row the next
    // decode samples from bounds a resumed prefix.
    assert_eq!(generation.resume_bound(), 3);
    assert!(generation.resume_at(Some((3, &checkpoint))).is_err());
    generation.resume_at(Some((1, &checkpoint))).unwrap();
    assert!(generation.resume_at(Some((1, &checkpoint))).is_err());
    assert_eq!(generation.resident_position(), 1);
    assert_eq!(generation.detailed_usage().cached_tokens, 0);
    let replay = start(generation, 4);
    assert_eq!(replay.round_forward().kind, WorkKind::Replay);
    assert_eq!(replay.round_forward().tokens, [TokenId(2)]);
    let (generation, _) = resolve(replay, &[], None);
    assert_eq!(generation.resident_position(), 2);
    assert_eq!(generation.generated(), [TokenId(10)]);
    let decode = start(generation, 1);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
}

/// A request evicted after it decoded, then resumed from a prefix inside its
/// prompt, replays the prompt's tail and its generated rows in separate
/// rounds: the executor admits target rows only within, or wholly past, the
/// prepared input.
#[test]
fn replay_from_a_prompt_prefix_stops_at_the_prompt_end() {
    let mut generation = prefill(generation(None), 10);
    let checkpoint = generation.method_checkpoint().unwrap();
    let decode = start(generation, 1);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
    (generation, _) = resolve(decode, &[11], None);
    assert_eq!(generation.resident_position(), 3);
    generation.evicted().unwrap();
    generation.resume_at(Some((1, &checkpoint))).unwrap();
    let replay = start(generation, 4);
    assert_eq!(replay.round_forward().kind, WorkKind::Replay);
    assert_eq!(replay.round_forward().tokens, [TokenId(2)]);
    let (generation, _) = resolve(replay, &[], None);
    assert_eq!(generation.resident_position(), 2);
    let replay = start(generation, 4);
    assert_eq!(replay.round_forward().kind, WorkKind::Replay);
    assert_eq!(replay.round_forward().tokens, [TokenId(10)]);
    let (generation, _) = resolve(replay, &[], None);
    assert_eq!(generation.resident_position(), 3);
    assert_eq!(generation.generated(), [TokenId(10), TokenId(11)]);
    let decode = start(generation, 1);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
    assert_eq!(decode.round_forward().tokens, [TokenId(11)]);
}

#[test]
fn eviction_mid_replay_preserves_reconciliation_target_and_clamps_cached_tokens() {
    let mut generation = prefill(generation(None), 10);
    let checkpoint = generation.method_checkpoint().unwrap();
    let (mut generation, _) = resolve(start(generation, 1), &[11], None);
    let (mut generation, _) = resolve(start(generation, 1), &[12], None);
    assert_eq!(generation.resident_position(), 4);

    // Evict, start replaying from zero, and evict again mid-replay.
    generation.evicted().unwrap();
    generation.resume_at(None).unwrap();
    let replay = start(generation, 1);
    assert_eq!(replay.round_forward().kind, WorkKind::Replay);
    assert_eq!(replay.round_forward().tokens, [TokenId(1)]);
    let (mut generation, _) = resolve(replay, &[], None);
    assert_eq!(generation.resident_position(), 1);
    generation.evicted().unwrap();

    // Resuming at a generated position past the 2-token prompt must keep the
    // original reconciliation target (4) and never report cached_tokens > prompt.len().
    generation.resume_at(Some((3, &checkpoint))).unwrap();
    assert_eq!(generation.resident_position(), 3);
    assert!(generation.detailed_usage().cached_tokens <= 2);

    let replay = start(generation, 4);
    assert_eq!(replay.round_forward().kind, WorkKind::Replay);
    assert_eq!(replay.round_forward().tokens, [TokenId(11)]);
    let (generation, _) = resolve(replay, &[], None);
    assert_eq!(generation.resident_position(), 4);
    let decode = start(generation, 1);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
    assert_eq!(decode.round_forward().tokens, [TokenId(12)]);
}

/// An admitted MTP generation that is not yet resident.
fn mtp_fresh(prompt: &[u32], proposals: u8) -> Generation {
    mtp_configured(prompt, proposals, options())
}

fn mtp_configured(prompt: &[u32], proposals: u8, mut configured: Options) -> Generation {
    configured.method = MethodChoice::Mtp { proposals };
    Generation::new_with_method(
        prompt.iter().copied().map(TokenId).collect(),
        InputLayout::new(prompt.len(), vec![]).unwrap(),
        configured,
        None,
        Arc::new(Mtp::new("fixture", usize::from(proposals)).unwrap()),
    )
    .unwrap()
}

fn mtp_generation(prompt: &[u32], proposals: u8) -> Generation {
    resident(mtp_fresh(prompt, proposals))
}

fn head_parts(operation: &Operation) -> (Vec<TokenId>, Vec<(u8, u8)>, usize, Vec<SelectSpec>) {
    let Operation::Head {
        tokens,
        conditioning,
        position,
        proposals,
        ..
    } = operation
    else {
        panic!("expected a head transaction")
    };
    (
        tokens.clone(),
        row_ids(conditioning),
        *position,
        proposals.clone(),
    )
}

/// Reconcile a head transaction as the service does.
fn reconcile_head(generation: &mut Generation, operation: &Operation, proposals: &[(u32, u8)]) {
    reconcile_confident_head(generation, operation, proposals, None);
}

/// Reconcile a head transaction that gives its confidence in each proposal.
fn reconcile_confident_head(
    generation: &mut Generation,
    operation: &Operation,
    proposals: &[(u32, u8)],
    confidence: Option<Vec<f32>>,
) {
    let outcome = Outcome::Head {
        proposals: proposals
            .iter()
            .map(|&(token, status)| match status {
                0 => Selected::Token(TokenId(token)),
                1 => Selected::Empty,
                2 => Selected::NonFinite,
                3 => Selected::Declined,
                other => panic!("invalid test selection status {other}"),
            })
            .collect(),
        confidence,
    };
    let transition = generation
        .prepare_method_transition(operation, &outcome)
        .unwrap();
    let Operation::Head { tokens, .. } = operation else {
        unreachable!()
    };
    assert_eq!(transition.decision().accepted_rows, tokens.len());
    generation.commit_method_transition(transition);
}

/// Both target-conditioned drafters over `prompt`, resident on fresh state.
fn drafters(prompt: &[u32], proposals: u8) -> [Generation; 2] {
    [
        mtp_generation(prompt, proposals),
        dflash_generation(prompt, proposals),
    ]
}

/// A prompt chunk's drafter entry run on the device behind the chunk: its
/// tokens, drafter position and the position the first draft anchors at.
fn primed(round: &StartedRound) -> Option<(Vec<TokenId>, usize, usize)> {
    round
        .round_forward()
        .prime
        .as_ref()
        .map(|prime| (prime.tokens.clone(), prime.position, prime.draft_from))
}

/// A drafter's generation after the device-primed prefill of its two-row
/// prompt: the chunk's entry pairs 2 with its first row behind the chunk, no
/// drafter transaction follows it, and the first draft is started.
fn drafting(generation: Generation) -> (Generation, Operation) {
    let round = start(generation, 2);
    assert_eq!(primed(&round), Some((vec![TokenId(2)], 0, 2)));
    let (mut generation, effects) = resolve(round, &[10], Some(feature(1)));
    assert!(effects.is_empty());
    generation.take(4).unwrap();
    let (generation, draft) = draft(generation, 4);
    let [draft] = <[Operation; 1]>::try_from(draft).unwrap();
    let Operation::Head { phase, .. } = &draft else {
        panic!("a draft is a head transaction")
    };
    assert_eq!(*phase, magnitude_executor::HeadPhase::Generation);
    (generation, draft)
}

/// Prompt chunks enter the drafter on the device, behind each chunk: every
/// following prompt token with the chunk row before it. No drafter
/// transaction follows a chunk, and the anchor waits for the first draft.
#[test]
fn prompt_chunks_prime_the_drafter_on_the_device_and_keep_the_anchor() {
    for generation in drafters(&[1, 2, 3], 2) {
        let round = start(generation, 2);
        let boundary = round.round_forward().prime.as_ref().unwrap().boundary;
        assert_eq!(primed(&round), Some((if boundary { vec![TokenId(2)] } else { vec![TokenId(2), TokenId(3)] }, 0, 2)));
        let (generation, effects) = resolve(round, &[], Some(feature(5)));
        assert!(effects.is_empty());
        // Final chunk: row 3 selects 10. No prompt token follows it, so it
        // has no entry; the anchor (10, f6.0) waits for the first draft.
        let round = start(generation, 1);
        assert_eq!(primed(&round), if boundary { Some((vec![TokenId(3)], 1, 3)) } else { None });
        let (mut generation, effects) = resolve(round, &[10], Some(feature(6)));
        assert!(effects.is_empty());
        generation.take(4).unwrap();
        let (_, draft) = draft(generation, 4);
        let (tokens, rows, position, proposals) = head_parts(&draft[0]);
        assert_eq!(
            (tokens, rows, position),
            (vec![TokenId(10)], vec![(6, 0)], 2)
        );
        // Proposal selections share the target's keys at the same output rows.
        assert_eq!(
            proposals
                .iter()
                .map(|select| (select.position, select.domain))
                .collect::<Vec<_>>(),
            [(1, 0), (2, 0)]
        );
    }
}

/// Replayed history has no prompt chunk to follow on the device: the
/// drafter enters it by a transaction after the replayed round, leaving the
/// last row's feature open for the token after it.
#[test]
fn replayed_history_enters_the_drafter_by_transactions() {
    for generation in drafters(&[1, 2], 2) {
        let (mut generation, _) = resolve(start(generation, 2), &[10], Some(feature(1)));
        generation.evicted().unwrap();
        generation.resume_at(None).unwrap();
        let replay = start(generation, 4);
        assert_eq!(replay.round_forward().kind, WorkKind::Replay);
        assert_eq!(replay.round_forward().tokens, [TokenId(1), TokenId(2)]);
        assert_eq!(primed(&replay), None);
        let (mut generation, effects) = resolve(replay, &[], Some(feature(7)));
        let [head] = effects.as_slice() else {
            panic!("a replayed round enters its complete pairs")
        };
        assert!(matches!(
            head,
            Operation::Head {
                phase: magnitude_executor::HeadPhase::Priming { .. },
                ..
            }
        ));
        let (tokens, rows, position, proposals) = head_parts(head);
        assert_eq!(
            (tokens, rows, position),
            (vec![TokenId(2)], vec![(7, 0)], 0)
        );
        assert!(proposals.is_empty());
        reconcile_head(&mut generation, head, &[]);
        // The open feature f7.1 selected the accepted successor, the next
        // decode's input.
        assert_eq!(forward(&start(generation, 1)).tokens, [TokenId(10)]);
    }
}

/// An MTP generation after its prefill, with its first draft started.
fn mtp_drafting(proposals: u8) -> (Generation, Operation) {
    let (generation, draft) = drafting(mtp_generation(&[1, 2], proposals));
    let Operation::Head { form, .. } = &draft else {
        unreachable!()
    };
    assert_eq!(*form, magnitude_executor::DraftForm::Chained);
    (generation, draft)
}

#[test]
fn verification_accepts_the_matching_prefix_and_re_enters_accepted_rows() {
    use magnitude_generation::{DraftHistory, DraftRoundState};
    let (head, drafted) = DraftRoundState::new(DraftHistory::Own, 4, 1, 1, false)
        .unwrap()
        .proposing(3)
        .unwrap();
    let successor = drafted.observed(3).unwrap().successor;
    let (mut generation, first) = mtp_drafting(3);
    let (entered, _, position, proposed) = head_parts(&first);
    let head = head.unwrap();
    assert_eq!(
        (entered.len(), position, proposed.len()),
        (head.entry_rows, head.position, head.generated)
    );
    reconcile_head(&mut generation, &first, &[(11, 0), (12, 0), (13, 0)]);
    let verify = start(generation, 4);
    assert_eq!(verify.round_forward().kind, WorkKind::Verify);
    assert_eq!(verify.round_forward().tokens.len(), head.generated + 1);
    assert_eq!(
        verify.round_forward().tokens,
        [TokenId(10), TokenId(11), TokenId(12), TokenId(13)]
    );
    // The target agrees on 11 and 12 and samples 20 after them.
    let (mut generation, effects) = resolve(verify, &[11, 12, 20, 30], Some(feature(2)));
    assert!(effects.is_empty());
    assert_eq!(
        generation.generated(),
        [TokenId(10), TokenId(11), TokenId(12), TokenId(20)]
    );
    assert_eq!(generation.resident_position(), 5);
    assert_eq!(
        generation.resident_position(),
        successor.target_position().unwrap()
    );
    assert_eq!(generation.detailed_usage().draft_n, 3);
    assert_eq!(generation.detailed_usage().draft_n_accepted, 2);
    generation.take(4).unwrap();
    // The next draft enters every accepted row with its target feature and
    // anchors on the bonus token: (11, f2.0), (12, f2.1), (20, f2.2).
    let (_, next) = draft(generation, 4);
    let (tokens, rows, position, _) = head_parts(&next[0]);
    assert_eq!(tokens, [TokenId(11), TokenId(12), TokenId(20)]);
    assert_eq!(rows, [(2, 0), (2, 1), (2, 2)]);
    assert_eq!(position, 2);
    assert_eq!(
        (position, tokens.len()),
        (successor.position(), successor.pending_rows())
    );
}

#[test]
fn a_verification_reading_log_probabilities_publishes_each_accepted_row_with_its_own() {
    let read = |selected| SelectionLogprobs { selected, top: vec![(TokenId(10), -0.5)] };
    let generation = resident(mtp_configured(&[1, 2], 3, Options { logprobs: true, ..options() }));
    let prefill = start(generation, 2);
    assert!(prefill.round_forward().demand.contains(Demand::LOGPROBS));
    let (mut generation, _) = resolve_reading(prefill, &[10], vec![read(-0.1)], Some(feature(1)));
    generation.take(4).unwrap();
    let (mut generation, first) = draft(generation, 4);
    reconcile_head(&mut generation, &first[0], &[(11, 0), (12, 0), (13, 0)]);
    let verify = start(generation, 4);
    assert_eq!(verify.round_forward().kind, WorkKind::Verify);
    assert!(verify.round_forward().demand.contains(Demand::LOGPROBS));
    let (mut generation, _) = resolve_reading(
        verify,
        &[11, 12, 20, 30],
        vec![read(-1.0), read(-2.0), read(-3.0), read(-4.0)],
        Some(feature(2)),
    );
    assert_eq!(
        generation.take(4).unwrap(),
        [
            OutputToken { index: 1, token: TokenId(11), logprobs: Some(read(-1.0)) },
            OutputToken { index: 2, token: TokenId(12), logprobs: Some(read(-2.0)) },
            OutputToken { index: 3, token: TokenId(20), logprobs: Some(read(-3.0)) },
        ]
    );
}

#[test]
fn proposals_stop_at_a_failed_selection_or_a_stop_token() {
    let (mut generation, first) = mtp_drafting(3);
    reconcile_head(&mut generation, &first, &[(11, 0), (99, 0), (13, 0)]);
    assert_eq!(
        start(generation, 4).round_forward().tokens,
        [TokenId(10), TokenId(11)]
    );

    let (mut failed, first) = mtp_drafting(3);
    reconcile_head(&mut failed, &first, &[(11, 0), (0, 1), (13, 0)]);
    assert_eq!(
        start(failed, 4).round_forward().tokens,
        [TokenId(10), TokenId(11)]
    );
}

#[test]
fn nonfinite_draft_selection_fails_while_empty_and_declined_truncate() {
    // Empty and Declined truncate proposals normally.
    for terminator in [Selected::Empty, Selected::Declined] {
        let (mut generation, first) = mtp_drafting(3);
        let outcome = Outcome::Head {
            proposals: vec![
                Selected::Token(TokenId(11)),
                terminator,
                Selected::Token(TokenId(13)),
            ],
            confidence: None,
        };
        let transition = generation
            .prepare_method_transition(&first, &outcome)
            .expect("empty and declined terminate speculation cleanly");
        generation.commit_method_transition(transition);
        assert_eq!(
            start(generation, 4).round_forward().tokens,
            [TokenId(10), TokenId(11)]
        );
    }

    // NonFinite at position 0 or after an earlier Empty/Declined slot returns Err.
    for proposals in [
        vec![
            Selected::NonFinite,
            Selected::Token(TokenId(12)),
            Selected::Token(TokenId(13)),
        ],
        vec![
            Selected::Token(TokenId(11)),
            Selected::Declined,
            Selected::NonFinite,
        ],
        vec![
            Selected::Token(TokenId(11)),
            Selected::Empty,
            Selected::NonFinite,
        ],
    ] {
        let (generation, first) = mtp_drafting(3);
        let outcome = Outcome::Head {
            proposals: proposals.clone(),
            confidence: None,
        };
        assert!(
            generation.prepare_method_transition(&first, &outcome).is_err(),
            "nonfinite draft selection must fail: {proposals:?}"
        );
        assert!(
            magnitude_generation::drafted_chain(&proposals).is_err(),
            "drafted_chain must reject nonfinite selection: {proposals:?}"
        );
    }
}

#[test]
fn checkpoints_carry_host_rows_and_restore_at_their_target_boundary() {
    let source = mtp_generation(&[1, 2], 2);
    let (mut source, effects) = resolve(start(source, 2), &[10], Some(feature(3)));
    assert!(effects.is_empty());
    let checkpoint = source.method_checkpoint().unwrap();
    assert_eq!(checkpoint.retained_bytes(), 4);
    let MethodCheckpoint::Mtp(state) = &checkpoint else {
        panic!("MTP checkpoint")
    };
    // Head row 0 entered behind the chunk, the anchor pending: two target
    // rows.
    assert_eq!((state.position(), state.target_rows()), (1, 2));
    let mut fresh = mtp_fresh(&[1, 2, 7], 2);
    assert!(fresh.resume_at(Some((1, &checkpoint))).is_err());
    fresh.resume_at(Some((2, &checkpoint))).unwrap();
    assert_eq!(fresh.resident_position(), 2);
    // A checkpoint needs reconciled method work.
    source.take(4).unwrap();
    let (source, _) = draft(source, 4);
    assert!(source.method_checkpoint().is_err());
}

/// A restored open feature belongs to the resumed anchor, not to the last
/// complete pending pair. Drafting must wait until the anchor's plain
/// target round supplies its successor and closes that feature.
#[test]
fn restored_pending_pairs_do_not_draft_before_the_open_anchor_is_closed() {
    let (mut generation, first) = mtp_drafting(3);
    reconcile_head(&mut generation, &first, &[(11, 0), (12, 0), (13, 0)]);
    let (mut generation, effects) =
        resolve(start(generation, 4), &[11, 12, 20, 30], Some(feature(2)));
    assert!(effects.is_empty());
    generation.take(4).unwrap();
    let checkpoint = generation.method_checkpoint().unwrap();
    let MethodCheckpoint::Mtp(state) = &checkpoint else {
        panic!("MTP checkpoint")
    };
    assert_eq!(
        (state.position(), state.target_rows(), state.retained_bytes()),
        (2, 5, 12)
    );
    generation.evicted().unwrap();
    generation.resume_at(Some((5, &checkpoint))).unwrap();
    // Even a grant sufficient for the configured draft must execute the
    // actual resumed anchor rather than draft from pending token 12.
    let round = start(generation, 4);
    assert_eq!(round.round_forward().kind, WorkKind::Decode);
    assert_eq!(round.round_forward().tokens, [TokenId(20)]);
    let (generation, effects) = resolve(round, &[21], Some(feature(3)));
    assert!(effects.is_empty());
    assert_eq!(generation.resident_position(), 6);
    let MethodCheckpoint::Mtp(state) = generation.method_checkpoint().unwrap() else {
        panic!("MTP checkpoint")
    };
    assert_eq!(
        (state.position(), state.target_rows(), state.retained_bytes()),
        (2, 6, 16)
    );
}

#[test]
fn mtp_choice_requires_an_injected_factory() {
    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals: 2 };
    assert!(
        Generation::new(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            configured,
            None,
        )
        .is_err()
    );
}

struct PrimeMethod {
    calls: Arc<Mutex<Vec<(Vec<TokenId>, Option<TokenId>)>>>,
}
impl Method for PrimeMethod {
    fn identity(&self) -> &str {
        "mtp:prime-fixture:1"
    }
    fn capability(&self) -> MethodChoice {
        MethodChoice::Mtp { proposals: 1 }
    }
    fn requires(&self) -> MethodRequirements {
        MethodRequirements {
            prefill_demand: Demand::FEATURES,
            closing_demand: Demand::NONE,
            verify_demand: Demand::FEATURES,
            head: true,
        }
    }
    fn embeds_prompt_tokens(&self) -> bool {
        true
    }
    fn proposals(&self) -> usize {
        1
    }
    fn create(
        &self,
        _checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Box<dyn MethodState>, String> {
        Ok(Box::new(PrimeState {
            calls: self.calls.clone(),
        }))
    }
}
#[derive(Clone)]
struct PrimeState {
    calls: Arc<Mutex<Vec<(Vec<TokenId>, Option<TokenId>)>>>,
}
impl MethodState for PrimeState {
    fn fork_transition(&self) -> Box<dyn MethodState> {
        Box::new(self.clone())
    }
    fn device_priming(&self) -> Option<DevicePriming> {
        None
    }
    fn prime(
        &mut self,
        _: RequestId,
        tokens: &[TokenId],
        next: Option<TokenId>,
        _features: Option<FeatureRef>,
        _draft_from: usize,
        _primed: Option<usize>,
        _: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        self.calls.lock().unwrap().push((tokens.to_vec(), next));
        Ok(MethodEffects::default())
    }
    fn propose(&mut self, _: RequestId, _: &[SelectSpec]) -> Propose {
        Propose::empty()
    }
    fn observe(
        &mut self,
        _: RequestId,
        _: Verification<'_>,
        _: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        Ok(MethodEffects::default())
    }
    fn reconcile(&mut self, _: &Operation, _: Outcome) -> Result<(), String> {
        Ok(())
    }
    fn checkpoint(&self) -> Result<MethodCheckpoint, MethodCheckpointError> {
        Ok(MethodCheckpoint::Plain)
    }
    fn evict(&mut self) {}
    fn reclaimable(&self) -> u64 {
        0
    }
}

#[test]
fn every_prefill_chunk_primes_the_method_with_its_selected_successor() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals: 1 };
    let mut generation = Generation::new_with_method(
        vec![TokenId(1), TokenId(2)],
        InputLayout::new(2, vec![]).unwrap(),
        configured,
        None,
        Arc::new(PrimeMethod {
            calls: calls.clone(),
        }),
    )
    .unwrap();
    generation.resume_at(None).unwrap();

    let (generation, _) = resolve(start(generation, 1), &[], Some(feature(1)));
    resolve(start(generation, 1), &[10], Some(feature(2)));
    assert_eq!(
        *calls.lock().unwrap(),
        vec![
            (vec![TokenId(1)], None),
            (vec![TokenId(2)], Some(TokenId(10)))
        ]
    );
}

#[test]
fn retained_prefix_restores_position_into_a_fresh_extended_prompt() {
    let prompt = (0..64).map(TokenId).collect::<Vec<_>>();
    let mut configured = options();
    configured.context_limit = 128;
    configured.vocabulary = 256;
    let grammar = || {
        Box::new(Grammar {
            accepted: vec![],
            forced: vec![],
            reject: None,
        }) as Box<dyn Constraint>
    };
    let source = resident(
        Generation::new(
            prompt.clone(),
            InputLayout::new(prompt.len(), vec![]).unwrap(),
            configured.clone(),
            Some(grammar()),
        )
        .unwrap(),
    );
    let round = start(source, prompt.len());
    assert_eq!(round.round_forward().tokens, prompt);
    let (source, _) = resolve(round, &[70], None);
    assert_eq!(source.resident_position(), 64);
    assert_eq!(source.generated(), [TokenId(70)]);
    assert_eq!(source.constraint_position(), Some(1));
    assert_eq!(source.output_len(), 1);
    let checkpoint = source.method_checkpoint().unwrap();
    let mut extended = prompt;
    extended.extend([TokenId(80), TokenId(81)]);
    let mut fresh = Generation::new(
        extended.clone(),
        InputLayout::new(extended.len(), vec![]).unwrap(),
        configured,
        Some(grammar()),
    )
    .unwrap();
    fresh.resume_at(Some((64, &checkpoint))).unwrap();
    assert_eq!(fresh.prompt(), extended);
    assert_eq!(fresh.resident_position(), 64);
    assert_eq!(fresh.accepted_position(), 64);
    assert_eq!(fresh.detailed_usage().cached_tokens, 64);
    assert!(fresh.generated().is_empty());
    assert_eq!(fresh.output_len(), 0);
    assert_eq!(fresh.constraint_position(), Some(0));
    assert_eq!(fresh.method_identity(), "plain");
}

#[test]
fn retained_prefix_requires_an_exact_layout_boundary() {
    let prompt = (0..66).map(TokenId).collect::<Vec<_>>();
    let layout = InputLayout::new(
        prompt.len(),
        vec![InputSpan {
            start: 63,
            end: 66,
            identity: "image".into(),
            boundaries: BoundaryRule::Indivisible,
            language_history: false,
        }],
    )
    .unwrap();
    let mut configured = options();
    configured.context_limit = 128;
    configured.vocabulary = 256;
    let mut fresh = Generation::new(prompt, layout, configured, None).unwrap();
    assert!(
        fresh
            .resume_at(Some((64, &MethodCheckpoint::Plain)))
            .is_err()
    );
    assert!(!fresh.is_resident());
    assert_eq!(fresh.resident_position(), 0);
    assert_eq!(fresh.detailed_usage().cached_tokens, 0);
}

#[test]
fn staged_causal_reconciliation_advances_after_finished_prefill() {
    let prompt = (0..64).map(TokenId).collect::<Vec<_>>();
    let mut configured = options();
    configured.max_tokens = 1;
    configured.context_limit = 128;
    configured.vocabulary = 256;
    let mut generation = Generation::new(
        prompt.clone(),
        InputLayout::new(prompt.len(), vec![]).unwrap(),
        configured,
        None,
    )
    .unwrap();
    generation.resume_at(None).unwrap();
    let round = start(generation, 64);
    let transition = round
        .prepare_round_transition(RequestId(1), &[TokenId(70)], Vec::new(), Vec::new(), None, &mut Rows)
        .unwrap();
    assert_eq!(transition.decision().accepted_rows, 64);
    let (generation, _) = round.commit(transition);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Length));
    assert_eq!(generation.pending_reconciliation().unwrap().end, 65);
    let Ok(reconciliation) = generation.start_reconciliation(1) else {
        panic!("pending reconciliation starts")
    };
    let forward = reconciliation.round_forward();
    assert_eq!(forward.kind, WorkKind::Replay);
    assert_eq!(forward.tokens, [TokenId(70)]);
    assert!(forward.selects.is_empty());
    assert_eq!(reconciliation.round_publication_bound(), 0);
    let transition = reconciliation
        .prepare_round_transition(RequestId(1), &[], Vec::new(), Vec::new(), None, &mut Rows)
        .unwrap();
    assert_eq!(transition.decision().accepted_rows, 1);
    let (generation, _) = reconciliation.commit(transition);
    assert_eq!(generation.resident_position(), 65);
    assert!(generation.pending_reconciliation().is_none());
    assert_eq!(generation.generated(), [TokenId(70)]);
    assert_eq!(generation.output_len(), 1);
}

#[test]
fn a_reply_that_reaches_the_context_end_owes_no_row_past_it() {
    // The successor sampled from the last context row is accepted but never
    // needs a row of its own, so the generation owes no reconciliation for it.
    let mut configured = options();
    configured.context_limit = 4;
    let generation = resident(
        Generation::new(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            configured,
            None,
        )
        .unwrap(),
    );
    let generation = prefill(generation, 10);
    let (generation, _) = resolve(start(generation, 4), &[11], None);
    let (generation, _) = resolve(start(generation, 4), &[12], None);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Context));
    assert_eq!(generation.resident_position(), 4);
    assert_eq!(generation.accepted_position(), 5);
    assert_eq!(generation.pending_reconciliation(), None);
    assert!(generation.start_reconciliation(4).is_err());
}

#[test]
fn unbounded_max_tokens_reports_context_while_explicit_limit_reports_length() {
    // With max_tokens set to the unbounded sentinel (i32::MAX), exhausting the
    // served context finishes with FinishReason::Context.
    let mut unbounded = options();
    unbounded.context_limit = 4;
    unbounded.max_tokens = i32::MAX as usize;
    let generation = resident(
        Generation::new(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            unbounded,
            None,
        )
        .unwrap(),
    );
    let generation = prefill(generation, 10);
    let (generation, _) = resolve(start(generation, 4), &[11], None);
    let (generation, _) = resolve(start(generation, 4), &[12], None);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Context));

    // With an explicit max_tokens reached before the context ends, it finishes
    // with FinishReason::Length.
    let mut bounded = options();
    bounded.context_limit = 4;
    bounded.max_tokens = 2;
    let generation = resident(
        Generation::new(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            bounded,
            None,
        )
        .unwrap(),
    );
    let generation = prefill(generation, 10);
    let (generation, _) = resolve(start(generation, 4), &[11], None);
    assert_eq!(generation.finish_reason(), Some(FinishReason::Length));
}

#[test]
fn ignored_end_of_generation_masks_stop_tokens_from_every_selection() {
    let mut configured = options();
    configured.end_of_generation = EndOfGeneration::Suppress;
    let mut generation = Generation::new(
        vec![TokenId(1), TokenId(2)],
        InputLayout::new(2, vec![]).unwrap(),
        configured,
        None,
    )
    .unwrap();
    generation.resume_at(None).unwrap();
    let round = start(generation, 2);
    let mask = round.round_forward().selects[0]
        .mask
        .clone()
        .expect("suppression masks selection");
    assert_eq!(mask[99 / 32] & (1 << (99 % 32)), 0);
    assert_ne!(mask[98 / 32] & (1 << (98 % 32)), 0);
    assert!(
        round
            .prepare_round_transition(RequestId(1), &[TokenId(99)], Vec::new(), Vec::new(), None, &mut Rows)
            .is_err()
    );
}

#[test]
fn spent_reasoning_budget_selects_only_the_end_tag() {
    let mut configured = options();
    configured.reasoning_budget = Some(ReasoningBudget {
        tokens: 1,
        start: vec![TokenId(10)],
        end: vec![TokenId(11)],
        open: true,
    });
    let mut generation = Generation::new(
        vec![TokenId(1), TokenId(2)],
        InputLayout::new(2, vec![]).unwrap(),
        configured,
        None,
    )
    .unwrap();
    generation.resume_at(None).unwrap();
    let generation = prefill(generation, 5);
    assert_eq!(
        generation.selection_mask().unwrap().unwrap()[0],
        1 << 11,
        "after one reasoning token only the end tag is selectable"
    );
}

/// An admitted separate-draft generation that is not yet resident.
fn dflash_fresh(prompt: &[u32], proposals: u8) -> Generation {
    let mut configured = options();
    configured.method = MethodChoice::DFlash { proposals };
    Generation::new_with_method(
        prompt.iter().copied().map(TokenId).collect(),
        InputLayout::new(prompt.len(), vec![]).unwrap(),
        configured,
        None,
        Arc::new(DFlash::new("fixture", usize::from(proposals)).unwrap()),
    )
    .unwrap()
}

fn dflash_generation(prompt: &[u32], proposals: u8) -> Generation {
    resident(dflash_fresh(prompt, proposals))
}

/// A separate draft's generation after its prefill, with its first block
/// draft started.
fn dflash_drafting(proposals: u8) -> (Generation, Operation) {
    let (generation, draft) = drafting(dflash_generation(&[1, 2], proposals));
    let Operation::Head { form, .. } = &draft else {
        unreachable!()
    };
    assert_eq!(*form, magnitude_executor::DraftForm::Block);
    (generation, draft)
}

/// Zero, partial and full acceptance of a separate draft's block: the
/// verified prefix plus the target's bonus token is published, and the next
/// block draft enters exactly the accepted rows with their target features
/// before anchoring on the bonus token.
#[test]
fn dflash_verification_publishes_the_accepted_prefix_and_re_enters_it() {
    for (samples, accepted, entered) in [
        // Zero: the target rejects 11 and samples 21.
        (vec![21, 30, 31, 32], 0, vec![21]),
        // Partial: 11 and 12 agree; 20 follows them.
        (vec![11, 12, 20, 30], 2, vec![11, 12, 20]),
        // Full: every proposal agrees; 40 is the bonus token.
        (vec![11, 12, 13, 40], 3, vec![11, 12, 13, 40]),
    ] {
        // Leave room for a second complete configured action; short tail
        // grants deliberately run Plain instead of inventing another width.
        let mut configured = options();
        configured.max_tokens = 16;
        configured.method = MethodChoice::DFlash { proposals: 3 };
        let generation = Generation::new_with_method(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            configured,
            None,
            Arc::new(DFlash::new("fixture", 3).unwrap()),
        )
        .unwrap();
        let (mut generation, first) = drafting(resident(generation));
        reconcile_head(&mut generation, &first, &[(11, 0), (12, 0), (13, 0)]);
        let verify = start(generation, 4);
        assert_eq!(verify.round_forward().kind, WorkKind::Verify);
        assert_eq!(
            verify.round_forward().tokens,
            [TokenId(10), TokenId(11), TokenId(12), TokenId(13)]
        );
        let (mut generation, effects) = resolve(verify, &samples, Some(feature(2)));
        assert!(effects.is_empty());
        let mut generated = vec![TokenId(10)];
        generated.extend(entered.iter().copied().map(TokenId));
        assert_eq!(generation.generated(), generated, "{accepted} accepted");
        assert_eq!(generation.resident_position(), 2 + accepted + 1);
        assert_eq!(generation.detailed_usage().draft_n, 3);
        assert_eq!(generation.detailed_usage().draft_n_accepted, accepted);
        generation.take(8).unwrap();
        let (_, next) = draft(generation, 4);
        let (tokens, rows, position, _) = head_parts(&next[0]);
        assert_eq!(
            tokens,
            entered.iter().copied().map(TokenId).collect::<Vec<_>>()
        );
        assert_eq!(
            rows,
            (0..=accepted as u8).map(|row| (2, row)).collect::<Vec<_>>()
        );
        assert_eq!(position, 2);
    }
}

/// A separate draft's checkpoint is its own kind, is refused while a draft
/// transaction is unreconciled, restores at its target boundary, and never
/// restores another method's state.
#[test]
fn dflash_checkpoints_wait_for_reconciled_drafts_and_keep_their_kind() {
    let source = dflash_generation(&[1, 2], 2);
    let (mut source, effects) = resolve(start(source, 2), &[10], Some(feature(3)));
    assert!(effects.is_empty());
    let checkpoint = source.method_checkpoint().unwrap();
    let MethodCheckpoint::DFlash(state) = &checkpoint else {
        panic!("DFlash checkpoint")
    };
    // Draft row 0 entered behind the chunk, the anchor pending: two target
    // rows.
    assert_eq!((state.position(), state.target_rows()), (1, 2));
    let mut fresh = dflash_fresh(&[1, 2, 7], 2);
    assert!(fresh.resume_at(Some((1, &checkpoint))).is_err());
    fresh.resume_at(Some((2, &checkpoint))).unwrap();
    assert_eq!(fresh.resident_position(), 2);
    // An MTP generation never adopts a separate draft's state.
    let mut mtp = mtp_fresh(&[1, 2, 7], 2);
    assert!(mtp.resume_at(Some((2, &checkpoint))).is_err());
    source.take(4).unwrap();
    let (source, _) = draft(source, 4);
    assert!(source.method_checkpoint().is_err());
}

/// Cancelling while a block draft is in flight finishes the generation
/// without publishing its proposals.
#[test]
fn dflash_cancellation_discards_the_in_flight_draft() {
    let (mut generation, _draft) = dflash_drafting(3);
    generation.cancel();
    assert_eq!(generation.finish_reason(), Some(FinishReason::Cancelled));
    assert_eq!(generation.generated(), [TokenId(10)]);
    assert_eq!(generation.detailed_usage().draft_n, 0);
}

/// The bound computed before a round starts covers the started round's bound:
/// exactly for replay, prompt chunks and forced runs, and as the proposal
/// width for decode and verification, whose method may propose fewer.
#[test]
fn publication_bound_before_start_covers_the_started_round() {
    fn bounds(generation: Generation, allowance: usize) -> (usize, usize, Generation) {
        let before = generation.publication_bound(allowance).unwrap();
        let round = start(generation, allowance);
        let started = round.round_publication_bound();
        let samples = vec![10; round.round_forward().selects.len()];
        let (generation, _) = resolve(round, &samples, None);
        (before, started, generation)
    }

    // Plain: a prompt chunk that does not end the prompt, the chunk that
    // selects the first token, then a decode.
    let (before, started, generation) = bounds(generation(None), 1);
    assert_eq!((before, started), (0, 0));
    let (before, started, mut generation) = bounds(generation, 1);
    assert_eq!((before, started), (1, 1));
    generation.take(4).unwrap();
    let (before, started, mut generation) = bounds(generation, 4);
    assert_eq!((before, started), (1, 1));

    // Replay after eviction publishes nothing.
    generation.evicted().unwrap();
    generation.resume_at(None).unwrap();
    let (before, started, _) = bounds(generation, 4);
    assert_eq!((before, started), (0, 0));

    // Forced: the first token is forced by the final prompt chunk, the rest
    // by one forced run.
    let forced = generation_with(Grammar {
        accepted: vec![],
        forced: vec![TokenId(10), TokenId(11), TokenId(12)],
        reject: None,
    });
    let (before, started, mut forced) = bounds(forced, 2);
    assert_eq!((before, started), (1, 1));
    forced.take(4).unwrap();
    let (before, started, _) = bounds(forced, 4);
    assert_eq!((before, started), (2, 2));

    // Speculative: drafter work starts no target round; the verification of
    // a full proposal publishes at most its width, and a proposal cut at a
    // stop token publishes less.
    for (proposals, width) in [
        (vec![(11, 0), (12, 0), (13, 0)], 4),
        (vec![(11, 0), (99, 0), (13, 0)], 2),
    ] {
        let (mut generation, first) = mtp_drafting(3);
        reconcile_head(&mut generation, &first, &proposals);
        let before = generation.publication_bound(4).unwrap();
        let round = start(generation, 4);
        assert_eq!((before, round.round_publication_bound()), (4, width));
    }
}

fn generation_with(grammar: Grammar) -> Generation {
    generation(Some(Box::new(grammar)))
}

#[test]
fn mtp_and_external_drafters_share_independent_generation_and_verification_budgets() {
    use magnitude_generation::DraftBudget;
    for external in [false, true] {
        let budget = DraftBudget::new(3, 1).unwrap();
        let mut configured = options();
        configured.method = if external {
            MethodChoice::DFlash { proposals: 3 }
        } else {
            MethodChoice::Mtp { proposals: 3 }
        };
        let factory: Arc<dyn Method> = if external {
            Arc::new(
                DFlash::new("fixture", 3)
                    .unwrap()
                    .with_budget(budget)
                    .unwrap(),
            )
        } else {
            Arc::new(Mtp::new("fixture", 3).unwrap().with_budget(budget).unwrap())
        };
        let generation = Generation::new_with_method(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            configured,
            None,
            factory,
        )
        .unwrap();
        let (mut generation, operation) = drafting(resident(generation));
        assert_eq!(head_parts(&operation).3.len(), 3);
        reconcile_head(&mut generation, &operation, &[(11, 0), (12, 0), (13, 0)]);
        let verify = start(generation, 4);
        assert_eq!(verify.round_forward().tokens, [TokenId(10), TokenId(11)]);
        let (mut generation, effects) = resolve(verify, &[11, 20], Some(feature(2)));
        assert!(effects.is_empty());
        assert_eq!(
            generation.generated(),
            [TokenId(10), TokenId(11), TokenId(20)]
        );
        generation.take(3).unwrap();
        let (_, operations) = draft(generation, 4);
        assert_eq!(head_parts(&operations[0]).0, [TokenId(11), TokenId(20)]);
    }
}

/// Near the end of a request a fixed budget drafts the widest width of its
/// prepared ladder that still fits, and verifies all of it.
#[test]
fn fixed_draft_fits_its_tail_to_a_prepared_width() {
    for generation in drafters(&[1, 2], 3) {
        // The prompt's closing chunk generates one token and the first round
        // four, leaving three of eight: two proposals fit, and the ladder of
        // three prepares one.
        let (mut generation, operation) = drafting(generation);
        reconcile_head(&mut generation, &operation, &[(11, 0), (12, 0), (13, 0)]);
        let (mut generation, _) =
            resolve(start(generation, 4), &[11, 12, 13, 20], Some(feature(2)));
        generation.take(4).unwrap();
        let (mut generation, operations) = draft(generation, 4);
        assert_eq!(head_parts(&operations[0]).3.len(), 1);
        reconcile_head(&mut generation, &operations[0], &[(21, 0)]);
        let round = start(generation, 4);
        assert_eq!(round.round_forward().kind, WorkKind::Verify);
        assert_eq!(round.round_forward().tokens, [TokenId(20), TokenId(21)]);
        // The verification commits its proposal and the target's bonus.
        let (generation, _) = resolve(round, &[21, 22], Some(feature(3)));
        assert_eq!(
            generation.generated(),
            [10, 11, 12, 13, 20, 21, 22].map(TokenId)
        );
    }
}

/// An intermediate checkpoint of a long request may be the last shared row of
/// a much shorter request. Its head history cannot be pruned for the original
/// request's distant first draft. This also covers a branch introduced after
/// the source has already prefetched a chunk.
#[test]
fn reusable_draft_prefixes_keep_each_intermediate_history_complete() {
    let prompt = (1..=16).collect::<Vec<_>>();
    let generation = resident(dflash_fresh(&prompt, 2));
    let first = start(generation, 4);
    assert_eq!(first.round_forward().prime.as_ref().unwrap().draft_from, 4);
    let [planned] = <[_; 1]>::try_from(first.planned_prefill(RequestId(1), 4, None, 1).unwrap())
        .unwrap();
    let Operation::Forward { prime: Some(prime), .. } = planned else {
        panic!("planned prompt chunk primes the drafter")
    };
    assert_eq!(prime.draft_from, 8);
    let (generation, _) = resolve(first, &[], Some(feature(1)));
    let (generation, _) = resolve(start(generation, 4), &[], Some(feature(2)));
    let checkpoint = generation.method_checkpoint().unwrap();
    let mut branch = dflash_fresh(&[1, 2, 3, 4, 5, 6, 7, 8, 90], 2);
    branch.resume_at(Some((8, &checkpoint))).unwrap();
    let branch = start(branch, 1);
    assert_eq!(branch.round_forward().tokens, [TokenId(90)]);
    assert_eq!(branch.round_forward().selects.len(), 1);
}

/// A transient request has no reusable intermediate prefixes, so it may still
/// omit window rows that its own first draft will never read.
#[test]
fn transient_draft_priming_preserves_its_final_prompt_horizon() {
    let mut generation = dflash_fresh(&(1..=16).collect::<Vec<_>>(), 2);
    generation.set_prefix_reuse(PrefixReuse::Transient).unwrap();
    generation.resume_at(None).unwrap();
    assert!(generation
        .set_prefix_reuse(PrefixReuse::Reusable { partition: None })
        .is_err());
    assert!(generation.method_checkpoint().is_err());
    let first = start(generation, 4);
    assert_eq!(first.round_forward().prime.as_ref().unwrap().draft_from, 16);
    let [planned] = <[_; 1]>::try_from(first.planned_prefill(RequestId(1), 4, None, 1).unwrap())
        .unwrap();
    let Operation::Forward { prime: Some(prime), .. } = planned else {
        panic!("planned prompt chunk primes the drafter")
    };
    assert_eq!(prime.draft_from, 16);
}

#[test]
fn mtp_cached_prefix_leaves_successor_for_the_resumed_request() {
    let round = start(mtp_generation(&[1, 2, 3], 2), 2);
    assert_eq!(primed(&round), Some((vec![TokenId(2)], 0, 2)));
    let (generation, effects) = resolve(round, &[], Some(feature(8)));
    assert!(effects.is_empty());
    let checkpoint = generation.method_checkpoint().unwrap();
    let MethodCheckpoint::Mtp(state) = &checkpoint else { panic!("MTP checkpoint") };
    assert_eq!((state.position(), state.target_rows()), (1, 2));
    assert_eq!(checkpoint.retained_bytes(), 0);
    let mut resumed = mtp_fresh(&[1, 2, 7], 2);
    resumed.resume_at(Some((2, &checkpoint))).unwrap();
    let round = start(resumed, 1);
    assert_eq!(primed(&round), Some((vec![TokenId(7)], 1, 3)));
    let (mut resumed, effects) = resolve(round, &[10], Some(feature(9)));
    assert!(effects.is_empty());
    resumed.take(4).unwrap();
    let (_, operations) = draft(resumed, 4);
    let (tokens, rows, position, _) = head_parts(&operations[0]);
    assert_eq!((tokens, rows, position), (vec![TokenId(10)], vec![(9, 0)], 2));
}

#[test]
fn mtp_single_token_chunks_capture_without_entering_a_future_token() {
    let first = start(mtp_generation(&[1, 2, 3], 2), 1);
    assert_eq!(primed(&first), Some((vec![], 0, 1)));
    let [planned] = <[_; 1]>::try_from(first.planned_prefill(RequestId(1), 1, None, 1).unwrap())
        .unwrap();
    let Operation::Forward { prime: Some(prime), .. } = planned else { panic!("planned chunk") };
    assert_eq!((prime.tokens, prime.position, prime.boundary), (vec![TokenId(2)], 0, true));
    let (generation, effects) = resolve(first, &[], Some(feature(10)));
    assert!(effects.is_empty());
    let checkpoint = generation.method_checkpoint().unwrap();
    let MethodCheckpoint::Mtp(state) = &checkpoint else { panic!("MTP checkpoint") };
    assert_eq!((state.position(), state.target_rows()), (0, 1));
    let next = start(generation, 1);
    assert_eq!(primed(&next), Some((vec![TokenId(2)], 0, 2)));
}

#[test]
fn checkpoint_replaces_a_sampled_anchor_with_the_resumed_successor() {
    let (source, _) = resolve(start(mtp_generation(&[1, 2], 2), 2), &[10], Some(feature(11)));
    let checkpoint = source.method_checkpoint().unwrap();
    let mut resumed = mtp_fresh(&[1, 2, 7], 2);
    resumed.resume_at(Some((2, &checkpoint))).unwrap();
    let round = start(resumed, 1);
    let (mut resumed, operations) = resolve(round, &[20], Some(feature(12)));
    let (tokens, rows, position, _) = head_parts(&operations[0]);
    assert_eq!((tokens, rows, position), (vec![TokenId(7)], vec![(11, 1)], 1));
    reconcile_head(&mut resumed, &operations[0], &[]);
    resumed.take(4).unwrap();
    let (_, operations) = draft(resumed, 4);
    assert_eq!(head_parts(&operations[0]).0, vec![TokenId(20)]);
}

#[test]
fn continuing_mtp_chunks_never_read_features_on_the_host() {
    struct NoRead;
    impl FeatureReader for NoRead {
        fn read(&mut self, _: &FeatureSpan) -> Result<FeatureRows, String> {
            Err("continuing prefill read a device feature on the host".into())
        }
    }
    let mut generation = mtp_generation(&[1, 2, 3, 4, 5], 2);
    let mut numerical_owners = Vec::new();
    for id in [18, 19] {
        let round = start(generation, 2);
        let features = feature(id);
        let boundary = FeatureRef::logical(features.domain().clone(), 1, 4).unwrap();
        numerical_owners.push(boundary.clone());
        let transition = round.prepare_round_transition(RequestId(1), &[], Vec::new(), Vec::new(),
            Some(features.with_boundary(boundary).unwrap()), &mut NoRead).unwrap();
        let (next, effects) = round.commit(transition);
        assert!(effects.operations.is_empty());
        generation = next;
    }
    let checkpoint = generation.method_checkpoint().unwrap();
    let MethodCheckpoint::Mtp(state) = checkpoint else { panic!("MTP checkpoint") };
    assert_eq!((state.position(), state.target_rows()), (3, 4));
}

/// An admitted MTP generation whose head reads the target's history, not
/// yet resident.
fn reading_fresh(prompt: &[u32], layout: InputLayout, proposals: u8) -> Generation {
    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals };
    Generation::new_with_method(
        prompt.iter().copied().map(TokenId).collect(),
        layout,
        configured,
        None,
        Arc::new(Mtp::reading_target("fixture", usize::from(proposals)).unwrap()),
    )
    .unwrap()
}

fn reading_generation(prompt: &[u32], proposals: u8) -> Generation {
    resident(reading_fresh(
        prompt,
        InputLayout::new(prompt.len(), vec![]).unwrap(),
        proposals,
    ))
}

/// Prefill a reading head's four-row prompt in two chunks; row 4 of the
/// closing chunk's features (f6.1) selects the anchor 10.
fn reading_prefilled(generation: Generation) -> Generation {
    let first = start(generation, 2);
    assert_eq!(primed(&first), None);
    assert_eq!(first.round_forward().demand, Demand::NONE);
    let (generation, effects) = resolve(first, &[], None);
    assert!(effects.is_empty());
    let closing = start(generation, 2);
    assert_eq!(primed(&closing), None);
    assert_eq!(
        closing.round_forward().demand,
        Demand::FEATURES | Demand::SELECT
    );
    let (generation, effects) = resolve(closing, &[10], Some(feature(6)));
    assert!(effects.is_empty());
    generation
}

/// A head reading the target's history is never primed. Its draft is the
/// anchor alone at the anchor's target position, conditioned on the
/// closing chunk's final feature.
#[test]
fn mtp_reading_target_drafts_from_the_closing_feature_without_priming() {
    use magnitude_generation::{DraftHistory, DraftRoundState};
    let (head, drafted) = DraftRoundState::new(DraftHistory::Target, 4, 4, 1, false)
        .unwrap()
        .proposing(3)
        .unwrap();
    let successor = drafted.observed(3).unwrap().successor;
    let mut generation = reading_prefilled(reading_generation(&[1, 2, 3, 4], 3));
    assert_eq!(generation.method_reclaimable(), 4);
    generation.take(4).unwrap();
    let (mut generation, operations) = draft(generation, 4);
    let [operation] = operations.as_slice() else {
        panic!("one drafter transaction")
    };
    let Operation::Head { form, phase, .. } = operation else {
        unreachable!()
    };
    assert_eq!(*form, magnitude_executor::DraftForm::Chained);
    assert_eq!(*phase, magnitude_executor::HeadPhase::Generation);
    let (tokens, rows, position, proposals) = head_parts(operation);
    let head = head.unwrap();
    assert_eq!(
        (head.entry_rows, head.position, head.generated),
        (tokens.len(), position, proposals.len())
    );
    assert_eq!(
        (tokens, rows, position),
        (vec![TokenId(10)], vec![(6, 1)], 4)
    );
    assert_eq!(proposals.len(), 3);
    reconcile_head(&mut generation, operation, &[(11, 0), (12, 0), (13, 0)]);
    let verify = start(generation, 4);
    assert_eq!(
        verify.round_forward().tokens,
        [TokenId(10), TokenId(11), TokenId(12), TokenId(13)]
    );
    // The target accepts 11 and 12 and samples 20: three target rows commit
    // and the last accepted row's feature f2.2 selected the new anchor.
    let (mut generation, effects) = resolve(verify, &[11, 12, 20, 30], Some(feature(2)));
    assert!(effects.is_empty());
    assert_eq!(generation.resident_position(), 7);
    assert_eq!(
        generation.resident_position(),
        successor.target_position().unwrap()
    );
    generation.take(4).unwrap();
    let (_, operations) = draft(generation, 4);
    let (tokens, rows, position, _) = head_parts(&operations[0]);
    assert_eq!(
        (tokens, rows, position),
        (vec![TokenId(20)], vec![(2, 2)], 7)
    );
    assert_eq!(
        (position, 1),
        (successor.position(), successor.pending_rows())
    );
}

/// A draft budget sizes a reading head's chained draft as it does an
/// embedded head's: the verified width bounds the round.
#[test]
fn mtp_reading_target_keeps_the_shared_draft_budget() {
    use magnitude_generation::DraftBudget;
    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals: 3 };
    let generation = resident(
        Generation::new_with_method(
            vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4)],
            InputLayout::new(4, vec![]).unwrap(),
            configured,
            None,
            Arc::new(
                Mtp::reading_target("fixture", 3)
                    .unwrap()
                    .with_budget(DraftBudget::new(3, 1).unwrap())
                    .unwrap(),
            ),
        )
        .unwrap(),
    );
    let mut generation = reading_prefilled(generation);
    generation.take(4).unwrap();
    let (mut generation, operations) = draft(generation, 4);
    assert_eq!(head_parts(&operations[0]).3.len(), 3);
    reconcile_head(&mut generation, &operations[0], &[(11, 0), (12, 0), (13, 0)]);
    assert_eq!(
        start(generation, 4).round_forward().tokens,
        [TokenId(10), TokenId(11)]
    );
}

/// Media rows enter the target from the projector under placeholder
/// tokens. A reading head never sees them as tokens: every prompt chunk but
/// the closing one demands nothing of it. A head embedding prompt tokens
/// cannot enter them: that request generates without drafting.
#[test]
fn mtp_reading_target_admits_media_rows_an_embedding_head_cannot() {
    let layout = || {
        InputLayout::new(
            4,
            vec![InputSpan {
                start: 0,
                end: 2,
                identity: "image".into(),
                boundaries: BoundaryRule::Indivisible,
                language_history: false,
            }],
        )
        .unwrap()
    };
    let mut generation = reading_prefilled(resident(reading_fresh(&[1, 1, 3, 4], layout(), 2)));
    generation.take(4).unwrap();
    let (_, operations) = draft(generation, 4);
    let (tokens, rows, position, _) = head_parts(&operations[0]);
    assert_eq!(
        (tokens, rows, position),
        (vec![TokenId(10)], vec![(6, 1)], 4)
    );

    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals: 2 };
    let embedding = Generation::new_with_method(
        vec![TokenId(1), TokenId(1), TokenId(3), TokenId(4)],
        layout(),
        configured.clone(),
        None,
        Arc::new(Mtp::new("fixture", 2).unwrap()),
    )
    .expect("a media request beside an embedding head generates");
    assert_eq!(embedding.method_choice(), MethodChoice::Plain);
    assert_eq!(embedding.method_identity(), "plain");
    assert!(!embedding.method_requirements().head);
    // Every prompt row is entered by target rounds alone, and decoding
    // drafts nothing.
    let prompt = start(resident(embedding), 4);
    assert_eq!(prompt.round_forward().tokens.len(), 4);
    let (embedding, effects) = resolve(prompt, &[20], None);
    assert!(effects.is_empty());
    assert_eq!(embedding.generated(), [TokenId(20)]);
    assert_eq!(start(embedding, 4).round_forward().tokens, [TokenId(20)]);
    // A text request on the same load still drafts with the head.
    assert_eq!(
        Generation::new_with_method(
            vec![TokenId(1), TokenId(1), TokenId(3), TokenId(4)],
            InputLayout::new(4, vec![]).unwrap(),
            configured.clone(),
            None,
            Arc::new(Mtp::new("fixture", 2).unwrap()),
        )
        .unwrap()
        .method_choice(),
        MethodChoice::Mtp { proposals: 2 }
    );
    // The separate draft's history is the target's fused features.
    configured.method = MethodChoice::DFlash { proposals: 2 };
    assert!(
        Generation::new_with_method(
            vec![TokenId(1), TokenId(1), TokenId(3), TokenId(4)],
            layout(),
            configured,
            None,
            Arc::new(DFlash::new("fixture", 2).unwrap()),
        )
        .is_ok()
    );
}

/// A reading head's checkpoint is its target position alone; a request
/// resuming it drafts from its own closing chunk's feature.
#[test]
fn mtp_reading_target_checkpoints_retain_no_feature_rows() {
    let source = reading_prefilled(reading_generation(&[1, 2, 3, 4], 2));
    let checkpoint = source.method_checkpoint().unwrap();
    let MethodCheckpoint::Mtp(state) = &checkpoint else {
        panic!("MTP checkpoint")
    };
    assert_eq!((state.position(), state.target_rows()), (4, 4));
    assert_eq!(checkpoint.retained_bytes(), 0);
    // Only a drafting request of the same method resumes it.
    assert!(checkpoint.resumes(MethodChoice::Mtp { proposals: 2 }, 4, None));
    assert!(!checkpoint.resumes(MethodChoice::Plain, 4, None));
    assert!(!checkpoint.resumes(MethodChoice::DFlash { proposals: 2 }, 4, None));
    let mut resumed = reading_fresh(&[1, 2, 3, 4, 7], InputLayout::new(5, vec![]).unwrap(), 2);
    resumed.resume_at(Some((4, &checkpoint))).unwrap();
    let closing = start(resumed, 1);
    assert_eq!(closing.round_forward().tokens, [TokenId(7)]);
    let (mut resumed, effects) = resolve(closing, &[20], Some(feature(12)));
    assert!(effects.is_empty());
    resumed.take(4).unwrap();
    let (_, operations) = draft(resumed, 4);
    let (tokens, rows, position, _) = head_parts(&operations[0]);
    assert_eq!(
        (tokens, rows, position),
        (vec![TokenId(20)], vec![(12, 0)], 5)
    );
}

/// Replay re-enters nothing into a reading head. The replayed anchor's
/// round decodes plainly and its feature selects the next anchor.
#[test]
fn mtp_reading_target_replay_resumes_drafting_after_one_decode() {
    let mut generation = reading_prefilled(reading_generation(&[1, 2, 3, 4], 2));
    generation.take(4).unwrap();
    generation.evicted().unwrap();
    generation.resume_at(None).unwrap();
    let replay = start(generation, 8);
    assert_eq!(replay.round_forward().kind, WorkKind::Replay);
    assert_eq!(replay.round_forward().demand, Demand::NONE);
    let (generation, effects) = resolve(replay, &[], None);
    assert!(effects.is_empty());
    let decode = start(generation, 4);
    assert_eq!(decode.round_forward().kind, WorkKind::Decode);
    assert_eq!(decode.round_forward().tokens, [TokenId(10)]);
    let (mut generation, effects) = resolve(decode, &[11], Some(feature(3)));
    assert!(effects.is_empty());
    generation.take(4).unwrap();
    let (_, operations) = draft(generation, 4);
    let (tokens, rows, position, _) = head_parts(&operations[0]);
    assert_eq!(
        (tokens, rows, position),
        (vec![TokenId(11)], vec![(3, 0)], 5)
    );
}

/// A budget drafting nothing does not erase the history owner's pending
/// entries, and enters none of them while it holds no more than its catch-up
/// bound. Any real maintenance transaction must match the method's
/// transition; target-reading heads never submit that transaction.
#[test]
fn plain_round_geometry_matches_history_and_target_reading_execution() {
    use magnitude_generation::{DraftBudget, DraftHistory, DraftRoundState};

    for history in [DraftHistory::Own, DraftHistory::Target] {
        let mut configured = options();
        configured.method = MethodChoice::Mtp { proposals: 2 };
        let method = match history {
            DraftHistory::Own => Mtp::new("fixture", 2),
            DraftHistory::Target => Mtp::reading_target("fixture", 2),
        }
        .unwrap()
        .with_budget(DraftBudget::new(0, 0).unwrap())
        .unwrap();
        let generation = resident(
            Generation::new_with_method(
                vec![TokenId(1), TokenId(2)],
                InputLayout::new(2, vec![]).unwrap(),
                configured,
                None,
                Arc::new(method),
            )
            .unwrap(),
        );
        let (mut generation, effects) = resolve(start(generation, 2), &[10], Some(feature(1)));
        assert!(effects.is_empty());
        generation.take(4).unwrap();
        let mut state = DraftRoundState::new(
            history,
            3,
            if history == DraftHistory::Own { 1 } else { 2 },
            1,
            false,
        )
        .unwrap();
        for step in 0..3 {
            assert_eq!(state.proposing(0), Ok((None, state)));
            assert_eq!(state.target_position(), Ok(2 + step));
            let transition = state.observed(1).unwrap();
            let round = start(generation, 4);
            assert_eq!(round.round_forward().kind, WorkKind::Decode);
            assert_eq!(round.round_forward().tokens.len(), 1);
            let (next, effects) = resolve(round, &[11 + step as u32], Some(feature(2 + step as u64)));
            generation = next;
            match (transition.maintenance, effects.as_slice()) {
                (None, []) => {}
                (Some(call), [operation]) => {
                    let (tokens, _, position, proposals) = head_parts(operation);
                    assert_eq!((position, tokens.len()), (call.position, call.entry_rows));
                    assert!(proposals.is_empty());
                    reconcile_head(&mut generation, operation, &[]);
                }
                _ => panic!("physical maintenance differs from the method transition"),
            }
            state = transition.successor;
            assert_eq!(generation.resident_position(), state.target_position().unwrap());
            let MethodCheckpoint::Mtp(checkpoint) = generation.method_checkpoint().unwrap() else {
                panic!("MTP checkpoint")
            };
            assert_eq!(checkpoint.position(), state.position());
            generation.take(4).unwrap();
        }
        // An own history holds its four pairs; a reading head only its anchor.
        let expected = match history {
            DraftHistory::Own => (4, 1),
            DraftHistory::Target => (1, 5),
        };
        assert_eq!((state.pending_rows(), state.position()), expected);
    }
}

/// Rounds of a drafting load that draft nothing are ordinary one-row
/// decodes: they publish their row's feature for the drafter, and nothing
/// else runs for it, so the executor pipelines them as it does plain decodes.
/// The drafter enters their pairs only when a round drafts again (or past
/// its catch-up bound), each pair exactly once, in order and at its own
/// position: the draft that follows reads the history it would have read
/// had every round drafted.
#[test]
fn rounds_that_draft_nothing_defer_the_drafter_until_it_drafts_again() {
    use magnitude_generation::CATCH_UP_ROWS;
    const PLAIN: usize = CATCH_UP_ROWS + 6;
    let methods: [Arc<dyn Method>; 2] = [
        Arc::new(Mtp::new("fixture", 3).unwrap()),
        Arc::new(DFlash::new("fixture", 3).unwrap()),
    ];
    for method in methods {
        let mut configured = options();
        configured.max_tokens = PLAIN + 8;
        configured.context_limit = PLAIN + 16;
        configured.method = match method.identity().starts_with("mtp") {
            true => MethodChoice::Mtp { proposals: 3 },
            false => MethodChoice::DFlash { proposals: 3 },
        };
        let generation = resident(
            Generation::new_with_method(
                vec![TokenId(1), TokenId(2)],
                InputLayout::new(2, vec![]).unwrap(),
                configured,
                None,
                method.clone(),
            )
            .unwrap(),
        );
        let (mut generation, effects) = resolve(start(generation, 2), &[10], Some(feature(1)));
        assert!(effects.is_empty());
        generation.take(4).unwrap();
        let (MethodCheckpoint::Mtp(primed) | MethodCheckpoint::DFlash(primed)) =
            generation.method_checkpoint().unwrap()
        else {
            panic!("a drafter checkpoint")
        };
        // Every pair the drafter must enter: each committed token with the
        // feature of the row before it.
        let mut pairs = vec![(TokenId(10), (1, 1))];
        let mut entered = Vec::new();
        let mut position = primed.position();
        // A grant of one row holds no draft: each round is a plain decode.
        for round in 0..PLAIN {
            let decode = start(generation, 1);
            let forward = forward(&decode);
            assert_eq!(forward.kind, WorkKind::Decode);
            assert_eq!(forward.tokens, [pairs.last().unwrap().0]);
            assert_eq!(forward.demand, Demand::SELECT | Demand::FEATURES);
            assert_eq!((forward.committed, forward.prime), (1, None));
            let id = 2 + round as u64;
            let sample = 11 + round as u32;
            let (next, effects) = resolve(decode, &[sample], Some(feature(id)));
            generation = next;
            pairs.push((TokenId(sample), (id as u8, 0)));
            // Pairs past the catch-up bound enter, keeping the anchor.
            match effects.as_slice() {
                [] => {}
                [operation] => {
                    let (tokens, rows, at, proposals) = head_parts(operation);
                    assert_eq!(round + 1, CATCH_UP_ROWS, "{}", method.identity());
                    assert!(proposals.is_empty());
                    assert_eq!(at, position);
                    position += tokens.len();
                    entered.extend(tokens.into_iter().zip(rows));
                    reconcile_head(&mut generation, operation, &[]);
                }
                _ => panic!("one maintenance transaction at most"),
            }
            generation.take(4).unwrap();
        }
        assert_eq!(entered.len(), CATCH_UP_ROWS, "{}", method.identity());
        // The next round that drafts first enters what the plain rounds left.
        let (mut generation, catch_up) = draft(generation, 4);
        let [catch_up] = <[Operation; 1]>::try_from(catch_up).unwrap();
        let (tokens, rows, at, proposals) = head_parts(&catch_up);
        assert!(proposals.is_empty());
        assert_eq!(at, position);
        position += tokens.len();
        entered.extend(tokens.into_iter().zip(rows));
        reconcile_head(&mut generation, &catch_up, &[]);
        // Then it drafts from its anchor alone.
        let (_, drafted) = draft(generation, 4);
        let (tokens, rows, at, proposals) = head_parts(&drafted[0]);
        assert_eq!(proposals.len(), 3);
        assert_eq!(at, position);
        entered.extend(tokens.into_iter().zip(rows));
        assert_eq!(entered, pairs, "{}", method.identity());
    }
}

#[test]
fn shrinking_allowance_after_catch_up_drafts_within_the_new_allowance() {
    let methods: [Arc<dyn Method>; 2] = [
        Arc::new(Mtp::new("fixture", 3).unwrap()),
        Arc::new(DFlash::new("fixture", 3).unwrap().adaptive()),
    ];
    for method in methods {
        let mut configured = options();
        configured.max_tokens = 16;
        configured.context_limit = 32;
        configured.method = match method.identity().starts_with("mtp") {
            true => MethodChoice::Mtp { proposals: 3 },
            false => MethodChoice::DFlash { proposals: 3 },
        };
        let generation = resident(
            Generation::new_with_method(
                vec![TokenId(1), TokenId(2)],
                InputLayout::new(2, vec![]).unwrap(),
                configured,
                None,
                method.clone(),
            )
            .unwrap(),
        );
        let (mut generation, effects) = resolve(start(generation, 2), &[10], Some(feature(1)));
        assert!(effects.is_empty());
        generation.take(4).unwrap();

        // Accumulate enough pending pairs (> entry_bound = proposals + 1 = 4)
        // that the next drafting attempt must first run a catch-up flush.
        let mut anchor = TokenId(10);
        for round in 0..4u32 {
            let decode = start(generation, 1);
            let sample = 11 + round;
            let (next, effects) = resolve(decode, &[sample], Some(feature(2 + u64::from(round))));
            assert!(effects.is_empty());
            generation = next;
            generation.take(4).unwrap();
            anchor = TokenId(sample);
        }

        // First attempt with allowance 4 (selects.len() == 3) triggers catch-up.
        let (mut generation, catch_up) = draft(generation, 4);
        let [catch_up] = <[Operation; 1]>::try_from(catch_up).unwrap();
        assert!(head_parts(&catch_up).3.is_empty());
        reconcile_head(&mut generation, &catch_up, &[]);

        // Allowance shrinks to 2 (selects.len() == 1) before the actual draft:
        // must draft 1 proposal rather than getting stuck on a cached width of 3.
        let (mut generation, drafted) = draft(generation, 2);
        let [drafted] = <[Operation; 1]>::try_from(drafted).unwrap();
        assert_eq!(head_parts(&drafted).3.len(), 1, "{}", method.identity());
        reconcile_head(&mut generation, &drafted, &[(20, 0)]);

        let verify = start(generation, 2);
        assert_eq!(verify.round_forward().tokens, [anchor, TokenId(20)]);
    }
}

/// A separate draft under the adaptive policy, with `max_tokens` to
/// generate.
fn adaptive_generation(max_tokens: usize) -> Generation {
    let mut configured = options();
    configured.max_tokens = max_tokens;
    configured.method = MethodChoice::DFlash { proposals: 3 };
    resident(
        Generation::new_with_method(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            configured,
            None,
            Arc::new(DFlash::new("fixture", 3).unwrap().adaptive()),
        )
        .unwrap(),
    )
}

/// An adaptive round with nothing measured drafts and verifies the whole
/// width. Rejected drafts are scored from the tokens that commit, and once
/// the launches are timed a text nothing is accepted on is no longer
/// drafted.
#[test]
fn adaptive_drafting_stops_where_no_draft_is_accepted() {
    use magnitude_generation::TimedLaunch;
    use std::time::Duration;
    let (mut generation, first) = drafting(adaptive_generation(16));
    assert_eq!(head_parts(&first).3.len(), 3);
    generation.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_millis(20))), 1, 5);
    reconcile_head(&mut generation, &first, &[(11, 0), (12, 0), (13, 0)]);
    let mut verify = start(generation, 4);
    assert_eq!(
        verify.round_forward().tokens,
        [TokenId(10), TokenId(11), TokenId(12), TokenId(13)]
    );
    verify.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(40))), 1, 4);
    // The target rejects the first draft.
    let (mut generation, effects) = resolve(verify, &[21, 30, 31, 32], Some(feature(2)));
    assert!(effects.is_empty());
    generation.take(8).unwrap();
    // Blocks go on being drafted and scored for a few rounds (the width is
    // kept, and launches not yet measured are tried), none of them
    // verified. Then nothing is drafted.
    let mut last = 21;
    for round in 0.. {
        assert!(round < 8, "drafting did not stop");
        generation = match generation.start_round(RequestId(1), 4, FrontGrant::UpTo(0)) {
            Ok(RoundStart::Target(round)) => {
                assert_eq!(round.round_forward().tokens, [TokenId(last)]);
                break;
            }
            Ok(RoundStart::Method(mut generation, operations)) => {
                generation.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_millis(20))), 1, 5);
                let proposals = head_parts(&operations[0]).3.len();
                let block = (0..proposals as u32).map(|slot| (50 + slot, 0)).collect::<Vec<_>>();
                reconcile_head(&mut generation, &operations[0], &block);
                let mut verify = start(generation, 4);
                assert_eq!(verify.round_forward().tokens, [TokenId(last)]);
                verify.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(30))), 1, 1);
                last += 1;
                let (mut generation, _) = resolve(verify, &[last], Some(feature(3)));
                generation.take(8).unwrap();
                generation
            }
            Err((_, error)) => panic!("{error}"),
        };
    }
}

/// Near the end of a request an adaptive round drafts the widest width that
/// still fits.
#[test]
fn adaptive_drafting_fits_the_tokens_a_request_has_left() {
    // The prompt's closing chunk generates one token and the first round
    // four, leaving two of seven.
    let (mut generation, first) = drafting(adaptive_generation(7));
    reconcile_head(&mut generation, &first, &[(11, 0), (12, 0), (13, 0)]);
    let (mut generation, _) = resolve(start(generation, 4), &[11, 12, 13, 20], Some(feature(2)));
    generation.take(8).unwrap();
    let (mut generation, operations) = draft(generation, 4);
    assert_eq!(head_parts(&operations[0]).3.len(), 1);
    reconcile_head(&mut generation, &operations[0], &[(21, 0)]);
    assert_eq!(
        start(generation, 4).round_forward().tokens,
        [TokenId(20), TokenId(21)]
    );
}

/// Whatever a draft policy generates and verifies, a request commits exactly
/// the tokens its target selects: a draft only decides how many of them one
/// round commits. Fixed budgets and the adaptive policy, with the drafter's
/// confidences or without (a drafter choosing by path scores), produce one
/// answer.
#[test]
fn every_draft_policy_commits_the_targets_own_tokens() {
    use magnitude_generation::{DraftBudget, TimedLaunch};
    use std::time::Duration;
    const TOKENS: usize = 240;
    // What the target selects at each generated position, and a drafter that
    // is wrong at every fifth.
    let target = |position: usize| 10 + (position * 7 % 80) as u32;
    let drafted = |position: usize| if position % 5 == 0 { 97 } else { target(position) };
    let answer = (0..TOKENS).map(|position| TokenId(target(position))).collect::<Vec<_>>();
    // A drafter confident in its right proposals and not in its wrong ones.
    let confidence = |position: usize| if drafted(position) == target(position) { 0.9 } else { 0.1 };
    let methods: [(Arc<dyn Method>, bool); 5] = [
        (Arc::new(DFlash::new("fixture", 3).unwrap()), false),
        (Arc::new(DFlash::new("fixture", 3).unwrap().with_budget(DraftBudget::new(3, 1).unwrap()).unwrap()), false),
        (Arc::new(DFlash::new("fixture", 3).unwrap().with_budget(DraftBudget::new(1, 1).unwrap()).unwrap()), false),
        (Arc::new(DFlash::new("fixture", 3).unwrap().adaptive()), false),
        (Arc::new(DFlash::new("fixture", 3).unwrap().adaptive()), true),
    ];
    let mut launched_rows = Vec::new();
    for (method, confident) in methods {
        let mut configured = options();
        configured.max_tokens = TOKENS;
        configured.context_limit = 256;
        configured.method = MethodChoice::DFlash { proposals: 3 };
        let mut generation = resident(
            Generation::new_with_method(
                vec![TokenId(1), TokenId(2)],
                InputLayout::new(2, vec![]).unwrap(),
                configured,
                None,
                method.clone(),
            )
            .unwrap(),
        );
        let reconcile = |generation: &mut Generation, operations: &[Operation]| {
            for operation in operations {
                let from = generation.generated().len();
                let slots = 0..head_parts(operation).3.len();
                let proposals = slots
                    .clone()
                    .map(|slot| (drafted(from + slot), 0))
                    .collect::<Vec<_>>();
                let confidence =
                    confident.then(|| slots.map(|slot| confidence(from + slot)).collect());
                generation.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_millis(2))), 1, 4);
                reconcile_confident_head(generation, operation, &proposals, confidence);
            }
        };
        let mut rounds = 0;
        let mut launched = 0;
        while generation.finish_reason().is_none() {
            rounds += 1;
            assert!(rounds < 4 * TOKENS, "{} did not finish", method.identity());
            generation = match generation.start_round(RequestId(1), 4, FrontGrant::UpTo(0)) {
                Ok(RoundStart::Method(mut generation, operations)) => {
                    reconcile(&mut generation, &operations);
                    generation
                }
                Ok(RoundStart::Target(mut round)) => {
                    // A prompt chunk selects once; a decode or verification
                    // selects after each of its rows.
                    let from = round.generation().generated().len();
                    let rows = round.round_forward().selects.len();
                    launched += rows;
                    let samples = (0..rows).map(|row| target(from + row)).collect::<Vec<_>>();
                    // Each row adds less than a plain step costs, so
                    // drafting pays.
                    round.timed(
                        TimedLaunch::Target,
                        Some(LaunchDuration::settled(Duration::from_millis(7 + 3 * rows as u64))),
                        1,
                        rows,
                    );
                    let (mut generation, effects) =
                        resolve(round, &samples, Some(feature(rounds as u64 % 200)));
                    reconcile(&mut generation, &effects);
                    generation.take(8).unwrap();
                    generation
                }
                Err((_, error)) => panic!("{}: {error}", method.identity()),
            };
        }
        assert_eq!(generation.generated(), answer, "{}", method.identity());
        launched_rows.push(launched);
    }
    // The drafter's confidences keep its wrong proposals out of the target's
    // launches.
    assert!(launched_rows[4] < launched_rows[3], "{launched_rows:?}");
}

/// MTP on a load that fronts decodes in front passes and never proposes.
/// The chunk closing its prompt enters the head right past its drafter
/// entry, and every decode round is a pass entering the head from the
/// position after it, one row a pass: as many front rows as its grant and
/// its rows hold of the chain the head launch behind the pass before made,
/// idle past the chain where granted exactly. Every pass emits its exact
/// row's token alone, whether its guesses held or not, and demands the
/// features its head entry reads, though none crosses to the host. Its
/// checkpoint holds the successor its head entered, which only a path
/// holding that token there resumes.
#[test]
fn mtp_on_a_fronting_load_decodes_in_front_passes_entering_the_head() {
    use magnitude_executor::{ChainEntry, FrontKind, Guess, GuessKind};
    let options = Options {
        max_tokens: 16,
        output_capacity: 16,
        context_limit: 64,
        method: MethodChoice::Mtp { proposals: 3 },
        ..options()
    };
    let prompt = (1..=17).map(TokenId).collect::<Vec<_>>();
    let layout = InputLayout::new(17, vec![]).unwrap();
    let method = Arc::new(Mtp::new("fixture", 3).unwrap().fronting().unwrap());
    assert!(method.decodes_two_rows());
    let generation = resident(Generation::new_with_method(prompt, layout, options, None, method).unwrap());
    let started = |generation: Generation, allowance: usize, grant: FrontGrant| match generation.start_round(RequestId(1), allowance, grant) {
        Ok(RoundStart::Target(round)) => round,
        _ => panic!("expected a target round"),
    };
    // Its rows' selections, the chain the head launch behind it made, and
    // the guesses that stood.
    let complete = |round: StartedRound, samples: &[u32], chain: Vec<Guess>, stood: usize| {
        let samples = samples.iter().copied().map(TokenId).collect::<Vec<_>>();
        let transition = round.prepare_round_transition(RequestId(1), &samples, Vec::new(), chain, Some(feature(1)), &mut Rows).unwrap();
        assert_eq!(transition.decision().ahead.stood(), stood);
        let (generation, effects) = round.commit(transition);
        assert!(effects.operations.is_empty(), "no feature crosses to the host");
        generation
    };
    let guess = |token, kind| Guess { token: TokenId(token), kind };
    let kinds = |forward: &RoundForward| forward.front.iter().map(|front| (front.select.position, front.kind)).collect::<Vec<_>>();
    // The closing chunk primes the head across its boundary, then enters
    // its selection right past that entry.
    let closing = started(generation, 32, FrontGrant::UpTo(0));
    let prime = forward(&closing).prime.expect("the head enters the prompt on the device");
    assert!(prime.boundary && prime.position == 0 && prime.tokens.len() == 16);
    assert_eq!(forward(&closing).chain, Some(ChainEntry { position: 16 }));
    assert!(forward(&closing).demand.contains(Demand::SELECT | Demand::FEATURES));
    let generation = complete(closing, &[10], vec![guess(11, GuessKind::Head)], 0);
    assert_eq!((generation.generated(), generation.resident_position()), (&[TokenId(10)][..], 17));
    assert!(generation.chains());
    // A decode emits its exact row's token, and as many guesses as a
    // verify pass its allowance holds verifies.
    assert_eq!(generation.publication_bound(4).unwrap(), 4);
    // Granted one front row, it runs the head's guess.
    let round = started(generation, 4, FrontGrant::UpTo(1));
    let paired = forward(&round);
    assert_eq!((paired.tokens.clone(), paired.chain), (vec![TokenId(10), TokenId(11)], Some(ChainEntry { position: 17 })));
    assert_eq!(paired.demand, Demand::SELECT | Demand::DEVICE_FEATURES);
    assert!(!paired.demand.contains(Demand::FEATURES));
    assert_eq!(kinds(&paired), [(2, FrontKind::Host(GuessKind::Head))]);
    let operation = paired.into_operation(RequestId(1), 17, None).unwrap();
    assert_eq!(
        (operation.row_count(), operation.selected_rows(), operation.acceptable_rows(), operation.front_rows()),
        (2, 2, 0, 1)
    );
    assert!(round.prepare_round_transition(RequestId(1), &[], Vec::new(), Vec::new(), None, &mut Rows).is_err(), "its exact row's sample");
    // The guess held; the next chain is two deep.
    let generation = complete(round, &[11], vec![guess(12, GuessKind::Chained), guess(13, GuessKind::Head)], 1);
    assert_eq!(generation.generated().last(), Some(&TokenId(11)));
    // As deep as its rows hold, its exact row alone where none does.
    let round = started(generation, 1, FrontGrant::UpTo(3));
    assert_eq!((forward(&round).tokens, forward(&round).chain), (vec![TokenId(11)], Some(ChainEntry { position: 18 })));
    let round = started(round.abandon(), 4, FrontGrant::UpTo(3));
    assert_eq!(forward(&round).tokens, tokens(&[11, 12, 13]), "no deeper than its chain");
    assert_eq!(kinds(&forward(&round)), [(3, FrontKind::Host(GuessKind::Chained)), (4, FrontKind::Host(GuessKind::Head))]);
    // Claiming a pass queued three deep, idle past the chain.
    let round = started(round.abandon(), 4, FrontGrant::Exactly(3));
    assert_eq!(forward(&round).tokens, tokens(&[11, 12, 13, 11]));
    assert_eq!(kinds(&forward(&round)).last(), Some(&(5, FrontKind::Idle)));
    // Its guess fell: 5 is emitted all the same, and a chain of none
    // leaves the next pass its exact row.
    let generation = complete(round, &[5], Vec::new(), 0);
    let round = started(generation, 4, FrontGrant::UpTo(2));
    assert_eq!((forward(&round).tokens, forward(&round).chain), (vec![TokenId(5)], Some(ChainEntry { position: 19 })));
    let generation = round.abandon();
    // Its head entered the pending token past the target's rows.
    let checkpoint = generation.method_checkpoint().unwrap();
    let MethodCheckpoint::Mtp(state) = &checkpoint else { panic!("an MTP checkpoint") };
    assert_eq!((state.position(), state.target_rows()), (19, 19));
    assert!(checkpoint.resumes(MethodChoice::Mtp { proposals: 3 }, 19, Some(TokenId(5))));
    assert!(!checkpoint.resumes(MethodChoice::Mtp { proposals: 3 }, 19, Some(TokenId(6))), "another successor");
    assert!(!checkpoint.resumes(MethodChoice::Mtp { proposals: 3 }, 19, None), "a path ending there");
}

/// MTP on a load that fronts runs a pass granted verify rows on its chain
/// as acceptable rows, entering nothing behind it: it emits its exact row's
/// token and every guess that stood, and its accepted rows' pairs, their
/// features read to the host, trail the head, which a checkpoint exports
/// with the successor's pair open. The next round, whatever its grant, is
/// the host head transaction entering them and drafting as deep as that
/// grant holds, at most the head's width; its proposals are the next
/// pass's chain, the head's guesses, and that pass enters the head on the
/// device again, from the position past every pair.
#[test]
fn mtp_on_a_fronting_load_verifies_its_chain_and_drafts_the_next_on_the_host() {
    use magnitude_executor::{ChainEntry, DraftForm, FrontKind, Guess, GuessKind, HeadPhase};
    let options = Options {
        max_tokens: 16,
        output_capacity: 16,
        context_limit: 64,
        method: MethodChoice::Mtp { proposals: 3 },
        ..options()
    };
    let prompt = (1..=17).map(TokenId).collect::<Vec<_>>();
    let layout = InputLayout::new(17, vec![]).unwrap();
    let method = Arc::new(Mtp::new("fixture", 3).unwrap().fronting().unwrap());
    let generation = resident(Generation::new_with_method(prompt, layout, options, None, method).unwrap());
    let started = |generation: Generation, allowance: usize, grant: FrontGrant| match generation.start_round(RequestId(1), allowance, grant) {
        Ok(RoundStart::Target(round)) => round,
        _ => panic!("expected a target round"),
    };
    let complete = |round: StartedRound, samples: &[u32], chain: Vec<Guess>| {
        let samples = samples.iter().copied().map(TokenId).collect::<Vec<_>>();
        let transition = round.prepare_round_transition(RequestId(1), &samples, Vec::new(), chain, Some(feature(1)), &mut Rows).unwrap();
        let (generation, effects) = round.commit(transition);
        assert!(effects.operations.is_empty(), "a pass submits no head transaction behind it");
        generation
    };
    let guess = |token, kind| Guess { token: TokenId(token), kind };
    // The closing chunk enters its selection, 10, and a front pass the
    // head's guess 11, which stood: the chain is 12, 13.
    let generation = complete(started(generation, 32, FrontGrant::UpTo(0)), &[10], vec![guess(11, GuessKind::Head)]);
    let generation = complete(
        started(generation, 4, FrontGrant::UpTo(1)),
        &[11],
        vec![guess(12, GuessKind::Chained), guess(13, GuessKind::Head)],
    );
    assert_eq!((generation.resident_position(), generation.front_guess()), (18, Some(GuessKind::Chained)));
    // Granted three verify rows, it verifies the chain's two, entering
    // nothing behind it.
    let round = started(generation, 4, FrontGrant::Verify(3));
    let verify = forward(&round);
    assert_eq!((verify.kind, verify.tokens.clone(), verify.chain), (WorkKind::Verify, tokens(&[11, 12, 13]), None));
    assert!(verify.demand.contains(Demand::SELECT | Demand::FEATURES) && verify.front.is_empty());
    assert_eq!((verify.committed, verify.selects.len(), round.round_publication_bound()), (1, 3, 3));
    // Both guesses stood: it emits them and its successor.
    let generation = complete(round, &[12, 13, 14], Vec::new());
    assert_eq!((generation.generated(), generation.resident_position()), (&tokens(&[10, 11, 12, 13, 14])[..], 21));
    // The head trails by the three pairs; a checkpoint holds the
    // successor's open.
    let checkpoint = generation.method_checkpoint().unwrap();
    let MethodCheckpoint::Mtp(state) = &checkpoint else { panic!("an MTP checkpoint") };
    assert_eq!((state.position(), state.target_rows()), (18, 21));
    assert!(checkpoint.resumes(MethodChoice::Mtp { proposals: 3 }, 21, Some(TokenId(7))), "any successor");
    assert_eq!(generation.front_guess(), Some(GuessKind::Head), "it drafts its chain first");
    // Granted two front rows, it first enters the pairs and drafts two.
    let (generation, operations) = match generation.start_round(RequestId(1), 4, FrontGrant::UpTo(2)) {
        Ok(RoundStart::Method(generation, operations)) => (generation, operations),
        _ => panic!("expected the head transaction"),
    };
    let [operation @ Operation::Head { phase: HeadPhase::Generation, tokens: entered, conditioning, position: 18, proposals, form: DraftForm::Chained, .. }] = operations.as_slice() else {
        panic!("one head transaction from the head's position: {operations:?}");
    };
    assert_eq!((entered.clone(), row_ids(conditioning), proposals.len()), (tokens(&[12, 13, 14]), vec![(1, 0), (1, 1), (1, 2)], 2));
    let selected = |token| Selected::Token(TokenId(token));
    let outcome = Outcome::Head { proposals: vec![selected(15), selected(16)], confidence: None };
    let transition = generation.prepare_method_transition(operation, &outcome).unwrap();
    assert_eq!(transition.decision().accepted_rows, 3, "it commits the pairs it entered");
    let mut generation = generation;
    generation.commit_method_transition(transition);
    // Its proposals are the pass's chain, and the pass enters the head
    // past every pair.
    let round = started(generation, 4, FrontGrant::UpTo(2));
    let front = forward(&round);
    assert_eq!((front.tokens.clone(), front.chain), (tokens(&[14, 15, 16]), Some(ChainEntry { position: 21 })));
    assert_eq!(front.front.iter().map(|row| row.kind).collect::<Vec<_>>(), [FrontKind::Host(GuessKind::Head); 2]);
    let generation = complete(round, &[15], vec![guess(16, GuessKind::Chained)]);
    let MethodCheckpoint::Mtp(state) = generation.method_checkpoint().unwrap() else { panic!("an MTP checkpoint") };
    assert_eq!((state.position(), state.target_rows()), (22, 22));
}

#[test]
fn dflash_deferred_prefill_priming_accumulates_chunks_and_flushes_in_bounded_batches() {
    let prompt: Vec<TokenId> = (1..=10).map(TokenId).collect();
    let mut configured = options();
    configured.max_tokens = 16;
    configured.method = MethodChoice::DFlash { proposals: 3 };
    let method = Arc::new(
        DFlash::new("dspark-parked", 3)
            .unwrap()
            .with_deferred_prefill_priming(4),
    );
    let generation = resident(
        Generation::new_with_method(
            prompt.clone(),
            InputLayout::new(prompt.len(), vec![]).unwrap(),
            configured,
            None,
            method,
        )
        .unwrap(),
    );
    // Chunk 1 (tokens 0..4): no device priming, no Operation::Head emitted on commit.
    let round = start(generation, 4);
    assert!(forward(&round).prime.is_none(), "deferred priming must suppress device chunk priming");
    let (generation, effects) = resolve(round, &[], Some(feature(1)));
    assert!(
        effects.is_empty(),
        "non-closing chunk must not emit Operation::Head while drafter is parked"
    );

    // Chunk 2 (tokens 4..8): still non-closing, still no Operation::Head.
    let round = start(generation, 4);
    assert!(forward(&round).prime.is_none());
    let (generation, effects) = resolve(round, &[], Some(feature(2)));
    assert!(effects.is_empty());

    // Chunk 3 (closing tokens 8..10): selects first token, emits first <=4-row Head flush.
    let round = start(generation, 4);
    assert!(forward(&round).prime.is_none());
    let (mut generation, effects) = resolve(round, &[20], Some(feature(3)));
    assert_eq!(effects.len(), 1);
    let Operation::Head { phase, tokens: entered, proposals, position, .. } = &effects[0] else {
        panic!("expected bounded Operation::Head flush at closing chunk");
    };
    assert!(
        matches!(phase, magnitude_executor::HeadPhase::Priming { .. }),
        "closing chunk prompt flush must be HeadPhase::Priming"
    );
    assert_eq!(*position, 0);
    assert_eq!(entered.len(), 4, "first flush must respect max_entry_rows=4");
    assert!(proposals.is_empty());

    let tr = generation
        .prepare_method_transition(&effects[0], &Outcome::Head { proposals: Vec::new(), confidence: None })
        .unwrap();
    generation.commit_method_transition(tr);

    let mut flushed_batches = vec![entered.len()];
    let mut drafted = false;
    for _ in 0..8 {
        let (mut gen, ops) = draft(generation, 4);
        assert_eq!(ops.len(), 1);
        let Operation::Head { phase, tokens, proposals, .. } = &ops[0] else {
            panic!("expected Head op");
        };
        if proposals.is_empty() {
            assert!(
                matches!(phase, magnitude_executor::HeadPhase::Priming { .. }),
                "deferred prompt flush inside propose must remain HeadPhase::Priming"
            );
            assert!(tokens.len() <= 4);
            flushed_batches.push(tokens.len());
            let tr = gen
                .prepare_method_transition(&ops[0], &Outcome::Head { proposals: Vec::new(), confidence: None })
                .unwrap();
            gen.commit_method_transition(tr);
            generation = gen;
        } else {
            assert_eq!(*phase, magnitude_executor::HeadPhase::Generation);
            assert_eq!(tokens.len(), 2, "final draft enters remaining tail within entry_bound and anchors");
            drafted = true;
            break;
        }
    }
    assert!(drafted, "must reach drafting after flushing all deferred priming rows");
    assert_eq!(flushed_batches, vec![4, 4], "8 priming pairs flushed in 4+4 batches before final 2-row draft");
}

/// Regression test for Issue #497 & #586: resuming from a prefix-cache
/// checkpoint with `pending` + `open: Host` under `with_max_entry_rows(512)`
/// (without deferring prefill priming) flushes its bounded trailing host rows
/// before prefill so every prompt chunk primes on the device and every emitted
/// `Operation::Head` stays `<= 512` rows.
#[test]
fn drafter_prime_splits_overflowing_prefix_resume_at_max_entry_rows_without_deferral() {
    let make_checkpoint = |method: Arc<dyn Method>, choice: MethodChoice| {
        let prompt = tokens(&[1, 2, 3, 4]);
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let mut configured = options();
        configured.max_tokens = 16;
        configured.output_capacity = 8;
        configured.context_limit = 1024;
        configured.method = choice;
        let gen = resident(Generation::new_with_method(prompt, layout, configured, None, method).unwrap());
        // Non-closing 2-token chunk with deferred prefill priming produces a real
        // prefix-cache checkpoint holding `pending: Some(1)` + `open: Host(1)`.
        let round = start(gen, 2);
        let (gen, effects) = resolve(round, &[], Some(feature(2)));
        assert!(effects.is_empty());
        gen.method_checkpoint().unwrap()
    };

    let checkpoint_mtp = make_checkpoint(
        Arc::new(Mtp::new("mtp-497", 3).unwrap().with_deferred_prefill_priming(512)),
        MethodChoice::Mtp { proposals: 3 },
    );
    let checkpoint_dflash = make_checkpoint(
        Arc::new(DFlash::new("dflash-497", 3).unwrap().with_deferred_prefill_priming(512)),
        MethodChoice::DFlash { proposals: 3 },
    );

    let cases: Vec<(Arc<dyn Method>, MethodCheckpoint, MethodChoice)> = vec![
        (
            Arc::new(Mtp::new("mtp-497", 3).unwrap().with_max_entry_rows(512)),
            checkpoint_mtp,
            MethodChoice::Mtp { proposals: 3 },
        ),
        (
            Arc::new(DFlash::new("dflash-497", 3).unwrap().with_max_entry_rows(512)),
            checkpoint_dflash,
            MethodChoice::DFlash { proposals: 3 },
        ),
    ];

    for (method, checkpoint, choice) in cases {
        let prompt: Vec<TokenId> = (0..514).map(|i| TokenId(((i % 16) + 1) as u32)).collect();
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let mut configured = options();
        configured.max_tokens = 16;
        configured.output_capacity = 8;
        configured.context_limit = 1024;
        configured.method = choice;
        let mut generation = Generation::new_with_method(prompt, layout, configured, None, method).unwrap();
        // Resume at position 2 (1 pending + 1 open), leaving 512 prompt tokens.
        generation.resume_at(Some((2, &checkpoint))).unwrap();
        // Pre-prefill flush enters the 2 checkpoint host pairs (<= 512) first.
        let (mut generation, flush_ops) = draft(generation, 512);
        assert_eq!(flush_ops.len(), 1);
        let Operation::Head { tokens: entered, proposals, position, .. } = &flush_ops[0] else {
            panic!("expected pre-prefill priming Head op");
        };
        assert_eq!((*position, entered.len()), (0, 2));
        assert!(proposals.is_empty());
        assert!(flush_ops[0].row_count() <= 512);
        reconcile_head(&mut generation, &flush_ops[0], &[]);

        // Now the 512-token closing chunk primes on-device (511 rows, zero host flush).
        let round = start(generation, 512);
        let prime = round.round_forward().prime.as_ref().expect("chunk primes on-device");
        assert_eq!((prime.position, prime.tokens.len()), (2, 511));
        let chunk_features = FeatureRef::logical(
            ResourceDomainId::new("generation-7").unwrap(),
            512,
            4,
        )
        .unwrap();
        let (generation, effects) = resolve(round, &[10], Some(chunk_features));
        assert!(effects.is_empty(), "on-device primed chunk must emit no host Head op");

        // Next round drafts with the single anchor row at position 513.
        let (_generation, ops) = draft(generation, 4);
        assert_eq!(ops.len(), 1);
        let Operation::Head { tokens, proposals, position, .. } = &ops[0] else {
            panic!("expected drafting Head op");
        };
        assert_eq!((*position, tokens.len(), proposals.len()), (513, 1, 3));
        assert!(ops[0].row_count() <= 512);
    }
}

struct NoRead;
impl FeatureReader for NoRead {
    fn read(&mut self, _: &FeatureSpan) -> Result<FeatureRows, String> {
        Err("non-closing resumed prompt chunk read features on the host".into())
    }
}

/// Regression test for Issue #586: after terminal reconciliation
/// (`WorkKind::Replay`), resuming DFlash from its terminal checkpoint flushes
/// the single open host feature once before prefill, then primes every
/// subsequent prompt chunk on-device with full `planned_prefill` chaining and
/// zero host feature reads on non-closing chunks.
#[test]
fn dflash_reconciled_terminal_checkpoint_primes_resumed_prefill_on_device() {
    let source = dflash_generation(&[1, 2, 3], 2);
    let (mut source, effects) = resolve(start(source, 3), &[10], Some(feature(40)));
    assert!(effects.is_empty());
    source.take(4).unwrap();
    let recon = source
        .start_reconciliation(1)
        .ok()
        .expect("reconciliation round");
    let (mut source, recon_ops) = resolve(recon, &[], Some(feature(41)));
    assert_eq!(recon_ops.len(), 1);
    let Operation::Head {
        tokens: entered,
        position,
        proposals,
        ..
    } = &recon_ops[0]
    else {
        panic!("expected priming Head op");
    };
    assert_eq!((*position, entered.len()), (2, 1));
    assert!(proposals.is_empty());
    reconcile_head(&mut source, &recon_ops[0], &[]);
    let checkpoint = source.method_checkpoint().unwrap();

    let mut resumed = dflash_fresh(&[1, 2, 3, 10, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30], 2);
    resumed.resume_at(Some((4, &checkpoint))).unwrap();
    // Pre-prefill flush enters the lone open host feature with `prompt[4] = 21`.
    let (mut resumed, flush_ops) = draft(resumed, 4);
    assert_eq!(flush_ops.len(), 1);
    let (entered, _, pos, proposals) = head_parts(&flush_ops[0]);
    assert_eq!((pos, entered, proposals.len()), (3, vec![TokenId(21)], 0));
    reconcile_head(&mut resumed, &flush_ops[0], &[]);

    let chunk1 = start(resumed, 4);
    assert_eq!(primed(&chunk1), Some((tokens(&[22, 23, 24, 25]), 4, 8)));
    let planned = chunk1.planned_prefill(RequestId(1), 4, None, 2).unwrap();
    assert_eq!(planned.len(), 2);
    for (i, op) in planned.iter().enumerate() {
        let Operation::Forward {
            prime: Some(prime), ..
        } = op
        else {
            panic!("planned chunk {i} must prime on-device");
        };
        assert!(!prime.boundary);
    }
    let tr = chunk1
        .prepare_round_transition(
            RequestId(1),
            &[],
            Vec::new(),
            Vec::new(),
            Some(feature(42)),
            &mut NoRead,
        )
        .unwrap();
    let (resumed, effects) = chunk1.commit(tr);
    assert!(effects.operations.is_empty());

    let chunk2 = start(resumed, 4);
    assert_eq!(primed(&chunk2), Some((tokens(&[26, 27, 28, 29]), 8, 12)));
    let tr = chunk2
        .prepare_round_transition(
            RequestId(1),
            &[],
            Vec::new(),
            Vec::new(),
            Some(feature(43)),
            &mut NoRead,
        )
        .unwrap();
    let (resumed, effects) = chunk2.commit(tr);
    assert!(effects.operations.is_empty());

    let closing = start(resumed, 4);
    assert_eq!(primed(&closing), Some((tokens(&[30]), 12, 14)));
    let (mut resumed, effects) = resolve(closing, &[88], Some(feature(44)));
    assert!(effects.is_empty());
    resumed.take(4).unwrap();
    let (_, draft_ops) = draft(resumed, 4);
    let (draft_tokens, _, draft_pos, _) = head_parts(&draft_ops[0]);
    assert_eq!((draft_pos, draft_tokens), (13, vec![TokenId(88)]));
}

/// Regression test for Issue #586: resuming DFlash directly from an anchored
/// checkpoint (e.g. cancelled generation holding `open: Host`) flushes 1 row
/// before chunk 1, then primes every subsequent chunk on-device.
#[test]
fn dflash_anchored_checkpoint_flushes_once_then_primes_on_device() {
    let (source, _) = resolve(
        start(dflash_generation(&[1, 2, 3], 2), 3),
        &[10],
        Some(feature(45)),
    );
    let checkpoint = source.method_checkpoint().unwrap();
    assert!(checkpoint.retained_bytes() > 0);
    let mut resumed = dflash_fresh(&[1, 2, 3, 21, 22, 23, 24, 25, 26], 2);
    resumed.resume_at(Some((3, &checkpoint))).unwrap();
    let (mut resumed, flush_ops) = draft(resumed, 4);
    assert_eq!(flush_ops.len(), 1);
    let (entered, _, pos, proposals) = head_parts(&flush_ops[0]);
    assert_eq!((pos, entered, proposals.len()), (2, vec![TokenId(21)], 0));
    reconcile_head(&mut resumed, &flush_ops[0], &[]);

    let chunk1 = start(resumed, 4);
    assert_eq!(primed(&chunk1), Some((tokens(&[22, 23, 24, 25]), 3, 7)));
    let tr = chunk1
        .prepare_round_transition(
            RequestId(1),
            &[],
            Vec::new(),
            Vec::new(),
            Some(feature(46)),
            &mut NoRead,
        )
        .unwrap();
    let (resumed, effects) = chunk1.commit(tr);
    assert!(effects.operations.is_empty());

    let closing = start(resumed, 4);
    assert_eq!(primed(&closing), Some((tokens(&[26]), 7, 9)));
}

/// Regression test for Issue #586: after a decode round that published no
/// features (`skipped > 0`), resuming DFlash from its checkpoint must still
/// prime subsequent prompt chunks on-device with `draft_from` adjusted by
/// `skipped`.
#[test]
fn dflash_skipped_checkpoint_primes_resumed_prefill_on_device() {
    let mut configured = options();
    configured.method = MethodChoice::DFlash { proposals: 2 };
    let method: Arc<dyn Method> = Arc::new(DFlash::new("fixture", 2).unwrap().adaptive());
    let prompt = tokens(&[1, 2, 3]);
    let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
    let source = resident(
        Generation::new_with_method(prompt, layout, configured.clone(), None, method.clone())
            .unwrap(),
    );
    let (mut source, _) = resolve(start(source, 3), &[10], Some(feature(47)));
    source.take(4).unwrap();
    let (mut source, draft_ops) = draft(source, 4);
    reconcile_head(&mut source, &draft_ops[0], &[(11, 0), (12, 0)]);
    let verify_round = start(source, 4);
    let sample_count = verify_round.round_forward().selects.len();
    let verify_samples: Vec<u32> = (0..sample_count).map(|i| 20 + i as u32).collect();
    let (source, _) = resolve(verify_round, &verify_samples, None);
    let checkpoint = source.method_checkpoint().unwrap();
    let MethodCheckpoint::DFlash(state) = &checkpoint else {
        panic!("expected DFlash checkpoint");
    };
    assert_eq!((state.position(), state.target_rows()), (3, 4));

    let prompt2 = tokens(&[1, 2, 3, 10, 21, 22, 23, 24, 25, 26]);
    let layout2 = InputLayout::new(prompt2.len(), Vec::new()).unwrap();
    let mut resumed =
        Generation::new_with_method(prompt2, layout2, configured, None, method).unwrap();
    resumed.resume_at(Some((4, &checkpoint))).unwrap();
    let chunk1 = start(resumed, 4);
    assert_eq!(primed(&chunk1), Some((tokens(&[22, 23, 24, 25]), 3, 7)));
    let planned = chunk1.planned_prefill(RequestId(1), 4, None, 1).unwrap();
    let [Operation::Forward {
        prime: Some(prime), ..
    }] = planned.as_slice()
    else {
        panic!("planned chunk with skipped > 0 must prime on-device");
    };
    assert_eq!((prime.position, prime.draft_from), (7, 9));
}

/// Regression test for Issue #586: resuming non-fronting MTP from a
/// post-generation checkpoint (`open: Host`) flushes 1 row, records
/// `DraftTail::Entered(next_token)` for checkpoint compatibility, and primes
/// every subsequent prompt chunk on-device.
#[test]
fn mtp_terminal_checkpoint_flushes_once_then_primes_on_device() {
    let (source, _) = resolve(
        start(mtp_generation(&[1, 2, 3], 2), 3),
        &[10],
        Some(feature(48)),
    );
    let checkpoint = source.method_checkpoint().unwrap();
    let mut resumed = mtp_fresh(&[1, 2, 3, 21, 22, 23, 24, 25, 26], 2);
    resumed.resume_at(Some((3, &checkpoint))).unwrap();

    let (mut resumed, flush_ops) = draft(resumed, 4);
    assert_eq!(flush_ops.len(), 1);
    let (entered, _, pos, proposals) = head_parts(&flush_ops[0]);
    assert_eq!((pos, entered, proposals.len()), (2, vec![TokenId(21)], 0));
    reconcile_head(&mut resumed, &flush_ops[0], &[]);

    let mid_cp = resumed.method_checkpoint().unwrap();
    assert_eq!(
        mid_cp.compatibility(),
        CheckpointCompatibility::Mtp {
            entered: Some(TokenId(21)),
        }
    );

    let chunk1 = start(resumed, 4);
    assert_eq!(primed(&chunk1), Some((tokens(&[22, 23, 24]), 3, 7)));
    let planned = chunk1.planned_prefill(RequestId(1), 4, None, 1).unwrap();
    let [Operation::Forward {
        prime: Some(prime), ..
    }] = planned.as_slice()
    else {
        panic!("planned MTP chunk must prime on-device");
    };
    assert_eq!(
        (prime.tokens.clone(), prime.position, prime.boundary),
        (tokens(&[25, 26]), 6, true)
    );

    let features = feature(49);
    let boundary = FeatureRef::logical(features.domain().clone(), 1, 4).unwrap();
    let tr = chunk1
        .prepare_round_transition(
            RequestId(1),
            &[],
            Vec::new(),
            Vec::new(),
            Some(features.with_boundary(boundary.clone()).unwrap()),
            &mut NoRead,
        )
        .unwrap();
    let (resumed, effects) = chunk1.commit(tr);
    assert!(effects.operations.is_empty());

    let closing = start(resumed, 4);
    assert_eq!(primed(&closing), Some((tokens(&[25, 26]), 6, 9)));
    let (mut resumed, effects) = resolve(closing, &[88], Some(feature(50)));
    assert!(effects.is_empty());
    resumed.take(4).unwrap();
    let (_, draft_ops) = draft(resumed, 4);
    let (draft_tokens, _, draft_pos, _) = head_parts(&draft_ops[0]);
    assert_eq!((draft_pos, draft_tokens), (8, vec![TokenId(88)]));
    drop(boundary);
}

/// Regression test for Issue #586: resuming fronting MTP (`FrontState`) from a
/// trailing host checkpoint flushes its pending/open rows once, then primes
/// every subsequent prompt chunk on-device.
#[test]
fn front_mtp_trailing_checkpoint_flushes_once_then_primes_on_device() {
    let method: Arc<dyn Method> =
        Arc::new(Mtp::new("fixture-front", 3).unwrap().fronting().unwrap());
    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals: 3 };
    let prompt = tokens(&[1, 2, 3, 4]);
    let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
    let source = resident(
        Generation::new_with_method(prompt, layout, configured.clone(), None, method.clone())
            .unwrap(),
    );
    let (mut source, _) = resolve(start(source, 4), &[10], Some(feature(51)));
    source.take(4).unwrap();
    let verify_round = match source.start_round(RequestId(1), 4, FrontGrant::Verify(2)) {
        Ok(RoundStart::Target(round)) => round,
        _ => panic!("expected verify round"),
    };
    let (source, _) = resolve(verify_round, &[20], Some(feature(52)));
    let checkpoint = source.method_checkpoint().unwrap();
    assert!(checkpoint.retained_bytes() > 0);

    let prompt2 = tokens(&[1, 2, 3, 4, 10, 31, 32, 33, 34, 35, 36]);
    let layout2 = InputLayout::new(prompt2.len(), Vec::new()).unwrap();
    let mut resumed =
        Generation::new_with_method(prompt2, layout2, configured, None, method).unwrap();
    resumed.resume_at(Some((5, &checkpoint))).unwrap();

    let (mut resumed, flush_ops) = draft(resumed, 4);
    assert_eq!(flush_ops.len(), 1);
    let (entered, _, pos, proposals) = head_parts(&flush_ops[0]);
    assert_eq!((pos, entered, proposals.len()), (4, vec![TokenId(31)], 0));
    reconcile_head(&mut resumed, &flush_ops[0], &[]);

    let chunk1 = start(resumed, 4);
    assert_eq!(primed(&chunk1), Some((tokens(&[32, 33, 34]), 5, 9)));
    let features = feature(53);
    let boundary = FeatureRef::logical(features.domain().clone(), 1, 4).unwrap();
    let tr = chunk1
        .prepare_round_transition(
            RequestId(1),
            &[],
            Vec::new(),
            Vec::new(),
            Some(features.with_boundary(boundary.clone()).unwrap()),
            &mut NoRead,
        )
        .unwrap();
    let (resumed, effects) = chunk1.commit(tr);
    assert!(effects.operations.is_empty());

    let closing = start(resumed, 4);
    assert_eq!(primed(&closing), Some((tokens(&[35, 36]), 8, 11)));
    drop(boundary);
}

/// Regression test for the `b91af6965` pressure-yield unresolved-transaction
/// crash across `DFlash` (`Entering` from deferred priming AND `Drafting` from
/// decode): calling `suspend_drafter_for_yield()` must abort the unresolved
/// head transaction, preserve exact `checkpoint().accounts_for(resident_position)`
/// accounting, allow subsequent plain decode steps without error (suppressing
/// feature demand and maintenance head ops), and allow clean re-entry if the
/// drafter is later restored.
#[test]
fn dflash_suspend_drafter_for_yield_aborts_entering_and_drafting_transactions_and_restores() {
    // 1. `RoundStage::Entering` (deferred priming Head op dropped on yield).
    let mut configured = options();
    configured.method = MethodChoice::DFlash { proposals: 3 };
    let method: Arc<dyn Method> = Arc::new(
        DFlash::new("dflash-yield-entering", 3)
            .unwrap()
            .with_deferred_prefill_priming(4)
            .adaptive(),
    );
    let prompt = tokens(&[1, 2, 3, 4]);
    let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
    let gen = resident(
        Generation::new_with_method(prompt, layout, configured.clone(), None, method.clone())
            .unwrap(),
    );
    let (mut gen, prime_effects) = resolve(start(gen, 4), &[10], Some(feature(60)));
    assert_eq!(prime_effects.len(), 1, "deferred priming emits an Entering Head op");
    assert!(matches!(
        &prime_effects[0],
        Operation::Head { proposals, .. } if proposals.is_empty()
    ));
    assert!(
        gen.method_checkpoint().is_err(),
        "unresolved Entering transaction blocks checkpoint before suspend"
    );

    // Yield fires before the Entering Head op runs -> suspend aborts it cleanly.
    gen.suspend_drafter_for_yield();
    assert_eq!(
        gen.method_choice(),
        MethodChoice::DFlash { proposals: 3 },
        "adaptive DFlash method is retained for PLD and future drafter restore"
    );
    let cp = gen.method_checkpoint().expect("checkpoint succeeds once Entering tx aborted");
    assert!(cp.accounts_for(4), "position + skipped must account for all 4 prefilled rows");

    // Next decode round runs plain without Demand::FEATURES and observes cleanly.
    gen.take(4).unwrap();
    let plain_round = start(gen, 4);
    assert!(!plain_round.round_forward().demand.contains(Demand::FEATURES));
    let (mut gen, effects) = resolve(plain_round, &[11], None);
    assert!(effects.is_empty());
    assert!(gen.method_checkpoint().unwrap().accounts_for(5));

    // Restore drafter (`observe_drafter_yielded(false)`): next round taps features
    // and following round drafts cleanly at contiguous head position 0.
    gen.observe_drafter_yielded(false);
    gen.take(4).unwrap();
    let tap_round = start(gen, 4);
    assert!(tap_round.round_forward().demand.contains(Demand::FEATURES));
    let (mut gen, effects) = resolve(tap_round, &[12], Some(feature(61)));
    assert!(effects.is_empty());
    gen.take(4).unwrap();
    let (mut gen, draft_ops) = draft(gen, 4);
    let (entered, _, pos, proposals) = head_parts(&draft_ops[0]);
    assert_eq!((pos, entered, proposals.len()), (0, vec![TokenId(12)], 3));

    // 2. `RoundStage::Drafting` (decode drafting Head op dropped on yield).
    assert!(
        gen.method_checkpoint().is_err(),
        "unresolved Drafting transaction blocks checkpoint before suspend"
    );
    gen.suspend_drafter_for_yield();
    let cp_after_draft_abort = gen
        .method_checkpoint()
        .expect("checkpoint succeeds once Drafting tx aborted");
    assert!(
        cp_after_draft_abort.accounts_for(6),
        "Drafting abort must not double-count cloned tail rows"
    );
    let plain_after_draft = start(gen, 4);
    assert!(!plain_after_draft.round_forward().demand.contains(Demand::FEATURES));
    let (gen, effects) = resolve(plain_after_draft, &[13], None);
    assert!(effects.is_empty());
    assert!(gen.method_checkpoint().unwrap().accounts_for(7));
}

/// Regression for Issue #716: while an adaptive DFlash drafter is
/// runtime-yielded (`suppresses_head_work() == true`), zero-cost PLD
/// verification passes (`rows.acceptable()` non-empty) must still suppress
/// `Demand::FEATURES` and `publishes_behind()`, avoiding tapped target block
/// graphs and `draft_fusion` readout work whose features `observe()` discards.
#[test]
fn dflash_yielded_pld_round_suppresses_demand_features_and_publishes_behind() {
    let mut configured = options();
    configured.method = MethodChoice::DFlash { proposals: 3 };
    let method: Arc<dyn Method> = Arc::new(
        DFlash::new("dflash-yield-pld", 3)
            .unwrap()
            .with_max_verify_proposals(6)
            .unwrap()
            .adaptive(),
    );
    // Prompt containing a repeated 6-token pattern `[10, 11, 12, 13, 14, 15]`
    // so emitting `[10, 11, 12]` matches the 3-token suffix and triggers PLD
    // proposals `[13, 14, 15]`.
    let prompt = tokens(&[1, 2, 10, 11, 12, 13, 14, 15, 20, 21]);
    let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
    method.observe_drafter_yielded(true);
    let gen = resident(
        Generation::new_with_method(prompt, layout, configured, None, method).unwrap(),
    );
    let prefill = start(gen, 10);
    assert!(
        !prefill.round_forward().demand.contains(Demand::FEATURES),
        "yielded DFlash prefill must suppress Demand::FEATURES"
    );
    let (mut gen, effects) = resolve(prefill, &[10], None);
    assert!(effects.is_empty());

    // Emit `11`, `12` so the suffix ends with `[10, 11, 12]` (3-gram PLD match).
    gen.take(4).unwrap();
    let r1 = start(gen, 4);
    assert!(!r1.round_forward().demand.contains(Demand::FEATURES));
    assert!(!r1.publishes_behind());
    let (mut gen, _) = resolve(r1, &[11], None);

    gen.take(4).unwrap();
    let r2 = start(gen, 4);
    assert!(!r2.round_forward().demand.contains(Demand::FEATURES));
    assert!(!r2.publishes_behind());
    let (mut gen, _) = resolve(r2, &[12], None);

    // Next decode round has a PLD match `[13, 14, 15]` (multi-row verify pass).
    gen.take(4).unwrap();
    let pld_round = start(gen, 4);
    assert!(
        pld_round.round_forward().tokens.len() > 1,
        "expected yielded DFlash to emit a multi-row PLD verify pass, got {} row(s)",
        pld_round.round_forward().tokens.len()
    );
    assert!(
        !pld_round.round_forward().demand.contains(Demand::FEATURES),
        "yielded DFlash PLD verify pass must not request Demand::FEATURES"
    );
    assert!(
        !pld_round.publishes_behind(),
        "yielded DFlash PLD verify pass must not set publishes_behind"
    );
    let (gen, effects) = resolve(pld_round, &[13, 14, 15, 16], None);
    assert!(effects.is_empty());
    assert!(gen.method_checkpoint().unwrap().accounts_for(16));
}

/// Verify `suspend_drafter_for_yield()` on `Mtp::reading_target` (`TargetReading`
/// `Drafting`).
#[test]
fn mtp_target_reading_suspend_drafter_for_yield_aborts_drafting() {
    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals: 2 };
    let target_reading: Arc<dyn Method> = Arc::new(
        Mtp::reading_target("tr-mtp-yield", 2).unwrap().adaptive(),
    );
    let prompt = tokens(&[1, 2, 3]);
    let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
    let gen = resident(
        Generation::new_with_method(prompt, layout, configured, None, target_reading).unwrap(),
    );
    let (mut gen, _) = resolve(start(gen, 3), &[10], Some(feature(62)));
    gen.take(4).unwrap();
    let (mut gen, draft_ops) = draft(gen, 4);
    assert_eq!(draft_ops.len(), 1);
    gen.suspend_drafter_for_yield();
    assert!(gen.method_checkpoint().unwrap().accounts_for(3));
    let (gen, effects) = resolve(start(gen, 4), &[11], None);
    assert!(effects.is_empty());
    assert!(gen.method_checkpoint().unwrap().accounts_for(4));
}

/// Verify `suspend_drafter_for_yield()` on fronting MTP (`FrontState`) with
/// unresolved `FrontRound::Head` (from Verify trailing pairs) and abandoned
/// `FrontRound::Pass`.
#[test]
fn front_mtp_suspend_drafter_for_yield_aborts_head_and_pass() {
    let mut configured = options();
    configured.method = MethodChoice::Mtp { proposals: 2 };
    let prompt = tokens(&[1, 2, 3]);
    let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
    let front_method: Arc<dyn Method> = Arc::new(
        Mtp::new("front-mtp-yield", 2).unwrap().fronting().unwrap(),
    );
    let gen = resident(
        Generation::new_with_method(prompt, layout, configured, None, front_method).unwrap(),
    );
    let (mut gen, _) = resolve(start(gen, 3), &[10], Some(feature(63)));
    gen.take(4).unwrap();
    // Run a Verify pass so `FrontState` holds trailing pairs, then `start_round`
    // emits `FrontRound::Head(tx)`.
    let verify_round = match gen.start_round(RequestId(1), 4, FrontGrant::Verify(2)) {
        Ok(RoundStart::Target(round)) => round,
        _ => panic!("expected verify round"),
    };
    let (mut gen, _) = resolve(verify_round, &[20], Some(feature(64)));
    gen.take(4).unwrap();
    let (mut gen, head_ops) = match gen.start_round(RequestId(1), 4, FrontGrant::UpTo(2)) {
        Ok(RoundStart::Method(gen, ops)) => (gen, ops),
        _ => panic!("expected pending FrontRound::Head op"),
    };
    assert_eq!(head_ops.len(), 1);
    assert!(
        gen.method_checkpoint().is_err(),
        "unresolved FrontRound::Head blocks checkpoint before suspend"
    );

    gen.suspend_drafter_for_yield();
    let cp = gen
        .method_checkpoint()
        .expect("checkpoint succeeds once FrontRound::Head is aborted");
    assert!(cp.accounts_for(4), "FrontState checkpoint must account for all 4 rows");

    // Even if caller passes a non-Plain grant while yielded, `Generation`
    // enforces `FrontGrant::Plain` and observes cleanly with zero head work.
    let plain_round = match gen.start_round(RequestId(1), 4, FrontGrant::UpTo(2)) {
        Ok(RoundStart::Target(round)) => round,
        _ => panic!("yielded FrontState must run plain target pass"),
    };
    assert!(plain_round.round_forward().chain.is_none());
    assert!(!plain_round.round_forward().demand.contains(Demand::FEATURES));
    let (mut gen, effects) = resolve(plain_round, &[21], None);
    assert!(effects.is_empty());
    assert!(gen.method_checkpoint().unwrap().accounts_for(5));

    // Restore drafter (`observe_drafter_yielded(false)`): FrontState re-anchors
    // cleanly on a Front pass and survives abandoning that Front pass on a
    // second yield.
    gen.observe_drafter_yielded(false);
    gen.take(4).unwrap();
    let chained = match gen.start_round(RequestId(1), 4, FrontGrant::UpTo(2)) {
        Ok(RoundStart::Target(round)) => round,
        _ => panic!("restored FrontState must re-anchor with Front pass"),
    };
    assert!(chained.round_forward().chain.is_some());
    let mut abandoned = chained.abandon();
    abandoned.suspend_drafter_for_yield();
    assert!(abandoned.method_checkpoint().unwrap().accounts_for(5));
    let plain_again = match abandoned.start_round(RequestId(1), 4, FrontGrant::Plain) {
        Ok(RoundStart::Target(round)) => round,
        _ => panic!("expected plain pass after Front pass abandon + yield"),
    };
    let (final_gen, effects) = resolve(plain_again, &[22], None);
    assert!(effects.is_empty());
    assert!(final_gen.method_checkpoint().unwrap().accounts_for(6));
}

fn tokens(tokens: &[u32]) -> Vec<TokenId> {
    tokens.iter().copied().map(TokenId).collect()
}
