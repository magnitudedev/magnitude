//! Owned numerical submissions and completed selection decoding. Every flight
//! holds the domain's [`StateBindings`] until its finish returns them.

use super::*;
use crate::programs::SubmittedTarget;

/// The host's turn after a flight finished: until the next launch, the host
/// reconciles the flight and prepares that launch for the flight's requests.
/// The owner's own work between flights, which serves no request (memory
/// observation and what it releases or grows), runs inside the turn but is
/// no part of it: `owner` is the time it took.
pub(super) struct HostTurn {
    since: Instant,
    owner: Duration,
    component_epoch: u64,
    requests: Vec<RequestId>,
}

#[derive(Debug)]
struct OpenVerifyTurn {
    since: Instant,
    owner: Duration,
    head_duration: Duration,
    head_steps: usize,
    begun_regime: crate::experts::RegimeEpoch,
    begun_epoch: u64,
    begun_component_epoch: u64,
    requests: Vec<RequestId>,
}

/// The host's turns after verify passes (§7.1): a verify pass's verdict
/// decides the next pass's tokens, so nothing is queued behind it, and from
/// its completion to the next target launch of one of its requests (the
/// host reconciling it, drafting the next guesses in a head transaction and
/// preparing that launch) the device idles on the host. Each turn separates
/// fixed per-turn host time from the head transaction's drafting time across
/// its `steps` chained passes over the regime-scoped bank-wide turnover window
/// (`experts::RegimeWindow<Turns>` keyed on `(regime_epoch, bank_epoch)`),
/// producing the regime's `O(k) = fixed + k * per_step`
/// (`magnitude_cost_model::Regime::overhead`). A turn the owner idled in, or
/// another launch ended first, is no verify pass's; a turn of a load with no
/// expert bank prices no regime and is not timed. The owner's own work in the
/// turn (`owner_worked`) is excluded, a turn spanned by a regime or bank-epoch
/// transition is dropped, and turns measured in a prior physical regime are
/// inapplicable by construction.
#[derive(Debug)]
pub(super) struct VerifyTurns {
    open: Option<OpenVerifyTurn>,
    latest: crate::experts::RegimeWindow<Turns>,
    /// Most recent positive mean verify turn duration (`fixed + head`),
    /// preserved across target bank `regime_epoch` / `bank_epoch` transitions
    /// because resident drafter turn duration does not depend on target bank
    /// slots (`DraftWindow` must not silently vanish after elastic bank growth).
    last_mean_turn: Option<f64>,
}

impl Default for VerifyTurns {
    fn default() -> Self {
        Self {
            open: None,
            latest: crate::experts::RegimeWindow::new(crate::experts::RegimeEpoch::ZERO, 0),
            last_mean_turn: None,
        }
    }
}

/// Timed turns' fixed seconds, turn count, head-drafting seconds, and total
/// head drafting steps, counted per bank-wide epoch in a
/// [`Window`](crate::experts::Window).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Turns {
    fixed_seconds: f64,
    turns: u64,
    head_seconds: f64,
    head_steps: u64,
}

impl crate::experts::Tally for Turns {
    fn is_empty(&self) -> bool {
        self.turns == 0
    }
}

impl VerifyTurns {
    /// A verify pass of `requests` completed at `since` at `(regime, epoch)`
    /// (none without a bank).
    pub(super) fn begin(
        &mut self,
        since: Instant,
        epochs: Option<(u64, u64)>,
        component_epoch: u64,
        requests: Vec<RequestId>,
    ) {
        self.open = epochs.map(|(begun_regime, begun_epoch)| OpenVerifyTurn {
            since,
            owner: Duration::ZERO,
            head_duration: Duration::ZERO,
            head_steps: 0,
            begun_regime: crate::experts::RegimeEpoch::new(begun_regime),
            begun_epoch,
            begun_component_epoch: component_epoch,
            requests,
        });
    }

    /// Whether an unclosed verify turn (including a 1-row `FrontEntry::Verify`
    /// re-anchor pass transitioning into `Operation::Head` -> `Verify`) is
    /// currently open for any active request matching `is_active`.
    pub(super) fn is_open_for(&self, is_active: impl FnMut(&RequestId) -> bool) -> bool {
        self.open
            .as_ref()
            .is_some_and(|turn| turn.requests.iter().any(is_active))
    }

    /// The owner spent `spent` on its own work during the open verify turn:
    /// excluded from the turn's duration, mirroring [`HostTurn`].
    pub(super) fn owner_worked(&mut self, spent: Duration) {
        if let Some(turn) = &mut self.open {
            turn.owner += spent;
        }
    }

    /// A head transaction for `requests` running `steps` drafting passes
    /// finished after `duration` during the open verify turn: accumulate its
    /// drafting time and step count so `launched` separates fixed host turn
    /// time from per-step head drafting time.
    pub(super) fn head_finished(&mut self, requests: &[RequestId], steps: usize, duration: Duration) {
        let Some(turn) = &mut self.open else {
            return;
        };
        if steps > 0 && requests.iter().any(|request| turn.requests.contains(request)) {
            turn.head_duration += duration;
            turn.head_steps += steps;
        }
    }

    /// A target launch of `requests` submitted at `started` ends the open
    /// turn: timed where it carries one of the turn's requests and neither
    /// `regime`, `bank_epoch`, nor optional-component residency changed during
    /// the turn, counted into `(regime, epoch)` (none without a bank).
    pub(super) fn launched(
        &mut self,
        requests: &[RequestId],
        started: Instant,
        epochs: Option<(u64, u64)>,
        component_epoch: u64,
    ) {
        let Some(turn) = self.open.take() else {
            return;
        };
        let Some((regime, epoch)) = epochs else {
            return;
        };
        let regime = crate::experts::RegimeEpoch::new(regime);
        if regime != turn.begun_regime
            || epoch != turn.begun_epoch
            || component_epoch != turn.begun_component_epoch
        {
            return;
        }
        if requests.iter().any(|request| turn.requests.contains(request)) {
            let total = started
                .saturating_duration_since(turn.since)
                .saturating_sub(turn.owner)
                .as_secs_f64();
            let tally = self.latest.count(regime, epoch);
            if turn.head_steps > 0 {
                let head = turn.head_duration.as_secs_f64().min(total);
                tally.fixed_seconds += (total - head).max(0.0);
                tally.head_seconds += head;
                tally.head_steps += turn.head_steps as u64;
            } else {
                tally.fixed_seconds += total;
            }
            tally.turns += 1;
            if let Some(mean) = self.snapshot_mean_turn(regime, epoch) {
                self.last_mean_turn = Some(mean);
            }
        }
    }

    /// The open turn ends untimed: the owner idled, or the device ran
    /// other work.
    pub(super) fn interrupt(&mut self) {
        self.open = None;
    }

    /// `O(k) = fixed + k * per_step` over the regime-scoped bank-wide epoch
    /// window at `(regime, epoch)`; none before a turn is timed in `regime`.
    pub(super) fn overhead(&self, regime: u64, epoch: u64) -> Option<magnitude_cost_model::VerifyOverhead> {
        let (first, second) = self.latest.snapshot(crate::experts::RegimeEpoch::new(regime), epoch)?;
        let fixed_seconds = first.fixed_seconds + second.map_or(0.0, |t| t.fixed_seconds);
        let turns = first.turns + second.map_or(0, |t| t.turns);
        if turns == 0 {
            return None;
        }
        let head_seconds = first.head_seconds + second.map_or(0.0, |t| t.head_seconds);
        let head_steps = first.head_steps + second.map_or(0, |t| t.head_steps);
        let fixed = (fixed_seconds / turns as f64).max(0.0);
        let per_step = if head_steps > 0 {
            (head_seconds / head_steps as f64).max(0.0)
        } else {
            0.0
        };
        Some(magnitude_cost_model::VerifyOverhead { fixed, per_step })
    }

    fn snapshot_mean_turn(&self, regime: crate::experts::RegimeEpoch, epoch: u64) -> Option<f64> {
        let (first, second) = self.latest.snapshot(regime, epoch)?;
        let total = first.fixed_seconds
            + first.head_seconds
            + second.map_or(0.0, |t| t.fixed_seconds + t.head_seconds);
        let turns = first.turns + second.map_or(0, |t| t.turns);
        (turns > 0).then(|| (total / turns as f64).max(0.))
    }

    /// Mean total verify turn duration (`fixed + head`) over the regime-scoped
    /// bank-wide epoch window at `(regime, epoch)`, falling back to the most
    /// recent positive mean across target bank resizes so `DraftWindow` stays
    /// active after elastic bank growth.
    pub(super) fn mean_turn(&self, regime: u64, epoch: u64) -> Option<f64> {
        self.snapshot_mean_turn(crate::experts::RegimeEpoch::new(regime), epoch)
            .or(self.last_mean_turn)
    }
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Combined heavy lifecycle epoch across optional components (drafter head
    /// and vision encoder): bumps whenever either component parks to host RAM,
    /// restores from host RAM, freshly binds, or unloads.
    pub(super) fn component_lifecycle_epoch(&self) -> u64 {
        self.head_component
            .lifecycle_epoch()
            .wrapping_add(self.vision_component.lifecycle_epoch())
    }

    /// A finished flight of `requests` hands the host its turn.
    pub(super) fn begin_host_turn(&mut self, requests: impl IntoIterator<Item = RequestId>) {
        self.host_turn = Some(HostTurn {
            since: Instant::now(),
            owner: Duration::ZERO,
            component_epoch: self.component_lifecycle_epoch(),
            requests: requests.into_iter().collect(),
        });
    }

    /// When the service of a launch of `requests` submitted at `submitted`
    /// starts: where the flight before it finished, when that flight
    /// carried one of its requests, the owner did not idle since, and no
    /// optional component parked/restored/imported/unloaded during the turn,
    /// so a launch is charged the steady-state host work that prepared it
    /// (a round's host time is part of its cost), less the owner's own work
    /// in that turn; at its submission otherwise, so neither idle time,
    /// one-time component restore/import latency, nor another request's work
    /// is charged to it.
    pub(super) fn service_start(&mut self, requests: &[RequestId], submitted: Instant) -> Instant {
        let component_epoch = self.component_lifecycle_epoch();
        match self.host_turn.take() {
            Some(turn)
                if turn.component_epoch == component_epoch
                    && requests.iter().any(|request| turn.requests.contains(request)) =>
            {
                (turn.since + turn.owner).min(submitted)
            }
            _ => submitted,
        }
    }

    /// The owner spent `spent` on its own work, which serves no request: the
    /// running host and verify turns, if any, are charged none of it.
    pub fn owner_worked(&mut self, spent: Duration) {
        if let Some(turn) = &mut self.host_turn {
            turn.owner += spent;
        }
        self.verify_turns.owner_worked(spent);
    }

    /// The owner spent `spent` on flight-boundary memory observation: excluded
    /// from the next launch's `host_turn`, but NOT subtracted from an open
    /// `verify_turns` gap — on unpipelined verify rounds the GPU sits idle
    /// during flight-boundary observation, whereas pipelined plain decode
    /// overlaps it behind the queued GPU flight.
    pub fn boundary_owner_worked(&mut self, spent: Duration) {
        if let Some(turn) = &mut self.host_turn {
            turn.owner += spent;
        }
    }

    /// The owner has no work: time until its next launch is idle, not
    /// service, and no verify pass's turn.
    pub fn host_idle(&mut self) {
        self.host_turn = None;
        self.verify_turns.interrupt();
    }
}

pub struct VisionFlight<F: ProgramFamily = NativeFamily> {
    pub(super) request: RequestId,
    pub(super) image: ImageRef,
    pub(super) submission: F::VisionSubmission,
    pub(super) started: Instant,
    /// The epoch the flight's launches are timed across ([`LaunchEpoch`]).
    pub(super) epoch: Option<LaunchEpoch>,
    pub(super) bindings: StateBindings,
}

impl<F: ProgramFamily> VisionFlight<F> {
    pub fn completion(&mut self) -> &mut dyn Completion {
        self.submission.completion()
    }
}

pub struct HeadFlight<F: ProgramFamily = NativeFamily> {
    /// Per slot: request, entry rows, proposals.
    pub(super) requests: Vec<(RequestId, usize, usize)>,
    /// Selections per slot in the submitted graph.
    pub(super) steps: usize,
    pub(super) submission: F::HeadSubmission,
    pub(super) started: Instant,
    /// Host phase timestamps for `MAGNITUDE_TRACE_FLIGHTS` attribution:
    /// `(entered_submit, before_family_submit, after_family_submit)`.
    pub(super) phases: (Instant, Instant, Instant),
    /// The epoch the flight's launches are timed across ([`LaunchEpoch`]).
    pub(super) epoch: Option<LaunchEpoch>,
    /// Optional one-flight launch attribution for diagnosing a proposing head.
    pub(super) launch_trace: Option<seismic::SubmissionTrace>,
    pub(super) bindings: StateBindings,
}

impl<F: ProgramFamily> HeadFlight<F> {
    pub fn completion(&mut self) -> &mut dyn Completion {
        self.submission.completion()
    }
}

/// A prompt chunk's drafter entry, drafted on the device behind its target
/// flight, conditioned by the flight's feature output. Only completion may
/// resolve its head advance; a final target token may publish earlier.
pub(super) struct PrimingFlight<H> {
    pub(super) request: RequestId,
    pub(super) submission: H,
    /// How the drafter entry's head advance resolves at finish.
    pub(super) continuation: PrimingContinuation,
}

/// How a [`PrimingFlight`]'s head advance resolves at finish.
pub(super) enum PrimingContinuation {
    /// An ordinary flight: its advance already owns the accepted head state.
    Ordinary,
    /// A claimed queued step whose head state nobody claimed: its successor
    /// rows are discarded.
    Unclaimed,
    /// A claimed queued step whose successor advance attaches to this
    /// accepted head state.
    Accepted(SequenceState),
}

/// A front head launch's parts secured before it launches, behind a target
/// step whose forwards chain (`crate::two_row`): per slot of its step, in
/// slot order, its request, its head advance `A` (one committed entry row,
/// then a scratch row per front row of the slot) and its entry rows'
/// selections; and its launch leases. A step launched first secures
/// [`HeldFront`]; a step queued behind another, successors of its
/// predecessor's head advances or of its drafter entry, which drop with it
/// where nobody claims it, its launch never run.
pub(super) struct FrontHead<A> {
    pub(super) slots: Vec<SecuredFrontSlot<A>>,
    pub(super) graph_workspace: NativeGraphWorkspaceLease,
    pub(super) graph_output: NativeGraphOutputLease,
}

pub(super) struct SecuredFrontSlot<A> {
    pub(super) request: RequestId,
    pub(super) advance: A,
    pub(super) selects: Vec<crate::SelectSpec>,
}

impl<A> FrontHead<A> {
    /// The same launch, each slot's advance `advance`'s of it.
    pub(super) fn map<B>(self, mut advance: impl FnMut(A) -> B) -> FrontHead<B> {
        let Self { slots, graph_workspace, graph_output } = self;
        FrontHead {
            slots: slots
                .into_iter()
                .map(|slot| SecuredFrontSlot { request: slot.request, advance: advance(slot.advance), selects: slot.selects })
                .collect(),
            graph_workspace,
            graph_output,
        }
    }
}

/// A front head launch's advances that join nothing as it finishes, each
/// holding what its outcome commits: a launched step's, as its reservation
/// secures them (`reserve_front`), or a claimed closing chunk's.
pub(super) enum HeldFront {
    /// A decode launch's: each slot's advance over its request's accepted
    /// head state, taken out of the domain, which its outcome commits
    /// (`FrontAdvance::Step`).
    Accepted(FrontHead<OwnedStateAdvance>),
    /// The prompt's closing chunk's: its advance following the chunk's
    /// drafter entry, which its outcome joins once that commits
    /// (`FrontAdvance::Entry`).
    Entry(FrontHead<OwnedSuccessorAdvance>),
}

impl HeldFront {
    /// Return what it secured, unlaunched, to `head`: an advance over a
    /// request's accepted head state returns that state; one following a
    /// drafter entry drops, its rows and bank with it.
    pub(super) fn release(self, requests: &mut BTreeMap<RequestId, RequestEntry>) {
        match self {
            Self::Accepted(front) => {
                for slot in front.slots {
                    requests
                        .get_mut(&slot.request)
                        .and_then(RequestEntry::resident_mut)
                        .expect("invariant violated: a released front head's request is not resident")
                        .put_head(slot.advance.abort());
                }
            }
            Self::Entry(front) => drop(front),
        }
    }
}

/// The front head launch behind a step just launched or claimed: it
/// launches right behind the step, before the step queued behind it, once
/// that step's rows are known (`ExecutorDomain::queue_successor`). Its
/// advances' kind is paired with what they join as it finishes.
pub(super) enum DueFront {
    /// Its advances join nothing ([`HeldFront`]).
    Held(HeldFront),
    /// A claimed queued decode pass's: each slot's advance following its
    /// predecessor's, and per slot the accepted head state that advance
    /// attaches to as it finishes, none of a slot nobody claimed (its rows
    /// are discarded).
    Claimed(FrontHead<OwnedSuccessorAdvance>, Vec<Option<SequenceState>>),
}

impl DueFront {
    /// Its slots, their advances as the head lane takes them, and its
    /// leases; and what those advances join as it finishes.
    pub(super) fn into_launch(self) -> (FrontHead<TentativeAdvance>, FrontJoins) {
        match self {
            Self::Held(HeldFront::Accepted(head)) => (head.map(TentativeAdvance::Accepted), FrontJoins::Accepted),
            Self::Held(HeldFront::Entry(head)) => (head.map(TentativeAdvance::Successor), FrontJoins::Entry),
            Self::Claimed(head, states) => (head.map(TentativeAdvance::Successor), FrontJoins::Claimed(states)),
        }
    }
}

/// What the head advances of a front head launch on the device join as it
/// finishes (`finish_front`), by the kind of advance it launched
/// ([`DueFront::into_launch`]).
pub(super) enum FrontJoins {
    /// Advances over accepted head states ([`HeldFront::Accepted`]).
    Accepted,
    /// The closing chunk's advance following its drafter entry
    /// ([`HeldFront::Entry`]).
    Entry,
    /// A claimed decode pass's successor advances, and the states they
    /// attach to ([`DueFront::Claimed`]).
    Claimed(Vec<Option<SequenceState>>),
}

/// A front head launch on the device.
pub(super) struct FrontFlight<H> {
    pub(super) submission: H,
    pub(super) joins: FrontJoins,
}

/// One submitted target step: a group's flight, or a step queued behind one
/// (`queue`).
pub(super) struct TargetWork<F: ProgramFamily> {
    pub(super) requests: Vec<(
        RequestId,
        usize,
        Option<crate::ConditioningRef>,
        WorkKind,
        usize,
    )>,
    pub(super) submission: F::TargetSubmission,
    /// The drafter entry of the step's prompt chunk, when it primes one.
    pub(super) priming: Option<PrimingFlight<F::HeadSubmission>>,
    /// The front head launch on the device behind the step, when its
    /// forwards chain and it launched: a queued step's launches as it is
    /// claimed (`QueuedStep`).
    pub(super) front: Option<FrontFlight<F::HeadSubmission>>,
    /// Optional attribution for one prefill flight selected by diagnostics.
    pub(super) launch_trace: Option<seismic::SubmissionTrace>,
    pub(super) started: Instant,
    /// The epoch the flight's launches are timed across ([`LaunchEpoch`]).
    pub(super) epoch: Option<LaunchEpoch>,
    /// When the device could begin this step: its submission, or for a step
    /// queued behind its predecessor, the predecessor's completion. The step's physical duration is measured from here, so
    /// pipelined steps never charge their predecessor's time again.
    pub(super) runnable: Instant,
    /// When the domain last read a selection before this step was submitted.
    pub(super) previous_selection: Option<Instant>,
    /// Identifies the step a queued step follows.
    pub(super) id: u64,
    /// For a claimed queued step, per slot, what its advance continues at
    /// finish. `None` for an ordinary step.
    pub(super) continuation: Option<Vec<Source>>,
    /// Whether it runs a verify pass (`ExecutorDomain::verify_pass`): the
    /// host's turn after it is a verify turn (`VerifyTurns`). A queued step
    /// never is.
    pub(super) verifies: bool,
    /// Whether any forward in the flight demands features (`Demand::FEATURES`),
    /// e.g. a 1-row `FrontEntry::Verify` re-anchor pass transitioning from
    /// plain decode into verify (not steady-state plain decode `T(0)`).
    pub(super) demands_features: bool,
}

/// What a claimed queued step's slot continues at finish.
pub(super) enum Source {
    /// Nothing: nobody claimed the slot, and its rows are discarded.
    Unclaimed,
    /// The accepted state its successor advance attaches to.
    Accepted(SequenceState),
    /// The chain its chained chunk joins, which the chunk carries until its
    /// outcome reconciles or aborts.
    Chain(OwnedChainAdvance),
}

pub struct TargetFlight<F: ProgramFamily = NativeFamily> {
    pub(super) work: TargetWork<F>,
    /// The binding right, held while `work` is on the device.
    pub(super) bindings: StateBindings,
}

impl<F: ProgramFamily> TargetFlight<F> {
    pub fn completion(&mut self) -> &mut dyn Completion {
        self.work.submission.completion()
    }
}

pub(crate) fn decode_selected(bytes: &[u8]) -> Result<Vec<Selected>, String> {
    if !bytes.len().is_multiple_of(8) {
        return Err("selection byte count is not a row multiple".into());
    }
    bytes
        .chunks_exact(8)
        .map(|row| {
            let token = i32::from_le_bytes(row[0..4].try_into().expect("four token bytes"));
            let status = i32::from_le_bytes(row[4..8].try_into().expect("four status bytes"));
            match status {
                0 => Ok(Selected::Token(crate::TokenId(
                    u32::try_from(token).map_err(|_| "selected token is negative")?,
                ))),
                1 => Ok(Selected::Empty),
                2 => Ok(Selected::NonFinite),
                // 3: a draft declined its proposal (`draft_confidence`).
                3 => Ok(Selected::Declined),
                _ => Err("selection status is invalid"),
            }
        })
        .collect::<Result<Vec<_>, &str>>()
        .map_err(str::to_owned)
}

pub(crate) fn decode_logprobs(
    tokens: &[u8],
    logprobs: &[u8],
    rows: usize,
) -> Result<Vec<crate::SelectionLogprobs>, String> {
    let top = crate::TOP_LOGPROBS;
    if tokens.len() < rows * top * 8 || logprobs.len() < rows * (top + 1) * 4 {
        return Err("selection log-probability byte count is short of its rows".into());
    }
    let word = |bytes: &[u8], index: usize| -> [u8; 4] {
        bytes[index * 4..index * 4 + 4].try_into().expect("four bytes")
    };
    (0..rows)
        .map(|row| {
            let values = |rank: usize| f32::from_le_bytes(word(logprobs, row * (top + 1) + rank));
            Ok(crate::SelectionLogprobs {
                selected: values(0),
                top: (0..top)
                    .map(|rank| {
                        let token = i32::from_le_bytes(word(tokens, (row * top + rank) * 2));
                        Ok((
                            crate::TokenId(
                                u32::try_from(token).map_err(|_| "a top log-probability token is negative")?,
                            ),
                            values(rank + 1),
                        ))
                    })
                    .collect::<Result<_, &str>>()?,
            })
        })
        .collect::<Result<Vec<_>, &str>>()
        .map_err(str::to_owned)
}

/// The binding right returns only after every submitted use is complete.
pub enum TargetContinuation<F: ProgramFamily> {
    Ready(StateBindings),
    Priming(PrimingCompletionFlight<F>),
}

/// A final prompt entry finishing after the first token was published.
/// The binding right stays here, so neither lane can be checkpointed,
/// evicted, or reused before the head advance resolves.
pub struct PrimingCompletionFlight<F: ProgramFamily> {
    pub(super) work: PrimingFlight<F::HeadSubmission>,
    pub(super) target_end: usize,
    pub(super) bindings: StateBindings,
}

impl<F: ProgramFamily> PrimingCompletionFlight<F> {
    pub fn completion(&mut self) -> &mut dyn Completion {
        self.work.submission.completion()
    }
}

impl<F: ProgramFamily> TargetFlight<F> {
    /// Separate entry completion when the caller publishes this final
    /// chunk's target result before waiting for drafter history.
    pub(super) fn detach_priming(&mut self) -> Option<(PrimingFlight<F::HeadSubmission>, usize)> {
        let work = self.work.priming.take()?;
        let target = &self
            .work
            .submission
            .launch()
            .slot(0)
            .expect("invariant violated: target launch has no slot")
            .advance;
        Some((work, target.position() + target.rows()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Owner work during an open verify turn is excluded from `Regime::overhead`,
    /// and a turn spanned by a bank-epoch change (e.g. a bank resize) is dropped
    /// without rolling the window or evicting clean pre-resize turns.
    #[test]
    fn verify_turns_excludes_owner_work_and_drops_epoch_spanning_turns() {
        let mut turns = VerifyTurns::default();
        let req = RequestId(1);
        let t0 = Instant::now();

        // Clean turn at (regime 0, epoch 0): 10 ms wall time with 7 ms of owner work -> 3 ms.
        turns.begin(t0, Some((0, 0)), 0, vec![req]);
        turns.owner_worked(Duration::from_millis(7));
        turns.launched(&[req], t0 + Duration::from_millis(10), Some((0, 0)), 0);
        let clean = turns.overhead(0, 0).expect("clean turn recorded");
        assert!((clean.fixed - 0.003).abs() < 1e-9, "expected 3 ms after subtracting owner work, got {clean:?}");
        assert_eq!(clean.per_step, 0.0);

        // Epoch-spanning turn within same regime (epoch 0 -> epoch 1) with a 25 ms pause must be
        // skipped AND must not roll the window or evict the clean 3 ms turn.
        turns.begin(t0 + Duration::from_millis(20), Some((0, 0)), 0, vec![req]);
        turns.launched(&[req], t0 + Duration::from_millis(45), Some((0, 1)), 0);
        let after_turnover = turns.overhead(0, 1).expect("clean turn survives turnover within same regime");
        assert!(
            (after_turnover.fixed - 0.003).abs() < 1e-9,
            "epoch-spanning turn must not contaminate or evict clean mean: {after_turnover:?}"
        );

        // Optional-component lifecycle transition (e.g. parked drafter restore or park) spanning
        // an open verify turn must be dropped so restore/park latency never poisons `O(k)`.
        turns.begin(t0 + Duration::from_millis(46), Some((0, 1)), 0, vec![req]);
        turns.launched(&[req], t0 + Duration::from_millis(446), Some((0, 1)), 1);
        let after_component = turns.overhead(0, 1).expect("clean turn survives component transition");
        assert!(
            (after_component.fixed - 0.003).abs() < 1e-9,
            "component-spanning turn must not contaminate clean mean: {after_component:?}"
        );

        // Regime transition (regime 0 -> regime 1) makes old-regime turns inapplicable by construction.
        assert_eq!(turns.overhead(1, 1), None, "prior-regime verify turns must not outlive their regime");

        // Owner work exceeding wall time saturates at 0 without panicking.
        turns.begin(t0 + Duration::from_millis(50), Some((0, 1)), 1, vec![req]);
        turns.owner_worked(Duration::from_millis(10));
        turns.launched(&[req], t0 + Duration::from_millis(52), Some((0, 1)), 1);
        let with_zero = turns.overhead(0, 1).expect("clean turn at epoch 1 recorded");
        assert!((with_zero.fixed - 0.0015).abs() < 1e-9, "mean of 3 ms (epoch 0) and 0 ms (epoch 1): {with_zero:?}");
    }

    /// A verify turn containing a 15-step head transaction separates fixed host
    /// time from per-step head drafting time so `VerifyOverhead::at(k)` scales
    /// linearly with `k` instead of charging 15 head steps to `Verify(2..5)`.
    #[test]
    fn verify_turns_separates_fixed_host_overhead_from_per_step_head_latency() {
        let mut turns = VerifyTurns::default();
        let req = RequestId(1);
        let t0 = Instant::now();

        // Simulate Verify(15) turn: 227 ms total = 2 ms host + 225 ms for 15 head steps (15 ms/step).
        turns.begin(t0, Some((0, 0)), 0, vec![req]);
        turns.head_finished(&[req], 15, Duration::from_millis(225));
        turns.launched(&[req], t0 + Duration::from_millis(227), Some((0, 0)), 0);

        let overhead = turns.overhead(0, 0).expect("turn recorded");
        assert!((overhead.fixed - 0.002).abs() < 1e-9, "fixed={}", overhead.fixed);
        assert!((overhead.per_step - 0.015).abs() < 1e-9, "per_step={}", overhead.per_step);
        assert!((overhead.at(2) - 0.032).abs() < 1e-9, "at(2)={}", overhead.at(2));
        assert!((overhead.at(4) - 0.062).abs() < 1e-9, "at(4)={}", overhead.at(4));
        assert!((overhead.at(15) - 0.227).abs() < 1e-9, "at(15)={}", overhead.at(15));
        assert!((turns.mean_turn(0, 0).unwrap() - 0.227).abs() < 1e-9);

        // Next turn: Verify(3) with 3 ms host + 45 ms for 3 head steps (15 ms/step).
        turns.begin(t0 + Duration::from_millis(300), Some((0, 0)), 0, vec![req]);
        turns.head_finished(&[req], 3, Duration::from_millis(45));
        turns.launched(&[req], t0 + Duration::from_millis(348), Some((0, 0)), 0);

        let refined = turns.overhead(0, 0).expect("refined overhead");
        assert!((refined.fixed - 0.0025).abs() < 1e-9, "fixed={}", refined.fixed);
        assert!((refined.per_step - 0.015).abs() < 1e-9, "per_step={}", refined.per_step);
    }

    #[test]
    fn verify_turns_mean_turn_survives_bank_and_regime_epoch_growth() {
        let mut turns = VerifyTurns::default();
        let req = RequestId(1);
        let t0 = Instant::now();

        turns.begin(t0, Some((1, 0)), 0, vec![req]);
        turns.head_finished(&[req], 7, Duration::from_millis(16));
        turns.launched(&[req], t0 + Duration::from_millis(18), Some((1, 0)), 0);
        assert!((turns.mean_turn(1, 0).unwrap() - 0.018).abs() < 1e-9);

        // Elastic bank growth advances `bank_epoch` past the 2-epoch window AND
        // advances `regime_epoch`: `DraftWindow` must still receive the resident
        // drafter's ~18 ms turn duration instead of silently dropping to `None`.
        assert!((turns.mean_turn(1, 5).unwrap() - 0.018).abs() < 1e-9);
        assert!((turns.mean_turn(2, 5).unwrap() - 0.018).abs() < 1e-9);
    }
}
