//! Target submission, completion, and row construction.

use super::queue::Behind;
use super::*;
use crate::programs::SubmittedTarget;
use std::sync::atomic::{AtomicBool, Ordering};

static TARGET_PREFILL_LAUNCH_TRACED: AtomicBool = AtomicBool::new(false);
static TARGET_VERIFY_LAUNCH_TRACED: AtomicBool = AtomicBool::new(false);

/// Host timing of one finished target step. Device execution overlaps the
/// encode span; the selection gap is time the device may idle between steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetHostTiming {
    /// From entry into `submit_target` to the step's first commit.
    pub launch: Duration,
    /// From the step's first to its last command-buffer commit.
    pub encode: Duration,
    /// From the previous selection read to this step's first commit, when a
    /// selection was read since the previous step was submitted.
    pub selection_to_commit: Option<Duration>,
    /// From entry into `finish_target` to its return.
    pub finish: Duration,
}

/// A finished front head launch (`ExecutorDomain::finish_front`): the guess
/// its chain holds per entry row, and per slot its head advance.
type FinishedFront = (Vec<Option<Guess>>, FinishedFrontAdvances);

/// The per-slot head advances of a finished front head launch
/// (`ExecutorDomain::finish_front`), matching the launch's [`FrontJoins`].
enum FinishedFrontAdvances {
    None,
    /// Over each claimed slot's accepted head state (`FrontJoins::Accepted` or
    /// `FrontJoins::Claimed`).
    Steps(Vec<Option<OwnedStateAdvance>>),
    /// Following the closing chunk's drafter entry (`FrontJoins::Entry`).
    Entries(Vec<Option<OwnedSuccessorAdvance>>),
}

impl FinishedFrontAdvances {
    /// Combine `primed` (a prompt chunk's drafter entry, if any) with slot
    /// `index`'s front head advance into [`TargetHeadAdvances`].
    fn take_head(
        &mut self,
        index: usize,
        primed: Option<OwnedStateAdvance>,
    ) -> TargetHeadAdvances {
        match (primed, self) {
            (None, Self::None) => TargetHeadAdvances::None,
            (Some(primed), Self::None) => TargetHeadAdvances::Primed(primed),
            (None, Self::Steps(steps)) => match steps.get_mut(index).and_then(Option::take) {
                Some(front) => TargetHeadAdvances::Front(front),
                None => TargetHeadAdvances::None,
            },
            (Some(primed), Self::Entries(entries)) => {
                match entries.get_mut(index).and_then(Option::take) {
                    Some(front) => TargetHeadAdvances::PrimedAndFront { primed, front },
                    None => TargetHeadAdvances::Primed(primed),
                }
            }
            (Some(primed), Self::Steps(steps)) => {
                assert!(
                    steps.get(index).is_none_or(Option::is_none),
                    "invariant violated: a primed chunk's front head advance does not follow its drafter entry"
                );
                TargetHeadAdvances::Primed(primed)
            }
            (None, Self::Entries(entries)) => {
                assert!(
                    entries.get(index).is_none_or(Option::is_none),
                    "invariant violated: a closing chunk's front head advance follows no drafter entry"
                );
                TargetHeadAdvances::None
            }
        }
    }
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    pub(super) fn trace_target_submission(
        &self,
        operations: &[Operation],
    ) -> Option<seismic::SubmissionTrace> {
        let trace_position = std::env::var("MAGNITUDE_TRACE_TARGET_PREFILL_MIN_POSITION")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let trace_prefill = std::env::var_os("MAGNITUDE_TRACE_TARGET_PREFILL_LAUNCHES").is_some()
            && operations.iter().any(|operation| {
                matches!(operation, Operation::Forward { position, kind: WorkKind::Prefill, .. }
                    if *position >= trace_position)
            });
        let verify_position = std::env::var("MAGNITUDE_TRACE_TARGET_VERIFY_MIN_POSITION")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let trace_verify = std::env::var_os("MAGNITUDE_TRACE_TARGET_VERIFY_LAUNCHES").is_some()
            && operations.iter().any(|operation| {
                matches!(operation, Operation::Forward {
                    position,
                    kind: WorkKind::Verify | WorkKind::Decode,
                    ..
                } if *position >= verify_position)
            });
        let traced = if trace_prefill && !TARGET_PREFILL_LAUNCH_TRACED.swap(true, Ordering::Relaxed)
        {
            Some(&TARGET_PREFILL_LAUNCH_TRACED)
        } else if trace_verify && !TARGET_VERIFY_LAUNCH_TRACED.swap(true, Ordering::Relaxed) {
            Some(&TARGET_VERIFY_LAUNCH_TRACED)
        } else {
            None
        };
        if let Some(traced) = traced {
            match self.domain.device().trace_submissions(
                if std::env::var("MAGNITUDE_TRACE_TARGET_DETAIL").as_deref() == Ok("submissions") {
                    seismic::TraceDetail::Submissions
                } else {
                    seismic::TraceDetail::Launches
                },
            ) {
                Ok(trace) => Some(trace),
                Err(error) => {
                    traced.store(false, Ordering::Relaxed);
                    eprintln!("target launch attribution unavailable: {error}");
                    None
                }
            }
        } else {
            None
        }
    }

    /// Whether `operation` is a verify pass (§7.1, `crate::BuiltForm::Verify`):
    /// rows verified past its exact row, or, on a load that fronts, a
    /// selecting decode pass demanding features and entering no head behind it
    /// (`chain` none), as only a verify pass does, however few rows its chain
    /// left it. A plain decode step (demanding only `SELECT`) is never a
    /// verify pass, so its lookahead pipeline stays unbroken.
    pub(super) fn verify_pass(&self, operation: &Operation) -> bool {
        match operation {
            Operation::Forward { kind: WorkKind::Verify, .. } => true,
            Operation::Forward { kind: WorkKind::Decode, demand, select, prime: None, chain: None, .. } => {
                self.fronts() && !select.is_empty() && demand.contains(crate::batching::Demand::FEATURES)
            }
            _ => false,
        }
    }

    /// Whether a completed target flight is a 1-row `FrontEntry::Verify`
    /// re-anchor pass transitioning from plain decode into verify on a
    /// fronting load (`self.fronts()`). Non-fronting drafters (e.g. DFlash)
    /// keep `Demand::FEATURES` enabled on every plain decode step while the
    /// drafter is live, so those steps are steady-state plain decode and must
    /// remain timed (`Passes::sums[0][0]`).
    pub(super) fn is_verify_reanchor(&self, verifies: bool, has_front: bool, demands_features: bool) -> bool {
        self.fronts() && !verifies && !has_front && demands_features
    }

    /// Submit one target group with state advances already reserved, or
    /// claim the queued step it equals. The steps that run behind it
    /// (`behind`) queue in the domain (`queue`); the flight holds the
    /// bindings until `finish_target` returns them.
    pub fn submit_target(
        &mut self,
        bindings: StateBindings,
        operations: &[Operation],
        reservation: TargetGraphReservation,
    ) -> Result<TargetFlight<F>, SubmitFailure> {
        let (mut work, front) = match reservation {
            TargetGraphReservation::Claim(slots) => match self.claim_queued(operations, slots) {
                Ok(claimed) => claimed,
                Err(error) => return Err(SubmitFailure::Failed(error)),
            },
            TargetGraphReservation::Launch(reservation) => {
                match self.launch_target(operations, reservation) {
                    Ok(launched) => launched,
                    Err(failure) => return Err(failure.with(bindings)),
                }
            }
        };
        // The step is on the device: any failure from here drops it. Its
        // tokens, now known whether launched or claimed, follow the
        // sequences' accepted ones.
        if let Err(error) = self.feed_tokens(operations) {
            panic!("invariant violated: a reserved group's tokens do not follow its input: {error}");
        }
        // A verify pass verifies its round whatever rows its chain left it:
        // no decode queues behind it (`queue::continuations`).
        let verifying = operations.iter().filter(|operation| self.verify_pass(operation)).map(Operation::request).collect::<Vec<_>>();
        for request in verifying {
            self.resident_mut(request)
                .expect("invariant violated: a verifying target operation's request is not resident")
                .verifying = true;
        }
        let queued = self.queue_successor(&mut work, front, operations);
        // This launch was the round's verification: the next round's
        // drafter, if it proposes, marks its request again, as the next
        // round's method does a request whose round after prepares.
        for operation in operations {
            let resident = self
                .resident_mut(operation.request())
                .expect("invariant violated: a target operation's request is not resident");
            resident.verifying = false;
            resident.publishing = false;
        }
        queued.map_err(SubmitFailure::Failed)?;
        Ok(TargetFlight { work, bindings })
    }

    /// Whether `request`'s next target launch is a round drafting nothing
    /// whose next round prepares to draft from a separate draft's fused
    /// taps: its decode continuation then publishes its feature, so the
    /// preparing round is that queued decode, discarding nothing
    /// (`queue::continuations`). Set before each round's launch.
    pub fn publish_behind(&mut self, request: RequestId, publishes: bool) {
        self.resident_mut(request)
            .expect("invariant violated: publish_behind called on a non-resident request")
            .publishing = publishes;
    }

    /// Clear per-request speculative drafting flags (`verifying` and
    /// `publishing`) when a request gracefully degrades to target-only
    /// (`Plain`) decoding.
    pub fn clear_drafting_flags(&mut self, request: RequestId) {
        if let Some(resident) = self.resident_mut(request) {
            resident.verifying = false;
            resident.publishing = false;
        }
    }

    /// Launch the group's target step as the first of a chain: alone, or with
    /// the rest of the chain it opens (`behind`), queued behind it. Then each
    /// primed chunk's drafter entry behind its own step; the front head
    /// launch behind chained forwards is due, to launch once what queues
    /// behind the step is known (`queue_successor`). A refused chain
    /// restores the step's accepted states, drafter entry and head states.
    fn launch_target(
        &mut self,
        operations: &[Operation],
        mut reservation: TargetLaunchReservation,
    ) -> Result<(TargetWork<F>, Option<DueFront>), Unsubmitted> {
        let priming = reservation.priming.take();
        let front = reservation.front.take();
        // The front head advances first: the closing chunk's follows its
        // drafter entry's.
        let abort = |domain: &mut Self, priming: Option<PrimingReservation>, front: Option<HeldFront>| {
            if let Some(front) = front {
                front.release(&mut domain.requests);
            }
            if let (Some(priming), [operation]) = (priming, operations) {
                domain.put_head_state(operation.request(), priming.advance.abort());
            }
        };
        let (first, requests, spare) = match self.build_target_launch(operations, reservation) {
            Ok(built) => built,
            Err(failure) => {
                abort(self, priming, front);
                return Err(failure);
            }
        };
        let rest = match self.behind(operations) {
            Behind::Chain { chunks } => {
                self.build_chain(operations, &first, priming.as_ref().map(|p| &p.advance), chunks)
            }
            Behind::Nothing | Behind::Continuation { .. } | Behind::NextChunk { .. } => Ok((Vec::new(), Vec::new())),
        };
        let (launches, pending) = match rest {
            Ok(rest) => rest,
            Err(error) => {
                let (core, _) = first.into_submission_parts();
                let advances = core.into_advances();
                self.restore_advances(requests, advances);
                abort(self, priming, front);
                return Err(Unsubmitted::Failed(error));
            }
        };
        let mut chain = Chain::one(first);
        for launch in launches {
            chain.push(launch);
        }
        let launch_trace = self.trace_target_submission(operations);
        let started = Instant::now();
        let epoch = self.launch_epoch();
        let decodes = operations.iter().all(|operation| matches!(operation, Operation::Forward { kind: WorkKind::Decode, .. }));
        // A bank shrink's step is the first decode launch after it began; it
        // records no graph only where decode graphs are recorded ahead
        // (CUDA's): elsewhere it records its graphs at first use, as any
        // new shape's.
        let shrink_step = (decodes && std::mem::take(&mut self.shrink_step) && self.family.records_decode_ahead()).then(|| self.family.graph_replays().recorded);
        let submitted = self.submit_chain(chain, spare);
        if let Some(before) = shrink_step {
            assert_eq!(
                self.family.graph_replays().recorded,
                before,
                "a bank shrink's step records no graph where decode graphs are recorded ahead: every graph its decode launch replays was kept as its slots were made"
            );
        }
        let (submission, queued) = match submitted {
            Ok(submissions) => submissions.split_first(),
            Err(crate::programs::ChainRefusal { error, chain }) => {
                // The rest of the chain follows the first launch's advances
                // and returns its rows and banks as it drops.
                let (core, _) = chain.split_first().0.into_submission_parts();
                let advances = core.into_advances();
                self.restore_advances(requests, advances);
                abort(self, priming, front);
                return Err(match error {
                    crate::SubmitError::Capacity(capacity) => Unsubmitted::Refused(
                        DomainError::Capacity(
                            capacity.normalize_resource(self.resources.ledgers().has_separate_host()),
                        ),
                    ),
                    other => Unsubmitted::Failed(other.into()),
                });
            }
        };
        let flight_requests = requests.iter().map(|(request, ..)| *request).collect::<Vec<_>>();
        let epochs = self.family.expert_bank().map(|bank| (bank.regime_epoch(), bank.bank_epoch()));
        let component_epoch = self.component_lifecycle_epoch();
        self.verify_turns.launched(&flight_requests, started, epochs, component_epoch);
        let work = TargetWork {
            runnable: self.service_start(&flight_requests, started),
            verifies: operations.iter().any(|operation| self.verify_pass(operation)),
            demands_features: operations.iter().any(|operation| {
                matches!(operation, Operation::Forward { demand, .. } if demand.contains(crate::batching::Demand::FEATURES))
            }),
            requests,
            submission,
            priming: None,
            front: None,
            launch_trace,
            started,
            epoch,
            previous_selection: self.selection_read.take(),
            id: self.flight_id(),
            continuation: None,
        };
        let work = self.attach_priming(work, operations, priming)?;
        if !pending.is_empty() {
            self.queue_chain(
                &work,
                pending.into_iter().zip(queued),
                started,
                epoch,
            )
            .map_err(Unsubmitted::Failed)?;
        }
        Ok((work, front.map(DueFront::Held)))
    }

    /// The group's drafter entry behind its launched step, when its prompt
    /// chunk primes one.
    fn attach_priming(
        &mut self,
        work: TargetWork<F>,
        operations: &[Operation],
        priming: Option<PrimingReservation>,
    ) -> Result<TargetWork<F>, Unsubmitted> {
        let Some(PrimingReservation {
            advance,
            graph_workspace,
            graph_output,
        }) = priming
        else {
            return Ok(work);
        };
        let [chunk] = operations else {
            panic!("invariant violated: a drafter entry was reserved for a group of other than one chunk");
        };
        let previous = self
            .resident(chunk.request())
            .and_then(|resident| resident.boundary.clone());
        self.launch_priming(
            work,
            chunk,
            TentativeAdvance::Accepted(advance),
            previous,
            graph_workspace,
            graph_output,
        )
        .map_err(Unsubmitted::Failed)
    }

    /// Draft `chunk`'s drafter entry behind `work` (whose lone slot is the
    /// chunk), conditioned by the step's feature output on the device, in
    /// the drafter's form: a block drafter's rows inject, a chained head's
    /// rows run its entry pass over the head history. `previous` is the
    /// boundary feature before the chunk where one exists, which an entry
    /// pairing its first token across it reads
    /// ([`Priming::pairs_previous`]). `work` is on the device, so every
    /// error is fatal.
    pub(super) fn launch_priming(
        &mut self,
        mut work: TargetWork<F>,
        chunk: &Operation,
        advance: TentativeAdvance,
        previous: Option<FeatureRef>,
        graph_workspace: NativeGraphWorkspaceLease,
        graph_output: NativeGraphOutputLease,
    ) -> Result<TargetWork<F>, DomainError> {
        let Operation::Forward {
            request,
            tokens,
            prime: Some(prime),
            ..
        } = chunk
        else {
            panic!("invariant violated: a drafter entry of an unprimed chunk");
        };
        let request = *request;
        let previous = match prime.pairs_previous(tokens.len()) {
            true => Some(previous.expect(
                "invariant violated: a drafter entry pairs across its chunk's boundary with no boundary feature",
            )),
            false => None,
        };
        let features = work
            .submission
            .output()
            .readout
            .as_ref()
            .map(|readout| readout.features.clone())
            .expect("invariant violated: a primed prompt chunk publishes no features");
        let store = self.head_store.clone().expect("invariant violated: a drafter entry without a drafter store");
        let vocabulary = self.definition.decoder.active_vocabulary() as usize;
        let class_limits = self.head_class_limits();
        let batch = match self.execution.policy().method().draft_form() {
            Some(crate::DraftForm::Block) => self
                .block_slot(&prime.tokens, prime.position, &[], &advance, 0)
                .and_then(|slot| {
                    crate::batching::ValidatedHeadBatch::from_block_slots(
                        &[slot],
                        vocabulary,
                        class_limits,
                    )
                    .map_err(|error| error.to_string())
                }),
            Some(crate::DraftForm::Chained) => self
                .head_slot(request, &prime.tokens, prime.position, &[], &advance, 0)
                .and_then(|slot| {
                    crate::batching::ValidatedHeadBatch::from_slots(
                        &[slot],
                        vocabulary,
                        class_limits,
                    )
                    .map_err(|error| error.to_string())
                }),
            None => Err("a drafter entry without a drafting method".into()),
        }
        .unwrap_or_else(|error| panic!("invariant violated: a drafter entry's batch: {error}"));
        // Entry rows every window drops before the first draft skip the
        // windowed layers (see `submit_head`).
        let windowed = super::head::skippable_window(&store)
            .is_none_or(|window| prime.position + prime.tokens.len() + window > prime.draft_from);
        let inputs = HeadLaunchInputs::new(
            batch,
            vec![advance],
            HeadConditioning::Features {
                current: features,
                previous,
            },
            windowed,
            graph_workspace,
            graph_output,
        );
        let launch = match ValidatedHeadLaunch::new(
            inputs,
            &store,
            self.domain.id(),
            self.head_conditioning_bytes(),
        ) {
            Ok(launch) => launch,
            Err((_, error)) => return Err(DomainError::Invariant(error)),
        };
        let submission = self
            .family
            .submit_head(launch)
            .map_err(|(error, _)| DomainError::from(error))?;
        work.priming = Some(PrimingFlight {
            request,
            submission,
            continuation: PrimingContinuation::Ordinary,
        });
        Ok(work)
    }

    /// Launch `front`, the front head launch due behind `step`, a target
    /// step whose forwards chain, right behind it on the device: its entry
    /// rows are the step's selected rows in selection order, each embedding
    /// its selection and conditioned by its output feature (a decode pass's
    /// feature rows, the closing chunk's boundary feature), and its chain
    /// reads the token rows the step selected on; `continuing` names the
    /// rows of the step queued behind it (`guess_chain`). The step is on the
    /// device, so every error is fatal.
    pub(super) fn launch_front(
        &mut self,
        step: &F::TargetSubmission,
        front: DueFront,
        continuing: &[Option<crate::batching::FrontContinuation>],
    ) -> Result<FrontFlight<F::HeadSubmission>, DomainError> {
        let broken = |detail: &str| -> ! { panic!("invariant violated: a front head launch: {detail}") };
        let output = step.output();
        let readout = output.readout.as_ref().unwrap_or_else(|| broken("its step reads nothing out"));
        let selected = readout.selected.clone().unwrap_or_else(|| broken("its step selects nothing"));
        let tokens = readout.token_rows.as_ref().unwrap_or_else(|| broken("its step exports no token rows"));
        // Its entry rows are the step's selected rows, consecutive batch
        // rows from the first; the token rows begin at the readout window's.
        let upload = step.launch().batch().upload();
        let rows = upload
            .select_rows
            .iter()
            .map(|&index| {
                let index = usize::try_from(index).ok()?;
                usize::try_from(*upload.out_rows.get(index)?).ok().map(|row| (index, row))
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_else(|| broken("a selected row lies outside the step's output rows"));
        let first = rows.first().map(|&(_, row)| row).unwrap_or_else(|| broken("its step selects no row"));
        if rows.iter().enumerate().any(|(entry, &(_, row))| row != first + entry) {
            broken("its step's selected rows are not consecutive");
        }
        let (FrontHead { slots, graph_workspace, graph_output }, joins) = front.into_launch();
        let entries = slots.iter().map(|slot| slot.advance.rows()).sum::<usize>();
        if entries != rows.len() || slots.iter().map(|slot| slot.selects.len()).sum::<usize>() != entries {
            broken("its entry rows differ from its step's selected rows");
        }
        let start = first.checked_sub(readout.window).unwrap_or_else(|| broken("its step's first selected row precedes the readout window"));
        let held = *tokens.tensor().extents().first().unwrap_or_else(|| broken("its step's token rows have no rows extent"));
        let tokens = tokens.slice_leading(start as u64, held).unwrap_or_else(|error| broken(&error.to_string()));
        let features = match &output.boundary {
            // The closing chunk's lone entry row reads its boundary feature.
            Some(boundary) => crate::FrontFeatures::Boundary(boundary.clone()),
            // A decode pass's entry row `r` reads its feature output row `r`.
            None if rows.iter().enumerate().all(|(entry, &(index, _))| index == entry) => {
                crate::FrontFeatures::Rows(readout.features.clone())
            }
            None => broken("its step's feature rows are not its selected rows"),
        };
        let store = self.head_store.clone().unwrap_or_else(|| broken("a load without a head store"));
        let mut requests = Vec::with_capacity(slots.len());
        let mut selects = Vec::with_capacity(slots.len());
        let mut advances = Vec::with_capacity(slots.len());
        for slot in slots {
            requests.push(slot.request);
            selects.push(slot.selects);
            advances.push(slot.advance);
        }
        let batch = self.front_head_batch(
            &requests
                .iter()
                .zip(&advances)
                .zip(&selects)
                .map(|((&request, advance), selects)| super::head::FrontHeadSlot { request, advance, selects })
                .collect::<Vec<_>>(),
            continuing,
        )?;
        let inputs = HeadLaunchInputs::new(
            batch,
            advances,
            HeadConditioning::Front(crate::FrontReads { selected, tokens, features }),
            true,
            graph_workspace,
            graph_output,
        );
        let launch = ValidatedHeadLaunch::new(inputs, &store, self.domain.id(), self.head_conditioning_bytes())
            .map_err(|(_, error)| DomainError::Invariant(error))?;
        let submission = self.family.submit_head(launch).map_err(|(error, _)| DomainError::from(error))?;
        Ok(FrontFlight { submission, joins })
    }

    /// Finish the front head launch behind a target step: the guess its
    /// chain holds per entry row (`crate::programs::FrontOutput::read_guesses`),
    /// and per slot of the step its head advance as its outcome commits it
    /// (`TargetHeadAdvances`): over the request's accepted head state, or, of
    /// the closing chunk, following the chunk's drafter entry; none of a slot
    /// nobody claimed, whose rows are discarded. The head lane returns the
    /// advances it launched, so one of another kind than launched is a
    /// broken invariant.
    fn finish_front(
        &mut self,
        front: FrontFlight<F::HeadSubmission>,
    ) -> Result<FinishedFront, DomainError> {
        let completed = front.submission.finish().map_err(DomainError::Device)?;
        let (core, mut output) = completed.into_parts();
        output.complete_landed_reads().map_err(DomainError::Submit)?;
        let guesses = output
            .front()
            .expect("invariant violated: a front head launch makes no chain")
            .read_guesses()?;
        let HeadState::Owned { advances, .. } = core.into_state() else {
            panic!("invariant violated: a front head launch owns no advances");
        };
        let returned = || -> ! { panic!("invariant violated: a front head launch returned another advance than it launched") };
        let finished = match front.joins {
            FrontJoins::Accepted => FinishedFrontAdvances::Steps(
                advances
                    .into_iter()
                    .map(|advance| match advance {
                        TentativeAdvance::Accepted(advance) => Some(advance),
                        TentativeAdvance::Successor(_) | TentativeAdvance::Chained(_) => returned(),
                    })
                    .collect(),
            ),
            FrontJoins::Entry => FinishedFrontAdvances::Entries(
                advances
                    .into_iter()
                    .map(|advance| match advance {
                        TentativeAdvance::Successor(advance) => Some(advance),
                        TentativeAdvance::Accepted(_) | TentativeAdvance::Chained(_) => returned(),
                    })
                    .collect(),
            ),
            FrontJoins::Claimed(states) => {
                assert_eq!(
                    states.len(),
                    advances.len(),
                    "invariant violated: front head advances differ from their claimed slots"
                );
                FinishedFrontAdvances::Steps(
                    advances
                        .into_iter()
                        .zip(states)
                        .map(|(advance, state)| {
                            let TentativeAdvance::Successor(successor) = advance else {
                                returned();
                            };
                            state.map(|state| match successor.attach(state) {
                                Ok(advance) => advance,
                                Err((_, error)) => panic!(
                                    "invariant violated: a claimed front head slot no longer follows its head state: {error}"
                                ),
                            })
                        })
                        .collect(),
                )
            }
        };
        Ok((guesses, finished))
    }

    /// The group's target launch over its reserved advances and leases,
    /// with each operation's request, rows, conditioning, kind and
    /// committed rows, and the spare output slot of the chain it heads. A
    /// refused launch restores the accepted states.
    #[allow(clippy::type_complexity)]
    fn build_target_launch(
        &mut self,
        operations: &[Operation],
        reservation: TargetLaunchReservation,
    ) -> Result<
        (
            ValidatedTargetLaunch,
            Vec<(RequestId, usize, Option<crate::ConditioningRef>, WorkKind, usize)>,
            NativeGraphOutputLease,
        ),
        Unsubmitted,
    > {
        let TargetLaunchReservation {
            advances,
            graph_workspace,
            graph_output,
            spare_output,
            readout_workspace,
            readout_output,
            priming: _,
            front: _,
            boundary,
        } = reservation;
        let advances = advances
            .into_iter()
            .map(TentativeAdvance::Accepted)
            .collect::<Vec<_>>();
        // Reservation checked the group and moved its states into the
        // advances: a mismatch now is a broken domain invariant, which would
        // drop those states.
        let broken = |detail: &str| -> ! { panic!("invariant violated: a reserved target group {detail}") };
        if operations.len() != advances.len() {
            broken("has other advances than operations");
        }
        if operations.is_empty() {
            return Err(Unsubmitted::Refused("target group is empty".into()));
        }
        let mut seen = BTreeSet::new();
        let mut rows = 0usize;
        let mut demand = crate::batching::Demand::NONE;
        let mut segments = 1usize;
        for (operation, advance) in operations.iter().zip(&advances) {
            if let Err(error) = operation.validate() {
                broken(&format!("holds an invalid operation: {error}"));
            }
            let Operation::Forward {
                request,
                position,
                tokens,
                conditioning,
                demand: next,
                ..
            } = operation
            else {
                broken("holds another operation kind");
            };
            if !seen.insert(*request) {
                broken("repeats a request");
            }
            if advance.position() != *position || advance.rows() != tokens.len() {
                broken("holds a position or rows other than its accepted state's");
            }
            if conditioning.as_ref().is_some_and(|lease| {
                lease.domain() != self.domain.id() || lease.allocation().rows() != tokens.len()
            }) {
                broken("holds conditioning of other rows or another resource domain");
            }
            let Some(grown) = rows.checked_add(tokens.len()) else {
                broken("overflows its row count");
            };
            rows = grown;
            demand |= *next;
            segments = segments.max(reserved_segments(
                &self.target_store,
                |domain| advance.domain_span_count(domain),
                tokens.len(),
            ));
        }
        let class_limits = self.target_class_limits();
        let class = crate::LaunchClass::covering(rows, segments, demand, class_limits)
            .unwrap_or_else(|error| broken(&format!("covers no launch class: {error}")));
        let preceding = self
            .target_preceding(operations, &[])
            .unwrap_or_else(|error| broken(&format!("reads no preceding rows: {error}")));
        let mut metadata = Vec::with_capacity(operations.len());
        for operation in operations {
            let request = operation.request();
            let Operation::Forward {
                conditioning,
                kind,
                committed,
                ..
            } = operation
            else {
                unreachable!()
            };
            metadata.push((
                request,
                operation.row_count(),
                conditioning.clone(),
                *kind,
                *committed,
            ));
        }
        let prepared = operations
            .iter()
            .zip(&advances)
            .map(|(operation, advance)| self.target_slot(operation, advance))
            .collect::<Result<Vec<_>, _>>();
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                self.restore_advances(metadata, advances);
                return Err(Unsubmitted::Refused(error.into()));
            }
        };
        let (slots, conditioning_slices): (Vec<_>, Vec<_>) = prepared.into_iter().unzip();
        let batch = match ValidatedTargetBatch::covering(
            &slots,
            self.definition.decoder.active_vocabulary() as usize,
            class_limits,
            segments,
        ) {
            Ok(batch) if batch.class() == class => batch,
            Ok(_) => broken("packs into another class than its reservation's"),
            Err(error) => {
                self.restore_advances(metadata, advances);
                return Err(Unsubmitted::Refused(error.to_string().into()));
            }
        };
        let work = crate::operation::LaunchWork::of(metadata.iter().map(|&(_, _, _, kind, _)| kind));
        let host_slots = operations
            .iter()
            .zip(&metadata)
            .zip(advances)
            .zip(conditioning_slices)
            .zip(preceding)
            .map(
                |((((operation, (request, _, lease, _, _)), advance), conditioning_slices), preceding)| {
                    TargetHostSlot {
                        slot: TargetSlot {
                            request: *request,
                            advance,
                            preceding,
                        },
                        conditioning: lease.clone(),
                        conditioning_slices,
                        guesses: SlotGuess::of(operation),
                    }
                },
            )
            .collect();
        let inputs = TargetLaunchInputs::new(
            batch,
            work,
            TargetTokens::Host(host_slots),
            graph_workspace,
            graph_output,
            readout_workspace,
            readout_output,
        )
        .with_boundary(boundary);
        match ValidatedTargetLaunch::new(
            inputs,
            &self.target_store,
            self.domain.id(),
            self.definition.decoder.hidden as usize,
            self.definition.head.as_ref().map_or(self.definition.decoder.hidden, |head| head.conditioning_width(&self.definition.decoder)) as usize,
        ) {
            Ok(launch) => Ok((launch, metadata, spare_output)),
            Err((inputs, error)) => {
                let advances = inputs.into_advances();
                self.restore_advances(metadata, advances);
                Err(Unsubmitted::Failed(DomainError::Invariant(error)))
            }
        }
    }

    /// Completion exposes immutable outcomes while every owned advance stays
    /// suspended. The caller can stage grammar and method changes from these
    /// views before choosing physical prefixes. Returns the bindings the
    /// flight held, with the steps queued behind it; an error consumes them, as
    /// the domain cannot continue.
    /// Per operation of a target group, the tokens its sequence holds before
    /// the operation's first row, as many as the model's row rules read
    /// (`TargetSlot::preceding`); empty per slot for a model without one. They
    /// are the sequence's fed tokens followed by those of its operations in
    /// `ahead`, the launches of its chain queued before the group, which
    /// feed theirs only once the chain is on the device.
    pub(super) fn target_preceding(
        &self,
        operations: &[Operation],
        ahead: &[Operation],
    ) -> Result<Vec<Vec<Option<u64>>>, String> {
        let context = crate::operators::row_rule_context(&self.definition.decoder);
        if context == 0 {
            return Ok(vec![Vec::new(); operations.len()]);
        }
        let blocking = self.definition.vision.is_some()
            && crate::operators::row_rules(&self.definition.decoder)
                .into_iter()
                .any(|(_, hash)| hash.media == magnitude_family_contracts::NGramMedia::Blocking);
        operations
            .iter()
            .map(|operation| {
                let Operation::Forward {
                    request, position, ..
                } = operation
                else {
                    return Err("target group contains another operation kind".to_owned());
                };
                let ahead = ahead
                    .iter()
                    .filter(|ahead| ahead.request() == *request)
                    .map(|ahead| match ahead {
                        Operation::Forward {
                            position, tokens, ..
                        } => Ok((*position, tokens)),
                        _ => Err("a chain holds another operation kind".to_owned()),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut end = ahead.first().map_or(*position, |(start, _)| *start);
                let mut tokens = self.preceding_ngram_tokens(*request, end, context, blocking)?;
                let spans = self.requests.get(request).map(|e| e.input.layout().spans()).unwrap_or(&[]);
                for (at, fed) in ahead {
                    if at != end {
                        return Err("a chain's launches do not follow each other".into());
                    }
                    tokens.extend(fed.iter().enumerate().map(|(offset, token)| {
                        let pos = at + offset;
                        if blocking && spans.iter().any(|span| span.start <= pos && pos < span.end) {
                            None
                        } else {
                            Some(u64::from(token.0))
                        }
                    }));
                    end += fed.len();
                }
                if end != *position {
                    return Err("a chained launch does not follow the launches before it".into());
                }
                Ok(tokens[tokens.len().saturating_sub(context)..].to_vec())
            })
            .collect()
    }

    /// Finish a target flight: its outcomes, each owning its advance (and
    /// a chain a claimed chunk carries) until reconciled or aborted, and the
    /// binding right. A fault (the device's, or a read of its outputs) is
    /// the load's end: the binding right goes with it, so no later work runs
    /// on this domain, and the flight's states go with its work.
    pub fn finish_target(
        &mut self,
        flight: TargetFlight<F>,
    ) -> Result<(Vec<PendingOperationOutcome>, StateBindings), DomainError> {
        let TargetFlight { work, bindings } = flight;
        let pending = self.finish_target_work(work)?;
        self.begin_host_turn(pending.iter().map(|item| item.request));
        Ok((pending, bindings))
    }

    fn finish_target_work(
        &mut self,
        flight: TargetWork<F>,
    ) -> Result<Vec<PendingOperationOutcome>, DomainError> {
        let cold_prep = self.family.target_cold_prep(&flight.submission);
        let completed = match flight.submission.finish() {
            Ok(completed) => completed,
            Err(error) => {
                return Err(DomainError::Device(error));
            }
        };
        let target_ended = Instant::now();
        // On a fronting load (`self.fronts()`), a 1-row `FrontEntry::Verify`
        // re-anchor pass (`!verifies`, no chained front head, requesting
        // `Demand::FEATURES`) is a verify-entry setup step, not steady-state
        // plain decode `T(0)`: keep it untimed for `Passes::sums[0][0]`.
        // Non-fronting loads (e.g. DFlash) keep `Demand::FEATURES` enabled on
        // every plain decode step while the drafter is live, so those steps
        // are steady-state plain decode and must remain timed.
        let verify_reanchor = self.is_verify_reanchor(
            flight.verifies,
            flight.front.is_some(),
            flight.demands_features,
        );
        let target_timed = if verify_reanchor {
            Timed::Untimed
        } else {
            self.timed(flight.epoch.filter(|_| !cold_prep))
        };
        // The expert bank's moves the device ran before this flight, which
        // it read: their failure is this flight's.
        if let Some(bank) = self.family.expert_bank() {
            bank.carried()?;
        }
        // The drafter entry follows its chunk on the device; its advance
        // commits with the chunk. A claimed queued step's entry attaches to the
        // accepted drafter state; an unclaimed one's rows are discarded.
        let mut primed = flight
            .priming
            .map(|priming| self.finish_priming_work(priming))
            .transpose()?
            .flatten();
        // The front head launch behind a chained step follows it and its
        // drafter entry on the device: the step's outcome is its chain.
        let (chain, mut front_advances) = match flight.front {
            None => (Vec::new(), FinishedFrontAdvances::None),
            Some(front) => self.finish_front(front)?,
        };
        if let Some(trace) = &flight.launch_trace {
            let submissions = trace
                .collect()
                .map_err(|error| DomainError::Input(error.to_string()))?;
            let mut entries = BTreeMap::<String, (usize, f64)>::new();
            let mut geometry =
                BTreeMap::<(String, usize, [u64; 3], [u64; 3], u64), (usize, usize, f64)>::new();
            eprintln!("target trace scope: {} submissions", submissions.len());
            for submission in submissions {
                for launch in submission.launches {
                    if let Some(physical) = launch.geometry {
                        let entry = geometry
                            .entry((
                                launch.entry.clone(),
                                launch.launch,
                                physical.workgroups,
                                physical.threads_per_workgroup,
                                physical.shared_bytes,
                            ))
                            .or_default();
                        entry.0 += 1;
                        entry.1 = entry.1.max(launch.occurrence + 1);
                        if let Some((start, end)) = launch.device {
                            entry.2 += (end - start) * 1_000.0;
                        }
                    }
                    if let Some((start, end)) = launch.device {
                        let label = if launch.launch == 0 {
                            launch.entry
                        } else {
                            format!("{}#{}", launch.entry, launch.launch)
                        };
                        let entry = entries.entry(label).or_default();
                        entry.0 += 1;
                        entry.1 += (end - start) * 1_000.0;
                    }
                }
            }
            let mut entries = entries.into_iter().collect::<Vec<_>>();
            entries.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            for ((entry, launch, groups, threads, shared), (count, occurrences, gpu_ms)) in geometry
            {
                eprintln!(
                    "target geometry entry={entry} launch={launch} groups={groups:?} threads={threads:?} shared_bytes={shared} count={count} max_occurrences={occurrences} gpu_ms={gpu_ms:.3}"
                );
            }
            eprintln!("target timed launch attribution (trace scope):");
            for (entry, (launches, ms)) in entries {
                eprintln!("  {entry}: {ms:.3} ms across {launches} launches");
            }
        }
        let finish_started = Instant::now();
        let physical_duration = finish_started.saturating_duration_since(flight.runnable);
        let timed = self.timed(flight.epoch.filter(|_| !cold_prep));
        if std::env::var_os("MAGNITUDE_TRACE_FLIGHTS").is_some() {
            eprintln!(
                "flight target duration_ms={:.3} requests={:?}",
                physical_duration.as_secs_f64() * 1000.0,
                flight
                    .requests
                    .iter()
                    .map(|(request, rows, _, kind, committed)| { (request, rows, kind, committed) })
                    .collect::<Vec<_>>()
            );
        }
        let (core, output) = completed.into_parts();
        let batch = core.batch();
        assert_eq!(
            batch.actual_slots(),
            flight.requests.len(),
            "invariant violated: a completed target flight's slots differ from its requests"
        );
        // A sequence whose weights (stored-table rows, landed rows or a
        // streamed layer's experts) could not be read in this step read
        // others: it is poisoned, and this outcome and every later one of
        // it fail. The step's other sequences are unaffected. A step the
        // expert bank interrupted (a late beat of its load's pulse) poisons
        // nothing: every request of it is interrupted, to be re-run (below).
        let step_timing = crate::experts::StepTiming::measured(
            target_ended,
            !matches!(target_timed, Timed::Untimed),
            !matches!(timed, Timed::Untimed),
        );
        let crate::programs::native_target::CompletedTargetOutput {
            readout: output,
            commits,
            boundary,
            failures,
            experts,
            expert_step,
        } = output
            .complete(batch, super::recording(self.expert_measures(), core.work()), step_timing)
            .map_err(DomainError::Invariant)?;
        let interrupted = match experts {
            crate::programs::native_target::ExpertStepEnd::Ran => None,
            crate::programs::native_target::ExpertStepEnd::Interrupted(reason) => Some(reason),
        };
        for ((request, ..), failure) in flight.requests.iter().zip(failures) {
            if let Some(error) = failure {
                self.requests
                    .get_mut(request)
                    .expect("invariant violated: a finished target flight's request has no entry")
                    .poisoned
                    .get_or_insert(error);
            }
        }
        let upload = batch.upload();
        // Which rows are front rows, as the batch packed them: each leaves
        // its request's rows for its outcome's `front`.
        let front_rows = upload.front.to_vec();
        if let Some(rows) = std::env::var_os("MAGNITUDE_TRACE_TARGET_BLOCK_ROWS") {
            self.trace_block_rows(&rows.to_string_lossy(), batch.actual_rows())
                .map_err(DomainError::invariant)?;
        }
        let selected = if upload.select_rows.is_empty() {
            Vec::new()
        } else {
            let tensor = output
                .as_ref()
                .and_then(|result| result.selected.as_ref())
                .expect("invariant violated: completed target has no selection tensor")
                .slice_leading(0, upload.select_rows.len() as u64)
                .map_err(|error| error.to_string())?;
            let bytes = tensor.tensor().read_to_host().map_err(|error| {
                DomainError::Device(crate::DeviceError::Transfer(error.to_string()))
            })?;
            self.selection_read = Some(Instant::now());
            decode_selected(&bytes)?
        };
        let logprobs = match output.as_ref().and_then(|result| result.logprobs.as_ref()) {
            None => Vec::new(),
            Some((tokens, values)) => {
                let read = |tensor: &crate::resources::GraphOutputTensor| {
                    tensor.tensor().read_to_host().map_err(|error| {
                        DomainError::Device(crate::DeviceError::Transfer(error.to_string()))
                    })
                };
                super::in_flight::decode_logprobs(&read(tokens)?, &read(values)?, selected.len())?
            }
        };
        // The guesses of the chain made behind the step, per selected row:
        // the front head launch's entry row of each (`guess_chain`'s
        // `guesses`); none of a step that chains nothing.
        let guesses = (0..selected.len()).map(|index| chain.get(index).copied().flatten()).collect::<Vec<_>>();
        // Per batch row, the guess its selection made.
        let mut guessed = vec![None; batch.actual_rows()];
        let mut physical = vec![RowResult::default(); batch.actual_rows()];
        for (projected_index, &output_index) in output
            .as_ref()
            .map(|result| result.projected_output_rows.as_slice())
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            let row = *upload
                .out_rows
                .get(output_index)
                .expect("invariant violated: projected output row exceeds output rows");
            let row = usize::try_from(row).expect("invariant violated: negative target output row");
            let result = physical
                .get_mut(row)
                .expect("invariant violated: target output row exceeds actual batch");
            let demand = crate::batching::Demand::from_bits(upload.demand[row])
                .expect("invariant violated: target output demand is invalid");
            if demand.contains(crate::batching::Demand::LOGITS) {
                let view = output
                    .as_ref()
                    .and_then(|result| result.logits.as_ref())
                    .expect("invariant violated: target logits output is absent")
                    .slice_leading(projected_index as u64, projected_index as u64 + 1)
                    .map_err(|error| error.to_string())?;
                result.logits = Some(
                    self.domain
                        .publish_graph_logits(view)
                        .map_err(|error| error.to_string())?,
                );
            }
        }
        for (index, &output_index) in upload.select_rows.iter().enumerate() {
            let output_index = usize::try_from(output_index)
                .expect("invariant violated: negative target selection output index");
            let row = *upload
                .out_rows
                .get(output_index)
                .expect("invariant violated: target selection output index exceeds output rows");
            let row = usize::try_from(row).expect("invariant violated: negative target selection row");
            let result = physical
                .get_mut(row)
                .expect("invariant violated: target selection row exceeds actual batch");
            result.selected = Some(
                *selected
                    .get(index)
                    .expect("invariant violated: target selection count differs"),
            );
            let demand = crate::batching::Demand::from_bits(upload.demand[row])
                .expect("invariant violated: target selection demand is invalid");
            if demand.contains(crate::batching::Demand::LOGPROBS) {
                result.logprobs = Some(
                    logprobs
                        .get(index)
                        .cloned()
                        .ok_or("a target selection demanding log-probabilities has none")?,
                );
            }
            guessed[row] = *guesses.get(index).ok_or("target guess count differs")?;
        }
        let mut request_start = 0usize;
        for (_, request_rows, _, _, _) in &flight.requests {
            let request_end = request_start
                .checked_add(*request_rows)
                .expect("invariant violated: request row range overflows");
            let feature_outputs = upload
                .out_rows
                .iter()
                .enumerate()
                .filter_map(|(output_index, row)| {
                    let row = usize::try_from(*row).ok()?;
                    let demand = crate::batching::Demand::from_bits(*upload.demand.get(row)?)?;
                    (row >= request_start
                        && row < request_end
                        && demand.contains(crate::batching::Demand::FEATURES))
                    .then_some((output_index, row))
                })
                .collect::<Vec<_>>();
            if let Some(&(first, _)) = feature_outputs.first() {
                if feature_outputs
                    .iter()
                    .enumerate()
                    .any(|(offset, (index, _))| *index != first + offset)
                {
                    panic!("invariant violated: request feature rows are not contiguous in physical output");
                }
                let features_output = output
                    .as_ref()
                    .map(|result| &result.features)
                    .expect("invariant violated: target feature output is absent");
                let view = features_output
                    .slice_leading(first as u64, (first + feature_outputs.len()) as u64)
                    .map_err(|error| error.to_string())?;
                let padded = magnitude_batching::row_class(feature_outputs.len())
                    .filter(|&class_rows| {
                        features_output
                            .tensor()
                            .extents()
                            .first()
                            .is_some_and(|&total| (first + class_rows) as u64 <= total)
                    })
                    .map(|class_rows| {
                        features_output.slice_leading(first as u64, (first + class_rows) as u64)
                    })
                    .transpose()
                    .map_err(|error| error.to_string())?;
                let aggregate = self
                    .domain
                    .publish_graph_features_padded(view, padded)
                    .map_err(|error| error.to_string())?;
                let aggregate = match &boundary {
                    Some(boundary) => aggregate
                        .with_boundary(boundary.clone())
                        .map_err(|error| error.to_string())?,
                    None => aggregate,
                };
                for (_, row) in feature_outputs {
                    physical[row].features = Some(aggregate.clone());
                }
            }
            request_start = request_end;
        }
        let advances = core.into_advances();
        let mut pending = Vec::with_capacity(flight.requests.len());
        let mut offset = 0usize;
        let mut continuation = flight.continuation;
        // A flight the rest of a chain is queued behind opens that chain.
        let opens_chain = self.queue.opens_chain(flight.id);
        // From here each request's advance, and a chain a claimed chunk
        // carries, is owned by its outcome alone: what the flight was
        // submitted with is believed to hold, and a path that broke it would
        // drop states no other owner holds, so it is an invariant violation.
        // The host's turn after a verify pass is a verify turn, whatever
        // rows it verified.
        let verified = flight.verifies;
        for (index, ((request, rows, _, kind, committed_rows), advance)) in
            flight.requests.into_iter().zip(advances).enumerate()
        {
            let end = offset.checked_add(rows).expect("invariant violated: a target request's rows overflow");
            let mut result = physical
                .get(offset..end)
                .expect("invariant violated: a target request's rows exceed its batch")
                .to_vec();
            offset = end;
            // A pass that ran rows ahead in the bank's step awaits its
            // verdict by that step.
            let awaited = expert_step.filter(|_| rows > committed_rows);
            // Front rows are its request's last (`Slot::front`): they leave
            // the rows, their selections spent on the pass's guesses. The
            // chain is guessed at its last committed row's (`guess_chain`: a
            // decode pass's exact row, a prompt's final row) and the rows
            // after it, by depth, one past its front rows at most, up to
            // the first depth it made no guess at.
            let fronts = front_rows[end - rows..end].iter().filter(|&&front| front).count();
            result.truncate(rows - fronts);
            let guesses = guessed[end - rows + committed_rows - 1..end].iter().map_while(|guess| *guess).collect::<Vec<_>>();
            let source = continuation
                .as_mut()
                .map(|sources| std::mem::replace(&mut sources[index], Source::Unclaimed));
            // The outcome owns its rows until reconciled or aborted: a
            // chain's chunks join it only as they reconcile.
            let advance = match (advance, source) {
                (TentativeAdvance::Accepted(first), None) if opens_chain => {
                    Advance::Opens { flight: flight.id, first }
                }
                (TentativeAdvance::Accepted(advance), None) => Advance::Step(advance),
                // A claimed chunk of a chain, with the chain it carries.
                (TentativeAdvance::Chained(chunk), Some(Source::Chain(joined))) => {
                    Advance::Chained { flight: flight.id, joined, chunk }
                }
                // `claim_slots` found the state the successor follows.
                (TentativeAdvance::Successor(successor), Some(Source::Accepted(state))) => {
                    match successor.attach(state) {
                        Ok(advance) => Advance::Step(advance),
                        Err((_, error)) => panic!("invariant violated: a claimed queued slot no longer follows its state: {error}"),
                    }
                }
                // Nobody claimed this slot: its rows are discarded, and no
                // verdict will judge its pass.
                (TentativeAdvance::Successor(_), Some(Source::Unclaimed)) => {
                    if let (Some(bank), Some(step)) = (self.family.expert_bank(), awaited) {
                        bank.discarded(step, request);
                    }
                    continue;
                }
                _ => panic!("invariant violated: a target flight's advances differ from its continuation"),
            };
            let primed_here = primed.take_if(|(primed, _)| *primed == request).map(|(_, advance)| advance);
            let head = front_advances.take_head(index, primed_here);
            // A chunk of a chain that failed or was interrupted is aborted as
            // any step's outcome is: its chain concludes with the chunks
            // reconciled before it, its holder's state again, and its head
            // advances return with it (`ExecutorDomain::abort`).
            let poisoned = self.requests.get(&request).and_then(|entry| entry.poisoned.as_ref());
            let outcome = match (poisoned, &interrupted) {
                (Some(error), _) => Outcome::WeightReadFailed(error.clone()),
                (None, None) => Outcome::Forward { rows: result, guesses },
                (None, Some(reason)) => Outcome::Interrupted { reason: reason.clone() },
            };
            pending.push(PendingOperationOutcome {
                request,
                outcome,
                payload: PendingPayload::Target {
                    advance,
                    head,
                    awaited,
                },
                // The rows a decision may accept: never a front row.
                rows: rows - fronts,
                committed_rows,
                kind,
                physical_duration,
                timed,
            });
        }
        assert!(primed.is_none(), "invariant violated: a drafter entry's chunk is absent from its flight");
        let finished = Instant::now();
        let timing = TargetHostTiming {
            launch: commits.first.saturating_duration_since(flight.started),
            encode: commits.last.saturating_duration_since(commits.first),
            selection_to_commit: flight
                .previous_selection
                .map(|read| commits.first.saturating_duration_since(read)),
            finish: finished.saturating_duration_since(finish_started),
        };
        if self.trace_host_steps {
            eprintln!(
                "target host step rows={} launch_us={} encode_us={} selection_to_commit_us={} finish_us={}",
                physical.len(),
                timing.launch.as_micros(),
                timing.encode.as_micros(),
                timing
                    .selection_to_commit
                    .map_or_else(|| "-".to_owned(), |gap| gap.as_micros().to_string()),
                timing.finish.as_micros(),
            );
        }
        // When a successor flight is already queued on the GPU stream,
        // `finish_priming_work`, `finish_front`, and `read_to_host()` can wait
        // behind the successor's GPU work. Split predecessor and successor
        // service at `target_ended` (when this target flight's GPU work ended)
        // so neither flight's duration is distorted (preventing artificially
        // short plain_s samples from disabling speculative drafting).
        let selected = selected.into_iter().zip(guesses).collect::<Vec<_>>();
        let has_queued = self.predecessor_selected(flight.id, &selected, target_ended);
        if has_queued {
            let target_duration = target_ended.saturating_duration_since(flight.runnable);
            for item in &mut pending {
                item.physical_duration = target_duration;
            }
        } else {
            // Finish already times result reads/materialization. Include that
            // work in completed service without another timer or device wait.
            for item in &mut pending {
                item.physical_duration += timing.finish;
            }
        }
        if self.measures.is_some() {
            let decode_rows: u64 = pending
                .iter()
                .filter(|item| {
                    matches!(item.kind, WorkKind::Decode | WorkKind::Verify)
                        && item.request != RequestId(u64::MAX)
                })
                .map(|item| item.rows as u64)
                .sum();
            if decode_rows > 0 {
                self.served.borrow_mut().record_decode_rows(decode_rows);
            }
            let prefill_rows: u64 = pending
                .iter()
                .filter(|item| {
                    item.kind == WorkKind::Prefill
                        && matches!(item.outcome, Outcome::Forward { .. })
                        && item.committed_rows > 1
                })
                .map(|item| item.committed_rows as u64)
                .sum();
            if prefill_rows > 1 {
                if let Some(duration) = pending
                    .iter()
                    .find(|item| {
                        item.kind == WorkKind::Prefill
                            && matches!(item.outcome, Outcome::Forward { .. })
                            && item.committed_rows > 1
                    })
                    .map(|item| item.physical_duration.as_secs_f64())
                {
                    self.served.borrow_mut().record_prefill(prefill_rows, duration);
                }
            }
        }
        self.target_timing = Some(timing);
        if verified {
            let epochs = self.family.expert_bank().map(|bank| (bank.regime_epoch(), bank.bank_epoch()));
            if let Some(bank) = self.family.expert_bank() {
                if let Some(estimated_seconds) = self.verify_turns.mean_turn(bank.regime_epoch(), bank.bank_epoch()).filter(|&s| s > 0.0) {
                    bank.draft_window(estimated_seconds);
                }
            }
            let component_epoch = self.component_lifecycle_epoch();
            self.verify_turns.begin(
                finish_started,
                epochs,
                component_epoch,
                pending.iter().map(|item| item.request).collect(),
            );
        }
        Ok(pending)
    }

    fn finish_priming_work(
        &mut self,
        priming: PrimingFlight<F::HeadSubmission>,
    ) -> Result<Option<(RequestId, OwnedStateAdvance)>, DomainError> {
        let completed = priming.submission.finish().map_err(DomainError::Device)?;
        let (core, _) = completed.into_parts();
        let HeadState::Owned { advances, .. } = core.into_state() else {
            panic!("invariant violated: a drafter entry owns no advances");
        };
        let Ok([advance]) = <[TentativeAdvance; 1]>::try_from(advances) else {
            panic!("invariant violated: a drafter entry has other than one slot");
        };
        match (advance, priming.continuation) {
            (TentativeAdvance::Accepted(advance), PrimingContinuation::Ordinary) => {
                Ok(Some((priming.request, advance)))
            }
            // `claim_slots` found the state the successor follows.
            (TentativeAdvance::Successor(successor), PrimingContinuation::Accepted(state)) => {
                match successor.attach(state) {
                    Ok(advance) => Ok(Some((priming.request, advance))),
                    Err((_, error)) => panic!(
                        "invariant violated: a claimed drafter entry no longer follows its state: {error}"
                    ),
                }
            }
            (TentativeAdvance::Successor(_), PrimingContinuation::Unclaimed) => Ok(None),
            _ => panic!("invariant violated: a drafter entry's advance differs from its continuation"),
        }
    }

    /// Finish a target chunk for publication without returning the binding
    /// right while its final drafter entry still uses it. The ordinary
    /// finish remains useful to callers that consume the whole chunk.
    pub fn finish_target_for_publication(
        &mut self,
        mut flight: TargetFlight<F>,
        final_prompt_chunk: bool,
    ) -> Result<(Vec<PendingOperationOutcome>, TargetContinuation<F>), DomainError> {
        // A chained chunk's outcome is the chain its front head launch made
        // behind its drafter entry, whose head advance follows the entry's
        // (`TargetHeadAdvances::PrimedAndFront`): the entry finishes with the
        // chunk.
        let priming = (final_prompt_chunk && flight.work.front.is_none())
            .then(|| flight.detach_priming())
            .flatten();
        let TargetFlight { work, bindings } = flight;
        let outcomes = self.finish_target_work(work)?;
        // A host turn opens only when the flight returns `StateBindings`:
        // while a detached drafter priming flight still runs on the device,
        // clear any stale turn so priming latency is never charged to the
        // request's first post-prefill launch (`finish_priming` reopens it).
        let continuation = match priming {
            None => {
                self.begin_host_turn(outcomes.iter().map(|item| item.request));
                TargetContinuation::Ready(bindings)
            }
            Some((work, target_end)) => {
                self.host_turn = None;
                TargetContinuation::Priming(PrimingCompletionFlight {
                    work,
                    target_end,
                    bindings,
                })
            }
        };
        Ok((outcomes, continuation))
    }

    pub fn finish_priming(
        &mut self,
        flight: PrimingCompletionFlight<F>,
    ) -> Result<(RequestId, StateBindings), DomainError> {
        let request = flight.work.request;
        if let Some((_, advance)) = self.finish_priming_work(flight.work)? {
            assert!(self.head_state(request).is_none(), "invariant violated: a deferred drafter entry's state has another owner");
            // The entry commits with its chunk: in the request's accepted
            // state, or in the chain under way that holds it.
            let accepted = self.target_end(request) == Some(flight.target_end);
            let state = if accepted {
                let rows = advance.rows();
                let (OwnedAdvanceResolution::Aborted(state)
                | OwnedAdvanceResolution::Committed(state)) =
                    advance.commit(rows).map_err(|(state, error)| {
                        self.put_head_state(request, state);
                        DomainError::from(error)
                    })?;
                state
            } else {
                advance.abort()
            };
            self.put_head_state(request, state);
        }
        self.begin_host_turn([request]);
        Ok((request, flight.bindings))
    }

    fn restore_advances(
        &mut self,
        metadata: Vec<(
            RequestId,
            usize,
            Option<crate::ConditioningRef>,
            WorkKind,
            usize,
        )>,
        advances: Vec<TentativeAdvance>,
    ) {
        for ((request, _, _, _, _), advance) in metadata.into_iter().zip(advances) {
            match advance {
                TentativeAdvance::Accepted(advance) => {
                    self.put_target_state(request, advance.abort());
                }
                // A successor's or chained chunk's source state stays with
                // its predecessor; dropping it releases its rows and bank.
                TentativeAdvance::Successor(successor) => drop(successor),
                TentativeAdvance::Chained(chunk) => drop(chunk),
            }
        }
    }

    /// Per history read of the target store (`StateStore::history_reads`),
    /// whether its layers attend media rows bidirectionally
    /// (`operators::attention::admit_media`).
    fn bidirectional_reads(&self) -> Result<Vec<bool>, String> {
        let store_reads = self.target_store.history_reads();
        let mut reads = vec![false; store_reads.len()];
        for (index, sublayer) in self.definition.decoder.sublayers() {
            let magnitude_family_contracts::Operator::Attention(attention) = &sublayer.op else {
                continue;
            };
            if attention.media_rows == magnitude_family_contracts::MediaRowAttention::Bidirectional
            {
                let read = store_reads
                    .read(magnitude_state::LayerRef::Target(index.block))
                    .ok_or("an attention layer has no history read")?;
                reads[read] = true;
            }
        }
        Ok(reads)
    }

    /// The launch audit's stored values (`MAGNITUDE_TRACE_TARGET_BLOCK_ROWS`,
    /// a comma list of physical rows): once a target launch of `launch_rows`
    /// rows completes, every Block domain plane's values at those rows (the
    /// pooled rows and index keys as stored, after their rounding), so two
    /// runs' stored codes compare row for row.
    fn trace_block_rows(&self, rows: &str, launch_rows: usize) -> Result<(), String> {
        let wanted = rows
            .split(',')
            .map(|row| row.trim().parse::<usize>().map_err(|_| format!("a traced block row {row:?} is no row")))
            .collect::<Result<Vec<_>, _>>()?;
        let planes = self.target_store.history_planes().map_err(|error| error.to_string())?;
        for plane in planes {
            if !matches!(
                self.target_store.history_domain_kind(plane.domain),
                magnitude_state::HistoryDomainKind::Block { .. }
            ) {
                continue;
            }
            let dtype = self.target_store.history_components(plane.domain)[plane.component_index]
                .planes()
                .iter()
                .find(|described| described.name == plane.name && described.vector == plane.vector)
                .map(|described| described.dtype)
                .ok_or("a history plane has no descriptor")?;
            let bytes = plane.buffer.read_to_host().map_err(|error| error.to_string())?;
            for &row in &wanted {
                let Some(stored) = bytes.get(row * plane.row_bytes..(row + 1) * plane.row_bytes) else {
                    continue;
                };
                let values = match dtype {
                    seismic::DType::BF16 => stored
                        .chunks_exact(2)
                        .map(|value| f32::from_bits(u32::from(u16::from_le_bytes([value[0], value[1]])) << 16).to_string())
                        .collect::<Vec<_>>(),
                    seismic::DType::F32 => stored
                        .chunks_exact(4)
                        .map(|value| f32::from_le_bytes([value[0], value[1], value[2], value[3]]).to_string())
                        .collect(),
                    _ => stored.iter().map(|byte| format!("{byte:02x}")).collect(),
                };
                eprintln!(
                    "target block row launch_rows={launch_rows} layer={:?} plane={:?} row={row} values={}",
                    plane.layer,
                    plane.name,
                    values.join(",")
                );
            }
        }
        Ok(())
    }

    pub(super) fn target_slot(
        &self,
        operation: &Operation,
        advance: &TentativeAdvance,
    ) -> Result<(Slot, Vec<crate::ConditioningSlice>), String> {
        let Operation::Forward {
            request,
            tokens,
            position,
            kind,
            ..
        } = operation
        else {
            return Err("non-forward target operation".into());
        };
        let (coordinates, slices) = self.input_rows(*request, *position, tokens)?;
        let binding = advance.bindings();
        // A media row's span end; an advance never splits a span. The
        // history reads whose layers attend media bidirectionally read every
        // fresh row of the span.
        let bidirectional = self.bidirectional_reads()?;
        let span_end = |index: usize| {
            slices
                .iter()
                .map(|slice| (slice.destination, slice.destination + slice.source.count))
                .find(|(start, end)| (*start..*end).contains(&index))
                .map(|(_, end)| end)
        };
        let appends = SlotAppends::of(&self.target_store, advance);
        let mut rows = Vec::with_capacity(tokens.len());
        let audit_history = matches!(kind, WorkKind::Verify | WorkKind::Decode)
            && std::env::var_os("MAGNITUDE_TRACE_TARGET_VERIFY_LAUNCHES").is_some()
            && *position
                >= std::env::var("MAGNITUDE_TRACE_TARGET_VERIFY_MIN_POSITION")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(0)
            && !TARGET_VERIFY_LAUNCH_TRACED.load(Ordering::Relaxed);
        for (index, token) in tokens.iter().enumerate() {
            let coordinates = *coordinates
                .get(index)
                .ok_or("prepared input coordinate count differs from tokens")?;
            let histories = row_histories(
                &self.target_store,
                advance,
                &appends,
                index,
                0,
                span_end(index),
                &bidirectional,
            )?;
            if audit_history && index < 4 {
                for domain in self.target_store.history_domains() {
                    let history = &histories[domain.0];
                    let visible_rows: i64 = history
                        .visible
                        .iter()
                        .map(|range| i64::from(range[1]) - i64::from(range[0]))
                        .sum();
                    eprintln!(
                        "target history position={} row={index} domain={} kind={:?} visible_rows={visible_rows} spans={} first_span={:?} last_span={:?} fresh_start={} slab_rows={}",
                        position + index,
                        domain.0,
                        self.target_store.history_domain_kind(domain),
                        history.visible.len(),
                        history.visible.first(),
                        history.visible.last(),
                        history.fresh_start,
                        self.target_store.history_slab_rows(domain)
                    );
                    if index == 0 {
                        for component in self.target_store.history_components(domain) {
                            eprintln!(
                                "target history component layer={:?} heads={} codec={:?} planes={:?}",
                                component.layer,
                                component.heads,
                                component.codec,
                                component.planes()
                            );
                        }
                    }
                }
            }
            rows.push(Row {
                token: i32::try_from(token.0).map_err(|_| "token exceeds i32")?,
                coordinates,
                histories,
                demand: row_demand(operation, index),
                select: selection(operation, index),
            });
        }
        Ok((
            Slot {
                rows,
                bank: i32::try_from(binding.previous_bank).map_err(|_| "bank exceeds i32")?,
                previous_tape: i32::try_from(binding.previous_tape)
                    .map_err(|_| "tape rows exceed i32")?,
                following_bank: i32::try_from(binding.following_bank)
                    .map_err(|_| "successor bank exceeds i32")?,
                stop: i32::try_from(binding.stop).map_err(|_| "committed rows exceed i32")?,
                front: operation.front_rows(),
            },
            slices,
        ))
    }
}

/// The histories row `index` of `advance` reads and writes, one per history
/// read of `store` (`StateStore::history_reads`). A stored domain's: its
/// accepted rows from the query's window start, the advance's fresh rows
/// from the same start (through the row, or, for a media row of a read in
/// `bidirectional`, through its media span's end `span_end`), and the row's
/// destination. A Shared source domain's (`shared_read_history`) follow.
/// `appends` is the advance's (`SlotAppends::of`), formed once for its rows.
///
/// `pass_start` is the advance row that starts the launch the row belongs to
/// (0 for a target launch, whose rows are its advance's; a draft head's
/// chained row is a launch of its own): the advance's rows before it are
/// stored history, not the launch's fresh rows.
pub(super) fn row_histories(
    store: &StateStore,
    advance: &TentativeAdvance,
    appends: &SlotAppends,
    index: usize,
    pass_start: usize,
    span_end: Option<usize>,
    bidirectional: &[bool],
) -> Result<Vec<RowHistory>, String> {
    let binding = advance.bindings();
    let end = |read: usize| span_end.filter(|_| bidirectional[read]);
    let stored = store.history_domains().map(|domain| {
        if store.is_produced_domain(domain) {
            let appended = appends.causal[domain.0]
                .as_ref()
                .ok_or("an indexer domain has no appended rows")?;
            return indexer_history(store, advance, appended, domain, index, pass_start);
        }
        let (mut visible, mut fresh_start) = accepted_history(store, advance, domain, index)?;
        // Policy comes from this target row's declared causal/media behavior,
        // never a window size or the shape of a drafter's block. A cached
        // causal domain reads the launch's earlier rows as stored history, any
        // domain the earlier launches' of its advance.
        if let Some(appended) = appends.causal[domain.0]
            .as_ref()
            .filter(|_| end(domain.0).is_none())
        {
            let stored = match cached_causal_domain(store, domain) {
                true => index,
                false => pass_start,
            };
            if stored > fresh_start {
                visible.extend(appended.causal_prior(fresh_start, stored)?);
                fresh_start = stored;
            }
        }
        let fresh_start = fresh_start
            .checked_sub(pass_start)
            .ok_or("a row's fresh span starts before its launch")?;
        let destination = binding.destinations[domain.0]
            .get(index)
            .map_or(Ok(-1), |value| {
                i32::try_from(*value).map_err(|_| "target destination exceeds i32")
            })?;
        Ok(RowHistory {
            visible,
            fresh_start: i32::try_from(fresh_start).map_err(|_| "fresh start exceeds i32")?,
            bidirectional_end: end(domain.0)
                .map(|end| i32::try_from(end).map_err(|_| "media span end exceeds i32"))
                .transpose()?,
            destination,
        })
    });
    let stored_reads = store.history_domains().count();
    let shared = appends
        .shared
        .iter()
        .enumerate()
        .map(|(position, (domain, appended))| {
            shared_read_history(
                store,
                advance,
                *domain,
                appended,
                index,
                end(stored_reads + position),
            )
        });
    stored.chain(shared).collect()
}

/// What row `index` of `advance` reads of an indexer's `domain`
/// (`graph::select`), every row as stored history, this launch's earlier
/// rows at their destinations: in its raw keys' Window domain the rows of
/// the `rows` positions before it, and its own destination; in its block
/// keys' Block domain every block complete through it (`advance_blocks`:
/// the one it completes too, which its launch writes before any row reads
/// it), and the destination of the block it completes (or -1). Its fresh
/// span is the row alone.
/// `appended` is the advance's runs in `domain` (`AppendedRuns::of`).
pub(crate) fn indexer_history(
    store: &StateStore,
    advance: &TentativeAdvance,
    appended: &AppendedRuns,
    domain: magnitude_state::HistoryDomainId,
    index: usize,
    pass_start: usize,
) -> Result<RowHistory, String> {
    let start = advance.position();
    let position = start
        .checked_add(index)
        .ok_or("target row position overflows")?;
    let destinations = &advance.bindings().destinations[domain.0];
    let (from, prior, destination) = match store.history_domain_kind(domain) {
        magnitude_state::HistoryDomainKind::Window { rows } => {
            let from = position.saturating_sub(rows);
            (from, from.saturating_sub(start)..index, destinations.get(index))
        }
        magnitude_state::HistoryDomainKind::Block { rate } => {
            let (read, completes) = advance_blocks(rate, start, position);
            (
                0,
                0..read,
                completes.and_then(|block| destinations.get(block)),
            )
        }
        kind => return Err(format!("an indexer in a {kind:?} history domain")),
    };
    let mut visible = advance
        .visible_ranges(domain, from)
        .into_iter()
        .map(|(start, count)| {
            Ok([
                i32::try_from(start).map_err(|_| "history start exceeds i32")?,
                i32::try_from(start.checked_add(count).ok_or("history end overflow")?)
                    .map_err(|_| "history end exceeds i32")?,
            ])
        })
        .collect::<Result<Vec<_>, String>>()?;
    visible.extend(appended.causal_prior(prior.start, prior.end)?);
    Ok(RowHistory {
        visible,
        fresh_start: i32::try_from(index - pass_start).map_err(|_| "fresh start exceeds i32")?,
        bidirectional_end: None,
        destination: destination.map_or(Ok(-1), |value| {
            i32::try_from(*value).map_err(|_| "indexer destination exceeds i32")
        })?,
    })
}

/// What a row at `position` of an advance from `start` makes of a
/// Block(rate) domain: how many of the advance's appended blocks it reads,
/// the first that many, every block complete through the row (the
/// model's `(position + 1) / rate` visible blocks less the accepted ones),
/// and the block it completes, the last it reads, if any.
pub(crate) fn advance_blocks(rate: usize, start: usize, position: usize) -> (usize, Option<usize>) {
    let read = (position + 1) / rate - start / rate;
    (read, ((position + 1) % rate == 0).then(|| read - 1))
}

/// Target domains whose rows read their launch's earlier rows as stored
/// history even while those rows belong to the same launch: a compressed
/// history's, whose prior causal rows must use their stored representation,
/// and a selected read's, whose indexer selects among stored rows and whose
/// rows read only themselves fresh.
pub(crate) fn cached_causal_domain(
    store: &StateStore,
    domain: magnitude_state::HistoryDomainId,
) -> bool {
    use magnitude_state::LayerRef;
    store.history_components(domain).iter().any(|component| {
        let keys = match component.layer {
            LayerRef::Target(block) => LayerRef::IndexKeys { block, part: 0 },
            LayerRef::Head(block) => LayerRef::HeadIndexKeys { block, part: 0 },
            _ => return component.causal_rows_use_cache(),
        };
        component.causal_rows_use_cache() || store.produced_domains(keys).is_some()
    })
}

/// The rows one advance appends to one stored history domain, in slot order,
/// as runs of consecutive rows within one slab: what `coalesce_within_slabs`
/// makes of the destinations taken one row at a time. Formed once per slot;
/// what a row reads of them is a clip of the runs, never a pass over the
/// destinations.
pub(crate) struct AppendedRuns {
    runs: Vec<AppendedRun>,
    /// The appended rows as ascending intervals `[first, last]`, no two of
    /// them overlapping or adjacent.
    intervals: Vec<[usize; 2]>,
    rows: usize,
    slab_rows: usize,
}

/// `rows` consecutive history rows from `first`, appended by the slot rows
/// from `offset`.
struct AppendedRun {
    offset: usize,
    first: usize,
    rows: usize,
}

/// The refusals of one reader of an advance's appended rows.
struct AppendedRefusals {
    outside: &'static str,
    exceeds: &'static str,
    overflows: &'static str,
}

impl AppendedRuns {
    pub(crate) fn new(destinations: &[usize], slab_rows: usize) -> Self {
        let mut runs: Vec<AppendedRun> = Vec::new();
        for (offset, &row) in destinations.iter().enumerate() {
            match runs.last_mut() {
                Some(run)
                    if run.first.checked_add(run.rows) == Some(row)
                        && run.first / slab_rows == row / slab_rows =>
                {
                    run.rows += 1
                }
                _ => runs.push(AppendedRun {
                    offset,
                    first: row,
                    rows: 1,
                }),
            }
        }
        let mut sorted = runs
            .iter()
            .map(|run| [run.first, run.first + (run.rows - 1)])
            .collect::<Vec<_>>();
        sorted.sort_unstable();
        let mut intervals: Vec<[usize; 2]> = Vec::with_capacity(sorted.len());
        for [first, last] in sorted {
            match intervals.last_mut() {
                Some(previous) if first <= previous[1].saturating_add(1) => {
                    previous[1] = previous[1].max(last)
                }
                _ => intervals.push([first, last]),
            }
        }
        Self {
            runs,
            intervals,
            rows: destinations.len(),
            slab_rows,
        }
    }

    /// The runs of the rows `advance` appends to `domain`.
    pub(crate) fn of(
        store: &StateStore,
        advance: &TentativeAdvance,
        domain: magnitude_state::HistoryDomainId,
    ) -> Self {
        Self::new(
            &advance.bindings().destinations[domain.0],
            store.history_slab_rows(domain),
        )
    }

    /// The runs of the slot rows `start..end`, each as its first history row
    /// and row count: the destinations of those slot rows coalesced within
    /// slabs. `None` when the slot rows are not rows of the advance.
    fn between(&self, start: usize, end: usize) -> Option<Vec<[usize; 2]>> {
        if start > end || end > self.rows {
            return None;
        }
        if start == end {
            return Some(Vec::new());
        }
        let from = self
            .runs
            .partition_point(|run| run.offset + run.rows <= start);
        Some(
            self.runs[from..]
                .iter()
                .take_while(|run| run.offset < end)
                .map(|run| {
                    let low = start.max(run.offset);
                    let high = end.min(run.offset + run.rows);
                    [run.first + (low - run.offset), high - low]
                })
                .collect(),
        )
    }

    /// `between` as packed `[start, end)` history ranges.
    fn ranges(
        &self,
        start: usize,
        end: usize,
        refusals: AppendedRefusals,
    ) -> Result<Vec<[i32; 2]>, String> {
        let ranges = self
            .between(start, end)
            .ok_or(refusals.outside)?
            .into_iter()
            .map(|[first, rows]| {
                let start = i32::try_from(first).map_err(|_| refusals.exceeds)?;
                let end = i32::try_from(rows)
                    .ok()
                    .and_then(|rows| start.checked_add(rows))
                    .ok_or(refusals.overflows)?;
                Ok([start, end])
            })
            .collect::<Result<Vec<_>, String>>()?;
        u32::try_from(self.slab_rows).map_err(|_| "slab rows exceed u32")?;
        Ok(ranges)
    }

    /// The history ranges a compressed causal row at slot row `end` reads of
    /// its own launch: the rows appended by the slot rows from `start` (its
    /// first fresh row) up to itself.
    pub(crate) fn causal_prior(&self, start: usize, end: usize) -> Result<Vec<[i32; 2]>, String> {
        self.ranges(
            start,
            end,
            AppendedRefusals {
                outside: "causal prior rows exceed destinations",
                exceeds: "causal prior destination exceeds i32",
                overflows: "causal prior range overflows",
            },
        )
    }

    /// The history ranges a Shared reader reads of the rows its source
    /// appends by the slot rows `start..end`. An advance that appends nothing
    /// to the domain has no batch rows in it.
    fn shared_appended(&self, start: usize, end: usize) -> Result<Vec<[i32; 2]>, String> {
        let (start, end) = if self.rows == 0 { (0, 0) } else { (start, end) };
        self.ranges(
            start,
            end,
            AppendedRefusals {
                outside: "shared history row exceeds the advance's destinations",
                exceeds: "history row exceeds i32",
                overflows: "history row exceeds i32",
            },
        )
    }

    /// Whether the advance appends every history row of `[start, end)` (an
    /// empty range has none to append).
    pub(crate) fn covers(&self, start: i32, end: i32) -> bool {
        if start >= end {
            return true;
        }
        let (Ok(first), Ok(last)) = (usize::try_from(start), usize::try_from(end - 1)) else {
            return false;
        };
        let after = self
            .intervals
            .partition_point(|interval| interval[0] <= first);
        after > 0 && last <= self.intervals[after - 1][1]
    }
}

/// The appended runs the rows of one advance read, formed once for its slot:
/// of each compressed causal stored domain (`cached_causal_domain`) and each
/// produced domain (`StateStore::is_produced_domain`), by domain, and of each
/// Shared source domain, in `HistoryReads::shared_sources` order.
pub(super) struct SlotAppends {
    causal: Vec<Option<AppendedRuns>>,
    shared: Vec<(magnitude_state::HistoryDomainId, AppendedRuns)>,
}

impl SlotAppends {
    pub(super) fn of(store: &StateStore, advance: &TentativeAdvance) -> Self {
        Self::reading(store, advance, |domain| {
            cached_causal_domain(store, domain) || store.is_produced_domain(domain)
        })
    }

    /// The appended runs of every stored domain: a draft head's chained
    /// rows read all of their advance's earlier rows as stored history.
    pub(super) fn every_domain(store: &StateStore, advance: &TentativeAdvance) -> Self {
        Self::reading(store, advance, |_| true)
    }

    fn reading(
        store: &StateStore,
        advance: &TentativeAdvance,
        read: impl Fn(magnitude_state::HistoryDomainId) -> bool,
    ) -> Self {
        Self {
            // An indexer reads its launch's earlier rows as stored history
            // too (`indexer_history`).
            causal: store
                .history_domains()
                .map(|domain| read(domain).then(|| AppendedRuns::of(store, advance, domain)))
                .collect(),
            shared: store
                .history_reads()
                .shared_sources()
                .iter()
                .map(|&domain| (domain, AppendedRuns::of(store, advance, domain)))
                .collect(),
        }
    }
}

/// The history ranges a launch reserves per row for an advance of `rows`
/// rows over a state of `spans` accepted ranges: those ranges, and for a
/// store with Shared reads (`shared_read_history`) the ranges of the rows
/// the advance appends, at most one per slab they touch. A row reads those
/// of a cached-causal or produced domain when an earlier row of its launch
/// appended them, and a Block domain's row the blocks the advance completed
/// through it, the one it completes even alone (`advance_blocks`).
pub(super) fn reserved_segments(
    store: &StateStore,
    domain_spans: impl Fn(magnitude_state::HistoryDomainId) -> usize,
    rows: usize,
) -> usize {
    // Compute the bound per domain: `max_d(spans_d + appended_d)` rather than
    // `max_d(spans_d) + max_d(appended_d)`. Every domain whose launch rows
    // read appended rows (`Shared` source, `Block`, or for `rows > 1`
    // `cached_causal_domain` / `is_produced_domain`) includes those appended
    // spans in its own `span_limit` (`magnitude_state::history_pages`), so
    // each domain's sum is guaranteed `<= domain.span_limit <= store.max_span_limit()`.
    let shared_sources = store.history_reads().shared_sources();
    store
        .history_domains()
        .map(|domain| {
            let base = domain_spans(domain);
            let reads_appended = shared_sources.contains(&domain)
                || matches!(
                    store.history_domain_kind(domain),
                    magnitude_state::HistoryDomainKind::Block { .. }
                )
                || (rows > 1
                    && (cached_causal_domain(store, domain) || store.is_produced_domain(domain)));
            let appended = if !reads_appended {
                0
            } else {
                let page = store.history_page_rows(domain);
                match store.history_domain_kind(domain) {
                    // An advance of `rows` rows completes at most
                    // rows.div_ceil(rate) blocks, appended as one run of
                    // block rows: the rest of a page, then whole pages.
                    magnitude_state::HistoryDomainKind::Block { rate } => {
                        match rows.div_ceil(rate) {
                            0 => 0,
                            blocks => 1 + (blocks - 1).div_ceil(page),
                        }
                    }
                    _ => rows.div_ceil(page) + 1,
                }
            };
            base + appended
        })
        .max()
        .unwrap_or(0)
}

/// The accepted-history ranges row `index` of `advance` reads in stored
/// `domain` (from the query's window start), and the offset in the slot of
/// its first fresh row. The window start never exceeds the row's own
/// position.
pub(crate) fn accepted_history(
    store: &StateStore,
    advance: &TentativeAdvance,
    domain: magnitude_state::HistoryDomainId,
    index: usize,
) -> Result<(Vec<[i32; 2]>, usize), String> {
    let position = advance
        .position()
        .checked_add(index)
        .ok_or("target row position overflows")?;
    let from = store.history_domain_kind(domain).visible_from(position);
    let visible = advance
        .visible_ranges(domain, from)
        .into_iter()
        .map(|(start, count)| {
            Ok([
                i32::try_from(start).map_err(|_| "history start exceeds i32")?,
                i32::try_from(start.checked_add(count).ok_or("history end overflow")?)
                    .map_err(|_| "history end exceeds i32")?,
            ])
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((visible, from.saturating_sub(advance.position())))
}

/// The history a Shared layer reads for row `index` of `advance` from its
/// source's stored `domain`. It appends nothing and projects no fresh keys,
/// so it reads the source's accepted rows and, as history, the rows the
/// source appended for the advance from the window start through the row
/// (through its media span's end `bidirectional_end` for a row attending its
/// span bidirectionally), each range within one slab; of a Block source,
/// the blocks the advance completed through the row (`advance_blocks`). Its
/// fresh span and destination are unused. `appended` is the advance's runs
/// in `domain`.
fn shared_read_history(
    store: &StateStore,
    advance: &TentativeAdvance,
    domain: magnitude_state::HistoryDomainId,
    appended: &AppendedRuns,
    index: usize,
    bidirectional_end: Option<usize>,
) -> Result<RowHistory, String> {
    let (mut visible, fresh_start) = accepted_history(store, advance, domain, index)?;
    let (start, end) = match store.history_domain_kind(domain) {
        magnitude_state::HistoryDomainKind::Block { rate } => {
            if bidirectional_end.is_some() {
                return Err(
                    "a Shared read of pooled rows attends no media span bidirectionally".into(),
                );
            }
            let position = advance
                .position()
                .checked_add(index)
                .ok_or("target row position overflows")?;
            (0, advance_blocks(rate, advance.position(), position).0)
        }
        _ => (fresh_start, bidirectional_end.unwrap_or(index + 1)),
    };
    visible.extend(appended.shared_appended(start, end)?);
    Ok(RowHistory {
        visible,
        fresh_start: i32::try_from(index).map_err(|_| "fresh start exceeds i32")?,
        bidirectional_end: None,
        destination: -1,
    })
}

fn row_demand(operation: &Operation, row: usize) -> crate::batching::Demand {
    let Operation::Forward {
        tokens,
        kind,
        demand,
        ..
    } = operation
    else {
        return crate::batching::Demand::NONE;
    };
    match kind {
        WorkKind::Decode | WorkKind::Verify => *demand,
        WorkKind::Prefill | WorkKind::Replay if row + 1 == tokens.len() => *demand,
        WorkKind::Prefill | WorkKind::Replay => demand.without_logits(),
    }
}

fn selection(operation: &Operation, row: usize) -> Option<Select> {
    operation.selection_for_row(row).map(select_row)
}

/// The packed selection controls of one selection spec.
pub(super) fn select_row(spec: &crate::SelectSpec) -> Select {
    Select {
        draw: Draw {
            kind: match spec.sampling {
                crate::Sampling::Greedy => DrawKind::Greedy,
                crate::Sampling::Categorical => DrawKind::Categorical,
            },
            seed: spec.seed,
            position: spec.position as u64,
            domain: spec.domain,
        },
        mask: spec.mask.clone(),
        shaping: RowShaping {
            temperature: spec.shaping.temperature,
            top_p: spec.shaping.top_p,
            top_k: spec.shaping.top_k,
            min_p: spec.shaping.min_p,
            repetition_penalty: spec.shaping.repetition_penalty,
            presence_penalty: spec.shaping.presence_penalty,
            frequency_penalty: spec.shaping.frequency_penalty,
            flags: 0,
        },
        history: spec
            .history
            .as_ref()
            .map_or_else(Vec::new, |value| value.to_vec()),
    }
}

#[cfg(test)]
mod causal_cache_tests {
    use super::*;
    use magnitude_state::{
        BankCapacity, ComponentDescriptor, HistoryDomainLayout, HistoryDomainPlan, KvCodec,
        LayerRef, OwnedStateAdvance, RowDemand,
    };

    #[test]
    fn compressed_causal_rows_read_prepared_prior_but_media_keeps_dense_block() {
        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).expect("the CPU backend opens");
        let device = Rc::new(device);
        // The CPU's device store's pool, of 64 MiB granules, which every
        // slab of the test's history rows fits.
        let granule = 64 << 20;
        let entry: std::sync::Arc<dyn seismic::memory::Entry> =
            std::sync::Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
        let pool = seismic::Pool::open(&seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry)), seismic::Contract::DeviceOnly, granule, granule).expect("the CPU opens its pool");
        let charges = seismic::Charges::tally(&device);
        for codec in [KvCodec::Dense, KvCodec::AffineK8V4] {
            let (store, mut bindings) = StateStore::new(
                &charges,
                pool.clone(),
                16,
                16,
                vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: vec![
                            ComponentDescriptor::new(
                                LayerRef::Target(0),
                                codec.spec(seismic::DType::F32, 64, 64),
                                1,
                            )
                            .unwrap(),
                        ],
                    },
                    logical_rows: 16,
                }],
                vec![],
                BankCapacity {
                    active: 1,
                    in_flight: 1,
                    retained: 0,
                },
            )
            .unwrap();
            let domain = store.sole_history_domain().unwrap();
            bindings
                .provision(&[RowDemand { domain, rows: 3 }], 0)
                .unwrap();
            let advance = TentativeAdvance::Accepted(
                OwnedStateAdvance::begin(store.create().unwrap(), 3)
                    .ok()
                    .unwrap(),
            );
            let appends = SlotAppends::of(&store, &advance);
            let causal = row_histories(&store, &advance, &appends, 1, 0, None, &[true]).unwrap();
            let media = row_histories(&store, &advance, &appends, 1, 0, Some(3), &[true]).unwrap();
            assert_eq!(media[0].fresh_start, 0);
            assert_eq!(media[0].bidirectional_end, Some(3));
            assert!(media[0].visible.is_empty());
            if codec == KvCodec::AffineK8V4 {
                let prior = advance.bindings().destinations[domain.0][0] as i32;
                assert_eq!(causal[0].visible, vec![[prior, prior + 1]]);
                assert_eq!(causal[0].fresh_start, 1);
            } else {
                assert!(causal[0].visible.is_empty());
                assert_eq!(causal[0].fresh_start, 0);
            }
            assert_eq!(causal[0].bidirectional_end, None);
            let first = row_histories(&store, &advance, &appends, 0, 0, None, &[false]).unwrap();
            assert!(first[0].visible.is_empty());
            assert_eq!(first[0].fresh_start, 0);
        }
    }
}

#[cfg(test)]
mod appended_runs_tests {
    use super::super::draft::coalesce_within_slabs;
    use super::AppendedRuns;

    /// Destination lists with slab crossings, gaps, returns to earlier rows
    /// and a repeated row, each with the slab sizes it is read under.
    fn cases() -> Vec<(Vec<usize>, Vec<usize>)> {
        let mut generated = Vec::new();
        let mut state = 0x9e37_79b9_u32;
        let mut next = |bound: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) % bound
        };
        for _ in 0..24 {
            let mut row = next(40) as usize;
            let mut destinations = Vec::new();
            for _ in 0..next(48) {
                destinations.push(row);
                row = match next(8) {
                    0 => row + 2 + next(9) as usize,
                    1 => row.saturating_sub(next(12) as usize),
                    _ => row + 1,
                };
            }
            generated.push(destinations);
        }
        let mut cases = vec![
            (Vec::new(), vec![1, 4]),
            (vec![7], vec![1, 4, 8]),
            ((0..40).collect(), vec![1, 4, 16, 64]),
            ((13..77).collect(), vec![8, 16, 32]),
            (vec![3, 4, 5, 9, 10, 16, 17, 18, 2, 3, 4], vec![1, 4, 8]),
            (vec![5, 5, 6, 7, 7, 8], vec![4, 16]),
        ];
        cases.extend(
            generated
                .into_iter()
                .map(|destinations| (destinations, vec![1, 3, 4, 16, 512])),
        );
        cases
    }

    #[test]
    fn clipped_runs_equal_the_coalesced_destinations_of_every_slot_range() {
        for (destinations, slabs) in cases() {
            for slab_rows in slabs {
                let runs = AppendedRuns::new(&destinations, slab_rows);
                for start in 0..=destinations.len() {
                    for end in start..=destinations.len() {
                        let single = destinations[start..end]
                            .iter()
                            .map(|&row| [row as i32, row as i32 + 1])
                            .collect::<Vec<_>>();
                        let expected = coalesce_within_slabs(&single, slab_rows as u32);
                        assert_eq!(
                            runs.causal_prior(start, end).unwrap(),
                            expected,
                            "{destinations:?} slab {slab_rows} rows {start}..{end}"
                        );
                        assert_eq!(runs.shared_appended(start, end).unwrap(), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn slot_rows_outside_the_advance_are_refused_as_before() {
        let runs = AppendedRuns::new(&[4, 5, 6], 4);
        assert_eq!(
            runs.causal_prior(0, 4).unwrap_err(),
            "causal prior rows exceed destinations"
        );
        assert_eq!(
            runs.causal_prior(2, 1).unwrap_err(),
            "causal prior rows exceed destinations"
        );
        assert_eq!(
            runs.shared_appended(1, 4).unwrap_err(),
            "shared history row exceeds the advance's destinations"
        );
        // An advance that appends nothing to a Shared source has no batch
        // rows in it, whatever the row asks for.
        let empty = AppendedRuns::new(&[], 4);
        assert!(empty.shared_appended(2, 7).unwrap().is_empty());
        assert_eq!(
            empty.causal_prior(0, 1).unwrap_err(),
            "causal prior rows exceed destinations"
        );
        let wide = AppendedRuns::new(&[i32::MAX as usize - 1, i32::MAX as usize], 1 << 20);
        assert_eq!(
            wide.causal_prior(0, 2).unwrap_err(),
            "causal prior range overflows"
        );
        let beyond = AppendedRuns::new(&[i32::MAX as usize + 1], 1 << 20);
        assert_eq!(
            beyond.causal_prior(0, 1).unwrap_err(),
            "causal prior destination exceeds i32"
        );
        assert_eq!(
            beyond.shared_appended(0, 1).unwrap_err(),
            "history row exceeds i32"
        );
    }

    #[test]
    fn covered_ranges_are_exactly_those_whose_every_row_is_appended() {
        for (destinations, slabs) in cases() {
            let runs = AppendedRuns::new(&destinations, slabs[0]);
            let limit = destinations.iter().max().map_or(4, |row| *row as i32 + 4);
            for start in -2..limit {
                for end in -2..limit {
                    let every_row_appended = (start..end).all(|row| {
                        usize::try_from(row).is_ok_and(|row| destinations.contains(&row))
                    });
                    assert_eq!(
                        runs.covers(start, end),
                        every_row_appended,
                        "{destinations:?} range {start}..{end}"
                    );
                }
            }
        }
    }

    /// `reserved_segments` computes `max_d(spans_d + appended_d)` per domain
    /// instead of summing `max_d(spans_d) + max_d(appended_d)` across domains,
    /// and never exceeds `store.max_span_limit()` for an indexed Token + Block
    /// layout (GLM-5.3-Flash at context=5120).
    #[test]
    fn reserved_segments_stays_within_max_span_limit_across_token_and_block_domains() {
        use magnitude_state::{
            BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainId, HistoryDomainLayout,
            HistoryDomainPlan, LayerRef, StatePools, StateStore,
        };
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let granule = 1 << 20;
        let pool = seismic::Pool::open(
            &seismic::PoolCharges::one(&charges),
            seismic::Contract::DeviceOnly,
            granule,
            granule,
        )
        .unwrap();
        let (context, max_advance) = (5120, 512);
        let token_kv = ComponentDescriptor::new(
            LayerRef::Target(0),
            CodecSpec::dense(seismic::DType::BF16, 4, 4),
            1,
        )
        .unwrap();
        let index_keys = ComponentDescriptor::produced(
            LayerRef::IndexKeys { block: 0, part: 0 },
            seismic::DType::BF16,
            4,
            false,
        )
        .unwrap();
        let (store, _) = StateStore::new(
            &charges,
            StatePools { history: pool, recurrent: None },
            context,
            max_advance,
            vec![
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token { components: vec![token_kv] },
                    logical_rows: context,
                },
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Block { rate: 16, components: vec![index_keys] },
                    logical_rows: context / 16,
                },
            ],
            vec![],
            BankCapacity { active: 1, in_flight: 1, retained: 0 },
        )
        .unwrap();
        let limit = store.max_span_limit();
        // Domain 0 (Token, indexed) at 21 spans + Domain 1 (Block) at 2 spans:
        // single-row decode must not add Domain 1's Block append onto Domain 0's 21 spans.
        let spans = |d: HistoryDomainId| if d.0 == 0 { 21 } else { 2 };
        assert_eq!(super::reserved_segments(&store, spans, 1), 21);
        assert!(super::reserved_segments(&store, spans, 1) <= limit);
        // Multi-row verify (e.g. 5 rows) and full prefill chunk (max_advance) stay within limit.
        assert!(super::reserved_segments(&store, spans, 5) <= limit);
        assert!(super::reserved_segments(&store, spans, max_advance) <= limit);
    }
}

