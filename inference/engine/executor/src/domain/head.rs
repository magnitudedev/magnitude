//! head lifecycle for the executor domain.

use super::*;
use crate::DraftForm;
use crate::batching::{FrontContinuation, FrontSlot, HeadPasses, HeadSlot, ValidatedHeadBatch};
use crate::programs::{HeadOutput, HeadSelected};
use std::sync::atomic::{AtomicBool, Ordering};

static HEAD_LAUNCH_TRACED: AtomicBool = AtomicBool::new(false);

/// Borrowed view of a validated [`Operation::Head`], extracted once at launch
/// entry so downstream steps operate on typed head fields without re-matching.
struct HeadOp<'a> {
    raw: &'a Operation,
    request: RequestId,
    phase: crate::HeadPhase,
    tokens: &'a [TokenId],
    conditioning: &'a crate::HeadFeatures,
    position: usize,
    proposals: &'a [SelectSpec],
    form: DraftForm,
}

impl<'a> HeadOp<'a> {
    fn from_operation(operation: &'a Operation) -> Option<Self> {
        let Operation::Head {
            request,
            phase,
            tokens,
            conditioning,
            position,
            proposals,
            form,
        } = operation
        else {
            return None;
        };
        Some(Self {
            raw: operation,
            request: *request,
            phase: *phase,
            tokens,
            conditioning,
            position: *position,
            proposals,
            form: *form,
        })
    }
}

/// One slot of a front launch ([`ExecutorDomain::front_head_batch`]).
pub(super) struct FrontHeadSlot<'a> {
    pub request: RequestId,
    /// Its head advance, from the head position one past its exact row's
    /// target position: the committed entry row of its exact selection,
    /// then one scratch row per front row of the slot, never accepted.
    pub advance: &'a TentativeAdvance,
    /// One selection per entry row, in row order.
    pub selects: &'a [SelectSpec],
}

/// Bytes of one head conditioning row for `definition`.
pub(crate) fn head_conditioning_bytes_for(definition: &ModelDefinition) -> usize {
    let decoder = &definition.decoder;
    if let Some(draft) = &definition.draft {
        if matches!(
            draft.fusion,
            magnitude_family_contracts::DraftFusion::SoftmaxMix { .. }
        ) {
            return draft.taps.len()
                * decoder.hidden as usize
                * decoder.activation_dtype.bytes();
        }
    }
    definition.head.as_ref().map_or(
        decoder.hidden as usize * decoder.activation_dtype.bytes(),
        |head| {
            head.conditioning_width(decoder) as usize
                * if head.residual_conditioning() {
                    4
                } else {
                    decoder.activation_dtype.bytes()
                }
        },
    )
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Bytes of one head conditioning row: the target's normalized output
    /// feature in the activation representation.
    pub(super) fn head_conditioning_bytes(&self) -> usize {
        head_conditioning_bytes_for(&self.definition)
    }

    /// Submit one batch of head transactions. Each commits its entry rows to
    /// head state when it completes; its chained proposal rows are scratch.
    /// The flight holds `bindings` until `finish_head` returns them.
    pub fn submit_head(
        &mut self,
        bindings: StateBindings,
        operations: &[Operation],
        graph_workspace: NativeGraphWorkspaceLease,
        graph_output: NativeGraphOutputLease,
        reservation: HeadReservation,
    ) -> Result<HeadFlight<F>, SubmitFailure> {
        let entered_submit = Instant::now();
        let advances = match reservation {
            HeadReservation::Advances(advances) => advances,
            HeadReservation::TargetReads(states) => {
                return self.submit_target_reading_head(
                    bindings,
                    operations,
                    graph_workspace,
                    graph_output,
                    states,
                    entered_submit,
                );
            }
        };
        if operations.is_empty() && advances.is_empty() {
            return Err(SubmitFailure::Refused(
                "head group is empty".into(),
                bindings,
            ));
        }
        // Reservation checked the group and moved its states into the
        // advances: a mismatch now is a broken domain invariant, which would
        // drop those states.
        let store = self.head_store.clone().expect("invariant violated: head advances without a head store");
        assert_eq!(
            operations.len(),
            advances.len(),
            "invariant violated: a head reservation's advances differ from its operations"
        );
        let advances = advances
            .into_iter()
            .map(TentativeAdvance::Accepted)
            .collect::<Vec<_>>();
        let mut seen = BTreeSet::new();
        let mut steps = 0usize;
        let mut heads = Vec::with_capacity(operations.len());
        for (operation, advance) in operations.iter().zip(&advances) {
            if let Err(error) = operation.validate() {
                panic!("invariant violated: a reserved head operation is invalid: {error}");
            }
            let Some(head) = HeadOp::from_operation(operation) else {
                panic!("invariant violated: a reserved head group holds another operation kind");
            };
            assert!(
                seen.insert(head.request),
                "invariant violated: a reserved head group repeats a request"
            );
            assert!(
                advance.position() == head.position && advance.rows() == head.raw.row_count(),
                "invariant violated: a reserved head operation's position or rows differ from its accepted state"
            );
            steps = steps.max(head.proposals.len());
            heads.push(head);
        }
        if std::env::var_os("MAGNITUDE_TRACE_DRAFT").is_some() {
            for head in &heads {
                eprintln!(
                    "draft transaction request={:?} position={} proposals={} entry={:?}",
                    head.request,
                    head.position,
                    head.proposals.len(),
                    head.tokens.iter().map(|token| token.0).collect::<Vec<_>>()
                );
            }
        }
        let metadata = heads
            .iter()
            .map(|head| (head.request, head.tokens.len(), head.proposals.len()))
            .collect::<Vec<_>>();
        let form = heads[0].form;
        let shape = heads[0].raw.draft_shape();
        if heads
            .iter()
            .any(|head| head.form != form || head.raw.draft_shape() != shape)
        {
            self.restore_head_advances(&metadata, advances);
            return Err(SubmitFailure::Refused(
                "head group mixes draft forms or draft shapes".into(),
                bindings,
            ));
        }
        let vocabulary = self.definition.decoder.active_vocabulary() as usize;
        let class_limits = self.head_class_limits();
        let batch = match form {
            DraftForm::Chained => heads
                .iter()
                .zip(&advances)
                .map(|(head, advance)| {
                    self.head_slot(
                        head.request,
                        head.tokens,
                        head.position,
                        head.proposals,
                        advance,
                        steps,
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|slots| {
                    crate::batching::ValidatedHeadBatch::from_slots(
                        &slots,
                        vocabulary,
                        class_limits,
                    )
                    .map_err(|error| error.to_string())
                }),
            DraftForm::Block => heads
                .iter()
                .zip(&advances)
                .map(|(head, advance)| self.draft_slot(head.raw, advance, steps))
                .collect::<Result<Vec<_>, _>>()
                .and_then(|slots| {
                    crate::batching::ValidatedHeadBatch::from_block_slots(
                        &slots,
                        vocabulary,
                        class_limits,
                    )
                    .map_err(|error| error.to_string())
                }),
        };
        let batch = match batch {
            Ok(batch) => batch,
            Err(error) => {
                self.restore_head_advances(&metadata, advances);
                return Err(SubmitFailure::Refused(error.into(), bindings));
            }
        };
        let conditioning = if heads.len() == 1 {
            match heads[0].conditioning {
                crate::HeadFeatures::Host(rows) => HeadConditioning::Rows(vec![rows.clone()]),
                crate::HeadFeatures::Device { features, rows } => {
                    if let Some(current) =
                        features.allocation().graph_conditioning(batch.class().rows())
                    {
                        HeadConditioning::Features {
                            current: crate::DeviceFeatures::graph(current),
                            previous: None,
                        }
                    } else if features.allocation().tensor().is_ok_and(|tensor| {
                        tensor
                            .extents()
                            .first()
                            .is_some_and(|&r| r >= batch.class().rows() as u64)
                    }) {
                        HeadConditioning::Features {
                            current: crate::DeviceFeatures::owned(features.clone())
                                .expect("invariant violated: tensor presence verified above"),
                            previous: None,
                        }
                    } else {
                        match self.read_head_device_features(features, *rows) {
                            Ok(host_rows) => HeadConditioning::Rows(vec![host_rows]),
                            Err(error) => {
                                self.restore_head_advances(&metadata, advances);
                                return Err(SubmitFailure::Refused(error.into(), bindings));
                            }
                        }
                    }
                }
            }
        } else {
            let mut host_rows = Vec::with_capacity(heads.len());
            for head in &heads {
                match head.conditioning {
                    crate::HeadFeatures::Host(rows) => host_rows.push(rows.clone()),
                    crate::HeadFeatures::Device { features, rows } => {
                        match self.read_head_device_features(features, *rows) {
                            Ok(rows) => host_rows.push(rows),
                            Err(error) => {
                                self.restore_head_advances(&metadata, advances);
                                return Err(SubmitFailure::Refused(error.into(), bindings));
                            }
                        }
                    }
                }
            }
            HeadConditioning::Rows(host_rows)
        };
        // A block drafter's first draft anchors at `draft_from` and its
        // windowed layers read history only from `draft_from + 1 - window`:
        // priming rows before that every window drops unread.
        let windowed = !(form == DraftForm::Block && steps == 0)
            || skippable_window(&store).is_none_or(|window| {
                heads.iter().any(|head| match head.phase {
                    crate::HeadPhase::Priming { draft_from } => {
                        head.position + head.tokens.len() + window > draft_from
                    }
                    crate::HeadPhase::Generation => true,
                })
            });
        let inputs = HeadLaunchInputs::new(
            batch,
            advances,
            conditioning,
            windowed,
            graph_workspace,
            graph_output,
        );
        // A single proposing flight supplies kernel attribution without
        // making every served step pay launch-detail tracing overhead.
        let trace_position = std::env::var("MAGNITUDE_TRACE_HEAD_MIN_POSITION")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let trace_launches = steps > 0
            && std::env::var_os("MAGNITUDE_TRACE_HEAD_LAUNCHES").is_some()
            && heads.iter().any(|head| head.position >= trace_position);
        self.launch_head(inputs, &store, metadata, steps, trace_launches, bindings, entered_submit)
    }

    /// Submit one batch of transactions of a head that keeps no history.
    /// Each drafts from one anchor row at its request's accepted target
    /// position, reading that state's history; nothing is written. The
    /// flight holds the accepted target states and `bindings` until
    /// `finish_head` returns them, so no target work, checkpoint or binding
    /// change can touch the rows it reads.
    fn submit_target_reading_head(
        &mut self,
        bindings: StateBindings,
        operations: &[Operation],
        graph_workspace: NativeGraphWorkspaceLease,
        graph_output: NativeGraphOutputLease,
        states: Vec<SequenceState>,
        entered_submit: Instant,
    ) -> Result<HeadFlight<F>, SubmitFailure> {
        let launch = self.target_reading_launch(operations, &states);
        let (batch, history, conditioning, metadata, steps) = match launch {
            Ok(launch) => launch,
            Err(error) => {
                self.restore_target_reads(operations, states);
                return Err(SubmitFailure::Refused(error.into(), bindings));
            }
        };
        let inputs = HeadLaunchInputs::reading_target(
            batch,
            crate::TargetReads { states, history },
            conditioning,
            graph_workspace,
            graph_output,
        );
        let store = self.target_store.clone();
        self.launch_head(inputs, &store, metadata, steps, false, bindings, entered_submit)
    }

    /// Validate and submit a prepared head launch, returning its held state to
    /// the domain if validation or submission fails.
    #[allow(clippy::too_many_arguments)]
    fn launch_head(
        &mut self,
        inputs: HeadLaunchInputs,
        store: &Rc<StateStore>,
        metadata: Vec<(RequestId, usize, usize)>,
        steps: usize,
        trace_launches: bool,
        bindings: StateBindings,
        entered_submit: Instant,
    ) -> Result<HeadFlight<F>, SubmitFailure> {
        let launch = match ValidatedHeadLaunch::new(
            inputs,
            store,
            self.domain.id(),
            self.head_conditioning_bytes(),
        ) {
            Ok(launch) => launch,
            Err((inputs, error)) => {
                self.restore_head_state(&metadata, inputs.into_state());
                return Err(SubmitFailure::Failed(DomainError::Invariant(error)));
            }
        };
        let launch_trace = if trace_launches && !HEAD_LAUNCH_TRACED.swap(true, Ordering::Relaxed) {
            match self
                .domain
                .device()
                .trace_submissions(seismic::TraceDetail::Launches)
            {
                Ok(trace) => Some(trace),
                Err(error) => {
                    HEAD_LAUNCH_TRACED.store(false, Ordering::Relaxed);
                    eprintln!("head launch attribution unavailable: {error}");
                    None
                }
            }
        } else {
            None
        };
        let anchors: Vec<(RequestId, crate::operation::TokenId)> = if steps > 0 {
            let upload = launch.batch().upload();
            let actual = upload.actual_rows;
            let mut per_slot = vec![None; metadata.len()];
            for row in 0..actual {
                if let (Ok(slot), Ok(tok)) = (usize::try_from(upload.row_slots[row]), u32::try_from(upload.tokens[row])) {
                    if slot < per_slot.len() {
                        per_slot[slot] = Some(crate::operation::TokenId(tok));
                    }
                }
            }
            metadata
                .iter()
                .zip(per_slot)
                .filter_map(|(&(request, ..), tok)| tok.map(|tok| (request, tok)))
                .collect()
        } else {
            Vec::new()
        };
        let started = Instant::now();
        let epoch = self.launch_epoch();
        let submission = match self.family.submit_head(launch) {
            Ok(submission) => submission,
            Err((error, launch)) => {
                let (core, _, _) = launch.into_submission_parts();
                self.restore_head_state(&metadata, core.into_state());
                return Err(match error {
                    crate::SubmitError::Capacity(capacity) => {
                        SubmitFailure::Refused(DomainError::Capacity(capacity), bindings)
                    }
                    other => SubmitFailure::Failed(other.into()),
                });
            }
        };
        let after_family_submit = Instant::now();
        if !anchors.is_empty() {
            if let Some(bank) = self.family.expert_bank() {
                for (request, anchor) in anchors {
                    bank.draft_tokens(request, &[anchor]);
                }
            }
        }
        let requests = metadata.iter().map(|(request, ..)| *request).collect::<Vec<_>>();
        Ok(HeadFlight {
            started: self.service_start(&requests, started),
            phases: (entered_submit, started, after_family_submit),
            epoch,
            requests: metadata,
            steps,
            submission,
            launch_trace,
            bindings,
        })
    }

    /// Return the state held by a head launch that did not run: accepted head
    /// advances return to the head store; accepted target states return to the
    /// target store.
    fn restore_head_state(&mut self, metadata: &[(RequestId, usize, usize)], state: HeadState) {
        match state {
            HeadState::Owned { advances, .. } => self.restore_head_advances(metadata, advances),
            HeadState::TargetReads { reads, .. } => {
                for ((request, _, _), state) in metadata.iter().zip(reads.states) {
                    self.put_target_state(*request, state);
                }
            }
        }
    }

    /// Return the accepted target states a head reading them held.
    fn restore_target_reads(&mut self, operations: &[Operation], states: Vec<SequenceState>) {
        for (operation, state) in operations.iter().zip(states) {
            self.put_target_state(operation.request(), state);
        }
    }

    /// The batch of a head reading target history, the target history each
    /// of its blocks binds, its per-slot conditioning, and per slot its
    /// request, entry rows and proposals with the batch's steps.
    #[allow(clippy::type_complexity)]
    fn target_reading_launch(
        &self,
        operations: &[Operation],
        states: &[SequenceState],
    ) -> Result<
        (
            crate::batching::ValidatedHeadBatch,
            Vec<crate::TargetHistoryRead>,
            Vec<FeatureRows>,
            Vec<(RequestId, usize, usize)>,
            usize,
        ),
        String,
    > {
        if operations.is_empty() || operations.len() != states.len() {
            return Err("head reservation state count differs from operations".into());
        }
        let mut seen = BTreeSet::new();
        let mut steps = 0usize;
        let mut heads = Vec::with_capacity(operations.len());
        let mut metadata = Vec::with_capacity(operations.len());
        for (operation, state) in operations.iter().zip(states) {
            operation.validate().map_err(|error| error.to_string())?;
            let Some(head) = HeadOp::from_operation(operation)
                .filter(|head| head.form == DraftForm::Chained)
            else {
                return Err("a head reading target history runs chained head operations".into());
            };
            if !seen.insert(head.request) {
                return Err("head request is repeated".into());
            }
            if head.tokens.len() != 1
                || head.proposals.is_empty()
                || state.position() != head.position
            {
                return Err(
                    "a head reading target history drafts from one anchor row at the accepted \
                     target position"
                        .into(),
                );
            }
            steps = steps.max(head.proposals.len());
            metadata.push((head.request, head.tokens.len(), head.proposals.len()));
            heads.push(head);
        }
        let slots = heads
            .iter()
            .zip(states)
            .enumerate()
            .map(|(slot, (head, state))| self.target_reading_slot(head, state, steps, slot))
            .collect::<Result<Vec<_>, _>>()?;
        let batch = crate::batching::ValidatedHeadBatch::from_slots(
            &slots,
            self.definition.decoder.active_vocabulary() as usize,
            self.head_class_limits(),
        )
        .map_err(|error| error.to_string())?;
        let head = self
            .definition
            .head
            .as_ref()
            .ok_or("a head operation without a head definition")?;
        let crate::operators::HeadForm::Shared(shared) =
            crate::operators::head_form(head, &self.definition.decoder)
                .map_err(|error| error.to_string())?
        else {
            return Err("a head with its own history reads no target state".into());
        };
        let planes = self
            .target_store
            .history_planes()
            .map_err(|error| error.to_string())?;
        let history = (0..shared.blocks.len())
            .map(|index| {
                let source = shared.source(index).map_err(|error| error.to_string())?;
                let source = self
                    .target_store
                    .history_source(magnitude_state::LayerRef::Target(source.block))
                    .ok_or("a head block reads a target layer without history")?;
                Ok(crate::TargetHistoryRead {
                    domain: source.domain.0,
                    planes: planes
                        .iter()
                        .filter(|plane| plane.layer == source.layer)
                        .map(|plane| plane.buffer.clone())
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let conditioning = heads
            .iter()
            .map(|head| match head.conditioning {
                crate::HeadFeatures::Host(rows) => Ok(rows.clone()),
                crate::HeadFeatures::Device { features, rows } => {
                    self.read_head_device_features(features, *rows)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((batch, history, conditioning, metadata, steps))
    }

    /// Fallback host read for `HeadFeatures::Device` when a launch cannot bind
    /// `HeadConditioning::Features` directly (multi-slot batch, target-reading
    /// head, or logical contract-test lease).
    fn read_head_device_features(
        &self,
        features: &FeatureRef,
        rows: usize,
    ) -> Result<FeatureRows, String> {
        match features.read_rows_to_host(rows) {
            Ok(rows) => Ok(rows),
            Err(crate::ResourceError::LogicalLease) => {
                let row_bytes = self.head_conditioning_bytes();
                FeatureRows::new(vec![0u8; rows * row_bytes].into(), rows)
                    .map_err(|error| error.to_string())
            }
            Err(error) => Err(error.to_string()),
        }
    }

    /// One transaction of a head reading target history, padded to `steps`
    /// selections: every step is one row at the anchor's position reading
    /// the accepted target history of every stored domain from that
    /// position's window start, and appending nowhere. Steps past the
    /// request's own proposals select at its last proposal position; their
    /// selections are discarded.
    fn target_reading_slot(
        &self,
        head: &HeadOp<'_>,
        state: &SequenceState,
        steps: usize,
        slot: usize,
    ) -> Result<crate::batching::HeadSlot, String> {
        let i32_of = |value: usize, what: &str| {
            i32::try_from(value).map_err(|_| format!("head {what} exceeds i32"))
        };
        let coordinates = *self
            .input_coordinates(head.request, head.position, 1)?
            .first()
            .ok_or("prepared input has no coordinate at the anchor")?;
        let histories = self
            .target_store
            .history_domains()
            .map(|domain| {
                let from = self
                    .target_store
                    .history_domain_kind(domain)
                    .visible_from(head.position);
                let visible = state
                    .visible_ranges(domain, from)
                    .into_iter()
                    .map(|(start, count)| {
                        Ok([
                            i32_of(start, "history start")?,
                            i32_of(
                                start
                                    .checked_add(count)
                                    .ok_or("head history end overflow")?,
                                "history end",
                            )?,
                        ])
                    })
                    .collect::<Result<Vec<[i32; 2]>, String>>()?;
                Ok(RowHistory {
                    visible,
                    fresh_start: 0,
                    bidirectional_end: None,
                    destination: -1,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let row = |token: i32| Row {
            token,
            coordinates,
            histories: histories.clone(),
            demand: crate::batching::Demand::NONE,
            select: None,
        };
        let anchor = head.tokens.first().ok_or("a head transaction has no anchor")?;
        let last = head.proposals.last();
        let selections = (0..steps)
            .map(|step| {
                let spec = head
                    .proposals
                    .get(step)
                    .or(last)
                    .ok_or("a head reading target history has no selection")?;
                Ok(super::target::select_row(spec))
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Rows that read history and append nowhere have no recurrent
        // version: the slot takes the zero seed and a successor bank of its
        // own that nothing binds.
        Ok(crate::batching::HeadSlot {
            entry: crate::batching::Slot {
                rows: vec![row(
                    i32::try_from(anchor.0).map_err(|_| "head token exceeds i32")?
                )],
                bank: 0,
                previous_tape: 0,
                following_bank: i32::try_from(slot + 1).map_err(|_| "head slot exceeds i32")?,
                stop: 1,
                front: 0,
            },
            chain: (1..steps).map(|_| row(0)).collect(),
            proposals: selections,
        })
    }

    /// Return launches' accepted head states; a successor's tentative rows
    /// return to the store when it drops.
    pub(super) fn restore_head_advances(
        &mut self,
        metadata: &[(RequestId, usize, usize)],
        advances: Vec<TentativeAdvance>,
    ) {
        for ((request, _, _), advance) in metadata.iter().zip(advances) {
            if let TentativeAdvance::Accepted(advance) = advance {
                self.put_head_state(*request, advance.abort());
            }
        }
    }

    /// A front launch's batch: its slots in the target step's slot order,
    /// so its entry rows are the step's rows, each slot's rows those of its
    /// advance. `continuing` names, per token row of the step queued behind,
    /// the slot it continues and its depth there. The launch runs behind a
    /// step already on the device, so every error is fatal.
    pub(super) fn front_head_batch(
        &self,
        slots: &[FrontHeadSlot<'_>],
        continuing: &[Option<FrontContinuation>],
    ) -> Result<ValidatedHeadBatch, DomainError> {
        let slots = slots
            .iter()
            .map(|slot| {
                let rows = slot.advance.rows();
                let front = rows
                    .checked_sub(1)
                    .ok_or("a front head advance has no committed row")?;
                // The device feeds the entry tokens: the step's selections.
                let entry = self
                    .head_slot(
                        slot.request,
                        &vec![TokenId(0); rows],
                        slot.advance.position(),
                        &[],
                        slot.advance,
                        0,
                    )?
                    .entry;
                Ok(FrontSlot {
                    entry: Slot { front, ..entry },
                    selects: slot.selects.iter().map(super::target::select_row).collect(),
                })
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(DomainError::invariant)?;
        ValidatedHeadBatch::from_front_slots(
            &slots,
            continuing,
            self.definition.decoder.active_vocabulary() as usize,
            self.head_class_limits(),
        )
        .map_err(|error| DomainError::invariant(error.to_string()))
    }

    /// The head rows of one transaction padded to `steps` selections: entry
    /// rows at the accepted head position, then one chained row per further
    /// step. Chained rows past the request's own proposals append nowhere and
    /// select at the request's last proposal position; their selections are
    /// discarded.
    pub(super) fn head_slot(
        &self,
        request: RequestId,
        tokens: &[TokenId],
        position: usize,
        proposals: &[SelectSpec],
        advance: &TentativeAdvance,
        steps: usize,
    ) -> Result<HeadSlot, String> {
        let store = self
            .head_store
            .as_ref()
            .ok_or("a head operation without a head store")?;
        let chained = steps.saturating_sub(1);
        let coordinates = self.input_coordinates(request, position, tokens.len() + chained)?;
        build_head_slot(store, tokens, proposals, advance, steps, &coordinates)
    }
}

/// Build one chained-MTP [`HeadSlot`] for `tokens` + `steps` chained proposals
/// over `store` and `advance`. Shared by single-device [`ExecutorDomain`] and
/// rank-0 [`crate::mesh::ShardedDrafterRuntime`].
pub(crate) fn build_head_slot(
    store: &StateStore,
    tokens: &[TokenId],
    proposals: &[SelectSpec],
    advance: &TentativeAdvance,
    steps: usize,
    coordinates: &[[i32; 4]],
) -> Result<HeadSlot, String> {
    let binding = advance.bindings();
    let i32_of = |value: usize, what: &str| {
        i32::try_from(value).map_err(|_| format!("head {what} exceeds i32"))
    };
    // The entry rows are one launch; each chained row is a launch of its
    // own, reading every earlier row of the advance as stored history.
    let appends = super::target::SlotAppends::every_domain(store, advance);
    let reads = vec![false; store.history_reads().len()];
    let written = advance.rows();
    let last_written = written
        .checked_sub(1)
        .expect("a head advance carries its entry rows");
    let row = |index: usize, token: i32, pass_start: usize| -> Result<Row, String> {
        // A chained row past the request's own proposals appends nowhere
        // and its selection is discarded: it reads as the last written
        // row does, appending nothing.
        let unwritten = index >= written;
        let at = index.min(last_written);
        let mut histories = super::target::row_histories(
            store,
            advance,
            &appends,
            at,
            pass_start.min(at),
            None,
            &reads,
        )?;
        for history in &mut histories {
            // Adjacent spans read as one, as the accepted rows' are.
            history.visible = crate::batching::coalesce_spans(&history.visible);
            if unwritten {
                history.destination = -1;
            }
        }
        Ok(Row {
            token,
            coordinates: *coordinates
                .get(index)
                .ok_or("prepared input coordinate count differs from head rows")?,
            histories,
            demand: crate::batching::Demand::NONE,
            select: None,
        })
    };
    let entry = tokens
        .iter()
        .enumerate()
        .map(|(index, token)| {
            row(index, i32::try_from(token.0).map_err(|_| "head token exceeds i32")?, 0)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let chain = (1..steps)
        .map(|step| {
            let index = tokens.len() + step - 1;
            row(index, 0, index)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let last = proposals.last();
    let selections = (0..steps)
        .map(|step| {
            let spec = proposals
                .get(step)
                .or(last)
                .ok_or("a causal head in a drafting batch has no selection")?;
            Ok(super::target::select_row(spec))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(HeadSlot {
        entry: Slot {
            rows: entry,
            bank: i32_of(binding.previous_bank, "bank")?,
            previous_tape: i32_of(binding.previous_tape, "tape rows")?,
            following_bank: i32_of(binding.following_bank, "successor bank")?,
            stop: i32_of(binding.stop, "committed rows")?,
            front: 0,
        },
        chain,
        proposals: selections,
    })
}

impl<F: ProgramFamily> ExecutorDomain<F> {

    /// Complete a head batch: read every drafted selection once, then hold
    /// each transaction for its owner's reconciliation. Returns the bindings
    /// the flight held; an error consumes them, as the domain cannot
    /// continue.
    pub fn finish_head(
        &mut self,
        flight: HeadFlight<F>,
    ) -> Result<(Vec<PendingOperationOutcome>, StateBindings), DomainError> {
        let HeadFlight {
            requests,
            steps,
            submission,
            started,
            phases: (entered_submit, before_family_submit, after_family_submit),
            epoch,
            launch_trace,
            bindings,
        } = flight;
        let completed = submission.finish().map_err(DomainError::Device)?;
        let finished_wait = Instant::now();
        let timed = self.timed(epoch);
        let head_requests: Vec<RequestId> = requests.iter().map(|(request, ..)| *request).collect();
        if matches!(timed, Timed::Untimed) {
            // A head launch that recorded graphs or spanned a bank resize is
            // not steady-state drafting latency: drop the open verify turn so
            // cold graph-recording time never poisons `VerifyTurns::overhead`.
            self.verify_turns.interrupt();
        } else {
            self.verify_turns.head_finished(
                &head_requests,
                steps,
                finished_wait.saturating_duration_since(entered_submit),
            );
        }
        if let Some(trace) = &launch_trace {
            let submissions = trace
                .collect()
                .map_err(|error| DomainError::Input(error.to_string()))?;
            let mut entries = BTreeMap::<String, (usize, f64)>::new();
            let detail = std::env::var_os("MAGNITUDE_TRACE_HEAD_DETAIL").is_some();
            let mut attention_layer = 0;
            for submission in submissions {
                for launch in submission.launches {
                    if let Some((start, end)) = launch.device {
                        if detail && launch.entry == "attention_prefill" && launch.launch == 1 {
                            eprintln!(
                                "head attention layer={} attend_ms={:.3}",
                                attention_layer,
                                (end - start) * 1_000.0
                            );
                            attention_layer += 1;
                        }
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
            eprintln!("head launch attribution (one proposing flight):");
            for (entry, (launches, ms)) in entries {
                eprintln!("  {entry}: {ms:.3} ms across {launches} launches");
            }
        }
        if std::env::var_os("MAGNITUDE_TRACE_FLIGHTS").is_some() {
            let ms = |d: Duration| d.as_secs_f64() * 1000.0;
            eprintln!(
                "flight head duration_ms={:.3} pre_submit_ms={:.3} prep_ms={:.3} queue_ms={:.3} wait_ms={:.3} requests={:?}",
                ms(finished_wait.saturating_duration_since(started)),
                ms(entered_submit.saturating_duration_since(started)),
                ms(before_family_submit.saturating_duration_since(entered_submit)),
                ms(after_family_submit.saturating_duration_since(before_family_submit)),
                ms(finished_wait.saturating_duration_since(after_family_submit)),
                requests
            );
        }
        let (core, mut output) = completed.into_parts();
        // The rows the step's landed reads landed take slots of their own:
        // later rounds find them there.
        output.complete_landed_reads().map_err(DomainError::Submit)?;
        let HeadOutput {
            selected,
            landed_reads: _,
            expert_steps: _,
        } = output;
        let selections = match selected {
            HeadSelected::Causal => None,
            HeadSelected::Proposals(selections) => Some(selections),
            HeadSelected::Chain(_) => {
                return Err(DomainError::invariant("a front head launch finished as a transaction"));
            }
        };
        let slots = core.batch().actual_slots();
        assert_eq!(slots, requests.len(), "invariant violated: a head flight's slots differ from its requests");
        let read = |tensor: &crate::GraphOutputTensor| {
            tensor.tensor().read_to_host().map_err(|error| {
                DomainError::Device(crate::DeviceError::Transfer(error.to_string()))
            })
        };
        let (selected, confidence) = match selections {
            Some(selections) => {
                let selected =
                    decode_selected(&read(&selections.tokens)?).map_err(DomainError::invariant)?;
                let confidence = selections
                    .confidence
                    .as_ref()
                    .map(|confidence| {
                        let bytes = read(confidence)?;
                        let confidence = bytes
                            .chunks_exact(4)
                            .map(|word| f32::from_le_bytes(word.try_into().expect("four bytes")))
                            .collect::<Vec<_>>();
                        assert!(
                            bytes.len().is_multiple_of(4) && confidence.len() == selected.len(),
                            "invariant violated: a head flight's confidences differ from its selections"
                        );
                        Ok::<_, DomainError>(confidence)
                    })
                    .transpose()?;
                (selected, confidence)
            }
            None => (Vec::new(), None),
        };
        let slot_class = selected.len().checked_div(steps).unwrap_or(0);
        assert!(
            steps == 0 || (slot_class >= slots && selected.len() == steps * slot_class),
            "invariant violated: a head flight's selections differ from its steps and slots"
        );
        let passes = core.batch().passes();
        if std::env::var_os("MAGNITUDE_TRACE_DRAFT").is_some() {
            for (slot, (request, _, proposals)) in requests.iter().enumerate() {
                eprintln!(
                    "draft proposals request={request:?} {:?}",
                    (0..*proposals)
                        .map(|step| selected[step * slot_class + slot])
                        .collect::<Vec<_>>()
                );
            }
        }
        // A head that keeps no history read its requests' accepted target
        // states: the device is done with them, so they return unchanged and
        // its outcomes own no advance.
        let advances = match core.into_state() {
            HeadState::TargetReads { reads, .. } => {
                assert_eq!(reads.states.len(), requests.len(), "invariant violated: a head flight's target reads differ from its requests");
                for ((request, _, _), state) in requests.iter().zip(reads.states) {
                    self.put_target_state(*request, state);
                }
                requests.iter().map(|_| None).collect::<Vec<_>>()
            }
            HeadState::Owned { advances, .. } => advances
                .into_iter()
                .map(|advance| match advance {
                    TentativeAdvance::Accepted(advance) => Some(advance),
                    TentativeAdvance::Successor(_) | TentativeAdvance::Chained(_) => {
                        panic!("invariant violated: a head transaction follows an in-flight advance")
                    }
                })
                .collect::<Vec<_>>(),
        };
        if steps > 0 {
            if let Some(bank) = self.family.expert_bank() {
                for (slot, (request, _, proposals)) in requests.iter().enumerate() {
                    if *proposals > 0 {
                        let drafted: Vec<crate::operation::TokenId> = (0..*proposals)
                            .filter_map(|step| match selected[step * slot_class + slot] {
                                crate::operation::Selected::Token(tok) => Some(tok),
                                _ => None,
                            })
                            .collect();
                        if !drafted.is_empty() {
                            bank.draft_tokens(*request, &drafted);
                        }
                    }
                }
            }
        }
        let mut pending: Vec<PendingOperationOutcome> = requests
            .into_iter()
            .zip(advances)
            .enumerate()
            .map(
                |(slot, ((request, rows, proposals), advance))| PendingOperationOutcome {
                    request,
                    outcome: Outcome::Head {
                        proposals: (0..proposals)
                            .map(|step| selected[step * slot_class + slot])
                            .collect(),
                        confidence: confidence.as_ref().map(|confidence| {
                            (0..proposals)
                                .map(|step| confidence[step * slot_class + slot])
                                .collect()
                        }),
                    },
                    payload: PendingPayload::Head { advance },
                    rows: advance_rows(passes, rows, proposals),
                    committed_rows: rows,
                    kind: WorkKind::Decode,
                    physical_duration: Duration::ZERO,
                    timed: Timed::Untimed,
                },
            )
            .collect();
        // Include the existing selection read and host materialization in
        // completed service; request timing must not omit width-dependent work.
        let duration = started.elapsed();
        for item in &mut pending {
            item.physical_duration = duration;
            item.timed = timed;
        }
        // A request whose drafter proposed verifies its round next: no
        // decode queues behind that launch (`queue::continuations`).
        for item in &pending {
            if matches!(&item.outcome, Outcome::Head { proposals, .. } if !proposals.is_empty()) {
                self.resident_mut(item.request)
                    .expect("invariant violated: a head outcome's request is not resident")
                    .verifying = true;
            }
        }
        self.begin_host_turn(pending.iter().map(|item| item.request));
        Ok((pending, bindings))
    }
}

/// The widest window of a drafter store whose injection can skip its
/// windowed layers: a window narrower than the store's widest history,
/// which keeps reading the rows the narrower windows drop (with every
/// domain equally wide, skipping leaves nothing to inject).
pub(crate) fn skippable_window(store: &StateStore) -> Option<usize> {
    // A domain's reach: its window, or `None` for a history of every row.
    // An indexer's domains are no attention's.
    let reaches = store
        .history_domains()
        .filter(|&domain| !store.is_produced_domain(domain))
        .map(|domain| match store.history_domain_kind(domain) {
            magnitude_state::HistoryDomainKind::Window { rows } => Some(rows),
            _ => None,
        })
        .collect::<Vec<_>>();
    let widest = if reaches.contains(&None) {
        None
    } else {
        reaches.iter().flatten().max().copied()
    };
    reaches
        .into_iter()
        .flatten()
        .filter(|rows| widest.is_none_or(|widest| *rows < widest))
        .max()
}

/// Rows a head transaction advances its state by: the entry rows, and a
/// chained head's speculative rows (block rows append nowhere).
fn advance_rows(passes: HeadPasses, entry: usize, proposals: usize) -> usize {
    match passes {
        HeadPasses::Chained => entry + proposals.saturating_sub(1),
        HeadPasses::Block | HeadPasses::Front => entry,
    }
}
