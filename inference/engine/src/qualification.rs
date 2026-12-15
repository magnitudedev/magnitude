//! Harness-only teacher forcing. A numerical session never exposes its
//! catalog, domain, bindings, device buffers or reusable program handles.
use crate::execution::{LoadAttempt, build};
use crate::options::{DeviceSelection, ExecutionManifest, ResolvedMethod};
use magnitude_artifacts::{InputLayout, Package};
use magnitude_executor::{
    Demand, DomainError, ExecutionPath, ExecutorDomain, Operation, Outcome,
    PhysicalDecision, ProgramFamily, RequestId, ReservedResources, ResumeState, Sampling,
    SelectSpec, Shaping, StateBindings, TokenId, TuningSettings, UnpreparedUnits, WorkKind,
};
use magnitude_family_contracts::PreparedModelInput;
use magnitude_scheduler::owner::{BetweenFlights, MemoryHost, between_flights, relieve};
use serde_json::{Value, json};
use std::{ops::Range, rc::Rc, sync::Arc, time::Instant};

/// What the scheduler's memory step runs on below it: a domain, its memory
/// between steps and the clock then, and no request the step would touch:
/// no wait retries on an availability change, no prefix is retained, no
/// request is preempted or refused, and an unload ends the run.
struct Unrequested<'a, F: ProgramFamily> {
    domain: &'a mut magnitude_executor::ExecutorDomain<F>,
    memory: &'a mut BetweenFlights,
    now: u64,
}

impl<F: ProgramFamily> MemoryHost for Unrequested<'_, F> {
    type Family = F;

    fn domain(&mut self) -> &mut magnitude_executor::ExecutorDomain<F> {
        self.domain
    }

    fn memory(&mut self) -> &mut BetweenFlights {
        self.memory
    }

    fn now(&self) -> u64 {
        self.now
    }

    /// The harness drives each step to its end itself: a resize's wake
    /// needs no waiter, as the next step's boundary advances it.
    fn completion(&self) -> magnitude_executor::CompletionWake {
        magnitude_executor::CompletionWake::new(|| {})
    }

    fn advance_epoch(&mut self) {}

    fn unload(&mut self) {}

    fn evict_owed_prefixes(&mut self) -> bool {
        false
    }

    fn prefix_value(&self) -> Option<f64> {
        None
    }

    /// The run's sequences are its own: none is evicted, so no relief
    /// names one.
    fn evictable(&self) -> std::collections::BTreeSet<RequestId> {
        std::collections::BTreeSet::new()
    }

    fn preempt(
        &mut self,
        sequences: &[RequestId],
    ) -> Result<(), magnitude_scheduler::publication::RequestError> {
        panic!(
            "invariant violated: a relief names the harness's sequences {sequences:?}, none of which is evictable"
        )
    }
}

/// The boundary after a step, as the scheduler's owner runs it after
/// reconciling a flight: its one memory step at `now` on the service clock
/// (memory read, the expert bank's resize advanced and its derived target
/// followed), on the bindings the step returned.
pub fn between_steps<F: ProgramFamily>(
    domain: &mut magnitude_executor::ExecutorDomain<F>,
    memory: &mut BetweenFlights,
    bindings: &mut StateBindings,
    now: u64,
) -> Result<(), String> {
    let mut host = Unrequested {
        domain,
        memory,
        now,
    };
    match between_flights(&mut host, Some(bindings)).map_err(|error| error.to_string())? {
        true => Err("the memory guarantee could not be kept: the model would unload".into()),
        false => Ok(()),
    }
}

/// Run a memory-claiming operation on `domain` through the scheduler's one
/// relief path ([`relieve`]), taking cache alone (the run's sequences are
/// never preempted), and advancing pending background releases at a step
/// boundary until the claim succeeds or fails without relief.
pub fn with_relief<F: ProgramFamily, T>(
    domain: &mut magnitude_executor::ExecutorDomain<F>,
    memory: &mut BetweenFlights,
    bindings: &mut StateBindings,
    now: impl Fn() -> Result<u64, String>,
    mut attempt: impl FnMut(
        &mut magnitude_executor::ExecutorDomain<F>,
        &mut StateBindings,
    ) -> Result<T, DomainError>,
) -> Result<T, String> {
    loop {
        let first = attempt(domain, bindings);
        let at = now()?;
        let mut host = Unrequested {
            domain,
            memory,
            now: at,
        };
        let relieved = relieve(&mut host, bindings, first, false, |host, bindings| {
            Ok(attempt(host.domain(), bindings))
        })
        .map_err(|error| error.to_string())?;
        match relieved.current {
            Ok(value) => return Ok(value),
            Err(DomainError::Capacity(_)) if relieved.pending => {
                between_steps(domain, memory, bindings, at)?;
                std::thread::yield_now();
            }
            Err(error) => return Err(error.to_string()),
        }
    }
}

/// Open `request`'s state (fresh, or resumed from `from`) through
/// [`with_relief`], as the service's owner does (`Service::make_resident`):
/// when valued cache such as the expert bank holds room above its floor,
/// cache relief shrinks it to cover the opening reservation instead of
/// failing with `DomainError::Capacity`.
pub fn open_request_state<F: ProgramFamily>(
    domain: &mut magnitude_executor::ExecutorDomain<F>,
    memory: &mut BetweenFlights,
    bindings: &mut StateBindings,
    request: RequestId,
    from: Option<&ResumeState>,
    rows: u64,
    now: impl Fn() -> Result<u64, String>,
) -> Result<(), String> {
    with_relief(domain, memory, bindings, now, |domain, bindings| {
        let unchained = domain
            .unchained(bindings)
            .expect("no chain is under way between the harness's steps");
        domain
            .open_state(unchained, request, from, rows)
            .map(|_| ())
    })
}

fn elapsed(opened: Instant) -> Result<u64, String> {
    u64::try_from(opened.elapsed().as_nanos()).map_err(|_| "the run outlasts the clock".into())
}

fn forward(request: RequestId, position: usize, tokens: &[TokenId], scoring: bool) -> Operation {
    let verify = scoring && tokens.len() > 1;
    let (kind, demand) = if verify {
        (WorkKind::Verify, Demand::LOGITS | Demand::SELECT)
    } else if scoring {
        (WorkKind::Decode, Demand::LOGITS)
    } else {
        (WorkKind::Prefill, Demand::NONE)
    };
    let select = if verify {
        (position..position + tokens.len())
            .map(|position| SelectSpec {
                sampling: Sampling::Greedy,
                seed: 0,
                position,
                domain: 0,
                mask: None,
                shaping: Shaping::default(),
                history: None,
            })
            .collect()
    } else {
        Vec::new()
    };
    Operation::Forward {
        request,
        position,
        kind,
        tokens: tokens.to_vec(),
        demand,
        select,
        conditioning: None,
        committed: tokens.len(),
        prime: None,
        front: Vec::new(),
        chain: None,
    }
}

/// The ordinary and qualification logits instruments use exactly the same
/// packed teacher forcing, reservations, interruption handling and readback.
/// Requests are fresh, already open and prefetched on the caller's domain.
pub fn score_teacher_forced(
    domain: &mut ExecutorDomain,
    memory: &mut BetweenFlights,
    bindings: &mut Option<StateBindings>,
    opened: Instant,
    lanes: &[(RequestId, &[TokenId], &[Range<usize>])],
    width: usize,
    vocabulary: usize,
    mut write: impl FnMut(usize, usize, &[f32]) -> Result<(), String>,
) -> Result<(), String> {
    if width == 0 {
        return Err("teacher forcing needs a positive verification width".into());
    }
    let prefill = domain.execution_limits().max_prefill_rows;
    let mut positions = vec![0; lanes.len()];
    let mut windows = lanes
        .iter()
        .map(|(_, _, ranges)| *ranges)
        .collect::<Vec<_>>();
    loop {
        let prefilling = windows
            .iter()
            .zip(&positions)
            .any(|(ranges, &pos)| ranges.first().is_some_and(|r| pos < r.start));
        let mut operations = Vec::new();
        let mut advancing = Vec::new();
        let mut budget = prefill;
        for (index, &(request, tokens, _)) in lanes.iter().enumerate() {
            let Some(next) = windows[index].first() else {
                continue;
            };
            let pos = positions[index];
            if next.is_empty() || next.end > tokens.len() || pos >= next.end {
                return Err("invalid teacher-forced scoring position".into());
            }
            let rows = if prefilling {
                let rows = next.start.saturating_sub(pos).min(prefill);
                if rows == 0 || rows > budget || !domain.claims(request) {
                    continue;
                }
                budget -= rows;
                rows
            } else {
                width.min(next.end - pos)
            };
            operations.push(forward(request, pos, &tokens[pos..pos + rows], !prefilling));
            advancing.push(index);
        }
        if operations.is_empty() {
            return if windows.iter().all(|ranges| ranges.is_empty()) {
                Ok(())
            } else {
                Err("no admitted request can advance its scoring window".into())
            };
        }
        if let (true, &[index], None) = (prefilling, advancing.as_slice(), domain.chain_holder()) {
            let (request, tokens, _) = lanes[index];
            let pos = positions[index];
            let rest = &tokens[pos..windows[index][0].start];
            domain.plan_prompt(None, true, true, |chunks| {
                let grouped = InputLayout::new(rest.len(), Vec::new())?.group_chunks(
                    prefill.min(rest.len()),
                    prefill,
                    None,
                    chunks,
                )?;
                Ok::<_, String>(
                    grouped
                        .into_iter()
                        .map(|chunk| forward(request, pos + chunk.start, &rest[chunk], false))
                        .collect(),
                )
            })?;
        }
        let pending = loop {
            let mut owned = bindings.take().expect("no preceding target flight");
            with_relief(
                domain,
                memory,
                &mut owned,
                || elapsed(opened),
                |domain, bindings| domain.provision(bindings, &operations, None),
            )?;
            let ReservedResources::Target(reservation) = domain
                .reserve(&mut owned, &operations)
                .map_err(|e| e.to_string())?
                .into_resources()
            else {
                return Err("teacher forcing requires a target reservation".into());
            };
            let flight = domain
                .submit_target(owned, &operations, reservation)
                .map_err(|e| e.error().to_string())?;
            let (pending, returned) = domain.finish_target(flight).map_err(|e| e.to_string())?;
            *bindings = Some(returned);
            if pending.len() != operations.len() {
                return Err("teacher-forced outcome count differs from submitted forwards".into());
            }
            if !pending
                .iter()
                .any(|p| matches!(p.outcome(), Outcome::Interrupted { .. }))
            {
                break pending;
            }
            for p in pending {
                if !matches!(p.outcome(), Outcome::Interrupted { .. }) {
                    return Err("teacher-forced flight interrupted in part".into());
                }
                domain.abort(p).map_err(|e| e.to_string())?;
            }
        };
        let mut outputs = Vec::new();
        for ((p, operation), &index) in pending.into_iter().zip(&operations).zip(&advancing) {
            if p.request() != operation.request() || p.rows() != operation.row_count() {
                return Err("teacher-forced outcome does not match the submitted request".into());
            }
            let Outcome::Forward { rows, .. } = p.outcome() else {
                return Err("teacher forcing returned a non-forward outcome".into());
            };
            if !prefilling {
                if rows.len() != operation.row_count() {
                    return Err("teacher forcing returned an incomplete set of logits rows".into());
                }
                outputs.push((index, positions[index], p.outcome().clone()));
            }
            let decision = PhysicalDecision::rows(p.rows());
            domain.reconcile(p, decision).map_err(|e| e.to_string())?;
            positions[index] += operation.row_count();
            if positions[index] == windows[index][0].end {
                windows[index] = &windows[index][1..];
            }
        }
        between_steps(
            domain,
            memory,
            bindings.as_mut().expect("completed flight"),
            elapsed(opened)?,
        )?;
        for (index, start, output) in outputs {
            let Outcome::Forward { rows, .. } = output else {
                unreachable!()
            };
            for (offset, row) in rows.iter().enumerate() {
                let values = row
                    .logits
                    .as_ref()
                    .ok_or("missing teacher-forced logits")?
                    .read_to_host()
                    .map_err(|e| e.to_string())?;
                if values.len() != vocabulary {
                    return Err("logits width differs from the vocabulary".into());
                }
                write(index, start + offset, &values)?;
            }
        }
    }
}

fn validate(manifest: &ExecutionManifest) -> Result<(), String> {
    if manifest.kernel_cache.is_some()
        || manifest.tuning_trace.is_some()
        || manifest.tuning != TuningSettings::STANDARD
        || manifest.plan_form.is_some()
        || manifest.release != magnitude_executor::platform::ReleaseRate::of_machine(None)
    {
        return Err("numerical qualification requires an uncached, untuned load".into());
    }
    if manifest.path != ExecutionPath::Native
        || manifest.device_selection != DeviceSelection::Single(manifest.device)
        || manifest.model.method != ResolvedMethod::Plain
        || manifest.model.draft_policy.is_some()
        || manifest.package.draft.is_some()
        || manifest.package.projector.is_some()
        || manifest.model.lookahead
        || manifest.model.record_routes
        || manifest.model.exported_logits_rows == 0
    {
        return Err("numerical qualification requires a plain single-device logits load".into());
    }
    Ok(())
}

struct Session {
    bindings: Option<StateBindings>,
    memory: BetweenFlights,
    opened: Instant,
    prepared_dispatches: u64,
    rows: usize,
    domain: Box<ExecutorDomain>,
}

/// Only logits can leave this load. The private catalog travels with the
/// opened device's ledger reader. A failed batch retires the whole session.
pub struct NumericalLogits {
    session: Option<Session>,
    vocabulary: usize,
    device_name: String,
    plan: Value,
}

impl NumericalLogits {
    pub fn open(manifest: &ExecutionManifest) -> Result<Self, String> {
        validate(manifest)?;
        let vocabulary = usize::try_from(manifest.definition.decoder.active_vocabulary())
            .map_err(|_| "vocabulary exceeds the host domain")?;
        let package =
            Arc::new(Package::open_manifest(&manifest.package).map_err(|e| e.to_string())?);
        let catalog = seismic::testing::discover_for_numerical_qualification(&[])
            .map_err(|e| e.to_string())?;
        // Same unconditional arm as worker::preparation::load_directly.
        // No measurement or preparation job can be started by this API.
        let LoadAttempt::Loaded(built) = build(
            Rc::new(catalog),
            manifest,
            package,
            UnpreparedUnits::ServeDefaults,
            Rc::new(|_| {}),
        )
        .map_err(|e| e.to_string())?
        else {
            unreachable!("unconditional loading has no preparation marker check")
        };
        let prepared_dispatches = built
            .opened_device
            .qualification_dispatch_count()
            .ok_or("numerical load requires an isolated qualification opening")?;
        let plan = built.realized_plan(manifest)?;
        Ok(Self {
            device_name: built.opened_device.info().name().to_owned(),
            plan,
            vocabulary,
            session: Some(Session {
                bindings: Some(built.bindings),
                memory: BetweenFlights::new(),
                opened: Instant::now(),
                prepared_dispatches,
                rows: 0,
                domain: built.domain,
            }),
        })
    }

    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn score(
        &mut self,
        lanes: &[(&[u32], &[Range<usize>])],
        verify_width: usize,
        mut write: impl FnMut(usize, usize, &[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut session = self.session.take().ok_or("retired numerical session")?;
        let limits = session.domain.execution_limits();
        if lanes.is_empty()
            || lanes.len() > limits.conversations.get()
            || verify_width == 0
            || verify_width.checked_mul(lanes.len()).is_none_or(|rows| {
                rows > limits.exported_logits_rows || rows > limits.max_selected_rows
            })
        {
            return Err("numerical batch exceeds the loaded logits contract".into());
        }
        let before = session
            .domain
            .resources()
            .device()
            .qualification_dispatch_count()
            .expect("qualification opening cannot change purpose");
        let first_row = session.rows;
        let mut requests = Vec::with_capacity(lanes.len());
        for &(tokens, ranges) in lanes {
            if ranges.iter().any(|r| r.is_empty() || r.end >= tokens.len())
                || ranges.windows(2).any(|w| w[0].end > w[1].start)
            {
                return Err(
                    "numerical scoring requires disjoint ordered predicting windows".into(),
                );
            }
            let tokens = tokens.iter().copied().map(TokenId).collect::<Vec<_>>();
            let request = RequestId::admitted();
            session
                .domain
                .install_input(request, PreparedModelInput::continuation_only())?;
            open_request_state(
                &mut session.domain,
                &mut session.memory,
                session.bindings.as_mut().expect("no outstanding flight"),
                request,
                None,
                0,
                || elapsed(session.opened),
            )?;
            for prefetch in session.domain.prefetch_prompt(request, 0, &tokens)? {
                prefetch.wait();
            }
            requests.push((request, tokens, ranges));
        }
        let batch = requests
            .iter()
            .map(|(id, tokens, ranges)| (*id, tokens.as_slice(), *ranges))
            .collect::<Vec<_>>();
        score_teacher_forced(
            &mut session.domain,
            &mut session.memory,
            &mut session.bindings,
            session.opened,
            &batch,
            verify_width,
            self.vocabulary,
            |lane, position, logits| {
                write(lane, position, logits)?;
                session.rows = session
                    .rows
                    .checked_add(1)
                    .ok_or("logits row count overflow")?;
                Ok(())
            },
        )?;
        for (request, _, _) in requests {
            session.domain.close(request)?;
        }
        if session.rows > first_row
            && session
                .domain
                .resources()
                .device()
                .qualification_dispatch_count()
                .is_none_or(|after| after <= before)
        {
            return Err("scored rows have no corresponding numerical dispatch".into());
        }
        self.session = Some(session);
        Ok(())
    }

    pub fn finish(self) -> Result<Value, String> {
        let session = self.session.ok_or("retired numerical session")?;
        if session.rows == 0 {
            return Err("no completed numerical logits rows".into());
        }
        let receipt = session
            .domain
            .resources()
            .device()
            .qualification_receipt()
            .ok_or("missing numerical execution receipt")?;
        if receipt.dispatch_count() <= session.prepared_dispatches {
            return Err("numerical receipt contains no execution beyond preparation".into());
        }
        Ok(json!({
            "preparation_dispatches": session.prepared_dispatches,
            "objective": "numerical_qualification",
            "device": self.device_name,
            "plan": self.plan,
            "rows": session.rows,
            "execution": receipt,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numerical_logits_rejects_serving_cache_and_tuning_contracts_before_opening() {
        let mut manifest = crate::options::tests::manifest_with_kernel_cache(None);
        assert!(validate(&manifest).is_err());
        // Resolve the plain logits policy as the harness does. Changing the
        // method alone leaves the serving fixture's adaptive draft policy.
        manifest.model = crate::options::ModelPolicy {
            method: crate::options::ModelMethod::Plain,
            lookahead: false,
            exported_logits_rows: magnitude_executor::EVALUATION_PREFILL_ROWS,
            ..Default::default()
        }
        .resolve(&manifest.definition)
        .unwrap();
        validate(&manifest).unwrap();
        let attempts: &[fn(&mut ExecutionManifest)] = &[
            |m| m.kernel_cache = Some("cache".into()),
            |m| m.tuning_trace = Some("trace".into()),
            |m| m.tuning.fresh = true,
            |m| m.tuning.budget = std::time::Duration::ZERO,
            |m| m.device_selection = DeviceSelection::AutoMesh { backend: None },
            |m| m.model.draft_policy = Some(crate::options::DraftPolicy::Adaptive),
            |m| m.model.record_routes = true,
            |m| m.model.lookahead = true,
            |m| m.model.exported_logits_rows = 0,
        ];
        for change in attempts {
            let mut invalid = manifest.clone();
            change(&mut invalid);
            assert!(validate(&invalid).is_err());
        }
    }

    #[test]
    fn numerical_logits_verify_commits_each_requested_row() {
        let id = RequestId::admitted();
        let tokens = [TokenId(3), TokenId(7)];
        let prompt = forward(id, 0, &tokens, false);
        assert_eq!(prompt.demand(), Demand::NONE);
        let decode = forward(id, 2, &tokens[..1], true);
        assert_eq!(decode.demand(), Demand::LOGITS);
        let verify = forward(id, 3, &tokens, true);
        assert_eq!(verify.demand(), Demand::LOGITS | Demand::SELECT);
        assert_eq!(verify.committed_rows(), 2);
        assert_eq!(verify.selected_rows(), 2);
    }
}
