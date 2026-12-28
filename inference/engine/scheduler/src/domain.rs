//! Logical operation grouping for one native physical executor domain.
//!
//! The physical domain owns programs, resident state, in-flight advances and
//! reconciliation. This module only keeps compatible operations together and
//! identifies the lane the service must submit next.

use magnitude_executor::{
    Completion, CompletionWake, DomainError, DomainRequirements, HeadFlight, NativeFamily, Operation,
    PendingOperationOutcome, PrimingCompletionFlight, TargetContinuation, ProgramFamily, ReservedResources, StateBindings, SubmitFailure,
    TargetFlight, VisionFlight,
};
pub use magnitude_executor::{ExecutorDomain, ResumeState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainLane {
    Target,
    Head,
    Encoder,
}

impl DomainLane {
    fn for_operation(operation: &Operation) -> Self {
        match operation {
            Operation::Forward { .. } => Self::Target,
            Operation::Head { .. } => Self::Head,
            Operation::Encode { .. } => Self::Encoder,
        }
    }
}

pub struct OperationGroup {
    lane: DomainLane,
    operations: Vec<Operation>,
}

impl OperationGroup {
    pub fn lane(&self) -> DomainLane {
        self.lane
    }
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    pub fn into_operations(self) -> Vec<Operation> {
        self.operations
    }

    /// Keep a capacity-limited launch's last request for a later physical
    /// launch without changing its logical round or operation order.
    pub fn split_last(mut self) -> Result<(Self, Self), Self> {
        if self.operations.len() < 2 {
            return Err(self);
        }
        let last = self
            .operations
            .pop()
            .expect("group has at least two operations");
        let tail = Self {
            lane: self.lane,
            operations: vec![last],
        };
        Ok((self, tail))
    }
}

/// Preserve input order while coalescing adjacent operations that may share
/// a launch (`ExecutorDomain::shares_launch`, which every reservation holds
/// the group to); another operation starts a new group, so dependencies
/// never leap across an intervening lane.
pub fn group<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    operations: Vec<Operation>,
) -> Vec<OperationGroup> {
    let mut groups: Vec<OperationGroup> = Vec::new();
    for operation in operations {
        match groups.last_mut().filter(|group| domain.shares_launch(&group.operations, &operation)) {
            Some(existing) => existing.operations.push(operation),
            None => groups.push(OperationGroup {
                lane: DomainLane::for_operation(&operation),
                operations: vec![operation],
            }),
        }
    }
    groups
}

pub enum DomainFlight<F: ProgramFamily = NativeFamily> {
    Target(TargetFlight<F>),
    Head(HeadFlight<F>),
    Vision(VisionFlight<F>),
    Priming(PrimingCompletionFlight<F>),
}

impl<F: ProgramFamily> DomainFlight<F> {
    pub fn completion(&mut self) -> &mut dyn Completion {
        match self {
            Self::Target(flight) => flight.completion(),
            Self::Head(flight) => flight.completion(),
            Self::Vision(flight) => flight.completion(),
            Self::Priming(flight) => flight.completion(),
        }
    }
}

/// A finished flight's outcomes, still owning their physical transactions.
pub enum FlightOutcomes {
    Target(Vec<PendingOperationOutcome>),
    Head(Vec<PendingOperationOutcome>),
    Vision(PendingOperationOutcome),
    Priming(magnitude_executor::RequestId),
}

/// Reserve and submit one group. Submission moves the bindings into the
/// flight and registers `wake` with its completion; a refusal returns them.
pub fn submit_group<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    bindings: StateBindings,
    group: &OperationGroup,
    max_group_places: Option<usize>,
    wake: CompletionWake,
) -> Result<DomainFlight<F>, SubmitFailure> {
    let mut flight = submit(domain, bindings, group, max_group_places)?;
    flight.completion().notify(wake);
    Ok(flight)
}

fn submit<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    mut bindings: StateBindings,
    group: &OperationGroup,
    max_group_places: Option<usize>,
) -> Result<DomainFlight<F>, SubmitFailure> {
    let operations = group.operations.as_slice();
    let reserve_started = (group.lane == DomainLane::Head
        && std::env::var_os("MAGNITUDE_TRACE_FLIGHTS").is_some())
    .then(std::time::Instant::now);
    let resources = match domain.reserve_capped(&mut bindings, operations, max_group_places) {
        Ok(reservation) => reservation.into_resources(),
        Err(error) => return Err(SubmitFailure::Refused(error, bindings)),
    };
    if let Some(started) = reserve_started {
        eprintln!(
            "flight head reserve_ms={:.3}",
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
    let submitted = match (group.lane, resources) {
        (DomainLane::Target, ReservedResources::Target(reservation)) => domain
            .submit_target(bindings, operations, reservation)
            .map(DomainFlight::Target),
        (DomainLane::Head, ReservedResources::Head(graph_workspace, graph_output, advances)) => {
            domain
                .submit_head(bindings, operations, graph_workspace, graph_output, advances)
                .map(DomainFlight::Head)
        }
        (DomainLane::Encoder, ReservedResources::Vision(workspace, output)) => {
            let [operation @ Operation::Encode { .. }] = operations else {
                return Err(SubmitFailure::Refused(
                    DomainError::Input("vision group must contain one encode operation".into()),
                    bindings,
                ));
            };
            domain
                .submit_vision(bindings, operation, workspace, output)
                .map(DomainFlight::Vision)
        }
        _ => {
            return Err(SubmitFailure::Refused(
                DomainError::Invariant(magnitude_executor::InvariantError {
                    context: "reserved domain submission",
                    detail: "reserved resource lane differs from operation group".into(),
                }),
                bindings,
            ));
        }
    };
    submitted.map_err(|failure| match failure {
        SubmitFailure::Refused(DomainError::Capacity(capacity), bindings)
            if !matches!(
                capacity.resource,
                magnitude_executor::ResourceKind::DeviceMemory
                    | magnitude_executor::ResourceKind::HostStaging
            ) =>
        {
            SubmitFailure::Refused(
                DomainError::Invariant(magnitude_executor::InvariantError {
                    context: "reserved domain submission",
                    detail: format!("reserved capacity became unavailable: {capacity}"),
                }),
                bindings,
            )
        }
        other => other,
    })
}

/// Finish a completed flight: its outcomes, and the bindings it held. A
/// target flight that is the prompt chunk `closing` its request's prompt
/// publishes its result before its drafter entry finishes.
pub fn finish<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    flight: DomainFlight<F>,
    closing: bool,
) -> Result<(FlightOutcomes, TargetContinuation<F>), DomainError> {
    match flight {
        DomainFlight::Target(flight) => {
            domain.finish_target_for_publication(flight, closing)
                .map(|(outcomes, continuation)| (FlightOutcomes::Target(outcomes), continuation))
        }
        DomainFlight::Head(flight) => domain
            .finish_head(flight)
            .map(|(outcomes, bindings)| (FlightOutcomes::Head(outcomes), TargetContinuation::Ready(bindings))),
        DomainFlight::Vision(flight) => domain
            .finish_vision(flight)
            .map(|(outcome, bindings)| (FlightOutcomes::Vision(outcome), TargetContinuation::Ready(bindings))),
        DomainFlight::Priming(flight) => domain
            .finish_priming(flight)
            .map(|(request, bindings)| (FlightOutcomes::Priming(request), TargetContinuation::Ready(bindings))),
    }
}

pub fn requirements<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    group: &OperationGroup,
) -> Result<DomainRequirements, DomainError> {
    domain.requirements(&group.operations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_executor::{Demand, RequestId, TokenId, WorkKind};

    #[test]
    fn capacity_split_preserves_request_order_and_lane() {
        let operation = |id| Operation::Forward {
            request: RequestId(id),
            kind: WorkKind::Decode,
            tokens: vec![TokenId(1)],
            position: 0,
            conditioning: None,
            demand: Demand::NONE,
            select: Vec::new(),
            committed: 1,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let group = OperationGroup {
            lane: DomainLane::Target,
            operations: vec![operation(1), operation(2), operation(3)],
        };
        let (leading, trailing) = group.split_last().ok().unwrap();
        assert_eq!(leading.lane(), DomainLane::Target);
        assert_eq!(trailing.lane(), DomainLane::Target);
        assert_eq!(
            leading
                .operations()
                .iter()
                .map(Operation::request)
                .collect::<Vec<_>>(),
            vec![RequestId(1), RequestId(2)]
        );
        assert_eq!(
            trailing
                .operations()
                .iter()
                .map(Operation::request)
                .collect::<Vec<_>>(),
            vec![RequestId(3)]
        );
        assert!(trailing.split_last().is_err());
    }

    #[test]
    fn group_splits_banked_dspark_head_launches_into_admitted_slot_batches() {
        use magnitude_executor::{
            DraftForm, FeatureRows, HeadPhase, ResourceLimits, Sampling, SelectSpec, Shaping,
            fixtures,
        };
        let limits = ResourceLimits {
            max_launch_rows: 32,
            max_prefill_rows: 32,
            max_launch_slots: 8,
            max_selected_rows: 16,
            max_drafting_slots: 8,
            ..fixtures::limits(32, 1, false)
        };
        let (domain, _bindings) = fixtures::banked_dspark_fixture(limits, 5);
        assert!(domain.draft_has_bank());
        let select = SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position: 0,
            domain: 0,
            mask: None,
            shaping: Shaping::default(),
            history: None,
        };
        let head = |id: u64| Operation::Head {
            request: RequestId(id),
            phase: HeadPhase::Generation,
            tokens: vec![TokenId(1)],
            conditioning: FeatureRows::new(vec![0u8; 4].into(), 1).unwrap().into(),
            position: 1,
            proposals: vec![select.clone(); 5],
            form: DraftForm::Block,
        };

        // 3 concurrent requests split cleanly into [2, 1].
        let groups_3 = group(&domain, vec![head(1), head(2), head(3)]);
        let sizes_3: Vec<usize> = groups_3.iter().map(|g| g.operations().len()).collect();
        assert_eq!(sizes_3, vec![2, 1]);

        // 4 concurrent requests split cleanly into [2, 2], preserving full 5-proposal drafting.
        let groups_4 = group(&domain, vec![head(1), head(2), head(3), head(4)]);
        let sizes_4: Vec<usize> = groups_4.iter().map(|g| g.operations().len()).collect();
        assert_eq!(sizes_4, vec![2, 2]);

        for g in groups_3.iter().chain(&groups_4) {
            assert_eq!(g.lane(), DomainLane::Head);
            let ops = g.operations();
            for i in 0..ops.len() {
                assert!(
                    domain.shares_launch(&ops[..i], &ops[i]),
                    "every grouped launch must satisfy ExecutorDomain::shares_launch"
                );
            }
        }
    }
}
