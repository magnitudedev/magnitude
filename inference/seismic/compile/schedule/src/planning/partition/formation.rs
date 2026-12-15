//! Formation separates verified proposals from loaded physical prices.
//! An unformed domain either requires a concrete driver report or loses
//! strictly even under an optimistic continuation. No synthetic winner.
use super::*;
use crate::planner::formation_floor::{FormationBounds, FormationFloor, FormedCeiling};
use crate::planner::{Decision, PlanObligation};
use std::ops::Range;

pub(super) struct Pending {
    pub alternatives: Range<usize>,
    pub source: DeferredPrice,
}

pub(super) struct Span {
    positions: Vec<usize>,
    elided: Vec<RegionValueId>,
    pending: Vec<Pending>,
}

/// Successful ordinals refer to one verified span in provider order. Driver
/// denials and previously loaded bodies split ranges. Family boundaries do not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormationDomain {
    pub nodes: Vec<usize>,
    pub elided: Vec<RegionValueId>,
    pub alternatives: Vec<Range<usize>>,
}

/// Every completion using any coordinate in this domain has this lower bound.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanExclusion {
    pub domain: FormationDomain,
    pub lower_us: f64,
}

/// Replay against the same admission order, opening, reports and calibration.
/// The ceiling is shared across spans. The proof keeps no recipes or DAGs.
#[derive(Clone, Debug, PartialEq)]
pub struct FormationExclusions {
    pub ceiling_us: f64,
    pub spans: Vec<SpanExclusion>,
}

impl Span {
    fn domain(self, nodes: &[StepOperatorNode]) -> FormationDomain {
        let mut alternatives: Vec<Range<usize>> = Vec::new();
        for part in self.pending {
            match alternatives.last_mut() {
                Some(last) if last.end == part.alternatives.start => {
                    last.end = part.alternatives.end
                }
                _ => alternatives.push(part.alternatives),
            }
        }
        FormationDomain {
            nodes: self.positions.iter().map(|&p| nodes[p].node_idx).collect(),
            elided: self.elided,
            alternatives,
        }
    }

    pub fn take(
        info: &LegalRegionInfo,
        pending: Vec<Pending>,
        cuts: &mut Vec<FrontierCut>,
    ) -> Result<Self, PartitionError> {
        let invalid = || PartitionError::InvalidProposal {
            detail: "deferred alternatives do not match the formation frontier".into(),
        };
        let mut end = 0;
        let mut total = 0usize;
        for part in &pending {
            let range = &part.alternatives;
            if range.is_empty() || range.start < end {
                return Err(invalid());
            }
            match &part.source {
                DeferredPrice::Single(_) if range.len() == 1 => (),
                _ => return Err(invalid()),
            }
            end = range.end;
            total = total.checked_add(range.len()).ok_or_else(invalid)?;
        }
        let cut = cuts
            .iter()
            .position(
                |cut| matches!(cut, FrontierCut::Formation { unformed } if *unformed == total),
            )
            .ok_or_else(invalid)?;
        cuts.remove(cut);
        Ok(Self {
            positions: info.positions.clone(),
            elided: info.elided_values.clone(),
            pending,
        })
    }
}

pub(super) fn incumbent<'a>(
    device: &'a seismic_operand::DevicePhysics,
    resources: &'a ResourceGraph,
    required: u32,
    dag: &DagPlanCandidate,
) -> Option<(FormationBounds<'a>, FormedCeiling<'a>)> {
    let bounds = FormationBounds::new(device, resources, required);
    Some((bounds, bounds.ceiling(dag).ok()?))
}

/// A complete partition covers each position exactly once, including
/// sparse fusions. A region's shares sum to at most its own demand.
pub(super) fn include<'a>(
    shares: &mut [Option<FormationFloor<'a>>],
    positions: &[usize],
    floor: FormationFloor<'a>,
) {
    let share = floor.share(positions.len());
    for &p in positions {
        shares[p] = Some(shares[p].map_or(share, |old| old.union(share)));
    }
}

/// Maximum distinct code-family ordinals requested per span in one formation
/// review pass so `builder` compiles them in parallel across worker threads
/// instead of serializing one ordinal per full partition search.
const FORMATION_REVIEW_BATCH_LIMIT: usize = 16;

fn collect_unresolved_in_pending(part: &Pending, limit: usize, out: &mut Vec<usize>) {
    if out.len() < limit {
        out.push(part.alternatives.start);
    }
}

type Evidence<'a> = (
    FormationBounds<'a>,
    FormedCeiling<'a>,
    Vec<Option<FormationFloor<'a>>>,
);

pub(super) fn request(spans: Vec<Span>, nodes: &[StepOperatorNode]) -> Decision {
    Decision::pending(
        spans
            .into_iter()
            .map(|span| {
                let mut found = Vec::with_capacity(1);
                for part in &span.pending {
                    collect_unresolved_in_pending(part, 1, &mut found);
                    if !found.is_empty() {
                        break;
                    }
                }
                let request = found
                    .into_iter()
                    .next()
                    .expect("pending formation span must contain an unresolved family");
                PlanObligation::PendingFormation {
                    domain: span.domain(nodes),
                    request,
                }
            })
            .collect(),
    )
}

/// Request up to `FORMATION_REVIEW_BATCH_LIMIT` distinct unresolved code
/// families per span when a loaded incumbent already exists but cannot
/// establish a finite ceiling (e.g., missing service rate), so worker threads
/// compile remaining families in parallel instead of 1 per search pass.
pub(super) fn request_batch(spans: Vec<Span>, nodes: &[StepOperatorNode]) -> Decision {
    let mut obligations = Vec::new();
    for span in spans {
        let mut requests = Vec::new();
        for part in &span.pending {
            collect_unresolved_in_pending(part, FORMATION_REVIEW_BATCH_LIMIT, &mut requests);
            if requests.len() >= FORMATION_REVIEW_BATCH_LIMIT {
                break;
            }
        }
        assert!(
            !requests.is_empty(),
            "pending formation span must contain an unresolved family"
        );
        let domain = span.domain(nodes);
        for request in requests {
            obligations.push(PlanObligation::PendingFormation {
                domain: domain.clone(),
                request,
            });
        }
    }
    Decision::pending(obligations)
}

pub(super) fn review(
    spans: Vec<Span>,
    nodes: &[StepOperatorNode],
    (bounds, ceiling, mut shares): Evidence<'_>,
) -> SearchProgress<FormationExclusions> {
    let domains: Vec<Vec<FormationFloor<'_>>> = spans
        .iter()
        .map(|span| {
            span.pending
                .iter()
                .map(|part| {
                    let DeferredPrice::Single(price) = &part.source;
                    let floor = bounds.region(price);
                    include(&mut shares, &span.positions, floor);
                    floor
                })
                .collect()
        })
        .collect();
    let mut obligations = Vec::new();
    let mut excluded = Vec::new();
    for (span, floors) in spans.into_iter().zip(domains) {
        let continuation = shares
            .iter()
            .enumerate()
            .filter_map(|(i, share)| (!span.positions.contains(&i)).then_some(*share).flatten())
            .fold(bounds.zero(), FormationFloor::combine);
        let mut minimum = f64::INFINITY;
        let mut requests = Vec::new();
        for (part, floor) in span.pending.iter().zip(floors) {
            if requests.len() >= FORMATION_REVIEW_BATCH_LIMIT {
                break;
            }
            let combined = continuation.combine(floor);
            if combined.strictly_slower_than(&ceiling) {
                minimum = minimum.min(combined.lower_us());
            } else {
                requests.push(part.alternatives.start);
            }
        }
        let domain = span.domain(nodes);
        if !requests.is_empty() {
            for request in requests {
                obligations.push(PlanObligation::PendingFormation {
                    domain: domain.clone(),
                    request,
                });
            }
        } else {
            assert!(minimum > ceiling.upper_us());
            excluded.push(SpanExclusion {
                domain,
                lower_us: minimum,
            });
        }
    }
    if obligations.is_empty() {
        SearchProgress::Complete(FormationExclusions {
            ceiling_us: ceiling.upper_us(),
            spans: excluded,
        })
    } else {
        SearchProgress::FormationRequired(Decision::pending(obligations))
    }
}
