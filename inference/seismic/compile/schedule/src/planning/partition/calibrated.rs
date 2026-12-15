//! A calibrated frontier retains a witness of every dominated prefix.
//! Weak dominance proves a minimum, never its uniqueness. Replaying the
//! retained deviations after the terminal fold recovers even a saving
//! hidden by a later bottleneck or rounded away by a common suffix.
use super::*;
use crate::planner::{
    DecisionFold, DeviceServiceLoad, MaterializationScope, PlanCoordinate, TransferBytes,
};

/// A branch shares its input prefix. A priced continuation uses exact
/// twins only. A diagnostic also retains every admission with the same
/// service obligations, along with its own ordered launch annotations.
#[derive(Default, Debug)]
pub(super) struct Branches<'a> {
    pub(super) projection: Option<Box<extension::Projection>>,
    twins: Option<Arc<[usize]>>,
    deviations: Vec<Rc<PrefixLink<'a>>>,
    has_envelope_deviation: bool,
    paths: std::cell::OnceCell<crate::planner::Paths>,
}

impl<'a> Branches<'a> {
    pub(super) fn deviations(&self) -> &[Rc<PrefixLink<'a>>] {
        &self.deviations
    }

    pub(super) fn twins(&self) -> Option<&[usize]> {
        self.twins.as_deref()
    }
}

/// Per-prefix pricing classification replacing the former global
/// `calibrated::eligible` kill-switch. A guarded/cache-reuse or unresolved
/// launch on one prefix never disables exact dominance pruning on sibling
/// prefixes or other cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkEnvelopeClass {
    /// Zero missing/envelope flags and all launches resolved.
    Point { varies: bool },
    /// Only work-envelope flags (`GUARDED_WORK` or `CACHE_REUSE`), all launches resolved.
    Envelope {
        flags: crate::planner::MissingServiceRates,
    },
    /// Other missing service rates or unresolved formation/matrix identity on any launch.
    Unpriced {
        missing: crate::planner::MissingServiceRates,
        has_unresolved: bool,
    },
}

impl WorkEnvelopeClass {
    pub(super) fn classify(
        state: &PrefixSearchState<'_>,
        decision: &DecisionFold<'_>,
    ) -> Self {
        let missing = state.cost.service_load.missing;
        let has_unresolved = state
            .dag
            .nodes
            .iter()
            .any(|node| decision.unresolved(node) != (false, false));
        if has_unresolved {
            Self::Unpriced {
                missing,
                has_unresolved: true,
            }
        } else if missing.is_empty() {
            Self::Point {
                varies: state.cost.service_load.varies,
            }
        } else if state.dag.has_sound_work_envelope(missing) {
            Self::Envelope { flags: missing }
        } else {
            Self::Unpriced {
                missing,
                has_unresolved: false,
            }
        }
    }
}

/// Check whether cumulative byte counters across all proposals and external
/// wires can never saturate `u64::MAX` (which would introduce
/// `MissingServiceRates::TRANSFER` under a suffix). Never rejects work
/// envelopes or unresolved launches.
pub(super) fn traffic_overflow_free(
    arena: &SlotArena<AlternativeId, RegionPrice>,
    pricing: &mut PrefixPricing<'_>,
) -> bool {
    let mut bound = 0u128;
    for w in pricing.dag_index.wires.values() {
        bound += (w.consumer_positions.len() as u128 + 1) * u128::from(w.producer_port.byte_size);
    }
    for (_, p) in arena.iter() {
        bound += u128::from(p.internal_global_bytes);
        for node in &p.launches {
            let Ok(cost) = pricing.prices.launch(node) else {
                return false;
            };
            let load = cost.service_load;
            bound += u128::from(load.dram_bytes)
                + u128::from(load.l2_bytes)
                + u128::from(load.working_set_bytes)
                + u128::from(load.unresolved_repeat_bytes);
        }
        for e in &p.internal_edges {
            bound += u128::from(e.traffic.global) + u128::from(e.traffic.l2);
        }
    }
    bound <= u128::from(u64::MAX)
}

struct StateResponse {
    class: WorkEnvelopeClass,
    /// Sound `[lower_dag_cost, upper_dag_cost]` with full `DagCriticalPathCost`
    /// and `PrefixJacksonState::Priced`, computed for `Point { varies: true }`
    /// and `Envelope { flags }`.
    endpoints: Option<[DagCriticalPathCost; 2]>,
}

/// Fast/lower and slow/upper bound each monotone service, publication and queue
/// release throughout the measured response and work-envelope ranges. Comparing
/// at matching samples misses interior crossings when a bottleneck changes.
/// Unless both computations are identical, require separation of their ranges.
pub(super) struct Responses {
    states: Vec<StateResponse>,
    diagnostic: bool,
    traffic_overflow_free: bool,
}

/// Exact dominance verdict returned by [`Responses::dominates_state`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DominanceOutcome {
    NotDominated,
    /// Componentwise or identical-response dominance (retained in `branches`
    /// for exact twin factorization / replay).
    Componentwise,
    /// Strict backward `D[i, j]` separation (`wall(A·S) < wall(B·S)`): `B`
    /// can never tie `A` on any continuation.
    DiffBoundsStrict,
    /// Weak backward `D[i, j]` dominance (`wall(A·S) <= wall(B·S)`): preserves
    /// the exact minimum wall time while recording `PlanObligation::SearchCoverage`
    /// rather than exponentially unfolding tied non-interchangeable deviations.
    DiffBoundsWeak,
}

impl DominanceOutcome {
    #[inline]
    pub(super) const fn is_dominated(self) -> bool {
        !matches!(self, Self::NotDominated)
    }

    #[inline]
    pub(super) const fn is_diff_bounds(self) -> bool {
        matches!(self, Self::DiffBoundsStrict | Self::DiffBoundsWeak)
    }
}

impl Responses {
    pub(super) fn new(
        states: &[PrefixSearchState<'_>],
        prices: &LaunchPrices<'_>,
        device: &seismic_operand::DevicePhysics,
        resources: &ResourceGraph,
        decision: &DecisionFold<'_>,
        diagnostic: bool,
        traffic_overflow_free: bool,
    ) -> Self {
        if diagnostic {
            return Self {
                states: Vec::new(),
                diagnostic: true,
                traffic_overflow_free,
            };
        }
        let entries = states
            .iter()
            .map(|s| {
                let class = WorkEnvelopeClass::classify(s, decision);
                let endpoints = match class {
                    WorkEnvelopeClass::Point { varies: true } => prices.endpoints(&s.dag),
                    WorkEnvelopeClass::Envelope { flags } => {
                        Self::envelope_endpoints(&s.dag, flags, prices, device, resources)
                    }
                    WorkEnvelopeClass::Point { varies: false }
                    | WorkEnvelopeClass::Unpriced { .. } => None,
                };
                StateResponse { class, endpoints }
            })
            .collect();
        Self {
            states: entries,
            diagnostic: false,
            traffic_overflow_free,
        }
    }

    /// Sound `[lower_dag_cost, upper_dag_cost]` for a work-envelope prefix
    /// (`GUARDED_WORK` or `CACHE_REUSE`), mirroring `planner/cache.rs`'s
    /// guarded-response and drop-replay endpoints with full `DagCriticalPathCost`
    /// and `PrefixJacksonState::Priced`.
    pub(super) fn envelope_endpoints(
        dag: &DagPlanCandidate,
        flags: crate::planner::MissingServiceRates,
        prices: &LaunchPrices<'_>,
        device: &seismic_operand::DevicePhysics,
        resources: &ResourceGraph,
    ) -> Option<[DagCriticalPathCost; 2]> {
        if !dag.has_sound_work_envelope(flags) {
            return None;
        }
        let (lower, upper) = dag.work_envelope_dags(device, resources)?;
        let [low, _] = prices.endpoints(&lower)?;
        let [_, high] = prices.endpoints(&upper)?;
        let lo_us = low.predicted_us().ok()?;
        let hi_us = high.predicted_us().ok()?;
        (lo_us >= 0.0 && lo_us <= hi_us && hi_us.is_finite()).then_some([low, high])
    }

    fn bounds<'s>(
        &'s self,
        i: usize,
        state: &'s PrefixSearchState<'_>,
    ) -> Option<[&'s DagCriticalPathCost; 2]> {
        match self.states[i].class {
            WorkEnvelopeClass::Point { varies: false } => {
                state.cost.predicted_us().ok()?;
                Some([&state.cost, &state.cost])
            }
            WorkEnvelopeClass::Point { varies: true } | WorkEnvelopeClass::Envelope { .. } => {
                let [low, high] = self.states[i].endpoints.as_ref()?;
                Some([low, high])
            }
            WorkEnvelopeClass::Unpriced { .. } => None,
        }
    }

    fn metrics<'s>(
        &'s self,
        i: usize,
        state: &'s PrefixSearchState<'_>,
    ) -> Option<[&'s DagCriticalPathCost; 3]> {
        match self.states[i].class {
            WorkEnvelopeClass::Point { varies: false } => {
                let cost = &state.cost;
                cost.predicted_us().ok()?;
                Some([cost; 3])
            }
            WorkEnvelopeClass::Point { varies: true } => {
                let cost = &state.cost;
                cost.predicted_us().ok()?;
                let [fast, slow] = self.states[i].endpoints.as_ref()?;
                Some([cost, fast, slow])
            }
            WorkEnvelopeClass::Envelope { .. } => {
                let [low, high] = self.states[i].endpoints.as_ref()?;
                Some([&state.cost, low, high])
            }
            WorkEnvelopeClass::Unpriced { .. } => None,
        }
    }

    fn bytes_covered(&self, a: &PrefixSearchState<'_>, b: &PrefixSearchState<'_>) -> bool {
        self.traffic_overflow_free
            || (a.cost.service_load.dram_bytes <= b.cost.service_load.dram_bytes
                && a.cost.service_load.l2_bytes <= b.cost.service_load.l2_bytes
                && a.cost.service_load.working_set_bytes <= b.cost.service_load.working_set_bytes
                && a.cost.service_load.unresolved_repeat_bytes
                    <= b.cost.service_load.unresolved_repeat_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dominates_state(
        &self,
        i: usize,
        j: usize,
        a: &PrefixSearchState<'_>,
        b: &PrefixSearchState<'_>,
        diff_bounds: Option<(&crate::planning::search::backward_bounds::BackwardBounds, usize, &LaunchPrices<'_>)>,
        hidden_services: Option<&ServiceVisibility>,
    ) -> DominanceOutcome {
        // Nonuniform shape predicates, loaded resource revisions, coupled
        // opening/staging states, and response-regime / PortIncidenceSufficientState
        // invariants must match before any dominance comparison (unified
        // `UnifiedCutInterface` separator).
        if !a.queries.shape_predicate.same_class(&b.queries.shape_predicate)
            || !a.queries.loaded_revisions_compatible(&b.queries)
            || a.queries.coupling != b.queries.coupling
            || !a
                .queries
                .response_regime
                .compatible_for_dominance(&b.queries.response_regime)
            || !self.bytes_covered(a, b)
        {
            return DominanceOutcome::NotDominated;
        }
        // On diagnostic searches (every complete path is unpriced), the
        // numeric comparison retains the full evidence language. Do not
        // collapse non-identical work-envelope paths without separation.
        if self.diagnostic {
            let ok = a.cost.service_load.missing == b.cost.service_load.missing
                && (!a.cost.service_load.missing.has_work_envelope()
                    || Self::identical_response(a, b))
                && dominates(a, b, true, hidden_services);
            return if ok {
                DominanceOutcome::Componentwise
            } else {
                DominanceOutcome::NotDominated
            };
        }
        let (class_a, class_b) = (self.states[i].class, self.states[j].class);
        match (class_a, class_b) {
            (WorkEnvelopeClass::Unpriced { .. }, _) | (_, WorkEnvelopeClass::Unpriced { .. }) => {
                DominanceOutcome::NotDominated
            }
            (
                WorkEnvelopeClass::Point { varies: false },
                WorkEnvelopeClass::Point { varies: false },
            ) => {
                if dominates(a, b, true, hidden_services) {
                    return DominanceOutcome::Componentwise;
                }
                if let Some((bounds, cut, prices)) = diff_bounds {
                    if bounds.dominates_state(
                        cut,
                        a,
                        b,
                        &a.cost,
                        &b.cost,
                        crate::planning::search::backward_bounds::DominanceMode::Point {
                            require_strict: true,
                        },
                        prices,
                    ) {
                        return DominanceOutcome::DiffBoundsStrict;
                    }
                    if bounds.dominates_state(
                        cut,
                        a,
                        b,
                        &a.cost,
                        &b.cost,
                        crate::planning::search::backward_bounds::DominanceMode::Point {
                            require_strict: false,
                        },
                        prices,
                    ) {
                        return DominanceOutcome::DiffBoundsWeak;
                    }
                }
                DominanceOutcome::NotDominated
            }
            (
                WorkEnvelopeClass::Point { .. } | WorkEnvelopeClass::Envelope { .. },
                WorkEnvelopeClass::Point { .. } | WorkEnvelopeClass::Envelope { .. },
            ) => {
                if a.cost.service_load.extrapolated_working_set
                    != b.cost.service_load.extrapolated_working_set
                {
                    return DominanceOutcome::NotDominated;
                }
                let (Some([_, upper_a]), Some([lower_b, _])) =
                    (self.bounds(i, a), self.bounds(j, b))
                else {
                    return DominanceOutcome::NotDominated;
                };
                let tie_breakers_ok = a.materialized_bytes <= b.materialized_bytes
                    && a.total_launch_count <= b.total_launch_count;
                if tie_breakers_ok
                    && ((class_a == class_b
                        && (Self::identical_response(a, b)
                            || Self::shared_prefix_tail_dominates(a, b, upper_a, lower_b)))
                        || Self::separated(upper_a, lower_b, &a.live_producers, &b.live_producers))
                {
                    return DominanceOutcome::Componentwise;
                }
                if let Some((bounds, cut, prices)) = diff_bounds {
                    if bounds.dominates_state(
                        cut,
                        a,
                        b,
                        upper_a,
                        lower_b,
                        crate::planning::search::backward_bounds::DominanceMode::WorldSeparated,
                        prices,
                    ) {
                        return DominanceOutcome::DiffBoundsStrict;
                    }
                }
                DominanceOutcome::NotDominated
            }
        }
    }

    fn identical_response(a: &PrefixSearchState<'_>, b: &PrefixSearchState<'_>) -> bool {
        a.dag.edges == b.dag.edges
            && a.dag.exchanges == b.dag.exchanges
            && a.dag.nodes.len() == b.dag.nodes.len()
            && a.dag.nodes.iter().zip(&b.dag.nodes).all(|(x, y)| {
                x.launch == y.launch && x.residency == y.residency
            })
            && a.live_producers.iter().zip(&b.live_producers).all(|(x, y)| x.sinks == y.sinks)
    }

    /// When `a` and `b` share the exact same parent prefix (both `None` or
    /// `Rc::ptr_eq`), have identical DAG structure and live sinks, and every
    /// appended launch `k` in `a` dominates launch `k` in `b` pointwise across
    /// every shared physical world `ω` (including shared single-launch dispatch
    /// latency `a ∈ [a_min, a_max]` where `T(a) = max(C, D + a)` is dominated
    /// across the whole interval iff dominated at both endpoints `{a_min, a_max}`),
    /// then `a(ω) <= b(ω)` pointwise for every completion (zero interior crossings).
    fn shared_prefix_tail_dominates(
        a: &PrefixSearchState<'_>,
        b: &PrefixSearchState<'_>,
        upper_a: &DagCriticalPathCost,
        lower_b: &DagCriticalPathCost,
    ) -> bool {
        let same_parent = match (&a.parent, &b.parent) {
            (None, None) => true,
            (Some(x), Some(y)) => Rc::ptr_eq(x, y),
            _ => false,
        };
        if !same_parent
            || a.region_launch_ranges != b.region_launch_ranges
            || a.dag.nodes.len() != b.dag.nodes.len()
            || a.dag.edges != b.dag.edges
            || a.dag.exchanges != b.dag.exchanges
            || a.materialized_bytes > b.materialized_bytes
            || a.total_launch_count > b.total_launch_count
            || a.live_producers.len() != b.live_producers.len()
            || a.live_producers
                .iter()
                .zip(&b.live_producers)
                .any(|(x, y)| x.sinks != y.sinks)
        {
            return false;
        }
        let Some(&(start, end)) = a.region_launch_ranges.last() else {
            return false;
        };
        if end != a.dag.nodes.len() || start >= end {
            return false;
        }
        if !a.dag.nodes[..start]
            .iter()
            .zip(&b.dag.nodes[..start])
            .all(|(x, y)| x.launch == y.launch && x.residency == y.residency)
        {
            return false;
        }
        (start..end).all(|k| {
            let x = &upper_a.node_costs[k];
            let y = &lower_b.node_costs[k];
            if !x.service_load.missing.is_empty()
                || !y.service_load.missing.is_empty()
                || x.service_load.extrapolated_working_set
                    != y.service_load.extrapolated_working_set
                || x.service_load.unresolved_inclusive_memory
                    != y.service_load.unresolved_inclusive_memory
                || (x.service_load.serialize_workgroup && !y.service_load.serialize_workgroup)
                || !x.service_load.no_more_than_or_hidden_by(y.service_load, 0.)
            {
                return false;
            }
            if !x.service_load.varies && !y.service_load.varies {
                return x.predicted_critical_path_us <= y.predicted_critical_path_us;
            }
            // Same-world single-launch hinge dominance: for `T(a) = max(C, D + a)`
            // over `a ∈ [a_min, a_max]`, `T_x^slow(a) <= T_y^fast(a)` for all
            // `a ∈ [a_min, a_max]` iff it holds at both endpoints `a_min` and `a_max`.
            if a.dag.nodes[k].launch.launch_count == 1
                && b.dag.nodes[k].launch.launch_count == 1
                && x.service_load.amortized_launch == y.service_load.amortized_launch
            {
                let a_min = y.launch_us;
                let a_max = x.launch_us;
                if !(a_min.is_finite() && a_max.is_finite() && a_min <= a_max) {
                    return false;
                }
                let c_x = x.barrier_us + x.inclusive_window_us;
                let d_x = x.barrier_us + x.incremental_path_us;
                let c_y = y.barrier_us + y.inclusive_window_us;
                let d_y = y.barrier_us + y.incremental_path_us;
                c_x.max(d_x + a_min) <= c_y.max(d_y + a_min)
                    && c_x.max(d_x + a_max) <= c_y.max(d_y + a_max)
            } else {
                x.predicted_critical_path_us <= y.predicted_critical_path_us
            }
        })
    }

    pub(super) fn separated(
        upper: &DagCriticalPathCost,
        lower: &DagCriticalPathCost,
        a: &[LiveProducer],
        b: &[LiveProducer],
    ) -> bool {
        if !(upper.critical_path_us <= lower.critical_path_us
            && upper.total_work_us <= lower.total_work_us
            && (!upper.service_load.serialize_workgroup || lower.service_load.serialize_workgroup)
            && upper.service_load.no_more_than_or_hidden_by(lower.service_load, 0.)
            && a.iter().zip(b).all(|(x, y)| x.readiness_us(upper) <= y.readiness_us(lower)))
        {
            return false;
        }
        let a_sinks: Vec<Vec<usize>> = a.iter().map(|p| p.sinks.clone()).collect();
        let b_sinks: Vec<Vec<usize>> = b.iter().map(|p| p.sinks.clone()).collect();
        upper.prefix_covered_by(lower, &a_sinks, &b_sinks)
    }

    fn interchangeable(&self, i: usize, j: usize, states: &[PrefixSearchState<'_>]) -> bool {
        if self.states[i].class != self.states[j].class {
            return false;
        }
        let (a, b) = (&states[i], &states[j]);
        let (Some(left), Some(right)) = (self.metrics(i, a), self.metrics(j, b)) else {
            return false;
        };
        let same_parent = match (&a.parent, &b.parent) {
            (None, None) => true,
            (Some(x), Some(y)) => Rc::ptr_eq(x, y),
            _ => false,
        };
        let (start, end) = *a.region_launch_ranges.last().unwrap();
        let needs_identity = !matches!(self.states[i].class, WorkEnvelopeClass::Point { varies: false });
        same_parent
            && a.queries.shape_predicate.same_class(&b.queries.shape_predicate)
            && a.queries.loaded_revisions_compatible(&b.queries)
            && a.queries.coupling == b.queries.coupling
            && std::ptr::eq(
                a.regions.last().unwrap().info,
                b.regions.last().unwrap().info,
            )
            && a.region_launch_ranges.last() == b.region_launch_ranges.last()
            && a.dag.edges == b.dag.edges
            && a.dag.exchanges == b.dag.exchanges
            && a.dag.nodes[start..end].iter().zip(&b.dag.nodes[start..end])
                .all(|(x, y)| x.residency == y.residency)
            && (!needs_identity || Self::identical_response(a, b))
            && a.materialized_bytes == b.materialized_bytes
            && a.total_launch_count == b.total_launch_count
            && left.into_iter().zip(right).all(|(l, r)| {
                l.node_costs[start..end]
                    .iter()
                    .zip(&r.node_costs[start..end])
                    .all(|(x, y)| {
                        x.service_load == y.service_load
                            && x.predicted_critical_path_us == y.predicted_critical_path_us
                    })
            })
    }

    pub(super) fn collect<'a>(
        &self,
        representative: usize,
        removed: &[usize],
        states: &[PrefixSearchState<'a>],
    ) -> Branches<'a> {
        let mut classes = vec![(representative, Vec::new())];
        let mut groups = HashMap::new();
        let mut has_envelope_deviation = false;
        for &i in removed {
            if !self.diagnostic
                && matches!(self.states[i].class, WorkEnvelopeClass::Envelope { .. })
            {
                has_envelope_deviation = true;
            }
            if self.diagnostic
                || matches!(self.states[i].class, WorkEnvelopeClass::Unpriced { .. })
            {
                // Only the full language of admissions can be reported.
                // Share the parent once across all its covered choices.
                let key = |i: usize| states[i].parent.as_ref().map(Rc::as_ptr);
                if key(i) == key(representative) {
                    classes[0].1.push(i);
                } else if let Some(&index) = groups.get(&key(i)) {
                    let index: usize = index;
                    classes[index].1.push(i);
                } else {
                    groups.insert(key(i), classes.len());
                    classes.push((i, Vec::new()));
                }
            } else if let Some((_, members)) = classes
                .iter_mut()
                .find(|(j, _)| self.interchangeable(*j, i, states))
            {
                members.push(i);
            } else {
                classes.push((i, Vec::new()));
            }
        }
        let mut classes = classes.into_iter().map(|(i, members)| {
            let choice = |idx: usize| *states[idx].regions.last().unwrap();
            let twins = (!members.is_empty()).then(|| {
                std::iter::once(i)
                    .chain(members)
                    .map(|idx| choice(idx).alternative_id.0)
                    .collect::<Arc<[usize]>>()
            });
            (i, choice(i), twins)
        });
        let (_, _, twins) = classes.next().unwrap();
        let deviations = classes
            .map(|(i, choice, twins)| {
                Rc::new(PrefixLink {
                    parent: states[i].parent.clone(),
                    choice,
                    queries: PrefixQueries::default(),
                    branches: Branches {
                        twins,
                        ..Default::default()
                    },
                })
            })
            .collect();
        Branches {
            twins,
            deviations,
            has_envelope_deviation,
            ..Default::default()
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ServiceVisibility {
    hidden: [bool; crate::planner::SERVICE_COUNT],
    #[cfg_attr(not(test), allow(dead_code))]
    gap: f64,
}

impl ServiceVisibility {
    pub(super) fn all() -> Self {
        Self {
            hidden: [false; crate::planner::SERVICE_COUNT],
            gap: f64::INFINITY,
        }
    }
    pub(super) fn covers(&self, a: DeviceServiceLoad, b: DeviceServiceLoad) -> bool {
        a.components()
            .into_iter()
            .zip(b.components())
            .zip(self.hidden)
            .all(|((x, y), hidden)| hidden || x <= y)
    }
    #[cfg(test)]
    pub(super) fn strict_work_gap(&self) -> f64 {
        self.gap
    }
}

#[derive(Clone, Copy, Default)]
struct Bounds {
    low: [f64; crate::planner::SERVICE_COUNT],
    high: [f64; crate::planner::SERVICE_COUNT],
    span: f64,
    work: f64,
    terms: u64,
}

impl Bounds {
    fn term(time: f64, load: DeviceServiceLoad) -> Option<Self> {
        if load.serialize_workgroup
            || !time.is_finite()
            || load.components().iter().any(|x| !x.is_finite())
        {
            return None;
        }
        Some(Self {
            low: load.components(),
            high: load.components(),
            span: 0.,
            work: time,
            terms: 2,
        })
    }
    fn add(mut self, other: Self) -> Self {
        for i in 0..crate::planner::SERVICE_COUNT {
            self.low[i] = (self.low[i] + other.low[i]).next_down().max(0.);
            self.high[i] = (self.high[i] + other.high[i]).next_up();
        }
        self.work = (self.work + other.work).next_up();
        self.terms = self.terms.saturating_add(other.terms);
        self
    }
    fn union(mut self, other: Self) -> Self {
        for i in 0..crate::planner::SERVICE_COUNT {
            self.low[i] = self.low[i].min(other.low[i]);
            self.high[i] = self.high[i].max(other.high[i]);
        }
        self.span = self.span.min(other.span);
        self.work = self.work.max(other.work);
        self.terms = self.terms.max(other.terms);
        self
    }
    fn launches(
        nodes: &[DagLaunchNode],
        edges: &[DagMaterializationEdge],
        prices: &mut LaunchPrices<'_>,
    ) -> Option<Self> {
        let mut total = Self::default();
        let mut finish = Vec::with_capacity(nodes.len());
        for (i, node) in nodes.iter().enumerate() {
            let c = prices.launch(node).ok()?;
            total = total.add(Self::term(c.predicted_critical_path_us, c.service_load)?);
            // Removing nonforward edges weakens the lower bound. Dropping
            // transfer delays also leaves each retained chain mandatory.
            let ready = edges
                .iter()
                .filter(|e| e.to == i && e.from < i)
                .map(|e| finish[e.from])
                .fold(0., f64::max);
            let end = (ready + c.predicted_critical_path_us).next_down().max(0.);
            finish.push(end);
            total.span = total.span.max(end);
        }
        for e in edges {
            let (time, load) = prices.transfer_work(e.traffic, e.scope)?;
            total = total.add(Self::term(time, load)?);
        }
        Some(total)
    }
    fn visibility(self) -> ServiceVisibility {
        // OrderedWork adds one transfer subtotal and one launch per node.
        // The intervals enclose the exact sum. Below 2^48 terms, directed
        // error is less than the exact sum, so every partial sum fits twice
        // the upper bound. Charge one full ulp per operation and per path.
        if self.terms >= (1 << 48) || !(self.work * 2.).is_finite() {
            return ServiceVisibility::all();
        }
        let error = |x: f64| {
            let cap = x * 2.;
            ((cap.next_up() - cap) * self.terms as f64).next_up()
        };
        let floor = self
            .low
            .into_iter()
            .chain([self.span])
            .map(|x| (x * (1. - (self.terms as f64) * f64::EPSILON).next_down()).next_down())
            .fold(0., f64::max);
        ServiceVisibility {
            hidden: self.high.map(|x| (x + error(x)).next_up() < floor),
            gap: error(self.work) * 2.,
        }
    }
}

fn include_bounds(aggregate: &mut Option<Bounds>, item: Bounds) {
    *aggregate = Some(aggregate.map_or(item, |old| old.union(item)));
}

fn service_visibility(
    graph: &ideals::Cuts,
    arena: &SlotArena<AlternativeId, RegionPrice>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    pricing: &mut PrefixPricing<'_>,
) -> ServiceVisibility {
    service_envelope(graph, arena, proposals, pricing)
        .map_or_else(ServiceVisibility::all, Bounds::visibility)
}

fn service_envelope(
    graph: &ideals::Cuts,
    arena: &SlotArena<AlternativeId, RegionPrice>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    pricing: &mut PrefixPricing<'_>,
) -> Option<Bounds> {
    let prices = &mut pricing.prices;
    let mut spans = Vec::new();
    for (info, ids) in proposals {
        let mut span = None;
        for i in ids.clone() {
            let entry = arena.get(AlternativeId::from_index(i));
            include_bounds(
                &mut span,
                Bounds::launches(&entry.launches, &entry.internal_edges, prices)?,
            );
        }

        let mut total = span?;
        // Each span pair has a fixed distinct footprint. Include every
        // possible producer and bill every read with its own write for
        // an upper bound, even when other publications could be reused.
        for (producer, _) in proposals {
            if producer
                .positions
                .iter()
                .any(|p| info.positions.contains(p))
            {
                continue;
            }
            let mut bytes = 0u64;
            for (id, wire) in &pricing.dag_index.wires {
                if producer.positions.contains(&wire.producer_pos)
                    && !producer.elided_values.contains(id)
                    && !info.elided_values.contains(id)
                    && wire
                        .consumer_positions
                        .iter()
                        .any(|(p, _)| info.positions.contains(p))
                {
                    bytes = bytes.checked_add(wire.producer_port.byte_size)?;
                }
            }
            if bytes > 0 {
                let (time, load) = prices.transfer_work(
                    TransferBytes {
                        global: bytes.checked_mul(2)?,
                        l2: 0,
                    },
                    MaterializationScope::Wire {
                        distinct_bytes: bytes,
                    },
                )?;
                let mut upper = Bounds::term(time, load)?;
                upper.low = [0.; crate::planner::SERVICE_COUNT];
                total = total.add(upper);
            }
        }
        spans.push(total);
    }
    let mut reach: Vec<Option<Bounds>> = vec![None; graph.incoming.len()];
    reach[0] = Some(Bounds::default());
    for &dest in &graph.order {
        for &(src, index) in &graph.incoming[dest] {
            if let Some(parent) = reach[src] {
                include_bounds(&mut reach[dest], parent.add(spans[index]));
            }
        }
    }
    let mut result = reach[*graph.order.last()?]?;
    result.span = mandatory_span(&pricing.dag_index.deps, proposals, &spans);
    Some(result)
}

/// Every external predecessor orders all its sinks before all roots of
/// the consumer. Start from zero, then take the cheapest release over
/// every region covering each position. Inductively, each estimate is at
/// most that position's actual region finish, even if different estimates
/// use incompatible covers. Rounding protection is applied once at the end.
fn mandatory_span(
    deps: &[HashSet<usize>],
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    spans: &[Bounds],
) -> f64 {
    let mut ready = vec![0f64; deps.len()];
    let mut next = vec![0f64; deps.len()];
    for _ in 0..deps.len() {
        next.fill(f64::INFINITY);
        for ((region, _), bounds) in proposals.iter().zip(spans) {
            let positions = &region.positions;
            let release = positions
                .iter()
                .flat_map(|&p| &deps[p])
                .filter(|p| !positions.contains(p))
                .map(|&p| ready[p])
                .fold(0., f64::max);
            let end = (release + bounds.span).next_down().max(0.);
            for &p in positions {
                next[p] = next[p].min(end);
            }
        }
        if ready == next {
            break;
        }
        if next.iter().any(|t| !t.is_finite()) {
            return 0.;
        }
        std::mem::swap(&mut ready, &mut next);
    }
    ready.into_iter().fold(0., f64::max)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum QuoteAvailability {
    NoPath,
    ServiceGap,
    Pending,
    Complete,
}

/// Launch gaps persist under extension. Ignoring transfer prices and
/// port compatibility only enlarges the graph of potentially priced
/// paths. A single priced realization on any such path forbids the
/// diagnostic-only substitution for that entire span.
pub(super) fn guaranteed_unpriced(
    graph: &ideals::Cuts,
    arena: &SlotArena<AlternativeId, RegionPrice>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    prices: &mut LaunchPrices<'_>,
    decision: &DecisionFold<'_>,
) -> (Vec<bool>, bool) {
    use QuoteAvailability::*;
    let mut availability = |nodes: &[DagLaunchNode]| {
        nodes
            .iter()
            .map(|node| {
                if prices.launch(node).is_ok_and(|cost| {
                    let missing = cost.service_load.missing;
                    !missing.is_empty() && !missing.only_work_envelope()
                }) {
                    ServiceGap
                } else if decision.unresolved(node) != (false, false) {
                    Pending
                } else {
                    Complete
                }
            })
            .min()
            .unwrap_or(Complete)
    };
    let possible = proposals
        .iter()
        .map(|(_, ids)| {
            let mut best = NoPath;
            for i in ids.clone() {
                best = best.max(availability(&arena.get(AlternativeId::from_index(i)).launches));
                if best == Complete {
                    break;
                }
            }
            best
        })
        .collect::<Vec<_>>();
    missing_on_every_path(graph, &possible)
}

/// Ideals are in topological order, with the unique full ideal last.
/// Sparse cuts may reuse a region on different edges. Check all occurrences.
fn missing_on_every_path(
    graph: &ideals::Cuts,
    possible: &[QuoteAvailability],
) -> (Vec<bool>, bool) {
    use QuoteAvailability::*;
    let mut prefix = vec![NoPath; graph.incoming.len()];
    prefix[0] = Complete;
    for &dest in &graph.order {
        prefix[dest] = graph.incoming[dest]
            .iter()
            .map(|&(src, region)| prefix[src].min(possible[region]))
            .max()
            .unwrap_or(NoPath);
    }
    let terminal = graph.order.last().copied().unwrap_or(0);
    let mut missing = vec![true; possible.len()];
    if prefix[terminal] != Complete {
        return (missing, prefix[terminal] == ServiceGap);
    }
    let mut suffix = vec![false; graph.incoming.len()];
    suffix[terminal] = true;
    for &dest in graph.order.iter().rev() {
        if !suffix[dest] {
            continue;
        }
        for &(src, region) in &graph.incoming[dest] {
            if prefix[src] == Complete && possible[region] == Complete {
                missing[region] = false;
                suffix[src] = true;
            }
        }
    }
    (missing, false)
}

#[derive(Default)]
pub(super) struct Classes {
    pub(super) diagnostic: bool,
    pub(super) all_missing: bool,
    pub(super) visibility: Option<ServiceVisibility>,
}

impl Classes {
    pub(super) fn new(
        proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
        pricing: &mut PrefixPricing<'_>,
        graph: &ideals::Cuts,
        arena: &SlotArena<AlternativeId, RegionPrice>,
        (incomplete, all_missing): (Vec<bool>, bool),
    ) -> Self {
        let mut result = Self::default();
        result.diagnostic = incomplete.iter().all(|&u| u);
        result.all_missing = all_missing;
        // Exchange publication participates in full DAG pricing and replay.
        // Visibility bounds stay conservative (`ServiceVisibility::all()`) when
        // exchanges exist anywhere, while incremental `extension::Transitions`
        // is gated per cut in `partition.rs` rather than disabled globally.
        let exchanges = arena.iter().any(|(_, p)| p.exchange.is_some());
        let visibility = if all_missing || exchanges {
            ServiceVisibility::all()
        } else {
            service_visibility(graph, arena, proposals, pricing)
        };
        result.visibility = result.diagnostic.then_some(visibility);
        result
    }

    fn choice(&self, id: AlternativeId) -> crate::planner::MinimumChoices {
        crate::planner::MinimumChoices::One(id)
    }

    fn axis(&self, id: AlternativeId, others: Option<&[usize]>) -> crate::planner::MinimumAxis {
        crate::planner::MinimumAxis(match others {
            Some(ids) => ids
                .iter()
                .map(|&id| self.choice(AlternativeId(id)))
                .collect(),
            None => Arc::from([self.choice(id)]),
        })
    }

    pub(super) fn count_ids(&self, ids: std::ops::Range<usize>) -> usize {
        ids.len()
    }

    pub(super) fn ids(&self, ids: std::ops::Range<usize>) -> std::ops::Range<usize> {
        ids
    }
}

fn annotate(
    classes: &Classes,
    decision: &mut DecisionFold<'_>,
    id: &str,
    time: f64,
    path: &[Rc<PrefixLink<'_>>],
) {
    if time == decision.minimum() {
        let axis = |id, others: Option<&[usize]>| {
            others.is_some().then(|| classes.axis(id, others))
        };
        let axes = path
            .iter()
            .filter_map(|l| axis(l.choice.alternative_id, l.branches.twins.as_deref()))
            .collect();
        decision.annotate_minimum(id, time, axes);
    }
}

fn chain<'a>(last: &Rc<PrefixLink<'a>>) -> Vec<Rc<PrefixLink<'a>>> {
    let mut links = std::iter::successors(Some(last), |p| p.parent.as_ref())
        .cloned()
        .collect::<Vec<_>>();
    links.reverse();
    links
}

struct ReplayEntry<'a> {
    coord: PlanCoordinate,
    objective: f64,
    upper: f64,
    varies: bool,
    has_envelope_dev: bool,
    terminal: Rc<PrefixLink<'a>>,
}

/// The primary fold has already priced the first member of each class.
/// An excluded predecessor can only tie it or lose. Its fastest response
/// is also no earlier. Thus only nominally winning classes (and any class
/// carrying an envelope deviation that could overlap the winner's upper
/// range) need replay, plus witnessing whether *any* response actually varied.
pub(super) struct Replay<'a> {
    entries: Vec<ReplayEntry<'a>>,
    best_objective: f64,
    best_upper: f64,
    winning_envelope: bool,
}

impl Default for Replay<'_> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            best_objective: f64::INFINITY,
            best_upper: f64::INFINITY,
            winning_envelope: false,
        }
    }
}

impl<'a> Replay<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn retain(
        &mut self,
        classes: &Classes,
        arena: &SlotArena<AlternativeId, RegionPrice>,
        prices: &LaunchPrices<'_>,
        coord: PlanCoordinate,
        had_gaps: bool,
        decision: &mut DecisionFold<'_>,
        state: &PrefixSearchState<'a>,
        parent: Option<&Rc<PrefixLink<'a>>>,
        target: &seismic_operand::DevicePhysics,
        resources: &ResourceGraph,
    ) {
        let class = WorkEnvelopeClass::classify(state, decision);
        // Mirror `DecisionFold::observe` exactly: annotate every terminal
        // observation that pushed a `PlanObligation::Unpriced` entry so
        // factored prefix paths retain exact formation/matrix coordinates.
        let recorded_unpriced = match class {
            WorkEnvelopeClass::Unpriced { .. } => true,
            WorkEnvelopeClass::Envelope { .. } => had_gaps || !decision.requires_all_minima(),
            WorkEnvelopeClass::Point { .. } => false,
        };
        if classes.diagnostic || recorded_unpriced {
            if recorded_unpriced {
                let tail = state.regions.last().unwrap().alternative_id;
                decision.annotate_missing(
                    coord,
                    evidence(classes, arena, decision, parent.map(Rc::as_ref), tail),
                );
            }
            return;
        }
        if !decision.requires_all_minima() {
            return;
        }
        let (objective, lower, upper, is_envelope) = match class {
            WorkEnvelopeClass::Point { varies } => {
                let Ok(time) = state.cost.predicted_us() else {
                    return;
                };
                let (lo, hi) = if varies {
                    prices.endpoints(&state.dag).map_or((time, time), |[fast, slow]| {
                        (fast.effective_wall_us, slow.effective_wall_us)
                    })
                } else {
                    (time, time)
                };
                (time, lo, hi, false)
            }
            WorkEnvelopeClass::Envelope { flags } => {
                let Some([low, high]) =
                    Responses::envelope_endpoints(&state.dag, flags, prices, target, resources)
                else {
                    return;
                };
                let (Ok(lo), Ok(hi)) = (low.predicted_us(), high.predicted_us()) else {
                    return;
                };
                (hi, lo, hi, lo != hi)
            }
            WorkEnvelopeClass::Unpriced { .. } => unreachable!(),
        };
        // Mirror `DecisionFold::observe_range` exactly so `annotate_minimum`
        // is only called when `DecisionFold` actually pushed `state.dag.id`
        // onto `minima`.
        let pushed_to_minima = if objective < self.best_objective {
            self.best_objective = objective;
            self.best_upper = upper;
            self.winning_envelope = is_envelope;
            true
        } else if objective == self.best_objective && !is_envelope && !self.winning_envelope {
            self.best_upper = self.best_upper.max(upper);
            true
        } else {
            false
        };
        let _ = lower;

        let terminal = Rc::new(PrefixLink {
            parent: parent.cloned(),
            choice: *state.regions.last().unwrap(),
            queries: PrefixQueries {
                coupling: state.queries.coupling,
                ..PrefixQueries::default()
            },
            branches: Branches::default(),
        });
        let path = chain(&terminal);
        if pushed_to_minima && !is_envelope {
            annotate(classes, decision, &state.dag.id, objective, &path);
        }
        let has_deviations = path.iter().any(|l| !l.branches.deviations.is_empty());
        if !has_deviations {
            return;
        }
        let has_envelope_dev = path.iter().any(|l| l.branches.has_envelope_deviation);
        let varies = state.cost.service_load.varies || is_envelope;
        if objective == decision.minimum()
            || (varies && !decision.observed_variation())
            || has_envelope_dev
        {
            self.entries.push(ReplayEntry {
                coord,
                objective,
                upper,
                varies,
                has_envelope_dev,
                terminal,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish<'target>(
        self,
        classes: &Classes,
        arena: &SlotArena<AlternativeId, RegionPrice>,
        pricing: &mut PrefixPricing<'_>,
        target: &'target seismic_operand::DevicePhysics,
        resources: &ResourceGraph,
        required_ctas: u32,
        decision: &mut DecisionFold<'target>,
        stats: &mut GlobalSearchStats,
        incumbent: &mut crate::planner::Incumbent<PrefixSearchState<'a>>,
        graph: &ideals::Cuts,
        proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
        coupling: Option<&crate::planning::search::CouplingContext>,
    ) -> Result<(), PartitionError> {
        if self.entries.is_empty() || !decision.requires_all_minima() {
            return Ok(());
        }
        // Original generation order: incoming edge, predecessor order,
        // then admission ordinal. Rounding can also hide a strict saving
        // in total work, so recheck stable tie order on restored paths.
        let n = pricing.nodes.len();
        let ordering = |state: &PrefixSearchState<'_>| {
            let mut cut = n;
            let mut key = Vec::with_capacity(state.regions.len() * 2);
            for region in state.regions.iter().rev() {
                let (order, &(from, _)) = graph.incoming[cut]
                    .iter()
                    .enumerate()
                    .find(|(_, (_, idx))| std::ptr::eq(&proposals[*idx].0, region.info))
                    .unwrap();
                key.push(order);
                cut = from;
            }
            key.extend(state.regions.iter().map(|r| r.alternative_id.0));
            key
        };
        let best_upper = self.best_upper;
        let winning_envelope = self.winning_envelope;
        for entry in self.entries {
            if entry.objective != decision.minimum()
                && !(entry.has_envelope_dev && entry.upper <= best_upper)
                && (!entry.varies || decision.observed_variation())
            {
                continue;
            }
            let original = chain(&entry.terminal);
            let limit = original.len();
            let mut pending: Vec<(Vec<Rc<PrefixLink<'a>>>, usize)> = vec![(original, limit)];
            while let Some((path, end)) = pending.pop() {
                for i in 0..end {
                    let mut expanded: Vec<(Vec<Rc<PrefixLink<'a>>>, usize)> = Vec::new();
                    for d in &path[i].branches.deviations {
                        let prefix = chain(d);
                        let end = prefix.len();
                        expanded.push((prefix, end));
                    }
                    for (mut other, earlier) in expanded {
                        other.extend_from_slice(&path[i + 1..]);
                        let regions = other.iter().map(|l| l.choice).collect::<Vec<_>>();
                        let mut id = entry.coord.to_string();
                        for r in &regions {
                            use std::fmt::Write;
                            write!(id, "_d{}", r.alternative_id.0).unwrap();
                        }
                        let mut state = pricing
                            .evaluate(
                                id,
                                |id| arena.get(id),
                                regions,
                                &PrefixQueries {
                                    coupling: entry.terminal.queries.coupling,
                                    ..PrefixQueries::default()
                                },
                                false,
                                &mut BTreeSet::new(),
                                stats,
                                &mut vec![Vec::new(); n],
                                &mut Vec::new(),
                            )?
                            .expect("same closed interface admits the same suffix");
                        let setup_us = if let Some(ctx) = coupling {
                            let s = ctx.terminal_setup_us(entry.terminal.queries.coupling)?;
                            if s > 0.0 {
                                state.cost.effective_wall_us += s;
                            }
                            s
                        } else {
                            0.0
                        };
                        let is_envelope = state
                            .dag
                            .has_sound_work_envelope(state.cost.service_load.missing);
                        let value = if let Ok(v) = state.cost.predicted_us() {
                            v
                        } else if is_envelope {
                            state
                                .dag
                                .replay_envelope_us(target, resources, required_ctas)
                                .expect("complete calibrated work-envelope deviation")
                                + setup_us
                        } else {
                            unreachable!("complete calibrated deviation must be point or work-envelope")
                        };
                        assert!(
                            value >= decision.minimum(),
                            "dominated state overtook its representative"
                        );
                        decision.observe(
                            entry.coord,
                            &state.dag,
                            &state.cost,
                            target,
                            resources,
                            required_ctas,
                        );
                        stats.complete_plans_evaluated += 1;
                        if !is_envelope && !winning_envelope {
                            annotate(classes, decision, &state.dag.id, value, &other);
                        }
                        if value == decision.minimum()
                            || (entry.has_envelope_dev && value <= best_upper)
                            || (state.cost.service_load.varies && !decision.observed_variation())
                        {
                            pending.push((other, earlier));
                        }
                        if value == decision.minimum() {
                            incumbent.consider(
                                state,
                                |s| &s.cost,
                                |a, b| {
                                    compare_states(a, b).then_with(|| ordering(a).cmp(&ordering(b)))
                                },
                                |p| {
                                    p.dag
                                        .replay_envelope_us(target, resources, required_ctas)
                                        .map(|u| u + setup_us)
                                },
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn evidence(
    classes: &Classes,
    arena: &SlotArena<AlternativeId, RegionPrice>,
    decision: &DecisionFold<'_>,
    parent: Option<&PrefixLink<'_>>,
    tail: AlternativeId,
) -> crate::planner::Paths {
    use crate::planner::Paths;
    fn edge(
        classes: &Classes,
        arena: &SlotArena<AlternativeId, RegionPrice>,
        decision: &DecisionFold<'_>,
        parent: Option<Paths>,
        id: AlternativeId,
    ) -> (
        Option<Paths>,
        crate::planner::MinimumChoices,
        Arc<[(bool, bool)]>,
    ) {
        let flags = arena
            .get(id)
            .launches
            .iter()
            .map(|node| decision.unresolved(node))
            .collect();
        (parent, classes.choice(id), flags)
    }
    fn walk(
        classes: &Classes,
        arena: &SlotArena<AlternativeId, RegionPrice>,
        decision: &DecisionFold<'_>,
        link: &PrefixLink<'_>,
    ) -> Paths {
        link.branches
            .paths
            .get_or_init(|| {
                let mut edges = Vec::new();
                for choice in
                    std::iter::once(link).chain(link.branches.deviations.iter().map(Rc::as_ref))
                {
                    let parent = choice
                        .parent
                        .as_deref()
                        .map(|p| walk(classes, arena, decision, p));
                    let ids = choice
                        .branches
                        .twins
                        .as_deref()
                        .unwrap_or(std::slice::from_ref(&choice.choice.alternative_id.0));
                    edges.extend(ids.iter().map(|&raw| {
                        edge(
                            classes,
                            arena,
                            decision,
                            parent.clone(),
                            AlternativeId(raw),
                        )
                    }));
                }
                Paths(edges.into())
            })
            .clone()
    }
    Paths(Arc::from([edge(
        classes,
        arena,
        decision,
        parent.map(|p| walk(classes, arena, decision, p)),
        tail,
    )]))
}

#[cfg(test)]
mod interval_tests {
    use super::*;

    fn priced_span_cost(span: f64) -> DagCriticalPathCost {
        let load = crate::planner::DeviceServiceLoad {
            vector_fp32_us: span,
            ..Default::default()
        };
        let jackson = crate::planner::makespan::JacksonPrefixState::new(
            vec![0],
            vec![span],
            vec![0.0],
            vec![span],
            vec![load],
            vec![vec![]],
            vec![],
            1,
        );
        DagCriticalPathCost {
            plan_id: String::new(),
            critical_path_us: span,
            effective_wall_us: span,
            total_work_us: span,
            earliest_finish_us: vec![span],
            service_load: load,
            releases: Default::default(),
            jackson: crate::planner::makespan::PrefixJacksonState::Priced(jackson),
            node_costs: vec![],
        }
    }

    #[test]
    fn dp_calibrated_interior_crossing_defeats_matching_sample_order() {
        // A linear path and a switch between two parallel bottlenecks.
        let a = |x: f64| 1. + 2. * x;
        let b = |x: f64| 1.25f64.max(0.75 + 2.5 * x);
        assert!([0., 0.5, 1.].into_iter().all(|x| a(x) <= b(x)));
        assert!(a(0.25) > b(0.25));
        assert!(!Responses::separated(
            &priced_span_cost(a(1.)),
            &priced_span_cost(b(0.)),
            &[],
            &[]
        ));
        assert!(Responses::separated(
            &priced_span_cost(a(1.)),
            &priced_span_cost(b(0.) + 2.),
            &[],
            &[]
        ));
    }

    #[test]
    fn dp_calibrated_interior_crossing_3_plus_x_vs_max_5_2x_retains_both() {
        // On x in [0, 3]: a(x) = 3 + x has range [3, 6], b(x) = max(5, 2x) has range [5, 6].
        // Endpoints agree a(0) = 3 <= 5 = b(0) and a(3) = 6 <= 6 = b(3), yet at
        // interior x = 2.5 we have a(2.5) = 5.5 > 5.0 = b(2.5). Neither interval
        // separates the other, so dominance MUST retain both.
        let a = |x: f64| 3.0 + x;
        let b = |x: f64| 5.0_f64.max(2.0 * x);
        assert!(a(0.0) <= b(0.0) && a(3.0) <= b(3.0));
        assert!(a(2.5) > b(2.5));
        // Neither a dominates b nor b dominates a when ranges overlap.
        assert!(!Responses::separated(
            &priced_span_cost(a(3.0)),
            &priced_span_cost(b(0.0)),
            &[],
            &[]
        ));
        assert!(!Responses::separated(
            &priced_span_cost(b(3.0)),
            &priced_span_cost(a(0.0)),
            &[],
            &[]
        ));
        // Strictly shifting b above a's upper bound restores sound separation.
        assert!(Responses::separated(
            &priced_span_cost(a(3.0)),
            &priced_span_cost(b(0.0) + 1.5),
            &[],
            &[]
        ));
    }

    #[test]
    fn missing_path_proof_keeps_any_priced_sparse_occurrence() {
        // The sparse path 0->3->2 competes with 0->1->2. Region zero
        // appears in both. Neither full-ideal identity nor order is dense.
        let graph = ideals::Cuts {
            incoming: vec![vec![], vec![(0, 0)], vec![(1, 1), (3, 0)], vec![(0, 2)]],
            order: vec![1, 3, 2],
            prefix: vec![0, 1, 2, 0],
            retire: vec![vec![]; 4],
        };
        use QuoteAvailability::*;
        let check = |choices: [QuoteAvailability; 3]| missing_on_every_path(&graph, &choices);
        assert_eq!(check([Complete, ServiceGap, Complete]), (vec![false, true, false], false));
        assert_eq!(check([Complete, Complete, Pending]), (vec![false, false, true], false));
        assert_eq!(check([ServiceGap, Complete, Complete]), (vec![true; 3], true));
        assert_eq!(check([Pending, Complete, Complete]), (vec![true; 3], false));
        assert_eq!(check([Complete, Pending, ServiceGap]), (vec![true; 3], false));
        assert_eq!(check([NoPath, Complete, Complete]), (vec![true; 3], false));
    }

    #[test]
    fn mandatory_span_counts_only_external_dependencies() {
        let deps = [HashSet::new(), HashSet::new(), HashSet::from([0, 1])];
        let region = |positions| {
            (
                LegalRegionInfo {
                    positions,
                    elided_values: Vec::new(),
                    elided_bytes: 0,
                    is_horizontal_sibling: false,
                    equal_col_extent: false,
                },
                0..1,
            )
        };
        let proposals = [
            region(vec![0]),
            region(vec![1]),
            region(vec![2]),
            region(vec![0, 2]),
        ];
        let path = |span| Bounds {
            span,
            ..Default::default()
        };
        let times = [path(8.), path(2.), path(3.), path(4.)];
        let exact = mandatory_span(&deps, &proposals[..3], &times[..3]);
        assert!(exact <= 11. && exact > 10.99);
        // Sparse fusion removes 0->2 but retains the independent 1->2 edge.
        let fused = mandatory_span(&deps, &proposals, &times);
        assert!(fused <= 6. && fused > 5.99);
    }

    #[test]
    fn visibility_requires_separation_across_every_service_path() {
        let load = |vector, memory| DeviceServiceLoad {
            vector_fp32_us: vector,
            dram_us: memory,
            ..Default::default()
        };
        let stage =
            |vector, memory| Bounds::term(f64::max(vector, memory), load(vector, memory)).unwrap();
        let earlier = load(1., 6.);
        let later = load(2., 1.);
        let choices = stage(1., 6.).union(stage(2., 1.));
        assert!(!choices.visibility().covers(earlier, later));
        let separated = choices.add(stage(10., 0.));
        assert!(separated.visibility().covers(earlier, later));
        // Another viable suffix can expose memory again. An exact tie cannot
        // rely on a strict gap across all rounded complete sums.
        let possible_tie = choices.add(stage(5., 0.));
        assert!(
            !separated
                .union(possible_tie)
                .visibility()
                .covers(earlier, later)
        );
        let large = (1u64 << 54) as f64;
        assert_eq!(large + 1., large + 2.);
        assert!(choices.add(stage(large, 0.)).visibility().strict_work_gap() >= 1.);
        assert!(separated.visibility().strict_work_gap() < 1.);
    }
}
