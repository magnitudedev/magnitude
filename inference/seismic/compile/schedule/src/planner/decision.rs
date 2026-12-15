//! Admission evidence for the complete terminal frontier. A proposal used
//! to drive formation or a paired audit has no independent issue authority.
use super::{DagCriticalPathCost, DagPlanCandidate, MissingServiceRates};
use seismic_operand::DevicePhysics;
mod minima;
pub use minima::PlanMinima;
pub(crate) use minima::{Axis, Choices, Paths};

/// Ordinals in one terminal transition of the partition search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanCoordinate {
    len: usize,
    prefix: usize,
    start: usize,
    alternative: usize,
    proposal: usize,
}

impl PlanCoordinate {
    pub(crate) fn new(
        len: usize,
        prefix: usize,
        start: usize,
        alternative: usize,
        proposal: usize,
    ) -> Self {
        Self { len, prefix, start, alternative, proposal }
    }

    /// A terminal stream retains only the selected witness in its arena.
    /// Observe the full mixed-radix ordinal, independent of arena ID width.
    pub(crate) fn streamed(ordinal: usize) -> Self {
        Self { len: 1, prefix: 0, start: 0, alternative: ordinal, proposal: ordinal }
    }
}

impl std::fmt::Display for PlanCoordinate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "p{}_s{}_from{}_a{}_k{}",
            self.len, self.prefix, self.start, self.alternative, self.proposal
        )
    }
}

/// One concrete terminal plan. Admission IDs identify the ordered path
/// when the terminal coordinate stands for a factored language.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanObservation {
    pub id:String,
    pub admissions:Vec<usize>,
    pub formation:Vec<usize>,
    pub matrix_identity:Vec<usize>,
}

#[derive(Clone,Debug,PartialEq,Eq)]
enum Observations {
    Fixed { formation:Vec<usize>, matrix_identity:Vec<usize> },
    Paths(Paths),
}

/// A consecutive run within one prefix. Both alternative and proposal
/// ordinals must advance together. Skipped proposals start a new run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanRange {
    first: PlanCoordinate,
    last_alternative: usize,
    observations: Observations,
}

impl PlanRange {
    fn new(first: PlanCoordinate) -> Self {
        Self {
            first,
            last_alternative: first.alternative,
            observations: Observations::Fixed {formation:vec![],matrix_identity:vec![]},
        }
    }

    fn extend(&mut self, next: PlanCoordinate) -> bool {
        if matches!(self.observations, Observations::Paths(_)) || self.last_alternative.checked_add(1) != Some(next.alternative) {
            return false;
        }
        let distance = next.alternative - self.first.alternative;
        if self.first.proposal.checked_add(distance) != Some(next.proposal)
            || self.first.len != next.len
            || self.first.prefix != next.prefix
            || self.first.start != next.start
        {
            return false;
        }
        self.last_alternative = next.alternative;
        true
    }

    pub fn observations(&self) -> impl Iterator<Item=PlanObservation> + '_ {
        let mut paths=match &self.observations {
            Observations::Paths(p)=>Some(p.observations()),
            _=>None,
        };
        let mut first=true;
        let mut alternatives=self.first.alternative..=self.last_alternative;
        std::iter::from_fn(move || {
            if let Some(paths)=paths.as_mut() {
                let mut record=paths.next()?;
                record.id=if first {self.first.to_string()} else {format!("{}{}",self.first,record.id)};
                first=false;
                Some(record)
            } else {
                let Observations::Fixed {formation,matrix_identity}=&self.observations else {unreachable!()};
                let alternative=alternatives.next()?;
                let id=PlanCoordinate {
                    alternative, proposal:self.first.proposal+(alternative-self.first.alternative),
                    ..self.first
                }.to_string();
                Some(PlanObservation {id,admissions:vec![],formation:formation.clone(),matrix_identity:matrix_identity.clone()})
            }
        })
    }

    pub fn ids(&self) -> impl Iterator<Item = String> + '_ {
        self.observations().map(|item|item.id)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanObligation {
    QualificationOnly,
    /// Original span-local coordinates. Each request resolves one coordinate
    /// without expanding the remaining alternatives into executable bodies.
    PendingFormation {
        domain: crate::planning::partition::FormationDomain,
        request: usize,
    },
    SearchCoverage,
    Calibration,
    /// Plan runs with identical missing services. Launch ordinals are
    /// recovered in each concrete path's own ordering.
    Unpriced {
        plans: Vec<PlanRange>,
        missing: MissingServiceRates,
    },
    InvalidDuration {
        plan: String,
    },
    WorkEnvelopeOverlap {
        plan: String,
        /// Non-point work classes present in the compared family.
        sources: MissingServiceRates,
    },
    IncumbentMismatch {
        plan: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision(DecisionOutcome);

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionOutcome {
    NeedsEvidence(Vec<PlanObligation>),
    /// Minimize nominal response across observed service curves. Ranges
    /// quantify sensitivity, with no confidence or future performance claim.
    Observed {
        nominal_us: f64,
        order_uncertain: bool,
        minima: PlanMinima,
        fastest_us: f64,
        slowest_us: f64,
        /// A conservative lower endpoint when a strict formation floor
        /// excludes a rival before driver compilation.
        rival_fastest_us: f64,
    },
    /// Every rival has a lower endpoint strictly above this plan's upper
    /// endpoint in the stated work envelope. If sampled, this separation
    /// applies only to the envelope of observations, never future runs.
    Bounded {
        sampled: bool,
        plan: String,
        lower_us: f64,
        upper_us: f64,
        rival_lower_us: f64,
    },
    /// All exact minima under the calibrated objective, including ties.
    Priced {
        minima: PlanMinima,
        wall_us: f64,
    },
}

/// Track every nominal co-minimum and the fastest rival. Neither unknown
/// population nor unassigned cache replay has a nominal point price.
#[derive(Clone)]
pub(crate) struct DecisionFold<'a> {
    device: &'a DevicePhysics,
    minima: PlanMinima,
    lower: f64,
    upper: f64,
    rival: f64,
    envelope_sources: MissingServiceRates,
    winning_envelope: bool,
    envelope_floor: f64,
    sampled: bool,
    objective: f64,
    gaps: Vec<PlanObligation>,
    /// Strictly serialized connected components (from the DAG's incomparability
    /// graph) carrying a work-envelope spread (`hi - lo`) that appear identically
    /// in every observed DAG. Because every realization executes each shared
    /// component sequentially before/after all other components, its additive
    /// uncertainty cancels algebraically from every pairwise comparison.
    common_serial_envelopes: Option<Vec<(DagPlanCandidate, f64)>>,
    /// True iff EVERY envelope-carrying node of EVERY observed DAG belongs to
    /// `common_serial_envelopes`, meaning zero varying launches carry any
    /// work-envelope uncertainty.
    all_envelopes_shared: bool,
    shared_nominal_minima: PlanMinima,
    shared_nominal_objective: f64,
    shared_nominal_lower: f64,
    shared_nominal_upper: f64,
    shared_nominal_rival: f64,
}

impl<'a> DecisionFold<'a> {
    pub(crate) fn new(device: &'a DevicePhysics) -> Self {
        Self {
            device,
            minima: PlanMinima::default(),
            lower: f64::INFINITY,
            upper: f64::INFINITY,
            rival: f64::INFINITY,
            envelope_sources: MissingServiceRates::default(),
            winning_envelope: false,
            envelope_floor: f64::INFINITY,
            sampled: false,
            objective: f64::INFINITY,
            gaps: Vec::new(),
            common_serial_envelopes: None,
            all_envelopes_shared: true,
            shared_nominal_minima: PlanMinima::default(),
            shared_nominal_objective: f64::INFINITY,
            shared_nominal_lower: f64::INFINITY,
            shared_nominal_upper: f64::INFINITY,
            shared_nominal_rival: f64::INFINITY,
        }
    }

    pub(crate) fn requires_all_minima(&self) -> bool {
        self.gaps.is_empty()
    }

    pub(crate) fn incomplete_search(&mut self) {
        if !self.gaps.contains(&PlanObligation::SearchCoverage) {
            self.gaps.push(PlanObligation::SearchCoverage);
        }
    }

    pub(crate) fn unresolved(&self, node: &super::DagLaunchNode) -> (bool, bool) {
        (
            super::has_loaded_residency(self.device.spec()) && node.residency.is_none(),
            node.launch.compute.has_unpriced_compute(),
        )
    }

    /// Summarize a contiguous block of terminal alternatives only if none
    /// could require an individual point price or a work envelope.
    pub(crate) fn observe_unpriced(
        &mut self,
        coordinate: PlanCoordinate,
        repeats: usize,
        formation: &[usize],
        matrix: &[usize],
        missing: MissingServiceRates,
    ) -> bool {
        if formation.is_empty()
            && matrix.is_empty()
            && (missing.is_empty()
                || (missing.only_work_envelope() && self.gaps.is_empty()))
        {
            return false;
        }
        self.record_unpriced(coordinate, repeats, formation, matrix, missing);
        true
    }

    fn record_unpriced(
        &mut self,
        coordinate: PlanCoordinate,
        repeats: usize,
        formation: &[usize],
        matrix: &[usize],
        missing: MissingServiceRates,
    ) {
        let delta = repeats.checked_sub(1).expect("nonempty terminal range");
        coordinate
            .proposal
            .checked_add(delta)
            .expect("proposal range fits");
        let last = coordinate.alternative.checked_add(delta)
            .expect("alternative range fits");
        let mut range = PlanRange::new(coordinate);
        range.last_alternative = last;
        range.observations = Observations::Fixed {
            formation:formation.to_vec(),matrix_identity:matrix.to_vec(),
        };
        for gap in self.gaps.iter_mut().rev() {
            if let PlanObligation::Unpriced { plans,missing:m }=gap {
                if *m == missing {
                    let tail=plans.last_mut().expect("nonempty terminal evidence");
                    if tail.observations==range.observations && tail.extend(coordinate) {
                        tail.last_alternative=last;
                    } else { plans.push(range); }
                    return;
                }
            }
        }
        self.gaps.push(PlanObligation::Unpriced{plans:vec![range],missing});
    }

    pub(crate) fn observe(
        &mut self,
        coordinate: PlanCoordinate,
        dag: &DagPlanCandidate,
        cost: &DagCriticalPathCost,
        device: &'a DevicePhysics,
        resources: &crate::physics::ResourceGraph,
        required_ctas: u32,
    ) {
        assert_eq!(dag.id, cost.plan_id);
        assert!(std::ptr::eq(device, self.device), "cross-context decision observation");
        let mut formation = Vec::new();
        let mut matrix_identity = Vec::new();
        for (launch, node) in dag.nodes.iter().enumerate() {
            let (unformed, matrix) = self.unresolved(node);
            if unformed {
                formation.push(launch);
            }
            if matrix {
                matrix_identity.push(launch);
            }
        }
        let missing = cost.service_load.missing;
        let envelope = dag.has_sound_work_envelope(missing);
        if !formation.is_empty() || !matrix_identity.is_empty() || (!missing.is_empty() && !envelope) {
            self.record_unpriced(coordinate, 1, &formation, &matrix_identity, missing);
            return;
        }
        if !self.gaps.is_empty() {
            if envelope {
                self.record_unpriced(coordinate, 1, &formation, &matrix_identity, missing);
            }
            return;
        }
        // A guarded footprint may cross a measured knot even when
        // the maximal population lands on a single constant sample.
        let sampled = cost.service_load.varies || missing == MissingServiceRates::GUARDED_WORK;
        let shared_nominal = self.update_common_serial_envelopes(
            dag, device, resources, required_ctas, envelope, sampled,
        );
        if sampled || envelope {
            if let Some((low, high)) = dag.response_us(device, resources, required_ctas, envelope, sampled) {
                self.envelope_sources |= missing;
                self.sampled |= sampled && low != high;
                if envelope {
                    self.observe_bounds(&dag.id, low, high);
                    if let Some(nom) = shared_nominal {
                        self.observe_shared_nominal(&dag.id, low, high, nom);
                    }
                } else if let Ok(price) = cost.predicted_us() {
                    self.observe_range(&dag.id, low, high, price, false);
                } else {
                    self.gaps.push(PlanObligation::InvalidDuration { plan: dag.id.clone() });
                }
                return;
            }
            if envelope {
                self.record_unpriced(coordinate, 1, &formation, &matrix_identity, missing);
                return;
            }
        } else if let Ok(price) = cost.predicted_us() {
            self.observe_bounds(&dag.id, price, price);
            return;
        }
        self.gaps.push(PlanObligation::InvalidDuration { plan: dag.id.clone() });
    }

    fn observe_shared_nominal(&mut self, id: &str, lower: f64, upper: f64, objective: f64) {
        if objective < self.shared_nominal_objective {
            self.shared_nominal_rival = self.shared_nominal_rival.min(self.shared_nominal_lower);
            self.shared_nominal_objective = objective;
            self.shared_nominal_lower = lower;
            self.shared_nominal_upper = upper;
            self.shared_nominal_minima.clear();
            self.shared_nominal_minima.push(id.into());
        } else if objective == self.shared_nominal_objective {
            self.shared_nominal_lower = self.shared_nominal_lower.min(lower);
            self.shared_nominal_upper = self.shared_nominal_upper.max(upper);
            self.shared_nominal_minima.push(id.into());
        } else {
            self.shared_nominal_rival = self.shared_nominal_rival.min(lower);
        }
    }

    fn update_common_serial_envelopes(
        &mut self,
        dag: &DagPlanCandidate,
        device: &DevicePhysics,
        resources: &crate::physics::ResourceGraph,
        required_ctas: u32,
        envelope: bool,
        sampled: bool,
    ) -> Option<f64> {
        if !envelope || !dag.exchanges.is_empty() {
            self.common_serial_envelopes = Some(Vec::new());
            self.all_envelopes_shared = false;
            return None;
        }
        let n = dag.nodes.len();
        if n <= 1 {
            self.common_serial_envelopes = Some(Vec::new());
            self.all_envelopes_shared = false;
            return None;
        }
        let mut reach = vec![vec![false; n]; n];
        for e in &dag.edges {
            if e.from < n && e.to < n {
                reach[e.from][e.to] = true;
            }
        }
        for k in 0..n {
            for i in 0..n {
                if !reach[i][k] {
                    continue;
                }
                for j in 0..n {
                    if reach[k][j] {
                        reach[i][j] = true;
                    }
                }
            }
        }
        // Partition `0..n` into connected components of the undirected
        // incomparability graph (`u ~ v` iff neither reaches the other).
        // Every component `C` is strictly ordered with every other component
        // (`C_1 < C_2 < ... < C_k`), so `makespan(D, w) = sum_a makespan(D[C_a], w)`
        // holds identically for every execution realization `w`.
        let mut comp_id = vec![usize::MAX; n];
        let mut components: Vec<Vec<usize>> = Vec::new();
        for start in 0..n {
            if comp_id[start] != usize::MAX {
                continue;
            }
            let cid = components.len();
            let mut queue = std::collections::VecDeque::new();
            let mut members = Vec::new();
            comp_id[start] = cid;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                members.push(u);
                for v in 0..n {
                    if comp_id[v] == usize::MAX && !reach[u][v] && !reach[v][u] {
                        comp_id[v] = cid;
                        queue.push_back(v);
                    }
                }
            }
            members.sort_unstable();
            components.push(members);
        }

        let mut current: Vec<(DagPlanCandidate, f64)> = Vec::new();
        let mut env_node_indices = Vec::new();
        for members in &components {
            let mut comp_has_env = false;
            for &v in members {
                if Self::node_has_envelope(&dag.nodes[v], device, resources) {
                    comp_has_env = true;
                    env_node_indices.push(v);
                }
            }
            if !comp_has_env {
                continue;
            }
            let mut local_idx = vec![usize::MAX; n];
            let mut sub_nodes = Vec::with_capacity(members.len());
            for (li, &v) in members.iter().enumerate() {
                local_idx[v] = li;
                sub_nodes.push(dag.nodes[v].clone());
            }
            let mut sub_edges = Vec::new();
            for e in &dag.edges {
                if e.from < n && e.to < n {
                    let lf = local_idx[e.from];
                    let lt = local_idx[e.to];
                    if lf != usize::MAX && lt != usize::MAX {
                        sub_edges.push(super::DagMaterializationEdge {
                            from: lf,
                            to: lt,
                            traffic: e.traffic,
                            prerequisite: e.prerequisite,
                            scope: e.scope,
                            origin: e.origin,
                        });
                    }
                }
            }
            let sub_dag = DagPlanCandidate {
                id: String::new(),
                exchanges: Vec::new(),
                nodes: sub_nodes,
                edges: sub_edges,
            };
            if let Some((lo, hi)) = sub_dag.response_us(device, resources, required_ctas, true, sampled) {
                let spread = (hi - lo).max(0.0);
                if spread.is_finite() {
                    current.push((sub_dag, spread));
                }
            } else {
                self.all_envelopes_shared = false;
            }
        }
        if env_node_indices.is_empty() || current.is_empty() {
            self.all_envelopes_shared = false;
        }
        match &mut self.common_serial_envelopes {
            None => self.common_serial_envelopes = Some(current),
            Some(existing) => {
                if existing.len() != current.len()
                    || !existing.iter().all(|(sub, _)| current.iter().any(|(c, _)| c == sub))
                {
                    self.all_envelopes_shared = false;
                }
                existing.retain_mut(|(sub, spread)| {
                    if let Some((_, cur_spread)) = current.iter().find(|(c, _)| c == sub) {
                        *spread = spread.min(*cur_spread);
                        true
                    } else {
                        false
                    }
                });
            }
        }
        if !self.all_envelopes_shared {
            return None;
        }
        // Every envelope node in every observed DAG so far is an identical
        // serialized articulation node: holding those shared nodes at their
        // canonical upper nominal point adds the exact same constant to every
        // rival, exposing the exact point-priced nominal objective of the
        // varying launches.
        let mut fixed = dag.clone();
        for &v in &env_node_indices {
            let launch = &mut fixed.nodes[v].launch;
            if let super::EventDemand::Conditional(c) = launch.dynamic_barriers_per_cta {
                if c > 0 {
                    launch.dynamic_barriers_per_cta = super::EventDemand::Exact(c);
                }
            }
            if let super::EventDemand::Conditional(c) = launch.instruction_demand.subgroup_barriers {
                if c > 0 {
                    launch.instruction_demand.subgroup_barriers = super::EventDemand::Exact(c);
                }
            }
            if launch.instruction_demand.unresolved == MissingServiceRates::GUARDED_WORK {
                launch.instruction_demand.unresolved = MissingServiceRates::default();
            }
            if super::cache::has_unresolved_cache_reuse(launch, device, resources) {
                launch.repeated_read_bytes = 0;
                launch.instruction_demand.possible_reuse_bytes = 0;
            }
        }
        super::evaluate_dag_at(&fixed, device, resources, required_ctas, super::ResponsePoint::Nominal)
            .ok()?
            .predicted_us()
            .ok()
    }

    fn observe_bounds(&mut self, id: &str, lower: f64, upper: f64) {
        self.observe_range(id, lower, upper, upper, lower != upper);
    }

    fn observe_range(&mut self, id: &str, lower: f64, upper: f64, objective: f64, envelope: bool) {
        if envelope {
            self.envelope_floor = self.envelope_floor.min(lower);
        }
        if objective < self.objective {
            self.winning_envelope = envelope;
            self.rival = self.rival.min(self.lower);
            self.objective = objective;
            self.lower = lower;
            self.upper = upper;
            self.minima.clear();
            self.minima.push(id.into());
        } else if objective == self.objective && !envelope && !self.winning_envelope {
            self.lower = self.lower.min(lower);
            self.upper = self.upper.max(upper);
            self.minima.push(id.into());
        } else {
            self.rival = self.rival.min(lower);
        }
    }

    pub(crate) fn annotate_missing(&mut self, coord: PlanCoordinate, paths: Paths) {
        let range=self.gaps.iter_mut().rev().find_map(|gap| match gap {
            PlanObligation::Unpriced { plans, .. }=>plans.last_mut().filter(|r| r.first==coord),
            _=>None,
        }).expect("unpriced terminal has a coordinate");
        let representative = paths.observations().next().expect("nonempty admission family");
        debug_assert_eq!(range.observations, Observations::Fixed {
            formation:representative.formation, matrix_identity:representative.matrix_identity,
        });
        range.observations=Observations::Paths(paths);
    }

    pub(crate) fn annotate_minimum(&mut self, id: &str, price: f64, axes: Vec<Axis>) {
        if self.gaps.is_empty() && price == self.objective {
            self.minima.annotate(id, axes);
        }
    }

    pub(crate) fn minimum(&self) -> f64 { self.objective }
    pub(crate) fn observed_variation(&self) -> bool { self.sampled }

    /// A strictly slower fully priced region can still supply the fastest
    /// rival or the first observation of sample variation. Once witnessed,
    /// both thresholds are monotone as later coordinates enter the fold.
    pub(crate) fn excludes_priced(&self, nominal: f64, fastest: f64, varies: bool) -> bool {
        self.gaps.is_empty() && !self.winning_envelope
            && nominal > self.objective && fastest >= self.rival
            && (!varies || self.sampled)
    }

    /// Exact Branch-and-Bound exclusion predicate when the current winning
    /// plan carries a sound work envelope (`self.winning_envelope == true`).
    /// Requires every leaf in the sub-box to be strictly worse on the upper
    /// envelope (`lb_high > self.objective`), no lower than `self.rival` on
    /// the lower envelope (`lb_low >= self.rival`), preserve
    /// `self.envelope_sources`, and — when `self.all_envelopes_shared` holds —
    /// preserve shared envelope identity and stay strictly above
    /// `shared_nominal_objective` and at/above `shared_nominal_rival`.
    pub(crate) fn excludes_envelope(
        &self,
        lb_low: f64,
        lb_nom: f64,
        lb_high: f64,
        varies: bool,
        subbox_missing: MissingServiceRates,
        preserves_shared_envelopes: bool,
    ) -> bool {
        self.gaps.is_empty()
            && self.winning_envelope
            && lb_high > self.objective
            && lb_low >= self.rival
            && self.envelope_sources.contains(subbox_missing)
            && (!self.all_envelopes_shared
                || (preserves_shared_envelopes
                    && lb_nom > self.shared_nominal_objective
                    && lb_low >= self.shared_nominal_rival))
            && (!varies || self.sampled)
    }

    pub(crate) fn node_has_envelope(
        node: &super::DagLaunchNode,
        device: &DevicePhysics,
        resources: &crate::physics::ResourceGraph,
    ) -> bool {
        node.launch
            .instruction_demand
            .unresolved
            .contains(MissingServiceRates::GUARDED_WORK)
            || node.launch.dynamic_barriers_per_cta.requires_evidence()
            || node.launch.instruction_demand.subgroup_barriers.requires_evidence()
            || super::cache::has_unresolved_cache_reuse(&node.launch, device, resources)
    }

    pub(crate) fn excluded_floor(&mut self, lower: f64) {
        self.rival = self.rival.min(lower);
        self.shared_nominal_rival = self.shared_nominal_rival.min(lower);
        self.envelope_floor = self.envelope_floor.min(lower);
    }

    pub(crate) fn finish(self, incumbent: &str) -> Decision {
        if !self.gaps.is_empty() {
            return Decision(DecisionOutcome::NeedsEvidence(self.gaps));
        }
        let profile = self.device;
        self.admit(profile, incumbent)
    }

    fn admit(mut self, _profile: &seismic_operand::DevicePhysics, incumbent: &str) -> Decision {
        use DecisionOutcome::*;
        if self.minima.is_empty() {
            return Decision(NeedsEvidence(vec![PlanObligation::SearchCoverage]));
        }
        // When every envelope-carrying node across all observed DAGs is an
        // identical strictly serialized articulation node, zero varying launches
        // have work-envelope uncertainty: rank directly on the exact point-priced
        // residual nominal objective (avoiding phantom WorkEnvelopeOverlap from
        // shared guarded launches or calibration curve sampling).
        if self.all_envelopes_shared
            && self.winning_envelope
            && !self.shared_nominal_minima.is_empty()
        {
            if !self.shared_nominal_minima.contains(incumbent) {
                return Decision(NeedsEvidence(vec![PlanObligation::IncumbentMismatch {
                    plan: self.shared_nominal_minima.take_first(),
                }]));
            }
            let shared_spread: f64 = self
                .common_serial_envelopes
                .as_ref()
                .map_or(0.0, |v| v.iter().map(|(_, s)| *s).sum());
            let effective_upper =
                (self.shared_nominal_upper - shared_spread).max(self.shared_nominal_lower);
            return Decision(if self.sampled {
                Observed {
                    nominal_us: self.shared_nominal_objective,
                    order_uncertain: effective_upper >= self.shared_nominal_rival
                        || self.shared_nominal_minima.unique().is_none(),
                    minima: self.shared_nominal_minima,
                    fastest_us: self.shared_nominal_lower,
                    slowest_us: self.shared_nominal_upper,
                    rival_fastest_us: self.shared_nominal_rival,
                }
            } else {
                Priced {
                    minima: self.shared_nominal_minima,
                    wall_us: self.shared_nominal_objective,
                }
            });
        }
        // Work uncertainty is limited to the plans which require it.
        // A slower envelope rival must not veto sampled overlap or exact
        // co-minima among all remaining measured alternatives.
        // Strictly serialized articulation nodes shared identically by every
        // observed DAG contribute the exact same runtime latency to all rivals,
        // so their spread cancels algebraically from pairwise separation.
        let shared_spread: f64 = self
            .common_serial_envelopes
            .as_ref()
            .map_or(0.0, |v| v.iter().map(|(_, s)| *s).sum());
        let effective_upper = (self.upper - shared_spread).max(self.lower);
        let envelope_rival = if self.winning_envelope { self.rival } else { self.envelope_floor };
        if effective_upper >= envelope_rival {
            return Decision(NeedsEvidence(vec![PlanObligation::WorkEnvelopeOverlap {
                sources: self.envelope_sources,
                plan: self.minima.take_first(),
            }]));
        }
        if !self.minima.contains(incumbent) {
            return Decision(NeedsEvidence(vec![PlanObligation::IncumbentMismatch {
                plan: self.minima.take_first(),
            }]));
        }
        Decision(if self.sampled && !self.winning_envelope {
            Observed {
                nominal_us: self.objective,
                order_uncertain: effective_upper >= self.rival || self.minima.unique().is_none(),
                minima: self.minima,
                fastest_us: self.lower,
                slowest_us: self.upper,
                rival_fastest_us: self.rival,
            }
        } else if !self.envelope_sources.is_empty() && self.minima.unique().is_some() {
            Bounded {
                sampled: self.sampled,
                plan: self.minima.take_first(),
                lower_us: self.lower,
                upper_us: effective_upper,
                rival_lower_us: self.rival,
            }
        } else {
            Priced {
                minima: self.minima,
                wall_us: self.upper,
            }
        })
    }
}

impl Decision {
    pub(crate) fn qualification_only() -> Self {
        Self(DecisionOutcome::NeedsEvidence(vec![PlanObligation::QualificationOnly]))
    }

    pub(crate) fn uncalibrated() -> Self {
        Self(DecisionOutcome::NeedsEvidence(vec![PlanObligation::Calibration]))
    }

    pub(crate) fn empty(device: &DevicePhysics, id: String) -> Self {
        let mut fold = DecisionFold::new(device);
        fold.observe_bounds(&id, 0., 0.);
        fold.finish(&id)
    }

    pub(crate) fn pending(obligations: Vec<PlanObligation>) -> Self {
        assert!(!obligations.is_empty());
        Self(DecisionOutcome::NeedsEvidence(obligations))
    }

    pub fn formation_requests(&self) -> impl Iterator<Item = (&[usize], &[crate::planning::region_compose::RegionValueId], usize)> {
        let gaps: &[PlanObligation] = match self.outcome() {
            DecisionOutcome::NeedsEvidence(gaps) => gaps,
            _ => &[],
        };
        gaps.iter().filter_map(|gap| match gap {
            PlanObligation::PendingFormation { domain, request } =>
                Some((domain.nodes.as_slice(), domain.elided.as_slice(), *request)),
            _ => None,
        })
    }

    pub fn outcome(&self) -> &DecisionOutcome {
        &self.0
    }

    fn unresolved(gaps: &[PlanObligation]) -> String {
        match gaps.first() {
            Some(PlanObligation::Unpriced {plans,missing}) => {
                let observation=plans[0].observations().next().unwrap();
                format!("unpriced plan {}, formation {:?}, matrix {:?}, missing {missing:?} ({} obligation groups)",
                    observation.id,observation.formation,observation.matrix_identity,gaps.len())
            }
            first => format!(
                "unresolved decision {first:?} ({} obligation groups)",
                gaps.len()
            ),
        }
    }

    pub fn unique_plan_id(&self) -> Result<&str, String> {
        match self.outcome() {
            DecisionOutcome::Bounded {
                plan,
                upper_us,
                rival_lower_us,
                ..
            } if upper_us < rival_lower_us => Ok(plan),
            DecisionOutcome::Bounded { .. } => Err("overlapping work bounds".into()),
            DecisionOutcome::Observed { order_uncertain: true, .. } =>
                Err("observed response ranges do not identify a unique minimum".into()),
            DecisionOutcome::Observed { minima, .. } | DecisionOutcome::Priced { minima, .. } =>
                minima.unique().ok_or_else(|| match minima.checked_len() {
                    Some(count) => format!("{count} calibrated minima"),
                    None => "more calibrated minima than fit a machine index".into(),
                }),
            DecisionOutcome::NeedsEvidence(gaps) => Err(Self::unresolved(gaps)),
        }
    }

    pub fn authorize(&self, plan_id: &str) -> Result<(), String> {
        match self.outcome() {
            DecisionOutcome::Bounded { .. } if self.unique_plan_id()? == plan_id => Ok(()),
            DecisionOutcome::Bounded { .. } => {
                Err(format!("plan {plan_id} lacks strict work separation"))
            }
            DecisionOutcome::Observed { minima, .. } | DecisionOutcome::Priced { minima, .. } if minima.contains(plan_id) => {
                Ok(())
            }
            DecisionOutcome::Observed { .. } | DecisionOutcome::Priced { .. } => {
                Err(format!("plan {plan_id} is not a calibrated minimum"))
            }
            DecisionOutcome::NeedsEvidence(gaps) => Err(Self::unresolved(gaps)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpriced_plan_ranges_preserve_skips_and_prefixes() {
        let mut run = PlanRange::new(PlanCoordinate::new(4, 2, 1, 99, 5));
        assert!(!run.extend(PlanCoordinate::new(4, 2, 1, 101, 7)));
        assert!(!run.extend(PlanCoordinate::new(4, 3, 1, 100, 6)));
        assert!(!run.extend(PlanCoordinate::new(4, 2, 1, 100, 7)));
        assert!(run.extend(PlanCoordinate::new(4, 2, 1, 100, 6)));
        assert_eq!(
            run.ids().collect::<Vec<_>>(),
            ["p4_s2_from1_a99_k5", "p4_s2_from1_a100_k6"]
        );
        let mut end = PlanRange::new(PlanCoordinate::new(1, 0, 0, usize::MAX, usize::MAX));
        assert!(!end.extend(PlanCoordinate::new(1, 0, 0, 0, 0)));
    }

    #[test]
    fn exact_runner_up_survives_transition_to_replay_bounds() {
        let device = super::super::tests::test_spec(1., 1.);
        let device = DevicePhysics::test_fixture(&device, |_| Ok(1.)).unwrap();
        let mut fold = DecisionFold::new(&device);
        fold.observe_bounds("a", 1., 1.);
        fold.observe_bounds("b", 2., 2.);
        fold.envelope_sources = MissingServiceRates::CACHE_REUSE;
        fold.observe_bounds("c", 4., 5.);
        let Decision(DecisionOutcome::Bounded { rival_lower_us, .. }) = fold.finish("a") else {
            panic!("exact incumbent is strictly faster");
        };
        assert_eq!(rival_lower_us, 2.);
    }

    #[test]
    fn slower_replay_does_not_break_exact_ties_or_block_nominal_issue() {
        let spec = super::super::tests::test_spec(1., 1.);
        let device = DevicePhysics::test_fixture(&spec, |_| Ok(1.)).unwrap();
        for reverse in [false, true] {
            let mut fold = DecisionFold::new(&device);
            fold.envelope_sources = MissingServiceRates::CACHE_REUSE;
            if reverse { fold.observe_bounds("replay", 5., 8.); }
            fold.observe_bounds("a", 1., 1.);
            fold.observe_bounds("b", 1., 1.);
            if !reverse { fold.observe_bounds("replay", 5., 8.); }
            let tie = fold.finish("b");
            assert!(tie.authorize("a").is_ok() && tie.authorize("b").is_ok());
            assert!(tie.unique_plan_id().is_err());

            let mut fold = DecisionFold::new(&device);
            fold.sampled = true;
            fold.observe_range("a", 1., 4., 2., false);
            fold.observe_range("b", 2., 5., 3., false);
            let overlapping = fold.finish("a");
            assert!(overlapping.authorize("a").is_ok());
            assert!(overlapping.unique_plan_id().is_err());
        }
    }

    #[test]
    fn replay_order_requires_strict_separation_and_incumbent() {
        for reverse in [false, true] {
            let mut intervals = [("a", 3., 8.), ("b", 9., 14.), ("c", 11., 12.)];
            if reverse {
                intervals.reverse();
            }
            let spec = super::super::tests::test_spec(1., 1.);
            let device = DevicePhysics::test_fixture(&spec, |_| Ok(1.)).unwrap();
            let mut fold = DecisionFold::new(&device);
            fold.envelope_sources = MissingServiceRates::CACHE_REUSE;
            for (id, lower, upper) in intervals {
                fold.observe_bounds(id, lower, upper);
            }
            assert!(fold.clone().finish("a").authorize("a").is_ok());
            assert!(fold.clone().finish("b").authorize("a").is_err());
            let mut incomplete = fold.clone();
            incomplete.incomplete_search();
            assert!(incomplete.finish("a").authorize("a").is_err());
            fold.observe_bounds("touch", 8., 10.);
            assert!(fold.finish("a").authorize("a").is_err());
        }
    }
}
