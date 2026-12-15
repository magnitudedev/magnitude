//! Theorem M1f `FormationQuery` — strict separation between optimistic lower-bound
//! relaxation `lb(D)` and proved feasible concrete witnesses `U`, diagonal
//! evidence batching with off-diagonal coupled-refusal recovery, and well-founded
//! termination separating complete information from unique winner.

use std::collections::HashSet;

use seismic_schedule::identity::CodeFamilyKey;
use seismic_schedule::planning::family::{LegalParamDomain, ParamBinding};

use crate::evidence::{EvidenceEnvironment, EvidenceStore, FormationRequest};
use crate::query::optimize::{OptimizeOutcome, OptimizeQuery};
use crate::query::projection::{
    project_axis_uncached_for_mode, AxisProjection, ChoicePricer, LowerBoundVector,
    ProjectedChoice, ProjectionQueryMode,
};
use crate::space::{ChoiceCoord, FactoredSpace, ResidualDomain};
use crate::template::{OccurrenceBindings, SpanTemplate};

/// Prefix + admissible suffix continuation context used to test whether an
/// optimistic lower bound `lb(D)` is strictly excluded in EVERY common
/// admissible world.
#[derive(Clone, Debug)]
pub struct ContinuationContext {
    pub prefix: LowerBoundVector,
    /// Non-empty list of admissible suffix lower-bound vectors.
    /// Exclusion holds ONLY when `lb(prefix + D + suffix) > U(suffix)` holds
    /// strictly (`>`) for EVERY suffix in this list!
    pub suffixes: Vec<LowerBoundVector>,
    /// Whether `prefix` and `suffix` combine serially (`span = sum`) or in
    /// parallel (`span = max`, `services = sum`).
    pub serial_span: bool,
}

impl Default for ContinuationContext {
    fn default() -> Self {
        Self::empty()
    }
}

impl ContinuationContext {
    pub fn empty() -> Self {
        Self {
            prefix: LowerBoundVector::zero(),
            suffixes: vec![LowerBoundVector::zero()],
            serial_span: false,
        }
    }

    pub fn with_suffixes(
        prefix: LowerBoundVector,
        suffixes: Vec<LowerBoundVector>,
        serial_span: bool,
    ) -> Self {
        let suffixes = if suffixes.is_empty() {
            vec![LowerBoundVector::zero()]
        } else {
            suffixes
        };
        Self {
            prefix,
            suffixes,
            serial_span,
        }
    }

    /// Combine `prefix + middle + suffix` into a sound wall-time lower bound.
    #[inline]
    pub fn total_wall_lb(&self, middle: LowerBoundVector, suffix: LowerBoundVector) -> f64 {
        let with_prefix = if self.serial_span {
            self.prefix.combine_serial(middle)
        } else {
            self.prefix.combine_parallel(middle)
        };
        let total = if self.serial_span {
            with_prefix.combine_serial(suffix)
        } else {
            with_prefix.combine_parallel(suffix)
        };
        total.wall_us()
    }
}

/// Proved feasible, fully-formed concrete incumbent upper bound `U`.
///
/// Constructible ONLY from a concrete proved-feasible witness — NEVER from an
/// optimistic relaxation `lb(D)`!
#[derive(Clone, Debug)]
pub struct ProvedIncumbent {
    pub coord: ChoiceCoord,
    /// Upper-bound wall time `U(suffix)` in every admissible suffix world
    /// (indexed matching `ContinuationContext::suffixes`; if length is 1,
    /// applies uniformly to all suffixes).
    pub upper_wall_us_by_suffix: Vec<f64>,
}

impl ProvedIncumbent {
    /// Uniform upper bound across all worlds (`Slow` wall time of a fully
    /// formed concrete feasible witness).
    pub fn uniform(coord: ChoiceCoord, upper_wall_us: f64) -> Self {
        assert!(
            upper_wall_us.is_finite() && upper_wall_us >= 0.0,
            "ProvedIncumbent requires finite non-negative upper bound"
        );
        Self {
            coord,
            upper_wall_us_by_suffix: vec![upper_wall_us],
        }
    }

    /// Per-suffix upper bounds aligned with `ContinuationContext::suffixes`.
    pub fn per_suffix(coord: ChoiceCoord, upper_wall_us_by_suffix: Vec<f64>) -> Self {
        assert!(
            !upper_wall_us_by_suffix.is_empty()
                && upper_wall_us_by_suffix
                    .iter()
                    .all(|v| v.is_finite() && *v >= 0.0),
            "ProvedIncumbent requires finite non-negative per-suffix upper bounds"
        );
        Self {
            coord,
            upper_wall_us_by_suffix,
        }
    }

    #[inline]
    pub fn upper_for_suffix(&self, suffix_idx: usize) -> f64 {
        if self.upper_wall_us_by_suffix.len() == 1 {
            self.upper_wall_us_by_suffix[0]
        } else {
            self.upper_wall_us_by_suffix[suffix_idx]
        }
    }

    /// Sufficient strict exclusion test (Theorem M1f):
    ///
    /// Returns `Some((min_lb_us, max_incumbent_us))` ONLY when
    /// `continuation.total_wall_lb(lb, suffix) > U(suffix)` STRICTLY (`>`) in
    /// EVERY common admissible suffix world! Equality (`==`) stays open!
    pub fn strictly_excludes(
        &self,
        lb: LowerBoundVector,
        continuation: &ContinuationContext,
    ) -> Option<(f64, f64)> {
        let mut min_margin_lb = f64::INFINITY;
        let mut corresponding_u = 0.0;
        for (idx, &suffix) in continuation.suffixes.iter().enumerate() {
            let lb_total = continuation.total_wall_lb(lb, suffix);
            let u_total = self.upper_for_suffix(idx);
            if lb_total <= u_total || !lb_total.is_finite() {
                return None;
            }
            if lb_total < min_margin_lb {
                min_margin_lb = lb_total;
                corresponding_u = u_total;
            }
        }
        Some((min_margin_lb, corresponding_u))
    }
}

/// Sound certificate witnessing that a residual domain or axis family was
/// strictly excluded against a proved feasible concrete incumbent `U`.
#[derive(Clone, Debug, PartialEq)]
pub struct FormationExclusionCertificate {
    pub topology: u32,
    pub excluded_group: Option<usize>,
    pub excluded_family: Option<u32>,
    pub lb_us: f64,
    pub incumbent_upper_us: f64,
}

/// Well-founded step outcome of [`FormationQuery`].
#[derive(Clone, Debug)]
pub enum FormationStep {
    /// Concrete seed witnesses required to acquire genuinely new, currently
    /// unsettled driver/lowering facts (never duplicates already-settled scopes).
    NeedsEvidence {
        requests: Vec<FormationRequest>,
        exclusions: Vec<FormationExclusionCertificate>,
    },
    /// Every non-excluded live residual is fully settled and has a certified
    /// optimal winner (plus any exact ties).
    Resolved {
        exclusions: Vec<FormationExclusionCertificate>,
    },
    /// Every non-excluded live residual is fully settled (zero unsettled driver
    /// facts remain), yet multiple incomparable witnesses survive under shared
    /// uncertainty (e.g. crossing curves `T_A(h) = h` vs `T_B(h) = 1 - h`).
    /// Terminates honestly without looping!
    SettledWithUncertainty {
        live_witnesses: Vec<ChoiceCoord>,
        exclusions: Vec<FormationExclusionCertificate>,
    },
    /// No legal feasible witness remains in any live residual.
    Infeasible(Vec<String>),
}

/// Theorem M1f factored formation query engine.
pub struct FormationQuery;

impl FormationQuery {
    /// Execute one well-founded formation step on `space` at the current
    /// `evidence` snapshot.
    ///
    /// Guarantees:
    /// - Optimistic lower bounds `lb(D)` are NEVER treated as concrete upper
    ///   bounds `U`.
    /// - Strict `lb(D) > U` in every common suffix world excludes `D` (equality
    ///   stays open!).
    /// - Diagonal batching proposes at most `O(max_g |unresolved_F_g|)` seeds
    ///   first; if diagonal tuples are blocked by coupled refusals/constraints,
    ///   recovers legal off-diagonal tuples from live residuals.
    /// - Never re-requests an already-settled `EvidenceScope`; terminates
    ///   honestly with `SettledWithUncertainty` when complete information still
    ///   leaves crossing uncertainty curves.
    #[allow(clippy::too_many_arguments)]
    pub fn step<P: ChoicePricer + ?Sized>(
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        bindings: &OccurrenceBindings,
        pricer: &P,
        incumbent: Option<&ProvedIncumbent>,
        continuation: &ContinuationContext,
        query_mode: ProjectionQueryMode,
    ) -> FormationStep {
        Self::step_for_mode(
            space,
            evidence,
            env,
            bindings,
            pricer,
            incumbent,
            continuation,
            true,
            query_mode,
        )
    }

    /// Execute one well-founded formation step with explicit `driver_reconcile`
    /// mode (`false` on Metal/Vulkan/CPU where every choice is driver-certain
    /// and zero driver-formation requests are ever emitted).
    #[allow(clippy::too_many_arguments)]
    pub fn step_for_mode<P: ChoicePricer + ?Sized>(
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        bindings: &OccurrenceBindings,
        pricer: &P,
        incumbent: Option<&ProvedIncumbent>,
        continuation: &ContinuationContext,
        driver_reconcile: bool,
        query_mode: ProjectionQueryMode,
    ) -> FormationStep {
        if space.is_empty() {
            return FormationStep::Infeasible(vec![
                "factored space has no live residual domains".to_string(),
            ]);
        }

        let template = &space.template;
        let mut exclusions: Vec<FormationExclusionCertificate> = Vec::new();
        let mut requests: Vec<FormationRequest> = Vec::new();
        let mut seen_requests: HashSet<(CodeFamilyKey, ChoiceCoord)> = HashSet::new();
        let mut any_non_excluded_residual = false;

        for res in &space.residuals {
            if res.is_empty() {
                continue;
            }
            let topo = template
                .topology(res.topology)
                .expect("ResidualDomain references unknown topology");
            let k = topo.num_axes();
            let projections: Vec<AxisProjection> = (0..k)
                .map(|g| {
                    project_axis_uncached_for_mode(
                        space,
                        res.topology,
                        g,
                        &res.axes[g],
                        evidence,
                        env,
                        pricer,
                        driver_reconcile,
                        query_mode,
                    )
                })
                .collect();

            if projections.iter().any(|p| p.rows.is_empty()) {
                continue;
            }

            let axis_floors: Vec<LowerBoundVector> = projections
                .iter()
                .map(|p| p.optimistic_floor().expect("non-empty projection has floor"))
                .collect();

            // 1. Whole-residual optimistic relaxation `lb(R)` — strictly for
            //    exclusion against a proved feasible concrete incumbent `U`,
            //    NEVER injected as a concrete witness!
            let residual_lb = combine_group_lower_bounds_incoming(&topo.incoming, &axis_floors);
            if let Some(inc) = incumbent {
                if let Some((lb_us, inc_us)) = inc.strictly_excludes(residual_lb, continuation) {
                    exclusions.push(FormationExclusionCertificate {
                        topology: res.topology,
                        excluded_group: None,
                        excluded_family: None,
                        lb_us,
                        incumbent_upper_us: inc_us,
                    });
                    continue;
                }
            }
            any_non_excluded_residual = true;

            // 2. Collect non-excluded unresolved choices per axis `g`, applying
            //    Theorem M1e per-axis floor exclusion (`min_floor(g, c) > U`).
            let mut unresolved_per_axis: Vec<Vec<&ProjectedChoice>> = vec![Vec::new(); k];
            let mut fallback_per_axis: Vec<Option<(u32, ParamBinding)>> = vec![None; k];

            for g in 0..k {
                let mut seen_cf_param: HashSet<(CodeFamilyKey, ParamBinding)> = HashSet::new();
                // Pick fallback (preferring lowest-cost driver-observed choice, else lowest-cost live).
                fallback_per_axis[g] = projections[g]
                    .rows
                    .iter()
                    .find(|r| r.has_driver_observation())
                    .or_else(|| projections[g].rows.first())
                    .map(|r| (r.family_idx, r.param));

                for row in &projections[g].rows {
                    if row.is_driver_certain()
                        || evidence.is_driver_settled(env, row.code_family, row.param)
                    {
                        continue;
                    }
                    // Check Theorem M1e per-axis floor exclusion against `incumbent`.
                    if let Some(inc) = incumbent {
                        let mut per_axis_floors = axis_floors.clone();
                        per_axis_floors[g] = row.cost.optimistic_lb();
                        let row_lb =
                            combine_group_lower_bounds_incoming(&topo.incoming, &per_axis_floors);
                        if let Some((lb_us, inc_us)) = inc.strictly_excludes(row_lb, continuation) {
                            exclusions.push(FormationExclusionCertificate {
                                topology: res.topology,
                                excluded_group: Some(g),
                                excluded_family: Some(row.family_idx),
                                lb_us,
                                incumbent_upper_us: inc_us,
                            });
                            continue;
                        }
                    }
                    // Deduplicate by CodeFamilyKey for parametric families sharing
                    // one executable (only need 1 seed per CodeFamilyKey unless
                    // domain differs).
                    if seen_cf_param.insert((row.code_family, row.param)) {
                        unresolved_per_axis[g].push(row);
                    }
                }
            }

            let max_unres = unresolved_per_axis.iter().map(Vec::len).max().unwrap_or(0);
            if max_unres == 0 {
                continue;
            }

            // Track which `(g, idx)` unresolved items got covered by a legal
            // diagonal batch tuple.
            let mut covered: Vec<Vec<bool>> = unresolved_per_axis
                .iter()
                .map(|v| vec![false; v.len()])
                .collect();

            // 3. Diagonal batching pass: up to `max_g |unresolved[g]|` independent
            //    concrete seed tuples, resolving up to `k` axes per compile!
            for t in 0..max_unres {
                let mut choices = Vec::with_capacity(k);
                let mut valid = true;
                for g in 0..k {
                    if t < unresolved_per_axis[g].len() {
                        let row = unresolved_per_axis[g][t];
                        choices.push((row.family_idx, row.param));
                    } else if let Some(fb) = fallback_per_axis[g] {
                        choices.push(fb);
                    } else {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    continue;
                }
                let coord = ChoiceCoord::new(res.topology, choices);
                if is_legal_seed(template, res, space, evidence, env, &coord) {
                    for g in 0..k {
                        if t < unresolved_per_axis[g].len() {
                            let row = unresolved_per_axis[g][t];
                            covered[g][t] = true;
                            push_formation_request(
                                template,
                                env,
                                row,
                                &coord,
                                &mut seen_requests,
                                &mut requests,
                            );
                        }
                    }
                }
            }

            // 4. Off-diagonal recovery: if any diagonal tuple was blocked by a
            //    coupled refusal or CouplingConstraint (e.g. `(2, 2)` and `(3, 3)`
            //    refused on `{(2, 3), (3, 2)}`), recover a legal off-diagonal
            //    completion for every still-uncovered unresolved item!
            for g in 0..k {
                for (idx, row) in unresolved_per_axis[g].iter().enumerate() {
                    if covered[g][idx] {
                        continue;
                    }
                    if let Some(coord) = find_legal_completion_for_axis_choice(
                        template,
                        res,
                        &projections,
                        space,
                        evidence,
                        env,
                        g,
                        (row.family_idx, row.param),
                    ) {
                        covered[g][idx] = true;
                        push_formation_request(
                            template,
                            env,
                            row,
                            &coord,
                            &mut seen_requests,
                            &mut requests,
                        );
                    }
                }
            }
        }

        if !requests.is_empty() {
            return FormationStep::NeedsEvidence {
                requests,
                exclusions,
            };
        }

        if !any_non_excluded_residual {
            if incumbent.is_some() {
                return FormationStep::Resolved { exclusions };
            }
            return FormationStep::Infeasible(vec![
                "no live non-excluded residuals remain".to_string(),
            ]);
        }

        // All driver facts on every non-excluded live residual are settled!
        // Separate complete information from unique winner via exact OptimizeQuery.
        let exclude_inc = match query_mode {
            ProjectionQueryMode::Challenger { incumbent, .. } => Some(incumbent),
            _ => None,
        };
        let full_ties = matches!(query_mode, ProjectionQueryMode::FullTies);
        match OptimizeQuery::run_for_mode(
            space,
            evidence,
            env,
            bindings,
            pricer,
            exclude_inc.as_ref(),
            driver_reconcile,
            full_ties,
        ) {
            OptimizeOutcome::Optimal {
                exclusions: opt_ex, ..
            } => {
                exclusions.extend(opt_ex);
                FormationStep::Resolved { exclusions }
            }
            OptimizeOutcome::UnresolvedUncertainty {
                live_witnesses,
                exclusions: opt_ex,
            } => {
                exclusions.extend(opt_ex);
                FormationStep::SettledWithUncertainty {
                    live_witnesses,
                    exclusions,
                }
            }
            OptimizeOutcome::NeedsEvidence(reqs) => FormationStep::NeedsEvidence {
                requests: reqs,
                exclusions,
            },
            OptimizeOutcome::Infeasible(reasons) => FormationStep::Infeasible(reasons),
        }
    }
}

/// Combine per-group lower bounds respecting `incoming` causal edges:
/// groups with incoming dependencies accumulate span serially along the DAG
/// critical path while summing all service loads; independent groups overlap
/// via `max` on span while summing service loads.
pub(crate) fn combine_group_lower_bounds_incoming(
    incoming: &[Box<[usize]>],
    axis_floors: &[LowerBoundVector],
) -> LowerBoundVector {
    let k = axis_floors.len();
    if k == 0 {
        return LowerBoundVector::zero();
    }
    let has_edges = incoming.iter().any(|preds| !preds.is_empty());
    if !has_edges {
        return axis_floors
            .iter()
            .copied()
            .fold(LowerBoundVector::zero(), LowerBoundVector::combine_parallel);
    }

    let mut finish = vec![0.0f64; k];
    let mut done = vec![false; k];
    let mut total_services = [0.0f64; crate::query::projection::SERVICE_COUNT];
    for af in axis_floors {
        for (dst, &src) in total_services.iter_mut().zip(af.services.iter()) {
            *dst += src;
        }
    }
    let mut remaining = k;
    while remaining > 0 {
        let mut progressed = false;
        for g in 0..k {
            if done[g] {
                continue;
            }
            let preds = incoming.get(g).map(|s| s.as_ref()).unwrap_or(&[]);
            if preds.iter().all(|&p| {
                assert!(
                    p < k,
                    "invariant violation: out-of-range incoming edge ({p} -> {g}) for k={k}"
                );
                done[p]
            }) {
                let start = preds
                    .iter()
                    .map(|&p| finish[p])
                    .fold(0.0, f64::max);
                finish[g] = start + axis_floors[g].span_us;
                done[g] = true;
                remaining -= 1;
                progressed = true;
            }
        }
        if !progressed {
            panic!(
                "invariant violation: cyclic incoming dependency graph in combine_group_lower_bounds_incoming (remaining={remaining}/{k})"
            );
        }
    }

    let max_finish = finish.into_iter().fold(0.0, f64::max);
    LowerBoundVector {
        span_us: max_finish,
        services: total_services,
    }
}

fn is_legal_seed(
    template: &SpanTemplate,
    res: &ResidualDomain,
    space: &FactoredSpace,
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    coord: &ChoiceCoord,
) -> bool {
    res.contains_coord(template.id, coord)
        && space.satisfies_constraints(coord)
        && !evidence.is_coupled_refused(env, template.id, coord)
}

fn push_formation_request(
    template: &SpanTemplate,
    env: &EvidenceEnvironment,
    row: &ProjectedChoice,
    coord: &ChoiceCoord,
    seen: &mut HashSet<(CodeFamilyKey, ChoiceCoord)>,
    out: &mut Vec<FormationRequest>,
) {
    if !seen.insert((row.code_family, coord.clone())) {
        return;
    }
    let domain = match row.param {
        ParamBinding::Unit => LegalParamDomain::Unit,
        ParamBinding::Split(s) => LegalParamDomain::Interval { lo: s, hi: s },
    };
    let scope = env.scope_for(row.code_family, domain);
    out.push(FormationRequest {
        scope,
        template_id: template.id,
        seed_coord: coord.clone(),
    });
}

/// Find a legal concrete completion inside `res` fixing `fixed_group = fixed_choice`
/// via constraint-pruned backtracking over surviving axis rows.
#[allow(clippy::too_many_arguments)]
fn find_legal_completion_for_axis_choice(
    template: &SpanTemplate,
    res: &ResidualDomain,
    projections: &[AxisProjection],
    space: &FactoredSpace,
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    fixed_group: usize,
    fixed_choice: (u32, ParamBinding),
) -> Option<ChoiceCoord> {
    let k = projections.len();
    let extra_refusals = evidence.coupled_refusals_for(env, template.id);
    let mut assigned: Vec<Option<(u32, ParamBinding)>> = vec![None; k];
    assigned[fixed_group] = Some(fixed_choice);

    if !partial_ok(template, res, space, &extra_refusals, &assigned) {
        return None;
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        g: usize,
        fixed_group: usize,
        template: &SpanTemplate,
        res: &ResidualDomain,
        projections: &[AxisProjection],
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        extra_refusals: &[&crate::space::CoupledRefusalKey],
        assigned: &mut [Option<(u32, ParamBinding)>],
    ) -> Option<ChoiceCoord> {
        let k = projections.len();
        if g == k {
            let choices: Vec<(u32, ParamBinding)> =
                assigned.iter().map(|c| c.expect("assigned")).collect();
            let coord = ChoiceCoord::new(res.topology, choices);
            return is_legal_seed(template, res, space, evidence, env, &coord).then_some(coord);
        }
        if g == fixed_group {
            return dfs(
                g + 1,
                fixed_group,
                template,
                res,
                projections,
                space,
                evidence,
                env,
                extra_refusals,
                assigned,
            );
        }
        for row in &projections[g].rows {
            assigned[g] = Some((row.family_idx, row.param));
            if partial_ok(template, res, space, extra_refusals, assigned) {
                if let Some(found) = dfs(
                    g + 1,
                    fixed_group,
                    template,
                    res,
                    projections,
                    space,
                    evidence,
                    env,
                    extra_refusals,
                    assigned,
                ) {
                    return Some(found);
                }
            }
            assigned[g] = None;
        }
        None
    }

    dfs(
        0,
        fixed_group,
        template,
        res,
        projections,
        space,
        evidence,
        env,
        &extra_refusals,
        &mut assigned,
    )
}

fn partial_ok(
    template: &SpanTemplate,
    res: &ResidualDomain,
    space: &FactoredSpace,
    extra_refusals: &[&crate::space::CoupledRefusalKey],
    assigned: &[Option<(u32, ParamBinding)>],
) -> bool {
    if res
        .active_refusals
        .iter()
        .any(|r| r.matches_partial(template.id, res.topology, assigned))
    {
        return false;
    }
    if extra_refusals
        .iter()
        .any(|r| r.matches_partial(template.id, res.topology, assigned))
    {
        return false;
    }
    space
        .constraints
        .iter()
        .all(|c| c.is_partially_consistent(template.id, res.topology, assigned))
}
