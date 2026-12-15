//! High-level factored span solver bridge (`SpanSolver` & `FactoredSpanSession`)
//! connecting `seismic-schedule`'s [`PreparedSpanFamilies`] to `seismic-solve`'s
//! exact factored query engines (`QualifyQuery`, `AxisProjection`,
//! `FormationQuery`, `OptimizeQuery`).
//!
//! Guarantees (Theorem M1f):
//! - ZERO Cartesian enumeration of unpruned `∏ |G_g|` spaces (1-axis dense
//!   `S = 2..=2560` and 4-axis `100^4` spans solve in milliseconds).
//! - Cross-layer `AxisProjection` caching via structural [`ProjectionCache`]
//!   (never `Arc::as_ptr`).
//! - Exact multi-objective pointwise non-dominated region boundary front across
//!   `(BoundaryContract, Fast/Slow span + 13 DeviceServiceLoad axes + obligations)`,
//!   preserving incomparable trade-offs (e.g. `(1, 9)` vs `(9, 1)`).
//! - Strict separation between proved concrete `formed_witnesses` and optimistic
//!   lower-bound relaxations `ResidualLowerBound` (`lb(D)`) during cold formation.
//! - Whole-step deduplication of [`FormationRequest`]s by [`EvidenceScope`]
//!   across repeated [`SpanTemplate`] occurrences (e.g. 24 GDN & 8 Attention layers).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hash, Hasher};

/// Fast non-cryptographic FNV-1a 64-bit hasher for internal Pareto dedup tables.
struct FnvHasher(u64);

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x0100_0000_01b3);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
}

#[derive(Clone, Copy, Default)]
struct FnvBuildHasher;

impl BuildHasher for FnvBuildHasher {
    type Hasher = FnvHasher;

    #[inline]
    fn build_hasher(&self) -> FnvHasher {
        FnvHasher(0xcbf2_9ce4_8422_2325)
    }
}

type FnvHashMap<K, V> = HashMap<K, V, FnvBuildHasher>;

/// Exact O(1) envelope bounds over an accumulated Pareto front for non-hinge
/// dominance short-circuiting across all active service axes.
struct FrontEnvelope {
    active_mask: u16,
    any_hinge: bool,
    min_slow_span: f64,
    min_slow_svcs: [f64; SERVICE_COUNT],
    min_fast_span: f64,
    min_fast_svcs: [f64; SERVICE_COUNT],
    max_fast_span: f64,
    max_fast_svcs: [f64; SERVICE_COUNT],
    max_slow_span: f64,
    max_slow_svcs: [f64; SERVICE_COUNT],
    non_empty: bool,
}

impl FrontEnvelope {
    #[inline]
    fn new(active_mask: u16) -> Self {
        Self {
            active_mask: active_mask & ALL_SERVICE_AXES_MASK,
            any_hinge: false,
            min_slow_span: f64::INFINITY,
            min_slow_svcs: [f64::INFINITY; SERVICE_COUNT],
            min_fast_span: f64::INFINITY,
            min_fast_svcs: [f64::INFINITY; SERVICE_COUNT],
            max_fast_span: f64::NEG_INFINITY,
            max_fast_svcs: [f64::NEG_INFINITY; SERVICE_COUNT],
            max_slow_span: f64::NEG_INFINITY,
            max_slow_svcs: [f64::NEG_INFINITY; SERVICE_COUNT],
            non_empty: false,
        }
    }

    #[inline]
    fn cannot_be_dominated_by_any(&self, cost: &ProjectedCost) -> bool {
        if !self.non_empty || self.any_hinge || cost.hinge.is_some() {
            return false;
        }
        // Universal same-world necessary condition: dominating `cost` in every
        // world requires `e.fast <= cost.fast` and `e.slow <= cost.slow`
        // (valid under both shared-world and shared-axis dominance; never
        // reject using cross-world `cost.fast < min_slow`).
        if cost.fast.span_us < self.min_fast_span || cost.slow.span_us < self.min_slow_span {
            return true;
        }
        let c_fast = service_load_components(cost.fast.service_load);
        let c_slow = service_load_components(cost.slow.service_load);
        let mut m = self.active_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if c_fast[i] < self.min_fast_svcs[i] || c_slow[i] < self.min_slow_svcs[i] {
                return true;
            }
        }
        false
    }

    #[inline]
    fn cannot_dominate_any(&self, cost: &ProjectedCost) -> bool {
        if !self.non_empty || self.any_hinge || cost.hinge.is_some() {
            return false;
        }
        if cost.slow.span_us > self.max_slow_span || cost.fast.span_us > self.max_fast_span {
            return true;
        }
        let c_fast = service_load_components(cost.fast.service_load);
        let c_slow = service_load_components(cost.slow.service_load);
        let mut m = self.active_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if c_slow[i] > self.max_slow_svcs[i] || c_fast[i] > self.max_fast_svcs[i] {
                return true;
            }
        }
        false
    }

    #[inline]
    fn record(&mut self, cost: &ProjectedCost) {
        // Missing-rate states can neither dominate nor be dominated under M1f;
        // skipping them keeps the envelope tight for all priced states.
        if !cost.missing().is_empty() {
            return;
        }
        if cost.hinge.is_some() {
            self.any_hinge = true;
        }
        if !cost.slow.span_us.is_nan() {
            self.min_slow_span = self.min_slow_span.min(cost.slow.span_us);
            self.max_slow_span = self.max_slow_span.max(cost.slow.span_us);
        }
        if !cost.fast.span_us.is_nan() {
            self.min_fast_span = self.min_fast_span.min(cost.fast.span_us);
            self.max_fast_span = self.max_fast_span.max(cost.fast.span_us);
        }
        let fast_svcs = service_load_components(cost.fast.service_load);
        let slow_svcs = service_load_components(cost.slow.service_load);
        let mut m = self.active_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let sf = fast_svcs[i];
            let ss = slow_svcs[i];
            if !ss.is_nan() {
                self.min_slow_svcs[i] = self.min_slow_svcs[i].min(ss);
                self.max_slow_svcs[i] = self.max_slow_svcs[i].max(ss);
            }
            if !sf.is_nan() {
                self.min_fast_svcs[i] = self.min_fast_svcs[i].min(sf);
                self.max_fast_svcs[i] = self.max_fast_svcs[i].max(sf);
            }
        }
        self.non_empty = true;
    }
}

use seismic_schedule::identity::{
    BoundaryContract, CanonicalKey, CodeFamilyKey, EvidenceScope,
};
use seismic_schedule::planner::DeviceServiceLoad;
use seismic_schedule::planning::family::{LegalParamDomain, ParamBinding};

use crate::evidence::{EvidenceEnvironment, EvidenceStore, FormationRequest};
use crate::query::formation::{
    combine_group_lower_bounds_incoming, ContinuationContext, FormationExclusionCertificate,
    FormationQuery, FormationStep, ProvedIncumbent,
};
use crate::query::optimize::combine_group_costs_incoming;
use crate::query::projection::{
    compare_projected_cost, compare_projected_cost_masked, compare_projected_cost_masked_no_m1d,
    compare_projected_cost_masked_with_identical_unpriced, project_axis_cached_for_mode,
    service_load_components, span_le_all_worlds, AxisProjection, ChoicePricer, FormationGeometry,
    LowerBoundVector, PointwiseCostRelation, ProjectedChoice, ProjectedCost, ProjectionCache,
    ProjectionQueryMode, TwinWitness, WorldPointCost, ALL_SERVICE_AXES_MASK, SERVICE_COUNT,
};
use crate::query::qualify::{QualifyOutcome, QualifyQuery};
use crate::space::{
    ChoiceCoord, CoupledRefusalKey, CouplingConstraint, FactoredSpace, ResidualDomain,
};
use crate::template::{OccurrenceBindings, RealizationTopology, SpanTemplate, TemplateId};

// ============================================================================
// Public Outcome & Input Types
// ============================================================================

/// One exact surviving non-dominated concrete region witness on the boundary front.
#[derive(Clone, Debug)]
pub struct ProjectedRegionWitness {
    pub coord: ChoiceCoord,
    pub canonical_key: CanonicalKey,
    /// Merged region-level external [`BoundaryContract`] across all active groups.
    pub boundary: BoundaryContract,
    pub cost: ProjectedCost,
    /// Per-axis compact exact-tie provenance retained from [`AxisProjection`].
    pub axis_twins: Vec<Vec<TwinWitness>>,
    /// True iff every active group choice in `coord` is driver-certain
    /// (driver-proved `FormedKernelResources` under `reconcile == true`, or
    /// unconditionally `true` under `reconcile == false` on non-reporting
    /// backends such as Metal/Vulkan/CPU).
    pub all_formed: bool,
}

/// Optimistic lower-bound relaxation `lb(R)` for a live unresolved residual
/// domain (Theorem M1f: strictly separated from concrete feasible witnesses).
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualLowerBound {
    pub topology: u32,
    pub boundary: Option<BoundaryContract>,
    pub lower_bound: LowerBoundVector,
    pub unresolved_code_families: Vec<CodeFamilyKey>,
}

/// Exact outcome of [`SpanSolver::project_boundary_front`].
#[derive(Clone, Debug)]
pub enum BoundaryFrontOutcome {
    /// Exact surviving non-dominated concrete region witnesses (sorted by
    /// ascending nominal wall time, then [`CanonicalKey`]).
    Witnesses(Vec<ProjectedRegionWitness>),
    /// Reconcile-mode outcome when live unresolved residuals remain:
    /// strictly separates proved concrete `formed_witnesses` from optimistic
    /// `lower_bounds` (`lb(D)`) and deduplicated [`FormationRequest`]s.
    NeedsFormation {
        lower_bounds: Vec<ResidualLowerBound>,
        requests: Vec<FormationRequest>,
        formed_witnesses: Vec<ProjectedRegionWitness>,
    },
    /// No legal feasible execution remains in any live residual.
    Infeasible(Vec<String>),
}

/// One span entry participating in a whole-step deduplicated formation pass.
pub struct StepSpanFormationInput<'a> {
    pub span_index: usize,
    pub space: &'a FactoredSpace,
    pub bindings: &'a OccurrenceBindings,
    pub incumbent: Option<&'a ProvedIncumbent>,
    pub continuation: &'a ContinuationContext,
    pub query_mode: ProjectionQueryMode,
}

/// Aggregated whole-step formation outcome deduplicating [`FormationRequest`]s
/// by [`EvidenceScope`] across all shared [`SpanTemplate`] occurrences.
#[derive(Clone, Debug, Default)]
pub struct StepFormationOutcome {
    /// Deduplicated formation requests across all spans, unique per [`EvidenceScope`].
    pub requests: Vec<FormationRequest>,
    /// Per-span sound exclusion certificates.
    pub exclusions: Vec<(usize, Vec<FormationExclusionCertificate>)>,
    /// Spans whose driver facts are settled yet remain incomparable under uncertainty.
    pub uncertain_spans: Vec<(usize, Vec<ChoiceCoord>)>,
    /// Spans that proved infeasible.
    pub infeasible_spans: Vec<(usize, Vec<String>)>,
}

// ============================================================================
// Stateless Facade (`SpanSolver`) & Stateful Session (`FactoredSpanSession`)
// ============================================================================

/// High-level sealed bridge coordinating factored span qualification, exact
/// boundary-front projection, and whole-step deduplicated formation.
pub struct SpanSolver;

impl SpanSolver {
    /// Select the least completable whole witness under [`CanonicalKey`] per
    /// reachable [`BoundaryContract`] class without expanding `∏ |G_g|`.
    pub fn qualify_span(
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        env: Option<&EvidenceEnvironment>,
    ) -> QualifyOutcome {
        QualifyQuery::run(space, evidence, env)
    }

    /// Compute the exact pointwise non-dominated region boundary front over
    /// `space` using cached [`AxisProjection`] + factored `AxisIntervals`
    /// branch-and-bound (NEVER enumerating unpruned `∏ |G_g|`).
    ///
    /// - When `reconcile == true` and any non-excluded live residual contains
    ///   unformed driver facts, returns [`BoundaryFrontOutcome::NeedsFormation`]
    ///   strictly separating concrete `formed_witnesses` from optimistic
    ///   `lower_bounds` and deduplicated [`FormationRequest`]s.
    /// - When `reconcile == false` (or all non-excluded residuals are formed),
    ///   returns [`BoundaryFrontOutcome::Witnesses`].
    #[allow(clippy::too_many_arguments)]
    pub fn project_boundary_front(
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        env: EvidenceEnvironment,
        bindings: &OccurrenceBindings,
        pricer: &dyn ChoicePricer,
        cache: &mut ProjectionCache,
        visibility_hash: u64,
        mode: ProjectionQueryMode,
        reconcile: bool,
        max_pareto_emit: Option<usize>,
    ) -> BoundaryFrontOutcome {
        if space.is_empty() {
            return BoundaryFrontOutcome::Infeasible(vec![
                "factored space has no live residual domains".to_string(),
            ]);
        }

        let template = &space.template;
        let extra_refusals = evidence.coupled_refusals_for(&env, template.id);
        let exclude_incumbent = match mode {
            ProjectionQueryMode::Challenger { incumbent, .. } => Some(incumbent),
            _ => None,
        };

        let mut reject_reasons: Vec<String> = Vec::new();
        let mut projected_residuals: Vec<(&ResidualDomain, &RealizationTopology, Vec<AxisProjection>)> =
            Vec::with_capacity(space.residuals.len());

        for res in &space.residuals {
            if res.is_empty() {
                continue;
            }
            let Some(topo) = template.topology(res.topology) else {
                continue;
            };
            let k = topo.num_axes();
            let mut projections = Vec::with_capacity(k);
            let mut empty_axis = false;
            for g in 0..k {
                let proj = project_axis_cached_for_mode(
                    cache,
                    space,
                    res.topology,
                    g,
                    &res.axes[g],
                    evidence,
                    env,
                    bindings,
                    pricer,
                    visibility_hash,
                    reconcile,
                    mode,
                );
                if proj.rows.is_empty() {
                    reject_reasons.extend(proj.rejected_reasons);
                    empty_axis = true;
                    break;
                }
                projections.push(proj);
            }
            if !empty_axis {
                projected_residuals.push((res, topo, projections));
            }
        }

        if projected_residuals.is_empty() {
            if reject_reasons.is_empty() {
                reject_reasons.push("all axes empty after projection".to_string());
            }
            return BoundaryFrontOutcome::Infeasible(reject_reasons);
        }

        if reconcile {
            // 1. Compute exact concrete formed witnesses strictly from rows with
            //    live driver observations (`FormedKernelResources`).
            let mut formed_witnesses: Vec<InternalWitness> = Vec::new();
            for (res, topo, projections) in &projected_residuals {
                let formed_rows: Vec<Vec<&ProjectedChoice>> = projections
                    .iter()
                    .map(|p| {
                        p.rows
                            .iter()
                            .filter(|r| r.has_driver_observation())
                            .collect()
                    })
                    .collect();
                if formed_rows.iter().any(Vec::is_empty) {
                    continue;
                }
                collect_residual_pareto_front(
                    template,
                    space,
                    res,
                    topo,
                    &formed_rows,
                    evidence,
                    &env,
                    bindings,
                    &extra_refusals,
                    exclude_incumbent,
                    mode,
                    &mut formed_witnesses,
                );
            }
            finalize_witness_order(&mut formed_witnesses);

            // 2. Inspect every live residual containing any unformed row:
            //    strictly exclude against concrete formed witnesses when sound;
            //    otherwise emit `ResidualLowerBound` + diagonal/off-diagonal
            //    `FormationRequest`s (deduplicated by `EvidenceScope`).
            let mut lower_bounds: Vec<ResidualLowerBound> = Vec::new();
            let mut requests: Vec<FormationRequest> = Vec::new();
            let mut seen_scopes: HashSet<EvidenceScope> = HashSet::new();

            for (res, topo, projections) in &projected_residuals {
                let has_any_unformed = projections
                    .iter()
                    .any(|p| p.rows.iter().any(|r| !r.has_driver_observation()));
                if !has_any_unformed {
                    continue;
                }
                let k = topo.num_axes();
                let axis_floors: Vec<LowerBoundVector> = projections
                    .iter()
                    .map(|p| p.optimistic_floor().expect("non-empty projection"))
                    .collect();
                let min_bytes: u64 = projections
                    .iter()
                    .map(|p| {
                        p.rows
                            .iter()
                            .map(|r| r.cost.materialized_bytes)
                            .min()
                            .unwrap_or(0)
                    })
                    .fold(0u64, u64::saturating_add);
                let min_launches: u32 = projections
                    .iter()
                    .map(|p| p.rows.iter().map(|r| r.cost.launch_count).min().unwrap_or(0))
                    .fold(0u32, u32::saturating_add);
                let min_total_svc: f64 = projections
                    .iter()
                    .map(|p| {
                        p.rows
                            .iter()
                            .map(|r| r.cost.fast.total_service_us)
                            .fold(f64::INFINITY, f64::min)
                    })
                    .sum();
                let residual_lb = combine_group_lower_bounds_incoming(&topo.incoming, &axis_floors);
                let axis_any_ext: Vec<bool> = projections
                    .iter()
                    .map(|p| {
                        p.rows
                            .iter()
                            .any(|r| r.cost.nominal.service_load.extrapolated_working_set)
                    })
                    .collect();
                let axis_all_ext: Vec<bool> = projections
                    .iter()
                    .map(|p| {
                        p.rows
                            .iter()
                            .all(|r| r.cost.nominal.service_load.extrapolated_working_set)
                    })
                    .collect();
                let res_any_ext = axis_any_ext.iter().any(|&v| v);
                let res_all_ext = axis_all_ext.iter().any(|&v| v);

                // Compute common merged boundary if every axis has a single boundary class.
                let common_boundary = common_residual_boundary(projections);

                if let Some(ref cb) = common_boundary {
                    if is_lb_strictly_dominated_by_formed(
                        &formed_witnesses,
                        cb,
                        residual_lb,
                        min_bytes,
                        min_launches,
                        min_total_svc,
                        res_any_ext,
                        res_all_ext,
                    ) {
                        continue;
                    }
                }

                // Collect non-excluded unresolved rows per axis.
                let mut unresolved_per_axis: Vec<Vec<&ProjectedChoice>> = vec![Vec::new(); k];
                let mut fallback_per_axis: Vec<Option<(u32, ParamBinding)>> = vec![None; k];
                let mut unresolved_cfs: Vec<CodeFamilyKey> = Vec::new();
                let mut seen_cf_in_res: HashSet<CodeFamilyKey> = HashSet::new();

                for g in 0..k {
                    fallback_per_axis[g] = projections[g]
                        .rows
                        .iter()
                        .find(|r| r.has_driver_observation())
                        .or_else(|| projections[g].rows.first())
                        .map(|r| (r.family_idx, r.param));
                    let mut seen_cf_param: HashSet<(CodeFamilyKey, ParamBinding)> = HashSet::new();
                    let other_any_ext = axis_any_ext
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| i != g && v);
                    let other_all_ext = axis_all_ext
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| i != g && v);

                    for row in &projections[g].rows {
                        if row.has_driver_observation()
                            || evidence.is_driver_settled(&env, row.code_family, row.param)
                        {
                            continue;
                        }
                        if let Some(ref cb) = common_boundary {
                            let mut row_floors = axis_floors.clone();
                            row_floors[g] = row.cost.optimistic_lb();
                            let row_lb =
                                combine_group_lower_bounds_incoming(&topo.incoming, &row_floors);
                            let row_ext = row.cost.nominal.service_load.extrapolated_working_set;
                            if is_lb_strictly_dominated_by_formed(
                                &formed_witnesses,
                                cb,
                                row_lb,
                                min_bytes,
                                min_launches,
                                min_total_svc,
                                row_ext || other_any_ext,
                                row_ext || other_all_ext,
                            ) {
                                continue;
                            }
                        }
                        if seen_cf_in_res.insert(row.code_family) {
                            unresolved_cfs.push(row.code_family);
                        }
                        if seen_cf_param.insert((row.code_family, row.param)) {
                            unresolved_per_axis[g].push(row);
                        }
                    }
                }

                let max_unres = unresolved_per_axis.iter().map(Vec::len).max().unwrap_or(0);
                if max_unres == 0 {
                    continue;
                }

                // Only emit `ResidualLowerBound` when at least one unresolved row in this
                // residual admits a legal completion (prevents stalling formation with
                // `NeedsFormation { lower_bounds: [..], requests: [] }` when every
                // completion in the residual is coupled-refused).
                let mut any_legal_unresolved = false;

                // Diagonal batching pass (`O(max_g |unresolved_g|)` seeds!).
                let mut covered: Vec<Vec<bool>> = unresolved_per_axis
                    .iter()
                    .map(|v| vec![false; v.len()])
                    .collect();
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
                    if is_legal_coord(template, res, space, evidence, &env, &coord) {
                        for g in 0..k {
                            if t < unresolved_per_axis[g].len() {
                                let row = unresolved_per_axis[g][t];
                                covered[g][t] = true;
                                any_legal_unresolved = true;
                                push_unique_scope_request(
                                    template.id,
                                    &env,
                                    row,
                                    &coord,
                                    &mut seen_scopes,
                                    &mut requests,
                                );
                            }
                        }
                    }
                }

                // Off-diagonal recovery when a diagonal seed hit a coupled refusal.
                for g in 0..k {
                    for (idx, row) in unresolved_per_axis[g].iter().enumerate() {
                        if covered[g][idx] {
                            continue;
                        }
                        if let Some(coord) = find_legal_completion(
                            template,
                            res,
                            projections,
                            space,
                            evidence,
                            &env,
                            &extra_refusals,
                            g,
                            (row.family_idx, row.param),
                        ) {
                            covered[g][idx] = true;
                            any_legal_unresolved = true;
                            push_unique_scope_request(
                                template.id,
                                &env,
                                row,
                                &coord,
                                &mut seen_scopes,
                                &mut requests,
                            );
                        }
                    }
                }

                if any_legal_unresolved {
                    debug_assert!(
                        !requests.is_empty(),
                        "invariant violation: legal unresolved completion must produce or share a live formation request"
                    );
                    lower_bounds.push(ResidualLowerBound {
                        topology: res.topology,
                        boundary: common_boundary,
                        lower_bound: residual_lb,
                        unresolved_code_families: unresolved_cfs,
                    });
                }
            }

            let mut out_formed = into_public_witnesses(formed_witnesses, max_pareto_emit);
            if !requests.is_empty() || !lower_bounds.is_empty() {
                return BoundaryFrontOutcome::NeedsFormation {
                    lower_bounds,
                    requests,
                    formed_witnesses: out_formed,
                };
            }
            if out_formed.is_empty() {
                if reject_reasons.is_empty() {
                    reject_reasons
                        .push("no legal formed execution survived constraints and exclusions".into());
                }
                return BoundaryFrontOutcome::Infeasible(reject_reasons);
            }
            out_formed.shrink_to_fit();
            return BoundaryFrontOutcome::Witnesses(out_formed);
        }

        // Non-reconcile mode: compute exact pointwise non-dominated region boundary
        // front across all surviving projected rows (preserving Theorem M1f
        // driver-certainty & coupling rules).
        let mut witnesses: Vec<InternalWitness> = Vec::new();
        for (res, topo, projections) in &projected_residuals {
            let all_rows: Vec<Vec<&ProjectedChoice>> = projections
                .iter()
                .map(|p| p.rows.iter().collect())
                .collect();
            collect_residual_pareto_front(
                template,
                space,
                res,
                topo,
                &all_rows,
                evidence,
                &env,
                bindings,
                &extra_refusals,
                exclude_incumbent,
                mode,
                &mut witnesses,
            );
        }
        finalize_witness_order(&mut witnesses);

        if witnesses.is_empty() {
            if reject_reasons.is_empty() {
                reject_reasons.push("no legal execution survived constraints and exclusions".into());
            }
            return BoundaryFrontOutcome::Infeasible(reject_reasons);
        }

        BoundaryFrontOutcome::Witnesses(into_public_witnesses(witnesses, max_pareto_emit))
    }

    /// Run [`FormationQuery::step`] across an entire step graph's spans,
    /// deduplicating emitted [`FormationRequest`]s by [`EvidenceScope`] across
    /// all repeated [`SpanTemplate`] occurrences (e.g. 24 GDN & 8 Attention
    /// layers) in one call.
    ///
    /// Identical cold spans (matching exact `(template.id, residuals,
    /// constraints, bindings, query_mode)` with no per-layer incumbent and empty
    /// continuation) memoize their exact [`FormationStep`] and replay its
    /// per-span outputs (`exclusions`, `uncertain_spans`, `infeasible_spans`)
    /// so no `span_index` is ever silently omitted.
    pub fn compute_formation_step(
        spans: &[StepSpanFormationInput<'_>],
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        pricer: &dyn ChoicePricer,
    ) -> StepFormationOutcome {
        #[derive(Clone, PartialEq, Eq, Hash)]
        struct FormationMemoKey {
            template_id: TemplateId,
            residuals: Vec<ResidualDomain>,
            constraints: Vec<CouplingConstraint>,
            bindings: OccurrenceBindings,
            query_mode: ProjectionQueryMode,
        }

        let mut outcome = StepFormationOutcome::default();
        let mut seen_scopes: HashSet<EvidenceScope> = HashSet::new();
        let mut memo: HashMap<FormationMemoKey, FormationStep> = HashMap::new();

        for input in spans {
            let can_memo = input.incumbent.is_none()
                && input.continuation.prefix == LowerBoundVector::zero()
                && input.continuation.suffixes.len() == 1
                && input.continuation.suffixes[0] == LowerBoundVector::zero();

            let step = if can_memo {
                let key = FormationMemoKey {
                    template_id: input.space.template.id,
                    residuals: input.space.residuals.clone(),
                    constraints: input.space.constraints.clone(),
                    bindings: input.bindings.clone(),
                    query_mode: input.query_mode,
                };
                memo.entry(key)
                    .or_insert_with(|| {
                        FormationQuery::step(
                            input.space,
                            evidence,
                            env,
                            input.bindings,
                            pricer,
                            input.incumbent,
                            input.continuation,
                            input.query_mode,
                        )
                    })
                    .clone()
            } else {
                FormationQuery::step(
                    input.space,
                    evidence,
                    env,
                    input.bindings,
                    pricer,
                    input.incumbent,
                    input.continuation,
                    input.query_mode,
                )
            };

            match step {
                FormationStep::NeedsEvidence {
                    requests,
                    exclusions,
                } => {
                    for req in requests {
                        if seen_scopes.insert(req.scope.clone()) {
                            outcome.requests.push(req);
                        }
                    }
                    if !exclusions.is_empty() {
                        outcome.exclusions.push((input.span_index, exclusions));
                    }
                }
                FormationStep::Resolved { exclusions } => {
                    if !exclusions.is_empty() {
                        outcome.exclusions.push((input.span_index, exclusions));
                    }
                }
                FormationStep::SettledWithUncertainty {
                    live_witnesses,
                    exclusions,
                } => {
                    outcome
                        .uncertain_spans
                        .push((input.span_index, live_witnesses));
                    if !exclusions.is_empty() {
                        outcome.exclusions.push((input.span_index, exclusions));
                    }
                }
                FormationStep::Infeasible(reasons) => {
                    outcome.infeasible_spans.push((input.span_index, reasons));
                }
            }
        }

        outcome
    }
}

/// Stateful per-step factored span session owning [`EvidenceEnvironment`] and
/// the cross-layer [`ProjectionCache`].
#[derive(Clone, Debug)]
pub struct FactoredSpanSession {
    env: EvidenceEnvironment,
    cache: ProjectionCache,
}

impl FactoredSpanSession {
    pub fn new(env: EvidenceEnvironment) -> Self {
        Self {
            env,
            cache: ProjectionCache::new(),
        }
    }

    #[inline]
    pub fn env(&self) -> EvidenceEnvironment {
        self.env
    }

    #[inline]
    pub fn cache(&self) -> &ProjectionCache {
        &self.cache
    }

    #[inline]
    pub fn cache_mut(&mut self) -> &mut ProjectionCache {
        &mut self.cache
    }

    pub fn qualify_span(
        &self,
        space: &FactoredSpace,
        evidence: &EvidenceStore,
    ) -> QualifyOutcome {
        SpanSolver::qualify_span(space, evidence, Some(&self.env))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project_boundary_front(
        &mut self,
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        bindings: &OccurrenceBindings,
        pricer: &dyn ChoicePricer,
        visibility_hash: u64,
        mode: ProjectionQueryMode,
        reconcile: bool,
        max_pareto_emit: Option<usize>,
    ) -> BoundaryFrontOutcome {
        SpanSolver::project_boundary_front(
            space,
            evidence,
            self.env,
            bindings,
            pricer,
            &mut self.cache,
            visibility_hash,
            mode,
            reconcile,
            max_pareto_emit,
        )
    }

    pub fn compute_formation_step(
        &self,
        spans: &[StepSpanFormationInput<'_>],
        evidence: &EvidenceStore,
        pricer: &dyn ChoicePricer,
    ) -> StepFormationOutcome {
        SpanSolver::compute_formation_step(spans, evidence, &self.env, pricer)
    }
}

// ============================================================================
// Exact Multi-Axis Factored Pareto Front Solver (Sequential Convolution +
// AxisIntervals Range Branch-and-Bound)
// ============================================================================

/// Internal region witness retaining driver-certainty fate and exact
/// missing-rate axis choices for M1f contextual dominance across witnesses.
struct InternalWitness {
    coord: ChoiceCoord,
    canonical_key: CanonicalKey,
    boundary: BoundaryContract,
    cost: ProjectedCost,
    axis_twins: Vec<Vec<TwinWitness>>,
    all_driver_certain: bool,
    /// Per-axis `(code_family, formation_geometry)` fate for driver-uncertain
    /// axes (empty whenever `all_driver_certain == true`, which is guaranteed
    /// on all non-reconcile backends).
    uncertain_fates: Vec<(usize, CodeFamilyKey, FormationGeometry)>,
    /// Sorted `(axis, family_idx, param)` choices for every axis whose row had
    /// non-empty `cost.missing()`. Empty whenever `cost.missing().is_empty()`.
    missing_choices: Vec<(usize, u32, ParamBinding)>,
}

/// Augmented 1D segment tree over one axis's surviving [`ProjectedChoice`] rows
/// for exact `O(log m)` range lower-bound pruning during Pareto convolution.
struct ParetoAxisTree {
    len: usize,
    tree: Vec<ParetoAxisNode>,
}

#[derive(Clone, Copy)]
struct ParetoAxisNode {
    fast_lb: LowerBoundVector,
    min_bytes: u64,
    min_launches: u32,
    min_total_svc: f64,
    any_missing: bool,
    any_hinge: bool,
    any_extrapolated: bool,
    all_extrapolated: bool,
}

impl ParetoAxisNode {
    fn from_row(row: &ProjectedChoice) -> Self {
        let ext = row.cost.nominal.service_load.extrapolated_working_set;
        Self {
            fast_lb: row.cost.fast.lower_bound_vector(),
            min_bytes: row.cost.materialized_bytes,
            min_launches: row.cost.launch_count,
            min_total_svc: row
                .cost
                .fast
                .total_service_us
                .min(row.cost.nominal.total_service_us),
            any_missing: !row.cost.missing().is_empty(),
            any_hinge: row.cost.hinge.is_some(),
            any_extrapolated: ext,
            all_extrapolated: ext,
        }
    }

    fn merge(a: Self, b: Self) -> Self {
        Self {
            fast_lb: a.fast_lb.union(b.fast_lb),
            min_bytes: a.min_bytes.min(b.min_bytes),
            min_launches: a.min_launches.min(b.min_launches),
            min_total_svc: a.min_total_svc.min(b.min_total_svc),
            any_missing: a.any_missing || b.any_missing,
            any_hinge: a.any_hinge || b.any_hinge,
            any_extrapolated: a.any_extrapolated || b.any_extrapolated,
            all_extrapolated: a.all_extrapolated && b.all_extrapolated,
        }
    }
}

impl ParetoAxisTree {
    fn build(rows: &[&ProjectedChoice]) -> Self {
        let len = rows.len();
        if len == 0 {
            return Self {
                len: 0,
                tree: Vec::new(),
            };
        }
        let mut size = 1usize;
        while size < len {
            size <<= 1;
        }
        let dummy = ParetoAxisNode::from_row(rows[0]);
        let mut tree = vec![dummy; 2 * size];
        for (i, &row) in rows.iter().enumerate() {
            tree[size + i] = ParetoAxisNode::from_row(row);
        }
        for i in len..size {
            tree[size + i] = ParetoAxisNode::from_row(rows[len - 1]);
        }
        for i in (1..size).rev() {
            tree[i] = ParetoAxisNode::merge(tree[2 * i], tree[2 * i + 1]);
        }
        Self { len, tree }
    }

    #[inline]
    fn query(&self, lo: usize, hi: usize) -> ParetoAxisNode {
        debug_assert!(lo <= hi && hi < self.len);
        let size = self.tree.len() / 2;
        let mut l = lo + size;
        let mut r = hi + size;
        let mut acc: Option<ParetoAxisNode> = None;
        while l <= r {
            if (l & 1) == 1 {
                acc = Some(match acc {
                    None => self.tree[l],
                    Some(prev) => ParetoAxisNode::merge(prev, self.tree[l]),
                });
                l += 1;
            }
            if (r & 1) == 0 {
                acc = Some(match acc {
                    None => self.tree[r],
                    Some(prev) => ParetoAxisNode::merge(prev, self.tree[r]),
                });
                if r == 0 {
                    break;
                }
                r -= 1;
            }
            l >>= 1;
            r >>= 1;
        }
        acc.expect("non-empty inclusive query range")
    }
}

/// Prefix state during sequential exact Pareto convolution over topologically
/// ordered groups.
#[derive(Clone)]
struct PrefixFrontState<'a> {
    /// Selected rows indexed by original axis slot (`None` for not-yet-visited slots).
    rows: Vec<Option<&'a ProjectedChoice>>,
    /// Per-axis finish times `(nom, fast, slow)` for already-visited axes.
    finish_nom: Vec<f64>,
    finish_fast: Vec<f64>,
    finish_slow: Vec<f64>,
    cost: ProjectedCost,
    boundary: BoundaryContract,
    all_driver_certain: bool,
    deterministic: bool,
    uncertain_fates: Vec<(usize, CodeFamilyKey, FormationGeometry)>,
    /// Sorted `(axis, family_idx, param)` choices for every visited axis whose
    /// row had non-empty `cost.missing()`. Empty when all visited axes are clean.
    missing_choices: Vec<(usize, u32, ParamBinding)>,
}

#[inline]
fn extend_missing_choices<'m>(
    prefix_mc: &'m [(usize, u32, ParamBinding)],
    cur_axis: usize,
    row: &ProjectedChoice,
) -> Cow<'m, [(usize, u32, ParamBinding)]> {
    if row.cost.missing().is_empty() {
        Cow::Borrowed(prefix_mc)
    } else {
        let mut mc = Vec::with_capacity(prefix_mc.len() + 1);
        mc.extend_from_slice(prefix_mc);
        let pos = mc.partition_point(|&(g, _, _)| g < cur_axis);
        mc.insert(pos, (cur_axis, row.family_idx, row.param));
        Cow::Owned(mc)
    }
}

#[inline]
fn hash_missing_choices(mc: &[(usize, u32, ParamBinding)]) -> u64 {
    if mc.is_empty() {
        return 0;
    }
    let mut h = FnvHasher(0xcbf2_9ce4_8422_2325);
    h.write_usize(mc.len());
    for &(g, fi, param) in mc {
        h.write_usize(g);
        h.write_u32(fi);
        param.hash(&mut h);
    }
    let v = h.finish();
    if v == 0 { 1 } else { v }
}

/// Exact pointwise cost comparison partitioned by the `missing_choices` quotient
/// within a single topology: two states are comparable iff they selected the
/// exact same `(axis, family_idx, param)` on every axis with non-empty `missing()`.
#[inline]
fn compare_costs_in_missing_quotient(
    a_cost: &ProjectedCost,
    a_missing_choices: &[(usize, u32, ParamBinding)],
    b_cost: &ProjectedCost,
    b_missing_choices: &[(usize, u32, ParamBinding)],
    active_mask: u16,
) -> PointwiseCostRelation {
    if a_missing_choices != b_missing_choices {
        return PointwiseCostRelation::DoesNotDominate;
    }
    if a_missing_choices.is_empty() {
        compare_projected_cost_masked(a_cost, b_cost, active_mask)
    } else {
        compare_projected_cost_masked_with_identical_unpriced(a_cost, b_cost, active_mask)
    }
}

/// Unified compositional dominance order over two composed axis-row sequences
/// `a` and `b` sharing the exact same visited topological prefix `visited_order`
/// within `topo` (Theorem M1f + Astra `m2uts4`):
///
/// 1. Complete live-cut max-plus induction along `topo.incoming` guarantees
///    `finish_A(p; θ) <= finish_B(p; θ)` for every live predecessor `p ∈ live_preds`
///    and `span_A(θ) <= span_B(θ)` across ALL worlds `θ ∈ Θ` (allowing genuinely
///    hidden finished branches to be subsumed by `finish_A_slow[g] <= span_B_fast`).
/// 2. Algebraic shared-axis cancellation (`S = {g : ptr::eq(a_g, b_g)}`, `D = V \ S`):
///    because per-axis `DeviceServiceLoad` terms are purely additive functions of
///    `(row_g, θ)` with zero predecessor-dependent cache/contention state, shared
///    axes `S` cancel identically on all additive channels, `total_service_us`,
///    `materialized_bytes`, and `launch_count`.
/// 3. IEEE-754 binary64 reassociation safety: for `|D| == 1` (or pointwise-ordered
///    `D`), fixed-order `+` monotonicity holds with zero rounding slack; for `|D| >= 2`
///    with cross-axis trade-offs, a conservative `2 * |V| * eps * (|A_slow| + |B_fast|)`
///    rounding allowance prevents binary64 reassociation inversions.
/// 4. Never applies an M1d wall shortcut from `D` alone (shared axes `S` can tie
///    composed `span_us`), preserving secondary tie-breakers whenever reachable.
#[allow(clippy::too_many_arguments)]
fn compare_composed_rows_exact<'a>(
    topo: &RealizationTopology,
    visited_order: &[usize],
    live_preds: &[usize],
    a_row: impl Fn(usize) -> &'a ProjectedChoice,
    a_cost: &ProjectedCost,
    a_missing_choices: &[(usize, u32, ParamBinding)],
    b_row: impl Fn(usize) -> &'a ProjectedChoice,
    b_cost: &ProjectedCost,
    b_missing_choices: &[(usize, u32, ParamBinding)],
    active_mask: u16,
) -> PointwiseCostRelation {
    if a_missing_choices != b_missing_choices {
        return PointwiseCostRelation::DoesNotDominate;
    }
    // Preserve structural uncertainty flags across continuations.
    let a_load = a_cost.nominal.service_load;
    let b_load = b_cost.nominal.service_load;
    if (a_load.unresolved_inclusive_memory && !b_load.unresolved_inclusive_memory)
        || (a_load.serialize_workgroup && !b_load.serialize_workgroup)
        || (a_cost.slow.service_load.serialize_workgroup
            && !b_cost.slow.service_load.serialize_workgroup)
        || (a_load.extrapolated_working_set != b_load.extrapolated_working_set)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }
    // Universal O(1) necessary 3-point span check.
    if !(a_cost.fast.span_us <= b_cost.fast.span_us
        && a_cost.nominal.span_us <= b_cost.nominal.span_us
        && a_cost.slow.span_us <= b_cost.slow.span_us)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }

    let uncertain = a_cost.has_uncertainty() || b_cost.has_uncertainty();
    let direct = compare_costs_in_missing_quotient(
        a_cost,
        a_missing_choices,
        b_cost,
        b_missing_choices,
        active_mask,
    );

    // When `live_preds` is empty (or costs are deterministic, so the caller's
    // 3-point live-pred check is already exact), return any direct hit in O(1).
    if direct != PointwiseCostRelation::DoesNotDominate && (live_preds.is_empty() || !uncertain) {
        return direct;
    }

    // Hinge curves require whole-curve comparison (handled by `direct`).
    if a_cost.hinge.is_some() || b_cost.hinge.is_some() {
        return if direct != PointwiseCostRelation::DoesNotDominate && live_preds.is_empty() {
            direct
        } else {
            PointwiseCostRelation::DoesNotDominate
        };
    }

    let k = topo.num_axes();
    // Stack-allocated fast path for all realistic span sizes (`k <= 32`) — zero heap allocs
    // inside the online Pareto dominance loop!
    let mut diff_buf = [0usize; 32];
    let mut diff_len = 0usize;
    let mut diff_vec: Vec<usize> = Vec::new();
    for &g in visited_order {
        if !std::ptr::eq(a_row(g), b_row(g)) {
            if k <= 32 {
                diff_buf[diff_len] = g;
                diff_len += 1;
            } else {
                diff_vec.push(g);
            }
        }
    }
    let diff_axes: &[usize] = if k <= 32 {
        &diff_buf[..diff_len]
    } else {
        &diff_vec
    };
    if diff_axes.is_empty() {
        return PointwiseCostRelation::ExactTie;
    }
    // If no axes are shared AND `direct` already failed, cancellation cannot help.
    if diff_axes.len() == visited_order.len() && direct == PointwiseCostRelation::DoesNotDominate {
        return PointwiseCostRelation::DoesNotDominate;
    }

    // Complete live-cut max-plus finish-time induction along `visited_order`.
    let mut a_fn_arr = [0.0f64; 32];
    let mut a_ff_arr = [0.0f64; 32];
    let mut a_fs_arr = [0.0f64; 32];
    let mut b_fn_arr = [0.0f64; 32];
    let mut b_ff_arr = [0.0f64; 32];
    let mut b_fs_arr = [0.0f64; 32];
    let mut fl_arr = [false; 32];
    let (mut a_fn_v, mut a_ff_v, mut a_fs_v, mut b_fn_v, mut b_ff_v, mut b_fs_v, mut fl_v) =
        if k > 32 {
            (
                vec![0.0f64; k],
                vec![0.0f64; k],
                vec![0.0f64; k],
                vec![0.0f64; k],
                vec![0.0f64; k],
                vec![0.0f64; k],
                vec![false; k],
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
    let (a_fn, a_ff, a_fs, b_fn, b_ff, b_fs, finish_le): (
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [bool],
    ) = if k <= 32 {
        (
            &mut a_fn_arr[..k],
            &mut a_ff_arr[..k],
            &mut a_fs_arr[..k],
            &mut b_fn_arr[..k],
            &mut b_ff_arr[..k],
            &mut b_fs_arr[..k],
            &mut fl_arr[..k],
        )
    } else {
        (
            &mut a_fn_v,
            &mut a_ff_v,
            &mut a_fs_v,
            &mut b_fn_v,
            &mut b_ff_v,
            &mut b_fs_v,
            &mut fl_v,
        )
    };

    for &g in visited_order {
        let preds = topo.incoming.get(g).map(|s| s.as_ref()).unwrap_or(&[]);
        let mut asn = 0.0f64;
        let mut asf = 0.0f64;
        let mut ass = 0.0f64;
        let mut bsn = 0.0f64;
        let mut bsf = 0.0f64;
        let mut bss = 0.0f64;
        let mut preds_le = true;
        for &p in preds {
            asn = asn.max(a_fn[p]);
            asf = asf.max(a_ff[p]);
            ass = ass.max(a_fs[p]);
            bsn = bsn.max(b_fn[p]);
            bsf = bsf.max(b_ff[p]);
            bss = bss.max(b_fs[p]);
            preds_le &= finish_le[p];
        }
        let ra = a_row(g);
        let rb = b_row(g);
        a_fn[g] = asn + ra.cost.nominal.span_us;
        a_ff[g] = asf + ra.cost.fast.span_us;
        a_fs[g] = ass + ra.cost.slow.span_us;
        b_fn[g] = bsn + rb.cost.nominal.span_us;
        b_ff[g] = bsf + rb.cost.fast.span_us;
        b_fs[g] = bss + rb.cost.slow.span_us;

        let same_row = std::ptr::eq(ra, rb);
        let row_le = same_row || span_le_all_worlds(&ra.cost, &rb.cost);
        finish_le[g] = (preds_le && row_le)
            || (a_fs[g] <= b_ff[g] && a_fn[g] <= b_fn[g] && a_ff[g] <= b_ff[g]);
    }

    // Live cut: every axis observable by any unvisited successor MUST satisfy `finish_le[p]`.
    for &p in live_preds {
        if !finish_le[p] {
            return PointwiseCostRelation::DoesNotDominate;
        }
    }
    // If `direct` already succeeded and we only needed world-universal live-cut confirmation:
    if direct != PointwiseCostRelation::DoesNotDominate {
        return direct;
    }

    // Makespan (`span_us = max_{g ∈ V} finish[g]`): every visited axis must either
    // satisfy `finish_le[g]` or be strictly hidden under `b_cost.fast.span_us`.
    for &g in visited_order {
        if !finish_le[g] && !(a_fs[g] <= b_cost.fast.span_us) {
            return PointwiseCostRelation::DoesNotDominate;
        }
    }

    // Shared-axis algebraic cancellation on differing axes `D` (here `0 < |D| < |V|`).
    // Tie-breakers (`materialized_bytes`, `launch_count`) must be ordered because
    // shared axes `S` can tie `span_us` (never rely on M1d shortcut from `D` alone).
    if a_cost.materialized_bytes > b_cost.materialized_bytes
        || a_cost.launch_count > b_cost.launch_count
    {
        return PointwiseCostRelation::DoesNotDominate;
    }

    let mut diff_a = a_row(diff_axes[0]).cost.clone();
    let mut diff_b = b_row(diff_axes[0]).cost.clone();
    for &g in &diff_axes[1..] {
        diff_a = diff_a.combine_parallel(&a_row(g).cost);
        diff_b = diff_b.combine_parallel(&b_row(g).cost);
    }

    // If `serialize_workgroup` is active on the composed prefix, `shared_us` depends
    // monotonically on `(dram, l2, ws, smem, lsu)` of `S + D`; require all 5 inputs
    // ordered on `D`.
    const SHARED_INPUT_BITS: u16 = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8);
    let diff_mask = if a_load.serialize_workgroup
        || b_load.serialize_workgroup
        || a_cost.slow.service_load.serialize_workgroup
        || b_cost.slow.service_load.serialize_workgroup
    {
        (active_mask | SHARED_INPUT_BITS) & ALL_SERVICE_AXES_MASK
    } else {
        active_mask
    };

    // Compare `diff_a` vs `diff_b` on all active service channels. Keep `diff_a.span_us`
    // intact when `diff_a.span <= diff_b.span` so axis 9 (`occupied_sm_us`) can use
    // `span_prov_valid`; neutralize span only when `diff_a.span > diff_b.span` on a
    // hidden branch (whose composed makespan `span_A <= span_B` was proved above).
    let diff_rel = if diff_a.fast.span_us <= diff_b.fast.span_us
        && diff_a.nominal.span_us <= diff_b.nominal.span_us
        && diff_a.slow.span_us <= diff_b.slow.span_us
    {
        compare_projected_cost_masked_no_m1d(&diff_a, &diff_b, diff_mask)
    } else {
        let mut da0 = diff_a.clone();
        let mut db0 = diff_b.clone();
        da0.fast.span_us = 0.0;
        da0.nominal.span_us = 0.0;
        da0.slow.span_us = 0.0;
        db0.fast.span_us = 0.0;
        db0.nominal.span_us = 0.0;
        db0.slow.span_us = 0.0;
        compare_projected_cost_masked_no_m1d(&da0, &db0, diff_mask)
    };
    if diff_rel == PointwiseCostRelation::DoesNotDominate {
        return PointwiseCostRelation::DoesNotDominate;
    }

    // Verify `total_service_us` tie-breaker on `D` (since `diff_rel` may have used
    // `diff_a`'s local M1d shortcut when `diff_a.span < diff_b.span`).
    if !(diff_a.fast.total_service_us <= diff_b.fast.total_service_us
        && diff_a.nominal.total_service_us <= diff_b.nominal.total_service_us
        && diff_a.slow.total_service_us <= diff_b.slow.total_service_us)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }

    // IEEE-754 binary64 reassociation safety (Astra `m2uts4`):
    // When `|D| >= 2` and any differing axis trades off (`a_g > b_g` on some channel),
    // fixed-order floating-point summation across intervening shared axes `S` can
    // round differently by up to `~|V| * eps_mach * scale`. Require conservative
    // separation on every channel (and `total_service_us`) that traded off across `D`.
    if diff_axes.len() >= 2 {
        let n_scale = 2.0 * (visited_order.len() as f64) * f64::EPSILON;
        let da_slow = service_load_components(diff_a.slow.service_load);
        let db_fast = service_load_components(diff_b.fast.service_load);
        let a_tot_s = service_load_components(a_cost.slow.service_load);
        let b_tot_f = service_load_components(b_cost.fast.service_load);
        let mut m = diff_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let any_axis_gt = diff_axes.iter().any(|&g| {
                let ra = &a_row(g).cost;
                let rb = &b_row(g).cost;
                service_load_components(ra.fast.service_load)[i]
                    > service_load_components(rb.fast.service_load)[i]
                    || service_load_components(ra.nominal.service_load)[i]
                        > service_load_components(rb.nominal.service_load)[i]
                    || service_load_components(ra.slow.service_load)[i]
                        > service_load_components(rb.slow.service_load)[i]
            });
            if any_axis_gt {
                let eps = n_scale * (a_tot_s[i].abs() + b_tot_f[i].abs());
                if da_slow[i] + eps > db_fast[i] {
                    return PointwiseCostRelation::DoesNotDominate;
                }
            }
        }
        let any_tot_gt = diff_axes.iter().any(|&g| {
            let ra = &a_row(g).cost;
            let rb = &b_row(g).cost;
            ra.fast.total_service_us > rb.fast.total_service_us
                || ra.nominal.total_service_us > rb.nominal.total_service_us
                || ra.slow.total_service_us > rb.slow.total_service_us
        });
        if any_tot_gt {
            let eps = n_scale
                * (a_cost.slow.total_service_us.abs() + b_cost.fast.total_service_us.abs());
            if diff_a.slow.total_service_us + eps > diff_b.fast.total_service_us {
                return PointwiseCostRelation::DoesNotDominate;
            }
        }
    }

    // Strictness classification (M1d wall shortcut was disabled inside `diff_rel`, so
    // `diff_rel == StrictlyDominates` proves secondary tie-breakers strictly improved
    // in EVERY world `θ ∈ Θ`!).
    let diff_tot_eps = if diff_axes.len() >= 2 {
        2.0 * (visited_order.len() as f64)
            * f64::EPSILON
            * (a_cost.slow.total_service_us.abs() + b_cost.fast.total_service_us.abs())
    } else {
        0.0
    };
    let strict_tie_breaker = (diff_axes.len() == 1
        && diff_rel == PointwiseCostRelation::StrictlyDominates)
        || a_cost.materialized_bytes < b_cost.materialized_bytes
        || (a_cost.materialized_bytes == b_cost.materialized_bytes
            && a_cost.launch_count < b_cost.launch_count)
        || (a_cost.materialized_bytes == b_cost.materialized_bytes
            && a_cost.launch_count == b_cost.launch_count
            && diff_a.slow.total_service_us + diff_tot_eps < diff_b.fast.total_service_us);
    if strict_tie_breaker {
        return PointwiseCostRelation::StrictlyDominates;
    }
    match diff_rel {
        PointwiseCostRelation::ExactTie
            if a_cost.fast.span_us == b_cost.fast.span_us
                && a_cost.nominal.span_us == b_cost.nominal.span_us
                && a_cost.slow.span_us == b_cost.slow.span_us
                && a_cost.materialized_bytes == b_cost.materialized_bytes
                && a_cost.launch_count == b_cost.launch_count =>
        {
            PointwiseCostRelation::ExactTie
        }
        _ => PointwiseCostRelation::WeaklyDominates,
    }
}

#[inline]
fn is_cost_deterministic_clean(cost: &ProjectedCost) -> bool {
    cost.hinge.is_none() && cost.missing().is_empty() && !cost.has_uncertainty()
}

#[allow(clippy::too_many_arguments)]
fn collect_residual_pareto_front(
    template: &SpanTemplate,
    space: &FactoredSpace,
    res: &ResidualDomain,
    topo: &RealizationTopology,
    axis_rows: &[Vec<&ProjectedChoice>],
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    bindings: &OccurrenceBindings,
    extra_refusals: &[&CoupledRefusalKey],
    exclude_incumbent: Option<seismic_schedule::identity::BoundExecutionKey>,
    mode: ProjectionQueryMode,
    global_front: &mut Vec<InternalWitness>,
) {
    let k = topo.num_axes();
    if k == 0 || axis_rows.iter().any(Vec::is_empty) {
        return;
    }

    // Fast path: 0 or 1 varying axes (`ssm_alpha`, `attention_kv`, single-varying spans).
    let varying: Vec<usize> = (0..k).filter(|&g| axis_rows[g].len() > 1).collect();
    if varying.len() <= 1 {
        let var_axis = varying.first().copied().unwrap_or(0);
        let count = axis_rows[var_axis].len();
        for idx in 0..count {
            let mut rows: Vec<&ProjectedChoice> = Vec::with_capacity(k);
            let mut choices: Vec<(u32, ParamBinding)> = Vec::with_capacity(k);
            for (g, g_rows) in axis_rows.iter().enumerate().take(k) {
                let row = if g == var_axis { g_rows[idx] } else { g_rows[0] };
                rows.push(row);
                choices.push((row.family_idx, row.param));
            }
            let coord = ChoiceCoord::new(res.topology, choices);
            if !is_legal_coord(template, res, space, evidence, env, &coord) {
                continue;
            }
            if let Some(inc_key) = exclude_incumbent {
                if template.bound_execution_key(&coord, bindings) == inc_key {
                    continue;
                }
            }
            let witness = build_internal_witness(template, topo, coord, &rows);
            insert_region_witness(global_front, witness);
        }
        return;
    }

    // Compact exact fast path for driver-certain, deterministic, unconstrained spans whose
    // active service coordinates lie in `(span, vector_fp32_us, dram_us)` with a
    // uniform per-axis boundary contract. Produces bit-for-bit identical Pareto
    // witnesses without copying 13-axis `DeviceServiceLoad` structs or comparing
    // heap `GroupStructuralKey` bytes on duplicate cost sums.
    if exclude_incumbent.is_none()
        && !matches!(mode, ProjectionQueryMode::FullTies)
        && space.constraints.is_empty()
        && res.active_refusals.is_empty()
        && extra_refusals.is_empty()
        && evidence.all_coupled_refusals(env).next().is_none()
        && topo.incoming.iter().all(|p| p.is_empty())
        && is_compact_3axis_driver_certain_space(axis_rows)
    {
        collect_compact_3axis_pareto_front(template, res, axis_rows, global_front);
        return;
    }

    // Multi-varying-axis path: exact sequential Pareto convolution in clean-first
    // topological order with exact active-service masking, suffix lower-bound
    // pruning, greedy complete-witness seeding, and zero-Cartesian streaming online Pareto.
    let active_mask = compute_residual_active_service_mask(axis_rows);
    let order = topological_order_clean_first(&topo.incoming, k, axis_rows);
    let suffix_lbs = compute_suffix_lower_bounds(topo, &order, axis_rows);
    let complete_dominators = if exclude_incumbent.is_none() {
        collect_complete_dominators(
            template,
            res,
            topo,
            axis_rows,
            space,
            evidence,
            env,
            global_front,
            active_mask,
        )
    } else {
        Vec::new()
    };
    let mut visited_mask = vec![false; k];

    // Precompute which visited axes still have outgoing edges into unvisited axes
    // at each step `step_idx`.
    let mut live_pred_slots: Vec<Vec<usize>> = Vec::with_capacity(k);
    {
        let mut seen = vec![false; k];
        for &cur in &order {
            seen[cur] = true;
            let mut live = Vec::new();
            for (u, &is_seen) in seen.iter().enumerate() {
                if !is_seen {
                    continue;
                }
                let has_future_succ = (0..k).any(|v| !seen[v] && topo.incoming[v].contains(&u));
                if has_future_succ {
                    live.push(u);
                }
            }
            live_pred_slots.push(live);
        }
    }

    // Check whether any constraint/refusal couples visited axes with future axes
    // at step `step_idx` (if so, we preserve completion-support transfer exactly).
    let is_challenger = exclude_incumbent.is_some();

    let first_axis = order[0];
    visited_mask[first_axis] = true;
    let mut frontier: Vec<PrefixFrontState<'_>> = Vec::with_capacity(axis_rows[first_axis].len());
    let mut assigned_scratch: Vec<Option<(u32, ParamBinding)>> = vec![None; k];

    for &row in &axis_rows[first_axis] {
        assigned_scratch[first_axis] = Some((row.family_idx, row.param));
        if !partial_consistent(template.id, res, space, extra_refusals, &assigned_scratch) {
            assigned_scratch[first_axis] = None;
            continue;
        }
        assigned_scratch[first_axis] = None;

        if !complete_dominators.is_empty()
            && is_prefix_pruned_by_complete_dominators(
                &row.cost,
                &row.boundary,
                &suffix_lbs[0],
                &complete_dominators,
                active_mask,
            )
        {
            continue;
        }

        let mut rows = vec![None; k];
        rows[first_axis] = Some(row);
        let mut finish_nom = vec![0.0; k];
        let mut finish_fast = vec![0.0; k];
        let mut finish_slow = vec![0.0; k];
        finish_nom[first_axis] = row.cost.nominal.span_us;
        finish_fast[first_axis] = row.cost.fast.span_us;
        finish_slow[first_axis] = row.cost.slow.span_us;
        let mut uncertain_fates = Vec::new();
        if !row.is_driver_certain() {
            uncertain_fates.push((first_axis, row.code_family, row.formation_geometry));
        }
        let mut missing_choices = Vec::new();
        if !row.cost.missing().is_empty() {
            missing_choices.push((first_axis, row.family_idx, row.param));
        }
        let det = is_cost_deterministic_clean(&row.cost);
        frontier.push(PrefixFrontState {
            rows,
            finish_nom,
            finish_fast,
            finish_slow,
            cost: row.cost.clone(),
            boundary: row.boundary.clone(),
            all_driver_certain: row.is_driver_certain(),
            deterministic: det,
            uncertain_fates,
            missing_choices,
        });
    }

    let has_prefix_legality_checks = !space.constraints.is_empty()
        || !res.active_refusals.is_empty()
        || !extra_refusals.is_empty();
    let has_final_legality_checks = !space.constraints.is_empty()
        || !res.active_refusals.is_empty()
        || evidence.all_coupled_refusals(env).next().is_some()
        || exclude_incumbent.is_some();

    for step_idx in 1..k {
        if frontier.is_empty() {
            return;
        }
        // Order prefixes by ascending nominal wall time so greedy fastest
        // completions seed the live frontier and dominators at iteration 0
        // (surviving front is arrival-order invariant under strict CanonicalKey).
        frontier.sort_by(|a, b| {
            a.cost
                .nominal
                .wall_us()
                .total_cmp(&b.cost.nominal.wall_us())
                .then_with(|| a.cost.slow.wall_us().total_cmp(&b.cost.slow.wall_us()))
                .then_with(|| prefix_canonical_cmp(a, b))
        });

        let cur_axis = order[step_idx];
        visited_mask[cur_axis] = true;
        let is_last = step_idx + 1 == k;
        let cur_rows = &axis_rows[cur_axis];
        let row_det: Vec<bool> = cur_rows
            .iter()
            .map(|r| is_cost_deterministic_clean(&r.cost))
            .collect();
        let tree = ParetoAxisTree::build(cur_rows);

        let has_future_coupling = !is_last
            && has_crossing_coupling(res, space, extra_refusals, &visited_mask);
        let live_preds = &live_pred_slots[step_idx];
        let cur_preds = topo.incoming.get(cur_axis).map(|s| s.as_ref()).unwrap_or(&[]);
        let single_cur_boundary = common_rows_boundary(cur_rows);
        let preserve_ties = matches!(mode, ProjectionQueryMode::FullTies);

        if is_last {
            // Final step: stream directly into `local_front` with O(1) exact-key
            // dedup and online Pareto eviction — ZERO Cartesian materialization!
            let can_hash_dedup = exclude_incumbent.is_none()
                && !preserve_ties
                && single_cur_boundary.is_some();
            let mut boundary_intern: Vec<BoundaryContract> = Vec::new();
            let mut ctx = FinalStreamCtx::new(active_mask, can_hash_dedup, topo, &order);
            if can_hash_dedup {
                for w in global_front.iter() {
                    if is_eligible_dominator(&w.cost, w.all_driver_certain)
                        && cost_services_within_mask(&w.cost, active_mask)
                    {
                        let b_id = intern_boundary(&mut boundary_intern, &w.boundary);
                        ctx.ensure_boundary_slot(b_id);
                        ctx.update_best_dominator(b_id, &w.cost, true);
                    }
                }
                for dom in &complete_dominators {
                    let b_id = intern_boundary(&mut boundary_intern, &dom.boundary);
                    ctx.ensure_boundary_slot(b_id);
                    ctx.update_best_dominator(b_id, &dom.cost, true);
                }
            }

            for prefix in &frontier {
                if !complete_dominators.is_empty()
                    && is_prefix_pruned_by_complete_dominators(
                        &prefix.cost,
                        &prefix.boundary,
                        &suffix_lbs[step_idx - 1],
                        &complete_dominators,
                        active_mask,
                    )
                {
                    continue;
                }
                let (p_start_nom, p_start_fast, p_start_slow) =
                    predecessor_start_times(prefix, cur_preds);
                let merged_b = single_cur_boundary
                    .as_ref()
                    .map(|cb| prefix.boundary.merge(cb));
                let b_id = if can_hash_dedup {
                    let id = intern_boundary(&mut boundary_intern, merged_b.as_ref().unwrap());
                    ctx.ensure_boundary_slot(id);
                    id
                } else {
                    0
                };
                expand_axis_interval_final_fast(
                    0,
                    cur_rows.len() - 1,
                    cur_axis,
                    cur_rows,
                    &row_det,
                    &tree,
                    prefix,
                    p_start_nom,
                    p_start_fast,
                    p_start_slow,
                    merged_b.as_ref(),
                    b_id,
                    has_final_legality_checks,
                    template,
                    space,
                    res,
                    evidence,
                    env,
                    bindings,
                    exclude_incumbent,
                    &mut ctx,
                );
            }

            // Build `CanonicalKey` + `axis_twins` ONLY for final Pareto survivors!
            let global_was_empty = global_front.is_empty();
            if global_was_empty {
                global_front.reserve(ctx.local_front.len());
            }
            for entry in ctx.local_front {
                let choices: Vec<(u32, ParamBinding)> = entry
                    .rows
                    .iter()
                    .map(|r| (r.family_idx, r.param))
                    .collect();
                let coord = ChoiceCoord::new(res.topology, choices);
                let canonical_key = template.canonical_key_for(&coord);
                let axis_twins: Vec<Vec<TwinWitness>> =
                    entry.rows.iter().map(|r| r.twins.clone()).collect();
                let witness = InternalWitness {
                    coord,
                    canonical_key,
                    boundary: entry.boundary,
                    cost: entry.cost,
                    axis_twins,
                    all_driver_certain: entry.all_driver_certain,
                    uncertain_fates: entry.uncertain_fates,
                    missing_choices: entry.missing_choices,
                };
                if global_was_empty {
                    global_front.push(witness);
                } else {
                    insert_region_witness(global_front, witness);
                }
            }
            return;
        }

        // Intermediate step: stream directly into `next_frontier` with exact
        // suffix lower-bound pruning, O(1) exact-key dedup (including `varies == true`
        // whenever `missing.is_empty()`), and online Pareto eviction!
        let can_hash_dedup = !has_future_coupling
            && !is_challenger
            && !preserve_ties
            && live_preds.is_empty()
            && single_cur_boundary.is_some();
        let mut boundary_intern: Vec<BoundaryContract> = Vec::new();
        let suffix_after = &suffix_lbs[step_idx];
        let mut ctx = PrefixStreamCtx::new(
            active_mask,
            can_hash_dedup,
            live_preds,
            topo,
            &order[..=step_idx],
            has_future_coupling,
            is_challenger,
            preserve_ties,
            suffix_after,
            &complete_dominators,
        );

        for prefix in &frontier {
            if !complete_dominators.is_empty()
                && is_prefix_pruned_by_complete_dominators(
                    &prefix.cost,
                    &prefix.boundary,
                    &suffix_lbs[step_idx - 1],
                    &complete_dominators,
                    active_mask,
                )
            {
                continue;
            }
            let (p_start_nom, p_start_fast, p_start_slow) =
                predecessor_start_times(prefix, cur_preds);
            let merged_b = single_cur_boundary
                .as_ref()
                .map(|cb| prefix.boundary.merge(cb));
            let b_id = if can_hash_dedup {
                let id = intern_boundary(&mut boundary_intern, merged_b.as_ref().unwrap());
                ctx.ensure_boundary_slot(id);
                id
            } else {
                0
            };
            let final_b_owned = match (merged_b.as_ref(), suffix_after.common_boundary.as_ref()) {
                (Some(mb), Some(sb)) => Some(mb.merge(sb)),
                _ => None,
            };

            expand_axis_interval_prefix_fast(
                0,
                cur_rows.len() - 1,
                cur_axis,
                cur_rows,
                &row_det,
                &tree,
                prefix,
                p_start_nom,
                p_start_fast,
                p_start_slow,
                merged_b.as_ref(),
                b_id,
                final_b_owned.as_ref(),
                has_prefix_legality_checks,
                template,
                space,
                res,
                extra_refusals,
                &mut ctx,
            );
        }

        frontier = ctx.next_frontier;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CompactKey3 {
    span: u64,
    vec: u64,
    dram: u64,
    bytes: u64,
    launches: u32,
}

#[derive(Clone)]
struct CompactState3 {
    row_idxs: Vec<u32>,
    struct_ranks: Vec<u32>,
    param_ranks: Vec<u32>,
    family_idxs: Vec<u32>,
    span: f64,
    vec: f64,
    dram: f64,
    bytes: u64,
    launches: u32,
}

#[inline]
fn compact3_canonical_cmp(a: &CompactState3, b: &CompactState3) -> std::cmp::Ordering {
    a.struct_ranks
        .cmp(&b.struct_ranks)
        .then_with(|| a.param_ranks.cmp(&b.param_ranks))
        .then_with(|| a.family_idxs.cmp(&b.family_idxs))
}

#[inline]
fn compact3_ext_canonical_lt(
    p: &CompactState3,
    r_srank: u32,
    r_prank: u32,
    r_fi: u32,
    e: &CompactState3,
) -> bool {
    let n = p.struct_ranks.len();
    for i in 0..n {
        let ord = p.struct_ranks[i].cmp(&e.struct_ranks[i]);
        if ord != std::cmp::Ordering::Equal {
            return ord == std::cmp::Ordering::Less;
        }
    }
    let ord = r_srank.cmp(&e.struct_ranks[n]);
    if ord != std::cmp::Ordering::Equal {
        return ord == std::cmp::Ordering::Less;
    }
    for i in 0..n {
        let ord = p.param_ranks[i].cmp(&e.param_ranks[i]);
        if ord != std::cmp::Ordering::Equal {
            return ord == std::cmp::Ordering::Less;
        }
    }
    let ord = r_prank.cmp(&e.param_ranks[n]);
    if ord != std::cmp::Ordering::Equal {
        return ord == std::cmp::Ordering::Less;
    }
    for i in 0..n {
        let ord = p.family_idxs[i].cmp(&e.family_idxs[i]);
        if ord != std::cmp::Ordering::Equal {
            return ord == std::cmp::Ordering::Less;
        }
    }
    r_fi < e.family_idxs[n]
}

/// Compute dense order-preserving `(struct_rank, param_rank)` pairs for `rows`
/// in O(m log m) so exact `CanonicalKey` comparisons across `(groups[0..k],
/// param_bindings[0..k])` compare small `u32` arrays with zero heap allocations.
fn compute_axis_canonical_ranks(rows: &[&ProjectedChoice]) -> Vec<(u32, u32)> {
    let m = rows.len();
    let mut s_order: Vec<usize> = (0..m).collect();
    s_order.sort_by(|&a, &b| rows[a].structural_key.cmp(&rows[b].structural_key));
    let mut struct_ranks = vec![0u32; m];
    let mut cur_rank = 0u32;
    for (pos, &idx) in s_order.iter().enumerate() {
        if pos > 0 && rows[s_order[pos - 1]].structural_key != rows[idx].structural_key {
            cur_rank += 1;
        }
        struct_ranks[idx] = cur_rank;
    }

    let mut p_order: Vec<usize> = (0..m).collect();
    p_order.sort_by(|&a, &b| rows[a].param.cmp(&rows[b].param));
    let mut param_ranks = vec![0u32; m];
    cur_rank = 0u32;
    for (pos, &idx) in p_order.iter().enumerate() {
        if pos > 0 && rows[p_order[pos - 1]].param != rows[idx].param {
            cur_rank += 1;
        }
        param_ranks[idx] = cur_rank;
    }

    (0..m).map(|i| (struct_ranks[i], param_ranks[i])).collect()
}

#[inline]
fn f64_norm_bits(v: f64) -> u64 {
    if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

fn is_compact_3axis_driver_certain_space(axis_rows: &[Vec<&ProjectedChoice>]) -> bool {
    for rows in axis_rows {
        let first_b = &rows[0].boundary;
        for (i, &r) in rows.iter().enumerate() {
            if !r.is_driver_certain() || !is_cost_deterministic_clean(&r.cost) {
                return false;
            }
            if i > 0 && r.boundary != *first_b {
                return false;
            }
            let l = &r.cost.nominal.service_load;
            if r.cost.nominal.total_service_us != l.vector_fp32_us + l.dram_us
                || l.scalar_us != 0.0
                || l.matrix_fp_us != 0.0
                || l.matrix_s8_us != 0.0
                || l.l2_us != 0.0
                || l.working_set_us != 0.0
                || l.smem_us != 0.0
                || l.lsu_us != 0.0
                || l.occupied_sm_us != 0.0
                || l.group_issue_us != 0.0
                || l.fma_wave_us != 0.0
                || l.serialize_workgroup
                || l.unresolved_inclusive_memory
                || l.extrapolated_working_set
            {
                return false;
            }
        }
    }
    true
}

#[inline]
fn compact3_dominates(a: &CompactState3, b: &CompactState3) -> bool {
    if a.span > b.span || a.vec > b.vec || a.dram > b.dram {
        return false;
    }
    let span_lt = a.span < b.span;
    let vec_lt = a.vec < b.vec;
    let dram_lt = a.dram < b.dram;
    if span_lt
        && (a.vec == 0.0 && b.vec == 0.0 || vec_lt)
        && (a.dram == 0.0 && b.dram == 0.0 || dram_lt)
    {
        let aw = a.span.max(a.vec.max(a.dram));
        let bw = b.span.max(b.vec.max(b.dram));
        if aw < bw {
            return true;
        }
    }
    let a_svc = a.vec + a.dram;
    let b_svc = b.vec + b.dram;
    if span_lt
        || vec_lt
        || dram_lt
        || a.bytes != b.bytes
        || a.launches != b.launches
        || a_svc != b_svc
    {
        a.bytes <= b.bytes && a.launches <= b.launches && a_svc <= b_svc
    } else {
        compact3_canonical_cmp(a, b) == std::cmp::Ordering::Less
    }
}

fn collect_compact_3axis_pareto_front(
    template: &SpanTemplate,
    res: &ResidualDomain,
    axis_rows: &[Vec<&ProjectedChoice>],
    global_front: &mut Vec<InternalWitness>,
) {
    let k = axis_rows.len();
    // Precompute exact dense `(struct_rank, param_rank)` per axis once so exact
    // cost ties break by true `CanonicalKey` order (all `GroupStructuralKey`s
    // across `0..k`, then all `ParamBinding`s across `0..k`), NEVER by
    // `wall_us`-sorted array index!
    let axis_ranks: Vec<Vec<(u32, u32)>> = axis_rows
        .iter()
        .map(|rows| compute_axis_canonical_ranks(rows))
        .collect();

    // Pre-extract tiny copyable `(span, vec, dram, bytes, launches)` tuples per axis.
    let mut frontier: Vec<CompactState3> = axis_rows[0]
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let (sr, pr) = axis_ranks[0][i];
            let mut row_idxs = Vec::with_capacity(k);
            row_idxs.push(i as u32);
            let mut struct_ranks = Vec::with_capacity(k);
            struct_ranks.push(sr);
            let mut param_ranks = Vec::with_capacity(k);
            param_ranks.push(pr);
            let mut family_idxs = Vec::with_capacity(k);
            family_idxs.push(r.family_idx);
            CompactState3 {
                row_idxs,
                struct_ranks,
                param_ranks,
                family_idxs,
                span: r.cost.nominal.span_us,
                vec: r.cost.nominal.service_load.vector_fp32_us,
                dram: r.cost.nominal.service_load.dram_us,
                bytes: r.cost.materialized_bytes,
                launches: r.cost.launch_count,
            }
        })
        .collect();

    for (axis_idx, rows) in axis_rows.iter().enumerate().skip(1) {
        let ranks_g = &axis_ranks[axis_idx];
        let cur: Vec<(f64, f64, f64, u64, u32, u32, u32, u32)> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let (sr, pr) = ranks_g[i];
                (
                    r.cost.nominal.span_us,
                    r.cost.nominal.service_load.vector_fp32_us,
                    r.cost.nominal.service_load.dram_us,
                    r.cost.materialized_bytes,
                    r.cost.launch_count,
                    sr,
                    pr,
                    r.family_idx,
                )
            })
            .collect();

        let mut buckets: FnvHashMap<CompactKey3, CompactState3> =
            FnvHashMap::with_capacity_and_hasher(frontier.len() + cur.len(), FnvBuildHasher);
        for p in &frontier {
            for (idx, &(r_span, r_vec, r_dram, r_bytes, r_launches, r_sr, r_pr, r_fi)) in
                cur.iter().enumerate()
            {
                let span = p.span.max(r_span);
                let vec = p.vec + r_vec;
                let dram = p.dram + r_dram;
                let bytes = p.bytes.saturating_add(r_bytes);
                let launches = p.launches.saturating_add(r_launches);
                let key = CompactKey3 {
                    span: f64_norm_bits(span),
                    vec: f64_norm_bits(vec),
                    dram: f64_norm_bits(dram),
                    bytes,
                    launches,
                };
                match buckets.entry(key) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let mut row_idxs = Vec::with_capacity(k);
                        row_idxs.extend_from_slice(&p.row_idxs);
                        row_idxs.push(idx as u32);
                        let mut struct_ranks = Vec::with_capacity(k);
                        struct_ranks.extend_from_slice(&p.struct_ranks);
                        struct_ranks.push(r_sr);
                        let mut param_ranks = Vec::with_capacity(k);
                        param_ranks.extend_from_slice(&p.param_ranks);
                        param_ranks.push(r_pr);
                        let mut family_idxs = Vec::with_capacity(k);
                        family_idxs.extend_from_slice(&p.family_idxs);
                        family_idxs.push(r_fi);
                        v.insert(CompactState3 {
                            row_idxs,
                            struct_ranks,
                            param_ranks,
                            family_idxs,
                            span,
                            vec,
                            dram,
                            bytes,
                            launches,
                        });
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        if compact3_ext_canonical_lt(p, r_sr, r_pr, r_fi, o.get()) {
                            let e = o.get_mut();
                            e.row_idxs.clear();
                            e.row_idxs.extend_from_slice(&p.row_idxs);
                            e.row_idxs.push(idx as u32);
                            e.struct_ranks.clear();
                            e.struct_ranks.extend_from_slice(&p.struct_ranks);
                            e.struct_ranks.push(r_sr);
                            e.param_ranks.clear();
                            e.param_ranks.extend_from_slice(&p.param_ranks);
                            e.param_ranks.push(r_pr);
                            e.family_idxs.clear();
                            e.family_idxs.extend_from_slice(&p.family_idxs);
                            e.family_idxs.push(r_fi);
                        }
                    }
                }
            }
        }

        let mut cands: Vec<CompactState3> = buckets.into_values().collect();
        cands.sort_by(|a, b| {
            a.span
                .total_cmp(&b.span)
                .then_with(|| a.vec.total_cmp(&b.vec))
                .then_with(|| a.dram.total_cmp(&b.dram))
        });

        let mut next: Vec<CompactState3> = Vec::with_capacity(cands.len());
        let mut min_span = f64::INFINITY;
        let mut min_vec = f64::INFINITY;
        let mut min_dram = f64::INFINITY;
        let mut max_span = f64::NEG_INFINITY;
        let mut max_vec = f64::NEG_INFINITY;
        let mut max_dram = f64::NEG_INFINITY;
        for c in cands {
            let cannot_be_dom = !next.is_empty()
                && (c.span < min_span || c.vec < min_vec || c.dram < min_dram);
            if !cannot_be_dom && next.iter().any(|e| compact3_dominates(e, &c)) {
                continue;
            }
            let cannot_dom = !next.is_empty()
                && (c.span > max_span || c.vec > max_vec || c.dram > max_dram);
            if !cannot_dom {
                next.retain(|e| !compact3_dominates(&c, e));
            }
            min_span = min_span.min(c.span);
            min_vec = min_vec.min(c.vec);
            min_dram = min_dram.min(c.dram);
            max_span = max_span.max(c.span);
            max_vec = max_vec.max(c.vec);
            max_dram = max_dram.max(c.dram);
            next.push(c);
        }
        frontier = next;
    }

    // Reconstruct full `InternalWitness` ONLY for the final Pareto survivors!
    let mut common_boundary = axis_rows[0][0].boundary.clone();
    for rows in &axis_rows[1..] {
        common_boundary = common_boundary.merge(&rows[0].boundary);
    }
    let global_was_empty = global_front.is_empty();
    if global_was_empty {
        global_front.reserve(frontier.len());
    }
    for st in frontier {
        let mut choices = Vec::with_capacity(k);
        let mut axis_twins = Vec::with_capacity(k);
        for (g, &row_idx) in st.row_idxs.iter().enumerate() {
            let r = axis_rows[g][row_idx as usize];
            choices.push((r.family_idx, r.param));
            axis_twins.push(r.twins.clone());
        }
        let coord = ChoiceCoord::new(res.topology, choices);
        let canonical_key = template.canonical_key_for(&coord);
        let load = DeviceServiceLoad {
            vector_fp32_us: st.vec,
            dram_us: st.dram,
            ..Default::default()
        };
        let pt = WorldPointCost {
            span_us: st.span,
            service_load: load,
            total_service_us: st.vec + st.dram,
        };
        let witness = InternalWitness {
            coord,
            canonical_key,
            boundary: common_boundary.clone(),
            cost: ProjectedCost {
                nominal: pt,
                fast: pt,
                slow: pt,
                materialized_bytes: st.bytes,
                launch_count: st.launches,
                hinge: None,
                shared_world: None,
            },
            axis_twins,
            all_driver_certain: true,
            uncertain_fates: Vec::new(),
            missing_choices: Vec::new(),
        };
        if global_was_empty {
            global_front.push(witness);
        } else {
            insert_region_witness(global_front, witness);
        }
    }
}

#[inline]
fn world_point_flags(l: &DeviceServiceLoad) -> u8 {
    u8::from(l.extrapolated_working_set)
        | (u8::from(l.unresolved_inclusive_memory) << 1)
        | (u8::from(l.serialize_workgroup) << 2)
        | (u8::from(l.varies) << 3)
        | (u8::from(l.amortized_launch) << 4)
}

/// Lossless exact cost-response key for O(1) identical-response deduplication
/// across deterministic, `varies == true` (`fast != slow`), and identical-
/// `missing_choices` states.
///
/// Constructed whenever `cost.hinge.is_none()` (for non-empty `cost.missing()`,
/// `missing_choices_hash` partitions by the exact `(axis, family_idx, param)`
/// missing-rate choices and callers verify full slice equality on lookup —
/// zero hash-collision risk, 100% compliant with Astra `mvdscm`).
#[derive(Clone, Copy)]
struct CostExactKey {
    nom_span: u64,
    fast_span: u64,
    slow_span: u64,
    nom_total_svc: u64,
    fast_total_svc: u64,
    slow_total_svc: u64,
    materialized_bytes: u64,
    demand_signature: u64,
    missing_choices_hash: u64,
    launch_count: u32,
    flags: u32,
    svcs_mask: u16,
    nom_svcs: [u64; SERVICE_COUNT],
    fast_svcs: [u64; SERVICE_COUNT],
    slow_svcs: [u64; SERVICE_COUNT],
}

impl PartialEq for CostExactKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.nom_span != other.nom_span
            || self.fast_span != other.fast_span
            || self.slow_span != other.slow_span
            || self.nom_total_svc != other.nom_total_svc
            || self.fast_total_svc != other.fast_total_svc
            || self.slow_total_svc != other.slow_total_svc
            || self.materialized_bytes != other.materialized_bytes
            || self.demand_signature != other.demand_signature
            || self.missing_choices_hash != other.missing_choices_hash
            || self.launch_count != other.launch_count
            || self.flags != other.flags
            || self.svcs_mask != other.svcs_mask
        {
            return false;
        }
        let mut m = self.svcs_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.nom_svcs[i] != other.nom_svcs[i]
                || self.fast_svcs[i] != other.fast_svcs[i]
                || self.slow_svcs[i] != other.slow_svcs[i]
            {
                return false;
            }
        }
        true
    }
}

impl Eq for CostExactKey {}

impl Hash for CostExactKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.nom_span);
        state.write_u64(self.fast_span);
        state.write_u64(self.slow_span);
        state.write_u64(self.nom_total_svc);
        state.write_u64(self.fast_total_svc);
        state.write_u64(self.slow_total_svc);
        if self.materialized_bytes != 0 {
            state.write_u64(self.materialized_bytes);
        }
        state.write_u64(self.demand_signature);
        if self.missing_choices_hash != 0 {
            state.write_u64(self.missing_choices_hash);
        }
        state.write_u32(self.launch_count ^ self.flags.rotate_left(16));
        state.write_u32(u32::from(self.svcs_mask));
        let mut m = self.svcs_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let tag = ((i as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            state.write_u64(self.nom_svcs[i] ^ tag);
            state.write_u64(self.fast_svcs[i] ^ tag.rotate_left(17));
            state.write_u64(self.slow_svcs[i] ^ tag.rotate_left(35));
        }
    }
}

#[inline]
fn cost_l1(pt: &WorldPointCost) -> f64 {
    pt.span_us + pt.total_service_us
}

/// Construct an exact dedup key whenever `cost` has no piecewise-linear
/// `HingeCurve` (100% sound under `varies == true` AND non-empty `missing()`
/// because `demand_signature`, `missing_choices_hash`, `(nominal, fast, slow)`,
/// and flags are hashed losslessly, and lookup verifies exact `missing_choices`).
#[inline]
fn try_cost_exact_key(
    cost: &ProjectedCost,
    active_mask: u16,
    missing_choices: &[(usize, u32, ParamBinding)],
) -> Option<CostExactKey> {
    if cost.hinge.is_some() {
        return None;
    }
    if !cost.missing().is_empty() && missing_choices.is_empty() {
        return None;
    }
    let nom_c = service_load_components(cost.nominal.service_load);
    let fast_c = service_load_components(cost.fast.service_load);
    let slow_c = service_load_components(cost.slow.service_load);
    let mut nom_svcs = [0u64; SERVICE_COUNT];
    let mut fast_svcs = [0u64; SERVICE_COUNT];
    let mut slow_svcs = [0u64; SERVICE_COUNT];
    let mut svcs_mask: u16 = 0;
    let mut m = active_mask & ALL_SERVICE_AXES_MASK;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        let nb = f64_norm_bits(nom_c[i]);
        let fb = f64_norm_bits(fast_c[i]);
        let sb = f64_norm_bits(slow_c[i]);
        if (nb | fb | sb) != 0 {
            nom_svcs[i] = nb;
            fast_svcs[i] = fb;
            slow_svcs[i] = sb;
            svcs_mask |= 1u16 << i;
        }
    }
    let flags = u32::from(world_point_flags(&cost.nominal.service_load))
        | (u32::from(world_point_flags(&cost.fast.service_load)) << 8)
        | (u32::from(world_point_flags(&cost.slow.service_load)) << 16);
    Some(CostExactKey {
        nom_span: f64_norm_bits(cost.nominal.span_us),
        fast_span: f64_norm_bits(cost.fast.span_us),
        slow_span: f64_norm_bits(cost.slow.span_us),
        nom_total_svc: f64_norm_bits(cost.nominal.total_service_us),
        fast_total_svc: f64_norm_bits(cost.fast.total_service_us),
        slow_total_svc: f64_norm_bits(cost.slow.total_service_us),
        materialized_bytes: cost.materialized_bytes,
        demand_signature: cost.demand_signature(),
        missing_choices_hash: hash_missing_choices(missing_choices),
        launch_count: cost.launch_count,
        flags,
        svcs_mask,
        nom_svcs,
        fast_svcs,
        slow_svcs,
    })
}

/// Exact bitmask of `DeviceServiceLoad` coordinates that can be non-zero on at
/// least one row (in `nominal`, `fast`, or `slow`) across this residual.
/// Axes with bit 0 are identically zero on every combination of rows in this
/// residual — 100% sound even with arbitrary concurrent sibling regions.
fn compute_residual_active_service_mask(axis_rows: &[Vec<&ProjectedChoice>]) -> u16 {
    let mut mask: u16 = 0;
    let mut any_serialize = false;
    for rows in axis_rows {
        for &r in rows {
            for pt in [&r.cost.nominal, &r.cost.fast, &r.cost.slow] {
                if pt.service_load.serialize_workgroup {
                    any_serialize = true;
                }
                let comps = service_load_components(pt.service_load);
                for (i, &v) in comps.iter().enumerate() {
                    if v != 0.0 {
                        mask |= 1u16 << i;
                    }
                }
            }
        }
    }
    // Axis 10 (`shared_us`) is derived from `serialize_workgroup && (smem + max(dram, l2, ws, lsu))`;
    // combining a `serialize_workgroup` row with another axis's memory load can activate axis 10.
    const SHARED_INPUT_BITS: u16 = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8);
    if any_serialize && (mask & SHARED_INPUT_BITS) != 0 {
        mask |= 1u16 << 10;
    }
    mask & ALL_SERVICE_AXES_MASK
}

/// True iff every non-zero service coordinate of `cost` (in `nominal`, `fast`,
/// or `slow`) lies within `active_mask`, so masked comparison against rows in
/// this residual is bit-for-bit identical to full 13-axis comparison.
#[inline]
fn cost_services_within_mask(cost: &ProjectedCost, active_mask: u16) -> bool {
    let outside = ALL_SERVICE_AXES_MASK & !active_mask;
    if outside == 0 {
        return true;
    }
    for pt in [&cost.nominal, &cost.fast, &cost.slow] {
        let comps = service_load_components(pt.service_load);
        let mut m = outside;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if comps[i] != 0.0 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn is_eligible_dominator(cost: &ProjectedCost, all_driver_certain: bool) -> bool {
    all_driver_certain
        && cost.missing().is_empty()
        && cost.hinge.is_none()
        && !cost.nominal.service_load.unresolved_inclusive_memory
        && !cost.nominal.service_load.serialize_workgroup
        && !cost.slow.service_load.serialize_workgroup
}

#[inline]
fn intern_boundary(intern: &mut Vec<BoundaryContract>, boundary: &BoundaryContract) -> usize {
    if let Some(pos) = intern.iter().position(|b| b == boundary) {
        pos
    } else {
        intern.push(boundary.clone());
        intern.len() - 1
    }
}

/// Exact lower bound over all unvisited suffix axes `order[step_idx + 1 .. k]`.
struct SuffixLowerBound {
    fast_lb: LowerBoundVector,
    min_bytes: u64,
    min_launches: u32,
    min_total_svc: f64,
    any_missing: bool,
    any_hinge: bool,
    any_extrapolated: bool,
    /// True iff at least one remaining suffix axis has `extrapolated_working_set == true`
    /// on EVERY row (so every full completion has `extrapolated_working_set == true`).
    all_extrapolated: bool,
    common_boundary: Option<BoundaryContract>,
}

fn compute_suffix_lower_bounds(
    topo: &RealizationTopology,
    order: &[usize],
    axis_rows: &[Vec<&ProjectedChoice>],
) -> Vec<SuffixLowerBound> {
    let k = order.len();
    let axis_nodes: Vec<ParetoAxisNode> = (0..k)
        .map(|g| {
            let mut acc = ParetoAxisNode::from_row(axis_rows[g][0]);
            for &r in &axis_rows[g][1..] {
                acc = ParetoAxisNode::merge(acc, ParetoAxisNode::from_row(r));
            }
            acc
        })
        .collect();
    let axis_common_b: Vec<Option<BoundaryContract>> = (0..k)
        .map(|g| common_rows_boundary(&axis_rows[g]))
        .collect();

    let mut suffix_lbs = Vec::with_capacity(k);
    for step_idx in 0..k {
        let mut services = [0.0f64; SERVICE_COUNT];
        let mut min_bytes = 0u64;
        let mut min_launches = 0u32;
        let mut min_total_svc = 0.0f64;
        let mut any_missing = false;
        let mut any_hinge = false;
        let mut any_extrapolated = false;
        let mut all_extrapolated = false;
        let mut common_boundary: Option<BoundaryContract> = None;
        let mut boundary_ok = true;

        let mut finish_lb = vec![0.0f64; k];
        let mut suffix_span = 0.0f64;

        for &g in &order[(step_idx + 1)..k] {
            let node = axis_nodes[g];
            for (dst, &src) in services.iter_mut().zip(node.fast_lb.services.iter()) {
                *dst += src;
            }
            min_bytes = min_bytes.saturating_add(node.min_bytes);
            min_launches = min_launches.saturating_add(node.min_launches);
            min_total_svc += node.min_total_svc;
            any_missing |= node.any_missing;
            any_hinge |= node.any_hinge;
            any_extrapolated |= node.any_extrapolated;
            // Across axes, `extrapolated_working_set` is combined by OR (`|=`).
            all_extrapolated |= node.all_extrapolated;

            let pred_lb = topo
                .incoming
                .get(g)
                .map(|preds| preds.iter().map(|&p| finish_lb[p]).fold(0.0f64, f64::max))
                .unwrap_or(0.0);
            let f = pred_lb + node.fast_lb.span_us;
            finish_lb[g] = f;
            suffix_span = suffix_span.max(f);

            if boundary_ok {
                match (&mut common_boundary, &axis_common_b[g]) {
                    (None, Some(b)) => common_boundary = Some(b.clone()),
                    (Some(acc), Some(b)) => *acc = acc.merge(b),
                    (_, None) => {
                        common_boundary = None;
                        boundary_ok = false;
                    }
                }
            }
        }

        suffix_lbs.push(SuffixLowerBound {
            fast_lb: LowerBoundVector {
                span_us: suffix_span,
                services,
            },
            min_bytes,
            min_launches,
            min_total_svc,
            any_missing,
            any_hinge,
            any_extrapolated,
            all_extrapolated,
            common_boundary,
        });
    }
    suffix_lbs
}

/// A proved legal, driver-certain complete `k`-axis witness used strictly for
/// sound suffix lower-bound pruning before reaching depth `k`.
struct CompleteDominator {
    boundary: BoundaryContract,
    cost: ProjectedCost,
    slow_l1: f64,
    extrapolated: bool,
}

fn push_complete_dominator(
    doms: &mut Vec<CompleteDominator>,
    boundary: BoundaryContract,
    cost: ProjectedCost,
    active_mask: u16,
) {
    if !is_eligible_dominator(&cost, true) {
        return;
    }
    let slow_l1 = cost_l1(&cost.slow);
    let extrapolated = cost.nominal.service_load.extrapolated_working_set;
    if doms.iter().any(|d| {
        d.boundary == boundary
            && d.extrapolated == extrapolated
            && (d.cost == cost
                || compare_projected_cost_masked(&d.cost, &cost, active_mask)
                    == PointwiseCostRelation::StrictlyDominates)
    }) {
        return;
    }
    doms.retain(|d| {
        !(d.boundary == boundary
            && d.extrapolated == extrapolated
            && compare_projected_cost_masked(&cost, &d.cost, active_mask)
                == PointwiseCostRelation::StrictlyDominates)
    });
    let same_class_count = doms
        .iter()
        .filter(|d| d.boundary == boundary && d.extrapolated == extrapolated)
        .count();
    if same_class_count >= 4 {
        if let Some((worst_idx, _)) = doms
            .iter()
            .enumerate()
            .filter(|(_, d)| d.boundary == boundary && d.extrapolated == extrapolated)
            .max_by(|(_, a), (_, b)| a.slow_l1.total_cmp(&b.slow_l1))
        {
            if slow_l1 < doms[worst_idx].slow_l1 {
                doms.swap_remove(worst_idx);
            } else {
                return;
            }
        }
    }
    doms.push(CompleteDominator {
        boundary,
        cost,
        slow_l1,
        extrapolated,
    });
}

#[allow(clippy::too_many_arguments)]
fn collect_complete_dominators(
    template: &SpanTemplate,
    res: &ResidualDomain,
    topo: &RealizationTopology,
    axis_rows: &[Vec<&ProjectedChoice>],
    space: &FactoredSpace,
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    global_front: &[InternalWitness],
    active_mask: u16,
) -> Vec<CompleteDominator> {
    let k = topo.num_axes();
    let mut doms: Vec<CompleteDominator> = Vec::new();
    for w in global_front {
        if is_eligible_dominator(&w.cost, w.all_driver_certain)
            && cost_services_within_mask(&w.cost, active_mask)
        {
            push_complete_dominator(&mut doms, w.boundary.clone(), w.cost.clone(), active_mask);
        }
    }

    let mut try_seed = |rows: Vec<&ProjectedChoice>| {
        if !rows.iter().all(|r| r.is_driver_certain()) {
            return;
        }
        let choices: Vec<(u32, ParamBinding)> =
            rows.iter().map(|r| (r.family_idx, r.param)).collect();
        let coord = ChoiceCoord::new(res.topology, choices);
        if !is_legal_coord(template, res, space, evidence, env, &coord) {
            return;
        }
        let cost = combine_group_costs_incoming(&topo.incoming, &rows);
        if !is_eligible_dominator(&cost, true) {
            return;
        }
        let mut boundary = rows[0].boundary.clone();
        for r in &rows[1..] {
            boundary = boundary.merge(&r.boundary);
        }
        push_complete_dominator(&mut doms, boundary, cost, active_mask);
    };

    // Seed 1: nominal-fastest choice on every axis (`axis_rows[g]` is sorted by nominal wall_us).
    let nom_seed: Vec<&ProjectedChoice> = (0..k).map(|g| axis_rows[g][0]).collect();
    try_seed(nom_seed);

    // Seed 2: tightest slow-L1 choice on every axis (often yields the sharpest
    // conservative upper-bound envelope when `varies == true`).
    let slow_seed: Vec<&ProjectedChoice> = (0..k)
        .map(|g| {
            *axis_rows[g]
                .iter()
                .min_by(|a, b| cost_l1(&a.cost.slow).total_cmp(&cost_l1(&b.cost.slow)))
                .expect("non-empty axis")
        })
        .collect();
    try_seed(slow_seed);

    doms
}

#[inline]
fn is_prefix_pruned_by_complete_dominators(
    prefix_cost: &ProjectedCost,
    prefix_boundary: &BoundaryContract,
    suffix: &SuffixLowerBound,
    complete_dominators: &[CompleteDominator],
    active_mask: u16,
) -> bool {
    if complete_dominators.is_empty()
        || !prefix_cost.missing().is_empty()
        || prefix_cost.hinge.is_some()
        || suffix.any_missing
        || suffix.any_hinge
    {
        return false;
    }
    let Some(ref sb) = suffix.common_boundary else {
        return false;
    };
    let final_b = prefix_boundary.merge(sb);
    is_cost_pruned_by_complete_dominators(
        prefix_cost,
        Some(&final_b),
        suffix,
        complete_dominators,
        active_mask,
    )
}

#[inline]
fn is_cost_pruned_by_complete_dominators(
    cost: &ProjectedCost,
    final_boundary: Option<&BoundaryContract>,
    suffix: &SuffixLowerBound,
    complete_dominators: &[CompleteDominator],
    active_mask: u16,
) -> bool {
    if complete_dominators.is_empty()
        || !cost.missing().is_empty()
        || cost.hinge.is_some()
        || suffix.any_missing
        || suffix.any_hinge
    {
        return false;
    }
    let Some(final_b) = final_boundary else {
        return false;
    };
    let p_ext = cost.nominal.service_load.extrapolated_working_set;
    let lb_l1 = cost.fast.span_us.max(suffix.fast_lb.span_us)
        + cost
            .fast
            .total_service_us
            .min(cost.nominal.total_service_us)
        + suffix.min_total_svc;
    for dom in complete_dominators {
        if dom.boundary != *final_b || dom.slow_l1 > lb_l1 {
            continue;
        }
        let ext_compat = if dom.extrapolated {
            p_ext || suffix.all_extrapolated
        } else {
            !p_ext && !suffix.any_extrapolated
        };
        if !ext_compat {
            continue;
        }
        let lb_cost = combine_prefix_with_suffix_lb(cost, suffix, dom.extrapolated);
        if compare_projected_cost_masked(&dom.cost, &lb_cost, active_mask)
            == PointwiseCostRelation::StrictlyDominates
        {
            return true;
        }
    }
    false
}

/// Exact `CanonicalKey` lexicographic order over full row slices:
/// compares ALL `structural_key`s across `0..k` first, then ALL `param`s
/// across `0..k`, then `family_idx` across `0..k`.
fn rows_canonical_lt(a: &[&ProjectedChoice], b: &[&ProjectedChoice]) -> bool {
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = x.structural_key.cmp(&y.structural_key);
        if ord != std::cmp::Ordering::Equal {
            return ord == std::cmp::Ordering::Less;
        }
    }
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = x.param.cmp(&y.param);
        if ord != std::cmp::Ordering::Equal {
            return ord == std::cmp::Ordering::Less;
        }
    }
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = x.family_idx.cmp(&y.family_idx);
        if ord != std::cmp::Ordering::Equal {
            return ord == std::cmp::Ordering::Less;
        }
    }
    false
}

/// Exact `CanonicalKey` comparison for `prefix + (cur_axis => row)` against an
/// existing `PrefixFrontState`: compares ALL visited `structural_key`s across
/// `0..k` first, then ALL visited `param`s across `0..k`, then `family_idx`.
fn prefix_ext_canonical_cmp(
    prefix: &PrefixFrontState<'_>,
    cur_axis: usize,
    row: &ProjectedChoice,
    existing: &PrefixFrontState<'_>,
) -> std::cmp::Ordering {
    for (g, er) in existing.rows.iter().enumerate() {
        let cr = if g == cur_axis { Some(row) } else { prefix.rows[g] };
        if let (Some(c), Some(e)) = (cr, er) {
            let ord = c.structural_key.cmp(&e.structural_key);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    for (g, er) in existing.rows.iter().enumerate() {
        let cr = if g == cur_axis { Some(row) } else { prefix.rows[g] };
        if let (Some(c), Some(e)) = (cr, er) {
            let ord = c.param.cmp(&e.param);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    for (g, er) in existing.rows.iter().enumerate() {
        let cr = if g == cur_axis { Some(row) } else { prefix.rows[g] };
        if let (Some(c), Some(e)) = (cr, er) {
            let ord = c.family_idx.cmp(&e.family_idx);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    std::cmp::Ordering::Equal
}

#[inline]
fn prefix_ext_canonical_lt(
    prefix: &PrefixFrontState<'_>,
    cur_axis: usize,
    row: &ProjectedChoice,
    existing: &PrefixFrontState<'_>,
) -> bool {
    prefix_ext_canonical_cmp(prefix, cur_axis, row, existing) == std::cmp::Ordering::Less
}

#[inline]
fn existing_canonical_lt_prefix_ext(
    existing: &PrefixFrontState<'_>,
    prefix: &PrefixFrontState<'_>,
    cur_axis: usize,
    row: &ProjectedChoice,
) -> bool {
    prefix_ext_canonical_cmp(prefix, cur_axis, row, existing) == std::cmp::Ordering::Greater
}

/// Exact `CanonicalKey` comparison for final-step `prefix + (cur_axis => row)`
/// against an existing complete row slice `er`.
fn final_ext_canonical_cmp(
    prefix: &PrefixFrontState<'_>,
    cur_axis: usize,
    row: &ProjectedChoice,
    er: &[&ProjectedChoice],
) -> std::cmp::Ordering {
    for (g, e) in er.iter().enumerate() {
        let c = if g == cur_axis {
            row
        } else {
            prefix.rows[g].expect("populated")
        };
        let ord = c.structural_key.cmp(&e.structural_key);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    for (g, e) in er.iter().enumerate() {
        let c = if g == cur_axis {
            row
        } else {
            prefix.rows[g].expect("populated")
        };
        let ord = c.param.cmp(&e.param);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    for (g, e) in er.iter().enumerate() {
        let c = if g == cur_axis {
            row
        } else {
            prefix.rows[g].expect("populated")
        };
        let ord = c.family_idx.cmp(&e.family_idx);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    std::cmp::Ordering::Equal
}

#[inline]
fn final_ext_canonical_lt(
    prefix: &PrefixFrontState<'_>,
    cur_axis: usize,
    row: &ProjectedChoice,
    er: &[&ProjectedChoice],
) -> bool {
    final_ext_canonical_cmp(prefix, cur_axis, row, er) == std::cmp::Ordering::Less
}

#[inline]
fn rows_canonical_lt_final_ext(
    er: &[&ProjectedChoice],
    prefix: &PrefixFrontState<'_>,
    cur_axis: usize,
    row: &ProjectedChoice,
) -> bool {
    final_ext_canonical_cmp(prefix, cur_axis, row, er) == std::cmp::Ordering::Greater
}

/// Live streaming online Pareto frontier for an intermediate convolution step.
/// Never materializes the `|frontier| × |cur_rows|` Cartesian product.
struct PrefixStreamCtx<'a, 'b> {
    next_frontier: Vec<PrefixFrontState<'a>>,
    slot_keys: Vec<Option<(CostExactKey, usize)>>,
    exact_index: FnvHashMap<(CostExactKey, usize), usize>,
    env: FrontEnvelope,
    best_dominators: Vec<[Option<(ProjectedCost, f64)>; 2]>,
    active_mask: u16,
    can_hash_dedup: bool,
    live_preds: &'b [usize],
    topo: &'b RealizationTopology,
    order_prefix: &'b [usize],
    has_future_coupling: bool,
    is_challenger: bool,
    preserve_ties: bool,
    suffix_lb: &'b SuffixLowerBound,
    complete_dominators: &'b [CompleteDominator],
}

impl<'a, 'b> PrefixStreamCtx<'a, 'b> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        active_mask: u16,
        can_hash_dedup: bool,
        live_preds: &'b [usize],
        topo: &'b RealizationTopology,
        order_prefix: &'b [usize],
        has_future_coupling: bool,
        is_challenger: bool,
        preserve_ties: bool,
        suffix_lb: &'b SuffixLowerBound,
        complete_dominators: &'b [CompleteDominator],
    ) -> Self {
        Self {
            next_frontier: Vec::new(),
            slot_keys: Vec::new(),
            exact_index: FnvHashMap::with_hasher(FnvBuildHasher),
            env: FrontEnvelope::new(active_mask),
            best_dominators: Vec::new(),
            active_mask,
            can_hash_dedup,
            live_preds,
            topo,
            order_prefix,
            has_future_coupling,
            is_challenger,
            preserve_ties,
            suffix_lb,
            complete_dominators,
        }
    }

    #[inline]
    fn ensure_boundary_slot(&mut self, b_id: usize) {
        while self.best_dominators.len() <= b_id {
            self.best_dominators.push([None, None]);
        }
    }

    #[inline]
    fn has_prefix_dominator(&self, b_id: usize) -> bool {
        self.can_hash_dedup
            && b_id < self.best_dominators.len()
            && (self.best_dominators[b_id][0].is_some() || self.best_dominators[b_id][1].is_some())
    }

    #[inline]
    fn update_best_dominator(
        &mut self,
        b_id: usize,
        cost: &ProjectedCost,
        all_driver_certain: bool,
    ) {
        if !self.can_hash_dedup || !is_eligible_dominator(cost, all_driver_certain) {
            return;
        }
        let ext = usize::from(cost.nominal.service_load.extrapolated_working_set);
        let l1 = cost_l1(&cost.slow);
        if self.best_dominators[b_id][ext]
            .as_ref()
            .is_none_or(|d| l1 < d.1)
        {
            self.best_dominators[b_id][ext] = Some((cost.clone(), l1));
        }
    }

    #[inline]
    fn is_pruned_by_best_dominator(&self, b_id: usize, cost: &ProjectedCost) -> bool {
        if !self.can_hash_dedup || !cost.missing().is_empty() || cost.hinge.is_some() {
            return false;
        }
        let ext = usize::from(cost.nominal.service_load.extrapolated_working_set);
        if let Some((ref dom_cost, dom_l1)) = self.best_dominators[b_id][ext] {
            if dom_l1 <= cost_l1(&cost.fast)
                && compare_projected_cost_masked(dom_cost, cost, self.active_mask)
                    == PointwiseCostRelation::StrictlyDominates
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn swap_remove_slot(&mut self, i: usize) {
        self.next_frontier.swap_remove(i);
        if self.can_hash_dedup {
            if let Some(removed_key) = self.slot_keys.swap_remove(i) {
                self.exact_index.remove(&removed_key);
            }
            if i < self.slot_keys.len() {
                if let Some(moved_key) = self.slot_keys[i] {
                    if let Some(slot_ref) = self.exact_index.get_mut(&moved_key) {
                        *slot_ref = i;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_candidate(
        &mut self,
        prefix: &PrefixFrontState<'a>,
        cur_axis: usize,
        row: &'a ProjectedChoice,
        f_nom: f64,
        f_fast: f64,
        f_slow: f64,
        next_cost: ProjectedCost,
        both_det: bool,
        known_merged_boundary: Option<&BoundaryContract>,
        b_id: usize,
        final_boundary: Option<&BoundaryContract>,
    ) {
        let next_all_driver_certain = prefix.all_driver_certain && row.is_driver_certain();
        let cand_missing_choices = extend_missing_choices(&prefix.missing_choices, cur_axis, row);

        // 1. O(1) prefix-level dominator & suffix lower-bound pruning BEFORE any allocation!
        //    (Both dominator pools store only clean `missing_choices.is_empty()` states
        //    and only prune clean candidates.)
        if cand_missing_choices.is_empty() {
            if self.is_pruned_by_best_dominator(b_id, &next_cost) {
                return;
            }
            if is_cost_pruned_by_complete_dominators(
                &next_cost,
                final_boundary,
                self.suffix_lb,
                self.complete_dominators,
                self.active_mask,
            ) {
                return;
            }
        }

        // 2. O(1) lossless exact-key dedup partitioned by exact `missing_choices`
        //    (zero hash-collision risk: verifies full `missing_choices` slice equality).
        let exact_key = if self.can_hash_dedup && next_all_driver_certain {
            try_cost_exact_key(&next_cost, self.active_mask, cand_missing_choices.as_ref())
        } else {
            None
        };
        if let Some(key) = exact_key {
            if let Some(&idx) = self.exact_index.get(&(key, b_id)) {
                if self.next_frontier[idx].missing_choices.as_slice()
                    == cand_missing_choices.as_ref()
                {
                    if prefix_ext_canonical_lt(prefix, cur_axis, row, &self.next_frontier[idx]) {
                        let existing = &mut self.next_frontier[idx];
                        existing.rows.copy_from_slice(&prefix.rows);
                        existing.rows[cur_axis] = Some(row);
                        existing.finish_nom.copy_from_slice(&prefix.finish_nom);
                        existing.finish_fast.copy_from_slice(&prefix.finish_fast);
                        existing.finish_slow.copy_from_slice(&prefix.finish_slow);
                        existing.finish_nom[cur_axis] = f_nom;
                        existing.finish_fast[cur_axis] = f_fast;
                        existing.finish_slow[cur_axis] = f_slow;
                        existing.deterministic = both_det;
                    }
                    return;
                }
            }
        }

        // 3. Under active cross-cut coupling, skip dominance subsumption so no
        //    legal suffix is dropped.
        if self.has_future_coupling {
            let mut cand = prefix.clone();
            cand.rows[cur_axis] = Some(row);
            cand.finish_nom[cur_axis] = f_nom;
            cand.finish_fast[cur_axis] = f_fast;
            cand.finish_slow[cur_axis] = f_slow;
            cand.cost = next_cost;
            cand.boundary = match known_merged_boundary {
                Some(mb) => mb.clone(),
                None => prefix.boundary.merge(&row.boundary),
            };
            cand.all_driver_certain = next_all_driver_certain;
            cand.deterministic = both_det;
            if !row.is_driver_certain() {
                cand.uncertain_fates
                    .push((cur_axis, row.code_family, row.formation_geometry));
                cand.uncertain_fates.sort_by_key(|(g, _, _)| *g);
            }
            cand.missing_choices = cand_missing_choices.into_owned();
            self.env.record(&cand.cost);
            self.next_frontier.push(cand);
            if self.can_hash_dedup {
                self.slot_keys.push(None);
            }
            return;
        }

        // 4. Online Pareto check against live `next_frontier` BEFORE allocating `PrefixFrontState`!
        let cand_boundary_owned = if known_merged_boundary.is_none() {
            Some(prefix.boundary.merge(&row.boundary))
        } else {
            None
        };
        let cand_boundary = known_merged_boundary.unwrap_or_else(|| {
            cand_boundary_owned
                .as_ref()
                .expect("owned boundary computed")
        });
        let cand_uncertain_fates = if next_all_driver_certain {
            Vec::new()
        } else {
            let mut uf = prefix.uncertain_fates.clone();
            if !row.is_driver_certain() {
                uf.push((cur_axis, row.code_family, row.formation_geometry));
                uf.sort_by_key(|(g, _, _)| *g);
            }
            uf
        };

        let skip_dom_check =
            cand_missing_choices.is_empty() && self.env.cannot_be_dominated_by_any(&next_cost);
        if !skip_dom_check {
            if self.is_challenger {
                // Under challenger exclusion, retain up to 2 distinct `group_exec_key`
                // dominators so a single excluded incumbent can never hide a challenger.
                let mut first_dom: Option<&PrefixFrontState<'_>> = None;
                for existing in self.next_frontier.iter() {
                    if prefix_subsumes_ext_masked(
                        existing,
                        prefix,
                        cur_axis,
                        row,
                        f_nom,
                        f_fast,
                        f_slow,
                        &next_cost,
                        cand_boundary,
                        next_all_driver_certain,
                        &cand_uncertain_fates,
                        cand_missing_choices.as_ref(),
                        self.topo,
                        self.order_prefix,
                        self.live_preds,
                        self.preserve_ties,
                        self.active_mask,
                    ) {
                        match first_dom {
                            None => first_dom = Some(existing),
                            Some(prev) if !prefix_same_exec_keys(prev, existing) => return,
                            Some(_) => {}
                        }
                    }
                }
            } else {
                for existing in self.next_frontier.iter() {
                    if prefix_subsumes_ext_masked(
                        existing,
                        prefix,
                        cur_axis,
                        row,
                        f_nom,
                        f_fast,
                        f_slow,
                        &next_cost,
                        cand_boundary,
                        next_all_driver_certain,
                        &cand_uncertain_fates,
                        cand_missing_choices.as_ref(),
                        self.topo,
                        self.order_prefix,
                        self.live_preds,
                        self.preserve_ties,
                        self.active_mask,
                    ) {
                        return;
                    }
                }
            }
        }

        // 5. Candidate survived! Materialize `PrefixFrontState` and evict any dominated states.
        let mut cand = prefix.clone();
        cand.rows[cur_axis] = Some(row);
        cand.finish_nom[cur_axis] = f_nom;
        cand.finish_fast[cur_axis] = f_fast;
        cand.finish_slow[cur_axis] = f_slow;
        cand.cost = next_cost;
        cand.boundary = match cand_boundary_owned {
            Some(b) => b,
            None => known_merged_boundary.unwrap().clone(),
        };
        cand.all_driver_certain = next_all_driver_certain;
        cand.deterministic = both_det;
        cand.uncertain_fates = cand_uncertain_fates;
        cand.missing_choices = cand_missing_choices.into_owned();

        let skip_evict_check =
            cand.missing_choices.is_empty() && self.env.cannot_dominate_any(&cand.cost);
        if !skip_evict_check {
            if self.is_challenger {
                let mut evict = vec![false; self.next_frontier.len()];
                let mut any_evict = false;
                for (i, existing) in self.next_frontier.iter().enumerate() {
                    if !prefix_subsumes_masked(
                        &cand,
                        existing,
                        self.topo,
                        self.order_prefix,
                        self.live_preds,
                        self.preserve_ties,
                        self.active_mask,
                    ) {
                        continue;
                    }
                    let has_second_dom = self.next_frontier.iter().enumerate().any(|(j, other)| {
                        j != i
                            && !prefix_same_exec_keys(&cand, other)
                            && prefix_subsumes_masked(
                                other,
                                existing,
                                self.topo,
                                self.order_prefix,
                                self.live_preds,
                                self.preserve_ties,
                                self.active_mask,
                            )
                    });
                    if has_second_dom {
                        evict[i] = true;
                        any_evict = true;
                    }
                }
                if any_evict {
                    let mut idx = 0usize;
                    self.next_frontier.retain(|_| {
                        let keep = !evict[idx];
                        idx += 1;
                        keep
                    });
                }
            } else {
                let mut i = 0;
                while i < self.next_frontier.len() {
                    if prefix_subsumes_masked(
                        &cand,
                        &self.next_frontier[i],
                        self.topo,
                        self.order_prefix,
                        self.live_preds,
                        self.preserve_ties,
                        self.active_mask,
                    ) {
                        self.swap_remove_slot(i);
                    } else {
                        i += 1;
                    }
                }
            }
        }

        self.update_best_dominator(b_id, &cand.cost, cand.all_driver_certain);
        self.env.record(&cand.cost);
        let new_idx = self.next_frontier.len();
        self.next_frontier.push(cand);
        if self.can_hash_dedup {
            if let Some(key) = exact_key {
                if !self.exact_index.contains_key(&(key, b_id)) {
                    self.exact_index.insert((key, b_id), new_idx);
                    self.slot_keys.push(Some((key, b_id)));
                } else {
                    self.slot_keys.push(None);
                }
            } else {
                self.slot_keys.push(None);
            }
        }
    }
}

struct LocalFrontEntry<'a> {
    rows: Vec<&'a ProjectedChoice>,
    cost: ProjectedCost,
    boundary: BoundaryContract,
    all_driver_certain: bool,
    uncertain_fates: Vec<(usize, CodeFamilyKey, FormationGeometry)>,
    missing_choices: Vec<(usize, u32, ParamBinding)>,
}

/// Live streaming online Pareto frontier for the final convolution step.
struct FinalStreamCtx<'a, 'b> {
    local_front: Vec<LocalFrontEntry<'a>>,
    slot_keys: Vec<Option<(CostExactKey, usize)>>,
    exact_index: FnvHashMap<(CostExactKey, usize), usize>,
    env: FrontEnvelope,
    best_dominators: Vec<[Option<(ProjectedCost, f64)>; 2]>,
    active_mask: u16,
    can_hash_dedup: bool,
    topo: &'b RealizationTopology,
    order: &'b [usize],
}

impl<'a, 'b> FinalStreamCtx<'a, 'b> {
    fn new(
        active_mask: u16,
        can_hash_dedup: bool,
        topo: &'b RealizationTopology,
        order: &'b [usize],
    ) -> Self {
        Self {
            local_front: Vec::new(),
            slot_keys: Vec::new(),
            exact_index: FnvHashMap::with_hasher(FnvBuildHasher),
            env: FrontEnvelope::new(active_mask),
            best_dominators: Vec::new(),
            active_mask,
            can_hash_dedup,
            topo,
            order,
        }
    }

    #[inline]
    fn ensure_boundary_slot(&mut self, b_id: usize) {
        while self.best_dominators.len() <= b_id {
            self.best_dominators.push([None, None]);
        }
    }

    #[inline]
    fn has_dominator(&self, b_id: usize) -> bool {
        self.can_hash_dedup
            && b_id < self.best_dominators.len()
            && (self.best_dominators[b_id][0].is_some() || self.best_dominators[b_id][1].is_some())
    }

    #[inline]
    fn update_best_dominator(
        &mut self,
        b_id: usize,
        cost: &ProjectedCost,
        all_driver_certain: bool,
    ) {
        if !self.can_hash_dedup || !is_eligible_dominator(cost, all_driver_certain) {
            return;
        }
        let ext = usize::from(cost.nominal.service_load.extrapolated_working_set);
        let l1 = cost_l1(&cost.slow);
        if self.best_dominators[b_id][ext]
            .as_ref()
            .is_none_or(|d| l1 < d.1)
        {
            self.best_dominators[b_id][ext] = Some((cost.clone(), l1));
        }
    }

    #[inline]
    fn is_pruned_by_best_dominator(&self, b_id: usize, cost: &ProjectedCost) -> bool {
        if !self.can_hash_dedup || !cost.missing().is_empty() || cost.hinge.is_some() {
            return false;
        }
        let ext = usize::from(cost.nominal.service_load.extrapolated_working_set);
        if let Some((ref dom_cost, dom_l1)) = self.best_dominators[b_id][ext] {
            if dom_l1 <= cost_l1(&cost.fast)
                && compare_projected_cost_masked(dom_cost, cost, self.active_mask)
                    == PointwiseCostRelation::StrictlyDominates
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn swap_remove_slot(&mut self, i: usize) {
        self.local_front.swap_remove(i);
        if self.can_hash_dedup {
            if let Some(removed_key) = self.slot_keys.swap_remove(i) {
                self.exact_index.remove(&removed_key);
            }
            if i < self.slot_keys.len() {
                if let Some(moved_key) = self.slot_keys[i] {
                    if let Some(slot_ref) = self.exact_index.get_mut(&moved_key) {
                        *slot_ref = i;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_candidate(
        &mut self,
        prefix: &PrefixFrontState<'a>,
        cur_axis: usize,
        row: &'a ProjectedChoice,
        combined: ProjectedCost,
        known_merged_boundary: Option<&BoundaryContract>,
        b_id: usize,
    ) {
        let k = prefix.rows.len();
        let all_driver_certain = prefix.all_driver_certain && row.is_driver_certain();
        let cand_missing_choices = extend_missing_choices(&prefix.missing_choices, cur_axis, row);

        // 1. O(1) dominator reject BEFORE any allocation! (Clean states only.)
        if cand_missing_choices.is_empty() && self.is_pruned_by_best_dominator(b_id, &combined) {
            return;
        }

        // 2. O(1) lossless exact-key dedup partitioned by exact `missing_choices`
        //    (zero hash-collision risk: verifies full `missing_choices` slice equality).
        let exact_key = if self.can_hash_dedup && all_driver_certain {
            try_cost_exact_key(&combined, self.active_mask, cand_missing_choices.as_ref())
        } else {
            None
        };
        if let Some(key) = exact_key {
            if let Some(&idx) = self.exact_index.get(&(key, b_id)) {
                if self.local_front[idx].missing_choices.as_slice()
                    == cand_missing_choices.as_ref()
                {
                    if final_ext_canonical_lt(prefix, cur_axis, row, &self.local_front[idx].rows) {
                        let er = &mut self.local_front[idx].rows;
                        for (g, slot) in er.iter_mut().enumerate() {
                            *slot = if g == cur_axis {
                                row
                            } else {
                                prefix.rows[g].expect("populated")
                            };
                        }
                    }
                    return;
                }
            }
        }

        let uncertain_fates = if all_driver_certain {
            Vec::new()
        } else {
            let mut uf = prefix.uncertain_fates.clone();
            if !row.is_driver_certain() {
                uf.push((cur_axis, row.code_family, row.formation_geometry));
                uf.sort_by_key(|(g, _, _)| *g);
            }
            uf
        };

        // 3. Online Pareto check against `local_front` BEFORE allocating `rows`!
        let cand_boundary_owned = if known_merged_boundary.is_none() {
            Some(prefix.boundary.merge(&row.boundary))
        } else {
            None
        };
        let cand_boundary = known_merged_boundary.unwrap_or_else(|| {
            cand_boundary_owned
                .as_ref()
                .expect("owned boundary computed")
        });

        let skip_dom_check =
            cand_missing_choices.is_empty() && self.env.cannot_be_dominated_by_any(&combined);
        if !skip_dom_check {
            let dominated = self.local_front.iter().any(|e| {
                e.boundary == *cand_boundary
                    && e.missing_choices.as_slice() == cand_missing_choices.as_ref()
                    && (e.all_driver_certain
                        || (!all_driver_certain && e.uncertain_fates == uncertain_fates))
                    && match compare_composed_rows_exact(
                        self.topo,
                        self.order,
                        &[],
                        |g| e.rows[g],
                        &e.cost,
                        &e.missing_choices,
                        |g| {
                            if g == cur_axis {
                                row
                            } else {
                                prefix.rows[g].expect("populated")
                            }
                        },
                        &combined,
                        cand_missing_choices.as_ref(),
                        self.active_mask,
                    ) {
                        PointwiseCostRelation::StrictlyDominates => true,
                        PointwiseCostRelation::WeaklyDominates
                        | PointwiseCostRelation::ExactTie => {
                            rows_canonical_lt_final_ext(&e.rows, prefix, cur_axis, row)
                        }
                        PointwiseCostRelation::DoesNotDominate => false,
                    }
            });
            if dominated {
                return;
            }
        }

        // 4. Candidate survived! Materialize `rows` and evict dominated survivors.
        let rows: Vec<&'a ProjectedChoice> = (0..k)
            .map(|g| {
                if g == cur_axis {
                    row
                } else {
                    prefix.rows[g].expect("populated")
                }
            })
            .collect();
        let boundary = match cand_boundary_owned {
            Some(b) => b,
            None => known_merged_boundary.unwrap().clone(),
        };
        let cand_missing_owned = cand_missing_choices.into_owned();

        let skip_evict_check =
            cand_missing_owned.is_empty() && self.env.cannot_dominate_any(&combined);
        if !skip_evict_check {
            let mut i = 0;
            while i < self.local_front.len() {
                let e = &self.local_front[i];
                let evict = e.boundary == boundary
                    && e.missing_choices == cand_missing_owned
                    && (all_driver_certain
                        || (!e.all_driver_certain && uncertain_fates == e.uncertain_fates))
                    && match compare_composed_rows_exact(
                        self.topo,
                        self.order,
                        &[],
                        |g| rows[g],
                        &combined,
                        &cand_missing_owned,
                        |g| e.rows[g],
                        &e.cost,
                        &e.missing_choices,
                        self.active_mask,
                    ) {
                        PointwiseCostRelation::StrictlyDominates => true,
                        PointwiseCostRelation::WeaklyDominates
                        | PointwiseCostRelation::ExactTie => rows_canonical_lt(&rows, &e.rows),
                        PointwiseCostRelation::DoesNotDominate => false,
                    };
                if evict {
                    self.swap_remove_slot(i);
                } else {
                    i += 1;
                }
            }
        }

        self.update_best_dominator(b_id, &combined, all_driver_certain);
        self.env.record(&combined);
        let new_idx = self.local_front.len();
        self.local_front.push(LocalFrontEntry {
            rows,
            cost: combined,
            boundary,
            all_driver_certain,
            uncertain_fates,
            missing_choices: cand_missing_owned,
        });
        if self.can_hash_dedup {
            if let Some(key) = exact_key {
                if !self.exact_index.contains_key(&(key, b_id)) {
                    self.exact_index.insert((key, b_id), new_idx);
                    self.slot_keys.push(Some((key, b_id)));
                } else {
                    self.slot_keys.push(None);
                }
            } else {
                self.slot_keys.push(None);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_axis_interval_prefix_fast<'a>(
    lo: usize,
    hi: usize,
    cur_axis: usize,
    cur_rows: &[&'a ProjectedChoice],
    row_det: &[bool],
    tree: &ParetoAxisTree,
    prefix: &PrefixFrontState<'a>,
    p_start_nom: f64,
    p_start_fast: f64,
    p_start_slow: f64,
    known_merged_boundary: Option<&BoundaryContract>,
    b_id: usize,
    final_boundary: Option<&BoundaryContract>,
    has_prefix_legality_checks: bool,
    template: &SpanTemplate,
    space: &FactoredSpace,
    res: &ResidualDomain,
    extra_refusals: &[&CoupledRefusalKey],
    ctx: &mut PrefixStreamCtx<'a, '_>,
) {
    let can_prune_prefix = ctx.has_prefix_dominator(b_id);
    let can_prune_complete = !ctx.complete_dominators.is_empty()
        && final_boundary.is_some()
        && !ctx.suffix_lb.any_missing
        && !ctx.suffix_lb.any_hinge;

    // O(log m) interval lower-bound pruning against prefix dominator AND complete-witness suffix LB!
    if hi > lo
        && (can_prune_prefix || can_prune_complete)
        && prefix.cost.missing().is_empty()
        && prefix.cost.hinge.is_none()
    {
        let node = tree.query(lo, hi);
        if !node.any_missing && !node.any_hinge {
            let prefix_ext = prefix.cost.nominal.service_load.extrapolated_working_set;
            let prefix_min_svc = prefix
                .cost
                .fast
                .total_service_us
                .min(prefix.cost.nominal.total_service_us);
            let span_with_node = prefix.cost.fast.span_us.max(p_start_fast + node.fast_lb.span_us);

            if can_prune_prefix {
                let lb_l1 = span_with_node + prefix_min_svc + node.min_total_svc;
                for ext_idx in 0..2 {
                    if let Some((ref dom_cost, dom_l1)) = ctx.best_dominators[b_id][ext_idx] {
                        if dom_l1 > lb_l1 {
                            continue;
                        }
                        let dom_ext = ext_idx == 1;
                        let ext_compat = if dom_ext {
                            prefix_ext || node.all_extrapolated
                        } else {
                            !prefix_ext && !node.any_extrapolated
                        };
                        if !ext_compat {
                            continue;
                        }
                        let lb_cost = combine_prefix_with_interval_lb(
                            &prefix.cost,
                            p_start_fast,
                            node,
                            dom_ext,
                        );
                        if compare_projected_cost_masked(dom_cost, &lb_cost, ctx.active_mask)
                            == PointwiseCostRelation::StrictlyDominates
                        {
                            return;
                        }
                    }
                }
            }

            if can_prune_complete {
                let final_b = final_boundary.unwrap();
                let full_lb_l1 = span_with_node.max(ctx.suffix_lb.fast_lb.span_us)
                    + prefix_min_svc
                    + node.min_total_svc
                    + ctx.suffix_lb.min_total_svc;
                for dom in ctx.complete_dominators {
                    if dom.boundary != *final_b || dom.slow_l1 > full_lb_l1 {
                        continue;
                    }
                    let ext_compat = if dom.extrapolated {
                        prefix_ext || node.all_extrapolated || ctx.suffix_lb.all_extrapolated
                    } else {
                        !prefix_ext && !node.any_extrapolated && !ctx.suffix_lb.any_extrapolated
                    };
                    if !ext_compat {
                        continue;
                    }
                    let lb_cost = combine_prefix_interval_suffix_lb(
                        &prefix.cost,
                        p_start_fast,
                        node,
                        ctx.suffix_lb,
                        dom.extrapolated,
                    );
                    if compare_projected_cost_masked(&dom.cost, &lb_cost, ctx.active_mask)
                        == PointwiseCostRelation::StrictlyDominates
                    {
                        return;
                    }
                }
            }
        }
    }

    if hi - lo < 32 || (!can_prune_prefix && !can_prune_complete) {
        for idx in lo..=hi {
            let row = cur_rows[idx];
            if has_prefix_legality_checks {
                let mut assigned: Vec<Option<(u32, ParamBinding)>> = prefix
                    .rows
                    .iter()
                    .map(|r| r.map(|c| (c.family_idx, c.param)))
                    .collect();
                assigned[cur_axis] = Some((row.family_idx, row.param));
                if !partial_consistent(template.id, res, space, extra_refusals, &assigned) {
                    continue;
                }
            }

            let f_nom = p_start_nom + row.cost.nominal.span_us;
            let both_det = prefix.deterministic && row_det[idx];
            let (f_fast, f_slow, next_cost) = if both_det {
                let mut nom = prefix.cost.nominal.combine_parallel(row.cost.nominal);
                nom.span_us = nom.span_us.max(f_nom);
                let cost = ProjectedCost {
                    nominal: nom,
                    fast: nom,
                    slow: nom,
                    materialized_bytes: prefix
                        .cost
                        .materialized_bytes
                        .saturating_add(row.cost.materialized_bytes),
                    launch_count: prefix
                        .cost
                        .launch_count
                        .saturating_add(row.cost.launch_count),
                    hinge: None,
                    shared_world: None,
                };
                (f_nom, f_nom, cost)
            } else {
                let f_fast = p_start_fast + row.cost.fast.span_us;
                let f_slow = p_start_slow + row.cost.slow.span_us;
                let cost = combine_prefix_with_row(&prefix.cost, &row.cost, f_nom, f_fast, f_slow);
                (f_fast, f_slow, cost)
            };

            ctx.stream_candidate(
                prefix,
                cur_axis,
                row,
                f_nom,
                f_fast,
                f_slow,
                next_cost,
                both_det,
                known_merged_boundary,
                b_id,
                final_boundary,
            );
        }
        return;
    }

    let mid = lo + (hi - lo) / 2;
    expand_axis_interval_prefix_fast(
        lo,
        mid,
        cur_axis,
        cur_rows,
        row_det,
        tree,
        prefix,
        p_start_nom,
        p_start_fast,
        p_start_slow,
        known_merged_boundary,
        b_id,
        final_boundary,
        has_prefix_legality_checks,
        template,
        space,
        res,
        extra_refusals,
        ctx,
    );
    expand_axis_interval_prefix_fast(
        mid + 1,
        hi,
        cur_axis,
        cur_rows,
        row_det,
        tree,
        prefix,
        p_start_nom,
        p_start_fast,
        p_start_slow,
        known_merged_boundary,
        b_id,
        final_boundary,
        has_prefix_legality_checks,
        template,
        space,
        res,
        extra_refusals,
        ctx,
    );
}

#[allow(clippy::too_many_arguments)]
fn expand_axis_interval_final_fast<'a>(
    lo: usize,
    hi: usize,
    cur_axis: usize,
    cur_rows: &[&'a ProjectedChoice],
    row_det: &[bool],
    tree: &ParetoAxisTree,
    prefix: &PrefixFrontState<'a>,
    p_start_nom: f64,
    p_start_fast: f64,
    p_start_slow: f64,
    known_merged_boundary: Option<&BoundaryContract>,
    b_id: usize,
    has_final_legality_checks: bool,
    template: &SpanTemplate,
    space: &FactoredSpace,
    res: &ResidualDomain,
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    bindings: &OccurrenceBindings,
    exclude_incumbent: Option<seismic_schedule::identity::BoundExecutionKey>,
    ctx: &mut FinalStreamCtx<'a, '_>,
) {
    let can_prune = ctx.has_dominator(b_id);

    // O(log m) interval lower-bound pruning against the best L1 driver-certain dominator!
    if hi > lo
        && can_prune
        && exclude_incumbent.is_none()
        && prefix.cost.missing().is_empty()
        && prefix.cost.hinge.is_none()
    {
        let node = tree.query(lo, hi);
        if !node.any_missing && !node.any_hinge {
            let prefix_ext = prefix.cost.nominal.service_load.extrapolated_working_set;
            let lb_l1 = prefix.cost.fast.span_us.max(p_start_fast + node.fast_lb.span_us)
                + prefix
                    .cost
                    .fast
                    .total_service_us
                    .min(prefix.cost.nominal.total_service_us)
                + node.min_total_svc;
            for ext_idx in 0..2 {
                if let Some((ref dom_cost, dom_l1)) = ctx.best_dominators[b_id][ext_idx] {
                    if dom_l1 > lb_l1 {
                        continue;
                    }
                    let dom_ext = ext_idx == 1;
                    let ext_compat = if dom_ext {
                        prefix_ext || node.all_extrapolated
                    } else {
                        !prefix_ext && !node.any_extrapolated
                    };
                    if !ext_compat {
                        continue;
                    }
                    let lb_cost = combine_prefix_with_interval_lb(
                        &prefix.cost,
                        p_start_fast,
                        node,
                        dom_ext,
                    );
                    if compare_projected_cost_masked(dom_cost, &lb_cost, ctx.active_mask)
                        == PointwiseCostRelation::StrictlyDominates
                    {
                        return;
                    }
                }
            }
        }
    }

    if hi - lo < 32 || !can_prune {
        let k = prefix.rows.len();
        for idx in lo..=hi {
            let row = cur_rows[idx];
            if has_final_legality_checks {
                let choices: Vec<(u32, ParamBinding)> = (0..k)
                    .map(|g| {
                        let r = if g == cur_axis {
                            row
                        } else {
                            prefix.rows[g].expect("all earlier axes populated")
                        };
                        (r.family_idx, r.param)
                    })
                    .collect();
                let coord = ChoiceCoord::new(res.topology, choices);
                if !is_legal_coord(template, res, space, evidence, env, &coord) {
                    continue;
                }
                if let Some(inc_key) = exclude_incumbent {
                    if template.bound_execution_key(&coord, bindings) == inc_key {
                        continue;
                    }
                }
            }

            let f_nom = p_start_nom + row.cost.nominal.span_us;
            let both_det = prefix.deterministic && row_det[idx];
            let combined = if both_det {
                let mut nom = prefix.cost.nominal.combine_parallel(row.cost.nominal);
                nom.span_us = nom.span_us.max(f_nom);
                ProjectedCost {
                    nominal: nom,
                    fast: nom,
                    slow: nom,
                    materialized_bytes: prefix
                        .cost
                        .materialized_bytes
                        .saturating_add(row.cost.materialized_bytes),
                    launch_count: prefix
                        .cost
                        .launch_count
                        .saturating_add(row.cost.launch_count),
                    hinge: None,
                    shared_world: None,
                }
            } else {
                let f_fast = p_start_fast + row.cost.fast.span_us;
                let f_slow = p_start_slow + row.cost.slow.span_us;
                combine_prefix_with_row(&prefix.cost, &row.cost, f_nom, f_fast, f_slow)
            };

            ctx.stream_candidate(prefix, cur_axis, row, combined, known_merged_boundary, b_id);
        }
        return;
    }

    let mid = lo + (hi - lo) / 2;
    expand_axis_interval_final_fast(
        lo,
        mid,
        cur_axis,
        cur_rows,
        row_det,
        tree,
        prefix,
        p_start_nom,
        p_start_fast,
        p_start_slow,
        known_merged_boundary,
        b_id,
        has_final_legality_checks,
        template,
        space,
        res,
        evidence,
        env,
        bindings,
        exclude_incumbent,
        ctx,
    );
    expand_axis_interval_final_fast(
        mid + 1,
        hi,
        cur_axis,
        cur_rows,
        row_det,
        tree,
        prefix,
        p_start_nom,
        p_start_fast,
        p_start_slow,
        known_merged_boundary,
        b_id,
        has_final_legality_checks,
        template,
        space,
        res,
        evidence,
        env,
        bindings,
        exclude_incumbent,
        ctx,
    );
}

fn prefix_same_exec_keys(a: &PrefixFrontState<'_>, b: &PrefixFrontState<'_>) -> bool {
    a.rows
        .iter()
        .zip(&b.rows)
        .all(|(ra, rb)| match (ra, rb) {
            (Some(x), Some(y)) => x.group_exec_key == y.group_exec_key,
            (None, None) => true,
            _ => false,
        })
}

#[allow(clippy::too_many_arguments)]
fn prefix_subsumes_masked(
    a: &PrefixFrontState<'_>,
    b: &PrefixFrontState<'_>,
    topo: &RealizationTopology,
    order_prefix: &[usize],
    live_preds: &[usize],
    preserve_ties: bool,
    active_mask: u16,
) -> bool {
    if a.boundary != b.boundary || a.missing_choices != b.missing_choices {
        return false;
    }
    // Theorem M1f driver-certainty rule: driver-uncertain `a` NEVER eliminates
    // driver-certain `b`, nor driver-uncertain `b` with different
    // `(code_family, formation_geometry)` fate.
    if !a.all_driver_certain && (b.all_driver_certain || a.uncertain_fates != b.uncertain_fates) {
        return false;
    }
    // Every live producer feeding future unvisited groups must finish no later in `a`.
    for &p in live_preds {
        if a.finish_nom[p] > b.finish_nom[p]
            || a.finish_fast[p] > b.finish_fast[p]
            || a.finish_slow[p] > b.finish_slow[p]
        {
            return false;
        }
    }
    match compare_composed_rows_exact(
        topo,
        order_prefix,
        live_preds,
        |g| a.rows[g].expect("visited"),
        &a.cost,
        &a.missing_choices,
        |g| b.rows[g].expect("visited"),
        &b.cost,
        &b.missing_choices,
        active_mask,
    ) {
        PointwiseCostRelation::StrictlyDominates => true,
        PointwiseCostRelation::WeaklyDominates => prefix_canonical_lt(a, b),
        PointwiseCostRelation::ExactTie => !preserve_ties && prefix_canonical_lt(a, b),
        PointwiseCostRelation::DoesNotDominate => false,
    }
}

/// Zero-alloc subsumption check for existing `a` against a streamed unmaterialized
/// candidate `prefix + (cur_axis => row)`.
#[allow(clippy::too_many_arguments)]
fn prefix_subsumes_ext_masked(
    a: &PrefixFrontState<'_>,
    prefix: &PrefixFrontState<'_>,
    cur_axis: usize,
    row: &ProjectedChoice,
    f_nom: f64,
    f_fast: f64,
    f_slow: f64,
    cand_cost: &ProjectedCost,
    cand_boundary: &BoundaryContract,
    cand_all_driver_certain: bool,
    cand_uncertain_fates: &[(usize, CodeFamilyKey, FormationGeometry)],
    cand_missing_choices: &[(usize, u32, ParamBinding)],
    topo: &RealizationTopology,
    order_prefix: &[usize],
    live_preds: &[usize],
    preserve_ties: bool,
    active_mask: u16,
) -> bool {
    if a.boundary != *cand_boundary || a.missing_choices.as_slice() != cand_missing_choices {
        return false;
    }
    if !a.all_driver_certain
        && (cand_all_driver_certain || a.uncertain_fates.as_slice() != cand_uncertain_fates)
    {
        return false;
    }
    for &p in live_preds {
        let (c_nom, c_fast, c_slow) = if p == cur_axis {
            (f_nom, f_fast, f_slow)
        } else {
            (prefix.finish_nom[p], prefix.finish_fast[p], prefix.finish_slow[p])
        };
        if a.finish_nom[p] > c_nom || a.finish_fast[p] > c_fast || a.finish_slow[p] > c_slow {
            return false;
        }
    }
    match compare_composed_rows_exact(
        topo,
        order_prefix,
        live_preds,
        |g| a.rows[g].expect("visited"),
        &a.cost,
        &a.missing_choices,
        |g| {
            if g == cur_axis {
                row
            } else {
                prefix.rows[g].expect("visited")
            }
        },
        cand_cost,
        cand_missing_choices,
        active_mask,
    ) {
        PointwiseCostRelation::StrictlyDominates => true,
        PointwiseCostRelation::WeaklyDominates => {
            existing_canonical_lt_prefix_ext(a, prefix, cur_axis, row)
        }
        PointwiseCostRelation::ExactTie => {
            !preserve_ties && existing_canonical_lt_prefix_ext(a, prefix, cur_axis, row)
        }
        PointwiseCostRelation::DoesNotDominate => false,
    }
}

fn prefix_canonical_cmp(a: &PrefixFrontState<'_>, b: &PrefixFrontState<'_>) -> std::cmp::Ordering {
    for (ra, rb) in a.rows.iter().zip(&b.rows) {
        if let (Some(x), Some(y)) = (ra, rb) {
            let ord = x.structural_key.cmp(&y.structural_key);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    for (ra, rb) in a.rows.iter().zip(&b.rows) {
        if let (Some(x), Some(y)) = (ra, rb) {
            let ord = x.param.cmp(&y.param);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    for (ra, rb) in a.rows.iter().zip(&b.rows) {
        if let (Some(x), Some(y)) = (ra, rb) {
            let ord = x.family_idx.cmp(&y.family_idx);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
    }
    std::cmp::Ordering::Equal
}

#[inline]
fn prefix_canonical_lt(a: &PrefixFrontState<'_>, b: &PrefixFrontState<'_>) -> bool {
    prefix_canonical_cmp(a, b) == std::cmp::Ordering::Less
}

fn build_internal_witness(
    template: &SpanTemplate,
    topo: &RealizationTopology,
    coord: ChoiceCoord,
    rows: &[&ProjectedChoice],
) -> InternalWitness {
    let canonical_key = template.canonical_key_for(&coord);
    let cost = combine_group_costs_incoming(&topo.incoming, rows);
    let mut boundary = rows[0].boundary.clone();
    for r in &rows[1..] {
        boundary = boundary.merge(&r.boundary);
    }
    let axis_twins: Vec<Vec<TwinWitness>> = rows.iter().map(|r| r.twins.clone()).collect();
    let mut uncertain_fates = Vec::new();
    let mut missing_choices = Vec::new();
    for (g, r) in rows.iter().enumerate() {
        if !r.is_driver_certain() {
            uncertain_fates.push((g, r.code_family, r.formation_geometry));
        }
        if !r.cost.missing().is_empty() {
            missing_choices.push((g, r.family_idx, r.param));
        }
    }
    let all_driver_certain = uncertain_fates.is_empty();
    InternalWitness {
        coord,
        canonical_key,
        boundary,
        cost,
        axis_twins,
        all_driver_certain,
        uncertain_fates,
        missing_choices,
    }
}

fn insert_region_witness(front: &mut Vec<InternalWitness>, cand: InternalWitness) {
    for existing in front.iter() {
        if witness_subsumes(existing, &cand) {
            return;
        }
    }
    front.retain(|existing| !witness_subsumes(&cand, existing));
    front.push(cand);
}

fn witness_subsumes(a: &InternalWitness, b: &InternalWitness) -> bool {
    if a.boundary != b.boundary {
        return false;
    }
    // Theorem M1f driver-certainty transfer.
    if !a.all_driver_certain && (b.all_driver_certain || a.uncertain_fates != b.uncertain_fates) {
        return false;
    }
    let rel = if !a.missing_choices.is_empty()
        && a.coord.topology == b.coord.topology
        && a.missing_choices == b.missing_choices
    {
        compare_projected_cost_masked_with_identical_unpriced(
            &a.cost,
            &b.cost,
            ALL_SERVICE_AXES_MASK,
        )
    } else {
        compare_projected_cost(&a.cost, &b.cost)
    };
    match rel {
        PointwiseCostRelation::StrictlyDominates => true,
        PointwiseCostRelation::WeaklyDominates | PointwiseCostRelation::ExactTie => {
            a.canonical_key < b.canonical_key
        }
        PointwiseCostRelation::DoesNotDominate => false,
    }
}

fn finalize_witness_order(witnesses: &mut [InternalWitness]) {
    witnesses.sort_by(|a, b| {
        a.cost
            .nominal
            .wall_us()
            .total_cmp(&b.cost.nominal.wall_us())
            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
    });
}

fn into_public_witnesses(
    witnesses: Vec<InternalWitness>,
    max_pareto_emit: Option<usize>,
) -> Vec<ProjectedRegionWitness> {
    let iter = witnesses.into_iter().map(|w| ProjectedRegionWitness {
        coord: w.coord,
        canonical_key: w.canonical_key,
        boundary: w.boundary,
        cost: w.cost,
        axis_twins: w.axis_twins,
        all_formed: w.all_driver_certain,
    });
    match max_pareto_emit {
        Some(cap) => iter.take(cap).collect(),
        None => iter.collect(),
    }
}

// ============================================================================
// Cost, Boundary, Coupling & Lower-Bound Helpers
// ============================================================================

fn predecessor_start_times(prefix: &PrefixFrontState<'_>, preds: &[usize]) -> (f64, f64, f64) {
    let mut s_nom = 0.0f64;
    let mut s_fast = 0.0f64;
    let mut s_slow = 0.0f64;
    for &p in preds {
        if p < prefix.finish_nom.len() {
            s_nom = s_nom.max(prefix.finish_nom[p]);
            s_fast = s_fast.max(prefix.finish_fast[p]);
            s_slow = s_slow.max(prefix.finish_slow[p]);
        }
    }
    (s_nom, s_fast, s_slow)
}

fn combine_prefix_with_row(
    prefix: &ProjectedCost,
    row: &ProjectedCost,
    finish_nom: f64,
    finish_fast: f64,
    finish_slow: f64,
) -> ProjectedCost {
    let mut acc = prefix.combine_parallel(row);
    acc.nominal.span_us = acc.nominal.span_us.max(finish_nom);
    acc.fast.span_us = acc.fast.span_us.max(finish_fast);
    acc.slow.span_us = acc.slow.span_us.max(finish_slow);
    acc
}

fn combine_prefix_with_interval_lb(
    prefix: &ProjectedCost,
    p_start_fast: f64,
    node: ParetoAxisNode,
    dom_ext: bool,
) -> ProjectedCost {
    let p_svcs = service_load_components(prefix.fast.service_load);
    let mut combined_svcs = [0.0f64; SERVICE_COUNT];
    for i in 0..SERVICE_COUNT {
        combined_svcs[i] = p_svcs[i] + node.fast_lb.services[i];
    }
    let span = prefix.fast.span_us.max(p_start_fast + node.fast_lb.span_us);
    let mut load = service_load_from_components(combined_svcs);
    load.extrapolated_working_set = dom_ext;
    let pt = WorldPointCost {
        span_us: span,
        service_load: load,
        total_service_us: prefix
            .fast
            .total_service_us
            .min(prefix.nominal.total_service_us)
            + node.min_total_svc,
    };
    ProjectedCost {
        nominal: pt,
        fast: pt,
        slow: pt,
        materialized_bytes: prefix.materialized_bytes.saturating_add(node.min_bytes),
        launch_count: prefix.launch_count.saturating_add(node.min_launches),
        hinge: None,
        shared_world: None,
    }
}

fn combine_prefix_with_suffix_lb(
    prefix: &ProjectedCost,
    suffix: &SuffixLowerBound,
    dom_ext: bool,
) -> ProjectedCost {
    let p_svcs = service_load_components(prefix.fast.service_load);
    let mut combined_svcs = [0.0f64; SERVICE_COUNT];
    for i in 0..SERVICE_COUNT {
        combined_svcs[i] = p_svcs[i] + suffix.fast_lb.services[i];
    }
    let span = prefix.fast.span_us.max(suffix.fast_lb.span_us);
    let mut load = service_load_from_components(combined_svcs);
    load.extrapolated_working_set = dom_ext;
    let pt = WorldPointCost {
        span_us: span,
        service_load: load,
        total_service_us: prefix
            .fast
            .total_service_us
            .min(prefix.nominal.total_service_us)
            + suffix.min_total_svc,
    };
    ProjectedCost {
        nominal: pt,
        fast: pt,
        slow: pt,
        materialized_bytes: prefix.materialized_bytes.saturating_add(suffix.min_bytes),
        launch_count: prefix.launch_count.saturating_add(suffix.min_launches),
        hinge: None,
        shared_world: None,
    }
}

fn combine_prefix_interval_suffix_lb(
    prefix: &ProjectedCost,
    p_start_fast: f64,
    node: ParetoAxisNode,
    suffix: &SuffixLowerBound,
    dom_ext: bool,
) -> ProjectedCost {
    let p_svcs = service_load_components(prefix.fast.service_load);
    let mut combined_svcs = [0.0f64; SERVICE_COUNT];
    for i in 0..SERVICE_COUNT {
        combined_svcs[i] = p_svcs[i] + node.fast_lb.services[i] + suffix.fast_lb.services[i];
    }
    let span = prefix
        .fast
        .span_us
        .max(p_start_fast + node.fast_lb.span_us)
        .max(suffix.fast_lb.span_us);
    let mut load = service_load_from_components(combined_svcs);
    load.extrapolated_working_set = dom_ext;
    let pt = WorldPointCost {
        span_us: span,
        service_load: load,
        total_service_us: prefix
            .fast
            .total_service_us
            .min(prefix.nominal.total_service_us)
            + node.min_total_svc
            + suffix.min_total_svc,
    };
    ProjectedCost {
        nominal: pt,
        fast: pt,
        slow: pt,
        materialized_bytes: prefix
            .materialized_bytes
            .saturating_add(node.min_bytes)
            .saturating_add(suffix.min_bytes),
        launch_count: prefix
            .launch_count
            .saturating_add(node.min_launches)
            .saturating_add(suffix.min_launches),
        hinge: None,
        shared_world: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn is_lb_strictly_dominated_by_formed(
    formed_witnesses: &[InternalWitness],
    boundary: &BoundaryContract,
    lb: LowerBoundVector,
    min_bytes: u64,
    min_launches: u32,
    min_total_svc: f64,
    any_extrapolated: bool,
    all_extrapolated: bool,
) -> bool {
    let mut load = service_load_from_components(lb.services);
    load.extrapolated_working_set = any_extrapolated;
    let pt = WorldPointCost {
        span_us: lb.span_us,
        service_load: load,
        total_service_us: min_total_svc,
    };
    let lb_cost = ProjectedCost {
        nominal: pt,
        fast: pt,
        slow: pt,
        materialized_bytes: min_bytes,
        launch_count: min_launches,
        hinge: None,
        shared_world: None,
    };
    formed_witnesses.iter().any(|w| {
        let w_ext = w.cost.nominal.service_load.extrapolated_working_set;
        let ext_compatible = if w_ext {
            all_extrapolated
        } else {
            !any_extrapolated
        };
        w.all_driver_certain
            && w.boundary == *boundary
            && ext_compatible
            && compare_projected_cost(&w.cost, &lb_cost)
                == PointwiseCostRelation::StrictlyDominates
    })
}

fn service_load_from_components(c: [f64; SERVICE_COUNT]) -> DeviceServiceLoad {
    DeviceServiceLoad {
        vector_fp32_us: c[0],
        scalar_us: c[1],
        matrix_fp_us: c[2],
        matrix_s8_us: c[3],
        dram_us: c[4],
        l2_us: c[5],
        working_set_us: c[6],
        smem_us: c[7],
        lsu_us: c[8],
        occupied_sm_us: c[9],
        // c[10] is derived `shared_us` when `serialize_workgroup == true`.
        group_issue_us: c[11],
        fma_wave_us: c[12],
        ..Default::default()
    }
}

fn common_rows_boundary(rows: &[&ProjectedChoice]) -> Option<BoundaryContract> {
    let first = rows.first()?;
    if rows.iter().all(|r| r.boundary == first.boundary) {
        Some(first.boundary.clone())
    } else {
        None
    }
}

fn common_residual_boundary(projections: &[AxisProjection]) -> Option<BoundaryContract> {
    let mut iter = projections.iter();
    let first_proj = iter.next()?;
    let first_b = &first_proj.rows.first()?.boundary;
    if !first_proj.rows.iter().all(|r| r.boundary == *first_b) {
        return None;
    }
    let mut acc = first_b.clone();
    for proj in iter {
        let b = &proj.rows.first()?.boundary;
        if !proj.rows.iter().all(|r| r.boundary == *b) {
            return None;
        }
        acc = acc.merge(b);
    }
    Some(acc)
}

/// Kahn topological order prioritizing clean (zero-missing-rate) axes first,
/// then smaller axis domains, then ascending axis index.
///
/// Visiting ready clean axes before any missing-rate axis allows clean-axis
/// dominance, envelope, and dominator pruning to collapse the prefix frontier
/// before missing-rate rows are introduced.
fn topological_order_clean_first(
    incoming: &[Box<[usize]>],
    k: usize,
    axis_rows: &[Vec<&ProjectedChoice>],
) -> Vec<usize> {
    let mut indeg = vec![0usize; k];
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (dst, preds) in incoming.iter().enumerate().take(k) {
        for &src in preds.iter() {
            assert!(
                src < k,
                "invariant violation: out-of-range incoming edge ({src} -> {dst}) for k={k}"
            );
            assert!(
                src != dst,
                "invariant violation: self-loop incoming edge ({src} -> {dst})"
            );
            out[src].push(dst);
            adj[src].push(dst);
            adj[dst].push(src);
            indeg[dst] += 1;
        }
    }

    // Partition into weakly connected components of `incoming`.
    // Ordering non-trivial DAG components (with largest max-axis cardinality first,
    // before multiplying by independent singleton axes!) closes `live_preds` while
    // the outer frontier is smallest — exact treewidth / elimination ordering.
    let mut comp_id = vec![usize::MAX; k];
    let mut comp_members: Vec<Vec<usize>> = Vec::new();
    for start in 0..k {
        if comp_id[start] != usize::MAX {
            continue;
        }
        let cid = comp_members.len();
        let mut stack = vec![start];
        let mut members = Vec::new();
        comp_id[start] = cid;
        while let Some(u) = stack.pop() {
            members.push(u);
            for &v in &adj[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = cid;
                    stack.push(v);
                }
            }
        }
        members.sort_unstable();
        comp_members.push(members);
    }

    // Component execution priority:
    // 1. Clean components (no missing rates) before components with missing rates.
    // 2. Non-singleton DAG components (`len > 1`, highest max axis cardinality first)
    //    BEFORE singleton independent axes (`len == 1`, smallest axis cardinality first),
    //    so multi-axis DAGs close `live_preds` BEFORE being multiplied by independent axes.
    let mut comp_order: Vec<usize> = (0..comp_members.len()).collect();
    comp_order.sort_by_key(|&cid| {
        let members = &comp_members[cid];
        let comp_has_missing = members
            .iter()
            .any(|&g| axis_rows[g].iter().any(|r| !r.cost.missing().is_empty()));
        let is_singleton = members.len() == 1;
        let max_rows = members
            .iter()
            .map(|&g| axis_rows[g].len())
            .max()
            .unwrap_or(0);
        let size_key = if is_singleton {
            max_rows
        } else {
            usize::MAX - max_rows
        };
        (comp_has_missing, is_singleton, size_key, members[0])
    });

    let mut order = Vec::with_capacity(k);
    for cid in comp_order {
        let members = &comp_members[cid];
        if members.len() == 1 {
            order.push(members[0]);
            continue;
        }
        let axis_priority = |g: usize| -> (bool, bool, usize, usize) {
            let has_missing = axis_rows[g].iter().any(|r| !r.cost.missing().is_empty());
            // Prefer closing nodes (have incoming edges -> shrink `live_preds`) immediately!
            let is_root = incoming[g].is_empty();
            (has_missing, is_root, axis_rows[g].len(), g)
        };
        let mut ready: std::collections::BTreeSet<(bool, bool, usize, usize)> = members
            .iter()
            .copied()
            .filter(|&i| indeg[i] == 0)
            .map(axis_priority)
            .collect();
        while let Some((_, _, _, u)) = ready.pop_first() {
            order.push(u);
            for &v in &out[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    ready.insert(axis_priority(v));
                }
            }
        }
    }
    assert_eq!(
        order.len(),
        k,
        "invariant violation: cyclic incoming dependency graph in topological_order_clean_first ({}/{k} nodes ordered)",
        order.len()
    );
    order
}

fn has_crossing_coupling(
    res: &ResidualDomain,
    space: &FactoredSpace,
    extra_refusals: &[&CoupledRefusalKey],
    visited: &[bool],
) -> bool {
    let crosses = |groups: &[usize]| -> bool {
        let has_vis = groups.iter().any(|&g| g < visited.len() && visited[g]);
        let has_unvis = groups.iter().any(|&g| g < visited.len() && !visited[g]);
        has_vis && has_unvis
    };
    if res
        .active_refusals
        .iter()
        .any(|r| r.topology == res.topology && crosses(&r.coupled_groups))
    {
        return true;
    }
    if extra_refusals
        .iter()
        .any(|r| r.topology == res.topology && crosses(&r.coupled_groups))
    {
        return true;
    }
    space
        .constraints
        .iter()
        .any(|c| c.topology() == res.topology && crosses(c.groups()))
}

fn partial_consistent(
    template_id: TemplateId,
    res: &ResidualDomain,
    space: &FactoredSpace,
    extra_refusals: &[&CoupledRefusalKey],
    assigned: &[Option<(u32, ParamBinding)>],
) -> bool {
    if res
        .active_refusals
        .iter()
        .any(|r| r.matches_partial(template_id, res.topology, assigned))
    {
        return false;
    }
    if extra_refusals
        .iter()
        .any(|r| r.matches_partial(template_id, res.topology, assigned))
    {
        return false;
    }
    space
        .constraints
        .iter()
        .all(|c| c.is_partially_consistent(template_id, res.topology, assigned))
}

fn is_legal_coord(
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

fn push_unique_scope_request(
    template_id: TemplateId,
    env: &EvidenceEnvironment,
    row: &ProjectedChoice,
    coord: &ChoiceCoord,
    seen_scopes: &mut HashSet<EvidenceScope>,
    out: &mut Vec<FormationRequest>,
) {
    let domain = match row.param {
        ParamBinding::Unit => LegalParamDomain::Unit,
        ParamBinding::Split(s) => LegalParamDomain::Interval { lo: s, hi: s },
    };
    let scope = env.scope_for(row.code_family, domain);
    if seen_scopes.insert(scope.clone()) {
        out.push(FormationRequest {
            scope,
            template_id,
            seed_coord: coord.clone(),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn find_legal_completion(
    template: &SpanTemplate,
    res: &ResidualDomain,
    projections: &[AxisProjection],
    space: &FactoredSpace,
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    extra_refusals: &[&CoupledRefusalKey],
    fixed_group: usize,
    fixed_choice: (u32, ParamBinding),
) -> Option<ChoiceCoord> {
    let k = projections.len();
    let mut assigned: Vec<Option<(u32, ParamBinding)>> = vec![None; k];
    assigned[fixed_group] = Some(fixed_choice);
    if !partial_consistent(template.id, res, space, extra_refusals, &assigned) {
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
        extra_refusals: &[&CoupledRefusalKey],
        assigned: &mut [Option<(u32, ParamBinding)>],
    ) -> Option<ChoiceCoord> {
        let k = projections.len();
        if g == k {
            let choices: Vec<(u32, ParamBinding)> =
                assigned.iter().map(|c| c.expect("assigned")).collect();
            let coord = ChoiceCoord::new(res.topology, choices);
            return is_legal_coord(template, res, space, evidence, env, &coord).then_some(coord);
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
            if partial_consistent(template.id, res, space, extra_refusals, assigned) {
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
        extra_refusals,
        &mut assigned,
    )
}
