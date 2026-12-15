//! Exact `QualifyQuery` — selects the least completable whole witness under
//! [`CanonicalKey`] per [`BoundaryContract`] class without ever materializing
//! the global Cartesian product.
//!
//! Guarantees (Theorem M1f):
//! - Respects coupled refusals and [`CouplingConstraint`]s (never combining
//!   infeasible local minima such as `(2, 2)` when only `{(2, 3), (3, 2)}` is legal).
//! - Respects exact [`LegalParamDomain`] holes (e.g. `{2, 4}` without `3`).
//! - Orders fixed structural components (`topology`, `groups`) strictly before
//!   numeric `ParamBinding::Split(s)`, testing `S_min` first and advancing on
//!   coupled refusal.
//! - Incremental `O(|region|)` acyclic DAG validation per region.

use std::collections::{HashMap, VecDeque};

use seismic_schedule::identity::{BoundaryContract, CanonicalKey};
use seismic_schedule::planning::family::{LegalParamDomain, ParamBinding};

use crate::evidence::{EvidenceEnvironment, EvidenceStore};
use crate::space::{ChoiceCoord, CouplingConstraint, FactoredSpace, ResidualDomain};
use crate::template::SpanTemplate;

/// Certified least-completable witness for one external [`BoundaryContract`] class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualifiedBoundaryWitness {
    pub boundary: Vec<BoundaryContract>,
    pub coord: ChoiceCoord,
    pub canonical_key: CanonicalKey,
}

/// Exact outcome of [`QualifyQuery`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QualifyOutcome {
    /// One least-completable witness per reachable boundary class, sorted by
    /// ascending [`CanonicalKey`].
    Qualified(Vec<QualifiedBoundaryWitness>),
    /// Every live residual is empty or blocked by constraints/refusals.
    Infeasible(Vec<String>),
}

/// Exact `Qualify` query engine over a [`FactoredSpace`] and [`EvidenceStore`].
pub struct QualifyQuery;

impl QualifyQuery {
    /// Find the least completable whole witness under [`CanonicalKey`] for every
    /// reachable [`BoundaryContract`] class in `space`.
    pub fn run(
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        env: Option<&EvidenceEnvironment>,
    ) -> QualifyOutcome {
        if space.is_empty() {
            return QualifyOutcome::Infeasible(vec![
                "factored space has no live residual domains".to_string(),
            ]);
        }
        let template = &space.template;

        // Group live residuals by topology, ordered by ascending TopologyCanonicalKey
        // so the first topology yielding a legal witness for a boundary class is
        // guaranteed to be globally minimal on topology_key.
        let mut topo_order: Vec<usize> = (0..template.topologies.len()).collect();
        topo_order.sort_by(|&a, &b| {
            template.topologies[a]
                .topology_key
                .cmp(&template.topologies[b].topology_key)
                .then_with(|| template.topologies[a].id.cmp(&template.topologies[b].id))
        });

        let mut best_by_boundary: HashMap<Vec<BoundaryContract>, QualifiedBoundaryWitness> =
            HashMap::new();
        let mut reasons: Vec<String> = Vec::new();

        for topo_idx in topo_order {
            let topo = &template.topologies[topo_idx];
            let num_axes = topo.num_axes();
            let topo_residuals: Vec<&ResidualDomain> = space
                .residuals
                .iter()
                .filter(|r| r.topology == topo.id && !r.is_empty())
                .collect();
            if topo_residuals.is_empty() {
                continue;
            }

            // Collect reachable boundary contracts per cover axis across live residuals
            // of this topology (filtering out family-wide refused entries).
            let mut group_boundaries: Vec<Vec<BoundaryContract>> = vec![Vec::new(); num_axes];
            let mut possible = true;
            for (slot, boundary_slot) in group_boundaries.iter_mut().enumerate().take(num_axes) {
                let g = topo.template_group(slot);
                let mut seen: Vec<BoundaryContract> = Vec::new();
                for res in &topo_residuals {
                    for &(fi, ref dom) in &res.axes[slot].entries {
                        if dom.is_empty() {
                            continue;
                        }
                        let af = &template.groups[g].families[fi as usize];
                        if let Some(e) = env {
                            if all_params_refused(dom, |p| {
                                evidence.is_family_refused(e, af.code_family, p).is_some()
                            }) {
                                continue;
                            }
                        }
                        if !seen.contains(&af.boundary) {
                            seen.push(af.boundary.clone());
                        }
                    }
                }
                if seen.is_empty() {
                    possible = false;
                    reasons.push(format!(
                        "topology {} group {} has no unrefused live families",
                        topo.id, slot
                    ));
                    break;
                }
                *boundary_slot = seen;
            }
            if !possible {
                continue;
            }

            // Enumerate reachable boundary combinations (each group typically has 1-2).
            let mut boundary_combo = Vec::with_capacity(num_axes);
            enumerate_boundary_classes(
                &group_boundaries,
                0,
                &mut boundary_combo,
                &mut |class: &[BoundaryContract]| {
                    // Since topologies are processed in ascending topology_key order,
                    // if we already found a witness with strictly smaller topology_key,
                    // no later topology can beat it for this boundary class.
                    if let Some(existing) = best_by_boundary.get(class) {
                        if existing.canonical_key.topology < topo.topology_key {
                            return;
                        }
                    }
                    let mut best_for_topo: Option<(ChoiceCoord, CanonicalKey)> = None;
                    for res in &topo_residuals {
                        if let Some((coord, key)) = find_least_completable_in_residual(
                            template,
                            res,
                            class,
                            space,
                            evidence,
                            env,
                        ) {
                            let replace = best_for_topo
                                .as_ref()
                                .is_none_or(|(_, cur)| key < *cur);
                            if replace {
                                best_for_topo = Some((coord, key));
                            }
                        }
                    }
                    if let Some((coord, canonical_key)) = best_for_topo {
                        let class_vec = class.to_vec();
                        let replace = best_by_boundary
                            .get(&class_vec)
                            .is_none_or(|cur| canonical_key < cur.canonical_key);
                        if replace {
                            best_by_boundary.insert(
                                class_vec.clone(),
                                QualifiedBoundaryWitness {
                                    boundary: class_vec,
                                    coord,
                                    canonical_key,
                                },
                            );
                        }
                    }
                },
            );
        }

        if best_by_boundary.is_empty() {
            if reasons.is_empty() {
                reasons.push("all live combinations blocked by coupled constraints or refusals".into());
            }
            QualifyOutcome::Infeasible(reasons)
        } else {
            let mut witnesses: Vec<QualifiedBoundaryWitness> =
                best_by_boundary.into_values().collect();
            witnesses.sort_by(|a, b| a.canonical_key.cmp(&b.canonical_key));
            QualifyOutcome::Qualified(witnesses)
        }
    }

    /// Find the least completable whole witness for a single requested
    /// [`BoundaryContract`] class.
    pub fn run_for_boundary(
        space: &FactoredSpace,
        evidence: &EvidenceStore,
        env: Option<&EvidenceEnvironment>,
        boundary_class: &[BoundaryContract],
    ) -> Option<QualifiedBoundaryWitness> {
        let template = &space.template;
        let mut topo_order: Vec<usize> = (0..template.topologies.len()).collect();
        topo_order.sort_by(|&a, &b| {
            template.topologies[a]
                .topology_key
                .cmp(&template.topologies[b].topology_key)
                .then_with(|| template.topologies[a].id.cmp(&template.topologies[b].id))
        });

        let mut best: Option<QualifiedBoundaryWitness> = None;
        for topo_idx in topo_order {
            let topo = &template.topologies[topo_idx];
            if boundary_class.len() != topo.num_axes() {
                continue;
            }
            if let Some(cur) = &best {
                if cur.canonical_key.topology < topo.topology_key {
                    break;
                }
            }
            for res in &space.residuals {
                if res.topology != topo.id || res.is_empty() {
                    continue;
                }
                if let Some((coord, canonical_key)) = find_least_completable_in_residual(
                    template,
                    res,
                    boundary_class,
                    space,
                    evidence,
                    env,
                ) {
                    if best
                        .as_ref()
                        .is_none_or(|cur| canonical_key < cur.canonical_key)
                    {
                        best = Some(QualifiedBoundaryWitness {
                            boundary: boundary_class.to_vec(),
                            coord,
                            canonical_key,
                        });
                    }
                }
            }
        }
        best
    }
}

/// Incremental `O(|V| + |E|)` region DAG acyclicity validator (replaces `O(N²)`
/// prefix DAG rebuild in `inspect_legal_partition_stream`).
pub fn validate_region_dag_acyclic(
    launch_count: usize,
    edges: &[(usize, usize)],
) -> Result<(), String> {
    if launch_count == 0 {
        return Err("region must contain at least one launch".to_string());
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); launch_count];
    let mut indeg = vec![0usize; launch_count];
    for &(from, to) in edges {
        if from >= launch_count || to >= launch_count {
            return Err(format!(
                "launch edge ({from} -> {to}) out of bounds for {launch_count} launches"
            ));
        }
        if from == to {
            return Err(format!("self-loop launch edge ({from} -> {to})"));
        }
        adj[from].push(to);
        indeg[to] += 1;
    }
    let mut q: VecDeque<usize> = (0..launch_count).filter(|&i| indeg[i] == 0).collect();
    let mut visited = 0usize;
    while let Some(u) = q.pop_front() {
        visited += 1;
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if visited != launch_count {
        return Err(format!(
            "region launch DAG contains a cycle ({visited}/{launch_count} launches reachable)"
        ));
    }
    Ok(())
}

fn enumerate_boundary_classes(
    per_group: &[Vec<BoundaryContract>],
    g: usize,
    cur: &mut Vec<BoundaryContract>,
    f: &mut impl FnMut(&[BoundaryContract]),
) {
    if g == per_group.len() {
        f(cur);
        return;
    }
    for b in &per_group[g] {
        cur.push(b.clone());
        enumerate_boundary_classes(per_group, g + 1, cur, f);
        cur.pop();
    }
}

fn all_params_refused(dom: &LegalParamDomain, is_refused: impl Fn(ParamBinding) -> bool) -> bool {
    match dom {
        LegalParamDomain::Unit => is_refused(ParamBinding::Unit),
        LegalParamDomain::Interval { lo, hi } => {
            if lo > hi {
                return true;
            }
            // Fast check endpoints first; only scan if endpoint refused.
            if !is_refused(ParamBinding::Split(*lo)) {
                return false;
            }
            (*lo..=*hi).all(|s| is_refused(ParamBinding::Split(s)))
        }
        LegalParamDomain::Explicit(vals) => vals.iter().all(|&s| is_refused(ParamBinding::Split(s))),
    }
}

/// Ordered candidate families for one group within a single residual & boundary class.
struct OrderedGroupAxis {
    /// `(family_idx, domains_sorted_ascending)` sorted strictly by
    /// `(GroupStructuralKey, family_idx)`.
    families: Vec<(u32, Vec<LegalParamDomain>)>,
}

/// Exact two-level lexicographic backtracking search inside one [`ResidualDomain`]:
/// 1. Level 1 orders `groups[0..k]` by ascending `GroupStructuralKey`.
/// 2. Level 2 orders `param_bindings[0..k]` by ascending `ParamBinding` strictly
///    after all structural keys are fixed.
///
/// Prunes partial assignments immediately via `AllowedSubset` and
/// `ForbiddenTuple` constraints so unconstrained `100^4` products terminate in
/// 1 probe and coupled domains like `{(2, 3), (3, 2)}` jump directly to `(2, 3)`.
fn find_least_completable_in_residual(
    template: &SpanTemplate,
    res: &ResidualDomain,
    boundary_class: &[BoundaryContract],
    space: &FactoredSpace,
    evidence: &EvidenceStore,
    env: Option<&EvidenceEnvironment>,
) -> Option<(ChoiceCoord, CanonicalKey)> {
    let topo = template
        .topology(res.topology)
        .expect("ResidualDomain references unknown topology");
    let k = topo.num_axes();
    let mut axes: Vec<OrderedGroupAxis> = Vec::with_capacity(k);

    for (slot, required_boundary) in boundary_class.iter().enumerate() {
        let g = topo.template_group(slot);
        let mut live_fams = res.axes[slot].live_families();
        live_fams.retain(|&fi| template.groups[g].families[fi as usize].boundary == *required_boundary);
        if live_fams.is_empty() {
            return None;
        }
        live_fams.sort_by(|&a, &b| {
            template.groups[g].families[a as usize]
                .structural_key
                .cmp(&template.groups[g].families[b as usize].structural_key)
                .then_with(|| a.cmp(&b))
        });
        let families = live_fams
            .into_iter()
            .map(|fi| (fi, res.axes[slot].domains_for_family(fi)))
            .collect();
        axes.push(OrderedGroupAxis { families });
    }

    let extra_refusals = env
        .map(|e| evidence.coupled_refusals_for(e, template.id))
        .unwrap_or_default();
    let mut chosen_families = vec![0u32; k];
    let mut chosen_domains: Vec<&[LegalParamDomain]> = vec![&[]; k];
    let mut assigned: Vec<Option<(u32, ParamBinding)>> = vec![None; k];

    search_structural_level(
        0,
        template,
        res,
        &axes,
        space,
        evidence,
        env,
        &extra_refusals,
        &mut chosen_families,
        &mut chosen_domains,
        &mut assigned,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_structural_level<'a>(
    g: usize,
    template: &SpanTemplate,
    res: &ResidualDomain,
    axes: &'a [OrderedGroupAxis],
    space: &FactoredSpace,
    evidence: &EvidenceStore,
    env: Option<&EvidenceEnvironment>,
    extra_refusals: &[&crate::space::CoupledRefusalKey],
    chosen_families: &mut [u32],
    chosen_domains: &mut [&'a [LegalParamDomain]],
    assigned: &mut [Option<(u32, ParamBinding)>],
) -> Option<(ChoiceCoord, CanonicalKey)> {
    let k = axes.len();
    if g == k {
        // All structural components fixed — now search param_bindings in
        // ascending lexicographic order!
        assigned.fill(None);
        return search_param_level(
            0,
            template,
            res,
            chosen_families,
            chosen_domains,
            space,
            evidence,
            env,
            extra_refusals,
            assigned,
        );
    }

    for (fi, doms) in &axes[g].families {
        // Early family-level pruning against AllowedSubset constraints that
        // involve only groups <= g or check whether `fi` appears in any allowed tuple.
        if !family_compatible_with_allowed_subsets(
            &space.constraints,
            res.topology,
            g,
            *fi,
            &chosen_families[..g],
        ) {
            continue;
        }
        chosen_families[g] = *fi;
        chosen_domains[g] = doms.as_slice();
        if let Some(found) = search_structural_level(
            g + 1,
            template,
            res,
            axes,
            space,
            evidence,
            env,
            extra_refusals,
            chosen_families,
            chosen_domains,
            assigned,
        ) {
            return Some(found);
        }
    }
    None
}

fn family_compatible_with_allowed_subsets(
    constraints: &[CouplingConstraint],
    topology: u32,
    g: usize,
    fi: u32,
    prev_families: &[u32],
) -> bool {
    for c in constraints {
        let CouplingConstraint::AllowedSubset {
            topology: c_topo,
            groups,
            allowed,
        } = c
        else {
            continue;
        };
        if *c_topo != topology || groups.binary_search(&g).is_err() {
            continue;
        }
        let ok = allowed.iter().any(|tuple| {
            groups.iter().zip(tuple.iter()).all(|(&cg, &(cfi, _))| {
                if cg == g {
                    cfi == fi
                } else if cg < g {
                    prev_families[cg] == cfi
                } else {
                    true
                }
            })
        });
        if !ok {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn search_param_level(
    g: usize,
    template: &SpanTemplate,
    res: &ResidualDomain,
    chosen_families: &[u32],
    chosen_domains: &[&[LegalParamDomain]],
    space: &FactoredSpace,
    evidence: &EvidenceStore,
    env: Option<&EvidenceEnvironment>,
    extra_refusals: &[&crate::space::CoupledRefusalKey],
    assigned: &mut [Option<(u32, ParamBinding)>],
) -> Option<(ChoiceCoord, CanonicalKey)> {
    let k = chosen_families.len();
    if g == k {
        let choices: Vec<(u32, ParamBinding)> = assigned
            .iter()
            .map(|opt| opt.expect("all groups assigned at leaf"))
            .collect();
        let coord = ChoiceCoord::new(res.topology, choices);
        if res.contains_coord(template.id, &coord)
            && space.satisfies_constraints(&coord)
            && !env.is_some_and(|e| evidence.is_coupled_refused(e, template.id, &coord))
        {
            let key = template.canonical_key_for(&coord);
            return Some((coord, key));
        }
        return None;
    }

    let fi = chosen_families[g];
    let template_g = template
        .topology(res.topology)
        .map_or(g, |t| t.template_group(g));
    let af = &template.groups[template_g].families[fi as usize];

    // If an AllowedSubset constraint restricts group `g` for this topology,
    // collect the exact sorted finite set of permitted ParamBindings on `g`
    // so we jump straight to legal values even inside huge `Interval` domains!
    let restricted_params = allowed_subset_params_for_group(
        &space.constraints,
        res.topology,
        g,
        fi,
        assigned,
    );

    if let Some(candidates) = restricted_params {
        for param in candidates {
            if !chosen_domains[g].iter().any(|d| d.contains_binding(param)) {
                continue;
            }
            if let Some(e) = env {
                if evidence.is_family_refused(e, af.code_family, param).is_some() {
                    continue;
                }
            }
            assigned[g] = Some((fi, param));
            if is_partially_consistent_all(template, res, space, extra_refusals, assigned) {
                if let Some(found) = search_param_level(
                    g + 1,
                    template,
                    res,
                    chosen_families,
                    chosen_domains,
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
        return None;
    }

    // General ascending walk over `chosen_domains[g]`.
    for dom in chosen_domains[g] {
        match dom {
            LegalParamDomain::Unit => {
                let param = ParamBinding::Unit;
                if env.is_some_and(|e| evidence.is_family_refused(e, af.code_family, param).is_some())
                {
                    continue;
                }
                assigned[g] = Some((fi, param));
                if is_partially_consistent_all(template, res, space, extra_refusals, assigned) {
                    if let Some(found) = search_param_level(
                        g + 1,
                        template,
                        res,
                        chosen_families,
                        chosen_domains,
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
            LegalParamDomain::Interval { lo, hi } => {
                for s in *lo..=*hi {
                    let param = ParamBinding::Split(s);
                    if env.is_some_and(|e| {
                        evidence.is_family_refused(e, af.code_family, param).is_some()
                    }) {
                        continue;
                    }
                    assigned[g] = Some((fi, param));
                    if is_partially_consistent_all(template, res, space, extra_refusals, assigned) {
                        if let Some(found) = search_param_level(
                            g + 1,
                            template,
                            res,
                            chosen_families,
                            chosen_domains,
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
            }
            LegalParamDomain::Explicit(vals) => {
                for &s in vals.iter() {
                    let param = ParamBinding::Split(s);
                    if env.is_some_and(|e| {
                        evidence.is_family_refused(e, af.code_family, param).is_some()
                    }) {
                        continue;
                    }
                    assigned[g] = Some((fi, param));
                    if is_partially_consistent_all(template, res, space, extra_refusals, assigned) {
                        if let Some(found) = search_param_level(
                            g + 1,
                            template,
                            res,
                            chosen_families,
                            chosen_domains,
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
            }
        }
    }
    None
}

fn allowed_subset_params_for_group(
    constraints: &[CouplingConstraint],
    topology: u32,
    g: usize,
    fi: u32,
    assigned: &[Option<(u32, ParamBinding)>],
) -> Option<Vec<ParamBinding>> {
    let mut intersection: Option<Vec<ParamBinding>> = None;
    for c in constraints {
        let CouplingConstraint::AllowedSubset {
            topology: c_topo,
            groups,
            allowed,
        } = c
        else {
            continue;
        };
        if *c_topo != topology {
            continue;
        }
        let Ok(pos) = groups.binary_search(&g) else {
            continue;
        };
        let mut vals: Vec<ParamBinding> = allowed
            .iter()
            .filter(|tuple| {
                tuple[pos].0 == fi
                    && groups.iter().zip(tuple.iter()).all(|(&cg, &ch)| {
                        cg == g || assigned[cg].is_none_or(|v| v == ch)
                    })
            })
            .map(|tuple| tuple[pos].1)
            .collect();
        vals.sort();
        vals.dedup();
        intersection = match intersection {
            None => Some(vals),
            Some(prev) => Some(prev.into_iter().filter(|v| vals.contains(v)).collect()),
        };
    }
    intersection
}

fn is_partially_consistent_all(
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
