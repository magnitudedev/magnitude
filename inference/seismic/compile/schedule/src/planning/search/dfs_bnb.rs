//! Stack-safe `O(w)`-RAM iterative DFS exact Branch-and-Bound engine with
//! reverse-topological `FormationFloor` suffix bounds and seamless mid-DP
//! spill-to-DFS handoff (`tractability.md:149-155`).
//!
//! # Invariants
//! - Zero recursion (`clippy::large_stack_frames = "deny"`): explicit heap-allocated
//!   `Vec<DfsFrame>` stack of depth `<= n`.
//! - Peak RAM is strictly `O(depth * avg_branching)` regardless of total cut
//!   frontier cardinality.
//! - Zero beams, zero timeouts, zero silent approximations: a subtree is pruned
//!   **if and only if** its certified optimistic lower bound `lb_us` satisfies:
//!   1. `lb_us > ceiling_upper_us` (strict `>`, preserving every exact tie),
//!   2. `decision.excludes_priced(lb_us, lb_us, child_any_varies)` (preserving
//!      `rival_fastest_us` and first `sampled` variation witness),
//!   3. `lb_us` strictly exceeds the best recorded fused competitor for every
//!      fused boundary pair carried by the path (preserving exact `PartitionCutReason`).
//! - Seamless mid-DP spill: accepts any set of open `(cut, regions, queries)`
//!   roots handed off mid-search when tabulated DP live bytes exceed
//!   `target_table_bytes`, finishing the exact solve without dropping a single state.

use std::collections::{BTreeSet, HashMap};

use seismic_operand::DevicePhysics;

use crate::physics::ResourceGraph;
use crate::planner::formation_floor::{FormationBounds, FormationFloor};
use crate::planner::{
    DagPlanCandidate, DecisionFold, Incumbent, LaunchPrices, MaterializationScope,
    MissingServiceRates, PlanCoordinate, TransferBytes,
};
use crate::planning::partition::{
    compare_states, AlternativeId, DagIndex, GlobalSearchStats, LegalRegionInfo, PartitionError,
    PrefixPricing, PrefixQueries, PrefixSearchState, RegionPrice, SelectedRegionChoice,
};
use crate::planning::providers::SlotArena;
use crate::planning::region_compose::RegionValueId;

use super::CouplingContext;

// ---------------------------------------------------------------------------
// Reverse-Topological Suffix FormationFloor Table (`O(|Cuts| + |Edges|)`)
// ---------------------------------------------------------------------------

/// Summary of `[nominal, fast, slow]` formation floors and obligation flags
/// for a region alternative or suffix cut.
#[derive(Clone, Copy)]
pub(crate) struct BoxFloor<'a> {
    pub(crate) nom: FormationFloor<'a>,
    pub(crate) fast: FormationFloor<'a>,
    pub(crate) slow: FormationFloor<'a>,
    pub(crate) varies: bool,
    pub(crate) all_priced: bool,
    pub(crate) all_sound_or_priced: bool,
    pub(crate) missing_union: MissingServiceRates,
    pub(crate) has_envelope: bool,
}

#[inline]
fn union_missing(mut a: MissingServiceRates, b: MissingServiceRates) -> MissingServiceRates {
    a |= b;
    a
}

/// Compute tight admissible `[nominal, fast, slow]` `FormationFloor`s and
/// underlying `DagCriticalPathCost`s for any `DagPlanCandidate` (supporting
/// both fully priced DAGs and sound work-envelope DAGs).
fn price_dag_floor<'t>(
    dag: &DagPlanCandidate,
    prices: &mut LaunchPrices<'_>,
    bounds: FormationBounds<'t>,
    target: &'t DevicePhysics,
    resources: &'t ResourceGraph,
) -> Option<(
    BoxFloor<'t>,
    crate::planner::DagCriticalPathCost,
    crate::planner::DagCriticalPathCost,
    crate::planner::DagCriticalPathCost,
)> {
    let nom_cost = prices.dag(dag).ok()?;
    let missing = nom_cost.service_load.missing;
    if nom_cost.predicted_us().is_ok() {
        let [fast, slow] = prices.endpoints(dag)?;
        let f_nom = bounds.priced_group(&nom_cost);
        let box_floor = BoxFloor {
            nom: f_nom,
            fast: f_nom.union(bounds.priced_group(&fast)),
            slow: bounds.priced_group(&slow),
            varies: nom_cost.service_load.varies,
            all_priced: true,
            all_sound_or_priced: true,
            missing_union: MissingServiceRates::default(),
            has_envelope: false,
        };
        return Some((box_floor, nom_cost, fast, slow));
    }
    if dag.has_sound_work_envelope(missing) {
        let (lo_dag, hi_dag) = dag.work_envelope_dags(target, resources)?;
        let [low_fast, _] = prices.endpoints(&lo_dag)?;
        let hi_nom = prices.dag(&hi_dag).ok().filter(|c| c.predicted_us().is_ok())?;
        let [_, hi_slow] = prices.endpoints(&hi_dag)?;
        let box_floor = BoxFloor {
            nom: bounds.priced_group(&hi_nom),
            fast: bounds.priced_group(&low_fast),
            slow: bounds.priced_group(&hi_slow),
            varies: true,
            all_priced: false,
            all_sound_or_priced: true,
            missing_union: missing,
            has_envelope: true,
        };
        return Some((box_floor, hi_nom, low_fast, hi_slow));
    }
    None
}

/// Compute tight admissible `[nominal, fast, slow]` `FormationFloor`s for one
/// dense `RegionPrice` (supporting both fully priced regions and sound
/// work-envelope regions via `DagPlanCandidate::work_envelope_dags`), falling
/// back to `bounds.region(price)` when unpriced or carrying an exchange.
fn price_region_floor<'t>(
    price: &RegionPrice,
    prices: &mut LaunchPrices<'_>,
    bounds: FormationBounds<'t>,
    target: &'t DevicePhysics,
    resources: &'t ResourceGraph,
) -> BoxFloor<'t> {
    if price.exchange.is_none() && !price.launches.is_empty() {
        let dag = DagPlanCandidate {
            id: String::new(),
            nodes: price.launches.clone(),
            edges: price.internal_edges.clone(),
            exchanges: Vec::new(),
        };
        if let Some((box_floor, _, _, _)) =
            price_dag_floor(&dag, prices, bounds, target, resources)
        {
            return box_floor;
        }
        let missing = prices
            .dag(&dag)
            .ok()
            .map(|c| c.service_load.missing)
            .unwrap_or(MissingServiceRates::UNSUPPORTED);
        let f = bounds.region(price);
        return BoxFloor {
            nom: f,
            fast: f,
            slow: f,
            varies: true,
            all_priced: false,
            all_sound_or_priced: false,
            missing_union: missing,
            has_envelope: !missing.is_empty(),
        };
    }
    let f = bounds.region(price);
    BoxFloor {
        nom: f,
        fast: f,
        slow: f,
        varies: true,
        all_priced: false,
        all_sound_or_priced: false,
        missing_union: MissingServiceRates::UNSUPPORTED,
        has_envelope: true,
    }
}

/// Precomputed reverse-topological optimistic lower bound from every cut `c`
/// to terminal cut `n` over `ideals::Cuts`.
pub(crate) struct SuffixFloorTable<'t> {
    pub(crate) bounds: FormationBounds<'t>,
    /// `suffix[c]` = certified admissible `[nom, fast, slow]` lower bounds and
    /// obligation union on every legal completion from cut `c` to `n`.
    pub(crate) suffix: Vec<Option<BoxFloor<'t>>>,
    /// True iff every reachable completion from cut `c` to `n` carries at least
    /// one missing service rate (`predicted_us()` is guaranteed `Err`).
    pub(crate) suffix_always_missing: Vec<bool>,
    /// True iff every alternative in region `ridx` carries the exact same
    /// envelope-bearing launch multiset.
    pub(crate) region_fixed_envelopes: Vec<bool>,
    /// True iff every reachable completion from cut `c` to `n` carries the exact
    /// same envelope-bearing launch multiset, so pruning cannot hide a witness
    /// that breaks `DecisionFold::all_envelopes_shared`.
    pub(crate) suffix_fixed_envelopes: Vec<bool>,
    /// Outgoing adjacency `outgoing[c] = Vec<(dest_cut, region_idx)>`.
    pub(crate) outgoing: Vec<Vec<(usize, usize)>>,
    /// For every cut `c` with a known ideal `I`, the roots of the remaining
    /// suffix DAG `R = {0..n} \ I` (`v in R` with `deps[v] ∩ R == ∅`).
    pub(crate) cut_roots: Vec<Option<Vec<usize>>>,
    /// Minimum mandatory cross-region wire delay `[nom, fast, slow]` from
    /// region `ridx` across cut `dest` into the next outgoing region in `R`.
    pub(crate) edge_wire_delay: HashMap<(usize, usize), [f64; 3]>,
}

impl<'t> SuffixFloorTable<'t> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        n: usize,
        dag_index: &DagIndex<'_>,
        graph: super::CutGraphView<'_>,
        proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
        arena: &SlotArena<AlternativeId, RegionPrice>,
        bounds: FormationBounds<'t>,
        prices: &mut LaunchPrices<'_>,
        target: &'t DevicePhysics,
        resources: &'t ResourceGraph,
    ) -> Self {
        let num_cuts = graph.incoming.len();
        let mut outgoing: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_cuts];
        for &dest in graph.order {
            for &(src, ridx) in &graph.incoming[dest] {
                outgoing[src].push((dest, ridx));
            }
        }

        // Reconstruct ideal position sets and compute `cut_roots[c] = roots({0..n} \ I)`
        // so both reverse-topological chaining and runtime DFS suffix release use
        // exact transitive DAG serial dependencies.
        let mut ideal_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_cuts];
        let mut ideal_known = vec![false; num_cuts];
        ideal_known[0] = true;
        for &dest in graph.order {
            if let Some(&(src, ridx)) = graph.incoming[dest].first() {
                if ideal_known[src] {
                    let mut next = ideal_sets[src].clone();
                    for &p in &proposals[ridx].0.positions {
                        next.insert(p);
                    }
                    ideal_sets[dest] = next;
                    ideal_known[dest] = true;
                }
            }
        }
        let cut_roots: Vec<Option<Vec<usize>>> = (0..num_cuts)
            .map(|c| {
                if !ideal_known[c] {
                    return None;
                }
                let roots = (0..n)
                    .filter(|v| {
                        !ideal_sets[c].contains(v)
                            && dag_index.deps[*v].iter().all(|p| ideal_sets[c].contains(p))
                    })
                    .collect();
                Some(roots)
            })
            .collect();

        // Compute tight `[nom, fast, slow]` region floor envelopes.
        let mut region_floors: Vec<Option<BoxFloor<'t>>> =
            Vec::with_capacity(proposals.len());
        let mut region_always_missing: Vec<bool> = Vec::with_capacity(proposals.len());
        let mut region_env_sig: Vec<Option<Vec<crate::planner::DagLaunchNode>>> =
            Vec::with_capacity(proposals.len());
        let extract_env_nodes = |price: &RegionPrice| -> Vec<crate::planner::DagLaunchNode> {
            price
                .launches
                .iter()
                .filter(|node| DecisionFold::node_has_envelope(node, target, resources))
                .cloned()
                .collect()
        };
        for (_, ids) in proposals {
            let mut acc: Option<BoxFloor<'t>> = None;
            let mut always_missing = !ids.is_empty();
            let mut env_sig: Option<Option<Vec<crate::planner::DagLaunchNode>>> = None;
            for raw in ids.start..ids.end {
                let price = arena.get(AlternativeId(raw));
                let item = price_region_floor(price, prices, bounds, target, resources);
                let item_env_sig = if item.has_envelope {
                    Some(extract_env_nodes(price))
                } else {
                    Some(Vec::new())
                };
                let item_always_missing = !item.missing_union.is_empty();
                always_missing &= item_always_missing;
                env_sig = Some(match (env_sig, item_env_sig) {
                    (None, sig) => sig,
                    (Some(Some(prev)), Some(cur)) if prev == cur => Some(prev),
                    _ => None,
                });
                acc = Some(match acc {
                    None => item,
                    Some(cur) => BoxFloor {
                        nom: cur.nom.union(item.nom),
                        fast: cur.fast.union(item.fast),
                        slow: cur.slow.union(item.slow),
                        varies: cur.varies || item.varies,
                        all_priced: cur.all_priced && item.all_priced,
                        all_sound_or_priced: cur.all_sound_or_priced && item.all_sound_or_priced,
                        missing_union: union_missing(cur.missing_union, item.missing_union),
                        has_envelope: cur.has_envelope || item.has_envelope,
                    },
                });
            }
            region_always_missing.push(acc.is_some() && always_missing);
            region_env_sig.push(env_sig.flatten());
            region_floors.push(acc);
        }

        let mut suffix: Vec<Option<BoxFloor<'t>>> = vec![None; num_cuts];
        let mut suffix_always_missing = vec![false; num_cuts];
        let mut suffix_env_sig: Vec<Option<Vec<crate::planner::DagLaunchNode>>> =
            vec![None; num_cuts];
        suffix[n] = Some(BoxFloor {
            nom: bounds.zero(),
            fast: bounds.zero(),
            slow: bounds.zero(),
            varies: false,
            all_priced: true,
            all_sound_or_priced: true,
            missing_union: MissingServiceRates::default(),
            has_envelope: false,
        });
        suffix_env_sig[n] = Some(Vec::new());

        let mut edge_wire_delay: HashMap<(usize, usize), [f64; 3]> = HashMap::new();
        let wire_delay_pair = |prod_positions: &[usize],
                               cons_positions: &[usize],
                               prices: &LaunchPrices<'_>|
         -> [f64; 3] {
            let mut direct_bytes = 0u64;
            for w in dag_index.wires.values() {
                if prod_positions.contains(&w.producer_pos)
                    && w.consumer_positions
                        .iter()
                        .any(|&(cpos, _)| cons_positions.contains(&cpos))
                {
                    direct_bytes = direct_bytes.saturating_add(w.producer_port.byte_size);
                }
            }
            if direct_bytes == 0 {
                return [0.0; 3];
            }
            let Some(global) = direct_bytes.checked_mul(2) else {
                return [0.0; 3];
            };
            let bytes = TransferBytes { global, l2: 0 };
            let scope = MaterializationScope::Wire { distinct_bytes: direct_bytes };
            let disc = (1.0 - 4.0 * f64::EPSILON).next_down();
            let [d_nom, d_fast, d_slow] = prices.transfer_delay_triple(bytes, scope);
            [
                (d_nom * disc).next_down().max(0.0),
                (d_fast * disc).next_down().max(0.0),
                (d_slow * disc).next_down().max(0.0),
            ]
        };

        let rev_cuts = graph
            .order
            .iter()
            .rev()
            .copied()
            .filter(|&c| c != n)
            .chain(std::iter::once(0));

        for src in rev_cuts {
            let mut best: Option<BoxFloor<'t>> = None;
            let mut all_edges_missing = true;
            let mut cut_sig: Option<Option<Vec<crate::planner::DagLaunchNode>>> = None;
            for &(dest, ridx) in &outgoing[src] {
                let Some(d) = suffix[dest] else {
                    continue;
                };
                let Some(e) = region_floors[ridx] else {
                    continue;
                };
                let positions = &proposals[ridx].0.positions;
                let dest_after_edge = cut_roots[dest].as_ref().is_some_and(|roots| {
                    !roots.is_empty()
                        && roots.iter().all(|&v| {
                            positions.iter().any(|&p| dag_index.deps[v].contains(&p))
                        })
                });
                let wdelay = if dest_after_edge {
                    let mut min_d: Option<[f64; 3]> = None;
                    for &(dest2, r_next) in &outgoing[dest] {
                        if suffix[dest2].is_none() {
                            continue;
                        }
                        let d3 = wire_delay_pair(positions, &proposals[r_next].0.positions, prices);
                        min_d = Some(match min_d {
                            None => d3,
                            Some(cur) => [cur[0].min(d3[0]), cur[1].min(d3[1]), cur[2].min(d3[2])],
                        });
                    }
                    let d3 = min_d.unwrap_or([0.0; 3]);
                    edge_wire_delay.insert((ridx, dest), d3);
                    d3
                } else {
                    [0.0; 3]
                };
                let combined = if dest_after_edge {
                    BoxFloor {
                        nom: e.nom.combine(d.nom.after(e.nom.span() + wdelay[0])),
                        fast: e.fast.combine(d.fast.after(e.fast.span() + wdelay[1])),
                        slow: e.slow.combine(d.slow.after(e.slow.span() + wdelay[2])),
                        varies: e.varies || d.varies,
                        all_priced: e.all_priced && d.all_priced,
                        all_sound_or_priced: e.all_sound_or_priced && d.all_sound_or_priced,
                        missing_union: union_missing(e.missing_union, d.missing_union),
                        has_envelope: e.has_envelope || d.has_envelope,
                    }
                } else {
                    BoxFloor {
                        nom: e.nom.combine(d.nom),
                        fast: e.fast.combine(d.fast),
                        slow: e.slow.combine(d.slow),
                        varies: e.varies || d.varies,
                        all_priced: e.all_priced && d.all_priced,
                        all_sound_or_priced: e.all_sound_or_priced && d.all_sound_or_priced,
                        missing_union: union_missing(e.missing_union, d.missing_union),
                        has_envelope: e.has_envelope || d.has_envelope,
                    }
                };
                all_edges_missing &= region_always_missing[ridx] || suffix_always_missing[dest];
                let edge_sig = match (&region_env_sig[ridx], &suffix_env_sig[dest]) {
                    (Some(rs), Some(ds)) => {
                        let mut merged = Vec::with_capacity(rs.len() + ds.len());
                        merged.extend_from_slice(rs);
                        merged.extend_from_slice(ds);
                        merged.sort_by(|a, b| a.launch.id.cmp(&b.launch.id));
                        Some(merged)
                    }
                    _ => None,
                };
                cut_sig = Some(match (cut_sig, edge_sig) {
                    (None, sig) => sig,
                    (Some(Some(prev)), Some(cur)) if prev == cur => Some(prev),
                    _ => None,
                });
                best = Some(match best {
                    None => combined,
                    Some(cur) => BoxFloor {
                        nom: cur.nom.union(combined.nom),
                        fast: cur.fast.union(combined.fast),
                        slow: cur.slow.union(combined.slow),
                        varies: cur.varies || combined.varies,
                        all_priced: cur.all_priced && combined.all_priced,
                        all_sound_or_priced: cur.all_sound_or_priced && combined.all_sound_or_priced,
                        missing_union: union_missing(cur.missing_union, combined.missing_union),
                        has_envelope: cur.has_envelope || combined.has_envelope,
                    },
                });
            }
            suffix[src] = best;
            suffix_always_missing[src] = best.is_some() && all_edges_missing;
            suffix_env_sig[src] = if best.is_some() { cut_sig.flatten() } else { None };
        }
        let region_fixed_envelopes: Vec<bool> =
            region_env_sig.iter().map(|s| s.is_some()).collect();
        let suffix_fixed_envelopes: Vec<bool> =
            suffix_env_sig.into_iter().map(|s| s.is_some()).collect();

        Self {
            bounds,
            suffix,
            suffix_always_missing,
            region_fixed_envelopes,
            suffix_fixed_envelopes,
            outgoing,
            cut_roots,
            edge_wire_delay,
        }
    }
}

// ---------------------------------------------------------------------------
// Explicit Heap-Allocated Stack Machine for Exact O(w)-RAM DFS BnB
// ---------------------------------------------------------------------------

/// One open prefix root fed into [`run_dfs_bnb`] (either cut `0` from scratch,
/// or any surviving open prefix spilled mid-DP).
pub(crate) struct DfsRoot<'a, 't> {
    pub(crate) cut: usize,
    pub(crate) regions: Vec<SelectedRegionChoice<'a>>,
    pub(crate) queries: PrefixQueries,
    pub(crate) prefix_nom: FormationFloor<'t>,
    pub(crate) prefix_fast: FormationFloor<'t>,
    pub(crate) prefix_slow: FormationFloor<'t>,
    pub(crate) prefix_all_priced: bool,
    pub(crate) prefix_all_sound_or_priced: bool,
    pub(crate) prefix_fixed_envelopes: bool,
    pub(crate) prefix_missing: MissingServiceRates,
    pub(crate) pos_finish_nom: Vec<f64>,
    pub(crate) pos_finish_fast: Vec<f64>,
    pub(crate) pos_finish_slow: Vec<f64>,
}

impl<'a, 't> DfsRoot<'a, 't> {
    pub(crate) fn empty(n: usize, queries: PrefixQueries, bounds: FormationBounds<'t>) -> Self {
        Self {
            cut: 0,
            regions: Vec::new(),
            queries,
            prefix_nom: bounds.zero(),
            prefix_fast: bounds.zero(),
            prefix_slow: bounds.zero(),
            prefix_all_priced: true,
            prefix_all_sound_or_priced: true,
            prefix_fixed_envelopes: true,
            prefix_missing: MissingServiceRates::default(),
            pos_finish_nom: vec![0.0; n],
            pos_finish_fast: vec![0.0; n],
            pos_finish_slow: vec![0.0; n],
        }
    }
}

/// Compute exact admissible release lower bound for a region's positions given
/// per-position prefix finish lower bounds.
fn region_release(positions: &[usize], dag_index: &DagIndex<'_>, pos_finish: &[f64]) -> f64 {
    let mut rel = 0.0f64;
    for &q in positions {
        for &p in &dag_index.deps[q] {
            if !positions.contains(&p) {
                rel = rel.max(pos_finish[p]);
            }
        }
    }
    rel
}

/// Compute exact admissible release lower bound for the remaining suffix DAG `R`
/// after adding `positions` finishing at `edge_end`.
fn suffix_release(
    roots: Option<&[usize]>,
    positions: &[usize],
    edge_end: f64,
    dag_index: &DagIndex<'_>,
    pos_finish: &[f64],
) -> f64 {
    let Some(roots) = roots else {
        return 0.0;
    };
    if roots.is_empty() {
        return 0.0;
    }
    let mut min_rel = f64::INFINITY;
    for &v in roots {
        let mut r = 0.0f64;
        for &p in &dag_index.deps[v] {
            let f = if positions.contains(&p) {
                edge_end
            } else {
                pos_finish[p]
            };
            r = r.max(f);
        }
        min_rel = min_rel.min(r);
    }
    if min_rel.is_finite() { min_rel } else { 0.0 }
}

/// One candidate transition inside a [`DfsFrame`], pre-sorted ascending by
/// optimistic lower bound for rapid optimal incumbent discovery.
struct DfsChild<'t> {
    dest_cut: usize,
    region_idx: usize,
    alt_id: AlternativeId,
    pidx: usize,
    shifted_nom: FormationFloor<'t>,
    shifted_fast: FormationFloor<'t>,
    shifted_slow: FormationFloor<'t>,
    edge_all_priced: bool,
    edge_all_sound_or_priced: bool,
    edge_missing: MissingServiceRates,
    lb_nom_us: f64,
    lb_lower_us: f64,
    lb_high_us: f64,
    any_varies: bool,
    total_all_priced: bool,
    total_all_sound_or_priced: bool,
    guaranteed_missing: bool,
    total_missing_union: MissingServiceRates,
    preserves_shared_envelopes: bool,
}

/// Explicit stack frame (stored on heap inside `Vec<DfsFrame>` — zero recursion).
struct DfsFrame<'a, 't> {
    cut: usize,
    regions: Vec<SelectedRegionChoice<'a>>,
    queries: PrefixQueries,
    prefix_nom: FormationFloor<'t>,
    prefix_fast: FormationFloor<'t>,
    prefix_slow: FormationFloor<'t>,
    prefix_all_priced: bool,
    prefix_all_sound_or_priced: bool,
    prefix_fixed_envelopes: bool,
    prefix_missing: MissingServiceRates,
    pos_finish_nom: Vec<f64>,
    pos_finish_fast: Vec<f64>,
    pos_finish_slow: Vec<f64>,
    children: Vec<DfsChild<'t>>,
    cursor: usize,
}

/// Accounting output from [`run_dfs_bnb`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DfsBnbStats {
    pub(crate) pruned_by_formation_floor: usize,
    pub(crate) peak_stack_frames: usize,
    pub(crate) peak_live_children: usize,
}

/// Fused boundary competitor tracker shared with `partition.rs`.
#[derive(Clone, Copy, Default)]
pub(crate) struct FusedBoundaryRecord {
    pub(crate) best_wall_us: Option<f64>,
    pub(crate) missing: MissingServiceRates,
}

/// Execute stack-safe exact `O(w)`-RAM DFS Branch-and-Bound starting from `roots`
/// (either `[cut 0]` or a mid-DP spilled frontier).
///
/// Updates `primary`, `alternative`, `decision`, `fused`, `missing`, `stats`,
/// and diagnostics identically to tabulated order-ideal DP.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dfs_bnb<'a, 't>(
    n: usize,
    roots: Vec<DfsRoot<'a, 't>>,
    target: &'t DevicePhysics,
    resources: &'t ResourceGraph,
    required_ctas: u32,
    suffix_table: &SuffixFloorTable<'t>,
    proposals: &'a [(LegalRegionInfo, std::ops::Range<usize>)],
    arena: &SlotArena<AlternativeId, RegionPrice>,
    pricing: &mut PrefixPricing<'_>,
    coupling_ctx: Option<&mut CouplingContext>,
    challenger_same: Option<&dyn Fn(&PrefixSearchState<'_>, &PrefixSearchState<'_>) -> bool>,
    decision: &mut DecisionFold<'t>,
    primary: &mut Incumbent<PrefixSearchState<'a>>,
    alternative: &mut Incumbent<PrefixSearchState<'a>>,
    fused: &mut HashMap<(usize, usize), FusedBoundaryRecord>,
    missing: &mut MissingServiceRates,
    missing_conversions: &mut BTreeSet<RegionValueId>,
    stats: &mut GlobalSearchStats,
    per_node_rejections: &mut [Vec<String>],
    rejected_alternatives: &mut Vec<(String, String)>,
) -> Result<DfsBnbStats, PartitionError> {
    let mut bnb_stats = DfsBnbStats::default();
    let mut coupling_mut = coupling_ctx;
    let want_challenger = challenger_same.is_some();

    // Maintain exact current upper ceiling from best complete witness seen so far:
    // - Unpaired: ceiling of `#1` (`primary`)
    // - Paired challenger: ceiling of `#2` (`alternative`), NEVER `#1`!
    let mut best_primary_nom: Option<f64> = None;
    let mut best_primary_upper: Option<f64> = None;
    let mut best_primary_state: Option<PrefixSearchState<'a>> = None;
    let mut best_rival_nom: Option<f64> = None;
    let mut best_rival_upper: Option<f64> = None;
    let mut best_rival_state: Option<PrefixSearchState<'a>> = None;

    let compute_upper = |state: &PrefixSearchState<'_>,
                         prices: &LaunchPrices<'_>,
                         setup_us: f64|
     -> Option<f64> {
        // `state.cost.effective_wall_us` already includes terminal `setup_us`
        // (added once at terminal evaluation), while `prices.endpoints` and
        // `replay_envelope_us` return raw DAG wall time before terminal setup.
        if state.cost.service_load.missing.has_work_envelope() {
            let env_hi = state
                .dag
                .replay_envelope_us(target, resources, required_ctas)?;
            let upper = env_hi + setup_us;
            return upper.is_finite().then_some(upper);
        }
        let nom = state.cost.predicted_us().ok()?;
        let slow_with_setup = if state.cost.service_load.varies {
            prices
                .endpoints(&state.dag)
                .map(|[_, s]| s.effective_wall_us + setup_us)?
        } else {
            nom
        };
        let upper = nom.max(slow_with_setup);
        upper.is_finite().then_some(upper)
    };

    // Helper to build sorted dense children for a cut frame.
    let build_children = |cut: usize,
                          prefix_nom: FormationFloor<'t>,
                          prefix_fast: FormationFloor<'t>,
                          prefix_slow: FormationFloor<'t>,
                          prefix_all_priced: bool,
                          prefix_all_sound_or_priced: bool,
                          prefix_fixed_envelopes: bool,
                          prefix_missing: MissingServiceRates,
                          pos_finish_nom: &[f64],
                          pos_finish_fast: &[f64],
                          pos_finish_slow: &[f64],
                          queries: &PrefixQueries,
                          coupling: &mut Option<&mut CouplingContext>,
                          pricing: &mut PrefixPricing<'_>|
     -> Vec<DfsChild<'t>> {
        let mut children = Vec::new();
        for &(dest_cut, region_idx) in &suffix_table.outgoing[cut] {
            let Some(dest_suffix) = suffix_table.suffix[dest_cut] else {
                continue;
            };
            let dest_always_missing = suffix_table.suffix_always_missing[dest_cut];
            let dest_fixed_envelopes = suffix_table.suffix_fixed_envelopes[dest_cut];
            let (info, alt_ids) = &proposals[region_idx];
            let positions = &info.positions;
            let rel_nom = region_release(positions, pricing.dag_index, pos_finish_nom);
            let rel_fast = region_release(positions, pricing.dag_index, pos_finish_fast);
            let rel_slow = region_release(positions, pricing.dag_index, pos_finish_slow);
            let roots = suffix_table.cut_roots[dest_cut].as_deref();
            let wdelay = suffix_table
                .edge_wire_delay
                .get(&(region_idx, dest_cut))
                .copied()
                .unwrap_or([0.0; 3]);
            let completes = dest_cut == n;
            for raw in alt_ids.start..alt_ids.end {
                let alt_id = AlternativeId(raw);
                let pidx = raw - alt_ids.start;
                let price = arena.get(alt_id);
                let min_setup = if let Some(ctx) = coupling.as_deref_mut() {
                    let (op_id, st_bytes) = ctx.price_coupling_delta(price);
                    let Some(next_coup) =
                        ctx.advance(queries.coupling, op_id, st_bytes, completes)
                    else {
                        continue;
                    };
                    ctx.min_terminal_setup_us(next_coup)
                } else {
                    0.0
                };
                let edge = price_region_floor(
                    price,
                    &mut pricing.prices,
                    suffix_table.bounds,
                    target,
                    resources,
                );
                let shifted_nom = edge.nom.after(rel_nom);
                let shifted_fast = edge.fast.after(rel_fast);
                let shifted_slow = edge.slow.after(rel_slow);
                let srel_nom = suffix_release(
                    roots,
                    positions,
                    shifted_nom.span() + wdelay[0],
                    pricing.dag_index,
                    pos_finish_nom,
                );
                let srel_fast = suffix_release(
                    roots,
                    positions,
                    shifted_fast.span() + wdelay[1],
                    pricing.dag_index,
                    pos_finish_fast,
                );
                let srel_slow = suffix_release(
                    roots,
                    positions,
                    shifted_slow.span() + wdelay[2],
                    pricing.dag_index,
                    pos_finish_slow,
                );
                let total_all_priced =
                    prefix_all_priced && edge.all_priced && dest_suffix.all_priced;
                let total_all_sound_or_priced = prefix_all_sound_or_priced
                    && edge.all_sound_or_priced
                    && dest_suffix.all_sound_or_priced;
                let lb_fast = prefix_fast
                    .combine(shifted_fast)
                    .combine(dest_suffix.fast.after(srel_fast))
                    .priced_lower_us()
                    + min_setup;
                let lb_nom = if total_all_sound_or_priced {
                    prefix_nom
                        .combine(shifted_nom)
                        .combine(dest_suffix.nom.after(srel_nom))
                        .priced_lower_us()
                        + min_setup
                } else {
                    lb_fast
                };
                let lb_high = if total_all_sound_or_priced {
                    prefix_slow
                        .combine(shifted_slow)
                        .combine(dest_suffix.slow.after(srel_slow))
                        .priced_lower_us()
                        + min_setup
                } else {
                    lb_fast
                };
                let total_missing_union = union_missing(
                    union_missing(prefix_missing, edge.missing_union),
                    dest_suffix.missing_union,
                );
                let guaranteed_missing = !prefix_missing.is_empty()
                    || !edge.missing_union.is_empty()
                    || dest_always_missing;
                let preserves_shared_envelopes = prefix_fixed_envelopes
                    && suffix_table.region_fixed_envelopes[region_idx]
                    && dest_fixed_envelopes;
                children.push(DfsChild {
                    dest_cut,
                    region_idx,
                    alt_id,
                    pidx,
                    shifted_nom,
                    shifted_fast,
                    shifted_slow,
                    edge_all_priced: edge.all_priced,
                    edge_all_sound_or_priced: edge.all_sound_or_priced,
                    edge_missing: edge.missing_union,
                    lb_nom_us: lb_nom,
                    lb_lower_us: lb_fast,
                    lb_high_us: lb_high,
                    any_varies: edge.varies,
                    total_all_priced,
                    total_all_sound_or_priced,
                    guaranteed_missing,
                    total_missing_union,
                    preserves_shared_envelopes,
                });
            }
        }
        // Explore tightest lower-bound children first for rapid optimal incumbent discovery.
        children.sort_by(|a, b| {
            a.lb_nom_us
                .total_cmp(&b.lb_nom_us)
                .then_with(|| a.lb_lower_us.total_cmp(&b.lb_lower_us))
                .then_with(|| a.dest_cut.cmp(&b.dest_cut))
                .then_with(|| a.region_idx.cmp(&b.region_idx))
                .then_with(|| a.alt_id.cmp(&b.alt_id))
        });
        children
    };

    let mut stack: Vec<DfsFrame<'a, 't>> = Vec::with_capacity(n + 1);
    let mut live_children_count = 0usize;
    let mut coord_seq = 0usize;

    for root in roots {
        let children = build_children(
            root.cut,
            root.prefix_nom,
            root.prefix_fast,
            root.prefix_slow,
            root.prefix_all_priced,
            root.prefix_all_sound_or_priced,
            root.prefix_fixed_envelopes,
            root.prefix_missing,
            &root.pos_finish_nom,
            &root.pos_finish_fast,
            &root.pos_finish_slow,
            &root.queries,
            &mut coupling_mut,
            pricing,
        );
        live_children_count += children.len();
        bnb_stats.peak_live_children = bnb_stats.peak_live_children.max(live_children_count);
        stack.push(DfsFrame {
            cut: root.cut,
            regions: root.regions,
            queries: root.queries,
            prefix_nom: root.prefix_nom,
            prefix_fast: root.prefix_fast,
            prefix_slow: root.prefix_slow,
            prefix_all_priced: root.prefix_all_priced,
            prefix_all_sound_or_priced: root.prefix_all_sound_or_priced,
            prefix_fixed_envelopes: root.prefix_fixed_envelopes,
            prefix_missing: root.prefix_missing,
            pos_finish_nom: root.pos_finish_nom,
            pos_finish_fast: root.pos_finish_fast,
            pos_finish_slow: root.pos_finish_slow,
            children,
            cursor: 0,
        });
        bnb_stats.peak_stack_frames = bnb_stats.peak_stack_frames.max(stack.len());

        while let Some(frame) = stack.last_mut() {
            let active_nom = if want_challenger {
                best_rival_nom
            } else {
                best_primary_nom
            };
            let active_ceiling = if want_challenger {
                best_rival_upper
            } else {
                best_primary_upper
            };

            let check_fused_safe = |queries: &PrefixQueries,
                                    info: &LegalRegionInfo,
                                    lb_nom: f64,
                                    guaranteed_missing: bool,
                                    total_missing_union: MissingServiceRates,
                                    fused: &HashMap<(usize, usize), FusedBoundaryRecord>|
             -> bool {
                queries
                    .fused
                    .iter()
                    .copied()
                    .chain(
                        if queries.primary {
                            Some(info.fused_pairs())
                        } else {
                            None
                        }
                        .into_iter()
                        .flatten(),
                    )
                    .all(|pair| {
                        fused.get(&pair).is_some_and(|rec| {
                            rec.best_wall_us.is_some_and(|best_f| {
                                lb_nom > best_f && rec.missing.contains(total_missing_union)
                            }) || (guaranteed_missing
                                && !rec.missing.is_empty()
                                && rec.missing.contains(total_missing_union))
                        })
                    })
            };

            if frame.cursor >= frame.children.len() {
                live_children_count = live_children_count.saturating_sub(frame.children.len());
                stack.pop();
                continue;
            }
            let c = &frame.children[frame.cursor];
            let dest_cut = c.dest_cut;
            let region_idx = c.region_idx;
            let alt_id = c.alt_id;
            let pidx = c.pidx;
            let shifted_nom = c.shifted_nom;
            let shifted_fast = c.shifted_fast;
            let shifted_slow = c.shifted_slow;
            let edge_all_priced = c.edge_all_priced;
            let edge_all_sound_or_priced = c.edge_all_sound_or_priced;
            let edge_missing = c.edge_missing;
            let lb_nom_us = c.lb_nom_us;
            let lb_us = c.lb_lower_us;
            let lb_high_us = c.lb_high_us;
            let any_varies = c.any_varies;
            let total_all_priced = c.total_all_priced;
            let total_all_sound_or_priced = c.total_all_sound_or_priced;
            let guaranteed_missing = c.guaranteed_missing;
            let total_missing_union = c.total_missing_union;
            let preserves_shared_envelopes = c.preserves_shared_envelopes;
            frame.cursor += 1;

            let (info, _) = &proposals[region_idx];

            // Check exact sound BnB pruning criteria.
            let fused_safe = check_fused_safe(
                &frame.queries,
                info,
                lb_nom_us,
                guaranteed_missing,
                total_missing_union,
                fused,
            );

            let can_prune_nom = total_all_priced
                && active_nom.is_some_and(|nom| lb_nom_us > nom)
                && fused_safe
                && decision.excludes_priced(lb_nom_us, lb_us, any_varies);
            let can_prune_upper = active_ceiling.is_some_and(|ceil_us| lb_us > ceil_us)
                && fused_safe
                && decision.excludes_priced(lb_us, lb_us, any_varies);
            let can_prune_env = total_all_sound_or_priced
                && active_ceiling.is_some_and(|ceil_us| lb_high_us > ceil_us)
                && fused_safe
                && decision.excludes_envelope(
                    lb_us,
                    lb_nom_us,
                    lb_high_us,
                    any_varies,
                    total_missing_union,
                    preserves_shared_envelopes,
                );
            if can_prune_nom || can_prune_upper || can_prune_env {
                decision.excluded_floor(lb_us);
                bnb_stats.pruned_by_formation_floor += 1;
                stats.states_dominance_pruned += 1;
                continue;
            }

            // Advance coupling state cleanly.
            let completes = dest_cut == n;
            let mut next_queries = frame.queries.clone();
            if let Some(ctx) = coupling_mut.as_deref_mut() {
                let price = arena.get(alt_id);
                let (op_id, st_bytes) = ctx.price_coupling_delta(price);
                let Some(next_coup) =
                    ctx.advance(frame.queries.coupling, op_id, st_bytes, completes)
                else {
                    continue;
                };
                next_queries.coupling = next_coup;
            }

            let mut next_regions = Vec::with_capacity(frame.regions.len() + 1);
            next_regions.extend_from_slice(&frame.regions);
            next_regions.push(SelectedRegionChoice {
                info,
                alternative_id: alt_id,
            });

            if dest_cut != n {
                // Verify prefix boundary legality early before descending.
                let mut conv_probe = BTreeSet::new();
                let legal = crate::planning::partition::build_prefix_dag(
                    String::new(),
                    pricing.nodes,
                    pricing.dag_index,
                    |id| arena.get(id),
                    &next_regions,
                    &mut conv_probe,
                )?;
                missing_conversions.extend(conv_probe);
                let Some(prefix_dag) = legal else {
                    stats.infeasible_candidates_rejected += 1;
                    continue;
                };
                stats.states_generated += 1;
                next_queries = next_queries.extend(info);
                next_queries.shape_predicate = prefix_dag.shape_predicate;
                next_queries.loaded_revisions = prefix_dag.loaded_revisions;
                // Maintain UnifiedCutInterface response_regime (serialize_workgroup,
                // extrapolated_working_set, and retained PortIncidenceSufficientState)
                // across non-terminal DFS descent matching DP.
                let edge_price = arena.get(alt_id);
                for launch_node in &edge_price.launches {
                    if let Ok(c) = pricing.prices.launch(launch_node) {
                        next_queries.response_regime.serialize_workgroup |=
                            c.service_load.serialize_workgroup;
                        next_queries.response_regime.extrapolated_working_set |=
                            c.service_load.extrapolated_working_set;
                    }
                }
                let (
                    next_nom,
                    next_fast,
                    next_slow,
                    next_all_priced,
                    next_all_sound_or_priced,
                    next_missing,
                    next_pos_finish_nom,
                    next_pos_finish_fast,
                    next_pos_finish_slow,
                ) = if prefix_dag.dag.exchanges.is_empty() {
                    if let Some((pf, c_nom, c_fast, c_slow)) = price_dag_floor(
                        &prefix_dag.dag,
                        &mut pricing.prices,
                        suffix_table.bounds,
                        target,
                        resources,
                    ) {
                        let terms = prefix_dag.dag.nodes.len().saturating_mul(2).max(1);
                        let disc = (1.0 - (terms as f64).next_up() * f64::EPSILON)
                            .next_down()
                            .max(0.0);
                        let mut pfn = vec![0.0; n];
                        let mut pff = vec![0.0; n];
                        let mut pfs = vec![0.0; n];
                        for (r_idx, reg) in next_regions.iter().enumerate() {
                            let (s, e) = prefix_dag.region_launch_ranges[r_idx];
                            let en = (s..e)
                                .map(|k| c_nom.earliest_finish_us[k])
                                .fold(0.0, f64::max);
                            let ef = (s..e)
                                .map(|k| c_fast.earliest_finish_us[k])
                                .fold(0.0, f64::max)
                                .min(en);
                            let es = (s..e)
                                .map(|k| c_slow.earliest_finish_us[k])
                                .fold(0.0, f64::max);
                            let en_d = (en * disc).next_down().max(0.0);
                            let ef_d = (ef * disc).next_down().max(0.0);
                            let es_d = (es * disc).next_down().max(0.0);
                            for &q in &reg.info.positions {
                                pfn[q] = en_d;
                                pff[q] = ef_d;
                                pfs[q] = es_d;
                            }
                        }
                        (
                            pf.nom,
                            pf.fast,
                            pf.slow,
                            pf.all_priced,
                            pf.all_sound_or_priced,
                            pf.missing_union,
                            pfn,
                            pff,
                            pfs,
                        )
                    } else {
                        let mut pfn = frame.pos_finish_nom.clone();
                        let mut pff = frame.pos_finish_fast.clone();
                        let mut pfs = frame.pos_finish_slow.clone();
                        for &q in &info.positions {
                            pfn[q] = shifted_nom.span();
                            pff[q] = shifted_fast.span();
                            pfs[q] = shifted_slow.span();
                        }
                        (
                            frame.prefix_nom.combine(shifted_nom),
                            frame.prefix_fast.combine(shifted_fast),
                            frame.prefix_slow.combine(shifted_slow),
                            frame.prefix_all_priced && edge_all_priced,
                            frame.prefix_all_sound_or_priced && edge_all_sound_or_priced,
                            union_missing(frame.prefix_missing, edge_missing),
                            pfn,
                            pff,
                            pfs,
                        )
                    }
                } else {
                    let mut pfn = frame.pos_finish_nom.clone();
                    let mut pff = frame.pos_finish_fast.clone();
                    let mut pfs = frame.pos_finish_slow.clone();
                    for &q in &info.positions {
                        pfn[q] = shifted_nom.span();
                        pff[q] = shifted_fast.span();
                        pfs[q] = shifted_slow.span();
                    }
                    (
                        frame.prefix_nom.combine(shifted_nom),
                        frame.prefix_fast.combine(shifted_fast),
                        frame.prefix_slow.combine(shifted_slow),
                        frame.prefix_all_priced && edge_all_priced,
                        frame.prefix_all_sound_or_priced && edge_all_sound_or_priced,
                        union_missing(frame.prefix_missing, edge_missing),
                        pfn,
                        pff,
                        pfs,
                    )
                };

                let next_fixed_envelopes = frame.prefix_fixed_envelopes
                    && suffix_table.region_fixed_envelopes[region_idx];
                let children = build_children(
                    dest_cut,
                    next_nom,
                    next_fast,
                    next_slow,
                    next_all_priced,
                    next_all_sound_or_priced,
                    next_fixed_envelopes,
                    next_missing,
                    &next_pos_finish_nom,
                    &next_pos_finish_fast,
                    &next_pos_finish_slow,
                    &next_queries,
                    &mut coupling_mut,
                    pricing,
                );
                live_children_count += children.len();
                bnb_stats.peak_live_children =
                    bnb_stats.peak_live_children.max(live_children_count);
                stack.push(DfsFrame {
                    cut: dest_cut,
                    regions: next_regions,
                    queries: next_queries,
                    prefix_nom: next_nom,
                    prefix_fast: next_fast,
                    prefix_slow: next_slow,
                    prefix_all_priced: next_all_priced,
                    prefix_all_sound_or_priced: next_all_sound_or_priced,
                    prefix_fixed_envelopes: next_fixed_envelopes,
                    prefix_missing: next_missing,
                    pos_finish_nom: next_pos_finish_nom,
                    pos_finish_fast: next_pos_finish_fast,
                    pos_finish_slow: next_pos_finish_slow,
                    children,
                    cursor: 0,
                });
                bnb_stats.peak_stack_frames = bnb_stats.peak_stack_frames.max(stack.len());
                continue;
            }

            // Terminal cut `dest_cut == n`: evaluate full DAG and fold exact objective.
            let coord = PlanCoordinate::new(n, coord_seq, frame.cut, alt_id.0, pidx);
            coord_seq += 1;
            let Some(mut state) = pricing.evaluate(
                coord.to_string(),
                |id| arena.get(id),
                next_regions,
                &next_queries,
                false,
                missing_conversions,
                stats,
                per_node_rejections,
                rejected_alternatives,
            )?
            else {
                continue;
            };

            // Unified exact objective: `JacksonWallBound(P) + terminal_setup_us(coupling(P))`.
            let setup_us = if let Some(ctx) = coupling_mut.as_deref() {
                let s = ctx.terminal_setup_us(state.queries.coupling)?;
                if s > 0.0 {
                    state.cost.effective_wall_us += s;
                }
                s
            } else {
                0.0
            };

            stats.complete_plans_evaluated += 1;
            *missing |= state.cost.service_load.missing;

            if state.queries.primary {
                decision.observe(
                    coord,
                    &state.dag,
                    &state.cost,
                    target,
                    resources,
                    required_ctas,
                );
            }
            for &pair in &state.queries.fused {
                let rec = fused.entry(pair).or_default();
                if let Ok(t) = state.cost.predicted_us() {
                    rec.best_wall_us = Some(rec.best_wall_us.map_or(t, |old| old.min(t)));
                } else {
                    rec.missing |= state.cost.service_load.missing;
                }
            }

            let cand_nom = (!state.cost.service_load.missing.has_work_envelope())
                .then(|| state.cost.predicted_us().ok())
                .flatten()
                .filter(|v| v.is_finite());
            let cand_upper = compute_upper(&state, &pricing.prices, setup_us);

            if !want_challenger {
                if state.queries.primary {
                    if let Some(nom) = cand_nom {
                        best_primary_nom = Some(best_primary_nom.map_or(nom, |cur| cur.min(nom)));
                    }
                    if let Some(u) = cand_upper {
                        best_primary_upper = Some(best_primary_upper.map_or(u, |cur| cur.min(u)));
                    }
                    primary.consider(
                        state,
                        |p| &p.cost,
                        compare_states,
                        |p| {
                            p.dag
                                .replay_envelope_us(target, resources, required_ctas)
                                .map(|u| u + setup_us)
                        },
                    );
                }
            } else {
                let same_fn = challenger_same.expect("want_challenger implies same_fn");
                let better_than_primary = state.queries.primary
                    && best_primary_state
                        .as_ref()
                        .is_none_or(|best| compare_states(&state, best).is_lt());
                if better_than_primary {
                    if let Some(old_primary) = best_primary_state.take() {
                        if !same_fn(&state, &old_primary) {
                            let old_better_rival = best_rival_state
                                .as_ref()
                                .is_none_or(|r| compare_states(&old_primary, r).is_lt());
                            if old_better_rival {
                                best_rival_nom = best_primary_nom;
                                best_rival_upper = best_primary_upper;
                                best_rival_state = Some(old_primary);
                            }
                        }
                    }
                    best_primary_nom = cand_nom;
                    best_primary_upper = cand_upper;
                    best_primary_state = Some(state);
                } else if let Some(ref cur_primary) = best_primary_state {
                    if !same_fn(&state, cur_primary) {
                        let better_rival = best_rival_state
                            .as_ref()
                            .is_none_or(|r| compare_states(&state, r).is_lt());
                        if better_rival {
                            best_rival_nom = cand_nom;
                            best_rival_upper = cand_upper;
                            best_rival_state = Some(state);
                        }
                    }
                }
            }
        }
    }

    if want_challenger {
        let setup_of = |p: &PrefixSearchState<'_>| -> f64 {
            coupling_mut
                .as_deref()
                .and_then(|ctx| ctx.terminal_setup_us(p.queries.coupling).ok())
                .unwrap_or(0.0)
        };
        if let Some(w) = best_primary_state {
            primary.consider(
                w,
                |p| &p.cost,
                compare_states,
                |p| {
                    p.dag
                        .replay_envelope_us(target, resources, required_ctas)
                        .map(|u| u + setup_of(p))
                },
            );
        }
        if let Some(r) = best_rival_state {
            alternative.consider(
                r,
                |p| &p.cost,
                compare_states,
                |p| {
                    p.dag
                        .replay_envelope_us(target, resources, required_ctas)
                        .map(|u| u + setup_of(p))
                },
            );
        }
    }

    Ok(bnb_stats)
}
