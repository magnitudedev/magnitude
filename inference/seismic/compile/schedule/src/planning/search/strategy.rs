//! Weighted separator elimination, connected-component decomposition,
//! articulation-cut & canonical block template detection, and deterministic
//! exact execution strategy selection (`tractability.md`).
//!
//! Inviolable contract: RAM and width estimates choose ONLY *how* to execute
//! the exact solve (transfer squaring vs S5 pullback vs tabulated DP vs
//! `O(w)`-RAM DFS BnB). They NEVER cap beams, set timeouts, or approximate.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::planning::partition::{
    AlternativeId, DagIndex, LegalRegionInfo, RegionPrice, StepOperatorNode,
};
use crate::planning::providers::SlotArena;

use super::{S5Eligibility, SearchExecutionConfig};

// ---------------------------------------------------------------------------
// Connected-Component Decomposition over Active Non-Singleton Scopes
// ---------------------------------------------------------------------------

/// Split active variables `0..num_vars` into canonical sorted connected
/// components induced by shared `scopes` (absorbed from the removed
/// `solver/src/decomposition.rs` primitive).
pub fn split_connected_components(num_vars: usize, scopes: &[Vec<usize>]) -> Vec<Vec<usize>> {
    if num_vars == 0 {
        return Vec::new();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_vars];
    for scope in scopes {
        if scope.len() <= 1 {
            continue;
        }
        let first = scope[0];
        if first >= num_vars {
            continue;
        }
        for &other in &scope[1..] {
            if other < num_vars && other != first {
                adj[first].push(other);
                adj[other].push(first);
            }
        }
    }
    let mut visited = vec![false; num_vars];
    let mut components = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..num_vars {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }
    components
}

// ---------------------------------------------------------------------------
// Weighted Separator Elimination (Exact Subset DP for |C| <= 14, Greedy > 14)
// ---------------------------------------------------------------------------

/// Exact subset-DP threshold (`2^14 = 16,384` states, solving in < 2 ms).
pub const EXACT_SEPARATOR_DP_MAX_VARS: usize = 14;

/// Output of weighted separator elimination over the schedule interaction graph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeparatorAnalysis {
    /// Deterministic elimination order over active variables `0..num_vars`.
    pub elimination_order: Vec<usize>,
    /// Upper bound on unweighted treewidth (`max |N_elim(v)|`).
    pub treewidth_bound: usize,
    /// Upper bound on weighted width `max_v (log2(d_v) + sum_{u in N_elim(v)} log2(d_u))`.
    pub weighted_width_log2: f64,
    /// Lower bound on treewidth from largest clique encountered (`max_clique - 1`).
    pub clique_lower_bound: usize,
    /// Connected components of the interaction graph.
    pub components: Vec<Vec<usize>>,
    /// True iff every component was solved by exact subset DP (`|C| <= 14`).
    pub exact_dp_used: bool,
}

/// Analyze the schedule interaction graph using connected-component splitting,
/// exact subset DP (`W(S) = min_{v not in S} max(c(S, v), W(S U {v}))`) for
/// components with `|C| <= 14`, and deterministic min-weighted-closed-neighborhood-product
/// greedy elimination + clique lower bound for `|C| > 14`.
pub fn analyze_separators(
    num_vars: usize,
    domain_sizes: &[usize],
    edges: &[(usize, usize)],
) -> SeparatorAnalysis {
    assert_eq!(domain_sizes.len(), num_vars);
    let scopes: Vec<Vec<usize>> = edges.iter().map(|&(u, v)| vec![u, v]).collect();
    let components = split_connected_components(num_vars, &scopes);

    let mut global_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_vars];
    for &(u, v) in edges {
        if u < num_vars && v < num_vars && u != v {
            global_adj[u].insert(v);
            global_adj[v].insert(u);
        }
    }

    let mut elimination_order = Vec::with_capacity(num_vars);
    let mut treewidth_bound = 0usize;
    let mut weighted_width_log2 = 0.0f64;
    let mut clique_lower_bound = 0usize;
    let mut exact_dp_used = true;

    for comp in &components {
        let k = comp.len();
        if k == 0 {
            continue;
        }
        if k == 1 {
            let v = comp[0];
            let w = (domain_sizes[v].max(1) as f64).log2();
            weighted_width_log2 = weighted_width_log2.max(w);
            elimination_order.push(v);
            continue;
        }

        // Build local adjacency for this component.
        let mut local_adj: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (li, &u) in comp.iter().enumerate() {
            for (lj, &v) in comp.iter().enumerate() {
                if li != lj && global_adj[u].contains(&v) {
                    local_adj[li].push(lj);
                }
            }
        }
        let log_w: Vec<f64> = comp
            .iter()
            .map(|&v| (domain_sizes[v].max(1) as f64).log2())
            .collect();

        // Compute greedy max-clique lower bound on the component graph.
        let comp_clique = max_clique_lower_bound(&local_adj);
        clique_lower_bound = clique_lower_bound.max(comp_clique.saturating_sub(1));

        if k <= EXACT_SEPARATOR_DP_MAX_VARS {
            let (order, tw, ww) = exact_subset_dp_elimination(&local_adj, &log_w);
            treewidth_bound = treewidth_bound.max(tw);
            weighted_width_log2 = weighted_width_log2.max(ww);
            for li in order {
                elimination_order.push(comp[li]);
            }
        } else {
            exact_dp_used = false;
            let (order, tw, ww) = greedy_min_weighted_neighborhood(&local_adj, &log_w);
            treewidth_bound = treewidth_bound.max(tw);
            weighted_width_log2 = weighted_width_log2.max(ww);
            for li in order {
                elimination_order.push(comp[li]);
            }
        }
    }

    SeparatorAnalysis {
        elimination_order,
        treewidth_bound,
        weighted_width_log2,
        clique_lower_bound,
        components,
        exact_dp_used,
    }
}

/// Exact subset DP over `S ⊆ {0..k}` (`k <= 14`):
/// `W(S) = min_{v not in S} max(c(S, v), W(S U {v}))`
/// where `c(S, v)` is the weighted closed-neighborhood size of `v` in the
/// elimination graph obtained after eliminating `S` (i.e. vertices reachable
/// from `v` through paths whose internal vertices lie in `S`).
fn exact_subset_dp_elimination(
    adj: &[Vec<usize>],
    log_w: &[f64],
) -> (Vec<usize>, usize, f64) {
    let k = adj.len();
    let total_masks = 1usize << k;
    let mut adj_mask = vec![0u16; k];
    for (u, nbrs) in adj.iter().enumerate() {
        for &v in nbrs {
            adj_mask[u] |= 1u16 << v;
        }
    }

    // Exact neighborhood of `v` in remaining vertices `V \ (S U {v})` when `S`
    // has been eliminated: BFS from `v` through `S` to collect adjacent
    // uneliminated vertices.
    let elim_neighbors = |mask: usize, v: usize| -> u16 {
        let s_bits = mask as u16;
        let mut visited_s = 0u16;
        let mut frontier = adj_mask[v] & s_bits;
        let mut outside = adj_mask[v] & !s_bits & !(1u16 << v);
        while frontier != 0 {
            let bit = frontier & frontier.wrapping_neg();
            frontier ^= bit;
            visited_s |= bit;
            let u = bit.trailing_zeros() as usize;
            let nbrs = adj_mask[u];
            outside |= nbrs & !s_bits & !(1u16 << v);
            frontier |= nbrs & s_bits & !visited_s;
        }
        outside
    };

    let mut dp_weight = vec![f64::INFINITY; total_masks];
    let mut dp_tw = vec![usize::MAX; total_masks];
    let mut choice = vec![0u8; total_masks];
    dp_weight[total_masks - 1] = 0.0;
    dp_tw[total_masks - 1] = 0;

    for mask in (0..(total_masks - 1)).rev() {
        let mut best_w = f64::INFINITY;
        let mut best_tw = usize::MAX;
        let mut best_v = 0u8;
        for v in 0..k {
            if (mask >> v) & 1 != 0 {
                continue;
            }
            let nbrs = elim_neighbors(mask, v);
            let deg = nbrs.count_ones() as usize;
            let mut w_bag = log_w[v];
            let mut bits = nbrs;
            while bits != 0 {
                let b = bits & bits.wrapping_neg();
                bits ^= b;
                w_bag += log_w[b.trailing_zeros() as usize];
            }
            let next_mask = mask | (1usize << v);
            let cand_w = w_bag.max(dp_weight[next_mask]);
            let cand_tw = deg.max(dp_tw[next_mask]);
            let better = cand_w
                .total_cmp(&best_w)
                .then_with(|| cand_tw.cmp(&best_tw))
                .is_lt();
            if better {
                best_w = cand_w;
                best_tw = cand_tw;
                best_v = v as u8;
            }
        }
        dp_weight[mask] = best_w;
        dp_tw[mask] = best_tw;
        choice[mask] = best_v;
    }

    let mut order = Vec::with_capacity(k);
    let mut cur = 0usize;
    while cur != total_masks - 1 {
        let v = choice[cur] as usize;
        order.push(v);
        cur |= 1usize << v;
    }
    (order, dp_tw[0], dp_weight[0])
}

/// Deterministic min-weighted-closed-neighborhood-product greedy elimination
/// for components larger than [`EXACT_SEPARATOR_DP_MAX_VARS`].
fn greedy_min_weighted_neighborhood(
    adj: &[Vec<usize>],
    log_w: &[f64],
) -> (Vec<usize>, usize, f64) {
    let k = adj.len();
    let mut active_adj: Vec<BTreeSet<usize>> = adj
        .iter()
        .map(|nbrs| nbrs.iter().copied().collect())
        .collect();
    let mut alive = vec![true; k];
    let mut order = Vec::with_capacity(k);
    let mut max_tw = 0usize;
    let mut max_ww = 0.0f64;

    for _ in 0..k {
        let mut best_v = None;
        let mut best_score = f64::INFINITY;
        let mut best_deg = usize::MAX;
        for v in 0..k {
            if !alive[v] {
                continue;
            }
            let deg = active_adj[v].len();
            let mut score = log_w[v];
            for &u in &active_adj[v] {
                score += log_w[u];
            }
            let is_better = best_v.is_none()
                || score
                    .total_cmp(&best_score)
                    .then_with(|| deg.cmp(&best_deg))
                    .is_lt();
            if is_better {
                best_v = Some(v);
                best_score = score;
                best_deg = deg;
            }
        }
        let v = best_v.expect("remaining alive vertex");
        alive[v] = false;
        order.push(v);
        max_tw = max_tw.max(best_deg);
        max_ww = max_ww.max(best_score);

        let nbrs: Vec<usize> = active_adj[v].iter().copied().collect();
        active_adj[v].clear();
        for &u in &nbrs {
            active_adj[u].remove(&v);
        }
        // Fill-in clique on neighbors of `v`.
        for i in 0..nbrs.len() {
            for j in (i + 1)..nbrs.len() {
                let (a, b) = (nbrs[i], nbrs[j]);
                active_adj[a].insert(b);
                active_adj[b].insert(a);
            }
        }
    }

    (order, max_tw, max_ww)
}

/// Deterministic greedy max-clique size lower bound (`max_clique - 1 <= tw`).
fn max_clique_lower_bound(adj: &[Vec<usize>]) -> usize {
    let k = adj.len();
    let sets: Vec<BTreeSet<usize>> = adj.iter().map(|n| n.iter().copied().collect()).collect();
    let mut best = 1usize;
    for start in 0..k {
        let mut clique = vec![start];
        let mut candidates: Vec<usize> = sets[start].iter().copied().collect();
        candidates.sort_by(|a, b| sets[*b].len().cmp(&sets[*a].len()).then_with(|| a.cmp(b)));
        for c in candidates {
            if clique.iter().all(|&member| sets[member].contains(&c)) {
                clique.push(c);
            }
        }
        best = best.max(clique.len());
    }
    best
}

// ---------------------------------------------------------------------------
// Articulation-Cut & Canonical Block Template Detection
// ---------------------------------------------------------------------------

/// One closed operator block `[start_pos..end_pos)` bounded by mandatory
/// articulation cuts `start_pos` and `end_pos`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArticulationBlock {
    pub block_idx: usize,
    pub start_pos: usize,
    pub end_pos: usize,
    /// Canonical template ID (`0..distinct_templates`); identical template IDs
    /// share structurally and physically identical operators, wires, offers,
    /// and `F2` loaded resource snapshots.
    pub template_id: usize,
    /// Proposal indices in `proposals_by_region` belonging strictly to this block.
    pub proposal_indices: Vec<usize>,
}

/// Decomposition of a step graph into closed articulation blocks and canonical
/// block templates (zero model-name heuristics).
#[derive(Clone, Debug)]
pub struct ArticulationDecomposition {
    /// Mandatory closed articulation cut positions `0 = k_0 < k_1 < ... < k_r = n`.
    pub cuts: Vec<usize>,
    pub blocks: Vec<ArticulationBlock>,
    pub distinct_templates: usize,
}

impl ArticulationDecomposition {
    pub fn has_repeated_templates(&self) -> bool {
        self.blocks.len() >= 2 && self.distinct_templates < self.blocks.len()
    }
}

/// Detect mandatory closed articulation cuts `0 = k_0 < k_1 < ... < k_r = n`
/// on `ideals::Cuts` and group blocks by canonical template signature (including
/// exact `F2` `residency` snapshots on every offered launch).
pub(crate) fn detect_articulation_blocks(
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    graph: super::CutGraphView<'_>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    arena: &SlotArena<AlternativeId, RegionPrice>,
) -> ArticulationDecomposition {
    let n = nodes.len();
    if n < 2 {
        return ArticulationDecomposition {
            cuts: vec![0, n],
            blocks: vec![ArticulationBlock {
                block_idx: 0,
                start_pos: 0,
                end_pos: n,
                template_id: 0,
                proposal_indices: (0..proposals.len()).collect(),
            }],
            distinct_templates: 1,
        };
    }

    // 1. A candidate cut `k in 1..n` is a closed articulation cut iff:
    //    (a) no offered region spans across `k` (`min_pos < k <= max_pos`),
    //    (b) no dependency edge goes backward across `k` (`pred >= k` for `v < k`),
    //    (c) no non-natural cut in `ideals::Cuts` bridges `k` (all incoming edges
    //        to cuts with `prefix <= k` come from cuts with `prefix <= k`, and
    //        removing cut `k` disconnects `0` from `n` in `ideals::Cuts`).
    let mut crossed = vec![false; n + 1];
    for (info, _) in proposals {
        let min_p = *info.positions.first().expect("nonempty region");
        let max_p = *info.positions.last().expect("nonempty region");
        for k in (min_p + 1)..=max_p {
            crossed[k] = true;
        }
    }
    for (v, deps) in dag_index.deps.iter().enumerate() {
        for &pred in deps {
            if pred >= v {
                for k in (v + 1)..=pred.min(n) {
                    crossed[k] = true;
                }
            }
        }
    }

    // Build outgoing adjacency on `ideals::Cuts` to verify cut-vertex dominance.
    let num_cuts = graph.incoming.len();
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); num_cuts];
    for &dest in graph.order {
        for &(src, _) in &graph.incoming[dest] {
            outgoing[src].push(dest);
        }
    }
    let reaches_n_without = |blocked_cut: usize| -> bool {
        let mut visited = vec![false; num_cuts];
        let mut stack = vec![0usize];
        visited[0] = true;
        while let Some(u) = stack.pop() {
            if u == n {
                return true;
            }
            for &v in &outgoing[u] {
                if v != blocked_cut && !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        false
    };

    let mut cuts = vec![0usize];
    for k in 1..n {
        if !crossed[k] && !reaches_n_without(k) {
            cuts.push(k);
        }
    }
    cuts.push(n);

    // 2. Enforce 1-hop Markov wire boundary: drop any internal cut `k_t` that
    //    is bypassed by a long-range wire or dependency skipping an entire block
    //    (producer < k_{t-1} and consumer >= k_t, or producer < k_t and consumer >= k_{t+1}).
    loop {
        if cuts.len() <= 2 {
            break;
        }
        let mut remove_idx = None;
        for t in 1..(cuts.len() - 1) {
            let prev_cut = cuts[t - 1];
            let curr_cut = cuts[t];
            let next_cut = cuts[t + 1];
            let long_wire = dag_index.wires.values().any(|w| {
                w.producer_pos < curr_cut
                    && w.consumer_positions.iter().any(|&(cpos, _)| {
                        (w.producer_pos < prev_cut && cpos >= curr_cut)
                            || (w.producer_pos < curr_cut && cpos >= next_cut)
                    })
            });
            let long_dep = dag_index.deps.iter().enumerate().any(|(cpos, deps)| {
                deps.iter().any(|&p| {
                    (p < prev_cut && cpos >= curr_cut) || (p < curr_cut && cpos >= next_cut)
                })
            });
            if long_wire || long_dep {
                remove_idx = Some(t);
                break;
            }
        }
        if let Some(t) = remove_idx {
            cuts.remove(t);
        } else {
            break;
        }
    }

    // 3. Assign proposals to blocks and compute canonical template digests.
    let num_blocks = cuts.len() - 1;
    let mut block_proposals: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    for (ridx, (info, _)) in proposals.iter().enumerate() {
        let first = info.positions[0];
        let bidx = cuts.partition_point(|&c| c <= first) - 1;
        block_proposals[bidx].push(ridx);
    }

    let mut template_map: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
    let mut blocks = Vec::with_capacity(num_blocks);

    for bidx in 0..num_blocks {
        let start = cuts[bidx];
        let end = cuts[bidx + 1];
        let sig = canonical_block_signature(
            start,
            end,
            nodes,
            dag_index,
            proposals,
            &block_proposals[bidx],
            arena,
        );
        let next_id = template_map.len();
        let template_id = *template_map.entry(sig).or_insert(next_id);
        blocks.push(ArticulationBlock {
            block_idx: bidx,
            start_pos: start,
            end_pos: end,
            template_id,
            proposal_indices: std::mem::take(&mut block_proposals[bidx]),
        });
    }

    ArticulationDecomposition {
        cuts,
        blocks,
        distinct_templates: template_map.len(),
    }
}

/// Deterministic canonical signature of block `[start..end)` covering:
/// - relative operator structure, barrier flags, dispatch regimes, parallel domains,
/// - relative internal & boundary wire geometry/bytes/dtypes/reprs,
/// - relative internal & boundary dependencies,
/// - EVERY offered `RegionPrice` alternative including exact launch specs,
///   `F2` `residency: Option<FormedKernelResources>`, internal edges,
///   continuations, effects, and collective exchange specs.
fn canonical_block_signature(
    start: usize,
    end: usize,
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    prop_indices: &[usize],
    arena: &SlotArena<AlternativeId, RegionPrice>,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(512);
    let len = end - start;
    buf.extend_from_slice(&(len as u64).to_le_bytes());

    // Node local descriptions (excluding global `node_idx` and `entry_name` suffix).
    for pos in start..end {
        let node = &nodes[pos];
        let mut local_deps: Vec<isize> = dag_index.deps[pos]
            .iter()
            .map(|&d| d as isize - start as isize)
            .collect();
        local_deps.sort_unstable();
        buf.extend_from_slice(&(local_deps.len() as u64).to_le_bytes());
        for d in local_deps {
            buf.extend_from_slice(&(d as i64).to_le_bytes());
        }
        buf.push(u8::from(node.barrier_flags.has_sync_or_event_barrier));
        buf.push(u8::from(node.barrier_flags.has_external_host_read));
        buf.push(u8::from(node.barrier_flags.has_collective));
        buf.push(u8::from(node.barrier_flags.has_ring_protocol));
        buf.push(u8::from(node.barrier_flags.has_cross_step_publish));
        buf.extend_from_slice(format!("{:?}|{:?}", node.regime, node.parallel_domain).as_bytes());
        buf.push(0xFF);
        // Ports (relative to whether a wire is internal, incoming boundary, or outgoing boundary).
        buf.extend_from_slice(&(node.inputs.len() as u64).to_le_bytes());
        for inp in &node.inputs {
            buf.extend_from_slice(inp.port_name.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&inp.byte_size.to_le_bytes());
            buf.extend_from_slice(format!("{:?}|{:?}|{:?}", inp.dtype, inp.repr, inp.geometry).as_bytes());
            if let Some(vid) = inp.value_id {
                if let Some(w) = dag_index.wires.get(&vid) {
                    let rel_prod = w.producer_pos as isize - start as isize;
                    buf.extend_from_slice(&(rel_prod as i64).to_le_bytes());
                }
            }
            buf.push(0xFE);
        }
        buf.extend_from_slice(&(node.outputs.len() as u64).to_le_bytes());
        for out in &node.outputs {
            buf.extend_from_slice(out.port_name.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&out.byte_size.to_le_bytes());
            buf.extend_from_slice(format!("{:?}|{:?}|{:?}", out.dtype, out.repr, out.geometry).as_bytes());
            buf.push(u8::from(out.escaped_external));
            buf.push(u8::from(out.has_implicit_or_inverse_consumer));
            buf.push(u8::from(out.has_external_state_effect));
            if let Some(vid) = out.value_id {
                if let Some(w) = dag_index.wires.get(&vid) {
                    let mut rel_cons: Vec<isize> = w
                        .consumer_positions
                        .iter()
                        .map(|&(c, _)| c as isize - start as isize)
                        .collect();
                    rel_cons.sort_unstable();
                    buf.extend_from_slice(&(rel_cons.len() as u64).to_le_bytes());
                    for c in rel_cons {
                        buf.extend_from_slice(&(c as i64).to_le_bytes());
                    }
                }
            }
            buf.push(0xFD);
        }
    }

    // Proposals in canonical relative-position order.
    let mut sorted_props: Vec<usize> = prop_indices.to_vec();
    sorted_props.sort_by(|&a, &b| proposals[a].0.positions.cmp(&proposals[b].0.positions));
    buf.extend_from_slice(&(sorted_props.len() as u64).to_le_bytes());
    for ridx in sorted_props {
        let (info, ids) = &proposals[ridx];
        buf.extend_from_slice(&(info.positions.len() as u64).to_le_bytes());
        for &p in &info.positions {
            buf.extend_from_slice(&((p - start) as u64).to_le_bytes());
        }
        buf.extend_from_slice(&info.elided_bytes.to_le_bytes());
        buf.extend_from_slice(&(ids.len() as u64).to_le_bytes());
        for raw in ids.clone() {
            let price = arena.get(AlternativeId(raw));
            buf.extend_from_slice(&(price.launches.len() as u64).to_le_bytes());
            for launch in &price.launches {
                // Include full physical spec + exact `F2` loaded residency snapshot
                // (omitting only the diagnostic `id` string which may contain global node index).
                let mut normalized_launch = launch.launch.clone();
                normalized_launch.id.clear();
                buf.extend_from_slice(
                    format!("{:?}|{:?}", normalized_launch, launch.residency).as_bytes(),
                );
                buf.push(0xFC);
            }
            buf.extend_from_slice(
                format!(
                    "{:?}|{:?}|{:?}|{}",
                    price.internal_edges,
                    price.continuation,
                    price.effects,
                    price.internal_global_bytes
                )
                .as_bytes(),
            );
            if let Some(ex) = &price.exchange {
                buf.extend_from_slice(
                    format!(
                        "EX:{:?}|{:?}|{:?}|{}|{}|{:016x}",
                        ex.target(),
                        ex.algorithm(),
                        ex.transport(),
                        ex.payload_bytes(),
                        ex.exact(),
                        ex.estimated_us().to_bits()
                    )
                    .as_bytes(),
                );
            }
            buf.push(0xFB);
        }
    }
    buf
}

// ---------------------------------------------------------------------------
// Deterministic Exact Execution Strategy Selector
// ---------------------------------------------------------------------------

/// Selected exact execution strategy for `UnifiedPartitionSearch`.
#[derive(Clone, Debug)]
pub enum ExecutionPlan {
    /// Repeated articulation-block associative transfer squaring (`WitnessTree`).
    RepeatedBlockTransfer {
        decomposition: ArticulationDecomposition,
        separator: SeparatorAnalysis,
    },
    /// Coupled exact S5 backward max-plus pullback + `RayCoverCertificate`.
    S5MaxPlusPullback {
        separator: SeparatorAnalysis,
    },
    /// Forward order-ideal DP with outward-rounded backward `D[i, j]` difference
    /// bounds and seamless mid-DP spill-to-DFS guard.
    OrderIdealDpWithDiffBounds {
        spill_threshold_bytes: usize,
        use_diff_bounds: bool,
        separator: SeparatorAnalysis,
    },
    /// Stack-safe `O(w)`-RAM iterative DFS exact Branch-and-Bound with
    /// reverse-topological `FormationFloor` suffix bounds.
    OOfWRamDfsBnB {
        separator: SeparatorAnalysis,
    },
}

/// Deterministic strategy selector over the exact same feasible set and objective.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_execution_plan(
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    graph: super::CutGraphView<'_>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    compressed_alt_counts: &[usize],
    arena: &SlotArena<AlternativeId, RegionPrice>,
    exec_cfg: SearchExecutionConfig,
    s5_eligibility: S5Eligibility,
    allow_transfer_squaring: bool,
    allow_dfs_bnb: bool,
) -> ExecutionPlan {
    let n = nodes.len();

    // Build schedule interaction graph for weighted separator analysis.
    let mut domain_sizes = vec![1usize; n];
    let mut edges = Vec::new();
    for (v, deps) in dag_index.deps.iter().enumerate() {
        for &pred in deps {
            edges.push((pred, v));
        }
    }
    for w in dag_index.wires.values() {
        for &(cpos, _) in &w.consumer_positions {
            edges.push((w.producer_pos, cpos));
        }
    }
    for (ridx, (info, ids)) in proposals.iter().enumerate() {
        let count = compressed_alt_counts
            .get(ridx)
            .copied()
            .unwrap_or_else(|| ids.len())
            .max(1);
        for &p in &info.positions {
            domain_sizes[p] = domain_sizes[p].saturating_add(count);
        }
        for i in 0..info.positions.len() {
            for j in (i + 1)..info.positions.len() {
                edges.push((info.positions[i], info.positions[j]));
            }
        }
    }
    let separator = analyze_separators(n, &domain_sizes, &edges);

    // 1. Repeated articulation-block transfer squaring when structurally eligible
    //    AND every inter-block boundary satisfies the exact M3b serial-reset proof.
    if allow_transfer_squaring && exec_cfg.enable_transfer_squaring && n >= 2 {
        let decomp = detect_articulation_blocks(nodes, dag_index, graph, proposals, arena);
        let all_serial_boundaries = decomp.blocks.windows(2).all(|pair| {
            super::transfer::certify_serial_block_boundary(
                pair[0].start_pos,
                pair[0].end_pos,
                pair[1].end_pos,
                dag_index,
            )
        });
        if decomp.has_repeated_templates() && all_serial_boundaries && exec_cfg.target_table_bytes > 0 {
            return ExecutionPlan::RepeatedBlockTransfer {
                decomposition: decomp,
                separator,
            };
        }
    }

    // 2. Coupled exact S5 max-plus pullback when S5Eligibility holds and
    //    caller did not force zero-table DFS BnB.
    if s5_eligibility.eligible && exec_cfg.target_table_bytes > 0 {
        return ExecutionPlan::S5MaxPlusPullback { separator };
    }

    // 3. Estimate peak live DP table bytes from `ideals::Cuts` active cut width
    //    using admitted alternative counts. Any cut graph whose DP table
    //    exceeds `target_table_bytes` routes cleanly to exact DFS BnB.
    let est_dp_bytes = estimate_dp_table_bytes(graph, proposals, compressed_alt_counts);
    if allow_dfs_bnb
        && (exec_cfg.target_table_bytes == 0 || est_dp_bytes > exec_cfg.target_table_bytes)
    {
        return ExecutionPlan::OOfWRamDfsBnB { separator };
    }

    ExecutionPlan::OrderIdealDpWithDiffBounds {
        spill_threshold_bytes: exec_cfg.target_table_bytes,
        use_diff_bounds: exec_cfg.enable_diff_bounds,
        separator,
    }
}

/// Conservative RAM estimate for tabulated order-ideal DP in bytes.
fn estimate_dp_table_bytes(
    graph: super::CutGraphView<'_>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    compressed_alt_counts: &[usize],
) -> usize {
    let mut max_fanin_alts = 1usize;
    let mut live_cuts = 1usize;
    let mut peak_live_cuts = 1usize;
    for &cut in graph.order {
        let mut cut_alts = 0usize;
        for &(_, ridx) in &graph.incoming[cut] {
            let count = compressed_alt_counts
                .get(ridx)
                .copied()
                .unwrap_or_else(|| proposals[ridx].1.len());
            cut_alts = cut_alts.saturating_add(count);
        }
        max_fanin_alts = max_fanin_alts.max(cut_alts);
        live_cuts += 1;
        peak_live_cuts = peak_live_cuts.max(live_cuts);
        live_cuts = live_cuts.saturating_sub(graph.retire[cut].len());
    }
    // ~256 bytes per retained PrefixLink + per-cut Vec overhead.
    peak_live_cuts
        .saturating_mul(max_fanin_alts)
        .saturating_mul(256)
}
