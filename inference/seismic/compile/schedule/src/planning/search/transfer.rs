//! Repeated-block associative transfer squaring (`WitnessTree`), balanced
//! heterogeneous template composition, and 4-state repeated-exchange slot-mask
//! DP (`exact-search.md:101, 107`).
//!
//! Preconditions are strictly structural and verified on every distinct block
//! template before squaring activates:
//! 1. Mandatory closed articulation cuts with 1-hop Markov wire boundaries.
//! 2. Exact calibrated `Point { varies: false }` pricing with exact integer
//!    picosecond arithmetic (eliminating `f64` reassociation across repeated blocks).
//! 3. Certified service-hiding and port-invariance across every block boundary
//!    (every block path's service bottleneck `<=` its critical-path span and
//!    every articulation cut is barrier-synchronized, so `wall(B_0 · ... · B_{r-1})
//!    == sum_t span(B_t) + terminal_setup_us` identically).
//! 4. Exact `F2` loaded-revision invariance baked into canonical block template
//!    identity: mutating a single block's loaded residency separates its
//!    template and recomposes in `O(S^3 log r)`.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::planner::{LaunchPrices, MaterializationScope, TransferBytes};
use crate::planning::joint_search::us_to_ps;
use crate::planning::partition::{
    direct_boundary, find_boundary_output, AlternativeId, DagIndex, LegalRegionInfo,
    PartitionError, RegionPrice, StepOperatorNode,
};
use crate::planning::providers::{BoundaryTensorLayout, SlotArena};

use super::strategy::ArticulationDecomposition;
use super::{CouplingContext, CouplingState};

// ---------------------------------------------------------------------------
// Balanced Witness Tree (O(1) compose, iterative O(r) flatten)
// ---------------------------------------------------------------------------

/// Persistent balanced binary tree of block witnesses supporting `O(1)`
/// associative composition during binary squaring and `O(r)` stack-safe
/// materialization without deep recursion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WitnessTree<W> {
    Empty,
    Leaf(W),
    Compose(Arc<Self>, Arc<Self>),
}

impl<W: Clone> WitnessTree<W> {
    pub fn empty() -> Arc<Self> {
        Arc::new(Self::Empty)
    }

    pub fn leaf(witness: W) -> Arc<Self> {
        Arc::new(Self::Leaf(witness))
    }

    pub fn compose(left: Arc<Self>, right: Arc<Self>) -> Arc<Self> {
        match (left.as_ref(), right.as_ref()) {
            (Self::Empty, _) => right,
            (_, Self::Empty) => left,
            _ => Arc::new(Self::Compose(left, right)),
        }
    }

    /// Stack-safe iterative left-to-right materialization in `O(r)` time.
    pub fn flatten(&self) -> Vec<W> {
        let mut out = Vec::new();
        let mut stack: Vec<&Self> = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Empty => {}
                Self::Leaf(w) => out.push(w.clone()),
                Self::Compose(left, right) => {
                    stack.push(right.as_ref());
                    stack.push(left.as_ref());
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Exact Associative Transfer Cost & Min-Plus Matrix Algebra (Top-K)
// ---------------------------------------------------------------------------

/// Exact associative integer cost tuple matching `PrefixOrder` tie-breaking:
/// `(wall_ps, materialized_bytes, total_work_ps, launch_count)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransferCost {
    pub wall_ps: i64,
    pub materialized_bytes: u64,
    pub total_work_ps: i64,
    pub launch_count: usize,
}

impl TransferCost {
    pub const ZERO: Self = Self {
        wall_ps: 0,
        materialized_bytes: 0,
        total_work_ps: 0,
        launch_count: 0,
    };

    pub fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            wall_ps: self.wall_ps.checked_add(other.wall_ps)?,
            materialized_bytes: self
                .materialized_bytes
                .checked_add(other.materialized_bytes)?,
            total_work_ps: self.total_work_ps.checked_add(other.total_work_ps)?,
            launch_count: self.launch_count.checked_add(other.launch_count)?,
        })
    }
}

/// One cell entry in a min-plus transfer matrix: `(exact_cost, balanced_witness)`.
pub type TransferEntry<W> = (TransferCost, Arc<WitnessTree<W>>);

/// Square `dim x dim` min-plus transfer matrix retaining the top `keep_k`
/// distinct witnesses per `(in_state, out_state)` pair.
#[derive(Clone, Debug)]
pub struct TransferMatrix<W> {
    pub dim: usize,
    pub cells: Vec<Vec<TransferEntry<W>>>,
}

impl<W: Clone + PartialEq> TransferMatrix<W> {
    pub fn empty(dim: usize) -> Self {
        Self {
            dim,
            cells: vec![Vec::new(); dim * dim],
        }
    }

    pub fn identity(dim: usize) -> Self {
        let mut m = Self::empty(dim);
        for i in 0..dim {
            m.cells[i * dim + i].push((TransferCost::ZERO, WitnessTree::empty()));
        }
        m
    }

    #[inline]
    pub fn cell(&self, i: usize, j: usize) -> &[TransferEntry<W>] {
        &self.cells[i * self.dim + j]
    }

    /// Insert a candidate `(cost, witness)` into cell `(i, j)`, keeping at most
    /// `keep_k` best distinct entries sorted by `(cost, flattened_witness_order)`.
    pub fn insert(&mut self, i: usize, j: usize, cost: TransferCost, witness: Arc<WitnessTree<W>>, keep_k: usize) {
        let cell = &mut self.cells[i * self.dim + j];
        cell.push((cost, witness));
        cell.sort_by(|a, b| a.0.cmp(&b.0));
        // Deduplicate identical witnesses if any, preserving distinct `#2` rivals.
        let mut deduped: Vec<TransferEntry<W>> = Vec::with_capacity(keep_k.min(cell.len()));
        for entry in cell.drain(..) {
            let duplicate = deduped
                .iter()
                .any(|existing| existing.0 == entry.0 && existing.1.flatten() == entry.1.flatten());
            if !duplicate {
                deduped.push(entry);
                if deduped.len() == keep_k {
                    break;
                }
            }
        }
        *cell = deduped;
    }

    /// Exact min-plus matrix product `self ⊗ other` retaining top `keep_k`
    /// distinct witnesses per cell. Skips empty cells for sparse speed.
    pub fn mul(&self, other: &Self, keep_k: usize) -> Option<Self> {
        assert_eq!(self.dim, other.dim);
        let d = self.dim;
        let mut out = Self::empty(d);
        for i in 0..d {
            for m in 0..d {
                let left_cell = self.cell(i, m);
                if left_cell.is_empty() {
                    continue;
                }
                for j in 0..d {
                    let right_cell = other.cell(m, j);
                    if right_cell.is_empty() {
                        continue;
                    }
                    for (lc, lw) in left_cell {
                        for (rc, rw) in right_cell {
                            let sum = lc.checked_add(*rc)?;
                            let composed = WitnessTree::compose(Arc::clone(lw), Arc::clone(rw));
                            out.insert(i, j, sum, composed, keep_k);
                        }
                    }
                }
            }
        }
        Some(out)
    }

    /// Exact binary squaring `self^exponent` in `O(dim^3 * log(exponent))` min-plus
    /// multiplications.
    pub fn pow(&self, mut exponent: usize, keep_k: usize) -> Option<Self> {
        if exponent == 0 {
            return Some(Self::identity(self.dim));
        }
        let mut acc: Option<Self> = None;
        let mut base = self.clone();
        while exponent > 0 {
            if exponent & 1 == 1 {
                acc = Some(match acc {
                    None => base.clone(),
                    Some(cur) => cur.mul(&base, keep_k)?,
                });
            }
            exponent >>= 1;
            if exponent > 0 {
                base = base.mul(&base, keep_k)?;
            }
        }
        acc
    }
}

/// Compose an arbitrary sequence of block template IDs using run-length binary
/// squaring (`M^q` in `O(S^3 log q)`) followed by balanced binary tree
/// composition across heterogeneous runs (`O(S^3 log r)`).
pub fn compose_template_sequence<W: Clone + PartialEq>(
    templates: &[TransferMatrix<W>],
    sequence: &[usize],
    keep_k: usize,
) -> Option<TransferMatrix<W>> {
    if sequence.is_empty() {
        let dim = templates.first().map_or(0, |t| t.dim);
        return Some(TransferMatrix::identity(dim));
    }
    // 1. Run-length encode consecutive identical templates and compute M^run_len.
    let mut runs: Vec<TransferMatrix<W>> = Vec::new();
    let mut idx = 0usize;
    while idx < sequence.len() {
        let tid = sequence[idx];
        let mut end = idx + 1;
        while end < sequence.len() && sequence[end] == tid {
            end += 1;
        }
        let run_len = end - idx;
        let powered = templates[tid].pow(run_len, keep_k)?;
        runs.push(powered);
        idx = end;
    }

    // 2. Compose heterogeneous runs over a balanced binary tree (iterative
    //    bottom-up pairwise merge — zero recursion, O(log(runs)) depth).
    while runs.len() > 1 {
        let mut next = Vec::with_capacity(runs.len().div_ceil(2));
        let mut i = 0;
        while i < runs.len() {
            if i + 1 < runs.len() {
                next.push(runs[i].mul(&runs[i + 1], keep_k)?);
                i += 2;
            } else {
                next.push(runs[i].clone());
                i += 1;
            }
        }
        runs = next;
    }
    runs.into_iter().next()
}

// ---------------------------------------------------------------------------
// 4-State Repeated-Exchange Slot-Mask DP (`exact-search.md:107`)
// ---------------------------------------------------------------------------

/// One exchange site offering two candidate slot-backed protocols (slot 0 vs slot 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeSlotSite {
    /// Cost (ps) when using slot 0 at this exchange site.
    pub slot0_cost_ps: i64,
    /// Cost (ps) when using slot 1 at this exchange site.
    pub slot1_cost_ps: i64,
}

/// Exact `O(8r)` 4-state slot-mask DP for `r` equal-payload exchange sites
/// sharing 2 physical slot families (`mask in 0..4` = bitmask of touched slots,
/// charging one-time `slot_setup_ps[slot]` iff that slot is touched at least once).
///
/// Returns the top `keep_k` `(total_cost_ps, chosen_slots)` assignments.
pub fn solve_slot_mask_dp(
    sites: &[ExchangeSlotSite],
    slot_setup_ps: [i64; 2],
    keep_k: usize,
) -> Vec<(i64, Vec<u8>)> {
    assert!(keep_k >= 1);
    // dp[mask] = sorted top-keep_k `(cost_ps, choices)` reaching touched bitmask `mask`.
    let mut dp: [Vec<(i64, Vec<u8>)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    dp[0].push((0, Vec::new()));

    for site in sites {
        let mut next: [Vec<(i64, Vec<u8>)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (mask, entries) in dp.iter().enumerate() {
            for (cost, choices) in entries {
                for (slot, site_cost) in [(0u8, site.slot0_cost_ps), (1u8, site.slot1_cost_ps)] {
                    let bit = 1usize << slot;
                    let next_mask = mask | bit;
                    let setup = if (mask & bit) == 0 {
                        slot_setup_ps[slot as usize]
                    } else {
                        0
                    };
                    let total = cost
                        .checked_add(site_cost)
                        .and_then(|c| c.checked_add(setup))
                        .expect("slot-mask DP cost overflow");
                    let mut next_choices = choices.clone();
                    next_choices.push(slot);
                    next[next_mask].push((total, next_choices));
                }
            }
        }
        for bucket in &mut next {
            bucket.sort();
            bucket.truncate(keep_k);
        }
        dp = next;
    }

    let mut all: Vec<(i64, Vec<u8>)> = dp.into_iter().flatten().collect();
    all.sort();
    all.truncate(keep_k);
    all
}

// ---------------------------------------------------------------------------
// Production Repeated-Block Transfer Solver
// ---------------------------------------------------------------------------

/// Relative witness inside one canonical block template: ordered list of
/// `(local_proposal_ordinal, local_alternative_offset)` covering the block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalBlockWitness {
    pub(crate) choices: Vec<(usize, usize)>,
}

/// Certify an exact M3b serial-reset boundary at `cut = end_t == start_next`
/// between block `t` (`[start_t .. cut)`) and block `t + 1` (`[cut .. end_next)`).
///
/// Exact scalar-sum associativity across repeated blocks holds ONLY when:
/// 1. Every node in `[start_t .. cut)` reaches `exit_barrier = cut - 1` via
///    causal edges (wires or precedence deps) strictly inside block `t`.
/// 2. Every node in `[cut .. end_next)` is reachable from `entry_barrier = cut`
///    via causal edges strictly inside block `t + 1`.
/// 3. Zero bypass wires or precedence edges cross `cut` except from
///    `exit_barrier` strictly to `entry_barrier` (and at least one causal edge
///    connects `exit_barrier -> entry_barrier`).
pub(crate) fn certify_serial_block_boundary(
    start_t: usize,
    cut: usize,
    end_next: usize,
    dag_index: &DagIndex<'_>,
) -> bool {
    if start_t >= cut || cut >= end_next {
        return false;
    }
    let exit_barrier = cut - 1;
    let entry_barrier = cut;

    // Build causal adjacency `(u -> v)` from both precedence deps and wires.
    let mut causal_out: Vec<Vec<usize>> = vec![Vec::new(); end_next];
    let mut causal_in: Vec<Vec<usize>> = vec![Vec::new(); end_next];
    let mut has_barrier_edge = false;

    for (cpos, deps) in dag_index.deps.iter().enumerate() {
        for &pred in deps {
            if pred < cut && cpos >= cut {
                // Any cross-cut precedence edge MUST be strictly `exit_barrier -> entry_barrier`.
                if pred != exit_barrier || cpos != entry_barrier {
                    return false;
                }
                has_barrier_edge = true;
            } else if pred < end_next && cpos < end_next {
                causal_out[pred].push(cpos);
                causal_in[cpos].push(pred);
            }
        }
    }

    for w in dag_index.wires.values() {
        let pred = w.producer_pos;
        for &(cpos, _) in &w.consumer_positions {
            if pred < cut && cpos >= cut {
                // Any cross-cut wire MUST be strictly `exit_barrier -> entry_barrier`
                // with zero bypass consumers elsewhere.
                if pred != exit_barrier || cpos != entry_barrier {
                    return false;
                }
                has_barrier_edge = true;
            } else if pred < end_next && cpos < end_next {
                causal_out[pred].push(cpos);
                causal_in[cpos].push(pred);
            }
        }
    }

    if !has_barrier_edge {
        return false;
    }

    // 1. Backward reachability inside block `t` (`[start_t .. cut)`): every node
    //    in block `t` MUST reach `exit_barrier`.
    let len_t = cut - start_t;
    let mut rev_visited = vec![false; len_t];
    let mut stack = vec![exit_barrier];
    rev_visited[exit_barrier - start_t] = true;
    let mut rev_count = 0usize;
    while let Some(u) = stack.pop() {
        rev_count += 1;
        for &p in &causal_in[u] {
            if p >= start_t && p < cut {
                let idx = p - start_t;
                if !rev_visited[idx] {
                    rev_visited[idx] = true;
                    stack.push(p);
                }
            }
        }
    }
    if rev_count != len_t {
        return false;
    }

    // 2. Forward reachability inside block `t + 1` (`[cut .. end_next)`): every
    //    node in block `t + 1` MUST depend on `entry_barrier`.
    let len_next = end_next - cut;
    let mut fwd_visited = vec![false; len_next];
    stack.push(entry_barrier);
    fwd_visited[0] = true;
    let mut fwd_count = 0usize;
    while let Some(u) = stack.pop() {
        fwd_count += 1;
        for &v in &causal_out[u] {
            if v >= cut && v < end_next {
                let idx = v - cut;
                if !fwd_visited[idx] {
                    fwd_visited[idx] = true;
                    stack.push(v);
                }
            }
        }
    }
    fwd_count == len_next
}

/// Output of [`try_solve_repeated_blocks`]: materialized top-`k` complete
/// region-alternative sequences across all `r` blocks plus accounting receipts.
#[derive(Clone, Debug)]
pub(crate) struct RepeatedBlockSolution {
    /// Top `k` complete sequences of `(proposal_idx, AlternativeId)` in block order.
    pub(crate) top_paths: Vec<Vec<(usize, AlternativeId)>>,
    pub(crate) distinct_templates_solved: usize,
    pub(crate) blocks_composed: usize,
}

/// Attempt exact repeated-block transfer squaring over `decomposition`.
///
/// Returns `Ok(None)` cleanly whenever ANY associative transfer precondition
/// fails (e.g., services not hidden under block span, `varies`/`Envelope`/missing
/// rates, multi-wire non-serial cut boundaries, or non-finite pricing), causing
/// the caller to execute `OrderIdealDpWithDiffBounds` with zero approximation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_solve_repeated_blocks(
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    decomposition: &ArticulationDecomposition,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    arena: &SlotArena<AlternativeId, RegionPrice>,
    prices: &mut LaunchPrices<'_>,
    coupling: Option<&mut CouplingContext>,
    keep_k: usize,
) -> Result<Option<RepeatedBlockSolution>, PartitionError> {
    if !decomposition.has_repeated_templates() {
        return Ok(None);
    }

    // Pre-check: collect canonical sorted proposal lists per block so local
    // ordinals map 1-to-1 across blocks sharing the same `template_id`.
    let num_blocks = decomposition.blocks.len();
    let mut sorted_block_props: Vec<Vec<usize>> = Vec::with_capacity(num_blocks);
    for blk in &decomposition.blocks {
        let mut list = blk.proposal_indices.clone();
        list.sort_by(|&a, &b| proposals[a].0.positions.cmp(&proposals[b].0.positions));
        sorted_block_props.push(list);
    }

    // Quick structural eligibility gate: every block must have calibrated
    // fixed-rate point offers (`missing.is_empty() && !varies`), zero
    // `serialize_workgroup`, and 1-wire-or-0-wire serial boundary cuts so
    // `wall(B_0 · ... · B_{r-1}) == sum_t block_span(B_t) + terminal_setup_us`
    // holds associatively and `PortServiceModel` is cut-invariant.
    //
    // Build the finite boundary interface state space:
    // `(Option<BoundaryTensorLayout>, CouplingState)`.
    let mut layout_table: Vec<Option<BoundaryTensorLayout>> = vec![None];
    let mut coupling_states: Vec<CouplingState> = vec![CouplingState::default()];

    // Intern all layouts and coupling states reachable across blocks.
    let mut alt_coupling: BTreeMap<usize, (Option<usize>, u64)> = BTreeMap::new();
    let mut coupling_ctx = coupling;

    for (bidx, blk) in decomposition.blocks.iter().enumerate() {
        // Verify outgoing boundary from this block has at most 1 wire (all
        // produced inside `blk`, consumed only in `blk + 1` on a serial cut).
        let out_wires: Vec<_> = dag_index
            .wires
            .values()
            .filter(|w| {
                w.producer_pos >= blk.start_pos
                    && w.producer_pos < blk.end_pos
                    && w.consumer_positions
                        .iter()
                        .any(|&(cpos, _)| cpos >= blk.end_pos)
            })
            .collect();
        if out_wires.len() > 1 {
            return Ok(None);
        }
        // Require certified M3b serial-reset boundary between block `t` and
        // block `t + 1`: every node in block `t` must reach `exit_barrier`,
        // every node in block `t + 1` must depend on `entry_barrier`, and zero
        // bypass wires or precedence edges may cross the cut.
        if let Some(next_blk) = decomposition.blocks.get(bidx + 1) {
            if !certify_serial_block_boundary(
                blk.start_pos,
                blk.end_pos,
                next_blk.end_pos,
                dag_index,
            ) {
                return Ok(None);
            }
            if let Some(w) = out_wires.first() {
                if w.consumer_positions.len() != 1 || w.consumer_positions[0].0 != blk.end_pos {
                    return Ok(None);
                }
            }
        }

        for &ridx in &blk.proposal_indices {
            let (info, ids) = &proposals[ridx];
            for raw in ids.clone() {
                let price = arena.get(AlternativeId(raw));
                for node in &price.launches {
                    let Ok(cost) = prices.launch(node) else {
                        return Ok(None);
                    };
                    if !cost.service_load.missing.is_empty()
                        || cost.service_load.varies
                        || cost.service_load.serialize_workgroup
                    {
                        return Ok(None);
                    }
                }
                if let Some(ctx) = coupling_ctx.as_deref_mut() {
                    let delta = ctx.price_coupling_delta(price);
                    alt_coupling.insert(raw, delta);
                    // Collect reachable coupling states (opening, peak_staging).
                    let mut additions = Vec::new();
                    for &cs in &coupling_states {
                        if let Some(next_cs) = ctx.advance(cs, delta.0, delta.1, false) {
                            if !coupling_states.contains(&next_cs) && !additions.contains(&next_cs) {
                                additions.push(next_cs);
                            }
                        }
                    }
                    coupling_states.extend(additions);
                    // Keep interface state space compact; otherwise let DP+D[i,j] handle it.
                    if coupling_states.len() > 16 {
                        return Ok(None);
                    }
                }
                if let Some(w) = out_wires.first() {
                    if info.positions.binary_search(&w.producer_pos).is_ok() {
                        let layout = find_boundary_output(
                            &price.continuation.escaping_outputs,
                            &w.producer_port.port_name,
                            &info.positions,
                            w.producer_pos,
                        )
                        .cloned();
                        if !layout_table.contains(&layout) {
                            layout_table.push(layout);
                        }
                    }
                }
            }
        }
    }

    let num_layouts = layout_table.len();
    let num_coupling = coupling_states.len();
    let iface_dim = num_layouts * num_coupling;
    if iface_dim == 0 || iface_dim > 32 {
        return Ok(None);
    }
    let state_id = |layout_idx: usize, coup_idx: usize| -> usize {
        layout_idx * num_coupling + coup_idx
    };

    // Solve each distinct canonical template ONCE!
    let mut solved_templates: Vec<Option<TransferMatrix<LocalBlockWitness>>> =
        vec![None; decomposition.distinct_templates];
    let mut distinct_templates_solved = 0usize;

    for (bidx, blk) in decomposition.blocks.iter().enumerate() {
        let tid = blk.template_id;
        if solved_templates[tid].is_some() {
            continue;
        }
        let Some(mat) = solve_single_block_template(
            blk.start_pos,
            blk.end_pos,
            nodes,
            dag_index,
            proposals,
            &sorted_block_props[bidx],
            arena,
            prices,
            &layout_table,
            &coupling_states,
            coupling_ctx.as_deref(),
            &alt_coupling,
            keep_k,
        )?
        else {
            // Associative service-hiding precondition did not hold for this
            // template: fall back cleanly to DP+D[i,j] (zero approximation).
            return Ok(None);
        };
        solved_templates[tid] = Some(mat);
        distinct_templates_solved += 1;
    }

    let templates: Vec<TransferMatrix<LocalBlockWitness>> = solved_templates
        .into_iter()
        .map(|m| m.expect("every template solved"))
        .collect();
    let sequence: Vec<usize> = decomposition.blocks.iter().map(|b| b.template_id).collect();

    let Some(total_matrix) = compose_template_sequence(&templates, &sequence, keep_k) else {
        return Ok(None);
    };

    // Read out top `keep_k` paths starting from `(layout=None (0), coupling=default (0))`,
    // adding exact terminal opening/staging setup latency for each terminal coupling state.
    let start_state = state_id(0, 0);
    let mut candidates: Vec<(TransferCost, Vec<LocalBlockWitness>)> = Vec::new();
    for out_layout in 0..num_layouts {
        for (out_coup_idx, &out_coup) in coupling_states.iter().enumerate() {
            // Enforce pinned opening on terminal completion if configured.
            if let Some(ctx) = coupling_ctx.as_deref() {
                if let Some(pin) = ctx.pinned_opening_id {
                    if out_coup.opening != Some(pin) {
                        continue;
                    }
                }
            }
            let setup_ps = if let Some(ctx) = coupling_ctx.as_deref() {
                let setup_us = ctx.terminal_setup_us(out_coup)?;
                us_to_ps(setup_us)?
            } else {
                0
            };
            let out_state = state_id(out_layout, out_coup_idx);
            for (cost, tree) in total_matrix.cell(start_state, out_state) {
                let mut total_cost = *cost;
                let Some(wall_ps) = total_cost.wall_ps.checked_add(setup_ps) else {
                    return Ok(None);
                };
                total_cost.wall_ps = wall_ps;
                candidates.push((total_cost, tree.flatten()));
            }
        }
    }

    if candidates.is_empty() {
        return Ok(None);
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0));

    // Materialize up to `keep_k` distinct complete `(proposal_idx, AlternativeId)` paths.
    let mut top_paths: Vec<Vec<(usize, AlternativeId)>> = Vec::new();
    for (_, block_witnesses) in candidates {
        if block_witnesses.len() != num_blocks {
            return Ok(None);
        }
        let mut full_path = Vec::new();
        for (bidx, bw) in block_witnesses.iter().enumerate() {
            let prop_list = &sorted_block_props[bidx];
            for &(local_prop_ord, local_alt_off) in &bw.choices {
                let ridx = prop_list[local_prop_ord];
                let alt_id = AlternativeId(proposals[ridx].1.start + local_alt_off);
                full_path.push((ridx, alt_id));
            }
        }
        if !top_paths.contains(&full_path) {
            top_paths.push(full_path);
            if top_paths.len() == keep_k {
                break;
            }
        }
    }

    Ok(Some(RepeatedBlockSolution {
        top_paths,
        distinct_templates_solved,
        blocks_composed: num_blocks,
    }))
}

/// Solve a single canonical block `[start_pos..end_pos)` into its exact
/// `iface_dim x iface_dim` min-plus `TransferMatrix`, certifying that EVERY
/// internal path satisfies service-hiding under block span (exact associativity).
#[allow(clippy::too_many_arguments)]
fn solve_single_block_template(
    start_pos: usize,
    end_pos: usize,
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
    block_props: &[usize],
    arena: &SlotArena<AlternativeId, RegionPrice>,
    prices: &mut LaunchPrices<'_>,
    layout_table: &[Option<BoundaryTensorLayout>],
    coupling_states: &[CouplingState],
    coupling_ctx: Option<&CouplingContext>,
    alt_coupling: &BTreeMap<usize, (Option<usize>, u64)>,
    keep_k: usize,
) -> Result<Option<TransferMatrix<LocalBlockWitness>>, PartitionError> {
    let block_len = end_pos - start_pos;
    let num_layouts = layout_table.len();
    let num_coupling = coupling_states.len();
    let iface_dim = num_layouts * num_coupling;
    let state_id = |l: usize, c: usize| l * num_coupling + c;

    // Identify optional incoming boundary wire (from `start_pos - 1` into `start_pos`)
    // and optional outgoing boundary wire (from `end_pos - 1` into `end_pos`).
    let in_wire = dag_index.wires.values().find(|w| {
        w.producer_pos < start_pos
            && w.consumer_positions
                .iter()
                .any(|&(cpos, _)| cpos >= start_pos && cpos < end_pos)
    });
    let out_wire = dag_index.wires.values().find(|w| {
        w.producer_pos >= start_pos
            && w.producer_pos < end_pos
            && w.consumer_positions.iter().any(|&(cpos, _)| cpos >= end_pos)
    });

    // Compute exact incoming boundary wire transfer delay + service load (if any).
    let (in_wire_delay_ps, in_wire_load) = if let Some(w) = in_wire {
        let bytes = w.producer_port.byte_size;
        if bytes == 0 {
            (0i64, crate::planner::DeviceServiceLoad::default())
        } else {
            let Some(total) = bytes.checked_mul(2) else {
                return Ok(None);
            };
            let scope = MaterializationScope::Wire {
                distinct_bytes: bytes,
            };
            let Some((delay_us, load)) =
                prices.transfer_work(TransferBytes { global: total, l2: 0 }, scope)
            else {
                return Ok(None);
            };
            if !load.missing.is_empty() || load.serialize_workgroup {
                return Ok(None);
            }
            (us_to_ps(delay_us)?, load)
        }
    } else {
        (0i64, crate::planner::DeviceServiceLoad::default())
    };

    // Enumerate contiguous local region partitions covering `[start_pos..end_pos)`.
    // (Most decoder blocks have 1..6 operators inside a closed articulation block.)
    let mut by_local_start: Vec<Vec<(usize, usize)>> = vec![Vec::new(); block_len];
    for (local_ord, &ridx) in block_props.iter().enumerate() {
        let positions = &proposals[ridx].0.positions;
        // Require contiguous local spans for serial transfer squaring.
        let first = positions[0];
        let last = *positions.last().expect("nonempty");
        if last - first + 1 != positions.len() {
            return Ok(None);
        }
        by_local_start[first - start_pos].push((local_ord, ridx));
    }

    // Collect all local paths covering `0..block_len` iteratively.
    let mut local_paths: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut stack: Vec<(usize, Vec<(usize, usize)>)> = vec![(0, Vec::new())];
    while let Some((pos, path)) = stack.pop() {
        if pos == block_len {
            local_paths.push(path);
            continue;
        }
        for &(local_ord, ridx) in &by_local_start[pos] {
            let next_pos = pos + proposals[ridx].0.positions.len();
            let mut next_path = path.clone();
            next_path.push((local_ord, ridx));
            stack.push((next_pos, next_path));
        }
    }
    if local_paths.is_empty() {
        return Ok(None);
    }

    // Guard against combinatorial blowup inside a single giant block; if a
    // single block has > 1024 region-alternative combinations, let DP+D[i,j] handle it.
    let mut total_combos = 0usize;
    for path in &local_paths {
        let mut prod = 1usize;
        for &(_, ridx) in path {
            prod = prod.saturating_mul(proposals[ridx].1.len());
        }
        total_combos = total_combos.saturating_add(prod);
        if total_combos > 1024 {
            return Ok(None);
        }
    }

    let mut matrix = TransferMatrix::empty(iface_dim);

    for path in &local_paths {
        // Iterate all alternative-offset tuples for this local region partition.
        let mut alt_indices = vec![0usize; path.len()];
        loop {
            let choices: Vec<(usize, usize)> = path
                .iter()
                .zip(&alt_indices)
                .map(|(&(local_ord, _), &off)| (local_ord, off))
                .collect();
            let selected_choices: Vec<crate::planning::partition::SelectedRegionChoice<'_>> = path
                .iter()
                .zip(&alt_indices)
                .map(|(&(_, ridx), &off)| crate::planning::partition::SelectedRegionChoice {
                    info: &proposals[ridx].0,
                    alternative_id: AlternativeId(proposals[ridx].1.start + off),
                })
                .collect();

            // Build local DAG for this block path and price it with `LaunchPrices::dag`.
            let mut missing_conv = std::collections::BTreeSet::new();
            let Some(prefix_dag) = crate::planning::partition::build_prefix_dag(
                String::new(),
                nodes,
                dag_index,
                |id| arena.get(id),
                &selected_choices,
                &mut missing_conv,
            )?
            else {
                // Advance odometer.
                if !advance_odometer(&mut alt_indices, path, proposals) {
                    break;
                }
                continue;
            };
            let Ok(cost) = prices.dag(&prefix_dag.dag) else {
                if !advance_odometer(&mut alt_indices, path, proposals) {
                    break;
                }
                continue;
            };
            if !cost.service_load.missing.is_empty()
                || cost.service_load.varies
                || cost.service_load.serialize_workgroup
            {
                return Ok(None);
            }

            // Certify service-hiding under block span (including incoming wire load & delay!):
            // If `combined_load.bottleneck_us() > block_span + in_wire_delay`, then a shared
            // device service can accumulate across blocks and exceed summed spans — NOT
            // associative in scalar span! Return `Ok(None)` cleanly (zero approximation!).
            let mut combined_load = cost.service_load;
            combined_load += in_wire_load;
            let block_span_ps = us_to_ps(cost.critical_path_us)?;
            let Some(total_span_ps) = block_span_ps.checked_add(in_wire_delay_ps) else {
                return Ok(None);
            };
            let combined_service_ps = us_to_ps(combined_load.bottleneck_us())?;
            let block_wall_ps = us_to_ps(cost.effective_wall_us)?;
            if combined_service_ps > total_span_ps || block_wall_ps > block_span_ps {
                return Ok(None);
            }

            let total_work_ps = us_to_ps(cost.total_work_us)?;
            let transfer_cost = TransferCost {
                wall_ps: total_span_ps,
                materialized_bytes: prefix_dag.materialized_bytes,
                total_work_ps,
                launch_count: prefix_dag.total_launch_count,
            };

            // Determine output boundary layout index for `out_wire` (0 = None when no outgoing wire).
            let out_layout_idx = if let Some(w) = out_wire {
                let last_sel = selected_choices.last().expect("nonempty block");
                let last_price = arena.get(last_sel.alternative_id);
                let out_layout = find_boundary_output(
                    &last_price.continuation.escaping_outputs,
                    &w.producer_port.port_name,
                    &last_sel.info.positions,
                    w.producer_pos,
                )
                .cloned();
                layout_table
                    .iter()
                    .position(|l| l == &out_layout)
                    .expect("interned output layout")
            } else {
                0
            };

            let first_sel = selected_choices.first().expect("nonempty block");
            let first_price = arena.get(first_sel.alternative_id);
            let witness = WitnessTree::leaf(LocalBlockWitness { choices });

            // Populate every compatible `(in_state -> out_state)` entry in `matrix`.
            let valid_in_layouts: Vec<usize> = if let Some(w) = in_wire {
                let (_, cons_port) = w
                    .consumer_positions
                    .iter()
                    .find(|&&(cpos, _)| cpos == start_pos)
                    .expect("incoming wire enters block at start_pos");
                layout_table
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, lay)| {
                        direct_boundary(
                            w.producer_port,
                            cons_port,
                            lay.as_ref(),
                            &first_price.continuation,
                        )
                        .map(|_| idx)
                    })
                    .collect()
            } else {
                vec![0]
            };

            for &in_l in &valid_in_layouts {
                for (in_c_idx, &in_coup) in coupling_states.iter().enumerate() {
                    let mut cur_coup = in_coup;
                    let mut coup_ok = true;
                    if let Some(ctx) = coupling_ctx {
                        for sel in &selected_choices {
                            let (alt_op, alt_st) = alt_coupling
                                .get(&sel.alternative_id.0)
                                .copied()
                                .unwrap_or((None, 0));
                            let Some(next_c) = ctx.advance(cur_coup, alt_op, alt_st, false) else {
                                coup_ok = false;
                                break;
                            };
                            cur_coup = next_c;
                        }
                    }
                    if !coup_ok {
                        continue;
                    }
                    let Some(out_c_idx) = coupling_states.iter().position(|&c| c == cur_coup) else {
                        continue;
                    };
                    matrix.insert(
                        state_id(in_l, in_c_idx),
                        state_id(out_layout_idx, out_c_idx),
                        transfer_cost,
                        Arc::clone(&witness),
                        keep_k,
                    );
                }
            }

            if !advance_odometer(&mut alt_indices, path, proposals) {
                break;
            }
        }
    }

    Ok(Some(matrix))
}

fn advance_odometer(
    alt_indices: &mut [usize],
    path: &[(usize, usize)],
    proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
) -> bool {
    for i in (0..alt_indices.len()).rev() {
        alt_indices[i] += 1;
        if alt_indices[i] < proposals[path[i].1].1.len() {
            return true;
        }
        alt_indices[i] = 0;
    }
    false
}

#[cfg(test)]
mod m3b_transfer_tests {
    use super::*;
    use crate::planner::CandidateEligibility;
    use crate::planning::collective::{
        CollectiveBackend, CollectiveTarget, CollectiveTransport, LinkCurve, TransportCurve,
    };
    use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
    use crate::planning::partition::{OpBarrierFlags, StepOperatorNode};
    use crate::planning::providers::{
        ContinuationSignature, EffectBarrierContract, SlotArena,
    };
    use crate::planning::region_compose::{
        EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime,
    };
    use crate::planning::search::strategy::detect_articulation_blocks;
    use crate::planning::search::CutGraphView;

    fn dummy_node(idx: usize) -> StepOperatorNode {
        StepOperatorNode {
            node_idx: idx,
            entry_name: format!("op{idx}"),
            bindings_signature: String::new(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary::default(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// M3b serial-reset proof regression:
    /// - Genuine serial chain `0 -> 1 -> 2 -> 3` across cut `2` is certified.
    /// - Bypass edge `0 -> 3` across cut `2` is REJECTED.
    /// - Disconnected node `0` in block 0 (does not reach exit barrier `1`) is REJECTED.
    /// - Disconnected node `3` in block 1 (does not depend on entry barrier `2`) is REJECTED.
    #[test]
    fn m3b_serial_block_boundary_rejects_bypass_and_unbarriered_nodes() {
        let nodes = vec![dummy_node(0), dummy_node(1), dummy_node(2), dummy_node(3)];

        // 1. Genuine serial reset: 0 -> 1 -> 2 -> 3
        let serial_preds = vec![vec![], vec![0], vec![1], vec![2]];
        let dag_serial = DagIndex::build(&nodes, Some(&serial_preds)).expect("serial dag");
        assert!(
            certify_serial_block_boundary(0, 2, 4, &dag_serial),
            "true serial reset 0 -> 1 -> 2 -> 3 across cut 2 must be certified"
        );

        // 2. Bypass precedence edge 0 -> 3 crossing cut 2: MUST REJECT.
        let bypass_preds = vec![vec![], vec![0], vec![1], vec![0, 2]];
        let dag_bypass = DagIndex::build(&nodes, Some(&bypass_preds)).expect("bypass dag");
        assert!(
            !certify_serial_block_boundary(0, 2, 4, &dag_bypass),
            "bypass edge 0 -> 3 across cut 2 must be rejected"
        );

        // 3. Node 0 in block 0 does NOT reach exit barrier 1 (only 1 -> 2 -> 3): MUST REJECT.
        let no_exit_preds = vec![vec![], vec![], vec![1], vec![2]];
        let dag_no_exit = DagIndex::build(&nodes, Some(&no_exit_preds)).expect("no_exit dag");
        assert!(
            !certify_serial_block_boundary(0, 2, 4, &dag_no_exit),
            "node 0 not reaching exit barrier 1 must be rejected"
        );

        // 4. Node 3 in block 1 does NOT depend on entry barrier 2 (0 -> 1 -> 2, 3 floating): MUST REJECT.
        let no_entry_preds = vec![vec![], vec![0], vec![1], vec![]];
        let dag_no_entry = DagIndex::build(&nodes, Some(&no_entry_preds)).expect("no_entry dag");
        assert!(
            !certify_serial_block_boundary(0, 2, 4, &dag_no_entry),
            "node 3 not depending on entry barrier 2 must be rejected"
        );
    }

    /// M3b collective target (`ex.target()`) invariance regression:
    /// Two structurally identical blocks targeting DIFFERENT communicators
    /// (distinct GPU UUIDs, identical curve/latency/algorithm/transport) MUST
    /// receive distinct `template_id`s so repeated-block powering never collapses
    /// them together.
    #[test]
    fn m3b_distinct_exchange_targets_produce_distinct_block_templates() {
        let nodes = vec![dummy_node(0), dummy_node(1)];
        let preds = vec![vec![], vec![0]];
        let dag_index = DagIndex::build(&nodes, Some(&preds)).expect("dag");

        let make_opening = |tag: u8| -> CollectiveTarget {
            let gpu = |id: u8| seismic_topology::Identity {
                physical: seismic_topology::PhysicalIdentity::Uuid([id; 16]),
                backend: seismic_topology::BackendName::Cuda,
                driver: "cuda 12080".into(),
            };
            CollectiveTarget::new(
                vec![gpu(tag), gpu(tag + 1)],
                CollectiveBackend::Cuda {
                    transport: CollectiveTransport::DirectP2p,
                    staged_capacity: 16384,
                    lossy_wire: false,
                },
                ResolvedGroupLinkCurve {
                    curve: LinkCurve::from_transports(
                        vec![
                            TransportCurve {
                                mechanism: CollectiveTransport::HostStaged,
                                latency_us: 3.0,
                                bandwidth_gb_s: 10.0,
                                deterministic_order: true,
                            },
                            TransportCurve {
                                mechanism: CollectiveTransport::DirectP2p,
                                latency_us: 2.0,
                                bandwidth_gb_s: 20.0,
                                deterministic_order: true,
                            },
                        ],
                        2,
                    ),
                    source: LinkCalibrationSource::MeasuredGroup,
                    shared_contention_domains: Vec::new(),
                },
            )
            .expect("valid CollectiveTarget")
        };

        let make_price = |pos: usize, tag: u8| -> RegionPrice {
            let target = make_opening(tag);
            let ex = target.allreduce_sum(4096, true).expect("routes")[0].clone();
            let spec = crate::planner::PhysicalCandidateSpec {
                id: format!("op{pos}"),
                block_threads: 32,
                subgroup_width: 32,
                estimated_grid: [1, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 16,
                union_tax_extra_regs: 0,
                compute: crate::planner::ComputeDemand::vector_fp32(1.0),
                link_us: 0.0,
                global_bytes: 0,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: Default::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: crate::planner::EventDemand::Exact(0),
                launch_count: 1,
            };
            RegionPrice {
                name: format!("r{pos}"),
                launches: vec![crate::planner::DagLaunchNode {
                    id: format!("op{pos}"),
                    launch: spec,
                    residency: None,
                }],
                internal_edges: Vec::new(),
                exchange: Some(ex),
                continuation: ContinuationSignature::global_row_major(
                    None,
                    16,
                    &CandidateEligibility::generic(),
                ),
                effects: EffectBarrierContract {
                    max_fence_scope: None,
                    preserves_exact_order: true,
                    has_external_sync: false,
                },
                internal_global_bytes: 0,
                label: "ex_op",
            }
        };

        let mut arena: SlotArena<AlternativeId, RegionPrice> = SlotArena::new();
        let a0 = arena.insert(make_price(0, 0x10));
        let a1 = arena.insert(make_price(1, 0x20));
        let proposals = vec![
            (
                LegalRegionInfo {
                    positions: vec![0],
                    elided_values: Vec::new(),
                    elided_bytes: 0,
                    is_horizontal_sibling: false,
                    equal_col_extent: false,
                },
                a0.0..(a0.0 + 1),
            ),
            (
                LegalRegionInfo {
                    positions: vec![1],
                    elided_values: Vec::new(),
                    elided_bytes: 0,
                    is_horizontal_sibling: false,
                    equal_col_extent: false,
                },
                a1.0..(a1.0 + 1),
            ),
        ];
        let incoming = vec![vec![], vec![(0, 0)], vec![(1, 1)]];
        let order = vec![1, 2];
        let retire = vec![vec![], vec![], vec![]];
        let view = CutGraphView {
            incoming: &incoming,
            order: &order,
            retire: &retire,
        };
        let decomp = detect_articulation_blocks(
            &nodes, &dag_index, view, &proposals, &arena,
        );
        assert_eq!(decomp.blocks.len(), 2);
        assert_eq!(
            decomp.distinct_templates, 2,
            "blocks with distinct ex.target() communicators MUST NOT collapse into one template"
        );
        assert!(!decomp.has_repeated_templates());
    }
}
