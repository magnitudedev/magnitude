//! Head-tail Jackson makespan lower bound and sound prefix dominance for
//! multi-queue / shared-port DAGs (closing Claim F4).
//!
//! This module deliberately separates two distinct operations:
//!
//! 1. **Complete-DAG Jackson makespan evaluation** ([`jackson_wall_bound`],
//!    [`evaluate_head_tail_bound`], [`head_tail_jackson_bound`]):
//!    Computes forward heads `earliest_start_us` and reverse-topological tails
//!    `min_tail_us`, then sweeps `(h, t)` cuts in `O(n log n + |H|·|T|)` time
//!    and `O(n)` space (no dense `n × n` grid). Every bound API retains
//!    [`MissingServiceRates`] so unresolved services are never silently dropped.
//!
//! 2. **Sound prefix dominance under arbitrary suffix attachment**
//!    ([`PrefixServiceProfile`], [`PrefixServiceProfile::prefix_covered_by`]):
//!    A complete-DAG `(head, tail)` grid is *unsound* for prefix pruning when a
//!    future suffix can attach to a subset of live outputs, because two prefixes
//!    with identical totals, identical release grids, and identical publication
//!    times can place different services in the ancestor cones of different live
//!    outputs (the `(x, y, z)` counterexample). [`PrefixServiceProfile`] retains
//!    each event's exact live-output reachability distances and only declares
//!    dominance when every disjoint incidence bucket is 2D-covered.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use seismic_measure::{
    ConcurrentPortEvaluation, ParticipantServiceInterval, PhysicalPortId, PortServiceModel,
    ProbeError, TransferRouteKey,
};

use super::{DeviceServiceLoad, MissingServiceRates};

/// Forward and reverse critical-path timings for an acyclic DAG.
#[derive(Clone, Debug, PartialEq)]
pub struct DagHeadTailTiming {
    /// Topological ordering of `0..n` produced by Kahn's algorithm.
    pub topo_order: Vec<usize>,
    /// Earliest start time (head `r_u`) of each node (µs).
    pub earliest_start_us: Vec<f64>,
    /// Earliest completion time (`r_u + duration[u]`) of each node (µs).
    pub earliest_finish_us: Vec<f64>,
    /// Minimum remaining time after each node finishes (tail `q_u`, µs).
    pub min_tail_us: Vec<f64>,
    /// Longest-path span of the DAG (µs).
    pub critical_path_us: f64,
}

/// One service event `(head, tail, load)` in a complete DAG.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadTailEvent {
    pub head_us: f64,
    pub tail_us: f64,
    pub load: DeviceServiceLoad,
}

/// Result of a complete-DAG head-tail Jackson cut evaluation.
///
/// Always retains `missing` so callers cannot mistake an incomplete subtotal
/// for a certified makespan lower bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacksonWallBound {
    /// Full `(head, tail)` Jackson cut bound (µs).
    pub effective_wall_us: f64,
    /// Head-only cut bound (`t = 0`), retained for comparison against joint cuts.
    pub head_only_wall_us: f64,
    /// Union of missing service rate flags across all priced work.
    pub missing: MissingServiceRates,
}

impl JacksonWallBound {
    /// Returns `Ok(effective_wall_us)` only when every demanded service has a
    /// known rate (`self.missing.is_empty()`).
    pub fn complete_wall_us(self) -> Result<f64, MissingServiceRates> {
        if self.missing.is_empty() {
            Ok(self.effective_wall_us)
        } else {
            Err(self.missing)
        }
    }
}

/// Complete head-tail Jackson makespan evaluation for a multi-queue DAG.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadTailBound {
    pub timing: DagHeadTailTiming,
    pub total_load: DeviceServiceLoad,
    pub wall: JacksonWallBound,
}

impl HeadTailBound {
    pub fn effective_wall_us(&self) -> f64 {
        self.wall.effective_wall_us
    }

    pub fn head_only_wall_us(&self) -> f64 {
        self.wall.head_only_wall_us
    }

    pub fn missing(&self) -> MissingServiceRates {
        self.wall.missing
    }
}

/// Compute `min_tail_us[u]` (minimum time after node `u` finishes until DAG
/// completion) by reverse-topological DP over a precomputed `topo` order.
///
/// Each edge `(v, edge_us)` in `adj[u]` requires `v` to start no earlier than
/// `edge_us` after `u` finishes. Runs in `O(V + E)` time and `O(V)` space.
pub fn compute_min_tail_us_in_topo(
    topo: &[usize],
    adj: &[Vec<(usize, f64)>],
    durations: &[f64],
) -> Vec<f64> {
    let n = adj.len();
    assert_eq!(topo.len(), n, "topological order length must match node count");
    assert_eq!(durations.len(), n, "duration count must match node count");

    let mut min_tail_us = vec![0.0_f64; n];
    for &u in topo.iter().rev() {
        let mut tail = 0.0_f64;
        for &(v, edge_us) in &adj[u] {
            tail = tail.max(edge_us + durations[v] + min_tail_us[v]);
        }
        min_tail_us[u] = tail;
    }
    min_tail_us
}

/// Compute forward heads (`earliest_start_us`), finishes, reverse-topological
/// tails (`min_tail_us`), and critical-path span for an acyclic DAG.
///
/// Returns `Err` if any edge endpoint is out of range, any duration/edge delay
/// is non-finite or negative, or the graph contains a cycle.
pub fn compute_head_tail_schedule(
    adj: &[Vec<(usize, f64)>],
    durations: &[f64],
) -> Result<DagHeadTailTiming, String> {
    let n = adj.len();
    if durations.len() != n {
        return Err(format!(
            "duration count ({}) does not match node count ({n})",
            durations.len()
        ));
    }
    for (u, &d) in durations.iter().enumerate() {
        if !d.is_finite() || d < 0.0 {
            return Err(format!("node {u} has invalid duration {d}"));
        }
    }

    let mut indeg = vec![0usize; n];
    for (u, edges) in adj.iter().enumerate() {
        for &(v, edge_us) in edges {
            if v >= n {
                return Err(format!("edge {u} -> {v} out of range (node_count={n})"));
            }
            if u == v {
                return Err(format!("self-loop on node {u}"));
            }
            if !edge_us.is_finite() || edge_us < 0.0 {
                return Err(format!("edge {u} -> {v} has invalid delay {edge_us}"));
            }
            indeg[v] += 1;
        }
    }

    let mut queue: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut topo_order = Vec::with_capacity(n);
    let mut earliest_start_us = vec![0.0_f64; n];
    let mut earliest_finish_us = vec![0.0_f64; n];

    while let Some(u) = queue.pop_front() {
        topo_order.push(u);
        let ef = earliest_start_us[u] + durations[u];
        earliest_finish_us[u] = ef;
        for &(v, edge_us) in &adj[u] {
            earliest_start_us[v] = earliest_start_us[v].max(ef + edge_us);
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    if topo_order.len() != n {
        return Err(format!(
            "DAG contains a dependency cycle ({}/{n} nodes visited)",
            topo_order.len()
        ));
    }

    let min_tail_us = compute_min_tail_us_in_topo(&topo_order, adj, durations);
    let critical_path_us = earliest_finish_us.iter().copied().fold(0.0_f64, f64::max);

    Ok(DagHeadTailTiming {
        topo_order,
        earliest_start_us,
        earliest_finish_us,
        min_tail_us,
        critical_path_us,
    })
}

/// Standalone reverse-topological `min_tail_us` computation for an acyclic DAG.
pub fn compute_min_tail_us(
    adj: &[Vec<(usize, f64)>],
    durations: &[f64],
) -> Result<Vec<f64>, String> {
    compute_head_tail_schedule(adj, durations).map(|timing| timing.min_tail_us)
}

fn canonical_nonneg(value: f64, label: &str) -> f64 {
    assert!(
        value.is_finite() && value >= 0.0,
        "{label} must be finite and >= 0, got {value}"
    );
    if value == 0.0 { 0.0 } else { value }
}

fn sorted_dedup_f64(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values.dedup();
    values
}

fn missing_subset_of(sub: MissingServiceRates, sup: MissingServiceRates) -> bool {
    let mut union = sup;
    union |= sub;
    union == sup
}

/// Exact complete-DAG `(head, tail)` Jackson cut sweep in `O(m log m + |H|·|T|)`
/// time and `O(m)` space (zero `n × n` grid allocation).
///
/// For every `(h, t) ∈ H × T` with `W(h, t).bottleneck_us() > 0`:
/// `effective_wall_us >= h + W(h, t).bottleneck_us() + t`.
/// Always propagates `missing` flags from both `total_load` and `events`.
pub fn jackson_wall_bound(
    span_us: f64,
    total_load: DeviceServiceLoad,
    events: &[HeadTailEvent],
) -> JacksonWallBound {
    let mut missing = total_load.missing;
    let mut active: Vec<(f64, f64, usize, DeviceServiceLoad)> = Vec::new();
    let mut heads = Vec::new();
    let mut tails = Vec::new();

    for (idx, ev) in events.iter().enumerate() {
        let h = canonical_nonneg(ev.head_us, "head_us");
        let t = canonical_nonneg(ev.tail_us, "tail_us");
        missing |= ev.load.missing;
        if ev.load.bottleneck_us() == 0.0 {
            continue;
        }
        heads.push(h);
        tails.push(t);
        active.push((h, t, idx, ev.load));
    }

    let base = span_us.max(total_load.bottleneck_us());
    let mut effective_wall_us = base;
    let mut head_only_wall_us = base;

    if active.is_empty() {
        return JacksonWallBound {
            effective_wall_us,
            head_only_wall_us,
            missing,
        };
    }

    let heads = sorted_dedup_f64(heads);
    let tails = sorted_dedup_f64(tails);

    // Sort active events by head descending (breaking ties by original index).
    active.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));

    let mut by_tail = vec![DeviceServiceLoad::default(); tails.len()];
    let mut cursor = 0usize;

    for &h in heads.iter().rev() {
        while cursor < active.len() && active[cursor].0 >= h {
            let (_, t, _, load) = active[cursor];
            let ti = tails.partition_point(|&qt| qt < t);
            by_tail[ti] += load;
            cursor += 1;
        }
        let mut suffix = DeviceServiceLoad::default();
        for ti in (0..tails.len()).rev() {
            suffix += by_tail[ti];
            let work = suffix.bottleneck_us();
            if work > 0.0 {
                effective_wall_us = effective_wall_us.max(h + work + tails[ti]);
            }
        }
        // After scanning all `ti`, `suffix` equals `W(h, 0) = sum_{r_i >= h} L_i`.
        let head_work = suffix.bottleneck_us();
        if head_work > 0.0 {
            head_only_wall_us = head_only_wall_us.max(h + head_work);
        }
    }

    JacksonWallBound {
        effective_wall_us,
        head_only_wall_us,
        missing,
    }
}

/// Evaluate the complete head-tail Jackson makespan bound for an arbitrary
/// multi-queue / shared-port DAG in `O(V + E + |H|·|T|)` time and `O(V)` space.
pub fn evaluate_head_tail_bound(
    adj: &[Vec<(usize, f64)>],
    durations: &[f64],
    loads: &[DeviceServiceLoad],
) -> Result<HeadTailBound, String> {
    if loads.len() != adj.len() {
        return Err(format!(
            "load count ({}) does not match node count ({})",
            loads.len(),
            adj.len()
        ));
    }
    let timing = compute_head_tail_schedule(adj, durations)?;
    let mut total_load = DeviceServiceLoad::default();
    let mut events = Vec::with_capacity(loads.len());
    for (u, &load) in loads.iter().enumerate() {
        total_load += load;
        events.push(HeadTailEvent {
            head_us: timing.earliest_start_us[u],
            tail_us: timing.min_tail_us[u],
            load,
        });
    }
    let wall = jackson_wall_bound(timing.critical_path_us, total_load, &events);
    Ok(HeadTailBound {
        timing,
        total_load,
        wall,
    })
}

/// Bound-only convenience wrapper that retains `MissingServiceRates`.
pub fn head_tail_jackson_bound(
    adj: &[Vec<(usize, f64)>],
    durations: &[f64],
    loads: &[DeviceServiceLoad],
) -> Result<JacksonWallBound, String> {
    evaluate_head_tail_bound(adj, durations, loads).map(|bound| bound.wall)
}

// ---------------------------------------------------------------------------
// Sound Prefix Dominance Under Arbitrary Suffix Attachment
// ---------------------------------------------------------------------------

/// One service event inside a partial (prefix) DAG together with its exact
/// reachability distances to every live output.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixServiceEvent {
    /// Earliest start time of this event inside the prefix (µs).
    pub head_us: f64,
    /// Minimum remaining time after this event finishes to any sink inside the
    /// prefix (µs).
    pub internal_tail_us: f64,
    /// For each live output `v in 0..num_live_outputs`, the longest path from
    /// this event's completion to live output `v`'s publication (`Some(0.0)` if
    /// this event is live output `v`, `None` if `v` is not reachable from it).
    pub live_distances_us: Vec<Option<f64>>,
    /// Service work demanded by this event.
    pub load: DeviceServiceLoad,
}

/// Incidence-preserving prefix service summary for sound suffix pruning.
///
/// Retains each event's live-output reachability distances so that two prefixes
/// with identical totals, identical release profiles, and identical publication
/// times are *never* falsely declared dominated when they assign different
/// services to different live-output ancestor cones.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixServiceProfile {
    num_live_outputs: usize,
    prefix_span_us: f64,
    live_ready_us: Vec<f64>,
    total_load: DeviceServiceLoad,
    events: Vec<PrefixServiceEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IncidenceBucket {
    /// Reaches no live outputs; only `(head_us, internal_tail_us)` matters.
    InternalOnly,
    /// Reaches exactly one live output `v` with `internal_tail_us <= d_v`, so
    /// its post-suffix tail is identically `d_v + tau_v` for all `tau_v >= 0`.
    SingleLive(usize),
    /// Reaches `>= 2` live outputs (or `1` with `internal_tail_us > d_v`);
    /// keyed by exact live-output distance bits so every event in the bucket
    /// shares the identical suffix-induced tail `max_v (d_v + tau_v)`.
    ExactSignature(Vec<Option<u64>>),
}

impl PrefixServiceEvent {
    fn bucket_and_coord(&self) -> (IncidenceBucket, f64) {
        let mut single: Option<(usize, f64)> = None;
        let mut count = 0usize;
        for (v, &dist) in self.live_distances_us.iter().enumerate() {
            if let Some(d) = dist {
                count += 1;
                single = Some((v, d));
            }
        }
        match (count, single) {
            (0, _) => (IncidenceBucket::InternalOnly, self.internal_tail_us),
            (1, Some((v, d))) if self.internal_tail_us <= d => {
                (IncidenceBucket::SingleLive(v), d)
            }
            _ => {
                let sig = self
                    .live_distances_us
                    .iter()
                    .map(|opt| opt.map(|d| (if d == 0.0 { 0.0 } else { d }).to_bits()))
                    .collect();
                (IncidenceBucket::ExactSignature(sig), self.internal_tail_us)
            }
        }
    }
}

/// Check exact 2D `(h, t)` orthant dominance `W_a(h, t) <= W_b(h, t)` for all
/// `(h, t) >= (0, 0)` (including `(0, 0)`) in `O((m_a + m_b) log(m_a + m_b) + |H_a|·|T_a|)`
/// time and `O(m_a + m_b)` space.
fn orthant_2d_covered_by(
    a_events: &[(f64, f64, DeviceServiceLoad)],
    b_events: &[(f64, f64, DeviceServiceLoad)],
) -> bool {
    if a_events.is_empty() {
        return true;
    }

    let mut heads_a = Vec::with_capacity(a_events.len() + 1);
    let mut tails_a = Vec::with_capacity(a_events.len() + 1);
    heads_a.push(0.0);
    tails_a.push(0.0);
    for &(h, t, _) in a_events {
        heads_a.push(h);
        tails_a.push(t);
    }
    let heads_a = sorted_dedup_f64(heads_a);
    let tails_a = sorted_dedup_f64(tails_a);

    let mut a_sorted: Vec<(f64, usize, DeviceServiceLoad)> = a_events
        .iter()
        .map(|&(h, t, load)| {
            let ti = tails_a.partition_point(|&qt| qt < t);
            (h, ti, load)
        })
        .collect();
    a_sorted.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut b_sorted: Vec<(f64, usize, DeviceServiceLoad)> = b_events
        .iter()
        .map(|&(h, t, load)| {
            // Largest index in `tails_a` with `tails_a[ti] <= t`.
            // Always >= 1 before subtracting 1 because `tails_a[0] == 0.0 <= t`.
            let ti = tails_a.partition_point(|&qt| qt <= t) - 1;
            (h, ti, load)
        })
        .collect();
    b_sorted.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut bucket_a = vec![DeviceServiceLoad::default(); tails_a.len()];
    let mut bucket_b = vec![DeviceServiceLoad::default(); tails_a.len()];
    let mut ca = 0usize;
    let mut cb = 0usize;

    for &h in heads_a.iter().rev() {
        while ca < a_sorted.len() && a_sorted[ca].0 >= h {
            bucket_a[a_sorted[ca].1] += a_sorted[ca].2;
            ca += 1;
        }
        while cb < b_sorted.len() && b_sorted[cb].0 >= h {
            bucket_b[b_sorted[cb].1] += b_sorted[cb].2;
            cb += 1;
        }
        let mut suffix_a = DeviceServiceLoad::default();
        let mut suffix_b = DeviceServiceLoad::default();
        for ti in (0..tails_a.len()).rev() {
            suffix_a += bucket_a[ti];
            suffix_b += bucket_b[ti];
            if !missing_subset_of(suffix_a.missing, suffix_b.missing)
                || (suffix_a.serialize_workgroup && !suffix_b.serialize_workgroup)
                || !suffix_a.no_more_than_or_hidden_by(suffix_b, 0.0)
            {
                return false;
            }
        }
    }
    true
}

impl PrefixServiceProfile {
    /// Build a [`PrefixServiceProfile`] directly from a prefix DAG and its
    /// ordered list of live output node indices.
    pub fn from_dag(
        adj: &[Vec<(usize, f64)>],
        durations: &[f64],
        loads: &[DeviceServiceLoad],
        live_outputs: &[usize],
    ) -> Result<Self, String> {
        let n = adj.len();
        if loads.len() != n {
            return Err(format!(
                "load count ({}) does not match node count ({n})",
                loads.len()
            ));
        }
        for (slot, &node) in live_outputs.iter().enumerate() {
            if node >= n {
                return Err(format!(
                    "live output slot {slot} node {node} out of range (node_count={n})"
                ));
            }
        }

        let timing = compute_head_tail_schedule(adj, durations)?;
        let k = live_outputs.len();

        // Compute exact longest-path distance from each node's completion to
        // each live output's completion in `O(k · (V + E))` time.
        let mut dists = vec![vec![None; n]; k];
        for (slot, &target) in live_outputs.iter().enumerate() {
            let slot_dist = &mut dists[slot];
            slot_dist[target] = Some(0.0);
            for &u in timing.topo_order.iter().rev() {
                if u == target {
                    continue;
                }
                let mut best: Option<f64> = None;
                for &(v, edge_us) in &adj[u] {
                    if let Some(dv) = slot_dist[v] {
                        let cand = edge_us + durations[v] + dv;
                        best = Some(best.map_or(cand, |b| b.max(cand)));
                    }
                }
                slot_dist[u] = best;
            }
        }

        let live_ready_us = live_outputs
            .iter()
            .map(|&node| timing.earliest_finish_us[node])
            .collect();

        let mut total_load = DeviceServiceLoad::default();
        let mut events = Vec::with_capacity(n);
        for (u, &load) in loads.iter().enumerate() {
            total_load += load;
            let live_distances_us = (0..k).map(|slot| dists[slot][u]).collect();
            events.push(PrefixServiceEvent {
                head_us: timing.earliest_start_us[u],
                internal_tail_us: timing.min_tail_us[u],
                live_distances_us,
                load,
            });
        }

        Ok(Self {
            num_live_outputs: k,
            prefix_span_us: timing.critical_path_us,
            live_ready_us,
            total_load,
            events,
        })
    }

    /// Construct a [`PrefixServiceProfile`] from explicit events and live
    /// output publication times.
    pub fn from_events(
        prefix_span_us: f64,
        live_ready_us: Vec<f64>,
        events: Vec<PrefixServiceEvent>,
    ) -> Result<Self, String> {
        if !prefix_span_us.is_finite() || prefix_span_us < 0.0 {
            return Err(format!("invalid prefix_span_us {prefix_span_us}"));
        }
        let k = live_ready_us.len();
        for (slot, &t) in live_ready_us.iter().enumerate() {
            if !t.is_finite() || t < 0.0 {
                return Err(format!("live output {slot} has invalid ready time {t}"));
            }
        }
        let mut total_load = DeviceServiceLoad::default();
        for (idx, ev) in events.iter().enumerate() {
            if !ev.head_us.is_finite() || ev.head_us < 0.0 {
                return Err(format!("event {idx} has invalid head_us {}", ev.head_us));
            }
            if !ev.internal_tail_us.is_finite() || ev.internal_tail_us < 0.0 {
                return Err(format!(
                    "event {idx} has invalid internal_tail_us {}",
                    ev.internal_tail_us
                ));
            }
            if ev.live_distances_us.len() != k {
                return Err(format!(
                    "event {idx} live_distances_us len ({}) != num_live_outputs ({k})",
                    ev.live_distances_us.len()
                ));
            }
            for (slot, &opt) in ev.live_distances_us.iter().enumerate() {
                if let Some(d) = opt {
                    if !d.is_finite() || d < 0.0 {
                        return Err(format!(
                            "event {idx} live output {slot} has invalid distance {d}"
                        ));
                    }
                }
            }
            total_load += ev.load;
        }
        Ok(Self {
            num_live_outputs: k,
            prefix_span_us,
            live_ready_us,
            total_load,
            events,
        })
    }

    pub fn num_live_outputs(&self) -> usize {
        self.num_live_outputs
    }

    pub fn prefix_span_us(&self) -> f64 {
        self.prefix_span_us
    }

    pub fn live_ready_us(&self) -> &[f64] {
        &self.live_ready_us
    }

    pub fn total_load(&self) -> DeviceServiceLoad {
        self.total_load
    }

    /// Exact certified suffix transformer: evaluate the complete-DAG Jackson
    /// bound when a suffix attaches with post-completion tail `suffix_tails_us[v]`
    /// on each live output `v` (and optional extra suffix events).
    pub fn evaluate_with_suffix(
        &self,
        suffix_tails_us: &[f64],
        suffix_events: &[HeadTailEvent],
    ) -> Result<JacksonWallBound, String> {
        if suffix_tails_us.len() != self.num_live_outputs {
            return Err(format!(
                "suffix_tails_us len ({}) != num_live_outputs ({})",
                suffix_tails_us.len(),
                self.num_live_outputs
            ));
        }
        for (slot, &tau) in suffix_tails_us.iter().enumerate() {
            if !tau.is_finite() || tau < 0.0 {
                return Err(format!("suffix tail {slot} is invalid ({tau})"));
            }
        }

        let mut span = self.prefix_span_us;
        for (&ready, &tau) in self.live_ready_us.iter().zip(suffix_tails_us) {
            span = span.max(ready + tau);
        }

        let mut total_load = self.total_load;
        let mut combined = Vec::with_capacity(self.events.len() + suffix_events.len());
        for ev in &self.events {
            let mut tail = ev.internal_tail_us;
            for (&dist, &tau) in ev.live_distances_us.iter().zip(suffix_tails_us) {
                if let Some(d) = dist {
                    tail = tail.max(d + tau);
                }
            }
            combined.push(HeadTailEvent {
                head_us: ev.head_us,
                tail_us: tail,
                load: ev.load,
            });
        }
        for &ev in suffix_events {
            total_load += ev.load;
            combined.push(ev);
        }

        Ok(jackson_wall_bound(span, total_load, &combined))
    }

    /// Sound prefix dominance under arbitrary suffix attachment on live outputs.
    ///
    /// Returns `true` only when:
    /// 1. Both profiles expose the same number of live outputs and identical
    ///    `missing` rate flags.
    /// 2. Every live output of `self` is ready no later than `other`'s.
    /// 3. `self.prefix_span_us <= other.prefix_span_us` and `self.total_load`
    ///    is covered by `other.total_load`.
    /// 4. Every disjoint live-output incidence bucket of `self` is 2D-covered
    ///    by the matching bucket of `other` for all `(h, t) >= (0, 0)`.
    ///
    /// Soundness guarantee: if `self.prefix_covered_by(other)` is `true`, then
    /// for EVERY suffix tail vector `tau >= 0` and EVERY monotone suffix event
    /// set `S` (with `head_self <= head_other`, `tail_self <= tail_other`),
    /// `self.evaluate_with_suffix(tau, S).effective_wall_us
    ///   <= other.evaluate_with_suffix(tau, S).effective_wall_us`.
    pub fn prefix_covered_by(&self, other: &Self) -> bool {
        if self.num_live_outputs != other.num_live_outputs
            || self.total_load.missing != other.total_load.missing
            || self.prefix_span_us > other.prefix_span_us
            || (self.total_load.serialize_workgroup && !other.total_load.serialize_workgroup)
            || !self
                .total_load
                .no_more_than_or_hidden_by(other.total_load, 0.0)
        {
            return false;
        }
        if self
            .live_ready_us
            .iter()
            .zip(&other.live_ready_us)
            .any(|(&a, &b)| a > b)
        {
            return false;
        }

        let mut self_buckets: BTreeMap<IncidenceBucket, Vec<(f64, f64, DeviceServiceLoad)>> =
            BTreeMap::new();
        for ev in &self.events {
            if ev.load.bottleneck_us() == 0.0
                && ev.load.missing.is_empty()
                && !ev.load.serialize_workgroup
            {
                continue;
            }
            let (bucket, coord) = ev.bucket_and_coord();
            self_buckets
                .entry(bucket)
                .or_default()
                .push((ev.head_us, coord, ev.load));
        }

        let mut other_buckets: BTreeMap<IncidenceBucket, Vec<(f64, f64, DeviceServiceLoad)>> =
            BTreeMap::new();
        for ev in &other.events {
            if ev.load.bottleneck_us() == 0.0
                && ev.load.missing.is_empty()
                && !ev.load.serialize_workgroup
            {
                continue;
            }
            let (bucket, coord) = ev.bucket_and_coord();
            other_buckets
                .entry(bucket)
                .or_default()
                .push((ev.head_us, coord, ev.load));
        }

        for (bucket, a_events) in &self_buckets {
            let Some(b_events) = other_buckets.get(bucket) else {
                return false;
            };
            if !orthant_2d_covered_by(a_events, b_events) {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Compact Incremental Prefix DAG State (Shared by `compose_dag` & `LaunchExtension`)
// ---------------------------------------------------------------------------

/// Typed separation between unpriced / obligations-only / empty DAG costs
/// and priced DAG costs carrying exact `O(V + E)` Jackson prefix state.
///
/// By construction, a priced `LaunchExtension::evaluate` requires
/// `PrefixJacksonState::Priced` with explicit `live_sinks` — it never silently
/// downgrades to head-only `ServiceReleases::wall`.
#[derive(Clone, Debug, PartialEq)]
pub enum PrefixJacksonState {
    /// Obligations-only legality inspection or an empty 0-launch plan.
    Unpriced,
    /// Priced DAG prefix carrying exact topology, heads, transfers, and
    /// explicit live-output sink bindings.
    Priced(JacksonPrefixState),
}

/// Compact `O(V + E)` prefix DAG state shared by `compose_dag` and
/// `LaunchExtension::evaluate` so incremental extension computes the **exact**
/// same reverse-topological tails and 2D `(head, tail)` Jackson cut bound
/// bit-for-bit as full DAG evaluation, and exports exact live-output
/// reachability to [`PrefixServiceProfile`] for sound prefix dominance.
#[derive(Clone, Debug, PartialEq)]
pub struct JacksonPrefixState {
    topo_order: Vec<usize>,
    durations: Vec<f64>,
    earliest_start: Vec<f64>,
    earliest_finish: Vec<f64>,
    node_loads: Vec<DeviceServiceLoad>,
    adj: Vec<Vec<(usize, f64)>>,
    transfers: Vec<(usize, f64, DeviceServiceLoad)>,
    launches: usize,
    live_sinks: Vec<Vec<usize>>,
}

impl JacksonPrefixState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        topo_order: Vec<usize>,
        durations: Vec<f64>,
        earliest_start: Vec<f64>,
        earliest_finish: Vec<f64>,
        node_loads: Vec<DeviceServiceLoad>,
        adj: Vec<Vec<(usize, f64)>>,
        transfers: Vec<(usize, f64, DeviceServiceLoad)>,
        launches: usize,
    ) -> Self {
        let n = adj.len();
        assert_eq!(topo_order.len(), n);
        assert_eq!(durations.len(), n);
        assert_eq!(earliest_start.len(), n);
        assert_eq!(earliest_finish.len(), n);
        assert_eq!(node_loads.len(), launches);
        assert!(launches <= n);
        Self {
            topo_order,
            durations,
            earliest_start,
            earliest_finish,
            node_loads,
            adj,
            transfers,
            launches,
            live_sinks: Vec::new(),
        }
    }

    pub fn launches(&self) -> usize {
        self.launches
    }

    pub fn live_sinks(&self) -> &[Vec<usize>] {
        &self.live_sinks
    }

    pub fn set_live_sinks(&mut self, live_sinks: Vec<Vec<usize>>) {
        self.live_sinks = live_sinks;
    }

    /// Return the explicitly bound sink launch indices for `sources` parent
    /// publications. Never guesses terminal nodes from `adj[u].is_empty()`,
    /// because a DAG can have multiple terminal branches where only a subset
    /// is exposed as live outputs.
    pub fn exact_source_sinks(&self, sources: usize) -> Option<&[Vec<usize>]> {
        if sources == 0 && self.live_sinks.is_empty() {
            return Some(&[]);
        }
        (self.live_sinks.len() == sources).then_some(self.live_sinks.as_slice())
    }

    /// Append one launch step (and its incoming edges/transfers) in topological
    /// order during incremental `LaunchExtension::evaluate`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_step(
        &mut self,
        duration_us: f64,
        start_us: f64,
        finish_us: f64,
        load: DeviceServiceLoad,
        local_parents: &[(usize, f64)],
        publication_parents: &[(usize, f64)],
        source_sinks: &[Vec<usize>],
        transfers: &[(f64, DeviceServiceLoad)],
        base: usize,
    ) {
        let dest = self.launches;
        assert_eq!(dest, self.adj.len(), "LaunchExtension only applies without exchanges");
        self.topo_order.push(dest);
        self.durations.push(duration_us);
        self.earliest_start.push(start_us);
        self.earliest_finish.push(finish_us);
        self.node_loads.push(load);
        self.adj.push(Vec::new());
        self.launches += 1;

        for &(parent_local, delay) in local_parents {
            self.adj[base + parent_local].push((dest, delay));
        }
        for &(source, delay) in publication_parents {
            for &sink in &source_sinks[source] {
                self.adj[sink].push((dest, delay));
            }
        }
        for &(head_us, transfer_load) in transfers {
            self.transfers.push((dest, head_us, transfer_load));
        }
    }

    /// Compute the 2D `(head, tail)` Jackson cut bound from this prefix DAG.
    /// Returns `None` if any timing value is non-finite (caller falls back to
    /// 1D head-only `ServiceReleases::wall`).
    pub fn wall_bound(
        &self,
        span_us: f64,
        service_load: DeviceServiceLoad,
    ) -> Option<JacksonWallBound> {
        if !span_us.is_finite() || span_us < 0.0 {
            return None;
        }
        let min_tail_us =
            compute_min_tail_us_in_topo(&self.topo_order, &self.adj, &self.durations);
        let mut events = Vec::with_capacity(self.launches + self.transfers.len());
        let mut t_idx = 0usize;
        for i in 0..self.launches {
            let transfer_tail = self.durations[i] + min_tail_us[i];
            while t_idx < self.transfers.len() && self.transfers[t_idx].0 == i {
                let (_, head_us, load) = self.transfers[t_idx];
                t_idx += 1;
                if !head_us.is_finite()
                    || head_us < 0.0
                    || !transfer_tail.is_finite()
                    || transfer_tail < 0.0
                {
                    return None;
                }
                events.push(HeadTailEvent {
                    head_us,
                    tail_us: transfer_tail,
                    load,
                });
            }
            let start = self.earliest_start[i];
            let tail = min_tail_us[i];
            if !start.is_finite() || start < 0.0 || !tail.is_finite() || tail < 0.0 {
                return None;
            }
            events.push(HeadTailEvent {
                head_us: start,
                tail_us: tail,
                load: self.node_loads[i],
            });
        }
        Some(jackson_wall_bound(span_us, service_load, &events))
    }

    /// Project this prefix DAG onto a [`PrefixServiceProfile`] with exact
    /// live-output reachability distances for every launch and transfer event.
    pub fn to_prefix_profile(
        &self,
        fallback_live_sinks: &[Vec<usize>],
        critical_path_us: f64,
        service_load: DeviceServiceLoad,
    ) -> Result<PrefixServiceProfile, String> {
        if !critical_path_us.is_finite() || critical_path_us < 0.0 {
            return Err(format!("invalid critical_path_us {critical_path_us}"));
        }
        let live_sinks = if !self.live_sinks.is_empty() {
            if self.live_sinks.len() != fallback_live_sinks.len() {
                return Err(format!(
                    "compressed live_sinks len ({}) != live_producers len ({})",
                    self.live_sinks.len(),
                    fallback_live_sinks.len()
                ));
            }
            self.live_sinks.as_slice()
        } else {
            fallback_live_sinks
        };
        let n = self.adj.len();
        let k = live_sinks.len();
        let min_tail_us =
            compute_min_tail_us_in_topo(&self.topo_order, &self.adj, &self.durations);

        let mut dists = vec![vec![None; n]; k];
        let mut live_ready_us = Vec::with_capacity(k);
        for (slot, sinks) in live_sinks.iter().enumerate() {
            let slot_dist = &mut dists[slot];
            let mut ready = 0.0_f64;
            for &sink in sinks {
                if sink >= self.launches {
                    return Err(format!(
                        "live sink {sink} out of range (launches={})",
                        self.launches
                    ));
                }
                slot_dist[sink] = Some(0.0);
                ready = ready.max(self.earliest_finish[sink]);
            }
            live_ready_us.push(ready);
            for &u in self.topo_order.iter().rev() {
                let mut best = slot_dist[u];
                for &(v, edge_us) in &self.adj[u] {
                    if let Some(dv) = slot_dist[v] {
                        let cand = edge_us + self.durations[v] + dv;
                        best = Some(best.map_or(cand, |b| b.max(cand)));
                    }
                }
                slot_dist[u] = best;
            }
        }

        let mut events = Vec::with_capacity(self.launches + self.transfers.len());
        let mut t_idx = 0usize;
        for i in 0..self.launches {
            let transfer_tail = self.durations[i] + min_tail_us[i];
            while t_idx < self.transfers.len() && self.transfers[t_idx].0 == i {
                let (_, head_us, load) = self.transfers[t_idx];
                t_idx += 1;
                let live_distances_us = (0..k)
                    .map(|slot| dists[slot][i].map(|d| self.durations[i] + d))
                    .collect();
                events.push(PrefixServiceEvent {
                    head_us,
                    internal_tail_us: transfer_tail,
                    live_distances_us,
                    load,
                });
            }
            let live_distances_us = (0..k).map(|slot| dists[slot][i]).collect();
            events.push(PrefixServiceEvent {
                head_us: self.earliest_start[i],
                internal_tail_us: min_tail_us[i],
                live_distances_us,
                load: self.node_loads[i],
            });
        }

        let mut profile =
            PrefixServiceProfile::from_events(critical_path_us, live_ready_us, events)?;
        profile.total_load = service_load;
        Ok(profile)
    }
}

// ---------------------------------------------------------------------------
// Port-Incidence Joint Contention & Sufficient Cut State (F1 / F4)
// ---------------------------------------------------------------------------

/// Downstream suffix makespan interval induced by a concurrent participant set
/// `S` under a [`PortServiceModel`].
///
/// - `min_makespan_us` evaluates [`jackson_wall_bound`] with each participant's
///   earliest visibility release `release_min_us` (`r_i_preferred`).
/// - `max_makespan_us` evaluates [`jackson_wall_bound`] with each participant's
///   worst-case visibility release `release_max_us` (`r_i_starved`).
/// - When arbitration order for `S` is unobserved (`!all_arbitration_observed`),
///   `[min_makespan_us, max_makespan_us]` retains the full work-conserving
///   arbitration uncertainty without fabricating a scalar contention factor.
#[derive(Clone, Debug, PartialEq)]
pub struct PortContentionSuffixBound {
    pub port_eval: ConcurrentPortEvaluation,
    pub min_wall: JacksonWallBound,
    pub max_wall: JacksonWallBound,
    pub all_arbitration_observed: bool,
}

impl PortContentionSuffixBound {
    pub fn min_makespan_us(&self) -> f64 {
        self.min_wall.effective_wall_us
    }

    pub fn max_makespan_us(&self) -> f64 {
        self.max_wall.effective_wall_us
    }
}

/// Evaluate downstream suffix makespan bounds for a concurrent participant set
/// `S = [(route_i, bytes_i, suffix_tail_us_i, suffix_load_i)]` under `model`.
///
/// Active port constraints are derived strictly from `Union_{i in S} legs(i)`:
/// disjoint routes `{A, C}` pay zero cross-contention even when a bridge route
/// `B` exists elsewhere in `model`. Per-participant release intervals
/// `[release_min_us, release_max_us]` feed directly into [`jackson_wall_bound`]
/// so asymmetric release order changes downstream suffix makespan even at
/// identical aggregate drain time.
pub fn evaluate_port_contention_suffix_bound(
    model: &PortServiceModel,
    participants: &[(TransferRouteKey, u64, f64, DeviceServiceLoad)],
) -> Result<PortContentionSuffixBound, ProbeError> {
    for (idx, (_, _, tail_us, _)) in participants.iter().enumerate() {
        if !tail_us.is_finite() || *tail_us < 0.0 {
            return Err(ProbeError::InvalidPortModel(format!(
                "participant {idx} has invalid suffix tail {tail_us}"
            )));
        }
    }
    let route_bytes: Vec<(TransferRouteKey, u64)> = participants
        .iter()
        .map(|(route, bytes, _, _)| (route.clone(), *bytes))
        .collect();
    let port_eval = model.evaluate_concurrent_set(&route_bytes)?;

    let mut min_span_us = port_eval.aggregate_service_floor_us;
    let mut max_span_us = port_eval.aggregate_service_floor_us;
    let mut total_load = DeviceServiceLoad::default();
    let mut min_events = Vec::with_capacity(participants.len());
    let mut max_events = Vec::with_capacity(participants.len());
    let mut all_arbitration_observed = true;

    for (interval, (_, _, suffix_tail_us, suffix_load)) in
        port_eval.participant_intervals.iter().zip(participants)
    {
        all_arbitration_observed &= interval.arbitration_observed;
        let suffix_duration_us = suffix_load.bottleneck_us();
        let min_head = interval.release_min_us;
        let max_head = interval.release_max_us;
        min_span_us = min_span_us
            .max(interval.drain_min_us)
            .max(min_head + suffix_duration_us + *suffix_tail_us);
        max_span_us = max_span_us
            .max(interval.drain_max_us)
            .max(max_head + suffix_duration_us + *suffix_tail_us);
        total_load += *suffix_load;
        min_events.push(HeadTailEvent {
            head_us: min_head,
            tail_us: *suffix_tail_us,
            load: *suffix_load,
        });
        max_events.push(HeadTailEvent {
            head_us: max_head,
            tail_us: *suffix_tail_us,
            load: *suffix_load,
        });
    }

    let min_wall = jackson_wall_bound(min_span_us, total_load, &min_events);
    let max_wall = jackson_wall_bound(max_span_us, total_load, &max_events);

    Ok(PortContentionSuffixBound {
        port_eval,
        min_wall,
        max_wall,
        all_arbitration_observed,
    })
}

/// Retained port-incidence sufficient state across a cut/separator for direct
/// consumption by partition / joint search dominance checks (`UnifiedCutInterface`).
///
/// Retains:
/// 1. Exact per-physical-port accumulated service floors (`port_loads_us`) — never
///    collapsed into a scalar domain or transitive closure.
/// 2. Per-live-output visibility release interval `[release_min_us, release_max_us]`
///    and exact physical port incidence set (`live_ports`).
/// 3. Explicit `arbitration_observed` flag so an unobserved higher-order
///    arbitration state can never falsely dominate a narrower observed state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PortIncidenceSufficientState {
    /// Accumulated service time floor (µs) per active physical port.
    pub port_loads_us: BTreeMap<PhysicalPortId, f64>,
    /// Per live-output port-release intervals `[release_min_us, release_max_us]`.
    pub live_release_intervals_us: Vec<(f64, f64)>,
    /// Exact physical port sets incident on each live output's producer transfer.
    pub live_ports: Vec<BTreeSet<PhysicalPortId>>,
    /// True iff every shared-port contention interval in this prefix was directly observed.
    pub arbitration_observed: bool,
}

impl PortIncidenceSufficientState {
    /// Build a sufficient state directly from a [`ConcurrentPortEvaluation`] and
    /// `model` for the live participant outputs in `eval.participant_intervals`.
    pub fn from_concurrent_eval(
        model: &PortServiceModel,
        eval: &ConcurrentPortEvaluation,
    ) -> Result<Self, ProbeError> {
        let mut live_release_intervals_us = Vec::with_capacity(eval.participant_intervals.len());
        let mut live_ports = Vec::with_capacity(eval.participant_intervals.len());
        let mut arbitration_observed = true;
        for interval in &eval.participant_intervals {
            let inc = model.incidences.get(&interval.route).ok_or_else(|| {
                ProbeError::InvalidPortModel(format!(
                    "missing RoutePortIncidence for {:?}",
                    interval.route
                ))
            })?;
            live_release_intervals_us.push((interval.release_min_us, interval.release_max_us));
            live_ports.push(inc.ports());
            arbitration_observed &= interval.arbitration_observed;
        }
        Ok(Self {
            port_loads_us: eval.port_service_floor_us.clone(),
            live_release_intervals_us,
            live_ports,
            arbitration_observed,
        })
    }

    /// Construct from explicit port loads and per-live-output intervals.
    pub fn from_intervals(
        port_loads_us: BTreeMap<PhysicalPortId, f64>,
        intervals: &[ParticipantServiceInterval],
        live_ports: Vec<BTreeSet<PhysicalPortId>>,
    ) -> Result<Self, ProbeError> {
        if intervals.len() != live_ports.len() {
            return Err(ProbeError::InvalidPortModel(format!(
                "intervals len ({}) != live_ports len ({})",
                intervals.len(),
                live_ports.len()
            )));
        }
        let arbitration_observed = intervals.iter().all(|i| i.arbitration_observed);
        let live_release_intervals_us = intervals
            .iter()
            .map(|i| (i.release_min_us, i.release_max_us))
            .collect();
        Ok(Self {
            port_loads_us,
            live_release_intervals_us,
            live_ports,
            arbitration_observed,
        })
    }

    /// Aggregate port service floor across all active ports (µs).
    pub fn aggregate_port_floor_us(&self) -> f64 {
        self.port_loads_us.values().copied().fold(0.0_f64, f64::max)
    }

    /// Sound cut-level dominance check: returns `true` only when `self` is
    /// provably no worse than `other` across EVERY physical port, EVERY live
    /// output's release interval (`min` and `max`), and EVERY live-output port
    /// incidence set, without allowing an unobserved arbitration interval to
    /// prune a stronger observed one.
    pub fn dominates(&self, other: &Self) -> bool {
        if self.live_release_intervals_us.len() != other.live_release_intervals_us.len()
            || self.live_ports != other.live_ports
        {
            return false;
        }
        if !self.arbitration_observed && other.arbitration_observed {
            return false;
        }
        for (port, &self_load) in &self.port_loads_us {
            let other_load = other.port_loads_us.get(port).copied().unwrap_or(0.0);
            if self_load > other_load {
                return false;
            }
        }
        for (&(self_lo, self_hi), &(other_lo, other_hi)) in self
            .live_release_intervals_us
            .iter()
            .zip(&other.live_release_intervals_us)
        {
            if self_lo > other_lo || self_hi > other_hi {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod port_incidence_tests {
    use super::*;
    use seismic_measure::floor::ResidencyScope;
    use seismic_measure::{
        AccessDirection, GigaBytesPerSec, InterconnectContentionProbe, JointProgressObservation,
        Measured, Microseconds, ParticipantProgress, PortLeg, RoutePortIncidence, StoreKey,
    };
    use std::num::NonZeroU32;

    fn sample_non_transitive_model() -> (
        PortServiceModel,
        TransferRouteKey,
        TransferRouteKey,
        TransferRouteKey,
    ) {
        let port_x = PhysicalPortId::from("pcie:x");
        let port_y = PhysicalPortId::from("nvlink:y");
        let route_a = TransferRouteKey::new(StoreKey::from("host"), StoreKey::from("gpu0"));
        let route_b = TransferRouteKey::new(StoreKey::from("host"), StoreKey::from("gpu1"));
        let route_c = TransferRouteKey::new(StoreKey::from("gpu0"), StoreKey::from("gpu1"));
        let unit = NonZeroU32::new(64).unwrap();

        let mut caps = BTreeMap::new();
        caps.insert(port_x.clone(), Measured::from_probe(GigaBytesPerSec(100.0), None, [0u8; 32]));
        caps.insert(port_y.clone(), Measured::from_probe(GigaBytesPerSec(100.0), None, [0u8; 32]));

        let incidences = vec![
            RoutePortIncidence {
                route: route_a.clone(),
                legs: vec![PortLeg {
                    port: port_x.clone(),
                    direction: AccessDirection::Write,
                    unit_bytes: unit,
                    multiplier: 1,
                }],
            },
            RoutePortIncidence {
                route: route_b.clone(),
                legs: vec![
                    PortLeg {
                        port: port_x.clone(),
                        direction: AccessDirection::Read,
                        unit_bytes: unit,
                        multiplier: 1,
                    },
                    PortLeg {
                        port: port_y.clone(),
                        direction: AccessDirection::Write,
                        unit_bytes: unit,
                        multiplier: 1,
                    },
                ],
            },
            RoutePortIncidence {
                route: route_c.clone(),
                legs: vec![PortLeg {
                    port: port_y.clone(),
                    direction: AccessDirection::Bidirectional,
                    unit_bytes: unit,
                    multiplier: 1,
                }],
            },
        ];

        // Observe {A, B} at 1 MB each: A finishes early (10 us), B drains at 20 us.
        let obs_a_first = JointProgressObservation {
            participants: vec![
                ParticipantProgress {
                    route: route_a.clone(),
                    bytes: 1_000_000,
                    start_us: Measured::from_probe(Microseconds(0.0), None, [0u8; 32]),
                    visibility_release_us: Measured::from_probe(Microseconds(10.0), None, [0u8; 32]),
                    drain_complete_us: Measured::from_probe(Microseconds(10.0), None, [0u8; 32]),
                },
                ParticipantProgress {
                    route: route_b.clone(),
                    bytes: 1_000_000,
                    start_us: Measured::from_probe(Microseconds(0.0), None, [0u8; 32]),
                    visibility_release_us: Measured::from_probe(Microseconds(20.0), None, [0u8; 32]),
                    drain_complete_us: Measured::from_probe(Microseconds(20.0), None, [0u8; 32]),
                },
            ],
            active_ports: BTreeSet::from([port_x, port_y]),
            initial_residency: ResidencyScope::ColdDram,
        };

        let model = InterconnectContentionProbe::build_port_service_model(
            caps,
            incidences,
            vec![obs_a_first],
        )
        .unwrap();
        (model, route_a, route_b, route_c)
    }

    #[test]
    fn disjoint_routes_pay_zero_cross_contention_and_release_order_changes_suffix_makespan() {
        let (model, route_a, route_b, route_c) = sample_non_transitive_model();
        let zero_load = DeviceServiceLoad::default();

        // 1. Disjoint {A, C} with 0-us suffix: each finishes in 10 us (NOT 20 us!).
        let ac = evaluate_port_contention_suffix_bound(
            &model,
            &[
                (route_a.clone(), 1_000_000, 0.0, zero_load),
                (route_c.clone(), 1_000_000, 0.0, zero_load),
            ],
        )
        .unwrap();
        assert!((ac.min_makespan_us() - 10.0).abs() < 1e-6);
        assert!((ac.max_makespan_us() - 10.0).abs() < 1e-6);
        assert!(ac.all_arbitration_observed);

        // 2. Observed {A, B} where A releases at 10 us and B releases at 20 us:
        //    - Heavy 30 us suffix on A -> makespan = max(20, 10 + 30) = 40 us.
        //    - Heavy 30 us suffix on B -> makespan = max(20, 20 + 30) = 50 us!
        //    Identical aggregate drain (20 us), strictly different downstream makespan!
        let heavy_on_a = evaluate_port_contention_suffix_bound(
            &model,
            &[
                (route_a.clone(), 1_000_000, 30.0, zero_load),
                (route_b.clone(), 1_000_000, 0.0, zero_load),
            ],
        )
        .unwrap();
        let heavy_on_b = evaluate_port_contention_suffix_bound(
            &model,
            &[
                (route_a.clone(), 1_000_000, 0.0, zero_load),
                (route_b.clone(), 1_000_000, 30.0, zero_load),
            ],
        )
        .unwrap();
        assert!((heavy_on_a.min_makespan_us() - 40.0).abs() < 1e-6);
        assert!((heavy_on_b.min_makespan_us() - 50.0).abs() < 1e-6);
        assert!(heavy_on_b.min_makespan_us() > heavy_on_a.min_makespan_us());

        // 3. Unobserved 3-way {A, B, C} with heavy suffix on C retains [40, 50] uncertainty.
        let abc = evaluate_port_contention_suffix_bound(
            &model,
            &[
                (route_a, 1_000_000, 0.0, zero_load),
                (route_b, 1_000_000, 0.0, zero_load),
                (route_c, 1_000_000, 30.0, zero_load),
            ],
        )
        .unwrap();
        assert!(!abc.all_arbitration_observed);
        assert!((abc.min_makespan_us() - 40.0).abs() < 1e-6);
        assert!((abc.max_makespan_us() - 50.0).abs() < 1e-6);

        // 4. Sufficient state dominance never collapses distinct port loads or unobserved intervals.
        let state_ac = PortIncidenceSufficientState::from_concurrent_eval(&model, &ac.port_eval).unwrap();
        let state_ab = PortIncidenceSufficientState::from_concurrent_eval(&model, &heavy_on_a.port_eval).unwrap();
        assert!(state_ac.dominates(&state_ac));
        assert!(!state_ac.dominates(&state_ab));
        assert!(!state_ab.dominates(&state_ac));
    }
}
