//! Outward-rounded `f64` interval backward `D[i, j]` max-plus difference-bound
//! dominance engine with exact 2D `(head, tail)` Jackson cut soundness.
//!
//! Computes at each reachable order-ideal cut `c` in `ideals::Cuts`:
//! - `D_c.wall[i, j] >= sup_S (f_i^wall(S) - f_j^wall(S))`
//! - `D_c.span[i, j] >= sup_S (f_i^span(S) - f_j^span(S))`
//! - `D_c.max_suffix_service[s] >= sup_S W_{S,s}` across all 16 linear service axes
//!   (12 base additive services + 4 lifted `serialize_workgroup` axes).
//!
//! # Exact 2D Jackson Soundness Guarantee (Astra `m4de3p` protection)
//!
//! Marginals (`head`-only, `tail`-only, or total load) MUST NEVER hide a 2D
//! `(head, tail)` Jackson service axis: unit jobs at `(0,0),(2,2)` vs
//! `(0,2),(2,0)` have identical head marginals, identical tail marginals, and
//! identical totals, yet makespan `5` vs `3`.
//!
//! A service axis `s` is certified hidden for prefix `A` vs `B` at cut `c`
//! **if and only if** the worst-case 2D Jackson cut in `A · S` on axis `s`
//! (internal-tail cut, every live-output crossing cut, and suffix-only cut if
//! any live output of `A` is later than `B`) is strictly bounded above by
//! `B_lo[j] + f_j^wall(S)` via outward-rounded `D_c.wall`. Every non-hidden
//! service axis is verified by exact `PrefixServiceProfile::prefix_covered_by`
//! (`orthant_2d_covered_by`).

use std::collections::BTreeSet;

use crate::planner::makespan::{
    compute_head_tail_schedule, PrefixJacksonState, PrefixServiceEvent, PrefixServiceProfile,
};
use crate::planner::{
    DagCriticalPathCost, DagPlanCandidate, DeviceServiceLoad, LaunchPrices, MaterializationScope,
    TransferBytes,
};
use crate::planning::partition::{
    AlternativeId, DagIndex, LegalRegionInfo, LiveProducer, PrefixSearchState, RegionPrice,
};
use crate::planning::providers::SlotArena;

use super::{
    lifted_service_components, mask_hidden_service_axes, BASE_SERVICE_COUNT, LIFTED_SERVICE_COUNT,
};

// ---------------------------------------------------------------------------
// Outward-Rounded Binary64 Interval Arithmetic
// ---------------------------------------------------------------------------

/// Certified upper bound on exact real `a + b` in IEEE 754 binary64 using
/// Knuth's error-free `TwoSum` transformation: exact sums suffer zero spurious
/// `+1 ULP` drift, while any rounded-down sum steps to `next_up()`, defeating
/// binary64 reassociation hazards (`1 + 2^-52` trap).
#[inline]
pub fn add_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == 0.0 {
        return b;
    }
    if b == 0.0 {
        return a;
    }
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    if !err.is_finite() || err > 0.0 {
        s.next_up()
    } else {
        s
    }
}

/// Certified lower bound on exact real `a + b` in IEEE 754 binary64 using
/// Knuth's error-free `TwoSum` transformation.
#[inline]
pub fn add_down(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NEG_INFINITY;
    }
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == 0.0 {
        return b;
    }
    if b == 0.0 {
        return a;
    }
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    if !err.is_finite() || err < 0.0 {
        s.next_down()
    } else {
        s
    }
}

/// Certified upper bound on exact real `a - b` in IEEE 754 binary64.
/// Never subtracts `-inf` from `-inf` (caller must guard vacuous rows).
#[inline]
pub fn sub_up(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::INFINITY;
    }
    if a == f64::INFINITY || b == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY || b == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    if b == 0.0 {
        return a;
    }
    if a == b {
        return 0.0;
    }
    add_up(a, -b)
}

// ---------------------------------------------------------------------------
// Sparse Interval Transition Matrices & Difference-Bound Tables
// ---------------------------------------------------------------------------

/// One finite interval arc `col -> row` in a sparse max-plus transition matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalEntry {
    pub col: u16,
    pub lo: f64,
    pub hi: f64,
}

/// Sparse interval max-plus transition matrix `M_a` mapping `in_dim -> out_dim`.
///
/// For each output coordinate `k`, `rows[k]` lists all finite incoming arcs
/// `(i, lo, hi)` such that `x'[k] >= max_i (lo + x[i])` and
/// `x'[k] <= max_i (hi + x[i])`.
#[derive(Clone, Debug)]
pub struct SparseIntervalMatrix {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rows: Vec<Vec<IntervalEntry>>,
}

impl SparseIntervalMatrix {
    pub fn new(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            rows: vec![Vec::new(); out_dim],
        }
    }

    /// Insert or widen arc `col -> row` with interval `[lo, hi]`.
    pub fn push_or_widen(&mut self, row: usize, col: usize, lo: f64, hi: f64) {
        debug_assert!(row < self.out_dim && col < self.in_dim);
        let col_u16 = u16::try_from(col).expect("cut coordinate index fits u16");
        if let Some(existing) = self.rows[row].iter_mut().find(|e| e.col == col_u16) {
            existing.lo = existing.lo.min(lo);
            existing.hi = existing.hi.max(hi);
        } else {
            self.rows[row].push(IntervalEntry {
                col: col_u16,
                lo,
                hi,
            });
        }
    }

    /// Build outgoing adjacency list `cols[i] = Vec<(row k, lo, hi)>`.
    fn by_col(&self) -> Vec<Vec<(usize, f64, f64)>> {
        let mut cols = vec![Vec::new(); self.in_dim];
        for (row, entries) in self.rows.iter().enumerate() {
            for e in entries {
                cols[e.col as usize].push((row, e.lo, e.hi));
            }
        }
        cols
    }
}

/// Comparison discipline for [`BackwardBounds::dominates_state`].
///
/// Enforces M3b common-world soundness by construction: `Point` rejects any
/// varying-rate prefix, while `WorldSeparated` compares certified global
/// `sup_ω A(ω)` against `inf_ω B(ω)` with strict `<` (never endpoint-by-endpoint
/// comparison and never pruning at rounded equality).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DominanceMode {
    /// Exact fixed-rate point pricing (`!varies` required on both prefixes).
    /// When `require_strict` is true (e.g. calibrated all-minima / runner-up
    /// witness preservation), rounded equality never certifies dominance.
    Point { require_strict: bool },
    /// Global world-separated envelope bounds (`upper_a = sup_ω A(ω)`,
    /// `lower_b = inf_ω B(ω)`), always enforcing strict `<`.
    WorldSeparated,
}

impl DominanceMode {
    #[inline]
    pub const fn requires_strict(self) -> bool {
        match self {
            Self::Point { require_strict } => require_strict,
            Self::WorldSeparated => true,
        }
    }
}

/// Per-cut backward difference-bound matrix `D_c[i, j]` for both `wall` and `span`.
#[derive(Clone, Debug)]
pub struct CutDifferenceBounds {
    pub dim: usize,
    /// Sorted operator positions in ideal `I(c)` that have at least one
    /// wire or precedence consumer outside `I(c)`.
    pub live_positions: Vec<usize>,
    /// Flat `dim * dim` upper-bound table `wall[i * dim + j] >= sup_S (f_i^wall(S) - f_j^wall(S))`.
    pub wall: Vec<f64>,
    pub wall_active: Vec<bool>,
    /// Flat `dim * dim` upper-bound table `span[i * dim + j] >= sup_S (f_i^span(S) - f_j^span(S))`.
    pub span: Vec<f64>,
    pub span_active: Vec<bool>,
    /// Certified upper bound on total remaining service load on each of the 16
    /// lifted service axes across any suffix from cut `c` to terminal `n`.
    pub max_suffix_service: [f64; LIFTED_SERVICE_COUNT],
    /// Whether any suffix from cut `c` can activate `serialize_workgroup`.
    pub suffix_can_serialize_workgroup: bool,
    /// Whether any suffix edge from cut `c` involves non-linear concave
    /// multi-wire grouping or unmodeled alternative-specific wire coupling.
    /// When `true`, `D[i, j]` falls back to full continuation comparison.
    pub suffix_has_nonlinear_interaction: bool,
    /// Per lifted service axis: whether EVERY reachable suffix from cut `c` is a
    /// strict single-chain serial sequence where every step retires the sole live
    /// predecessor and satisfies `load_s <= min_causal_duration` (proving every
    /// suffix-only 2D cut fits inside `span` and every crossing cut fits inside
    /// `prefix_crossing_bound_s(lp0) + tail_0(S)` without double-counting suffix load).
    pub suffix_serial_bounded: [bool; LIFTED_SERVICE_COUNT],
    /// Whether cut `c` can reach terminal cut `n`.
    pub reaches_terminal: bool,
}

impl CutDifferenceBounds {
    pub fn uninitialized(dim: usize, live_positions: Vec<usize>) -> Self {
        Self {
            dim,
            live_positions,
            wall: vec![f64::NEG_INFINITY; dim * dim],
            wall_active: vec![false; dim],
            span: vec![f64::NEG_INFINITY; dim * dim],
            span_active: vec![false; dim],
            max_suffix_service: [0.0; LIFTED_SERVICE_COUNT],
            suffix_can_serialize_workgroup: false,
            suffix_has_nonlinear_interaction: false,
            suffix_serial_bounded: [true; LIFTED_SERVICE_COUNT],
            reaches_terminal: false,
        }
    }

    /// Initialize terminal cut `c = n` (`wall` active on `{0, 1, 2, 3..3+S}`,
    /// `span` active on `{0, 1}`).
    pub fn terminal(dim: usize, service_count: usize) -> Self {
        let mut wall = vec![f64::NEG_INFINITY; dim * dim];
        let mut wall_active = vec![false; dim];
        let wall_end = (3 + service_count).min(dim);
        for i in 0..wall_end {
            wall_active[i] = true;
            for j in 0..dim {
                wall[i * dim + j] = if j < wall_end { 0.0 } else { f64::INFINITY };
            }
        }
        let mut span = vec![f64::NEG_INFINITY; dim * dim];
        let mut span_active = vec![false; dim];
        let span_end = 2.min(dim);
        for i in 0..span_end {
            span_active[i] = true;
            for j in 0..dim {
                span[i * dim + j] = if j < span_end { 0.0 } else { f64::INFINITY };
            }
        }
        Self {
            dim,
            live_positions: Vec::new(),
            wall,
            wall_active,
            span,
            span_active,
            max_suffix_service: [0.0; LIFTED_SERVICE_COUNT],
            suffix_can_serialize_workgroup: false,
            suffix_has_nonlinear_interaction: false,
            suffix_serial_bounded: [true; LIFTED_SERVICE_COUNT],
            reaches_terminal: true,
        }
    }

    #[inline]
    pub fn wall_at(&self, i: usize, j: usize) -> f64 {
        self.wall[i * self.dim + j]
    }

    #[inline]
    pub fn span_at(&self, i: usize, j: usize) -> f64 {
        self.span[i * self.dim + j]
    }

    /// Pull back `child` across edge matrix `m_a` and fold into `self` via
    /// componentwise `max`.
    pub fn fold_backward_edge(
        &mut self,
        m_a: &SparseIntervalMatrix,
        child: &CutDifferenceBounds,
        edge_max_service: &[f64; LIFTED_SERVICE_COUNT],
        edge_serialize_workgroup: bool,
        edge_nonlinear_interaction: bool,
        edge_serial_bounded: &[bool; LIFTED_SERVICE_COUNT],
    ) {
        if !child.reaches_terminal {
            return;
        }
        self.reaches_terminal = true;
        self.suffix_can_serialize_workgroup |=
            edge_serialize_workgroup || child.suffix_can_serialize_workgroup;
        self.suffix_has_nonlinear_interaction |=
            edge_nonlinear_interaction || child.suffix_has_nonlinear_interaction;
        for s in 0..LIFTED_SERVICE_COUNT {
            self.suffix_serial_bounded[s] &=
                edge_serial_bounded[s] && child.suffix_serial_bounded[s];
            let cand = add_up(edge_max_service[s], child.max_suffix_service[s]);
            if cand > self.max_suffix_service[s] {
                self.max_suffix_service[s] = cand;
            }
        }

        let cols = m_a.by_col();
        Self::fold_table(
            self.dim,
            &mut self.wall,
            &mut self.wall_active,
            &cols,
            child.dim,
            &child.wall,
            &child.wall_active,
        );
        Self::fold_table(
            self.dim,
            &mut self.span,
            &mut self.span_active,
            &cols,
            child.dim,
            &child.span,
            &child.span_active,
        );
    }

    fn fold_table(
        in_dim: usize,
        dst: &mut [f64],
        dst_active: &mut [bool],
        cols: &[Vec<(usize, f64, f64)>],
        out_dim: usize,
        child: &[f64],
        child_active: &[bool],
    ) {
        for i in 0..in_dim {
            let out_i = &cols[i];
            // Check whether `i` reaches any non-vacuous coordinate `k` in `child`.
            let i_reaches_active = out_i.iter().any(|&(k, _, _)| child_active[k]);
            if !i_reaches_active {
                continue;
            }
            dst_active[i] = true;
            for j in 0..in_dim {
                let out_j = &cols[j];
                let mut outer_max = f64::NEG_INFINITY;
                for &(k, _, hi_ki) in out_i {
                    if !child_active[k] {
                        continue;
                    }
                    let mut inner_min = f64::INFINITY;
                    for &(l, lo_lj, _) in out_j {
                        let d_kl = child[k * out_dim + l];
                        if !child_active[l] || d_kl == f64::INFINITY {
                            continue;
                        }
                        let diff = sub_up(hi_ki, lo_lj);
                        let term = add_up(diff, d_kl);
                        if term < inner_min {
                            inner_min = term;
                        }
                    }
                    if inner_min > outer_max {
                        outer_max = inner_min;
                    }
                }
                let idx = i * in_dim + j;
                if outer_max > dst[idx] {
                    dst[idx] = outer_max;
                }
            }
            // Algebraic identity: `f_i(S) - f_i(S) == 0.0` identically for every suffix `S`.
            dst[i * in_dim + i] = 0.0;
        }
    }

    /// Check non-strict max-plus vector dominance:
    /// `forall i active, exists j: add_up(a_hi[i], D[i,j]) <= b_lo[j]`.
    #[inline]
    pub fn vector_dominates(
        dim: usize,
        table: &[f64],
        active: &[bool],
        a_hi: &[f64],
        b_lo: &[f64],
    ) -> bool {
        Self::vector_dominates_impl(dim, table, active, a_hi, b_lo, false)
    }

    /// Check strict max-plus vector dominance:
    /// `forall i active, exists j: add_up(a_hi[i], D[i,j]) < b_lo[j]`.
    /// Never certifies strict separation or discards runner-up witnesses at
    /// rounded equality.
    #[inline]
    pub fn vector_dominates_strict(
        dim: usize,
        table: &[f64],
        active: &[bool],
        a_hi: &[f64],
        b_lo: &[f64],
    ) -> bool {
        Self::vector_dominates_impl(dim, table, active, a_hi, b_lo, true)
    }

    #[inline]
    fn vector_dominates_impl(
        dim: usize,
        table: &[f64],
        active: &[bool],
        a_hi: &[f64],
        b_lo: &[f64],
        strict: bool,
    ) -> bool {
        debug_assert_eq!(a_hi.len(), dim);
        debug_assert_eq!(b_lo.len(), dim);
        for i in 0..dim {
            if !active[i] {
                continue;
            }
            let ai = a_hi[i];
            let row = &table[i * dim..(i + 1) * dim];
            let covered = (0..dim).any(|j| {
                let dij = row[j];
                if !dij.is_finite() {
                    return false;
                }
                let lhs = add_up(ai, dij);
                if strict {
                    lhs < b_lo[j]
                } else {
                    lhs <= b_lo[j]
                }
            });
            if !covered {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Per-Region Conservative Interval Envelope (Zero Cartesian Expansion)
// ---------------------------------------------------------------------------

/// Componentwise `[lo, hi]` interval summary over all admitted alternatives of
/// one region proposal, used to construct `SparseIntervalMatrix`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegionIntervalEnvelope {
    /// Internal longest-path duration `[min_lo, max_hi]` from region inputs to sinks (µs).
    pub(crate) span_lo: f64,
    pub(crate) span_hi: f64,
    /// Whether any alternative in this region has a serialized exchange.
    pub(crate) has_exchange: bool,
    /// Whether any alternative in this region has NO serialized exchange
    /// (needed to preserve comm row 2 pass-through on mixed envelopes).
    pub(crate) has_non_exchange: bool,
    pub(crate) exchange_lo: f64,
    pub(crate) exchange_hi: f64,
    /// Total internal service load `[min_lo, max_hi]` on all 16 lifted axes.
    pub(crate) service_lo: [f64; LIFTED_SERVICE_COUNT],
    pub(crate) service_hi: [f64; LIFTED_SERVICE_COUNT],
    /// Per lifted axis: whether EVERY admitted alternative in this region
    /// individually satisfies `alt.service_load[s] <= alt.span` (preserved
    /// across `union_with` even when alternatives have different spans).
    pub(crate) service_bounded_by_span: [bool; LIFTED_SERVICE_COUNT],
    /// Whether any alternative in this region activates `serialize_workgroup`.
    pub(crate) any_serialize_workgroup: bool,
    /// Whether any alternative has uncalibrated/missing service rates.
    pub(crate) any_unpriced: bool,
}

impl RegionIntervalEnvelope {
    pub(crate) fn empty() -> Self {
        Self {
            span_lo: f64::INFINITY,
            span_hi: 0.0,
            has_exchange: false,
            has_non_exchange: false,
            exchange_lo: f64::INFINITY,
            exchange_hi: 0.0,
            service_lo: [f64::INFINITY; LIFTED_SERVICE_COUNT],
            service_hi: [0.0; LIFTED_SERVICE_COUNT],
            service_bounded_by_span: [true; LIFTED_SERVICE_COUNT],
            any_serialize_workgroup: false,
            any_unpriced: false,
        }
    }

    pub(crate) fn unpriced_conservative() -> Self {
        Self {
            span_lo: 0.0,
            span_hi: f64::INFINITY,
            has_exchange: true,
            has_non_exchange: true,
            exchange_lo: 0.0,
            exchange_hi: f64::INFINITY,
            service_lo: [0.0; LIFTED_SERVICE_COUNT],
            service_hi: [f64::INFINITY; LIFTED_SERVICE_COUNT],
            service_bounded_by_span: [false; LIFTED_SERVICE_COUNT],
            any_serialize_workgroup: true,
            any_unpriced: true,
        }
    }

    pub(crate) fn union_with(&mut self, other: Self) {
        self.span_lo = self.span_lo.min(other.span_lo);
        self.span_hi = self.span_hi.max(other.span_hi);
        self.has_exchange |= other.has_exchange;
        self.has_non_exchange |= other.has_non_exchange;
        if other.has_exchange {
            self.exchange_lo = self.exchange_lo.min(other.exchange_lo);
            self.exchange_hi = self.exchange_hi.max(other.exchange_hi);
        }
        for s in 0..LIFTED_SERVICE_COUNT {
            self.service_lo[s] = self.service_lo[s].min(other.service_lo[s]);
            self.service_hi[s] = self.service_hi[s].max(other.service_hi[s]);
            self.service_bounded_by_span[s] &= other.service_bounded_by_span[s];
        }
        self.any_serialize_workgroup |= other.any_serialize_workgroup;
        self.any_unpriced |= other.any_unpriced;
    }

    pub(crate) fn finalize(&mut self) {
        if !self.span_lo.is_finite() {
            self.span_lo = 0.0;
        }
        if !self.has_exchange {
            self.exchange_lo = 0.0;
            self.exchange_hi = 0.0;
        } else if !self.exchange_lo.is_finite() {
            self.exchange_lo = 0.0;
        }
        for s in 0..LIFTED_SERVICE_COUNT {
            if !self.service_lo[s].is_finite() {
                self.service_lo[s] = 0.0;
            }
        }
    }

    /// Compute the exact outward-rounded interval envelope of a single `RegionPrice`.
    pub(crate) fn from_price(price: &RegionPrice, prices: &mut LaunchPrices<'_>) -> Self {
        let local_n = price.launches.len();
        if local_n == 0 {
            return Self::unpriced_conservative();
        }
        let mut launch_lo = Vec::with_capacity(local_n);
        let mut launch_hi = Vec::with_capacity(local_n);
        let mut total_lo = [0.0f64; LIFTED_SERVICE_COUNT];
        let mut total_hi = [0.0f64; LIFTED_SERVICE_COUNT];
        let mut any_serialize = false;
        let mut any_unpriced = false;

        for node in &price.launches {
            let Ok(cost) = prices.launch(node) else {
                return Self::unpriced_conservative();
            };
            if !cost.service_load.missing.is_empty() {
                any_unpriced = true;
            }
            any_serialize |= cost.service_load.serialize_workgroup;
            let (d_lo, d_hi, l_lo, l_hi) = if cost.service_load.varies {
                let single_dag = DagPlanCandidate {
                    id: String::new(),
                    nodes: vec![node.clone()],
                    edges: Vec::new(),
                    exchanges: Vec::new(),
                };
                if let Some([fast, slow]) = prices.endpoints(&single_dag) {
                    (
                        fast.critical_path_us,
                        slow.critical_path_us,
                        lifted_service_components(fast.service_load),
                        lifted_service_components(slow.service_load),
                    )
                } else {
                    return Self::unpriced_conservative();
                }
            } else if !cost.service_load.missing.is_empty() {
                (
                    0.0,
                    f64::INFINITY,
                    [0.0; LIFTED_SERVICE_COUNT],
                    [f64::INFINITY; LIFTED_SERVICE_COUNT],
                )
            } else {
                let comps = lifted_service_components(cost.service_load);
                (
                    cost.predicted_critical_path_us,
                    cost.predicted_critical_path_us,
                    comps,
                    comps,
                )
            };
            launch_lo.push(d_lo);
            launch_hi.push(d_hi);
            for s in 0..LIFTED_SERVICE_COUNT {
                total_lo[s] = add_down(total_lo[s], l_lo[s]);
                total_hi[s] = add_up(total_hi[s], l_hi[s]);
            }
        }

        // Compute internal DAG longest-path interval `[span_lo, span_hi]`.
        let mut adj: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); local_n];
        let mut indeg = vec![0usize; local_n];
        for e in &price.internal_edges {
            if e.from >= local_n || e.to >= local_n || e.from == e.to {
                return Self::unpriced_conservative();
            }
            let Some((delay_us, load)) = prices.transfer_work(e.traffic, e.scope) else {
                return Self::unpriced_conservative();
            };
            if !load.missing.is_empty() {
                any_unpriced = true;
            }
            any_serialize |= load.serialize_workgroup;
            let (e_lo, e_hi) = if !load.missing.is_empty() {
                for s in 0..LIFTED_SERVICE_COUNT {
                    total_hi[s] = f64::INFINITY;
                }
                (0.0, f64::INFINITY)
            } else {
                let comps = lifted_service_components(load);
                for s in 0..LIFTED_SERVICE_COUNT {
                    total_lo[s] = add_down(total_lo[s], comps[s]);
                    total_hi[s] = add_up(total_hi[s], comps[s]);
                }
                (delay_us, delay_us)
            };
            adj[e.from].push((e.to, e_lo, e_hi));
            indeg[e.to] += 1;
        }
        let mut queue: std::collections::VecDeque<usize> =
            (0..local_n).filter(|&i| indeg[i] == 0).collect();
        let mut fin_lo = vec![0.0f64; local_n];
        let mut fin_hi = vec![0.0f64; local_n];
        let mut start_lo = vec![0.0f64; local_n];
        let mut start_hi = vec![0.0f64; local_n];
        let mut visited = 0usize;
        while let Some(u) = queue.pop_front() {
            visited += 1;
            fin_lo[u] = add_down(start_lo[u], launch_lo[u]);
            fin_hi[u] = add_up(start_hi[u], launch_hi[u]);
            for &(v, e_lo, e_hi) in &adj[u] {
                start_lo[v] = start_lo[v].max(add_down(fin_lo[u], e_lo));
                start_hi[v] = start_hi[v].max(add_up(fin_hi[u], e_hi));
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    queue.push_back(v);
                }
            }
        }
        if visited != local_n {
            return Self::unpriced_conservative();
        }
        let span_lo = fin_lo.into_iter().fold(0.0f64, f64::max);
        let span_hi = fin_hi.into_iter().fold(0.0f64, f64::max);

        let (has_exchange, has_non_exchange, exchange_lo, exchange_hi) = match &price.exchange {
            Some(ex) => {
                let us = ex.estimated_us();
                if us.is_finite() && us >= 0.0 {
                    (true, false, us, us)
                } else {
                    return Self::unpriced_conservative();
                }
            }
            None => (false, true, 0.0, 0.0),
        };

        let mut service_bounded_by_span = [false; LIFTED_SERVICE_COUNT];
        if !any_unpriced && span_lo.is_finite() {
            for s in 0..LIFTED_SERVICE_COUNT {
                service_bounded_by_span[s] = total_hi[s].is_finite() && total_hi[s] <= span_lo;
            }
        }

        Self {
            span_lo,
            span_hi,
            has_exchange,
            has_non_exchange,
            exchange_lo,
            exchange_hi,
            service_lo: total_lo,
            service_hi: total_hi,
            service_bounded_by_span,
            any_serialize_workgroup: any_serialize,
            any_unpriced,
        }
    }
}

// ---------------------------------------------------------------------------
// Whole-Graph Backward Difference Bounds
// ---------------------------------------------------------------------------

/// Backward `D[i, j]` max-plus difference-bound tables across all reachable cuts
/// of an `ideals::Cuts` graph.
#[derive(Clone, Debug)]
pub struct BackwardBounds {
    /// Active lifted service axes tracked in coordinates `3 .. 3 + active_services.len()`.
    pub active_services: Vec<usize>,
    /// Per-cut difference bounds indexed by cut ID in `ideals::Cuts`.
    pub cuts: Vec<CutDifferenceBounds>,
    /// Global flag: whether any edge in the graph can activate `serialize_workgroup`.
    pub any_serialize_workgroup: bool,
}

impl BackwardBounds {
    /// Build sound outward-rounded backward `D[i, j]` tables over `graph`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        n: usize,
        dag_index: &DagIndex<'_>,
        graph: super::CutGraphView<'_>,
        proposals: &[(LegalRegionInfo, std::ops::Range<usize>)],
        arena: &SlotArena<AlternativeId, RegionPrice>,
        prices: &mut LaunchPrices<'_>,
    ) -> Self {
        let num_cuts = graph.incoming.len();

        // 1. Reconstruct the exact set of operator positions in each cut ideal `I(c)`.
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

        // 2. Compute canonical `live_positions[c]`: positions in `I(c)` with at
        //    least one wire consumer or precedence dependent in `V \ I(c)`.
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (consumer, deps) in dag_index.deps.iter().enumerate() {
            for &pred in deps {
                dependents[pred].push(consumer);
            }
        }
        for w in dag_index.wires.values() {
            for &(cpos, _) in &w.consumer_positions {
                dependents[w.producer_pos].push(cpos);
            }
        }
        for list in &mut dependents {
            list.sort_unstable();
            list.dedup();
        }

        let mut live_positions: Vec<Vec<usize>> = vec![Vec::new(); num_cuts];
        for c in 0..num_cuts {
            if !ideal_known[c] {
                continue;
            }
            for &p in &ideal_sets[c] {
                if dependents[p].iter().any(|dep| !ideal_sets[c].contains(dep)) {
                    live_positions[c].push(p);
                }
            }
        }

        // 3. Compute per-region conservative interval envelopes (zero Cartesian expansion).
        let mut region_envelopes: Vec<RegionIntervalEnvelope> =
            Vec::with_capacity(proposals.len());
        let mut active_service_mask = [false; LIFTED_SERVICE_COUNT];
        let mut any_serialize = false;
        for (_, ids) in proposals {
            let mut env = RegionIntervalEnvelope::empty();
            for i in ids.clone() {
                env.union_with(RegionIntervalEnvelope::from_price(
                    arena.get(AlternativeId(i)),
                    prices,
                ));
            }
            env.finalize();
            any_serialize |= env.any_serialize_workgroup;
            for s in 0..LIFTED_SERVICE_COUNT {
                if env.service_hi[s] > 0.0 || !env.service_hi[s].is_finite() {
                    active_service_mask[s] = true;
                }
            }
            region_envelopes.push(env);
        }

        // Include cross-region wire transfer services in active mask.
        // Note: when a wire has fan-out > 1 (`multi`), a second consumer pays
        // read-only service load (`1 * bytes`) while causal delay waits on
        // `traffic + prerequisite = 2 * bytes`. Multi-wire concave grouping
        // across wires entering the same region is verified per cut edge below.
        let mut wire_transfer_bounds: std::collections::BTreeMap<
            crate::planning::region_compose::RegionValueId,
            (f64, f64, [f64; LIFTED_SERVICE_COUNT], [f64; LIFTED_SERVICE_COUNT], bool, bool),
        > = std::collections::BTreeMap::new();
        for (&vid, w) in &dag_index.wires {
            let bytes = w.producer_port.byte_size;
            if bytes == 0 {
                wire_transfer_bounds.insert(
                    vid,
                    (0.0, 0.0, [0.0; LIFTED_SERVICE_COUNT], [0.0; LIFTED_SERVICE_COUNT], false, false),
                );
                continue;
            }
            let scope = MaterializationScope::Wire {
                distinct_bytes: bytes,
            };
            let multi = w.consumer_positions.len() > 1;
            let mut d_lo = f64::INFINITY;
            let mut d_hi = 0.0f64;
            let mut l_lo = [f64::INFINITY; LIFTED_SERVICE_COUNT];
            let mut l_hi = [0.0f64; LIFTED_SERVICE_COUNT];
            let mut w_ser = false;
            let mut w_nonlinear = false;
            let mults: &[u64] = if multi { &[1, 2] } else { &[2] };
            for &mult in mults {
                let Some(total) = bytes.checked_mul(mult) else {
                    d_lo = 0.0;
                    d_hi = f64::INFINITY;
                    l_lo = [0.0; LIFTED_SERVICE_COUNT];
                    l_hi = [f64::INFINITY; LIFTED_SERVICE_COUNT];
                    w_ser = true;
                    w_nonlinear = true;
                    break;
                };
                if let Some((us, load)) =
                    prices.transfer_work(TransferBytes { global: total, l2: 0 }, scope)
                {
                    w_ser |= load.serialize_workgroup;
                    if !load.missing.is_empty() || load.varies {
                        d_lo = 0.0;
                        d_hi = f64::INFINITY;
                        l_lo = [0.0; LIFTED_SERVICE_COUNT];
                        l_hi = [f64::INFINITY; LIFTED_SERVICE_COUNT];
                        w_nonlinear = true;
                    } else {
                        // Causal delay is always `transfer_work(2 * bytes)` (write + read
                        // prerequisite); read-only `1 * bytes` applies to service load only.
                        if mult == 2 {
                            d_lo = d_lo.min(us);
                            d_hi = d_hi.max(us);
                        }
                        let comps = lifted_service_components(load);
                        for s in 0..LIFTED_SERVICE_COUNT {
                            l_lo[s] = l_lo[s].min(comps[s]);
                            l_hi[s] = l_hi[s].max(comps[s]);
                            if comps[s] > 0.0 {
                                active_service_mask[s] = true;
                            }
                        }
                    }
                } else {
                    d_lo = 0.0;
                    d_hi = f64::INFINITY;
                    l_lo = [0.0; LIFTED_SERVICE_COUNT];
                    l_hi = [f64::INFINITY; LIFTED_SERVICE_COUNT];
                    w_ser = true;
                    w_nonlinear = true;
                    break;
                }
            }
            if !d_lo.is_finite() {
                d_lo = 0.0;
            }
            for s in 0..LIFTED_SERVICE_COUNT {
                if !l_lo[s].is_finite() {
                    l_lo[s] = 0.0;
                }
            }
            any_serialize |= w_ser;
            wire_transfer_bounds.insert(vid, (d_lo, d_hi, l_lo, l_hi, w_ser, w_nonlinear));
        }

        if !any_serialize {
            for flag in &mut active_service_mask[BASE_SERVICE_COUNT..LIFTED_SERVICE_COUNT] {
                *flag = false;
            }
        }
        let active_services: Vec<usize> = active_service_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &on)| on.then_some(idx))
            .collect();
        let svc_count = active_services.len();

        // 4. Build outgoing edge list per cut and run reverse-topological DP.
        let mut outgoing: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_cuts];
        for &dest in graph.order {
            for &(src, ridx) in &graph.incoming[dest] {
                outgoing[src].push((dest, ridx));
            }
        }

        let mut cuts: Vec<CutDifferenceBounds> = (0..num_cuts)
            .map(|c| {
                let dim = 3 + svc_count + live_positions[c].len();
                if c == n {
                    CutDifferenceBounds::terminal(dim, svc_count)
                } else {
                    CutDifferenceBounds::uninitialized(dim, live_positions[c].clone())
                }
            })
            .collect();

        // Traverse cuts in reverse topological order, finishing at cut 0.
        let rev_cuts = graph
            .order
            .iter()
            .rev()
            .copied()
            .filter(|&c| c != n)
            .chain(std::iter::once(0));

        for src in rev_cuts {
            if outgoing[src].is_empty() || !ideal_known[src] {
                continue;
            }
            let src_live = &live_positions[src];
            let in_dim = 3 + svc_count + src_live.len();
            let mut src_bounds = CutDifferenceBounds::uninitialized(in_dim, src_live.clone());

            for &(dest, ridx) in &outgoing[src] {
                if !cuts[dest].reaches_terminal {
                    continue;
                }
                let env = region_envelopes[ridx];
                let positions = &proposals[ridx].0.positions;
                let dest_live = &live_positions[dest];
                let out_dim = 3 + svc_count + dest_live.len();

                let mut m_a = SparseIntervalMatrix::new(in_dim, out_dim);

                // Row 0: constant zero passes through.
                m_a.push_or_widen(0, 0, 0.0, 0.0);
                // Row 1: prefix_span passes through with weight 0.
                m_a.push_or_widen(1, 1, 0.0, 0.0);

                // Determine cross-region inputs feeding `positions` from `ideal_sets[src]`.
                let mut input_arcs: Vec<(usize, f64, f64)> = Vec::new();
                input_arcs.push((0, 0.0, 0.0));

                let mut edge_svc_lo = env.service_lo;
                let mut edge_svc_hi = env.service_hi;
                let mut edge_ser = env.any_serialize_workgroup;
                let mut edge_nonlinear = false;

                // Wire transfers from `src` into `positions`.
                let mut seen_wires = BTreeSet::new();
                let mut consumed_wire_bytes: Vec<(usize, u64, bool)> = Vec::new();
                let mut indiv_delay_sum = 0.0f64;
                let mut indiv_svc_sum = [0.0f64; LIFTED_SERVICE_COUNT];
                for (&vid, w) in &dag_index.wires {
                    if !ideal_sets[src].contains(&w.producer_pos) {
                        continue;
                    }
                    let consumed_here = w
                        .consumer_positions
                        .iter()
                        .any(|&(cpos, _)| positions.binary_search(&cpos).is_ok());
                    if !consumed_here || !seen_wires.insert(vid) {
                        continue;
                    }
                    if let Ok(lp_idx) = src_live.binary_search(&w.producer_pos) {
                        let (d_lo, d_hi, l_lo, l_hi, w_ser, w_nl) = wire_transfer_bounds[&vid];
                        edge_ser |= w_ser;
                        edge_nonlinear |= w_nl;
                        input_arcs.push((3 + svc_count + lp_idx, d_lo, d_hi));
                        for s in 0..LIFTED_SERVICE_COUNT {
                            edge_svc_lo[s] = add_down(edge_svc_lo[s], l_lo[s]);
                            edge_svc_hi[s] = add_up(edge_svc_hi[s], l_hi[s]);
                            indiv_svc_sum[s] += l_hi[s];
                        }
                        indiv_delay_sum += d_hi;
                        if w.producer_port.byte_size > 0 {
                            consumed_wire_bytes.push((
                                lp_idx,
                                w.producer_port.byte_size,
                                w.consumer_positions.len() > 1,
                            ));
                        }
                    }
                }
                // Detect concave/non-linear multi-wire grouping across wires
                // entering `positions`: `build_prefix_dag` merges all wires from
                // the same producer region into one `Wire { distinct_bytes: sum }`
                // edge, so independent per-wire sums are ONLY sound when the
                // transfer curve is strictly additive across those wires.
                if consumed_wire_bytes.len() >= 2 {
                    let any_multi = consumed_wire_bytes.iter().any(|&(_, _, m)| m);
                    let total_bytes: Option<u64> = consumed_wire_bytes
                        .iter()
                        .try_fold(0u64, |acc, &(_, b, _)| acc.checked_add(b));
                    let grouped_linear = if any_multi {
                        false
                    } else if let Some(tot) = total_bytes.and_then(|t| t.checked_mul(2)) {
                        let scope = MaterializationScope::Wire {
                            distinct_bytes: total_bytes.unwrap_or(0),
                        };
                        match prices.transfer_work(TransferBytes { global: tot, l2: 0 }, scope) {
                            Some((g_us, g_load))
                                if g_load.missing.is_empty() && !g_load.varies =>
                            {
                                edge_ser |= g_load.serialize_workgroup;
                                let g_comps = lifted_service_components(g_load);
                                let tol = 1e-12 * (1.0 + indiv_delay_sum.abs());
                                let delay_additive = (g_us - indiv_delay_sum).abs() <= tol;
                                let svc_additive = (0..LIFTED_SERVICE_COUNT).all(|s| {
                                    let s_tol = 1e-12 * (1.0 + indiv_svc_sum[s].abs());
                                    (g_comps[s] - indiv_svc_sum[s]).abs() <= s_tol
                                });
                                delay_additive && svc_additive
                            }
                            _ => false,
                        }
                    } else {
                        false
                    };
                    if !grouped_linear {
                        edge_nonlinear = true;
                        edge_svc_lo = [0.0; LIFTED_SERVICE_COUNT];
                        edge_svc_hi = [f64::INFINITY; LIFTED_SERVICE_COUNT];
                    }
                }
                // Pure precedence dependencies from `src` into `positions`.
                for &p in positions {
                    for &pred in &dag_index.deps[p] {
                        if ideal_sets[src].contains(&pred) {
                            if let Ok(lp_idx) = src_live.binary_search(&pred) {
                                input_arcs.push((3 + svc_count + lp_idx, 0.0, 0.0));
                            }
                        }
                    }
                }

                // Region sink interval from each input arc.
                let mut sink_arcs: Vec<(usize, f64, f64)> = Vec::with_capacity(input_arcs.len());
                for &(col, d_lo, d_hi) in &input_arcs {
                    sink_arcs.push((
                        col,
                        add_down(d_lo, env.span_lo),
                        add_up(d_hi, env.span_hi),
                    ));
                }

                // Publication arcs (with optional serialized exchange on comm row 2).
                // On a mixed exchange / non-exchange envelope (`has_exchange && has_non_exchange`),
                // preserve comm row 2 pass-through `(2, 2, 0.0, exchange_hi)` and mark arcs
                // absent in the non-exchange branch with `lo = NEG_INFINITY` so an absent
                // coordinate never produces a bogus finite difference bound.
                let pub_arcs: Vec<(usize, f64, f64)> = if env.has_exchange && !env.has_non_exchange {
                    let mut arcs = Vec::with_capacity(sink_arcs.len() + 1);
                    arcs.push((2, env.exchange_lo, env.exchange_hi));
                    for &(col, s_lo, s_hi) in &sink_arcs {
                        arcs.push((
                            col,
                            add_down(s_lo, env.exchange_lo),
                            add_up(s_hi, env.exchange_hi),
                        ));
                    }
                    for &(col, p_lo, p_hi) in &arcs {
                        m_a.push_or_widen(2, col, p_lo, p_hi);
                    }
                    arcs
                } else if env.has_exchange && env.has_non_exchange {
                    // Mixed region envelope: union of exchange and non-exchange alternatives.
                    m_a.push_or_widen(2, 2, 0.0, env.exchange_hi);
                    let mut arcs = Vec::with_capacity(sink_arcs.len() + 1);
                    // Col 2 feeds publication only in the exchange branch (`lo = -inf` in union).
                    arcs.push((2, f64::NEG_INFINITY, env.exchange_hi));
                    for &(col, s_lo, s_hi) in &sink_arcs {
                        let ex_hi = add_up(s_hi, env.exchange_hi);
                        // Col -> comm row 2 exists only in the exchange branch (`lo = -inf`).
                        m_a.push_or_widen(2, col, f64::NEG_INFINITY, ex_hi);
                        // Col -> publication exists in both branches (`s_lo` in non-exchange, `s_hi + ex_hi` in exchange).
                        arcs.push((col, s_lo, ex_hi));
                    }
                    arcs
                } else {
                    m_a.push_or_widen(2, 2, 0.0, 0.0);
                    sink_arcs
                };

                // Update span row 1 with region publication.
                for &(col, p_lo, p_hi) in &pub_arcs {
                    m_a.push_or_widen(1, col, p_lo, p_hi);
                }

                // Additive service rows `3 .. 3 + svc_count`.
                for (slot, &svc_idx) in active_services.iter().enumerate() {
                    m_a.push_or_widen(3 + slot, 3 + slot, edge_svc_lo[svc_idx], edge_svc_hi[svc_idx]);
                }

                // Live producer rows `3 + svc_count .. out_dim`.
                for (out_lp, &pos) in dest_live.iter().enumerate() {
                    let row = 3 + svc_count + out_lp;
                    if let Ok(in_lp) = src_live.binary_search(&pos) {
                        m_a.push_or_widen(row, 3 + svc_count + in_lp, 0.0, 0.0);
                    } else {
                        for &(col, p_lo, p_hi) in &pub_arcs {
                            m_a.push_or_widen(row, col, p_lo, p_hi);
                        }
                    }
                }

                // Certify per-axis serial-boundedness for this edge:
                // 1. Strict single-chain handoff: `src_live` has exactly 1 producer,
                //    which causally feeds `positions` and retires (`dest_live` retains
                //    neither `src_live[0]` nor >1 live producer).
                // 2. Per-step service load on axis `s` is bounded by the step's own
                //    minimum causal duration (`env.service_hi[s] <= env.span_lo` and
                //    any incoming single wire satisfies `l_hi[s] <= d_lo`).
                let serial_handoff = !edge_nonlinear
                    && !env.any_unpriced
                    && src_live.len() == 1
                    && dest_live.len() <= 1
                    && dest_live.binary_search(&src_live[0]).is_err()
                    && input_arcs
                        .iter()
                        .any(|&(col, _, _)| col == 3 + svc_count)
                    && consumed_wire_bytes.len() <= 1;
                let mut edge_serial_bounded = [false; LIFTED_SERVICE_COUNT];
                if serial_handoff {
                    let wire_bounded = |s: usize| -> bool {
                        if seen_wires.is_empty() {
                            return true;
                        }
                        seen_wires.iter().all(|vid| {
                            let (d_lo, _, _, l_hi, _, w_nl) = wire_transfer_bounds[vid];
                            !w_nl && l_hi[s].is_finite() && d_lo.is_finite() && l_hi[s] <= d_lo
                        })
                    };
                    for s in 0..LIFTED_SERVICE_COUNT {
                        edge_serial_bounded[s] = env.service_bounded_by_span[s] && wire_bounded(s);
                    }
                }

                src_bounds.fold_backward_edge(
                    &m_a,
                    &cuts[dest],
                    &edge_svc_hi,
                    edge_ser,
                    edge_nonlinear,
                    &edge_serial_bounded,
                );
            }

            // When every reachable suffix from `src` is certified serial-bounded
            // on lifted axis `s` after the unique live producer `lp0`,
            // `f_s^wall(S) <= f_{lp0}^wall(S)` holds identically for every suffix `S`,
            // so `D_src.wall[3 + slot, live_base] <= 0.0` with zero interval drift.
            if src_bounds.reaches_terminal && src_live.len() == 1 {
                let lp0_col = 3 + svc_count;
                if src_bounds.wall_active[lp0_col] {
                    for (slot, &svc_idx) in active_services.iter().enumerate() {
                        let row = 3 + slot;
                        if src_bounds.suffix_serial_bounded[svc_idx] && src_bounds.wall_active[row]
                        {
                            let idx = row * in_dim + lp0_col;
                            src_bounds.wall[idx] = src_bounds.wall[idx].min(0.0);
                        }
                    }
                }
            }

            cuts[src] = src_bounds;
        }

        Self {
            active_services,
            cuts,
            any_serialize_workgroup: any_serialize,
        }
    }

    /// Sound dominance check at cut `cut` combining backward `D_c[i, j]`
    /// max-plus difference bounds with exact 2D `(head, tail)` Jackson
    /// `PrefixServiceProfile::orthant_2d_covered_by` on every non-hidden service axis.
    ///
    /// Guarantees ZERO false eliminations on:
    /// - Astra `m4de3p` 2D Jackson `(0,0),(2,2)` vs `(0,2),(2,0)`,
    /// - binary64 `1 + 2^-52` reassociation traps,
    /// - `serialize_workgroup` lifted shared axes,
    /// - crossing cuts where a live producer of `a` finishes after `b`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dominates_state(
        &self,
        cut: usize,
        a: &PrefixSearchState<'_>,
        b: &PrefixSearchState<'_>,
        upper_a: &DagCriticalPathCost,
        lower_b: &DagCriticalPathCost,
        mode: DominanceMode,
        prices: &LaunchPrices<'_>,
    ) -> bool {
        let Some(bounds) = self.cuts.get(cut) else {
            return false;
        };
        if !bounds.reaches_terminal || bounds.suffix_has_nonlinear_interaction {
            return false;
        }
        // Complete UnifiedCutInterface guard: never declare dominance unless
        // coupling (opening, peak_staging_bytes, terminal setup_us),
        // PortIncidenceSufficientState / ResponseRegimeState, loaded_revisions,
        // shape_predicate, exchange order, and live producer interfaces match.
        if a.queries.coupling != b.queries.coupling
            || !a
                .queries
                .response_regime
                .compatible_for_dominance(&b.queries.response_regime)
            || !a.queries.loaded_revisions_compatible(&b.queries)
            || !a.queries.shape_predicate.same_class(&b.queries.shape_predicate)
            || a.dag.exchanges != b.dag.exchanges
            || a.live_producers.len() != b.live_producers.len()
            || a.live_producers
                .iter()
                .zip(&b.live_producers)
                .any(|(x, y)| x.interface != y.interface)
        {
            return false;
        }
        // Only apply on priced Jackson states with full DAG topology intact.
        if !matches!(upper_a.jackson, PrefixJacksonState::Priced(_))
            || !matches!(lower_b.jackson, PrefixJacksonState::Priced(_))
            || a.dag.nodes.is_empty()
            || b.dag.nodes.is_empty()
        {
            return false;
        }
        // In Point mode, reject any varying-rate prefix (prevents M3b interior
        // crossing bugs such as `3 + x` vs `max(5, 2x)` at `x = 2.5`).
        if matches!(mode, DominanceMode::Point { .. })
            && (a.cost.service_load.varies
                || b.cost.service_load.varies
                || upper_a.service_load.varies
                || lower_b.service_load.varies)
        {
            return false;
        }
        let tie_breakers_ok = a.materialized_bytes <= b.materialized_bytes
            && a.total_launch_count <= b.total_launch_count
            && upper_a.total_work_us <= lower_b.total_work_us;
        if upper_a.service_load.missing != lower_b.service_load.missing
            || !upper_a.service_load.missing.is_empty()
            || upper_a.service_load.extrapolated_working_set
                != lower_b.service_load.extrapolated_working_set
            || (upper_a.service_load.serialize_workgroup && !lower_b.service_load.serialize_workgroup)
        {
            return false;
        }

        // Build prefix coordinate vectors `a_hi` (upper bound) and `b_lo` (lower bound).
        let Some((a_hi, a_pos_to_lp)) = self.extract_coords(bounds, a, upper_a, true) else {
            return false;
        };
        let Some((b_lo, b_pos_to_lp)) = self.extract_coords(bounds, b, lower_b, false) else {
            return false;
        };
        if a_pos_to_lp != b_pos_to_lp {
            return false;
        }

        let strict = mode.requires_strict();

        // 1. Span dominance via `D_c.span`.
        if !CutDifferenceBounds::vector_dominates_impl(
            bounds.dim,
            &bounds.span,
            &bounds.span_active,
            &a_hi,
            &b_lo,
            strict,
        ) {
            return false;
        }

        // 2. Base wall dominance via `D_c.wall`.
        if !CutDifferenceBounds::vector_dominates_impl(
            bounds.dim,
            &bounds.wall,
            &bounds.wall_active,
            &a_hi,
            &b_lo,
            strict,
        ) {
            return false;
        }

        let live_base = 3 + self.active_services.len();
        let all_live_ready_le = (live_base..bounds.dim).all(|idx| a_hi[idx] <= b_lo[idx]);
        let serialize_active =
            upper_a.service_load.serialize_workgroup || bounds.suffix_can_serialize_workgroup;

        // Fast path: ONLY when non-strict point dominance holds, tie-breakers
        // are satisfied, AND suffix `serialize_workgroup` activation cannot
        // introduce unchecked lifted axes.
        if !strict
            && tie_breakers_ok
            && (!bounds.suffix_can_serialize_workgroup
                || (upper_a.service_load.serialize_workgroup
                    && lower_b.service_load.serialize_workgroup))
            && all_live_ready_le
            && upper_a.critical_path_us <= lower_b.critical_path_us
            && upper_a
                .service_load
                .no_more_than_or_hidden_by(lower_b.service_load, 0.0)
        {
            let a_sinks: Vec<Vec<usize>> = a.live_producers.iter().map(|p| p.sinks.clone()).collect();
            let b_sinks: Vec<Vec<usize>> = b.live_producers.iter().map(|p| p.sinks.clone()).collect();
            return upper_a.prefix_covered_by(lower_b, &a_sinks, &b_sinks);
        }

        // 3. Exact 2D `(head, tail)` Jackson crossing-cut certification:
        //    extract exact PrefixServiceEvents for `a` and `b`.
        let Some(a_events) = extract_prefix_events(&a.dag, upper_a, &a.live_producers, prices) else {
            return false;
        };
        let Some(b_events) = extract_prefix_events(&b.dag, lower_b, &b.live_producers, prices) else {
            return false;
        };

        let a_total_lifted = lifted_service_components(upper_a.service_load);

        let hidden_lifted = certify_hidden_jackson_axes_with_strict(
            bounds,
            &a_events,
            &a_total_lifted,
            &a_hi,
            &b_lo,
            &a_pos_to_lp,
            live_base,
            all_live_ready_le,
            a.live_producers.len(),
            strict,
        );

        // Map lifted hidden flags back to base 12 axes while strictly
        // protecting nonlinear `serialize_workgroup` shared-path combinations.
        let mut hidden_base = [false; BASE_SERVICE_COUNT];
        for s in 0..BASE_SERVICE_COUNT {
            hidden_base[s] = hidden_lifted[s];
        }
        if serialize_active {
            // `shared_us = smem + max(dram, l2, ws, lsu)` couples axes 4, 5, 6, 7, 8
            // with lifted axes 12..16. Never hide a coupled base axis unless its
            // lifted shared axis is ALSO certified hidden.
            let all_shared_hidden = hidden_lifted[12]
                && hidden_lifted[13]
                && hidden_lifted[14]
                && hidden_lifted[15];
            if !all_shared_hidden {
                hidden_base[7] = false; // smem
            }
            if !hidden_lifted[12] {
                hidden_base[4] = false; // dram
            }
            if !hidden_lifted[13] {
                hidden_base[5] = false; // l2
            }
            if !hidden_lifted[14] {
                hidden_base[6] = false; // working_set
            }
            if !hidden_lifted[15] {
                hidden_base[8] = false; // lsu
            }
        }

        // If any live producer of `a` finishes after `b`, a suffix-only event on
        // any service `s` with nonzero suffix load could start later in `A · S`
        // than in `B · S`. Require every such service to be certified hidden.
        if !all_live_ready_le {
            for s in 0..BASE_SERVICE_COUNT {
                if bounds.max_suffix_service[s] > 0.0 && !hidden_base[s] {
                    return false;
                }
            }
            if serialize_active {
                for s in BASE_SERVICE_COUNT..LIFTED_SERVICE_COUNT {
                    if bounds.max_suffix_service[s] > 0.0 && !hidden_lifted[s] {
                        return false;
                    }
                }
            }
        }

        // Theorem M1d: when `strict == true` and every active service axis has
        // both prefix/crossing cuts AND suffix-only 2D cuts strictly bounded below
        // `wall(B · S, ω)`, then `wall(A · S, ω) < wall(B · S, ω)` strictly for
        // every suffix `S` and every physical world `ω`. Secondary lexicographic
        // tie-breakers (`materialized_bytes`, `total_launch_count`, `total_work_us`)
        // are mathematically unreachable and must not block strict dominance.
        if strict {
            let suffix_only_strict_hidden = |s: usize| -> bool {
                if bounds.max_suffix_service[s] == 0.0 || bounds.suffix_serial_bounded[s] {
                    return true;
                }
                (0..bounds.dim).all(|i| {
                    if !bounds.span_active[i] {
                        return true;
                    }
                    let shifted = add_up(a_hi[i], bounds.max_suffix_service[s]);
                    shifted.is_finite()
                        && bounds.wall_active[i]
                        && (0..bounds.dim).any(|j| {
                            let d = bounds.wall_at(i, j);
                            d.is_finite() && add_up(shifted, d) < b_lo[j]
                        })
                })
            };
            let base_all_strict = (0..BASE_SERVICE_COUNT)
                .all(|s| hidden_base[s] && suffix_only_strict_hidden(s));
            let lifted_all_strict = !serialize_active
                || (BASE_SERVICE_COUNT..LIFTED_SERVICE_COUNT)
                    .all(|s| hidden_lifted[s] && suffix_only_strict_hidden(s));
            if base_all_strict && lifted_all_strict {
                return true;
            }
        }
        if !tie_breakers_ok {
            return false;
        }

        // 4. Mask ONLY certified-hidden axes and delegate all remaining axes
        //    to exact `PrefixServiceProfile::prefix_covered_by` (`orthant_2d_covered_by`).
        //    When `serialize_active` is true (including suffix-activated
        //    `serialize_workgroup`), enforce lifted shared-axis 2D coverage too.
        let k = a.live_producers.len();
        let mask_events = |events: &[PrefixServiceEvent]| -> Vec<PrefixServiceEvent> {
            events
                .iter()
                .map(|ev| {
                    let mut load = mask_hidden_service_axes(ev.load, &hidden_base);
                    if serialize_active {
                        load.serialize_workgroup = true;
                    }
                    PrefixServiceEvent {
                        head_us: ev.head_us,
                        internal_tail_us: ev.internal_tail_us,
                        live_distances_us: ev.live_distances_us.clone(),
                        load,
                    }
                })
                .collect()
        };
        let Ok(prof_a) =
            PrefixServiceProfile::from_events(0.0, vec![0.0; k], mask_events(&a_events))
        else {
            return false;
        };
        let Ok(prof_b) =
            PrefixServiceProfile::from_events(0.0, vec![0.0; k], mask_events(&b_events))
        else {
            return false;
        };
        prof_a.prefix_covered_by(&prof_b)
    }

    fn extract_coords(
        &self,
        bounds: &CutDifferenceBounds,
        state: &PrefixSearchState<'_>,
        cost: &DagCriticalPathCost,
        is_upper: bool,
    ) -> Option<(Vec<f64>, Vec<usize>)> {
        let svc_count = self.active_services.len();
        let mut vec = vec![0.0f64; bounds.dim];
        vec[0] = 0.0;
        vec[1] = cost.critical_path_us;
        vec[2] = state
            .live_producers
            .iter()
            .find(|p| p.interface.last_exchange)
            .map_or(0.0, |p| p.readiness_us(cost));

        let lifted = lifted_service_components(cost.service_load);
        for (slot, &svc_idx) in self.active_services.iter().enumerate() {
            let val = if svc_idx >= BASE_SERVICE_COUNT {
                if is_upper {
                    // Never zero lifted shared-axis slots on `a_hi` when a suffix
                    // can activate `serialize_workgroup`.
                    if cost.service_load.serialize_workgroup
                        || bounds.suffix_can_serialize_workgroup
                    {
                        lifted[svc_idx]
                    } else {
                        0.0
                    }
                } else if cost.service_load.serialize_workgroup {
                    lifted[svc_idx]
                } else {
                    0.0
                }
            } else {
                lifted[svc_idx]
            };
            vec[3 + slot] = val;
        }

        let mut pos_to_lp = Vec::with_capacity(bounds.live_positions.len());
        for (lp_pos_idx, &pos) in bounds.live_positions.iter().enumerate() {
            let lp_idx = state.live_producers.iter().position(|lp| {
                state
                    .regions
                    .get(lp.region)
                    .is_some_and(|r| r.info.positions.binary_search(&pos).is_ok())
            })?;
            vec[3 + svc_count + lp_pos_idx] = state.live_producers[lp_idx].readiness_us(cost);
            pos_to_lp.push(lp_idx);
        }
        Some((vec, pos_to_lp))
    }
}

/// Certify for each of the 16 lifted service axes whether EVERY 2D `(head, tail)`
/// Jackson cut in `A · S` on axis `s` is strictly bounded above by `wall(B · S)`
/// via outward-rounded `D_c.wall`.
///
/// Requires a verified 1-to-1 bijection between `bounds.live_positions`
/// (`pos_to_lp`) and `0..num_live_producers`, and enforces strict `<` (never
/// certifying hidden axes at rounded equality).
#[allow(clippy::too_many_arguments)]
pub fn certify_hidden_jackson_axes(
    bounds: &CutDifferenceBounds,
    a_events: &[PrefixServiceEvent],
    a_total_lifted: &[f64; LIFTED_SERVICE_COUNT],
    a_hi: &[f64],
    b_lo: &[f64],
    pos_to_lp: &[usize],
    live_base: usize,
    all_live_ready_le: bool,
    num_live_producers: usize,
) -> [bool; LIFTED_SERVICE_COUNT] {
    certify_hidden_jackson_axes_with_strict(
        bounds,
        a_events,
        a_total_lifted,
        a_hi,
        b_lo,
        pos_to_lp,
        live_base,
        all_live_ready_le,
        num_live_producers,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn certify_hidden_jackson_axes_with_strict(
    bounds: &CutDifferenceBounds,
    a_events: &[PrefixServiceEvent],
    a_total_lifted: &[f64; LIFTED_SERVICE_COUNT],
    a_hi: &[f64],
    b_lo: &[f64],
    pos_to_lp: &[usize],
    live_base: usize,
    all_live_ready_le: bool,
    num_live_producers: usize,
    strict: bool,
) -> [bool; LIFTED_SERVICE_COUNT] {
    let mut hidden = [false; LIFTED_SERVICE_COUNT];
    let dim = bounds.dim;

    // Verify exact 1-to-1 correspondence between `live_positions` and
    // `live_producers`; otherwise crossing cuts could omit a live producer.
    if pos_to_lp.len() != num_live_producers || live_base + pos_to_lp.len() != dim {
        return hidden;
    }
    let mut seen_lp = vec![false; num_live_producers];
    for &lp_idx in pos_to_lp {
        if lp_idx >= num_live_producers || seen_lp[lp_idx] {
            return hidden;
        }
        seen_lp[lp_idx] = true;
    }

    let cmp_dom = |lhs: f64, rhs: f64| -> bool {
        if strict {
            lhs < rhs
        } else {
            lhs <= rhs
        }
    };

    // Precompute whether a constant `c_val` is bounded by `B · S` via
    // row 1 (since `f_1^wall(S) == 0` identically for every suffix `S`).
    let constant_covered = |c_val: f64| -> bool {
        if !c_val.is_finite() || dim <= 1 || !bounds.wall_active[1] {
            return false;
        }
        (0..dim).any(|j| {
            let d = bounds.wall_at(1, j);
            d.is_finite() && cmp_dom(add_up(c_val, d), b_lo[j])
        })
    };

    for s in 0..LIFTED_SERVICE_COUNT {
        let mut h_max = 0.0f64;
        let mut t_int_max = 0.0f64;
        let mut has_event = false;
        let mut d_max: Vec<Option<f64>> = vec![None; num_live_producers];
        let mut all_reach_lp0_no_int_tail = num_live_producers == 1;
        let mut s_events_lp0: Vec<(f64, f64, f64)> = Vec::new();

        for ev in a_events {
            let val = lifted_service_components(ev.load)[s];
            if val <= 0.0 {
                continue;
            }
            has_event = true;
            if ev.head_us > h_max {
                h_max = ev.head_us;
            }
            if ev.internal_tail_us > t_int_max {
                t_int_max = ev.internal_tail_us;
            }
            if all_reach_lp0_no_int_tail {
                if ev.internal_tail_us == 0.0 {
                    if let Some(d0) = ev.live_distances_us[0] {
                        s_events_lp0.push((ev.head_us, d0, val));
                    } else {
                        all_reach_lp0_no_int_tail = false;
                    }
                } else {
                    all_reach_lp0_no_int_tail = false;
                }
            }
            for (lp_idx, &dist) in ev.live_distances_us.iter().enumerate() {
                if let Some(d) = dist {
                    d_max[lp_idx] = Some(d_max[lp_idx].map_or(d, |cur| cur.max(d)));
                }
            }
        }

        // Exact M3b serial-chain suffix certificate on axis `s`:
        // When every reachable suffix from this cut is a single-chain serial
        // sequence with `load_s <= min_causal_duration`, every suffix-only 2D
        // cut fits inside `span(A · S)` (already certified by `D_c.span`) and
        // every crossing cut satisfies `h + W_s(A') + W_s(S') + t <=
        // prefix_crossing_2d_bound(A, s, lp0) + tail_0(S)` without double-counting
        // `max_suffix_service[s]` on top of `tail_0(S)`.
        if bounds.suffix_serial_bounded[s] && all_reach_lp0_no_int_tail {
            if !has_event {
                hidden[s] = true;
                continue;
            }
            let mut cross_bound = 0.0f64;
            let mut int_bound = 0.0f64;
            for &(h, _, _) in &s_events_lp0 {
                let mut w_int = 0.0f64;
                for &(eh, _, ew) in &s_events_lp0 {
                    if eh >= h {
                        w_int = add_up(w_int, ew);
                    }
                }
                let val_int = add_up(h, w_int);
                if val_int > int_bound {
                    int_bound = val_int;
                }
                for &(_, d, _) in &s_events_lp0 {
                    let mut w = 0.0f64;
                    for &(eh, ed, ew) in &s_events_lp0 {
                        if eh >= h && ed >= d {
                            w = add_up(w, ew);
                        }
                    }
                    if w > 0.0 {
                        let val = add_up(add_up(h, w), d);
                        if val > cross_bound {
                            cross_bound = val;
                        }
                    }
                }
            }
            let coord_0 = live_base;
            let cross_ok = cross_bound.is_finite()
                && bounds.wall_active[coord_0]
                && (0..dim).any(|j| {
                    let d = bounds.wall_at(coord_0, j);
                    d.is_finite() && cmp_dom(add_up(cross_bound, d), b_lo[j])
                });
            if constant_covered(int_bound) && cross_ok {
                hidden[s] = true;
                continue;
            }
        }

        let w_max = add_up(a_total_lifted[s], bounds.max_suffix_service[s]);
        if !w_max.is_finite() {
            continue;
        }

        // 1. Prefix-only & crossing cuts (when `A` has at least one event on `s`).
        if has_event {
            let c_int = add_up(add_up(h_max, w_max), t_int_max);
            if !constant_covered(c_int) {
                continue;
            }

            let mut all_crossings_ok = true;
            for (pos_offset, &lp_idx) in pos_to_lp.iter().enumerate() {
                let Some(d_p) = d_max[lp_idx] else {
                    continue;
                };
                let c_p = add_up(add_up(h_max, w_max), d_p);
                let coord_p = live_base + pos_offset;
                let ok = c_p.is_finite()
                    && bounds.wall_active[coord_p]
                    && (0..dim).any(|j| {
                        let d = bounds.wall_at(coord_p, j);
                        d.is_finite() && cmp_dom(add_up(c_p, d), b_lo[j])
                    });
                if !ok {
                    all_crossings_ok = false;
                    break;
                }
            }
            if !all_crossings_ok {
                continue;
            }
        }

        // 2. Suffix-only cuts (needed only when `!all_live_ready_le` and suffix uses `s`).
        if !all_live_ready_le && bounds.max_suffix_service[s] > 0.0 {
            let suffix_ok = (0..dim).all(|i| {
                if !bounds.span_active[i] {
                    return true;
                }
                let shifted = add_up(a_hi[i], bounds.max_suffix_service[s]);
                shifted.is_finite()
                    && bounds.wall_active[i]
                    && (0..dim).any(|j| {
                        let d = bounds.wall_at(i, j);
                        d.is_finite() && cmp_dom(add_up(shifted, d), b_lo[j])
                    })
            });
            if !suffix_ok {
                continue;
            }
        }

        hidden[s] = true;
    }
    hidden
}

/// Extract exact [`PrefixServiceEvent`]s (launch + edge transfer events with
/// exact `head_us`, `internal_tail_us`, and live-producer reachability distances)
/// directly from `(dag, cost, live_producers, prices)`.
pub(crate) fn extract_prefix_events(
    dag: &DagPlanCandidate,
    cost: &DagCriticalPathCost,
    live_producers: &[LiveProducer],
    prices: &LaunchPrices<'_>,
) -> Option<Vec<PrefixServiceEvent>> {
    let n = dag.nodes.len();
    if cost.node_costs.len() != n || cost.earliest_finish_us.len() < n {
        return None;
    }
    let durations: Vec<f64> = cost
        .node_costs
        .iter()
        .map(|c| c.predicted_critical_path_us)
        .collect();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut transfers: Vec<(usize, f64, DeviceServiceLoad)> = Vec::new();

    for e in &dag.edges {
        if e.from >= n || e.to >= n {
            return None;
        }
        let (work_us, load) = prices.transfer_work(e.traffic, e.scope)?;
        let delay_us = if e.prerequisite == TransferBytes::default() {
            work_us
        } else {
            let combined = TransferBytes {
                global: e.traffic.global.checked_add(e.prerequisite.global)?,
                l2: e.traffic.l2.checked_add(e.prerequisite.l2)?,
            };
            prices.transfer_work(combined, e.scope)?.0
        };
        adj[e.from].push((e.to, delay_us));
        if load.bottleneck_us() > 0.0 || !load.missing.is_empty() || load.serialize_workgroup {
            transfers.push((e.to, cost.earliest_finish_us[e.from], load));
        }
    }

    let timing = compute_head_tail_schedule(&adj, &durations).ok()?;
    let k = live_producers.len();

    let mut dists = vec![vec![None; n]; k];
    for (slot, lp) in live_producers.iter().enumerate() {
        let slot_dist = &mut dists[slot];
        for &sink in &lp.sinks {
            if sink >= n {
                return None;
            }
            slot_dist[sink] = Some(0.0);
        }
        for &u in timing.topo_order.iter().rev() {
            let mut best = slot_dist[u];
            for &(v, edge_us) in &adj[u] {
                if let Some(dv) = slot_dist[v] {
                    let cand = edge_us + durations[v] + dv;
                    best = Some(best.map_or(cand, |b| b.max(cand)));
                }
            }
            slot_dist[u] = best;
        }
    }

    let mut events = Vec::with_capacity(n + transfers.len());
    for (dest, head_us, load) in transfers {
        let transfer_tail = durations[dest] + timing.min_tail_us[dest];
        let live_distances_us = (0..k)
            .map(|slot| dists[slot][dest].map(|d| durations[dest] + d))
            .collect();
        events.push(PrefixServiceEvent {
            head_us,
            internal_tail_us: transfer_tail,
            live_distances_us,
            load,
        });
    }
    for u in 0..n {
        let live_distances_us = (0..k).map(|slot| dists[slot][u]).collect();
        events.push(PrefixServiceEvent {
            head_us: timing.earliest_start_us[u],
            internal_tail_us: timing.min_tail_us[u],
            live_distances_us,
            load: cost.node_costs[u].service_load,
        });
    }
    Some(events)
}

#[cfg(test)]
mod m3b_backward_bounds_tests {
    use super::*;

    /// M3b interior-crossing counterexample:
    /// On `x in [0, 4]`, compare `A(x) = 3 + x` vs `B(x) = max(5, 2x)`:
    /// - At `x = 0`: `A(0) = 3 < B(0) = 5`
    /// - At `x = 4`: `A(4) = 7 < B(4) = 8`
    /// - At interior `x = 2.5`: `A(2.5) = 5.5 > B(2.5) = 5.0` (`B` strictly wins!)
    ///
    /// Comparing endpoints alone would falsely prune `B`. World-separated
    /// strict dominance (`upper_a < lower_b` via `vector_dominates_strict`)
    /// compares `sup A = 7.0` vs `inf B = 5.0`, returns `false`, and preserves
    /// the interior winner; on `[0, 1]` where `sup A = 4.0 < inf B = 5.0`,
    /// strict separation soundly certifies dominance.
    #[test]
    fn m3b_interior_crossing_3_plus_x_vs_max_5_2x_never_falsely_pruned() {
        let eval_a = |x: f64| 3.0 + x;
        let eval_b = |x: f64| 5.0f64.max(2.0 * x);

        // Confirm endpoint inversion and interior winner at x = 2.5.
        assert!(eval_a(0.0) < eval_b(0.0));
        assert!(eval_a(4.0) < eval_b(4.0));
        assert!(
            eval_b(2.5) < eval_a(2.5),
            "B(2.5) = {} must strictly beat A(2.5) = {}",
            eval_b(2.5),
            eval_a(2.5)
        );

        // Terminal identity table on dim = 2 (coord 0 = const 0, coord 1 = span).
        let term = CutDifferenceBounds::terminal(2, 0);

        // On [0, 4]: sup A = 7.0, inf B = 5.0 -> MUST NOT dominate!
        let a_hi_full = [0.0, eval_a(4.0)];
        let b_lo_full = [0.0, eval_b(0.0)];
        assert!(
            !CutDifferenceBounds::vector_dominates_strict(
                term.dim,
                &term.wall,
                &term.wall_active,
                &a_hi_full,
                &b_lo_full,
            ),
            "world-separated dominance MUST NOT prune max(5, 2x) over [0, 4]"
        );

        // On [0, 1]: sup A = 4.0 < inf B = 5.0 -> strictly dominates on coord 1
        // (while coord 0 == 0.0 ties if suffix constant can reach 5.0, so strict
        // separation holds iff B's span exceeds every active row including const 0:
        // `add_up(0.0, D[0, 1]) = 0.0 < 5.0` and `add_up(4.0, D[1, 1]) = 4.0 < 5.0`!).
        let a_hi_sep = [0.0, eval_a(1.0)];
        let b_lo_sep = [0.0, eval_b(0.0)];
        assert!(
            CutDifferenceBounds::vector_dominates_strict(
                term.dim,
                &term.wall,
                &term.wall_active,
                &a_hi_sep,
                &b_lo_sep,
            ),
            "genuine separation sup A = 4.0 < inf B = 5.0 must certify strict dominance"
        );

        // Exact rounded equality (`sup A == inf B == 5.0`) MUST NOT certify strict dominance.
        let a_hi_eq = [0.0, 5.0];
        let b_lo_eq = [0.0, 5.0];
        assert!(
            !CutDifferenceBounds::vector_dominates_strict(
                term.dim,
                &term.wall,
                &term.wall_active,
                &a_hi_eq,
                &b_lo_eq,
            ),
            "rounded equality must never certify strict separation or discard runner-up witnesses"
        );
    }

    /// Regression for Bug 2 (mixed exchange / non-exchange union on comm row 2):
    /// unioning an exchange alternative (`ex = 10 us`) with a non-exchange
    /// alternative MUST preserve pass-through `(2, 2, 0.0, 10.0)` and
    /// `lo = -inf` on exchange-only arcs so no bogus finite difference bound
    /// is fabricated for an absent coordinate in the non-exchange branch.
    #[test]
    fn m3b_mixed_exchange_non_exchange_union_preserves_row2_passthrough() {
        let mut env_ex = RegionIntervalEnvelope::empty();
        env_ex.span_lo = 2.0;
        env_ex.span_hi = 2.0;
        env_ex.has_exchange = true;
        env_ex.has_non_exchange = false;
        env_ex.exchange_lo = 10.0;
        env_ex.exchange_hi = 10.0;
        env_ex.service_lo = [0.0; LIFTED_SERVICE_COUNT];
        env_ex.service_hi = [0.0; LIFTED_SERVICE_COUNT];

        let mut env_noex = RegionIntervalEnvelope::empty();
        env_noex.span_lo = 2.0;
        env_noex.span_hi = 2.0;
        env_noex.has_exchange = false;
        env_noex.has_non_exchange = true;
        env_noex.service_lo = [0.0; LIFTED_SERVICE_COUNT];
        env_noex.service_hi = [0.0; LIFTED_SERVICE_COUNT];

        let mut mixed = env_ex;
        mixed.union_with(env_noex);
        mixed.finalize();
        assert!(mixed.has_exchange && mixed.has_non_exchange);

        // Build the mixed transition matrix (dim = 3: const 0, span 1, comm 2).
        let mut m_a = SparseIntervalMatrix::new(3, 3);
        m_a.push_or_widen(0, 0, 0.0, 0.0);
        m_a.push_or_widen(1, 1, 0.0, 0.0);
        // Mixed comm row 2 pass-through `[0.0, 10.0]` and exchange-only arc `0 -> 2` with `lo = -inf`.
        m_a.push_or_widen(2, 2, 0.0, mixed.exchange_hi);
        m_a.push_or_widen(2, 0, f64::NEG_INFINITY, add_up(mixed.span_hi, mixed.exchange_hi));
        // Span row 1: `0 -> 1` in both `[2.0, 12.0]`, `2 -> 1` only in exchange `[-inf, 10.0]`.
        m_a.push_or_widen(1, 0, mixed.span_lo, add_up(mixed.span_hi, mixed.exchange_hi));
        m_a.push_or_widen(1, 2, f64::NEG_INFINITY, mixed.exchange_hi);

        let term = CutDifferenceBounds::terminal(3, 0);
        let mut src = CutDifferenceBounds::uninitialized(3, Vec::new());
        src.fold_backward_edge(
            &m_a,
            &term,
            &[0.0; LIFTED_SERVICE_COUNT],
            false,
            false,
            &[false; LIFTED_SERVICE_COUNT],
        );

        // Pulling back comm row 2 against const 0: because `2 -> 2` preserves pass-through
        // `lo = 0.0` while `2 -> 1` has `hi = 10.0` (and `0 -> 2` has `lo = -inf`),
        // `D[2, 2] == 0.0` (exact identity `f_2(S) - f_2(S) == 0`), while `D[2, 0]` covers
        // the exchange shift (`10 - 2 = 8.0`) and `D[0, 2]` never fabricates a tight bound
        // from the absent `0 -> 2` arc in the non-exchange branch.
        assert_eq!(
            src.wall_at(2, 2),
            0.0,
            "algebraic diagonal D[2, 2] must equal 0.0"
        );
        assert!(
            src.wall_at(2, 0) >= 8.0,
            "mixed union must cover exchange shift on D[2, 0] >= 8.0, got {}",
            src.wall_at(2, 0)
        );
        // In the non-exchange branch `f_2(S) = 0` while `f_0(S) = 2`, and in the
        // exchange branch `f_2(S) = 10` while `f_0(S) = 12`; `D[0, 2]` must NOT
        // falsely assume `0 -> 2` exists in the non-exchange branch!
        assert!(
            src.wall_at(0, 2) >= 12.0,
            "absent coordinate in non-exchange branch must not fabricate a tight finite D[0, 2], got {}",
            src.wall_at(0, 2)
        );
    }

    /// Regression for Bug 4: `certify_hidden_jackson_axes` MUST verify 1-to-1
    /// `live_positions <-> live_producers` correspondence and reject rounded equality.
    #[test]
    fn m3b_certify_hidden_jackson_axes_requires_bijection_and_strict_inequality() {
        // dim = 4 (const 0, span 1, comm 2, 1 live position at coord 3).
        let mut bounds = CutDifferenceBounds::terminal(4, 0);
        bounds.live_positions = vec![0];
        bounds.wall_active[3] = true;
        bounds.wall[3 * 4 + 1] = 0.0;

        let mut load = DeviceServiceLoad::default();
        load.dram_us = 2.0;
        let a_events = vec![PrefixServiceEvent {
            head_us: 0.0,
            internal_tail_us: 0.0,
            live_distances_us: vec![Some(0.0), Some(5.0)],
            load,
        }];
        let a_total = lifted_service_components(load);
        let a_hi = [0.0, 2.0, 0.0, 2.0];
        let b_lo = [0.0, 100.0, 0.0, 100.0];

        // Non-bijective mapping (`pos_to_lp` covers only lp 0 while `num_live_producers == 2`):
        // MUST return all `false` (never hide axis when a live producer is unmapped!).
        let hidden_missing_lp = certify_hidden_jackson_axes(
            &bounds,
            &a_events,
            &a_total,
            &a_hi,
            &b_lo,
            &[0],
            3,
            true,
            2,
        );
        assert!(
            !hidden_missing_lp[4],
            "unmapped live producer MUST prevent hiding any Jackson axis"
        );

        // Bijective 1-to-1 mapping (`num_live_producers == 1`, `pos_to_lp == &[0]`):
        // At rounded equality (`b_lo[1] == 2.0 == c_int`), strict `<` MUST NOT hide axis!
        let a_events_1 = vec![PrefixServiceEvent {
            head_us: 0.0,
            internal_tail_us: 0.0,
            live_distances_us: vec![Some(0.0)],
            load,
        }];
        let b_lo_equal = [0.0, 2.0, 0.0, 2.0];
        let hidden_at_eq = certify_hidden_jackson_axes(
            &bounds,
            &a_events_1,
            &a_total,
            &a_hi,
            &b_lo_equal,
            &[0],
            3,
            true,
            1,
        );
        assert!(
            !hidden_at_eq[4],
            "rounded equality must NEVER certify a Jackson axis hidden in strict mode"
        );

        // Strictly separated (`b_lo[1] == 10.0 > 2.0`): axis IS certified hidden.
        let b_lo_strict = [0.0, 10.0, 0.0, 10.0];
        let hidden_strict = certify_hidden_jackson_axes(
            &bounds,
            &a_events_1,
            &a_total,
            &a_hi,
            &b_lo_strict,
            &[0],
            3,
            true,
            1,
        );
        assert!(
            hidden_strict[4],
            "strictly dominated 1-to-1 bijective cut must certify axis hidden"
        );
    }

    /// Regression for Bug 1: when `suffix_can_serialize_workgroup == true`,
    /// `extract_coords` MUST NOT zero lifted shared-axis slots (`svc_idx >= 12`)
    /// on `a_hi` even when `!a.service_load.serialize_workgroup`, while `b_lo`
    /// MUST stay `0.0` when `!b.service_load.serialize_workgroup`.
    #[test]
    fn m3b_serialize_workgroup_suffix_activation_preserves_lifted_axes() {
        let mut load = DeviceServiceLoad::default();
        load.smem_us = 3.0;
        load.dram_us = 4.0;
        load.serialize_workgroup = false;

        let mut bounds = CutDifferenceBounds::terminal(4, 1);
        bounds.suffix_can_serialize_workgroup = true;

        let bb = BackwardBounds {
            active_services: vec![12], // lifted `smem + dram`
            cuts: vec![bounds.clone()],
            any_serialize_workgroup: true,
        };

        let cost = DagCriticalPathCost {
            plan_id: String::new(),
            critical_path_us: 5.0,
            service_load: load,
            releases: Default::default(),
            effective_wall_us: 5.0,
            total_work_us: 7.0,
            node_costs: Vec::new(),
            earliest_finish_us: Vec::new(),
            jackson: PrefixJacksonState::Unpriced,
        };
        let state = PrefixSearchState {
            parent: None,
            queries: Default::default(),
            regions: Vec::new(),
            dag: DagPlanCandidate {
                id: String::new(),
                nodes: Vec::new(),
                edges: Vec::new(),
                exchanges: Vec::new(),
            },
            cost: cost.clone(),
            materialized_bytes: 0,
            total_launch_count: 0,
            region_launch_ranges: Vec::new(),
            live_producers: Vec::new(),
        };

        let (a_hi, _) = bb
            .extract_coords(&bounds, &state, &cost, true)
            .expect("extract a_hi");
        let (b_lo, _) = bb
            .extract_coords(&bounds, &state, &cost, false)
            .expect("extract b_lo");

        assert_eq!(
            a_hi[3], 7.0,
            "a_hi must retain lifted smem+dram=7.0 when suffix_can_serialize_workgroup is true"
        );
        assert_eq!(
            b_lo[3], 0.0,
            "b_lo must stay 0.0 when B has not yet activated serialize_workgroup"
        );
    }
}
