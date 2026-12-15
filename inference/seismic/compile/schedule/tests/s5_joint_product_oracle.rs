//! Exhaustive S5 product-oracle verification for `seismic_schedule::planning::joint_search`.
//!
//! Ports `S5_oracle.py` completely:
//! - Exhaustive 4-site DAG (64 edge sets) × host supply `{0, 4}` × initial phase `{0, 1}`
//!   plus the two pinned bulk controls (258 problems total).
//! - Unpruned full-product reference enumeration vs. factored backward-pullback +
//!   forward-quotient solver.
//! - Independent prefix-by-prefix bijection check between canonical normalized
//!   generator keys and literal suffix cost tables.
//! - Independent verification of every `RayCoverCertificate` and every discarded
//!   prefix against its two concrete surviving witnesses.
//! - Explicit scalar-pruning counterexamples and the 3-column exponential
//!   irreducible ray family (`n = 1..=6`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use seismic_schedule::planning::joint_search::{
    covers, normalize_values, reduce_generators, solve_factored_joint, verify_cover_certificate,
    JointSearchProblem, JointSearchSolution, MaxPlusMatrix, MaxPlusRow,
};

// ============================================================================
// S5 Async-Publication Multi-Rank Collective Domain
// ============================================================================

/// Number of sites in the canonical S5 four-site domain.
pub const S5_NUM_SITES: usize = 4;
/// Bitmask with all four sites set (`0b1111`).
pub const S5_ALL_SITES: u8 = (1 << S5_NUM_SITES) - 1;
/// Per-scenario clock coordinates:
/// `[rank0, rank1, wire, slot0, slot1, submit, bus, pub0, pub1, pub2, pub3]`.
pub const S5_SCENARIO_DIM: usize = 7 + S5_NUM_SITES;
/// Hidden row multipliers `m ∈ {1, 2}` sharing one common decision word.
pub const S5_WORKLOAD_ROWS: [i64; 2] = [1, 2];
/// Total block-diagonal vector-clock width across both workloads (`22`).
pub const S5_CLOCK_DIM: usize = S5_SCENARIO_DIM * S5_WORKLOAD_ROWS.len();

/// Collective exchange route for a wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CollectiveRoute {
    /// Direct point-to-point / wire exchange (`r = 0`).
    Direct = 0,
    /// Opening-backed bulk collective exchange (`r = 1`).
    Bulk = 1,
}

impl CollectiveRoute {
    /// Numeric route bit (`0` for `Direct`, `1` for `Bulk`).
    pub const fn bit(self) -> i64 {
        self as i64
    }
}

/// One wave action `(wave_mask, extra_tile_mask, route)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WaveAction {
    /// Nonempty bitmask of sites executed in this wave.
    pub wave_mask: u8,
    /// Subset of `wave_mask` receiving the extra tile on rank 0.
    pub extra_tile_mask: u8,
    /// Selected collective exchange route.
    pub route: CollectiveRoute,
}

/// Exact discrete separator key for the S5 async-publication domain:
/// `(ideal, live_producer_assignment_bits, extra_tiles, next_slot,
///   opening_bulk_size, rank_scratch_peaks)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JointStateKey {
    /// Bitmask of completed sites (closed order ideal).
    pub ideal: u8,
    /// Rank-0 extra-tile assignment bits for completed producers that still
    /// have an unconsumed outgoing edge into `ALL ^ ideal`.
    pub live_producer_assignment_bits: u8,
    /// Total number of completed sites assigned the extra tile on rank 0.
    pub extra_tiles: u8,
    /// Buffer phase / parity slot (`0` or `1`) for the next wave.
    pub next_slot: u8,
    /// Maximum opening bulk buffer size `b` committed so far (`0`, `1`, or `2`).
    pub opening_bulk_size: i64,
    /// Running maximum scratch peaks `[peak_rank0, peak_rank1]` across waves.
    pub rank_scratch_peaks: [i64; 2],
}

/// Problem specification for the S5 four-site async-publication domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncPublicationProblem {
    /// Directed forward edges `(src_bit, dst_bit)` where `src_bit, dst_bit ∈ {1,2,4,8}`.
    pub edges: Vec<(u8, u8)>,
    /// Shared host backing capacity (`2 * bulk <= host_supply`).
    pub host_supply: i64,
    /// Initial return-buffer phase (`0` or `1`).
    pub initial_phase: u8,
    /// When true, the wave containing site `1` must use [`CollectiveRoute::Bulk`].
    pub pinned_site1_bulk: bool,
}

/// Memoized cache for S5 transfer matrices keyed by
/// `(wave_mask, extra_tile_mask, route_bit, phase, incoming_producer_mask, copies)`.
#[derive(Default)]
pub struct S5TransferCache {
    cache: HashMap<(u8, u8, u8, u8, u8, u8), Arc<MaxPlusMatrix>>,
}

impl S5TransferCache {
    /// Build or retrieve the exact `22 × 22` multi-scenario transfer matrix.
    pub fn get_or_build(
        &mut self,
        wave_mask: u8,
        extra_tile_mask: u8,
        route: CollectiveRoute,
        phase: u8,
        incoming_producer_mask: u8,
        copies: u8,
    ) -> Arc<MaxPlusMatrix> {
        let key = (
            wave_mask,
            extra_tile_mask,
            route as u8,
            phase,
            incoming_producer_mask,
            copies,
        );
        if let Some(m) = self.cache.get(&key) {
            return Arc::clone(m);
        }
        let m = Arc::new(build_s5_transfer_matrix(
            wave_mask,
            extra_tile_mask,
            route,
            phase,
            incoming_producer_mask,
            copies,
        ));
        self.cache.insert(key, Arc::clone(&m));
        m
    }
}

/// Construct the exact `22 × 22` block-diagonal multi-scenario max-plus
/// transfer matrix for one S5 wave transition.
pub fn build_s5_transfer_matrix(
    wave_mask: u8,
    extra_tile_mask: u8,
    route: CollectiveRoute,
    phase: u8,
    incoming_producer_mask: u8,
    copies: u8,
) -> MaxPlusMatrix {
    debug_assert!(phase <= 1);
    let identity = MaxPlusMatrix::identity(S5_CLOCK_DIM);
    let mut result_rows = Vec::with_capacity(S5_CLOCK_DIM);

    let w = i64::from(wave_mask.count_ones());
    let extra = i64::from(extra_tile_mask.count_ones());
    let left = w + extra;
    let right = 2 * w - extra;
    let route_bit = route.bit();
    let phase_i64 = i64::from(phase);
    let copies_i64 = i64::from(copies);

    for (scenario_idx, &m) in S5_WORKLOAD_ROWS.iter().enumerate() {
        let offset = scenario_idx * S5_SCENARIO_DIM;
        let block = &identity.rows()[offset..offset + S5_SCENARIO_DIM];
        let a0 = &block[0];
        let b0 = &block[1];
        let wire0 = &block[2];
        let s0 = &block[3];
        let s1 = &block[4];
        let sub0 = &block[5];
        let bus0 = &block[6];
        let published = &block[7..7 + S5_NUM_SITES];

        let mut a_inputs: Vec<&MaxPlusRow> = Vec::with_capacity(1 + S5_NUM_SITES);
        a_inputs.push(a0);
        let mut b_inputs: Vec<&MaxPlusRow> = Vec::with_capacity(1 + S5_NUM_SITES);
        b_inputs.push(b0);
        for (site_idx, pub_row) in published.iter().enumerate() {
            if ((1u8 << site_idx) & incoming_producer_mask) != 0 {
                a_inputs.push(pub_row);
                b_inputs.push(pub_row);
            }
        }

        let a = MaxPlusRow::join(&a_inputs).shift(2 + m * left);
        let b = MaxPlusRow::join(&b_inputs).shift(1 + m * right);

        let slot_in = if phase == 0 { s0 } else { s1 };
        let wire_dur = 2 * copies_i64 + if route == CollectiveRoute::Bulk { 2 } else { 1 + m * w };
        let wire = MaxPlusRow::join(&[&a, &b, wire0, slot_in]).shift(wire_dur);

        let retire_dur = if route == CollectiveRoute::Bulk {
            1 + phase_i64
        } else {
            6 - phase_i64
        };
        let release = wire.shift(retire_dur);

        let (next_s0, next_s1) = if phase == 0 {
            (release.clone(), s1.clone())
        } else {
            (s0.clone(), release.clone())
        };

        let next_sub = sub0.shift(5 + 2 * route_bit);
        let next_bus = bus0.shift(m * (2 * w + copies_i64 + 3 * route_bit));

        result_rows.push(a);
        result_rows.push(b);
        result_rows.push(wire);
        result_rows.push(next_s0);
        result_rows.push(next_s1);
        result_rows.push(next_sub);
        result_rows.push(next_bus);
        for (site_idx, pub_row) in published.iter().enumerate() {
            if ((1u8 << site_idx) & wave_mask) != 0 {
                result_rows.push(release.clone());
            } else {
                result_rows.push(pub_row.clone());
            }
        }
    }

    MaxPlusMatrix::new(result_rows)
}

/// [`JointSearchProblem`] wrapper pairing an [`AsyncPublicationProblem`] with a
/// shared transfer-matrix cache.
pub struct CachedAsyncPublicationProblem<'a> {
    pub problem: &'a AsyncPublicationProblem,
    cache: std::cell::RefCell<&'a mut S5TransferCache>,
}

impl<'a> CachedAsyncPublicationProblem<'a> {
    pub fn new(problem: &'a AsyncPublicationProblem, cache: &'a mut S5TransferCache) -> Self {
        Self {
            problem,
            cache: std::cell::RefCell::new(cache),
        }
    }
}

impl JointSearchProblem for CachedAsyncPublicationProblem<'_> {
    type State = JointStateKey;
    type Action = WaveAction;

    fn clock_dim(&self) -> usize {
        S5_CLOCK_DIM
    }

    fn root_state(&self) -> Self::State {
        JointStateKey {
            ideal: 0,
            live_producer_assignment_bits: 0,
            extra_tiles: 0,
            next_slot: self.problem.initial_phase,
            opening_bulk_size: 0,
            rank_scratch_peaks: [0, 0],
        }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        state.ideal == S5_ALL_SITES
    }

    fn terminal_row(&self, state: &Self::State) -> MaxPlusRow {
        MaxPlusRow::constant(S5_CLOCK_DIM, 2 * state.opening_bulk_size)
    }

    fn transitions(
        &self,
        state: &Self::State,
    ) -> Vec<(Self::Action, Self::State, Arc<MaxPlusMatrix>)> {
        let mut options = Vec::new();
        let remaining = S5_ALL_SITES ^ state.ideal;
        let mut g = remaining;
        while g != 0 {
            let after = state.ideal | g;
            let ideal_closed = self
                .problem
                .edges
                .iter()
                .all(|&(i, j)| (j & g) == 0 || (i & after) != 0);

            if ideal_closed {
                let mut incoming_edges = Vec::new();
                let mut incoming_producer_mask = 0u8;
                let mut exposed = 0u8;
                for &(i, j) in &self.problem.edges {
                    if (j & g) != 0 && (i & state.ideal) != 0 {
                        incoming_edges.push((i, j));
                        incoming_producer_mask |= i;
                    }
                    if (i & after) != 0 && (j & after) == 0 {
                        exposed |= i;
                    }
                }

                let w = i64::from(g.count_ones());
                let after_count = after.count_ones() as u8;
                let mut x = g;
                loop {
                    let total = state.extra_tiles + x.count_ones() as u8;
                    let count_feasible =
                        total <= 2 && 2 <= total + (S5_NUM_SITES as u8 - after_count);
                    let internal_cuts_match = self.problem.edges.iter().all(|&(i, j)| {
                        !((i & g) != 0 && (j & g) != 0) || ((i & x) != 0) == ((j & x) != 0)
                    });

                    if count_feasible && internal_cuts_match {
                        let copies = incoming_edges
                            .iter()
                            .filter(|&&(i, j)| {
                                ((i & state.live_producer_assignment_bits) != 0) != ((j & x) != 0)
                            })
                            .count() as u8;
                        let extra = i64::from(x.count_ones());
                        let left = state.rank_scratch_peaks[0].max(2 * (w + extra));
                        let right = state.rank_scratch_peaks[1].max(2 * (2 * w - extra));

                        for route in [CollectiveRoute::Direct, CollectiveRoute::Bulk] {
                            if self.problem.pinned_site1_bulk
                                && (g & 1) != 0
                                && route == CollectiveRoute::Direct
                            {
                                continue;
                            }
                            let backing = state
                                .opening_bulk_size
                                .max(w.min(2) * route.bit());
                            let cap = self
                                .problem
                                .host_supply
                                .min(12 - left)
                                .min(13 - right);
                            if 2 * backing > cap {
                                continue;
                            }
                            let target = JointStateKey {
                                ideal: after,
                                live_producer_assignment_bits: (state.live_producer_assignment_bits
                                    | x)
                                    & exposed,
                                extra_tiles: total,
                                next_slot: 1 - state.next_slot,
                                opening_bulk_size: backing,
                                rank_scratch_peaks: [left, right],
                            };
                            let matrix = self.cache.borrow_mut().get_or_build(
                                g,
                                x,
                                route,
                                state.next_slot,
                                incoming_producer_mask,
                                copies,
                            );
                            options.push((
                                WaveAction {
                                    wave_mask: g,
                                    extra_tile_mask: x,
                                    route,
                                },
                                target,
                                matrix,
                            ));
                        }
                    }

                    if x == 0 {
                        break;
                    }
                    x = (x - 1) & g;
                }
            }
            g = (g - 1) & remaining;
        }
        options
    }
}

/// Convenience entry point solving one [`AsyncPublicationProblem`] for the top
/// `keep_k` distinct complete words.
pub fn solve_async_publication(
    problem: &AsyncPublicationProblem,
    cache: &mut S5TransferCache,
    keep_k: usize,
    record_discards: bool,
) -> JointSearchSolution<WaveAction, JointStateKey> {
    let wrapped = CachedAsyncPublicationProblem::new(problem, cache);
    solve_factored_joint(&wrapped, keep_k, record_discards)
}



const SITE_BITS: [u8; S5_NUM_SITES] = [1, 2, 4, 8];
const ALL_ARCS: [(u8, u8); 6] = [(1, 2), (1, 4), (1, 8), (2, 4), (2, 8), (4, 8)];

fn act(wave_mask: u8, extra_tile_mask: u8, bulk: bool) -> WaveAction {
    WaveAction {
        wave_mask,
        extra_tile_mask,
        route: if bulk {
            CollectiveRoute::Bulk
        } else {
            CollectiveRoute::Direct
        },
    }
}

fn permutations_4() -> Vec<[u8; 4]> {
    let mut out = Vec::with_capacity(24);
    for a in 0..4 {
        for b in 0..4 {
            if b == a {
                continue;
            }
            for c in 0..4 {
                if c == a || c == b {
                    continue;
                }
                let d = 6 - a - b - c;
                out.push([SITE_BITS[a], SITE_BITS[b], SITE_BITS[c], SITE_BITS[d]]);
            }
        }
    }
    out
}

fn owner_pairs_4() -> Vec<u8> {
    let mut out = Vec::with_capacity(6);
    for i in 0..4 {
        for j in (i + 1)..4 {
            out.push(SITE_BITS[i] | SITE_BITS[j]);
        }
    }
    out
}

/// Independent unpruned full-product reference enumerator matching `S5_oracle.py::reference`.
fn reference_enumerate(
    problem: &AsyncPublicationProblem,
) -> (BTreeMap<Vec<WaveAction>, i64>, usize) {
    let mut groups: BTreeSet<Vec<u8>> = BTreeSet::new();
    for order in permutations_4() {
        let pos = |bit: u8| order.iter().position(|&v| v == bit).unwrap();
        if problem.edges.iter().any(|&(i, j)| pos(i) > pos(j)) {
            continue;
        }
        for mask in 0..(1u8 << (S5_NUM_SITES - 1)) {
            let mut waves = vec![order[0]];
            for (k, &v) in order[1..].iter().enumerate() {
                if ((mask >> k) & 1) != 0 {
                    waves.push(v);
                } else {
                    *waves.last_mut().unwrap() |= v;
                }
            }
            groups.insert(waves);
        }
    }

    let mut plans: BTreeMap<Vec<WaveAction>, i64> = BTreeMap::new();
    let mut leaves = 0usize;

    for owners in owner_pairs_4() {
        for waves in &groups {
            let bad_internal = waves.iter().any(|&g| {
                problem.edges.iter().any(|&(i, j)| {
                    (g & i) != 0 && (g & j) != 0 && ((owners & i) != 0) != ((owners & j) != 0)
                })
            });
            if bad_internal {
                continue;
            }
            let n_waves = waves.len();
            for route_bits in 0..(1u32 << n_waves) {
                leaves += 1;
                let routes: Vec<CollectiveRoute> = (0..n_waves)
                    .map(|idx| {
                        // Match Python itertools.product((0, 1), repeat=n_waves) ordering.
                        let bit = (route_bits >> (n_waves - 1 - idx)) & 1;
                        if bit == 1 {
                            CollectiveRoute::Bulk
                        } else {
                            CollectiveRoute::Direct
                        }
                    })
                    .collect();

                let bulk: i64 = waves
                    .iter()
                    .zip(routes.iter())
                    .map(|(&g, &r)| i64::from(g.count_ones().min(2)) * r.bit())
                    .max()
                    .unwrap_or(0);

                if problem.pinned_site1_bulk
                    && !waves
                        .iter()
                        .zip(routes.iter())
                        .any(|(&g, &r)| (g & 1) != 0 && r == CollectiveRoute::Bulk)
                {
                    continue;
                }
                if 2 * bulk > problem.host_supply {
                    continue;
                }

                let mut scores = Vec::with_capacity(S5_WORKLOAD_ROWS.len());
                for &m in &S5_WORKLOAD_ROWS {
                    let mut releases = [0i64; S5_NUM_SITES];
                    let mut cores = [0i64; 2];
                    let mut retire = [0i64; 2];
                    let mut serial = 0i64;
                    let mut bus = 0i64;
                    let mut submit = 0i64;
                    let mut ok = true;

                    for (t, (&g, &r)) in waves.iter().zip(routes.iter()).enumerate() {
                        let w = i64::from(g.count_ones());
                        let extra = i64::from((g & owners).count_ones());
                        let left = w + extra;
                        let right = 3 * w - left;
                        if m * left + 2 * bulk > 12 || m * right + 2 * bulk > 13 {
                            ok = false;
                            break;
                        }
                        let mut ready = 0i64;
                        let mut copies = 0i64;
                        for &(i, j) in &problem.edges {
                            if (j & g) != 0 && (i & g) == 0 {
                                let i_idx = i.trailing_zeros() as usize;
                                ready = ready.max(releases[i_idx]);
                                if ((owners & i) != 0) != ((owners & j) != 0) {
                                    copies += 1;
                                }
                            }
                        }
                        cores[0] = ready.max(cores[0]) + m * left + 2;
                        cores[1] = ready.max(cores[1]) + m * right + 1;
                        let lane = (usize::from(problem.initial_phase) + t) % 2;
                        let lane_i64 = lane as i64;
                        let start = serial.max(retire[lane]).max(cores[0]).max(cores[1]);
                        serial = start
                            + 2 * copies
                            + if r == CollectiveRoute::Bulk {
                                2
                            } else {
                                1 + m * w
                            };
                        retire[lane] = serial
                            + if r == CollectiveRoute::Bulk {
                                1 + lane_i64
                            } else {
                                6 - lane_i64
                            };
                        for (site_idx, &bit) in SITE_BITS.iter().enumerate() {
                            if (bit & g) != 0 {
                                releases[site_idx] = retire[lane];
                            }
                        }
                        submit += 5 + 2 * r.bit();
                        bus += m * (2 * w + copies + if r == CollectiveRoute::Bulk { 3 } else { 0 });
                    }
                    if ok {
                        let score = cores[0]
                            .max(cores[1])
                            .max(retire[0])
                            .max(retire[1])
                            .max(serial)
                            .max(submit)
                            .max(bus)
                            + 2 * bulk;
                        scores.push(score);
                    }
                }

                if scores.len() == S5_WORKLOAD_ROWS.len() {
                    let word: Vec<WaveAction> = waves
                        .iter()
                        .zip(routes.iter())
                        .map(|(&g, &r)| WaveAction {
                            wave_mask: g,
                            extra_tile_mask: g & owners,
                            route: r,
                        })
                        .collect();
                    let cost = *scores.iter().max().unwrap();
                    plans.insert(word, cost);
                }
            }
        }
    }

    (plans, leaves)
}

/// Naive negative control: retain only the two smallest current `max(clocks)`
/// spans at each discrete state, ignoring the pullback basis.
fn naive_scalar_top_two(
    solution: &JointSearchSolution<WaveAction, JointStateKey>,
    root: JointStateKey,
) -> Vec<(i64, Vec<WaveAction>)> {
    let mut visited: Vec<JointStateKey> = solution.bases.keys().copied().collect();
    visited.sort_by_key(|q| (q.ideal.count_ones(), *q));

    let mut naive: BTreeMap<JointStateKey, Vec<(i64, Vec<WaveAction>, Vec<i64>)>> = BTreeMap::new();
    naive
        .entry(root)
        .or_default()
        .push((0, Vec::new(), vec![0; S5_CLOCK_DIM]));

    let mut leaves: Vec<(i64, Vec<WaveAction>)> = Vec::new();
    for q in visited {
        let Some(mut group) = naive.remove(&q) else {
            continue;
        };
        group.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, word, clocks) in group.into_iter().take(2) {
            if q.ideal == S5_ALL_SITES {
                if !solution.bases[&q].is_empty() {
                    let cost = *clocks.iter().max().unwrap() + 2 * q.opening_bulk_size;
                    leaves.push((cost, word));
                }
            } else if let Some(options) = solution.arcs.get(&q) {
                for (action, child, matrix) in options {
                    let next_clocks = matrix.apply(&clocks);
                    let next_span = *next_clocks.iter().max().unwrap();
                    let mut next_word = word.clone();
                    next_word.push(*action);
                    naive
                        .entry(*child)
                        .or_default()
                        .push((next_span, next_word, next_clocks));
                }
            }
        }
    }
    leaves.sort();
    leaves
}

/// Independent prefix traversal verifying the exact quotient iff bijection
/// between normalized generator evaluations and literal suffix cost tables.
fn audit_all_prefixes(
    solution: &JointSearchSolution<WaveAction, JointStateKey>,
    root: JointStateKey,
    suffixes: &BTreeMap<Vec<WaveAction>, BTreeMap<Vec<WaveAction>, i64>>,
) -> (BTreeMap<Vec<WaveAction>, i64>, usize) {
    type SuffixShape = (Vec<Vec<WaveAction>>, Vec<i64>);

    let mut key_to_shape: BTreeMap<(JointStateKey, Vec<i64>), SuffixShape> = BTreeMap::new();
    let mut shape_to_key: BTreeMap<(JointStateKey, SuffixShape), Vec<i64>> = BTreeMap::new();
    let mut id_to_actual: BTreeMap<(JointStateKey, i64, Vec<i64>), Vec<i64>> = BTreeMap::new();
    let mut reconstructed: BTreeMap<Vec<WaveAction>, i64> = BTreeMap::new();
    let mut audited_prefixes = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        q: JointStateKey,
        word: Vec<WaveAction>,
        clocks: Vec<i64>,
        solution: &JointSearchSolution<WaveAction, JointStateKey>,
        suffixes: &BTreeMap<Vec<WaveAction>, BTreeMap<Vec<WaveAction>, i64>>,
        key_to_shape: &mut BTreeMap<(JointStateKey, Vec<i64>), SuffixShape>,
        shape_to_key: &mut BTreeMap<(JointStateKey, SuffixShape), Vec<i64>>,
        id_to_actual: &mut BTreeMap<(JointStateKey, i64, Vec<i64>), Vec<i64>>,
        reconstructed: &mut BTreeMap<Vec<WaveAction>, i64>,
        audited_prefixes: &mut usize,
    ) {
        *audited_prefixes += 1;
        let tab = suffixes.get(&word);
        let basis = &solution.bases[&q];
        assert_eq!(
            tab.is_some_and(|m| !m.is_empty()),
            !basis.is_empty(),
            "dead-state mismatch at {q:?} prefix {word:?}"
        );
        let Some(tab) = tab.filter(|m| !m.is_empty()) else {
            return;
        };

        let values = basis.eval(&clocks);
        let (max_val, key) = normalize_values(&values);
        let ordered: Vec<Vec<WaveAction>> = tab.keys().cloned().collect();
        let actual: Vec<i64> = tab.values().copied().collect();
        let (max_actual, norm_actual) = normalize_values(&actual);
        assert!(
            max_val <= max_actual,
            "basis max {max_val} exceeded literal suffix max {max_actual}"
        );

        let shape: SuffixShape = (ordered, norm_actual);
        let existing_shape = key_to_shape
            .entry((q, key.clone()))
            .or_insert_with(|| shape.clone());
        assert_eq!(
            existing_shape, &shape,
            "key -> shape bijection failed at {q:?}"
        );
        let existing_key = shape_to_key
            .entry((q, shape))
            .or_insert_with(|| key.clone());
        assert_eq!(
            existing_key, &key,
            "shape -> key bijection failed at {q:?}"
        );
        let existing_actual = id_to_actual
            .entry((q, max_val, key))
            .or_insert_with(|| actual.clone());
        assert_eq!(
            existing_actual, &actual,
            "(max_val, key) -> actual determinism failed at {q:?}"
        );

        if q.ideal == S5_ALL_SITES {
            reconstructed.insert(word, values[0]);
            return;
        }
        if let Some(options) = solution.arcs.get(&q) {
            for (action, child, matrix) in options {
                let mut next_word = word.clone();
                next_word.push(*action);
                let next_clocks = matrix.apply(&clocks);
                dfs(
                    *child,
                    next_word,
                    next_clocks,
                    solution,
                    suffixes,
                    key_to_shape,
                    shape_to_key,
                    id_to_actual,
                    reconstructed,
                    audited_prefixes,
                );
            }
        }
    }

    dfs(
        root,
        Vec::new(),
        vec![0; S5_CLOCK_DIM],
        solution,
        suffixes,
        &mut key_to_shape,
        &mut shape_to_key,
        &mut id_to_actual,
        &mut reconstructed,
        &mut audited_prefixes,
    );

    (reconstructed, audited_prefixes)
}

#[test]
fn s5_exhaustive_258_product_oracle_exact_agreement() {
    let mut cache = S5TransferCache::default();

    let mut cases = 0usize;
    let mut total_reference_leaves = 0usize;
    let mut total_legal_witnesses = 0usize;
    let mut total_tied_winners = 0usize;
    let mut total_infeasible = 0usize;
    let mut total_discrete_states = 0usize;
    let mut total_rows_proposed = 0usize;
    let mut total_rows_proved_redundant = 0usize;
    let mut total_nonparallel_redundant = 0usize;
    let mut peak_generators = 0usize;
    let mut total_audited_prefixes = 0usize;
    let mut total_forward_transitions = 0usize;
    let mut total_discarded_with_witnesses = 0usize;
    let mut total_nonterminal_discards = 0usize;
    let mut total_nonterminal_strict = 0usize;
    let mut local_top_two_failures = 0usize;
    let mut local_winner_value_failures = 0usize;

    let mut problems = Vec::with_capacity(258);
    for mask in 0..(1u8 << ALL_ARCS.len()) {
        let edges: Vec<(u8, u8)> = ALL_ARCS
            .iter()
            .enumerate()
            .filter_map(|(j, &e)| (((mask >> j) & 1) != 0).then_some(e))
            .collect();
        for host_supply in [0i64, 4i64] {
            for initial_phase in [0u8, 1u8] {
                problems.push(AsyncPublicationProblem {
                    edges: edges.clone(),
                    host_supply,
                    initial_phase,
                    pinned_site1_bulk: false,
                });
            }
        }
    }
    // Two pinned controls from S5_oracle.py.
    problems.push(AsyncPublicationProblem {
        edges: Vec::new(),
        host_supply: 0,
        initial_phase: 1,
        pinned_site1_bulk: true,
    });
    problems.push(AsyncPublicationProblem {
        edges: Vec::new(),
        host_supply: 4,
        initial_phase: 1,
        pinned_site1_bulk: true,
    });

    for problem in &problems {
        cases += 1;
        let (direct, ref_leaves) = reference_enumerate(problem);
        total_reference_leaves += ref_leaves;

        // Build literal suffix table for independent auditing only.
        let mut suffixes: BTreeMap<Vec<WaveAction>, BTreeMap<Vec<WaveAction>, i64>> =
            BTreeMap::new();
        for (word, &cost) in &direct {
            for k in 0..=word.len() {
                suffixes
                    .entry(word[..k].to_vec())
                    .or_default()
                    .insert(word[k..].to_vec(), cost);
            }
        }

        let solution = solve_async_publication(problem, &mut cache, 2, true);
        let root = JointStateKey {
            ideal: 0,
            live_producer_assignment_bits: 0,
            extra_tiles: 0,
            next_slot: problem.initial_phase,
            opening_bulk_size: 0,
            rank_scratch_peaks: [0, 0],
        };

        // 1. Independently verify every ray-cover certificate.
        for basis in solution.bases.values() {
            for (removed_dir, cert) in &basis.certificates {
                assert!(
                    verify_cover_certificate(removed_dir, &basis.directions, cert),
                    "invalid RayCoverCertificate for {problem:?}"
                );
            }
        }

        // 2. Audit every prefix against the literal suffix table.
        let (reconstructed, audited) = audit_all_prefixes(&solution, root, &suffixes);
        assert_eq!(
            reconstructed, direct,
            "reconstructed word-to-cost map mismatch for {problem:?}"
        );
        total_audited_prefixes += audited;

        // 3. Verify every discarded forward label against its two concrete witnesses.
        for discard in &solution.discarded {
            assert_eq!(discard.witnesses.len(), 2);
            let w_tab = &suffixes[&discard.word];
            for (prior_offset, u) in &discard.witnesses {
                let u_tab = &suffixes[u];
                assert_eq!(
                    u_tab.len(),
                    w_tab.len(),
                    "witness suffix domain size mismatch"
                );
                for (s, &v) in w_tab {
                    let u_cost = u_tab[s];
                    let mut u_full = u.clone();
                    u_full.extend_from_slice(s);
                    let mut w_full = discard.word.clone();
                    w_full.extend_from_slice(s);
                    assert!(
                        (u_cost, &u_full) < (v, &w_full),
                        "witness failed strict dominance on suffix {s:?}"
                    );
                    assert_eq!(
                        v - u_cost,
                        discard.offset - *prior_offset,
                        "shift invariance violated on suffix {s:?}"
                    );
                }
            }
        }

        // 4. Verify exact agreement on first and second complete words.
        let mut expected: Vec<(i64, Vec<WaveAction>)> =
            direct.iter().map(|(w, &c)| (c, w.clone())).collect();
        expected.sort();
        let expected_top2: Vec<(i64, Vec<WaveAction>)> = expected.iter().take(2).cloned().collect();
        assert_eq!(
            solution.best_words, expected_top2,
            "first/second witness mismatch for {problem:?}"
        );

        // 5. Compare against naive scalar top-two negative control.
        let naive_leaves = naive_scalar_top_two(&solution, root);
        let naive_top2: Vec<(i64, Vec<WaveAction>)> =
            naive_leaves.iter().take(2).cloned().collect();
        if naive_top2 != expected_top2 {
            local_top_two_failures += 1;
            if naive_leaves[0].0 != expected[0].0 {
                local_winner_value_failures += 1;
            }
        }

        if expected.len() > 1 && expected[0].0 == expected[1].0 {
            total_tied_winners += 1;
        }
        if expected.is_empty() {
            total_infeasible += 1;
        }
        total_legal_witnesses += expected.len();
        total_discrete_states += solution.stats.discrete_states;
        total_rows_proposed += solution.stats.rows_proposed;
        total_rows_proved_redundant += solution.stats.rows_proved_redundant;
        total_nonparallel_redundant += solution.stats.nonparallel_redundant;
        peak_generators = peak_generators.max(solution.stats.peak_generators);
        total_forward_transitions += solution.stats.forward_transitions;
        total_discarded_with_witnesses += solution.stats.discarded_with_witnesses;
        total_nonterminal_discards += solution.stats.nonterminal_discards;
        total_nonterminal_strict += solution.stats.nonterminal_strict_discards;
    }

    // Exact quantitative invariants from S5-design.md / S5_oracle.py.
    assert_eq!(cases, 258);
    assert_eq!(total_reference_leaves, 223_032);
    assert_eq!(total_legal_witnesses, 118_176);
    assert_eq!(total_tied_winners, 252);
    assert_eq!(total_infeasible, 1);
    assert_eq!(total_discrete_states, 20_565);
    assert_eq!(total_rows_proposed, 222_965);
    assert_eq!(total_rows_proved_redundant, 86_370);
    assert_eq!(total_nonparallel_redundant, 41_557);
    assert_eq!(peak_generators, 229);
    assert_eq!(total_audited_prefixes, 183_614);
    assert_eq!(total_forward_transitions, 137_580);
    assert_eq!(total_discarded_with_witnesses, 90_089);
    assert_eq!(total_nonterminal_discards, 21_433);
    assert_eq!(total_nonterminal_strict, 14_347);
    assert_eq!(local_top_two_failures, 37);
    assert_eq!(local_winner_value_failures, 7);
}

#[test]
fn s5_pinned_controls_infeasible_and_feasible() {
    let mut cache = S5TransferCache::default();

    let infeasible = AsyncPublicationProblem {
        edges: Vec::new(),
        host_supply: 0,
        initial_phase: 1,
        pinned_site1_bulk: true,
    };
    let sol_inf = solve_async_publication(&infeasible, &mut cache, 2, false);
    assert!(sol_inf.best_words.is_empty());
    let root_inf = JointStateKey {
        ideal: 0,
        live_producer_assignment_bits: 0,
        extra_tiles: 0,
        next_slot: 1,
        opening_bulk_size: 0,
        rank_scratch_peaks: [0, 0],
    };
    assert!(sol_inf.bases[&root_inf].is_empty());

    let feasible = AsyncPublicationProblem {
        edges: Vec::new(),
        host_supply: 4,
        initial_phase: 1,
        pinned_site1_bulk: true,
    };
    let sol_feas = solve_async_publication(&feasible, &mut cache, 2, false);
    let (direct, _) = reference_enumerate(&feasible);
    let mut expected: Vec<(i64, Vec<WaveAction>)> =
        direct.into_iter().map(|(w, c)| (c, w)).collect();
    expected.sort();
    assert_eq!(sol_feas.best_words, expected[..2]);
}

#[test]
fn s5_scalar_span_counterexample_antichain() {
    let problem = AsyncPublicationProblem {
        edges: Vec::new(),
        host_supply: 0,
        initial_phase: 0,
        pinned_site1_bulk: false,
    };
    let mut cache = S5TransferCache::default();
    let sol = solve_async_publication(&problem, &mut cache, 2, false);

    let root = JointStateKey {
        ideal: 0,
        live_producer_assignment_bits: 0,
        extra_tiles: 0,
        next_slot: 0,
        opening_bulk_size: 0,
        rank_scratch_peaks: [0, 0],
    };

    let trace = |prefix: &[WaveAction]| -> (JointStateKey, Vec<i64>) {
        let mut q = root;
        let mut clocks = vec![0i64; S5_CLOCK_DIM];
        for &a in prefix {
            let (_, next_q, matrix) = sol.arcs[&q]
                .iter()
                .find(|(cand, _, _)| *cand == a)
                .expect("prefix action must be legal");
            clocks = matrix.apply(&clocks);
            q = *next_q;
        }
        (q, clocks)
    };

    let p1 = [act(12, 0, false), act(2, 2, false)];
    let p2 = [act(8, 8, false), act(6, 0, false)];
    let suffix = [act(1, 1, false)];

    let (q1, c1) = trace(&p1);
    let (q2, c2) = trace(&p2);
    assert_eq!(q1, q2, "both prefixes must reach the same discrete state");
    assert_eq!(
        c1.iter().max(),
        c2.iter().max(),
        "both prefixes must have the same scalar max-clock span"
    );

    // Yet their pullback offsets differ (29 vs 27), preserving the distinct
    // continuation costs that scalar max-clock span collapses.
    let (off1, _) = normalize_values(&sol.bases[&q1].eval(&c1));
    let (off2, _) = normalize_values(&sol.bases[&q2].eval(&c2));
    assert_eq!(off1, 29);
    assert_eq!(off2, 27);
    assert_ne!(off1, off2);

    let (direct, _) = reference_enumerate(&problem);
    let mut w1 = p1.to_vec();
    w1.extend_from_slice(&suffix);
    let mut w2 = p2.to_vec();
    w2.extend_from_slice(&suffix);
    assert_eq!(direct[&w1], 29);
    assert_eq!(direct[&w2], 27);
}

#[test]
fn s5_scalar_pruning_failure_counterexample() {
    let problem = AsyncPublicationProblem {
        edges: vec![(1, 2), (1, 4)],
        host_supply: 4,
        initial_phase: 0,
        pinned_site1_bulk: false,
    };
    let mut cache = S5TransferCache::default();
    let sol = solve_async_publication(&problem, &mut cache, 2, false);
    let root = JointStateKey {
        ideal: 0,
        live_producer_assignment_bits: 0,
        extra_tiles: 0,
        next_slot: 0,
        opening_bulk_size: 0,
        rank_scratch_peaks: [0, 0],
    };

    assert_eq!(
        sol.best_words[0],
        (
            30,
            vec![
                act(1, 1, true),
                act(8, 0, false),
                act(2, 0, false),
                act(4, 4, false),
            ]
        )
    );

    let naive = naive_scalar_top_two(&sol, root);
    assert_eq!(
        naive[0],
        (
            31,
            vec![act(1, 0, false), act(8, 8, false), act(6, 2, true)]
        )
    );
}

#[test]
fn s5_three_column_exponential_irreducible_family() {
    for n in 1u32..=6 {
        let count = 1i64 << n;
        let rows: Vec<MaxPlusRow> = (0..count)
            .map(|k| MaxPlusRow::new(vec![Some(k), Some(count - 1 - k), Some(0)]))
            .collect();
        for (idx, r) in rows.iter().enumerate() {
            let others: Vec<MaxPlusRow> = rows
                .iter()
                .enumerate()
                .filter_map(|(j, s)| (j != idx).then(|| s.clone()))
                .collect();
            assert!(
                covers(r, &others).is_none(),
                "row {idx} at n={n} must not be covered by remaining rays"
            );
        }
        let reduced = reduce_generators(&rows);
        assert_eq!(reduced.len(), count as usize);
        assert_eq!(reduced.nonparallel_redundant_count, 0);
        assert!(reduced.certificates.is_empty());
    }
}

// ============================================================================
// End-to-End Production S5 Integration & Differential Oracle Tests
// ============================================================================

mod production_s5_oracle {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::num::NonZeroU32;

    use seismic_lang::types::DType;
    use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
    use seismic_operand::{
        DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
        OnChipHierarchySpec, PhysicalIdentity, PhysicalService, ReportedResidency,
        StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_schedule::physics::ResourceGraph;
    use seismic_schedule::planner::{
        evaluate_dag_plan_critical_path_with_resources, BarrierEmission, CandidateEligibility,
        DagLaunchNode, DagPlanCandidate, EventDemand, FormedKernelResources, MissingServiceRates,
        PhysicalCandidateSpec, WorkgroupTraffic,
    };
    use seismic_schedule::planning::collective::{
        CollectiveBackend, CollectiveImplementation, CollectiveRealization, CollectiveTarget,
        CollectiveTransport, CudaExchange, DirectedHopPlan, LinkCurve, TransportCurve,
    };
    use seismic_schedule::planning::joint_search::{
        us_to_ps, verify_cover_certificate, JointCouplingConfig, JointOpeningPolicy,
        ProductionJointAction,
    };
    use seismic_schedule::planning::partition::{
        search_optimal_joint_partition_plan_with_resources,
        search_optimal_partition_plan_with_challenger,
        search_optimal_partition_plan_with_resources, GlobalSearchConfig, OpBarrierFlags,
        PartitionError, RegionAlternative, RegionProposals, StepOpPortDesc, StepOperatorNode,
        WireGeometry,
    };
    use seismic_schedule::planning::providers::{
        BoundaryTensorLayout, ContinuationSignature, ContractMapPayload, EffectBarrierContract,
        ExecutableAlternative, ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
    };
    use seismic_schedule::planning::region_compose::{
        EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, RegionValueId,
    };
    use seismic_schedule::scratch::LaunchLocalSmemLayout;
    use seismic_topology::{BackendName, Identity};

    fn prod_device_spec() -> DeviceSpec {
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x90; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(ReportedResidency {
                    max_ctas_per_sm: 8,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 64 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("valid production test DeviceSpec")
    }

    fn prod_calibrated_physics() -> DevicePhysics {
        prod_device_spec()
            .calibrate_fixture(|service| {
                use PhysicalService::*;
                Ok(match service {
                    DramRead => 100.0,
                    L2Read => 300.0,
                    VectorF32 => 16_000.0,
                    LoadStore | WorkgroupMemory => 300.0,
                    WorkgroupBarrier | SubgroupBarrier | Launch | GpuScalar(_) | GpuGroup
                    | GpuFmaStep | GpuFmaWave => 1.0,
                    Matrix(_) | PackedIntDot(..) | CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
                        unreachable!()
                    }
                })
            })
            .expect("calibrated production DevicePhysics")
    }

    fn make_port(name: &str, vid: RegionValueId, bytes: u64) -> StepOpPortDesc {
        StepOpPortDesc {
            port_name: name.to_string(),
            value_id: Some(vid),
            dtype: DType::F16,
            repr: seismic_lang::registry::representation("f16").expect("builtin f16 repr"),
            geometry: WireGeometry::dense_row(1024, DType::F16),
            byte_size: bytes,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        }
    }

    fn make_step_node(
        idx: usize,
        name: &str,
        shared_input_key: Option<&str>,
        barrier_flags: OpBarrierFlags,
        inputs: Vec<StepOpPortDesc>,
        outputs: Vec<StepOpPortDesc>,
    ) -> StepOperatorNode {
        StepOperatorNode {
            node_idx: idx,
            entry_name: name.to_string(),
            bindings_signature: name.to_string(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".to_string()),
                col_extent: Some("1024".to_string()),
                row_owned_cta: true,
            },
            barrier_flags,
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 0,
                regs_per_thread: 32,
            },
            shared_input_key: shared_input_key.map(str::to_string),
            inputs,
            outputs,
        }
    }

    fn formed_resources(regs: u32, smem_bytes: u32, max_blocks_per_sm: u32) -> FormedKernelResources {
        FormedKernelResources {
            emission: BarrierEmission::Generated(Default::default()),
            block_threads: 256,
            registers_per_thread: regs,
            local_bytes_per_thread: 0,
            static_shared_bytes: smem_bytes,
            dynamic_shared_bytes: 0,
            max_blocks_per_sm: NonZeroU32::new(max_blocks_per_sm).unwrap(),
        }
    }

    fn make_prod_alt(
        id: &str,
        flops: f64,
        global_bytes: u64,
        l2_bytes: u64,
        loaded: Option<FormedKernelResources>,
        exchange: Option<CollectiveRealization>,
        hop_plans: Vec<DirectedHopPlan>,
        out_ports: &[&str],
    ) -> RegionAlternative {
        let block_threads = loaded.map_or(256, |r| r.block_threads);
        let smem_bytes = loaded.map_or(0, FormedKernelResources::shared_bytes_per_block);
        let spec = PhysicalCandidateSpec {
            id: id.to_string(),
            block_threads,
            subgroup_width: 32,
            estimated_grid: [1, 1, 1],
            smem_bytes,
            regs_per_thread: loaded.map_or(32, |r| r.registers_per_thread),
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(flops),
            link_us: 0.0,
            global_bytes,
            l2_bytes,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: (smem_bytes > 0)
                .then(|| WorkgroupTraffic::StagedPerCta(u64::from(smem_bytes))),
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: true,
                elems_per_thread: 4,
                block_threads,
                grid_strided: false,
            }),
            diagnostic_label: "s5_prod_map",
            physical_spec: spec.clone(),
            phases: vec![ExecutionPhaseSpec::launch(0, "s5_prod_map", spec)],
            local_temps: Vec::new(),
            selected_planes: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            eligibility: CandidateEligibility::generic(),
        };
        let mut continuation = ContinuationSignature::global_row_major(
            None,
            16,
            &CandidateEligibility::generic(),
        );
        if !out_ports.is_empty() {
            let repr = seismic_lang::registry::representation("f16").expect("builtin f16");
            continuation = continuation.with_escaping_outputs(
                out_ports
                    .iter()
                    .map(|name| {
                        BoundaryTensorLayout::global_row_major((*name).to_string(), Some(repr), 16)
                    })
                    .collect(),
            );
        }
        let record = FrontierAlternative::new(
            alt,
            LaunchLocalSmemLayout::default(),
            Vec::new(),
            continuation,
            EffectBarrierContract::from_fences(&[], false, false),
            10.0,
        );
        let mut region = RegionAlternative::from_frontier_alternative(record);
        region.launch_units[0].loaded = loaded;
        region.launch_units[0].collective_hop_plans = hop_plans;
        region.exchange = exchange;
        region
    }

    fn make_two_route_opening(
        tag: u8,
        staged_capacity: u64,
        staged_latency_us: f64,
        staged_bw_gb_s: f64,
        bulk_latency_us: f64,
        bulk_bw_gb_s: f64,
    ) -> CollectiveTarget {
        let gpu = |id: u8| Identity {
            physical: seismic_topology::PhysicalIdentity::Uuid([id; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        CollectiveTarget::new(
            vec![gpu(tag), gpu(tag + 1)],
            CollectiveBackend::Cuda {
                transport: CollectiveTransport::DirectP2p,
                staged_capacity,
                lossy_wire: false,
            },
            ResolvedGroupLinkCurve {
                curve: LinkCurve::from_transports(
                    vec![
                        TransportCurve {
                            mechanism: CollectiveTransport::HostStaged,
                            latency_us: staged_latency_us,
                            bandwidth_gb_s: staged_bw_gb_s,
                            deterministic_order: true,
                        },
                        TransportCurve {
                            mechanism: CollectiveTransport::DirectP2p,
                            latency_us: bulk_latency_us,
                            bandwidth_gb_s: bulk_bw_gb_s,
                            deterministic_order: true,
                        },
                    ],
                    2,
                ),
                source: LinkCalibrationSource::MeasuredGroup,
                shared_contention_domains: Vec::new(),
            },
        )
        .expect("valid two-route CollectiveTarget")
    }

    fn allreduce_routes(target: &CollectiveTarget, bytes: u64) -> Vec<CollectiveRealization> {
        target
            .allreduce_sum(bytes, true)
            .expect("valid allreduce frontier")
            .iter()
            .cloned()
            .collect()
    }

    fn hop_lease(src_tag: u8, dst_tag: u8, staging_bytes: Option<u64>) -> DirectedHopPlan {
        let gpu = |id: u8| Identity {
            physical: seismic_topology::PhysicalIdentity::Uuid([id; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        DirectedHopPlan {
            src: gpu(src_tag),
            dst: gpu(dst_tag),
            transport: if staging_bytes.is_some() {
                CollectiveTransport::HostStaged
            } else {
                CollectiveTransport::DirectP2p
            },
            staging_buffer_bytes: staging_bytes,
            staging_buffer_constraints: Vec::new(),
        }
    }

    /// Canonical plan signature for independent brute-force comparison:
    /// ordered list of `(positions, recipe_id, opening_idx, staging_bytes, has_loaded)`.
    type PlanSignature = Vec<(Vec<usize>, String, Option<usize>, u64, bool)>;

    fn witness_signature(
        actions: &[ProductionJointAction],
        arena: &seismic_schedule::planning::partition::AlternativeArena,
    ) -> PlanSignature {
        actions
            .iter()
            .map(|a| {
                let alt = arena.get(a.alternative_id);
                (
                    a.positions.clone(),
                    alt.alternative.physical_spec.id.clone(),
                    a.opening_id,
                    a.staging_bytes,
                    a.has_loaded_snapshot,
                )
            })
            .collect()
    }

    fn ref_staging_bytes(alt: &RegionAlternative) -> u64 {
        let hop: u64 = alt
            .launch_units
            .iter()
            .flat_map(|u| u.collective_hop_plans.iter())
            .filter_map(|h| h.staging_buffer_bytes)
            .sum();
        let ex: u64 = match &alt.exchange {
            None => 0,
            Some(ex) => match ex.algorithm() {
                CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk)
                | CollectiveImplementation::HostRankOrder => ex.payload_bytes(),
                CollectiveImplementation::CudaAllReduce(CudaExchange::Staged)
                | CollectiveImplementation::CudaPeerCopy => 0,
                CollectiveImplementation::CudaWholeStep(_) => {
                    if ex.transport() == CollectiveTransport::HostStaged {
                        ex.payload_bytes()
                    } else {
                        0
                    }
                }
            },
        };
        hop + ex
    }

    /// Independent unpruned brute-force full-product reference enumerator over
    /// REAL `StepOperatorNode` + `RegionAlternative` + `DevicePhysics` +
    /// `ResourceGraph` + `JointCouplingConfig`.
    ///
    /// Evaluates every single feasible complete wave sequence directly via
    /// `evaluate_dag_plan_critical_path_with_resources` (zero pruning, zero
    /// max-plus pullback, zero quotienting) and returns ALL feasible
    /// `(certified_ps, PlanSignature)` sorted by `(certified_ps, PlanSignature)`.
    fn brute_force_full_product_oracle(
        nodes: &[StepOperatorNode],
        predecessors: &[Vec<usize>],
        physics: &DevicePhysics,
        resources: &ResourceGraph,
        coupling: &JointCouplingConfig,
        offers: &[(Vec<usize>, Vec<RegionAlternative>)],
    ) -> Vec<(i64, PlanSignature)> {
        let n = nodes.len();

        // Build opening table matching `JointCouplingConfig`.
        let mut opening_targets: Vec<CollectiveTarget> = Vec::new();
        let mut opening_policies: Vec<Option<JointOpeningPolicy>> = Vec::new();
        let intern_opening = |t: &CollectiveTarget,
                              targets: &mut Vec<CollectiveTarget>,
                              policies: &mut Vec<Option<JointOpeningPolicy>>|
         -> usize {
            if let Some(i) = targets.iter().position(|x| x.same_opening(t)) {
                return i;
            }
            let i = targets.len();
            targets.push(t.clone());
            policies.push(None);
            i
        };
        for pol in &coupling.opening_policies {
            let id = intern_opening(&pol.target, &mut opening_targets, &mut opening_policies);
            opening_policies[id] = Some(pol.clone());
        }
        let pinned_opening_id = coupling
            .pinned_opening
            .as_ref()
            .map(|t| intern_opening(t, &mut opening_targets, &mut opening_policies));
        for (_, alts) in offers {
            for alt in alts {
                if let Some(ex) = &alt.exchange {
                    intern_opening(ex.target(), &mut opening_targets, &mut opening_policies);
                }
            }
        }

        // Build full precedence + wire map directly from `nodes` and `predecessors`.
        let mut wire_prod: HashMap<RegionValueId, (usize, u64)> = HashMap::new();
        for (pos, node) in nodes.iter().enumerate() {
            for out in &node.outputs {
                if let Some(vid) = out.value_id {
                    wire_prod.insert(vid, (pos, out.byte_size));
                }
            }
        }
        let mut deps: Vec<BTreeSet<usize>> = (0..n)
            .map(|i| predecessors[i].iter().copied().collect())
            .collect();
        for (pos, node) in nodes.iter().enumerate() {
            for inp in &node.inputs {
                if let Some(vid) = inp.value_id {
                    if let Some(&(p, _)) = wire_prod.get(&vid) {
                        deps[pos].insert(p);
                    }
                }
            }
        }
        let mut prev_ex = None;
        let mut ex_order = vec![None; n];
        for (v, node) in nodes.iter().enumerate() {
            if node.barrier_flags.has_collective || node.barrier_flags.has_ring_protocol {
                ex_order[v] = prev_ex.replace(v);
            }
        }

        // Price each single launch independently via `evaluate_dag_plan_critical_path_with_resources`.
        let price_launch = |unit: &seismic_schedule::planning::partition::ComposedLaunchUnit|
         -> Option<(i64, [i64; 13])> {
            let mut spec = unit.launch_payload.physical_spec.clone();
            if let Some(f) = unit.loaded {
                spec.block_threads = f.block_threads;
                spec.regs_per_thread = f.registers_per_thread;
                spec.smem_bytes = f.shared_bytes_per_block();
            }
            let dag = DagPlanCandidate {
                id: spec.id.clone(),
                exchanges: Vec::new(),
                nodes: vec![DagLaunchNode {
                    id: spec.id.clone(),
                    launch: spec,
                    residency: unit.loaded,
                }],
                edges: Vec::new(),
            };
            let cost = evaluate_dag_plan_critical_path_with_resources(&dag, physics, resources).ok()?;
            let nc = cost.node_costs()[0];
            assert!(nc.service_load.missing.is_empty());
            let dur_ps = us_to_ps(nc.predicted_critical_path_us).unwrap();
            let s = nc.service_load;
            let shared_us = if s.serialize_workgroup {
                s.smem_us + s.dram_us.max(s.l2_us).max(s.working_set_us).max(s.lsu_us)
            } else {
                0.0
            };
            let comps = [
                s.vector_fp32_us,
                s.scalar_us,
                s.matrix_fp_us,
                s.matrix_s8_us,
                s.dram_us,
                s.l2_us,
                s.working_set_us,
                s.smem_us,
                s.lsu_us,
                s.occupied_sm_us,
                shared_us,
                s.group_issue_us,
                s.fma_wave_us,
            ];
            let mut loads = [0i64; 13];
            for (dst, &us) in loads.iter_mut().zip(&comps) {
                *dst = us_to_ps(us).unwrap();
            }
            Some((dur_ps, loads))
        };

        // Price a wire transfer edge independently via production `search_optimal_partition_plan_with_resources`
        // (with `joint_coupling: None`) so the reference oracle uses the exact same `MaterializationScope::Wire`
        // service attribution (`dram_us` vs `working_set_us`) as `planner.rs`.
        let edge_cache = std::cell::RefCell::new(HashMap::<(u64, u64, u64), (i64, [i64; 13])>::new());
        let price_edge = |direct_bytes: u64, traffic_bytes: u64, prereq_bytes: u64| -> (i64, [i64; 13]) {
            if direct_bytes == 0 {
                return (0, [0; 13]);
            }
            if let Some(&cached) = edge_cache.borrow().get(&(direct_bytes, traffic_bytes, prereq_bytes)) {
                return cached;
            }
            let probe_vid = RegionValueId(999_000);
            let run_wire_probe = |two_readers: bool| {
                let mut probe_nodes = vec![
                    make_step_node(
                        0,
                        "probe_prod",
                        None,
                        OpBarrierFlags::default(),
                        vec![],
                        vec![make_port("w", probe_vid, direct_bytes)],
                    ),
                    make_step_node(
                        1,
                        "probe_cons1",
                        None,
                        OpBarrierFlags::default(),
                        vec![make_port("w", probe_vid, direct_bytes)],
                        vec![],
                    ),
                ];
                let mut probe_preds = vec![vec![], vec![0]];
                if two_readers {
                    probe_nodes.push(make_step_node(
                        2,
                        "probe_cons2",
                        None,
                        OpBarrierFlags::default(),
                        vec![make_port("w", probe_vid, direct_bytes)],
                        vec![],
                    ));
                    probe_preds.push(vec![0]);
                }
                let cfg = GlobalSearchConfig {
                    predecessors: Some(&probe_preds),
                    max_region_nodes: 1,
                    ..Default::default()
                };
                let (res, _) = search_optimal_partition_plan_with_resources(
                    &probe_nodes,
                    physics,
                    resources,
                    &cfg,
                    |ctx| {
                        let out_ports: &[&str] = if ctx.node_positions == [0] { &["w"] } else { &[] };
                        Ok(RegionProposals::from(vec![(
                            make_prod_alt("zero", 0.0, 0, 0, None, None, vec![], out_ports),
                            (),
                        )]))
                    },
                )
                .expect("wire probe must succeed");
                res.winning_cost
            };
            let one = run_wire_probe(false);
            let zero_node_dur = one.node_costs()[0].predicted_critical_path_us;
            let delay_us = (one.critical_path_us - 2.0 * zero_node_dur).max(0.0);
            let s = if prereq_bytes == 0 {
                one.service_load
            } else {
                // Subsequent reader marginal service load = (two readers total) - (one reader total) - zero launch load.
                let two = run_wire_probe(true);
                let nl = one.node_costs()[0].service_load;
                let mut diff = two.service_load;
                diff.dram_us = (diff.dram_us - one.service_load.dram_us - nl.dram_us).max(0.0);
                diff.working_set_us =
                    (diff.working_set_us - one.service_load.working_set_us - nl.working_set_us)
                        .max(0.0);
                diff.l2_us = (diff.l2_us - one.service_load.l2_us - nl.l2_us).max(0.0);
                diff
            };
            let nl = one.node_costs()[0].service_load;
            let dram_us = if prereq_bytes == 0 {
                (s.dram_us - 2.0 * nl.dram_us).max(0.0)
            } else {
                s.dram_us
            };
            let ws_us = if prereq_bytes == 0 {
                (s.working_set_us - 2.0 * nl.working_set_us).max(0.0)
            } else {
                s.working_set_us
            };
            let l2_us = if prereq_bytes == 0 {
                (s.l2_us - 2.0 * nl.l2_us).max(0.0)
            } else {
                s.l2_us
            };
            let mut loads = [0i64; 13];
            loads[4] = us_to_ps(dram_us).unwrap();
            loads[5] = us_to_ps(l2_us).unwrap();
            loads[6] = us_to_ps(ws_us).unwrap();
            let entry = (us_to_ps(delay_us).unwrap(), loads);
            edge_cache
                .borrow_mut()
                .insert((direct_bytes, traffic_bytes, prereq_bytes), entry);
            entry
        };

        let mut results: Vec<(i64, PlanSignature)> = Vec::new();
        let mut cur_seq: Vec<(usize, usize)> = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            ideal_mask: u64,
            n: usize,
            nodes: &[StepOperatorNode],
            deps: &[BTreeSet<usize>],
            ex_order: &[Option<usize>],
            wire_prod: &HashMap<RegionValueId, (usize, u64)>,
            offers: &[(Vec<usize>, Vec<RegionAlternative>)],
            opening_targets: &[CollectiveTarget],
            opening_policies: &[Option<JointOpeningPolicy>],
            pinned_opening_id: Option<usize>,
            coupling: &JointCouplingConfig,
            price_launch: &dyn Fn(&seismic_schedule::planning::partition::ComposedLaunchUnit) -> Option<(i64, [i64; 13])>,
            price_edge: &dyn Fn(u64, u64, u64) -> (i64, [i64; 13]),
            cur_seq: &mut Vec<(usize, usize)>,
            results: &mut Vec<(i64, PlanSignature)>,
        ) {
            let full = (1u64 << n) - 1;
            if ideal_mask == full {
                // Simulate the complete sequence from scratch with zero sharing.
                let mut span = 0i64;
                let mut comm = 0i64;
                let mut svc = [0i64; 13];
                let mut pub_clk = vec![0i64; n];
                let mut pos_owner_rep = vec![None::<usize>; n];
                let mut published_wires: BTreeSet<RegionValueId> = BTreeSet::new();
                let mut opening: Option<usize> = None;
                let mut peak_staging = 0u64;
                let mut sig: PlanSignature = Vec::with_capacity(cur_seq.len());

                for &(r_idx, a_idx) in cur_seq.iter() {
                    let (positions, alts) = &offers[r_idx];
                    let alt = &alts[a_idx];
                    let op_id = alt.exchange.as_ref().map(|ex| {
                        opening_targets
                            .iter()
                            .position(|t| t.same_opening(ex.target()))
                            .unwrap()
                    });
                    if let (Some(prev), Some(curr)) = (opening, op_id) {
                        if prev != curr {
                            return;
                        }
                    }
                    opening = opening.or(op_id);
                    let staging = ref_staging_bytes(alt);
                    peak_staging = peak_staging.max(staging);
                    if let Some(cap) = coupling.max_host_staging_bytes {
                        if peak_staging > cap {
                            return;
                        }
                    }
                    if let Some(op) = opening {
                        if let Some(cap) = opening_policies[op]
                            .as_ref()
                            .and_then(|p| p.max_staging_bytes)
                        {
                            if peak_staging > cap {
                                return;
                            }
                        }
                    }

                    // Group incoming wires by producer region rep.
                    let mut grouped: BTreeMap<usize, Vec<(RegionValueId, u64)>> = BTreeMap::new();
                    let mut wire_prod_positions: BTreeSet<usize> = BTreeSet::new();
                    for &p in positions {
                        for inp in &nodes[p].inputs {
                            if let Some(vid) = inp.value_id {
                                if let Some(&(prod_pos, bytes)) = wire_prod.get(&vid) {
                                    if let Some(prod_rep) = pos_owner_rep[prod_pos] {
                                        wire_prod_positions.insert(prod_pos);
                                        let list = grouped.entry(prod_rep).or_default();
                                        if !list.iter().any(|&(v, _)| v == vid) {
                                            list.push((vid, bytes));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let mut ext_ready = 0i64;
                    for (prod_rep, wires) in &grouped {
                        let mut direct = 0u64;
                        let mut traffic = 0u64;
                        let mut prereq = 0u64;
                        for &(vid, bytes) in wires {
                            direct += bytes;
                            if published_wires.contains(&vid) {
                                traffic += bytes;
                                prereq += bytes;
                            } else {
                                traffic += 2 * bytes;
                            }
                        }
                        let (delay_ps, loads) = price_edge(direct, traffic, prereq);
                        let edge_ready = pub_clk[*prod_rep] + delay_ps;
                        for k in 0..13 {
                            if loads[k] > 0 {
                                svc[k] = svc[k].max(pub_clk[*prod_rep]) + loads[k];
                            }
                        }
                        ext_ready = ext_ready.max(edge_ready);
                        for &(vid, _) in wires {
                            published_wires.insert(vid);
                        }
                    }
                    for &p in positions {
                        for &d in &deps[p] {
                            if pos_owner_rep[d].is_some() && !wire_prod_positions.contains(&d) {
                                ext_ready = ext_ready.max(pub_clk[d]);
                            }
                        }
                    }

                    // Launches holding a hop-staging lease serialize on `comm` so peak
                    // staging = max is strictly sound without overlapping leases.
                    let hop_staging: u64 = alt
                        .launch_units
                        .iter()
                        .flat_map(|u| u.collective_hop_plans.iter())
                        .filter_map(|h| h.staging_buffer_bytes)
                        .sum();
                    if hop_staging > 0 {
                        ext_ready = ext_ready.max(comm);
                    }

                    // Price launches (single-launch or linear multi-launch).
                    let mut finishes = Vec::with_capacity(alt.launch_units.len());
                    for (u_idx, unit) in alt.launch_units.iter().enumerate() {
                        let Some((dur_ps, loads)) = price_launch(unit) else {
                            return;
                        };
                        let mut start_u = if alt.internal_edges.iter().all(|e| e.to != u_idx) {
                            ext_ready
                        } else {
                            0
                        };
                        for e in alt.internal_edges.iter().filter(|e| e.to == u_idx) {
                            let (d_ps, e_loads) =
                                price_edge(e.traffic.global, e.traffic.global, 0);
                            let er = finishes[e.from] + d_ps;
                            for k in 0..13 {
                                if e_loads[k] > 0 {
                                    svc[k] = svc[k].max(finishes[e.from]) + e_loads[k];
                                }
                            }
                            start_u = start_u.max(er);
                        }
                        let fin_u = start_u + dur_ps;
                        for k in 0..13 {
                            if loads[k] > 0 {
                                svc[k] = svc[k].max(start_u) + loads[k];
                            }
                        }
                        finishes.push(fin_u);
                    }
                    let region_sink = finishes.iter().copied().max().unwrap();
                    let region_pub = if let Some(ex) = &alt.exchange {
                        comm = comm.max(region_sink) + us_to_ps(ex.estimated_us()).unwrap();
                        comm
                    } else if hop_staging > 0 {
                        comm = region_sink;
                        region_sink
                    } else {
                        region_sink
                    };
                    span = span.max(region_pub).max(region_sink);
                    let rep = positions[0];
                    for &p in positions {
                        pub_clk[p] = region_pub;
                        pos_owner_rep[p] = Some(rep);
                    }
                    let has_loaded = alt.launch_units.iter().any(|u| u.loaded.is_some());
                    sig.push((
                        positions.clone(),
                        alt.alternative.physical_spec.id.clone(),
                        op_id,
                        staging,
                        has_loaded,
                    ));
                }

                if let Some(pin) = pinned_opening_id {
                    if opening != Some(pin) {
                        return;
                    }
                }
                let setup_ps = match opening.and_then(|op| opening_policies[op].as_ref()) {
                    Some(pol) => us_to_ps(
                        pol.opening_setup_us
                            + pol.staging_setup_us_per_byte * (peak_staging as f64),
                    )
                    .unwrap(),
                    None => 0,
                };
                let max_clk = span
                    .max(comm)
                    .max(svc.iter().copied().max().unwrap())
                    .max(pub_clk.iter().copied().max().unwrap());
                results.push((max_clk + setup_ps, sig));
                return;
            }

            for (r_idx, (positions, alts)) in offers.iter().enumerate() {
                let mut r_mask = 0u64;
                for &p in positions {
                    r_mask |= 1u64 << p;
                }
                if (ideal_mask & r_mask) != 0 {
                    continue;
                }
                let after = ideal_mask | r_mask;
                let closed = positions.iter().all(|&p| {
                    deps[p]
                        .iter()
                        .chain(ex_order[p].iter())
                        .all(|&d| ((after >> d) & 1) != 0)
                });
                if !closed {
                    continue;
                }
                for a_idx in 0..alts.len() {
                    cur_seq.push((r_idx, a_idx));
                    dfs(
                        after,
                        n,
                        nodes,
                        deps,
                        ex_order,
                        wire_prod,
                        offers,
                        opening_targets,
                        opening_policies,
                        pinned_opening_id,
                        coupling,
                        price_launch,
                        price_edge,
                        cur_seq,
                        results,
                    );
                    cur_seq.pop();
                }
            }
        }

        dfs(
            0,
            n,
            nodes,
            &deps,
            &ex_order,
            &wire_prod,
            offers,
            &opening_targets,
            &opening_policies,
            pinned_opening_id,
            coupling,
            &price_launch,
            &price_edge,
            &mut cur_seq,
            &mut results,
        );

        results.sort();
        results
    }

    #[test]
    fn s5_production_multi_opening_routes_and_services_match_brute_force_top2_with_certificates() {
        let physics = prod_calibrated_physics();
        let resources = ResourceGraph::from_physics(&physics);

        // 4-node real StepOperatorNode DAG:
        //   0 (wire v0) -> 1 (collective) -> 3
        //   0 (wire v1) -> 2 (collective) -> 3
        // Both branches contend on shared DRAM, VectorF32, and L2 queues PLUS
        // serialize on the communicator opening!
        let v0 = RegionValueId(100);
        let v1 = RegionValueId(101);
        let v2 = RegionValueId(102);
        let v3 = RegionValueId(103);
        let coll_flag = OpBarrierFlags {
            has_collective: true,
            ..Default::default()
        };
        let nodes = vec![
            make_step_node(
                0,
                "stem_proj",
                None,
                OpBarrierFlags::default(),
                vec![],
                vec![make_port("out0", v0, 4096), make_port("out1", v1, 4096)],
            ),
            make_step_node(
                1,
                "branch_left_ar",
                None,
                coll_flag,
                vec![make_port("in0", v0, 4096)],
                vec![make_port("out2", v2, 4096)],
            ),
            make_step_node(
                2,
                "branch_right_ar",
                None,
                coll_flag,
                vec![make_port("in1", v1, 4096)],
                vec![make_port("out3", v3, 4096)],
            ),
            make_step_node(
                3,
                "join_epilogue",
                None,
                OpBarrierFlags::default(),
                vec![make_port("in2", v2, 4096), make_port("in3", v3, 4096)],
                vec![],
            ),
        ];
        let predecessors = vec![vec![], vec![0], vec![0], vec![1, 2]];

        // Opening 0 (warm): staged slots ready, moderate link bandwidth, 0us setup.
        let open_warm = make_two_route_opening(0x10, 8192, 6.0, 2.0, 3.0, 4.0);
        // Opening 1 (cold high-BW): faster link, requires 4us one-time setup.
        let open_cold = make_two_route_opening(0x20, 8192, 4.0, 8.0, 1.5, 20.0);

        let warm_routes = allreduce_routes(&open_warm, 4096);
        let cold_routes = allreduce_routes(&open_cold, 4096);
        assert_eq!(warm_routes.len(), 2, "must expose both Staged and Bulk routes");
        assert_eq!(cold_routes.len(), 2, "must expose both Staged and Bulk routes");

        // Build real RegionAlternative offers per singleton span:
        // Three service profiles (DRAM-heavy, Vector-heavy, balanced intermediate)
        // on node 0 and node 3, and 2 openings × 2 routes × 2 service profiles on
        // collective nodes 1 and 2 — guaranteeing genuine non-parallel max-plus
        // ray elimination (`RayCoverCertificate`s with `terms.len() >= 2`)!
        let mut offers: Vec<(Vec<usize>, Vec<RegionAlternative>)> = Vec::new();
        offers.push((
            vec![0],
            vec![
                make_prod_alt(
                    "stem_dram",
                    16e6,
                    800_000,
                    0,
                    Some(formed_resources(32, 0, 4)),
                    None,
                    vec![],
                    &["out0", "out1"],
                ),
                make_prod_alt(
                    "stem_vec",
                    128e6,
                    100_000,
                    0,
                    Some(formed_resources(32, 0, 4)),
                    None,
                    vec![],
                    &["out0", "out1"],
                ),
                make_prod_alt(
                    "stem_balanced",
                    80e6,
                    500_000,
                    0,
                    None,
                    None,
                    vec![],
                    &["out0", "out1"],
                ),
            ],
        ));

        for (pos, out_name) in [(1usize, "out2"), (2usize, "out3")] {
            let mut alts = Vec::new();
            for (op_label, routes) in [("warm", &warm_routes), ("cold", &cold_routes)] {
                for route in routes {
                    let route_tag = match route.algorithm() {
                        CollectiveImplementation::CudaAllReduce(CudaExchange::Staged) => "staged",
                        CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk) => "bulk",
                        _ => "other",
                    };
                    let hops = if route_tag == "bulk" {
                        vec![hop_lease(1, 2, None)]
                    } else {
                        vec![hop_lease(1, 2, Some(2048))]
                    };
                    // DRAM-heavy, Vector-heavy, and intermediate service profiles.
                    for (svc_tag, flops, dram, l2) in [
                        ("dram", 16e6, 600_000, 0),
                        ("vec", 96e6, 100_000, 0),
                        ("mid", 64e6, 400_000, 300_000),
                    ] {
                        alts.push(make_prod_alt(
                            &format!("n{pos}_{op_label}_{route_tag}_{svc_tag}"),
                            flops,
                            dram,
                            l2,
                            Some(formed_resources(32, 0, 4)),
                            Some(route.clone()),
                            hops.clone(),
                            &[out_name],
                        ));
                    }
                }
            }
            offers.push((vec![pos], alts));
        }

        offers.push((
            vec![3],
            vec![
                make_prod_alt(
                    "join_dram",
                    16e6,
                    700_000,
                    0,
                    Some(formed_resources(32, 0, 4)),
                    None,
                    vec![],
                    &[],
                ),
                make_prod_alt(
                    "join_vec",
                    112e6,
                    100_000,
                    0,
                    Some(formed_resources(32, 0, 4)),
                    None,
                    vec![],
                    &[],
                ),
                make_prod_alt(
                    "join_mid",
                    64e6,
                    450_000,
                    300_000,
                    None,
                    None,
                    vec![],
                    &[],
                ),
            ],
        ));

        let mut total_nonparallel_certs = 0usize;
        let mut total_discards_checked = 0usize;

        for (staging_cap, cold_setup_us) in [
            (Some(8192u64), 1.0f64),
            (Some(2048u64), 1.0f64),
            (Some(8192u64), 12.0f64),
        ] {
            let coupling = JointCouplingConfig {
                max_host_staging_bytes: staging_cap,
                opening_policies: vec![
                    JointOpeningPolicy {
                        target: open_warm.clone(),
                        max_staging_bytes: Some(8192),
                        opening_setup_us: 0.0,
                        staging_setup_us_per_byte: 0.0,
                    },
                    JointOpeningPolicy {
                        target: open_cold.clone(),
                        max_staging_bytes: Some(8192),
                        opening_setup_us: cold_setup_us,
                        staging_setup_us_per_byte: 0.0,
                    },
                ],
                pinned_opening: None,
                keep_k: 2,
                record_discards: true,
            };

            let reference = brute_force_full_product_oracle(
                &nodes,
                &predecessors,
                &physics,
                &resources,
                &coupling,
                &offers,
            );
            assert!(
                reference.len() >= 2,
                "expected at least 2 feasible complete plans"
            );

            let config = GlobalSearchConfig {
                predecessors: Some(&predecessors),
                ..Default::default()
            };

            // 1. Direct production S5 entry point.
            let joint = search_optimal_joint_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                &coupling,
                |ctx| {
                    let matching = offers
                        .iter()
                        .find(|(pos, _)| pos.as_slice() == ctx.node_positions)
                        .map(|(_, alts)| {
                            alts.iter()
                                .cloned()
                                .map(|a| {
                                    let id = a.alternative.physical_spec.id.clone();
                                    (a, id)
                                })
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    Ok(RegionProposals::from(matching))
                },
            )
            .expect("production S5 joint search must succeed");

            // Exact #1 and #2 agreement with brute-force full-product oracle!
            let got_1 = (
                joint.winner.certified_makespan_ps,
                witness_signature(&joint.winner.action_word, &joint.arena),
            );
            let runner = joint
                .runner_up
                .as_ref()
                .expect("runner-up (#2) must be returned");
            let got_2 = (
                runner.certified_makespan_ps,
                witness_signature(&runner.action_word, &joint.arena),
            );
            assert_eq!(
                got_1, reference[0],
                "production S5 #1 winner disagrees with brute-force oracle (cap={staging_cap:?}, cold_setup={cold_setup_us})"
            );
            assert_eq!(
                got_2.0, reference[1].0,
                "production S5 #2 runner-up makespan disagrees with brute-force oracle (cap={staging_cap:?}, cold_setup={cold_setup_us})"
            );
            assert_ne!(got_2.1, got_1.1, "runner-up (#2) must be distinct from winner (#1)");
            assert!(
                reference.iter().any(|r| r == &got_2),
                "production S5 #2 runner-up {got_2:?} not among brute-force tied #2 plans at {} ps (cap={staging_cap:?}, cold_setup={cold_setup_us})",
                reference[1].0
            );

            // Independently verify every emitted RayCoverCertificate!
            assert!(joint.verify_all_certificates());
            for entry in &joint.certificates {
                for (removed_dir, cert) in &entry.certificates {
                    assert!(
                        verify_cover_certificate(removed_dir, &entry.directions, cert),
                        "RayCoverCertificate failed independent verification at {:?}",
                        entry.state
                    );
                }
            }
            total_nonparallel_certs += joint.stats.nonparallel_redundant;

            // Independently verify every discarded prefix has 2 concrete surviving witnesses.
            for discard in &joint.discarded {
                assert_eq!(discard.witnesses.len(), 2);
                for (w_off, w_word) in &discard.witnesses {
                    assert!(
                        (*w_off, w_word) < (discard.offset, &discard.word),
                        "surviving witness must strictly precede discarded prefix"
                    );
                }
                total_discards_checked += 1;
            }

            // 2. Also exercise the clean S5 hook inside `search_optimal_partition_plan_with_challenger`!
            let coupled_config = GlobalSearchConfig {
                predecessors: Some(&predecessors),
                joint_coupling: Some(&coupling),
                ..Default::default()
            };
            let (global_res, win_ids, challenger) = search_optimal_partition_plan_with_challenger(
                &nodes,
                &physics,
                &resources,
                &coupled_config,
                |ctx| {
                    let matching = offers
                        .iter()
                        .find(|(pos, _)| pos.as_slice() == ctx.node_positions)
                        .map(|(_, alts)| {
                            alts.iter()
                                .cloned()
                                .map(|a| {
                                    let id = a.alternative.physical_spec.id.clone();
                                    (a, id)
                                })
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    Ok(RegionProposals::from(matching))
                },
                &|_, a, _, b| a == b,
            )
            .expect("coupled search_optimal_partition_plan_with_challenger must succeed");

            let proof = global_res
                .joint_proof
                .as_ref()
                .expect("GlobalPartitionSearchResult must carry JointFactoredProof");
            assert!(proof.verify_all_certificates());
            assert_eq!(proof.certified_makespan_ps, reference[0].0);
            assert_eq!(proof.runner_up_makespan_ps, Some(reference[1].0));
            let expected_win_ids: Vec<String> =
                reference[0].1.iter().map(|(_, id, ..)| id.clone()).collect();
            assert_eq!(win_ids, expected_win_ids);
            let chal = challenger.expect("coupled challenger (#2) must be populated");
            let chal_ids: Vec<String> = chal.regions.iter().map(|(_, id)| id.clone()).collect();
            let tied_chal_ids: Vec<Vec<String>> = reference
                .iter()
                .filter(|(ps, _)| *ps == reference[1].0)
                .map(|(_, sig)| sig.iter().map(|(_, id, ..)| id.clone()).collect())
                .collect();
            assert!(
                tied_chal_ids.contains(&chal_ids),
                "coupled challenger {chal_ids:?} must be one of the brute-force #2 plans {tied_chal_ids:?}"
            );
        }

        assert!(
            total_nonparallel_certs > 0,
            "expected non-trivial non-parallel RayCoverCertificates in production joint search"
        );
        assert!(
            total_discards_checked > 0,
            "expected non-trivial forward quotient discards with surviving witnesses"
        );
    }

    #[test]
    fn s5_production_loaded_vs_fresh_offer_snapshots_flip_joint_optimum() {
        let physics = prod_calibrated_physics();
        let resources = ResourceGraph::from_physics(&physics);

        let v0 = RegionValueId(200);
        let v1 = RegionValueId(201);
        let nodes = vec![
            make_step_node(
                0,
                "qkv_proj",
                None,
                OpBarrierFlags::default(),
                vec![],
                vec![make_port("qkv", v0, 2048)],
            ),
            make_step_node(
                1,
                "attn_reduce",
                None,
                OpBarrierFlags {
                    has_collective: true,
                    ..Default::default()
                },
                vec![make_port("qkv", v0, 2048)],
                vec![make_port("attn", v1, 2048)],
            ),
            make_step_node(
                2,
                "out_mlp",
                None,
                OpBarrierFlags::default(),
                vec![make_port("attn", v1, 2048)],
                vec![],
            ),
        ];
        let predecessors = vec![vec![], vec![0], vec![1]];
        let open = make_two_route_opening(0x30, 4096, 5.0, 4.0, 2.0, 10.0);
        let routes = allreduce_routes(&open, 2048);

        let coupling = JointCouplingConfig {
            max_host_staging_bytes: Some(4096),
            opening_policies: vec![JointOpeningPolicy {
                target: open.clone(),
                max_staging_bytes: Some(4096),
                opening_setup_us: 0.0,
                staging_setup_us_per_byte: 0.0,
            }],
            pinned_opening: None,
            keep_k: 2,
            record_discards: true,
        };
        let config = GlobalSearchConfig {
            predecessors: Some(&predecessors),
            ..Default::default()
        };

        // Snapshot A (Fresh / unformed): `qkv_fast_fresh` has lower flops & 0 SMEM.
        // Snapshot B (Loaded driver formation feedback): `qkv_fast_loaded` carries
        // `FormedKernelResources` with 48 KiB SMEM (inducing real workgroup traffic
        // via `FormedKernelResources::apply`!) AND `qkv_alt_loaded` stays lean (0 SMEM),
        // flipping the certified #1 winner!
        // Snapshot C (Mixed fresh + loaded in one joint search): both compete directly.
        let fresh_offers = vec![
            (
                vec![0],
                vec![
                    make_prod_alt("qkv_cand_a", 16e6, 200_000, 0, None, None, vec![], &["qkv"]),
                    make_prod_alt("qkv_cand_b", 48e6, 200_000, 0, None, None, vec![], &["qkv"]),
                ],
            ),
            (
                vec![1],
                vec![
                    make_prod_alt(
                        "attn_staged",
                        32e6,
                        200_000,
                        0,
                        None,
                        Some(routes[0].clone()),
                        vec![],
                        &["attn"],
                    ),
                    make_prod_alt(
                        "attn_bulk",
                        32e6,
                        200_000,
                        0,
                        None,
                        Some(routes[1].clone()),
                        vec![],
                        &["attn"],
                    ),
                ],
            ),
            (
                vec![2],
                vec![
                    make_prod_alt("mlp_dram", 16e6, 400_000, 0, None, None, vec![], &[]),
                    make_prod_alt("mlp_vec", 80e6, 100_000, 0, None, None, vec![], &[]),
                ],
            ),
        ];

        // Loaded snapshot: driver formation reveals `qkv_cand_a` actually allocates
        // 48 KiB shared memory + 128 regs + low residency (max_blocks_per_sm = 1),
        // and its real formed workgroup traffic + slower launch flips #1 to `qkv_cand_b`!
        let heavy_loaded = formed_resources(128, 48 * 1024, 1);
        let lean_loaded = formed_resources(32, 0, 4);
        let mut qkv_a_formed = make_prod_alt(
            "qkv_cand_a",
            16e6,
            200_000,
            0,
            Some(heavy_loaded),
            None,
            vec![],
            &["qkv"],
        );
        // Large formed CTA grid amplifies formed shared-memory traffic cleanly.
        qkv_a_formed.launch_units[0]
            .launch_payload
            .physical_spec
            .estimated_grid = [64, 1, 1];
        qkv_a_formed.alternative.physical_spec.estimated_grid = [64, 1, 1];

        let loaded_offers = vec![
            (
                vec![0],
                vec![
                    qkv_a_formed.clone(),
                    make_prod_alt(
                        "qkv_cand_b",
                        48e6,
                        200_000,
                        0,
                        Some(lean_loaded),
                        None,
                        vec![],
                        &["qkv"],
                    ),
                ],
            ),
            (
                vec![1],
                vec![
                    make_prod_alt(
                        "attn_staged",
                        32e6,
                        200_000,
                        0,
                        Some(lean_loaded),
                        Some(routes[0].clone()),
                        vec![],
                        &["attn"],
                    ),
                    make_prod_alt(
                        "attn_bulk",
                        32e6,
                        200_000,
                        0,
                        Some(lean_loaded),
                        Some(routes[1].clone()),
                        vec![],
                        &["attn"],
                    ),
                ],
            ),
            (
                vec![2],
                vec![
                    make_prod_alt("mlp_dram", 16e6, 400_000, 0, Some(lean_loaded), None, vec![], &[]),
                    make_prod_alt("mlp_vec", 80e6, 100_000, 0, Some(lean_loaded), None, vec![], &[]),
                ],
            ),
        ];

        let mixed_offers = vec![
            (
                vec![0],
                vec![
                    qkv_a_formed,
                    make_prod_alt(
                        "qkv_cand_b_loaded",
                        48e6,
                        200_000,
                        0,
                        Some(lean_loaded),
                        None,
                        vec![],
                        &["qkv"],
                    ),
                    make_prod_alt(
                        "qkv_cand_c_fresh",
                        32e6,
                        200_000,
                        0,
                        None,
                        None,
                        vec![],
                        &["qkv"],
                    ),
                ],
            ),
            loaded_offers[1].clone(),
            loaded_offers[2].clone(),
        ];

        let mut winners_node0 = Vec::new();
        for (label, offers) in [
            ("fresh", &fresh_offers),
            ("loaded", &loaded_offers),
            ("mixed", &mixed_offers),
        ] {
            let reference = brute_force_full_product_oracle(
                &nodes,
                &predecessors,
                &physics,
                &resources,
                &coupling,
                offers,
            );
            let joint = search_optimal_joint_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                &coupling,
                |ctx| {
                    let matching = offers
                        .iter()
                        .find(|(pos, _)| pos.as_slice() == ctx.node_positions)
                        .map(|(_, alts)| {
                            alts.iter()
                                .cloned()
                                .map(|a| (a, ()))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    Ok(RegionProposals::from(matching))
                },
            )
            .unwrap_or_else(|e| panic!("{label}: S5 joint search failed: {e:?}"));

            assert!(joint.verify_all_certificates());
            let got_1 = (
                joint.winner.certified_makespan_ps,
                witness_signature(&joint.winner.action_word, &joint.arena),
            );
            let got_2 = (
                joint.runner_up.as_ref().unwrap().certified_makespan_ps,
                witness_signature(&joint.runner_up.as_ref().unwrap().action_word, &joint.arena),
            );
            assert_eq!(got_1, reference[0], "{label}: #1 mismatch against brute-force");
            assert_eq!(got_2, reference[1], "{label}: #2 mismatch against brute-force");
            winners_node0.push(got_1.1[0].1.clone());
        }

        // Fresh picks `qkv_cand_a`, loaded formation feedback flips #1 to `qkv_cand_b`,
        // and mixed selects `qkv_cand_c_fresh` while retaining `qkv_cand_b_loaded` as #2!
        assert_eq!(winners_node0[0], "qkv_cand_a");
        assert_eq!(winners_node0[1], "qkv_cand_b");
        assert_eq!(winners_node0[2], "qkv_cand_c_fresh");
    }

    #[test]
    fn s5_production_noncontiguous_order_ideal_cuts_beat_contiguous_intervals() {
        let physics = prod_calibrated_physics();
        let resources = ResourceGraph::from_physics(&physics);

        // 4-node DAG with noncontiguous horizontal siblings:
        //   0 (wire v0) -> 1
        //   2 (wire v1) -> 3
        //   (0, 2) share input key "shared_x" -> legal noncontiguous region [0, 2]!
        //   (1, 3) share input key "shared_y" -> legal noncontiguous region [1, 3]!
        let v0 = RegionValueId(300);
        let v1 = RegionValueId(301);
        let nodes = vec![
            make_step_node(
                0,
                "gate_a",
                Some("shared_x"),
                OpBarrierFlags::default(),
                vec![],
                vec![make_port("a_out", v0, 4096)],
            ),
            make_step_node(
                1,
                "down_a",
                Some("shared_y"),
                OpBarrierFlags::default(),
                vec![make_port("a_in", v0, 4096)],
                vec![],
            ),
            make_step_node(
                2,
                "gate_b",
                Some("shared_x"),
                OpBarrierFlags::default(),
                vec![],
                vec![make_port("b_out", v1, 4096)],
            ),
            make_step_node(
                3,
                "down_b",
                Some("shared_y"),
                OpBarrierFlags::default(),
                vec![make_port("b_in", v1, 4096)],
                vec![],
            ),
        ];
        let predecessors = vec![vec![], vec![0], vec![], vec![2]];
        let open = make_two_route_opening(0x40, 8192, 4.0, 4.0, 2.0, 12.0);
        let routes = allreduce_routes(&open, 4096);
        let loaded = Some(formed_resources(32, 0, 4));

        // Noncontiguous fused regions [0, 2] and [1, 3] halve DRAM reads via shared
        // input reuse and combine the collective exchange on [1, 3], strictly beating
        // every contiguous partition ([0,1]+[2,3] or all singletons)!
        let offers: Vec<(Vec<usize>, Vec<RegionAlternative>)> = vec![
            (
                vec![0],
                vec![make_prod_alt("s0", 16e6, 500_000, 0, loaded, None, vec![], &["a_out"])],
            ),
            (
                vec![1],
                vec![make_prod_alt(
                    "s1",
                    16e6,
                    500_000,
                    0,
                    loaded,
                    Some(routes[0].clone()),
                    vec![],
                    &[],
                )],
            ),
            (
                vec![2],
                vec![make_prod_alt("s2", 16e6, 500_000, 0, loaded, None, vec![], &["b_out"])],
            ),
            (
                vec![3],
                vec![make_prod_alt(
                    "s3",
                    16e6,
                    500_000,
                    0,
                    loaded,
                    Some(routes[0].clone()),
                    vec![],
                    &[],
                )],
            ),
            (
                vec![0, 1],
                vec![make_prod_alt(
                    "contig_01",
                    32e6,
                    900_000,
                    0,
                    loaded,
                    Some(routes[1].clone()),
                    vec![],
                    &[],
                )],
            ),
            (
                vec![2, 3],
                vec![make_prod_alt(
                    "contig_23",
                    32e6,
                    900_000,
                    0,
                    loaded,
                    Some(routes[1].clone()),
                    vec![],
                    &[],
                )],
            ),
            (
                vec![0, 2],
                vec![make_prod_alt(
                    "noncontig_02_shared_x",
                    24e6,
                    550_000,
                    0,
                    loaded,
                    None,
                    vec![],
                    &["e0_a_out", "e1_b_out"],
                )],
            ),
            (
                vec![1, 3],
                vec![
                    make_prod_alt(
                        "noncontig_13_bulk",
                        24e6,
                        550_000,
                        0,
                        loaded,
                        Some(routes[1].clone()),
                        vec![],
                        &[],
                    ),
                    make_prod_alt(
                        "noncontig_13_staged",
                        24e6,
                        550_000,
                        0,
                        loaded,
                        Some(routes[0].clone()),
                        vec![],
                        &[],
                    ),
                ],
            ),
        ];

        let coupling = JointCouplingConfig {
            max_host_staging_bytes: Some(8192),
            opening_policies: vec![],
            pinned_opening: None,
            keep_k: 2,
            record_discards: true,
        };
        let config = GlobalSearchConfig {
            predecessors: Some(&predecessors),
            ..Default::default()
        };

        let reference = brute_force_full_product_oracle(
            &nodes,
            &predecessors,
            &physics,
            &resources,
            &coupling,
            &offers,
        );
        let joint = search_optimal_joint_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &config,
            &coupling,
            |ctx| {
                let matching = offers
                    .iter()
                    .find(|(pos, _)| pos.as_slice() == ctx.node_positions)
                    .map(|(_, alts)| alts.iter().cloned().map(|a| (a, ())).collect::<Vec<_>>())
                    .unwrap_or_default();
                Ok(RegionProposals::from(matching))
            },
        )
        .expect("noncontiguous order-ideal S5 joint search must succeed");

        assert!(joint.verify_all_certificates());
        let got_1 = (
            joint.winner.certified_makespan_ps,
            witness_signature(&joint.winner.action_word, &joint.arena),
        );
        let got_2 = (
            joint.runner_up.as_ref().unwrap().certified_makespan_ps,
            witness_signature(&joint.runner_up.as_ref().unwrap().action_word, &joint.arena),
        );
        assert_eq!(got_1, reference[0], "noncontiguous #1 mismatch");
        assert_eq!(got_2, reference[1], "noncontiguous #2 mismatch");

        // Prove the winner actually uses the noncontiguous cuts [0, 2] and [1, 3]
        // and strictly beats the best contiguous-interval partition!
        let winning_groups: Vec<Vec<usize>> = joint
            .winner
            .action_word
            .iter()
            .map(|a| a.positions.clone())
            .collect();
        assert_eq!(winning_groups, vec![vec![0, 2], vec![1, 3]]);

        let best_contiguous_ps = reference
            .iter()
            .filter(|(_, sig)| {
                sig.iter()
                    .all(|(pos, ..)| pos[0] + pos.len() == pos[pos.len() - 1] + 1)
            })
            .map(|(ps, _)| *ps)
            .min()
            .expect("at least one contiguous partition exists");
        assert!(
            joint.winner.certified_makespan_ps < best_contiguous_ps,
            "noncontiguous [0,2]+[1,3] ({} ps) must strictly beat best contiguous partition ({best_contiguous_ps} ps)",
            joint.winner.certified_makespan_ps
        );
    }

    #[test]
    fn s5_production_negative_controls_dropped_state_wrong_opening_and_missing_rates() {
        let physics = prod_calibrated_physics();
        let resources = ResourceGraph::from_physics(&physics);
        let loaded = Some(formed_resources(32, 0, 4));

        // --------------------------------------------------------------------
        // Negative Control A: Dropping a non-dominated state (naive scalar
        // makespan top-1 pruning) misses the true optimum that the production
        // factored pullback basis preserves!
        //
        // Node 0 (prefix, independent of Node 1's DRAM queue? No, shares DRAM
        // and VectorF32 queues with Node 1!):
        //   - Prefix A (`dram_cheap_now`): DRAM = 600KB (6us), Vec = 16M (1us) -> scalar makespan = 6us!
        //   - Prefix B (`vec_higher_now`): DRAM = 100KB (1us), Vec = 112M (7us) -> scalar makespan = 7us!
        // Suffix Node 1 (independent of Node 0, runs concurrently with Node 0's
        // non-DRAM work, heavy on DRAM = 1_000KB = 10us):
        //   - Under Prefix A: DRAM = 6 + 10 = 16us, Vec = 1us -> total = 16us!
        //   - Under Prefix B: DRAM = 1 + 10 = 11us, Vec = 7us -> total = 11us!
        // A naive scalar pruner that keeps only the lowest current makespan at
        // ideal {0} drops Prefix B (7us > 6us) and gets 16us instead of 11us!
        // --------------------------------------------------------------------
        {
            let nodes = vec![
                make_step_node(0, "prefix_op", None, OpBarrierFlags::default(), vec![], vec![]),
                make_step_node(1, "suffix_dram", None, OpBarrierFlags::default(), vec![], vec![]),
            ];
            // Standalone sequential order (`predecessors: None`) forces ideal {0} -> {0, 1}.
            let offers = vec![
                (
                    vec![0],
                    vec![
                        make_prod_alt("prefix_a_dram", 16e6, 600_000, 0, loaded, None, vec![], &[]),
                        make_prod_alt("prefix_b_vec", 112e6, 100_000, 0, loaded, None, vec![], &[]),
                    ],
                ),
                (
                    vec![1],
                    vec![make_prod_alt("suffix_dram", 0.0, 1_000_000, 0, loaded, None, vec![], &[])],
                ),
            ];
            let coupling = JointCouplingConfig::default();
            let config = GlobalSearchConfig::default();

            let joint = search_optimal_joint_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                &coupling,
                |ctx| {
                    let matching = offers
                        .iter()
                        .find(|(pos, _)| pos.as_slice() == ctx.node_positions)
                        .map(|(_, alts)| alts.iter().cloned().map(|a| (a, ())).collect::<Vec<_>>())
                        .unwrap_or_default();
                    Ok(RegionProposals::from(matching))
                },
            )
            .expect("S5 joint search must succeed");

            // Production factored solver preserves Prefix B and wins at 11us (vs 16us for Prefix A)!
            assert!(joint.verify_all_certificates());
            let winner_p0 = joint.arena.get(joint.winner.action_word[0].alternative_id);
            let runner_p0 = joint
                .arena
                .get(joint.runner_up.as_ref().unwrap().action_word[0].alternative_id);
            assert_eq!(winner_p0.alternative.physical_spec.id, "prefix_b_vec");
            assert_eq!(runner_p0.alternative.physical_spec.id, "prefix_a_dram");
            assert!(
                joint.winner.certified_makespan_ps
                    < joint.runner_up.as_ref().unwrap().certified_makespan_ps
            );

            // Confirm the negative control: if Prefix B were dropped at cut {0}
            // (because its standalone makespan 7us > Prefix A's 6us), the best
            // achievable cost degrades strictly to 16us!
            let prefix_a_alone = search_optimal_joint_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                &coupling,
                |ctx| match ctx.node_positions {
                    [0] => Ok(RegionProposals::from(vec![(offers[0].1[0].clone(), ())])),
                    [1] => Ok(RegionProposals::from(vec![(offers[1].1[0].clone(), ())])),
                    _ => Ok(RegionProposals::from(vec![])),
                },
            )
            .expect("dropped-state control must succeed");
            assert_eq!(
                prefix_a_alone.winner.certified_makespan_ps,
                joint.runner_up.as_ref().unwrap().certified_makespan_ps
            );
            assert!(
                joint.winner.certified_makespan_ps < prefix_a_alone.winner.certified_makespan_ps,
                "dropping non-dominated state must strictly degrade optimum"
            );
        }

        // --------------------------------------------------------------------
        // Negative Control B: Wrong collective opening & staging budget cap.
        // --------------------------------------------------------------------
        {
            let v0 = RegionValueId(400);
            let coll = OpBarrierFlags {
                has_collective: true,
                ..Default::default()
            };
            let nodes = vec![
                make_step_node(0, "ar_0", None, coll, vec![], vec![make_port("m0", v0, 4096)]),
                make_step_node(1, "ar_1", None, coll, vec![make_port("m0", v0, 4096)], vec![]),
            ];
            let predecessors = vec![vec![], vec![0]];
            let open_fast = make_two_route_opening(0x50, 8192, 3.0, 10.0, 1.5, 20.0);
            let open_slow = make_two_route_opening(0x60, 8192, 12.0, 2.0, 8.0, 4.0);
            let fast_routes = allreduce_routes(&open_fast, 4096);
            let slow_routes = allreduce_routes(&open_slow, 4096);

            let propose = |ctx: &seismic_schedule::planning::partition::RegionCandidateContext<'_>| {
                let out_ports: &[&str] = if ctx.node_positions == [0] { &["m0"] } else { &[] };
                let mut alts = Vec::new();
                for (tag, routes) in [("fast", &fast_routes), ("slow", &slow_routes)] {
                    for (ri, r) in routes.iter().enumerate() {
                        alts.push((
                            make_prod_alt(
                                &format!("n{}_{tag}_r{ri}", ctx.node_positions[0]),
                                16e6,
                                100_000,
                                0,
                                loaded,
                                Some(r.clone()),
                                vec![],
                                out_ports,
                            ),
                            (),
                        ));
                    }
                }
                Ok(RegionProposals::from(alts))
            };

            let config = GlobalSearchConfig {
                predecessors: Some(&predecessors),
                ..Default::default()
            };

            // Unpinned joint search selects `open_fast` bulk route.
            let joint_open = search_optimal_joint_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                &JointCouplingConfig::default(),
                propose,
            )
            .expect("unpinned multi-opening search must succeed");

            // Pinning the wrong opening (`open_slow`) strictly worsens optimum!
            let wrong_open = search_optimal_joint_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                &JointCouplingConfig {
                    pinned_opening: Some(open_slow.clone()),
                    ..Default::default()
                },
                propose,
            )
            .expect("pinned slow opening must still be feasible");
            assert!(
                joint_open.winner.certified_makespan_ps < wrong_open.winner.certified_makespan_ps,
                "wrong collective opening must strictly degrade certified optimum"
            );

            // Setting global staging budget to 0 forbids Bulk (4096B) and forces Staged (0B extra)!
            let zero_bulk_cap = search_optimal_joint_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                &JointCouplingConfig {
                    max_host_staging_bytes: Some(0),
                    ..Default::default()
                },
                propose,
            )
            .expect("staged route must succeed under zero bulk staging cap");
            assert_eq!(zero_bulk_cap.winner.peak_staging_bytes, 0);
            assert!(
                joint_open.winner.certified_makespan_ps
                    < zero_bulk_cap.winner.certified_makespan_ps,
                "disallowing bulk backing under tight staging cap must switch to slower staged route"
            );
        }

        // --------------------------------------------------------------------
        // Negative Control C: Missing calibrated service rate MUST fail cleanly
        // with a typed PartitionError (zero silent `.unwrap_or` fallback!).
        // --------------------------------------------------------------------
        {
            let nodes = vec![make_step_node(
                0,
                "uncalibrated_mma",
                None,
                OpBarrierFlags::default(),
                vec![],
                vec![],
            )];
            let mut bad_alt = make_prod_alt("mma_unpriced", 64e6, 0, 0, loaded, None, vec![], &[]);
            bad_alt.launch_units[0]
                .launch_payload
                .physical_spec
                .instruction_demand
                .unresolved |= MissingServiceRates::MOVEMENT_ACCESS;

            let coupling = JointCouplingConfig::default();
            let config = GlobalSearchConfig {
                joint_coupling: Some(&coupling),
                ..Default::default()
            };
            let err = search_optimal_partition_plan_with_resources(
                &nodes,
                &physics,
                &resources,
                &config,
                |_| Ok(RegionProposals::from(vec![(bad_alt.clone(), ())])),
            )
            .expect_err("uncalibrated matrix service MUST fail cleanly in S5 joint search");
            assert!(
                matches!(&err, PartitionError::InvalidProposal { detail } if detail.contains("uncalibrated service rates")),
                "expected typed uncalibrated-rate PartitionError, got {err:?}"
            );
        }
    }
}
