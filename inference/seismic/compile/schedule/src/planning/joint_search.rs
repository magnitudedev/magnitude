//! Exact factored joint search (`S5`): discrete-quotient + vector-clock /
//! max-plus pullback solver coupling placement cuts, order ideals, collective
//! routes/openings, and shared services.
//!
//! # Mathematical contract
//!
//! Given a finite acyclic choice graph with discrete states `q`, reconstructible
//! physical actions `e`, and exact integer vector-clock coordinates `x` updated
//! by max-plus affine maps `x'[i] = max_j(M_e[i, j] + x[j])` with terminal
//! objective `max_j(t[j] + x[j])`:
//!
//! 1. **Backward pullback pass**: pulls terminal rows back through every
//!    enabled transition `(r M)[j] = max_i(r[i] + M[i, j])` and removes
//!    parallel copies and rows expressible as componentwise maxima of shifted
//!    retained generators. Every removed non-parallel direction carries an
//!    explicit [`RayCoverCertificate`] independently verified against the
//!    retained generator set.
//! 2. **Forward quotient pass**: evaluates the retained generators at each
//!    reachable discrete state `q` to obtain `v = B(q) x`, normalizes to the
//!    minimal canonical key `(q, v - max(v))`, and retains the best `k`
//!    prefixes (ordered by `(max(v), word)`) per equivalence key. For `k = 2`,
//!    this returns the exact first two distinct complete words without listing
//!    complete programs.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;

// ============================================================================
// Exact Max-Plus Semiring & Ray-Dominance Elimination
// ============================================================================

/// Exact max-plus affine row vector over `Z ∪ {-∞}`.
///
/// `None` represents `-∞` (absent / unreachable coordinate). Because Rust's
/// `Ord` for `Option<i64>` orders `None < Some(x)` for all `x`, standard `max`
/// implements exact max-plus addition `⊕`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaxPlusRow {
    entries: Vec<Option<i64>>,
}

impl MaxPlusRow {
    /// Construct a row from explicit max-plus entries.
    pub fn new(entries: Vec<Option<i64>>) -> Self {
        Self { entries }
    }

    /// Construct a row with all finite entries equal to `value`.
    pub fn constant(dim: usize, value: i64) -> Self {
        Self {
            entries: vec![Some(value); dim],
        }
    }

    /// Construct the all-`-∞` row of length `dim`.
    pub fn neg_inf(dim: usize) -> Self {
        Self {
            entries: vec![None; dim],
        }
    }

    /// Construct the `i`-th identity row (`0` at `i`, `-∞` elsewhere).
    pub fn unit(dim: usize, index: usize) -> Self {
        assert!(index < dim, "unit index {index} out of bounds for dim {dim}");
        let mut entries = vec![None; dim];
        entries[index] = Some(0);
        Self { entries }
    }

    /// Coordinate dimension of this row.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether this row has zero coordinates.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Raw entry slice.
    pub fn entries(&self) -> &[Option<i64>] {
        &self.entries
    }

    /// Componentwise maximum (`⊕`) of a nonempty slice of equal-length rows.
    pub fn join(rows: &[&MaxPlusRow]) -> Self {
        assert!(!rows.is_empty(), "MaxPlusRow::join requires at least one row");
        let dim = rows[0].len();
        let mut out = vec![None; dim];
        for row in rows {
            assert_eq!(row.len(), dim, "row dimension mismatch in MaxPlusRow::join");
            for (dst, &src) in out.iter_mut().zip(row.entries.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
        }
        Self { entries: out }
    }

    /// Add `delta` to every finite coordinate (`-∞` remains `-∞`).
    pub fn shift(&self, delta: i64) -> Self {
        Self {
            entries: self
                .entries
                .iter()
                .map(|v| v.map(|x| x.checked_add(delta).expect("max-plus shift overflow")))
                .collect(),
        }
    }

    /// Evaluate `max_j (self[j] + clocks[j])` over finite entries of `self`.
    pub fn dot(&self, clocks: &[i64]) -> i64 {
        assert_eq!(
            self.entries.len(),
            clocks.len(),
            "clock vector dimension mismatch in MaxPlusRow::dot"
        );
        self.entries
            .iter()
            .zip(clocks.iter())
            .filter_map(|(&a, &b)| a.map(|x| x.checked_add(b).expect("max-plus dot overflow")))
            .max()
            .expect("MaxPlusRow::dot called on all--∞ row")
    }

    /// Maximum finite entry of this row (`None` iff all entries are `-∞`).
    pub fn max_finite(&self) -> Option<i64> {
        self.entries.iter().copied().flatten().max()
    }

    /// Normalize a row by subtracting its maximum finite entry, returning
    /// `(max_val, normalized_row)`.
    pub fn normalized(&self) -> (i64, Self) {
        let max_val = self
            .max_finite()
            .expect("cannot normalize an all--∞ max-plus row");
        (max_val, self.shift(-max_val))
    }

    /// Largest scalar shift `d` such that `generator + d <= target`
    /// componentwise (`None` represents `-∞`, i.e., no finite shift fits).
    ///
    /// A finite coordinate in `generator` over an absent (`-∞`) coordinate in
    /// `target` forces the residual to `-∞` (`None`).
    pub fn residual(generator: &Self, target: &Self) -> Option<i64> {
        assert_eq!(
            generator.len(),
            target.len(),
            "row dimension mismatch in MaxPlusRow::residual"
        );
        let mut min_gap: Option<i64> = None;
        for (&g, &t) in generator.entries.iter().zip(target.entries.iter()) {
            if let Some(gv) = g {
                let tv = t?;
                let gap = tv.checked_sub(gv).expect("max-plus residual overflow");
                min_gap = Some(match min_gap {
                    Some(cur) => cur.min(gap),
                    None => gap,
                });
            }
        }
        min_gap
    }
}

/// Normalize a finite integer vector by subtracting its maximum coordinate,
/// returning `(max_val, normalized_vec)`.
pub fn normalize_values(values: &[i64]) -> (i64, Vec<i64>) {
    let max_val = *values
        .iter()
        .max()
        .expect("cannot normalize an empty value vector");
    let norm = values
        .iter()
        .map(|&v| v.checked_sub(max_val).expect("normalize_values overflow"))
        .collect();
    (max_val, norm)
}

/// Square max-plus transfer matrix `M` (`dim × dim`).
///
/// Row `i` defines the update `x'[i] = max_j (M[i, j] + x[j])`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MaxPlusMatrix {
    rows: Vec<MaxPlusRow>,
}

impl MaxPlusMatrix {
    /// Construct a `dim × dim` matrix from its rows.
    pub fn new(rows: Vec<MaxPlusRow>) -> Self {
        let dim = rows.len();
        for row in &rows {
            assert_eq!(row.len(), dim, "MaxPlusMatrix must be square");
        }
        Self { rows }
    }

    /// `dim × dim` max-plus identity matrix (`0` on diagonal, `-∞` elsewhere).
    pub fn identity(dim: usize) -> Self {
        let rows = (0..dim).map(|i| MaxPlusRow::unit(dim, i)).collect();
        Self { rows }
    }

    /// Matrix dimension.
    pub fn dim(&self) -> usize {
        self.rows.len()
    }

    /// Borrow matrix rows.
    pub fn rows(&self) -> &[MaxPlusRow] {
        &self.rows
    }

    /// Forward vector-clock update `x' = M x`.
    pub fn apply(&self, clocks: &[i64]) -> Vec<i64> {
        self.rows.iter().map(|row| row.dot(clocks)).collect()
    }

    /// Backward row pullback `(r M)[j] = max_i (r[i] + M[i, j])`.
    pub fn prepend(&self, row: &MaxPlusRow) -> MaxPlusRow {
        assert_eq!(
            row.len(),
            self.rows.len(),
            "row dimension mismatch in MaxPlusMatrix::prepend"
        );
        let dim = self.rows.len();
        let mut out = vec![None; dim];
        for (m_row, &dt) in self.rows.iter().zip(row.entries.iter()) {
            if let Some(shift) = dt {
                for (dst, &src) in out.iter_mut().zip(m_row.entries.iter()) {
                    if let Some(v) = src {
                        let cand = Some(v.checked_add(shift).expect("max-plus prepend overflow"));
                        if cand > *dst {
                            *dst = cand;
                        }
                    }
                }
            }
        }
        MaxPlusRow::new(out)
    }
}

/// Explicit reconstruction certificate proving that a target ray equals the
/// componentwise maximum of shifted retained generators:
/// `target = ⊕_{(idx, shift) ∈ terms} (basis[idx] + shift)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RayCoverCertificate {
    /// Pairs `(generator_index, shift)` whose shifted componentwise maximum
    /// attains the target ray on every coordinate.
    pub terms: Vec<(usize, i64)>,
}

/// Test whether `target` is covered by `basis`, returning an explicit
/// [`RayCoverCertificate`] if and only if the greatest individually admissible
/// shifts attain `target` on every coordinate.
pub fn covers(target: &MaxPlusRow, basis: &[MaxPlusRow]) -> Option<RayCoverCertificate> {
    if basis.is_empty() {
        return None;
    }
    let dim = target.len();
    let mut terms = Vec::new();
    let mut attained = vec![None; dim];
    for (idx, b) in basis.iter().enumerate() {
        if let Some(d) = MaxPlusRow::residual(b, target) {
            terms.push((idx, d));
            for (dst, &src) in attained.iter_mut().zip(b.entries.iter()) {
                if let Some(v) = src {
                    let cand = Some(v.checked_add(d).expect("cover shift overflow"));
                    if cand > *dst {
                        *dst = cand;
                    }
                }
            }
        }
    }
    if !terms.is_empty() && attained == target.entries {
        Some(RayCoverCertificate { terms })
    } else {
        None
    }
}

/// Independently verify a [`RayCoverCertificate`] against `target` and `basis`.
pub fn verify_cover_certificate(
    target: &MaxPlusRow,
    basis: &[MaxPlusRow],
    cert: &RayCoverCertificate,
) -> bool {
    if cert.terms.is_empty() {
        return false;
    }
    let dim = target.len();
    let mut attained = vec![None; dim];
    for &(idx, d) in &cert.terms {
        let Some(b) = basis.get(idx) else {
            return false;
        };
        // Every shift must be admissible (b + d <= target).
        match MaxPlusRow::residual(b, target) {
            Some(max_d) if d <= max_d => {}
            _ => return false,
        }
        for (dst, &src) in attained.iter_mut().zip(b.entries.iter()) {
            if let Some(v) = src {
                let cand = Some(v.checked_add(d).expect("verify_cover_certificate overflow"));
                if cand > *dst {
                    *dst = cand;
                }
            }
        }
    }
    attained == target.entries
}

/// Reduced generator family at one discrete state, together with explicit
/// reconstruction certificates for every eliminated non-parallel direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReducedBasis {
    /// Retained actual suffix rows (ordered by canonical normalized direction).
    pub generators: Vec<MaxPlusRow>,
    /// Canonical normalized rays corresponding 1-to-1 with `generators`.
    pub directions: Vec<MaxPlusRow>,
    /// Verified reconstruction certificates `(removed_direction, certificate)`
    /// against `directions` for every non-parallel redundant ray.
    pub certificates: Vec<(MaxPlusRow, RayCoverCertificate)>,
    /// Total rows proposed before deduplication and ray elimination.
    pub proposed_count: usize,
    /// Rows removed as parallel copies of another proposed row.
    pub parallel_redundant_count: usize,
    /// Distinct normalized directions proved redundant by `directions`.
    pub nonparallel_redundant_count: usize,
}

impl ReducedBasis {
    /// Terminal single-row basis (no pullback reduction needed).
    pub fn terminal(row: MaxPlusRow) -> Self {
        let (_, dir) = row.normalized();
        Self {
            generators: vec![row],
            directions: vec![dir],
            certificates: Vec::new(),
            proposed_count: 0,
            parallel_redundant_count: 0,
            nonparallel_redundant_count: 0,
        }
    }

    /// Whether this state is dead (admits no legal suffix).
    pub fn is_empty(&self) -> bool {
        self.generators.is_empty()
    }

    /// Number of retained generators.
    pub fn len(&self) -> usize {
        self.generators.len()
    }

    /// Evaluate all retained generators on `clocks`.
    pub fn eval(&self, clocks: &[i64]) -> Vec<i64> {
        self.generators.iter().map(|g| g.dot(clocks)).collect()
    }
}

/// Exact extreme-ray extraction on a deduplicated slice of normalized rows.
///
/// For each coordinate `j`, a distinct normalized ray `b` touching `r[j]` from
/// below eliminates `r` as indispensable at `j`. After identifying parallel
/// rays this relation is transitive and antisymmetric, so simultaneous
/// elimination of rays covered in every finite coordinate is exact.
pub fn extreme_directions(unique_normalized: &[MaxPlusRow]) -> Vec<MaxPlusRow> {
    if unique_normalized.is_empty() {
        return Vec::new();
    }
    let dim = unique_normalized[0].len();
    let mut out = Vec::new();
    let mut gaps = vec![0i64; dim];
    let mut has_gap = vec![false; dim];

    for (r_idx, r) in unique_normalized.iter().enumerate() {
        if dim <= 64 {
            let full_mask: u64 = if dim == 64 {
                u64::MAX
            } else {
                (1u64 << dim) - 1
            };
            let mut touched: u64 = 0;
            for (i, &a) in r.entries.iter().enumerate() {
                if a.is_none() {
                    touched |= 1u64 << i;
                }
            }
            let mut covered = touched == full_mask;
            if !covered {
                for (b_idx, b) in unique_normalized.iter().enumerate() {
                    if b_idx == r_idx {
                        continue;
                    }
                    let mut min_gap: Option<i64> = None;
                    let mut eligible = true;
                    for i in 0..dim {
                        if let Some(c) = b.entries[i] {
                            let Some(a) = r.entries[i] else {
                                eligible = false;
                                break;
                            };
                            let g = a.checked_sub(c).expect("extreme_directions gap overflow");
                            gaps[i] = g;
                            has_gap[i] = true;
                            min_gap = Some(match min_gap {
                                Some(cur) => cur.min(g),
                                None => g,
                            });
                        } else {
                            has_gap[i] = false;
                        }
                    }
                    if !eligible {
                        continue;
                    }
                    let Some(d) = min_gap else {
                        continue;
                    };
                    for i in 0..dim {
                        if has_gap[i] && gaps[i] == d {
                            touched |= 1u64 << i;
                        }
                    }
                    if touched == full_mask {
                        covered = true;
                        break;
                    }
                }
            }
            if !covered {
                out.push(r.clone());
            }
        } else {
            let mut touched = vec![false; dim];
            let mut touched_count = 0usize;
            for (i, &a) in r.entries.iter().enumerate() {
                if a.is_none() {
                    touched[i] = true;
                    touched_count += 1;
                }
            }
            let mut covered = touched_count == dim;
            if !covered {
                for (b_idx, b) in unique_normalized.iter().enumerate() {
                    if b_idx == r_idx {
                        continue;
                    }
                    let mut min_gap: Option<i64> = None;
                    let mut eligible = true;
                    for i in 0..dim {
                        if let Some(c) = b.entries[i] {
                            let Some(a) = r.entries[i] else {
                                eligible = false;
                                break;
                            };
                            let g = a.checked_sub(c).expect("extreme_directions gap overflow");
                            gaps[i] = g;
                            has_gap[i] = true;
                            min_gap = Some(match min_gap {
                                Some(cur) => cur.min(g),
                                None => g,
                            });
                        } else {
                            has_gap[i] = false;
                        }
                    }
                    if !eligible {
                        continue;
                    }
                    let Some(d) = min_gap else {
                        continue;
                    };
                    for i in 0..dim {
                        if has_gap[i] && gaps[i] == d && !touched[i] {
                            touched[i] = true;
                            touched_count += 1;
                        }
                    }
                    if touched_count == dim {
                        covered = true;
                        break;
                    }
                }
            }
            if !covered {
                out.push(r.clone());
            }
        }
    }
    out.sort();
    out
}

/// Deduplicate parallel rays, extract the exact extreme generator family, and
/// independently certify every removed non-parallel direction.
pub fn reduce_generators(rows: &[MaxPlusRow]) -> ReducedBasis {
    if rows.is_empty() {
        return ReducedBasis {
            generators: Vec::new(),
            directions: Vec::new(),
            certificates: Vec::new(),
            proposed_count: 0,
            parallel_redundant_count: 0,
            nonparallel_redundant_count: 0,
        };
    }

    let mut rays: BTreeMap<MaxPlusRow, MaxPlusRow> = BTreeMap::new();
    for row in rows {
        let (_, norm) = row.normalized();
        rays.insert(norm, row.clone());
    }
    let unique_count = rays.len();
    let unique_dirs: Vec<MaxPlusRow> = rays.keys().cloned().collect();
    let directions = extreme_directions(&unique_dirs);
    let direction_set: BTreeSet<&MaxPlusRow> = directions.iter().collect();

    let generators: Vec<MaxPlusRow> = directions
        .iter()
        .map(|d| rays.get(d).expect("direction must exist in rays").clone())
        .collect();

    let mut certificates = Vec::with_capacity(unique_count.saturating_sub(directions.len()));
    for dir in &unique_dirs {
        if !direction_set.contains(dir) {
            let cert = covers(dir, &directions)
                .expect("invariant violation: eliminated direction not covered by final basis");
            assert!(
                verify_cover_certificate(dir, &directions, &cert),
                "invariant violation: generated cover certificate failed verification"
            );
            certificates.push((dir.clone(), cert));
        }
    }

    ReducedBasis {
        parallel_redundant_count: rows.len() - unique_count,
        nonparallel_redundant_count: unique_count - directions.len(),
        proposed_count: rows.len(),
        generators,
        directions,
        certificates,
    }
}

// ============================================================================
// Generic Acyclic Factored Joint Search Solver
// ============================================================================

/// Finite acyclic max-plus joint search problem contract (`S5`).
pub trait JointSearchProblem {
    /// Discrete separator state `q`.
    type State: Clone + Debug + Eq + Ord + Hash;
    /// Reconstructible physical action `e`.
    type Action: Clone + Debug + Eq + Ord + Hash;

    /// Vector-clock dimension `d`.
    fn clock_dim(&self) -> usize;

    /// Root discrete state.
    fn root_state(&self) -> Self::State;

    /// Initial vector-clock valuation at the root state.
    fn initial_clocks(&self) -> Vec<i64> {
        vec![0; self.clock_dim()]
    }

    /// Whether `state` is terminal.
    fn is_terminal(&self, state: &Self::State) -> bool;

    /// Terminal cost row `t` at a terminal state (`final_cost = max_j(t[j] + x[j])`).
    fn terminal_row(&self, state: &Self::State) -> MaxPlusRow;

    /// Enabled transitions `(action, target_state, transfer_matrix)` out of a
    /// non-terminal state.
    fn transitions(&self, state: &Self::State) -> Vec<(Self::Action, Self::State, Arc<MaxPlusMatrix>)>;
}

/// Statistics collected by [`solve_factored_joint`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JointSearchStats {
    pub discrete_states: usize,
    pub rows_proposed: usize,
    pub rows_proved_redundant: usize,
    pub nonparallel_redundant: usize,
    pub peak_generators: usize,
    pub forward_transitions: usize,
    pub discarded_with_witnesses: usize,
    pub nonterminal_discards: usize,
    pub nonterminal_strict_discards: usize,
}

/// Record of a forward prefix discarded because `keep_k` strictly-better
/// (or earlier-tied) prefixes share its exact normalized suffix-response key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscardedPrefix<A, S> {
    pub state: S,
    pub offset: i64,
    pub word: Vec<A>,
    /// Surviving witnesses `(offset, word)` with identical normalized key.
    pub witnesses: Vec<(i64, Vec<A>)>,
}

/// Complete output of [`solve_factored_joint`].
#[derive(Clone, Debug)]
pub struct JointSearchSolution<A, S> {
    /// Top `keep_k` distinct complete words ordered by `(total_cost, word)`.
    pub best_words: Vec<(i64, Vec<A>)>,
    /// Retained generator basis per reachable discrete state.
    pub bases: BTreeMap<S, ReducedBasis>,
    /// Discovered outgoing transitions per non-terminal discrete state.
    pub arcs: BTreeMap<S, Vec<(A, S, Arc<MaxPlusMatrix>)>>,
    /// Every discarded forward label paired with its concrete witness survivors
    /// (populated when `record_discards` is true).
    pub discarded: Vec<DiscardedPrefix<A, S>>,
    /// Exact accounting statistics.
    pub stats: JointSearchStats,
}

/// Solve an acyclic [`JointSearchProblem`] exactly via backward max-plus
/// pullback + ray-dominance reduction followed by forward canonical-key
/// quotient search, retaining the best `keep_k` distinct complete words.
pub fn solve_factored_joint<P: JointSearchProblem>(
    problem: &P,
    keep_k: usize,
    record_discards: bool,
) -> JointSearchSolution<P::Action, P::State> {
    assert!(keep_k >= 1, "keep_k must be at least 1");
    let root = problem.root_state();
    let mut bases: BTreeMap<P::State, ReducedBasis> = BTreeMap::new();
    let mut arcs: BTreeMap<P::State, Vec<(P::Action, P::State, Arc<MaxPlusMatrix>)>> =
        BTreeMap::new();
    let mut stats = JointSearchStats::default();

    // 1. Backward pullback pass (memoized DFS over the finite acyclic state graph).
    fn compute_basis<P: JointSearchProblem>(
        problem: &P,
        q: &P::State,
        bases: &mut BTreeMap<P::State, ReducedBasis>,
        arcs: &mut BTreeMap<P::State, Vec<(P::Action, P::State, Arc<MaxPlusMatrix>)>>,
        stats: &mut JointSearchStats,
    ) {
        if bases.contains_key(q) {
            return;
        }
        if problem.is_terminal(q) {
            let term = ReducedBasis::terminal(problem.terminal_row(q));
            bases.insert(q.clone(), term);
            return;
        }
        let options = problem.transitions(q);
        let mut pulled_rows = Vec::new();
        for (_, child, matrix) in &options {
            compute_basis(problem, child, bases, arcs, stats);
            let child_basis = bases.get(child).expect("child basis just computed");
            for b in &child_basis.generators {
                pulled_rows.push(matrix.prepend(b));
            }
        }
        let reduced = reduce_generators(&pulled_rows);
        stats.rows_proposed += reduced.proposed_count;
        stats.rows_proved_redundant += reduced.proposed_count - reduced.len();
        stats.nonparallel_redundant += reduced.nonparallel_redundant_count;
        stats.peak_generators = stats.peak_generators.max(reduced.len());
        arcs.insert(q.clone(), options);
        bases.insert(q.clone(), reduced);
    }

    compute_basis(problem, &root, &mut bases, &mut arcs, &mut stats);
    stats.discrete_states = bases.len();

    // 2. Compute exact topological order of reachable states via Kahn's algorithm.
    let mut indegree: BTreeMap<P::State, usize> = BTreeMap::new();
    for q in bases.keys() {
        indegree.insert(q.clone(), 0);
    }
    for options in arcs.values() {
        for (_, child, _) in options {
            *indegree.entry(child.clone()).or_insert(0) += 1;
        }
    }
    let mut queue: VecDeque<P::State> = indegree
        .iter()
        .filter_map(|(q, &deg)| (deg == 0).then(|| q.clone()))
        .collect();
    let mut topo_order = Vec::with_capacity(bases.len());
    while let Some(q) = queue.pop_front() {
        topo_order.push(q.clone());
        if let Some(options) = arcs.get(&q) {
            for (_, child, _) in options {
                let deg = indegree.get_mut(child).expect("reachable child in indegree");
                *deg -= 1;
                if *deg == 0 {
                    queue.push_back(child.clone());
                }
            }
        }
    }
    assert_eq!(
        topo_order.len(),
        bases.len(),
        "invariant violation: discrete state graph contains a cycle"
    );

    // 3. Forward canonical-key quotient pass.
    let mut incoming_prefixes: BTreeMap<P::State, Vec<(Vec<P::Action>, Vec<i64>)>> =
        BTreeMap::new();
    incoming_prefixes
        .entry(root)
        .or_default()
        .push((Vec::new(), problem.initial_clocks()));

    let mut terminal_results: Vec<(i64, Vec<P::Action>)> = Vec::new();
    let mut discarded: Vec<DiscardedPrefix<P::Action, P::State>> = Vec::new();

    for q in &topo_order {
        let Some(entries) = incoming_prefixes.remove(q) else {
            continue;
        };
        let basis = bases.get(q).expect("topo state in bases");
        if basis.is_empty() {
            continue;
        }
        let mut buckets: BTreeMap<Vec<i64>, Vec<(i64, Vec<P::Action>, Vec<i64>)>> = BTreeMap::new();
        for (word, clocks) in entries {
            let y = basis.eval(&clocks);
            let (offset, key) = normalize_values(&y);
            buckets.entry(key).or_default().push((offset, word, clocks));
        }

        let is_term = problem.is_terminal(q);
        for (_, mut group) in buckets {
            group.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            if group.len() > keep_k {
                let first_offset = group[0].0;
                let witnesses: Vec<(i64, Vec<P::Action>)> = if record_discards {
                    group[..keep_k]
                        .iter()
                        .map(|(off, w, _)| (*off, w.clone()))
                        .collect()
                } else {
                    Vec::new()
                };
                for (offset, word, _) in &group[keep_k..] {
                    stats.discarded_with_witnesses += 1;
                    if !is_term {
                        stats.nonterminal_discards += 1;
                        if *offset != first_offset {
                            stats.nonterminal_strict_discards += 1;
                        }
                    }
                    if record_discards {
                        discarded.push(DiscardedPrefix {
                            state: q.clone(),
                            offset: *offset,
                            word: word.clone(),
                            witnesses: witnesses.clone(),
                        });
                    }
                }
            }
            for (offset, word, clocks) in group.into_iter().take(keep_k) {
                if is_term {
                    terminal_results.push((offset, word));
                } else if let Some(options) = arcs.get(q) {
                    for (action, child, matrix) in options {
                        let mut next_word = word.clone();
                        next_word.push(action.clone());
                        let next_clocks = matrix.apply(&clocks);
                        incoming_prefixes
                            .entry(child.clone())
                            .or_default()
                            .push((next_word, next_clocks));
                        stats.forward_transitions += 1;
                    }
                }
            }
        }
    }

    terminal_results.sort();
    terminal_results.truncate(keep_k);

    JointSearchSolution {
        best_words: terminal_results,
        bases,
        arcs,
        discarded,
        stats,
    }
}

// ============================================================================
// Production S5 Factored Joint Search over Real StepOperatorNode + RegionAlternative
// ============================================================================

use std::cell::RefCell;
use std::collections::HashSet;

use seismic_operand::DevicePhysics;

use crate::physics::ResourceGraph;
use crate::planner::{
    BarrierEmission, DagCriticalPathCost, DagMaterializationEdge, DagPlanCandidate, Decision,
    DecisionFold, DeviceServiceLoad, FormedKernelResources, LaunchPrices, MaterializationScope,
    PlanCoordinate, TransferBytes,
};
use crate::planning::collective::{
    CollectiveImplementation, CollectiveTarget, CollectiveTransport, CudaExchange,
};
use crate::planning::partition::{
    build_prefix_dag, check_legal_region_from_effects, classify_physical_rejection,
    compute_menu_scope, direct_boundary, find_boundary_output,
    push_unique_bounded, structural_extensions, Admission, AlternativeArena, AlternativeId,
    Challenger, CombineFrontierError, Comparison, DagIndex, FusedRegionGroup,
    GlobalPartitionSearchResult, GlobalSearchConfig, GlobalSearchStats, LegalRegionInfo,
    OriginLaunchManifest, PartitionCut, PartitionCutReason, PartitionError, PartitionPlan,
    PartitionedScratchBacking, PrefixShapePredicate, RegionAlternative, RegionCandidateContext,
    RegionOffer, RegionPrice, SearchGap, SearchObjective, SearchProgress, SelectedRegionChoice,
    StepOperatorNode, Submission, TierByteSummary, WinningRegionExecution,
};
use crate::planning::providers::{BoundaryTensorLayout, ContinuationSignature, FrontierCut, SlotArena};
use crate::planning::region_compose::RegionValueId;

/// Picoseconds per microsecond for exact integer max-plus vector clocks.
pub const PS_PER_US: f64 = 1_000_000.0;

/// Maximum per-term rounding error (in picoseconds) introduced by [`us_to_ps`]
/// (`(us * 1e6).round()`): strictly `<= 0.5 ps` per quantized duration term.
pub const MAX_ARC_ROUNDING_ERROR_PS: f64 = 0.5;

/// Classification of the gap between `#1` and `#2` relative to the worst-case
/// picosecond quantization error bound across the reachable search graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizationMarginStatus {
    /// No distinct runner-up plan exists in the feasible domain.
    UniquePlan,
    /// `2 * (runner_up_ps - winner_ps) > winner_error_bound_half_ps + global_error_bound_half_ps`:
    /// strictly certifies that `#1` beats every other feasible plan in exact
    /// unrounded `f64` microseconds (picosecond rounding cannot invert any pair).
    CertifiedStrict,
    /// `2 * (runner_up_ps - winner_ps) <= winner_error_bound_half_ps + global_error_bound_half_ps`:
    /// `#1` and `#2` lie within the worst-case picosecond rounding uncertainty
    /// band (including exact ties and sub-picosecond margins). Exact unrounded
    /// `f64` replay witnesses are surfaced explicitly so picosecond rounding can
    /// never silently conceal a tie or inversion.
    WithinQuantizationMargin,
}

/// Explicit qualification of the integer-picosecond max-plus objective against
/// exact unrounded `f64` microsecond vector-clock replay.
#[derive(Clone, Debug, PartialEq)]
pub struct PicosecondObjectiveQualification {
    /// Maximum rounding error per individual quantized duration term (`0.5 ps`).
    pub max_arc_error_ps: f64,
    /// Exact integer upper bound (in units of `0.5 ps`) on the cumulative
    /// rounding error along the winning plan's critical path.
    pub winner_error_bound_half_ps: u64,
    /// Exact integer upper bound (in units of `0.5 ps`) on the cumulative
    /// rounding error along the runner-up plan's critical path, if present.
    pub runner_up_error_bound_half_ps: Option<u64>,
    /// Worst-case integer upper bound (in units of `0.5 ps`) over all reachable
    /// complete paths in the factored state graph.
    pub global_error_bound_half_ps: u64,
    /// Minimum integer picosecond gap `runner_up_ps - winner_ps` required to
    /// certify [`QuantizationMarginStatus::CertifiedStrict`].
    pub required_strict_gap_ps: i64,
    /// Certified integer picosecond gap `runner_up_ps - winner_ps`, if `#2` exists.
    pub certified_gap_ps: Option<i64>,
    /// Exact unrounded `f64` microsecond makespan of `#1` (including setup).
    pub exact_winner_us: f64,
    /// Exact unrounded `f64` microsecond makespan of `#2` (including setup), if present.
    pub exact_runner_up_us: Option<f64>,
    /// Exact unrounded `f64` margin `exact_runner_up_us - exact_winner_us`, if `#2` exists.
    pub exact_margin_us: Option<f64>,
    /// True iff `#2` is strictly faster than `#1` under exact unrounded `f64`
    /// replay (only possible when `status == WithinQuantizationMargin`).
    pub inverted_under_exact_f64: bool,
    /// Explicit certification status of the picosecond-rounded optimum.
    pub status: QuantizationMarginStatus,
}

impl PicosecondObjectiveQualification {
    /// Qualification for an empty step graph (`0` operators).
    pub fn empty() -> Self {
        Self {
            max_arc_error_ps: MAX_ARC_ROUNDING_ERROR_PS,
            winner_error_bound_half_ps: 0,
            runner_up_error_bound_half_ps: None,
            global_error_bound_half_ps: 0,
            required_strict_gap_ps: 1,
            certified_gap_ps: None,
            exact_winner_us: 0.0,
            exact_runner_up_us: None,
            exact_margin_us: None,
            inverted_under_exact_f64: false,
            status: QuantizationMarginStatus::UniquePlan,
        }
    }
}

/// Convert a non-negative finite duration in microseconds to exact integer
/// picoseconds. Rejects non-finite, negative, or overflowing values cleanly.
pub fn us_to_ps(us: f64) -> Result<i64, PartitionError> {
    if !us.is_finite() || us < 0.0 {
        return Err(PartitionError::InvalidProposal {
            detail: format!("non-finite or negative duration {us} us in S5 joint search"),
        });
    }
    let scaled = (us * PS_PER_US).round();
    if !scaled.is_finite() || scaled > (i64::MAX / 8) as f64 {
        return Err(PartitionError::InvalidProposal {
            detail: format!("duration {us} us overflows picosecond max-plus clock"),
        });
    }
    Ok(scaled as i64)
}

/// Opening-level shared backing capacity and installation latency keyed by an
/// opened [`CollectiveTarget`] (`CollectiveTarget::same_opening`).
#[derive(Clone, Debug)]
pub struct JointOpeningPolicy {
    /// Opened communicator handle matched by [`CollectiveTarget::same_opening`].
    pub target: CollectiveTarget,
    /// Maximum shared staging / bulk backing bytes permitted on this opening.
    pub max_staging_bytes: Option<u64>,
    /// One-time opening / slot-installation latency in microseconds charged
    /// whenever this opening is used by the plan.
    pub opening_setup_us: f64,
    /// Per-byte setup latency in microseconds charged on the plan's peak
    /// staging/bulk backing reserved on this opening.
    pub staging_setup_us_per_byte: f64,
}

/// Configuration for production S5 factored joint search coupling order-ideal
/// region cuts, placement/kernel alternatives, collective routes/openings,
/// loaded vs fresh offer snapshots, and shared device services.
#[derive(Clone, Debug)]
pub struct JointCouplingConfig {
    /// Global shared host-staging / bulk backing capacity across all exchanges
    /// and directed hop plans (`None` = no additional global cap).
    pub max_host_staging_bytes: Option<u64>,
    /// Per-opening staging capacities and installation/setup latencies matched
    /// by [`CollectiveTarget::same_opening`].
    pub opening_policies: Vec<JointOpeningPolicy>,
    /// Optional communicator opening that must be used if pinned.
    pub pinned_opening: Option<CollectiveTarget>,
    /// Number of distinct top complete execution plans to retain (`>= 2` to
    /// certify both optimal `#1` and runner-up `#2`; defaults to `2`).
    pub keep_k: usize,
    /// Whether to record every discarded forward prefix paired with its
    /// surviving witnesses for independent audit.
    pub record_discards: bool,
}

impl Default for JointCouplingConfig {
    fn default() -> Self {
        Self {
            max_host_staging_bytes: None,
            opening_policies: Vec::new(),
            pinned_opening: None,
            keep_k: 2,
            record_discards: false,
        }
    }
}

impl JointCouplingConfig {
    /// Validate coupling invariants before starting search.
    pub fn validate(&self) -> Result<(), PartitionError> {
        if self.keep_k == 0 {
            return Err(PartitionError::InvalidProposal {
                detail: "JointCouplingConfig::keep_k must be at least 1".into(),
            });
        }
        for (i, policy) in self.opening_policies.iter().enumerate() {
            if !policy.opening_setup_us.is_finite() || policy.opening_setup_us < 0.0 {
                return Err(PartitionError::InvalidProposal {
                    detail: format!(
                        "opening policy {i} has invalid opening_setup_us {}",
                        policy.opening_setup_us
                    ),
                });
            }
            if !policy.staging_setup_us_per_byte.is_finite()
                || policy.staging_setup_us_per_byte < 0.0
            {
                return Err(PartitionError::InvalidProposal {
                    detail: format!(
                        "opening policy {i} has invalid staging_setup_us_per_byte {}",
                        policy.staging_setup_us_per_byte
                    ),
                });
            }
            for earlier in &self.opening_policies[..i] {
                if earlier.target.same_opening(&policy.target) {
                    return Err(PartitionError::InvalidProposal {
                        detail: "duplicate JointOpeningPolicy for the same CollectiveTarget opening"
                            .into(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Live cross-region wire boundary retained at an order-ideal cut `I`.
/// Dropped as soon as every consumer of `value_id` enters `I`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LiveWireBoundary {
    /// Intermediate wire identifier.
    pub value_id: RegionValueId,
    /// Canonical representative position (minimum position) of the producing
    /// region; indexes its publication clock and groups multi-wire transfers
    /// sharing the same producer region.
    pub producer_rep: usize,
    /// Interned `BoundaryTensorLayout` index for this wire's escaping output.
    pub producer_layout_id: Option<u32>,
    /// Whether an earlier cross-region consumer in `I` has already published
    /// (written + read) this wire; later readers pay read-only traffic plus
    /// prerequisite delay.
    pub published: bool,
}

/// 12 base additive service axes plus 4 exact linear shared-path axes
/// (`smem+dram`, `smem+l2`, `smem+ws`, `smem+lsu`) lifted from
/// `DeviceServiceLoad::serialize_workgroup` (`smem + max(dram, l2, ws, lsu)`).
const SHARED_SMEM_BASE: usize = 12;
const JOINT_SERVICE_COUNT: usize = 16;

const fn is_shared_workgroup_service(svc_idx: usize) -> bool {
    svc_idx >= SHARED_SMEM_BASE
}

/// Exact linear decomposition of [`DeviceServiceLoad`] into 12 base services
/// plus 4 linear shared-path axes (`smem+dram`, `smem+l2`, `smem+ws`, `smem+lsu`).
/// By distributivity of `+` over `max`, summing these 4 linear axes and taking
/// their maximum at terminal readout matches `sum(smem) + max(sum(dram), sum(l2),
/// sum(ws), sum(lsu))` exactly whenever `serialize_workgroup` is active.
fn joint_service_components(load: DeviceServiceLoad) -> [f64; JOINT_SERVICE_COUNT] {
    [
        load.vector_fp32_us,
        load.scalar_us,
        load.matrix_fp_us,
        load.matrix_s8_us,
        load.dram_us,
        load.l2_us,
        load.working_set_us,
        load.smem_us,
        load.lsu_us,
        load.occupied_sm_us,
        load.group_issue_us,
        load.fma_wave_us,
        load.smem_us + load.dram_us,
        load.smem_us + load.l2_us,
        load.smem_us + load.working_set_us,
        load.smem_us + load.lsu_us,
    ]
}

fn formed_resources_key(
    r: &FormedKernelResources,
) -> (u8, u32, u32, u32, u32, u32, u64, u32, u32, u32) {
    let (tag, wg, sg, aw) = match r.emission {
        BarrierEmission::Generated(s) => (0u8, s.workgroup, s.subgroup, s.async_wait),
        BarrierEmission::Opaque => (1u8, 0, 0, 0),
    };
    (
        tag,
        wg,
        sg,
        aw,
        r.block_threads,
        r.registers_per_thread,
        r.local_bytes_per_thread,
        r.static_shared_bytes,
        r.dynamic_shared_bytes,
        r.max_blocks_per_sm.get(),
    )
}

/// Exact discrete separator state for production S5 factored joint search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductionJointState {
    /// Sorted completed operator positions (closed order ideal `I ⊆ {0..n}`).
    pub ideal: Vec<usize>,
    /// Sorted live wire boundaries whose producer is in `I` and at least one
    /// consumer remains outside `I`.
    pub live_wires: Vec<LiveWireBoundary>,
    /// Interned communicator opening index (`None` before the first exchange).
    pub opening: Option<usize>,
    /// Running peak host-staging / bulk backing bytes across exchanges so far.
    pub peak_staging_bytes: u64,
    /// Canonical shape-eligibility predicate accumulated along the prefix.
    pub shape_predicate: PrefixShapePredicate,
    /// Per-launch loaded driver resource revisions in DAG launch order.
    /// `None` when no launch in the prefix carries a loaded revision.
    pub loaded_revisions: Option<Vec<Option<FormedKernelResources>>>,
    /// Whether any launch or transfer in this prefix activated shared
    /// workgroup/memory serialization (`DeviceServiceLoad::serialize_workgroup`).
    pub serialize_workgroup: bool,
}

impl Ord for ProductionJointState {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ideal
            .cmp(&other.ideal)
            .then_with(|| self.live_wires.cmp(&other.live_wires))
            .then_with(|| self.opening.cmp(&other.opening))
            .then_with(|| self.peak_staging_bytes.cmp(&other.peak_staging_bytes))
            .then_with(|| self.shape_predicate.cmp(&other.shape_predicate))
            .then_with(|| {
                let cmp_opt_vec = |a: &Option<Vec<Option<FormedKernelResources>>>,
                                   b: &Option<Vec<Option<FormedKernelResources>>>| {
                    match (a, b) {
                        (None, None) => std::cmp::Ordering::Equal,
                        (None, Some(_)) => std::cmp::Ordering::Less,
                        (Some(_), None) => std::cmp::Ordering::Greater,
                        (Some(va), Some(vb)) => va
                            .iter()
                            .map(|x| x.as_ref().map(formed_resources_key))
                            .cmp(vb.iter().map(|y| y.as_ref().map(formed_resources_key))),
                    }
                };
                cmp_opt_vec(&self.loaded_revisions, &other.loaded_revisions)
            })
            .then_with(|| self.serialize_workgroup.cmp(&other.serialize_workgroup))
    }
}

impl PartialOrd for ProductionJointState {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::hash::Hash for ProductionJointState {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.ideal.hash(state);
        self.live_wires.hash(state);
        self.opening.hash(state);
        self.peak_staging_bytes.hash(state);
        self.shape_predicate.hash(state);
        match &self.loaded_revisions {
            None => 0u8.hash(state),
            Some(revs) => {
                1u8.hash(state);
                revs.len().hash(state);
                for rev in revs {
                    rev.as_ref().map(formed_resources_key).hash(state);
                }
            }
        }
        self.serialize_workgroup.hash(state);
    }
}

/// One reconstructible physical region decision in a complete production plan.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProductionJointAction {
    /// Index into the prepared legal region table.
    pub region_idx: usize,
    /// Sorted original operator positions covered by this region.
    pub positions: Vec<usize>,
    /// Admitted [`AlternativeId`] selected for this region.
    pub alternative_id: AlternativeId,
    /// Interned communicator opening used by this region's exchange, if any.
    pub opening_id: Option<usize>,
    /// Staging / bulk backing bytes required by this region.
    pub staging_bytes: u64,
    /// Whether any launch unit in this alternative carries a loaded binary
    /// snapshot (`FormedKernelResources`).
    pub has_loaded_snapshot: bool,
}

/// All verified ray-cover certificates emitted at one discrete separator state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointStateRayCertificates {
    pub state: ProductionJointState,
    pub directions: Vec<MaxPlusRow>,
    pub certificates: Vec<(MaxPlusRow, RayCoverCertificate)>,
    pub proposed_count: usize,
    pub parallel_redundant_count: usize,
    pub nonparallel_redundant_count: usize,
}

/// Compact proof summary attached to [`GlobalPartitionSearchResult`] when the
/// production S5 factored joint search runs.
#[derive(Clone, Debug, PartialEq)]
pub struct JointFactoredProof {
    pub certified_makespan_ps: i64,
    pub runner_up_makespan_ps: Option<i64>,
    pub selected_opening: Option<usize>,
    pub peak_staging_bytes: u64,
    pub stats: JointSearchStats,
    pub certificates: Vec<JointStateRayCertificates>,
    pub objective_qualification: PicosecondObjectiveQualification,
}

impl JointFactoredProof {
    /// Independently verify every emitted [`RayCoverCertificate`] against its
    /// state's retained extreme-ray directions.
    pub fn verify_all_certificates(&self) -> bool {
        self.certificates.iter().all(|entry| {
            entry.certificates.iter().all(|(removed_dir, cert)| {
                verify_cover_certificate(removed_dir, &entry.directions, cert)
            })
        })
    }
}

/// Complete reconstructed production execution plan (`#1` optimal or `#2`
/// runner-up) returned by S5 factored joint search.
#[derive(Clone, Debug)]
pub struct JointPartitionWitness<R> {
    pub plan: PartitionPlan,
    pub dag: DagPlanCandidate,
    pub cost: DagCriticalPathCost,
    pub regions: Vec<(WinningRegionExecution, R)>,
    /// Exact certified integer picosecond makespan from the max-plus vector
    /// clock model (including any opening / staging setup latency).
    pub certified_makespan_ps: i64,
    /// Interned communicator opening index selected by this plan, if any.
    pub selected_opening: Option<usize>,
    /// Peak host-staging / bulk backing bytes required by this plan.
    pub peak_staging_bytes: u64,
    /// Exact sequence of physical region actions in execution wave order.
    pub action_word: Vec<ProductionJointAction>,
}

/// Complete result of production S5 factored joint search, returning both the
/// optimal (`#1`) and runner-up (`#2`) complete execution plans alongside
/// independently verified [`RayCoverCertificate`]s.
#[derive(Clone, Debug)]
pub struct JointPartitionSearchResult<R> {
    pub winner: JointPartitionWitness<R>,
    pub runner_up: Option<JointPartitionWitness<R>>,
    /// Exact certified picosecond makespan of the runner-up (`#2`), recorded
    /// even when caller evidence `R` is non-clonable.
    pub runner_up_makespan_ps: Option<i64>,
    /// Complete priced `(dag, cost)` witnesses for `runner_up` and any
    /// additional near-ties within the quantization margin so `DecisionFold`
    /// always observes genuine rival evidence even when `R` is non-clonable.
    pub rival_observations: Vec<(DagPlanCandidate, DagCriticalPathCost)>,
    pub bases: BTreeMap<ProductionJointState, ReducedBasis>,
    pub certificates: Vec<JointStateRayCertificates>,
    pub discarded: Vec<DiscardedPrefix<ProductionJointAction, ProductionJointState>>,
    pub stats: JointSearchStats,
    pub objective_qualification: PicosecondObjectiveQualification,
    pub unresolved: Vec<SearchGap>,
    pub arena: AlternativeArena,
    pub rejected_alternatives: Vec<(String, String)>,
}

impl<R> JointPartitionSearchResult<R> {
    /// Independently verify every emitted [`RayCoverCertificate`] across all
    /// reachable discrete states.
    pub fn verify_all_certificates(&self) -> bool {
        self.certificates.iter().all(|entry| {
            entry.certificates.iter().all(|(removed_dir, cert)| {
                verify_cover_certificate(removed_dir, &entry.directions, cert)
            })
        })
    }
}

/// Compute communicator-order predecessors across collective / ring-protocol
/// operator positions (mirrors `partition::ideals::exchange_predecessors`).
fn exchange_predecessors(nodes: &[StepOperatorNode]) -> Vec<Option<usize>> {
    let mut previous = None;
    let mut exchange_order = vec![None; nodes.len()];
    for (v, node) in nodes.iter().enumerate() {
        if node.barrier_flags.has_collective || node.barrier_flags.has_ring_protocol {
            exchange_order[v] = previous.replace(v);
        }
    }
    exchange_order
}

/// Compute exact host-staging / bulk backing bytes demanded by one region
/// alternative, separated into `(hop_staging_bytes, exchange_staging_bytes, total_staging_bytes)`.
fn region_staging_bytes(
    price: &RegionPrice,
    execution: Option<&RegionAlternative>,
) -> Result<(u64, u64, u64), PartitionError> {
    let mut hop_staging = 0u64;
    if let Some(alt) = execution {
        for unit in &alt.launch_units {
            for hop in &unit.collective_hop_plans {
                if let Some(bytes) = hop.staging_buffer_bytes {
                    hop_staging = hop_staging.checked_add(bytes).ok_or_else(|| {
                        PartitionError::InvalidProposal {
                            detail: "directed hop staging bytes exceed u64".into(),
                        }
                    })?;
                }
            }
        }
    }
    let exchange_backing = match &price.exchange {
        None => 0u64,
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
    let total = hop_staging
        .checked_add(exchange_backing)
        .ok_or_else(|| PartitionError::InvalidProposal {
            detail: "combined collective staging backing bytes exceed u64".into(),
        })?;
    Ok((hop_staging, exchange_backing, total))
}

struct OpeningRegistry {
    targets: Vec<CollectiveTarget>,
    policies: Vec<Option<JointOpeningPolicy>>,
    pinned_opening_id: Option<usize>,
}

impl OpeningRegistry {
    fn from_coupling(coupling: &JointCouplingConfig) -> Self {
        let mut reg = Self {
            targets: Vec::new(),
            policies: Vec::new(),
            pinned_opening_id: None,
        };
        for policy in &coupling.opening_policies {
            let id = reg.intern(&policy.target);
            reg.policies[id] = Some(policy.clone());
        }
        if let Some(pin) = &coupling.pinned_opening {
            reg.pinned_opening_id = Some(reg.intern(pin));
        }
        reg
    }

    fn intern(&mut self, target: &CollectiveTarget) -> usize {
        if let Some(idx) = self.targets.iter().position(|t| t.same_opening(target)) {
            return idx;
        }
        let idx = self.targets.len();
        self.targets.push(target.clone());
        self.policies.push(None);
        idx
    }

    fn opening_max_staging(&self, opening_id: usize) -> Option<u64> {
        self.policies[opening_id]
            .as_ref()
            .and_then(|p| p.max_staging_bytes)
    }

    fn terminal_setup_us(
        &self,
        opening_id: Option<usize>,
        peak_staging_bytes: u64,
    ) -> Result<f64, PartitionError> {
        let Some(id) = opening_id else {
            return Ok(0.0);
        };
        let Some(policy) = &self.policies[id] else {
            return Ok(0.0);
        };
        let staging_us = policy.staging_setup_us_per_byte * (peak_staging_bytes as f64);
        let setup_us = policy.opening_setup_us + staging_us;
        if !staging_us.is_finite() || !setup_us.is_finite() || setup_us < 0.0 {
            return Err(PartitionError::InvalidProposal {
                detail: format!(
                    "opening setup latency overflow or invalid value (opening_setup_us={}, staging_setup_us_per_byte={}, peak_staging_bytes={peak_staging_bytes})",
                    policy.opening_setup_us, policy.staging_setup_us_per_byte
                ),
            });
        }
        Ok(setup_us)
    }

    fn terminal_setup_ps(
        &self,
        opening_id: Option<usize>,
        peak_staging_bytes: u64,
    ) -> Result<i64, PartitionError> {
        let setup_us = self.terminal_setup_us(opening_id, peak_staging_bytes)?;
        us_to_ps(setup_us)
    }
}

struct LayoutInterner {
    layouts: Vec<BoundaryTensorLayout>,
}

impl LayoutInterner {
    fn new() -> Self {
        Self {
            layouts: Vec::new(),
        }
    }

    fn intern(&mut self, layout: &BoundaryTensorLayout) -> u32 {
        if let Some(idx) = self.layouts.iter().position(|existing| existing == layout) {
            return idx as u32;
        }
        let idx = self.layouts.len();
        self.layouts.push(layout.clone());
        u32::try_from(idx).expect("layout interner index overflow")
    }

    fn get(&self, id: u32) -> &BoundaryTensorLayout {
        &self.layouts[id as usize]
    }
}

struct PreparedInternalEdge {
    from: usize,
    delay_ps: i64,
    delay_us: f64,
    service_loads_ps: [i64; JOINT_SERVICE_COUNT],
    service_loads_us: [f64; JOINT_SERVICE_COUNT],
}

struct PreparedRegionAlt {
    alternative_id: AlternativeId,
    local_n: usize,
    topo_order: Vec<usize>,
    sinks: Vec<usize>,
    incoming_internal: Vec<Vec<PreparedInternalEdge>>,
    launch_dur_ps: Vec<i64>,
    launch_dur_us: Vec<f64>,
    launch_loads_ps: Vec<[i64; JOINT_SERVICE_COUNT]>,
    launch_loads_us: Vec<[f64; JOINT_SERVICE_COUNT]>,
    exchange_ps: Option<i64>,
    exchange_us: Option<f64>,
    opening_id: Option<usize>,
    hop_staging_bytes: u64,
    staging_bytes: u64,
    has_loaded_snapshot: bool,
    loaded_revisions: Vec<Option<FormedKernelResources>>,
    serialize_workgroup: bool,
    continuation: ContinuationSignature,
    /// Escaping output layout IDs per non-elided wire produced inside this region.
    produced_wire_layouts: Vec<(RegionValueId, Option<u32>)>,
}

struct PreparedRegion {
    info: LegalRegionInfo,
    alternatives: Vec<PreparedRegionAlt>,
}

/// Cached cross-region transfer cost (quantized picoseconds + exact `f64` microseconds).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TransferEdgeKey {
    direct_bytes: u64,
    traffic_bytes: u64,
    prereq_bytes: u64,
}

#[derive(Clone, Debug)]
struct TransferEdgeCost {
    delay_ps: i64,
    delay_us: f64,
    active_loads_ps: Vec<(usize, i64)>,
    active_loads_us: Vec<(usize, f64)>,
    serialize_workgroup: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct IncomingEdgeSig {
    /// `(prod_rep, delay_ps, active_loads)` in deterministic `prod_rep` order.
    wire_groups: Vec<(usize, i64, Vec<(usize, i64)>)>,
    /// Control-only predecessor positions (sorted, unique).
    control_preds: Vec<usize>,
}

struct ProductionJointProblem<'a> {
    nodes: &'a [StepOperatorNode],
    dag_index: &'a DagIndex<'a>,
    submitted: bool,
    exchange_order: Vec<Option<usize>>,
    regions: Vec<PreparedRegion>,
    layouts: LayoutInterner,
    openings: OpeningRegistry,
    max_host_staging_bytes: Option<u64>,
    active_services: Vec<usize>,
    clock_dim: usize,
    transfer_costs: RefCell<HashMap<TransferEdgeKey, TransferEdgeCost>>,
    matrix_cache: RefCell<HashMap<(usize, AlternativeId, IncomingEdgeSig), Arc<MaxPlusMatrix>>>,
    /// First fatal pricing, byte-overflow, or setup-overflow error encountered
    /// during transition/terminal evaluation. Never silently skipped.
    fatal_error: RefCell<Option<PartitionError>>,
    physics: &'a DevicePhysics,
    resources: &'a ResourceGraph,
    required_ctas: u32,
}

impl<'a> ProductionJointProblem<'a> {
    fn record_error(&self, err: PartitionError) {
        let mut slot = self.fatal_error.borrow_mut();
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    fn has_error(&self) -> bool {
        self.fatal_error.borrow().is_some()
    }

    fn take_error(&self) -> Option<PartitionError> {
        self.fatal_error.borrow_mut().take()
    }

    fn price_cross_region_edge(
        &self,
        key: TransferEdgeKey,
    ) -> Result<TransferEdgeCost, PartitionError> {
        if let Some(cached) = self.transfer_costs.borrow().get(&key) {
            return Ok(cached.clone());
        }
        let scope = if key.direct_bytes == 0 {
            MaterializationScope::Declared
        } else {
            MaterializationScope::Wire {
                distinct_bytes: key.direct_bytes,
            }
        };
        let prices = LaunchPrices::new(self.physics, self.resources, self.required_ctas);
        let traffic = TransferBytes {
            global: key.traffic_bytes,
            l2: 0,
        };
        let (work_us, load) = prices.transfer_work(traffic, scope).ok_or_else(|| {
            PartitionError::InvalidProposal {
                detail: format!(
                    "failed to price cross-region transfer ({} bytes) in S5 joint search",
                    key.traffic_bytes
                ),
            }
        })?;
        if !load.missing.is_empty() {
            return Err(PartitionError::InvalidProposal {
                detail: format!(
                    "missing calibrated service rates ({:?}) for cross-region transfer in S5 joint search",
                    load.missing
                ),
            });
        }
        let delay_us = if key.prereq_bytes == 0 {
            work_us
        } else {
            let total_bytes = key
                .traffic_bytes
                .checked_add(key.prereq_bytes)
                .ok_or_else(|| PartitionError::InvalidProposal {
                    detail: "cross-region transfer prerequisite exceeds u64 bytes".into(),
                })?;
            let (delay_us, demand) = prices
                .transfer_work(
                    TransferBytes {
                        global: total_bytes,
                        l2: 0,
                    },
                    scope,
                )
                .ok_or_else(|| PartitionError::InvalidProposal {
                    detail: format!(
                        "failed to price cross-region prerequisite ({total_bytes} bytes) in S5 joint search"
                    ),
                })?;
            if !demand.missing.is_empty() {
                return Err(PartitionError::InvalidProposal {
                    detail: format!(
                        "missing calibrated service rates ({:?}) for cross-region prerequisite in S5 joint search",
                        demand.missing
                    ),
                });
            }
            delay_us
        };
        let delay_ps = us_to_ps(delay_us)?;
        let comps = joint_service_components(load);
        for (svc_idx, &us) in comps.iter().enumerate() {
            if !is_shared_workgroup_service(svc_idx)
                && us_to_ps(us)? > 0
                && !self.active_services.contains(&svc_idx)
            {
                return Err(PartitionError::InvalidProposal {
                    detail: format!(
                        "cross-region transfer activated unindexed service axis {svc_idx} in S5 joint search"
                    ),
                });
            }
        }
        let mut active_loads_ps = Vec::new();
        let mut active_loads_us = Vec::new();
        for (slot, &svc_idx) in self.active_services.iter().enumerate() {
            let us = comps[svc_idx];
            let ps = us_to_ps(us)?;
            if ps > 0 || us > 0.0 {
                active_loads_ps.push((slot, ps));
                active_loads_us.push((slot, us));
            }
        }
        let entry = TransferEdgeCost {
            delay_ps,
            delay_us,
            active_loads_ps,
            active_loads_us,
            serialize_workgroup: load.serialize_workgroup,
        };
        self.transfer_costs
            .borrow_mut()
            .insert(key, entry.clone());
        Ok(entry)
    }

    /// Collect grouped cross-region incoming wire costs and control predecessors
    /// for a legal region `positions` executing from `state`. Fails closed on
    /// any byte overflow or unpriceable cross-region transfer.
    fn collect_incoming_edges<'b>(
        &'b self,
        state: &'b ProductionJointState,
        in_ideal: &[bool],
        positions: &[usize],
    ) -> Result<
        (
            Vec<(usize, TransferEdgeCost)>,
            Vec<usize>,
            Vec<(&'b LiveWireBoundary, &'b crate::planning::partition::StepOpPortDesc, &'b crate::planning::partition::StepOpPortDesc)>,
            HashSet<RegionValueId>,
        ),
        PartitionError,
    > {
        let mut live_wire_map: HashMap<RegionValueId, &LiveWireBoundary> =
            HashMap::with_capacity(state.live_wires.len());
        for lw in &state.live_wires {
            live_wire_map.insert(lw.value_id, lw);
        }

        let mut incoming_wire_ports = Vec::new();
        let mut consumed_wire_ids: HashSet<RegionValueId> = HashSet::new();
        let mut wire_prod_positions: HashSet<usize> = HashSet::new();
        for &p in positions {
            for inp in &self.nodes[p].inputs {
                if let Some(vid) = inp.value_id {
                    if let Some(&lw) = live_wire_map.get(&vid) {
                        let w = &self.dag_index.wires[&vid];
                        incoming_wire_ports.push((lw, w.producer_port, inp));
                        consumed_wire_ids.insert(vid);
                        wire_prod_positions.insert(w.producer_pos);
                    }
                }
            }
        }

        let mut grouped_wires: BTreeMap<usize, Vec<(RegionValueId, u64, bool)>> = BTreeMap::new();
        for &(lw, out_port, _) in &incoming_wire_ports {
            let entry = grouped_wires.entry(lw.producer_rep).or_default();
            if !entry.iter().any(|(v, _, _)| *v == lw.value_id) {
                entry.push((lw.value_id, out_port.byte_size, lw.published));
            }
        }

        let mut wire_groups = Vec::with_capacity(grouped_wires.len());
        for (prod_rep, wires) in &grouped_wires {
            let mut direct_bytes = 0u64;
            let mut traffic_bytes = 0u64;
            let mut prereq_bytes = 0u64;
            for &(_, byte_size, published) in wires {
                direct_bytes = direct_bytes.checked_add(byte_size).ok_or_else(|| {
                    PartitionError::InvalidProposal {
                        detail: "grouped cross-region direct wire bytes exceed u64".into(),
                    }
                })?;
                if published {
                    traffic_bytes = traffic_bytes.checked_add(byte_size).ok_or_else(|| {
                        PartitionError::InvalidProposal {
                            detail: "grouped cross-region read traffic bytes exceed u64".into(),
                        }
                    })?;
                    prereq_bytes = prereq_bytes.checked_add(byte_size).ok_or_else(|| {
                        PartitionError::InvalidProposal {
                            detail: "grouped cross-region prerequisite bytes exceed u64".into(),
                        }
                    })?;
                } else {
                    let two = byte_size.checked_mul(2).ok_or_else(|| {
                        PartitionError::InvalidProposal {
                            detail: "cross-region wire publish traffic exceeds u64".into(),
                        }
                    })?;
                    traffic_bytes = traffic_bytes.checked_add(two).ok_or_else(|| {
                        PartitionError::InvalidProposal {
                            detail: "grouped cross-region publish traffic exceeds u64".into(),
                        }
                    })?;
                }
            }
            let cost = self.price_cross_region_edge(TransferEdgeKey {
                direct_bytes,
                traffic_bytes,
                prereq_bytes,
            })?;
            wire_groups.push((*prod_rep, cost));
        }

        let mut control_preds_set: BTreeSet<usize> = BTreeSet::new();
        for &p in positions {
            for &d in &self.dag_index.deps[p] {
                if in_ideal[d] && !wire_prod_positions.contains(&d) {
                    control_preds_set.insert(d);
                }
            }
        }

        Ok((
            wire_groups,
            control_preds_set.into_iter().collect(),
            incoming_wire_ports,
            consumed_wire_ids,
        ))
    }

    /// Exact unrounded `f64` microsecond replay of a complete `action_word`,
    /// returning `(exact_makespan_us, critical_path_error_bound_half_ps)` using
    /// the identical vector-clock equations as [`build_transfer_matrix`].
    fn replay_exact_f64(
        &self,
        word: &[ProductionJointAction],
        arcs: &BTreeMap<ProductionJointState, Vec<(ProductionJointAction, ProductionJointState, Arc<MaxPlusMatrix>)>>,
    ) -> Result<(f64, u64), PartitionError> {
        let dim = self.clock_dim;
        let svc_base = 3usize;
        let pub_base = svc_base + self.active_services.len();
        let n = self.nodes.len();

        let mut clocks = vec![0.0f64; dim];
        let mut errs = vec![0u64; dim];
        let mut q = self.root_state();

        let shift_pair = |val: f64, err: u64, dur_us: f64, dur_ps: i64| -> (f64, u64) {
            let term_err = u64::from(!(dur_ps == 0 && dur_us == 0.0));
            (val + dur_us, err.saturating_add(term_err))
        };
        let join_pairs = |items: &[(f64, u64)]| -> (f64, u64) {
            let mut best_v = 0.0f64;
            let mut best_e = 0u64;
            for &(v, e) in items {
                if v > best_v {
                    best_v = v;
                }
                if e > best_e {
                    best_e = e;
                }
            }
            (best_v, best_e)
        };

        for action in word {
            let mut in_ideal = vec![false; n];
            for &p in &q.ideal {
                in_ideal[p] = true;
            }
            let region = &self.regions[action.region_idx];
            let alt = region
                .alternatives
                .iter()
                .find(|a| a.alternative_id == action.alternative_id)
                .expect("invariant violation: action alternative must exist");
            let (wire_groups, control_preds, _, _) =
                self.collect_incoming_edges(&q, &in_ideal, &region.info.positions)?;

            let mut ext_inputs = Vec::new();
            ext_inputs.push((clocks[0], errs[0]));
            if alt.hop_staging_bytes > 0 {
                ext_inputs.push((clocks[2], errs[2]));
            }
            for (prod_rep, cost) in &wire_groups {
                let prod_v = clocks[pub_base + *prod_rep];
                let prod_e = errs[pub_base + *prod_rep];
                ext_inputs.push(shift_pair(prod_v, prod_e, cost.delay_us, cost.delay_ps));
                for (&(svc_slot, load_ps), &(_, load_us)) in
                    cost.active_loads_ps.iter().zip(&cost.active_loads_us)
                {
                    if load_ps > 0 || load_us > 0.0 {
                        let (sv, se) = join_pairs(&[
                            (clocks[svc_base + svc_slot], errs[svc_base + svc_slot]),
                            (prod_v, prod_e),
                        ]);
                        let (nsv, nse) = shift_pair(sv, se, load_us, load_ps);
                        clocks[svc_base + svc_slot] = nsv;
                        errs[svc_base + svc_slot] = nse;
                    }
                }
            }
            for &ctrl_pos in &control_preds {
                ext_inputs.push((clocks[pub_base + ctrl_pos], errs[pub_base + ctrl_pos]));
            }
            let ext_ready = join_pairs(&ext_inputs);

            let mut finish: Vec<Option<(f64, u64)>> = vec![None; alt.local_n];
            for &u in &alt.topo_order {
                let start_u = if alt.incoming_internal[u].is_empty() {
                    ext_ready
                } else {
                    let mut start_inputs = Vec::with_capacity(alt.incoming_internal[u].len());
                    for edge in &alt.incoming_internal[u] {
                        let (fv, fe) = finish[edge.from].expect("topo pred finished");
                        start_inputs.push(shift_pair(fv, fe, edge.delay_us, edge.delay_ps));
                        for (svc_slot, &svc_idx) in self.active_services.iter().enumerate() {
                            let load_ps = edge.service_loads_ps[svc_idx];
                            let load_us = edge.service_loads_us[svc_idx];
                            if load_ps > 0 || load_us > 0.0 {
                                let (sv, se) = join_pairs(&[
                                    (clocks[svc_base + svc_slot], errs[svc_base + svc_slot]),
                                    (fv, fe),
                                ]);
                                let (nsv, nse) = shift_pair(sv, se, load_us, load_ps);
                                clocks[svc_base + svc_slot] = nsv;
                                errs[svc_base + svc_slot] = nse;
                            }
                        }
                    }
                    join_pairs(&start_inputs)
                };

                for (svc_slot, &svc_idx) in self.active_services.iter().enumerate() {
                    let load_ps = alt.launch_loads_ps[u][svc_idx];
                    let load_us = alt.launch_loads_us[u][svc_idx];
                    if load_ps > 0 || load_us > 0.0 {
                        let (sv, se) = join_pairs(&[
                            (clocks[svc_base + svc_slot], errs[svc_base + svc_slot]),
                            start_u,
                        ]);
                        let (nsv, nse) = shift_pair(sv, se, load_us, load_ps);
                        clocks[svc_base + svc_slot] = nsv;
                        errs[svc_base + svc_slot] = nse;
                    }
                }
                finish[u] = Some(shift_pair(
                    start_u.0,
                    start_u.1,
                    alt.launch_dur_us[u],
                    alt.launch_dur_ps[u],
                ));
            }

            let sink_pairs: Vec<(f64, u64)> = alt
                .sinks
                .iter()
                .map(|&s| finish[s].expect("sink finished"))
                .collect();
            let region_sink = join_pairs(&sink_pairs);
            let region_pub = if let (Some(ex_us), Some(ex_ps)) = (alt.exchange_us, alt.exchange_ps)
            {
                let (cv, ce) = join_pairs(&[(clocks[2], errs[2]), region_sink]);
                let (ncv, nce) = shift_pair(cv, ce, ex_us, ex_ps);
                clocks[2] = ncv;
                errs[2] = nce;
                (ncv, nce)
            } else if alt.hop_staging_bytes > 0 {
                clocks[2] = region_sink.0;
                errs[2] = region_sink.1;
                region_sink
            } else {
                region_sink
            };

            let mut span_inputs = Vec::with_capacity(2 + alt.local_n);
            span_inputs.push((clocks[1], errs[1]));
            span_inputs.push(region_pub);
            for f in &finish {
                span_inputs.push(f.expect("launch finished"));
            }
            let (sv, se) = join_pairs(&span_inputs);
            clocks[1] = sv;
            errs[1] = se;
            for &p in &region.info.positions {
                clocks[pub_base + p] = region_pub.0;
                errs[pub_base + p] = region_pub.1;
            }

            let (_, next_q, _) = arcs
                .get(&q)
                .and_then(|opts| opts.iter().find(|(a, _, _)| a == action))
                .expect("invariant violation: action must exist in arcs");
            q = next_q.clone();
        }

        let setup_us = self
            .openings
            .terminal_setup_us(q.opening, q.peak_staging_bytes)?;
        let setup_ps = self
            .openings
            .terminal_setup_ps(q.opening, q.peak_staging_bytes)?;
        let all_pairs: Vec<(f64, u64)> = clocks
            .into_iter()
            .zip(errs)
            .enumerate()
            .filter_map(|(idx, pair)| {
                if !q.serialize_workgroup && idx >= svc_base && idx < pub_base {
                    let svc_idx = self.active_services[idx - svc_base];
                    if is_shared_workgroup_service(svc_idx) {
                        return None;
                    }
                }
                Some(pair)
            })
            .collect();
        let (max_v, max_e) = join_pairs(&all_pairs);
        Ok(shift_pair(max_v, max_e, setup_us, setup_ps))
    }

    /// Upper bound on quantized duration terms (in units of `0.5 ps`) along any
    /// single step of one `PreparedRegionAlt` (plus at most `1 + active_services.len()`
    /// per incoming wire group along a chain).
    fn action_max_step_terms(&self, action: &ProductionJointAction) -> u64 {
        let region = &self.regions[action.region_idx];
        let alt = region
            .alternatives
            .iter()
            .find(|a| a.alternative_id == action.alternative_id)
            .expect("action alternative exists");
        let mut terms = 0u64;
        // Incoming wire delay + service load terms across cross-region inputs.
        terms += (1 + self.active_services.len() as u64) * (region.info.positions.len() as u64).max(1);
        for u in 0..alt.local_n {
            terms += u64::from(!(alt.launch_dur_ps[u] == 0 && alt.launch_dur_us[u] == 0.0));
            for &svc_idx in &self.active_services {
                terms += u64::from(!(alt.launch_loads_ps[u][svc_idx] == 0 && alt.launch_loads_us[u][svc_idx] == 0.0));
            }
            for edge in &alt.incoming_internal[u] {
                terms += u64::from(!(edge.delay_ps == 0 && edge.delay_us == 0.0));
                for &svc_idx in &self.active_services {
                    terms += u64::from(!(edge.service_loads_ps[svc_idx] == 0 && edge.service_loads_us[svc_idx] == 0.0));
                }
            }
        }
        if let (Some(ex_us), Some(ex_ps)) = (alt.exchange_us, alt.exchange_ps) {
            terms += u64::from(!(ex_ps == 0 && ex_us == 0.0));
        }
        terms
    }

    /// Exact worst-case cumulative `0.5 ps` rounding-error bound over all
    /// reachable complete paths in the factored DAG `arcs`.
    fn global_error_bound_half_ps(
        &self,
        arcs: &BTreeMap<ProductionJointState, Vec<(ProductionJointAction, ProductionJointState, Arc<MaxPlusMatrix>)>>,
    ) -> Result<u64, PartitionError> {
        fn dfs(
            problem: &ProductionJointProblem<'_>,
            q: &ProductionJointState,
            arcs: &BTreeMap<ProductionJointState, Vec<(ProductionJointAction, ProductionJointState, Arc<MaxPlusMatrix>)>>,
            memo: &mut BTreeMap<ProductionJointState, Option<u64>>,
        ) -> Result<Option<u64>, PartitionError> {
            if let Some(&cached) = memo.get(q) {
                return Ok(cached);
            }
            if problem.is_terminal(q) {
                let setup_us = problem
                    .openings
                    .terminal_setup_us(q.opening, q.peak_staging_bytes)?;
                let setup_ps = problem
                    .openings
                    .terminal_setup_ps(q.opening, q.peak_staging_bytes)?;
                let bound = Some(u64::from(!(setup_ps == 0 && setup_us == 0.0)));
                memo.insert(q.clone(), bound);
                return Ok(bound);
            }
            let mut worst: Option<u64> = None;
            if let Some(opts) = arcs.get(q) {
                for (act, child, _) in opts {
                    if let Some(child_bound) = dfs(problem, child, arcs, memo)? {
                        let cand = problem.action_max_step_terms(act).saturating_add(child_bound);
                        worst = Some(worst.map_or(cand, |w| w.max(cand)));
                    }
                }
            }
            memo.insert(q.clone(), worst);
            Ok(worst)
        }
        let mut memo = BTreeMap::new();
        Ok(dfs(self, &self.root_state(), arcs, &mut memo)?.unwrap_or(0))
    }

    fn build_transfer_matrix(
        &self,
        region_idx: usize,
        alt: &PreparedRegionAlt,
        sig: &IncomingEdgeSig,
    ) -> Arc<MaxPlusMatrix> {
        let cache_key = (region_idx, alt.alternative_id, sig.clone());
        if let Some(existing) = self.matrix_cache.borrow().get(&cache_key) {
            return Arc::clone(existing);
        }

        let dim = self.clock_dim;
        let svc_base = 3usize;
        let pub_base = svc_base + self.active_services.len();

        let id = MaxPlusMatrix::identity(dim);
        let zero_row = id.rows()[0].clone();
        let mut span_row = id.rows()[1].clone();
        let mut comm_row = id.rows()[2].clone();
        let mut svc_rows: Vec<MaxPlusRow> = id.rows()[svc_base..pub_base].to_vec();
        let mut pub_rows: Vec<MaxPlusRow> = id.rows()[pub_base..dim].to_vec();

        // Step A: Cross-region incoming wires, control predecessors, and
        // serialized host-staging lease dependency (when launches use hop staging).
        let mut ext_ready_inputs: Vec<MaxPlusRow> = Vec::with_capacity(
            2 + sig.wire_groups.len() + sig.control_preds.len(),
        );
        ext_ready_inputs.push(zero_row.clone());
        if alt.hop_staging_bytes > 0 {
            // Launches holding a hop-staging lease cannot begin until the prior
            // staging / communicator lease completes, ensuring peak staging = max
            // is strictly sound without overlapping leases.
            ext_ready_inputs.push(comm_row.clone());
        }

        for (prod_rep, delay_ps, edge_loads) in &sig.wire_groups {
            let prod_pub = pub_rows[*prod_rep].clone();
            // Service capacity constrains `effective_wall` via `svc_rows`, NOT
            // successor release `earliest_start`/`earliest_finish`.
            ext_ready_inputs.push(prod_pub.shift(*delay_ps));
            for &(svc_slot, load_ps) in edge_loads {
                if load_ps > 0 {
                    svc_rows[svc_slot] =
                        MaxPlusRow::join(&[&svc_rows[svc_slot], &prod_pub]).shift(load_ps);
                }
            }
        }

        for &ctrl_pos in &sig.control_preds {
            ext_ready_inputs.push(pub_rows[ctrl_pos].clone());
        }

        let ext_refs: Vec<&MaxPlusRow> = ext_ready_inputs.iter().collect();
        let ext_ready = MaxPlusRow::join(&ext_refs);

        // Step B: Local launches inside the region in topological order.
        let mut finish: Vec<Option<MaxPlusRow>> = vec![None; alt.local_n];
        for &u in &alt.topo_order {
            let start_u = if alt.incoming_internal[u].is_empty() {
                ext_ready.clone()
            } else {
                let mut start_inputs = Vec::with_capacity(alt.incoming_internal[u].len());
                for edge in &alt.incoming_internal[u] {
                    let from_fin = finish[edge.from]
                        .as_ref()
                        .expect("topological predecessor already computed")
                        .clone();
                    start_inputs.push(from_fin.shift(edge.delay_ps));
                    for (svc_slot, &svc_idx) in self.active_services.iter().enumerate() {
                        let load_ps = edge.service_loads_ps[svc_idx];
                        if load_ps > 0 {
                            svc_rows[svc_slot] =
                                MaxPlusRow::join(&[&svc_rows[svc_slot], &from_fin]).shift(load_ps);
                        }
                    }
                }
                let s_refs: Vec<&MaxPlusRow> = start_inputs.iter().collect();
                MaxPlusRow::join(&s_refs)
            };

            // Service capacity constrains `effective_wall` via `svc_rows`, NOT
            // successor release `earliest_finish`.
            for (svc_slot, &svc_idx) in self.active_services.iter().enumerate() {
                let load_ps = alt.launch_loads_ps[u][svc_idx];
                if load_ps > 0 {
                    svc_rows[svc_slot] =
                        MaxPlusRow::join(&[&svc_rows[svc_slot], &start_u]).shift(load_ps);
                }
            }
            finish[u] = Some(start_u.shift(alt.launch_dur_ps[u]));
        }

        // Step C: Sinks and optional serialized communicator exchange.
        let sink_refs: Vec<&MaxPlusRow> = alt
            .sinks
            .iter()
            .map(|&s| finish[s].as_ref().expect("sink finished"))
            .collect();
        let region_sink = MaxPlusRow::join(&sink_refs);

        let region_pub = if let Some(ex_ps) = alt.exchange_ps {
            comm_row = MaxPlusRow::join(&[&comm_row, &region_sink]).shift(ex_ps);
            comm_row.clone()
        } else if alt.hop_staging_bytes > 0 {
            comm_row = region_sink.clone();
            region_sink
        } else {
            region_sink
        };

        // Step D: Update span and publication clocks for all positions in region.
        let mut span_inputs: Vec<&MaxPlusRow> = Vec::with_capacity(2 + alt.local_n);
        span_inputs.push(&span_row);
        span_inputs.push(&region_pub);
        for f in &finish {
            span_inputs.push(f.as_ref().expect("launch finished"));
        }
        span_row = MaxPlusRow::join(&span_inputs);

        for &p in &self.regions[region_idx].info.positions {
            pub_rows[p] = region_pub.clone();
        }

        let mut rows = Vec::with_capacity(dim);
        rows.push(zero_row);
        rows.push(span_row);
        rows.push(comm_row);
        rows.extend(svc_rows);
        rows.extend(pub_rows);

        let matrix = Arc::new(MaxPlusMatrix::new(rows));
        self.matrix_cache
            .borrow_mut()
            .insert(cache_key, Arc::clone(&matrix));
        matrix
    }
}

impl JointSearchProblem for ProductionJointProblem<'_> {
    type State = ProductionJointState;
    type Action = ProductionJointAction;

    fn clock_dim(&self) -> usize {
        self.clock_dim
    }

    fn root_state(&self) -> Self::State {
        ProductionJointState {
            ideal: Vec::new(),
            live_wires: Vec::new(),
            opening: None,
            peak_staging_bytes: 0,
            shape_predicate: PrefixShapePredicate::default(),
            loaded_revisions: None,
            serialize_workgroup: false,
        }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        state.ideal.len() == self.nodes.len()
    }

    fn terminal_row(&self, state: &Self::State) -> MaxPlusRow {
        let setup_ps = match self
            .openings
            .terminal_setup_ps(state.opening, state.peak_staging_bytes)
        {
            Ok(setup_ps) => setup_ps,
            Err(err) => {
                self.record_error(err);
                0
            }
        };
        if state.serialize_workgroup {
            return MaxPlusRow::constant(self.clock_dim, setup_ps);
        }
        let svc_base = 3usize;
        let mut entries = vec![Some(setup_ps); self.clock_dim];
        for (slot, &svc_idx) in self.active_services.iter().enumerate() {
            if is_shared_workgroup_service(svc_idx) {
                entries[svc_base + slot] = None;
            }
        }
        MaxPlusRow::new(entries)
    }

    fn transitions(
        &self,
        state: &Self::State,
    ) -> Vec<(Self::Action, Self::State, Arc<MaxPlusMatrix>)> {
        if self.has_error() {
            return Vec::new();
        }
        let n = self.nodes.len();
        let mut in_ideal = vec![false; n];
        for &p in &state.ideal {
            in_ideal[p] = true;
        }

        let mut options = Vec::new();
        for (region_idx, region) in self.regions.iter().enumerate() {
            let positions = &region.info.positions;
            if !self.submitted && positions[0] != state.ideal.len() {
                continue;
            }
            if positions.iter().any(|&p| in_ideal[p]) {
                continue;
            }

            // Verify downward closure: every data/precedence/communicator
            // predecessor of `positions` must lie in `ideal ∪ positions`.
            let mut in_after = in_ideal.clone();
            for &p in positions {
                in_after[p] = true;
            }
            let closed = positions.iter().all(|&p| {
                self.dag_index.deps[p]
                    .iter()
                    .chain(self.exchange_order[p].iter())
                    .all(|&d| in_after[d])
            });
            if !closed {
                continue;
            }

            // Collect and price cross-region incoming wires and control
            // predecessors. Any overflow or pricing failure MUST fail closed
            // rather than silently dropping the transition.
            let (wire_group_costs, control_preds, incoming_wire_ports, consumed_wire_ids) =
                match self.collect_incoming_edges(state, &in_ideal, positions) {
                    Ok(edges) => edges,
                    Err(err) => {
                        self.record_error(err);
                        return Vec::new();
                    }
                };
            let wire_serialize_workgroup = wire_group_costs
                .iter()
                .any(|(_, cost)| cost.serialize_workgroup);
            let wire_groups = wire_group_costs
                .into_iter()
                .map(|(prod_rep, cost)| (prod_rep, cost.delay_ps, cost.active_loads_ps))
                .collect();
            let incoming_sig = IncomingEdgeSig {
                wire_groups,
                control_preds,
            };

            let mut after_ideal: Vec<usize> = Vec::with_capacity(state.ideal.len() + positions.len());
            after_ideal.extend_from_slice(&state.ideal);
            after_ideal.extend_from_slice(positions);
            after_ideal.sort_unstable();
            let completes_plan = after_ideal.len() == n;

            // Compute surviving prior live wires (updating `published` for any
            // wire read by this region and dropping wires with no future readers).
            let mut surviving_live: Vec<LiveWireBoundary> = Vec::new();
            for lw in &state.live_wires {
                let w = &self.dag_index.wires[&lw.value_id];
                let has_future_consumer = w
                    .consumer_positions
                    .iter()
                    .any(|&(cpos, _)| !in_after[cpos]);
                if has_future_consumer {
                    let mut next_lw = lw.clone();
                    if consumed_wire_ids.contains(&lw.value_id) {
                        next_lw.published = true;
                    }
                    surviving_live.push(next_lw);
                }
            }

            let prod_rep = positions[0];

            for alt in &region.alternatives {
                // 1. Opening compatibility & pinned-opening check.
                let next_opening = match (state.opening, alt.opening_id) {
                    (Some(prev), Some(curr)) if prev != curr => continue,
                    (Some(prev), _) => Some(prev),
                    (None, curr) => curr,
                };
                if let Some(pin) = self.openings.pinned_opening_id {
                    if let Some(op) = next_opening {
                        if op != pin {
                            continue;
                        }
                    } else if completes_plan {
                        continue;
                    }
                }

                // 2. Shared global + per-opening staging capacity check.
                let next_peak_staging = state.peak_staging_bytes.max(alt.staging_bytes);
                if let Some(global_cap) = self.max_host_staging_bytes {
                    if next_peak_staging > global_cap {
                        continue;
                    }
                }
                if let Some(op_id) = next_opening {
                    if let Some(op_cap) = self.openings.opening_max_staging(op_id) {
                        if next_peak_staging > op_cap {
                            continue;
                        }
                    }
                }

                // 3. Direct cross-region boundary layout contract check.
                let boundary_ok = incoming_wire_ports.iter().all(|&(lw, out_port, in_port)| {
                    let prod_layout = lw.producer_layout_id.map(|id| self.layouts.get(id));
                    direct_boundary(out_port, in_port, prod_layout, &alt.continuation).is_some()
                });
                if !boundary_ok {
                    continue;
                }

                // 4. Construct next live-wire boundary set.
                let mut next_live_wires = surviving_live.clone();
                for &(vid, layout_id) in &alt.produced_wire_layouts {
                    let w = &self.dag_index.wires[&vid];
                    let has_future_consumer = w
                        .consumer_positions
                        .iter()
                        .any(|&(cpos, _)| !in_after[cpos]);
                    if has_future_consumer {
                        next_live_wires.push(LiveWireBoundary {
                            value_id: vid,
                            producer_rep: prod_rep,
                            producer_layout_id: layout_id,
                            published: false,
                        });
                    }
                }
                next_live_wires.sort();

                // 5. Update shape-eligibility guard class, loaded driver revisions,
                //    and shared workgroup/memory serialization state.
                let mut next_shape = state.shape_predicate.clone();
                next_shape.combine(&alt.continuation.eligibility);

                let next_loaded_revisions = match (&state.loaded_revisions, alt.has_loaded_snapshot)
                {
                    (Some(prev), _) => {
                        let mut next = prev.clone();
                        next.extend_from_slice(&alt.loaded_revisions);
                        Some(next)
                    }
                    (None, true) => {
                        let mut next = vec![None; state.ideal.len()];
                        next.extend_from_slice(&alt.loaded_revisions);
                        Some(next)
                    }
                    (None, false) => None,
                };
                let next_serialize_workgroup = state.serialize_workgroup
                    || wire_serialize_workgroup
                    || alt.serialize_workgroup;

                let target_state = ProductionJointState {
                    ideal: after_ideal.clone(),
                    live_wires: next_live_wires,
                    opening: next_opening,
                    peak_staging_bytes: next_peak_staging,
                    shape_predicate: next_shape,
                    loaded_revisions: next_loaded_revisions,
                    serialize_workgroup: next_serialize_workgroup,
                };

                let matrix = self.build_transfer_matrix(region_idx, alt, &incoming_sig);
                let action = ProductionJointAction {
                    region_idx,
                    positions: positions.clone(),
                    alternative_id: alt.alternative_id,
                    opening_id: alt.opening_id,
                    staging_bytes: alt.staging_bytes,
                    has_loaded_snapshot: alt.has_loaded_snapshot,
                };
                options.push((action, target_state, matrix));
            }
        }
        options
    }
}

/// Prepare one admitted alternative: validate launch legality, reject missing
/// calibrated service rates, topologically sort internal launches, price
/// internal edges, and resolve opening/staging/boundary metadata.
#[allow(clippy::too_many_arguments)]
fn prepare_region_alt(
    info: &LegalRegionInfo,
    alt_id: AlternativeId,
    prop: &RegionPrice,
    execution: Option<&RegionAlternative>,
    dag_index: &DagIndex<'_>,
    prices: &mut LaunchPrices<'_>,
    openings: &mut OpeningRegistry,
    layouts: &mut LayoutInterner,
    active_service_mask: &mut [bool; JOINT_SERVICE_COUNT],
    shared_nonzero: &mut [bool; 4],
    any_serialize_workgroup: &mut bool,
) -> Result<PreparedRegionAlt, PartitionError> {
    let local_n = prop.launches.len();
    if local_n == 0 {
        return Err(PartitionError::InvalidAlternativeTopology {
            alternative_id: alt_id,
            detail: format!("alternative '{}' has zero launches", prop.label),
        });
    }

    let mut launch_dur_ps = Vec::with_capacity(local_n);
    let mut launch_dur_us = Vec::with_capacity(local_n);
    let mut launch_loads_ps = Vec::with_capacity(local_n);
    let mut launch_loads_us = Vec::with_capacity(local_n);
    let mut has_loaded_snapshot = false;
    let mut loaded_revisions = Vec::with_capacity(local_n);
    let mut serialize_workgroup = false;

    for launch in &prop.launches {
        if launch.residency.is_some() {
            has_loaded_snapshot = true;
        }
        loaded_revisions.push(launch.residency);
        let cost = prices.launch(launch).map_err(|err| {
            PartitionError::InvalidProposal {
                detail: format!("alternative '{}' launch '{}': {err}", prop.name, launch.id),
            }
        })?;
        if !cost.service_load.missing.is_empty() {
            return Err(PartitionError::InvalidProposal {
                detail: format!(
                    "alternative '{}' launch '{}' has uncalibrated service rates: {:?}",
                    prop.name, launch.id, cost.service_load.missing
                ),
            });
        }
        serialize_workgroup |= cost.service_load.serialize_workgroup;
        let dur_ps = us_to_ps(cost.predicted_critical_path_us)?;
        let comps = joint_service_components(cost.service_load);
        let mut loads_ps = [0i64; JOINT_SERVICE_COUNT];
        let mut loads_us = [0.0f64; JOINT_SERVICE_COUNT];
        for (idx, &us) in comps.iter().enumerate() {
            let ps = us_to_ps(us)?;
            if ps > 0 || us > 0.0 {
                if is_shared_workgroup_service(idx) {
                    shared_nonzero[idx - SHARED_SMEM_BASE] = true;
                } else {
                    active_service_mask[idx] = true;
                }
            }
            loads_ps[idx] = ps;
            loads_us[idx] = us;
        }
        launch_dur_ps.push(dur_ps);
        launch_dur_us.push(cost.predicted_critical_path_us);
        launch_loads_ps.push(loads_ps);
        launch_loads_us.push(loads_us);
    }

    let mut indeg = vec![0usize; local_n];
    let mut outdeg = vec![0usize; local_n];
    let mut adj = vec![Vec::<usize>::new(); local_n];
    let mut incoming_internal: Vec<Vec<PreparedInternalEdge>> =
        (0..local_n).map(|_| Vec::new()).collect();

    for e in &prop.internal_edges {
        if e.from >= local_n || e.to >= local_n || e.from == e.to {
            return Err(PartitionError::InvalidAlternativeTopology {
                alternative_id: alt_id,
                detail: format!(
                    "alternative '{}' internal edge {} -> {} invalid (local_n={local_n})",
                    prop.label, e.from, e.to
                ),
            });
        }
        let (work_us, load) = prices
            .transfer_work(e.traffic, e.scope)
            .ok_or_else(|| PartitionError::InvalidProposal {
                detail: format!(
                    "failed to price internal edge {} -> {} of '{}'",
                    e.from, e.to, prop.name
                ),
            })?;
        if !load.missing.is_empty() {
            return Err(PartitionError::InvalidProposal {
                detail: format!(
                    "internal edge {} -> {} of '{}' has uncalibrated service rates: {:?}",
                    e.from, e.to, prop.name, load.missing
                ),
            });
        }
        let delay_us = if e.prerequisite == TransferBytes::default() {
            work_us
        } else {
            let combined = TransferBytes {
                global: e
                    .traffic
                    .global
                    .checked_add(e.prerequisite.global)
                    .ok_or_else(|| PartitionError::InvalidProposal {
                        detail: "internal edge global prerequisite overflow".into(),
                    })?,
                l2: e
                    .traffic
                    .l2
                    .checked_add(e.prerequisite.l2)
                    .ok_or_else(|| PartitionError::InvalidProposal {
                        detail: "internal edge L2 prerequisite overflow".into(),
                    })?,
            };
            let (d_us, demand) = prices
                .transfer_work(combined, e.scope)
                .ok_or_else(|| PartitionError::InvalidProposal {
                    detail: format!(
                        "failed to price internal edge prerequisite {} -> {} of '{}'",
                        e.from, e.to, prop.name
                    ),
                })?;
            if !demand.missing.is_empty() {
                return Err(PartitionError::InvalidProposal {
                    detail: format!(
                        "internal edge prerequisite {} -> {} of '{}' has uncalibrated service rates: {:?}",
                        e.from, e.to, prop.name, demand.missing
                    ),
                });
            }
            d_us
        };
        serialize_workgroup |= load.serialize_workgroup;
        let delay_ps = us_to_ps(delay_us)?;
        let comps = joint_service_components(load);
        let mut service_loads_ps = [0i64; JOINT_SERVICE_COUNT];
        let mut service_loads_us = [0.0f64; JOINT_SERVICE_COUNT];
        for (idx, &us) in comps.iter().enumerate() {
            let ps = us_to_ps(us)?;
            if ps > 0 || us > 0.0 {
                if is_shared_workgroup_service(idx) {
                    shared_nonzero[idx - SHARED_SMEM_BASE] = true;
                } else {
                    active_service_mask[idx] = true;
                }
            }
            service_loads_ps[idx] = ps;
            service_loads_us[idx] = us;
        }
        adj[e.from].push(e.to);
        indeg[e.to] += 1;
        outdeg[e.from] += 1;
        incoming_internal[e.to].push(PreparedInternalEdge {
            from: e.from,
            delay_ps,
            delay_us,
            service_loads_ps,
            service_loads_us,
        });
    }

    let mut q: VecDeque<usize> = (0..local_n).filter(|&i| indeg[i] == 0).collect();
    let mut topo_order = Vec::with_capacity(local_n);
    while let Some(u) = q.pop_front() {
        topo_order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if topo_order.len() != local_n {
        return Err(PartitionError::InvalidAlternativeTopology {
            alternative_id: alt_id,
            detail: format!("alternative '{}' internal launch graph has a cycle", prop.label),
        });
    }

    let sinks: Vec<usize> = (0..local_n).filter(|&i| outdeg[i] == 0).collect();
    let sinks = if sinks.is_empty() {
        vec![local_n - 1]
    } else {
        sinks
    };

    let (exchange_ps, exchange_us, opening_id) = match &prop.exchange {
        Some(ex) => {
            let us = ex.estimated_us();
            let ps = us_to_ps(us)?;
            let id = openings.intern(ex.target());
            (Some(ps), Some(us), Some(id))
        }
        None => (None, None, None),
    };
    let (hop_staging_bytes, _exchange_staging_bytes, staging_bytes) =
        region_staging_bytes(prop, execution)?;

    // Intern escaping output layouts for all non-elided wires produced by this region.
    let elided: HashSet<RegionValueId> = info.elided_values.iter().copied().collect();
    let pos_set: HashSet<usize> = info.positions.iter().copied().collect();
    let mut produced_wire_layouts = Vec::new();
    for (&vid, w) in dag_index.backings(|id| elided.contains(&id)) {
        if pos_set.contains(&w.producer_pos) {
            let layout_id = find_boundary_output(
                &prop.continuation.escaping_outputs,
                &w.producer_port.port_name,
                &info.positions,
                w.producer_pos,
            )
            .map(|layout| layouts.intern(layout));
            produced_wire_layouts.push((vid, layout_id));
        }
    }

    *any_serialize_workgroup |= serialize_workgroup;

    Ok(PreparedRegionAlt {
        alternative_id: alt_id,
        local_n,
        topo_order,
        sinks,
        incoming_internal,
        launch_dur_ps,
        launch_dur_us,
        launch_loads_ps,
        launch_loads_us,
        exchange_ps,
        exchange_us,
        opening_id,
        hop_staging_bytes,
        staging_bytes,
        has_loaded_snapshot,
        loaded_revisions,
        serialize_workgroup,
        continuation: prop.continuation.clone(),
        produced_wire_layouts,
    })
}

/// Reconstruct and price the full physical DAG for a complete `action_word`
/// using real `build_prefix_dag` and `LaunchPrices::dag`, mirroring any
/// serialized hop-staging lease dependencies onto `dag.edges`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_dag_cost(
    plan_id: String,
    action_word: &[ProductionJointAction],
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    regions: &[PreparedRegion],
    price_arena: &SlotArena<AlternativeId, RegionPrice>,
    prices: &mut LaunchPrices<'_>,
) -> Result<(DagPlanCandidate, DagCriticalPathCost, usize), PartitionError> {
    let selected: Vec<SelectedRegionChoice<'_>> = action_word
        .iter()
        .map(|a| SelectedRegionChoice {
            info: &regions[a.region_idx].info,
            alternative_id: a.alternative_id,
        })
        .collect();

    let mut missing_conv = BTreeSet::new();
    let mut prefix = build_prefix_dag(
        plan_id,
        nodes,
        dag_index,
        |id| price_arena.get(id),
        &selected,
        &mut missing_conv,
    )?
    .ok_or_else(|| PartitionError::InvalidProposal {
        detail: format!(
            "invariant violation: S5 witness failed boundary compatibility ({missing_conv:?})"
        ),
    })?;

    // Explicitly mirror serialized staging-lease dependencies (`hop_staging_bytes > 0`)
    // onto `prefix.dag.edges` as zero-byte ordering edges so `LaunchPrices::dag`
    // reflects the exact serialized staging schedule on `comm_row`.
    let mut launch_base = 0usize;
    let mut last_comm_sinks: Option<Vec<usize>> = None;
    for act in action_word {
        let region = &regions[act.region_idx];
        let alt = region
            .alternatives
            .iter()
            .find(|a| a.alternative_id == act.alternative_id)
            .expect("action alternative exists");
        let roots: Vec<usize> = (0..alt.local_n)
            .filter(|&u| alt.incoming_internal[u].is_empty())
            .map(|u| launch_base + u)
            .collect();
        let sinks: Vec<usize> = alt.sinks.iter().map(|&s| launch_base + s).collect();
        if alt.hop_staging_bytes > 0 {
            if let Some(prev_sinks) = &last_comm_sinks {
                for &from in prev_sinks {
                    for &to in &roots {
                        if !prefix.dag.edges.iter().any(|e| e.from == from && e.to == to) {
                            prefix
                                .dag
                                .edges
                                .push(DagMaterializationEdge::ordering(from, to));
                        }
                    }
                }
            }
        }
        if alt.exchange_ps.is_some() || alt.hop_staging_bytes > 0 {
            last_comm_sinks = Some(sinks);
        }
        launch_base += alt.local_n;
    }

    let cost = prices
        .dag(&prefix.dag)
        .map_err(|err| PartitionError::InvalidProposal {
            detail: format!("invariant violation: S5 witness DAG failed pricing: {err}"),
        })?;
    Ok((prefix.dag, cost, prefix.total_launch_count))
}

/// Reconstruct a full production [`JointPartitionWitness`] from a solved
/// `(certified_makespan_ps, action_word)` pair using real `build_prefix_dag`
/// and `LaunchPrices::dag`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_witness<R>(
    plan_id: String,
    certified_makespan_ps: i64,
    action_word: Vec<ProductionJointAction>,
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    regions: &[PreparedRegion],
    price_arena: &SlotArena<AlternativeId, RegionPrice>,
    executions: &AlternativeArena,
    prices: &mut LaunchPrices<'_>,
    unresolved: Vec<SearchGap>,
    cut_reason_for_pair: &dyn Fn(&LegalRegionInfo, &LegalRegionInfo) -> PartitionCutReason,
    mut take_evidence: impl FnMut(AlternativeId) -> R,
) -> Result<JointPartitionWitness<R>, PartitionError> {
    let n = nodes.len();
    let selected: Vec<SelectedRegionChoice<'_>> = action_word
        .iter()
        .map(|a| SelectedRegionChoice {
            info: &regions[a.region_idx].info,
            alternative_id: a.alternative_id,
        })
        .collect();
    let (dag, cost, total_launch_count) = reconstruct_dag_cost(
        plan_id,
        &action_word,
        nodes,
        dag_index,
        regions,
        price_arena,
        prices,
    )?;

    let mut owners = vec![None; n];
    let mut all_elided: HashSet<RegionValueId> = HashSet::new();
    for (ridx, reg) in selected.iter().enumerate() {
        for &p in &reg.info.positions {
            assert!(
                owners[p].replace(ridx).is_none(),
                "invariant violation: overlapping operator position {p} in S5 witness"
            );
        }
        for &vid in &reg.info.elided_values {
            all_elided.insert(vid);
        }
    }
    let pos_to_region: Vec<usize> = owners
        .iter()
        .map(|r| r.expect("S5 witness covers every operator position"))
        .collect();

    let mut region_materialized_outputs: Vec<Vec<RegionValueId>> =
        vec![Vec::new(); selected.len()];
    let mut scratch_backings: Vec<PartitionedScratchBacking> = Vec::new();
    for (&vid, w) in dag_index.backings(|id| all_elided.contains(&id)) {
        let prod_region = pos_to_region[w.producer_pos];
        region_materialized_outputs[prod_region].push(vid);
        let mut cons_regions: Vec<usize> = w
            .consumer_positions
            .iter()
            .map(|&(cpos, _)| pos_to_region[cpos])
            .collect();
        cons_regions.sort_unstable();
        cons_regions.dedup();
        scratch_backings.push(PartitionedScratchBacking {
            value_id: vid,
            producer_region: prod_region,
            consumer_regions: cons_regions,
            dtype: w.producer_port.dtype,
            repr: w.producer_port.repr,
            extents: w.producer_port.geometry.extents.clone(),
            byte_size: w.producer_port.byte_size,
        });
    }

    let mut incoming_regs = vec![BTreeSet::new(); selected.len()];
    for (from, consumer) in dag_index.region_edges(&owners) {
        incoming_regs[pos_to_region[consumer]].insert(from);
    }

    let mut cuts = Vec::with_capacity(selected.len().saturating_sub(1));
    for ridx in 0..selected.len().saturating_sub(1) {
        let prev_reg = selected[ridx].info;
        let next_reg = selected[ridx + 1].info;
        let after_pos = *prev_reg.positions.last().expect("nonempty region");
        let before_pos = next_reg.positions[0];
        cuts.push(PartitionCut {
            after_node_idx: nodes[after_pos].node_idx,
            before_node_idx: nodes[before_pos].node_idx,
            reason: cut_reason_for_pair(prev_reg, next_reg),
        });
    }

    let mut plan_regions = Vec::with_capacity(selected.len());
    let mut winning_regions = Vec::with_capacity(selected.len());
    let mut selected_opening = None;
    let mut peak_staging_bytes = 0u64;

    for (ridx, (reg, act)) in selected.iter().zip(&action_word).enumerate() {
        let entry = executions.get(reg.alternative_id);
        let node_indices: Vec<usize> = reg
            .info
            .positions
            .iter()
            .map(|&p| nodes[p].node_idx)
            .collect();
        plan_regions.push(FusedRegionGroup {
            region_idx: ridx,
            predecessors: std::mem::take(&mut incoming_regs[ridx])
                .into_iter()
                .collect(),
            node_indices: node_indices.clone(),
            elided_values: reg.info.elided_values.clone(),
            elided_bytes: reg.info.elided_bytes,
            materialized_outputs: std::mem::take(&mut region_materialized_outputs[ridx]),
            estimated_smem_bytes: entry.peak_smem_bytes(),
            estimated_regs_per_thread: entry.peak_regs_per_thread(),
        });
        let exec = entry.clone().into_execution(ridx, node_indices);
        let ev = take_evidence(reg.alternative_id);
        winning_regions.push((exec, ev));
        if let Some(op) = act.opening_id {
            selected_opening = Some(op);
        }
        peak_staging_bytes = peak_staging_bytes.max(act.staging_bytes);
    }

    let plan = PartitionPlan {
        unresolved,
        regions: plan_regions,
        cuts,
        scratch_backings,
        unfused_scratch_backings: dag_index.unfused_scratch_backings,
        unfused_scratch_bytes: dag_index.unfused_scratch_bytes,
        unfused_launch_count: n,
        fused_launch_count: total_launch_count,
    };

    Ok(JointPartitionWitness {
        plan,
        dag,
        cost,
        regions: winning_regions,
        certified_makespan_ps,
        selected_opening,
        peak_staging_bytes,
        action_word,
    })
}

/// Authoritative production S5 factored joint partition solver converting real
/// [`StepOperatorNode`]s, [`RegionAlternative`]s, [`DevicePhysics`],
/// [`ResourceGraph`], collective exchange openings/routes, and loaded vs fresh
/// offer snapshots into [`ProductionJointProblem`] and solving it via
/// [`solve_factored_joint`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_production_joint_partition<F, R>(
    nodes: &[StepOperatorNode],
    target: &DevicePhysics,
    resources: &ResourceGraph,
    config: &GlobalSearchConfig<'_>,
    coupling: &JointCouplingConfig,
    mut propose_region_kernels: F,
    restore: Option<fn(&R) -> RegionAlternative>,
    share_evidence: Option<fn(&R) -> R>,
) -> Result<SearchProgress<JointPartitionSearchResult<R>>, PartitionError>
where
    F: FnMut(&RegionCandidateContext<'_>, &mut dyn FnMut(Submission<R>))
        -> Result<Vec<FrontierCut>, CombineFrontierError>,
{
    if config.objective != SearchObjective::Optimize {
        return Err(PartitionError::InvalidProposal {
            detail: "S5 factored joint search requires SearchObjective::Optimize".into(),
        });
    }
    coupling.validate()?;
    let device = target.spec();
    device
        .validate()
        .map_err(|err| PartitionError::InvalidProfile {
            detail: err.to_string(),
        })?;
    resources
        .validate()
        .map_err(|detail| PartitionError::InvalidProfile { detail })?;

    let required_ctas = if crate::planner::has_loaded_residency(device) {
        config
            .request
            .map_or(1, |(options, _)| options.min_ctas_per_sm.max(1))
    } else {
        1
    };
    let dag_index = DagIndex::build(nodes, config.predecessors)?;

    if nodes.is_empty() {
        let id = String::from("empty_s5_joint");
        let empty_witness = JointPartitionWitness {
            plan: PartitionPlan {
                unresolved: Vec::new(),
                regions: Vec::new(),
                cuts: Vec::new(),
                scratch_backings: Vec::new(),
                unfused_scratch_backings: 0,
                unfused_scratch_bytes: 0,
                unfused_launch_count: 0,
                fused_launch_count: 0,
            },
            dag: DagPlanCandidate {
                id: id.clone(),
                exchanges: Vec::new(),
                nodes: Vec::new(),
                edges: Vec::new(),
            },
            cost: DagCriticalPathCost {
                plan_id: id,
                critical_path_us: 0.0,
                total_work_us: 0.0,
                earliest_finish_us: Vec::new(),
                service_load: Default::default(),
                effective_wall_us: 0.0,
                releases: Default::default(),
                jackson: crate::planner::makespan::PrefixJacksonState::Unpriced,
                node_costs: Vec::new(),
            },
            regions: Vec::new(),
            certified_makespan_ps: 0,
            selected_opening: None,
            peak_staging_bytes: 0,
            action_word: Vec::new(),
        };
        return Ok(SearchProgress::Complete(JointPartitionSearchResult {
            winner: empty_witness,
            runner_up: None,
            runner_up_makespan_ps: None,
            rival_observations: Vec::new(),
            bases: BTreeMap::new(),
            certificates: Vec::new(),
            discarded: Vec::new(),
            stats: JointSearchStats::default(),
            objective_qualification: PicosecondObjectiveQualification::empty(),
            unresolved: Vec::new(),
            arena: AlternativeArena::new(),
            rejected_alternatives: Vec::new(),
        }));
    }

    let n = nodes.len();
    let max_region_nodes = config.max_region_nodes.max(1);
    let submitted = config.predecessors.is_some();

    let mut price_arena = SlotArena::<AlternativeId, RegionPrice>::new();
    let mut executions = AlternativeArena::new();
    let mut evidence = SlotArena::<AlternativeId, R>::new();
    let mut prices = LaunchPrices::new(target, resources, required_ctas);
    let mut openings = OpeningRegistry::from_coupling(coupling);
    let mut layouts = LayoutInterner::new();
    let mut active_service_mask = [false; JOINT_SERVICE_COUNT];
    let mut shared_nonzero = [false; 4];
    let mut any_serialize_workgroup = false;

    let mut unresolved: Vec<SearchGap> = Vec::new();
    let mut rejected_alternatives: Vec<(String, String)> = Vec::new();
    let mut per_node_rejections: Vec<Vec<String>> = vec![Vec::new(); n];
    let mut prepared_regions: Vec<PreparedRegion> = Vec::new();
    let mut omitted_width = false;

    // 1. Discover every legal order-convex region via `structural_extensions`
    //    and admit/price real production `RegionAlternative`s.
    for start in 0..n {
        for (positions, structural) in
            structural_extensions(nodes, &dag_index, submitted, start, max_region_nodes)
        {
            match structural {
                Ok(_) if positions.len() > max_region_nodes => {
                    if !omitted_width {
                        unresolved.push(SearchGap::RegionWidth {
                            max_region_nodes,
                            node_count: n,
                        });
                    }
                    omitted_width = true;
                }
                Ok(info) => {
                    let ctx = RegionCandidateContext {
                        nodes,
                        node_positions: &info.positions,
                        elided_values: &info.elided_values,
                        elided_bytes: info.elided_bytes,
                        is_horizontal_sibling: info.is_horizontal_sibling,
                        equal_col_extent: info.equal_col_extent,
                        device,
                    };
                    let mut stream_error: Option<PartitionError> = None;
                    let mut alts = Vec::new();
                    let mut other_protocols = 0usize;

                    let mut admit = |submission: Submission<R>| {
                        if stream_error.is_some() {
                            return;
                        }
                        let mut handle_one = |proposal: Admission, r: R| {
                            if stream_error.is_some() {
                                return;
                            }
                            let (prop, maybe_exec) = proposal.split();
                            let exec = match maybe_exec {
                                Some(e) => e,
                                None => match restore {
                                    Some(restore_fn) => restore_fn(&r),
                                    None => {
                                        stream_error = Some(PartitionError::InvalidProposal {
                                            detail: "streamed S5 offer requires a restore witness"
                                                .into(),
                                        });
                                        return;
                                    }
                                },
                            };
                            if let Some(exchange) = &prop.exchange {
                                other_protocols =
                                    other_protocols.max(exchange.unsearched_protocols());
                            }

                            // Physical launch validation first: reject illegal
                            // launches cleanly without failing the whole search.
                            for launch in &prop.launches {
                                if let Err(err) = prices.launch(launch) {
                                    let _ = classify_physical_rejection(&launch.launch, device, &err);
                                    let msg = format!(
                                        "alternative '{}' ({:?}) rejected: {err}",
                                        prop.name, positions
                                    );
                                    for &p in &positions {
                                        push_unique_bounded(
                                            &mut per_node_rejections[p],
                                            msg.clone(),
                                            16,
                                        );
                                    }
                                    if rejected_alternatives.len() < 256 {
                                        rejected_alternatives.push((prop.name.clone(), err));
                                    }
                                    return;
                                }
                            }

                            let alt_id = price_arena.insert(prop);
                            assert_eq!(executions.insert(exec), alt_id);
                            assert_eq!(evidence.insert(r), alt_id);

                            match prepare_region_alt(
                                &info,
                                alt_id,
                                price_arena.get(alt_id),
                                Some(executions.get(alt_id)),
                                &dag_index,
                                &mut prices,
                                &mut openings,
                                &mut layouts,
                                &mut active_service_mask,
                                &mut shared_nonzero,
                                &mut any_serialize_workgroup,
                            ) {
                                Ok(prepared) => alts.push(prepared),
                                Err(err) => {
                                    stream_error = Some(err);
                                }
                            }
                        };

                        match submission {
                            Submission::Enumerated(alt, r) => {
                                handle_one(Admission::Enumerated(alt), r);
                            }
                            Submission::Streamed(RegionOffer::Single(price, r)) => {
                                handle_one(Admission::Streamed(price), r);
                            }
                            Submission::Streamed(RegionOffer::Pending { .. }) => {
                                stream_error = Some(PartitionError::InvalidProposal {
                                    detail: "deferred formation pending offers must be resolved before S5 joint search".into(),
                                });
                            }
                        }
                    };

                    let cuts = match propose_region_kernels(&ctx, &mut admit) {
                        Ok(c) => c,
                        Err(error) => {
                            let message = format!("entries {positions:?}: {error}");
                            for &p in &positions {
                                push_unique_bounded(
                                    &mut per_node_rejections[p],
                                    message.clone(),
                                    16,
                                );
                            }
                            match error {
                                CombineFrontierError::BoundedSearchExhausted { cuts, .. } => {
                                    unresolved.extend(cuts.into_iter().map(|cut| {
                                        SearchGap::Frontier {
                                            positions: positions.clone(),
                                            cut,
                                        }
                                    }));
                                }
                                CombineFrontierError::NoProviderCoverage { .. }
                                | CombineFrontierError::EmptyMandatoryOps => {
                                    unresolved.push(SearchGap::NoProviderCoverage {
                                        positions: positions.clone(),
                                        detail: message,
                                    });
                                }
                                CombineFrontierError::ProvenInfeasible { .. }
                                | CombineFrontierError::RejectedSpan { .. } => {}
                                CombineFrontierError::InvariantViolation { detail } => {
                                    return Err(PartitionError::InvalidProposal { detail });
                                }
                            }
                            continue;
                        }
                    };
                    if let Some(err) = stream_error {
                        return Err(err);
                    }
                    unresolved.extend(cuts.into_iter().map(|cut| SearchGap::Frontier {
                        positions: positions.clone(),
                        cut,
                    }));
                    if other_protocols != 0 {
                        unresolved.push(SearchGap::SharedExchange {
                            positions: positions.clone(),
                            other_protocols,
                        });
                    }
                    if !alts.is_empty() {
                        prepared_regions.push(PreparedRegion {
                            info,
                            alternatives: alts,
                        });
                    }
                }
                Err(reason) => {
                    if let PartitionCutReason::UnrepresentedPrecedence { producer, consumer } =
                        &reason
                    {
                        unresolved.push(SearchGap::NoProviderCoverage {
                            positions: positions.clone(),
                            detail: format!(
                                "fusion cannot carry execution order {producer} -> {consumer}"
                            ),
                        });
                    }
                    if positions == [start, start + 1] {
                        let msg = format!(
                            "cut required between {} and {}: {:?}",
                            nodes[start].entry_name, nodes[start + 1].entry_name, reason
                        );
                        push_unique_bounded(&mut per_node_rejections[start], msg.clone(), 16);
                        push_unique_bounded(&mut per_node_rejections[start + 1], msg, 16);
                    }
                }
            }
        }
    }

    solve_prepared_joint_partition(
        nodes,
        &dag_index,
        target,
        resources,
        required_ctas,
        submitted,
        coupling,
        price_arena,
        executions,
        evidence,
        prices,
        openings,
        layouts,
        active_service_mask,
        shared_nonzero,
        any_serialize_workgroup,
        unresolved,
        rejected_alternatives,
        per_node_rejections,
        prepared_regions,
        share_evidence,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_prepared_joint_partition<R>(
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    target: &DevicePhysics,
    resources: &ResourceGraph,
    required_ctas: u32,
    submitted: bool,
    coupling: &JointCouplingConfig,
    price_arena: SlotArena<AlternativeId, RegionPrice>,
    executions: AlternativeArena,
    mut evidence: SlotArena<AlternativeId, R>,
    mut prices: LaunchPrices<'_>,
    openings: OpeningRegistry,
    layouts: LayoutInterner,
    mut active_service_mask: [bool; JOINT_SERVICE_COUNT],
    mut shared_nonzero: [bool; 4],
    mut any_serialize_workgroup: bool,
    unresolved: Vec<SearchGap>,
    rejected_alternatives: Vec<(String, String)>,
    per_node_rejections: Vec<Vec<String>>,
    prepared_regions: Vec<PreparedRegion>,
    share_evidence: Option<fn(&R) -> R>,
) -> Result<SearchProgress<JointPartitionSearchResult<R>>, PartitionError> {
    let n = nodes.len();
    let device = target.spec();
    // 2. Discover active cross-region transfer service axes across all indexed
    //    wires (checking calibrated rates strictly — zero silent masking).
    let mut all_wire_bytes_sum: Option<u64> = Some(0);
    for w in dag_index.wires.values() {
        let bytes = w.producer_port.byte_size;
        if bytes == 0 {
            continue;
        }
        all_wire_bytes_sum = all_wire_bytes_sum.and_then(|acc| acc.checked_add(bytes));
        let scope = MaterializationScope::Wire {
            distinct_bytes: bytes,
        };
        for mult in [1u64, 2u64] {
            let total = bytes.checked_mul(mult).ok_or_else(|| {
                PartitionError::InvalidProposal {
                    detail: "wire byte size exceeds u64".into(),
                }
            })?;
            let (_, load) = prices
                .transfer_work(
                    TransferBytes {
                        global: total,
                        l2: 0,
                    },
                    scope,
                )
                .ok_or_else(|| PartitionError::InvalidProposal {
                    detail: format!("failed to price wire transfer ({total} bytes) in S5 joint search"),
                })?;
            if !load.missing.is_empty() {
                return Err(PartitionError::InvalidProposal {
                    detail: format!(
                        "missing calibrated service rates ({:?}) for wire transfer in S5 joint search",
                        load.missing
                    ),
                });
            }
            any_serialize_workgroup |= load.serialize_workgroup;
            for (idx, &us) in joint_service_components(load).iter().enumerate() {
                if us_to_ps(us)? > 0 || us > 0.0 {
                    if is_shared_workgroup_service(idx) {
                        shared_nonzero[idx - SHARED_SMEM_BASE] = true;
                    } else {
                        active_service_mask[idx] = true;
                    }
                }
            }
        }
    }
    if let Some(sum_bytes) = all_wire_bytes_sum.filter(|&s| s > 0) {
        if let Some(combined) = sum_bytes.checked_mul(2) {
            let scope = MaterializationScope::Wire {
                distinct_bytes: sum_bytes,
            };
            let (_, load) = prices
                .transfer_work(
                    TransferBytes {
                        global: combined,
                        l2: 0,
                    },
                    scope,
                )
                .ok_or_else(|| PartitionError::InvalidProposal {
                    detail: format!("failed to price combined wire transfer ({combined} bytes) in S5 joint search"),
                })?;
            if !load.missing.is_empty() {
                return Err(PartitionError::InvalidProposal {
                    detail: format!(
                        "missing calibrated service rates ({:?}) for combined wire transfer in S5 joint search",
                        load.missing
                    ),
                });
            }
            any_serialize_workgroup |= load.serialize_workgroup;
            for (idx, &us) in joint_service_components(load).iter().enumerate() {
                if us_to_ps(us)? > 0 || us > 0.0 {
                    if is_shared_workgroup_service(idx) {
                        shared_nonzero[idx - SHARED_SMEM_BASE] = true;
                    } else {
                        active_service_mask[idx] = true;
                    }
                }
            }
        }
    }

    if any_serialize_workgroup {
        for (offset, &nonzero) in shared_nonzero.iter().enumerate() {
            if nonzero {
                active_service_mask[SHARED_SMEM_BASE + offset] = true;
            }
        }
    }

    let active_services: Vec<usize> = active_service_mask
        .iter()
        .enumerate()
        .filter_map(|(idx, &active)| active.then_some(idx))
        .collect();
    let clock_dim = 3 + active_services.len() + n;

    // 3. Run the exact S5 factored backward-pullback + forward-quotient solver.
    let problem = ProductionJointProblem {
        nodes,
        dag_index: &dag_index,
        submitted,
        exchange_order: exchange_predecessors(nodes),
        regions: prepared_regions,
        layouts,
        openings,
        max_host_staging_bytes: coupling.max_host_staging_bytes,
        active_services,
        clock_dim,
        transfer_costs: RefCell::new(HashMap::new()),
        matrix_cache: RefCell::new(HashMap::new()),
        fatal_error: RefCell::new(None),
        physics: target,
        resources,
        required_ctas,
    };

    // Always solve with at least `keep_k = 2` internally so picosecond margin
    // qualification (`UniquePlan` vs `CertifiedStrict` vs `WithinQuantizationMargin`)
    // never certifies uniqueness on tied/near-tied plans when caller requested `keep_k == 1`.
    let internal_keep_k = coupling.keep_k.max(2);
    let solution = solve_factored_joint(&problem, internal_keep_k, coupling.record_discards);
    if let Some(err) = problem.take_error() {
        return Err(err);
    }

    if solution.best_words.is_empty() {
        let target_name = super::device_display_name(device);
        let node_rejections = per_node_rejections
            .into_iter()
            .find(|r| !r.is_empty())
            .unwrap_or_default();
        return Err(PartitionError::InfeasiblePrefix {
            target_name,
            prefix_len: n,
            unresolved,
            node_rejections,
        });
    }

    // 4. Independently verify every emitted RayCoverCertificate across all
    //    reachable discrete states before returning.
    let mut certificates = Vec::new();
    for (state, basis) in &solution.bases {
        for (removed_dir, cert) in &basis.certificates {
            assert!(
                verify_cover_certificate(removed_dir, &basis.directions, cert),
                "invariant violation: S5 RayCoverCertificate failed verification at state {state:?}"
            );
        }
        if !basis.certificates.is_empty() || basis.proposed_count > 0 {
            certificates.push(JointStateRayCertificates {
                state: state.clone(),
                directions: basis.directions.clone(),
                certificates: basis.certificates.clone(),
                proposed_count: basis.proposed_count,
                parallel_redundant_count: basis.parallel_redundant_count,
                nonparallel_redundant_count: basis.nonparallel_redundant_count,
            });
        }
    }

    // 5. Independently verify vector-clock replay of each winning word matches
    //    its certified picosecond makespan.
    let root = problem.root_state();
    for (expected_ps, word) in &solution.best_words {
        let mut q = root.clone();
        let mut clocks = problem.initial_clocks();
        for action in word {
            let (_, next_q, matrix) = solution
                .arcs
                .get(&q)
                .and_then(|opts| opts.iter().find(|(a, _, _)| a == action))
                .expect("invariant violation: winning S5 action must exist in arcs");
            clocks = matrix.apply(&clocks);
            q = next_q.clone();
        }
        assert!(
            problem.is_terminal(&q),
            "invariant violation: S5 winning word must reach terminal state"
        );
        let replayed_ps = problem.terminal_row(&q).dot(&clocks);
        if let Some(err) = problem.take_error() {
            return Err(err);
        }
        assert_eq!(
            replayed_ps, *expected_ps,
            "invariant violation: replayed picosecond makespan disagrees with factored solver"
        );
    }

    // 5b. Qualify the picosecond-rounded objective explicitly against exact
    //     unrounded `f64` microsecond replay and worst-case path quantization error.
    let (win_ps, win_word) = solution.best_words[0].clone();
    let runner_pair = solution.best_words.get(1).cloned();
    let runner_up_makespan_ps = runner_pair.as_ref().map(|(ps, _)| *ps);

    let (exact_winner_us, winner_error_bound_half_ps) =
        problem.replay_exact_f64(&win_word, &solution.arcs)?;
    let winner_rounding_err_ps = (win_ps as f64 - exact_winner_us * PS_PER_US).abs();
    assert!(
        winner_rounding_err_ps
            <= MAX_ARC_ROUNDING_ERROR_PS * (winner_error_bound_half_ps as f64) + 1e-3,
        "invariant violation: picosecond rounding error {winner_rounding_err_ps} ps exceeds bound {} ps",
        MAX_ARC_ROUNDING_ERROR_PS * (winner_error_bound_half_ps as f64)
    );

    let (exact_runner_up_us, runner_up_error_bound_half_ps) =
        if let Some((run_ps, ref run_word)) = runner_pair {
            let (exact_us, bound_half_ps) =
                problem.replay_exact_f64(run_word, &solution.arcs)?;
            let run_err_ps = (run_ps as f64 - exact_us * PS_PER_US).abs();
            assert!(
                run_err_ps <= MAX_ARC_ROUNDING_ERROR_PS * (bound_half_ps as f64) + 1e-3,
                "invariant violation: runner-up picosecond rounding error {run_err_ps} ps exceeds bound {} ps",
                MAX_ARC_ROUNDING_ERROR_PS * (bound_half_ps as f64)
            );
            (Some(exact_us), Some(bound_half_ps))
        } else {
            (None, None)
        };

    let global_error_bound_half_ps = problem
        .global_error_bound_half_ps(&solution.arcs)?
        .max(winner_error_bound_half_ps)
        .max(runner_up_error_bound_half_ps.unwrap_or(0));
    let combined_half_ps = winner_error_bound_half_ps.saturating_add(global_error_bound_half_ps);
    let required_strict_gap_ps = i64::try_from(combined_half_ps / 2)
        .unwrap_or(i64::MAX / 4)
        .saturating_add(1);
    let certified_gap_ps = runner_up_makespan_ps.map(|run_ps| run_ps - win_ps);
    let exact_margin_us = exact_runner_up_us.map(|run_us| run_us - exact_winner_us);
    let inverted_under_exact_f64 = exact_margin_us.is_some_and(|m| m < 0.0);
    let status = match certified_gap_ps {
        None => QuantizationMarginStatus::UniquePlan,
        Some(gap_ps) if gap_ps >= required_strict_gap_ps => {
            assert!(
                !inverted_under_exact_f64,
                "invariant violation: CertifiedStrict plan inverted under exact f64 replay (gap_ps={gap_ps}, required={required_strict_gap_ps}, exact_margin_us={exact_margin_us:?})"
            );
            QuantizationMarginStatus::CertifiedStrict
        }
        Some(_) => QuantizationMarginStatus::WithinQuantizationMargin,
    };
    let objective_qualification = PicosecondObjectiveQualification {
        max_arc_error_ps: MAX_ARC_ROUNDING_ERROR_PS,
        winner_error_bound_half_ps,
        runner_up_error_bound_half_ps,
        global_error_bound_half_ps,
        required_strict_gap_ps,
        certified_gap_ps,
        exact_winner_us,
        exact_runner_up_us,
        exact_margin_us,
        inverted_under_exact_f64,
        status,
    };

    let cut_reason = |prev: &LegalRegionInfo, next: &LegalRegionInfo| -> PartitionCutReason {
        let mut merged = prev.positions.clone();
        merged.push(next.positions[0]);
        merged.sort_unstable();
        match check_legal_region_from_effects(nodes, &dag_index, &merged) {
            Err(effect_reason) => effect_reason,
            Ok(_) => PartitionCutReason::Challenger,
        }
    };

    // Determine which AlternativeIds are shared between winner and runner-up
    // so we clone evidence only when shared (and move directly otherwise).
    let runner_alt_ids: HashSet<AlternativeId> = runner_pair
        .as_ref()
        .map(|(_, w)| w.iter().map(|a| a.alternative_id).collect())
        .unwrap_or_default();

    let winner = reconstruct_witness(
        "s5_joint_winner".into(),
        win_ps,
        win_word,
        nodes,
        &dag_index,
        &problem.regions,
        &price_arena,
        &executions,
        &mut prices,
        unresolved.clone(),
        &cut_reason,
        |id| {
            if runner_alt_ids.contains(&id) {
                if let Some(share) = share_evidence {
                    return share(evidence.get(id));
                }
            }
            evidence.take(id)
        },
    )?;

    let runner_up = if coupling.keep_k >= 2 {
        if let (Some((run_ps, ref run_word)), Some(share)) = (&runner_pair, share_evidence) {
            let win_alt_ids: HashSet<AlternativeId> = winner
                .action_word
                .iter()
                .map(|a| a.alternative_id)
                .collect();
            let mut runner_taken: HashSet<AlternativeId> = HashSet::new();
            Some(reconstruct_witness(
                "s5_joint_runner_up".into(),
                *run_ps,
                run_word.clone(),
                nodes,
                &dag_index,
                &problem.regions,
                &price_arena,
                &executions,
                &mut prices,
                unresolved.clone(),
                &|_, _| PartitionCutReason::Challenger,
                |id| {
                    if win_alt_ids.contains(&id) || !runner_taken.insert(id) {
                        share(evidence.get(id))
                    } else {
                        evidence.take(id)
                    }
                },
            )?)
        } else {
            None
        }
    } else {
        None
    };

    // Always reconstruct priced `(dag, cost)` witnesses for `runner_up` and any
    // additional near-ties within the quantization margin so `DecisionFold` has
    // genuine rival evidence even when `share_evidence` is absent or `keep_k == 1`.
    let mut rival_observations = Vec::new();
    if let Some(ref second) = runner_up {
        rival_observations.push((second.dag.clone(), second.cost.clone()));
    } else if let Some((_, ref run_word)) = runner_pair {
        let (dag, cost, _) = reconstruct_dag_cost(
            "s5_joint_runner_up".into(),
            run_word,
            nodes,
            &dag_index,
            &problem.regions,
            &price_arena,
            &mut prices,
        )?;
        rival_observations.push((dag, cost));
    }
    for (idx, (cand_ps, cand_word)) in solution.best_words.iter().enumerate().skip(2) {
        if *cand_ps - win_ps < required_strict_gap_ps {
            let (dag, cost, _) = reconstruct_dag_cost(
                format!("s5_joint_rival_{idx}"),
                cand_word,
                nodes,
                &dag_index,
                &problem.regions,
                &price_arena,
                &mut prices,
            )?;
            rival_observations.push((dag, cost));
        }
    }

    let result = JointPartitionSearchResult {
        winner,
        runner_up,
        runner_up_makespan_ps,
        rival_observations,
        bases: solution.bases,
        certificates,
        discarded: solution.discarded,
        stats: solution.stats,
        objective_qualification,
        unresolved,
        arena: executions,
        rejected_alternatives,
    };
    assert!(
        result.verify_all_certificates(),
        "invariant violation: emitted S5 RayCoverCertificates failed verification"
    );
    Ok(SearchProgress::Complete(result))
}

/// Clean S5 hook invoked by `partition::search_partitions` whenever
/// `GlobalSearchConfig::joint_coupling` is `Some`. Never falls back to an
/// uncoupled or greedy heuristic.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_partitions_joint<F, R>(
    nodes: &[StepOperatorNode],
    target: &DevicePhysics,
    resources: &ResourceGraph,
    config: &GlobalSearchConfig<'_>,
    coupling: &JointCouplingConfig,
    propose_region_kernels: F,
    restore: Option<fn(&R) -> RegionAlternative>,
    challenger: Option<Comparison<'_, R>>,
) -> Result<SearchProgress<(GlobalPartitionSearchResult, Vec<R>)>, PartitionError>
where
    F: FnMut(&RegionCandidateContext<'_>, &mut dyn FnMut(Submission<R>))
        -> Result<Vec<FrontierCut>, CombineFrontierError>,
{
    let share_evidence = challenger.as_ref().map(|c| c.share);
    let joint_res = solve_production_joint_partition(
        nodes,
        target,
        resources,
        config,
        coupling,
        propose_region_kernels,
        restore,
        share_evidence,
    )?;
    let joint = match joint_res {
        SearchProgress::Complete(res) => res,
        SearchProgress::FormationRequired(req) => return Ok(SearchProgress::FormationRequired(req)),
    };
    finish_search_partitions_joint(nodes, target, resources, config, joint, challenger, 0, 0)
}

/// Run exact S5 factored max-plus pullback directly on proposals already
/// admitted by the unified `partition.rs` front-end (zero re-invocation of
/// `propose_region_kernels`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_partitions_joint_from_admitted<R>(
    nodes: &[StepOperatorNode],
    dag_index: &DagIndex<'_>,
    target: &DevicePhysics,
    resources: &ResourceGraph,
    config: &GlobalSearchConfig<'_>,
    coupling: &JointCouplingConfig,
    proposals_by_region: Vec<(LegalRegionInfo, std::ops::Range<usize>)>,
    arena: SlotArena<AlternativeId, RegionPrice>,
    mut executions: AlternativeArena,
    mut evidence: SlotArena<AlternativeId, R>,
    unresolved: Vec<SearchGap>,
    rejected_alternatives: Vec<(String, String)>,
    per_node_rejections: Vec<Vec<String>>,
    restore: Option<fn(&R) -> RegionAlternative>,
    challenger: Option<Comparison<'_, R>>,
    separator_treewidth_bound: usize,
    separator_clique_lower_bound: usize,
) -> Result<SearchProgress<(GlobalPartitionSearchResult, Vec<R>)>, PartitionError> {
    let required_ctas = if crate::planner::has_loaded_residency(target.spec()) {
        config
            .request
            .map_or(1, |(options, _)| options.min_ctas_per_sm.max(1))
    } else {
        1
    };
    let submitted = config.predecessors.is_some();
    let mut price_arena = SlotArena::<AlternativeId, RegionPrice>::new();
    let mut joint_execs = AlternativeArena::new();
    let mut joint_evidence = SlotArena::<AlternativeId, R>::new();
    let mut prices = LaunchPrices::new(target, resources, required_ctas);
    let mut openings = OpeningRegistry::from_coupling(coupling);
    let mut layouts = LayoutInterner::new();
    let mut active_service_mask = [false; JOINT_SERVICE_COUNT];
    let mut shared_nonzero = [false; 4];
    let mut any_serialize_workgroup = false;
    let mut prepared_regions: Vec<PreparedRegion> = Vec::with_capacity(proposals_by_region.len());

    for (info, ids) in proposals_by_region {
        let mut alts = Vec::new();
        for raw in ids {
            let orig_id = AlternativeId(raw);
            let price = arena.get(orig_id).clone();
            let ev = evidence.take(orig_id);
            let exec = if let Some(restore_fn) = restore {
                restore_fn(&ev)
            } else {
                executions.take(orig_id)
            };
            let new_id = price_arena.insert(price);
            assert_eq!(joint_execs.insert(exec), new_id);
            assert_eq!(joint_evidence.insert(ev), new_id);
            let prepared = prepare_region_alt(
                &info,
                new_id,
                price_arena.get(new_id),
                Some(joint_execs.get(new_id)),
                dag_index,
                &mut prices,
                &mut openings,
                &mut layouts,
                &mut active_service_mask,
                &mut shared_nonzero,
                &mut any_serialize_workgroup,
            )?;
            alts.push(prepared);
        }
        if !alts.is_empty() {
            prepared_regions.push(PreparedRegion {
                info,
                alternatives: alts,
            });
        }
    }
    drop(arena);
    drop(executions);
    drop(evidence);

    let share_evidence = challenger.as_ref().map(|c| c.share);
    let joint = match solve_prepared_joint_partition(
        nodes,
        dag_index,
        target,
        resources,
        required_ctas,
        submitted,
        coupling,
        price_arena,
        joint_execs,
        joint_evidence,
        prices,
        openings,
        layouts,
        active_service_mask,
        shared_nonzero,
        any_serialize_workgroup,
        unresolved,
        rejected_alternatives,
        per_node_rejections,
        prepared_regions,
        share_evidence,
    )? {
        SearchProgress::Complete(res) => res,
        SearchProgress::FormationRequired(req) => return Ok(SearchProgress::FormationRequired(req)),
    };

    finish_search_partitions_joint(
        nodes,
        target,
        resources,
        config,
        joint,
        challenger,
        separator_treewidth_bound,
        separator_clique_lower_bound,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_search_partitions_joint<R>(
    nodes: &[StepOperatorNode],
    target: &DevicePhysics,
    resources: &ResourceGraph,
    config: &GlobalSearchConfig<'_>,
    joint: JointPartitionSearchResult<R>,
    challenger: Option<Comparison<'_, R>>,
    separator_treewidth_bound: usize,
    separator_clique_lower_bound: usize,
) -> Result<SearchProgress<(GlobalPartitionSearchResult, Vec<R>)>, PartitionError> {

    let required_ctas = if crate::planner::has_loaded_residency(target.spec()) {
        config
            .request
            .map_or(1, |(options, _)| options.min_ctas_per_sm.max(1))
    } else {
        1
    };

    let runner_up_makespan_ps = joint.runner_up_makespan_ps;
    let proof = JointFactoredProof {
        certified_makespan_ps: joint.winner.certified_makespan_ps,
        runner_up_makespan_ps,
        selected_opening: joint.winner.selected_opening,
        peak_staging_bytes: joint.winner.peak_staging_bytes,
        stats: joint.stats.clone(),
        certificates: joint.certificates,
        objective_qualification: joint.objective_qualification,
    };

    if let (Some(request), Some(second)) = (challenger, joint.runner_up) {
        let same_as_winner = joint.winner.action_word.len() == second.action_word.len()
            && joint
                .winner
                .action_word
                .iter()
                .zip(&second.action_word)
                .zip(joint.winner.regions.iter().zip(&second.regions))
                .all(|((wa, sa), ((_, wev), (_, sev)))| {
                    wa.positions == sa.positions
                        && (request.same)(
                            &joint.arena,
                            wa.alternative_id,
                            wev,
                            sa.alternative_id,
                            sev,
                        )
                });
        if !same_as_winner {
            *request.result = Some(Challenger {
                plan: second.plan,
                dag: second.dag,
                cost: second.cost,
                regions: second.regions,
            });
        }
    }

    let winner = joint.winner;
    let chosen_alternatives: Vec<AlternativeId> = winner
        .action_word
        .iter()
        .map(|a| a.alternative_id)
        .collect();
    let total_launch_count = winner.plan.fused_launch_count;
    let region_count = winner.plan.regions.len();

    let mut pos_to_region = vec![0usize; nodes.len()];
    for (ridx, grp) in winner.plan.regions.iter().enumerate() {
        for &node_idx in &grp.node_indices {
            if let Some(pos) = nodes.iter().position(|n| n.node_idx == node_idx) {
                pos_to_region[pos] = ridx;
            }
        }
    }

    let mut region_launch_ranges: Vec<(usize, usize)> = Vec::with_capacity(region_count);
    let mut launch_cursor = 0usize;
    for &alt_id in &chosen_alternatives {
        let count = joint.arena.get(alt_id).priced_launches().len();
        region_launch_ranges.push((launch_cursor, launch_cursor + count));
        launch_cursor += count;
    }

    let mut traffic = vec![TierByteSummary::default(); region_count];
    let mut launch_region = Vec::with_capacity(winner.dag.nodes.len());
    for (ridx, &(start, end)) in region_launch_ranges.iter().enumerate() {
        launch_region.resize(end, ridx);
        let summary = &mut traffic[ridx];
        for cost in &winner.cost.node_costs[start..end] {
            summary.global_bytes = summary.global_bytes.saturating_add(cost.service_load.dram_bytes);
            summary.l2_bytes = summary.l2_bytes.saturating_add(cost.service_load.l2_bytes);
            summary.working_set_bytes = summary
                .working_set_bytes
                .saturating_add(cost.service_load.working_set_bytes);
        }
    }
    for edge in &winner.dag.edges {
        let summary = &mut traffic[launch_region[edge.from]];
        if edge.uses_working_set(target) {
            summary.working_set_bytes = summary
                .working_set_bytes
                .saturating_add(edge.traffic.global)
                .saturating_add(edge.traffic.l2);
        } else {
            summary.global_bytes = summary.global_bytes.saturating_add(edge.traffic.global);
            summary.l2_bytes = summary.l2_bytes.saturating_add(edge.traffic.l2);
        }
    }

    let mut origin_manifests = Vec::with_capacity(nodes.len());
    for (pos, node) in nodes.iter().enumerate() {
        let ridx = pos_to_region[pos];
        let alt_id = chosen_alternatives[ridx];
        let entry = joint.arena.get(alt_id);
        let grp = &winner.plan.regions[ridx];
        let (l_start, l_end) = region_launch_ranges[ridx];
        let realized_kernels: Vec<usize> = (l_start..l_end).collect();
        let region_cp_us: f64 = realized_kernels
            .iter()
            .map(|&li| winner.cost.node_costs[li].predicted_critical_path_us)
            .sum();
        origin_manifests.push(OriginLaunchManifest {
            origin: format!("{}#{}", node.entry_name, node.node_idx),
            node_idx: node.node_idx,
            region_idx: ridx,
            chosen_recipe: entry.alternative.physical_spec.id.clone(),
            rejected_reasons: Vec::new(),
            realized_kernels,
            smem_bytes: entry.peak_smem_bytes().min(u32::MAX as u64) as u32,
            barrier_count: entry.total_barrier_count(),
            bytes_by_tier: TierByteSummary {
                smem_bytes: entry.peak_smem_bytes(),
                elided_dram_bytes: grp.elided_bytes,
                ..traffic[ridx]
            },
            critical_path_ns: (region_cp_us.max(0.0) * 1_000.0).round() as u64,
        });
    }

    let decision = if nodes.is_empty() {
        Decision::empty(target, winner.dag.id.clone())
    } else {
        let mut fold = DecisionFold::new(target);
        fold.observe(
            PlanCoordinate::streamed(0),
            &winner.dag,
            &winner.cost,
            target,
            resources,
            required_ctas,
        );
        for (idx, (rival_dag, rival_cost)) in joint.rival_observations.iter().enumerate() {
            fold.observe(
                PlanCoordinate::streamed(idx + 1),
                rival_dag,
                rival_cost,
                target,
                resources,
                required_ctas,
            );
        }
        if !winner.plan.unresolved.is_empty() {
            fold.incomplete_search();
        }
        fold.finish(&winner.dag.id)
    };
    let menu_scope = compute_menu_scope(target.spec(), &winner.plan.unresolved);

    let witnesses: Vec<R> = winner.regions.into_iter().map(|(_, ev)| ev).collect();
    let stats = GlobalSearchStats {
        region_proposals_evaluated: joint.stats.forward_transitions,
        states_generated: joint.stats.discrete_states,
        states_dominance_pruned: joint.stats.discarded_with_witnesses,
        peak_prefix_states: joint.stats.peak_generators,
        infeasible_candidates_rejected: joint.rejected_alternatives.len(),
        complete_plans_evaluated: joint.rival_observations.len() + 1,
    };

    let selection_receipt = super::search::SelectionReceipt {
        strategy_used: super::search::ExactStrategyUsed::S5MaxPlusPullback,
        zero_approximations: true,
        states_generated: joint.stats.discrete_states,
        pruned_by_componentwise: 0,
        pruned_by_diff_bounds: 0,
        pruned_by_formation_floor: 0,
        pruned_by_s5_quotient: joint.stats.discarded_with_witnesses,
        peak_live_states: joint.stats.peak_generators,
        peak_table_bytes: joint
            .stats
            .discrete_states
            .saturating_mul(std::mem::size_of::<ProductionJointState>()),
        spilled_to_dfs: false,
        distinct_templates_solved: 0,
        blocks_composed: 0,
        separator_treewidth_bound,
        separator_clique_lower_bound,
    };

    let global = GlobalPartitionSearchResult {
        objective: config.objective,
        decision,
        menu_scope,
        formation_exclusions: None,
        scope: crate::quote::QuoteScope::of(
            target.spec(),
            nodes,
            config.request,
            config.scan_visits,
        ),
        plan: winner.plan,
        arena: joint.arena,
        chosen_alternatives,
        winning_dag: winner.dag,
        winning_cost: winner.cost,
        total_launch_count,
        region_count,
        origin_manifests,
        rejected_alternatives: joint.rejected_alternatives,
        stats,
        joint_proof: Some(proof),
        selection_receipt,
    };
    Ok(SearchProgress::Complete((global, witnesses)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serialize_workgroup_4_axis_lifting_matches_exact_nonlinear_bottleneck() {
        // Launch A: smem=1, dram=10, l2=0, serialize_workgroup=true
        // Launch B: smem=1, dram=0, l2=10, serialize_workgroup=false
        // Naive per-launch sum of `shared_us` gives (1+10) + 0 = 11 (or (1+10)+(1+10)=22
        // if both serialize). Exact combined `DeviceServiceLoad::bottleneck_us()` is
        // (1+1) + max(10, 10, 0, 0) = 12.0, which matches the 4 lifted linear axes!
        let a = DeviceServiceLoad {
            smem_us: 1.0,
            dram_us: 10.0,
            serialize_workgroup: true,
            ..Default::default()
        };
        let b = DeviceServiceLoad {
            smem_us: 1.0,
            l2_us: 10.0,
            serialize_workgroup: false,
            ..Default::default()
        };
        let mut combined = a;
        combined += b;
        let expected = combined.bottleneck_us();
        assert!((expected - 12.0).abs() < 1e-12);

        let ca = joint_service_components(a);
        let cb = joint_service_components(b);
        let summed_max = (0..JOINT_SERVICE_COUNT)
            .map(|i| ca[i] + cb[i])
            .fold(0.0f64, f64::max);
        assert!(
            (summed_max - expected).abs() < 1e-12,
            "4-axis lifted linear sum max ({summed_max}) must equal DeviceServiceLoad::bottleneck_us ({expected})"
        );
    }
}
