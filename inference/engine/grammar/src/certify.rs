//! Greedy-exactness certification.
//!
//! llguidance lexes greedily without backtracking: a lexeme ends only when
//! the next byte kills every allowed lexeme, and all lexemes accepting there
//! are emitted. A string is lost exactly when a completed lexeme `a` is
//! abandoned because a lexeme `b` allowed with it consumes a byte that may
//! follow `a`. This module finds every such pair over a sound
//! over-approximation of the lexemes an Earley row can allow together, and
//! renders the lexemes involved at character level until none remain.
//! One-character lexemes never extend one another, so the loop terminates.
//!
//! An Earley row allows the lexemes of its own position and, where that
//! position can finish its rule, those of the caller that is actually
//! waiting. Allowed sets are therefore kept per calling context rather than
//! merged across every caller of a rule.
use crate::{
    language::{Question, Regexes},
    lexeme::{self, Earley, EdgeKind, LexemeEdge, Plan, PlanKey},
    network::{Network, RuleId},
    terminal::{intersects, union, Allowance, Bytes, Class, TermId, Terms},
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Calling contexts kept apart per rule; beyond this they are merged, which
/// only over-approximates what is allowed together.
const CONTEXTS: usize = 1024;
/// Global bitset-byte budget across all rules' `after` (and `site_continuations`)
/// context lists in `analyze()`. Past this, the largest uncollapsed context list
/// is folded into a single sound union set so peak memory stays bounded even on
/// grammars with thousands of rules, sites, and occurrences.
const MAX_CONTEXT_BYTES: usize = 16 * 1024 * 1024;
/// Global bitset-byte budget across `Analysis::allowed` in `analyze()`. Past
/// this, remaining exiting positions collapse to their single sound union set.
const MAX_ALLOWED_BYTES: usize = 16 * 1024 * 1024;
/// Maximum pairwise combinations expanded from two context lists before
/// collapsing both sides to their sound union `union(left) ∪ union(right)`.
const PAIR_PRODUCT_LIMIT: usize = 64;
/// Maximum distinct occurrence sets kept apart in `simultaneity()`; beyond
/// this, additional sets are folded into one sound overflow union set.
const SIMULTANEITY_SETS: usize = 1024;
/// Maximum shared call-site pairs kept apart per callee in `analyze()`; beyond
/// this, all participating sites for that callee collapse to one sound union.
const SHARED_PAIRS_PER_CALLEE: usize = 64;
/// Maximum `(p, q)` pairs of call-predicting positions kept apart in `Together`;
/// beyond this, participating positions collapse to one set (O(P) instead of O(P^2)).
const TOGETHER_PAIRS: usize = 4096;

struct Occurrence {
    edge: LexemeEdge,
    lexeme: TermId,
    end: usize,
    single: bool,
}

type Set = Vec<u64>;

fn set_new(size: usize) -> Set {
    vec![0; size.div_ceil(64)]
}
fn set_insert(set: &mut Set, index: usize) {
    set[index / 64] |= 1 << (index % 64);
}
fn set_union(target: &mut Set, source: &Set) -> bool {
    let mut changed = false;
    for (t, s) in target.iter_mut().zip(source) {
        let merged = *t | s;
        changed |= merged != *t;
        *t = merged;
    }
    changed
}
fn set_or(a: &Set, b: &Set) -> Set {
    a.iter().zip(b).map(|(x, y)| x | y).collect()
}
fn union_all(sets: &[Set]) -> Set {
    let mut merged = sets[0].clone();
    for set in &sets[1..] {
        set_union(&mut merged, set);
    }
    merged
}
fn set_iter(set: &Set) -> impl Iterator<Item = usize> + '_ {
    set.iter().enumerate().flat_map(|(word, &bits)| {
        let mut remaining = bits;
        let base = word * 64;
        std::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            let bit = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            Some(base + bit)
        })
    })
}

fn subset(a: &Set, b: &Set) -> bool {
    a.iter().zip(b).all(|(x, y)| x & !y == 0)
}

fn set_is_empty(set: &Set) -> bool {
    set.iter().all(|&word| word == 0)
}

/// Calling contexts for one rule: up to `CONTEXTS` distinct sets (with full
/// subset subsumption up to `PAIR_PRODUCT_LIMIT` and O(1) hash deduplication
/// above that), which permanently collapses to a single monotonically growing
/// union once `CONTEXTS` is exceeded so it never regrows and re-collapses.
#[derive(Clone, Default)]
struct Contexts {
    sets: Vec<Set>,
    known: HashSet<Set>,
    collapsed: bool,
}

impl Contexts {
    /// Add `set` unless an existing context already covers it; past `CONTEXTS`,
    /// permanently collapse into one union set.
    fn add(&mut self, set: Set) -> bool {
        if self.collapsed {
            return set_union(&mut self.sets[0], &set);
        }
        if self.known.contains(&set) {
            return false;
        }
        if self.sets.len() <= PAIR_PRODUCT_LIMIT {
            if self.sets.iter().any(|existing| subset(&set, existing)) {
                return false;
            }
            self.sets.retain(|existing| {
                if subset(existing, &set) {
                    self.known.remove(existing);
                    false
                } else {
                    true
                }
            });
        }
        if self.sets.len() < CONTEXTS {
            self.known.insert(set.clone());
            self.sets.push(set);
            return true;
        }
        let mut merged = set;
        for existing in &self.sets {
            set_union(&mut merged, existing);
        }
        self.known.clear();
        self.known.shrink_to_fit();
        self.sets = vec![merged];
        self.collapsed = true;
        true
    }

    /// Permanently collapse this rule's contexts into one sound union set,
    /// freeing `known` and returning how many sets were eliminated.
    fn collapse(&mut self) -> usize {
        if self.collapsed || self.sets.len() <= 1 {
            self.known = HashSet::new();
            self.collapsed = !self.sets.is_empty();
            return 0;
        }
        let freed = self.sets.len() - 1;
        let merged = union_all(&self.sets);
        self.known = HashSet::new();
        self.sets = vec![merged];
        self.collapsed = true;
        freed
    }

    /// Add every pairwise union from `left × right`, collapsing both sides into
    /// a single sound union when already collapsed or when the product exceeds
    /// `PAIR_PRODUCT_LIMIT`.
    fn add_product(&mut self, left: &[Set], right: &[Set]) -> bool {
        if left.is_empty() || right.is_empty() {
            return false;
        }
        if self.collapsed || left.len().saturating_mul(right.len()) > PAIR_PRODUCT_LIMIT {
            let merged = set_or(&union_all(left), &union_all(right));
            return self.add(merged);
        }
        let mut changed = false;
        for x in left {
            for y in right {
                changed |= self.add(set_or(x, y));
            }
        }
        changed
    }
}

/// Bounded collection of occurrence sets for `simultaneity()`.
///
/// Keeps at most `limit` distinct non-subsumed sets plus at most one
/// monotonically growing overflow union set, guaranteeing bounded memory while
/// preserving a sound over-approximation of every inserted set.
struct SetPool {
    sets: Vec<Set>,
    known: HashSet<Set>,
    overflow: Option<usize>,
    overflow_dirty: bool,
    limit: usize,
}

impl SetPool {
    fn new(limit: usize) -> Self {
        Self {
            sets: Vec::new(),
            known: HashSet::new(),
            overflow: None,
            overflow_dirty: false,
            limit,
        }
    }

    /// Insert an initial set before scanning begins, allowing existing subsets
    /// to be removed in place while `sets.len() <= PAIR_PRODUCT_LIMIT`.
    fn seed(&mut self, set: Set) {
        if let Some(idx) = self.overflow {
            if !subset(&set, &self.sets[idx])
                && !self.known.contains(&set)
                && set_union(&mut self.sets[idx], &set)
            {
                self.overflow_dirty = true;
            }
            return;
        }
        if self.known.contains(&set) {
            return;
        }
        if self.sets.len() <= PAIR_PRODUCT_LIMIT {
            if self.sets.iter().any(|existing| subset(&set, existing)) {
                return;
            }
            self.sets.retain(|existing| {
                if subset(existing, &set) {
                    self.known.remove(existing);
                    false
                } else {
                    true
                }
            });
        }
        if self.sets.len() < self.limit {
            self.known.insert(set.clone());
            self.sets.push(set);
        } else {
            let idx = self.sets.len();
            self.sets.push(set);
            self.overflow = Some(idx);
            self.overflow_dirty = true;
        }
    }

    /// Insert a set discovered during scanning without shifting existing indices.
    fn insert(&mut self, set: Set) {
        if let Some(idx) = self.overflow {
            if !subset(&set, &self.sets[idx])
                && !self.known.contains(&set)
                && set_union(&mut self.sets[idx], &set)
            {
                self.overflow_dirty = true;
            }
            return;
        }
        if self.known.contains(&set) {
            return;
        }
        if self.sets.len() <= PAIR_PRODUCT_LIMIT
            && self.sets.iter().any(|existing| subset(&set, existing))
        {
            return;
        }
        if self.sets.len() < self.limit {
            self.known.insert(set.clone());
            self.sets.push(set);
        } else {
            let idx = self.sets.len();
            self.sets.push(set);
            self.overflow = Some(idx);
            self.overflow_dirty = true;
        }
    }

    /// Insert `left × right`, collapsing to `union_left ∪ union_right` whenever
    /// expanding the product would exceed `PAIR_PRODUCT_LIMIT` or `self.limit`.
    fn insert_product(
        &mut self,
        left: &[Set],
        right: &[Set],
        union_left: &Set,
        union_right: &Set,
    ) {
        if left.is_empty() || right.is_empty() {
            return;
        }
        let product = left.len().saturating_mul(right.len());
        if self.overflow.is_some()
            || product > PAIR_PRODUCT_LIMIT
            || self.sets.len().saturating_add(product) > self.limit
        {
            self.insert(set_or(union_left, union_right));
            return;
        }
        for l in left {
            for r in right {
                self.insert(set_or(l, r));
            }
        }
    }

    /// Indices newly added or expanded since the previous scan.
    fn take_scan_indices(&mut self, scanned: &mut usize) -> Vec<usize> {
        let mut batch: Vec<usize> = (*scanned..self.sets.len()).collect();
        *scanned = self.sets.len();
        if let Some(idx) = self.overflow {
            if self.overflow_dirty {
                self.overflow_dirty = false;
                if !batch.contains(&idx) {
                    batch.push(idx);
                }
            }
        }
        batch
    }

    fn into_sets(self) -> Vec<Set> {
        self.sets
    }
}

/// Positions that may be active together in one Earley row (restricted to
/// positions that predict at least one call site, since only those affect
/// `analyze()`). Collapses to a flat set of positions past `TOGETHER_PAIRS`.
#[derive(Clone)]
enum Together {
    Pairs(BTreeSet<(usize, usize)>),
    Collapsed(BTreeSet<usize>),
}

impl Together {
    fn new() -> Self {
        Self::Pairs(BTreeSet::new())
    }

    fn insert_pair(&mut self, p: usize, q: usize) -> bool {
        if p == q {
            return false;
        }
        let (p, q) = if p < q { (p, q) } else { (q, p) };
        match self {
            Self::Pairs(pairs) => {
                if !pairs.insert((p, q)) {
                    return false;
                }
                if pairs.len() > TOGETHER_PAIRS {
                    let mut positions = BTreeSet::new();
                    for &(a, b) in pairs.iter() {
                        positions.insert(a);
                        positions.insert(b);
                    }
                    *self = Self::Collapsed(positions);
                }
                true
            }
            Self::Collapsed(positions) => {
                let a = positions.insert(p);
                let b = positions.insert(q);
                a || b
            }
        }
    }

    fn insert_group(&mut self, members: &[usize]) {
        if members.len() < 2 {
            return;
        }
        if matches!(self, Self::Collapsed(_))
            || members.len().saturating_mul(members.len() - 1) / 2 > TOGETHER_PAIRS
        {
            self.collapse_with(members.iter().copied());
            return;
        }
        for (i, &p) in members.iter().enumerate() {
            for &q in &members[i + 1..] {
                self.insert_pair(p, q);
            }
        }
    }

    fn insert_cross(&mut self, left: &[usize], right: &[usize]) {
        if left.is_empty() || right.is_empty() {
            return;
        }
        if matches!(self, Self::Collapsed(_))
            || left.len().saturating_mul(right.len()) > TOGETHER_PAIRS
        {
            // Only pairs with p != q contribute; if both sides are the exact
            // same single element, nothing is paired.
            if left.len() == 1 && right.len() == 1 && left[0] == right[0] {
                return;
            }
            self.collapse_with(left.iter().chain(right.iter()).copied());
            return;
        }
        for &p in left {
            for &q in right {
                self.insert_pair(p, q);
            }
        }
    }

    fn collapse_with(&mut self, extra: impl IntoIterator<Item = usize>) {
        let mut positions = match std::mem::replace(self, Self::Collapsed(BTreeSet::new())) {
            Self::Pairs(pairs) => {
                let mut set = BTreeSet::new();
                for (a, b) in pairs {
                    set.insert(a);
                    set.insert(b);
                }
                set
            }
            Self::Collapsed(set) => set,
        };
        positions.extend(extra);
        *self = Self::Collapsed(positions);
    }

    fn merge_from(&mut self, other: &Self) -> bool {
        match other {
            Self::Pairs(pairs) => {
                let mut changed = false;
                for &(p, q) in pairs {
                    changed |= self.insert_pair(p, q);
                }
                changed
            }
            Self::Collapsed(other_pos) => match self {
                Self::Collapsed(self_pos) => {
                    let before = self_pos.len();
                    self_pos.extend(other_pos.iter().copied());
                    self_pos.len() != before
                }
                Self::Pairs(_) => {
                    self.collapse_with(other_pos.iter().copied());
                    true
                }
            },
        }
    }
}

struct Analysis {
    occurrences: Vec<Occurrence>,
    /// Sets of occurrences an Earley row at each position may allow, one
    /// per calling context.
    allowed: Vec<Vec<Set>>,
    /// First bytes of everything allowed at each position.
    next: Vec<Bytes>,
    /// Whether each position predicts at least one call site.
    has_call: Vec<bool>,
}

/// Allowed sets, given the positions known to be active together.
///
/// Earley shares one callee instance among every item that predicts it at
/// the same input position, and completing it resumes all of them. Call
/// sites predicted together — within one prediction closure, or from two
/// positions active together — therefore contribute their continuations to
/// one context of the callee.
fn analyze(plan: &Plan, terms: &Terms, together: &Together) -> Analysis {
    let mut offsets = Vec::with_capacity(plan.rules.len());
    let mut positions = 0usize;
    for rule in &plan.rules {
        offsets.push(positions);
        positions += rule.boundaries as usize;
    }
    let position = |rule: usize, boundary: u32| offsets[rule] + boundary as usize;
    let rule_of = {
        let mut rule_of = vec![0; positions];
        for (index, rule) in plan.rules.iter().enumerate() {
            for boundary in 0..rule.boundaries {
                rule_of[position(index, boundary)] = index;
            }
        }
        rule_of
    };

    let mut occurrences = Vec::new();
    let mut direct = vec![Vec::new(); positions];
    for (edge, lexeme, from, to) in plan.lexemes() {
        let rule = edge.rule();
        direct[position(rule, from)].push(occurrences.len());
        occurrences.push(Occurrence {
            edge,
            lexeme,
            end: position(rule, to),
            single: terms.single_character(lexeme),
        });
    }
    let empty = set_new(occurrences.len());

    // Rules that can match the empty text.
    let mut nullable = vec![false; plan.rules.len()];
    loop {
        let mut changed = false;
        for (index, rule) in plan.rules.iter().enumerate() {
            if nullable[index] {
                continue;
            }
            let mut reached = vec![false; rule.boundaries as usize];
            reached[0] = true;
            loop {
                let mut grew = false;
                for edge in &rule.edges {
                    let passes = match edge.kind {
                        EdgeKind::Eps => true,
                        EdgeKind::Call { rule, min, .. } => min == 0 || nullable[rule],
                        EdgeKind::Lexeme { .. } => false,
                    };
                    if passes && reached[edge.from as usize] && !reached[edge.to as usize] {
                        reached[edge.to as usize] = true;
                        grew = true;
                    }
                }
                if !grew {
                    break;
                }
            }
            if reached[1] {
                nullable[index] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Within one calling context: moves that consume nothing stay inside
    // the rule (ε, skipping a nullable call); a call contributes the
    // callee's first lexemes.
    let mut moves: Vec<Vec<usize>> = vec![Vec::new(); positions];
    let mut calls: Vec<Vec<usize>> = vec![Vec::new(); positions];
    for (index, rule) in plan.rules.iter().enumerate() {
        for edge in &rule.edges {
            let (from, to) = (position(index, edge.from), position(index, edge.to));
            match edge.kind {
                EdgeKind::Eps => moves[from].push(to),
                EdgeKind::Call {
                    rule: callee, min, ..
                } => {
                    calls[from].push(callee);
                    if min == 0 || nullable[callee] {
                        moves[from].push(to);
                    }
                }
                EdgeKind::Lexeme { .. } => {}
            }
        }
    }
    let mut local: Vec<Set> = vec![empty.clone(); positions];
    let mut exits = vec![false; positions];
    for (index, _) in plan.rules.iter().enumerate() {
        exits[position(index, 1)] = true;
    }
    loop {
        let mut changed = false;
        for p in (0..positions).rev() {
            let mut set = local[p].clone();
            for &occurrence in &direct[p] {
                set_insert(&mut set, occurrence);
            }
            for &callee in &calls[p] {
                let first = local[position(callee, 0)].clone();
                set_union(&mut set, &first);
            }
            let mut exit = exits[p];
            for &q in &moves[p] {
                let reached = local[q].clone();
                set_union(&mut set, &reached);
                exit |= exits[q];
            }
            if set != local[p] || exit != exits[p] {
                local[p] = set;
                exits[p] = exit;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Call sites, and those each position's prediction closure reaches.
    struct Site {
        caller: usize,
        callee: usize,
        to: usize,
        max: Option<u32>,
    }
    let mut sites = Vec::new();
    let mut site_starts = vec![Vec::new(); positions];
    for (index, rule) in plan.rules.iter().enumerate() {
        for edge in &rule.edges {
            if let EdgeKind::Call {
                rule: callee, max, ..
            } = edge.kind
            {
                site_starts[position(index, edge.from)].push(sites.len());
                sites.push(Site {
                    caller: index,
                    callee,
                    to: position(index, edge.to),
                    max,
                });
            }
        }
    }
    let mut predicted: Vec<Set> = vec![set_new(sites.len()); positions];
    loop {
        let mut changed = false;
        for p in (0..positions).rev() {
            let mut set = predicted[p].clone();
            for &site in &site_starts[p] {
                set_insert(&mut set, site);
            }
            for &callee in &calls[p] {
                let entered = predicted[position(callee, 0)].clone();
                set_union(&mut set, &entered);
            }
            for &q in &moves[p] {
                let reached = predicted[q].clone();
                set_union(&mut set, &reached);
            }
            if set != predicted[p] {
                predicted[p] = set;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Pairs of sites that may wait on one instance of their callee.
    // Once a callee accumulates more than `SHARED_PAIRS_PER_CALLEE` pairs,
    // collapse its shared sites into one set so `analyze()` stays linear in
    // the number of call sites rather than quadratic.
    enum SharedCallee {
        Pairs(BTreeSet<(usize, usize)>),
        Collapsed(BTreeSet<usize>),
    }
    impl SharedCallee {
        fn insert_pair(&mut self, a: usize, b: usize) {
            let (a, b) = if a <= b { (a, b) } else { (b, a) };
            match self {
                Self::Pairs(pairs) => {
                    pairs.insert((a, b));
                    if pairs.len() > SHARED_PAIRS_PER_CALLEE {
                        let mut sites = BTreeSet::new();
                        for &(x, y) in pairs.iter() {
                            sites.insert(x);
                            sites.insert(y);
                        }
                        *self = Self::Collapsed(sites);
                    }
                }
                Self::Collapsed(sites) => {
                    sites.insert(a);
                    sites.insert(b);
                }
            }
        }
        fn insert_group(&mut self, members: &[usize]) {
            if members.len() < 2 {
                return;
            }
            if matches!(self, Self::Collapsed(_))
                || members.len().saturating_mul(members.len() - 1) / 2 > SHARED_PAIRS_PER_CALLEE
            {
                let mut sites = match std::mem::replace(self, Self::Collapsed(BTreeSet::new())) {
                    Self::Pairs(pairs) => {
                        let mut s = BTreeSet::new();
                        for (x, y) in pairs {
                            s.insert(x);
                            s.insert(y);
                        }
                        s
                    }
                    Self::Collapsed(s) => s,
                };
                sites.extend(members.iter().copied());
                *self = Self::Collapsed(sites);
                return;
            }
            for (index, &a) in members.iter().enumerate() {
                for &b in &members[index + 1..] {
                    self.insert_pair(a, b);
                }
            }
        }
    }
    let mut shared: Vec<SharedCallee> = (0..plan.rules.len())
        .map(|_| SharedCallee::Pairs(BTreeSet::new()))
        .collect();
    // Group each position's predicted sites by callee once, avoiding O(sites^2)
    // scanning across unrelated callees.
    let predicted_by_callee: Vec<BTreeMap<usize, Vec<usize>>> = predicted
        .iter()
        .map(|active| {
            let mut by_callee: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for site in set_iter(active) {
                by_callee.entry(sites[site].callee).or_default().push(site);
            }
            by_callee
        })
        .collect();
    drop(predicted);
    let has_call: Vec<bool> = predicted_by_callee
        .iter()
        .map(|by_callee| !by_callee.is_empty())
        .collect();
    for by_callee in &predicted_by_callee {
        for (&callee, members) in by_callee {
            shared[callee].insert_group(members);
        }
    }
    match together {
        Together::Pairs(pairs) => {
            for &(p, q) in pairs {
                let (left, right) = (&predicted_by_callee[p], &predicted_by_callee[q]);
                if left.is_empty() || right.is_empty() {
                    continue;
                }
                let (smaller, larger) = if left.len() <= right.len() {
                    (left, right)
                } else {
                    (right, left)
                };
                for (&callee, a_sites) in smaller {
                    let Some(b_sites) = larger.get(&callee) else {
                        continue;
                    };
                    if matches!(shared[callee], SharedCallee::Collapsed(_))
                        || a_sites.len().saturating_mul(b_sites.len()) > SHARED_PAIRS_PER_CALLEE
                    {
                        let mut combined = a_sites.clone();
                        combined.extend(b_sites.iter().copied());
                        combined.sort_unstable();
                        combined.dedup();
                        shared[callee].insert_group(&combined);
                    } else {
                        for &a in a_sites {
                            for &b in b_sites {
                                if a != b {
                                    shared[callee].insert_pair(a, b);
                                }
                            }
                        }
                    }
                }
            }
        }
        Together::Collapsed(active_positions) => {
            let mut by_callee: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for &p in active_positions {
                for (&callee, sites_at_p) in &predicted_by_callee[p] {
                    by_callee
                        .entry(callee)
                        .or_default()
                        .extend(sites_at_p.iter().copied());
                }
            }
            for (callee, mut group) in by_callee {
                group.sort_unstable();
                group.dedup();
                shared[callee].insert_group(&group);
            }
        }
    }
    drop(predicted_by_callee);

    // What may follow each rule's completion, one set per calling context.
    // Track which rules changed on the previous iteration so unchanged callers
    // are not re-propagated across all sites. Enforce a global bitset budget
    // across `after` and `site_continuations` so large plans degrade soundly
    // instead of growing unboundedly.
    let set_bytes = (empty.len() * std::mem::size_of::<u64>()).max(1);
    let max_after_sets = (MAX_CONTEXT_BYTES / (set_bytes * 2)).max(plan.rules.len().max(1));
    let max_site_sets = (MAX_CONTEXT_BYTES / set_bytes).max(sites.len().max(1));
    let mut after: Vec<Contexts> = vec![Contexts::default(); plan.rules.len()];
    after[0].add(empty.clone());
    let mut after_sets = 1usize;
    let mut site_continuations: Vec<Vec<Set>> = vec![Vec::new(); sites.len()];
    let mut site_sets = 0usize;
    let site_base: Vec<Set> = sites
        .iter()
        .map(|site| {
            let mut base = local[site.to].clone();
            if site.max != Some(1) {
                set_union(&mut base, &local[position(site.callee, 0)]);
            }
            base
        })
        .collect();
    let mut dirty_rule = vec![true; plan.rules.len()];
    let mut first_pass = true;
    loop {
        let mut site_changed = vec![false; sites.len()];
        for (idx, site) in sites.iter().enumerate() {
            if !first_pass && (!exits[site.to] || !dirty_rule[site.caller]) {
                continue;
            }
            site_sets -= site_continuations[idx].len();
            let base = &site_base[idx];
            site_continuations[idx] = if exits[site.to] {
                let caller_sets = &after[site.caller].sets;
                if caller_sets.is_empty() {
                    Vec::new()
                } else if caller_sets.len() > 1
                    && site_sets.saturating_add(caller_sets.len()) > max_site_sets
                {
                    let merged = union_all(caller_sets);
                    vec![if set_is_empty(base) {
                        merged
                    } else {
                        set_or(base, &merged)
                    }]
                } else if set_is_empty(base) {
                    caller_sets.clone()
                } else {
                    caller_sets
                        .iter()
                        .map(|context| set_or(base, context))
                        .collect::<Vec<_>>()
                }
            } else {
                vec![base.clone()]
            };
            site_sets += site_continuations[idx].len();
            site_changed[idx] = true;
        }
        let mut next_dirty = vec![false; plan.rules.len()];
        let mut changed = false;
        let enforce_after_budget = |after: &mut [Contexts],
                                    after_sets: &mut usize,
                                    next_dirty: &mut [bool],
                                    changed: &mut bool| {
            while *after_sets > max_after_sets {
                let Some((largest, _)) = after
                    .iter()
                    .enumerate()
                    .filter(|(_, ctx)| !ctx.collapsed && ctx.sets.len() > 1)
                    .max_by_key(|(_, ctx)| ctx.sets.len())
                else {
                    break;
                };
                let freed = after[largest].collapse();
                *after_sets = after_sets.saturating_sub(freed);
                next_dirty[largest] = true;
                *changed = true;
            }
        };
        for (idx, site) in sites.iter().enumerate() {
            if !site_changed[idx] {
                continue;
            }
            let mut rule_changed = false;
            for context in &site_continuations[idx] {
                let before = after[site.callee].sets.len();
                rule_changed |= after[site.callee].add(context.clone());
                let now = after[site.callee].sets.len();
                after_sets = (after_sets + now).saturating_sub(before);
                enforce_after_budget(&mut after, &mut after_sets, &mut next_dirty, &mut changed);
            }
            if rule_changed {
                next_dirty[site.callee] = true;
                changed = true;
            }
        }
        for (callee, entry) in shared.iter().enumerate() {
            let mut rule_changed = false;
            match entry {
                SharedCallee::Pairs(pairs) => {
                    if !pairs.iter().any(|&(a, b)| site_changed[a] || site_changed[b]) {
                        continue;
                    }
                    let total_work = pairs.iter().fold(0usize, |acc, &(a, b)| {
                        acc.saturating_add(
                            site_continuations[a]
                                .len()
                                .saturating_mul(site_continuations[b].len()),
                        )
                    });
                    if after[callee].collapsed || total_work > PAIR_PRODUCT_LIMIT {
                        let mut merged = empty.clone();
                        let mut any = false;
                        for &(a, b) in pairs {
                            if site_continuations[a].is_empty() || site_continuations[b].is_empty()
                            {
                                continue;
                            }
                            for set in &site_continuations[a] {
                                set_union(&mut merged, set);
                            }
                            for set in &site_continuations[b] {
                                set_union(&mut merged, set);
                            }
                            any = true;
                        }
                        if any {
                            let before = after[callee].sets.len();
                            rule_changed |= after[callee].add(merged);
                            let now = after[callee].sets.len();
                            after_sets = (after_sets + now).saturating_sub(before);
                            enforce_after_budget(
                                &mut after,
                                &mut after_sets,
                                &mut next_dirty,
                                &mut changed,
                            );
                        }
                    } else {
                        for &(a, b) in pairs {
                            if site_changed[a] || site_changed[b] {
                                let before = after[callee].sets.len();
                                rule_changed |= after[callee]
                                    .add_product(&site_continuations[a], &site_continuations[b]);
                                let now = after[callee].sets.len();
                                after_sets = (after_sets + now).saturating_sub(before);
                                enforce_after_budget(
                                    &mut after,
                                    &mut after_sets,
                                    &mut next_dirty,
                                    &mut changed,
                                );
                            }
                        }
                    }
                }
                SharedCallee::Collapsed(group) => {
                    if !group.iter().any(|&site| site_changed[site]) {
                        continue;
                    }
                    let active_sites: Vec<usize> = group
                        .iter()
                        .copied()
                        .filter(|&site| !site_continuations[site].is_empty())
                        .collect();
                    if active_sites.len() >= 2 {
                        let mut merged = empty.clone();
                        for site in active_sites {
                            for set in &site_continuations[site] {
                                set_union(&mut merged, set);
                            }
                        }
                        let before = after[callee].sets.len();
                        rule_changed |= after[callee].add(merged);
                        let now = after[callee].sets.len();
                        after_sets = (after_sets + now).saturating_sub(before);
                        enforce_after_budget(
                            &mut after,
                            &mut after_sets,
                            &mut next_dirty,
                            &mut changed,
                        );
                    }
                }
            }
            if rule_changed {
                next_dirty[callee] = true;
                changed = true;
            }
        }
        first_pass = false;
        dirty_rule = next_dirty;
        if !changed {
            break;
        }
    }
    drop(shared);
    drop(site_continuations);
    drop(site_base);
    drop(sites);
    for ctx in &mut after {
        ctx.known = HashSet::new();
    }

    let max_allowed_sets = (MAX_ALLOWED_BYTES / set_bytes).max(positions.max(1));
    let mut allowed_sets_total = 0usize;
    let allowed = (0..positions)
        .map(|p| {
            let sets = if !exits[p] {
                vec![local[p].clone()]
            } else {
                let contexts = &after[rule_of[p]].sets;
                if contexts.is_empty() {
                    vec![local[p].clone()]
                } else if contexts.len() > 1
                    && allowed_sets_total.saturating_add(contexts.len()) > max_allowed_sets
                {
                    let merged = union_all(contexts);
                    vec![if set_is_empty(&local[p]) {
                        merged
                    } else {
                        set_or(&local[p], &merged)
                    }]
                } else if set_is_empty(&local[p]) {
                    contexts.clone()
                } else if contexts.len() <= PAIR_PRODUCT_LIMIT {
                    let mut merged = Contexts::default();
                    for context in contexts {
                        merged.add(set_or(&local[p], context));
                    }
                    merged.sets
                } else {
                    let mut sets = Vec::with_capacity(contexts.len());
                    let mut seen = HashSet::with_capacity(contexts.len());
                    for context in contexts {
                        let set = set_or(&local[p], context);
                        if seen.insert(set.clone()) {
                            sets.push(set);
                        }
                    }
                    sets
                }
            };
            allowed_sets_total += sets.len();
            sets
        })
        .collect::<Vec<Vec<Set>>>();
    let set_first_bytes = |set: &Set| {
        let mut bytes = [0; 4];
        for occurrence in set_iter(set) {
            union(&mut bytes, terms.first(occurrences[occurrence].lexeme));
        }
        bytes
    };
    let rule_after_bytes: Vec<Bytes> = after
        .iter()
        .map(|contexts| {
            if contexts.sets.is_empty() {
                [0; 4]
            } else {
                set_first_bytes(&union_all(&contexts.sets))
            }
        })
        .collect();
    let next = (0..positions)
        .map(|p| {
            let mut bytes = set_first_bytes(&local[p]);
            if exits[p] {
                union(&mut bytes, &rule_after_bytes[rule_of[p]]);
            }
            bytes
        })
        .collect();
    Analysis {
        occurrences,
        allowed,
        next,
        has_call,
    }
}

fn ordered(a: TermId, b: TermId) -> (TermId, TermId) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Every set of occurrences allowed together — each position's sets, and
/// unions of sets at positions active together because two lexemes matched
/// the same text — and those pairs of positions.
fn simultaneity(
    analysis: &Analysis,
    terms: &Terms,
    regexes: &mut Regexes,
    overlaps: &mut HashMap<(TermId, TermId), bool>,
) -> (Vec<Set>, Together) {
    simultaneity_with_limit(analysis, terms, regexes, overlaps, SIMULTANEITY_SETS)
}

fn simultaneity_with_limit(
    analysis: &Analysis,
    terms: &Terms,
    regexes: &mut Regexes,
    overlaps: &mut HashMap<(TermId, TermId), bool>,
    limit: usize,
) -> (Vec<Set>, Together) {
    let occurrences = &analysis.occurrences;
    let lexeme = |index: usize| occurrences[index].lexeme;
    let empty = set_new(occurrences.len());
    let position_unions: Vec<Set> = analysis
        .allowed
        .iter()
        .map(|sets| {
            if sets.is_empty() {
                empty.clone()
            } else {
                union_all(sets)
            }
        })
        .collect();

    let mut pool = SetPool::new(limit);
    for position_sets in &analysis.allowed {
        for set in position_sets {
            pool.seed(set.clone());
        }
    }

    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut overflow_merged = vec![false; analysis.allowed.len()];
    let mut together = Together::new();
    let mut scanned = 0;
    loop {
        let batch = pool.take_scan_indices(&mut scanned);
        if batch.is_empty() {
            break;
        }
        // Which lexemes of each set share text with another of the set.
        // Skip building regex questions once the derivative budget is exhausted.
        if !regexes.exhausted() {
            let mut pending: BTreeSet<(TermId, Vec<TermId>)> = BTreeSet::new();
            for &idx in &batch {
                let unique_lexemes: Vec<TermId> = set_iter(&pool.sets[idx])
                    .map(lexeme)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                for &a in &unique_lexemes {
                    let others = unique_lexemes
                        .iter()
                        .copied()
                        .filter(|&b| {
                            b != a
                                && intersects(terms.first(a), terms.first(b))
                                && !overlaps.contains_key(&ordered(a, b))
                        })
                        .collect::<Vec<_>>();
                    if !others.is_empty() {
                        pending.insert((a, others));
                    }
                }
            }
            if !pending.is_empty() {
                let pending: Vec<(TermId, Vec<TermId>)> = pending.into_iter().collect();
                let questions = pending
                    .iter()
                    .map(|(a, others)| Question::Shared {
                        a: *a,
                        others: others.as_slice(),
                    })
                    .collect::<Vec<_>>();
                let answers = regexes.ask(terms, &questions);
                // Resolve positive unions pair by pair while budget remains.
                let mut pairs = Vec::new();
                let mut queued = HashSet::new();
                for ((a, others), positive) in pending.into_iter().zip(answers) {
                    for b in others {
                        let key = ordered(a, b);
                        if positive {
                            if !regexes.exhausted()
                                && !overlaps.contains_key(&key)
                                && queued.insert(key)
                            {
                                pairs.push(key);
                            }
                        } else {
                            overlaps.insert(key, false);
                        }
                    }
                }
                if !pairs.is_empty() && !regexes.exhausted() {
                    let singles: Vec<[TermId; 1]> = pairs.iter().map(|&(_, b)| [b]).collect();
                    let questions = pairs
                        .iter()
                        .zip(&singles)
                        .map(|(&(a, _), b)| Question::Shared { a, others: b })
                        .collect::<Vec<_>>();
                    let answers = regexes.ask(terms, &questions);
                    let exhausted = regexes.exhausted();
                    for (key, answer) in pairs.into_iter().zip(answers) {
                        if !answer || !exhausted {
                            overlaps.insert(key, answer);
                        }
                    }
                }
            }
        }

        let exhausted = regexes.exhausted();
        for idx in batch {
            let mut ends_by_term: BTreeMap<TermId, Vec<usize>> = BTreeMap::new();
            for occurrence in set_iter(&pool.sets[idx]) {
                let ends = ends_by_term.entry(lexeme(occurrence)).or_default();
                let end = occurrences[occurrence].end;
                if !ends.contains(&end) {
                    ends.push(end);
                }
            }
            let terms_in_set: Vec<TermId> = ends_by_term.keys().copied().collect();
            let merge_into_overflow =
                |positions: &[usize], overflow_merged: &mut [bool], pool: &mut SetPool| {
                    for &p in positions {
                        if !overflow_merged[p] {
                            overflow_merged[p] = true;
                            pool.insert(position_unions[p].clone());
                        }
                    }
                };
            let mut record_pair = |p: usize,
                                   q: usize,
                                   overflow_merged: &mut [bool],
                                   together: &mut Together,
                                   pool: &mut SetPool| {
                if p == q {
                    return;
                }
                let pair = if p < q { (p, q) } else { (q, p) };
                if analysis.has_call[p] && analysis.has_call[q] {
                    together.insert_pair(p, q);
                }
                if pool.overflow.is_some() {
                    merge_into_overflow(&[p, q], overflow_merged, pool);
                } else if seen_pairs.insert(pair) {
                    pool.insert_product(
                        &analysis.allowed[p],
                        &analysis.allowed[q],
                        &position_unions[p],
                        &position_unions[q],
                    );
                }
            };
            // Pairs of occurrences sharing the exact same lexeme terminal.
            for ends in ends_by_term.values() {
                if ends.len() < 2 {
                    continue;
                }
                if pool.overflow.is_some() {
                    merge_into_overflow(ends, &mut overflow_merged, &mut pool);
                    let call_ends: Vec<usize> = ends
                        .iter()
                        .copied()
                        .filter(|&p| analysis.has_call[p])
                        .collect();
                    together.insert_group(&call_ends);
                } else {
                    for (i, &p) in ends.iter().enumerate() {
                        for &q in &ends[i + 1..] {
                            record_pair(p, q, &mut overflow_merged, &mut together, &mut pool);
                        }
                    }
                }
            }
            // Pairs of occurrences with distinct overlapping lexemes.
            for (i, &t1) in terms_in_set.iter().enumerate() {
                for &t2 in &terms_in_set[i + 1..] {
                    let same_text = match overlaps.get(&(t1, t2)) {
                        Some(&answer) => answer,
                        None => exhausted && intersects(terms.first(t1), terms.first(t2)),
                    };
                    if !same_text {
                        continue;
                    }
                    let (ends1, ends2) = (&ends_by_term[&t1], &ends_by_term[&t2]);
                    if pool.overflow.is_some() {
                        if ends1.len() == 1 && ends2.len() == 1 && ends1[0] == ends2[0] {
                            continue;
                        }
                        merge_into_overflow(ends1, &mut overflow_merged, &mut pool);
                        merge_into_overflow(ends2, &mut overflow_merged, &mut pool);
                        let call1: Vec<usize> = ends1
                            .iter()
                            .copied()
                            .filter(|&p| analysis.has_call[p])
                            .collect();
                        let call2: Vec<usize> = ends2
                            .iter()
                            .copied()
                            .filter(|&p| analysis.has_call[p])
                            .collect();
                        together.insert_cross(&call1, &call2);
                    } else {
                        for &p in ends1 {
                            for &q in ends2 {
                                record_pair(p, q, &mut overflow_merged, &mut together, &mut pool);
                            }
                        }
                    }
                }
            }
        }
    }
    (pool.into_sets(), together)
}

struct Conflicts {
    /// Continuing lexemes (`b`) that overrun a simultaneously allowed lexeme:
    /// stepping down these edges alone resolves every conflict while sparing
    /// ended prefixes (such as a scanner fused with its delimiter).
    step: BTreeSet<LexemeEdge>,
    /// Both ended (`a`) and continuing (`b`) lexemes involved in an overrun,
    /// used to locate enclosing flattened structural rules for unflattening.
    involved: BTreeSet<LexemeEdge>,
}

/// Lexeme occurrences involved in greedy-lexing overruns; `step` is empty when
/// the plan is certified.
fn conflicts(
    plan: &Plan,
    terms: &Terms,
    regexes: &mut Regexes,
    overlaps: &mut HashMap<(TermId, TermId), bool>,
    overruns: &mut HashMap<(TermId, TermId, Bytes), bool>,
) -> Conflicts {
    // Positions active together change which call sites share a callee, so
    // analysis and simultaneity are solved together.
    let mut together = Together::new();
    let (analysis, sets) = loop {
        let analysis = analyze(plan, terms, &together);
        let (sets, found) = simultaneity(&analysis, terms, regexes, overlaps);
        if !together.merge_from(&found) {
            break (analysis, sets);
        }
    };
    let occurrences = &analysis.occurrences;
    let lexeme = |index: usize| occurrences[index].lexeme;
    // Overrun questions: `a` ended, and a lexeme allowed with it continues
    // over a byte that may follow `a`. Skip building questions once the
    // derivative budget is exhausted.
    if !regexes.exhausted() {
        let mut pending: BTreeSet<(TermId, Bytes, Vec<TermId>)> = BTreeSet::new();
        for set in &sets {
            let mut ended: BTreeSet<(TermId, Bytes)> = BTreeSet::new();
            let mut continued_all: BTreeSet<TermId> = BTreeSet::new();
            for occ in set_iter(set) {
                let follow = analysis.next[occurrences[occ].end];
                if follow != [0; 4] {
                    ended.insert((lexeme(occ), follow));
                }
                if !occurrences[occ].single {
                    continued_all.insert(lexeme(occ));
                }
            }
            if ended.is_empty() || continued_all.is_empty() {
                continue;
            }
            for (a, follow) in ended {
                let continued = continued_all
                    .iter()
                    .copied()
                    .filter(|&b| {
                        intersects(terms.first(a), terms.first(b))
                            && !overruns.contains_key(&(a, b, follow))
                    })
                    .collect::<Vec<_>>();
                if !continued.is_empty() {
                    pending.insert((a, follow, continued));
                }
            }
        }
        if !pending.is_empty() {
            let pending: Vec<(TermId, Bytes, Vec<TermId>)> = pending.into_iter().collect();
            let questions = pending
                .iter()
                .map(|(a, follow, continued)| Question::Overrun {
                    ended: *a,
                    follow: *follow,
                    continued: continued.as_slice(),
                })
                .collect::<Vec<_>>();
            let answers = regexes.ask(terms, &questions);
            let mut pairs = Vec::new();
            let mut queued = HashSet::new();
            for ((a, follow, continued), positive) in pending.into_iter().zip(answers) {
                for b in continued {
                    let key = (a, b, follow);
                    if positive {
                        if !regexes.exhausted()
                            && !overruns.contains_key(&key)
                            && queued.insert(key)
                        {
                            pairs.push(key);
                        }
                    } else {
                        overruns.insert(key, false);
                    }
                }
            }
            if !pairs.is_empty() && !regexes.exhausted() {
                let singles: Vec<[TermId; 1]> = pairs.iter().map(|&(_, b, _)| [b]).collect();
                let questions = pairs
                    .iter()
                    .zip(&singles)
                    .map(|(&(a, _, follow), b)| Question::Overrun {
                        ended: a,
                        follow,
                        continued: b,
                    })
                    .collect::<Vec<_>>();
                let answers = regexes.ask(terms, &questions);
                let exhausted = regexes.exhausted();
                for (key, answer) in pairs.into_iter().zip(answers) {
                    if !answer || !exhausted {
                        overruns.insert(key, answer);
                    }
                }
            }
        }
    }

    let exhausted = regexes.exhausted();
    let mut step = BTreeSet::new();
    let mut involved = BTreeSet::new();
    for set in &sets {
        let mut by_ended: HashMap<(TermId, Bytes), Vec<usize>> = HashMap::new();
        let mut by_continued: HashMap<TermId, Vec<usize>> = HashMap::new();
        for occ in set_iter(set) {
            let follow = analysis.next[occurrences[occ].end];
            if follow != [0; 4] {
                by_ended.entry((lexeme(occ), follow)).or_default().push(occ);
            }
            if !occurrences[occ].single {
                by_continued.entry(lexeme(occ)).or_default().push(occ);
            }
        }
        for (&(a_term, follow), a_occs) in &by_ended {
            for (&b_term, b_occs) in &by_continued {
                let key = (a_term, b_term, follow);
                let has_overrun = match overruns.get(&key) {
                    Some(&answer) => answer,
                    None => exhausted && intersects(terms.first(a_term), terms.first(b_term)),
                };
                if has_overrun {
                    for &occ in a_occs {
                        involved.insert(occurrences[occ].edge);
                    }
                    for &occ in b_occs {
                        step.insert(occurrences[occ].edge);
                        involved.insert(occurrences[occ].edge);
                    }
                }
            }
        }
    }
    Conflicts { step, involved }
}

/// Boundaries reachable from `start` through zero or more `Eps` edges (in
/// `forward` direction, or backward when `!forward`).
fn eps_closure(rule: &Earley, start: u32, forward: bool) -> BTreeSet<u32> {
    let mut visited = BTreeSet::from([start]);
    let mut pending = vec![start];
    while let Some(node) = pending.pop() {
        for edge in &rule.edges {
            if !matches!(edge.kind, EdgeKind::Eps) {
                continue;
            }
            let (src, dst) = if forward {
                (edge.from, edge.to)
            } else {
                (edge.to, edge.from)
            };
            if src == node && visited.insert(dst) {
                pending.push(dst);
            }
        }
    }
    visited
}

/// Innermost, smallest flattened structural rule participating in a conflict.
fn next_unflatten_candidate(
    plan: &Plan,
    found: &Conflicts,
    kept: &BTreeSet<RuleId>,
    rejected: &BTreeSet<RuleId>,
    rank: &[(usize, u64, RuleId)],
) -> Option<RuleId> {
    let conflicting_rules: BTreeSet<usize> = found.step.iter().map(|e| e.rule()).collect();
    let mut targeted = BTreeSet::new();
    for edge in &found.involved {
        if !conflicting_rules.contains(&edge.rule()) {
            continue;
        }
        let earley = &plan.rules[edge.rule()];
        if earley.flattened_rules.is_empty() {
            continue;
        }
        let raw = earley.edges[edge.edge_index()];
        for boundary in eps_closure(earley, raw.from, true)
            .into_iter()
            .chain(eps_closure(earley, raw.from, false))
            .chain(eps_closure(earley, raw.to, true))
            .chain(eps_closure(earley, raw.to, false))
        {
            if let Some(ancestors) = earley.call_ancestors.get(boundary as usize) {
                for &r in ancestors {
                    if !kept.contains(&r)
                        && !rejected.contains(&r)
                        && earley.flattened_rules.contains(&r)
                    {
                        targeted.insert(r);
                    }
                }
            }
        }
    }
    targeted.into_iter().min_by_key(|&r| rank[r])
}

/// Accept unflattening `candidate` when it strictly reduces conflicts in the
/// callers that flattened it without exposing a conflicting prefix (such as a
/// scanner separated from its delimiter) directly before `Call(candidate)`.
fn unflatten_helps(
    old_plan: &Plan,
    old_found: &Conflicts,
    trial_plan: &Plan,
    trial_found: &Conflicts,
    candidate: RuleId,
) -> bool {
    if trial_found.step.is_empty() {
        return true;
    }
    let Some(candidate_earley) = trial_plan.rule_index(candidate) else {
        return false;
    };
    for (caller_idx, caller) in trial_plan.rules.iter().enumerate() {
        let mut call_entries = BTreeSet::new();
        for edge in &caller.edges {
            if let EdgeKind::Call { rule, .. } = edge.kind {
                if rule == candidate_earley {
                    call_entries.extend(eps_closure(caller, edge.from, false));
                }
            }
        }
        if call_entries.is_empty() {
            continue;
        }
        for edge in &trial_found.step {
            if edge.rule() == caller_idx && call_entries.contains(&caller.edges[edge.edge_index()].to)
            {
                return false;
            }
        }
    }
    let affected_keys: BTreeSet<PlanKey> = old_found
        .step
        .iter()
        .filter_map(|e| {
            let earley = &old_plan.rules[e.rule()];
            earley
                .flattened_rules
                .contains(&candidate)
                .then_some(earley.key)
                .flatten()
        })
        .collect();
    let old_count = old_found
        .step
        .iter()
        .filter(|e| {
            old_plan.rules[e.rule()]
                .key
                .is_some_and(|k| affected_keys.contains(&k))
        })
        .count();
    let new_count = trial_found
        .step
        .iter()
        .filter(|e| {
            trial_plan.rules[e.rule()]
                .key
                .is_some_and(|k| affected_keys.contains(&k))
        })
        .count();
    new_count < old_count
}

/// Maximum conflicting edges in one step-down wave before falling back to
/// memoized character-level rendering (avoids expanding giant multi-tool
/// lattices one level at a time).
const STEP_DOWN_EDGE_LIMIT: usize = 64;
/// Maximum incremental step-down waves before falling back to character-level
/// rendering.
const MAX_STEP_DOWN_WAVES: usize = 16;

fn step_down_loop(
    plan: &mut Plan,
    terms: &mut Terms,
    regexes: &mut Regexes,
    overlaps: &mut HashMap<(TermId, TermId), bool>,
    overruns: &mut HashMap<(TermId, TermId, Bytes), bool>,
    mut found: Conflicts,
) -> usize {
    let mut characters = 0;
    let mut waves = 0usize;
    loop {
        if found.step.is_empty() {
            return characters;
        }
        let fallback_to_chars = regexes.exhausted()
            || found.step.len() > STEP_DOWN_EDGE_LIMIT
            || waves >= MAX_STEP_DOWN_WAVES;
        if fallback_to_chars {
            for edge in found.step {
                plan.characters(edge, terms);
                characters += 1;
            }
        } else {
            waves += 1;
            for edge in found.step {
                if plan.step_down(edge, terms) {
                    characters += 1;
                }
            }
        }
        found = conflicts(plan, terms, regexes, overlaps, overruns);
    }
}

/// Build and certify a lexical plan: first iteratively unflatten innermost
/// conflicting structural rules (keeping scanner-delimiting outer rules fused),
/// then step down any remaining conflicting lexemes one AST level at a time.
pub(crate) fn plan_and_certify(
    network: &Network,
    classes: &[Class],
    terms: &mut Terms,
    allowance: &mut Allowance,
    regexes: &mut Regexes,
) -> (Plan, usize) {
    const MAX_UNFLATTEN_ATTEMPTS: usize = 8;
    const MAX_UNFLATTEN_REJECTIONS: usize = 2;
    let base_allowance = allowance.clone();
    let mut kept = BTreeSet::new();
    let mut rejected = BTreeSet::new();
    let mut plan_allowance = base_allowance.clone();
    let mut plan = Plan::build_with_kept(
        network,
        classes,
        &kept,
        terms,
        &mut plan_allowance,
        regexes,
    );
    let mut overlaps = HashMap::new();
    let mut overruns = HashMap::new();
    let mut found = conflicts(&plan, terms, regexes, &mut overlaps, &mut overruns);

    if !found.step.is_empty() && !regexes.exhausted() {
        let rank = lexeme::structural_rank(network, classes);
        let mut attempts = 0usize;
        let mut rejections = 0usize;
        while !found.step.is_empty()
            && !regexes.exhausted()
            && attempts < MAX_UNFLATTEN_ATTEMPTS
            && rejections < MAX_UNFLATTEN_REJECTIONS
        {
            let Some(candidate) = next_unflatten_candidate(&plan, &found, &kept, &rejected, &rank)
            else {
                break;
            };
            attempts += 1;
            let mut trial_kept = kept.clone();
            trial_kept.insert(candidate);
            let mut trial_allowance = base_allowance.clone();
            let trial_plan = Plan::build_with_kept(
                network,
                classes,
                &trial_kept,
                terms,
                &mut trial_allowance,
                regexes,
            );
            let trial_found = conflicts(&trial_plan, terms, regexes, &mut overlaps, &mut overruns);
            if unflatten_helps(&plan, &found, &trial_plan, &trial_found, candidate) {
                kept = trial_kept;
                plan = trial_plan;
                plan_allowance = trial_allowance;
                found = trial_found;
            } else {
                rejected.insert(candidate);
                rejections += 1;
            }
        }
    }

    *allowance = plan_allowance;
    let characters = step_down_loop(
        &mut plan,
        terms,
        regexes,
        &mut overlaps,
        &mut overruns,
        found,
    );
    (plan, characters)
}

/// Step down conflicting lexemes on an existing plan until certified; returns
/// the number of character-level degradations.
#[cfg(test)]
pub(crate) fn certify(plan: &mut Plan, terms: &mut Terms, regexes: &mut Regexes) -> usize {
    let mut overlaps = HashMap::new();
    let mut overruns = HashMap::new();
    let found = conflicts(plan, terms, regexes, &mut overlaps, &mut overruns);
    step_down_loop(plan, terms, regexes, &mut overlaps, &mut overruns, found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gbnf, lexeme::Plan, network::Network, terminal};

    /// `simultaneity()` must bound the output set count even when two positions
    /// active together each carry hundreds of distinct calling contexts, and
    /// every Cartesian product `left ∪ right` must still be subsumed by some
    /// returned set (soundness).
    #[test]
    fn simultaneity_bounds_large_cartesian_products_soundly() {
        let mut terms = Terms::new();
        let a_term = terms.literal("ab");
        let b_term = terms.literal("ab");
        let c_term = terms.literal("cd");

        // Build synthetic occurrences: 0 and 1 share text at position 0 and end
        // at positions 1 and 2; occurrences 2..202 are distinct context markers.
        let plan_rules = gbnf::parse("root ::= \"ab\" | \"cd\"").unwrap();
        let network = Network::build(&plan_rules).unwrap();
        let mut allowance = terminal::Allowance::new(network.symbols);
        let (classes, _) = terminal::classify(&network, &mut terms, &mut allowance);
        let plan = Plan::build(
            &network,
            &classes,
            &mut terms,
            &mut allowance,
            &mut Regexes::new(),
        );
        let dummy_edge = plan.lexemes().next().unwrap().0;

        let total_occs = 202;
        let mut occurrences = Vec::with_capacity(total_occs);
        occurrences.push(Occurrence {
            edge: dummy_edge,
            lexeme: a_term,
            end: 1,
            single: false,
        });
        occurrences.push(Occurrence {
            edge: dummy_edge,
            lexeme: b_term,
            end: 2,
            single: false,
        });
        for _ in 2..total_occs {
            occurrences.push(Occurrence {
                edge: dummy_edge,
                lexeme: c_term,
                end: 0,
                single: false,
            });
        }

        // Position 0 allows {0, 1}; position 1 has 100 distinct contexts;
        // position 2 has 100 distinct contexts -> Cartesian product = 10,000 sets!
        let mut pos0 = set_new(total_occs);
        set_insert(&mut pos0, 0);
        set_insert(&mut pos0, 1);

        let left_contexts: Vec<Set> = (2..102)
            .map(|bit| {
                let mut s = set_new(total_occs);
                set_insert(&mut s, bit);
                s
            })
            .collect();
        let right_contexts: Vec<Set> = (102..202)
            .map(|bit| {
                let mut s = set_new(total_occs);
                set_insert(&mut s, bit);
                s
            })
            .collect();

        let analysis = Analysis {
            occurrences,
            allowed: vec![vec![pos0], left_contexts.clone(), right_contexts.clone()],
            next: vec![[0; 4]; 3],
            has_call: vec![false, true, true],
        };

        let mut regexes = Regexes::new();
        let mut overlaps = HashMap::new();
        let cap = 32;
        let (sets, together) =
            simultaneity_with_limit(&analysis, &terms, &mut regexes, &mut overlaps, cap);

        assert!(
            matches!(&together, Together::Pairs(pairs) if pairs.contains(&(1, 2))),
            "positions 1 and 2 must be active together"
        );
        assert!(
            sets.len() <= cap + 1,
            "sets.len()={} must stay within cap+1 ({})",
            sets.len(),
            cap + 1
        );

        // Soundness: every (l, r) in left × right must be a subset of at least
        // one returned set.
        for l in &left_contexts {
            for r in &right_contexts {
                let pair = set_or(l, r);
                assert!(
                    sets.iter().any(|returned| subset(&pair, returned)),
                    "soundness violation: pair not covered by any returned set"
                );
            }
        }
    }

    /// `Contexts::add_product` collapses products exceeding `PAIR_PRODUCT_LIMIT`
    /// into a single sound union instead of expanding O(|left| * |right|).
    #[test]
    fn add_context_product_collapses_large_products_soundly() {
        let total = 200;
        let left: Vec<Set> = (0..100)
            .map(|bit| {
                let mut s = set_new(total);
                set_insert(&mut s, bit);
                s
            })
            .collect();
        let right: Vec<Set> = (100..200)
            .map(|bit| {
                let mut s = set_new(total);
                set_insert(&mut s, bit);
                s
            })
            .collect();
        let mut target = Contexts::default();
        assert!(target.add_product(&left, &right));
        assert_eq!(target.sets.len(), 1);
        for l in &left {
            for r in &right {
                assert!(subset(&set_or(l, r), &target.sets[0]));
            }
        }
    }

    /// Once `Contexts` exceeds `CONTEXTS`, it permanently collapses to a single
    /// monotonically growing union set and never regrows.
    #[test]
    fn contexts_permanently_collapse_past_bound() {
        let total = CONTEXTS + 64;
        let mut contexts = Contexts::default();
        for bit in 0..total {
            let mut s = set_new(total);
            set_insert(&mut s, bit);
            assert!(contexts.add(s));
        }
        assert!(contexts.collapsed);
        assert_eq!(contexts.sets.len(), 1);
        for bit in 0..total {
            let mut s = set_new(total);
            set_insert(&mut s, bit);
            assert!(subset(&s, &contexts.sets[0]));
            // Re-adding an already covered set returns false and does not regrow.
            assert!(!contexts.add(s));
        }
        assert_eq!(contexts.sets.len(), 1);
    }

    /// When `Regexes` starts with zero fuel, `certify()` short-circuits without
    /// interning expressions into `exprset` or cloning it, and still produces a
    /// sound character-level fallback for overlapping lexemes.
    #[test]
    fn zero_fuel_certify_short_circuits_without_growing_exprset() {
        let gbnf = r#"root ::= [a-z]* nest
nest ::= "(" nest ")" | "x"
"#;
        let rules = gbnf::parse(gbnf).unwrap();
        let network = Network::build(&rules).unwrap();
        let mut terms = Terms::new();
        let mut allowance = terminal::Allowance::new(network.symbols);
        let (classes, _) = terminal::classify(&network, &mut terms, &mut allowance);
        let mut regexes = Regexes::with_fuel(0);
        let cost_before = regexes.exprset_cost();
        let mut plan = Plan::build(&network, &classes, &mut terms, &mut allowance, &mut regexes);
        let chars = certify(&mut plan, &mut terms, &mut regexes);
        assert!(chars > 0, "ambiguous grammar must degrade soundly when fuel == 0");
        assert_eq!(
            regexes.exprset_cost(),
            cost_before,
            "zero-fuel compilation must never intern new regex expressions"
        );
        assert_eq!(
            regexes.questions, 0,
            "short-circuiting at fuel == 0 must skip building/evaluating regex questions"
        );
    }

    /// One-shot `Shared` and `Overrun` queries must be built in the bounded
    /// scratch `ExprSet` rather than interned permanently into `Regexes::builder`,
    /// so base `ExprSet` bytes stay flat across arbitrarily many queries.
    #[test]
    fn queries_do_not_grow_base_builder_exprset() {
        let mut terms = Terms::new();
        let lits: Vec<TermId> = (0..32)
            .map(|i| terms.literal(&format!("token_{i:02}_abc")))
            .collect();
        let mut regexes = Regexes::new();

        // Prime `self.builder` with all `TermId`s via one question referencing
        // every terminal.
        let prime = vec![Question::Shared {
            a: lits[0],
            others: &lits[1..],
        }];
        let _ = regexes.ask(&terms, &prime);
        let base_bytes = regexes.builder_bytes();

        // Ask hundreds of distinct `Shared` and `Overrun` queries; base builder
        // must not grow by a single byte.
        let follow = [u64::MAX; 4];
        let mut queries = Vec::new();
        for i in 0..lits.len() {
            for j in (i + 1)..lits.len() {
                queries.push(Question::Shared {
                    a: lits[i],
                    others: &lits[j..=j],
                });
                queries.push(Question::Overrun {
                    ended: lits[i],
                    follow,
                    continued: &lits[j..=j],
                });
            }
        }
        let answers = regexes.ask(&terms, &queries);
        assert_eq!(answers.len(), queries.len());
        assert_eq!(
            regexes.builder_bytes(),
            base_bytes,
            "query ASTs must live only in the scratch ExprSet, never grow self.builder"
        );
    }

    /// `Contexts::collapse()` permanently folds all contexts into one sound
    /// union set covering every previously inserted context and frees `known`.
    #[test]
    fn contexts_collapse_preserves_soundness_and_frees_known() {
        let total = 128;
        let mut contexts = Contexts::default();
        let mut inserted = Vec::new();
        for bit in 0..64 {
            let mut s = set_new(total);
            set_insert(&mut s, bit);
            assert!(contexts.add(s.clone()));
            inserted.push(s);
        }
        assert_eq!(contexts.sets.len(), 64);
        assert_eq!(contexts.known.len(), 64);

        let freed = contexts.collapse();
        assert_eq!(freed, 63);
        assert!(contexts.collapsed);
        assert_eq!(contexts.sets.len(), 1);
        assert!(contexts.known.is_empty());
        for s in &inserted {
            assert!(subset(s, &contexts.sets[0]));
        }
    }
}
