//! The lexical plan: Earley rules as graphs between boundaries, whose edges
//! are lexemes (all regular paths between two boundaries), calls, or ε.
//!
//! An Earley rule's skeleton is built from its body. Regular pieces are
//! terminal references; structural rules are flattened into the skeleton
//! within the flattening allowance; recursive rules, unflattened structural
//! rules and large repetitions of non-regular parts are calls. Other
//! repetitions stay in the skeleton as loops, so lexemes run through them.
//! Boundaries are the rule's entry, exit and call endpoints; the regular
//! paths between them are found by elimination by reference.
use crate::{
    elimination,
    language::{Question, Regexes},
    network::{Network, Node, RepeatId, RuleId},
    terminal::{intersects, is_regular, Allowance, Bytes, Class, Term, TermId, Terms, EMPTY},
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Repetitions of non-regular parts with bounds up to this are unrolled in
/// the skeleton; larger ones are calls repeated by llguidance.
const UNROLL: u32 = 8;
/// Flattening may make skeletons at most this multiple of the network.
const FLATTEN_FACTOR: usize = 4;
/// Flattening may at most double the call sites of the unflattened
/// network: each copied call site copies the lexemes that end and start
/// there. Flattening exists to keep a scanner and its delimiter in one
/// lexeme across a call, which needs few copies.
const CALL_FACTOR: u64 = 2;
const CALL_FLOOR: u64 = 16;
/// The most lexemes one boundary may start. Lexemes starting together are
/// lexed as one set by llguidance and certified against each other.
const FANOUT: usize = 128;

fn unrolled(min: u32, max: Option<u32>) -> Option<u64> {
    match max {
        None if min <= UNROLL => Some(u64::from(min) + 1),
        Some(max) if max <= UNROLL => Some(u64::from(max)),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PlanKey {
    Rule(RuleId),
    Repeat(RepeatId),
}

/// A handle to a lexeme edge in a [`Plan`], minted only from existing
/// `EdgeKind::Lexeme` edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LexemeEdge {
    rule: usize,
    edge: usize,
    region: TermId,
}

impl LexemeEdge {
    pub(crate) fn rule(self) -> usize {
        self.rule
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EdgeKind {
    /// `lexeme` is `region` without the empty string.
    Lexeme {
        lexeme: TermId,
        region: TermId,
    },
    Call {
        rule: usize,
        min: u32,
        max: Option<u32>,
    },
    Eps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Edge {
    pub from: u32,
    pub to: u32,
    pub kind: EdgeKind,
}

/// An Earley rule: boundary 0 is its entry, boundary 1 its exit.
pub(crate) struct Earley {
    pub boundaries: u32,
    pub edges: Vec<Edge>,
}

pub(crate) struct Plan {
    pub rules: Vec<Earley>,
    /// Character-level Earley rules indexed by their region terminal.
    twins: HashMap<TermId, usize>,
    pub unflattened: usize,
    pub hubs: usize,
    /// Unbounded repetitions built with their first iteration before the
    /// loop head.
    pub peeled: usize,
}

enum Raw {
    /// A terminal; `EMPTY` is ε.
    Term(TermId),
    Call(PlanKey, u32, Option<u32>),
}

struct Skeleton {
    states: u32,
    edges: Vec<(u32, u32, Raw)>,
    /// Loop heads of repetitions whose part contains a call: boundaries, so
    /// a lexeme spans one iteration rather than any number of the part's
    /// regular iterations around the calls.
    heads: Vec<(u32, Head)>,
}

/// A loop head's repetition, and the terminals its part leads with (`EMPTY`
/// when it leads with a call).
#[derive(Clone, Copy)]
struct Head {
    repeat: RepeatId,
    leading: TermId,
}

struct Builder<'n, 'b> {
    network: &'n Network,
    regular: &'b [Option<TermId>],
    classes: &'b [Class],
    flattened: &'b BTreeSet<RuleId>,
    peeled: &'b BTreeSet<RepeatId>,
    repeats: &'b mut BTreeMap<RepeatId, &'n Node>,
    terms: &'b mut Terms,
    skeleton: Skeleton,
    shared: HashMap<(RuleId, u32), u32>,
    limit: usize,
}

impl<'n> Builder<'n, '_> {
    fn state(&mut self) -> u32 {
        self.skeleton.states += 1;
        self.skeleton.states - 1
    }
    fn eps(&mut self, from: u32, to: u32) {
        self.skeleton.edges.push((from, to, Raw::Term(EMPTY)));
    }
    /// A call between private endpoints, so paths that bypass it never end a
    /// lexeme where the call starts or ends.
    fn call(&mut self, from: u32, to: u32, key: PlanKey, min: u32, max: Option<u32>) {
        let (enter, exit) = (self.state(), self.state());
        self.eps(from, enter);
        self.skeleton
            .edges
            .push((enter, exit, Raw::Call(key, min, max)));
        self.eps(exit, to);
    }
    /// The terminals a loop part built from `head` leads with, over the
    /// part's edges from index `built` on: those its ε-edges reach first.
    fn leading(&mut self, head: u32, built: usize) -> TermId {
        let mut leading = Vec::new();
        let mut visited = BTreeSet::from([head]);
        let mut pending = vec![head];
        while let Some(state) = pending.pop() {
            for &(from, to, ref raw) in &self.skeleton.edges[built..] {
                match raw {
                    Raw::Term(EMPTY) if from == state && visited.insert(to) => pending.push(to),
                    Raw::Term(term) if from == state && *term != EMPTY => leading.push(*term),
                    _ => {}
                }
            }
        }
        if leading.is_empty() {
            EMPTY
        } else {
            self.terms.alt(leading)
        }
    }
    fn build(&mut self, node: &'n Node, from: u32, to: u32) {
        if self.skeleton.edges.len() > self.limit {
            return;
        }
        if is_regular(node, self.regular) {
            let term = self.terms.of_node(node, self.regular);
            self.skeleton.edges.push((from, to, Raw::Term(term)));
            return;
        }
        match node {
            Node::Rule(rule) => match self.classes[*rule] {
                // A flattened rule built again toward the same continuation
                // reuses that copy: every path through it ends where the
                // first one does, so the language is unchanged.
                Class::Structural if self.flattened.contains(rule) => {
                    let entry = match self.shared.get(&(*rule, to)) {
                        Some(&entry) => entry,
                        None => {
                            let entry = self.state();
                            self.shared.insert((*rule, to), entry);
                            self.build(&self.network.bodies[*rule], entry, to);
                            entry
                        }
                    };
                    self.eps(from, entry);
                }
                Class::Structural | Class::Recursive => {
                    self.call(from, to, PlanKey::Rule(*rule), 1, Some(1))
                }
                Class::Regular(_) => unreachable!("regular references are terminals"),
            },
            Node::Seq(parts) => {
                let mut current = from;
                for (index, part) in parts.iter().enumerate() {
                    let next = if index + 1 == parts.len() {
                        to
                    } else {
                        self.state()
                    };
                    self.build(part, current, next);
                    current = next;
                }
            }
            Node::Alt(parts) => {
                for part in parts {
                    self.build(part, from, to);
                }
            }
            Node::Repeat { id, part, min, max } => {
                if unrolled(*min, *max).is_none() {
                    self.repeats.insert(*id, part);
                    self.call(from, to, PlanKey::Repeat(*id), *min, *max);
                    return;
                }
                let mut current = from;
                for step in 0..*min {
                    let next = if *max == Some(*min) && step + 1 == *min {
                        to
                    } else {
                        self.state()
                    };
                    self.build(part, current, next);
                    current = next;
                }
                match max {
                    None => {
                        // A peeled `X*` is built as `(X X*)?`: the text
                        // before the loop then shares a lexeme with the text
                        // the part leads with.
                        if *min == 0 && self.peeled.contains(id) {
                            let first = self.state();
                            self.eps(current, to);
                            self.build(part, current, first);
                            current = first;
                        }
                        let repeat = self.state();
                        self.eps(current, repeat);
                        let built = self.skeleton.edges.len();
                        self.build(part, repeat, repeat);
                        let leading = self.leading(repeat, built);
                        self.skeleton.heads.push((
                            repeat,
                            Head {
                                repeat: *id,
                                leading,
                            },
                        ));
                        self.eps(repeat, to);
                    }
                    Some(max) => {
                        if *min == *max {
                            if *min == 0 {
                                self.eps(current, to);
                            }
                        } else {
                            for step in *min..*max {
                                let next = if step + 1 == *max { to } else { self.state() };
                                self.eps(current, to);
                                self.build(part, current, next);
                                current = next;
                            }
                        }
                    }
                }
            }
            Node::Chars(_) | Node::Literal(_) => unreachable!("terminals are regular"),
        }
    }
}

/// What a node contributes to skeletons, with flattened structural rules
/// and unrolled repetitions expanded. Every copied call site is a boundary
/// pair whose lexemes are copied too, so calls are bounded as well as
/// edges. Saturates: only compared against the allowance.
#[derive(Clone, Copy, Default)]
struct Size {
    edges: u64,
    calls: u64,
}

impl Size {
    fn plus(self, other: Self) -> Self {
        Self {
            edges: self.edges.saturating_add(other.edges),
            calls: self.calls.saturating_add(other.calls),
        }
    }
    fn times(self, copies: u64) -> Self {
        Self {
            edges: self.edges.saturating_mul(copies),
            calls: self.calls.saturating_mul(copies),
        }
    }
    fn cost(self) -> u64 {
        self.edges.saturating_add(self.calls)
    }
}

const CALL: Size = Size { edges: 3, calls: 1 };

fn size(
    node: &Node,
    network: &Network,
    regular: &[Option<TermId>],
    classes: &[Class],
    flattened: &BTreeSet<RuleId>,
    memo: &mut HashMap<RuleId, Size>,
) -> Size {
    if is_regular(node, regular) {
        return Size { edges: 1, calls: 0 };
    }
    match node {
        Node::Rule(rule) if classes[*rule] == Class::Structural && flattened.contains(rule) => {
            if let Some(&size) = memo.get(rule) {
                return size;
            }
            let body = size(
                &network.bodies[*rule],
                network,
                regular,
                classes,
                flattened,
                memo,
            );
            memo.insert(*rule, body);
            body
        }
        Node::Seq(parts) | Node::Alt(parts) => parts.iter().fold(Size::default(), |total, part| {
            total.plus(size(part, network, regular, classes, flattened, memo))
        }),
        Node::Repeat { part, min, max, .. } => match unrolled(*min, *max) {
            Some(copies) => size(part, network, regular, classes, flattened, memo)
                .times(copies)
                .plus(Size {
                    edges: copies + 1,
                    calls: 0,
                }),
            None => CALL,
        },
        _ => CALL,
    }
}

/// Bodies that become Earley rules: the root, recursive and unflattened
/// structural rules, and every repetition too large to unroll.
fn earley_bodies<'n>(
    network: &'n Network,
    regular: &[Option<TermId>],
    classes: &[Class],
    flattened: &BTreeSet<RuleId>,
) -> Vec<&'n Node> {
    fn repeated<'n>(
        node: &'n Node,
        regular: &[Option<TermId>],
        parts: &mut BTreeMap<RepeatId, &'n Node>,
    ) {
        if is_regular(node, regular) {
            return;
        }
        match node {
            Node::Seq(children) | Node::Alt(children) => {
                for child in children {
                    repeated(child, regular, parts);
                }
            }
            Node::Repeat { id, part, min, max } => {
                if unrolled(*min, *max).is_none() {
                    parts.insert(*id, part);
                }
                repeated(part, regular, parts);
            }
            _ => {}
        }
    }
    let mut bodies = Vec::new();
    let mut parts = BTreeMap::new();
    for (rule, body) in network.bodies.iter().enumerate() {
        if rule == network.root
            || classes[rule] == Class::Recursive
            || (classes[rule] == Class::Structural && !flattened.contains(&rule))
        {
            bodies.push(body);
        }
        repeated(body, regular, &mut parts);
    }
    bodies.extend(parts.into_values());
    bodies
}

/// How many times each flattened structural rule's body is copied.
fn copies(
    network: &Network,
    regular: &[Option<TermId>],
    classes: &[Class],
    flattened: &BTreeSet<RuleId>,
) -> BTreeMap<RuleId, u64> {
    fn count(
        node: &Node,
        weight: u64,
        regular: &[Option<TermId>],
        classes: &[Class],
        flattened: &BTreeSet<RuleId>,
        references: &mut BTreeMap<RuleId, u64>,
    ) {
        if is_regular(node, regular) {
            return;
        }
        match node {
            Node::Rule(rule) if classes[*rule] == Class::Structural && flattened.contains(rule) => {
                let entry = references.entry(*rule).or_default();
                *entry = entry.saturating_add(weight);
            }
            Node::Seq(parts) | Node::Alt(parts) => {
                for part in parts {
                    count(part, weight, regular, classes, flattened, references);
                }
            }
            Node::Repeat { part, min, max, .. } => {
                // A repetition too large to unroll is its own Earley body.
                if let Some(copies) = unrolled(*min, *max) {
                    count(
                        part,
                        weight.saturating_mul(copies),
                        regular,
                        classes,
                        flattened,
                        references,
                    );
                }
            }
            _ => {}
        }
    }
    // Direct references from Earley bodies, then propagate through
    // flattened rules in reverse topological order (callers first).
    let mut totals = BTreeMap::new();
    for body in earley_bodies(network, regular, classes, flattened) {
        count(body, 1, regular, classes, flattened, &mut totals);
    }
    for component in network.components().into_iter().rev() {
        let rule = component[0];
        if !(classes[rule] == Class::Structural && flattened.contains(&rule)) {
            continue;
        }
        let weight = totals.get(&rule).copied().unwrap_or(0);
        if weight > 0 {
            count(
                &network.bodies[rule],
                weight,
                regular,
                classes,
                flattened,
                &mut totals,
            );
        }
    }
    totals
}

/// The largest flattened rule that is copied, if any. Keeping the largest
/// copied structure as a call removes the most copying per new boundary,
/// and places boundaries around whole constructs rather than at the start
/// of small leaves whose text siblings share.
fn costliest(
    network: &Network,
    regular: &[Option<TermId>],
    classes: &[Class],
    flattened: &BTreeSet<RuleId>,
) -> Option<RuleId> {
    let mut memo = HashMap::new();
    copies(network, regular, classes, flattened)
        .iter()
        .filter(|(_, &count)| count > 1)
        .max_by_key(|(rule, &count)| {
            let body = size(
                &network.bodies[**rule],
                network,
                regular,
                classes,
                flattened,
                &mut memo,
            );
            (body.cost(), count, std::cmp::Reverse(**rule))
        })
        .map(|(rule, _)| *rule)
}

/// Edges and call sites of every Earley body's skeleton, built as assembly
/// builds it, flattened rules shared where assembly shares them; `None` once
/// either exceeds its limit, which bounds the work of measuring.
fn measure<'n>(
    network: &'n Network,
    regular: &[Option<TermId>],
    classes: &[Class],
    flattened: &BTreeSet<RuleId>,
    terms: &mut Terms,
    limit: Size,
) -> Option<Size> {
    let peeled = BTreeSet::new();
    let mut total = Size::default();
    for body in earley_bodies(network, regular, classes, flattened) {
        let mut repeats = BTreeMap::new();
        let mut builder = Builder {
            network,
            regular,
            classes,
            flattened,
            peeled: &peeled,
            repeats: &mut repeats,
            terms,
            skeleton: Skeleton {
                states: 2,
                edges: Vec::new(),
                heads: Vec::new(),
            },
            shared: HashMap::new(),
            limit: limit.edges.saturating_sub(total.edges) as usize,
        };
        builder.build(body, 0, 1);
        let edges = &builder.skeleton.edges;
        total = total.plus(Size {
            edges: edges.len() as u64,
            calls: edges.iter().filter(|(_, _, raw)| matches!(raw, Raw::Call(..))).count() as u64,
        });
        if total.edges > limit.edges || total.calls > limit.calls {
            return None;
        }
    }
    Some(total)
}

/// Flatten every structural rule the allowance permits, except `kept`:
/// while the skeletons would exceed it, keep as a call the rule whose
/// copies cost the most.
fn choose_flattened(
    network: &Network,
    regular: &[Option<TermId>],
    classes: &[Class],
    kept: &BTreeSet<RuleId>,
    terms: &mut Terms,
) -> BTreeSet<RuleId> {
    // Without flattening, every reference is one call: the baseline.
    let baseline = earley_bodies(network, regular, classes, &BTreeSet::new())
        .into_iter()
        .fold(Size::default(), |total, body| {
            total.plus(size(body, network, regular, classes, &BTreeSet::new(), &mut HashMap::new()))
        });
    let limit = Size {
        edges: Allowance::limit(network.symbols, FLATTEN_FACTOR) as u64,
        calls: CALL_FACTOR * baseline.calls.max(CALL_FLOOR),
    };
    let mut flattened: BTreeSet<RuleId> = (0..network.bodies.len())
        .filter(|&rule| {
            classes[rule] == Class::Structural && rule != network.root && !kept.contains(&rule)
        })
        .collect();
    loop {
        if measure(network, regular, classes, &flattened, terms, limit).is_some() {
            return flattened;
        }
        match costliest(network, regular, classes, &flattened) {
            Some(rule) => {
                flattened.remove(&rule);
            }
            // Nothing is copied: the skeletons are the network's own size,
            // apart from unrolled repetitions, which are bounded per node.
            None => return flattened,
        }
    }
}

impl Plan {
    #[cfg(test)]
    pub(crate) fn from_rules_for_test(rules: Vec<Earley>) -> Self {
        Self {
            rules,
            twins: HashMap::new(),
            unflattened: 0,
            hubs: 0,
            peeled: 0,
        }
    }

    /// Flatten what the allowance permits; while some boundary would start
    /// more than `FANOUT` lexemes, keep the costliest copied rule as a call.
    pub(crate) fn build(
        network: &Network,
        classes: &[Class],
        terms: &mut Terms,
        allowance: &mut Allowance,
        regexes: &mut Regexes,
    ) -> Self {
        let regular = classes
            .iter()
            .map(|class| match class {
                Class::Regular(term) => Some(*term),
                _ => None,
            })
            .collect::<Vec<_>>();
        let structural = (0..network.bodies.len())
            .filter(|&rule| classes[rule] == Class::Structural && rule != network.root)
            .count();
        let mut kept = BTreeSet::new();
        loop {
            let flattened = choose_flattened(network, &regular, classes, &kept, terms);
            // Check fanout before spending regex fuel on loop peeling; peeling
            // only adds paths, so any flattening that already exceeds `FANOUT`
            // unpeeled will be discarded.
            let mut unpeeled_allowance = allowance.clone();
            let (mut plan, has_heads) = Self::assemble(
                network,
                &regular,
                classes,
                &flattened,
                terms,
                &mut unpeeled_allowance,
                None,
            );
            if plan.fanout() > FANOUT {
                if let Some(rule) = costliest(network, &regular, classes, &flattened) {
                    kept.insert(rule);
                    continue;
                }
            }
            let attempt = if has_heads {
                let mut attempt = allowance.clone();
                (plan, _) = Self::assemble(
                    network,
                    &regular,
                    classes,
                    &flattened,
                    terms,
                    &mut attempt,
                    Some(regexes),
                );
                attempt
            } else {
                unpeeled_allowance
            };
            plan.unflattened = structural - flattened.len();
            let next = if plan.fanout() > FANOUT {
                costliest(network, &regular, classes, &flattened)
            } else {
                None
            };
            match next {
                Some(rule) => {
                    kept.insert(rule);
                }
                None => {
                    *allowance = attempt;
                    return plan;
                }
            }
        }
    }

    /// The most lexemes that start at one boundary.
    fn fanout(&self) -> usize {
        self.rules
            .iter()
            .flat_map(|rule| {
                let mut starts = vec![0usize; rule.boundaries as usize];
                for edge in &rule.edges {
                    if let EdgeKind::Lexeme { .. } = edge.kind {
                        starts[edge.from as usize] += 1;
                    }
                }
                starts
            })
            .max()
            .unwrap_or(0)
    }

    fn assemble(
        network: &Network,
        regular: &[Option<TermId>],
        classes: &[Class],
        flattened: &BTreeSet<RuleId>,
        terms: &mut Terms,
        allowance: &mut Allowance,
        mut regexes: Option<&mut Regexes>,
    ) -> (Self, bool) {
        let mut plan = Self {
            rules: Vec::new(),
            twins: HashMap::new(),
            unflattened: 0,
            hubs: 0,
            peeled: 0,
        };
        let mut has_heads = false;
        let mut index: HashMap<PlanKey, usize> = HashMap::new();
        let mut repeats: BTreeMap<RepeatId, &Node> = BTreeMap::new();
        let mut pending = VecDeque::from([PlanKey::Rule(network.root)]);
        index.insert(PlanKey::Rule(network.root), 0);
        plan.rules.push(Earley {
            boundaries: 0,
            edges: Vec::new(),
        });
        while let Some(key) = pending.pop_front() {
            let body: &Node = match key {
                PlanKey::Rule(rule) => &network.bodies[rule],
                PlanKey::Repeat(id) => repeats[&id],
            };
            // A loop head that splits text from what its part leads with is
            // peeled and the rule planned again, while the allowance pays for
            // the copy.
            let mut peeled = BTreeSet::new();
            let (boundaries, edges, hubs) = loop {
                let mut discovered = BTreeMap::new();
                let skeleton = {
                    let mut builder = Builder {
                        network,
                        regular,
                        classes,
                        flattened,
                        peeled: &peeled,
                        repeats: &mut discovered,
                        terms,
                        skeleton: Skeleton {
                            states: 2,
                            edges: Vec::new(),
                            heads: Vec::new(),
                        },
                        shared: HashMap::new(),
                        limit: usize::MAX,
                    };
                    builder.build(body, 0, 1);
                    builder.skeleton
                };
                let size = skeleton.edges.len();
                let resolve = |key: PlanKey| -> usize {
                    if let Some(&rule) = index.get(&key) {
                        return rule;
                    }
                    let rule = plan.rules.len();
                    index.insert(key, rule);
                    plan.rules.push(Earley {
                        boundaries: 0,
                        edges: Vec::new(),
                    });
                    pending.push_back(key);
                    rule
                };
                let mut attempt = allowance.clone();
                let (boundaries, edges, heads, hubs) =
                    regions(skeleton, terms, &mut attempt, resolve);
                has_heads |= !heads.is_empty();
                let delimiting = match regexes.as_deref_mut() {
                    Some(regexes) if !heads.is_empty() => delimiting(&edges, &heads, terms, regexes)
                        .difference(&peeled)
                        .copied()
                        .collect::<Vec<_>>(),
                    _ => Vec::new(),
                };
                if delimiting.is_empty() || !allowance.spend(size) {
                    *allowance = attempt;
                    repeats.extend(discovered);
                    plan.peeled += peeled.len();
                    break (boundaries, edges, hubs);
                }
                peeled.extend(delimiting);
            };
            let rule = index[&key];
            plan.rules[rule].boundaries = boundaries;
            plan.rules[rule].edges = edges;
            plan.hubs += hubs;
        }
        (plan, has_heads)
    }

    /// Iterate over every lexeme edge in the plan, yielding its handle,
    /// non-empty lexeme terminal, and `(from, to)` boundary indices.
    pub(crate) fn lexemes(&self) -> impl Iterator<Item = (LexemeEdge, TermId, u32, u32)> + '_ {
        self.rules.iter().enumerate().flat_map(|(rule_index, rule)| {
            rule.edges
                .iter()
                .enumerate()
                .filter_map(move |(edge_index, edge)| match edge.kind {
                    EdgeKind::Lexeme { lexeme, region } => Some((
                        LexemeEdge {
                            rule: rule_index,
                            edge: edge_index,
                            region,
                        },
                        lexeme,
                        edge.from,
                        edge.to,
                    )),
                    EdgeKind::Call { .. } | EdgeKind::Eps => None,
                })
        })
    }

    /// Render the lexeme identified by `lexeme` at character level.
    pub(crate) fn characters(&mut self, lexeme: LexemeEdge, terms: &mut Terms) {
        let twin = self.twin(lexeme.region, terms);
        self.rules[lexeme.rule].edges[lexeme.edge].kind = EdgeKind::Call {
            rule: twin,
            min: 1,
            max: Some(1),
        };
    }

    /// The Earley rule spelling a terminal with one-character lexemes.
    fn twin(&mut self, term: TermId, terms: &mut Terms) -> usize {
        if let Some(&index) = self.twins.get(&term) {
            return index;
        }
        let index = self.rules.len();
        self.twins.insert(term, index);
        self.rules.push(Earley {
            boundaries: 2,
            edges: Vec::new(),
        });
        let mut boundaries = 2;
        let mut edges = Vec::new();
        let atom = |part: TermId, from: u32, to: u32, plan: &mut Plan, terms: &mut Terms| {
            let kind = if terms.single_character(part) {
                EdgeKind::Lexeme {
                    lexeme: part,
                    region: part,
                }
            } else {
                EdgeKind::Call {
                    rule: plan.twin(part, terms),
                    min: 1,
                    max: Some(1),
                }
            };
            Edge { from, to, kind }
        };
        let mut chain = |parts: Vec<TermId>, plan: &mut Plan, terms: &mut Terms| {
            let mut current = 0;
            for (position, &part) in parts.iter().enumerate() {
                let next = if position + 1 == parts.len() {
                    1
                } else {
                    boundaries += 1;
                    boundaries - 1
                };
                edges.push(atom(part, current, next, plan, terms));
                current = next;
            }
        };
        match terms.get(term).clone() {
            Term::Chars(_) => chain(vec![term], self, terms),
            Term::Literal(text) => {
                let characters = text
                    .chars()
                    .map(|character| terms.literal(&character.to_string()))
                    .collect();
                chain(characters, self, terms);
            }
            Term::Seq(parts) if parts.is_empty() => edges.push(Edge {
                from: 0,
                to: 1,
                kind: EdgeKind::Eps,
            }),
            Term::Seq(parts) => chain(parts, self, terms),
            Term::Alt(parts) => {
                for part in parts {
                    edges.push(atom(part, 0, 1, self, terms));
                }
            }
            Term::Repeat(part, min, max) => edges.push(Edge {
                from: 0,
                to: 1,
                kind: EdgeKind::Call {
                    rule: self.twin(part, terms),
                    min,
                    max,
                },
            }),
            Term::NonEmpty(_) => unreachable!("regions never contain non-empty restrictions"),
        }
        self.rules[index].boundaries = boundaries;
        self.rules[index].edges = edges;
        index
    }
}

/// Boundary numbering for a skeleton: state 0 is entry (boundary 0), state 1
/// is exit (boundary 1), and other marked states receive consecutive boundary
/// numbers on first mark.
struct Boundaries {
    numbers: Vec<Option<u32>>,
    count: u32,
}

impl Boundaries {
    fn new(states: u32) -> Self {
        let mut numbers = vec![None; states as usize];
        numbers[0] = Some(0);
        numbers[1] = Some(1);
        Self { numbers, count: 2 }
    }

    fn mark(&mut self, state: u32) -> u32 {
        *self.numbers[state as usize].get_or_insert_with(|| {
            let id = self.count;
            self.count += 1;
            id
        })
    }

    fn keep_mask(&self) -> Vec<bool> {
        self.numbers.iter().map(Option::is_some).collect()
    }

    fn get(&self, state: u32) -> u32 {
        self.numbers[state as usize].expect("eliminated edges join kept states")
    }
}

/// Collapse a skeleton to its boundaries: calls keep their endpoints; every
/// regular path between two boundaries becomes one lexeme. Returns the
/// boundary count, the edges, the loop heads by boundary, and how many
/// states the allowance kept.
fn regions(
    skeleton: Skeleton,
    terms: &mut Terms,
    allowance: &mut Allowance,
    mut resolve: impl FnMut(PlanKey) -> usize,
) -> (u32, Vec<Edge>, BTreeMap<u32, Head>, usize) {
    let mut boundaries = Boundaries::new(skeleton.states);
    let heads = skeleton
        .heads
        .into_iter()
        .map(|(state, head)| (boundaries.mark(state), head))
        .collect();
    let mut edges = Vec::new();
    let mut regular = Vec::new();
    for (from, to, raw) in skeleton.edges {
        match raw {
            Raw::Term(term) => regular.push((from, to, term)),
            Raw::Call(key, min, max) => {
                edges.push(Edge {
                    from: boundaries.mark(from),
                    to: boundaries.mark(to),
                    kind: EdgeKind::Call {
                        rule: resolve(key),
                        min,
                        max,
                    },
                });
            }
        }
    }
    let keep = boundaries.keep_mask();
    let eliminated = elimination::eliminate(skeleton.states, regular, &keep, terms, allowance);
    for &hub in &eliminated.kept {
        boundaries.mark(hub);
    }
    let mut eps = BTreeSet::new();
    for (from, to, region) in eliminated.edges {
        let (from, to) = (boundaries.get(from), boundaries.get(to));
        if terms.nullable(region) && from != to {
            eps.insert((from, to));
        }
        if region != EMPTY {
            edges.push(Edge {
                from,
                to,
                kind: EdgeKind::Lexeme {
                    lexeme: terms.non_empty(region),
                    region,
                },
            });
        }
    }
    edges.extend(eps.into_iter().map(|(from, to)| Edge {
        from,
        to,
        kind: EdgeKind::Eps,
    }));
    (boundaries.count, edges, heads, eliminated.kept.len())
}

/// Repetitions whose loop head ends a lexeme that a lexeme starting with it
/// continues over the text the part leads with. Greedy lexing follows the
/// longer text and cannot return to the head: a scanner cut from the
/// delimiter that ends it, or an optional continuation competing with the
/// loop's first iteration (an open object's next listed property against an
/// additional one). Building the first iteration before the head decides
/// between them inside one lexeme.
fn delimiting(
    edges: &[Edge],
    heads: &BTreeMap<u32, Head>,
    terms: &Terms,
    regexes: &mut Regexes,
) -> BTreeSet<RepeatId> {
    if heads.is_empty() {
        return BTreeSet::new();
    }
    let mut starting: BTreeMap<u32, Vec<TermId>> = BTreeMap::new();
    for edge in edges {
        if let EdgeKind::Lexeme { lexeme, .. } = edge.kind {
            if !terms.single_character(lexeme) {
                starting.entry(edge.from).or_default().push(lexeme);
            }
        }
    }
    let mut unique: HashMap<(TermId, Bytes, Vec<TermId>), usize> = HashMap::new();
    let mut pending: Vec<(TermId, Bytes, Vec<TermId>)> = Vec::new();
    let mut ended: Vec<(usize, RepeatId)> = Vec::new();
    for edge in edges {
        let EdgeKind::Lexeme { lexeme: text, .. } = edge.kind else {
            continue;
        };
        let Some(head) = heads.get(&edge.to) else {
            continue;
        };
        let follow = *terms.first(head.leading);
        if follow == [0; 4] {
            continue;
        }
        let Some(candidates) = starting.get(&edge.from) else {
            continue;
        };
        let siblings = candidates
            .iter()
            .copied()
            .filter(|&sibling| intersects(terms.first(text), terms.first(sibling)))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        if siblings.is_empty() {
            continue;
        }
        if regexes.exhausted() {
            ended.push((0, head.repeat));
            continue;
        }
        let key = (text, follow, siblings);
        let index = match unique.get(&key) {
            Some(&index) => index,
            None => {
                let index = pending.len();
                unique.insert(key.clone(), index);
                pending.push(key);
                index
            }
        };
        ended.push((index, head.repeat));
    }
    if regexes.exhausted() {
        return ended.into_iter().map(|(_, repeat)| repeat).collect();
    }
    let questions = pending
        .iter()
        .map(|(text, follow, siblings)| Question::Overrun {
            ended: *text,
            follow: *follow,
            continued: siblings,
        })
        .collect::<Vec<_>>();
    let answers = regexes.ask(terms, &questions);
    ended
        .into_iter()
        .filter(|&(index, _)| answers[index])
        .map(|(_, repeat)| repeat)
        .collect()
}
