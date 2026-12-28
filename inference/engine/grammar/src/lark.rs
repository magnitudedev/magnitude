//! Lark rendering of a lexical plan.
//!
//! Each Earley rule is a finite-state graph between boundaries (`0` = entry,
//! `1` = exit). Single-entry, single-exit loops (every `Node::Repeat` cycle)
//! are factored hierarchically into left-recursive loop rules so repeated
//! iterations stay O(1) Earley items per row, while acyclic structure is
//! rendered right-oriented with linear chains contracted so Earley only
//! predicts edges leaving the current boundary rather than the entire rule at
//! row 0. Each terminal is defined once and referenced by name.
use crate::{
    lexeme::{Edge, EdgeKind, Plan},
    terminal::{Term, TermId, Terms},
};
use std::{
    collections::{hash_map::Entry, BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    fmt::Write,
};

fn repetition(min: u32, max: Option<u32>) -> String {
    match (min, max) {
        (1, Some(1)) => String::new(),
        (0, None) => "*".into(),
        (1, None) => "+".into(),
        (0, Some(1)) => "?".into(),
        (min, Some(max)) if min == max => format!("{{{min}}}"),
        (min, Some(max)) => format!("{{{min},{max}}}"),
        (min, None) => format!("{{{min},}}"),
    }
}

fn terminal(id: TermId) -> String {
    format!("T{id}")
}

fn push_kind(parts: &mut Vec<String>, kind: EdgeKind, lexemes: &mut BTreeSet<TermId>) {
    match kind {
        EdgeKind::Lexeme { lexeme, .. } => {
            lexemes.insert(lexeme);
            parts.push(terminal(lexeme));
        }
        EdgeKind::Call { rule, min, max } => {
            parts.push(format!("r{rule}{}", repetition(min, max)));
        }
        EdgeKind::Eps => {}
    }
}

fn definition(term: &Term) -> String {
    match term {
        Term::Chars(set) => {
            let mut class = String::from("/[");
            for &(start, end) in set.ranges() {
                if start == end {
                    write!(class, "\\x{{{start:x}}}").unwrap();
                } else {
                    write!(class, "\\x{{{start:x}}}-\\x{{{end:x}}}").unwrap();
                }
            }
            class.push_str("]/");
            class
        }
        Term::Literal(text) => serde_json::to_string(text)
            .expect("strings serialize")
            .replace('\x7f', "\\u007f"),
        Term::Seq(parts) if parts.is_empty() => "\"\"".into(),
        Term::Seq(parts) => parts
            .iter()
            .map(|&p| terminal(p))
            .collect::<Vec<_>>()
            .join(" "),
        Term::Alt(parts) => parts
            .iter()
            .map(|&p| terminal(p))
            .collect::<Vec<_>>()
            .join(" | "),
        Term::Repeat(part, min, max) => format!("{}{}", terminal(*part), repetition(*min, *max)),
        Term::NonEmpty(part) => format!("{} & /[\\x{{0}}-\\x{{10ffff}}]+/", terminal(*part)),
    }
}

fn operands(term: &Term) -> Vec<TermId> {
    match term {
        Term::Seq(parts) | Term::Alt(parts) => parts.clone(),
        Term::Repeat(part, _, _) | Term::NonEmpty(part) => vec![*part],
        Term::Chars(_) | Term::Literal(_) => Vec::new(),
    }
}

/// Nodes that are both reachable from `entry` and can reach `exit`.
fn live_nodes(entry: u32, exit: u32, edges: &[Edge]) -> BTreeSet<u32> {
    let mut forward_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut backward_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for edge in edges {
        forward_adj.entry(edge.from).or_default().push(edge.to);
        backward_adj.entry(edge.to).or_default().push(edge.from);
    }
    let bfs = |start: u32, adj: &HashMap<u32, Vec<u32>>| {
        let mut visited = BTreeSet::from([start]);
        let mut queue = VecDeque::from([start]);
        while let Some(node) = queue.pop_front() {
            if let Some(neighbors) = adj.get(&node) {
                for &next in neighbors {
                    if visited.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        visited
    };
    let forward = bfs(entry, &forward_adj);
    let backward = bfs(exit, &backward_adj);
    forward.intersection(&backward).copied().collect()
}

/// Iterative Tarjan's strongly connected components over `nodes` and `edges`.
fn strongly_connected_components(nodes: &BTreeSet<u32>, edges: &[Edge]) -> Vec<Vec<u32>> {
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for edge in edges {
        adj.entry(edge.from).or_default().push(edge.to);
    }
    let mut next_index = 0u32;
    let mut index: HashMap<u32, u32> = HashMap::with_capacity(nodes.len());
    let mut lowlink: HashMap<u32, u32> = HashMap::with_capacity(nodes.len());
    let mut on_stack: HashSet<u32> = HashSet::with_capacity(nodes.len());
    let mut tarjan_stack: Vec<u32> = Vec::new();
    let mut sccs: Vec<Vec<u32>> = Vec::new();

    for &start in nodes {
        if index.contains_key(&start) {
            continue;
        }
        index.insert(start, next_index);
        lowlink.insert(start, next_index);
        next_index += 1;
        tarjan_stack.push(start);
        on_stack.insert(start);
        let mut call_stack: Vec<(u32, usize)> = vec![(start, 0)];

        while let Some((v, pos)) = call_stack.last_mut() {
            let v = *v;
            let neighbors = adj.get(&v).map(Vec::as_slice).unwrap_or(&[]);
            if *pos < neighbors.len() {
                let w = neighbors[*pos];
                *pos += 1;
                if let Entry::Vacant(vacant) = index.entry(w) {
                    vacant.insert(next_index);
                    lowlink.insert(w, next_index);
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack.insert(w);
                    call_stack.push((w, 0));
                } else if on_stack.contains(&w) {
                    let v_low = lowlink[&v].min(index[&w]);
                    lowlink.insert(v, v_low);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    let p_low = lowlink[&parent].min(lowlink[&v]);
                    lowlink.insert(parent, p_low);
                }
                if lowlink[&v] == index[&v] {
                    let mut component = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack.remove(&w);
                        component.push(w);
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(component);
                }
            }
        }
    }
    sccs
}

/// Fallback left-oriented renderer for any hypothetical irreducible
/// multi-entry/multi-exit subgraph.
fn render_left_oriented(
    name: &str,
    entry: u32,
    exit: u32,
    live: &BTreeSet<u32>,
    edges: &[Edge],
    lark: &mut String,
    lexemes: &mut BTreeSet<TermId>,
) {
    let entry_has_incoming = edges.iter().any(|edge| edge.to == entry);
    let node_name = |node: u32| -> String {
        if node == exit {
            name.to_string()
        } else {
            format!("{name}_b{node}")
        }
    };
    for &target in live {
        if target == entry && !entry_has_incoming && target != exit {
            continue;
        }
        let mut alternatives = Vec::new();
        let mut seen = HashSet::new();
        if target == entry {
            seen.insert(String::from("\"\""));
            alternatives.push(String::from("\"\""));
        }
        for edge in edges.iter().filter(|edge| edge.to == target) {
            let mut parts = Vec::new();
            if edge.from != entry || entry_has_incoming {
                parts.push(node_name(edge.from));
            }
            push_kind(&mut parts, edge.kind, lexemes);
            let alt = if parts.is_empty() {
                String::from("\"\"")
            } else {
                parts.join(" ")
            };
            if seen.insert(alt.clone()) {
                alternatives.push(alt);
            }
        }
        if alternatives.is_empty() {
            continue;
        }
        writeln!(lark, "{}: {}", node_name(target), alternatives.join(" | ")).unwrap();
    }
}

/// Render a subgraph `(entry -> exit)` as Lark rules named `name`.
#[allow(clippy::too_many_arguments)]
fn render_subgraph(
    rule_index: usize,
    name: &str,
    entry: u32,
    exit: u32,
    raw_edges: &[Edge],
    next_sub: &mut usize,
    lark: &mut String,
    lexemes: &mut BTreeSet<TermId>,
) {
    let live = live_nodes(entry, exit, raw_edges);
    if !live.contains(&entry) {
        return;
    }
    let edges: Vec<Edge> = raw_edges
        .iter()
        .copied()
        .filter(|edge| {
            live.contains(&edge.from)
                && live.contains(&edge.to)
                && !(edge.from == edge.to && matches!(edge.kind, EdgeKind::Eps))
        })
        .collect();

    let sccs = strongly_connected_components(&live, &edges);

    // Identify nontrivial SCCs and verify each is a single-head loop.
    let mut single_head_loops: Vec<(u32, BTreeSet<u32>)> = Vec::new();
    for scc in sccs {
        let nontrivial = scc.len() > 1
            || edges
                .iter()
                .any(|edge| edge.from == scc[0] && edge.to == scc[0]);
        if !nontrivial {
            continue;
        }
        let members: BTreeSet<u32> = scc.into_iter().collect();
        let mut entries = BTreeSet::new();
        let mut exits = BTreeSet::new();
        if members.contains(&entry) {
            entries.insert(entry);
        }
        if members.contains(&exit) {
            exits.insert(exit);
        }
        for edge in &edges {
            let from_in = members.contains(&edge.from);
            let to_in = members.contains(&edge.to);
            if !from_in && to_in {
                entries.insert(edge.to);
            }
            if from_in && !to_in {
                exits.insert(edge.from);
            }
        }
        if entries.len() == 1 && exits.len() == 1 && entries == exits {
            let head = *entries.first().unwrap();
            single_head_loops.push((head, members));
        } else {
            render_left_oriented(name, entry, exit, &live, &edges, lark, lexemes);
            return;
        }
    }

    // Factor each single-head loop into a left-recursive loop over a
    // recursively rendered iteration body.
    single_head_loops.sort_by_key(|(head, _)| *head);
    let mut absorbed: BTreeSet<u32> = BTreeSet::new();
    let mut loop_prefix: BTreeMap<u32, String> = BTreeMap::new();
    let max_node = live.iter().copied().max().unwrap_or(0);
    let mut next_virtual = max_node + 1;

    for (head, members) in &single_head_loops {
        let h_start = next_virtual;
        let h_end = next_virtual + 1;
        next_virtual += 2;
        let inner: Vec<Edge> = edges
            .iter()
            .filter(|edge| members.contains(&edge.from) && members.contains(&edge.to))
            .map(|edge| Edge {
                from: if edge.from == *head {
                    h_start
                } else {
                    edge.from
                },
                to: if edge.to == *head { h_end } else { edge.to },
                kind: edge.kind,
            })
            .collect();
        let sub_id = *next_sub;
        *next_sub += 1;
        let iter_name = format!("r{rule_index}_i{sub_id}");
        let loop_name = format!("r{rule_index}_l{sub_id}");
        render_subgraph(
            rule_index,
            &iter_name,
            h_start,
            h_end,
            &inner,
            next_sub,
            lark,
            lexemes,
        );
        writeln!(lark, "{loop_name}: \"\" | {loop_name} {iter_name}").unwrap();
        loop_prefix.insert(*head, loop_name);
        for &node in members {
            if node != *head {
                absorbed.insert(node);
            }
        }
    }

    // Build the remaining outer DAG (every edge between non-absorbed nodes,
    // excluding self-edges on factored loop heads).
    let mut outer_out: BTreeMap<u32, Vec<Edge>> = BTreeMap::new();
    let mut in_deg: BTreeMap<u32, usize> = BTreeMap::new();
    for &node in &live {
        if !absorbed.contains(&node) {
            outer_out.insert(node, Vec::new());
            in_deg.insert(node, 0);
        }
    }
    for edge in &edges {
        if absorbed.contains(&edge.from) || absorbed.contains(&edge.to) {
            continue;
        }
        if edge.from == edge.to && loop_prefix.contains_key(&edge.from) {
            continue;
        }
        outer_out.get_mut(&edge.from).unwrap().push(*edge);
        *in_deg.get_mut(&edge.to).unwrap() += 1;
    }

    let exit_is_terminal =
        !loop_prefix.contains_key(&exit) && outer_out.get(&exit).is_none_or(Vec::is_empty);

    let is_contractible = |node: u32| -> bool {
        node != entry
            && node != exit
            && !loop_prefix.contains_key(&node)
            && in_deg.get(&node).copied().unwrap_or(0) == 1
            && outer_out.get(&node).is_some_and(|out| out.len() == 1)
    };

    let node_name = |node: u32| -> String {
        if node == entry {
            name.to_string()
        } else {
            format!("{name}_n{node}")
        }
    };

    for (&node, outgoing) in &outer_out {
        if (node == exit && exit_is_terminal && node != entry) || is_contractible(node) {
            continue;
        }
        let mut alternatives = Vec::new();
        let mut seen = HashSet::new();
        for &edge in outgoing {
            let mut parts = Vec::new();
            push_kind(&mut parts, edge.kind, lexemes);
            let mut target = edge.to;
            loop {
                if target == exit && exit_is_terminal {
                    break;
                }
                if is_contractible(target) {
                    let next_edge = outer_out[&target][0];
                    push_kind(&mut parts, next_edge.kind, lexemes);
                    target = next_edge.to;
                } else {
                    parts.push(node_name(target));
                    break;
                }
            }
            let alt = if parts.is_empty() {
                String::from("\"\"")
            } else {
                parts.join(" ")
            };
            if seen.insert(alt.clone()) {
                alternatives.push(alt);
            }
        }
        if node == exit && seen.insert(String::from("\"\"")) {
            alternatives.push(String::from("\"\""));
        }

        let lhs = node_name(node);
        if let Some(loop_name) = loop_prefix.get(&node) {
            if alternatives.len() == 1 && alternatives[0] == "\"\"" {
                writeln!(lark, "{lhs}: {loop_name}").unwrap();
            } else if alternatives.len() == 1 {
                writeln!(lark, "{lhs}: {loop_name} {}", alternatives[0]).unwrap();
            } else {
                let out_name = format!("{lhs}_o");
                writeln!(lark, "{lhs}: {loop_name} {out_name}").unwrap();
                writeln!(lark, "{out_name}: {}", alternatives.join(" | ")).unwrap();
            }
        } else if !alternatives.is_empty() {
            writeln!(lark, "{lhs}: {}", alternatives.join(" | ")).unwrap();
        }
    }
}

pub(crate) fn literals(lark: &str) -> impl Iterator<Item = String> + '_ {
    lark.lines()
        .filter(|line| line.starts_with('T'))
        .filter_map(|line| line.split_once(": "))
        .filter(|(_, definition)| definition.starts_with('"'))
        .map(|(_, definition)| {
            serde_json::from_str(definition).expect("a literal terminal is one JSON string")
        })
}

pub(crate) struct Rendered {
    pub lark: String,
    pub terminals: usize,
    pub lexemes: usize,
}

pub(crate) fn render(plan: &Plan, terms: &Terms) -> Rendered {
    let mut lark = String::from("%llguidance {}\nstart: r0\n");
    let mut lexemes = BTreeSet::new();
    for (index, rule) in plan.rules.iter().enumerate() {
        let mut next_sub = 0usize;
        render_subgraph(
            index,
            &format!("r{index}"),
            0,
            1,
            &rule.edges,
            &mut next_sub,
            &mut lark,
            &mut lexemes,
        );
    }
    // Every terminal a lexeme depends on, in id order: operands precede the
    // terminals built from them.
    let mut used = BTreeSet::new();
    let mut pending = lexemes.iter().copied().collect::<Vec<_>>();
    while let Some(term) = pending.pop() {
        if used.insert(term) {
            pending.extend(operands(terms.get(term)));
        }
    }
    for &term in &used {
        writeln!(lark, "{}: {}", terminal(term), definition(terms.get(term))).unwrap();
    }
    Rendered {
        lark,
        terminals: used.len(),
        lexemes: lexemes.len(),
    }
}
