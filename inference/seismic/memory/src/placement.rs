//! Whole-graph workspace buffer placement: R_b, the two-ended rule over
//! birth order (`specs/26-11-16/model-assessment.md` §4.2).
//!
//! Every non-scratch buffer is coloured onto one end of a two-ended stack
//! (bottom or top) in birth order so that no two buffers on one end cross,
//! or lifted onto the top side where it would close an odd cycle of
//! crossings ([`colour_ends`]). Scratch buffers are lifted onto the bottom
//! side. R_b evaluates both forward and backward birth order and keeps the
//! placement with the smaller aligned arena, ties to forward ([`place`]).

use crate::BUFFER_ALIGNMENT;
use std::ops::Range;

/// A lifetime in steps, both ends live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    /// Whether the two are live at a common step. Endpoints count: a node's
    /// inputs end and its results start at the same step, so they never
    /// alias.
    pub fn overlaps(self, other: Span) -> bool {
        self.start <= other.end && other.start <= self.end
    }

    /// Whether `other` lives only while this one does.
    pub fn contains(self, other: Span) -> bool {
        self.start <= other.start && other.end <= self.end
    }

    /// Whether the two overlap and neither contains the other: they cannot
    /// lie on one end of a two-ended stack.
    pub fn crosses(self, other: Span) -> bool {
        self.overlaps(other) && !self.contains(other) && !other.contains(self)
    }

    /// Its order of birth, as the buffer at `index`: first born first, and
    /// of one birth the longest lived first.
    pub fn birth(self, index: usize) -> (usize, std::cmp::Reverse<usize>, usize) {
        (self.start, std::cmp::Reverse(self.end), index)
    }
}

/// One workspace buffer: its lifetime, its byte length, and whether it is a
/// node's scratch (call-private, or a paired operand living from its
/// producer to its consumer), which is lifted onto the bottom side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    pub span: Span,
    pub bytes: u64,
    pub scratch: bool,
}

/// An end of the two-ended stack, and the side of the gap between them a
/// lifted buffer lies against.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Bottom,
    Top,
}

impl Side {
    pub const BOTH: [Side; 2] = [Side::Bottom, Side::Top];

    pub fn index(self) -> usize {
        self as usize
    }
}

/// Where a buffer lies: nested on an end, or lifted against a side, past
/// everything that side holds over its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Colour {
    End(Side),
    Lifted(Side),
}

/// Each buffer's aligned offset in a workspace of `bytes` aligned bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placed {
    pub offsets: Vec<u64>,
    pub bytes: u64,
}

/// `bytes` rounded up to a [`BUFFER_ALIGNMENT`] boundary.
pub fn aligned(bytes: u64) -> u64 {
    bytes
        .checked_next_multiple_of(BUFFER_ALIGNMENT)
        .expect("workspace bytes overflow")
}

/// The bytes a buffer of `bytes` takes in the workspace: at least one,
/// padded to a [`BUFFER_ALIGNMENT`] boundary.
pub fn padded(bytes: u64) -> u64 {
    aligned(bytes.max(1))
}

#[derive(Clone, Debug, Default)]
struct Ends {
    spans: Vec<Span>,
    parent: Vec<usize>,
    parity: Vec<u8>,
    size: Vec<u32>,
    /// Parity of each structural DSU root relative to the component's latest
    /// joiner, which lies on `Side::Bottom` (parity 0).
    root_parity: Vec<u8>,
    /// Previously coloured buffer IDs whose `end` is still `>=` the current
    /// span's `start`. Because `colour` is called in birth order (`start`
    /// non-decreasing), any span with `end < span.start` can never overlap or
    /// cross `span` or any later span.
    active: Vec<usize>,
}

impl Ends {
    fn with_capacity(cap: usize) -> Self {
        Self {
            spans: Vec::with_capacity(cap),
            parent: Vec::with_capacity(cap),
            parity: Vec::with_capacity(cap),
            size: Vec::with_capacity(cap),
            root_parity: Vec::with_capacity(cap),
            active: Vec::new(),
        }
    }

    fn seed(&mut self, span: Span) -> usize {
        let id = self.spans.len();
        self.spans.push(span);
        self.parent.push(id);
        self.parity.push(0);
        self.size.push(1);
        self.root_parity.push(0);
        id
    }

    fn colour(&mut self, span: Span) -> Option<usize> {
        if let Some(prev) = self.spans.last() {
            debug_assert!(
                prev.start <= span.start,
                "Ends::colour requires non-decreasing span.start (birth order)"
            );
        }
        self.active.retain(|&id| self.spans[id].end >= span.start);
        let mut required: Vec<(usize, u8)> = Vec::new();
        for index in 0..self.active.len() {
            let other = self.active[index];
            if !span.crosses(self.spans[other]) {
                continue;
            }
            let (root, relative) = self.find(other);
            let want = relative ^ 1;
            match required.iter().find(|(found, _)| *found == root) {
                Some(&(_, wanted)) if wanted != want => return None,
                Some(_) => {}
                None => required.push((root, want)),
            }
        }
        let id = self.seed(span);
        self.active.push(id);
        for (root, want) in required {
            self.union(id, root, want);
        }
        // Keep the latest joiner on `Side::Bottom` (parity 0) while preserving
        // O(alpha(N)) union-by-size and path halving.
        let (root, parity) = self.find(id);
        self.root_parity[root] = parity;
        Some(id)
    }

    fn end_parity(&mut self, id: usize) -> u8 {
        let (root, relative) = self.find(id);
        relative ^ self.root_parity[root]
    }

    fn union(&mut self, a: usize, b: usize, diff: u8) {
        let (ra, pa) = self.find(a);
        let (rb, pb) = self.find(b);
        if ra == rb {
            debug_assert_eq!(pa ^ pb, diff, "invariant violated: conflicting parity in union");
            return;
        }
        let root_diff = pa ^ pb ^ diff;
        if self.size[ra] < self.size[rb] {
            self.parent[ra] = rb;
            self.parity[ra] = root_diff;
            self.size[rb] += self.size[ra];
        } else {
            self.parent[rb] = ra;
            self.parity[rb] = root_diff;
            self.size[ra] += self.size[rb];
        }
    }

    fn find(&mut self, mut id: usize) -> (usize, u8) {
        let mut relative = 0u8;
        while self.parent[id] != id {
            let p = self.parent[id];
            let gp = self.parent[p];
            if gp != p {
                self.parity[id] ^= self.parity[p];
                self.parent[id] = gp;
            }
            relative ^= self.parity[id];
            id = self.parent[id];
        }
        (id, relative)
    }
}

/// Colour the buffers of `spans` in birth order: one that would close an odd
/// cycle of crossings is lifted onto the top side, and each other lies on
/// the end of its parity relative to its block's root, the root on the
/// bottom. `scratch` buffers are not coloured: they are lifted onto the
/// bottom side.
pub fn colour_ends(spans: &[Span], scratch: &[bool]) -> Vec<Colour> {
    assert_eq!(spans.len(), scratch.len(), "a scratch flag for each buffer");
    let mut order = (0..spans.len())
        .filter(|&index| !scratch[index])
        .collect::<Vec<_>>();
    order.sort_by_key(|&index| spans[index].birth(index));
    let mut ends = Ends::with_capacity(order.len());
    let mut colours = vec![Colour::Lifted(Side::Bottom); spans.len()];
    let mut coloured = Vec::with_capacity(order.len());
    for index in order {
        match ends.colour(spans[index]) {
            Some(id) => coloured.push((index, id)),
            None => colours[index] = Colour::Lifted(Side::Top),
        }
    }
    for (index, id) in coloured {
        colours[index] = Colour::End(Side::BOTH[ends.end_parity(id) as usize]);
    }
    colours
}

/// Precompiled lifetime structure for one birth-order direction (forward or
/// backward): colours, distinct start steps, each buffer's live step range,
/// and lifted buffers in birth order.
#[derive(Clone, Debug)]
struct CompiledDirection {
    colours: Vec<Colour>,
    steps: usize,
    life: Vec<Range<usize>>,
    lifted: Vec<(usize, Side)>,
}

impl CompiledDirection {
    fn of(spans: &[Span], scratch: &[bool]) -> Self {
        let colours = colour_ends(spans, scratch);
        let mut step_values = spans.iter().map(|span| span.start).collect::<Vec<_>>();
        step_values.sort_unstable();
        step_values.dedup();
        let life = spans
            .iter()
            .map(|span| {
                step_values.partition_point(|&step| step < span.start)
                    ..step_values.partition_point(|&step| step <= span.end)
            })
            .collect::<Vec<_>>();
        let mut lifted_indices = (0..spans.len())
            .filter(|&index| matches!(colours[index], Colour::Lifted(_)))
            .collect::<Vec<_>>();
        lifted_indices.sort_by_key(|&index| spans[index].birth(index));
        let lifted = lifted_indices
            .into_iter()
            .map(|index| {
                let Colour::Lifted(side) = colours[index] else { unreachable!() };
                (index, side)
            })
            .collect();
        Self {
            colours,
            steps: step_values.len(),
            life,
            lifted,
        }
    }

    /// Evaluate the aligned arena size for `padded_bytes` in this direction
    /// using O(N + S) difference-array prefix sums for coloured buffers.
    /// When `pasts` is `Some`, records each lifted buffer's `past` value for
    /// offset placement.
    fn eval_arena(&self, padded_bytes: &[u64], mut pasts: Option<&mut [u64]>) -> u64 {
        let mut add = [vec![0u64; self.steps], vec![0u64; self.steps]];
        let mut sub = [vec![0u64; self.steps + 1], vec![0u64; self.steps + 1]];
        for (index, &colour) in self.colours.iter().enumerate() {
            if let Colour::End(side) = colour {
                let lives = &self.life[index];
                if lives.start < lives.end {
                    let s = side.index();
                    let bytes = padded_bytes[index];
                    add[s][lives.start] = add[s][lives.start]
                        .checked_add(bytes)
                        .expect("workspace bytes overflow");
                    sub[s][lives.end] = sub[s][lives.end]
                        .checked_add(bytes)
                        .expect("workspace bytes overflow");
                }
            }
        }
        let mut coloured = [vec![0u64; self.steps], vec![0u64; self.steps]];
        for side in Side::BOTH {
            let s = side.index();
            let mut running = 0u64;
            for at in 0..self.steps {
                running -= sub[s][at];
                running = running
                    .checked_add(add[s][at])
                    .expect("workspace bytes overflow");
                coloured[s][at] = running;
            }
        }

        let mut pasts_at = [vec![0u64; self.steps], vec![0u64; self.steps]];
        for &(index, side) in &self.lifted {
            let s = side.index();
            let lives = self.life[index].clone();
            let mut most = 0u64;
            for at in lives.clone() {
                most = most.max(coloured[s][at]).max(pasts_at[s][at]);
            }
            let past = most
                .checked_add(padded_bytes[index])
                .expect("workspace bytes overflow");
            for at in lives {
                pasts_at[s][at] = pasts_at[s][at].max(past);
            }
            if let Some(pasts) = pasts.as_deref_mut() {
                pasts[index] = past;
            }
        }

        let mut arena = 0u64;
        for at in 0..self.steps {
            let bottom =
                pasts_at[Side::Bottom.index()][at].max(coloured[Side::Bottom.index()][at]);
            let top = pasts_at[Side::Top.index()][at].max(coloured[Side::Top.index()][at]);
            arena = arena.max(bottom.checked_add(top).expect("workspace bytes overflow"));
        }
        arena
    }

    /// Peak simultaneously live bytes over all buffers in this direction,
    /// using O(N + S) difference-array prefix sums.
    fn liveness_floor(&self, raw_bytes: &[u64]) -> u64 {
        liveness_floor_with_life(self.steps, &self.life, raw_bytes)
    }

    /// Compute every buffer's aligned offset within an arena of `arena` bytes
    /// given the `pasts` recorded by [`Self::eval_arena`]. On each end its
    /// buffers nest, each past those of its end that enclose it, from the
    /// bottom up or from the top down; a lifted buffer lies past everything
    /// its side holds over its life.
    fn place_offsets(
        &self,
        spans: &[Span],
        padded_bytes: &[u64],
        arena: u64,
        pasts: &[u64],
    ) -> Placed {
        let mut offsets = vec![0u64; spans.len()];
        let mut order = (0..spans.len()).collect::<Vec<_>>();
        order.sort_by_key(|&index| spans[index].birth(index));
        // Each end's buffers enclosing the one placed, innermost last, with
        // what they and those enclosing them take: an equal lifetime encloses
        // only a later-born one.
        let mut enclosing: [Vec<(usize, u64)>; 2] = [Vec::new(), Vec::new()];
        for index in order {
            match self.colours[index] {
                Colour::End(end) => {
                    let nest = &mut enclosing[end.index()];
                    while nest
                        .last()
                        .is_some_and(|&(outer, _)| spans[outer].end < spans[index].start)
                    {
                        nest.pop();
                    }
                    if let Some(&(outer, _)) = nest.last() {
                        assert!(
                            spans[outer].contains(spans[index]),
                            "invariant violated: buffers {outer} and {index} cross on one end"
                        );
                    }
                    let under = nest.last().map_or(0, |&(_, under)| under);
                    offsets[index] = match end {
                        Side::Bottom => under,
                        Side::Top => arena
                            .checked_sub(padded_bytes[index])
                            .and_then(|top| top.checked_sub(under))
                            .expect("invariant violated: a buffer lies outside its arena"),
                    };
                    nest.push((
                        index,
                        under
                            .checked_add(padded_bytes[index])
                            .expect("workspace bytes overflow"),
                    ));
                }
                Colour::Lifted(side) => {
                    let past = pasts[index];
                    offsets[index] = match side {
                        Side::Bottom => past
                            .checked_sub(padded_bytes[index])
                            .expect("invariant violated: a buffer lies outside its arena"),
                        Side::Top => arena
                            .checked_sub(past)
                            .expect("invariant violated: a buffer lies outside its arena"),
                    };
                }
            }
        }
        Placed { offsets, bytes: arena }
    }
}

fn liveness_floor_with_life(steps: usize, life: &[Range<usize>], raw_bytes: &[u64]) -> u64 {
    let mut add = vec![0u64; steps];
    let mut sub = vec![0u64; steps + 1];
    for (index, lives) in life.iter().enumerate() {
        if lives.start < lives.end {
            let bytes = raw_bytes[index];
            add[lives.start] = add[lives.start]
                .checked_add(bytes)
                .expect("live workspace bytes fit u64");
            sub[lives.end] = sub[lives.end]
                .checked_add(bytes)
                .expect("live workspace bytes fit u64");
        }
    }
    let mut running = 0u64;
    let mut floor = 0u64;
    for at in 0..steps {
        running -= sub[at];
        running = running
            .checked_add(add[at])
            .expect("live workspace bytes fit u64");
        floor = floor.max(running);
    }
    floor
}

/// Peak simultaneously live bytes over `spans` with `raw_bytes`: the liveness
/// floor no placement can go below.
pub fn liveness_floor(spans: &[Span], raw_bytes: &[u64]) -> u64 {
    assert_eq!(spans.len(), raw_bytes.len(), "a byte count for each buffer");
    let mut step_values = spans.iter().map(|span| span.start).collect::<Vec<_>>();
    step_values.sort_unstable();
    step_values.dedup();
    let life = spans
        .iter()
        .map(|span| {
            step_values.partition_point(|&step| step < span.start)
                ..step_values.partition_point(|&step| step <= span.end)
        })
        .collect::<Vec<_>>();
    liveness_floor_with_life(step_values.len(), &life, raw_bytes)
}

fn backward_spans(spans: &[Span]) -> Vec<Span> {
    let last = spans.iter().map(|span| span.end).max().unwrap_or(0);
    spans
        .iter()
        .map(|span| Span {
            start: last - span.end,
            end: last - span.start,
        })
        .collect()
}

/// Precompiled R_b lifetime structure for repeated arena sizing across
/// varying buffer byte lengths.
#[derive(Clone, Debug)]
pub struct CompiledPlacement {
    forward: CompiledDirection,
    backward: CompiledDirection,
    len: usize,
}

impl CompiledPlacement {
    /// Precompile forward and backward R_b colouring and step ranges from
    /// buffer lifetimes and scratch flags.
    pub fn of(spans: &[Span], scratch: &[bool]) -> Self {
        assert_eq!(spans.len(), scratch.len(), "a scratch flag for each buffer");
        let backward = backward_spans(spans);
        Self {
            forward: CompiledDirection::of(spans, scratch),
            backward: CompiledDirection::of(&backward, scratch),
            len: spans.len(),
        }
    }

    /// The aligned arena byte count that [`place`] produces for buffers of
    /// these lifetimes and `padded_bytes`, without computing offsets.
    pub fn arena_bytes(&self, padded_bytes: &[u64]) -> u64 {
        assert_eq!(
            padded_bytes.len(),
            self.len,
            "a padded byte count for each buffer"
        );
        let fwd = self.forward.eval_arena(padded_bytes, None);
        let bwd = self.backward.eval_arena(padded_bytes, None);
        fwd.min(bwd)
    }

    /// The peak simultaneously live bytes for buffers of these lifetimes and
    /// `raw_bytes`: the liveness floor no placement can go below.
    pub fn liveness_floor(&self, raw_bytes: &[u64]) -> u64 {
        assert_eq!(raw_bytes.len(), self.len, "a byte count for each buffer");
        self.forward.liveness_floor(raw_bytes)
    }
}

/// Place `buffers` by R_b: runs forward and backward birth order and keeps
/// the candidate with the smaller aligned arena (ties to forward). Asserts
/// that every buffer fits within the arena and no two overlapping buffers
/// alias.
pub fn place(buffers: &[Buffer]) -> Placed {
    let padded_bytes = buffers.iter().map(|buffer| padded(buffer.bytes)).collect::<Vec<_>>();
    let scratch = buffers.iter().map(|buffer| buffer.scratch).collect::<Vec<_>>();
    let forward = buffers.iter().map(|buffer| buffer.span).collect::<Vec<_>>();
    let backward = backward_spans(&forward);
    let fwd_dir = CompiledDirection::of(&forward, &scratch);
    let bwd_dir = CompiledDirection::of(&backward, &scratch);
    let mut fwd_pasts = vec![0u64; buffers.len()];
    let fwd_arena = fwd_dir.eval_arena(&padded_bytes, Some(&mut fwd_pasts));
    let mut bwd_pasts = vec![0u64; buffers.len()];
    let bwd_arena = bwd_dir.eval_arena(&padded_bytes, Some(&mut bwd_pasts));
    let placed = if fwd_arena <= bwd_arena {
        fwd_dir.place_offsets(&forward, &padded_bytes, fwd_arena, &fwd_pasts)
    } else {
        bwd_dir.place_offsets(&backward, &padded_bytes, bwd_arena, &bwd_pasts)
    };
    #[cfg(debug_assertions)]
    for a in 0..buffers.len() {
        let a_start = placed.offsets[a];
        let a_end = a_start + padded_bytes[a];
        debug_assert!(
            a_end <= placed.bytes,
            "invariant violated: buffer {a} [{a_start}, {a_end}) exceeds arena {}",
            placed.bytes
        );
        for b in (a + 1)..buffers.len() {
            if buffers[a].span.overlaps(buffers[b].span) {
                let b_start = placed.offsets[b];
                let b_end = b_start + padded_bytes[b];
                debug_assert!(
                    a_end <= b_start || b_end <= a_start,
                    "invariant violated: overlapping buffers {a} [{a_start}, {a_end}) and {b} [{b_start}, {b_end}) alias"
                );
            }
        }
    }
    placed
}

// ---- Partial-Order Interference Graph (POIG) DAG Workspace Allocator ----

/// Directed acyclic happens-before graph over `node_count` nodes, plus optional
/// full-barrier cut indices (`barriers`: every node `< k` happens-before every
/// node `>= k`, e.g. timeline operations or marks).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DagTopology {
    pub node_count: usize,
    pub edges: Vec<(usize, usize)>,
    pub barriers: Vec<usize>,
}

/// Lifetime of one workspace buffer in a [`DagTopology`]: the node(s) that
/// produce/write it and the node(s) that touch it (`producers ∪ consumers`).
///
/// - An empty `producers` list denotes a prewritten buffer (live before node 0):
///   no other buffer can strictly precede it.
/// - An empty `last_touches` list denotes an untouched buffer: it never strictly
///   precedes any other buffer (conservative).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DagBufferLife {
    pub producers: Vec<usize>,
    pub last_touches: Vec<usize>,
}

/// One workspace buffer to place in a [`DagTopology`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagBuffer {
    pub life: DagBufferLife,
    pub bytes: u64,
}

/// Flat bitset transitive closure of a [`DagTopology`].
///
/// Bit `v` of row `u` is `1` iff there is a non-empty directed happens-before
/// path `u ->+ v`.
#[derive(Clone, Debug)]
pub struct ReachBitset {
    node_count: usize,
    words: usize,
    bits: Vec<u64>,
    /// Topological rank of each node (`u -> v` implies `topo_rank[u] < topo_rank[v]`).
    topo_rank: Vec<usize>,
}

#[inline]
fn set_tail_bits(row: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let first_word = start >> 6;
    let last_word = (end - 1) >> 6;
    let first_mask = !0u64 << (start & 63);
    let last_rem = end & 63;
    let last_mask = if last_rem == 0 { !0u64 } else { (1u64 << last_rem) - 1 };
    if first_word == last_word {
        row[first_word] |= first_mask & last_mask;
    } else {
        row[first_word] |= first_mask;
        for word in &mut row[(first_word + 1)..last_word] {
            *word = !0u64;
        }
        row[last_word] |= last_mask;
    }
}

impl ReachBitset {
    /// Compute the exact transitive closure of `topology` in
    /// `O((V + E) * ceil(V / 64))` bitset operations.
    pub fn of(topology: &DagTopology) -> Self {
        let n = topology.node_count;
        if n == 0 {
            return Self {
                node_count: 0,
                words: 0,
                bits: Vec::new(),
                topo_rank: Vec::new(),
            };
        }
        let mut barriers: Vec<usize> = topology
            .barriers
            .iter()
            .copied()
            .filter(|&k| k > 0 && k < n)
            .collect();
        barriers.sort_unstable();
        barriers.dedup();
        let epoch_of = |node: usize| barriers.partition_point(|&b| b <= node);

        let words = n.div_ceil(64);
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut already_topo = true;
        for &(u, v) in &topology.edges {
            assert!(
                u < n && v < n,
                "invariant violated: DagTopology edge ({u}, {v}) out of bounds for node_count={n}"
            );
            if u == v {
                continue;
            }
            assert!(
                epoch_of(v) >= epoch_of(u),
                "invariant violated: DagTopology edge ({u}, {v}) crosses barrier backwards (cycle)"
            );
            if u > v {
                already_topo = false;
            }
            adj[u].push(v);
        }

        let mut bits = vec![0u64; n * words];
        let mut topo_rank = vec![0usize; n];
        if already_topo {
            for (u, rank) in topo_rank.iter_mut().enumerate() {
                *rank = u;
            }
            for u in (0..n).rev() {
                let u_base = u * words;
                for &w in &adj[u] {
                    bits[u_base + (w >> 6)] |= 1u64 << (w & 63);
                    let w_base = w * words;
                    for word in 0..words {
                        let val = bits[w_base + word];
                        bits[u_base + word] |= val;
                    }
                }
            }
        } else {
            // Process epochs in barrier order so `topo_rank` respects both
            // explicit edges and all barriers.
            let mut in_deg = vec![0usize; n];
            for (u, neighbors) in adj.iter().enumerate() {
                let eu = epoch_of(u);
                for &v in neighbors {
                    if epoch_of(v) == eu {
                        in_deg[v] += 1;
                    }
                }
            }
            let mut queue: Vec<usize> = Vec::with_capacity(n);
            let mut epoch_start = 0usize;
            for epoch_end in barriers.iter().copied().chain(std::iter::once(n)) {
                let mut head = queue.len();
                for u in epoch_start..epoch_end {
                    if in_deg[u] == 0 {
                        queue.push(u);
                    }
                }
                while head < queue.len() {
                    let u = queue[head];
                    head += 1;
                    let eu = epoch_of(u);
                    for &v in &adj[u] {
                        if epoch_of(v) == eu {
                            in_deg[v] -= 1;
                            if in_deg[v] == 0 {
                                queue.push(v);
                            }
                        }
                    }
                }
                epoch_start = epoch_end;
            }
            assert_eq!(
                queue.len(),
                n,
                "invariant violated: DagTopology contains a cycle"
            );
            for (pos, &u) in queue.iter().enumerate() {
                topo_rank[u] = pos;
            }
            for &u in queue.iter().rev() {
                let u_base = u * words;
                for &w in &adj[u] {
                    bits[u_base + (w >> 6)] |= 1u64 << (w & 63);
                    let w_base = w * words;
                    for word in 0..words {
                        let val = bits[w_base + word];
                        bits[u_base + word] |= val;
                    }
                }
            }
        }

        if !barriers.is_empty() {
            for u in 0..n {
                let idx = barriers.partition_point(|&b| b <= u);
                if let Some(&k) = barriers.get(idx) {
                    let row = &mut bits[u * words..(u + 1) * words];
                    set_tail_bits(row, k, n);
                }
            }
        }

        Self {
            node_count: n,
            words,
            bits,
            topo_rank,
        }
    }

    /// Topological rank of node `u` (`0..node_count`).
    #[inline]
    pub fn topo_rank(&self, u: usize) -> usize {
        self.topo_rank[u]
    }

    /// Whether there is a non-empty directed happens-before path `u ->+ v`.
    #[inline]
    pub fn reaches(&self, u: usize, v: usize) -> bool {
        debug_assert!(u < self.node_count && v < self.node_count);
        let word = self.bits[u * self.words + (v >> 6)];
        ((word >> (v & 63)) & 1) != 0
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn words(&self) -> usize {
        self.words
    }

    #[inline]
    pub fn row(&self, u: usize) -> &[u64] {
        let base = u * self.words;
        &self.bits[base..base + self.words]
    }
}

/// Precompiled Partial-Order Interference Graph (POIG) structure for one DAG
/// topology and set of buffer lifetimes, reusable across varying slice byte
/// lengths ([`Self::arena_bytes`], [`Self::place_padded`], [`Self::liveness_floor`]).
#[derive(Clone, Debug)]
pub struct CompiledDagPlacement {
    len: usize,
    words: usize,
    /// `dead_before[a]` = bitwise AND of `reach[u]` over `u ∈ last_touches[a]`.
    /// Bit `v` is 1 iff every touch of buffer `a` strictly happens-before `v`.
    dead_before: Vec<u64>,
    /// Flattened producer node indices across all buffers.
    producers_pool: Vec<u32>,
    /// Per-buffer `[start, end)` range into `producers_pool`.
    producer_ranges: Vec<(u32, u32)>,
    /// Earliest producer node index per buffer (0 for prewritten/untouched).
    min_producer: Vec<u32>,
    /// Latest touch node index per buffer (0 for untouched).
    max_touch: Vec<u32>,
    /// Topological span `max_touch - min_producer` per buffer (tie-breaker).
    topo_span: Vec<u32>,
    /// Precompiled step ranges for O(B + S) liveness floor computation.
    floor_steps: usize,
    floor_life: Vec<Range<usize>>,
}

impl CompiledDagPlacement {
    /// Precompile bitset reachability and per-buffer `dead_before` masks once
    /// from the DAG topology and buffer lifetimes.
    pub fn of(topology: &DagTopology, lives: &[DagBufferLife]) -> Self {
        let reach = ReachBitset::of(topology);
        let n = topology.node_count;
        let len = lives.len();
        let words = reach.words();
        let mut dead_before = vec![0u64; len * words];
        let mut producers_pool = Vec::with_capacity(len);
        let mut producer_ranges = Vec::with_capacity(len);
        let mut min_producer = Vec::with_capacity(len);
        let mut max_touch = Vec::with_capacity(len);
        let mut topo_span = Vec::with_capacity(len);
        let mut spans: Vec<Option<Span>> = Vec::with_capacity(len);

        for (i, life) in lives.iter().enumerate() {
            let p_start = producers_pool.len() as u32;
            let mut p_min = usize::MAX;
            for &p in &life.producers {
                assert!(
                    p < n,
                    "invariant violated: buffer {i} producer {p} out of bounds for node_count={n}"
                );
                producers_pool.push(p as u32);
                p_min = p_min.min(reach.topo_rank(p));
            }
            let p_end = producers_pool.len() as u32;
            producer_ranges.push((p_start, p_end));

            if let Some((&first, rest)) = life.last_touches.split_first() {
                assert!(
                    first < n,
                    "invariant violated: buffer {i} touch {first} out of bounds for node_count={n}"
                );
                let mut t_max = reach.topo_rank(first);
                let dst = &mut dead_before[i * words..(i + 1) * words];
                dst.copy_from_slice(reach.row(first));
                for &t in rest {
                    assert!(
                        t < n,
                        "invariant violated: buffer {i} touch {t} out of bounds for node_count={n}"
                    );
                    t_max = t_max.max(reach.topo_rank(t));
                    let src = reach.row(t);
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d &= s;
                    }
                }
                let lo = if p_min == usize::MAX { 0 } else { p_min };
                let hi = t_max.max(lo);
                min_producer.push(lo as u32);
                max_touch.push(hi as u32);
                topo_span.push((hi - lo) as u32);
                spans.push(Some(Span { start: lo, end: hi }));
            } else {
                let lo = if p_min == usize::MAX { 0 } else { p_min };
                min_producer.push(lo as u32);
                max_touch.push(lo as u32);
                topo_span.push(0);
                spans.push(if p_min == usize::MAX {
                    None
                } else {
                    Some(Span { start: lo, end: lo })
                });
            }
        }

        let mut step_values: Vec<usize> = spans
            .iter()
            .filter_map(|span| span.map(|s| s.start))
            .collect();
        step_values.sort_unstable();
        step_values.dedup();
        let floor_life = spans
            .iter()
            .map(|span| match span {
                Some(span) => {
                    step_values.partition_point(|&step| step < span.start)
                        ..step_values.partition_point(|&step| step <= span.end)
                }
                None => 0..0,
            })
            .collect();

        Self {
            len,
            words,
            dead_before,
            producers_pool,
            producer_ranges,
            min_producer,
            max_touch,
            topo_span,
            floor_steps: step_values.len(),
            floor_life,
        }
    }

    /// True iff every touch of buffer `a` strictly happens-before every producer
    /// of buffer `b` in the DAG (zero WAR/WAW hazard when `b` reuses `a`'s bytes).
    #[inline]
    pub fn strictly_precedes(&self, a: usize, b: usize) -> bool {
        let (start, end) = self.producer_ranges[b];
        if start == end || self.words == 0 {
            return false;
        }
        let base = a * self.words;
        if end - start == 1 {
            let v = self.producers_pool[start as usize] as usize;
            return ((self.dead_before[base + (v >> 6)] >> (v & 63)) & 1) != 0;
        }
        self.producers_pool[start as usize..end as usize]
            .iter()
            .all(|&v| {
                let v = v as usize;
                ((self.dead_before[base + (v >> 6)] >> (v & 63)) & 1) != 0
            })
    }

    /// True iff buffers `a` and `b` cannot share any byte without introducing a
    /// data or false WAR/WAW hazard.
    #[inline]
    pub fn interferes(&self, a: usize, b: usize) -> bool {
        !self.strictly_precedes(a, b) && !self.strictly_precedes(b, a)
    }

    fn greedy_first_fit(
        &self,
        order: &[usize],
        padded_bytes: &[u64],
        intervals: &mut Vec<(u64, u64)>,
        placed_active: &mut Vec<(usize, u64, u64)>,
    ) -> Placed {
        let mut offsets = vec![0u64; self.len];
        let mut arena = 0u64;
        placed_active.clear();
        for &i in order {
            let len = padded_bytes[i];
            if len == 0 {
                offsets[i] = 0;
                continue;
            }
            intervals.clear();
            for &(j, off_j, end_j) in placed_active.iter() {
                if self.interferes(i, j) {
                    intervals.push((off_j, end_j));
                }
            }
            intervals.sort_unstable_by_key(|&(s, _)| s);
            let mut candidate = 0u64;
            for &(s, e) in intervals.iter() {
                let cand_end = candidate
                    .checked_add(len)
                    .expect("workspace bytes overflow");
                if cand_end <= s {
                    break;
                }
                if candidate < e {
                    candidate = aligned(e);
                }
            }
            let end = candidate
                .checked_add(len)
                .expect("workspace bytes overflow");
            offsets[i] = candidate;
            arena = arena.max(end);
            placed_active.push((i, candidate, end));
        }
        Placed {
            offsets,
            bytes: aligned(arena),
        }
    }

    /// Place all buffers with pre-aligned `padded_bytes` using Deterministic
    /// Multi-Order Greedy First-Fit (`LargestFirst`, `WeightedNeighborhoodFirst`,
    /// `TopoFirst`, and `ReverseTopoFirst` — keeping the smallest aligned arena).
    pub fn place_padded(&self, padded_bytes: &[u64]) -> Placed {
        assert_eq!(
            padded_bytes.len(),
            self.len,
            "a padded byte count for each buffer"
        );
        if self.len == 0 {
            return Placed {
                offsets: Vec::new(),
                bytes: 0,
            };
        }

        let mut order_largest: Vec<usize> = (0..self.len).collect();
        order_largest.sort_unstable_by_key(|&i| {
            (
                std::cmp::Reverse(padded_bytes[i]),
                std::cmp::Reverse(self.topo_span[i]),
                i,
            )
        });

        let mut order_topo: Vec<usize> = (0..self.len).collect();
        order_topo.sort_unstable_by_key(|&i| {
            (
                self.min_producer[i],
                std::cmp::Reverse(padded_bytes[i]),
                std::cmp::Reverse(self.topo_span[i]),
                i,
            )
        });

        let mut order_rev_topo: Vec<usize> = (0..self.len).collect();
        order_rev_topo.sort_unstable_by_key(|&i| {
            (
                std::cmp::Reverse(self.max_touch[i]),
                std::cmp::Reverse(padded_bytes[i]),
                std::cmp::Reverse(self.topo_span[i]),
                i,
            )
        });

        // Closed-neighborhood byte weight: `padded_bytes[i] + sum_{j interferes i} padded_bytes[j]`.
        // Every member of a peak clique shares the clique's total weight, with
        // ties broken by largest buffer first so peak bottlenecks pack cleanly.
        let mut wdeg = padded_bytes.to_vec();
        for a in 0..self.len {
            let ba = padded_bytes[a];
            if ba == 0 {
                continue;
            }
            for b in (a + 1)..self.len {
                let bb = padded_bytes[b];
                if bb != 0 && self.interferes(a, b) {
                    wdeg[a] = wdeg[a].saturating_add(bb);
                    wdeg[b] = wdeg[b].saturating_add(ba);
                }
            }
        }
        let mut order_wdeg: Vec<usize> = (0..self.len).collect();
        order_wdeg.sort_unstable_by_key(|&i| {
            (
                std::cmp::Reverse(wdeg[i]),
                std::cmp::Reverse(padded_bytes[i]),
                i,
            )
        });

        let mut intervals = Vec::new();
        let mut placed_active = Vec::with_capacity(self.len);
        let mut best =
            self.greedy_first_fit(&order_largest, padded_bytes, &mut intervals, &mut placed_active);
        for order in [&order_wdeg, &order_topo, &order_rev_topo] {
            let cand = self.greedy_first_fit(order, padded_bytes, &mut intervals, &mut placed_active);
            if cand.bytes < best.bytes {
                best = cand;
            }
        }
        let placed = best;

        #[cfg(debug_assertions)]
        for a in 0..self.len {
            if padded_bytes[a] == 0 {
                continue;
            }
            let a_start = placed.offsets[a];
            let a_end = a_start + padded_bytes[a];
            debug_assert!(
                a_end <= placed.bytes,
                "invariant violated: POIG buffer {a} [{a_start}, {a_end}) exceeds arena {}",
                placed.bytes
            );
            for b in (a + 1)..self.len {
                if padded_bytes[b] == 0 {
                    continue;
                }
                if self.interferes(a, b) {
                    let b_start = placed.offsets[b];
                    let b_end = b_start + padded_bytes[b];
                    debug_assert!(
                        a_end <= b_start || b_end <= a_start,
                        "invariant violated: interfering POIG buffers {a} [{a_start}, {a_end}) and {b} [{b_start}, {b_end}) alias"
                    );
                }
            }
        }

        placed
    }

    /// The aligned arena byte count that [`place_dag`] produces for buffers of
    /// these lifetimes and `padded_bytes`.
    pub fn arena_bytes(&self, padded_bytes: &[u64]) -> u64 {
        self.place_padded(padded_bytes).bytes
    }

    /// Peak simultaneously live bytes over the topological sweep (every peak
    /// set is a clique in the POIG interference graph, so no valid POIG
    /// placement can go below this floor).
    pub fn liveness_floor(&self, raw_bytes: &[u64]) -> u64 {
        assert_eq!(raw_bytes.len(), self.len, "a byte count for each buffer");
        liveness_floor_with_life(self.floor_steps, &self.floor_life, raw_bytes)
    }
}

/// Place `buffers` over `topology` using the deterministic POIG Dual-Order
/// Greedy First-Fit allocator: zero false WAR/WAW hazards across horizontal
/// siblings and tight hole-backfilling reuse across strictly ordered stages.
///
/// Every non-zero buffer is rounded up to a [`BUFFER_ALIGNMENT`] multiple;
/// zero-byte buffers are placed at offset `0` with `0` footprint (callers that
/// require a minimum 1-byte padded footprint should pass `padded(bytes)` via
/// [`CompiledDagPlacement::place_padded`]).
pub fn place_dag(topology: &DagTopology, buffers: &[DagBuffer]) -> Placed {
    let lives: Vec<DagBufferLife> = buffers.iter().map(|b| b.life.clone()).collect();
    let padded_bytes: Vec<u64> = buffers
        .iter()
        .map(|b| if b.bytes == 0 { 0 } else { aligned(b.bytes) })
        .collect();
    let compiled = CompiledDagPlacement::of(topology, &lives);
    compiled.place_padded(&padded_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_compiled_matches_place(spans: &[Span], scratch: &[bool], byte_sets: &[&[u64]]) {
        let compiled = CompiledPlacement::of(spans, scratch);
        for &sizes in byte_sets {
            assert_eq!(sizes.len(), spans.len());
            let buffers = spans
                .iter()
                .zip(scratch)
                .zip(sizes)
                .map(|((&span, &scratch), &bytes)| Buffer {
                    span,
                    bytes,
                    scratch,
                })
                .collect::<Vec<_>>();
            let padded_bytes = sizes.iter().map(|&bytes| padded(bytes)).collect::<Vec<_>>();
            let placed = place(&buffers);
            assert_eq!(compiled.arena_bytes(&padded_bytes), placed.bytes);
        }
    }

    #[test]
    fn compiled_placement_matches_place_on_synthetic_cases() {
        // Empty.
        assert_compiled_matches_place(&[], &[], &[&[]]);

        // Single buffer (including 0-byte -> padded to BUFFER_ALIGNMENT).
        assert_compiled_matches_place(
            &[Span { start: 0, end: 1 }],
            &[false],
            &[&[0], &[1], &[256], &[4096]],
        );

        // Crossing pair (2-colourable: bottom and top ends) + nested + disjoint.
        assert_compiled_matches_place(
            &[
                Span { start: 0, end: 3 },
                Span { start: 1, end: 5 },
                Span { start: 2, end: 2 },
                Span { start: 6, end: 8 },
            ],
            &[false, false, false, false],
            &[
                &[512, 1024, 256, 2048],
                &[4096, 256, 1024, 512],
                &[0, 0, 0, 0],
            ],
        );

        // Odd cycle of crossings (5-cycle: forces Colour::Lifted(Side::Top))
        // combined with scratch buffers (Colour::Lifted(Side::Bottom)).
        let spans = [
            Span { start: 0, end: 3 },
            Span { start: 1, end: 5 },
            Span { start: 2, end: 7 },
            Span { start: 4, end: 9 },
            Span { start: 6, end: 10 },
            // Bridges back to create odd crossing cycles with earlier spans.
            Span { start: 2, end: 8 },
            // Scratch buffers overlapping different phases.
            Span { start: 1, end: 4 },
            Span { start: 5, end: 8 },
        ];
        let scratch = [false, false, false, false, false, false, true, true];
        assert_compiled_matches_place(
            &spans,
            &scratch,
            &[
                &[256, 512, 1024, 2048, 4096, 768, 512, 1024],
                &[8192, 256, 256, 256, 8192, 4096, 2048, 256],
                &[1, 1, 1, 1, 1, 1, 1, 1],
            ],
        );

        // Asymmetric crossing where backward birth order differs from forward.
        let asym_spans = [
            Span { start: 0, end: 4 },
            Span { start: 1, end: 6 },
            Span { start: 2, end: 5 },
            Span { start: 3, end: 8 },
            Span { start: 5, end: 9 },
            Span { start: 2, end: 3 },
        ];
        let asym_scratch = [false, false, false, false, false, true];
        assert_compiled_matches_place(
            &asym_spans,
            &asym_scratch,
            &[
                &[1024, 256, 4096, 512, 2048, 768],
                &[256, 4096, 512, 2048, 256, 1024],
            ],
        );
    }

    #[test]
    fn deep_chain_of_crossing_spans_colours_in_near_linear_time() {
        let count = 10_000usize;
        // Each span [2i, 2i + 3] crosses only its immediate neighbours (i - 1, i + 1):
        // a pure bipartite chain of length 10,000 with no odd cycles.
        let spans = (0..count)
            .map(|i| Span {
                start: 2 * i,
                end: 2 * i + 3,
            })
            .collect::<Vec<_>>();
        let scratch = vec![false; count];
        let colours = colour_ends(&spans, &scratch);
        assert_eq!(colours.len(), count);
        for (i, &colour) in colours.iter().enumerate() {
            assert!(
                matches!(colour, Colour::End(_)),
                "span {i} in a bipartite chain must be placed on an end, got {colour:?}"
            );
            if i > 0 {
                assert_ne!(
                    colours[i - 1],
                    colour,
                    "crossing neighbours {prev} and {i} must lie on opposite ends",
                    prev = i - 1
                );
            }
        }
        // The latest joiner of a bipartite component lies on Side::Bottom.
        assert_eq!(colours[count - 1], Colour::End(Side::Bottom));
    }

    #[test]
    fn union_by_size_preserves_latest_joiner_bottom_polarity() {
        // Component A has 3 nodes (spans 0, 1, 2); node 3 joins and crosses
        // span 2, so `size[3] (1) < size[root(A)] (3)` triggers the smaller-to-
        // larger union branch. Even though root(A) stays the structural DSU
        // root, node 3 (the latest joiner) must lie on Side::Bottom so
        // asymmetric scratch/odd-cycle lifting matches the spec.
        let spans = [
            Span { start: 0, end: 3 },
            Span { start: 1, end: 5 },
            Span { start: 4, end: 7 },
            Span { start: 6, end: 9 },
        ];
        let scratch = [false; 4];
        let colours = colour_ends(&spans, &scratch);
        assert_eq!(
            colours,
            vec![
                Colour::End(Side::Top),
                Colour::End(Side::Bottom),
                Colour::End(Side::Top),
                Colour::End(Side::Bottom),
            ]
        );
    }

    #[test]
    fn poig_diamond_siblings_never_alias_and_serial_reuses() {
        // Diamond: 0 -> {1, 2, 3} -> 4 (e.g. norm -> Q/K/V -> merge).
        let topo = DagTopology {
            node_count: 5,
            edges: vec![(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)],
            barriers: Vec::new(),
        };
        let buffers = vec![
            // 0: node 0 scratch (4 KiB)
            DagBuffer {
                life: DagBufferLife { producers: vec![0], last_touches: vec![0] },
                bytes: 4096,
            },
            // 1: node 0 result -> read by 1, 2, 3 (2 KiB)
            DagBuffer {
                life: DagBufferLife { producers: vec![0], last_touches: vec![0, 1, 2, 3] },
                bytes: 2048,
            },
            // 2, 3, 4: sibling scratch for 1, 2, 3 (each 1 KiB)
            DagBuffer {
                life: DagBufferLife { producers: vec![1], last_touches: vec![1] },
                bytes: 1024,
            },
            DagBuffer {
                life: DagBufferLife { producers: vec![2], last_touches: vec![2] },
                bytes: 1024,
            },
            DagBuffer {
                life: DagBufferLife { producers: vec![3], last_touches: vec![3] },
                bytes: 1024,
            },
            // 5, 6, 7: sibling results 1, 2, 3 -> read by 4 (each 1 KiB)
            DagBuffer {
                life: DagBufferLife { producers: vec![1], last_touches: vec![1, 4] },
                bytes: 1024,
            },
            DagBuffer {
                life: DagBufferLife { producers: vec![2], last_touches: vec![2, 4] },
                bytes: 1024,
            },
            DagBuffer {
                life: DagBufferLife { producers: vec![3], last_touches: vec![3, 4] },
                bytes: 1024,
            },
            // 8: node 4 scratch (4 KiB) — strictly after 0, 1, 2, 3 scratch & node 0 result!
            DagBuffer {
                life: DagBufferLife { producers: vec![4], last_touches: vec![4] },
                bytes: 4096,
            },
        ];

        let lives: Vec<DagBufferLife> = buffers.iter().map(|b| b.life.clone()).collect();
        let compiled = CompiledDagPlacement::of(&topo, &lives);
        // Siblings 1, 2, 3 interfere pairwise.
        assert!(compiled.interferes(2, 3));
        assert!(compiled.interferes(2, 4));
        assert!(compiled.interferes(3, 4));
        assert!(compiled.interferes(5, 6));
        assert!(compiled.interferes(5, 7));
        assert!(compiled.interferes(6, 7));
        // Node 4 scratch strictly follows node 0 scratch, node 0 result, and sibling scratches.
        assert!(compiled.strictly_precedes(0, 8));
        assert!(compiled.strictly_precedes(1, 8));
        assert!(compiled.strictly_precedes(2, 8));
        assert!(compiled.strictly_precedes(3, 8));
        assert!(compiled.strictly_precedes(4, 8));

        let placed = place_dag(&topo, &buffers);
        let padded_bytes: Vec<u64> = buffers.iter().map(|b| aligned(b.bytes)).collect();
        assert_eq!(compiled.arena_bytes(&padded_bytes), placed.bytes);
        let raw_bytes: Vec<u64> = buffers.iter().map(|b| b.bytes).collect();
        assert!(compiled.liveness_floor(&raw_bytes) <= placed.bytes);
        // Peak simultaneous live bytes: during siblings {1,2,3}, node 0 result (2K) + 3*scratch (3K) + 3*result (3K) = 8K.
        // Multi-order POIG hits the exact 8 KiB liveness floor (down from 16 KiB raw sum).
        assert_eq!(placed.bytes, 8192);
    }

    #[test]
    fn poig_barriers_order_segments_and_enable_reuse() {
        let topo = DagTopology {
            node_count: 2,
            edges: Vec::new(),
            barriers: vec![1],
        };
        let buffers = vec![
            DagBuffer {
                life: DagBufferLife { producers: vec![0], last_touches: vec![0] },
                bytes: 2048,
            },
            DagBuffer {
                life: DagBufferLife { producers: vec![1], last_touches: vec![1] },
                bytes: 2048,
            },
        ];
        let placed = place_dag(&topo, &buffers);
        assert_eq!(placed.offsets, vec![0, 0]);
        assert_eq!(placed.bytes, 2048);
    }

    #[test]
    fn poig_non_topological_edges_handled_by_kahn() {
        // Reversed numbering: 2 -> 1 -> 0.
        let topo = DagTopology {
            node_count: 3,
            edges: vec![(2, 1), (1, 0)],
            barriers: Vec::new(),
        };
        let reach = ReachBitset::of(&topo);
        assert!(reach.reaches(2, 1));
        assert!(reach.reaches(2, 0));
        assert!(reach.reaches(1, 0));
        assert!(!reach.reaches(0, 2));
        let buffers = vec![
            DagBuffer {
                life: DagBufferLife { producers: vec![2], last_touches: vec![2] },
                bytes: 1024,
            },
            DagBuffer {
                life: DagBufferLife { producers: vec![1], last_touches: vec![1] },
                bytes: 1024,
            },
            DagBuffer {
                life: DagBufferLife { producers: vec![0], last_touches: vec![0] },
                bytes: 1024,
            },
        ];
        let placed = place_dag(&topo, &buffers);
        assert_eq!(placed.offsets, vec![0, 0, 0]);
        assert_eq!(placed.bytes, 1024);
    }

    #[test]
    fn poig_packs_512_nodes_1024_buffers_cleanly_and_fast() {
        // 64 transformer-like layers x 8 nodes = 512 nodes, 1024 buffers (result + scratch per node).
        const LAYERS: usize = 64;
        const NODES_PER_LAYER: usize = 8;
        let node_count = LAYERS * NODES_PER_LAYER;
        let mut edges = Vec::new();
        let mut lives = Vec::with_capacity(node_count * 2);
        let mut padded_bytes = Vec::with_capacity(node_count * 2);

        for layer in 0..LAYERS {
            let base = layer * NODES_PER_LAYER;
            // 0: norm -> {1: Q, 2: K, 3: V} -> 4: attn -> {5: gate, 6: up} -> 7: down
            if layer > 0 {
                edges.push((base - 1, base));
            }
            edges.push((base, base + 1));
            edges.push((base, base + 2));
            edges.push((base, base + 3));
            edges.push((base + 1, base + 4));
            edges.push((base + 2, base + 4));
            edges.push((base + 3, base + 4));
            edges.push((base + 4, base + 5));
            edges.push((base + 4, base + 6));
            edges.push((base + 5, base + 7));
            edges.push((base + 6, base + 7));

            // Residual skip from previous layer down to attn and down.
            let consumers: [Vec<usize>; NODES_PER_LAYER] = [
                vec![base, base + 1, base + 2, base + 3],
                vec![base + 1, base + 4],
                vec![base + 2, base + 4],
                vec![base + 3, base + 4],
                vec![base + 4, base + 5, base + 6],
                vec![base + 5, base + 7],
                vec![base + 6, base + 7],
                if layer + 1 < LAYERS {
                    vec![base + 7, base + NODES_PER_LAYER]
                } else {
                    vec![base + 7]
                },
            ];
            let res_sizes: [u64; NODES_PER_LAYER] = [
                8192, 8192, 2048, 2048, 8192, 28672, 28672, 8192,
            ];
            let scr_sizes: [u64; NODES_PER_LAYER] = [
                1024, 4096, 2048, 2048, 65536, 4096, 4096, 4096,
            ];
            for local in 0..NODES_PER_LAYER {
                let u = base + local;
                lives.push(DagBufferLife {
                    producers: vec![u],
                    last_touches: consumers[local].clone(),
                });
                padded_bytes.push(padded(res_sizes[local]));
                lives.push(DagBufferLife {
                    producers: vec![u],
                    last_touches: vec![u],
                });
                padded_bytes.push(padded(scr_sizes[local]));
            }
        }
        assert_eq!(node_count, 512);
        assert_eq!(lives.len(), 1024);

        let topo = DagTopology {
            node_count,
            edges,
            barriers: Vec::new(),
        };
        let t0 = std::time::Instant::now();
        let compiled = CompiledDagPlacement::of(&topo, &lives);
        let placed = compiled.place_padded(&padded_bytes);
        let elapsed = t0.elapsed();

        let floor = compiled.liveness_floor(&padded_bytes);
        assert!(placed.bytes >= floor, "arena {} < floor {}", placed.bytes, floor);
        // Arena should stay well within 1.25x of peak layer liveness (never bloating across 64 layers!).
        assert!(
            placed.bytes <= 256 * 1024,
            "64-layer arena bloated to {} B (floor {} B)",
            placed.bytes,
            floor
        );
        // Even in debug mode, 512 nodes / 1024 buffers should finish well under 500 ms (and < 1 ms in release).
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "POIG pack took {:?} for V=512, B=1024",
            elapsed
        );
    }

    #[test]
    fn liveness_floor_uses_topological_order_for_non_topo_chain() {
        // Non-topological chain 0 -> 2 -> 1 -> 3:
        // topo ranks are 0:0, 2:1, 1:2, 3:3.
        // Buffer A (0 -> 2) has topo span [0, 1]; Buffer B (1 -> 3) has topo span [2, 3].
        // They are disjoint in topological order, so liveness_floor must be 256 B (not 512 B).
        let topo = DagTopology {
            node_count: 4,
            edges: vec![(0, 2), (2, 1), (1, 3)],
            barriers: Vec::new(),
        };
        let lives = vec![
            DagBufferLife {
                producers: vec![0],
                last_touches: vec![2],
            },
            DagBufferLife {
                producers: vec![1],
                last_touches: vec![3],
            },
        ];
        let compiled = CompiledDagPlacement::of(&topo, &lives);
        let floor = compiled.liveness_floor(&[256, 256]);
        assert_eq!(
            floor, 256,
            "non-topological chain 0->2->1->3 must report 256 B liveness floor, got {floor}"
        );
        let placed = compiled.place_padded(&[256, 256]);
        assert_eq!(placed.bytes, 256);
    }

    #[test]
    #[should_panic(expected = "crosses barrier backwards")]
    fn dag_topology_rejects_backward_edge_crossing_barrier() {
        let topo = DagTopology {
            node_count: 4,
            edges: vec![(3, 1)],
            barriers: vec![2],
        };
        let _ = ReachBitset::of(&topo);
    }
}
