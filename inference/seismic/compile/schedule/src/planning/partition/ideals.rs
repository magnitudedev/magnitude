//! Reachable cuts through an offered DAG. Entry positions, never launch or
//! region ordinals, identify vertices. The empty and full cuts have IDs 0, n.
use super::{BTreeSet, DagIndex, HashMap, StepOperatorNode};

#[derive(Clone, Default, Hash, PartialEq, Eq)]
struct Ideal {
    prefix: usize,
    later: BTreeSet<usize>,
}

impl Ideal {
    fn contains(&self, v: usize) -> bool {
        v < self.prefix || self.later.contains(&v)
    }

    // Only external predecessors need earlier owners. The full search
    // follows those owners, while a reachability query just skips the group.
    fn blocked(
        &self,
        dag: &DagIndex<'_>,
        exchange_order: &[Option<usize>],
        region: &[usize],
        mut visit: impl FnMut(usize),
    ) -> bool {
        let mut blocked = false;
        for &p in region {
            for &d in dag.deps[p].iter().chain(&exchange_order[p]) {
                if !self.contains(d) && region.binary_search(&d).is_err() {
                    visit(d);
                    blocked = true;
                }
            }
        }
        blocked
    }

    fn with(&self, positions: &[usize]) -> Self {
        let mut next = self.clone();
        for &v in positions {
            if v == next.prefix {
                next.prefix += 1;
                while next.later.remove(&next.prefix) {
                    next.prefix += 1;
                }
            } else {
                assert!(v > next.prefix && next.later.insert(v));
            }
        }
        next
    }
}

fn exchange_predecessors(nodes: &[StepOperatorNode]) -> Vec<Option<usize>> {
    // Communicator order is global, even for rank-local branches
    // without a data wire. The launch DAG prices publication itself.
    let mut previous = None;
    let mut exchange_order = vec![None; nodes.len()];
    for (v, node) in nodes.iter().enumerate() {
        if node.barrier_flags.has_collective || node.barrier_flags.has_ring_protocol {
            exchange_order[v] = previous.replace(v);
        }
    }
    exchange_order
}

/// Feasibility alone needs one witness. When a width bound omitted legal
/// groups, stream them into the order-ideal recurrence on demand. Materializing
/// every wider subset of a sibling clique just to explain a failed search can
/// exceed the storage of the entire offered domain.
pub(super) fn relaxed_width(
    nodes: &[StepOperatorNode],
    dag: &DagIndex<'_>,
    groups: &[&[usize]],
    submitted: bool,
    width: usize,
    reachable: &[bool],
) -> (bool, usize) {
    let n = nodes.len();
    let exchange = exchange_predecessors(nodes);
    let mut furthest = 0;
    let candidates = |prefix: usize| {
        let stop = if submitted { n } else { prefix + 1 };
        let offered = groups.iter().filter(move |g| (prefix..stop).contains(&g[0]))
            .map(|g| g.to_vec());
        let omitted = (prefix..stop)
            .flat_map(|start| super::structural_extensions(nodes, dag, submitted, start, usize::MAX))
            .filter_map(|(ps, result)| (ps.len() > width && result.is_ok()).then_some(ps));
        offered.chain(omitted)
    };
    let mut stack = vec![(Ideal::default(), candidates(0))];
    while let Some((ideal, choices)) = stack.last_mut() {
        let Some(group) = choices.next() else {
            stack.pop();
            continue;
        };
        if group.iter().any(|&v| ideal.contains(v)) || ideal.blocked(dag, &exchange, &group, |_| ()) {
            continue;
        }
        let next = ideal.with(&group);
        if next.prefix == n {
            let gap = stack.iter().map(|(cut, _)| cut)
                .find(|cut| cut.later.is_empty() && !reachable[cut.prefix]);
            return (true, gap.map_or(n, |cut| cut.prefix));
        }
        furthest = furthest.max(next.prefix);
        let choices = candidates(next.prefix);
        stack.push((next, choices));
    }
    (false, furthest + 1)
}

pub(super) struct Cuts {
    /// (source cut, region proposal index) per destination cut.
    pub incoming: Vec<Vec<(usize, usize)>>,
    pub order: Vec<usize>,
    pub prefix: Vec<usize>,
    pub retire: Vec<Vec<usize>>,
}

impl Cuts {
    pub fn build(
        nodes: &[StepOperatorNode],
        dag: &DagIndex<'_>,
        regions: &[&[usize]],
        submitted: bool,
        publication_order_matters: bool,
    ) -> Self {
        let n = nodes.len();
        let mut incoming = vec![Vec::new(); n + 1];
        let mut order: Vec<usize> = (1..=n).collect();
        let mut prefix: Vec<_> = (0..=n).collect();

        // A standalone list supplies no permission to move past an
        // intervening entry. A submitted graph with interval-only choices
        // and no shared publications also needs only its natural cuts.
        let sparse = submitted
            && (regions.iter().any(|r| r[0] + r.len() != r[r.len() - 1] + 1)
                || publication_order_matters && dag.wires.values().any(|w| w.consumer_positions.len() > 1));
        if !sparse {
            for (index, positions) in regions.iter().enumerate() {
                let start = positions[0];
                incoming[start + positions.len()].push((start, index));
            }
        } else {
            let mut owners = vec![Vec::new(); n];
            for (index, positions) in regions.iter().enumerate() {
                for &v in *positions {
                    owners[v].push(index);
                }
            }
            let exchange_order = exchange_predecessors(nodes);
            let mut pending = vec![(0, Ideal::default())];
            let mut indices = HashMap::new();
            let mut sizes = prefix.clone();
            let mut visited = vec![false; n + 1];
            while let Some((from, ideal)) = pending.pop() {
                if visited[from] || from == n {
                    continue;
                }
                visited[from] = true;
                // Any completion must contain an owner of the first hole.
                // Recursing through all possible owners of its outstanding
                // predecessors reaches a ready region of every acyclic
                // completion. Unrelated ready launches commute in the
                // dependency DAG. Under a working-set response,
                // the first reader owns the write and can combine it with
                // other transfers. Preserve competing publication orders.
                let mut need = vec![ideal.prefix];
                let mut considered = BTreeSet::new();
                let mut ready = BTreeSet::new();
                while let Some(v) = need.pop() {
                    for &index in &owners[v] {
                        let region = regions[index];
                        if !considered.insert(index) || region.iter().any(|&p| ideal.contains(p)) {
                            continue;
                        }
                        let blocked = ideal.blocked(dag, &exchange_order, region, |d| need.push(d));
                        for &p in region {
                            if !publication_order_matters { break; }
                            for input in &nodes[p].inputs {
                                if let Some(w) = input.value_id.and_then(|id| dag.wires.get(&id)) {
                                    for &(other, _) in &w.consumer_positions {
                                        if !ideal.contains(other)
                                            && region.binary_search(&other).is_err()
                                        {
                                            need.push(other);
                                        }
                                    }
                                }
                            }
                        }
                        if !blocked {
                            ready.insert(index);
                        }
                    }
                }
                for index in ready {
                    let dest = ideal.with(regions[index]);
                    let id = if dest.later.is_empty() {
                        dest.prefix
                    } else {
                        *indices.entry(dest.clone()).or_insert_with(|| {
                            let id = incoming.len();
                            incoming.push(Vec::new());
                            visited.push(false);
                            sizes.push(dest.prefix + dest.later.len());
                            prefix.push(dest.prefix);
                            order.push(id);
                            id
                        })
                    };
                    incoming[id].push((from, index));
                    if !visited[id] {
                        pending.push((id, dest));
                    }
                }
            }
            order.sort_by_key(|&id| sizes[id]);
            for edges in &mut incoming {
                edges.sort_unstable();
            }
        }
        let mut last_use = vec![0; incoming.len()];
        for &end in &order {
            for &(start, _) in &incoming[end] {
                last_use[start] = end;
            }
        }
        let mut retire = vec![Vec::new(); incoming.len()];
        for (start, end) in last_use.into_iter().enumerate().skip(1) {
            if start != n {
                retire[if end == 0 { start } else { end }].push(start);
            }
        }
        Self {
            incoming,
            prefix,
            order,
            retire,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    const N: usize = 4;
    const FULL_MASK: u8 = (1 << N) - 1;
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

    #[derive(Clone, Debug)]
    struct OracleWire {
        vid: RegionValueId,
        producer: usize,
        consumers: Vec<usize>,
        force_materialize: bool,
        byte_size: u64,
    }

    type WireSig = (u32, u8, Vec<u8>, Option<u8>, Vec<usize>);
    type PathSig = (u8, Vec<u8>, Vec<WireSig>);

    fn mask_of(positions: &[usize]) -> u8 {
        positions.iter().fold(0u8, |m, &p| m | (1u8 << p))
    }

    fn connected(mask: u8, h: &[u8; N]) -> bool {
        if mask == 0 {
            return false;
        }
        let mut reached = mask & mask.wrapping_neg();
        loop {
            let mut next = reached;
            for u in 0..N {
                if (reached >> u) & 1 != 0 {
                    next |= h[u] & mask;
                }
            }
            if next == reached {
                return next == mask;
            }
            reached = next;
        }
    }

    fn make_port(
        port_name: String,
        vid: RegionValueId,
        byte_size: u64,
        escaped_external: bool,
        has_implicit_or_inverse_consumer: bool,
        has_external_state_effect: bool,
    ) -> StepOpPortDesc {
        StepOpPortDesc {
            port_name,
            value_id: Some(vid),
            dtype: DType::F32,
            repr: seismic_lang::registry::dense(DType::F32),
            geometry: WireGeometry::dense_row(4, DType::F32),
            byte_size,
            escaped_external,
            has_implicit_or_inverse_consumer,
            has_external_state_effect,
        }
    }

    fn build_colored_case(
        colors: [u8; 6],
    ) -> (
        Vec<StepOperatorNode>,
        Vec<Vec<usize>>,
        [u8; N],
        [u8; N],
        [u8; N],
        Vec<OracleWire>,
    ) {
        let mut deps = [0u8; N];
        let mut h = [0u8; N];
        let mut bad = [0u8; N];
        let mut predecessors = vec![Vec::<usize>::new(); N];
        let mut nodes: Vec<StepOperatorNode> = (0..N)
            .map(|i| StepOperatorNode {
                node_idx: i,
                entry_name: format!("op_{i}"),
                bindings_signature: "s3".into(),
                regime: RegionDispatchRegime::General,
                parallel_domain: ParallelDomainSummary {
                    row_extent: Some("M".into()),
                    col_extent: Some("N".into()),
                    row_owned_cta: true,
                },
                barrier_flags: OpBarrierFlags::default(),
                resource_estimate: EntryResourceEstimate::default(),
                shared_input_key: None,
                inputs: Vec::new(),
                outputs: Vec::new(),
            })
            .collect();

        let mut next_vid = 0u32;
        let mut bundle_vids: [Option<[RegionValueId; 2]>; N] = [None; N];
        let mut wires: BTreeMap<RegionValueId, OracleWire> = BTreeMap::new();
        let mut input_counter = 0usize;

        for (&(u, v), &color) in PAIRS.iter().zip(&colors) {
            if color == 0 {
                continue;
            }
            deps[v] |= 1u8 << u;
            predecessors[v].push(u);
            match color {
                1 => {
                    // Pure required order (control dependency, no data wire).
                    bad[u] |= 1u8 << v;
                    bad[v] |= 1u8 << u;
                }
                2 => {
                    // Fresh private elidable value.
                    h[u] |= 1u8 << v;
                    h[v] |= 1u8 << u;
                    let vid = RegionValueId(next_vid);
                    next_vid += 1;
                    let bytes = 16u64 + u64::from(vid.0) * 4;
                    nodes[u].outputs.push(make_port(
                        format!("out_w{}", vid.0),
                        vid,
                        bytes,
                        false,
                        false,
                        false,
                    ));
                    nodes[v].inputs.push(make_port(
                        format!("in_w{}_{}", vid.0, input_counter),
                        vid,
                        bytes,
                        false,
                        false,
                        false,
                    ));
                    input_counter += 1;
                    wires.insert(
                        vid,
                        OracleWire {
                            vid,
                            producer: u,
                            consumers: vec![v],
                            force_materialize: false,
                            byte_size: bytes,
                        },
                    );
                }
                3 => {
                    // Shared bundle of 2 named wires with repeated ports `[v, v]` on each consumer.
                    bad[u] |= 1u8 << v;
                    bad[v] |= 1u8 << u;
                    let vids = *bundle_vids[u].get_or_insert_with(|| {
                        let a = RegionValueId(next_vid);
                        let b = RegionValueId(next_vid + 1);
                        next_vid += 2;
                        for vid in [a, b] {
                            let bytes = 16u64 + u64::from(vid.0) * 4;
                            nodes[u].outputs.push(make_port(
                                format!("out_w{}", vid.0),
                                vid,
                                bytes,
                                true,
                                false,
                                false,
                            ));
                            wires.insert(
                                vid,
                                OracleWire {
                                    vid,
                                    producer: u,
                                    consumers: Vec::new(),
                                    force_materialize: true,
                                    byte_size: bytes,
                                },
                            );
                        }
                        [a, b]
                    });
                    for vid in vids {
                        let bytes = wires[&vid].byte_size;
                        for _ in 0..2 {
                            nodes[v].inputs.push(make_port(
                                format!("in_w{}_{}", vid.0, input_counter),
                                vid,
                                bytes,
                                true,
                                false,
                                false,
                            ));
                            input_counter += 1;
                            wires.get_mut(&vid).unwrap().consumers.push(v);
                        }
                    }
                }
                4 => {
                    // Externally retained value.
                    bad[u] |= 1u8 << v;
                    bad[v] |= 1u8 << u;
                    let vid = RegionValueId(next_vid);
                    next_vid += 1;
                    let bytes = 16u64 + u64::from(vid.0) * 4;
                    nodes[u].outputs.push(make_port(
                        format!("out_w{}", vid.0),
                        vid,
                        bytes,
                        true,
                        false,
                        false,
                    ));
                    nodes[v].inputs.push(make_port(
                        format!("in_w{}_{}", vid.0, input_counter),
                        vid,
                        bytes,
                        true,
                        false,
                        false,
                    ));
                    input_counter += 1;
                    wires.insert(
                        vid,
                        OracleWire {
                            vid,
                            producer: u,
                            consumers: vec![v],
                            force_materialize: true,
                            byte_size: bytes,
                        },
                    );
                }
                _ => unreachable!(),
            }
        }

        // Shared consumers of any wire are horizontal siblings in H.
        for w in wires.values() {
            let distinct: BTreeSet<usize> = w.consumers.iter().copied().collect();
            let list: Vec<usize> = distinct.into_iter().collect();
            for i in 0..list.len() {
                for j in (i + 1)..list.len() {
                    h[list[i]] |= 1u8 << list[j];
                    h[list[j]] |= 1u8 << list[i];
                }
            }
        }

        (
            nodes,
            predecessors,
            deps,
            h,
            bad,
            wires.into_values().collect(),
        )
    }

    fn oracle_signature(path: &[u8], wires: &[OracleWire], emitted: u8) -> PathSig {
        let mut owner = [0u8; N];
        for &g in path {
            for v in 0..N {
                if (g >> v) & 1 != 0 {
                    owner[v] = g;
                }
            }
        }
        let mut cover: Vec<u8> = path.to_vec();
        cover.sort_unstable();
        let mut backings = Vec::new();
        for w in wires {
            let prod_g = owner[w.producer];
            if prod_g == 0 {
                continue;
            }
            let mut readers_in_order = Vec::new();
            for &g in path {
                if g != prod_g && w.consumers.iter().any(|&c| (g >> c) & 1 != 0) {
                    readers_in_order.push(g);
                }
            }
            let first_reader = readers_in_order.first().copied();
            let mut readers_sorted = readers_in_order;
            readers_sorted.sort_unstable();
            let pending: Vec<usize> = w
                .consumers
                .iter()
                .copied()
                .filter(|&c| owner[c] == 0)
                .collect();
            if !readers_sorted.is_empty() || !pending.is_empty() || w.force_materialize {
                backings.push((w.vid.0, prod_g, readers_sorted, first_reader, pending));
            }
        }
        backings.sort();
        (emitted, cover, backings)
    }

    fn synthetic_region_price(nodes: &[StepOperatorNode], info: &LegalRegionInfo) -> RegionPrice {
        let elided: HashSet<RegionValueId> = info.elided_values.iter().copied().collect();
        let mut inputs = Vec::new();
        let mut escaping_outputs = Vec::new();
        for &pos in &info.positions {
            for inp in &nodes[pos].inputs {
                if inp.value_id.is_none_or(|vid| !elided.contains(&vid)) {
                    inputs.push(BoundaryTensorLayout::global_row_major(
                        inp.port_name.clone(),
                        Some(inp.repr),
                        16,
                    ));
                }
            }
            for out in &nodes[pos].outputs {
                if out.value_id.is_none_or(|vid| !elided.contains(&vid)) {
                    escaping_outputs.push(BoundaryTensorLayout::global_row_major(
                        out.port_name.clone(),
                        Some(out.repr),
                        16,
                    ));
                }
            }
        }
        let continuation = ContinuationSignature::global_row_major(
            None,
            16,
            &CandidateEligibility::generic(),
        )
        .with_inputs(inputs)
        .with_escaping_outputs(escaping_outputs);
        let spec = PhysicalCandidateSpec {
            id: format!("r_{:?}", info.positions),
            block_threads: 32,
            subgroup_width: 32,
            estimated_grid: [1, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 16,
            union_tax_extra_regs: 0,
            compute: crate::planner::ComputeDemand::vector_fp32(64.0),
            link_us: 0.0,
            global_bytes: 256,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: crate::planner::EventDemand::Exact(0),
            launch_count: 1,
        };
        RegionPrice {
            name: spec.id.clone(),
            label: "s3_whitebox_region",
            launches: vec![DagLaunchNode {
                id: spec.id.clone(),
                launch: spec,
                residency: None,
            }],
            exchange: None,
            continuation,
            effects: EffectBarrierContract::from_fences(&[], false, false),
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
        }
    }

    #[test]
    fn s3_oracle_5_label_differential_against_structural_extensions_cuts_and_prefix_dag() {
        let mut total_ideals = 0usize;
        let mut total_groups = 0usize;
        let mut total_missing_old = 0usize;
        let mut total_covers = 0usize;
        let mut total_full_signatures = 0usize;
        let mut total_reduced_paths = 0usize;

        for code in 0..(5usize.pow(6)) {
            let mut x = code;
            let mut colors = [0u8; 6];
            for c in &mut colors {
                *c = (x % 5) as u8;
                x /= 5;
            }
            let (nodes, predecessors, deps, h, bad, wires) = build_colored_case(colors);
            let dag = DagIndex::build(&nodes, Some(&predecessors)).unwrap();

            // 1. Independent ideal + legal group specification.
            let ideals: BTreeSet<u8> = (0..=FULL_MASK)
                .filter(|&i| (0..N).all(|v| (i >> v) & 1 == 0 || (deps[v] & !i) == 0))
                .collect();
            let mut differences = BTreeSet::new();
            for &j in &ideals {
                for &i in &ideals {
                    if (i & !j) == 0 && i != j {
                        differences.insert(j ^ i);
                    }
                }
            }
            let oracle_legal: BTreeSet<u8> = differences
                .into_iter()
                .filter(|&g| {
                    connected(g, &h)
                        && (0..N).all(|u| (g >> u) & 1 == 0 || (bad[u] & g) == 0)
                })
                .collect();

            // 2. Compare Rust `structural_extensions` directly against `oracle_legal`.
            let mut rust_infos: Vec<LegalRegionInfo> = Vec::new();
            let mut rust_legal: BTreeSet<u8> = BTreeSet::new();
            for start in 0..N {
                for (positions, res) in
                    structural_extensions(&nodes, &dag, true, start, usize::MAX)
                {
                    if let Ok(info) = res {
                        let mask = mask_of(&positions);
                        assert!(
                            rust_legal.insert(mask),
                            "duplicate structural_extensions group {positions:?} for colors={colors:?}"
                        );
                        rust_infos.push(info);
                    }
                }
            }
            assert_eq!(
                rust_legal, oracle_legal,
                "structural_extensions mismatch for colors={colors:?}"
            );

            let old_ordered: BTreeSet<u8> = oracle_legal
                .iter()
                .copied()
                .filter(|&g| {
                    let members: Vec<usize> = (0..N).filter(|&u| (g >> u) & 1 != 0).collect();
                    members[1..]
                        .iter()
                        .all(|&u| (h[u] & ((1u8 << u) - 1) & g) != 0)
                })
                .collect();
            total_ideals += ideals.len();
            total_groups += rust_legal.len();
            total_missing_old += oracle_legal.difference(&old_ordered).count();

            // 3. Unreduced ideal DP target set of complete cover + publication signatures.
            let mut dp: BTreeMap<u8, Vec<Vec<u8>>> = BTreeMap::new();
            dp.insert(0, vec![Vec::new()]);
            for &i in &ideals {
                let Some(paths) = dp.get(&i).cloned() else {
                    continue;
                };
                for &g in &oracle_legal {
                    if (i & g) != 0 || !ideals.contains(&(i | g)) {
                        continue;
                    }
                    let entry = dp.entry(i | g).or_default();
                    for p in &paths {
                        let mut next = p.clone();
                        next.push(g);
                        entry.push(next);
                    }
                }
            }
            let full_paths = &dp[&FULL_MASK];
            let target_signatures: BTreeSet<PathSig> = full_paths
                .iter()
                .map(|p| oracle_signature(p, &wires, FULL_MASK))
                .collect();
            let distinct_covers: BTreeSet<Vec<u8>> = full_paths
                .iter()
                .map(|p| {
                    let mut c = p.clone();
                    c.sort_unstable();
                    c
                })
                .collect();
            total_covers += distinct_covers.len();
            total_full_signatures += target_signatures.len();

            // 4. Rust `ideals::Cuts::build(..., true)` + `build_prefix_dag` at EVERY ideal!
            let group_slices: Vec<&[usize]> =
                rust_infos.iter().map(|i| i.positions.as_slice()).collect();
            let cuts = Cuts::build(&nodes, &dag, &group_slices, true, true);
            let prices: Vec<RegionPrice> = rust_infos
                .iter()
                .map(|info| synthetic_region_price(&nodes, info))
                .collect();

            let mut outgoing: Vec<Vec<(usize, usize)>> = vec![Vec::new(); cuts.incoming.len()];
            for (dest, incoming_edges) in cuts.incoming.iter().enumerate() {
                for &(src, ridx) in incoming_edges {
                    outgoing[src].push((dest, ridx));
                }
            }

            let mut observed_signatures: BTreeSet<PathSig> = BTreeSet::new();
            let mut path_regions: Vec<SelectedRegionChoice<'_>> = Vec::new();
            let mut path_masks: Vec<u8> = Vec::new();

            #[allow(clippy::too_many_arguments)]
            fn dfs<'a>(
                cut: usize,
                emitted: u8,
                nodes: &[StepOperatorNode],
                dag: &DagIndex<'_>,
                rust_infos: &'a [LegalRegionInfo],
                prices: &[RegionPrice],
                outgoing: &[Vec<(usize, usize)>],
                wires: &[OracleWire],
                path_regions: &mut Vec<SelectedRegionChoice<'a>>,
                path_masks: &mut Vec<u8>,
                observed_signatures: &mut BTreeSet<PathSig>,
                reduced_paths: &mut usize,
            ) {
                if !path_regions.is_empty() {
                    let mut missing_conv = BTreeSet::new();
                    let prefix = build_prefix_dag(
                        "s3".into(),
                        nodes,
                        dag,
                        |id| &prices[id.0],
                        path_regions,
                        &mut missing_conv,
                    )
                    .unwrap()
                    .expect("oracle boundary layouts always match");
                    assert!(missing_conv.is_empty());

                    let sig = oracle_signature(path_masks, wires, emitted);
                    // Verify prefix `materialized_bytes` == sum of oracle non-elided wire bytes.
                    let expected_bytes: u64 = sig
                        .2
                        .iter()
                        .map(|(vid, ..)| wires.iter().find(|w| w.vid.0 == *vid).unwrap().byte_size)
                        .sum();
                    assert_eq!(
                        prefix.materialized_bytes, expected_bytes,
                        "prefix materialized_bytes mismatch at ideal {emitted:#b} path={path_masks:?}"
                    );

                    // Verify live_producers matches pending wires and published state.
                    let mut actual_live: BTreeMap<u32, bool> = BTreeMap::new();
                    for lp in &prefix.live_producers {
                        for &(vid, _, pub_bytes) in &lp.interface.values {
                            actual_live.insert(vid.0, pub_bytes.is_some());
                        }
                    }
                    let expected_live: BTreeMap<u32, bool> = sig
                        .2
                        .iter()
                        .filter(|(_, _, _, _, pending)| !pending.is_empty())
                        .map(|&(vid, _, _, first_reader, _)| (vid, first_reader.is_some()))
                        .collect();
                    assert_eq!(
                        actual_live, expected_live,
                        "live_producers publication state mismatch at ideal {emitted:#b}"
                    );

                    // Verify per-edge read + first-reader write + prerequisite bytes in `prefix.dag.edges`.
                    let mut expected_edges: BTreeMap<(usize, usize), (u64, u64)> = BTreeMap::new();
                    for (prod_idx, &prod_g) in path_masks.iter().enumerate() {
                        for (cons_idx, &cons_g) in path_masks.iter().enumerate() {
                            if prod_idx == cons_idx {
                                continue;
                            }
                            let has_dep = (0..N).any(|c| {
                                (cons_g >> c) & 1 != 0
                                    && dag.deps[c].iter().any(|&p| (prod_g >> p) & 1 != 0)
                            });
                            if !has_dep {
                                continue;
                            }
                            let mut traffic = 0u64;
                            let mut prereq = 0u64;
                            for &(vid, p_g, ref readers, first_reader, _) in &sig.2 {
                                if p_g == prod_g && readers.contains(&cons_g) {
                                    let b = wires.iter().find(|w| w.vid.0 == vid).unwrap().byte_size;
                                    traffic += b;
                                    if first_reader == Some(cons_g) {
                                        traffic += b;
                                    } else {
                                        prereq += b;
                                    }
                                }
                            }
                            expected_edges.insert((prod_idx, cons_idx), (traffic, prereq));
                        }
                    }
                    let actual_edges: BTreeMap<(usize, usize), (u64, u64)> = prefix
                        .dag
                        .edges
                        .iter()
                        .map(|e| ((e.from, e.to), (e.traffic.global, e.prerequisite.global)))
                        .collect();
                    assert_eq!(
                        actual_edges, expected_edges,
                        "prefix DAG edge traffic/prerequisite mismatch at ideal {emitted:#b}"
                    );

                    if cut == N {
                        // Terminal backing bytes must equal prefix materialized_bytes.
                        let all_elided: HashSet<RegionValueId> = path_regions
                            .iter()
                            .flat_map(|r| r.info.elided_values.iter().copied())
                            .collect();
                        let terminal_bytes: u64 = dag
                            .backings(|id| all_elided.contains(&id))
                            .map(|(_, w)| w.producer_port.byte_size)
                            .sum();
                        assert_eq!(prefix.materialized_bytes, terminal_bytes);
                        observed_signatures.insert(sig);
                        *reduced_paths += 1;
                        return;
                    }
                }
                for &(next_cut, ridx) in &outgoing[cut] {
                    let info = &rust_infos[ridx];
                    let g = mask_of(&info.positions);
                    path_regions.push(SelectedRegionChoice {
                        info,
                        alternative_id: AlternativeId(ridx),
                    });
                    path_masks.push(g);
                    dfs(
                        next_cut,
                        emitted | g,
                        nodes,
                        dag,
                        rust_infos,
                        prices,
                        outgoing,
                        wires,
                        path_regions,
                        path_masks,
                        observed_signatures,
                        reduced_paths,
                    );
                    path_masks.pop();
                    path_regions.pop();
                }
            }

            dfs(
                0,
                0,
                &nodes,
                &dag,
                &rust_infos,
                &prices,
                &outgoing,
                &wires,
                &mut path_regions,
                &mut path_masks,
                &mut observed_signatures,
                &mut total_reduced_paths,
            );
            assert_eq!(
                observed_signatures, target_signatures,
                "Cuts::build(publication_order_matters=true) missed signature for colors={colors:?}"
            );
        }

        assert_eq!(total_ideals, 90_400);
        assert_eq!(total_groups, 76_181);
        assert_eq!(total_missing_old, 329);
        assert_eq!(total_covers, 30_164);
        assert_eq!(total_full_signatures, 30_638);
        assert_eq!(total_reduced_paths, 32_300);
    }

    #[test]
    fn s3_readerless_output_prefix_and_terminal_backings_agree() {
        for (escape, hidden, state) in [
            (false, false, false),
            (false, true, false),
            (false, false, true),
            (true, false, false),
        ] {
            let vid = RegionValueId(0);
            let nodes = vec![StepOperatorNode {
                node_idx: 0,
                entry_name: "producer".into(),
                bindings_signature: "s3_readerless".into(),
                regime: RegionDispatchRegime::General,
                parallel_domain: ParallelDomainSummary::default(),
                barrier_flags: OpBarrierFlags::default(),
                resource_estimate: EntryResourceEstimate::default(),
                shared_input_key: None,
                inputs: Vec::new(),
                outputs: vec![make_port("out_0".into(), vid, 17, escape, hidden, state)],
            }];
            let dag = DagIndex::build(&nodes, Some(&[Vec::new()])).unwrap();
            let info = check_legal_region_from_effects(&nodes, &dag, &[0]).unwrap();
            let price = synthetic_region_price(&nodes, &info);
            let mut missing = BTreeSet::new();
            let prefix = build_prefix_dag(
                "readerless".into(),
                &nodes,
                &dag,
                |_| &price,
                &[SelectedRegionChoice {
                    info: &info,
                    alternative_id: AlternativeId(0),
                }],
                &mut missing,
            )
            .unwrap()
            .unwrap();
            let terminal_bytes: u64 = dag.backings(|_| false).map(|(_, w)| w.producer_port.byte_size).sum();
            assert_eq!(prefix.materialized_bytes, 17);
            assert_eq!(terminal_bytes, 17);
            assert_eq!(prefix.materialized_bytes, terminal_bytes);
            assert!(prefix.live_producers.is_empty());
        }
    }
}
