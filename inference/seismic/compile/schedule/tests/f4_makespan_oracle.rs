//! Exhaustive multi-queue event-schedule oracle for Claim F4:
//! - Reverse-topological `min_tail_us` + `O(n log n + |H|·|T|)` / `O(n)`-space
//!   2D `(head, tail)` Jackson cut sweep (`jackson_wall_bound`, `evaluate_head_tail_bound`)
//! - Soundness (`bound <= exact_makespan`) across 2-queue & 3-queue, 2-stage &
//!   3-stage DAGs (including re-entrant shared-port and delayed-edge topologies)
//! - Tightness on forward & reversed head-tail counterexamples (`[1,3]/[2,1]`,
//!   `[3,1]/[1,2]` giving `5` vs `4` head-only, and 3-stage `[2,3,2]/[2,3,2]`
//!   giving `10` vs `9` head-only / tail-only)
//! - Mandatory `(x, y, z)` prefix-dominance negative control proving identical
//!   totals + identical release grids + identical publication times do NOT
//!   imply dominance under subset suffix attachment
//! - Soundness and monotonicity of `PrefixServiceProfile::prefix_covered_by`
//! - Retention of `MissingServiceRates` on all bound-only APIs.

use std::collections::VecDeque;
use std::num::NonZeroU32;

use seismic_lang::types::DType;
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    OnChipHierarchySpec, PhysicalIdentity, PhysicalService, ReportedResidency, SampledRate,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::planner::makespan::{
    compute_head_tail_schedule, compute_min_tail_us, compute_min_tail_us_in_topo,
    evaluate_head_tail_bound, head_tail_jackson_bound, jackson_wall_bound, HeadTailEvent,
    JacksonPrefixState, PrefixServiceEvent, PrefixServiceProfile,
};
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path, BarrierEmission, CandidateEligibility, DagLaunchNode,
    DagMaterializationEdge, DagPlanCandidate, DeviceServiceLoad, EventDemand, FormedKernelResources,
    MissingServiceRates, PhysicalCandidateSpec, WorkgroupTraffic,
};
use seismic_schedule::planning::partition::{
    search_optimal_partition_plan, GlobalSearchConfig, OpBarrierFlags, RegionAlternative,
    StepOpPortDesc, StepOperatorNode, WireGeometry,
};
use seismic_schedule::planning::providers::{
    ContinuationSignature, ContractMapPayload, EffectBarrierContract, ExecutableAlternative,
    ExecutionPhaseSpec, FrontierAlternative, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, RegionValueId,
};
use seismic_schedule::scratch::LaunchLocalSmemLayout;

fn queue_load(queue: usize, ticks: usize) -> DeviceServiceLoad {
    let us = ticks as f64;
    match queue {
        0 => DeviceServiceLoad {
            vector_fp32_us: us,
            ..Default::default()
        },
        1 => DeviceServiceLoad {
            dram_us: us,
            ..Default::default()
        },
        2 => DeviceServiceLoad {
            l2_us: us,
            ..Default::default()
        },
        _ => panic!("oracle supports queues 0..3, got {queue}"),
    }
}

fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut current = items.to_vec();
    fn heap(k: usize, arr: &mut [usize], out: &mut Vec<Vec<usize>>) {
        if k <= 1 {
            out.push(arr.to_vec());
            return;
        }
        heap(k - 1, arr, out);
        for i in 0..k - 1 {
            if k % 2 == 0 {
                arr.swap(i, k - 1);
            } else {
                arr.swap(0, k - 1);
            }
            heap(k - 1, arr, out);
        }
    }
    heap(current.len(), &mut current, &mut out);
    out
}

/// Exact non-preemptive makespan for an arbitrary DAG on exclusive single-server
/// queues by enumerating every acyclic total order on each queue and taking the
/// minimum longest path (left-shifted active schedule).
fn exact_queue_order_makespan(
    durations: &[usize],
    queues: &[usize],
    dag_edges: &[(usize, usize, usize)],
) -> usize {
    let n = durations.len();
    assert_eq!(queues.len(), n);
    let num_queues = queues.iter().copied().max().map_or(0, |q| q + 1);
    let mut by_queue = vec![Vec::new(); num_queues];
    for (u, &q) in queues.iter().enumerate() {
        by_queue[q].push(u);
    }
    let queue_perms: Vec<Vec<Vec<usize>>> =
        by_queue.iter().map(|tasks| permutations(tasks)).collect();

    let mut best = usize::MAX;
    let mut chosen: Vec<&[usize]> = Vec::with_capacity(num_queues);

    fn dfs<'a>(
        q: usize,
        queue_perms: &'a [Vec<Vec<usize>>],
        chosen: &mut Vec<&'a [usize]>,
        durations: &[usize],
        dag_edges: &[(usize, usize, usize)],
        best: &mut usize,
    ) {
        if q == queue_perms.len() {
            let n = durations.len();
            let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
            let mut indeg = vec![0usize; n];
            for &(u, v, delay) in dag_edges {
                adj[u].push((v, delay));
                indeg[v] += 1;
            }
            for perm in chosen.iter() {
                for pair in perm.windows(2) {
                    adj[pair[0]].push((pair[1], 0));
                    indeg[pair[1]] += 1;
                }
            }
            let mut ready: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
            let mut start = vec![0usize; n];
            let mut visited = 0usize;
            let mut makespan = 0usize;
            while let Some(u) = ready.pop_front() {
                visited += 1;
                let finish = start[u] + durations[u];
                makespan = makespan.max(finish);
                for &(v, delay) in &adj[u] {
                    start[v] = start[v].max(finish + delay);
                    indeg[v] -= 1;
                    if indeg[v] == 0 {
                        ready.push_back(v);
                    }
                }
            }
            if visited == n {
                *best = (*best).min(makespan);
            }
            return;
        }
        for perm in &queue_perms[q] {
            chosen.push(perm.as_slice());
            dfs(q + 1, queue_perms, chosen, durations, dag_edges, best);
            chosen.pop();
        }
    }

    dfs(0, &queue_perms, &mut chosen, durations, dag_edges, &mut best);
    assert_ne!(best, usize::MAX, "input DAG must be acyclic");
    best
}

/// Independent brute-force integral start-vector oracle for 2-job × 2-stage
/// flow shops (`0 -> 1` and `2 -> 3`, queues `[0, 1, 0, 1]`), matching
/// `physics_closure.py::event_oracle`.
fn exhaustive_two_queue_two_stage_starts([a, b, c, d]: [usize; 4]) -> usize {
    let mut best = a + b + c + d;
    for s0 in 0..=best - a {
        for s1 in s0 + a..=best.saturating_sub(b) {
            for s2 in 0..=best - c {
                if s0 < s2 + c && s2 < s0 + a {
                    continue;
                }
                for s3 in s2 + c..=best.saturating_sub(d) {
                    if s1 < s3 + d && s3 < s1 + b {
                        continue;
                    }
                    best = best.min((s1 + b).max(s3 + d));
                }
            }
        }
    }
    best
}

fn build_flow_shop_dag(
    jobs: &[&[usize]],
    stage_queues: &[usize],
) -> (
    Vec<Vec<(usize, f64)>>,
    Vec<f64>,
    Vec<DeviceServiceLoad>,
    Vec<usize>,
    Vec<usize>,
    Vec<(usize, usize, usize)>,
) {
    let stages = stage_queues.len();
    let n = jobs.len() * stages;
    let mut adj = vec![Vec::new(); n];
    let mut durations_f = Vec::with_capacity(n);
    let mut durations_u = Vec::with_capacity(n);
    let mut loads = Vec::with_capacity(n);
    let mut queues = Vec::with_capacity(n);
    let mut edges = Vec::new();

    for (j, job) in jobs.iter().enumerate() {
        assert_eq!(job.len(), stages);
        for (s, &ticks) in job.iter().enumerate() {
            let u = j * stages + s;
            let q = stage_queues[s];
            durations_f.push(ticks as f64);
            durations_u.push(ticks);
            loads.push(queue_load(q, ticks));
            queues.push(q);
            if s + 1 < stages {
                adj[u].push((u + 1, 0.0));
                edges.push((u, u + 1, 0));
            }
        }
    }
    (adj, durations_f, loads, durations_u, queues, edges)
}

#[test]
fn two_queue_two_stage_exhaustive_oracle_soundness_and_counterexamples() {
    // All 3^4 = 81 two-job × two-stage instances with durations in {1, 2, 3}.
    for ordinal in 0..81usize {
        let ticks: [usize; 4] =
            std::array::from_fn(|i| 1 + (ordinal / 3usize.pow(i as u32)) % 3);
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&ticks[0..2], &ticks[2..4]], &[0, 1]);

        let exact_starts = exhaustive_two_queue_two_stage_starts(ticks);
        let exact_orders = exact_queue_order_makespan(&durations_u, &queues, &edges);
        assert_eq!(exact_starts, exact_orders, "oracle mismatch on {ticks:?}");

        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert!(bound.missing().is_empty());
        assert!(
            bound.effective_wall_us() <= exact_orders as f64,
            "unsound bound {} > exact {} on {ticks:?}",
            bound.effective_wall_us(),
            exact_orders
        );
        assert!(
            bound.effective_wall_us() >= bound.head_only_wall_us(),
            "head-tail bound {} fell below head-only {} on {ticks:?}",
            bound.effective_wall_us(),
            bound.head_only_wall_us()
        );

        // Forward counterexample: [1, 3] / [2, 1] -> exact 5, span 4, load 4.
        if ticks == [1, 3, 2, 1] {
            assert_eq!(bound.timing.critical_path_us, 4.0);
            assert_eq!(bound.total_load.bottleneck_us(), 4.0);
            assert_eq!(bound.head_only_wall_us(), 5.0);
            assert_eq!(bound.effective_wall_us(), 5.0);
            assert_eq!(exact_orders, 5);
        }

        // Reversed counterexample: [3, 1] / [1, 2] -> exact 5, head-only 4, head-tail 5.
        if ticks == [3, 1, 1, 2] {
            assert_eq!(bound.timing.critical_path_us, 4.0);
            assert_eq!(bound.total_load.bottleneck_us(), 4.0);
            assert_eq!(bound.head_only_wall_us(), 4.0);
            assert_eq!(bound.effective_wall_us(), 5.0);
            assert_eq!(exact_orders, 5);
        }
    }

    // All 2^6 = 64 three-job × two-stage instances on 2 queues.
    for mask in 0..64usize {
        let ticks: [usize; 6] = std::array::from_fn(|i| 1 + ((mask >> i) & 1));
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&ticks[0..2], &ticks[2..4], &ticks[4..6]], &[0, 1]);
        let exact = exact_queue_order_makespan(&durations_u, &queues, &edges);
        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert!(
            bound.effective_wall_us() <= exact as f64,
            "unsound 3-job 2-queue bound {} > exact {} on {ticks:?}",
            bound.effective_wall_us(),
            exact
        );
        assert!(bound.effective_wall_us() >= bound.head_only_wall_us());
    }
}

#[test]
fn three_queue_three_stage_exhaustive_oracle_and_joint_head_tail_tightness() {
    // Exhaustive 2-job × 3-stage on 3 queues (all 2^6 = 64 binary instances).
    for mask in 0..64usize {
        let ticks: [usize; 6] = std::array::from_fn(|i| 1 + ((mask >> i) & 1));
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&ticks[0..3], &ticks[3..6]], &[0, 1, 2]);
        let exact = exact_queue_order_makespan(&durations_u, &queues, &edges);
        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert!(
            bound.effective_wall_us() <= exact as f64,
            "unsound 3-queue 3-stage bound {} > exact {} on {ticks:?}",
            bound.effective_wall_us(),
            exact
        );
        assert!(bound.effective_wall_us() >= bound.head_only_wall_us());
    }

    // Joint (head, tail) witness: [2, 3, 2] / [2, 3, 2].
    // Span = 7, total Q1 = 6, head-only = 9, tail-only = 9,
    // joint (h=2, t=2) cut on Q1 = 2 + 6 + 2 = 10 == exact makespan.
    {
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&[2, 3, 2], &[2, 3, 2]], &[0, 1, 2]);
        let exact = exact_queue_order_makespan(&durations_u, &queues, &edges);
        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert_eq!(exact, 10);
        assert_eq!(bound.timing.critical_path_us, 7.0);
        assert_eq!(bound.total_load.bottleneck_us(), 6.0);
        assert_eq!(bound.head_only_wall_us(), 9.0);
        assert_eq!(bound.effective_wall_us(), 10.0);
        assert_eq!(bound.timing.earliest_start_us, vec![0.0, 2.0, 5.0, 0.0, 2.0, 5.0]);
        assert_eq!(bound.timing.min_tail_us, vec![5.0, 2.0, 0.0, 5.0, 2.0, 0.0]);
    }

    // Forward & reversed asymmetric 3-stage witnesses:
    // Forward [1, 3, 2] / [2, 2, 1] -> exact 7, head-only 7, head-tail 7.
    // Reversed [2, 3, 1] / [1, 2, 2] -> exact 7, head-only 6, head-tail 7!
    {
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&[1, 3, 2], &[2, 2, 1]], &[0, 1, 2]);
        let exact = exact_queue_order_makespan(&durations_u, &queues, &edges);
        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert_eq!(exact, 7);
        assert_eq!(bound.head_only_wall_us(), 7.0);
        assert_eq!(bound.effective_wall_us(), 7.0);
    }
    {
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&[2, 3, 1], &[1, 2, 2]], &[0, 1, 2]);
        let exact = exact_queue_order_makespan(&durations_u, &queues, &edges);
        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert_eq!(exact, 7);
        assert_eq!(bound.head_only_wall_us(), 6.0);
        assert_eq!(bound.effective_wall_us(), 7.0);
    }

    // Re-entrant 2-queue 3-stage flow (Q0 -> Q1 -> Q0, shared port revisited):
    // Exhaustive over all 2^6 = 64 binary instances.
    for mask in 0..64usize {
        let ticks: [usize; 6] = std::array::from_fn(|i| 1 + ((mask >> i) & 1));
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&ticks[0..3], &ticks[3..6]], &[0, 1, 0]);
        let exact = exact_queue_order_makespan(&durations_u, &queues, &edges);
        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert!(
            bound.effective_wall_us() <= exact as f64,
            "unsound re-entrant 2-queue 3-stage bound {} > exact {} on {ticks:?}",
            bound.effective_wall_us(),
            exact
        );
    }

    // 3-job × 3-stage on 3 queues across diverse profiles.
    let three_job_cases: [[[usize; 3]; 3]; 6] = [
        [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        [[1, 3, 1], [1, 3, 1], [1, 3, 1]],
        [[3, 1, 1], [1, 2, 1], [1, 1, 3]],
        [[1, 2, 3], [2, 3, 1], [3, 1, 2]],
        [[2, 1, 2], [1, 3, 2], [2, 2, 1]],
        [[3, 2, 1], [2, 1, 2], [1, 2, 3]],
    ];
    for case in three_job_cases {
        let (adj, durations_f, loads, durations_u, queues, edges) =
            build_flow_shop_dag(&[&case[0], &case[1], &case[2]], &[0, 1, 2]);
        let exact = exact_queue_order_makespan(&durations_u, &queues, &edges);
        let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
        assert!(
            bound.effective_wall_us() <= exact as f64,
            "unsound 3-job 3-queue bound {} > exact {} on {case:?}",
            bound.effective_wall_us(),
            exact
        );
        assert!(bound.effective_wall_us() >= bound.head_only_wall_us());
    }
}

#[test]
fn empty_cut_soundness_delays_missing_flags_and_long_chain() {
    // Empty-cut trap:
    // Chain 0: node 0 (Q0=10) -> node 1 (Q1=1)  [node 1 has r=10, q=0]
    // Chain 1: node 2 (Q1=1)  -> node 3 (Q2=10) [node 2 has r=0,  q=10]
    // J(10, 10) is empty; must NOT report 10 + 0 + 10 = 20! Exact makespan = 11.
    let adj = vec![vec![(1, 0.0)], vec![], vec![(3, 0.0)], vec![]];
    let durations_u = [10, 1, 1, 10];
    let durations_f: Vec<f64> = durations_u.iter().map(|&d| d as f64).collect();
    let queues = [0, 1, 1, 2];
    let loads: Vec<DeviceServiceLoad> = queues
        .iter()
        .zip(durations_u)
        .map(|(&q, d)| queue_load(q, d))
        .collect();
    let exact = exact_queue_order_makespan(&durations_u, &queues, &[(0, 1, 0), (2, 3, 0)]);
    assert_eq!(exact, 11);
    let bound = evaluate_head_tail_bound(&adj, &durations_f, &loads).unwrap();
    assert_eq!(bound.effective_wall_us(), 11.0);

    // Diamond DAG with explicit inter-node edge delays:
    // 0 (Q0=2) --(+1)--> 1 (Q1=3) --(+2)--> 3 (Q2=2)
    // 0 (Q0=2) --(+0)--> 2 (Q1=4) --(+1)--> 3 (Q2=2)
    let diamond_adj = vec![
        vec![(1, 1.0), (2, 0.0)],
        vec![(3, 2.0)],
        vec![(3, 1.0)],
        vec![],
    ];
    let diamond_d_u = [2, 3, 4, 2];
    let diamond_d_f: Vec<f64> = diamond_d_u.iter().map(|&d| d as f64).collect();
    let diamond_q = [0, 1, 1, 2];
    let diamond_loads: Vec<DeviceServiceLoad> = diamond_q
        .iter()
        .zip(diamond_d_u)
        .map(|(&q, d)| queue_load(q, d))
        .collect();
    let diamond_edges = [(0, 1, 1), (0, 2, 0), (1, 3, 2), (2, 3, 1)];
    let exact_diamond = exact_queue_order_makespan(&diamond_d_u, &diamond_q, &diamond_edges);
    let bound_diamond =
        evaluate_head_tail_bound(&diamond_adj, &diamond_d_f, &diamond_loads).unwrap();
    assert!(bound_diamond.effective_wall_us() <= exact_diamond as f64);
    // Node 1 has r=3, q=4; node 2 has r=2, q=3 -> cut (h=2, t=3) on Q1: 2 + (3+4) + 3 = 12.
    // Non-preemptive optimum is 13 (preemptive Jackson optimum is 12), confirming soundness.
    assert_eq!(bound_diamond.timing.min_tail_us, vec![8.0, 4.0, 3.0, 0.0]);
    assert_eq!(bound_diamond.effective_wall_us(), 12.0);
    assert_eq!(exact_diamond, 13);

    // Cross-check standalone APIs.
    let timing = compute_head_tail_schedule(&diamond_adj, &diamond_d_f).unwrap();
    assert_eq!(
        compute_min_tail_us(&diamond_adj, &diamond_d_f).unwrap(),
        timing.min_tail_us
    );
    assert_eq!(
        compute_min_tail_us_in_topo(&timing.topo_order, &diamond_adj, &diamond_d_f),
        timing.min_tail_us
    );
    let wall_only = head_tail_jackson_bound(&diamond_adj, &diamond_d_f, &diamond_loads).unwrap();
    assert_eq!(wall_only, bound_diamond.wall);
    assert_eq!(wall_only.complete_wall_us(), Ok(12.0));

    // Bound-only APIs MUST retain `missing` flags even on zero-priced nodes.
    let mut partial_loads = diamond_loads.clone();
    partial_loads[2] = DeviceServiceLoad {
        missing: MissingServiceRates::DRAM,
        ..Default::default()
    };
    let partial_wall = head_tail_jackson_bound(&diamond_adj, &diamond_d_f, &partial_loads).unwrap();
    assert_eq!(partial_wall.missing, MissingServiceRates::DRAM);
    assert_eq!(partial_wall.complete_wall_us(), Err(MissingServiceRates::DRAM));

    let direct_wall = jackson_wall_bound(
        5.0,
        DeviceServiceLoad::default(),
        &[HeadTailEvent {
            head_us: 1.0,
            tail_us: 1.0,
            load: DeviceServiceLoad {
                missing: MissingServiceRates::L2,
                ..Default::default()
            },
        }],
    );
    assert_eq!(direct_wall.missing, MissingServiceRates::L2);
    assert_eq!(direct_wall.complete_wall_us(), Err(MissingServiceRates::L2));

    // Cycle detection rejects invalid graphs.
    let cyclic = vec![vec![(1, 0.0)], vec![(0, 0.0)]];
    assert!(compute_min_tail_us(&cyclic, &[1.0, 1.0]).is_err());

    // Long 200-node chain exercises O(n) space / O(n^2) sweep without any dense n x n grid.
    let chain_n = 200usize;
    let chain_adj: Vec<Vec<(usize, f64)>> = (0..chain_n)
        .map(|i| if i + 1 < chain_n { vec![(i + 1, 0.0)] } else { vec![] })
        .collect();
    let chain_d = vec![1.0; chain_n];
    let chain_loads: Vec<DeviceServiceLoad> = (0..chain_n)
        .map(|i| queue_load(i % 3, 1))
        .collect();
    let chain_bound = head_tail_jackson_bound(&chain_adj, &chain_d, &chain_loads).unwrap();
    assert_eq!(chain_bound.complete_wall_us(), Ok(chain_n as f64));
}

#[test]
fn xyz_prefix_dominance_negative_control() {
    // Mandatory counterexample:
    // Independent unit-duration nodes x (0), y (1), z (2) at head = tail = 0.
    // Prefix A: X on {x, z}, Y on {y}.
    // Prefix B: X on {y, z}, Y on {x}.
    // Both have identical totals (2X + 1Y), identical release profiles, identical
    // prefix span (1), and identical publication times ([1, 1, 1]).
    let empty_adj = vec![vec![], vec![], vec![]];
    let unit_d = [1.0, 1.0, 1.0];
    let live_outputs = [0, 1, 2];

    let loads_a = [queue_load(0, 1), queue_load(1, 1), queue_load(0, 1)];
    let loads_b = [queue_load(1, 1), queue_load(0, 1), queue_load(0, 1)];

    let pref_a =
        PrefixServiceProfile::from_dag(&empty_adj, &unit_d, &loads_a, &live_outputs).unwrap();
    let pref_b =
        PrefixServiceProfile::from_dag(&empty_adj, &unit_d, &loads_b, &live_outputs).unwrap();

    assert_eq!(pref_a.total_load(), pref_b.total_load());
    assert_eq!(pref_a.prefix_span_us(), pref_b.prefix_span_us());
    assert_eq!(pref_a.live_ready_us(), pref_b.live_ready_us());

    // Neither prefix dominates the other!
    assert!(!pref_a.prefix_covered_by(&pref_b));
    assert!(!pref_b.prefix_covered_by(&pref_a));

    // Append a 10-unit Z (queue 2) successor `w` depending on `{x, z}`:
    // Both have span 11, but A requires 2X + 10 = 12 while B requires 1X + 10 = 11!
    let suffix_xz_event = HeadTailEvent {
        head_us: 1.0,
        tail_us: 0.0,
        load: queue_load(2, 10),
    };
    let a_xz = pref_a
        .evaluate_with_suffix(&[10.0, 0.0, 10.0], &[suffix_xz_event])
        .unwrap();
    let b_xz = pref_b
        .evaluate_with_suffix(&[10.0, 0.0, 10.0], &[suffix_xz_event])
        .unwrap();
    assert_eq!(a_xz.complete_wall_us(), Ok(12.0));
    assert_eq!(b_xz.complete_wall_us(), Ok(11.0));

    // Cross-check against full-DAG evaluator + exact event-schedule oracle.
    let full_adj_xz = vec![vec![(3, 0.0)], vec![], vec![(3, 0.0)], vec![]];
    let full_d_f = [1.0, 1.0, 1.0, 10.0];
    let full_d_u = [1, 1, 1, 10];
    let full_edges_xz = [(0, 3, 0), (2, 3, 0)];
    let full_loads_a = [
        queue_load(0, 1),
        queue_load(1, 1),
        queue_load(0, 1),
        queue_load(2, 10),
    ];
    let full_loads_b = [
        queue_load(1, 1),
        queue_load(0, 1),
        queue_load(0, 1),
        queue_load(2, 10),
    ];
    assert_eq!(
        exact_queue_order_makespan(&full_d_u, &[0, 1, 0, 2], &full_edges_xz),
        12
    );
    assert_eq!(
        exact_queue_order_makespan(&full_d_u, &[1, 0, 0, 2], &full_edges_xz),
        11
    );
    assert_eq!(
        head_tail_jackson_bound(&full_adj_xz, &full_d_f, &full_loads_a)
            .unwrap()
            .complete_wall_us(),
        Ok(12.0)
    );
    assert_eq!(
        head_tail_jackson_bound(&full_adj_xz, &full_d_f, &full_loads_b)
            .unwrap()
            .complete_wall_us(),
        Ok(11.0)
    );

    // Symmetric reversal: successor depending on `{y, z}` makes A win (11 < 12)!
    let a_yz = pref_a
        .evaluate_with_suffix(&[0.0, 10.0, 10.0], &[suffix_xz_event])
        .unwrap();
    let b_yz = pref_b
        .evaluate_with_suffix(&[0.0, 10.0, 10.0], &[suffix_xz_event])
        .unwrap();
    assert_eq!(a_yz.complete_wall_us(), Ok(11.0));
    assert_eq!(b_yz.complete_wall_us(), Ok(12.0));
}

#[test]
fn prefix_dominance_monotonicity_forward_and_reversed() {
    let dram = |us: f64| DeviceServiceLoad {
        dram_us: us,
        ..Default::default()
    };

    // Single-live-output prefix helper (models 3-stage head->bottleneck->tail prefixes).
    let single_output_profile = |events: &[(f64, f64, f64)]| -> PrefixServiceProfile {
        let mut span = 0.0_f64;
        let evs = events
            .iter()
            .map(|&(h, d, w)| {
                span = span.max(h + d);
                PrefixServiceEvent {
                    head_us: h,
                    internal_tail_us: d,
                    live_distances_us: vec![Some(d)],
                    load: dram(w),
                }
            })
            .collect();
        PrefixServiceProfile::from_events(span, vec![span], evs).unwrap()
    };

    // 1. Forward 1D dominance: early release (h=1, d=0) is covered by late (h=3, d=0).
    let early_fwd = single_output_profile(&[(1.0, 0.0, 2.0)]);
    let late_fwd = single_output_profile(&[(3.0, 0.0, 2.0)]);
    assert!(early_fwd.prefix_covered_by(&late_fwd));
    assert!(!late_fwd.prefix_covered_by(&early_fwd));

    // 2. Reversed 1D (tail) dominance: small tail (h=0, d=1) is covered by large (h=0, d=3).
    let early_tail = single_output_profile(&[(0.0, 1.0, 2.0)]);
    let late_tail = single_output_profile(&[(0.0, 3.0, 2.0)]);
    assert!(early_tail.prefix_covered_by(&late_tail));
    assert!(!late_tail.prefix_covered_by(&early_tail));

    // 3. 2D 3-stage head->bottleneck->tail dominance & incomparability:
    //    A=(1,1), B=(2,2), C=(2,1), D=(1,2) with equal dram=2 and equal span=4.
    let make_fixed_span = |h: f64, d: f64, w: f64| {
        PrefixServiceProfile::from_events(
            4.0,
            vec![4.0],
            vec![PrefixServiceEvent {
                head_us: h,
                internal_tail_us: d,
                live_distances_us: vec![Some(d)],
                load: dram(w),
            }],
        )
        .unwrap()
    };
    let a = make_fixed_span(1.0, 1.0, 2.0);
    let b = make_fixed_span(2.0, 2.0, 2.0);
    let c = make_fixed_span(2.0, 1.0, 2.0);
    let d = make_fixed_span(1.0, 2.0, 2.0);
    assert!(a.prefix_covered_by(&b));
    assert!(a.prefix_covered_by(&c));
    assert!(a.prefix_covered_by(&d));
    assert!(c.prefix_covered_by(&b));
    assert!(d.prefix_covered_by(&b));
    assert!(!b.prefix_covered_by(&c));
    assert!(!b.prefix_covered_by(&d));
    // C and D are mutually incomparable.
    assert!(!c.prefix_covered_by(&d));
    assert!(!d.prefix_covered_by(&c));

    // Separating continuation 1: (r=2, q=1, dram=4) with tau=0 makes D win (8 < 9).
    let s1 = HeadTailEvent {
        head_us: 2.0,
        tail_us: 1.0,
        load: dram(4.0),
    };
    assert_eq!(c.evaluate_with_suffix(&[0.0], &[s1]).unwrap().complete_wall_us(), Ok(9.0));
    assert_eq!(d.evaluate_with_suffix(&[0.0], &[s1]).unwrap().complete_wall_us(), Ok(8.0));

    // Separating continuation 2: (r=1, q=2, dram=4) with tau=0 makes C win (8 < 9).
    let s2 = HeadTailEvent {
        head_us: 1.0,
        tail_us: 2.0,
        load: dram(4.0),
    };
    assert_eq!(c.evaluate_with_suffix(&[0.0], &[s2]).unwrap().complete_wall_us(), Ok(8.0));
    assert_eq!(d.evaluate_with_suffix(&[0.0], &[s2]).unwrap().complete_wall_us(), Ok(9.0));

    // 4. `serialize_workgroup` and `missing` flags are never dropped during dominance.
    let ser = PrefixServiceProfile::from_events(
        2.0,
        vec![2.0],
        vec![PrefixServiceEvent {
            head_us: 1.0,
            internal_tail_us: 1.0,
            live_distances_us: vec![Some(1.0)],
            load: DeviceServiceLoad {
                smem_us: 2.0,
                dram_us: 2.0,
                serialize_workgroup: true,
                ..Default::default()
            },
        }],
    )
    .unwrap();
    let non_ser = PrefixServiceProfile::from_events(
        2.0,
        vec![2.0],
        vec![PrefixServiceEvent {
            head_us: 1.0,
            internal_tail_us: 1.0,
            live_distances_us: vec![Some(1.0)],
            load: DeviceServiceLoad {
                smem_us: 2.0,
                dram_us: 2.0,
                serialize_workgroup: false,
                ..Default::default()
            },
        }],
    )
    .unwrap();
    assert!(!ser.prefix_covered_by(&non_ser));
    assert!(non_ser.prefix_covered_by(&ser));

    // 5. Systematic monotonicity sweep across multi-event 2-output prefixes:
    //    Whenever `A.prefix_covered_by(&B)` holds, EVERY suffix tail vector
    //    `(tau_0, tau_1)` and EVERY suffix event preserves `wall(A + S) <= wall(B + S)`.
    let two_out_profiles: Vec<PrefixServiceProfile> = vec![
        PrefixServiceProfile::from_events(
            3.0,
            vec![2.0, 2.0],
            vec![
                PrefixServiceEvent {
                    head_us: 0.0,
                    internal_tail_us: 1.0,
                    live_distances_us: vec![Some(1.0), None],
                    load: dram(1.0),
                },
                PrefixServiceEvent {
                    head_us: 1.0,
                    internal_tail_us: 0.0,
                    live_distances_us: vec![None, Some(0.0)],
                    load: dram(2.0),
                },
            ],
        )
        .unwrap(),
        PrefixServiceProfile::from_events(
            4.0,
            vec![3.0, 3.0],
            vec![
                PrefixServiceEvent {
                    head_us: 1.0,
                    internal_tail_us: 2.0,
                    live_distances_us: vec![Some(2.0), None],
                    load: dram(1.0),
                },
                PrefixServiceEvent {
                    head_us: 2.0,
                    internal_tail_us: 1.0,
                    live_distances_us: vec![None, Some(1.0)],
                    load: dram(2.0),
                },
            ],
        )
        .unwrap(),
        PrefixServiceProfile::from_events(
            4.0,
            vec![3.0, 2.0],
            vec![
                PrefixServiceEvent {
                    head_us: 0.0,
                    internal_tail_us: 1.0,
                    live_distances_us: vec![Some(1.0), None],
                    load: dram(2.0),
                },
                PrefixServiceEvent {
                    head_us: 1.0,
                    internal_tail_us: 0.0,
                    live_distances_us: vec![None, Some(0.0)],
                    load: dram(2.0),
                },
            ],
        )
        .unwrap(),
        PrefixServiceProfile::from_events(
            4.0,
            vec![3.0, 3.0],
            vec![
                PrefixServiceEvent {
                    head_us: 1.0,
                    internal_tail_us: 2.0,
                    live_distances_us: vec![Some(2.0), None],
                    load: dram(2.0),
                },
                PrefixServiceEvent {
                    head_us: 2.0,
                    internal_tail_us: 1.0,
                    live_distances_us: vec![None, Some(1.0)],
                    load: dram(3.0),
                },
            ],
        )
        .unwrap(),
    ];

    let suffix_tails = [
        [0.0, 0.0],
        [5.0, 0.0],
        [0.0, 5.0],
        [3.0, 7.0],
        [10.0, 10.0],
    ];
    let suffix_events = [
        HeadTailEvent {
            head_us: 2.0,
            tail_us: 1.0,
            load: dram(3.0),
        },
        HeadTailEvent {
            head_us: 1.0,
            tail_us: 4.0,
            load: dram(2.0),
        },
    ];

    let mut checked_dominated_pairs = 0usize;
    for a in &two_out_profiles {
        for b in &two_out_profiles {
            if a.prefix_covered_by(b) {
                checked_dominated_pairs += 1;
                for tau in &suffix_tails {
                    for &se in &suffix_events {
                        let wa = a.evaluate_with_suffix(tau, &[se]).unwrap();
                        let wb = b.evaluate_with_suffix(tau, &[se]).unwrap();
                        assert!(
                            wa.effective_wall_us <= wb.effective_wall_us,
                            "prefix dominance monotonicity violated: {} > {} for tau={tau:?}",
                            wa.effective_wall_us,
                            wb.effective_wall_us
                        );
                    }
                }
            }
        }
    }
    assert!(
        checked_dominated_pairs > two_out_profiles.len(),
        "sweep must exercise nontrivial dominated pairs"
    );
}

// ---------------------------------------------------------------------------
// Differential Negative Controls (Nominal + Calibrated Partition Paths)
// ---------------------------------------------------------------------------

fn f4_fixture_device() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xF4; 16]),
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
        OnChipHierarchySpec {
            memory_levels: vec![
                seismic_operand::MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".to_string(),
                    backing: seismic_operand::MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024 * 1024),
                    shared_pool_id: None,
                },
                seismic_operand::MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".to_string(),
                    backing: seismic_operand::MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            ..Default::default()
        },
    )
    .expect("valid f4 fixture device")
}

/// Nominal (fixed-rate) calibrated physics:
/// DRAM = 100 GB/s (100_000 bytes/µs), L2 = 300 GB/s, VectorF32 = 16 TFLOP/s (16_000_000 ops/µs),
/// Launch = 0.001 µs (1 ns).
fn nominal_f4_physics() -> DevicePhysics {
    f4_fixture_device()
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
        .expect("nominal f4 physics")
}

/// Varying-rate calibrated physics (exercises `calibrated::Responses::separated`
/// with `varies == true` on `VectorF32`).
fn varying_f4_physics() -> DevicePhysics {
    f4_fixture_device()
        .calibrate_sampled_fixture(|service| match service {
            PhysicalService::VectorF32 => SampledRate::new(14_000.0, 16_000.0, 18_000.0, 3),
            PhysicalService::DramRead => SampledRate::single(100.0),
            PhysicalService::L2Read
            | PhysicalService::LoadStore
            | PhysicalService::WorkgroupMemory => SampledRate::single(300.0),
            PhysicalService::WorkgroupBarrier
            | PhysicalService::SubgroupBarrier
            | PhysicalService::Launch
            | PhysicalService::GpuScalar(_)
            | PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => SampledRate::single(1.0),
            PhysicalService::Matrix(_)
            | PhysicalService::PackedIntDot(..)
            | PhysicalService::CpuScalar(..)
            | PhysicalService::CpuQ8(..)
            | PhysicalService::CpuTileSession => unreachable!(),
        })
        .expect("varying f4 physics")
}

fn make_launch_spec(id: &str, dram_bytes: u64, l2_bytes: u64, flops: f64) -> PhysicalCandidateSpec {
    PhysicalCandidateSpec {
        id: id.to_string(),
        block_threads: 128,
        subgroup_width: 32,
        estimated_grid: [1, 1, 1],
        smem_bytes: 0,
        regs_per_thread: 32,
        union_tax_extra_regs: 0,
        compute: seismic_schedule::planner::ComputeDemand::vector_fp32(flops),
        link_us: 0.0,
        global_bytes: dram_bytes,
        l2_bytes,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: Some(WorkgroupTraffic::Launch {
            read_bytes: 0,
            write_bytes: 0,
        }),
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    }
}

fn make_residency() -> FormedKernelResources {
    FormedKernelResources {
        emission: BarrierEmission::Generated(Default::default()),
        block_threads: 128,
        registers_per_thread: 32,
        local_bytes_per_thread: 0,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        max_blocks_per_sm: NonZeroU32::new(4).unwrap(),
    }
}

fn make_port(name: &str, value_id: Option<RegionValueId>, bytes: u64) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name: name.to_string(),
        value_id,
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
    inputs: Vec<StepOpPortDesc>,
    outputs: Vec<StepOpPortDesc>,
) -> StepOperatorNode {
    StepOperatorNode {
        node_idx: idx,
        entry_name: format!("op_{idx}"),
        bindings_signature: format!("sig_{idx}"),
        regime: RegionDispatchRegime::Decode { batch_m: 1 },
        parallel_domain: ParallelDomainSummary {
            row_extent: Some("1".to_string()),
            col_extent: Some("1024".to_string()),
            row_owned_cta: true,
        },
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate {
            smem_bytes: 0,
            regs_per_thread: 32,
        },
        shared_input_key: None,
        inputs,
        outputs,
    }
}

fn make_region_alt(spec: PhysicalCandidateSpec) -> RegionAlternative {
    let elig = CandidateEligibility::generic();
    let alt = ExecutableAlternative {
        payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            vectorized: true,
            elems_per_thread: 4,
            block_threads: spec.block_threads,
            grid_strided: false,
        }),
        diagnostic_label: "f4_map",
        physical_spec: spec.clone(),
        phases: vec![ExecutionPhaseSpec::launch(0, "f4_map", spec)],
        local_temps: Vec::new(),
        selected_planes: Vec::new(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        eligibility: elig.clone(),
    };
    let record = FrontierAlternative::new(
        alt,
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        ContinuationSignature::global_row_major(None, 16, &elig),
        EffectBarrierContract::from_fences(&[], false, false),
        10.0,
    );
    let mut region = RegionAlternative::from_frontier_alternative(record);
    region.launch_units[0].loaded = Some(make_residency());
    region
}

#[test]
fn two_terminal_branches_one_live_exposed_negative_control() {
    // (a) Direct `JacksonPrefixState` control:
    // Two independent terminal launches: node 0 (X=1) and node 1 (Y=1), both `adj = []`.
    // Only node 0 is exposed as live output 0; node 1 is a closed terminal branch.
    let mut state_a = JacksonPrefixState::new(
        vec![0, 1],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![queue_load(0, 1), queue_load(1, 1)],
        vec![vec![], vec![]],
        vec![],
        2,
    );
    // Without explicit `live_sinks`, `exact_source_sinks(1)` MUST return `None`
    // (never guesses all terminal nodes!).
    assert_eq!(state_a.exact_source_sinks(1), None);

    // Explicitly expose ONLY branch 0 (`live_sinks = [[0]]`).
    state_a.set_live_sinks(vec![vec![0]]);
    assert_eq!(state_a.exact_source_sinks(1), Some([vec![0]].as_slice()));

    // Extend with a 10-unit successor `2` (Q2=10) depending ONLY on source 0 (node 0):
    // Branch 1 stays at tail 0, branch 0 gets tail 10 -> exact wall = 11.0.
    let mut ext_a = state_a.clone();
    let srcs = ext_a.exact_source_sinks(1).unwrap().to_vec();
    ext_a.push_step(
        10.0,
        1.0,
        11.0,
        queue_load(2, 10),
        &[],
        &[(0, 0.0)],
        &srcs,
        &[],
        2,
    );
    let wall_ext = ext_a
        .wall_bound(
            11.0,
            DeviceServiceLoad {
                vector_fp32_us: 1.0,
                dram_us: 1.0,
                l2_us: 10.0,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(wall_ext.complete_wall_us(), Ok(11.0));

    // Contrast against Prefix B which swaps services between the exposed branch (0)
    // and the closed terminal branch (1): `{0: Y=1 (live), 1: X=1 (closed)}`.
    let mut state_b = JacksonPrefixState::new(
        vec![0, 1],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![queue_load(1, 1), queue_load(0, 1)],
        vec![vec![], vec![]],
        vec![],
        2,
    );
    state_b.set_live_sinks(vec![vec![0]]);

    let total_xy = DeviceServiceLoad {
        vector_fp32_us: 1.0,
        dram_us: 1.0,
        ..Default::default()
    };
    let prof_a = state_a.to_prefix_profile(&[vec![0]], 1.0, total_xy).unwrap();
    let prof_b = state_b.to_prefix_profile(&[vec![0]], 1.0, total_xy).unwrap();
    assert_eq!(prof_a.total_load(), prof_b.total_load());
    assert_eq!(prof_a.live_ready_us(), prof_b.live_ready_us());
    // Neither dominates the other because branch 0 (live) carries different services!
    assert!(!prof_a.prefix_covered_by(&prof_b));
    assert!(!prof_b.prefix_covered_by(&prof_a));

    // (b) End-to-end nominal AND calibrated partition search control:
    // Node 0 (produces v0) + Node 1 (closed terminal, no consumers) + Node 2 (produces v2)
    // -> Node 3 consumes {v0, v2} (long L2 suffix).
    // Node 1 is a closed terminal branch; only v0 and v2 are live!
    // Region [0] has 1 alt (DRAM=100KB -> 1us) vs alt (Vec=16M -> 1us), while Region [1]
    // swaps the opposite service so Prefix A = {0: DRAM, 1: Vec} and Prefix B = {0: Vec, 1: DRAM}
    // have identical totals, span, and live readiness on v0!
    // Node 2 (DRAM=100KB -> 1us) + Node 3 (L2=3MB -> 10us) depending on {v0, v2}:
    // - A puts DRAM on {0 (live), 2 (live)} -> 2*1us + 10us = 12us!
    // - B puts DRAM on {1 (closed), 2 (live)} -> 1*1us + 10us = 11us!
    let v0 = RegionValueId(10);
    let v2 = RegionValueId(12);
    let nodes = vec![
        make_step_node(0, vec![], vec![make_port("v0", Some(v0), 0)]),
        make_step_node(1, vec![], vec![]),
        make_step_node(2, vec![], vec![make_port("v2", Some(v2), 0)]),
        make_step_node(
            3,
            vec![
                make_port("v0", Some(v0), 0),
                make_port("v2", Some(v2), 0),
            ],
            vec![],
        ),
    ];
    let predecessors = vec![vec![], vec![], vec![], vec![0, 2]];

    for (label, physics) in [
        ("nominal", nominal_f4_physics()),
        ("calibrated_varying", varying_f4_physics()),
    ] {
        let config = GlobalSearchConfig {
            predecessors: Some(&predecessors),
            ..Default::default()
        };
        let plan = search_optimal_partition_plan(&nodes, &physics, &config, |ctx| {
            match ctx.node_positions {
                [0] => vec![
                    make_region_alt(make_launch_spec("n0_dram", 100_000, 0, 0.0)),
                    make_region_alt(make_launch_spec("n0_vec", 0, 0, 16_000_000.0)),
                ],
                [1] => vec![
                    make_region_alt(make_launch_spec("n1_dram", 100_000, 0, 0.0)),
                    make_region_alt(make_launch_spec("n1_vec", 0, 0, 16_000_000.0)),
                ],
                [2] => vec![make_region_alt(make_launch_spec("n2_dram", 100_000, 0, 0.0))],
                [3] => vec![make_region_alt(make_launch_spec("n3_l2_tail", 0, 3_000_000, 0.0))],
                _ => vec![],
            }
        })
        .unwrap_or_else(|e| panic!("{label} search failed: {e:?}"));

        // Node 0 MUST pick `n0_vec` (so {0, 2} don't serialize on DRAM before the 10us L2 tail),
        // achieving ~11us instead of ~12us!
        assert!(
            plan.winning_dag.nodes.iter().any(|n| n.launch.id == "n0_vec"),
            "{label}: unsoundly pruned optimal prefix n0_vec (wall={}, span={}, load={:?}, winner nodes: {:?})",
            plan.winning_cost.effective_wall_us,
            plan.winning_cost.critical_path_us,
            plan.winning_cost.service_load,
            plan.winning_dag.nodes.iter().map(|n| &n.launch.id).collect::<Vec<_>>()
        );
        assert!(
            plan.winning_cost.effective_wall_us < 11.5,
            "{label}: expected ~11us wall, got {}",
            plan.winning_cost.effective_wall_us
        );
    }
}

#[test]
fn multi_output_reorder_permuted_slots_negative_control() {
    // (a) Direct `JacksonPrefixState` with permuted live-output slots `[0, 1]` vs `[1, 0]`:
    let state = JacksonPrefixState::new(
        vec![0, 1],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![queue_load(0, 1), queue_load(1, 1)],
        vec![vec![], vec![]],
        vec![],
        2,
    );
    let total_xy = DeviceServiceLoad {
        vector_fp32_us: 1.0,
        dram_us: 1.0,
        ..Default::default()
    };
    let prof_01 = state
        .to_prefix_profile(&[vec![0], vec![1]], 1.0, total_xy)
        .unwrap();
    let prof_10 = state
        .to_prefix_profile(&[vec![1], vec![0]], 1.0, total_xy)
        .unwrap();
    assert_eq!(prof_01.total_load(), prof_10.total_load());
    assert_eq!(prof_01.live_ready_us(), prof_10.live_ready_us());
    assert!(!prof_01.prefix_covered_by(&prof_10));
    assert!(!prof_10.prefix_covered_by(&prof_01));

    // Contending X=1 event with tail 10 separates them in opposite directions
    // depending on which slot receives `tau = 10`!
    let extra_x = HeadTailEvent {
        head_us: 0.0,
        tail_us: 10.0,
        load: queue_load(0, 1),
    };
    assert_eq!(
        prof_01.evaluate_with_suffix(&[10.0, 0.0], &[extra_x]).unwrap().complete_wall_us(),
        Ok(12.0)
    );
    assert_eq!(
        prof_10.evaluate_with_suffix(&[10.0, 0.0], &[extra_x]).unwrap().complete_wall_us(),
        Ok(11.0)
    );
    assert_eq!(
        prof_01.evaluate_with_suffix(&[0.0, 10.0], &[extra_x]).unwrap().complete_wall_us(),
        Ok(11.0)
    );
    assert_eq!(
        prof_10.evaluate_with_suffix(&[0.0, 10.0], &[extra_x]).unwrap().complete_wall_us(),
        Ok(12.0)
    );

    // (b) End-to-end nominal AND calibrated `(x, y, z)` multi-output permutation test:
    // Independent nodes 0 (v0), 1 (v1), 2 (v2) with 3 -> depends on {v0, v2}, 4 -> depends on {v1}.
    // Prefix alternatives swap DRAM vs Vec across slots (v0, v1) while keeping totals identical.
    let v0 = RegionValueId(20);
    let v1 = RegionValueId(21);
    let v2 = RegionValueId(22);
    let nodes = vec![
        make_step_node(0, vec![], vec![make_port("v0", Some(v0), 0)]),
        make_step_node(1, vec![], vec![make_port("v1", Some(v1), 0)]),
        make_step_node(2, vec![], vec![make_port("v2", Some(v2), 0)]),
        make_step_node(
            3,
            vec![make_port("v0", Some(v0), 0), make_port("v2", Some(v2), 0)],
            vec![],
        ),
        make_step_node(4, vec![make_port("v1", Some(v1), 0)], vec![]),
    ];
    let predecessors = vec![vec![], vec![], vec![], vec![0, 2], vec![1]];

    for (label, physics) in [
        ("nominal", nominal_f4_physics()),
        ("calibrated_varying", varying_f4_physics()),
    ] {
        let config = GlobalSearchConfig {
            predecessors: Some(&predecessors),
            ..Default::default()
        };
        let plan = search_optimal_partition_plan(&nodes, &physics, &config, |ctx| {
            match ctx.node_positions {
                [0] => vec![
                    make_region_alt(make_launch_spec("x_dram", 100_000, 0, 0.0)),
                    make_region_alt(make_launch_spec("x_vec", 0, 0, 16_000_000.0)),
                ],
                [1] => vec![
                    make_region_alt(make_launch_spec("y_dram", 100_000, 0, 0.0)),
                    make_region_alt(make_launch_spec("y_vec", 0, 0, 16_000_000.0)),
                ],
                [2] => vec![make_region_alt(make_launch_spec("z_dram", 100_000, 0, 0.0))],
                [3] => vec![make_region_alt(make_launch_spec("w_xz_tail", 0, 3_000_000, 0.0))],
                [4] => vec![make_region_alt(make_launch_spec("w_y_short", 0, 30_000, 0.0))],
                _ => vec![],
            }
        })
        .unwrap_or_else(|e| panic!("{label} search failed: {e:?}"));

        // Must pick `x_vec` (never pruned by `x_dram` despite identical totals with `y` swapped).
        assert!(
            plan.winning_dag.nodes.iter().any(|n| n.launch.id == "x_vec"),
            "{label}: multi-output permutation pruned optimal x_vec"
        );
        assert!(
            plan.winning_cost.effective_wall_us < 11.5,
            "{label}: expected ~11us, got {}",
            plan.winning_cost.effective_wall_us
        );
    }
}

#[test]
fn two_successive_suffix_appends_exact_match_and_dominance() {
    // (a) Direct two-step `JacksonPrefixState::push_step` exact bit-for-bit match
    // against full-DAG `evaluate_head_tail_bound`:
    // Stage 0: node 0 (Q0=2, d=2), node 1 (Q1=1, d=1), live_sinks = [[0], [1]].
    let mut jackson = JacksonPrefixState::new(
        vec![0, 1],
        vec![2.0, 1.0],
        vec![0.0, 0.0],
        vec![2.0, 1.0],
        vec![queue_load(0, 2), queue_load(1, 1)],
        vec![vec![], vec![]],
        vec![],
        2,
    );
    jackson.set_live_sinks(vec![vec![0], vec![1]]);

    // Suffix append 1: node 2 (Q1=3, d=3) depending on source 0 (node 0, delay 0.5),
    // retaining source 1 (node 1) and exposing node 2 -> live_sinks = [[1], [2]].
    let srcs1 = jackson.exact_source_sinks(2).unwrap().to_vec();
    jackson.push_step(3.0, 2.5, 5.5, queue_load(1, 3), &[], &[(0, 0.5)], &srcs1, &[], 2);
    jackson.set_live_sinks(vec![vec![1], vec![2]]);

    let adj1 = vec![vec![(2, 0.5)], vec![], vec![]];
    let d1 = [2.0, 1.0, 3.0];
    let l1 = [queue_load(0, 2), queue_load(1, 1), queue_load(1, 3)];
    let direct1 = evaluate_head_tail_bound(&adj1, &d1, &l1).unwrap();
    let inc1 = jackson
        .wall_bound(direct1.timing.critical_path_us, direct1.total_load)
        .unwrap();
    assert_eq!(inc1.effective_wall_us, direct1.effective_wall_us());

    // Suffix append 2: node 3 (Q0=2, d=2) depending on source 0 (node 1, delay 0.25)
    // and source 1 (node 2, delay 0.75).
    let srcs2 = jackson.exact_source_sinks(2).unwrap().to_vec();
    jackson.push_step(
        2.0,
        6.25,
        8.25,
        queue_load(0, 2),
        &[],
        &[(0, 0.25), (1, 0.75)],
        &srcs2,
        &[],
        3,
    );
    let adj2 = vec![vec![(2, 0.5)], vec![(3, 0.25)], vec![(3, 0.75)], vec![]];
    let d2 = [2.0, 1.0, 3.0, 2.0];
    let l2 = [
        queue_load(0, 2),
        queue_load(1, 1),
        queue_load(1, 3),
        queue_load(0, 2),
    ];
    let direct2 = evaluate_head_tail_bound(&adj2, &d2, &l2).unwrap();
    let inc2 = jackson
        .wall_bound(direct2.timing.critical_path_us, direct2.total_load)
        .unwrap();
    assert_eq!(inc2.effective_wall_us, direct2.effective_wall_us());

    // (b) End-to-end 3-stage `0 -> 1 -> 2` search (two successive suffix appends
    // through `Transitions::extend` / `LaunchExtension::evaluate` + `dominates` /
    // `calibrated::Responses::separated`), cross-checked against brute-force
    // `evaluate_dag_plan_critical_path` over all combinations on BOTH nominal
    // and calibrated varying-rate physics!
    let v01 = RegionValueId(30);
    let v12 = RegionValueId(31);
    let nodes = vec![
        make_step_node(0, vec![], vec![make_port("v01", Some(v01), 0)]),
        make_step_node(
            1,
            vec![make_port("v01", Some(v01), 0)],
            vec![make_port("v12", Some(v12), 0)],
        ),
        make_step_node(2, vec![make_port("v12", Some(v12), 0)], vec![]),
    ];
    let predecessors = vec![vec![], vec![0], vec![1]];

    let stage0_specs = [
        make_launch_spec("s0_dram", 200_000, 0, 0.0),
        make_launch_spec("s0_vec", 0, 0, 32_000_000.0),
    ];
    let stage1_specs = [
        make_launch_spec("s1_dram", 300_000, 0, 0.0),
        make_launch_spec("s1_l2", 0, 900_000, 0.0),
    ];
    let stage2_specs = [
        make_launch_spec("s2_dram", 200_000, 0, 0.0),
        make_launch_spec("s2_vec", 0, 0, 32_000_000.0),
    ];

    for (label, physics) in [
        ("nominal", nominal_f4_physics()),
        ("calibrated_varying", varying_f4_physics()),
    ] {
        // Compute exact brute-force optimum across all 2 × 2 × 2 = 8 full DAGs.
        let mut brute_best = f64::INFINITY;
        for a in &stage0_specs {
            for b in &stage1_specs {
                for c in &stage2_specs {
                    let dag = DagPlanCandidate {
                        id: format!("{}_{}_{}", a.id, b.id, c.id),
                        exchanges: vec![],
                        nodes: vec![
                            DagLaunchNode { id: a.id.clone(), launch: a.clone(), residency: Some(make_residency()) },
                            DagLaunchNode { id: b.id.clone(), launch: b.clone(), residency: Some(make_residency()) },
                            DagLaunchNode { id: c.id.clone(), launch: c.clone(), residency: Some(make_residency()) },
                        ],
                        edges: vec![
                            DagMaterializationEdge::ordering(0, 1),
                            DagMaterializationEdge::ordering(1, 2),
                        ],
                    };
                    let cost = evaluate_dag_plan_critical_path(&dag, &physics).unwrap();
                    brute_best = brute_best.min(cost.effective_wall_us);
                }
            }
        }

        let config = GlobalSearchConfig {
            predecessors: Some(&predecessors),
            ..Default::default()
        };
        let plan = search_optimal_partition_plan(&nodes, &physics, &config, |ctx| {
            match ctx.node_positions {
                [0] => stage0_specs.iter().cloned().map(make_region_alt).collect(),
                [1] => stage1_specs.iter().cloned().map(make_region_alt).collect(),
                [2] => stage2_specs.iter().cloned().map(make_region_alt).collect(),
                _ => vec![],
            }
        })
        .unwrap_or_else(|e| panic!("{label} 3-stage search failed: {e:?}"));

        assert_eq!(
            plan.winning_cost.effective_wall_us, brute_best,
            "{label}: two-step search winner {} != brute-force optimum {}",
            plan.winning_cost.effective_wall_us, brute_best
        );
    }
}
