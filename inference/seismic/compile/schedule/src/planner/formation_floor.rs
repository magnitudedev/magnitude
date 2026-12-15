//! Lower bounds on the calibrated scheduling objective. These bounds concern modeled costs.
//!
//! Reconciliation can change residency, allocation and emitted synchronization.
//! It cannot remove a scheduled launch or change its grid, work or memory demand.
//! Every completion embeds its nodes in order. Incoming wires and exchanges add
//! nonnegative delays and load, so we can drop them and inter-region ordering
//! while preserving mandatory internal launch edges along the critical path.

use super::{
    DagLaunchNode, DagMaterializationEdge, DagPlanCandidate, DecisionFold, EventDemand,
    ResponsePoint, evaluate_dag_at, has_loaded_residency,
};
use crate::physics::ResourceGraph;
use crate::planning::partition::RegionPrice;
use seismic_operand::DevicePhysics;

#[derive(Clone, Copy)]
pub struct FormationBounds<'a> {
    device: &'a DevicePhysics,
    resources: &'a ResourceGraph,
    required_ctas: u32,
}

/// A fully loaded compatible witness, priced through the normal DAG evaluator.
/// The caller supplies a complete legal execution from this search.
#[derive(Clone, Copy)]
pub struct FormedCeiling<'a> {
    context: FormationBounds<'a>,
    upper_us: f64,
}

#[derive(Clone, Copy)]
pub struct FormationFloor<'a> {
    context: FormationBounds<'a>,
    span_us: f64,
    services: [f64; crate::planner::SERVICE_COUNT],
    terms: usize,
}

impl FormedCeiling<'_> {
    pub(crate) fn upper_us(&self) -> f64 {
        self.upper_us
    }
}

impl<'a> FormationBounds<'a> {
    pub fn new(
        device: &'a DevicePhysics,
        resources: &'a ResourceGraph,
        required_ctas: u32,
    ) -> Self {
        Self {
            device,
            resources,
            required_ctas,
        }
    }

    fn assert_same(self, other: Self) {
        assert!(
            std::ptr::eq(self.device, other.device)
                && std::ptr::eq(self.resources, other.resources)
                && self.required_ctas == other.required_ctas,
            "formation bounds from different searches"
        );
    }

    pub fn zero(self) -> FormationFloor<'a> {
        FormationFloor {
            context: self,
            span_us: 0.,
            services: [0.; crate::planner::SERVICE_COUNT],
            terms: 0,
        }
    }

    /// A priced group is a local forward DAG. Its subtotals can round
    /// upward relative to a sum taken in the enclosing launch order.
    /// Discount every addition here and again in lower_us for the opposite
    /// rounding of the original ordered sum. No overlap is assumed between
    /// dependent groups when computing their longest path.
    pub(crate) fn priced_group(self, cost: &super::DagCriticalPathCost) -> FormationFloor<'a> {
        let terms = cost.node_costs.len() * 2;
        let discount = down(1. - (terms as f64).next_up() * f64::EPSILON);
        FormationFloor {
            context: self,
            services: cost.service_load.components().map(|s| down(s * discount)),
            span_us: down(cost.critical_path_us * discount),
            terms,
        }
    }

    pub fn ceiling(self, dag: &DagPlanCandidate) -> Result<FormedCeiling<'a>, String> {
        let decision = DecisionFold::new(self.device);
        if !has_loaded_residency(self.device.spec())
            || dag.nodes.iter().any(|node| {
                decision.unresolved(node) != (false, false)
                    || node
                        .residency
                        .is_none_or(|r| r.block_threads != node.launch.block_threads)
            })
        {
            return Err("formation ceiling requires every loaded launch and instruction".into());
        }
        let price = |point| {
            evaluate_dag_at(dag, self.device, self.resources, self.required_ctas, point)?
                .predicted_us()
                .map_err(|e| e.to_string())
        };
        let upper_us = price(ResponsePoint::Nominal)?.max(price(ResponsePoint::Slow)?);
        Ok(FormedCeiling {
            context: self,
            upper_us,
        })
    }

    pub fn region(self, region: &RegionPrice) -> FormationFloor<'a> {
        self.launches(&region.launches, &region.internal_edges)
    }

    /// Accumulate a launch DAG into a sound lower bound, summing service loads
    /// across all launches and propagating `span_us` along the exact
    /// topological critical path of mandatory `edges`.
    ///
    /// Panics if `edges` contains an out-of-range endpoint, a self-loop, or a
    /// cycle (internal launch edges must form a valid DAG).
    pub(crate) fn launches(
        self,
        nodes: &[DagLaunchNode],
        edges: &[DagMaterializationEdge],
    ) -> FormationFloor<'a> {
        if edges.is_empty() {
            return nodes
                .iter()
                .fold(self.zero(), |bound, node| bound.combine(self.node(node)));
        }
        let n = nodes.len();
        if n == 2 {
            let mut has_0_to_1 = false;
            let mut has_1_to_0 = false;
            for e in edges {
                assert!(
                    e.from < 2 && e.to < 2 && e.from != e.to,
                    "invalid internal launch edge {} -> {} for 2 launches",
                    e.from,
                    e.to,
                );
                if e.from == 0 {
                    has_0_to_1 = true;
                } else {
                    has_1_to_0 = true;
                }
            }
            assert!(
                !(has_0_to_1 && has_1_to_0),
                "internal launch edges contain a cycle on 2 launches",
            );
            let f0 = self.node(&nodes[0]);
            let f1 = self.node(&nodes[1]);
            return if has_0_to_1 {
                f0.combine(f1.after(f0.span()))
            } else {
                f1.combine(f0.after(f1.span()))
            };
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indeg = vec![0usize; n];
        for e in edges {
            assert!(
                e.from < n && e.to < n && e.from != e.to,
                "invalid internal launch edge {} -> {} for {n} launches",
                e.from,
                e.to,
            );
            adj[e.from].push(e.to);
            indeg[e.to] += 1;
        }
        let mut queue: std::collections::VecDeque<usize> =
            (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut earliest_start = vec![0.0f64; n];
        let mut visited_count = 0usize;
        let mut total = self.zero();
        while let Some(u) = queue.pop_front() {
            visited_count += 1;
            let placed = self.node(&nodes[u]).after(earliest_start[u]);
            let finish = placed.span();
            total = total.combine(placed);
            for &v in &adj[u] {
                earliest_start[v] = earliest_start[v].max(finish);
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    queue.push_back(v);
                }
            }
        }
        assert_eq!(
            visited_count, n,
            "internal launch edges contain a cycle ({visited_count}/{n} launches visited)",
        );
        total
    }

    pub fn node(self, node: &DagLaunchNode) -> FormationFloor<'a> {
        if node.launch.is_symbolic() || !has_loaded_residency(self.device.spec()) {
            return self.zero();
        }
        // Reuse the exact evaluator. With reported residency, grid utilization
        // depends on the fixed grid and SM count, independent of resident CTAs.
        // Resident CTAs affect barrier waves and occupied service only. Neither
        // is compulsory before the function and barrier sites have been seen.
        // Similarly, unresolved `global_load_sector_bytes` can only add
        // nonnegative LSU service time; zeroing it yields a strictly sound lower
        // bound preserving `dram_bytes + total_flops + launch_us` (preventing
        // split-K candidates with unresolved load sectors from collapsing to 0).
        let drop_load_sectors = node
            .launch
            .instruction_demand
            .global_load_sector_bytes
            .requires_evidence();
        let eval_floor = |candidate: &DagLaunchNode| -> Option<FormationFloor<'a>> {
            let choice = candidate
                .evaluate_at(
                    self.device,
                    self.resources,
                    self.required_ctas,
                    ResponsePoint::Fast,
                )
                .ok()?;
            // Fast takes minima of elapsed samples, maxima of throughput samples
            // and maximal overlap. Inclusive windows compete by max. Nominal and
            // slow can only increase these times. Driver allocation cannot erase
            // explicit workgroup traffic, and unknown extra spill cost is omitted.
            let mut load = choice.cost.service_load;
            if node.residency.is_none() {
                load.occupied_sm_us = 0.;
            } else if !load.missing.is_empty() {
                return None;
            }
            let span_us = choice.cost.predicted_critical_path_us;
            let services = load.components();
            if !span_us.is_finite() || services.iter().any(|s| !s.is_finite()) {
                return None;
            }
            Some(FormationFloor {
                context: self,
                span_us,
                services,
                terms: 1,
            })
        };
        let mut base;
        let launch = if node.residency.is_none() || drop_load_sectors {
            base = node.clone();
            if node.residency.is_none() {
                base.launch.dynamic_barriers_per_cta = EventDemand::Inapplicable;
                base.launch.instruction_demand.subgroup_barriers = EventDemand::Inapplicable;
            }
            if drop_load_sectors {
                base.launch.instruction_demand.global_load_sector_bytes = EventDemand::Inapplicable;
            }
            &base
        } else {
            node
        };
        // On a distinct-L2 tier, any repeated or uncertain-reuse traffic may
        // split arbitrarily across DRAM and L2 (cf. `planner/cache.rs`). Apply
        // the optimistic drop-replay projection (`repeated_read_bytes = 0`,
        // `global_bytes -= possible_reuse_bytes`) and take the componentwise
        // lower envelope with the raw projection so `max(DRAM, L2)` never
        // falsely prunes on a loaded known-capacity L2 tier.
        let has_replay = self.resources.has_distinct_l2()
            && (launch.launch.repeated_read_bytes != 0
                || launch.launch.instruction_demand.possible_reuse_bytes != 0);
        if has_replay {
            let mut dropped = launch.clone();
            dropped.launch.repeated_read_bytes = 0;
            let possible =
                std::mem::take(&mut dropped.launch.instruction_demand.possible_reuse_bytes);
            let Some(first_touch) = dropped.launch.global_bytes.checked_sub(possible) else {
                return self.zero();
            };
            dropped.launch.global_bytes = first_touch;
            let Some(dropped_floor) = eval_floor(&dropped) else {
                return self.zero();
            };
            return match eval_floor(launch) {
                Some(raw_floor) => dropped_floor.union(raw_floor),
                None => dropped_floor,
            };
        }
        eval_floor(launch).unwrap_or_else(|| self.zero())
    }
}

// Each positive rounded sum or quotient is at most one representable
// step above its exact result. Never round zero below zero.
fn down(value: f64) -> f64 {
    value.next_down().max(0.)
}

impl FormationFloor<'_> {
    /// Mutually exclusive alternatives. Each coordinate may come from
    /// a different alternative, which can only weaken the lower bound.
    pub fn union(mut self, other: Self) -> Self {
        self.context.assert_same(other.context);
        self.span_us = self.span_us.min(other.span_us);
        self.terms = self.terms.max(other.terms);
        for (a, b) in self.services.iter_mut().zip(other.services) {
            *a = a.min(b);
        }
        self
    }

    /// Disjoint required work. Assume all launches can overlap.
    pub fn combine(mut self, other: Self) -> Self {
        self.context.assert_same(other.context);
        if self.terms == 0 {
            return other;
        }
        if other.terms == 0 {
            return self;
        }
        self.span_us = self.span_us.max(other.span_us);
        self.terms = self.terms.saturating_add(other.terms);
        for (a, b) in self.services.iter_mut().zip(other.services) {
            *a = down(*a + b);
        }
        self
    }

    /// Charge each covered position at most 1/n of a region's work.
    /// The span is combined by max and may be repeated without charge.
    pub fn share(mut self, positions: usize) -> Self {
        assert_ne!(positions, 0);
        if positions > 1 {
            let divisor = (positions as f64).next_up();
            for service in &mut self.services {
                *service = down(*service / divisor);
            }
        }
        self
    }

    /// The composer orders every root after every predecessor leaf.
    pub(crate) fn after(mut self, start: f64) -> Self {
        if start > 0. {
            self.span_us = if self.span_us > 0. {
                down(self.span_us + start)
            } else {
                start
            };
        }
        self
    }

    pub(crate) fn span(self) -> f64 { self.span_us }

    pub(crate) fn priced_lower_us(&self) -> f64 {
        let factor = down(1. - (self.terms as f64).next_up() * f64::EPSILON);
        down(self.lower_us() * factor)
    }

    pub fn lower_us(&self) -> f64 {
        let max_service = self.services.iter().copied().fold(0., f64::max);
        if self.terms <= 1 {
            return self.span_us.max(max_service);
        }
        // The scheduler sums in launch order. Deleting nonnegative terms
        // never enlarges that sum. The remaining n additions can round down
        // by at most a factor (1-eps)^n >= 1-n*eps. Subnormal sums are exact.
        // Count shared terms repeatedly so this also covers fractional covers.
        let factor = down(1. - (self.terms as f64).next_up() * f64::EPSILON);
        self.span_us.max(down(max_service * factor))
    }

    pub fn strictly_slower_than(&self, witness: &FormedCeiling<'_>) -> bool {
        self.context.assert_same(witness.context);
        self.lower_us() > witness.upper_us
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::{
        BarrierEmission, BarrierSites, FormedKernelResources, PhysicalCandidateSpec,
        default_resource_graph_for_device,
    };

    #[test]
    fn formation_floor_preserves_ties_under_driver_repricing_and_sparse_covers() {
        let spec = crate::planner::tests::test_spec(16., 500.);
        let profile = DevicePhysics::test_fixture(&spec, |_| Ok(1.)).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let bounds = FormationBounds::new(&profile, &graph, 1);
        let pending = DagLaunchNode {
            id: "launch".into(),
            launch: PhysicalCandidateSpec {
                id: "kernel".into(),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [2048, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 128,
                union_tax_extra_regs: 0,
                compute: crate::planner::ComputeDemand::vector_fp32(1e6),
                link_us: 0.,
                global_bytes: 1024,
                l2_bytes: 0,
                repeated_read_bytes: 2048,
                instruction_demand: Default::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(1000),
                launch_count: 1,
            },
            residency: None,
        };
        let mut dag = DagPlanCandidate {
            id: "complete".into(),
            nodes: vec![pending.clone()],
            edges: Vec::new(),
            exchanges: Vec::new(),
        };
        assert!(bounds.ceiling(&dag).is_err());
        let floor = bounds.node(&pending);
        assert!(floor.lower_us() > 0.);
        let share = floor.share(3);
        let covered = share.combine(share).combine(share);
        for ctas in [1, 4, 8] {
            for workgroup in [0, 1] {
                dag.nodes[0].residency = Some(FormedKernelResources {
                    emission: BarrierEmission::Generated(BarrierSites {
                        workgroup,
                        ..Default::default()
                    }),
                    block_threads: 128,
                    registers_per_thread: 32,
                    local_bytes_per_thread: 0,
                    static_shared_bytes: 0,
                    dynamic_shared_bytes: 0,
                    max_blocks_per_sm: std::num::NonZeroU32::new(ctas).unwrap(),
                });
                let witness = bounds.ceiling(&dag).unwrap();
                assert!(!covered.strictly_slower_than(&witness));
                assert!(!floor.strictly_slower_than(&witness));
                if workgroup == 0 {
                    assert_eq!(floor.lower_us(), witness.upper_us);
                    let pair = floor.combine(floor);
                    assert!(pair.strictly_slower_than(&witness));
                    assert!(!pair.union(floor).strictly_slower_than(&witness));
                }
            }
        }
        // A pair loses under the nominal vector rate, but beats a single
        // launch under opposite sampled extrema. Keep that order uncertainty.
        let sampled = spec
            .calibrate_sampled_fixture(|service| {
                use seismic_operand::{PhysicalService, SampledRate};
                match service {
                    PhysicalService::VectorF32 => SampledRate::new(0.5, 1., 2., 3),
                    _ => SampledRate::single(1.),
                }
            })
            .unwrap();
        let scenarios = FormationBounds::new(&sampled, &graph, 1);
        let fast = scenarios.node(&pending);
        let slow = scenarios.ceiling(&dag).unwrap();
        assert!(!fast.combine(fast).strictly_slower_than(&slow));
        assert!(
            FormationBounds::new(&profile, &graph, 9)
                .ceiling(&dag)
                .is_err()
        );
        dag.nodes[0]
            .residency
            .as_mut()
            .unwrap()
            .local_bytes_per_thread = 4;
        assert!(bounds.ceiling(&dag).is_err());
    }

    #[test]
    fn formation_floor_retains_sound_bound_with_unresolved_load_sectors() {
        let spec = crate::planner::tests::test_spec(16., 500.);
        let profile = DevicePhysics::test_fixture(&spec, |svc| {
            use seismic_operand::PhysicalService::*;
            match svc {
                DramRead => Ok(500.0),
                VectorF32 => Ok(16_000.0),
                Launch => Ok(2_000.0),
                _ => Ok(1000.0),
            }
        })
        .unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let bounds = FormationBounds::new(&profile, &graph, 1);

        let formed = DagLaunchNode {
            id: "fast_formed".into(),
            launch: PhysicalCandidateSpec {
                id: "fast_formed".into(),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [256, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 32,
                union_tax_extra_regs: 0,
                compute: crate::planner::ComputeDemand::vector_fp32(1e6),
                link_us: 0.,
                global_bytes: 1_000_000, // 2.0 us DRAM + 2.0 us launch = 4.0 us
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: Default::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(0),
                launch_count: 1,
            },
            residency: Some(FormedKernelResources {
                emission: BarrierEmission::Generated(BarrierSites::default()),
                block_threads: 128,
                registers_per_thread: 32,
                local_bytes_per_thread: 0,
                static_shared_bytes: 0,
                dynamic_shared_bytes: 0,
                max_blocks_per_sm: std::num::NonZeroU32::new(4).unwrap(),
            }),
        };
        let witness = bounds
            .ceiling(&DagPlanCandidate {
                id: "witness".into(),
                nodes: vec![formed.clone()],
                edges: Vec::new(),
                exchanges: Vec::new(),
            })
            .unwrap();

        // A heavy split-K candidate with `global_load_sector_bytes = EventDemand::Unresolved`
        // must keep its strictly positive `dram_bytes + launch_us` lower bound (never 0.0)
        // and be pruned against the faster formed witness.
        let mut heavy_split_k = formed.clone();
        heavy_split_k.id = "split_k_heavy".into();
        heavy_split_k.residency = None;
        heavy_split_k.launch.global_bytes = 5_000_000; // 10.0 us DRAM + 2.0 us launch = 12.0 us > 4.0 us
        heavy_split_k.launch.instruction_demand.global_load_sector_bytes = EventDemand::Unresolved;
        let heavy_floor = bounds.node(&heavy_split_k);
        assert!(
            heavy_floor.lower_us() > 10.0,
            "unresolved load sectors must not collapse formation floor to 0.0 (got {})",
            heavy_floor.lower_us()
        );
        assert!(heavy_floor.strictly_slower_than(&witness));

        // Even an already-formed node with unresolved load sectors retains its sound lower bound.
        let mut heavy_formed = heavy_split_k.clone();
        heavy_formed.residency = formed.residency;
        let heavy_formed_floor = bounds.node(&heavy_formed);
        assert!(heavy_formed_floor.lower_us() > 10.0);
        assert!(heavy_formed_floor.strictly_slower_than(&witness));

        // A genuinely potentially faster candidate with unresolved load sectors is NEVER pruned.
        let mut faster_split_k = heavy_split_k.clone();
        faster_split_k.id = "split_k_fast".into();
        faster_split_k.launch.global_bytes = 500_000; // 1.0 us DRAM + 2.0 us launch = 3.0 us < 4.0 us
        let faster_floor = bounds.node(&faster_split_k);
        assert!(faster_floor.lower_us() > 0.0);
        assert!(!faster_floor.strictly_slower_than(&witness));

        // Exact `global_load_sector_bytes` must remain untouched in the lower bound
        // (never dropped when already proven exact!).
        let mut exact_sectors = formed.clone();
        exact_sectors.residency = None;
        exact_sectors.launch.instruction_demand.global_load_sector_bytes =
            EventDemand::Exact(20_000_000); // 20.0 us LSU at 1000 GB/s + 2.0 us launch = 22.0 us
        let exact_floor = bounds.node(&exact_sectors);
        assert!(
            (exact_floor.lower_us() - 22.0).abs() < 1e-9,
            "Exact load sectors must be preserved in formation floor, got {}",
            exact_floor.lower_us()
        );

        // Soundness across every admissible completion (including ties):
        // LB <= reconciled_cost for every realized sector count, CTA residency, and barrier count,
        // and ties (`lower_us == upper_us`) are never pruned.
        let mut tie_split_k = formed.clone();
        tie_split_k.id = "split_k_tie".into();
        tie_split_k.residency = None;
        tie_split_k.launch.instruction_demand.global_load_sector_bytes = EventDemand::Unresolved;
        let tie_floor = bounds.node(&tie_split_k);
        assert_eq!(tie_floor.lower_us(), witness.upper_us);
        assert!(!tie_floor.strictly_slower_than(&witness), "exact tie must be retained");
        for realized_sectors in [0u64, 500_000, 5_000_000, 25_000_000] {
            for ctas in [1u32, 4, 8] {
                for barriers in [0u32, 4] {
                    let mut completed = tie_split_k.clone();
                    completed.launch.instruction_demand.global_load_sector_bytes =
                        EventDemand::Exact(realized_sectors);
                    completed.launch.dynamic_barriers_per_cta = EventDemand::Exact(u64::from(barriers));
                    completed.residency = Some(FormedKernelResources {
                        emission: BarrierEmission::Generated(BarrierSites {
                            workgroup: u32::from(barriers > 0),
                            ..Default::default()
                        }),
                        block_threads: 128,
                        registers_per_thread: 32,
                        local_bytes_per_thread: 0,
                        static_shared_bytes: 0,
                        dynamic_shared_bytes: 0,
                        max_blocks_per_sm: std::num::NonZeroU32::new(ctas).unwrap(),
                    });
                    let reconciled = bounds
                        .ceiling(&DagPlanCandidate {
                            id: "reconciled".into(),
                            nodes: vec![completed],
                            edges: Vec::new(),
                            exchanges: Vec::new(),
                        })
                        .unwrap();
                    assert!(
                        tie_floor.lower_us() <= reconciled.upper_us,
                        "formation floor {} exceeded reconciled cost {} (sectors={realized_sectors}, ctas={ctas}, barriers={barriers})",
                        tie_floor.lower_us(),
                        reconciled.upper_us,
                    );
                }
            }
        }

        // Exhaustive cold-vs-pruned winner/tie-set comparison across a split-K family
        // (including two tied winners and dominated high-S splits with unresolved sectors).
        let split_family: Vec<(usize, DagLaunchNode, u64)> = [
            (0, 2_000_000u64, 0u64), // S=1 (formed seed): 4+2 = 6 us
            (1, 1_000_000, 500_000), // S=2 (winner tie A): 2+2 = 4 us
            (2, 1_000_000, 1_000_000), // S=3 (winner tie B): 2+2 = 4 us
            (3, 1_500_000, 2_000_000), // S=4: 3+2 = 5 us (worse than 4 us, survives against 6 us seed)
            (4, 3_500_000, 3_000_000), // S=5: 7+2 = 9 us (pruned immediately against 6 us seed!)
            (5, 5_000_000, 4_000_000), // S=6: 10+2 = 12 us (pruned immediately!)
            (6, 8_000_000, 6_000_000), // S=8: 16+2 = 18 us (pruned immediately!)
        ]
        .into_iter()
        .map(|(idx, bytes, true_sectors)| {
            let mut node = formed.clone();
            node.id = format!("split_{idx}");
            node.residency = None;
            node.launch.global_bytes = bytes;
            node.launch.instruction_demand.global_load_sector_bytes = EventDemand::Unresolved;
            (idx, node, true_sectors)
        })
        .collect();

        let form = |node: &DagLaunchNode, true_sectors: u64| {
            let mut f = node.clone();
            f.residency = formed.residency;
            f.launch.instruction_demand.global_load_sector_bytes = EventDemand::Exact(true_sectors);
            bounds
                .ceiling(&DagPlanCandidate {
                    id: f.id.clone(),
                    nodes: vec![f],
                    edges: Vec::new(),
                    exchanges: Vec::new(),
                })
                .unwrap()
        };

        // Cold exhaustive evaluation (no pruning).
        let cold_costs: Vec<(usize, f64)> = split_family
            .iter()
            .map(|(idx, node, sec)| (*idx, form(node, *sec).upper_us))
            .collect();
        let cold_min = cold_costs.iter().map(|(_, c)| *c).fold(f64::INFINITY, f64::min);
        let cold_winners: Vec<usize> = cold_costs
            .iter()
            .filter(|(_, c)| *c == cold_min)
            .map(|(i, _)| *i)
            .collect();
        assert_eq!(cold_winners, vec![1, 2]);

        // Pruned branch-and-bound evaluation starting from S=1 seed.
        let mut best = form(&split_family[0].1, split_family[0].2);
        let mut pruned_winners = vec![0usize];
        let mut pruned_count = 0usize;
        for (idx, node, sec) in &split_family[1..] {
            if bounds.node(node).strictly_slower_than(&best) {
                pruned_count += 1;
                continue;
            }
            let formed_cand = form(node, *sec);
            if formed_cand.upper_us < best.upper_us {
                best = formed_cand;
                pruned_winners.clear();
                pruned_winners.push(*idx);
            } else if formed_cand.upper_us == best.upper_us {
                pruned_winners.push(*idx);
            }
        }
        assert!(pruned_count >= 3, "dominated split-K tail must be pruned (pruned={pruned_count})");
        assert_eq!(pruned_winners, cold_winners, "pruned winner/tie set must exactly match cold exhaustive search");
    }

    #[test]
    fn formation_floor_sequential_internal_edges_sum_span_and_stay_sound() {
        let spec = crate::planner::tests::test_spec(16., 500.);
        let profile = DevicePhysics::test_fixture(&spec, |svc| {
            use seismic_operand::PhysicalService::*;
            match svc {
                DramRead => Ok(500.0),
                VectorF32 => Ok(16_000.0),
                Launch => Ok(2_000.0),
                _ => Ok(1000.0),
            }
        })
        .unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let bounds = FormationBounds::new(&profile, &graph, 1);

        let make_node = |id: &str, global_bytes: u64, vector_flops: f64| DagLaunchNode {
            id: id.into(),
            launch: PhysicalCandidateSpec {
                id: id.into(),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [256, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 32,
                union_tax_extra_regs: 0,
                compute: crate::planner::ComputeDemand::vector_fp32(vector_flops),
                link_us: 0.,
                global_bytes,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: Default::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(0),
                launch_count: 1,
            },
            residency: None,
        };

        // partial: 2.0 us launch + 4.0 us DRAM = 6.0 us
        let partial = make_node("partial", 2_000_000, 1e6);
        // merge:   2.0 us launch + 1.5 us DRAM = 3.5 us
        let merge = make_node("merge", 750_000, 1e6);

        let partial_floor = bounds.node(&partial);
        let merge_floor = bounds.node(&merge);
        let parallel = partial_floor.combine(merge_floor);
        let edges = vec![DagMaterializationEdge::ordering(0, 1)];
        let region = RegionPrice {
            name: "split_k_region".into(),
            label: "contract_split_k",
            launches: vec![partial.clone(), merge.clone()],
            exchange: None,
            continuation: crate::planning::providers::ContinuationSignature::global_row_major(
                None,
                4,
                &Default::default(),
            ),
            effects: crate::planning::providers::EffectBarrierContract::from_fences(
                &[],
                false,
                false,
            ),
            internal_edges: edges.clone(),
            internal_global_bytes: 0,
        };
        let sequential = bounds.region(&region);

        let expected_span = down(partial_floor.span() + merge_floor.span());
        assert_eq!(
            sequential.span(),
            expected_span,
            "sequential partial -> merge must sum span_us via after"
        );
        assert!(
            sequential.span() > parallel.span(),
            "sequential span ({}) must be strictly tighter than parallel max ({})",
            sequential.span(),
            parallel.span(),
        );
        assert!(
            sequential.lower_us() > parallel.lower_us(),
            "sequential lower_us ({}) must be strictly tighter than parallel ({})",
            sequential.lower_us(),
            parallel.lower_us(),
        );
        // Service sums across both launches are preserved identically.
        assert_eq!(sequential.services, parallel.services);
        assert_eq!(sequential.terms, parallel.terms);

        // Soundness: sequential lower bound never exceeds actual DAG makespan
        // for any loaded completion of partial -> merge.
        for ctas in [1u32, 4, 8] {
            for barriers in [0u32, 2] {
                let mut p_formed = partial.clone();
                let mut m_formed = merge.clone();
                let res = Some(FormedKernelResources {
                    emission: BarrierEmission::Generated(BarrierSites {
                        workgroup: u32::from(barriers > 0),
                        ..Default::default()
                    }),
                    block_threads: 128,
                    registers_per_thread: 32,
                    local_bytes_per_thread: 0,
                    static_shared_bytes: 0,
                    dynamic_shared_bytes: 0,
                    max_blocks_per_sm: std::num::NonZeroU32::new(ctas).unwrap(),
                });
                p_formed.residency = res;
                m_formed.residency = res;
                p_formed.launch.dynamic_barriers_per_cta = EventDemand::Exact(u64::from(barriers));
                m_formed.launch.dynamic_barriers_per_cta = EventDemand::Exact(u64::from(barriers));

                let dag = DagPlanCandidate {
                    id: "split_k_dag".into(),
                    nodes: vec![p_formed, m_formed],
                    edges: edges.clone(),
                    exchanges: Vec::new(),
                };
                let witness = bounds.ceiling(&dag).unwrap();
                assert!(
                    sequential.lower_us() <= witness.upper_us,
                    "sequential floor {} exceeded actual DAG makespan {} (ctas={ctas}, barriers={barriers})",
                    sequential.lower_us(),
                    witness.upper_us,
                );
                assert!(
                    !sequential.strictly_slower_than(&witness),
                    "sequential floor must never prune its own exact completion",
                );
            }
        }

        // Exact topological critical path on a diamond DAG with non-forward edge indices:
        // node 2 (root, 5 us) -> node 0 (branch A, 2.5 us) -> node 3 (sink, 3 us)
        // node 2 (root, 5 us) -> node 1 (branch B, 4 us)   -> node 3 (sink, 3 us)
        // Critical path: 2 -> 1 -> 3 = 5 + 4 + 3 = 12 us.
        let n0 = make_node("branch_a", 250_000, 1e6); // 2.0 + 0.5 = 2.5 us
        let n1 = make_node("branch_b", 1_000_000, 1e6); // 2.0 + 2.0 = 4.0 us
        let n2 = make_node("root", 1_500_000, 1e6); // 2.0 + 3.0 = 5.0 us
        let n3 = make_node("sink", 500_000, 1e6); // 2.0 + 1.0 = 3.0 us
        let diamond_edges = vec![
            DagMaterializationEdge::ordering(2, 0),
            DagMaterializationEdge::ordering(2, 1),
            DagMaterializationEdge::ordering(0, 3),
            DagMaterializationEdge::ordering(1, 3),
        ];
        let diamond_nodes = vec![n0, n1, n2, n3];
        let diamond_floor = bounds.launches(&diamond_nodes, &diamond_edges);
        let expected_diamond_span = down(
            bounds.node(&diamond_nodes[3]).span()
                + down(bounds.node(&diamond_nodes[1]).span() + bounds.node(&diamond_nodes[2]).span()),
        );
        assert_eq!(diamond_floor.span(), expected_diamond_span);

        let formed_res = Some(FormedKernelResources {
            emission: BarrierEmission::Generated(BarrierSites::default()),
            block_threads: 128,
            registers_per_thread: 32,
            local_bytes_per_thread: 0,
            static_shared_bytes: 0,
            dynamic_shared_bytes: 0,
            max_blocks_per_sm: std::num::NonZeroU32::new(4).unwrap(),
        });
        let diamond_dag = DagPlanCandidate {
            id: "diamond".into(),
            nodes: diamond_nodes
                .into_iter()
                .map(|mut node| {
                    node.residency = formed_res;
                    node
                })
                .collect(),
            edges: diamond_edges,
            exchanges: Vec::new(),
        };
        let diamond_witness = bounds.ceiling(&diamond_dag).unwrap();
        assert!(diamond_floor.lower_us() <= diamond_witness.upper_us);
        assert!(!diamond_floor.strictly_slower_than(&diamond_witness));

        // 2-node reverse edge (1 -> 0) fast path matches sequential sum as well.
        let reversed_two = bounds.launches(
            &[merge.clone(), partial.clone()],
            &[DagMaterializationEdge::ordering(1, 0)],
        );
        assert_eq!(reversed_two.span(), expected_span);
        assert_eq!(reversed_two.services, sequential.services);

        // Fail closed on invalid, self-loop, and cyclic internal edges.
        let cases: &[(&str, Vec<DagLaunchNode>, Vec<DagMaterializationEdge>)] = &[
            (
                "1-node self-loop",
                vec![partial.clone()],
                vec![DagMaterializationEdge::ordering(0, 0)],
            ),
            (
                "2-node out-of-range",
                vec![partial.clone(), merge.clone()],
                vec![DagMaterializationEdge::ordering(0, 2)],
            ),
            (
                "2-node self-loop",
                vec![partial.clone(), merge.clone()],
                vec![DagMaterializationEdge::ordering(1, 1)],
            ),
            (
                "2-node cycle",
                vec![partial.clone(), merge.clone()],
                vec![
                    DagMaterializationEdge::ordering(0, 1),
                    DagMaterializationEdge::ordering(1, 0),
                ],
            ),
            (
                "3-node cycle",
                vec![partial.clone(), merge.clone(), partial.clone()],
                vec![
                    DagMaterializationEdge::ordering(0, 1),
                    DagMaterializationEdge::ordering(1, 2),
                    DagMaterializationEdge::ordering(2, 0),
                ],
            ),
        ];
        for (label, nodes, bad_edges) in cases {
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = bounds.launches(nodes, bad_edges);
            }))
            .is_err();
            assert!(panicked, "expected fail-closed panic for {label}");
        }
    }

    #[test]
    fn formation_floor_drops_replay_and_possible_reuse_on_discrete_l2_tier() {
        let spec = crate::planner::tests::test_spec(16., 500.);
        let profile = DevicePhysics::test_fixture(&spec, |svc| {
            use seismic_operand::PhysicalService::*;
            match svc {
                DramRead => Ok(500.0),
                L2Read => Ok(2000.0),
                VectorF32 => Ok(16_000.0),
                Launch => Ok(2_000.0),
                _ => Ok(1000.0),
            }
        })
        .unwrap();
        let graph = default_resource_graph_for_device(&profile);
        assert!(graph.has_distinct_l2());
        let bounds = FormationBounds::new(&profile, &graph, 1);

        let formed_res = Some(FormedKernelResources {
            emission: BarrierEmission::Generated(BarrierSites::default()),
            block_threads: 128,
            registers_per_thread: 32,
            local_bytes_per_thread: 0,
            static_shared_bytes: 0,
            dynamic_shared_bytes: 0,
            max_blocks_per_sm: std::num::NonZeroU32::new(4).unwrap(),
        });
        let replay_node = DagLaunchNode {
            id: "replay_kernel".into(),
            launch: PhysicalCandidateSpec {
                id: "replay_kernel".into(),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [256, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 32,
                union_tax_extra_regs: 0,
                compute: crate::planner::ComputeDemand::vector_fp32(1e4),
                link_us: 0.,
                global_bytes: 2_000_000,
                l2_bytes: 0,
                repeated_read_bytes: 4_000_000,
                instruction_demand: crate::planner::InstructionDemand {
                    possible_reuse_bytes: 1_000_000,
                    ..Default::default()
                },
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(0),
                launch_count: 1,
            },
            residency: formed_res,
        };
        let dag = DagPlanCandidate {
            id: "replay_dag".into(),
            nodes: vec![replay_node.clone()],
            edges: Vec::new(),
            exchanges: Vec::new(),
        };
        let floor = bounds.node(&replay_node);
        let (replay_low, replay_high) = dag.replay_bounds_us(&profile, &graph, 1).unwrap();
        // Dropped replay lower bound (1 MB first-touch at 500 GB/s = 2 us + 2 us launch = 4 us)
        // must remain strictly positive and never exceed the replay lower envelope.
        assert!(floor.lower_us() > 0.0);
        assert!(
            floor.lower_us() <= replay_low + 1e-9,
            "formation floor {} exceeded replay lower bound {}",
            floor.lower_us(),
            replay_low
        );
        assert!(replay_low <= replay_high);
        // Unloaded replay node must satisfy the exact same sound lower bound.
        let mut pending = replay_node;
        pending.residency = None;
        let pending_floor = bounds.node(&pending);
        assert!(pending_floor.lower_us() > 0.0);
        assert!(pending_floor.lower_us() <= replay_low + 1e-9);
    }
}
