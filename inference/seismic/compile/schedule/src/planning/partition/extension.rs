//! Incremental diagnostic observations. All alternatives still carry the
//! original link needed to reconstruct the exact winning DAG. The cache
//! lives for a single edge between two cuts. Only prefixes sharing every
//! live wire, publication and ordered consumer can reuse a transition.
use super::*;

#[derive(Debug)]
pub(super) struct Projection {
    class: usize,
    depth: usize,
    live: Vec<usize>,
    bytes: u64,
    count: usize,
    cost: DagCriticalPathCost,
}

impl Projection {
    pub(super) fn retain(
        classes: &mut HashMap<Vec<ProducerInterface>, usize>,
        state: &mut PrefixSearchState<'_>,
    ) -> Box<Self> {
        let live = state.live_producers.iter().map(|p| p.region).collect();
        let next = classes.len();
        let class = *classes
            .entry(
                state
                    .live_producers
                    .drain(..)
                    .map(|p| p.interface)
                    .collect(),
            )
            .or_insert(next);
        let depth = state.parent.as_ref().map_or(1, |p| {
            p.branches
                .projection
                .as_ref()
                .map_or_else(|| p.regions().len() + 1, |q| q.depth + 1)
        });
        Box::new(Self {
            class,
            live,
            depth,
            bytes: state.materialized_bytes,
            count: state.total_launch_count,
            cost: state.cost.clone(),
        })
    }
}

enum Source {
    Parent(usize),
    New(Vec<usize>),
}

pub(super) struct Transition {
    extension: crate::planner::LaunchExtension,
    outputs: Vec<(ProducerInterface, Source)>,
    bytes: u64,
    count: usize,
}

#[derive(Default)]
pub(super) struct Transitions(HashMap<(usize, AlternativeId), Transition>);

impl Transitions {
    pub(super) fn extend<'a>(
        &self,
        parent: &Rc<PrefixLink<'a>>,
        choice: SelectedRegionChoice<'a>,
    ) -> Option<PrefixSearchState<'a>> {
        let previous = parent.branches.projection.as_ref()?;
        let step = self.0.get(&(previous.class, choice.alternative_id))?;
        let mut cost = step.extension.evaluate(&previous.cost);
        let parent_sources = match &previous.cost.jackson {
            crate::planner::makespan::PrefixJacksonState::Priced(j) => {
                let srcs = j
                    .exact_source_sinks(previous.live.len())
                    .expect("priced Projection must retain exact live_sinks");
                Some((j.launches(), srcs.to_vec()))
            }
            crate::planner::makespan::PrefixJacksonState::Unpriced => None,
        };
        let mut new_live_sinks = parent_sources
            .as_ref()
            .map(|_| Vec::with_capacity(step.outputs.len()));
        let mut live_producers = Vec::with_capacity(step.outputs.len());
        let mut times = Vec::with_capacity(step.outputs.len());

        for (interface, source) in &step.outputs {
            let (region, ready) = match source {
                Source::Parent(i) => {
                    if let (Some(dst), Some((_, srcs))) = (&mut new_live_sinks, &parent_sources) {
                        dst.push(srcs[*i].clone());
                    }
                    (previous.live[*i], previous.cost.earliest_finish_us[*i])
                }
                Source::New(sinks) => {
                    if let (Some(dst), Some((base, _))) = (&mut new_live_sinks, &parent_sources) {
                        dst.push(sinks.iter().map(|&i| base + i).collect());
                    }
                    (
                        previous.depth,
                        sinks
                            .iter()
                            .map(|&i| cost.earliest_finish_us[i])
                            .fold(0., f64::max),
                    )
                }
            };
            live_producers.push(LiveProducer {
                region,
                interface: interface.clone(),
                sinks: vec![times.len()],
            });
            times.push(ready);
        }
        if let Some(live_sinks) = new_live_sinks {
            cost.set_live_sinks(live_sinks);
        }
        cost.earliest_finish_us = times;
        Some(PrefixSearchState {
            parent: Some(parent.clone()),
            queries: parent.queries.extend(choice.info),
            regions: vec![choice],
            dag: DagPlanCandidate {
                id: String::new(),
                nodes: vec![],
                edges: vec![],
                exchanges: vec![],
            },
            cost,
            materialized_bytes: previous.bytes.saturating_add(step.bytes),
            total_launch_count: previous.count.saturating_add(step.count),
            region_launch_ranges: vec![],
            live_producers,
        })
    }

    pub(super) fn learn(&mut self, state: &PrefixSearchState<'_>, prices: &mut LaunchPrices<'_>) {
        let Some(parent) = state.parent.as_ref() else {
            return;
        };
        let Some(previous) = &parent.branches.projection else {
            return;
        };
        let (base, _) = *state.region_launch_ranges.last().unwrap();
        let ranges = previous
            .live
            .iter()
            .map(|&i| state.region_launch_ranges[i])
            .collect::<Vec<_>>();
        let Some(extension) = prices.extension(&state.dag, base, &ranges) else {
            return;
        };
        let outputs = state
            .live_producers
            .iter()
            .map(|p| {
                let source = if p.region == previous.depth {
                    Source::New(p.sinks.iter().map(|i| i - base).collect())
                } else {
                    Source::Parent(
                        previous
                            .live
                            .binary_search(&p.region)
                            .expect("a prior publication stays live"),
                    )
                };
                (p.interface.clone(), source)
            })
            .collect();
        let choice = *state.regions.last().unwrap();
        let count = state.dag.nodes[base..].iter().fold(0usize, |n, node| {
            n.saturating_add(node.launch.launch_count.max(1) as usize)
        });

        let bytes = state
            .materialized_bytes
            .checked_sub(previous.bytes)
            .expect("extension retains previously materialized wires");
        self.0.insert(
            (previous.class, choice.alternative_id),
            Transition {
                extension,
                outputs,
                bytes,
                count,
            },
        );
        #[cfg(debug_assertions)]
        {
            let fast = self.extend(parent, choice).unwrap();
            assert_eq!(fast.cost.service_load, state.cost.service_load);
            assert_eq!(fast.cost.total_work_us, state.cost.total_work_us);
            assert_eq!(fast.cost.critical_path_us, state.cost.critical_path_us);
            assert_eq!(fast.cost.effective_wall_us, state.cost.effective_wall_us);
            assert_eq!(fast.total_launch_count, state.total_launch_count);
            for (a, b) in fast.live_producers.iter().zip(&state.live_producers) {
                assert_eq!(a.readiness_us(&fast.cost), b.readiness_us(&state.cost));
            }
        }
    }
}
