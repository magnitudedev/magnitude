//! What a device's recorded graphs hold in memory beyond its allocations,
//! as it follows from what the graphs are made of.
//!
//! A backend that replays sealed submissions records each as a graph: a
//! CUDA graph instantiated by the driver, Vulkan secondary command buffers
//! with their launches' argument blocks, a Metal schedule. What a set of
//! graphs is made of is its [`GraphCensus`]; what a device holds for a
//! census is its [`GraphCost`], which the backend measures once per device
//! where the memory is the driver's ([`GraphCost::Pooled`],
//! [`GraphCost::Chunked`]) and states as none where recording holds no
//! device memory.

use seismic_lang::registry::BackendName;

/// The physical argument allocation shared by the Vulkan recorder and its census.
pub const VULKAN_ARGUMENT_CHUNK_BYTES: u64 = 256 << 10;

/// The argument bytes one launch's arguments hold in a recorded graph's
/// memory on `backend`, of `buffers` bound buffers and `words` bytes of
/// argument words, in the one layout the backend records them in.
///
/// - Vulkan writes an argument block: each buffer's and the scalar
///   results' address, then the words, from a 16-byte aligned start.
/// - A CUDA graph's memory does not follow its kernels' parameters: on an
///   RTX 3090, chains of 4,096 nodes of one word, of 1,040 bytes and of
///   4 KiB of parameters took 28 to 30 MiB alike
///   (`seismic-cuda` `graph_memory_probe`).
/// - Metal and the CPU record no arguments.
pub const fn argument_bytes(backend: BackendName, buffers: u64, words: u64) -> u64 {
    match backend {
        BackendName::Vulkan => (8 * (buffers + 1) + words).next_multiple_of(16),
        BackendName::Cuda | BackendName::Metal | BackendName::Cpu => 0,
    }
}

/// What a set of recorded graphs is made of, as far as their memory follows
/// it: the graphs, their launches, and every launch's argument bytes in the
/// backend's layout, with the largest one launch's. A set's census adds its members' (the largest
/// one's is theirs at most).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GraphCensus {
    pub graphs: u64,
    pub launches: u64,
    pub arguments: u64,
    pub largest: u64,
}

impl GraphCensus {
    /// One launch of `arguments` argument bytes, in no graph of its own: a
    /// graph's launches add up to its census, and the graph is
    /// [`Self::graph`].
    pub fn launch(arguments: u64) -> Self {
        Self {
            graphs: 0,
            launches: 1,
            arguments,
            largest: arguments,
        }
    }

    /// A graph of `launches`' census.
    pub fn graph(launches: Self) -> Option<Self> {
        Some(Self {
            graphs: launches.graphs.checked_add(1)?,
            ..launches
        })
    }

    /// The census of both sets.
    pub fn plus(self, other: Self) -> Option<Self> {
        Some(Self {
            graphs: self.graphs.checked_add(other.graphs)?,
            launches: self.launches.checked_add(other.launches)?,
            arguments: self.arguments.checked_add(other.arguments)?,
            largest: self.largest.max(other.largest),
        })
    }

    /// The census of what is left of this set without `other`, one of its
    /// parts (a part's largest launch stays this set's bound).
    pub fn minus(self, other: Self) -> Option<Self> {
        Some(Self {
            graphs: self.graphs.checked_sub(other.graphs)?,
            launches: self.launches.checked_sub(other.launches)?,
            arguments: self.arguments.checked_sub(other.arguments)?,
            largest: self.largest,
        })
    }

    /// The census of `count` sets of this one.
    pub fn times(self, count: u64) -> Option<Self> {
        Some(Self {
            graphs: self.graphs.checked_mul(count)?,
            launches: self.launches.checked_mul(count)?,
            arguments: self.arguments.checked_mul(count)?,
            largest: if count == 0 { 0 } else { self.largest },
        })
    }

    /// A census no less than either, term by term: what one of two sets
    /// holds at most.
    pub fn most(self, other: Self) -> Self {
        Self {
            graphs: self.graphs.max(other.graphs),
            launches: self.launches.max(other.launches),
            arguments: self.arguments.max(other.arguments),
            largest: self.largest.max(other.largest),
        }
    }

    /// Whether this set is no more than `bound` in every term: its memory
    /// is then no more than the bound's under any [`GraphCost`].
    pub fn within(self, bound: Self) -> bool {
        self.graphs <= bound.graphs
            && self.launches <= bound.launches
            && self.arguments <= bound.arguments
            && self.largest <= bound.largest
    }
}

/// What a family's graphs hold with launches in flight ([`Self::held`]):
/// the graphs it keeps live for each launch in flight (`pinned`), each a
/// decode launch's; the union of every launch's, each layout's for the most
/// runs of it any one launch makes; and what a chain of launches replays
/// beyond each launch's own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaunchGraphs {
    pub pinned: GraphCensus,
    pub union: GraphCensus,
    /// A chain of `k + 2` launches' graphs beyond each launch's own, at
    /// `k`: the further runs of the graphs it runs once a group, where one
    /// graph serves one run of its shape a submission. Empty where none.
    pub chained: Vec<GraphCensus>,
}

/// One graph a family's launches replay (a layout's, or a plan's sealed
/// alone): what recording it takes, the runs of it the family keeps live
/// for each launch in flight (the most any one of its decode launches
/// makes), and the most runs of it any one of its launches makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchedGraph {
    pub graph: GraphCensus,
    pub pinned_runs: u64,
    pub runs: u64,
}

impl LaunchGraphs {
    /// What a family of `graphs` holds, with `chained` its chains' further
    /// graphs: its pinned graphs, each graph for its pinned runs, all of
    /// them resident at once for each launch in flight (`record_decode`),
    /// so their sum; and its union, each graph for the most runs any one
    /// launch makes. The one computation of a family's census, from the
    /// graphs its plans are sealed into, for the planner's charge and the
    /// sealed family's alike. None on overflow.
    pub fn of(graphs: impl IntoIterator<Item = LaunchedGraph>, chained: Vec<GraphCensus>) -> Option<Self> {
        let (mut pinned, mut union) = (GraphCensus::default(), GraphCensus::default());
        for LaunchedGraph { graph, pinned_runs, runs } in graphs {
            assert!(pinned_runs <= runs, "a pinned graph is one the family's launches run");
            pinned = pinned.plus(graph.times(pinned_runs)?)?;
            union = union.plus(graph.times(runs)?)?;
        }
        Some(Self { pinned, union, chained })
    }

    /// A serial submission needs every pinned graph and room for one
    /// unpinned graph. Reserve the largest unpinned graph in each dimension.
    /// Returns `None` on overflow.
    pub fn of_serial(graphs: impl IntoIterator<Item = LaunchedGraph>) -> Option<Self> {
        let (mut pinned, mut max_unpinned) = (GraphCensus::default(), GraphCensus::default());
        for LaunchedGraph { graph, pinned_runs, runs } in graphs {
            assert!(pinned_runs <= runs, "a pinned graph is one the family's launches run");
            assert!(runs <= 1, "a serial family's launch runs at most one graph");
            pinned = pinned.plus(graph.times(pinned_runs)?)?;
            if pinned_runs < runs {
                max_unpinned = max_unpinned.most(graph);
            }
        }
        let union = pinned.plus(max_unpinned)?;
        Some(Self { pinned, union, chained: Vec::new() })
    }

    /// What the family holds with `launches` launches in flight: the
    /// union, within which any one launch's graphs are whatever its class,
    /// so every submission fits; beside it each other launch's pinned
    /// graphs, so a decode launch in flight with others records no graph it
    /// once recorded; and what a chain of them replays beyond each launch's
    /// own (`chained`), the longest chain's past it. Two instances of one
    /// shape arise only from two runs of it in one submission, which the
    /// union and `chained` count, or from the pinned graphs: outside a chain
    /// a submission runs one launch (`ExecutorDomain::submit_chain`), each
    /// priming its own (`submit_head`), and a run that finds no idle
    /// instance of its shape drains the device before it chooses again
    /// (`Replays::record`'s prepare; on CUDA `cuda::record_run`), so a
    /// launch beside another needs no instance of its own. The pinned
    /// graphs are within this, as a graph's union runs are no fewer than
    /// its pinned runs, so no release ever takes them. A second prompt
    /// launch in flight still fits, releasing graphs only the first
    /// replays, which then record again. None without a launch, none on
    /// overflow.
    pub fn held(&self, launches: u64) -> Option<GraphCensus> {
        self.held_with_decode(launches, launches)
    }

    /// What the family holds with `launches` launches in flight where only
    /// `decode_flights` (`<= launches`) are decode-capable (floor) flights
    /// that pin `pinned`, and the remaining `launches - decode_flights` slots
    /// serve prefill chains only and never run decode.
    pub fn held_with_decode(&self, launches: u64, decode_flights: u64) -> Option<GraphCensus> {
        assert!(decode_flights <= launches, "decode flights cannot exceed total launches");
        let chained = match launches {
            0 => return Some(GraphCensus::default()),
            1 => GraphCensus::default(),
            launches => usize::try_from(launches - 2)
                .ok()
                .and_then(|at| self.chained.get(at).or(self.chained.last()))
                .copied()
                .unwrap_or_default(),
        };
        let extra_decode = decode_flights.saturating_sub(1);
        self.pinned.times(extra_decode)?.plus(self.union)?.plus(chained)
    }

    /// Whether every term is within `bound`'s: what it holds at any count
    /// of launches, and what it pins, is then within what `bound` does.
    pub fn within(&self, bound: &Self) -> bool {
        self.pinned.within(bound.pinned)
            && self.union.within(bound.union)
            && self.chained.len() == bound.chained.len()
            && self.chained.iter().zip(&bound.chained).all(|(chained, bound)| chained.within(*bound))
    }
}

/// The memory a set of recorded graphs holds, by the storage it is in:
/// device memory beyond the device's allocations (driver memory), and
/// upload storage the backend allocates for them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphBytes {
    pub device: u64,
    pub upload: u64,
}

impl GraphBytes {
    /// What `self` holds beyond `held`, in each storage.
    pub fn beyond(self, held: Self) -> Self {
        Self {
            device: self.device.saturating_sub(held.device),
            upload: self.upload.saturating_sub(held.upload),
        }
    }
}

/// What one device's recorded graphs hold for their census. It serializes
/// as its kind and its terms, which is how it enters an identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphCost {
    /// Recording holds no device memory: the CPU records nothing, and a
    /// Metal schedule is host data.
    None,
    /// A driver that instantiates every graph into memory of its own,
    /// taken from the device in `granule`-byte steps and kept for later
    /// graphs once a graph is destroyed (CUDA). Measured on the device, each
    /// an upper slope bound per graph executable and per kernel node for its
    /// parameters.
    Pooled { graph: u64, launch: u64, granule: u64 },
    /// A CUDA context prepared these graphs together but the holdings
    /// did not resolve a transferable slope. Allow only a provisional
    /// zero-increment attempt within this census. The live pool verifies
    /// actual growth under its lock before publication. Never reusable by
    /// another open, so this fails the record boundary in `applies_to`.
    CudaObserved { graphs: u64, launches: u64 },
    /// Command memory the driver takes per launch recorded, measured on the
    /// device, and argument blocks the backend packs into upload chunks of
    /// `chunk` bytes, a graph's own (Vulkan): a block never spans chunks,
    /// so each chunk a graph fills holds more than `chunk` less its largest
    /// block.
    Chunked { launch: u64, chunk: u64 },
}

impl GraphCost {
    /// Check evidence at the record boundary, including the actual recorder layout.
    pub fn applies_to(self, backend: BackendName) -> bool {
        match (backend, self) {
            (BackendName::Cpu | BackendName::Metal, Self::None) => true,
            (BackendName::Cuda, Self::Pooled { graph, launch, granule }) =>
                granule != 0 && graph != 0 && launch != 0,
            (BackendName::Vulkan, Self::Chunked { chunk, .. }) =>
                chunk == VULKAN_ARGUMENT_CHUNK_BYTES,
            _ => false,
        }
    }

    /// Budget for optional recording. A context-only attempt must prove
    /// zero incremental growth. Beyond its observed census it takes the
    /// direct path instead. Actual graph admission always uses `bytes`.
    pub fn reservation(self, census: GraphCensus) -> Option<GraphBytes> {
        match self {
            Self::CudaObserved { .. } => Some(GraphBytes::default()),
            _ => self.bytes(census),
        }
    }

    /// The storage held by this census, unless it exceeds a live witness,
    /// overflows or one
    /// launch's argument block is too large for a chunk.
    pub fn bytes(self, census: GraphCensus) -> Option<GraphBytes> {
        match self {
            Self::None => Some(GraphBytes::default()),
            Self::CudaObserved { graphs, launches } => {
                (census.graphs <= graphs && census.launches <= launches)
                    .then(GraphBytes::default)
            }
            Self::Pooled { graph, launch, granule } => {
                let device = census
                    .graphs
                    .checked_mul(graph)?
                    .checked_add(census.launches.checked_mul(launch)?)?
                    .checked_next_multiple_of(std::num::NonZeroU64::new(granule)?.get())?;
                Some(GraphBytes { device, upload: 0 })
            }
            Self::Chunked { launch, chunk } => {
                // Each chunk except a graph's last holds strictly more than
                // chunk - largest, or its successor's first block would fit.
                // Each new chunk needs at least one launch, even for a block
                // exactly the size of a chunk.
                let fill = std::num::NonZeroU64::new(chunk)?.get().checked_sub(census.largest)?.checked_add(1)?;
                let chunks = census.graphs.checked_add(census.arguments / fill)?.min(census.launches);
                Some(GraphBytes {
                    device: census.launches.checked_mul(launch)?,
                    upload: chunks.checked_mul(chunk)?,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn census(graphs: u64, launches: u64, arguments: u64, largest: u64) -> GraphCensus {
        GraphCensus { graphs, launches, arguments, largest }
    }

    /// A census adds its parts' terms and takes the larger largest launch;
    /// removing a part leaves the rest, and a set is within itself.
    #[test]
    fn launches_in_flight_hold_the_union_and_each_further_ones_pins() {
        let (small, large) = (census(1, 3, 0, 0), census(1, 10, 0, 0));
        let graph = |graph, pinned_runs| LaunchedGraph { graph, pinned_runs, runs: 1 };
        // No pin (a head's): every launch in flight within the union.
        let unpinned = LaunchGraphs::of([graph(small, 0), graph(large, 0)], Vec::new()).unwrap();
        assert_eq!(unpinned.pinned, GraphCensus::default());
        assert_eq!(unpinned.held(1), Some(census(2, 13, 0, 0)));
        assert_eq!(unpinned.held(2), Some(census(2, 13, 0, 0)));
        assert_eq!(unpinned.held(3), Some(census(2, 13, 0, 0)));
        // A pinned decode graph (the readout's): the union and each further
        // launch's pins.
        let pinned = LaunchGraphs::of([graph(small, 1), graph(large, 0)], Vec::new()).unwrap();
        assert_eq!(pinned.pinned, small);
        assert_eq!(pinned.held(2), Some(census(3, 16, 0, 0)));
        assert_eq!(pinned.held(3), Some(census(4, 19, 0, 0)));
        // Extra chain-only prefill slots beyond `decode_flights = 1` do not
        // add further copies of `pinned` decode graphs.
        assert_eq!(pinned.held_with_decode(1, 1), pinned.held(1));
        assert_eq!(pinned.held_with_decode(8, 1), pinned.held(1));
        assert_eq!(pinned.held_with_decode(8, 2), pinned.held(2));
        let chained = LaunchGraphs::of([graph(small, 1), graph(large, 0)], vec![census(1, 2, 0, 0)]).unwrap();
        assert_eq!(chained.held_with_decode(8, 1), Some(census(3, 15, 0, 0)));
        assert!(unpinned.within(&pinned) && !pinned.within(&unpinned));
    }

    #[test]
    fn serial_family_bounds_unpinned_graphs_by_the_single_largest() {
        let (small, medium, large) = (census(1, 3, 16, 16), census(1, 7, 32, 24), census(1, 10, 64, 32));
        let graph = |graph, pinned_runs| LaunchedGraph { graph, pinned_runs, runs: 1 };
        // All unpinned: holds only the single largest graph regardless of family size.
        let unpinned = LaunchGraphs::of_serial([graph(small, 0), graph(medium, 0), graph(large, 0)]).unwrap();
        assert_eq!(unpinned.pinned, GraphCensus::default());
        assert_eq!(unpinned.union, large);
        assert_eq!(unpinned.held(1), Some(large));
        assert_eq!(unpinned.held(3), Some(large));
        // Mixed pinned + unpinned: all pinned graphs per flight plus the single largest unpinned.
        let mixed = LaunchGraphs::of_serial([graph(small, 1), graph(medium, 0), graph(large, 0)]).unwrap();
        assert_eq!(mixed.pinned, small);
        assert_eq!(mixed.union, small.plus(large).unwrap());
        assert_eq!(mixed.held(1), Some(small.plus(large).unwrap()));
        assert_eq!(mixed.held(2), Some(small.times(2).unwrap().plus(large).unwrap()));
        // Serial census is strictly within the summed union census.
        let summed = LaunchGraphs::of([graph(small, 1), graph(medium, 0), graph(large, 0)], Vec::new()).unwrap();
        assert!(mixed.within(&summed) && !summed.within(&mixed));
    }

    #[test]
    fn a_census_adds_its_parts() {
        let first = GraphCensus::graph(GraphCensus::launch(40)).unwrap();
        let second = GraphCensus::graph(GraphCensus::launch(16).plus(GraphCensus::launch(24)).unwrap()).unwrap();
        let both = first.plus(second).unwrap();
        assert_eq!(both, census(2, 3, 80, 40));
        assert_eq!(both.minus(first).unwrap(), census(1, 2, 40, 40));
        assert_eq!(second.times(3).unwrap(), census(3, 6, 120, 24));
        assert!(first.within(both) && second.within(both) && !both.within(first));
        assert_eq!(first.most(second), census(1, 2, 40, 40));
    }

    /// Pooled memory is each term's measured cost, rounded up to the
    /// driver's granule once for the whole set.
    #[test]
    fn pooled_memory_rounds_the_set_to_its_granule() {
        let cost = GraphCost::Pooled { graph: 1000, launch: 300, granule: 4096 };
        // 2 graphs, 10 launches: 2000 + 3000 = 5000, to 8192.
        let bytes = cost.bytes(census(2, 10, 160, 16)).unwrap();
        assert_eq!(bytes, GraphBytes { device: 8192, upload: 0 });
        assert_eq!(GraphCost::None.bytes(census(2, 10, 160, 16)), Some(GraphBytes::default()));
    }

    #[test]
    fn cuda_observation_only_allows_attempts_within_the_live_census() {
        let cost = GraphCost::CudaObserved { graphs: 3, launches: 8 };
        assert!(!cost.applies_to(BackendName::Cuda));
        assert_eq!(cost.bytes(census(3, 8, 0, 0)), Some(GraphBytes::default()));
        assert_eq!(cost.bytes(census(4, 8, 0, 0)), None);
        assert_eq!(cost.reservation(census(4, 8, 0, 0)), Some(GraphBytes::default()));
        assert_eq!(cost.bytes(census(3, 9, 0, 0)), None);
    }

    #[test]
    fn graph_prices_require_evidence_for_the_backend() {
        let chunked = GraphCost::Chunked { launch: 0, chunk: VULKAN_ARGUMENT_CHUNK_BYTES };
        assert!(chunked.applies_to(BackendName::Vulkan));
        assert!(!chunked.applies_to(BackendName::Cuda));
        assert!(!GraphCost::Chunked { launch: 10, chunk: 0 }.applies_to(BackendName::Vulkan));
        for (graph, launch) in [(0, 0), (1, 0), (0, 1)] {
            assert!(!GraphCost::Pooled { graph, launch, granule: 4096 }.applies_to(BackendName::Cuda));
        }
        assert!(!GraphCost::Pooled { graph: 1, launch: 1, granule: 0 }.applies_to(BackendName::Cuda));
        assert!(!GraphCost::None.applies_to(BackendName::Cuda));
    }

    /// Chunked argument blocks take a chunk per graph more than their bytes
    /// over what a chunk holds past its largest block; command memory is
    /// per launch.
    #[test]
    fn chunked_arguments_take_whole_chunks() {
        let cost = GraphCost::Chunked { launch: 64, chunk: 1024 };
        // 3 graphs, 20 launches, 2000 argument bytes, largest 128: 3 + 2 chunks.
        let bytes = cost.bytes(census(3, 20, 2000, 128)).unwrap();
        assert_eq!(bytes, GraphBytes { device: 1280, upload: 5 * 1024 });
        assert_eq!(cost.bytes(census(1, 1, 1024, 1024)), Some(GraphBytes { device: 64, upload: 1024 }));
        assert_eq!(cost.bytes(census(1, 1, 1025, 1025)), None);
    }
}
