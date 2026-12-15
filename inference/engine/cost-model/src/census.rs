//! A row class and workload select one conditional price. The logical
//! census separately describes input demand for uncomposed forecasts.

use seismic_measure::pricing::{Format, Layout, MissingServiceRates, PriceError, SelectedEstimate, Work};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

/// A streamed routed layer's routed kind: one numbering a load's
/// ([`Self::number`]), by which its routed passes reach their price
/// (`ExpertPass`) and its prompts their grouping (`PassLayers`). Layers of a
/// kind have alike routed calls in every form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RoutedKind(pub u32);

impl RoutedKind {
    /// Each layer's kind, of layers keyed by `keys` (what makes two layers'
    /// routed calls alike), numbered in order of first appearance.
    pub fn number<K: PartialEq>(keys: impl IntoIterator<Item = K>) -> Vec<Self> {
        let mut seen = Vec::<K>::new();
        keys.into_iter()
            .map(|key| {
                let at = seen.iter().position(|known| *known == key).unwrap_or_else(|| {
                    seen.push(key);
                    seen.len() - 1
                });
                Self(u32::try_from(at).expect("a load's routed kinds fit u32"))
            })
            .collect()
    }
}

/// A call that computes a streamed layer's routed picks (its expansion or
/// its down projection): the layer's routed kind, and the layer, in decoder
/// order among the streamed layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedCall {
    pub kind: RoutedKind,
    pub layer: usize,
}

/// A call of a streamed layer that the layer's gates price apart from the
/// launch: one computing its routed picks ([`RoutedCall`]), in decoder order
/// among the streamed layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerCall {
    Routed(RoutedCall),
}

/// Dispatch inventory for a workload without a composed device estimate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepLaunches {
    pub total: u64,
    pub routed: BTreeMap<RoutedKind, u64>,
}

/// A selected physical plan carries its own economic decision. An
/// uncomposed workload has only its dispatch inventory. Isolated routed
/// subgraphs are counterfactual workloads, separate from whole-step cost.
#[derive(Clone, Debug, PartialEq)]
pub enum ClassQuote {
    Selected {
        estimate: Arc<SelectedEstimate>,
        routed: BTreeMap<RoutedKind, u64>,
    },
    /// Physical dispatches remain usable for layout and other workload
    /// forecasts. The selected workload cannot use a partial device price.
    Unpriced {
        counts: StepLaunches,
        missing: MissingServiceRates,
    },
    Forecast(StepLaunches),
}

impl ClassQuote {
    pub fn launches(&self) -> u64 {
        match self {
            Self::Selected { estimate, .. } => estimate.launches,
            Self::Unpriced { counts, .. } | Self::Forecast(counts) => counts.total,
        }
    }

    pub(crate) fn routed(&self) -> &BTreeMap<RoutedKind, u64> {
        match self {
            Self::Selected { routed, .. } => routed,
            Self::Unpriced { counts, .. } | Self::Forecast(counts) => &counts.routed,
        }
    }
}

/// Whether a compiled launch graph reads KV history inputs (static graph property).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryDomain {
    /// Graph reads no KV history inputs: one quote per row class across all depths.
    Stateless,
    /// Graph reads KV history up to `max_history` visible tokens.
    ContextWindow { max_history: u32 },
}

/// Depth coordinate for a class quote lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HistoryDepth {
    /// Isolated dispatch inquiry without a workload history depth (or stateless graph).
    Isolated,
    /// Concrete workload context depth in tokens.
    At(u32),
}

impl HistoryDepth {
    pub const fn tokens(self) -> Option<u32> {
        match self {
            Self::Isolated => None,
            Self::At(tokens) => Some(tokens),
        }
    }
}

type Quote = Result<Arc<ClassQuote>, String>;
type ClassCache = Mutex<BTreeMap<HistoryDepth, Arc<OnceLock<Quote>>>>;

/// One selection per row class and effective history. Static workloads
/// share one cell across all depths. Clones share both plans and failures.
#[derive(Clone)]
pub struct Launches {
    decode_rows: u64,
    history: HistoryDomain,
    missing_launch: bool,
    by_class: Arc<BTreeMap<u64, ClassCache>>,
    quote: Arc<dyn Fn(u64, HistoryDepth) -> Quote + Send + Sync>,
}

impl Launches {
    /// Workloads with no composed graph, such as drafter calls.
    pub fn for_classes(
        decode_rows: u64,
        classes: impl IntoIterator<Item = u64>,
        quote: impl Fn(u64) -> Result<StepLaunches, String> + Send + Sync + 'static,
    ) -> Self {
        Self::for_workloads(decode_rows, classes, HistoryDomain::Stateless, move |rows, _| {
            quote(rows).map(ClassQuote::Forecast)
        })
    }

    /// Every key is the upper bound of one physical row class. `history`
    /// declares statically whether the graph is [`HistoryDomain::Stateless`]
    /// or bounded by [`HistoryDomain::ContextWindow`]. Beyond `max_history`,
    /// additional context does not change the offer.
    pub fn for_workloads(
        decode_rows: u64,
        classes: impl IntoIterator<Item = u64>,
        history: HistoryDomain,
        quote: impl Fn(u64, HistoryDepth) -> Result<ClassQuote, String> + Send + Sync + 'static,
    ) -> Self {
        let by_class = classes.into_iter().map(|rows| (rows, ClassCache::default())).collect::<BTreeMap<_, _>>();
        assert!(decode_rows > 0 && by_class.range(decode_rows..).next().is_some());
        Self {
            decode_rows,
            history,
            missing_launch: false,
            by_class: Arc::new(by_class),
            quote: Arc::new(move |rows, depth| quote(rows, depth).map(Arc::new)),
        }
    }

    /// Only for nonempty selected graphs whose every admitted plan
    /// needs a launch observation missing from this target snapshot.
    pub fn with_missing_launch_observation(mut self) -> Self {
        self.missing_launch = true;
        self
    }

    /// The static history domain of this launch graph.
    pub const fn history_domain(&self) -> HistoryDomain {
        self.history
    }

    /// An isolated dispatch inquiry has no workload depth.
    pub fn at(&self, rows: u64) -> Result<Arc<ClassQuote>, PriceError> {
        self.at_depth(rows, HistoryDepth::Isolated)
    }

    pub fn at_depth(&self, rows: u64, depth: HistoryDepth) -> Result<Arc<ClassQuote>, PriceError> {
        self.lookup(rows, depth, false)
    }

    fn lookup(&self, rows: u64, depth: HistoryDepth, price_only: bool) -> Result<Arc<ClassQuote>, PriceError> {
        if rows == 0 {
            return Err(PriceError::DecodeRows { rows, decode_rows: self.decode_rows });
        }
        let (&class, cache) = self.by_class.range(rows..).next()
            .ok_or_else(|| PriceError::Launches(format!("no serving class covers {rows} rows")))?;
        // A stateless graph shares one key across all depths. For a context-window
        // graph, an isolated inquiry stays distinct from empty-history replay `At(0)`.
        let effective_depth = match (self.history, depth) {
            (HistoryDomain::Stateless, _) => HistoryDepth::Isolated,
            (HistoryDomain::ContextWindow { .. }, HistoryDepth::Isolated) => HistoryDepth::Isolated,
            (HistoryDomain::ContextWindow { max_history }, HistoryDepth::At(d)) => {
                HistoryDepth::At(d.min(max_history))
            }
        };
        let cell = cache.lock().expect("class quote cache").entry(effective_depth).or_default().clone();
        // Never cache a price prerequisite as a graph outcome. Explicit
        // inspections still form the graph. Reuse their actual result,
        // including any failed provider or legality check.
        if price_only && self.missing_launch && cell.get().is_none() {
            return Err(PriceError::Uninspected { missing: MissingServiceRates::LAUNCH });
        }
        cell.get_or_init(|| (self.quote)(class, effective_depth)).clone().map_err(PriceError::Launches)
    }
}

impl std::fmt::Debug for Launches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Launches")
            .field("decode_rows", &self.decode_rows)
            .field("history", &self.history)
            .field("classes", &self.by_class.keys())
            .finish()
    }
}

impl PartialEq for Launches {
    fn eq(&self, other: &Self) -> bool {
        self.decode_rows == other.decode_rows
            && self.history == other.history
            && self.missing_launch == other.missing_launch
            && (Arc::ptr_eq(&self.by_class, &other.by_class)
                || (self.by_class.keys().eq(other.by_class.keys())
                    && self.by_class.keys().all(|&rows| self.at(rows) == other.at(rows))))
    }
}

/// What one launch's calls read and compute: its distinct kinds, each with
/// its multiplicity (the calls of it the launch makes), and the submissions
/// its calls end beyond its own (a streamed layer's parks and publications
/// where the backend's parks are submission boundaries), each a submit and
/// a wait beside device time. Each routed kind of its streamed layers maps to the
/// kinds of a layer's routed calls, in call order (`routed`).
#[derive(Clone, Debug, PartialEq)]
pub struct Census {
    kinds: Vec<Work>,
    launches: Launches,
    multiplicity: Vec<u64>,
    boundaries: u64,
    routed: BTreeMap<RoutedKind, Vec<usize>>,
}

impl Census {
    /// A composed execution plan owns launch counts independently of the
    /// work census. No dispatch is attributed to an arbitrary source call.
    pub fn new(
        calls: impl IntoIterator<Item = (Work, Option<LayerCall>)>,
        boundaries: u64,
        launches: Launches,
    ) -> Self {
        let (mut kinds, mut multiplicity) = (Vec::<Work>::new(), Vec::<u64>::new());
        let mut layers = BTreeMap::<usize, (RoutedKind, Vec<usize>)>::new();
        for (call, of) in calls {
            let kind = match kinds.iter().position(|kind| *kind == call) {
                Some(kind) => kind,
                None => {
                    kinds.push(call);
                    multiplicity.push(0);
                    kinds.len() - 1
                }
            };
            multiplicity[kind] += 1;
            match of {
                Some(LayerCall::Routed(RoutedCall { kind: routed, layer })) => {
                    let (of, calls) = layers.entry(layer).or_insert_with(|| (routed, Vec::new()));
                    assert_eq!(
                        *of, routed,
                        "invariant violated: streamed layer {layer}'s routed calls are of one kind"
                    );
                    calls.push(kind);
                }
                None => {}
            }
        }
        let mut routed = BTreeMap::<RoutedKind, Vec<usize>>::new();
        for (layer, (kind, calls)) in layers {
            let known = routed.entry(kind).or_insert_with(|| calls.clone());
            assert_eq!(
                *known, calls,
                "invariant violated: streamed layer {layer} of {kind:?} makes other routed calls than its kind's"
            );
        }
        Self {
            kinds,
            multiplicity,
            boundaries,
            launches,
            routed,
        }
    }

    /// The kinds of the routed calls of a streamed layer of `kind`, in call
    /// order.
    ///
    /// # Panics
    /// Where `kind` is none of the census's streamed layers'.
    pub(crate) fn routed(&self, kind: RoutedKind) -> &[usize] {
        self.routed
            .get(&kind)
            .unwrap_or_else(|| panic!("invariant violated: {kind:?} is none of the census's routed kinds"))
    }

    /// Whether this launch contains any streamed/banked routed layers.
    pub fn has_routed(&self) -> bool {
        !self.routed.is_empty()
    }

    /// The class quote without an observed history, for isolated inquiries.
    pub fn launches(&self, rows: u64) -> Result<Arc<ClassQuote>, PriceError> {
        self.launches.at(rows)
    }

    pub(crate) fn price_quote(&self, rows: u64, depth: u32) -> Result<Arc<ClassQuote>, PriceError> {
        self.launches.lookup(rows, HistoryDepth::At(depth), true)
    }

    pub(crate) fn quote(&self, rows: u64, depth: u32) -> Result<Arc<ClassQuote>, PriceError> {
        self.launches.at_depth(rows, HistoryDepth::At(depth))
    }

    pub fn kinds(&self) -> &[Work] {
        &self.kinds
    }

    /// The most rows a decode launch of the census has: beyond, its prefill
    /// forms run.
    pub fn decode_rows(&self) -> u64 {
        self.launches.decode_rows
    }

    /// Whether `rows` rows run the decode forms: one to the decode rows. The
    /// one comparison against them.
    pub(crate) fn decodes(&self, rows: u64) -> bool {
        (1..=self.decode_rows()).contains(&rows)
    }

    /// The selected class represents one row per sequence for decode,
    /// or a single prompt in the prefill regime.
    pub(crate) fn class_sequences(&self, rows: u64) -> Result<u64, PriceError> {
        if rows > self.decode_rows() {
            return Ok(1);
        }
        self.decode_step(rows)?;
        Ok(rows)
    }

    /// Whether `sequences` sequences, a row each, make one decode step: only
    /// where their rows run the decode forms ([`Self::decodes`]).
    pub(crate) fn decode_step(&self, sequences: u64) -> Result<(), PriceError> {
        match self.decodes(sequences) {
            true => Ok(()),
            false => Err(PriceError::DecodeRows {
                rows: sequences,
                decode_rows: self.decode_rows(),
            }),
        }
    }

    /// The calls of kind `kind` the launch makes.
    pub fn multiplicity(&self, kind: usize) -> u64 {
        self.multiplicity[kind]
    }

    /// The submissions the launch's calls end beyond its own.
    pub fn boundaries(&self) -> u64 {
        self.boundaries
    }

    /// The weight formats its kinds read and compute in: the formats its
    /// rates price beside the activation format.
    pub fn formats(&self) -> Vec<Format> {
        distinct(self.kinds.iter().flat_map(|kind| kind.formats()))
    }

    /// The history layouts its kinds' attention entries read.
    pub fn layouts(&self) -> Vec<Layout> {
        distinct(self.kinds.iter().filter_map(|kind| kind.layout()))
    }
}

/// `items` each once, in first-seen order.
fn distinct<T: PartialEq>(items: impl Iterator<Item = T>) -> Vec<T> {
    let mut seen = Vec::new();
    for item in items {
        if !seen.contains(&item) {
            seen.push(item);
        }
    }
    seen
}
