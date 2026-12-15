//! The streamed decode estimate: what a streamed plan's decode step takes on
//! this machine, from the plan's structure and the machine's stored figures
//! alone. No model's own measurement enters it, so a model never loaded is
//! estimated as one loaded many times.
//!
//! - **Misses** ([`MissModel`]): the one generic model of how a bank of a
//!   share `s` of a layer's experts misses its routed experts, the share
//!   `m(s, r)` of a step's distinct routed experts it lacks, from that layer's
//!   `E` and `k` under the explicitly supplied routing scenario. A layer reads `D(r)`
//!   distinct experts a step of `r` rows, so a bank of `slots` misses
//!   `m(slots/E, r)·D(r)` of them, spread over steps as evenly as they fall;
//!   of those misses, the ones a host tier also lacks (`m(host/E, r)·D(r)`,
//!   the tier inclusive of the bank) are read from the file and the rest from
//!   the tier. A layer's misses of a step are one request at its route, a
//!   share `q(s)` of a row's steps requesting.
//! - **Lines**: the GPU's over each layer's expert from the executor's
//!   costs ([`crate::ExpertPass::lines`]), one expert's stored bytes from the plan,
//!   a host tier's record read at the host memory's line, a CPU site's
//!   misses where the plan has one at the site's lines of a reference form
//!   scaled by the record's bytes, the file's reads at the
//!   model store's read line and, with no host tier, a request's landing
//!   past its last read at one record's device convert (its landing launch
//!   converts each record as its read lands), all measured by the
//!   measurement job
//!   (the executor's `StreamedFigures`).
//! - **The step** is the one step model's ([`crate::step`]) on `C`, the
//!   step's compute in the form its holding decodes in ([`FormSeconds`]),
//!   with no read ahead: a hint saves only what it lands before its layer,
//!   which no stored figure prices. A bank holding every streamed layer's
//!   experts decodes the resident forms and misses nothing
//!   ([`StreamedLayers::whole`]); any smaller one the streamed forms, whose
//!   route, landing launch and CPU site entries cost at any misses, none
//!   included, so the last slot that makes the bank whole saves them too.
//!
//! A load prices its experts' decisions on the same step ([`DecodePrice`]):
//! at each layer its own decode has read this session, what that decode
//! read ([`LiveDecode`]), and the generic model only at a layer it has not,
//! at its decode's rows and context.
//! Nothing it counts is stored. Whether two-row decode runs is no
//! projection of this step's: it is the measured regime's
//! ([`crate::regime`]).
//!
use crate::expert_lines::{ExpertLines, TierTransfer};
use crate::lines::ReadLine;
use crate::miss_model::MissModel;
use crate::step::{LayerLoad, LayerRun, ReadAhead, StepInputs};
use crate::LiveObservation;
use std::collections::HashMap;

pub(crate) mod residency;

/// Routing distribution used to price streamed layer misses (Exogenous E3).
#[derive(Clone, Copy, Debug)]
pub enum RoutingModel<'a> {
    /// Load-time planning prior (declared [`crate::RoutingScenario`] / `MissModel`).
    GenericPrior,
    /// Live empirical per-layer routing histogram observed during decode.
    LiveObserved(&'a LiveDecode),
}

/// Owned routing source held inside [`DecodePrice`] (Exogenous E3).
#[derive(Clone, Debug, PartialEq)]
pub enum DecodeRouting {
    GenericPrior,
    LiveObserved(LiveDecode),
}

impl DecodeRouting {
    pub fn as_model(&self) -> RoutingModel<'_> {
        match self {
            Self::GenericPrior => RoutingModel::GenericPrior,
            Self::LiveObserved(live) => RoutingModel::LiveObserved(live),
        }
    }
}

/// Whether live decode reads have revealed a bank-size saturation point (Exogenous E3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BankSaturation {
    /// No layer has yet observed a repeat read in its ranking stack.
    Unobserved,
    /// Fewest slots past which observed reads stop falling.
    Slots(u64),
}


/// What a bank of some size misses at a layer: the share of a step's routed
/// experts it lacks, and the share of a single row's steps that miss at all.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shares {
    misses: f64,
    requests: f64,
}

/// A layer's decode reads as a load counted them, each entry the count of
/// those at or past that depth in the ranking's stack: what a bank of that
/// many slots misses. The last entry counts first reads, which miss a bank of
/// any size.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerReads {
    misses: Vec<u64>,
    requests: Vec<u64>,
}

impl LayerReads {
    /// The reads of `misses` and steps of `requests` by depth, one bucket a
    /// depth and the last the first reads.
    pub fn of_depths(misses: &[u64], requests: &[u64]) -> Self {
        assert_eq!(misses.len(), requests.len(), "a layer's reads and steps are by one depth");
        let tails = |counts: &[u64]| {
            let mut tails = counts.to_vec();
            for depth in (0..tails.len().saturating_sub(1)).rev() {
                tails[depth] += tails[depth + 1];
            }
            tails
        };
        Self { misses: tails(misses), requests: tails(requests) }
    }

    /// The fewest slots past which a bigger bank catches no further read: the
    /// depth past the deepest read found in the stack; [`BankSaturation::Unobserved`]
    /// for a layer that has found no repeat read yet.
    fn saturation(&self) -> BankSaturation {
        let first = *self.misses.last().expect("a layer's reads have a first-read bucket");
        let found = self.misses.iter().position(|&tail| tail == first).expect("the last bucket is its own tail");
        if found > 0 {
            BankSaturation::Slots(found as u64)
        } else {
            BankSaturation::Unobserved
        }
    }
}

/// What a load's counted decode read and ran this session
/// (the executor's `experts::directory::Stack::live`): its layers' reads, its
/// steps, their mean rows (exact rows: a front row reads nothing of its own
/// step) and context tokens, and what its front rows foresaw of them
/// (counted by the ranking, which no price reads).
#[derive(Clone, Debug, PartialEq)]
pub struct LiveDecode {
    pub layers: Vec<LayerReads>,
    pub steps: u64,
    pub rows: f64,
    pub depth: u32,
}

impl LiveDecode {
    /// What `layer`'s decode read at a bank of `slots`: where the layer read
    /// anything, its measured shares; where it read nothing, `model`'s, the
    /// generic model's bound. A layer that read has a measured share at
    /// every depth of its stack: a read found at depth `d` misses every bank
    /// of `d` slots or fewer, and its first read misses a bank of any size,
    /// so every tail counts at least that read. The measurement is used
    /// whole, from its first read: no weight is set between it and the
    /// model. A step of several rows missing at all with a row's share `q`
    /// misses with `1 − (1 − q)^rows`, so its requests count at `q`.
    fn shares(&self, layer: usize, slots: usize, model: impl FnOnce() -> Shares) -> Shares {
        let reads = &self.layers[layer];
        let all = reads.misses[0];
        if all == 0 || self.steps == 0 || !self.rows.is_finite() || self.rows <= 0. {
            return model();
        }
        let at = slots.min(reads.misses.len() - 1);
        let missing = (reads.requests[at] as f64 / self.steps as f64).min(1.);
        Shares { misses: reads.misses[at] as f64 / all as f64, requests: 1. - (1. - missing).powf(self.rows.recip()) }
    }

    /// Distinct experts a step of `layer` read, with explicit fallback to the
    /// declared generic routing prior when the layer has not yet been observed (Exogenous E3).
    fn layer_routed(&self, layer: usize, prior: impl FnOnce() -> f64) -> LiveObservation<f64> {
        if self.steps == 0 {
            return LiveObservation::unobserved(prior());
        }
        match self.layers[layer].misses[0] {
            0 => LiveObservation::unobserved(prior()),
            all => LiveObservation::observed(all as f64 / self.steps as f64),
        }
    }

    /// The fewest slots past which its reads stop falling
    /// ([`LayerReads::saturation`]): the deepest layer's; [`BankSaturation::Unobserved`]
    /// before any layer found a repeat read in its stack.
    fn saturation(&self) -> BankSaturation {
        self.layers
            .iter()
            .filter_map(|reads| match reads.saturation() {
                BankSaturation::Slots(s) => Some(s),
                BankSaturation::Unobserved => None,
            })
            .max()
            .map_or(BankSaturation::Unobserved, BankSaturation::Slots)
    }
}

/// A banked plan's decode step compute in each form it decodes in
/// (`LaunchPrices::launch`): `resident` while its bank holds every
/// streamed layer's experts and decode runs the resident forms, `streamed`
/// otherwise, the streamed forms' entries and their submission boundaries
/// beside them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FormSeconds {
    pub resident: f64,
    pub streamed: f64,
}

/// One streamed layer's structural parameters: its expert count `E`, its
/// routed experts selected per row `k`, and whether it belongs to a banked
/// drafter rather than the target model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamedLayer {
    pub experts: u64,
    pub choices: u64,
    pub draft: bool,
}

/// Target-only and drafter-only projections of a bank's [`StreamedLayers`] and
/// [`HeldSlots`], returned by [`StreamedLayers::partition_draft`].
pub struct StreamedPartition {
    pub target: Option<(StreamedLayers, HeldSlots)>,
    pub draft: Option<(StreamedLayers, HeldSlots)>,
}

/// A streamed plan's layers as the estimate prices them, in decoder order,
/// as runs of consecutive layers alike: each run's `E`, `k`, role (target vs
/// draft), generic miss model, lines, and layer count.
#[derive(Clone)]
pub struct StreamedLayers {
    runs: Vec<StreamedRun>,
    /// Each layer's lines, in decoder order.
    lines: std::sync::Arc<[ExpertLines]>,
}

/// Consecutive streamed layers of one kind: `experts` each, `choices` per row,
/// priced by one line, `layers` of them.
#[derive(Clone)]
struct StreamedRun {
    experts: u64,
    choices: u64,
    draft: bool,
    model: MissModel,
    layers: usize,
}

impl StreamedLayers {
    /// Target layers of `experts` experts each, routing `choices` a row, each
    /// priced by its `lines` (a load's own), in decoder order: consecutive
    /// layers of equal experts and lines one run.
    ///
    /// # Panics
    /// Where there is no layer, or a layer has no lines of its own.
    pub fn uniform_top_k(experts: Vec<u64>, choices: u64, lines: std::sync::Arc<[ExpertLines]>) -> Self {
        let specs = experts
            .into_iter()
            .map(|experts| StreamedLayer { experts, choices, draft: false })
            .collect();
        Self::of_layers(crate::RoutingScenario::IndependentUniformTopK, specs, lines)
    }

    /// Streamed layers with per-layer `(experts, choices, draft)` descriptors,
    /// each priced by its `lines`, in decoder order: consecutive layers with
    /// identical descriptors and lines merge into one run.
    ///
    /// # Panics
    /// Where there is no layer, or `lines.len() != layers.len()`.
    pub fn of_layers(scenario: crate::RoutingScenario, layers: Vec<StreamedLayer>, lines: std::sync::Arc<[ExpertLines]>) -> Self {
        assert!(!layers.is_empty(), "a streamed plan streams a layer");
        assert_eq!(lines.len(), layers.len(), "a streamed layer's lines are its own");
        let mut runs = Vec::<StreamedRun>::new();
        for (idx, layer) in layers.iter().enumerate() {
            match runs.last_mut() {
                Some(run)
                    if run.experts == layer.experts
                        && run.choices == layer.choices
                        && run.draft == layer.draft
                        && lines[idx - 1] == lines[idx] =>
                {
                    run.layers += 1;
                }
                _ => runs.push(StreamedRun {
                    experts: layer.experts,
                    choices: layer.choices,
                    draft: layer.draft,
                    model: scenario.misses(layer.experts, layer.choices),
                    layers: 1,
                }),
            }
        }
        Self { runs, lines }
    }

    /// Per-layer expert lines in decoder order.
    pub fn lines(&self) -> &[ExpertLines] {
        &self.lines
    }

    /// Whether any streamed layer belongs to a banked drafter.
    pub fn has_draft(&self) -> bool {
        self.runs.iter().any(|run| run.draft)
    }

    /// Project this bank's streamed layers and `held` holdings onto either its
    /// target layers (`want_draft == false`) or its banked drafter layers
    /// (`want_draft == true`). Returns `None` if no layer matches `want_draft`.
    fn filter_draft(&self, held: &HeldSlots, want_draft: bool) -> Option<(Self, HeldSlots)> {
        let mut runs = Vec::<StreamedRun>::new();
        let mut lines = Vec::<ExpertLines>::new();
        let mut per_layer_held = held.is_per_layer().then(Vec::new);
        let mut layer_idx = 0usize;
        for run in &self.runs {
            if run.draft == want_draft {
                let slice = &self.lines[layer_idx..layer_idx + run.layers];
                match runs.last_mut() {
                    Some(prev)
                        if prev.experts == run.experts
                            && prev.choices == run.choices
                            && prev.draft == run.draft
                            && lines.last() == slice.first() =>
                    {
                        prev.layers += run.layers;
                    }
                    _ => runs.push(run.clone()),
                }
                lines.extend_from_slice(slice);
                if let Some(ref mut held_layers) = per_layer_held {
                    held_layers.extend((layer_idx..layer_idx + run.layers).map(|i| held.layer(i)));
                }
            }
            layer_idx += run.layers;
        }
        if runs.is_empty() {
            return None;
        }
        let filtered_held = match per_layer_held {
            Some(layers) => HeldSlots::per_layer(layers),
            None => held.clone(),
        };
        Some((Self { runs, lines: std::sync::Arc::from(lines) }, filtered_held))
    }

    /// Partition this bank's streamed layers and `held` holdings into its
    /// target-only layers (`!draft`) and drafter-only layers (`draft`).
    pub fn partition_draft(&self, held: &HeldSlots) -> StreamedPartition {
        StreamedPartition {
            target: self.filter_draft(held, false),
            draft: self.filter_draft(held, true),
        }
    }

    /// The streamed layers.
    pub fn layers(&self) -> usize {
        self.runs.iter().map(|run| run.layers).sum()
    }

    /// Whether holding `held` makes the bank whole: its slots hold every
    /// streamed layer's experts, so decode runs the resident forms and
    /// misses nothing. The one decision of which form a holding decodes in.
    pub fn whole(&self, held: &HeldSlots) -> bool {
        let mut layer = 0usize;
        for run in &self.runs {
            for at in layer..layer + run.layers {
                if (held.layer(at).0 as u64) < run.experts {
                    return false;
                }
            }
            layer += run.layers;
        }
        true
    }

    fn period_length(&self) -> usize {
        self.runs.iter().map(|run| run.experts).max().expect("a streamed plan streams a layer") as usize
    }

    /// Prepare the deduplicated step patterns of a period of `rows` rows
    /// holding `held` under `routing` ([`RoutingModel`]), reusable across
    /// compute times (such as context depths) via
    /// [`StreamedPeriod::step_seconds`].
    pub fn prepare(&self, routing: RoutingModel<'_>, held: &HeldSlots, rows: f64) -> StreamedPeriod<'_> {
        if self.whole(held) {
            return StreamedPeriod { layers: self, kind: PeriodKind::Whole };
        }
        if let Some((mean_service, mean_link)) = self.no_file_means(routing, held, rows) {
            return StreamedPeriod {
                layers: self,
                kind: PeriodKind::NoFile { mean_service, mean_link },
            };
        }
        StreamedPeriod {
            layers: self,
            kind: PeriodKind::WithFile(self.period(routing, held, rows)),
        }
    }

    /// Closed-form exact mean `(service, link)` over one period when zero
    /// layers have file misses (`filed == 0` everywhere): with zero file reads
    /// and `ReadAhead::NONE`, `Device::free` never advances so layers are
    /// additive and independent, and each layer takes at most 3 distinct tier
    /// miss counts (`0`, `q`, `q + 1`) across the period. Returns `None` if
    /// any layer has `filed > 0`.
    fn no_file_means(&self, routing: RoutingModel<'_>, held: &HeldSlots, rows: f64) -> Option<(f64, f64)> {
        let period = self.period_length();
        let mut mean_service = 0.0f64;
        let mut mean_link = 0.0f64;
        let mut layer = 0usize;
        for run in &self.runs {
            let model = |slots: usize| generic_shares(&run.model, slots as f64 / run.experts as f64, rows);
            let eval_layer = |lines: &ExpertLines,
                              shares: &dyn Fn(usize) -> Shares,
                              routed: f64,
                              (vram, host): (usize, usize)|
             -> Option<(f64, f64)> {
                let counts = PeriodCounts::of(shares, routed, (vram, host), rows, period);
                if counts.filed > 0 {
                    return None;
                }
                let quiet = LayerLoad { routed, rows: run.choices as f64 * rows / routed, ..LayerLoad::default() };
                Some(counts.tier_means(lines, quiet, period))
            };
            match routing {
                RoutingModel::GenericPrior if !held.is_per_layer() => {
                    let (s, l) = eval_layer(
                        &self.lines[layer],
                        &model,
                        run.model.routed(rows),
                        (held.slots, held.host),
                    )?;
                    for _ in 0..run.layers {
                        mean_service += s;
                        mean_link += l;
                    }
                }
                RoutingModel::GenericPrior => {
                    for at in layer..layer + run.layers {
                        let (s, l) = eval_layer(
                            &self.lines[at],
                            &model,
                            run.model.routed(rows),
                            held.layer(at),
                        )?;
                        mean_service += s;
                        mean_link += l;
                    }
                }
                RoutingModel::LiveObserved(live) => {
                    for at in layer..layer + run.layers {
                        let routed = live.layer_routed(at, || run.model.routed(rows)).copied();
                        let (s, l) = eval_layer(
                            &self.lines[at],
                            &|slots| live.shares(at, slots, || model(slots)),
                            routed,
                            held.layer(at),
                        )?;
                        mean_service += s;
                        mean_link += l;
                    }
                }
            }
            layer += run.layers;
        }
        Some((mean_service, mean_link))
    }

    /// `T` of a decode step of `rows` rows holding `held` of each layer's
    /// experts, on `compute` (`C` of each form), priced under `routing`
    /// ([`RoutingModel`]).
    pub fn step_seconds(&self, routing: RoutingModel<'_>, read: ReadLine, held: &HeldSlots, rows: f64, compute: FormSeconds) -> StreamedStep {
        if self.whole(held) {
            return StreamedStep { compute_seconds: compute.resident, exposed_seconds: 0., total_seconds: compute.resident };
        }
        if let Some((mean_service, mean_link)) = self.no_file_means(routing, held, rows) {
            let compute_seconds = compute.streamed;
            let total_seconds = (compute_seconds + mean_service).max(mean_link);
            return StreamedStep {
                compute_seconds,
                exposed_seconds: total_seconds - compute_seconds,
                total_seconds,
            };
        }
        if matches!(routing, RoutingModel::LiveObserved(_)) {
            let (flat, width) = self.fill_period(routing, held, rows, None);
            let compute_seconds = compute.streamed;
            let step = step_inputs(compute_seconds, read, ReadAhead::NONE, &self.lines)
                .run_unique_no_ahead(flat.chunks_exact(width).map(|row| (row, 1)));
            return StreamedStep {
                compute_seconds,
                exposed_seconds: step.total - compute_seconds,
                total_seconds: step.total,
            };
        }
        self.prepare(RoutingModel::GenericPrior, held, rows).step_seconds(read, compute)
    }

    fn fill_period(
        &self, routing: RoutingModel<'_>, held: &HeldSlots, rows: f64,
        prepared: Option<&dyn Fn(usize, (usize, usize)) -> (f64, PeriodCounts)>,
    ) -> (Vec<LayerRun>, usize) {
        let period = self.period_length();
        let sub_runs: Vec<(usize, usize, (usize, usize))> = if matches!(routing, RoutingModel::GenericPrior) {
            let mut out = Vec::new();
            let mut layer = 0usize;
            for (run_idx, run) in self.runs.iter().enumerate() {
                if !held.is_per_layer() {
                    out.push((run_idx, run.layers, (held.slots, held.host)));
                } else {
                    for at in layer..layer + run.layers {
                        let pair = held.layer(at);
                        match out.last_mut() {
                            Some((last_run, count, last_pair)) if *last_run == run_idx && *last_pair == pair => {
                                *count += 1;
                            }
                            _ => out.push((run_idx, 1, pair)),
                        }
                    }
                }
                layer += run.layers;
            }
            out
        } else {
            Vec::new()
        };
        let width = match routing {
            RoutingModel::GenericPrior => sub_runs.len(),
            RoutingModel::LiveObserved(_) => self.layers(),
        };
        let mut flat = vec![LayerRun { load: LayerLoad::default(), layers: 0 }; period * width];
        match routing {
            RoutingModel::GenericPrior => {
                for (col, &(run_idx, layers, pair)) in sub_runs.iter().enumerate() {
                    let run = &self.runs[run_idx];
                    let (routed, counts) = match prepared {
                        Some(get) => get(run_idx, pair),
                        None => {
                            let model = |slots: usize| generic_shares(&run.model, slots as f64 / run.experts as f64, rows);
                            let routed = run.model.routed(rows);
                            (routed, PeriodCounts::of(&model, routed, pair, rows, period))
                        }
                    };
                    fill_layer_period(counts, routed, run.choices, rows, period, layers, &mut flat, width, col);
                }
            }
            RoutingModel::LiveObserved(live) => {
                let mut col = 0;
                let mut layer = 0;
                for run in &self.runs {
                    let model = |slots: usize| generic_shares(&run.model, slots as f64 / run.experts as f64, rows);
                    for at in layer..layer + run.layers {
                        let routed = live.layer_routed(at, || run.model.routed(rows)).copied();
                        let shares = |slots| live.shares(at, slots, || model(slots));
                        let counts = PeriodCounts::of(&shares, routed, held.layer(at), rows, period);
                        fill_layer_period(counts, routed, run.choices, rows, period, 1, &mut flat, width, col);
                        col += 1;
                    }
                    layer += run.layers;
                }
            }
        }
        (flat, width)
    }

    fn period(&self, routing: RoutingModel<'_>, held: &HeldSlots, rows: f64) -> Vec<(Vec<LayerRun>, usize)> {
        Self::patterns(self.fill_period(routing, held, rows, None))
    }

    fn patterns((flat, width): (Vec<LayerRun>, usize)) -> Vec<(Vec<LayerRun>, usize)> {
        #[derive(Clone, Copy)]
        struct RowKey<'a>(&'a [LayerRun]);
        impl PartialEq for RowKey<'_> {
            fn eq(&self, other: &Self) -> bool {
                self.0.len() == other.0.len()
                    && self
                        .0
                        .iter()
                        .zip(other.0)
                        .all(|(a, b)| a.load.tier == b.load.tier && a.load.file == b.load.file)
            }
        }
        impl Eq for RowKey<'_> {}
        impl std::hash::Hash for RowKey<'_> {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                for run in self.0 {
                    run.load.tier.hash(state);
                    run.load.file.hash(state);
                }
            }
        }

        const LINEAR_LIMIT: usize = 8;
        let mut patterns = Vec::<(RowKey<'_>, usize)>::new();
        let mut seen = HashMap::<RowKey<'_>, usize>::new();
        for row in flat.chunks_exact(width) {
            let key = RowKey(row);
            if seen.is_empty() {
                if let Some((_, count)) = patterns.iter_mut().find(|(runs, _)| *runs == key) {
                    *count += 1;
                    continue;
                }
                patterns.push((key, 1));
                if patterns.len() > LINEAR_LIMIT {
                    seen.reserve(patterns.len());
                    for (at, &(runs, _)) in patterns.iter().enumerate() {
                        seen.insert(runs, at);
                    }
                }
            } else if let Some(&at) = seen.get(&key) {
                patterns[at].1 += 1;
            } else {
                seen.insert(key, patterns.len());
                patterns.push((key, 1));
            }
        }
        patterns.into_iter().map(|(key, count)| (key.0.to_vec(), count)).collect()
    }

    /// The seconds a prompt pass of `rows` rows waits on its misses' staging
    /// holding `held`: each layer's cold experts staged via `Pass::Group`
    /// ([`ExpertLines::group_stage`], matching runtime `Stages`), averaged over
    /// the generic model's period; none where `held` makes the bank whole.
    pub(crate) fn pass_reads(
        &self,
        read: ReadLine,
        tier_transfer: TierTransfer,
        held: &HeldSlots,
        rows: f64,
    ) -> f64 {
        if self.whole(held) {
            return 0.;
        }
        Self::mean_stage(&self.period(RoutingModel::GenericPrior, held, rows), |layer, tier, file| {
            let lines = &self.lines[layer];
            let layer_transfer = tier_transfer.resolve_for_layer(&lines.host.tier);
            lines.group_stage_with_dma(&read, layer_transfer, tier, file)
        })
    }

    fn mean_stage(patterns: &[(Vec<LayerRun>, usize)], stage: impl Fn(usize, u64, u64) -> f64) -> f64 {
        let total_steps: usize = patterns.iter().map(|(_, count)| *count).sum();
        let weighted: f64 = patterns
            .iter()
            .map(|(runs, count)| {
                let mut layer = 0;
                let mut step_seconds = 0.;
                for run in runs {
                    step_seconds += run.layers as f64 * stage(layer, run.load.tier, run.load.file);
                    layer += run.layers;
                }
                *count as f64 * step_seconds
            })
            .sum();
        weighted / total_steps as f64
    }

    /// The free path records needed for moves of `bytes` stored bytes along
    /// `read`, the bank holding `held` across `num_layers` routed layers,
    /// decode compute time `compute` (at one row), and decode/verify passes of
    /// up to `decode_rows` rows. Single owner shared by
    /// [`crate::BankPrices::paths`] and assessment's path pricer.
    ///
    /// `ahead` staging records are sized for a single layer's demand queue at
    /// `decode_rows` rows (floored by the volume's storage saturation knee) so
    /// multi-row verify bursts do not starve read-ahead staging, while
    /// `reserve` covers both `ahead` and the single-row decode step's victim
    /// release wait without wasting bank slots.
    #[allow(clippy::too_many_arguments)]
    pub fn path_records(
        &self,
        read: ReadLine,
        compute: FormSeconds,
        bytes: u64,
        held: &HeldSlots,
        num_layers: u64,
        decode_rows: u64,
        saturation_bytes: u64,
    ) -> Option<crate::PathRecords> {
        assert!(decode_rows > 0, "invariant violated: path_records decode_rows must be positive");
        let single = self.prepare(RoutingModel::GenericPrior, held, 1.0);
        let single_reads = single.step_seconds(read, FormSeconds { resident: 0., streamed: 0. }).total_seconds;
        let overlapped_step = compute.streamed.max(single_reads);
        let burst_reads = if decode_rows == 1 {
            single_reads
        } else {
            self.prepare(RoutingModel::GenericPrior, held, decode_rows as f64)
                .step_seconds(read, FormSeconds { resident: 0., streamed: 0. })
                .total_seconds
        };
        let queue = if num_layers == 0 {
            0.0
        } else {
            burst_reads / num_layers as f64
        };
        let mut records = crate::PathRecords::of(read, bytes, queue, crate::PathRecords::release_load(overlapped_step, single_reads))?;
        // Derive staging concurrency directly from the volume's measured
        // storage saturation window (`saturation_bytes`, e.g.
        // `FULL_DEPTH * FULL_READ`) divided by `bytes`, bounded by the step's
        // expected miss count so small/high-residency models never
        // over-allocate staging past a single step's reads, while plain decode
        // and multi-row verify alike keep the SSD saturated during compute /
        // draft overlap windows without hitting `Short::Staging`.
        if burst_reads > 0.0 && bytes > 0 && saturation_bytes > 0 {
            let transfer = read.transfer_seconds(bytes as f64);
            if transfer > 0.0 {
                let burst_misses = (burst_reads / transfer).ceil() as u64;
                let knee_records = saturation_bytes.div_ceil(bytes).min(burst_misses);
                records.ahead = records.ahead.max(knee_records);
                records.reserve = records.reserve.max(records.ahead);
            }
        }
        Some(records)
    }
}

enum PeriodKind {
    Whole,
    NoFile { mean_service: f64, mean_link: f64 },
    WithFile(Vec<(Vec<LayerRun>, usize)>),
}

/// The deduplicated step patterns of a [`StreamedLayers`] over one period at a
/// fixed holding and row count ([`StreamedLayers::prepare`]), reusable across
/// compute times (such as context depths).
pub struct StreamedPeriod<'a> {
    layers: &'a StreamedLayers,
    kind: PeriodKind,
}

impl StreamedPeriod<'_> {
    /// `T` of a decode step on `compute` (`C` of each form), its file reads
    /// along `read`: identical to [`StreamedLayers::step_seconds`] at the
    /// holding and row count this period was prepared for.
    pub fn step_seconds(&self, read: ReadLine, compute: FormSeconds) -> StreamedStep {
        match &self.kind {
            PeriodKind::Whole => {
                StreamedStep { compute_seconds: compute.resident, exposed_seconds: 0., total_seconds: compute.resident }
            }
            PeriodKind::NoFile { mean_service, mean_link } => {
                let compute_seconds = compute.streamed;
                let total_seconds = (compute_seconds + *mean_service).max(*mean_link);
                StreamedStep {
                    compute_seconds,
                    exposed_seconds: total_seconds - compute_seconds,
                    total_seconds,
                }
            }
            PeriodKind::WithFile(patterns) => {
                let compute_seconds = compute.streamed;
                let step = step_inputs(compute_seconds, read, ReadAhead::NONE, &self.layers.lines)
                    .run_unique_no_ahead(patterns.iter().map(|(runs, count)| (runs.as_slice(), *count)));
                StreamedStep { compute_seconds, exposed_seconds: step.total - compute_seconds, total_seconds: step.total }
            }
        }
    }
}

/// What the step model prices a streamed step on: `compute` with no readout
/// apart, its reads along `read` and read ahead as `ahead`, its layers'
/// `lines`.
pub fn step_inputs(compute: f64, read: ReadLine, ahead: ReadAhead, lines: &[ExpertLines]) -> StepInputs<'_> {
    StepInputs { compute, head: 0., overlap: 1., read, sustained: read.seconds_per_byte(), ahead, lines }
}

/// A load's decode step as its experts' decisions price it at any holding:
/// its layers', on what its counted decode read ([`LiveDecode`]) where it
/// read and the generic model elsewhere, at that decode's rows, on `C`, the
/// step of those rows at its context in each form, its file read along the
/// model store's read line: the one step assessment prices
/// ([`StreamedLayers::step_seconds`]).
pub struct DecodePrice {
    layers: StreamedLayers,
    /// Explicit exogenous E3 routing source: live observed decode reads or generic prior.
    routing: DecodeRouting,
    rows: f64,
    depth: u32,
    read: ReadLine,
    compute: FormSeconds,
}

impl DecodePrice {
    /// `live`'s decode on `layers`, its step's compute `compute` (`C` of
    /// each form at `live`'s rows and context).
    pub fn new(layers: StreamedLayers, live: LiveDecode, read: ReadLine, compute: FormSeconds) -> Self {
        assert_eq!(layers.layers(), live.layers.len(), "a decode's reads are of its streamed layers");
        assert!(live.rows.is_finite() && live.rows > 0., "a decode's mean rows must be finite and positive, got {}", live.rows);
        Self { layers, rows: live.rows, depth: live.depth, routing: DecodeRouting::LiveObserved(live), read, compute }
    }

    /// The decode before the load counted a step: the generic model's misses
    /// alone ([`MissModel`]), at `rows` rows at the start of its context on
    /// `compute` of them, the price assessment gives the same layers from
    /// headers and the machine's figures, which the load's own reads
    /// replace at each layer it reads once it counts them ([`Self::new`]).
    pub fn prior(layers: StreamedLayers, rows: f64, read: ReadLine, compute: FormSeconds) -> Self {
        assert!(rows.is_finite() && rows > 0., "a decode's prior rows must be finite and positive, got {rows}");
        Self { layers, routing: DecodeRouting::GenericPrior, rows, depth: 0, read, compute }
    }

    /// The context tokens a row of the counted decode reads.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Whether the bank holds every streamed layer's experts at `held`.
    pub fn whole(&self, held: &HeldSlots) -> bool {
        self.layers.whole(held)
    }

    /// The step holding `held`.
    pub fn step(&self, held: &HeldSlots) -> StreamedStep {
        self.layers.step_seconds(self.routing.as_model(), self.read, held, self.rows, self.compute)
    }

    /// The fewest slots at which the decode's own reads stop falling;
    /// [`BankSaturation::Unobserved`] before any layer found a repeat read.
    pub fn saturation(&self) -> BankSaturation {
        match &self.routing {
            DecodeRouting::GenericPrior => BankSaturation::Unobserved,
            DecodeRouting::LiveObserved(live) => live.saturation(),
        }
    }
}

/// What `model` gives a bank of a share `share` of its layer's experts at
/// `rows` rows, a bank past them holding them all.
fn generic_shares(model: &MissModel, share: f64, rows: f64) -> Shares {
    let share = share.min(1.);
    Shares { misses: model.misses_for(share, rows), requests: model.requests(share) }
}

/// A layer has this many cold records and requests over the model period.
/// The same counts determine the ordered timeline and its marginal histogram.
#[derive(Clone, Copy)]
struct PeriodCounts {
    total: usize,
    filed: usize,
    requests: usize,
}

impl PeriodCounts {
    fn of(
        shares: &dyn Fn(usize) -> Shares,
        routed: f64,
        (vram, host): (usize, usize),
        rows: f64,
        period: usize,
    ) -> Self {
        let device = shares(vram);
        let misses = |s: Shares| (s.misses * routed * period as f64).round() as usize;
        let total = misses(device);
        let filed = if host == 0 { total } else { misses(shares(vram.saturating_add(host))).min(total) };
        let missing = 1. - (1. - device.requests).powf(rows);
        let requests = ((missing * period as f64).round() as usize).clamp(total.min(1), total.min(period));
        Self { total, filed, requests }
    }

    /// The number of steps at each total miss count, ignoring readiness.
    fn histogram(self, period: usize) -> impl Iterator<Item = (u64, usize)> {
        let (q, r) = match self.requests {
            0 => (0, 0),
            n => (self.total / n, self.total % n),
        };
        [(0, period - self.requests), (q as u64, self.requests - r), (q as u64 + 1, r)]
            .into_iter()
            .filter(|&(_, n)| n != 0)
    }

    fn tier_means(self, lines: &ExpertLines, quiet: LayerLoad, period: usize) -> (f64, f64) {
        let (mut svc, mut lnk) = (0., 0.);
        for (tier, steps) in self.histogram(period) {
            let (s, l) = StepInputs::layer_service(lines, LayerLoad { tier, ..quiet }, 0.);
            svc += s * steps as f64;
            lnk += l * steps as f64;
        }
        let weight = 1. / period as f64;
        (svc * weight, lnk * weight)
    }
}

/// Fill column `col` of row-major `flat` (`period × width`) with a layer's
/// loads over `period` steps of `rows` rows holding `(vram, host)` (disjoint
/// tiers: link misses depend on `vram`, file misses depend on `vram + host`):
/// its misses and requests as `shares` give them at a bank of some slots, as
/// whole counts over the period, the requests spread as evenly over it as
/// integers allow and the misses as evenly over the requests, the file's
/// among them as evenly again.
#[allow(clippy::too_many_arguments)]
fn fill_layer_period(
    PeriodCounts { total, filed, requests }: PeriodCounts,
    routed: f64,
    choices: u64,
    rows: f64,
    period: usize,
    layers: usize,
    flat: &mut [LayerRun],
    width: usize,
    col: usize,
) {
    let quiet = LayerLoad { routed, rows: choices as f64 * rows / routed, ..LayerLoad::default() };
    let quiet_run = LayerRun { load: quiet, layers };
    for step in 0..period {
        flat[step * width + col] = quiet_run;
    }
    for request in 0..requests {
        let (first, last) = (request * total / requests, (request + 1) * total / requests);
        let file = last * filed / total - first * filed / total;
        flat[(request * period / requests) * width + col] = LayerRun {
            load: LayerLoad { tier: (last - first - file) as u64, file: file as u64, ..quiet },
            layers,
        };
    }
}

/// A layer routing `routed` distinct experts a step and `choices` a row, its
/// loads over a period of `period` steps of `rows` rows holding `held`.
#[cfg(test)]
fn layer_period(shares: &dyn Fn(usize) -> Shares, routed: f64, choices: u64, held: &HeldSlots, rows: f64, period: usize) -> Vec<LayerLoad> {
    let mut flat = vec![LayerRun { load: LayerLoad::default(), layers: 1 }; period];
    let counts = PeriodCounts::of(shares, routed, held.layer(0), rows, period);
    fill_layer_period(counts, routed, choices, rows, period, 1, &mut flat, 1, 0);
    flat.into_iter().map(|run| run.load).collect()
}

/// A streamed decode step as the one cost function prices it
/// ([`StreamedLayers::step_seconds`]): `C`, what its
/// layers' misses add, and `T`, their sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamedStep {
    pub compute_seconds: f64,
    pub exposed_seconds: f64,
    pub total_seconds: f64,
}

/// What a load holds of each streamed layer's experts: `slots` in the bank,
/// and `host` in a disjoint host tier (none on unified memory): link misses
/// depend on `v_l` and file misses depend on `v_l + h_l`. When `layers` is
/// `Some`, each streamed layer `i` carries its own `(v_i, h_i)` pair in
/// decoder order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeldSlots {
    pub slots: usize,
    pub host: usize,
    layers: Option<Vec<(usize, usize)>>,
}

impl HeldSlots {
    /// `slots` in the bank and nothing in a host tier, uniformly across layers.
    pub fn bank(slots: usize) -> Self {
        Self { slots, host: 0, layers: None }
    }

    /// `slots` in the bank and `host` disjoint slots in a host tier, uniformly
    /// across layers.
    pub fn tiered(slots: usize, host: usize) -> Self {
        Self { slots, host, layers: None }
    }

    /// Explicit per-layer `(vram, host)` disjoint holdings in decoder order.
    pub fn per_layer(layers: Vec<(usize, usize)>) -> Self {
        assert!(!layers.is_empty(), "invariant violated: per-layer HeldSlots must be non-empty");
        let (slots, host) = layers[0];
        Self { slots, host, layers: Some(layers) }
    }

    /// `(vram, host)` holding for streamed layer `index`.
    pub fn layer(&self, index: usize) -> (usize, usize) {
        self.layers.as_ref().map_or((self.slots, self.host), |layers| layers[index])
    }

    /// Whether holdings vary per layer.
    pub fn is_per_layer(&self) -> bool {
        self.layers.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read of 0.4 ms and 2 GB/s.
    const READ: ReadLine = match ReadLine::new(4e-4, 1. / 2e9) {
        Ok(line) => line,
        Err(_) => panic!("the tests' read line"),
    };

    /// A bank's misses are the generic model's share of its routed experts,
    /// spread over every step while it misses more than a step's worth; a
    /// host tier takes those it holds and a whole bank misses none.
    #[test]
    fn a_layer_misses_as_the_generic_model_gives() {
        let model = crate::RoutingScenario::IndependentUniformTopK.misses(32, 4);
        let shares = |slots: usize| generic_shares(&model, slots as f64 / 32., 1.);
        let period = |held: &HeldSlots| layer_period(&shares, 4., 4, held, 1., 320);
        // 8 of 32 experts, a quarter: 4 a row, one row.
        let misses = (model.misses(0.25) * 4. * 320.).round() as u64;
        let loads = period(&HeldSlots::bank(8));
        assert_eq!(loads.iter().map(|load| load.tier + load.file).sum::<u64>(), misses);
        assert!(loads.iter().all(|load| load.tier == 0), "no host tier: every miss is the file's");
        let requests = (model.requests(0.25) * 320.).round() as usize;
        assert_eq!(loads.iter().filter(|load| load.file > 0).count(), requests, "a miss's steps are the requests'");
        // Disjoint host tier: 8 VRAM + 24 Host covers all 32 experts (0 file misses).
        let tiered = period(&HeldSlots::tiered(8, 24));
        assert!(tiered.iter().all(|load| load.file == 0));
        assert_eq!(tiered.iter().map(|load| load.tier).sum::<u64>(), misses);
        assert!(period(&HeldSlots::bank(32)).iter().all(|load| load.tier + load.file == 0));
    }

    #[test]
    fn no_file_uniform_and_explicit_holdings_have_identical_service_bits() {
        let lines = ExpertLines::reference(4_000_000);
        let streamed = StreamedLayers::uniform_top_k(vec![49; 37], 4, std::sync::Arc::from(vec![lines; 37]));
        let pair = |(service, link): (f64, f64)| (service.to_bits(), link.to_bits());
        for v in 0..49 {
            let compact = HeldSlots::tiered(v, 49 - v);
            let explicit = HeldSlots::per_layer(vec![(v, 49 - v); 37]);
            assert_eq!(
                pair(streamed.no_file_means(RoutingModel::GenericPrior, &compact, 1.).unwrap()),
                pair(streamed.no_file_means(RoutingModel::GenericPrior, &explicit, 1.).unwrap()),
                "device holdings {v}",
            );
        }
    }

    /// The last slot that makes a bank whole saves the streamed form's own
    /// compute beside its misses: at every expert but one the step runs the
    /// streamed form, at every expert the resident form and misses nothing.
    #[test]
    fn a_whole_bank_saves_the_streamed_forms_compute() {
        let lines = ExpertLines::reference(1_000_000);
        let layers = StreamedLayers::uniform_top_k(vec![32, 32], 4, std::sync::Arc::from([lines, lines]));
        let read = READ;
        let compute = FormSeconds { resident: 0.010, streamed: 0.0115 };
        let step = |slots| layers.step_seconds(RoutingModel::GenericPrior, read, &HeldSlots::bank(slots), 1., compute).total_seconds;
        assert_eq!(step(32), compute.resident, "a whole bank decodes the resident forms and misses nothing");
        assert!(
            step(31) - step(32) >= compute.streamed - compute.resident,
            "{} s at 31 slots, {} s at 32",
            step(31),
            step(32)
        );
    }

    /// A load prices a layer on its own reads from the first it counts, at
    /// every bank size, and on the generic model only where it read
    /// nothing; a bank stops growing where its reads stop falling, first
    /// reads apart.
    #[test]
    fn a_layers_own_reads_price_it_once_it_has_read() {
        // Four experts: reads found at depths 0 and 1, and a first read.
        let reads = LayerReads::of_depths(&[2, 1, 0, 0, 1], &[1, 1, 0, 0, 1]);
        assert_eq!(reads.saturation(), BankSaturation::Slots(2));
        assert_eq!(LayerReads::of_depths(&[0, 0, 0, 0, 3], &[0, 0, 0, 0, 3]).saturation(), BankSaturation::Unobserved);
        let live = LiveDecode { layers: vec![reads], steps: 1, rows: 1., depth: 100 };
        let model = Shares { misses: 0.5, requests: 1. };
        let measured = |slots| live.shares(0, slots, || model);
        assert_eq!(measured(2), Shares { misses: 0.25, requests: 1. }, "a read of 4 at or past 2 slots: the first read");
        assert_eq!(measured(0), Shares { misses: 1., requests: 1. });
        assert_eq!(measured(4).misses, 0.25, "past its deepest read, its first read");
        let none = LiveDecode { layers: vec![LayerReads::of_depths(&[0; 5], &[0; 5])], steps: 1, rows: 1., depth: 100 };
        assert_eq!(none.shares(0, 2, || model), model, "a layer that read nothing is the model's");
        assert_eq!(
            (live.layer_routed(0, || 99.), none.layer_routed(0, || 99.)),
            (LiveObservation::Observed(4.), LiveObservation::Unobserved { prior: 99. }),
            "its 4 reads in its one step"
        );
    }

    /// Deduplicating a period into weighted distinct patterns preserves the
    /// exact step time (both in the small linear path and the hash-map path)
    /// and a prepared period can be reused across compute times.
    #[test]
    fn prepared_period_deduplicates_steps_and_matches_expanded_run() {
        let lines = ExpertLines::reference(1_000_000);
        let layers = StreamedLayers::uniform_top_k(vec![512; 4], 8, std::sync::Arc::from([lines; 4]));
        let held = HeldSlots::tiered(120, 300);
        let prepared = layers.prepare(RoutingModel::GenericPrior, &held, 1.);
        let PeriodKind::WithFile(ref patterns) = prepared.kind else {
            panic!("expected PeriodKind::WithFile when vram + host < experts");
        };
        assert!(patterns.len() <= 8, "expected few distinct patterns, got {}", patterns.len());
        assert_eq!(patterns.iter().map(|(_, count)| *count).sum::<usize>(), 512);

        // Compare against un-deduplicated 512 weight-1 steps.
        let expanded = patterns
            .iter()
            .flat_map(|(runs, count)| std::iter::repeat_n((runs.as_slice(), 1usize), *count))
            .collect::<Vec<_>>();
        for compute in [
            FormSeconds { resident: 0.010, streamed: 0.012 },
            FormSeconds { resident: 0.020, streamed: 0.025 },
        ] {
            let direct = layers.step_seconds(RoutingModel::GenericPrior, READ, &held, 1., compute);
            let reused = prepared.step_seconds(READ, compute);
            assert_eq!(reused, direct);
            let reference = step_inputs(compute.streamed, READ, ReadAhead::NONE, &layers.lines).run(expanded.iter().copied());
            assert_eq!(reused.total_seconds, reference.total);
        }

        // Whole bank skips period construction and returns resident compute.
        let whole = layers.prepare(RoutingModel::GenericPrior, &HeldSlots::bank(512), 1.);
        assert!(matches!(whole.kind, PeriodKind::Whole));
        let compute = FormSeconds { resident: 0.010, streamed: 0.012 };
        assert_eq!(whole.step_seconds(READ, compute), StreamedStep { compute_seconds: 0.010, exposed_seconds: 0., total_seconds: 0.010 });
    }

    /// Prompt miss reads (`pass_reads`) price cold experts via `Pass::Group`
    /// (`ExpertLines::group_stage`), matching runtime `Stages` without
    /// double-counting compute rows the way `Pass::Decode` did on a host-tiered
    /// GPU.
    #[test]
    fn prompt_pass_reads_uses_group_stage_without_compute_double_count() {
        let lines = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);
        let layers = StreamedLayers::uniform_top_k(vec![32, 32], 4, std::sync::Arc::from([lines, lines]));
        // 8 slots in VRAM, 24 disjoint in host tier: every miss is served from host tier.
        let held = HeldSlots::tiered(8, 24);
        let rows = 512.;
        let group_reads = layers.pass_reads(READ, TierTransfer::LinkZeroCopy, &held, rows);
        let more_rows = layers.pass_reads(READ, TierTransfer::LinkZeroCopy, &held, 2048.);
        // At 512 rows all 32 experts are routed, 24 miss VRAM and are staged over the link.
        let expected = 2. * lines.group_stage(&READ, 24, 0);
        assert!((group_reads - expected).abs() < 1e-12, "group_reads={group_reads}, expected={expected}");
        // `Pass::Group` stages each cold expert's weights once (independent of
        // rows once all experts are routed), without charging per-row compute.
        assert!((group_reads - more_rows).abs() < 1e-12, "group_reads ({group_reads}) must stay independent of row count ({more_rows})");
        // Whole bank has zero prompt miss reads.
        assert_eq!(layers.pass_reads(READ, TierTransfer::LinkZeroCopy, &HeldSlots::bank(32), rows), 0.);
    }

    /// A `LiveDecode` with zero counted steps or non-positive/non-finite rows
    /// falls back cleanly to the generic model without dividing by zero or
    /// producing NaN/infinite shares.
    #[test]
    fn live_decode_guards_zero_steps_and_non_positive_rows() {
        let reads = LayerReads::of_depths(&[2, 1, 0, 0, 1], &[1, 1, 0, 0, 1]);
        let model = Shares { misses: 0.5, requests: 0.75 };

        let zero_steps = LiveDecode { layers: vec![reads.clone()], steps: 0, rows: 1., depth: 100 };
        assert_eq!(zero_steps.shares(0, 1, || model), model);
        assert_eq!(zero_steps.layer_routed(0, || 4.), LiveObservation::Unobserved { prior: 4. });

        for bad_rows in [0., -1., f64::NAN, f64::INFINITY] {
            let bad = LiveDecode { layers: vec![reads.clone()], steps: 1, rows: bad_rows, depth: 100 };
            assert_eq!(bad.shares(0, 1, || model), model);
        }
    }

    /// The direct zero-map `step_seconds` fast path for `live = Some(...)`
    /// matches `prepare(Some(&live), ...).step_seconds(...)` across distinct
    /// per-layer read profiles (40 layers x 256 experts).
    #[test]
    fn live_step_seconds_direct_fast_path_matches_prepared_period() {
        let lines = ExpertLines::reference(1_000_000);
        let num_layers = 40usize;
        let experts = 256u64;
        let layers = StreamedLayers::uniform_top_k(
            vec![experts; num_layers],
            8,
            std::sync::Arc::from(vec![lines; num_layers]),
        );
        let live_layers = (0..num_layers)
            .map(|l| {
                let mut misses = vec![0u64; experts as usize + 1];
                let mut requests = vec![0u64; experts as usize + 1];
                misses[0] = 60 + (l as u64 % 7);
                misses[100 + l] = 12 + (l as u64 % 5);
                misses[220 + (l % 20)] = 4 + (l as u64 % 3);
                misses[experts as usize] = 2;
                requests[0] = 10;
                requests[100 + l] = 8;
                requests[220 + (l % 20)] = 3;
                requests[experts as usize] = 1;
                LayerReads::of_depths(&misses, &requests)
            })
            .collect();
        let live = LiveDecode { layers: live_layers, steps: 10, rows: 1., depth: 8192 };
        let compute = FormSeconds { resident: 0.008, streamed: 0.012 };
        for held in [HeldSlots::tiered(227, 29), HeldSlots::tiered(208, 48), HeldSlots::bank(220)] {
            let direct = layers.step_seconds(RoutingModel::LiveObserved(&live), READ, &held, 1., compute);
            let prepared = layers.prepare(RoutingModel::LiveObserved(&live), &held, 1.).step_seconds(READ, compute);
            assert!(
                (direct.total_seconds - prepared.total_seconds).abs() < 1e-12,
                "direct ({}) must match prepared ({}) for {held:?}",
                direct.total_seconds,
                prepared.total_seconds,
            );
            assert!((direct.exposed_seconds - prepared.exposed_seconds).abs() < 1e-12);
            assert_eq!(direct.compute_seconds, prepared.compute_seconds);
        }
    }

    /// Representative `Qwen3.8-Flash-Next` (`L = 48, E = 512, k = 10`) streamed
    /// decode estimates on a 64 GiB M4 Max profile: strictly monotone in held
    /// slots, continuous into near-residency, and avoiding the uniform model's
    /// 7.5x cliff at 70% residency.
    #[test]
    fn near_resident_moe_estimates_reflect_locality_without_cliff() {
        use crate::expert_lines::{GpuLines, HostLines, Nanoseconds, PassLine};
        use crate::lines::RecordLine;
        use std::num::NonZeroU64;

        let zero = PassLine { weights: Nanoseconds::try_from(0).unwrap(), row: Nanoseconds::try_from(0).unwrap() };
        let unified_line = |record_bytes: u64| ExpertLines {
            host: HostLines::unified(
                RecordLine::new(0., 5e-5).unwrap(),
                NonZeroU64::new(record_bytes).unwrap(),
            ),
            gpu: GpuLines::unified(zero),
        };
        let m4_max_ssd = ReadLine::new(3e-4, 1. / 5.5e9).unwrap();

        // IQ3_S (~3.1 MB/expert, C_res ~15 ms, C_str ~17 ms): monotone across residency.
        let iq3_lines = std::sync::Arc::from(vec![unified_line(3_100_000); 48]);
        let iq3 = StreamedLayers::uniform_top_k(vec![512; 48], 10, iq3_lines);
        let iq3_compute = FormSeconds { resident: 0.015, streamed: 0.017 };
        // Frozen synthetic depth tails for the original fixture: 10,000
        // steps, ten selections each. Locality belongs to the supplied trace,
        // never to an unobserved model. Retain all original throughput bars.
        let tails = [
            (0, 100000, 10000), (154, 28472, 9678), (215, 19715, 8934),
            (256, 15357, 8164), (358, 7514, 5465), (435, 3310, 2883),
            (486, 1038, 999), (512, 0, 0),
        ];
        let mut misses = vec![0; 513];
        let mut requests = vec![0; 513];
        for pair in tails.windows(2) {
            let (slot, m, r) = pair[0];
            misses[slot] = m - pair[1].1;
            requests[slot] = r - pair[1].2;
        }
        let live = LiveDecode {
            layers: vec![LayerReads::of_depths(&misses, &requests); 48],
            steps: 10000, rows: 1., depth: 0,
        };
        let tps = |layers: &StreamedLayers, slots: usize, compute: FormSeconds| {
            1. / layers.step_seconds(RoutingModel::LiveObserved(&live), m4_max_ssd, &HeldSlots::bank(slots), 1., compute).total_seconds
        };
        let tps_30 = tps(&iq3, 154, iq3_compute);
        let tps_50 = tps(&iq3, 256, iq3_compute);
        let tps_70 = tps(&iq3, 358, iq3_compute);
        let tps_85 = tps(&iq3, 435, iq3_compute);
        let tps_95 = tps(&iq3, 486, iq3_compute);
        let tps_100 = tps(&iq3, 512, iq3_compute);
        assert!(tps_30 < tps_50 && tps_50 < tps_70 && tps_70 < tps_85 && tps_85 < tps_95 && tps_95 < tps_100);
        // At 70% residency, estimate is ~25 tok/s (not ~9 tok/s); at 95%, >45 tok/s.
        assert!(tps_70 > 20., "70% resident IQ3_S should exceed 20 tok/s, got {tps_70:.2}");
        assert!(tps_95 > 45., "95% resident IQ3_S should exceed 45 tok/s, got {tps_95:.2}");
        assert!((tps_100 - 1. / 0.015).abs() < 1e-6);

        // NVFP4 (~4.9 MB/expert, ~42% resident) and Q6_K_XL (~6.5 MB/expert, ~30% resident).
        let nvfp4 = StreamedLayers::uniform_top_k(vec![512; 48], 10, std::sync::Arc::from(vec![unified_line(4_900_000); 48]));
        let tps_nvfp4 = tps(&nvfp4, 215, FormSeconds { resident: 0.017, streamed: 0.019 });
        let q6 = StreamedLayers::uniform_top_k(vec![512; 48], 10, std::sync::Arc::from(vec![unified_line(6_500_000); 48]));
        let tps_q6 = tps(&q6, 154, FormSeconds { resident: 0.019, streamed: 0.021 });
        assert!(tps_q6 < tps_nvfp4 && tps_nvfp4 < tps_70, "q6={tps_q6:.2}, nvfp4={tps_nvfp4:.2}, iq3={tps_70:.2}");
        assert!(tps_nvfp4 > 8. && tps_q6 > 5., "nvfp4={tps_nvfp4:.2}, q6={tps_q6:.2}");
    }

    /// `serve_decode_uniform` matches `serve_decode` bit-for-bit for both
    /// CPU-enabled and CPU-suppressed `ExpertLines` across `(tier, file, ready, rows)`.
    #[test]
    fn serve_decode_uniform_matches_serve_decode() {
        use crate::expert_lines::{CpuLines, CpuOffload, DiscreteHost, GpuLines, HostLines, Miss, Moves, Nanoseconds, PassLine, RowCost, RowLine, ZERO_FILE_LINE};
        use std::num::NonZeroU64;
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let pass = |w: u32, r: u32| PassLine { weights: ns(w), row: ns(r) };
        let mut gpu = GpuLines::new(pass(150_000, 5_000), pass(20_000, 1_000));
        gpu.moves = Moves { link: ns(80_000), records: 1.0 };
        let with_cpu = ExpertLines {
            host: HostLines::discrete(
                DiscreteHost::new(
                    CpuOffload::Enabled(CpuLines {
                        handshake: ns(50_000),
                        expert: RowLine { one: ns(200_000), row: RowCost::Measured(ns(10_000)) },
                    }),
                    ns(60_000),
                    ns(90_000),
                    ns(220_000),
                    ZERO_FILE_LINE,
                )
                .unwrap(),
                NonZeroU64::new(1_000_000).unwrap(),
            ),
            gpu,
        };
        let mut without_cpu = with_cpu;
        without_cpu.host.as_discrete_mut().unwrap().cpu = CpuOffload::Disabled;
        for lines in [&with_cpu, &without_cpu] {
            for hit_ns in [0.0, 50_000.0, 500_000.0] {
                for tier in [0u64, 1, 3, 8] {
                    for file in [0u64, 1, 2, 6] {
                        for ready in [0.0, 0.0002, 0.0015] {
                            for rows in [1.0, 4.0] {
                                let misses = (0..tier)
                                    .map(|_| ((), Miss { rows, ready_seconds: 0.0 }))
                                    .chain((0..file).map(|_| ((), Miss { rows, ready_seconds: ready })));
                                let reference = lines.serve_decode(hit_ns, misses, |(), _| {});
                                let fast = lines.serve_decode_uniform(hit_ns, tier, file, rows, ready);
                                assert!(
                                    (fast.gpu_ns - reference.gpu_ns).abs() <= 1e-6,
                                    "gpu_ns mismatch: {} vs {}",
                                    fast.gpu_ns,
                                    reference.gpu_ns
                                );
                                assert!(
                                    (fast.cpu_ns - reference.cpu_ns).abs() <= 1e-6,
                                    "cpu_ns mismatch: {} vs {}",
                                    fast.cpu_ns,
                                    reference.cpu_ns
                                );
                                assert_eq!(fast.served_cpu, reference.served_cpu);
                                assert_eq!(fast.link_count, reference.link_count);
                            }
                        }
                    }
                }
            }
        }
    }

    /// `DecodePrice::step` on a wide MoE (`48` layers, `512` experts, `k = 8`,
    /// `LiveDecode` populated per layer) stays fast (no eager `MissModel`
    /// `powf` calls, no per-layer heap allocation, no duplicate `HashMap`).
    #[test]
    fn live_decode_step_stays_fast_at_wide_moe() {
        let experts = 512usize;
        let num_layers = 48usize;
        let lines = ExpertLines::reference(4_000_000);
        let streamed = StreamedLayers::uniform_top_k(vec![experts as u64; num_layers], 8, std::sync::Arc::from(vec![lines; num_layers]));
        let layers = (0..num_layers)
            .map(|layer| {
                let mut misses = vec![0u64; experts + 1];
                let mut requests = vec![0u64; experts + 1];
                for depth in 0..experts {
                    if (depth + layer) % 3 == 0 {
                        misses[depth] = 2;
                        requests[depth] = 1;
                    }
                }
                misses[experts] = 10;
                requests[experts] = 5;
                LayerReads::of_depths(&misses, &requests)
            })
            .collect();
        let live = LiveDecode { layers, steps: 200, rows: 4.0, depth: 2048 };
        let compute = FormSeconds { resident: 0.015, streamed: 0.018 };
        let price = DecodePrice::new(streamed, live, READ, compute);
        let held = HeldSlots::tiered(137, 282);
        let floor = HeldSlots::tiered(10, 282);
        let t0 = std::time::Instant::now();
        let at_held = price.step(&held).total_seconds;
        let at_floor = price.step(&floor).total_seconds;
        let elapsed = t0.elapsed();
        assert!(at_floor >= at_held && at_held > 0.0);
        // Generous upper bound that holds even in unoptimized debug builds.
        assert!(elapsed.as_millis() < 200, "DecodePrice::step pair took {elapsed:?}");
    }

    /// Closed-form `PeriodKind::NoFile` fast path must match the general
    /// `period()` + `run_unique_no_ahead()` evaluation to floating-point
    /// rounding across both generic and per-layer `LiveDecode` holdings.
    #[test]
    fn no_file_closed_form_matches_general_step_model() {
        let experts = 64usize;
        let num_layers = 8usize;
        let lines = ExpertLines::reference(4_000_000);
        let streamed = StreamedLayers::uniform_top_k(
            vec![experts as u64; num_layers],
            4,
            std::sync::Arc::from(vec![lines; num_layers]),
        );
        let layers = (0..num_layers)
            .map(|layer| {
                let mut misses = vec![0u64; experts + 1];
                let mut requests = vec![0u64; experts + 1];
                for depth in 0..experts {
                    if (depth + layer) % 2 == 0 {
                        misses[depth] = 3;
                        requests[depth] = 1;
                    }
                }
                // Zero infinite-depth misses so `vram + host >= experts` has
                // `filed == 0` and exercises `PeriodKind::NoFile`.
                misses[experts] = 0;
                requests[experts] = 0;
                LayerReads::of_depths(&misses, &requests)
            })
            .collect();
        let live = LiveDecode { layers, steps: 50, rows: 1.5, depth: 512 };
        let compute = FormSeconds { resident: 0.006, streamed: 0.008 };
        let per_layer_held = HeldSlots::per_layer((0..num_layers).map(|l| (12 + l * 2, experts)).collect());
        let uniform_held = HeldSlots::tiered(16, experts);

        for (held, routing) in [
            (&uniform_held, RoutingModel::GenericPrior),
            (&per_layer_held, RoutingModel::GenericPrior),
            (&uniform_held, RoutingModel::LiveObserved(&live)),
            (&per_layer_held, RoutingModel::LiveObserved(&live)),
        ] {
            let period = streamed.prepare(routing, held, 1.5);
            assert!(
                matches!(period.kind, PeriodKind::NoFile { .. }),
                "expected NoFile fast path when vram + host >= experts"
            );
            let fast = period.step_seconds(READ, compute);
            let patterns = streamed.period(routing, held, 1.5);
            let general = step_inputs(compute.streamed, READ, ReadAhead::NONE, &streamed.lines)
                .run_unique_no_ahead(patterns.iter().map(|(runs, count)| (runs.as_slice(), *count)));
            assert!(
                (fast.total_seconds - general.total).abs() <= 1e-12,
                "NoFile mismatch: fast={} vs general={}",
                fast.total_seconds,
                general.total
            );
        }
    }
}
