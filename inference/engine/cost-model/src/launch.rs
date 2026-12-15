//! The price of a loaded model's launches ([`LaunchPrices`]): a launch of
//! some rows at some depth in each form the load decodes in, its experts
//! held whole and as the load plans them, from the load's censuses and the
//! machine's figures.
//!
//! A matching offer pays the selected device estimate plus host terms.
//! Route-specific front passes and noncanonical sequence layouts are
//! conditional forecasts. In the streamed form the price is device time;
//! what its misses add is the step model's apart
//! (`StreamedLayers::step_seconds`), over a miss rate (the generic model's,
//! or the residency's live reads) and the lines its links read at.
//!
//! A load's prices are one immutable snapshot: cloning shares it.

use crate::census::{Census, RoutedKind};
use crate::compute::{forecast_terms, launch_terms, routed_seconds};
use crate::speculative::{DraftCensus, DraftMethod, SpeculativePrice};
use crate::streamed::FormSeconds;
use crate::UnitRate;
use seismic_measure::pricing::{expert_union, DevicePrice, ExpertRead, Figures, LaunchSeconds, PriceError, Pricing, RoutedSlabs};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Decomposition of one launch's wall-clock seconds into pure device execution
/// time (already including device kernel dispatch overhead) and host
/// submission/synchronization round-trip overhead (`step + boundaries`).
///
/// Invariant: `self.total() == self.device_seconds + self.host_round_trip_seconds`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchTimingBreakdown {
    pub device_seconds: f64,
    pub host_round_trip_seconds: f64,
}

impl LaunchTimingBreakdown {
    pub const fn total(self) -> f64 {
        self.device_seconds + self.host_round_trip_seconds
    }

    pub(crate) fn from_launch_seconds(terms: &LaunchSeconds) -> Self {
        let device_seconds = match &terms.device {
            DevicePrice::Selected(estimate) => estimate.wall_us * 1e-6,
            DevicePrice::Forecast {
                calls,
                dispatch_seconds,
                composition,
                ..
            } => {
                composition
                    * (dispatch_seconds
                        + calls
                            .iter()
                            .map(|call| call.multiplicity as f64 * call.seconds.total())
                            .sum::<f64>())
            }
        };
        Self {
            device_seconds,
            host_round_trip_seconds: terms.step + terms.boundaries,
        }
    }
}

/// Per-form (`resident` and `streamed`) [`LaunchTimingBreakdown`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FormTimingBreakdown {
    pub resident: LaunchTimingBreakdown,
    pub streamed: LaunchTimingBreakdown,
}

impl FormTimingBreakdown {
    pub const fn total(self) -> FormSeconds {
        FormSeconds {
            resident: self.resident.total(),
            streamed: self.streamed.total(),
        }
    }
}

/// A load's target censuses: of a load holding its experts whole, its
/// launch; of one that banks them, its launch with its experts held whole
/// (`resident`) and in its streamed form (`streamed`).
#[derive(Clone, Debug, PartialEq)]
pub enum TargetCensus {
    Resident(Census),
    Banked { resident: Census, streamed: Census },
}

impl TargetCensus {
    /// A load holding its experts whole.
    pub const fn resident(census: Census) -> Self {
        Self::Resident(census)
    }

    /// A load banking its experts with both resident and streamed censuses.
    pub const fn banked(resident: Census, streamed: Census) -> Self {
        Self::Banked { resident, streamed }
    }

    /// Its censuses, each once: those the figures it is priced at cover.
    pub fn censuses(&self) -> Vec<&Census> {
        match self {
            Self::Resident(census) => vec![census],
            Self::Banked { resident, streamed } => vec![resident, streamed],
        }
    }

    /// `launch` in each form: its experts held whole, and as the load plans
    /// them, which a load holding them whole decodes alike.
    pub fn each(&self, launch: impl Fn(&Census) -> Result<LaunchSeconds, PriceError>) -> Result<FormSeconds, PriceError> {
        self.each_breakdown(launch).map(FormTimingBreakdown::total)
    }

    /// Per-form [`LaunchTimingBreakdown`] separating pure device execution time
    /// from host step/boundary round-trip overhead.
    pub fn each_breakdown(
        &self,
        launch: impl Fn(&Census) -> Result<LaunchSeconds, PriceError>,
    ) -> Result<FormTimingBreakdown, PriceError> {
        match self {
            Self::Resident(census) => {
                let breakdown = LaunchTimingBreakdown::from_launch_seconds(&launch(census)?);
                Ok(FormTimingBreakdown { resident: breakdown, streamed: breakdown })
            }
            Self::Banked { resident, streamed } => Ok(FormTimingBreakdown {
                resident: LaunchTimingBreakdown::from_launch_seconds(&launch(resident)?),
                streamed: LaunchTimingBreakdown::from_launch_seconds(&launch(streamed)?),
            }),
        }
    }

    /// The census whose decode rows each of its censuses has
    /// ([`LaunchPrices::new`]).
    fn decoding(&self) -> &Census {
        match self {
            Self::Resident(census) | Self::Banked { resident: census, .. } => census,
        }
    }
}

/// Observed fraction of routed picks held in the bank (Exogenous E3).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HeldFraction {
    /// No bank-held fraction observed yet: conservative upper bound `1.0`
    /// (every pick held).
    #[default]
    UnobservedPriorOne,
    /// Observed fraction of picks held in `[0.0, 1.0]`.
    Observed(UnitRate),
}

impl HeldFraction {
    pub const fn factor(self) -> f64 {
        match self {
            Self::UnobservedPriorOne => 1.0,
            Self::Observed(rate) => rate.get(),
        }
    }
}

/// Per-lag fresh-expert count model for front rows (Exogenous E3).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum FreshLagModel {
    /// No lag observations yet: every lag uses the independent uniform union bound.
    #[default]
    IndependentUniform,
    /// Observed mean fresh experts per layer for lags `1..=observed.len()`,
    /// falling back explicitly to the independent uniform union bound for deeper lags.
    ObservedWithIndependentTail(Vec<f64>),
}

impl FreshLagModel {
    fn fresh_at(&self, experts: &RoutedSlabs, lag: u64) -> f64 {
        let independent = || {
            expert_union(experts.experts, experts.selected, lag + 1)
                - expert_union(experts.experts, experts.selected, lag)
        };
        match self {
            Self::IndependentUniform => independent(),
            Self::ObservedWithIndependentTail(observed) => match observed.get(lag as usize - 1) {
                Some(&measured) => measured,
                None => independent(),
            },
        }
    }
}

/// How a sequence's rows route, as the decode measured it: what a front
/// pass's rows read of a streamed layer's experts (Exogenous E3).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrontRoutes {
    pub fresh: FreshLagModel,
    pub held: HeldFraction,
}

impl FrontRoutes {
    /// Construct observed lag counts and held fraction in `[0.0, 1.0]`.
    pub fn observed(fresh: Vec<f64>, held: f64) -> Result<Self, crate::InvalidRate> {
        Ok(Self {
            fresh: FreshLagModel::ObservedWithIndependentTail(fresh),
            held: HeldFraction::Observed(UnitRate::try_new(held)?),
        })
    }

    /// The experts a sequence's exact row and its `ahead` front rows read
    /// of a layer of `experts`, a layer's mean, the front rows' fresh
    /// experts read where held (`streamed`) or all of them.
    fn sequence(&self, experts: &RoutedSlabs, ahead: u64, streamed: bool) -> f64 {
        let fresh = (1..=ahead).map(|lag| self.fresh.fresh_at(experts, lag)).sum::<f64>();
        let held = match streamed {
            true => self.held.factor(),
            false => 1.,
        };
        experts.selected as f64 + held * fresh
    }

    /// What a launch of `requests` sequences' exact rows, `fronted` of them
    /// with `ahead` front rows each, reads of a layer of `experts`: the
    /// sequences route independently of one another, the union of their
    /// experts; it computes every pick of its rows, the most its front rows
    /// can compute.
    fn read(&self, experts: &RoutedSlabs, requests: u64, fronted: u64, ahead: u64, streamed: bool) -> ExpertRead {
        let total = experts.experts as f64;
        let missed = |read: f64, sequences: u64| (1. - read / total).clamp(0., 1.).powf(sequences as f64);
        let unread = missed(experts.selected as f64, requests - fronted) * missed(self.sequence(experts, ahead, streamed), fronted);
        ExpertRead { experts: total * (1. - unread), picks: ((requests + fronted * ahead) * experts.selected) as f64 }
    }
}

/// Static load-time speculation configuration: whether a censused drafter is attached.
#[derive(Clone, Debug, PartialEq)]
pub enum Speculation {
    Disabled,
    Enabled(DraftCensus),
}

/// Static structural drafter class of a [`LaunchPrices`] snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftStatus {
    Disabled,
    Enabled(DraftMethod),
}

/// Result of pricing a speculative drafter launch for `generated` proposals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DraftLaunch {
    /// This load has [`Speculation::Disabled`].
    NoDrafter,
    /// `generated == 0` requires no drafter launch.
    ZeroProposals,
    /// Priced drafter launch duration in seconds.
    Seconds(f64),
}

impl DraftLaunch {
    pub const fn seconds(self) -> Option<f64> {
        match self {
            Self::Seconds(s) => Some(s),
            Self::NoDrafter | Self::ZeroProposals => None,
        }
    }
}

/// What a load's prices are priced from: its censuses at its figures, each
/// launch priced kept (`priced`), a function of its sequences, rows and
/// exact depth alone, so a launch priced again reads what it priced the
/// first time.
#[derive(Debug)]
struct Source {
    target: TargetCensus,
    speculation: Speculation,
    figures: Figures,
    lookahead: bool,
    priced: Mutex<HashMap<(u32, u32, u32), FormTimingBreakdown>>,
    priced_verify: Mutex<HashMap<(u32, u32, u32), FormTimingBreakdown>>,
    priced_draft: Mutex<HashMap<(u32, u8, u32), f64>>,
}

/// The price of a loaded model's launches: one immutable snapshot of its
/// censuses priced at the machine's figures.
#[derive(Clone, Debug)]
pub struct LaunchPrices {
    source: Arc<Source>,
}

impl LaunchPrices {
    /// The prices of a load of `target`'s censuses at `figures`, its decode
    /// under `lookahead`, with speculation disabled.
    ///
    /// # Panics
    /// Where target censuses decode up to different rows.
    pub fn new(target: TargetCensus, figures: Figures, lookahead: bool) -> Self {
        Self::with_speculation(target, Speculation::Disabled, figures, lookahead)
    }

    /// The prices of a load of `target`'s and a censused `draft`'s censuses at
    /// `figures`, its plain decode under `lookahead`.
    ///
    /// # Panics
    /// Where target censuses decode up to different rows.
    pub fn with_draft(target: TargetCensus, draft: DraftCensus, figures: Figures, lookahead: bool) -> Self {
        Self::with_speculation(target, Speculation::Enabled(draft), figures, lookahead)
    }

    /// The prices of a load of `target`'s censuses and static [`Speculation`]
    /// configuration at `figures`, its plain decode under `lookahead`.
    ///
    /// # Panics
    /// Where target censuses decode up to different rows.
    pub fn with_speculation(target: TargetCensus, speculation: Speculation, figures: Figures, lookahead: bool) -> Self {
        let decode_rows = target.decoding().decode_rows();
        for census in target.censuses() {
            assert_eq!(census.decode_rows(), decode_rows, "invariant violated: a load's censuses decode up to the same rows");
        }
        Self {
            source: Arc::new(Source {
                target,
                speculation,
                figures,
                lookahead,
                priced: Mutex::default(),
                priced_verify: Mutex::default(),
                priced_draft: Mutex::default(),
            }),
        }
    }

    /// The structural drafter status of this load.
    pub fn draft_status(&self) -> DraftStatus {
        match &self.source.speculation {
            Speculation::Disabled => DraftStatus::Disabled,
            Speculation::Enabled(draft) => DraftStatus::Enabled(draft.method),
        }
    }

    /// Measured wall-clock cost (seconds) of one host-synchronized GPU boundary
    /// (`Figures::step_round_trip`).
    pub fn step_round_trip_seconds(&self) -> f64 {
        self.source.figures.step_round_trip
    }

    /// Measured per-launch device submission overhead (seconds) (`Rates::launch`).
    pub fn launch_seconds(&self) -> f64 {
        self.source.figures.rates.launch
    }

    /// Prior wall-clock seconds of a drafter launch generating `generated`
    /// proposals for `sequences` sequences at `depth` tokens, unpipelined
    /// (`lookahead: false`). Distinguishes [`DraftLaunch::NoDrafter`] from
    /// [`DraftLaunch::ZeroProposals`].
    pub fn draft_seconds(&self, sequences: u32, generated: u8, depth: u32) -> Result<DraftLaunch, PriceError> {
        let Source { speculation, figures, priced_draft, .. } = &*self.source;
        let Speculation::Enabled(draft) = speculation else {
            return Ok(DraftLaunch::NoDrafter);
        };
        let Some(width) = draft.width(generated) else {
            return Ok(DraftLaunch::ZeroProposals);
        };
        let key = (sequences, width.proposals, depth);
        {
            let cache = priced_draft.lock().expect("a load's priced draft launches");
            if let Some(&seconds) = cache.get(&key) {
                return Ok(DraftLaunch::Seconds(seconds));
            }
        }
        let seconds = SpeculativePrice::draft_launch(width, figures, u64::from(sequences.max(1)), depth)?;
        priced_draft.lock().expect("a load's priced draft launches").insert(key, seconds);
        Ok(DraftLaunch::Seconds(seconds))
    }

    /// Whether the target model uses a banked/streamed MoE plan (whose live step
    /// time includes streaming miss service, so GPU-only `.resident` launch priors
    /// must not be used in place of `StreamedVerifyPrior`).
    pub fn is_banked(&self) -> bool {
        matches!(self.source.target, TargetCensus::Banked { .. })
    }

    /// Whether the drafter itself runs banked/streamed routed layers (so its
    /// launch durations depend on the expert bank's physical `regime_epoch`).
    pub fn is_draft_banked(&self) -> bool {
        match &self.source.speculation {
            Speculation::Disabled => false,
            Speculation::Enabled(draft) => {
                draft.banked || draft.widths.iter().any(|w| w.census.has_routed())
            }
        }
    }

    /// Prior wall-clock seconds of an unpipelined speculative verify launch
    /// (`lookahead: false`) of `rows` rows for `sequences` sequences at
    /// `depth` tokens, decomposed into `device_seconds` and
    /// `host_round_trip_seconds` in each form (`resident` and `streamed`).
    pub fn verify_breakdown(
        &self,
        sequences: u32,
        rows: u32,
        depth: u32,
    ) -> Result<FormTimingBreakdown, PriceError> {
        let Source { target, figures, priced_verify, .. } = &*self.source;
        let key = (sequences, rows, depth);
        {
            let cache = priced_verify.lock().expect("a load's priced verify launches");
            if let Some(&breakdown) = cache.get(&key) {
                return Ok(breakdown);
            }
        }
        let pricing = Pricing { figures, lookahead: false };
        let breakdown =
            target.each_breakdown(|census| launch_terms(census, &pricing, sequences.into(), rows.into(), depth))?;
        priced_verify.lock().expect("a load's priced verify launches").insert(key, breakdown);
        Ok(breakdown)
    }

    /// Prior wall-clock seconds of an unpipelined speculative verify launch
    /// (`lookahead: false`) of `rows` rows for `sequences` sequences at
    /// `depth` tokens, in each form (`resident` and `streamed`).
    pub fn verify_seconds(&self, sequences: u32, rows: u32, depth: u32) -> Result<FormSeconds, PriceError> {
        self.verify_breakdown(sequences, rows, depth).map(FormTimingBreakdown::total)
    }

    /// Prior wall-clock seconds of a plain 1-row-per-sequence decode launch of
    /// `sequences` sequences at `depth` tokens under the load's `lookahead`
    /// policy, decomposed into `device_seconds` and `host_round_trip_seconds`
    /// in each form.
    pub fn plain_breakdown(&self, sequences: u32, depth: u32) -> Result<FormTimingBreakdown, PriceError> {
        self.target_breakdown(sequences, sequences, depth)
    }

    /// Prior wall-clock seconds of a plain 1-row-per-sequence decode launch of
    /// `sequences` sequences at `depth` tokens under the load's `lookahead`
    /// policy, in each form.
    pub fn plain_seconds(&self, sequences: u32, depth: u32) -> Result<FormSeconds, PriceError> {
        self.plain_breakdown(sequences, depth).map(FormTimingBreakdown::total)
    }

    /// The sequences a launch of `rows` rows runs: beyond the decode rows
    /// the prefill of one, else the decode step of a row each
    /// ([`Census::decode_step`]).
    fn sequences(&self, rows: u32) -> Result<u32, PriceError> {
        let sequences = self.source.target.decoding().class_sequences(rows.into())?;
        Ok(u32::try_from(sequences).expect("sequence count cannot exceed requested rows"))
    }

    /// The load's launch of `rows` rows at `depth` tokens in each form, as
    /// a launch of that many rows runs ([`Self::sequences`]).
    pub fn launch(&self, rows: u32, depth: u32) -> Result<FormSeconds, PriceError> {
        self.target(self.sequences(rows)?, rows, depth)
    }

    /// The seconds of the routed calls of a streamed layer of `kind` in a
    /// launch of `rows` rows as it runs ([`Self::sequences`]), their experts
    /// computing `picks` picks (the exact rows' and those a two-row pass's
    /// front rows compute): the front gate's one price of a front value,
    /// at no context, as a routed call reads none.
    ///
    /// # Panics
    /// Where the load banks no experts, or `kind` is none of its streamed
    /// layers'.
    pub fn routed(&self, kind: RoutedKind, rows: u32, picks: u32) -> Result<f64, PriceError> {
        let Source { target, figures, lookahead, .. } = &*self.source;
        let TargetCensus::Banked { streamed, .. } = target else {
            panic!("invariant violated: a load holding its experts whole has no streamed layer's routed calls");
        };
        let sequences = self.sequences(rows)?;
        routed_seconds(streamed, kind, &Pricing { figures, lookahead: *lookahead }, sequences.into(), rows.into(), picks.into())
    }

    /// A front pass of `requests` requests' exact rows, `fronted` of them
    /// running `ahead` front rows each, at `depth` tokens in each form, its
    /// routed calls reading their experts as `routes` says
    /// ([`FrontRoutes`]): what the regime prices a depth it has not
    /// measured by. Not kept: its routes are the decode's live measure.
    ///
    /// # Panics
    /// Where `fronted` exceeds `requests`.
    pub fn front(&self, requests: u32, fronted: u32, ahead: u32, depth: u32, routes: &FrontRoutes) -> Result<FormSeconds, PriceError> {
        assert!(fronted <= requests, "invariant violated: {fronted} of {requests} requests front");
        let Source { target, figures, lookahead, .. } = &*self.source;
        let (requests, fronted, ahead) = (u64::from(requests), u64::from(fronted), u64::from(ahead));
        let rows = requests + fronted * ahead;
        target.decoding().decode_step(rows)?;
        let pricing = Pricing { figures, lookahead: *lookahead };
        // The interpolation ratio compares counterfactual route forecasts
        // at both ends, including the zero-front baseline. A class estimate
        // does not include this specific sequence overlap or held fraction.
        let launch = |census: &Census, streamed: bool| {
            let dispatches = census.quote(rows, depth)?.launches();
            forecast_terms(census, &pricing, requests, rows, depth, dispatches, &|experts| {
                routes.read(experts, requests, fronted, ahead, streamed)
            }).map(|terms| terms.total())
        };
        Ok(match target {
            TargetCensus::Resident(census) => {
                let seconds = launch(census, false)?;
                FormSeconds { resident: seconds, streamed: seconds }
            }
            TargetCensus::Banked { resident, streamed } => FormSeconds { resident: launch(resident, false)?, streamed: launch(streamed, true)? },
        })
    }

    /// Per-form [`LaunchTimingBreakdown`] of `rows` rows of `sequences`
    /// sequences at `depth` tokens ([`launch_terms`]), cached once priced.
    pub fn target_breakdown(
        &self,
        sequences: u32,
        rows: u32,
        depth: u32,
    ) -> Result<FormTimingBreakdown, PriceError> {
        let Source { target, figures, lookahead, priced, .. } = &*self.source;
        let mut priced = priced.lock().expect("a load's priced launches");
        if let Some(&breakdown) = priced.get(&(sequences, rows, depth)) {
            return Ok(breakdown);
        }
        let pricing = Pricing { figures, lookahead: *lookahead };
        let breakdown =
            target.each_breakdown(|census| launch_terms(census, &pricing, sequences.into(), rows.into(), depth))?;
        priced.insert((sequences, rows, depth), breakdown);
        Ok(breakdown)
    }

    /// The load's launch of `rows` rows of `sequences` sequences at `depth`
    /// tokens in each form ([`launch_terms`]), kept once priced; a refusal
    /// is not kept. A two-row decode launch's sequences are its requests,
    /// fewer than its rows.
    pub fn target(&self, sequences: u32, rows: u32, depth: u32) -> Result<FormSeconds, PriceError> {
        self.target_breakdown(sequences, rows, depth).map(FormTimingBreakdown::total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Measured `fresh` sums exceeding `total` experts saturate at `total`
    /// rather than raising a negative base to `sequences` and yielding
    /// negative or out-of-range `experts`.
    #[test]
    fn front_routes_read_saturates_when_fresh_exceeds_total() {
        let experts = RoutedSlabs { experts: 16, selected: 4, slab_bytes: Vec::new(), slab_flops: Vec::new() };
        // selected + fresh = 4 + 40 = 44 > 2 * 16: unclamped `1 - 44/16 = -1.75`
        // would give `(-1.75)^2 > 1` and negative `experts` for `fronted = 2`.
        let oversaturated = FrontRoutes {
            fresh: FreshLagModel::ObservedWithIndependentTail(vec![20., 20.]),
            held: HeldFraction::Observed(UnitRate::ONE),
        };
        for (requests, fronted) in [(1, 1), (2, 2), (4, 2), (3, 3)] {
            let read = oversaturated.read(&experts, requests, fronted, 2, true);
            assert!(read.experts.is_finite());
            assert_eq!(read.experts, 16.);
            assert_eq!(read.picks, ((requests + fronted * 2) * 4) as f64);
        }
        // Zero fronted sequences ignore the oversaturated front factor.
        let unfronted = oversaturated.read(&experts, 2, 0, 2, true);
        let expected = 16. * (1. - (1. - 4. / 16f64).powf(2.));
        assert!((unfronted.experts - expected).abs() < 1e-12);
    }

    #[test]
    fn breakdown_separates_device_and_host_round_trip_and_sums_to_total() {
        use crate::census::{Launches, StepLaunches};
        use seismic_measure::pricing::{Bytes, Flops, Format, Rates, RowSlopeLine, Storage, Work};
        use std::collections::BTreeMap;

        let f16 = Format("f16");
        let work = Work {
            weights: vec![Bytes { format: f16, bytes: 1_000_000 }],
            row_flops: vec![Flops { format: f16, flops: 2_000_000 }],
            ..Work::default()
        };
        let launches = Launches::for_classes(8, [1, 2, 4, 8], |_| {
            Ok(StepLaunches { total: 4, routed: BTreeMap::new() })
        });
        let census = Census::new([(work, None)], 2, launches);
        let figures = Figures {
            rates: Rates {
                activation: f16,
                weights: vec![(Storage::Device, f16, 100e9)],
                flops: vec![(f16, 100e12)],
                history: Vec::new(),
                launch: 5e-6,
                decode: Some(RowSlopeLine { fixed: 0.0, row: 1.0 / 20e12 }),
            },
            composition: Ok(1.0),
            step_pipelined: 0.0002,
            step_round_trip: 0.0015,
        };
        let prices = LaunchPrices::new(TargetCensus::resident(census), figures, true);

        let plain_b = prices.plain_breakdown(1, 0).unwrap().resident;
        let plain_s = prices.plain_seconds(1, 0).unwrap().resident;
        assert!((plain_b.host_round_trip_seconds - (0.0002 + 2.0 * 0.0015)).abs() < 1e-15);
        assert!((plain_b.device_seconds + plain_b.host_round_trip_seconds - plain_s).abs() < 1e-15);

        let verify_b = prices.verify_breakdown(1, 4, 0).unwrap().resident;
        let verify_s = prices.verify_seconds(1, 4, 0).unwrap().resident;
        assert!((verify_b.host_round_trip_seconds - (0.0015 + 2.0 * 0.0015)).abs() < 1e-15);
        assert!((verify_b.device_seconds + verify_b.host_round_trip_seconds - verify_s).abs() < 1e-15);
    }
}
