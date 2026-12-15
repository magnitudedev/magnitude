//! Device time comes from the selected graph for its workload. Uncomposed
//! calls, different sequence layouts and route hypotheses use forecasts.

use crate::census::{Census, ClassQuote, RoutedKind};
use crate::expert_lines::{GpuLines, LineError, PassLine};
use seismic_measure::pricing::{self, Bytes, CallSeconds, CallTerm, DevicePrice, ExpertRead, Flops, LaunchSeconds, PriceError, Pricing, Rates, RoutedSlabs, Storage};
use std::collections::BTreeMap;

/// Static distinction between routed MoE calls and non-routed calls inside `call`.
enum CallExperts {
    NonRouted,
    Routed(ExpertRead),
}

/// A class quote covers ordinary decode and single-sequence prefill.
/// A verify pass sharing a history across rows is a different workload.
pub(crate) fn launch_terms(census: &Census, pricing: &Pricing<'_>, sequences: u64, rows: u64, depth: u32) -> Result<LaunchSeconds, PriceError> {
    let canonical = sequences == census.class_sequences(rows)?;
    let quote = if canonical { census.price_quote(rows, depth)? } else { census.quote(rows, depth)? };
    if canonical {
        match quote.as_ref() {
            ClassQuote::Selected { estimate, .. } => {
                return Ok(LaunchSeconds::new(DevicePrice::Selected(estimate.clone()), census.boundaries(), pricing));
            }
            ClassQuote::Unpriced { missing, .. } => return Err(PriceError::MissingRates(*missing)),
            ClassQuote::Forecast(_) => {}
        }
    }
    forecast_terms(census, pricing, sequences, rows, depth, quote.launches(), &|experts| ExpertRead::independent(experts, rows))
}

/// A conditional workload outside the selected offer's scope. Only the
/// dispatch inventory is reused. Its device price is never charged here.
pub(crate) fn forecast_terms(census: &Census, pricing: &Pricing<'_>, sequences: u64, rows: u64, depth: u32, launches: u64, read: &dyn Fn(&RoutedSlabs) -> ExpertRead) -> Result<LaunchSeconds, PriceError> {
    let rates = &pricing.figures.rates;
    let calls = (0..census.kinds().len())
        .map(|kind| {
            let experts = match census.kinds()[kind].experts.as_ref() {
                Some(slabs) => CallExperts::Routed(read(slabs)),
                None => CallExperts::NonRouted,
            };
            let seconds = call(census, kind, rates, sequences, rows, depth, experts)?;
            Ok(CallTerm { seconds, multiplicity: census.multiplicity(kind) })
        })
        .collect::<Result<Vec<_>, PriceError>>()?;
    pricing::compose(calls, launches, census.boundaries(), pricing)
}

/// The routed calls of a streamed layer of `kind` in a launch of `rows`
/// rows of `sequences` sequences, their experts computing `picks` picks
/// routed independently, priced at `pricing` at no context: the sum of the
/// calls' seconds, composed, with none of the launch's own terms beside
/// them.
///
/// # Panics
/// Where a routed call reads history: it reads none at any depth.
pub(crate) fn routed_seconds(census: &Census, kind: RoutedKind, pricing: &Pricing<'_>, sequences: u64, rows: u64, picks: u64) -> Result<f64, PriceError> {
    let rates = &pricing.figures.rates;
    let calls = census.routed(kind).iter().try_fold(0.0, |seconds, &at| {
        let work = &census.kinds()[at];
        assert!(work.history.is_none(), "invariant violated: a routed call of {kind:?} reads history");
        let read = match work.experts.as_ref() {
            Some(experts) => CallExperts::Routed(ExpertRead::picked(experts, picks)),
            None => CallExperts::NonRouted,
        };
        Ok::<_, PriceError>(seconds + call(census, at, rates, sequences, rows, 0, read)?.total())
    })?;
    let quote = census.launches(rows)?;
    let count = quote.routed().get(&kind).ok_or_else(|| {
        PriceError::Launches(format!("no isolated launch count for {kind:?} at {rows} rows"))
    })?;
    Ok(pricing.figures.composition.clone()? * (calls + *count as f64 * rates.launch))
}

/// A call of `census`'s kind `kind` in a launch of `rows` rows of
/// `sequences` sequences at `depth`, priced at `rates`: within the decode
/// row classes in its decode form, its routed experts read as `read` says
/// ([`pricing::decode_call_seconds`]); beyond them in its prefill form, its
/// rows routing independently ([`pricing::call_seconds`]).
fn call(census: &Census, kind: usize, rates: &Rates, sequences: u64, rows: u64, depth: u32, read: CallExperts) -> Result<CallSeconds, PriceError> {
    assert!(sequences >= 1 && sequences <= rows, "invariant violated: {sequences} sequences over {rows} rows");
    let work = &census.kinds()[kind];
    let read = match read {
        CallExperts::NonRouted => None,
        CallExperts::Routed(r) => Some(r),
    };
    match census.decodes(rows) {
        true => pricing::decode_call_seconds(work, rates, rows, sequences, depth, read),
        false => pricing::call_seconds(work, rates, rows, sequences, depth),
    }
}

/// One decode step's time at `depth` over `sequences` sequences, a row
/// each: only where their rows run the decode forms
/// ([`Census::decode_step`]).
pub fn step_seconds(census: &Census, pricing: &Pricing<'_>, sequences: u64, depth: u32) -> Result<LaunchSeconds, PriceError> {
    census.decode_step(sequences)?;
    launch_terms(census, pricing, sequences, sequences, depth)
}

/// Calibrated host-storage route status for a streamed layer's link line.
/// Eliminates the uncalibrated `Unread` state by construction: callers must
/// supply calibrated host rates (`Read`), declare unified memory (`Unified`),
/// or record an explicit unobtainable reason (`Unobtainable`).
#[derive(Clone, Debug, PartialEq)]
pub enum HostReads {
    /// Host-storage routes are calibrated and verified in `Rates`.
    Read,
    /// Unified memory: no discrete host-storage route is needed.
    Unified,
    /// Host-storage route cannot be measured on this target, with exact reason.
    Unobtainable(String),
}

/// Result of resolving a streamed layer's GPU lines from calibrated [`ExpertPass`] rates.
#[derive(Clone, Debug, PartialEq)]
pub enum HostStorageAccess {
    /// Unified memory: device resident line applies in place (`link == resident`, `baseline_dma == 0`).
    Unified(GpuLines),
    /// Discrete GPU with calibrated host-storage link line and device resident line.
    Discrete(GpuLines),
    /// Host-storage route cannot be obtained on this device, with reason.
    Unobtainable(String),
}

impl HostStorageAccess {
    /// Extract the calibrated [`GpuLines`] when host storage is accessible (`Unified` or `Discrete`).
    pub const fn gpu_lines(&self) -> Option<GpuLines> {
        match self {
            Self::Unified(lines) | Self::Discrete(lines) => Some(*lines),
            Self::Unobtainable(_) => None,
        }
    }
}

/// What a routed pass over a streamed layer's experts costs on this
/// executor: a pass reads each distinct expert it routes to once and
/// computes every choice, so it costs, as a call does, the slower of its
/// experts' weights at their format's rate (each expert one record of its
/// bank group's tensors, as resident) and its choices' arithmetic over
/// their format's throughput. A routed kind's layers are alike
/// ([`RoutedKind`]), so each kind is priced once.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertPass {
    rates: Rates,
    /// Each kind's expert: its bytes and its FLOPs a choice, by format.
    kinds: BTreeMap<RoutedKind, (Vec<Bytes>, Vec<Flops>)>,
    /// Each streamed layer's kind, in decoder order.
    layers: Vec<RoutedKind>,
    host: HostReads,
}

impl ExpertPass {
    /// The passes of streamed layers each of its kind and whose expert is
    /// its bytes and FLOPs a choice (`layers`, in decoder order), at
    /// `rates`, which read host storage as `host` says.
    ///
    /// # Panics
    /// Where two layers of one kind have other experts.
    pub fn new(rates: Rates, layers: Vec<(RoutedKind, Vec<Bytes>, Vec<Flops>)>, host: HostReads) -> Result<Self, PriceError> {
        let mut kinds = BTreeMap::<RoutedKind, (Vec<Bytes>, Vec<Flops>)>::new();
        let layers = layers
            .into_iter()
            .map(|(kind, bytes, flops)| {
                let known = kinds.entry(kind).or_insert_with(|| (bytes.clone(), flops.clone()));
                assert_eq!(*known, (bytes, flops), "invariant violated: layers of {kind:?} have other experts");
                kind
            })
            .collect();
        for (bytes, flops) in kinds.values() {
            rates.require_operations(Storage::Device, bytes, flops)?;
            if matches!(host, HostReads::Read) {
                rates.require_operations(Storage::Host, bytes, &[])?;
            }
        }
        Ok(Self { rates, kinds, layers, host })
    }

    /// Streamed layer `layer`'s kind.
    pub fn kind(&self, layer: usize) -> RoutedKind {
        self.layers[layer]
    }

    /// The kind's expert.
    fn of(&self, kind: RoutedKind) -> &(Vec<Bytes>, Vec<Flops>) {
        self.kinds.get(&kind).unwrap_or_else(|| panic!("invariant violated: {kind:?} is none of the pass's"))
    }

    /// The seconds of a pass at a layer of kind `kind` reading `experts`
    /// experts for `choices` choices.
    pub(crate) fn kind_seconds(&self, kind: RoutedKind, experts: f64, choices: f64) -> f64 {
        let (bytes, flops) = self.of(kind);
        self.rates.weights(bytes, experts).max(self.rates.compute(flops, choices))
    }

    /// The seconds of a pass at streamed layer `layer` reading `experts`
    /// experts for `choices` choices.
    pub fn seconds(&self, layer: usize, experts: f64, choices: f64) -> f64 {
        self.kind_seconds(self.kind(layer), experts, choices)
    }

    /// Streamed layer `layer`'s expert: its resident record's bytes and its
    /// FLOPs a choice, every format's together.
    pub fn expert(&self, layer: usize) -> (u64, u64) {
        let (bytes, flops) = self.of(self.kind(layer));
        (bytes.iter().map(|bytes| bytes.bytes).sum(), flops.iter().map(|flops| flops.flops).sum())
    }

    /// Why host storage routes are unobtainable for good, if applicable.
    pub fn host_unobtainable(&self) -> Option<&str> {
        match &self.host {
            HostReads::Unobtainable(reason) => Some(reason),
            HostReads::Read | HostReads::Unified => None,
        }
    }

    /// Streamed layer `layer`'s GPU lines ([`HostStorageAccess`]) from calibrated rates:
    /// - [`HostStorageAccess::Discrete`]: calibrated host-storage link line + resident device line.
    /// - [`HostStorageAccess::Unified`]: resident device line in place.
    /// - [`HostStorageAccess::Unobtainable`]: explicit reason why host storage is unobtainable.
    pub fn lines(&self, layer: usize) -> Result<HostStorageAccess, LineError> {
        let (bytes, flops) = self.of(self.kind(layer));
        let row = self.rates.compute(flops, 1.);
        let line = |storage| PassLine::of(self.rates.weights_in(storage, bytes, 1.), row);
        match &self.host {
            HostReads::Read => Ok(HostStorageAccess::Discrete(GpuLines::new(
                line(Storage::Host)?,
                line(Storage::Device)?,
            ))),
            HostReads::Unified => Ok(HostStorageAccess::Unified(GpuLines::unified(
                line(Storage::Device)?,
            ))),
            HostReads::Unobtainable(reason) => Ok(HostStorageAccess::Unobtainable(reason.clone())),
        }
    }
}
