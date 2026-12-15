//! A streamed plan's layers as the cost model prices them
//! ([`magnitude_cost_model::StreamedLayers`]), from the plan's structure and
//! the machine's stored figures ([`StreamedFigures`]). Exact bank forms
//! can be measured before a model is loaded and reused across models.

use super::cost::{host_lines, BankLines, HostLinesError};
use super::executor_costs::ExecutorCosts;
use super::priced::Priced;
use super::requests::{Outstanding, PendingPrices, PointRequest, PointRequests, SiteRequest, Waiter};
use super::streaming_costs::{ConvertCosts, ConvertForm, MemoryCosts, StorageCosts, TierCopyCosts};
use crate::planning::ExpertBankPlan;
use magnitude_cost_model::{
    CpuLines, CpuOffload, ExpertPass, HostLines, HostTier, LandingLine, ReadLine, RecordLine,
    StreamedLayers,
};
use seismic::measure::{InvalidLine, Record, RecordStore, StoreError};
use seismic::{DeviceTopology, Executor, PointKey};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub struct StreamedFigures {
    pub read: ReadLine,
    pub memory: Option<f64>,
    pub site: Option<SitePrices>,
    #[cfg(test)]
    pub(crate) synthetic_site: Option<CpuLines>,
    #[cfg(any(test, feature = "fixtures"))]
    pub convert: Option<f64>,
    /// Measured H2D DMA transfer line on discrete devices. Unified devices
    /// do not need a host-to-device transfer.
    pub transfer: Option<ReadLine>,
    /// Measured routed quantized zero-copy read rate (`TierCopyCosts::routed_zerocopy_byte_seconds`,
    /// in seconds/byte) when already recorded on a discrete device.
    pub routed_zerocopy: Option<f64>,
    /// Measured bulk contiguous host-mapped SM-pull rate (`TierCopyCosts::sm_pull_bulk_byte_seconds`,
    /// `routed_copy` reading host-mapped shared memory into VRAM) when recorded
    /// on a discrete device.
    pub sm_pull_bulk: Option<ReadLine>,
    /// Measured concurrent-DMA compute stall share (`TierCopyCosts::stall_share`,
    /// `1 - alone / beside` in `[0, 1)`) when recorded on a discrete device.
    pub transfer_stall_share: Option<f64>,
    /// Full stored discrete `TierCopyCosts` (including concurrent `DMA ∥ CPU`
    /// host-RAM and link contention measurements) for single-owner
    /// [`super::cost::tier_read_lines`] pricing.
    pub tier_copy: Option<TierCopyCosts>,
}

/// Notifications belong to the process waiting for prices and carry
/// no measurement data.
#[derive(Clone)]
struct SiteWake(Arc<dyn Fn() + Send + Sync>);

impl std::fmt::Debug for SiteWake {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SiteWake")
    }
}

impl PartialEq for SiteWake {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Admitted site prices in this assessment snapshot. Requests are keyed
/// by the actual bank visit, including the precision contract. Multiple
/// visits to the same form share one measurement, never one charge.
#[derive(Clone, Debug, PartialEq)]
pub struct SitePrices {
    wake: Option<SiteWake>,
    root: PathBuf,
    executor: seismic::Identity,
    profile: crate::ResolvedNumericalProfile,
    conversions: Arc<HashMap<ConvertForm, Priced<RecordLine>>>,
    entries: Arc<HashMap<SiteRequest, Priced<Option<super::CpuCosts>>>>,
}

impl SitePrices {
    fn read(
        root: &Path,
        topology: &DeviceTopology,
        executor: &Executor,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Self, String> {
        let identity = super::executor_costs::executor_identity(topology, executor)
            .map_err(|e| e.to_string())?;
        let forms = PointRequests::new(root).bank_forms(&identity).map_err(|e| e.to_string())?;
        let mut entries = HashMap::new();
        let mut conversions = HashMap::new();
        for point in forms {
            match point {
                PointRequest::Site(site) => {
                    let lines = site.priced_costs(topology, executor, store);
                    entries.insert(site, lines);
                }
                PointRequest::Convert(form) => {
                    let line = ConvertCosts::priced(topology, executor, form, store)
                        .and_then(|costs| Priced::Measured(costs.line));
                    conversions.insert(form, line);
                }
                _ => unreachable!("only bank forms are indexed"),
            }
        }
        Ok(Self {
            conversions: Arc::new(conversions),
            root: root.to_owned(),
            wake: None,
            executor: identity,
            profile: crate::ResolvedNumericalProfile::standard().clone(),
            entries: Arc::new(entries),
        })
    }

    fn request(&self, pending: &mut Outstanding, point: PointRequest, missing: bool) -> Result<(), String> {
        if pending.loads.contains(&point) {
            return Ok(());
        }
        if missing {
            let queue = PointRequests::new(&self.root);
            let waiter = Waiter::now(pending.loads.len() as u64);
            if queue.register(&self.executor, point.clone(), waiter, false).map_err(|e| e.to_string())? {
                if let Some(wake) = &self.wake {
                    (wake.0)();
                }
            }
        }
        pending.loads.push(point);
        Ok(())
    }

    fn conversions(&self, forms: impl Iterator<Item = ConvertForm>) -> Priced<Vec<RecordLine>> {
        let mut lines = Vec::new();
        let mut pending = Outstanding::default();
        for form in forms {
            match self.conversions.get(&form) {
                Some(Priced::Measured(line)) => lines.push(*line),
                Some(Priced::Unavailable(reason)) => return Priced::Unavailable(reason.clone()),
                waiting => {
                    if let Err(error) = self.request(&mut pending, PointRequest::Convert(form), waiting.is_none()) {
                        return Priced::Unavailable(error);
                    }
                }
            }
        }
        match PendingPrices::new(pending) {
            Some(requests) => Priced::Pending(requests),
            None => Priced::Measured(lines),
        }
    }

    fn prices(&self, requests: Vec<Option<SiteRequest>>) -> Priced<Vec<Option<CpuLines>>> {
        let mut lines = Vec::with_capacity(requests.len());
        let mut pending = Outstanding::default();
        for request in requests {
            let Some(request) = request else {
                lines.push(None);
                continue;
            };
            match self.entries.get(&request) {
                Some(Priced::Measured(price)) => lines.push(price.as_ref()),
                Some(Priced::Unavailable(reason)) => return Priced::Unavailable(reason.clone()),
                waiting => {
                    let point = PointRequest::Site(request);
                    if let Err(error) = self.request(&mut pending, point, waiting.is_none()) {
                        return Priced::Unavailable(error);
                    }
                }
            }
        }
        match PendingPrices::new(pending) {
            Some(requests) => Priced::Pending(requests),
            None => {
                // As at opening, a single pool serves every layer. Use
                // the widest requested count while no file-read lease
                // has narrowed it, and price every layer at that count.
                let width = super::CpuCosts::shared_width(lines.iter().filter_map(|costs| *costs));
                Priced::Measured(lines.into_iter().map(|costs| Some(costs?.lines[&width?])).collect())
            }
        }
    }
}

impl StreamedFigures {
    /// Read exact host-site and conversion prices with the standing figures,
    /// including their records in the same assessment identity.
    pub fn stored_for_planning(
        topology: &DeviceTopology,
        executor: &Executor,
        storage: &Path,
        kernels: &Path,
        store: &dyn RecordStore<PointKey>,
    ) -> (Priced<Self>, Vec<(PointKey, Record)>) {
        let (figures, records) = Self::stored(topology, executor, storage, store);
        let reading = Reading { store, read: RefCell::new(records) };
        let figures = figures.derive(|mut figures| {
            figures.site = Some(SitePrices::read(kernels, topology, executor, &reading)?);
            Ok::<_, String>(figures)
        });
        (figures, reading.read.into_inner())
    }

    /// Wake the service measurement owner after new site requests are durable.
    pub fn on_site_request(&mut self, wake: impl Fn() + Send + Sync + 'static) {
        if let Some(site) = &mut self.site {
            site.wake = Some(SiteWake(Arc::new(wake)));
        }
    }

    pub fn with_profile(mut self, profile: crate::ResolvedNumericalProfile) -> Self {
        if let Some(site) = &mut self.site {
            site.profile = profile;
        }
        self
    }

    /// The figures `store`'s records give `executor` of the model store at
    /// `storage`, measuring nothing, with the records they were read from:
    /// pending while the job has not measured them, unavailable where they
    /// cannot be had.
    pub fn stored(
        topology: &DeviceTopology,
        executor: &Executor,
        storage: &Path,
        store: &dyn RecordStore<PointKey>,
    ) -> (Priced<Self>, Vec<(PointKey, Record)>) {
        let reading = Reading { store, read: RefCell::default() };
        let read = StorageCosts::priced(topology, executor, storage, &reading);
        let readers = MemoryCosts::readers(topology);
        let unified = topology.shared_ranges_lie_in_device_memory(executor);
        let memory = match unified {
            true => Priced::Measured(None),
            false => MemoryCosts::priced(topology, executor, readers, &reading).and_then(|costs| Priced::Measured(Some(costs.byte_seconds))),
        };
        let tier_copy = if unified {
            Priced::Measured(None)
        } else {
            TierCopyCosts::priced(topology, executor, &reading)
                .and_then(|costs| Priced::Measured(Some(costs)))
        };
        let figures = match (read, memory, tier_copy) {
            (Priced::Measured(read), Priced::Measured(memory),
             Priced::Measured(tier_copy)) => {
                let copy = tier_copy.as_ref();
                let transfer = copy.map(|costs| costs.transfer);
                let routed_zerocopy = copy.and_then(|costs| costs.routed_zerocopy_byte_seconds);
                let sm_pull_bulk = copy.and_then(TierCopyCosts::sm_pull_bulk_byte_seconds)
                    .and_then(|spb| ReadLine::new(0.0, spb).ok());
                let transfer_stall_share = copy.map(|costs| costs.stall_share);
                Priced::Measured(Self { read, memory, site: None, #[cfg(test)] synthetic_site: None, #[cfg(any(test, feature = "fixtures"))] convert: None, transfer, routed_zerocopy, sm_pull_bulk, transfer_stall_share, tier_copy })
            }
            (read, memory, tier_copy) => {
                let mut standing = Vec::new();
                let mut loads = Vec::new();
                let mut unavailable = None;
                for state in [
                    read.and_then(|_| Priced::Measured(())),
                    memory.and_then(|_| Priced::Measured(())),
                    tier_copy.and_then(|_| Priced::Measured(())),
                ] {
                    match state {
                        Priced::Measured(()) => {}
                        Priced::Pending(pending) => {
                            standing.extend(pending.outstanding().standing.iter().cloned());
                            loads.extend(pending.outstanding().loads.iter().cloned());
                        }
                        Priced::Unavailable(reason) => {
                            unavailable.get_or_insert(reason);
                        }
                    }
                }
                match unavailable {
                    Some(reason) => Priced::Unavailable(reason),
                    None => Priced::Pending(
                        PendingPrices::new(Outstanding { standing, loads })
                            .expect("non-measured, non-unavailable streamed figures must have pending requests"),
                    ),
                }
            }
        };
        (figures, reading.read.into_inner())
    }
}

/// A store whose loads are kept: what a figure was read from.
struct Reading<'a> {
    store: &'a dyn RecordStore<PointKey>,
    read: RefCell<Vec<(PointKey, Record)>>,
}

impl RecordStore<PointKey> for Reading<'_> {
    fn load(&self, key: &PointKey) -> Result<Option<Record>, StoreError> {
        let record = self.store.load(key)?;
        if let Some(record) = &record {
            self.read.borrow_mut().push((key.clone(), record.clone()));
        }
        Ok(record)
    }

    fn store(&self, _: &PointKey, _: &Record) -> Result<(), StoreError> {
        unreachable!("a figure's reading stores nothing")
    }
}

/// Why a streamed plan's layers have no prices: their host lines' or their
/// passes' figures, which no measurement brings.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamedError {
    Host(HostLinesError),
    Costs(String),
    /// A landing's line from the convert's figure.
    Landing(InvalidLine),
}

impl fmt::Display for StreamedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Host(error) => error.fmt(formatter),
            Self::Costs(error) => write!(formatter, "the streamed layers' passes: {error}"),
            Self::Landing(error) => write!(formatter, "a landing's line: {error}"),
        }
    }
}

impl std::error::Error for StreamedError {}

/// `bank`'s layers on the executor `costs` price, a host tier's record read
/// at `figures`' memory line: pending while the costs have not read host
/// storage's routes, the link line's (`cost::expert_lines`).
pub fn streamed_layers(
    draft: &crate::ExecutionPlanDraft,
    bank: &ExpertBankPlan,
    costs: &ExecutorCosts,
    figures: &StreamedFigures,
) -> Priced<StreamedLayers> {
    if let Some(site) = &figures.site {
        let device = draft.device();
        if device.topology().executor_identity(device.executor().id()).as_ref() != Some(&site.executor) {
            return Priced::Unavailable("bank prices belong to a different executor".into());
        }
    }
    let conversions = match &figures.site {
        Some(site) if !bank.tiered() => match site.conversions(ConvertCosts::forms(bank)) {
            Priced::Measured(lines) => Some(lines),
            Priced::Pending(wait) => return Priced::Pending(wait),
            Priced::Unavailable(reason) => return Priced::Unavailable(reason),
        },
        _ => None,
    };
    let sites = match &figures.site {
        Some(site) if bank.tiered() => {
            let requests = match draft.site_requests_for(bank, &site.profile) {
                Ok(requests) => requests,
                Err(reason) => return Priced::Unavailable(reason),
            };
            match site.prices(requests) {
                Priced::Measured(lines) => lines,
                Priced::Pending(requests) => return Priced::Pending(requests),
                Priced::Unavailable(reason) => return Priced::Unavailable(reason),
            }
        }
        #[cfg(test)]
        _ if figures.synthetic_site.is_some() => (0..bank.layers().len())
            .map(|layer| figures.synthetic_site.filter(|_| bank.sited(layer))).collect(),
        _ => vec![None; bank.layers().len()],
    };
    let pass = match super::estimate::expert_pass(bank, costs) {
        Ok(Priced::Measured(pass)) => pass,
        Ok(Priced::Pending(pending)) => return Priced::Pending(pending),
        Ok(Priced::Unavailable(reason)) => return Priced::Unavailable(reason),
        Err(error) => return Priced::Unavailable(StreamedError::Costs(error.to_string()).to_string()),
    };
    let parts = || -> Result<Vec<HostLines>, StreamedError> {
        let byte_seconds = figures.memory.filter(|_| bank.tiered());
        let host = host_lines(bank, &BankLines::of_bank(bank).map_err(StreamedError::Host)?, byte_seconds).map_err(StreamedError::Host)?;
        host.iter()
            .zip(sites)
            .enumerate()
            .map(|(index, (&host, cpu))| {
                let tier = match host.tier {
                    HostTier::Discrete(mut discrete) => {
                        discrete.cpu = match cpu {
                            Some(cpu) => CpuOffload::Enabled(cpu),
                            None => CpuOffload::Disabled,
                        };
                        HostTier::Discrete(discrete)
                    }
                    HostTier::Unified { .. } => {
                        let landing = match &conversions {
                            Some(lines) => lines[bank.layers()[index].group],
                            #[cfg(any(test, feature = "fixtures"))]
                            None => match landing(&host, figures.convert).map_err(StreamedError::Landing)? {
                                Some(LandingLine::Device(convert)) => convert,
                                _ => return Err(StreamedError::Costs("missing unified bank conversion line".into())),
                            },
                            #[cfg(not(any(test, feature = "fixtures")))]
                            None => return Err(StreamedError::Costs("missing bank conversion snapshot".into())),
                        };
                        HostTier::Unified { landing }
                    }
                };
                Ok(HostLines { tier, record_bytes: host.record_bytes })
            })
            .collect::<Result<Vec<_>, StreamedError>>()
    };
    match parts() {
        Ok(host) => super::cost::expert_lines(&host, &pass).and_then(|lines| {
            let adjusted = lines.iter().copied()
                .map(|line| super::cost::tier_read_lines(line, figures.tier_copy.as_ref()))
                .collect();
            Priced::Measured(bank.streamed_layers(adjusted))
        }),
        Err(error) => Priced::Unavailable(error.to_string()),
    }
}

/// What a request's file misses of a layer of `host`'s lines take past
/// their reads' end: with no host tier the device's landing launch converts
/// each into its bank record as its read lands, so past the last read only
/// the last record's convert remains, its stored bytes at `byte_seconds`;
/// beside a tier the host lands them, at a line only a load observes.
#[cfg(any(test, feature = "fixtures"))]
fn landing(host: &HostLines, byte_seconds: Option<f64>) -> Result<Option<LandingLine>, InvalidLine> {
    match (&host.tier, byte_seconds) {
        (HostTier::Discrete(_), _) => Ok(None),
        (HostTier::Unified { .. }, Some(byte_seconds)) => {
            RecordLine::new(0., host.record_bytes() as f64 * byte_seconds)
                .map(|convert| Some(LandingLine::Device(convert)))
        }
        (HostTier::Unified { .. }, None) => unreachable!("a non-tiered bank's streamed figures hold its convert rate"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_cost_model::Nanoseconds;

    #[test]
    fn exact_cpu_site_prices_require_measured_admission_and_matching_geometry() {
        use super::super::streaming_costs::CpuForm;
        use seismic::measure::{HeldStore, Reason, Timing};

        let topology = seismic::fixtures::recorded::rtx3090();
        let gpu = topology.executors().iter().find(|e| e.backend() == seismic::BackendName::Cuda).unwrap();
        let root = std::env::temp_dir().join(format!("exact-cpu-site-{}", std::process::id()));
        let store = HeldStore::default();
        let site = SiteRequest {
            form: CpuForm::reference(gpu.backend()).unwrap().unwrap(),
            tier: 4,
            activation: seismic::Element::bf16(),
            requirement: seismic::PrecisionContract::default(),
        };
        let snapshot = || SitePrices::read(&root, &topology, gpu, &store).unwrap();
        let requests = || vec![Some(site.clone()), None, Some(site.clone())];
        let notifications = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sent = notifications.clone();
        let mut initial = snapshot();
        initial.wake = Some(SiteWake(Arc::new(move || {
            sent.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })));
        let Priced::Pending(wait) = initial.prices(requests()) else { panic!("missing site") };
        assert!(matches!(initial.prices(requests()), Priced::Pending(_)));
        assert_eq!(notifications.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(wait.outstanding().loads, [PointRequest::Site(site.clone())]);
        let time = |median| Record::Measured(Timing { median, interval: None, samples: 3 }.into());
        store.store(&site.key(&topology, gpu), &time(0.5)).unwrap();
        assert!(matches!(snapshot().prices(requests()), Priced::Pending(_)));
        let placements = crate::experts::Machine::site_machine(&topology, gpu).candidates();
        let widest = placements.last().unwrap().count();
        let install = |site: &SiteRequest, preferred: usize| {
            let put = |width, term, value| store.store(&site.form.key(&topology, gpu, width, term), &time(value)).unwrap();
            put(0, "workers", preferred as f64);
            for placement in &placements {
                let width = placement.count();
                put(width, "one", 1e-4 / width as f64);
                put(width, "handshake", 2e-5);
                put(width, "row", 1e-5);
            }
        };
        install(&site, 1);
        let costs = site.costs(&topology, gpu, &store).unwrap().unwrap();
        let lines = costs.lines[&1];
        let queue = PointRequests::new(&root);
        queue.outstanding(&topology, gpu, &root, &store, None).unwrap();
        assert_eq!(snapshot().prices(requests()), Priced::Measured(vec![Some(lines), None, Some(lines)]));

        // Equal dimensions do not license substituting Q4_K timings for
        // an IQ2_S projection, even after independent precision admission.
        let mut iq = site.clone();
        iq.form.record.up.resident = seismic::Element::stored("iq2s", seismic::Layout::Rows16).unwrap();
        let mixed = || vec![Some(site.clone()), Some(iq.clone())];
        assert!(matches!(snapshot().prices(mixed()), Priced::Pending(_)));
        store.store(&iq.key(&topology, gpu), &time(0.5)).unwrap();
        assert!(matches!(snapshot().prices(mixed()), Priced::Pending(_)));
        install(&iq, 1);
        store.store(&iq.form.key(&topology, gpu, 1, "one"), &time(2e-4)).unwrap();
        let iq_lines = iq.costs(&topology, gpu, &store).unwrap().unwrap().lines[&1];
        assert_ne!(lines, iq_lines);
        assert_eq!(snapshot().prices(mixed()), Priced::Measured(vec![Some(lines), Some(iq_lines)]));

        let mut other = site.clone();
        other.form.record.up.matrix[1] *= 2;
        assert!(matches!(snapshot().prices(vec![Some(other.clone())]), Priced::Pending(_)));
        store.store(&other.key(&topology, gpu), &time(0.5)).unwrap();
        install(&other, widest);
        assert!(widest > 1);
        assert_ne!(lines, costs.lines[&widest]);
        assert_eq!(snapshot().prices(vec![Some(site.clone()), Some(other)]),
            Priced::Measured(vec![Some(costs.lines[&widest]); 2]));
        store.store(&site.key(&topology, gpu), &Record::Unobtainable { reason: Reason::new("site refused") }).unwrap();
        assert_eq!(snapshot().prices(requests()), Priced::Measured(vec![None; 3]));
        std::fs::remove_dir_all(root).unwrap();
    }

    /// With no host tier a request's file misses land through the device's
    /// convert, past their last read one record's, however many they are
    /// while each read takes longer than a convert (here 1 s against
    /// 0.2 ms); beside a tier the host lands them, unpriced before a load observes it.
    #[test]
    fn a_file_miss_lands_through_one_records_convert_with_no_host_tier() {
        use magnitude_cost_model::expert_lines::{ZERO_FILE_LINE, ZERO_RECORD_LINE};
        use magnitude_cost_model::DiscreteHost;
        let record_bytes = std::num::NonZeroU64::new(2_000_000).unwrap();
        let host = HostLines::unified(ZERO_RECORD_LINE, record_bytes);
        let line = landing(&host, Some(1e-10)).unwrap().expect("no tier: the device lands it");
        for count in [1, 3] {
            assert!((line.seconds(count, 1.) - 2e-4).abs() < 1e-12, "{count} misses");
        }
        let one_s = Nanoseconds::saturating(1.);
        let tier = HostLines::discrete(
            DiscreteHost::uncontended(CpuOffload::Disabled, one_s, one_s, ZERO_FILE_LINE),
            record_bytes,
        );
        assert_eq!(landing(&tier, None).unwrap(), None);
        assert_eq!(landing(&tier, Some(1e-10)).unwrap(), None);
    }

    /// Standing prices on both discrete and unified memory stay independent
    /// of an unrelated bank's missing or unobtainable conversion records.
    #[test]
    fn discrete_streamed_figures_do_not_require_convert() {
        use super::super::requests::PointRequest;
        use seismic::measure::Reason;

        struct PoisonedConvertStore;
        impl RecordStore<PointKey> for PoisonedConvertStore {
            fn load(&self, key: &PointKey) -> Result<Option<Record>, StoreError> {
                if key.configuration.contains_key("convert") {
                    Ok(Some(Record::Unobtainable {
                        reason: Reason::new("measuring it ended 2 measurement jobs on this hardware and driver"),
                    }))
                } else {
                    Ok(None)
                }
            }
            fn store(&self, _: &PointKey, _: &Record) -> Result<(), StoreError> {
                Ok(())
            }
        }

        let recorded = seismic::fixtures::recorded::rtx3090();
        let storage = std::env::temp_dir();
        let empty = seismic::measure::HeldStore::default();
        for backend in [seismic::BackendName::Cuda, seismic::BackendName::Vulkan] {
            let Some(executor) = recorded.executors().iter().find(|executor| executor.backend() == backend) else {
                continue;
            };
            for store in [&empty as &dyn RecordStore<PointKey>, &PoisonedConvertStore] {
                let (figures, _) = StreamedFigures::stored(&recorded, executor, &storage, store);
                let Priced::Pending(pending) = figures else {
                    panic!("discrete {backend:?} must ignore unobtainable convert and remain pending: {figures:?}");
                };
                assert!(
                    pending.outstanding().standing.iter().any(|request| matches!(request, PointRequest::TierCopy)),
                    "discrete {backend:?} needs its own tier-copy measurement"
                );
                assert!(
                    !pending.outstanding().standing.iter().any(|request| matches!(request, PointRequest::Convert(_))),
                    "discrete {backend:?} must not request Convert: {:?}",
                    pending.outstanding().standing
                );
            }
        }

        let unified = seismic::fixtures::recorded::m4_pro();
        let metal = unified.executors().iter().find(|executor| executor.backend() == seismic::BackendName::Metal).unwrap();
        for store in [&empty as &dyn RecordStore<PointKey>, &PoisonedConvertStore] {
            let (figures, _) = StreamedFigures::stored(&unified, metal, &storage, store);
            let Priced::Pending(pending) = figures else {
                panic!("unified Metal must ignore unrelated convert failures: {figures:?}");
            };
            assert!(!pending.outstanding().requests().any(|request| {
                matches!(request, PointRequest::TierCopy | PointRequest::Convert(_))
            }));
        }
    }


    #[test]
    fn unified_convert_is_requested_only_for_actual_bank_forms() {
        let topology = seismic::fixtures::recorded::m4_pro();
        let gpu = topology.executors().iter().find(|e| e.backend() == seismic::BackendName::Metal).unwrap();
        let root = std::env::temp_dir().join(format!("exact-bank-convert-{}", std::process::id()));
        let store = seismic::measure::HeldStore::default();
        let snapshot = || SitePrices::read(&root, &topology, gpu, &store).unwrap();
        let mut form = ConvertForm::reference(gpu.backend()).unwrap().unwrap();
        form.record.gate = None;
        assert_eq!(snapshot().conversions(std::iter::empty()), Priced::Measured(Vec::new()));
        let forms = || [form, form].into_iter();
        let Priced::Pending(wait) = snapshot().conversions(forms()) else { panic!("missing conversion") };
        assert!(wait.outstanding().standing.is_empty());
        assert_eq!(wait.outstanding().loads, [PointRequest::Convert(form)]);
        let identity = snapshot().executor;
        for (count, median) in [(1, 1e-5), (64, 2e-4)] {
            let key = form.key(&identity, gpu.backend(), gpu.forms_tensor_operations(), count);
            store.store(&key, &Record::Measured(seismic::measure::Timing { median, interval: None, samples: 3 }.into())).unwrap();
        }
        PointRequests::new(&root).outstanding(&topology, gpu, &root, &store, None).unwrap();
        let line = ConvertCosts::stored(&topology, gpu, form, &store).unwrap().line;
        assert_eq!(snapshot().conversions(forms()), Priced::Measured(vec![line; 2]));
        let gated = ConvertForm::reference(gpu.backend()).unwrap().unwrap();
        assert!(matches!(snapshot().conversions([gated].into_iter()), Priced::Pending(_)));
        std::fs::remove_dir_all(root).unwrap();
    }
}
