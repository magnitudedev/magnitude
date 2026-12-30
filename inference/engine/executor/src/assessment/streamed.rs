//! A streamed plan's layers as the cost model prices them
//! ([`magnitude_cost_model::StreamedLayers`]), from the plan's structure and
//! the machine's stored figures ([`StreamedFigures`]): no model's own
//! measurement enters them, so a model never loaded is estimated as one
//! loaded many times.

use super::cost::{host_lines, BankLines, HostLinesError};
use super::executor_costs::ExecutorCosts;
use super::priced::Priced;
use super::requests::{Outstanding, PendingPrices};
use super::streaming_costs::{ConvertCosts, ConvertForm, CpuCosts, CpuForm, MemoryCosts, StorageCosts, TierCopyCosts};
use crate::planning::ExpertBankPlan;
use magnitude_cost_model::{CpuLines, ExpertPass, HostLines, LandingLine, ReadLine, RecordLine, StreamedLayers};
use seismic::measure::{InvalidLine, Record, RecordStore, StoreError};
use seismic::{DeviceTopology, Executor, PointKey};
use std::cell::RefCell;
use std::fmt;
use std::path::Path;

/// What a streamed estimate reads beside the executor's costs, each a
/// standing request of the measurement job (`requests::standing`): the
/// model store's read line; where a bank has a host tier (a discrete
/// device), the host memory's seconds a byte with every CPU reading, a
/// CPU site's lines at its reference form (`CpuForm::reference`), and the
/// link's tier-copy and contention figures (`TierCopyCosts`, falling back
/// gracefully to `None` only when recorded unobtainable); and where a bank
/// has no host tier (unified memory), a stored byte's seconds through the
/// device's convert (`ConvertForm::reference`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamedFigures {
    pub read: ReadLine,
    pub memory: Option<f64>,
    pub site: Option<(CpuForm, CpuLines)>,
    pub convert: Option<f64>,
    /// Measured H2D DMA transfer line (`TierCopyCosts::transfer`) when already
    /// recorded on a discrete device; `None` on unified memory or before first
    /// `TierCopy` measurement.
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
    /// [`super::cost::decode_dma_lines`] pricing.
    pub tier_copy: Option<TierCopyCosts>,
}

impl StreamedFigures {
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
        let site = match unified {
            true => Priced::Measured(None),
            false => match CpuForm::reference(executor.backend()) {
                Err(error) => Priced::Unavailable(error.to_string()),
                Ok(None) => Priced::Unavailable(format!("{:?} streams nothing", executor.backend())),
                Ok(Some(form)) => CpuCosts::priced(topology, executor, &form, &reading).and_then(|costs| Priced::Measured(Some((form, costs.lines)))),
            },
        };
        let convert = match unified {
            false => Priced::Measured(None),
            true => match ConvertForm::reference(executor.backend()) {
                Err(error) => Priced::Unavailable(error.to_string()),
                Ok(None) => Priced::Unavailable(format!("{:?} streams nothing", executor.backend())),
                Ok(Some(form)) => ConvertCosts::priced(topology, executor, form, &reading)
                    .derive(|costs| form.stored_byte_seconds(costs.record_seconds).map(Some)),
            },
        };
        let tier_copy = match unified {
            true => Priced::Measured(None),
            false => match TierCopyCosts::priced(topology, executor, &reading) {
                Priced::Measured(costs) => Priced::Measured(Some(costs)),
                Priced::Pending(pending) => Priced::Pending(pending),
                // Keep `TierCopy::Unobtainable` graceful on discrete GPUs where
                // the link/stall probe cannot be measured: fall back cleanly to
                // `None` rather than making all streamed estimates unavailable.
                Priced::Unavailable(_) => Priced::Measured(None),
            },
        };
        let figures = match (read, memory, site, convert, tier_copy) {
            (
                Priced::Measured(read),
                Priced::Measured(memory),
                Priced::Measured(site),
                Priced::Measured(convert),
                Priced::Measured(tier_copy),
            ) => {
                let (transfer, routed_zerocopy, sm_pull_bulk, transfer_stall_share) = match tier_copy {
                    Some(costs) => {
                        let sm_pull = costs
                            .sm_pull_bulk_byte_seconds()
                            .and_then(|spb| ReadLine::new(0.0, spb).ok());
                        (Some(costs.transfer), costs.routed_zerocopy_byte_seconds, sm_pull, Some(costs.stall_share))
                    }
                    None => (None, None, None, None),
                };
                Priced::Measured(Self { read, memory, site, convert, transfer, routed_zerocopy, sm_pull_bulk, transfer_stall_share, tier_copy })
            }
            (read, memory, site, convert, tier_copy) => {
                let mut standing = Vec::new();
                let mut unavailable = None;
                for state in [
                    read.and_then(|_| Priced::Measured(())),
                    memory.and_then(|_| Priced::Measured(())),
                    site.and_then(|_| Priced::Measured(())),
                    convert.and_then(|_| Priced::Measured(())),
                    tier_copy.and_then(|_| Priced::Measured(())),
                ] {
                    match state {
                        Priced::Measured(()) => {}
                        Priced::Pending(pending) => standing.extend(pending.outstanding().standing.iter().cloned()),
                        Priced::Unavailable(reason) => {
                            unavailable.get_or_insert(reason);
                        }
                    }
                }
                match unavailable {
                    Some(reason) => Priced::Unavailable(reason),
                    None => Priced::Pending(
                        PendingPrices::new(Outstanding { standing, loads: Vec::new() })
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
pub fn streamed_layers(bank: &ExpertBankPlan, costs: &ExecutorCosts, figures: &StreamedFigures) -> Priced<StreamedLayers> {
    let parts = || -> Result<(ExpertPass, Vec<HostLines>), StreamedError> {
        let pass = super::estimate::expert_pass(bank, costs).map_err(|error| StreamedError::Costs(error.to_string()))?;
        let byte_seconds = figures.memory.filter(|_| bank.tiered());
        let host = host_lines(bank, &BankLines::of_bank(bank).map_err(StreamedError::Host)?, byte_seconds).map_err(StreamedError::Host)?;
        let host = host
            .iter()
            .enumerate()
            .map(|(layer, &host)| {
                let group = bank.layers()[layer].group;
                let cpu = match figures.site.filter(|_| bank.sited(layer)) {
                    Some((form, lines)) => Some(
                        form.lines_of_record(lines, host.record_bytes, &bank.groups()[group].record)
                            .map_err(|error| StreamedError::Costs(error.to_string()))?,
                    ),
                    None => None,
                };
                let landing = landing(&host, figures.convert).map_err(StreamedError::Landing)?;
                Ok(HostLines { cpu, landing, ..host })
            })
            .collect::<Result<Vec<_>, StreamedError>>()?;
        Ok((pass, host))
    };
    match parts() {
        Ok((pass, host)) => super::cost::expert_lines(&host, &pass).and_then(|lines| {
            let has_decode_dma = !bank.whole() && bank.decode_dma(bank.backend());
            let adjusted: std::sync::Arc<[_]> = lines
                .iter()
                .enumerate()
                .map(|(index, &line)| {
                    let layer = &bank.layers()[index];
                    let direct_tier = bank.direct_tier_for_group(layer.group);
                    let mode = match (has_decode_dma, layer.is_draft(), direct_tier) {
                        (false, _, _) => super::cost::DecodeDmaMode::Disabled,
                        (true, true, _) | (true, false, true) => super::cost::DecodeDmaMode::BankOnly,
                        (true, false, false) => super::cost::DecodeDmaMode::Layer,
                    };
                    super::cost::decode_dma_lines(line, figures.tier_copy.as_ref(), mode)
                })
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
fn landing(host: &HostLines, byte_seconds: Option<f64>) -> Result<Option<LandingLine>, InvalidLine> {
    match (host.memory, byte_seconds) {
        (Some(_), _) => Ok(None),
        (None, Some(byte_seconds)) => RecordLine::new(0., host.record_bytes as f64 * byte_seconds).map(|convert| Some(LandingLine::Device(convert))),
        (None, None) => unreachable!("a non-tiered bank's streamed figures hold its convert rate"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_cost_model::Nanoseconds;

    /// With no host tier a request's file misses land through the device's
    /// convert, past their last read one record's, however many they are
    /// while each read takes longer than a convert (here 1 s against
    /// 0.2 ms); beside a tier the host lands them, unpriced before a load observes it.
    #[test]
    fn a_file_miss_lands_through_one_records_convert_with_no_host_tier() {
        let host = HostLines { cpu: None, memory: None, joint_memory: None, landing: None, record_bytes: 2_000_000 };
        let line = landing(&host, Some(1e-10)).unwrap().expect("no tier: the device lands it");
        for count in [1, 3] {
            assert!((line.seconds(count, 1.) - 2e-4).abs() < 1e-12, "{count} misses");
        }
        let tier = HostLines { memory: Some(Nanoseconds::saturating(1.)), ..host };
        assert_eq!(landing(&tier, None).unwrap(), None);
        assert_eq!(landing(&tier, Some(1e-10)).unwrap(), None);
    }

    /// A discrete device places through its host tier (`Placer::Tier`), never
    /// `routed_land`'s device convert, so `StreamedFigures::stored` neither
    /// requests `PointRequest::Convert` nor fails on an unobtainable convert
    /// record; unified memory still requires it.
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
        let mut checked_tier_copy = false;
        for backend in [seismic::BackendName::Cuda, seismic::BackendName::Vulkan] {
            let Some(executor) = recorded.executors().iter().find(|executor| executor.backend() == backend) else {
                continue;
            };
            let tier_copy_available = matches!(
                TierCopyCosts::priced(&recorded, executor, &empty),
                Priced::Pending(_)
            );
            for store in [&empty as &dyn RecordStore<PointKey>, &PoisonedConvertStore] {
                let (figures, _) = StreamedFigures::stored(&recorded, executor, &storage, store);
                let Priced::Pending(pending) = figures else {
                    panic!("discrete {backend:?} must ignore unobtainable convert and remain pending: {figures:?}");
                };
                assert!(
                    !pending.outstanding().standing.iter().any(|request| matches!(request, PointRequest::Convert(_))),
                    "discrete {backend:?} must not request Convert: {:?}",
                    pending.outstanding().standing
                );
                if tier_copy_available {
                    checked_tier_copy = true;
                    assert!(
                        pending.outstanding().standing.contains(&PointRequest::TierCopy),
                        "discrete {backend:?} must require TierCopy before streamed estimation: {:?}",
                        pending.outstanding().standing
                    );
                }
            }
        }
        assert!(checked_tier_copy, "at least one discrete backend must be able to require TierCopy");

        let unified = seismic::fixtures::recorded::m4_pro();
        let metal = unified.executors().iter().find(|executor| executor.backend() == seismic::BackendName::Metal).unwrap();
        let (figures, _) = StreamedFigures::stored(&unified, metal, &storage, &empty);
        let Priced::Pending(pending) = figures else {
            panic!("empty store must leave unified Metal streamed figures pending: {figures:?}");
        };
        assert!(
            pending.outstanding().standing.iter().any(|request| matches!(request, PointRequest::Convert(_))),
            "unified Metal must request Convert: {:?}",
            pending.outstanding().standing
        );
        assert!(
            !pending.outstanding().standing.contains(&PointRequest::TierCopy),
            "unified Metal must not request TierCopy: {:?}",
            pending.outstanding().standing
        );
    }

    /// A discrete GPU keeps `StreamedFigures::stored` pending until `TierCopy`
    /// is measured (never pricing host-RAM misses with `tier_copy == None`
    /// before measurement), while degrading gracefully to `tier_copy == None`
    /// if `TierCopy` is recorded `Unobtainable` on that hardware/driver.
    #[test]
    fn discrete_streamed_figures_require_tier_copy_and_degrade_when_unobtainable() {
        use super::super::requests::PointRequest;
        use seismic::measure::{Reason, Timing};

        struct FakeStore {
            unobtainable_tier_copy: bool,
        }
        impl RecordStore<PointKey> for FakeStore {
            fn load(&self, key: &PointKey) -> Result<Option<Record>, StoreError> {
                if key.configuration.contains_key("tier_copy") || key.configuration.contains_key("copy_stall") {
                    return Ok(self.unobtainable_tier_copy.then(|| Record::Unobtainable {
                        reason: Reason::new("transfer queue unavailable"),
                    }));
                }
                if key.configuration.contains_key("storage") {
                    let median = if key.point.contains_key("full") {
                        (seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ) as f64 / 5e9
                    } else {
                        1e-4 + seismic_io::disk::LONE_READ as f64 / 5e9
                    };
                    return Ok(Some(Record::Measured(Timing {
                        median,
                        interval: None,
                        samples: 8,
                    })));
                }
                if key.configuration.contains_key("host_memory") {
                    let bytes = *key.point.get("bytes").unwrap_or(&0) as f64;
                    return Ok(Some(Record::Measured(Timing {
                        median: 1e-5 + bytes / 50e9,
                        interval: None,
                        samples: 8,
                    })));
                }
                if key.configuration.contains_key("cpu_site") {
                    if key.point.contains_key("row_at_most") {
                        return Ok(None);
                    }
                    let median = if key.point.contains_key("workers") { 4.0 } else { 1e-4 };
                    return Ok(Some(Record::Measured(Timing { median, interval: None, samples: 8 })));
                }
                Ok(None)
            }
            fn store(&self, _: &PointKey, _: &Record) -> Result<(), StoreError> {
                Ok(())
            }
        }

        let (recorded, backends): (_, &[seismic::BackendName]) = if cfg!(target_os = "macos") {
            (
                seismic::fixtures::recorded::m4_pro_without_unified_memory(),
                &[seismic::BackendName::Metal],
            )
        } else {
            (
                seismic::fixtures::recorded::rtx3090(),
                &[seismic::BackendName::Cuda, seismic::BackendName::Vulkan],
            )
        };
        let storage = std::env::temp_dir();
        let empty = seismic::measure::HeldStore::default();
        let mut tested = 0usize;
        for &backend in backends {
            let Some(executor) = recorded.executors().iter().find(|executor| executor.backend() == backend) else {
                continue;
            };
            if !matches!(TierCopyCosts::priced(&recorded, executor, &empty), Priced::Pending(_)) {
                continue;
            }
            tested += 1;

            let (pending_figures, _) = StreamedFigures::stored(&recorded, executor, &storage, &FakeStore { unobtainable_tier_copy: false });
            let Priced::Pending(pending) = pending_figures else {
                panic!("{backend:?}: missing TierCopy must keep discrete StreamedFigures pending: {pending_figures:?}");
            };
            assert_eq!(pending.outstanding().standing, vec![PointRequest::TierCopy]);

            let (degraded_figures, _) = StreamedFigures::stored(&recorded, executor, &storage, &FakeStore { unobtainable_tier_copy: true });
            let Priced::Measured(figures) = degraded_figures else {
                panic!("{backend:?}: Unobtainable TierCopy must degrade gracefully to Measured(tier_copy: None): {degraded_figures:?}");
            };
            assert_eq!(figures.tier_copy, None);
        }
        assert!(tested > 0, "at least one discrete backend must exercise TierCopy requirement and degradation");
    }

}
