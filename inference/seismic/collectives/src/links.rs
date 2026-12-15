//! Pairwise and group link curve measurement (`LinkCurve`, `PairwiseLinks`,
//! `measure_links`) built on `seismic-measure`.
//!
//! Persistence keys preserve exact direction, rank order, effective route /
//! transport, and driver identity:
//! - Directed pairwise link points are keyed by [`DirectedLinkKey`]
//!   `(from, to, route, driver, payload_bytes)`.
//! - Group collective points are keyed by [`GroupScheduleKey`]
//!   `(ordered_ranks, exchange, transport, driver, payload_bytes)`.

mod whole_step;
pub use whole_step::measure_whole_step;

use crate::dtype::CollectiveDType;
use crate::group::{
    CollectiveError, CollectiveTransport, CudaCollectiveConfig, CudaCollectiveGroup,
    ReduceWriteMode,
};
use seismic_cuda::peer::{
    PeerContext, PeerDeviceBuffer, PeerEvent, PeerStream, PeerStreamRef, PortableMapped,
};
use seismic_measure::links::{
    AuthorizedDirectedPath, CollectiveAlgorithm, CudaExchange, EndpointPeerOps, HostStagedRoute, HostStagedService,
    LinkCurve, LinkFitError, LinkTransportKind, PairwiseLinks, PeerTransport,
};
use seismic_measure::{
    measure, Gauge, Measure, Pending, Record, RecordStore, Stop, StoreError, Timing, Work,
};
use seismic_topology::{ConstraintId, ContentionDomainId, Identity, InterconnectKind};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::time::Instant;
use thiserror::Error;

/// Default payload sizes (bytes) spanning the low-latency regime (`8 KB..80 KB`)
/// and the high-bandwidth bulk regime (`1 MB..16 MB`).
pub const DEFAULT_PROBE_PAYLOADS: &[usize] = &[
    8 * 1024,
    16 * 1024,
    40 * 1024,
    80 * 1024,
    1024 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
];

/// Directed pairwise link measurement persistence key.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DirectedLinkKey {
    pub from: Identity,
    pub to: Identity,
    pub route: InterconnectKind,
    pub driver: String,
    pub payload_bytes: usize,
}

/// Ordered group collective schedule persistence key.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GroupScheduleKey {
    pub ordered_ranks: Vec<Identity>,
    /// Stream issue and completion of one F32 overwrite. Both exchanges may
    /// traverse host memory but use different synchronization and staging.
    pub exchange: CudaExchange,
    pub transport: CollectiveTransport,
    pub driver: String,
    pub payload_bytes: usize,
}

/// Unified `seismic-measure` persistence key for directed links and group
/// collective schedules.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LinkRecordKey {
    Directed(DirectedLinkKey),
    GroupSchedule(GroupScheduleKey),
}

/// Errors returned while measuring or fitting link curves.
#[derive(Debug, Error)]
pub enum LinkMeasureError {
    #[error("collective execution error: {0}")]
    Collective(#[from] CollectiveError),
    #[error("measurement store error: {0}")]
    Store(#[from] StoreError),
    #[error(transparent)]
    Fit(#[from] LinkFitError),
}

/// Derive the single executed transport mechanism and algorithmic determinism
/// for a group `AllReduce` measurement from the live [`CollectiveTransport`]
/// and `world_size`.
///
/// Never labels one group measurement with two different transport mechanisms
/// and never fabricates `deterministic_order = true` independently of the
/// executed collective algorithm.
pub const fn executed_group_mechanism_and_determinism(
    transport: CollectiveTransport,
    world_size: u32,
) -> (LinkTransportKind, bool) {
    match transport {
        CollectiveTransport::DirectP2p { .. } => (
            LinkTransportKind::DirectP2p,
            CollectiveAlgorithm::DirectAllToAll.preserves_deterministic_order(world_size),
        ),
        // Both mapped reduction and the host DMA implementation visit
        // the staged values in rank order.
        CollectiveTransport::HostStaged { .. } => (LinkTransportKind::HostStaged, true),
    }
}

/// Derive the actual executed interconnect route from the live collective
/// transport so a `HostStaged` fallback can never be cached or priced under a
/// peer (`PcieP2p`/`NvLink`) key.
pub fn executed_route(
    reported: InterconnectKind,
    transport: CollectiveTransport,
) -> InterconnectKind {
    match transport {
        CollectiveTransport::HostStaged { .. } => InterconnectKind::HostStaged,
        CollectiveTransport::DirectP2p { .. } => match reported {
            InterconnectKind::NvLink => InterconnectKind::NvLink,
            InterconnectKind::PcieP2p | InterconnectKind::HostStaged => InterconnectKind::PcieP2p,
        },
    }
}

/// One CUDA device participant passed to [`measure_links`].
#[derive(Clone, Debug)]
pub struct LinkParticipant {
    /// CUDA ordinal.
    pub ordinal: u32,
    /// Persistent executor identity from `seismic-topology`.
    pub identity: Identity,
}

/// Tuning knobs for [`measure_links`].
#[derive(Clone, Debug)]
pub struct MeasureLinksOptions {
    /// Nonzero F32-aligned payloads. Both the staged and bulk exchange
    /// require two distinct sizes to identify their own latency and rate.
    pub payloads: Vec<usize>,
    /// `seismic-measure` sampling policy per payload point.
    pub measure: Measure,
    /// Whether to also measure directed pairwise copy curves in addition to
    /// the group `AllReduce` curve.
    pub measure_directed_pairs: bool,
}

impl Default for MeasureLinksOptions {
    fn default() -> Self {
        Self {
            payloads: DEFAULT_PROBE_PAYLOADS.to_vec(),
            measure: Measure {
                stop: Stop::Within {
                    error_rate: 0.05,
                    seconds: 0.25,
                },
                min_sample_seconds: 0.002,
            },
            measure_directed_pairs: true,
        }
    }
}

/// Measure pairwise directed links and the ordered group `AllReduce(SUM)`
/// curve for `participants`, loading cached points from `store` and persisting
/// newly measured points under [`LinkRecordKey`].
pub fn measure_links(
    participants: &[LinkParticipant],
    entries: Vec<seismic_cuda::peer::PeerEntries>,
    interconnect: InterconnectKind,
    store: &dyn RecordStore<LinkRecordKey>,
    options: &MeasureLinksOptions,
) -> Result<PairwiseLinks, LinkMeasureError> {
    if participants.len() <= 1 {
        return Ok(PairwiseLinks::empty());
    }

    let ordinals: Vec<u32> = participants.iter().map(|p| p.ordinal).collect();
    let cuda = CudaCollectiveGroup::new(CudaCollectiveConfig::new(ordinals), entries)?;
    let ordered_ranks = participants.iter().map(|p| p.identity.clone()).collect();
    measure_opened_links(Box::new(cuda), ordered_ranks, interconnect, store, options)
        .map(|(_, links)| links)
}

/// Calibrate the communicator that will execute the work. Ownership stays
/// here through the final synchronization, including a failed stream drain.
pub fn measure_opened_links(
    mut cuda: Box<CudaCollectiveGroup>,
    ordered_ranks: Vec<Identity>,
    interconnect: InterconnectKind,
    store: &dyn RecordStore<LinkRecordKey>,
    options: &MeasureLinksOptions,
) -> Result<(Box<CudaCollectiveGroup>, PairwiseLinks), LinkMeasureError> {
    if ordered_ranks.len() != cuda.ranks() {
        return Err(CollectiveError::RankCountMismatch {
            expected: cuda.ranks(), actual: ordered_ranks.len(),
        }.into());
    }
    cuda.require_unreserved_opening()?;
    let driver = ordered_ranks[0].driver.clone();
    let transport = cuda.transport();
    let staged_transport = cuda.staged_transport();
    let bulk_transport = cuda.bulk_transport();
    let capacity = cuda.staged_capacity();
    for &bytes in &options.payloads {
        if bytes == 0 || !bytes.is_multiple_of(CollectiveDType::F32.element_bytes()) {
            return Err(CollectiveError::InvalidShape(format!(
                "expected a positive F32-aligned group probe, got {bytes} bytes"
            ))
            .into());
        }
    }

    let max_bytes = options
        .payloads
        .iter()
        .copied()
        .max()
        .ok_or(LinkFitError::Underdetermined)?;

    // Cached openings need no probe backing or input uploads.
    let mut backing = None;

    // Probe exactly the stream issue + completion used by the opened group.
    // The mapped exchange never uses peer DMA, even on a peer-capable group.
    let mut staged_samples = Vec::new();
    let mut bulk_samples = Vec::new();
    for &bytes in &options.payloads {
        let exchange = CudaExchange::for_capacity(bytes as u64, capacity as u64);
        let (executed, samples) = match exchange {
            CudaExchange::Staged => (staged_transport, &mut staged_samples),
            CudaExchange::Bulk => (bulk_transport, &mut bulk_samples),
        };
        let key = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: ordered_ranks.clone(),
            exchange,
            transport: executed,
            driver: driver.clone(),
            payload_bytes: bytes,
        });
        let seconds = if let Some(Record::Measured(timing)) = store.load(&key)? {
            timing.median
        } else {
            let buffers = ProbeBuffers::ensure(&mut backing, &cuda, max_bytes)?;
            let timing = match measure_group_point(
                &mut cuda,
                buffers,
                exchange,
                bytes,
                &options.measure,
            ) {
                Ok(timing) => timing,
                Err(error) => {
                    // A lost completion may leave peer reads live. Only release
                    // their sources and staging once every stream has drained.
                    if (0..cuda.ranks())
                        .any(|r| cuda.context(r).stream_synchronize(cuda.stream(r)).is_err())
                    {
                        std::mem::forget(backing);
                        std::mem::forget(cuda);
                    }
                    return Err(error.into());
                }
            };
            store.store(&key, &Record::Measured(timing.into()))?;
            timing.median
        };
        samples.push((bytes, seconds));
    }

    let actual_route = executed_route(interconnect, transport);
    let mut links = PairwiseLinks::empty();
    let group_curve = fit_stream_exchanges(
        actual_route,
        ordered_ranks.len() as u32,
        capacity,
        (staged_transport, &staged_samples),
        (bulk_transport, &bulk_samples),
    )?;
    links.insert_group(ordered_ranks.clone(), group_curve);

    // 2. Directed pairwise (from -> to) curves.
    if options.measure_directed_pairs {
        let is_p2p = matches!(transport, CollectiveTransport::DirectP2p { .. });
        let mut host_stage = None;

        for from_idx in 0..ordered_ranks.len() {
            for to_idx in 0..ordered_ranks.len() {
                if from_idx == to_idx {
                    continue;
                }
                let mut pair_samples = Vec::with_capacity(options.payloads.len());
                for &bytes in &options.payloads {
                    let key = LinkRecordKey::Directed(DirectedLinkKey {
                        from: ordered_ranks[from_idx].clone(),
                        to: ordered_ranks[to_idx].clone(),
                        route: actual_route,
                        driver: driver.clone(),
                        payload_bytes: bytes,
                    });
                    let seconds = if let Some(Record::Measured(timing)) = store.load(&key)? {
                        timing.median
                    } else {
                        let buffers = ProbeBuffers::ensure(&mut backing, &cuda, max_bytes)?;
                        let stage = match &host_stage {
                            Some(stage) => stage,
                            None => host_stage.insert(cuda.context(0).alloc_portable_mapped(max_bytes)
                                .map_err(CollectiveError::from)?),
                        };
                        let timing = measure_directed_pair_point(
                            cuda.context(from_idx),
                            cuda.stream(from_idx),
                            buffers.inputs[from_idx],
                            cuda.context(to_idx),
                            cuda.stream(to_idx),
                            buffers.outputs[to_idx],
                            stage,
                            is_p2p,
                            bytes,
                            &options.measure,
                        )?;
                        store.store(&key, &Record::Measured(timing.into()))?;
                        timing.median
                    };
                    pair_samples.push((bytes, seconds));
                }
                // Directed pair measurement executes either `cuMemcpyPeerAsync`
                // (peer DMA copy, NOT remote load/store or atomics) or a two-leg
                // host-staged copy through `host_stage`.
                let pair_mech = if is_p2p {
                    LinkTransportKind::RingDma
                } else {
                    LinkTransportKind::HostStaged
                };
                let curve = LinkCurve::fit_authorized(
                    actual_route,
                    &pair_samples,
                    pair_mech,
                    pair_mech,
                    true,
                    2,
                )?;
                let from_id = ordered_ranks[from_idx].clone();
                let to_id = ordered_ranks[to_idx].clone();
                let service = curve.directed_regimes();
                let authorized = if is_p2p {
                    AuthorizedDirectedPath {
                        from: from_id.clone(),
                        to: to_id.clone(),
                        ops: EndpointPeerOps {
                            peer_copy: true,
                            remote_load_store: false,
                            atomics: Vec::new(),
                        },
                        contention_domains: Vec::new(),
                        peer_transports: vec![PeerTransport::MeasuredDma(service)],
                        host_staged: None,
                    }
                } else {
                    AuthorizedDirectedPath {
                        from: from_id.clone(),
                        to: to_id.clone(),
                        ops: EndpointPeerOps::none(),
                        contention_domains: vec![ContentionDomainId::HostMemoryBus],
                        peer_transports: Vec::new(),
                        host_staged: Some(HostStagedRoute {
                            service: HostStagedService::MeasuredSerial(service),
                            pinned_buffer_bytes: max_bytes as u64,
                            buffer_constraints: vec![ConstraintId::HostRam],
                            contention_domains: vec![ContentionDomainId::HostMemoryBus],
                        }),
                    }
                };
                links.insert_authorized_path(authorized);
                links.insert_directed(from_id, to_id, curve);
            }
        }
    }

    cuda.release_probe_backing()?;
    Ok((cuda, links))
}

struct CompletedTiming {
    seconds: f64,
}

impl Pending<CollectiveError> for CompletedTiming {
    fn seconds(&self) -> Result<f64, CollectiveError> {
        Ok(self.seconds)
    }

    fn wait(&self) -> Result<(), CollectiveError> {
        Ok(())
    }
}

/// One independent fit per executed exchange. In particular, a missing
/// staged line cannot inherit the direct link's slope (or vice versa).
fn fit_stream_exchanges(
    route: InterconnectKind,
    world_size: u32,
    staged_capacity: usize,
    staged: (CollectiveTransport, &[(usize, f64)]),
    bulk: (CollectiveTransport, &[(usize, f64)]),
) -> Result<LinkCurve, LinkFitError> {
    let fit = |(transport, samples): (CollectiveTransport, &[(usize, f64)])| {
        let line = LinkCurve::fit(executed_route(route, transport), samples)?;
        if !line.is_valid() {
            return Err(LinkFitError::Underdetermined);
        }
        let (mechanism, deterministic) =
            executed_group_mechanism_and_determinism(transport, world_size);
        Ok((
            line.bulk_terms(),
            line.bulk_transport_curve(mechanism, deterministic),
        ))
    };
    let (mapped_terms, mapped) = fit(staged)?;
    let (dma_terms, dma) = fit(bulk)?;
    let mut curve = LinkCurve::from_regime_terms(route, mapped_terms, dma_terms);
    curve.crossover_bytes = curve.crossover_bytes.min(staged_capacity as u64);
    // Keep the association even when both use host memory or have equal
    // coefficients. Group estimates cover all ranks, unlike directed links.
    curve.transports = CudaExchange::ALL
        .into_iter()
        .map(|exchange| match exchange {
            CudaExchange::Staged => mapped,
            CudaExchange::Bulk => dma,
        })
        .collect();
    curve.max_world_size = world_size;
    Ok(curve)
}

// Repeated in-place sums overflow even for modest finite inputs. Keep
// each source immutable and use the same distinct destination for every
// overwrite and directed transfer. The allocation owner spans all waits.
struct ProbeBuffers {
    _owners: Vec<PeerDeviceBuffer>,
    inputs: Vec<u64>,
    outputs: Vec<u64>,
}

impl ProbeBuffers {
    fn ensure<'a>(
        slot: &'a mut Option<Self>,
        cuda: &CudaCollectiveGroup,
        bytes: usize,
    ) -> Result<&'a Self, CollectiveError> {
        if let Some(buffers) = slot {
            return Ok(buffers);
        }
        let mut owners = Vec::with_capacity(2 * cuda.ranks());
        let mut inputs = Vec::with_capacity(cuda.ranks());
        let mut outputs = Vec::with_capacity(cuda.ranks());
        // Bound host scratch independently of the largest payload. Values
        // are exact positive multiples of 1/256, so even 256-rank sums are
        // finite, nonzero and exactly representable at every intermediate.
        let mut block = [0u8; 64 * 1024];
        for rank in 0..cuda.ranks() {
            let context = cuda.context(rank);
            let src = context.alloc_device(bytes)?;
            let dst = context.alloc_device(bytes)?;
            for (i, word) in block.chunks_exact_mut(4).enumerate() {
                let value = (1 + rank + i % 256) as f32 / 256.;
                word.copy_from_slice(&value.to_le_bytes());
            }
            for offset in (0..bytes).step_by(block.len()) {
                let end = block.len().min(bytes - offset);
                context.upload_sync(src.device_ptr() + offset as u64, &block[..end])?;
            }
            inputs.push(src.device_ptr());
            outputs.push(dst.device_ptr());
            owners.extend([src, dst]);
        }
        Ok(slot.insert(Self { _owners: owners, inputs, outputs }))
    }
}

struct GroupStreamWork<'a> {
    cuda: RefCell<&'a mut CudaCollectiveGroup>,
    exchange: CudaExchange,
    buffers: &'a ProbeBuffers,
    streams: Vec<*mut std::ffi::c_void>,
    count: usize,
}

impl Work for GroupStreamWork<'_> {
    type Error = CollectiveError;
    type Pending = CompletedTiming;
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        let mut cuda = self.cuda.borrow_mut();
        let start = Instant::now();
        for _ in 0..passes {
            // SAFETY: these are the group's own per-rank streams and
            // full-sized buffers. Separate outputs are valid for both
            // exchanges. The caller holds them until completion or drain.
            let ticket = unsafe {
                cuda.issue_stream_exchange(
                    self.exchange,
                    CollectiveDType::F32,
                    self.count,
                    &self.buffers.inputs,
                    &self.buffers.outputs,
                    &self.streams,
                    ReduceWriteMode::OverwriteDst,
                )?
            };
            cuda.wait_stream_collective(ticket)?;
        }
        Ok(CompletedTiming {
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    fn calls_per_pass(&self) -> usize {
        1
    }

    fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        1
    }

    fn clock(&self) -> Option<Self::Clock> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
        unreachable!("clock() is None so gauge() is never called")
    }
}

fn measure_group_point(
    cuda: &mut CudaCollectiveGroup,
    buffers: &ProbeBuffers,
    exchange: CudaExchange,
    bytes: usize,
    how: &Measure,
) -> Result<Timing, CollectiveError> {
    // Repeated calls alternate between the two stream subslots. All backing
    // must already exist before timing begins.
    cuda.reserve_stream_exchange(exchange, bytes, 0)?;
    cuda.reserve_stream_exchange(exchange, bytes, 1)?;
    let streams = (0..cuda.ranks())
        .map(|rank| PeerStreamRef::from(cuda.stream(rank)).raw())
        .collect();
    let work = GroupStreamWork {
        cuda: RefCell::new(cuda),
        exchange,
        buffers,
        streams,
        count: bytes / CollectiveDType::F32.element_bytes(),
    };
    Ok(measure(work, how, None)?.timing())
}

struct DirectedPairWork<'a> {
    from_ctx: &'a PeerContext,
    from_stream: &'a PeerStream,
    from_ptr: u64,
    to_ctx: &'a PeerContext,
    to_stream: &'a PeerStream,
    to_ptr: u64,
    host_stage: &'a PortableMapped,
    handoff_event: PeerEvent,
    is_p2p: bool,
    bytes: usize,
}

impl Work for DirectedPairWork<'_> {
    type Error = CollectiveError;
    type Pending = CompletedTiming;
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        let start = Instant::now();
        for _ in 0..passes {
            if self.is_p2p {
                self.from_ctx.memcpy_peer_async(
                    self.to_ptr,
                    self.to_ctx,
                    self.from_ptr,
                    self.from_ctx,
                    self.bytes,
                    self.from_stream,
                )?;
                self.from_ctx.stream_synchronize(self.from_stream)?;
            } else {
                unsafe {
                    self.from_ctx.memcpy_dtoh_async(
                        self.host_stage.host_ptr(),
                        self.from_ptr,
                        self.bytes,
                        self.from_stream,
                    )?;
                }
                self.from_ctx
                    .event_record(&self.handoff_event, self.from_stream)?;
                self.to_ctx
                    .stream_wait_event(self.to_stream, &self.handoff_event)?;
                unsafe {
                    self.to_ctx.memcpy_htod_async(
                        self.to_ptr,
                        self.host_stage.host_ptr(),
                        self.bytes,
                        self.to_stream,
                    )?;
                }
                self.to_ctx.stream_synchronize(self.to_stream)?;
            }
        }
        Ok(CompletedTiming {
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    fn calls_per_pass(&self) -> usize {
        1
    }

    fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        1
    }

    fn clock(&self) -> Option<Self::Clock> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
        unreachable!("clock() is None so gauge() is never called")
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_directed_pair_point(
    from_ctx: &PeerContext,
    from_stream: &PeerStream,
    from_ptr: u64,
    to_ctx: &PeerContext,
    to_stream: &PeerStream,
    to_ptr: u64,
    host_stage: &PortableMapped,
    is_p2p: bool,
    bytes: usize,
    how: &Measure,
) -> Result<Timing, CollectiveError> {
    let handoff_event = from_ctx.create_stream_event()?;
    let work = DirectedPairWork {
        from_ctx,
        from_stream,
        from_ptr,
        to_ctx,
        to_stream,
        to_ptr,
        host_stage,
        handoff_event,
        is_p2p,
        bytes,
    };
    let measurement = measure(work, how, None)?;
    Ok(measurement.timing())
}

#[cfg(test)]
mod tests {
    use crate::group::DEFAULT_LOW_LATENCY_THRESHOLD_BYTES;
    use super::*;
    use crate::group::HostSyncMode;
    use seismic_measure::HeldStore;
    use seismic_measure::links::*;
    use seismic_lang::program::CollectiveOp;
    use seismic_topology::{BackendName, PhysicalIdentity};

    #[test]
    fn link_curve_fits_latency_and_bandwidth_across_decades() {
        // Synthetic samples matching Wave 0 probe: t0 = 10 us, B = 14.5 GB/s.
        let true_t0 = 10.0e-6;
        let true_bw = 14.5e9;
        let samples: Vec<(usize, f64)> = DEFAULT_PROBE_PAYLOADS
            .iter()
            .map(|&b| (b, true_t0 + (b as f64) / true_bw))
            .collect();

        let curve = LinkCurve::fit(InterconnectKind::HostStaged, &samples).unwrap();
        assert_eq!(curve.interconnect(), InterconnectKind::HostStaged);
        assert!(
            (curve.latency_seconds() - true_t0).abs() / true_t0 < 1e-6,
            "t0={} vs {}",
            curve.latency_seconds(),
            true_t0
        );
        assert!(
            (curve.bandwidth_bytes_per_sec() - true_bw).abs() / true_bw < 1e-6,
            "bw={} vs {}",
            curve.bandwidth_bytes_per_sec(),
            true_bw
        );
        let pred_10k = curve.seconds(10_240);
        let truth_10k = true_t0 + 10_240.0 / true_bw;
        assert!((pred_10k - truth_10k).abs() / truth_10k < 1e-6);
    }

    #[test]
    fn persistence_keys_distinguish_direction_rank_order_route_and_driver() {
        let id0 = Identity {
            physical: PhysicalIdentity::Uuid([0x01; 16]),
            backend: BackendName::Cuda,
            driver: "cuda driver 12080".into(),
        };
        let id1 = Identity {
            physical: PhysicalIdentity::Uuid([0x02; 16]),
            backend: BackendName::Cuda,
            driver: "cuda driver 12080".into(),
        };

        let store = HeldStore::default();
        let k_01 = LinkRecordKey::Directed(DirectedLinkKey {
            from: id0.clone(),
            to: id1.clone(),
            route: InterconnectKind::HostStaged,
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        let k_10 = LinkRecordKey::Directed(DirectedLinkKey {
            from: id1.clone(),
            to: id0.clone(),
            route: InterconnectKind::HostStaged,
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        assert_ne!(k_01, k_10, "directed link keys must preserve direction");

        let g_01 = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: vec![id0.clone(), id1.clone()],
            exchange: CudaExchange::Staged,
            transport: CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            },
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        let g_10 = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: vec![id1.clone(), id0.clone()],
            exchange: CudaExchange::Staged,
            transport: CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            },
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        assert_ne!(g_01, g_10, "group schedule keys must preserve rank order");
        let LinkRecordKey::GroupSchedule(mut bulk) = g_01.clone() else {
            unreachable!()
        };
        bulk.exchange = CudaExchange::Bulk;
        assert_ne!(
            g_01,
            LinkRecordKey::GroupSchedule(bulk),
            "mapped and bulk streams sharing the host transport must not alias",
        );

        let t01 = Timing {
            median: 10.25e-6,
            interval: None,
            samples: 10,
        };
        let t10 = Timing {
            median: 11.50e-6,
            interval: None,
            samples: 10,
        };
        store.store(&k_01, &Record::Measured(t01.into())).unwrap();
        store.store(&k_10, &Record::Measured(t10.into())).unwrap();
        assert_eq!(store.load(&k_01).unwrap(), Some(Record::Measured(t01.into())));
        assert_eq!(store.load(&k_10).unwrap(), Some(Record::Measured(t10.into())));
    }

    #[test]
    fn two_regime_fit_preserves_crossover_accuracy() {
        // Decode regime (<= 128 KB): t0 = 9.0 us, mapped BW = 10 GB/s
        // Prefill regime (> 128 KB): t0 = 50.0 us, async DMA BW = 25 GB/s
        let dec_t0 = 9.0e-6;
        let dec_bw = 10.0e9;
        let pre_t0 = 50.0e-6;
        let pre_bw = 25.0e9;
        let samples = vec![
            (8 * 1024, dec_t0 + (8 * 1024) as f64 / dec_bw),
            (40 * 1024, dec_t0 + (40 * 1024) as f64 / dec_bw),
            (80 * 1024, dec_t0 + (80 * 1024) as f64 / dec_bw),
            (1024 * 1024, pre_t0 + (1024 * 1024) as f64 / pre_bw),
            (4 * 1024 * 1024, pre_t0 + (4 * 1024 * 1024) as f64 / pre_bw),
            (16 * 1024 * 1024, pre_t0 + (16 * 1024 * 1024) as f64 / pre_bw),
        ];
        let curve = LinkCurve::fit(InterconnectKind::HostStaged, &samples).unwrap();
        // Check decode side (10 KB & 80 KB)
        let pred_10k = curve.seconds(10_240);
        let truth_10k = dec_t0 + 10_240.0 / dec_bw;
        assert!((pred_10k - truth_10k).abs() / truth_10k < 1e-4);
        let pred_80k = curve.seconds(80 * 1024);
        let truth_80k = dec_t0 + (80 * 1024) as f64 / dec_bw;
        assert!((pred_80k - truth_80k).abs() / truth_80k < 1e-4);
        // Check bulk side (2 MB & 16 MB)
        let pred_2m = curve.seconds(2 * 1024 * 1024);
        let truth_2m = pre_t0 + (2 * 1024 * 1024) as f64 / pre_bw;
        assert!((pred_2m - truth_2m).abs() / truth_2m < 1e-4);
        assert!((curve.bandwidth_bytes_per_sec() - pre_bw).abs() / pre_bw < 1e-4);
        // Crossover is derived from the measured intersection (~683 KB), not hardcoded 128 KB.
        let expected_cross = ((pre_t0 - dec_t0) / (1.0 / dec_bw - 1.0 / pre_bw)).round() as usize;
        assert!((curve.crossover_bytes() as isize - expected_cross as isize).abs() <= 1024);
    }

    #[test]
    fn executed_route_overrides_reported_interconnect_on_host_staged_fallback() {
        let host = CollectiveTransport::HostStaged {
            sync: HostSyncMode::BatchMemOp,
        };
        assert_eq!(
            executed_route(InterconnectKind::NvLink, host),
            InterconnectKind::HostStaged
        );
        assert_eq!(
            executed_route(InterconnectKind::PcieP2p, host),
            InterconnectKind::HostStaged
        );
        let p2p = CollectiveTransport::DirectP2p { verified: false };
        assert_eq!(
            executed_route(InterconnectKind::NvLink, p2p),
            InterconnectKind::NvLink
        );
        assert_eq!(
            executed_route(InterconnectKind::PcieP2p, p2p),
            InterconnectKind::PcieP2p
        );
    }

    #[test]
    fn empty_transports_never_fabricate_p2p_ring_dma_or_determinism_from_interconnect_label() {
        use seismic_lang::program::ReduceOp;

        for interconnect in [
            InterconnectKind::NvLink,
            InterconnectKind::PcieP2p,
            InterconnectKind::HostStaged,
        ] {
            let single = LinkCurve::single_regime(interconnect, 10e-6, 200e9, 10e-6);
            assert!(single.transports.is_empty());
            assert_eq!(
                single.select_best(CollectiveOp::AllReduce(ReduceOp::Sum), 64 * 1024, 2, true),
                Err(LinkCurveSelectError::NoAdmissibleTransport {
                    require_deterministic: true,
                }),
                "interconnect {interconnect:?} must not fabricate deterministic DirectP2p/RingDma"
            );
            assert_eq!(
                single.select_best(CollectiveOp::SendRecv, 64 * 1024, 2, false),
                Err(LinkCurveSelectError::NoAdmissibleTransport {
                    require_deterministic: false,
                }),
                "interconnect {interconnect:?} must fail closed when transports are empty"
            );
            // Single-rank local no-op still succeeds with zero cost.
            assert_eq!(
                single.select_best(CollectiveOp::AllReduce(ReduceOp::Sum), 64 * 1024, 1, true),
                Ok((CollectiveAlgorithm::LocalNoOp, LinkTransportKind::HostStaged, 0.0))
            );
        }
    }

    #[test]
    fn shared_root_and_aperture_with_asymmetric_reverse_lacking_peer_access() {
        use seismic_topology::HostNode;

        let phys0 = PhysicalIdentity::Uuid([0x10; 16]);
        let phys1 = PhysicalIdentity::Uuid([0x20; 16]);
        let phys2 = PhysicalIdentity::Uuid([0x30; 16]);
        let id0 = Identity {
            physical: phys0.clone(),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let id1 = Identity {
            physical: phys1.clone(),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let id2 = Identity {
            physical: phys2.clone(),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };

        let shared_root = ContentionDomainId::PcieRootComplex(HostNode::Node(0));
        let shared_aperture = ConstraintId::DiscreteHostAperture(phys0.clone());

        let p2p_curve = TransportCurve {
            mechanism: LinkTransportKind::DirectP2p,
            latency_us: 3.0,
            bandwidth_gb_s: 24.0,
            deterministic_order: true,
        };
        let dtoh_leg = TransportCurve {
            mechanism: LinkTransportKind::HostStaged,
            latency_us: 6.0,
            bandwidth_gb_s: 20.0,
            deterministic_order: true,
        };
        let htod_leg = TransportCurve {
            mechanism: LinkTransportKind::HostStaged,
            latency_us: 7.0,
            bandwidth_gb_s: 22.0,
            deterministic_order: true,
        };

        // Two forward paths sharing the same PCIe root complex contention domain.
        let path_0_to_1 = AuthorizedDirectedPath {
            from: id0.clone(),
            to: id1.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: true,
                atomics: Vec::new(),
            },
            contention_domains: vec![shared_root.clone()],
            peer_transports: vec![p2p_curve.into()],
            host_staged: None,
        };
        let path_0_to_2 = AuthorizedDirectedPath {
            from: id0.clone(),
            to: id2.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: true,
                atomics: Vec::new(),
            },
            contention_domains: vec![shared_root.clone()],
            peer_transports: vec![p2p_curve.into()],
            host_staged: None,
        };

        // Reverse direction (1 -> 0) LACKS peer access: even if a DirectP2p curve
        // is present in `peer_transports`, it MUST NOT be priced!
        let reverse_without_staging = AuthorizedDirectedPath {
            from: id1.clone(),
            to: id0.clone(),
            ops: EndpointPeerOps::none(),
            contention_domains: vec![ContentionDomainId::HostMemoryBus, shared_root.clone()],
            peer_transports: vec![p2p_curve.into()],
            host_staged: None,
        };
        assert_eq!(
            reverse_without_staging.price_transport(64 * 1024, None),
            Err(LinkCurveSelectError::NoAdmissibleTransport {
                require_deterministic: false,
            }),
            "reverse direction lacking peer access must fail closed and never fabricate DirectP2p"
        );

        // With an honest 2-leg HostStagedRoute + live pinned buffer aliasing DiscreteHostAperture:
        let staged_route = HostStagedRoute {
            service: HostStagedService::Legs { dtoh: dtoh_leg, htod: htod_leg },
            pinned_buffer_bytes: 4 * 1024 * 1024,
            buffer_constraints: vec![ConstraintId::HostRam, shared_aperture.clone()],
            contention_domains: vec![ContentionDomainId::HostMemoryBus, shared_root.clone()],
        };
        let reverse_with_staging = AuthorizedDirectedPath {
            host_staged: Some(staged_route.clone()),
            ..reverse_without_staging
        };

        let mut links = PairwiseLinks::empty();
        links.insert_authorized_path(path_0_to_1);
        links.insert_authorized_path(path_0_to_2);
        links.insert_authorized_path(reverse_with_staging);

        let fwd01 = links.authorized_path(&id0, &id1).unwrap();
        let fwd02 = links.authorized_path(&id0, &id2).unwrap();
        let rev10 = links.authorized_path(&id1, &id0).unwrap();

        // Shared root complex contention domain reflected across both forward paths and reverse.
        assert!(fwd01.shares_contention_domain(fwd02));
        assert!(fwd01.shares_contention_domain(rev10));

        // Forward 0 -> 1 prices authorized DirectP2p.
        let (fwd_mech, fwd_us) = fwd01.price_transport(64 * 1024, None).unwrap();
        assert_eq!(fwd_mech, LinkTransportKind::DirectP2p);
        assert!((fwd_us - p2p_curve.point_to_point_us(64 * 1024)).abs() < 1e-9);

        // Reverse 1 -> 0 prices ONLY the 2-leg HostStaged route, never DirectP2p.
        let (rev_mech, rev_us) = rev10.price_transport(64 * 1024, None).unwrap();
        assert_eq!(rev_mech, LinkTransportKind::HostStaged);
        let expected_two_leg_us =
            dtoh_leg.point_to_point_us(64 * 1024) + htod_leg.point_to_point_us(64 * 1024);
        assert!((rev_us - expected_two_leg_us).abs() < 1e-9);

        // Pairwise directed paths NEVER invent a group multicast capability.
        assert!(links
            .authorized_multicast(&id0, &[id1.clone(), id2.clone()])
            .is_none());

        // Explicit multicast capability requires matching source_context AND exact group
        // semantics (subset rejected unless allow_subset_destinations is explicitly enabled).
        links.insert_multicast(MulticastCapability {
            source_context: id0.clone(),
            eligible_destinations: vec![id1.clone(), id2.clone()],
            allow_subset_destinations: false,
            shared_constraints: vec![ConstraintId::HostRam, shared_aperture],
            contention_domains: vec![shared_root],
        });
        assert!(links
            .authorized_multicast(&id0, &[id1.clone(), id2.clone()])
            .is_some());
        assert!(
            links.authorized_multicast(&id1, &[id1.clone(), id2.clone()]).is_none(),
            "multicast must reject mismatched source_context"
        );
        assert!(
            links.authorized_multicast(&id0, &[id1.clone()]).is_none(),
            "multicast must not assume arbitrary subsets without allow_subset_destinations"
        );
        assert!(links
            .authorized_multicast(&id0, &[id0.clone(), id1.clone()])
            .is_none());
    }

    #[test]
    fn peer_copy_does_not_authorize_remote_loads_or_atomics_and_determinism_is_algorithmic() {
        let id0 = Identity {
            physical: PhysicalIdentity::Uuid([0x01; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let id1 = Identity {
            physical: PhysicalIdentity::Uuid([0x02; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let req_atomic = AtomicCapability {
            op: AtomicOpKind::Add,
            value_type: AtomicValueType::F32,
            address_space: AtomicAddressSpace::RemotePeer,
            scope: AtomicScope::PeerGroup,
            order: AtomicMemoryOrder::Relaxed,
            visibility: AtomicVisibility::DeviceCoherent,
        };
        let mismatched_atomic = AtomicCapability {
            scope: AtomicScope::System,
            ..req_atomic
        };

        // Peer copy ONLY: must NOT authorize DirectP2p remote loads or atomics.
        let copy_only = AuthorizedDirectedPath {
            from: id0.clone(),
            to: id1.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: false,
                atomics: Vec::new(),
            },
            contention_domains: Vec::new(),
            peer_transports: vec![
                TransportCurve {
                    mechanism: LinkTransportKind::DirectP2p,
                    latency_us: 2.0,
                    bandwidth_gb_s: 50.0,
                    deterministic_order: true,
                }.into(),
                TransportCurve {
                    mechanism: LinkTransportKind::RingDma,
                    latency_us: 8.0,
                    bandwidth_gb_s: 25.0,
                    deterministic_order: true,
                }.into(),
            ],
            host_staged: None,
        };
        let (mech, _) = copy_only.price_transport(4096, None).unwrap();
        assert_eq!(
            mech,
            LinkTransportKind::RingDma,
            "peer_copy alone must reject DirectP2p and select only authorized RingDma"
        );
        assert!(
            copy_only.price_transport(4096, Some(&req_atomic)).is_err(),
            "peer_copy alone must not authorize remote atomics"
        );

        // Endpoint atomic availability alone CANNOT turn a RingDma copy into an atomic op!
        let dma_with_endpoint_atomic = AuthorizedDirectedPath {
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: false,
                atomics: vec![req_atomic],
            },
            ..copy_only.clone()
        };
        assert!(
            dma_with_endpoint_atomic
                .price_transport(4096, Some(&req_atomic))
                .is_err(),
            "RingDma cannot execute peer atomics even when EndpointPeerOps lists atomics"
        );

        // Explicit atomic capability + remote_load_store authorizes exact match on DirectP2p
        // and rejects mismatched scope.
        let with_atomic = AuthorizedDirectedPath {
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: true,
                atomics: vec![req_atomic],
            },
            ..copy_only
        };
        assert_eq!(
            with_atomic.price_transport(4096, Some(&req_atomic)).unwrap().0,
            LinkTransportKind::DirectP2p
        );
        assert!(with_atomic
            .price_transport(4096, Some(&mismatched_atomic))
            .is_err());

        // Determinism belongs to the algorithm, and deterministic order alone does not
        // establish Exact reduction semantics without an exact accumulator.
        assert!(CollectiveAlgorithm::DirectAllToAll.preserves_deterministic_order(2));
        assert!(!CollectiveAlgorithm::DirectAllToAll.preserves_deterministic_order(4));
        assert!(CollectiveAlgorithm::Ring.preserves_deterministic_order(4));
        assert!(CollectiveAlgorithm::RecursiveHalvingDoubling.preserves_deterministic_order(4));
        assert!(!CollectiveAlgorithm::Ring.satisfies_exact_reduction(4, false));
        assert!(CollectiveAlgorithm::Ring.satisfies_exact_reduction(4, true));
    }

    #[test]
    fn price_transport_picks_cheaper_host_staged_over_slower_peer_and_bills_chunks() {
        let id0 = Identity {
            physical: PhysicalIdentity::Uuid([0x01; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let id1 = Identity {
            physical: PhysicalIdentity::Uuid([0x02; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        };

        let slow_peer = TransportCurve {
            mechanism: LinkTransportKind::DirectP2p,
            latency_us: 50.0,
            bandwidth_gb_s: 2.0,
            deterministic_order: true,
        };
        let fast_leg = TransportCurve {
            mechanism: LinkTransportKind::HostStaged,
            latency_us: 5.0,
            bandwidth_gb_s: 25.0,
            deterministic_order: true,
        };
        let staged = HostStagedRoute {
            service: HostStagedService::Legs { dtoh: fast_leg, htod: fast_leg },
            pinned_buffer_bytes: 64 * 1024,
            buffer_constraints: vec![ConstraintId::HostRam],
            contention_domains: vec![ContentionDomainId::HostMemoryBus],
        };
        let path = AuthorizedDirectedPath {
            from: id0,
            to: id1,
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: true,
                atomics: Vec::new(),
            },
            contention_domains: vec![ContentionDomainId::HostMemoryBus],
            peer_transports: vec![slow_peer.into()],
            host_staged: Some(staged.clone()),
        };

        // 1. Cheaper permitted HostStaged beats slower peer!
        let (mech, us) = path.price_transport(64 * 1024, None).unwrap();
        assert_eq!(mech, LinkTransportKind::HostStaged);
        assert!(us < slow_peer.point_to_point_us(64 * 1024));

        // 2. Payload exceeding pinned_buffer_bytes bills ceil(payload / buffer) chunks!
        assert_eq!(staged.chunk_count(256 * 1024), 4);
        let chunked_us = staged.transfer_us(256 * 1024);
        let unchunked_single_leg_pair =
            fast_leg.point_to_point_us(256 * 1024) + fast_leg.point_to_point_us(256 * 1024);
        let expected_extra_latency = 3.0 * (fast_leg.latency_us + fast_leg.latency_us);
        assert!(
            ((chunked_us - unchunked_single_leg_pair) - expected_extra_latency).abs() < 1e-9,
            "4-chunk staging must bill 3 extra pairs of per-chunk leg latency"
        );
    }

    #[test]
    fn measured_directed_copy_preserves_size_regimes_and_serial_tails() {
        let curve = LinkCurve::two_regime(
            InterconnectKind::HostStaged,
            4096,
            LinkRegime::new(1e-6, 1e9),
            LinkRegime::new(4e-6, 4e9),
            0.0,
        );
        let stage = HostStagedRoute {
            service: HostStagedService::MeasuredSerial(curve.directed_regimes()),
            pinned_buffer_bytes: 8192,
            buffer_constraints: vec![ConstraintId::HostRam],
            contention_domains: vec![ContentionDomainId::HostMemoryBus],
        };
        stage.validate().unwrap();
        assert_eq!(stage.transfer_us(0), 0.0);
        assert!((stage.transfer_us(4096) - 5.096).abs() < 1e-9);
        assert!((stage.transfer_us(16384) - 2.0 * 6.048).abs() < 1e-9);
        assert!((stage.transfer_us(17408) - (2.0 * 6.048 + 2.024)).abs() < 1e-9);

        let dma = PeerTransport::MeasuredDma(curve.directed_regimes());
        assert_eq!(dma.at(4096).mechanism, LinkTransportKind::RingDma);
        assert!((dma.at(4096).point_to_point_us(4096) - 5.096).abs() < 1e-9);
        assert!((dma.at(8192).point_to_point_us(8192) - 6.048).abs() < 1e-9);
    }

    #[test]
    fn group_stream_exchange_lines_preserve_mapped_and_direct_evidence() {
        let mapped = CollectiveTransport::HostStaged {
            sync: HostSyncMode::BatchMemOp,
        };
        let peer = CollectiveTransport::DirectP2p { verified: true };
        let capacity = DEFAULT_LOW_LATENCY_THRESHOLD_BYTES;
        let low = [(8_000, 6e-6), (80_000, 15e-6)];
        let high = [(1_000_000, 100e-6), (4_000_000, 175e-6)];
        let curve = fit_stream_exchanges(
            InterconnectKind::NvLink,
            4,
            capacity,
            (mapped, &low),
            (peer, &high),
        )
        .unwrap();
        let staged = curve.stream_transport(CudaExchange::Staged).unwrap();
        let bulk = curve.stream_transport(CudaExchange::Bulk).unwrap();
        assert_eq!(staged.mechanism, LinkTransportKind::HostStaged);
        assert_eq!(bulk.mechanism, LinkTransportKind::DirectP2p);
        assert!(staged.deterministic_order);
        assert!(!bulk.deterministic_order);
        assert!((staged.point_to_point_us(80_000) - 15.0).abs() < 1e-8);
        assert!((bulk.point_to_point_us(1_000_000) - 100.0).abs() < 1e-8);
        assert_eq!(curve.submission(), SubmitAccounting::IncludedInExchange);
        // The fitted intersection exceeds mapped capacity. Placement may
        // never extrapolate the mapped exchange past its allocated slot.
        assert_eq!(curve.crossover_bytes(), capacity);
        assert_eq!(curve.max_world_size, 4);

        let host = fit_stream_exchanges(
            InterconnectKind::HostStaged,
            4,
            capacity,
            (mapped, &low),
            (mapped, &high),
        )
        .unwrap();
        assert_eq!(host.transports.len(), 2);
        assert!(host
            .transports
            .iter()
            .all(|t| { t.mechanism == LinkTransportKind::HostStaged && t.deterministic_order }));
        assert_eq!(host.stream_transport(CudaExchange::Staged).unwrap(), staged);
        assert_eq!(
            host.stream_transport(CudaExchange::Bulk)
                .unwrap()
                .latency_us,
            bulk.latency_us
        );

        for (few_low, few_high) in [(&low[..1], &high[..]), (&low[..], &high[..1])] {
            assert!(
                matches!(
                    fit_stream_exchanges(
                        InterconnectKind::NvLink,
                        4,
                        capacity,
                        (mapped, few_low),
                        (peer, few_high),
                    ),
                    Err(LinkFitError::Underdetermined),
                ),
                "a single point cannot borrow the other exchange's rate"
            );
        }
    }

    #[test]
    fn group_measurement_labels_single_executed_mechanism_and_actual_determinism() {
        use crate::group::HostSyncMode;

        // DirectP2p at P=2: single DirectP2p mechanism, deterministic for P <= 2.
        let (mech_p2, det_p2) =
            executed_group_mechanism_and_determinism(CollectiveTransport::DirectP2p { verified: true }, 2);
        assert_eq!(mech_p2, LinkTransportKind::DirectP2p);
        assert!(det_p2);

        // DirectP2p at P=4: single DirectP2p mechanism (never fabricates RingDma) and
        // deterministic_order == false because DirectAllToAll is unordered for P > 2.
        let (mech_p4, det_p4) =
            executed_group_mechanism_and_determinism(CollectiveTransport::DirectP2p { verified: true }, 4);
        assert_eq!(mech_p4, LinkTransportKind::DirectP2p);
        assert!(!det_p4);

        let samples: Vec<(usize, f64)> = [4 * 1024usize, 64 * 1024, 1024 * 1024, 4 * 1024 * 1024]
            .into_iter()
            .map(|b| (b, 5e-6 + (b as f64) / 20e9))
            .collect();
        let fitted = LinkCurve::fit_authorized(
            InterconnectKind::PcieP2p,
            &samples,
            mech_p4,
            mech_p4,
            det_p4,
            4,
        )
        .unwrap();
        assert!(
            fitted
                .transports
                .iter()
                .all(|t| t.mechanism == LinkTransportKind::DirectP2p && !t.deterministic_order),
            "group DirectP2p measurement must only label DirectP2p with deterministic_order=false for P=4"
        );
        assert!(
            !fitted
                .transports
                .iter()
                .any(|t| t.mechanism == LinkTransportKind::RingDma),
            "group DirectP2p measurement must never infer RingDma"
        );

        // HostStaged at P=4: single HostStaged mechanism with ordered reduction determinism.
        let (hs_mech, hs_det) = executed_group_mechanism_and_determinism(
            CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            },
            4,
        );
        assert_eq!(hs_mech, LinkTransportKind::HostStaged);
        assert!(hs_det);
    }

    #[test]
    fn resolve_group_link_curve_fails_closed_when_uncalibrated_and_uses_authorized_pairs() {
        let g0 = Identity {
            physical: PhysicalIdentity::Uuid([0x10; 16]),
            backend: BackendName::Cuda,
            driver: "cuda driver 12080".into(),
        };
        let g1 = Identity {
            physical: PhysicalIdentity::Uuid([0x11; 16]),
            backend: BackendName::Cuda,
            driver: "cuda driver 12080".into(),
        };

        // 1. P <= 1 collapses cleanly to LocalSingleRank (Ok(None)).
        let empty = PairwiseLinks::empty();
        assert_eq!(
            empty.resolve_group_link_curve_bound(&[g0.clone()]),
            GroupLinkCurveBound::LocalSingleRank
        );
        assert_eq!(empty.resolve_group_link_curve(&[g0.clone()]).unwrap(), None);

        // 2. Empty PairwiseLinks for P = 2 MUST label Uncalibrated and fail closed
        //    (never fabricating 6/24, 18/48, or 25/12 constants).
        let uncal = empty.resolve_group_link_curve_bound(&[g0.clone(), g1.clone()]);
        assert!(uncal.is_uncalibrated());
        assert!(uncal.calibrated_curve().is_none());
        match &uncal {
            GroupLinkCurveBound::Uncalibrated {
                world_size,
                missing_directed_edges,
                ..
            } => {
                assert_eq!(*world_size, 2);
                assert_eq!(missing_directed_edges.len(), 2);
            }
            other => panic!("expected Uncalibrated, got {other:?}"),
        }
        assert!(matches!(
            empty.resolve_group_link_curve(&[g0.clone(), g1.clone()]),
            Err(GroupLinkResolveError::Uncalibrated { world_size: 2, .. })
        ));

        // 3. Asymmetric directed path (only g0 -> g1, missing g1 -> g0) MUST fail closed.
        let mut asym = PairwiseLinks::empty();
        asym.insert_authorized_path(AuthorizedDirectedPath {
            from: g0.clone(),
            to: g1.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: false,
                atomics: Vec::new(),
            },
            contention_domains: vec![ContentionDomainId::HostMemoryBus],
            peer_transports: vec![TransportCurve {
                mechanism: LinkTransportKind::RingDma,
                latency_us: 14.0,
                bandwidth_gb_s: 36.0,
                deterministic_order: true,
            }.into()],
            host_staged: None,
        });
        match asym.resolve_group_link_curve_bound(&[g0.clone(), g1.clone()]) {
            GroupLinkCurveBound::Uncalibrated {
                missing_directed_edges,
                ..
            } => {
                assert_eq!(missing_directed_edges, vec![(g1.clone(), g0.clone())]);
            }
            other => panic!("expected asymmetric Uncalibrated, got {other:?}"),
        }

        // 4. Both directed paths present: derives conservative bottleneck strictly
        //    from measured authorized transports and detects shared contention domain.
        asym.insert_authorized_path(AuthorizedDirectedPath {
            from: g1.clone(),
            to: g0.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: false,
                atomics: Vec::new(),
            },
            contention_domains: vec![ContentionDomainId::HostMemoryBus],
            peer_transports: vec![
                TransportCurve {
                    mechanism: LinkTransportKind::RingDma,
                    latency_us: 19.0,
                    bandwidth_gb_s: 30.0,
                    deterministic_order: true,
                }.into(),
                // Unauthorized DirectP2p (remote_load_store=false) must NOT be priced.
                TransportCurve {
                    mechanism: LinkTransportKind::DirectP2p,
                    latency_us: 2.0,
                    bandwidth_gb_s: 200.0,
                    deterministic_order: true,
                }.into(),
            ],
            host_staged: None,
        });
        let resolved = asym
            .resolve_group_link_curve(&[g0.clone(), g1.clone()])
            .expect("both authorized directed pairs must resolve")
            .expect("P=2 returns Some");
        assert_eq!(
            resolved.source,
            LinkCalibrationSource::MeasuredAuthorizedPairs
        );
        assert_eq!(
            resolved.shared_contention_domains,
            vec![ContentionDomainId::HostMemoryBus]
        );
        assert_eq!(resolved.curve.transports.len(), 1);
        assert_eq!(
            resolved.curve.transports[0].mechanism,
            LinkTransportKind::RingDma
        );
        assert!((resolved.curve.transports[0].latency_us - 19.0).abs() < 1e-12);
        assert!((resolved.curve.transports[0].bandwidth_gb_s - 30.0).abs() < 1e-12);

        // 5. Measured group curve takes precedence over pairwise derivation.
        let group_curve = LinkCurve::from_transports(
            vec![TransportCurve {
                mechanism: LinkTransportKind::DirectP2p,
                latency_us: 4.5,
                bandwidth_gb_s: 90.0,
                deterministic_order: true,
            }],
            2,
        );
        asym.insert_group(vec![g0.clone(), g1.clone()], group_curve.clone());
        let resolved_group = asym
            .resolve_group_link_curve(&[g0.clone(), g1.clone()])
            .unwrap()
            .unwrap();
        assert_eq!(resolved_group.source, LinkCalibrationSource::MeasuredGroup);
        assert_eq!(resolved_group.curve, group_curve);

        // 6. Duplicate rank fails closed.
        assert!(matches!(
            asym.resolve_group_link_curve(&[g0.clone(), g0]),
            Err(GroupLinkResolveError::DuplicateRank(_))
        ));
    }
}
