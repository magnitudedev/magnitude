//! Pairwise and group link curve measurement (`LinkCurve`, `PairwiseLinks`,
//! `measure_links`) built on `seismic-measure`.
//!
//! Persistence keys preserve exact direction, rank order, effective route /
//! transport, and driver identity:
//! - Directed pairwise link points are keyed by [`DirectedLinkKey`]
//!   `(from, to, route, driver, payload_bytes)`.
//! - Group collective points are keyed by [`GroupScheduleKey`]
//!   `(ordered_ranks, transport, driver, payload_bytes)`.

use crate::dtype::CollectiveDType;
use crate::group::{
    CollectiveError, CollectiveGraph, CollectiveGroup, CollectiveTransport, CudaCollectiveConfig,
    CudaCollectiveGroup, LOW_LATENCY_THRESHOLD_BYTES,
};
use seismic_cuda::peer::{PeerContext, PeerDeviceBuffer, PeerEvent, PeerStream, PortableMapped};
use seismic_measure::{
    measure, Gauge, InvalidLine, Measure, Pending, Record, RecordStore, Stop, StoreError, Sums,
    Terms, Timing, Work,
};
use seismic_topology::{Identity, InterconnectKind};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;
use thiserror::Error;

/// Default payload sizes (bytes) spanning low-latency decode (`8 KB..80 KB`)
/// and high-bandwidth prefill (`1 MB..16 MB`).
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
    #[error("failed to fit link curve: insufficient distinct payload sizes")]
    Underdetermined,
    #[error("invalid fitted link line: {0}")]
    InvalidLine(#[from] InvalidLine),
}

/// Fitted two-regime cost curve for a directed link or collective group.
///
/// Separate linear models cover the low-latency decode regime
/// (`bytes <= LOW_LATENCY_THRESHOLD_BYTES`, amortized mapped-pinned / P2P
/// graph replay) and the high-bandwidth prefill regime
/// (`bytes > LOW_LATENCY_THRESHOLD_BYTES`, async DMA), so a transport
/// crossover never distorts predictions on either side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkCurve {
    interconnect: InterconnectKind,
    decode: Terms<2>,
    prefill: Terms<2>,
}

impl LinkCurve {
    /// Construct a single-regime curve directly from validated `Terms<2>`
    /// (`fixed = t_0`, `slope = 1 / B_link`).
    pub const fn from_terms(interconnect: InterconnectKind, terms: Terms<2>) -> Self {
        Self {
            interconnect,
            decode: terms,
            prefill: terms,
        }
    }

    /// Construct a two-regime curve from explicit decode (`<= 128 KB`) and
    /// prefill (`> 128 KB`) `Terms<2>`.
    pub const fn from_regime_terms(
        interconnect: InterconnectKind,
        decode: Terms<2>,
        prefill: Terms<2>,
    ) -> Self {
        Self {
            interconnect,
            decode,
            prefill,
        }
    }

    fn fit_single_regime(samples: &[(usize, f64)]) -> Option<Terms<2>> {
        if samples.len() >= 2 {
            let mut sums = Sums::<2>::default();
            for &(bytes, seconds) in samples {
                let weight = 1.0 / (seconds * seconds);
                sums.add([1.0, bytes as f64], seconds, weight);
            }
            if let Some(Ok(terms)) = sums.fit() {
                return Some(terms);
            }
        }
        None
    }

    /// Fit separate decode (`<= LOW_LATENCY_THRESHOLD_BYTES`) and prefill
    /// (`> LOW_LATENCY_THRESHOLD_BYTES`) lines from `(payload_bytes, seconds)`
    /// samples using `seismic_measure::Sums<2>`.
    pub fn fit(
        interconnect: InterconnectKind,
        samples: &[(usize, f64)],
    ) -> Result<Self, LinkMeasureError> {
        let valid: Vec<(usize, f64)> = samples
            .iter()
            .copied()
            .filter(|&(_, s)| s.is_finite() && s > 0.0)
            .collect();
        let small: Vec<(usize, f64)> = valid
            .iter()
            .copied()
            .filter(|&(b, _)| b <= LOW_LATENCY_THRESHOLD_BYTES)
            .collect();
        let large: Vec<(usize, f64)> = valid
            .iter()
            .copied()
            .filter(|&(b, _)| b > LOW_LATENCY_THRESHOLD_BYTES)
            .collect();

        let decode_fit = Self::fit_single_regime(&small);
        let prefill_fit = Self::fit_single_regime(&large);

        match (decode_fit, prefill_fit) {
            (Some(decode), Some(prefill)) => Ok(Self {
                interconnect,
                decode,
                prefill,
            }),
            (Some(decode), None) => Ok(Self {
                interconnect,
                decode,
                prefill: decode,
            }),
            (None, Some(prefill)) => {
                let decode = if !small.is_empty() {
                    let slope = prefill.slope();
                    let t0 = small
                        .iter()
                        .map(|&(b, s)| (s - (b as f64) * slope).max(0.0))
                        .sum::<f64>()
                        / (small.len() as f64);
                    Terms::new([t0, slope]).unwrap_or(prefill)
                } else {
                    prefill
                };
                Ok(Self {
                    interconnect,
                    decode,
                    prefill,
                })
            }
            (None, None) => {
                let mut sums = Sums::<2>::default();
                for &(bytes, seconds) in &valid {
                    let weight = 1.0 / (seconds * seconds);
                    sums.add([1.0, bytes as f64], seconds, weight);
                }
                let terms = sums.fit().ok_or(LinkMeasureError::Underdetermined)??;
                Ok(Self {
                    interconnect,
                    decode: terms,
                    prefill: terms,
                })
            }
        }
    }

    /// Predicted transfer / collective time in seconds for `bytes`, evaluated
    /// strictly within the executed transport regime.
    pub fn seconds(&self, bytes: usize) -> f64 {
        if bytes <= LOW_LATENCY_THRESHOLD_BYTES {
            self.decode.at([1.0, bytes as f64])
        } else {
            self.prefill.at([1.0, bytes as f64])
        }
    }

    /// Low-latency decode intercept `t_0` in seconds.
    pub fn latency_seconds(&self) -> f64 {
        self.decode.fixed()
    }

    /// High-bandwidth prefill asymptotic link bandwidth `B_link` in bytes/sec
    /// (`1 / prefill.slope()`).
    pub fn bandwidth_bytes_per_sec(&self) -> f64 {
        let slope = self.prefill.slope();
        if slope > 0.0 {
            1.0 / slope
        } else {
            f64::INFINITY
        }
    }

    /// Physical interconnect fabric class of this link.
    pub fn interconnect(&self) -> InterconnectKind {
        self.interconnect
    }

    /// Underlying decode-regime `seismic-measure` `Terms<2>`.
    pub fn decode_terms(&self) -> Terms<2> {
        self.decode
    }

    /// Underlying prefill-regime `seismic-measure` `Terms<2>`.
    pub fn prefill_terms(&self) -> Terms<2> {
        self.prefill
    }

    /// Underlying prefill `Terms<2>` (alias retained for single-regime callers).
    pub fn terms(&self) -> Terms<2> {
        self.prefill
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

/// Measured directed pairwise links and ordered group collective curves.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairwiseLinks {
    directed: BTreeMap<(Identity, Identity), LinkCurve>,
    groups: BTreeMap<Vec<Identity>, LinkCurve>,
}

impl PairwiseLinks {
    /// Empty link table (used for `P == 1`).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Insert a directed `(from -> to)` curve.
    pub fn insert_directed(&mut self, from: Identity, to: Identity, curve: LinkCurve) {
        self.directed.insert((from, to), curve);
    }

    /// Insert an ordered group collective curve.
    pub fn insert_group(&mut self, ordered_ranks: Vec<Identity>, curve: LinkCurve) {
        self.groups.insert(ordered_ranks, curve);
    }

    /// Look up the directed link curve from `from` to `to`.
    pub fn directed(&self, from: &Identity, to: &Identity) -> Option<&LinkCurve> {
        self.directed.get(&(from.clone(), to.clone()))
    }

    /// Look up the group collective curve for `ordered_ranks`.
    pub fn group(&self, ordered_ranks: &[Identity]) -> Option<&LinkCurve> {
        self.groups.get(ordered_ranks)
    }

    /// Iterate over all directed link curves.
    pub fn directed_entries(&self) -> impl Iterator<Item = (&(Identity, Identity), &LinkCurve)> {
        self.directed.iter()
    }

    /// Iterate over all group collective curves.
    pub fn group_entries(&self) -> impl Iterator<Item = (&Vec<Identity>, &LinkCurve)> {
        self.groups.iter()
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
    /// Payload sizes in bytes to probe.
    pub payloads: Vec<usize>,
    /// Number of `AllReduce` steps captured per low-latency decode graph launch.
    pub decode_graph_steps: u32,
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
            decode_graph_steps: 32,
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
    interconnect: InterconnectKind,
    store: &dyn RecordStore<LinkRecordKey>,
    options: &MeasureLinksOptions,
) -> Result<PairwiseLinks, LinkMeasureError> {
    if participants.len() <= 1 {
        return Ok(PairwiseLinks::empty());
    }

    let ordinals: Vec<u32> = participants.iter().map(|p| p.ordinal).collect();
    let ordered_ranks: Vec<Identity> = participants.iter().map(|p| p.identity.clone()).collect();
    let driver = participants[0].identity.driver.clone();

    let mut group = CollectiveGroup::cuda(CudaCollectiveConfig::new(ordinals))?;
    let transport = group
        .transport()
        .expect("P >= 2 CUDA collective group has a transport");
    let cuda = group
        .as_cuda_mut()
        .expect("P >= 2 collective group is CUDA");

    let max_bytes = options
        .payloads
        .iter()
        .copied()
        .max()
        .unwrap_or(LOW_LATENCY_THRESHOLD_BYTES);

    let mut dev_bufs: Vec<PeerDeviceBuffer> = Vec::with_capacity(participants.len());
    for rank in 0..participants.len() {
        dev_bufs.push(
            cuda.context(rank)
                .alloc_device(max_bytes)
                .map_err(CollectiveError::from)?,
        );
    }
    let dev_ptrs: Vec<u64> = dev_bufs.iter().map(PeerDeviceBuffer::device_ptr).collect();

    // 1. Group AllReduce(SUM) curve.
    let mut group_samples = Vec::with_capacity(options.payloads.len());
    for &bytes in &options.payloads {
        let key = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: ordered_ranks.clone(),
            transport,
            driver: driver.clone(),
            payload_bytes: bytes,
        });
        let seconds = if let Some(Record::Measured(timing)) = store.load(&key)? {
            timing.median
        } else {
            let timing = measure_group_point(
                cuda,
                &dev_ptrs,
                bytes,
                options.decode_graph_steps,
                &options.measure,
            )?;
            store.store(&key, &Record::Measured(timing))?;
            timing.median
        };
        group_samples.push((bytes, seconds));
    }

    let actual_route = executed_route(interconnect, transport);
    let mut links = PairwiseLinks::empty();
    let group_curve = LinkCurve::fit(actual_route, &group_samples)?;
    links.insert_group(ordered_ranks.clone(), group_curve);

    // 2. Directed pairwise (from -> to) curves.
    if options.measure_directed_pairs {
        let is_p2p = matches!(transport, CollectiveTransport::DirectP2p { .. });
        let host_stage = cuda
            .context(0)
            .alloc_portable_mapped(max_bytes)
            .map_err(CollectiveError::from)?;

        for from_idx in 0..participants.len() {
            for to_idx in 0..participants.len() {
                if from_idx == to_idx {
                    continue;
                }
                let mut pair_samples = Vec::with_capacity(options.payloads.len());
                for &bytes in &options.payloads {
                    let key = LinkRecordKey::Directed(DirectedLinkKey {
                        from: participants[from_idx].identity.clone(),
                        to: participants[to_idx].identity.clone(),
                        route: actual_route,
                        driver: driver.clone(),
                        payload_bytes: bytes,
                    });
                    let seconds = if let Some(Record::Measured(timing)) = store.load(&key)? {
                        timing.median
                    } else {
                        let timing = measure_directed_pair_point(
                            cuda.context(from_idx),
                            cuda.stream(from_idx),
                            dev_ptrs[from_idx],
                            cuda.context(to_idx),
                            cuda.stream(to_idx),
                            dev_ptrs[to_idx],
                            &host_stage,
                            is_p2p,
                            bytes,
                            &options.measure,
                        )?;
                        store.store(&key, &Record::Measured(timing))?;
                        timing.median
                    };
                    pair_samples.push((bytes, seconds));
                }
                let curve = LinkCurve::fit(actual_route, &pair_samples)?;
                links.insert_directed(
                    participants[from_idx].identity.clone(),
                    participants[to_idx].identity.clone(),
                    curve,
                );
            }
        }
    }

    Ok(links)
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

struct GroupDecodeWork<'a> {
    cuda: RefCell<&'a mut CudaCollectiveGroup>,
    graph: CollectiveGraph,
}

impl Work for GroupDecodeWork<'_> {
    type Error = CollectiveError;
    type Pending = CompletedTiming;
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        let mut cuda = self.cuda.borrow_mut();
        let CollectiveGraph::Cuda(ref cg) = self.graph else {
            return Ok(CompletedTiming { seconds: 0.0 });
        };
        let start = Instant::now();
        for _ in 0..passes {
            let _ = cuda.launch_decode_graph(cg)?;
        }
        cuda.drain_all()?;
        Ok(CompletedTiming {
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    fn calls_per_pass(&self) -> usize {
        self.graph.steps_per_graph().max(1) as usize
    }

    fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        self.calls_per_pass()
    }

    fn clock(&self) -> Option<Self::Clock> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
        unreachable!("clock() is None so gauge() is never called")
    }
}

struct GroupPrefillWork<'a> {
    cuda: RefCell<&'a mut CudaCollectiveGroup>,
    dev_ptrs: &'a [u64],
    count: usize,
}

impl Work for GroupPrefillWork<'_> {
    type Error = CollectiveError;
    type Pending = CompletedTiming;
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        let mut cuda = self.cuda.borrow_mut();
        let start = Instant::now();
        for _ in 0..passes {
            let flight = cuda.all_reduce_sum(CollectiveDType::Bf16, self.count, self.dev_ptrs)?;
            cuda.drain(flight)?;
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
    dev_ptrs: &[u64],
    bytes: usize,
    decode_graph_steps: u32,
    how: &Measure,
) -> Result<Timing, CollectiveError> {
    let count = bytes / CollectiveDType::Bf16.element_bytes();
    if bytes <= LOW_LATENCY_THRESHOLD_BYTES {
        let graph = CollectiveGraph::Cuda(Box::new(cuda.build_decode_graph(
            CollectiveDType::Bf16,
            count,
            dev_ptrs,
            decode_graph_steps,
        )?));
        let work = GroupDecodeWork {
            cuda: RefCell::new(cuda),
            graph,
        };
        let measurement = measure(work, how, None)?;
        Ok(measurement.timing())
    } else {
        // Warmup once so lazy prefill staging allocation is outside timing.
        let warmup = cuda.all_reduce_sum(CollectiveDType::Bf16, count, dev_ptrs)?;
        cuda.drain(warmup)?;
        let work = GroupPrefillWork {
            cuda: RefCell::new(cuda),
            dev_ptrs,
            count,
        };
        let measurement = measure(work, how, None)?;
        Ok(measurement.timing())
    }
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
    let handoff_event = from_ctx.create_event(false)?;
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
    use super::*;
    use crate::group::HostSyncMode;
    use seismic_measure::HeldStore;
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
            transport: CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            },
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        let g_10 = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: vec![id1.clone(), id0.clone()],
            transport: CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            },
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        assert_ne!(g_01, g_10, "group schedule keys must preserve rank order");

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
        store.store(&k_01, &Record::Measured(t01)).unwrap();
        store.store(&k_10, &Record::Measured(t10)).unwrap();
        assert_eq!(store.load(&k_01).unwrap(), Some(Record::Measured(t01)));
        assert_eq!(store.load(&k_10).unwrap(), Some(Record::Measured(t10)));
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
        // Check prefill side (2 MB & 16 MB)
        let pred_2m = curve.seconds(2 * 1024 * 1024);
        let truth_2m = pre_t0 + (2 * 1024 * 1024) as f64 / pre_bw;
        assert!((pred_2m - truth_2m).abs() / truth_2m < 1e-4);
        assert!((curve.bandwidth_bytes_per_sec() - pre_bw).abs() / pre_bw < 1e-4);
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
}
