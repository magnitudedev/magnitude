//! Measure the ordered host reduction that a mixed or CPU group executes.
//! Placement and dispatch consume the same transport and world-size evidence.

use super::{DeviceGroup, GroupDevice};
use crate::api::{tensor::TensorInner, TensorError};
use crate::memory::Charges;
use seismic_collectives::{CollectiveGroup, MeasureLinksOptions};
use seismic_measure::links::{
    LinkCalibrationSource, LinkCurve, LinkTransportKind, PairwiseLinks, ResolvedGroupLinkCurve,
};
use seismic_measure::{HeldStore, JsonFileStore, RecordStore};
use seismic_topology::{DeviceTopology, ExecutorId, Identity, InterconnectKind};
use std::sync::Arc;

const PROBE_BYTES: &[usize] = &[8 * 1024, 64 * 1024, 512 * 1024, 2 * 1024 * 1024];
const TIMED_ITERS: usize = 3;

#[derive(Debug)]
enum HostStagedProbeError {
    Unsupported,
    Failed(String),
}

fn measure_host_staged_samples_with<F>(
    world_size: u32,
    probe_bytes: &[usize],
    mut run_probe: F,
) -> Result<Option<LinkCurve>, String>
where
    F: FnMut(usize) -> Result<f64, HostStagedProbeError>,
{
    let mut samples: Vec<(usize, f64)> = Vec::with_capacity(probe_bytes.len());
    for &payload_bytes in probe_bytes {
        match run_probe(payload_bytes) {
            Ok(seconds) => samples.push((payload_bytes, seconds)),
            Err(HostStagedProbeError::Unsupported) => return Ok(None),
            Err(HostStagedProbeError::Failed(reason)) => return Err(reason),
        }
    }
    // all_reduce_host_slices_with_mode accumulates F32 in rank order.
    let fitted = LinkCurve::fit_authorized(
        InterconnectKind::HostStaged,
        &samples,
        LinkTransportKind::HostStaged,
        LinkTransportKind::HostStaged,
        true,
        world_size,
    )
    .map_err(|e| {
        format!(
            "fit host-staged link curve from {} samples: {e}",
            samples.len()
        )
    })?;
    fitted
        .validate()
        .map_err(|error| format!("invalid host-staged measurement {error:?}"))?;
    Ok(Some(fitted))
}

fn classify_probe_tensor_error(
    stage: &str,
    payload_bytes: usize,
    error: TensorError,
) -> HostStagedProbeError {
    match error {
        TensorError::UnsupportedRepresentation { .. } => HostStagedProbeError::Unsupported,
        _ => HostStagedProbeError::Failed(format!(
            "host-staged link probe {stage} failed at {payload_bytes} bytes: {error}"
        )),
    }
}

fn classify_probe_collective_error(
    payload_bytes: usize,
    error: seismic_collectives::CollectiveError,
) -> HostStagedProbeError {
    match error {
        seismic_collectives::CollectiveError::InvalidParticipant(_)
        | seismic_collectives::CollectiveError::DuplicateParticipant { .. }
        | seismic_collectives::CollectiveError::RankCountMismatch { .. } => {
            HostStagedProbeError::Unsupported
        }
        _ => HostStagedProbeError::Failed(format!(
            "host-staged link probe collective reduce failed at {payload_bytes} bytes: {error}"
        )),
    }
}

impl<D: GroupDevice> DeviceGroup<D> {
    /// Probe only an agreed graph cohort on this exact live opening.
    pub fn select_whole_step(
        &mut self,
        target: &super::CollectiveTarget,
        sequence: &[(u64, seismic_collectives::ReduceWriteMode, [u8; 32])],
        exact: bool,
    ) -> Result<Option<Vec<super::CollectiveRealization>>, String> {
        use sha2::{Digest, Sha256};
        if let Some(reason) = &self.unfenced {
            return Err(reason.clone());
        }
        if !self.target.as_ref().is_some_and(|t| t.same_opening(&target.0)) {
            return Err("graph probe belongs to another communicator".into());
        }
        let Some(cuda) = self.collectives.as_cuda_mut() else { return Ok(None) };
        let commands = sequence.iter().map(|&(bytes, mode, _)| {
            Ok((usize::try_from(bytes).map_err(|_| "graph payload exceeds usize")?, mode))
        }).collect::<Result<Vec<_>, String>>()?;
        let (p2p, observed) = match seismic_collectives::links::measure_whole_step(cuda, &commands) {
            Ok(Some(observation)) => observation,
            Ok(None) => return Ok(None),
            Err(err) => {
                let message = format!("whole-step graph calibration failed: {err}");
                if cuda.whole_step_quarantined()
                    || matches!(&err, seismic_collectives::CollectiveError::Driver(d) if d.is_device_loss())
                {
                    self.unfenced = Some(message.clone());
                }
                return Err(message);
            }
        };
        let transport = if p2p { LinkTransportKind::DirectP2p } else { LinkTransportKind::HostStaged };
        let sites: Vec<_> = sequence.iter().map(|&(bytes, mode, id)| (bytes, mode.ptx_code(), id)).collect();
        let cohort = Sha256::digest(serde_json::to_vec(&(
            "decoder.f32.graph", &sites, transport, exact,
        )).expect("fixed graph cohort schema")).into();
        target.0.select_whole_step(&sites, exact, cohort, transport, observed.map(|s| s * 1e6))
    }

    /// Measure transfers and a rank-ordered reduction for these exact devices.
    /// Unsupported transfers have no curve. Failed transfers and invalid fits
    /// retain their errors so no caller can mistake them for measurements.
    pub fn measure_host_staged_curve(
        &mut self,
        charges: &[D::Grant],
    ) -> Result<Option<ResolvedGroupLinkCurve>, String> {
        self.host_probe(charges, D::charges)
    }

    fn host_probe<G>(
        &mut self,
        charges: &[G],
        grant: impl Fn(&G) -> &Charges,
    ) -> Result<Option<ResolvedGroupLinkCurve>, String> {
        use seismic_collectives::{CollectiveDType, ReduceWriteMode};
        if !self.is_host_staged() {
            return Ok(None);
        }
        if charges.len() != self.rank_count()
            || self
                .devices()
                .iter()
                .zip(charges)
                .any(|(device, charges)| !Arc::ptr_eq(device.inner(), grant(charges).device()))
        {
            return Err("host probe charges differ from the ordered device group".into());
        }
        let world_size = u32::try_from(self.rank_count()).map_err(|_| "rank count exceeds u32")?;
        let measured =
            measure_host_staged_samples_with(world_size, PROBE_BYTES, |payload_bytes| {
                let count = payload_bytes / 4;
                let mut tensors = Vec::with_capacity(charges.len());
                for c in charges {
                    let t = TensorInner::zeros(
                        grant(c),
                        seismic_lang::registry::representation("f32").expect("f32"),
                        &[count as u64],
                    )
                    .map_err(|e| {
                        classify_probe_tensor_error("buffer allocation", payload_bytes, e)
                    })?;
                    tensors.push(t);
                }

                let mut dst_bufs: Vec<Vec<u8>> = vec![vec![0u8; payload_bytes]; charges.len()];
                let mut iter_secs = Vec::with_capacity(TIMED_ITERS);

                for iter in 0..=TIMED_ITERS {
                    let start = std::time::Instant::now();
                    let mut partials: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
                    for t in &tensors {
                        let bytes = t.read_to_host().map_err(|e| {
                            classify_probe_tensor_error("D2H transfer", payload_bytes, e)
                        })?;
                        partials.push(bytes);
                    }
                    let partial_refs: Vec<&[u8]> = partials.iter().map(|b| b.as_slice()).collect();
                    let mut dst_refs: Vec<&mut [u8]> =
                        dst_bufs.iter_mut().map(|b| b.as_mut_slice()).collect();
                    self.collectives
                        .all_reduce_host_slices_with_mode(
                            CollectiveDType::F32,
                            count,
                            &partial_refs,
                            &mut dst_refs,
                            ReduceWriteMode::OverwriteDst,
                        )
                        .map_err(|e| classify_probe_collective_error(payload_bytes, e))?;
                    for (t, dst) in tensors.iter_mut().zip(&dst_bufs) {
                        t.write_from_host(dst).map_err(|e| {
                            classify_probe_tensor_error("H2D transfer", payload_bytes, e)
                        })?;
                    }
                    if iter > 0 {
                        iter_secs.push(start.elapsed().as_secs_f64());
                    }
                }
                iter_secs.sort_by(|a, b| a.total_cmp(b));
                Ok(iter_secs[iter_secs.len() / 2])
            })?;
        Ok(measured.map(|curve| ResolvedGroupLinkCurve {
            curve,
            source: LinkCalibrationSource::MeasuredGroup,
            shared_contention_domains: Vec::new(),
        }))
    }
}

fn peer_interconnect_over_paths(
    paths: impl Iterator<
        Item = (
            seismic_topology::StoreId,
            seismic_topology::StoreId,
            seismic_topology::ExecutorId,
            Option<seismic_topology::InterconnectKind>,
        ),
    >,
    selected_ids: &[seismic_topology::ExecutorId],
    selected_stores: &[seismic_topology::StoreId],
) -> seismic_topology::InterconnectKind {
    let mut interconnect = seismic_topology::InterconnectKind::HostStaged;
    for (from, to, by, kind) in paths {
        if from != to
            && selected_stores.contains(&from)
            && selected_stores.contains(&to)
            && selected_ids.contains(&by)
        {
            if let Some(kind) = kind {
                interconnect = match (interconnect, kind) {
                    (seismic_topology::InterconnectKind::NvLink, _)
                    | (_, seismic_topology::InterconnectKind::NvLink) => {
                        seismic_topology::InterconnectKind::NvLink
                    }
                    (seismic_topology::InterconnectKind::PcieP2p, _)
                    | (_, seismic_topology::InterconnectKind::PcieP2p) => {
                        seismic_topology::InterconnectKind::PcieP2p
                    }
                    _ => seismic_topology::InterconnectKind::HostStaged,
                };
            }
        }
    }
    interconnect
}

fn mesh_peer_interconnect_for(
    topology: &seismic_topology::DeviceTopology,
    selected_ids: &[seismic_topology::ExecutorId],
    selected_stores: &[seismic_topology::StoreId],
) -> seismic_topology::InterconnectKind {
    peer_interconnect_over_paths(
        topology
            .transfer_paths()
            .iter()
            .map(|p| (p.from(), p.to(), p.by(), p.interconnect())),
        selected_ids,
        selected_stores,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mesh_peer_interconnect_checks_both_endpoints_and_executor() {
        use seismic_topology::{
            fixtures, BackendName, InterconnectKind, PhysicalIdentity, StoreKind,
        };

        let uuid0 = fixtures::rtx3090_uuid();
        let mut uuid1 = uuid0;
        uuid1[15] ^= 0x01;
        let mut uuid2 = uuid0;
        uuid2[15] ^= 0x02;

        let mut reports = fixtures::rtx3090_host();
        reports.cuda.push(fixtures::rtx3090_cuda(uuid0));
        reports.cuda.push(fixtures::rtx3090_cuda(uuid1));
        reports.cuda.push(fixtures::rtx3090_cuda(uuid2));
        let topo = fixtures::topology(&reports);

        let resolve_pair = |uuid: [u8; 16]| {
            let ex = topo
                .executors()
                .iter()
                .find(|e| {
                    e.backend() == BackendName::Cuda
                        && topo.physical_device(e.physical()).map(|p| p.identity())
                            == Some(&PhysicalIdentity::Uuid(uuid))
                })
                .unwrap();
            let store = topo
                .stores()
                .iter()
                .find(|s| matches!(s.kind(), StoreKind::DeviceMemory(p) if *p == ex.physical()))
                .unwrap();
            (ex.id(), store.id())
        };
        let (e0, s0) = resolve_pair(uuid0);
        let (e1, s1) = resolve_pair(uuid1);
        let (e2, s2) = resolve_pair(uuid2);

        // Real multi-GPU topology without peer links defaults to HostStaged.
        assert_eq!(
            mesh_peer_interconnect_for(&topo, &[e1, e2], &[s1, s2]),
            InterconnectKind::HostStaged
        );

        let paths = [
            (s0, s1, e0, Some(InterconnectKind::NvLink)),
            (s1, s0, e1, Some(InterconnectKind::NvLink)),
            (s0, s2, e0, Some(InterconnectKind::PcieP2p)),
            (s2, s0, e2, Some(InterconnectKind::PcieP2p)),
            (s1, s2, e1, Some(InterconnectKind::HostStaged)),
            (s2, s1, e2, Some(InterconnectKind::HostStaged)),
        ];

        // Selecting [gpu1, gpu2] has only HostStaged paths between s1 and s2;
        // s1 <-> s0 (NvLink) and s2 <-> s0 (PcieP2p) must NOT leak via one-sided endpoint matching.
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e1, e2], &[s1, s2]),
            InterconnectKind::HostStaged
        );
        // Selecting [s0, s2] without e0 or e2 in `selected_ids` must also ignore s0<->s2 PcieP2p.
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e1], &[s0, s2]),
            InterconnectKind::HostStaged
        );
        // Self-path (from == to) must be ignored even with NvLink.
        assert_eq!(
            peer_interconnect_over_paths(
                [(s0, s0, e0, Some(InterconnectKind::NvLink))].into_iter(),
                &[e0],
                &[s0],
            ),
            InterconnectKind::HostStaged
        );
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e0, e2], &[s0, s2]),
            InterconnectKind::PcieP2p
        );
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e0, e1], &[s0, s1]),
            InterconnectKind::NvLink
        );
    }

    #[test]
    fn host_staged_probe_distinguishes_failed_or_unsupported_transfers_from_valid_measurements() {
        // 1. Transfer/D2H/reduce/H2D errors propagate rather than fabricating 15 us / 8 GB/s.
        let err = measure_host_staged_samples_with(2, PROBE_BYTES, |bytes| {
            Err(HostStagedProbeError::Failed(format!(
                "D2H transfer failed at {bytes}"
            )))
        })
        .expect_err("failed HostStaged probe transfer must return Err");
        assert!(
            err.to_string().contains("D2H transfer failed"),
            "unexpected error: {err}"
        );

        // 2. Unsupported transfer marks the pair unsupported (`Ok(None)`), never fabricating a curve.
        let unsupported = measure_host_staged_samples_with(2, PROBE_BYTES, |_| {
            Err(HostStagedProbeError::Unsupported)
        })
        .expect("unsupported HostStaged probe must succeed with None");
        assert!(
            unsupported.is_none(),
            "unsupported transfer must not fabricate a LinkCurve"
        );

        // 3. Underdetermined / failed fit (< 2 samples) errors instead of fabricating 15 us / 8 GB/s.
        let fit_err = measure_host_staged_samples_with(2, &[8 * 1024], |_| Ok(1e-4)).expect_err(
            "underdetermined HostStaged samples must fail fit instead of fabricating fallback",
        );
        assert!(
            fit_err.to_string().contains("fit host-staged link curve"),
            "unexpected fit error: {fit_err}"
        );

        // 4. Valid timing measurements fit a real curve reflecting measured bandwidth/latency.
        let lat = 50e-6;
        let bw = 2.0e9;
        let curve =
            measure_host_staged_samples_with(2, PROBE_BYTES, |bytes| Ok(lat + (bytes as f64) / bw))
                .unwrap()
                .expect("valid probe timings must produce a fitted LinkCurve");
        assert!(
            (curve.decode_regime.latency_seconds - lat).abs() < 1e-6,
            "expected fitted decode latency ~{lat}, got {}",
            curve.decode_regime.latency_seconds
        );
        assert!(
            (curve.prefill_regime.bandwidth_bytes_per_sec - bw).abs() / bw < 1e-3,
            "expected fitted prefill bandwidth ~{bw}, got {}",
            curve.prefill_regime.bandwidth_bytes_per_sec
        );
    }
}

/// CUDA sample store scoped to the caller's build. A memory-only store
/// retains repeated samples across candidate groups in a single search.
pub struct LinkCache(Box<dyn RecordStore<seismic_collectives::LinkRecordKey>>);

impl LinkCache {
    pub fn new(directory: Option<&std::path::Path>, build: &str) -> Self {
        match directory {
            Some(root) => Self(Box::new(JsonFileStore::scoped_unobtainable(
                &root.join("mesh_links_v2"),
                build,
            ))),
            None => Self(Box::new(HeldStore::default())),
        }
    }
}

/// Physical endpoint membership and the copy executor must all agree.
/// Missing or partial topology information cannot authorize a peer path.
pub fn topology_interconnect(
    topology: &DeviceTopology,
    executors: &[ExecutorId],
) -> Option<InterconnectKind> {
    if executors.len() < 2 {
        return None;
    }
    let stores = executors
        .iter()
        .filter_map(|&id| {
            let executor = topology.executor(id)?;
            let path = executor
                .paths(seismic_topology::Contract::DeviceOnly)
                .first()?;
            Some(topology.access_path(*path)?.store())
        })
        .collect::<Vec<_>>();
    Some(mesh_peer_interconnect_for(topology, executors, &stores))
}

use crate::artifacts::{ArtifactKey, ArtifactStore, ProgramStore};

fn curve_key(ordered: &[Identity], kind: InterconnectKind) -> ArtifactKey {
    let encoded = postcard::to_allocvec(&(ordered, kind)).expect("fixed link identity format");
    ArtifactKey::of(&[
        crate::probes::NAMESPACE.as_bytes(),
        b"ordered_link_curve_v5",
        &encoded,
    ])
}

/// Preview evidence never conveys the right to execute on an opened group.
pub fn stored_link_curve(
    store: &dyn ArtifactStore,
    ordered: &[Identity],
    kind: InterconnectKind,
) -> Option<LinkCurve> {
    let bytes = store.get(crate::probes::NAMESPACE, &curve_key(ordered, kind))?;
    let curve: LinkCurve = postcard::from_bytes(&bytes).ok()?;
    curve.is_valid().then_some(curve)
}

pub fn store_link_curve(
    store: &dyn ArtifactStore,
    ordered: &[Identity],
    kind: InterconnectKind,
    curve: &LinkCurve,
) {
    if curve.is_valid() {
        let bytes = postcard::to_allocvec(curve).expect("fixed link curve format");
        store.put(crate::probes::NAMESPACE, &curve_key(ordered, kind), &bytes);
    }
}

impl<D: GroupDevice> DeviceGroup<D> {
    /// A placement carries its opening through loading, including the exact
    /// protocol selected for every decoder sum.
    pub fn calibration(&self) -> Option<&ResolvedGroupLinkCurve> {
        self.target.as_ref().map(|target| target.calibration())
    }

    /// Probe the all-rank exchange without incurring unrelated directed probes.
    pub fn measure_group_links(self, cache: &LinkCache) -> Result<(Self, PairwiseLinks), String> {
        self.probe_links(cache, false)
    }

    /// Also retain each measured CUDA direction and its authorized route.
    /// A staged group contributes only its own measured reduction.
    pub fn measure_directed_links(
        self,
        cache: &LinkCache,
    ) -> Result<(Self, PairwiseLinks), String> {
        self.probe_links(cache, true)
    }

    fn probe_links(
        mut self,
        cache: &LinkCache,
        directed: bool,
    ) -> Result<(Self, PairwiseLinks), String> {
        if self.is_single() {
            return Ok((self, PairwiseLinks::empty()));
        }
        if let Some(reason) = &self.unfenced {
            return Err(reason.clone());
        }
        let ids = self
            .rank_identities()
            .map_err(|rank| format!("rank {rank} has no physical identity"))?;
        let executors = self
            .devices()
            .iter()
            .map(|dev| dev.inner().info().id())
            .collect::<Vec<_>>();
        let topology = self.primary().inner().topology();
        let kind = topology_interconnect(topology, &executors).expect("multiple ranks");
        let links = if self.is_host_staged() {
            let grants = self
                .devices()
                .iter()
                .map(|dev| Charges::tally(dev.inner()))
                .collect::<Vec<_>>();
            let mut links = PairwiseLinks::empty();
            if let Some(sample) = self.host_probe(&grants, |grant| grant)? {
                links.insert_group(ids.clone(), sample.curve);
            }
            links
        } else {
            let CollectiveGroup::Cuda(cuda) = self.collectives else {
                unreachable!("a multi-rank group has staged or CUDA endpoints");
            };
            let options = MeasureLinksOptions {
                measure_directed_pairs: directed,
                ..MeasureLinksOptions::default()
            };
            let (cuda, links) = seismic_collectives::links::measure_opened_links(
                cuda,
                ids.clone(),
                kind,
                cache.0.as_ref(),
                &options,
            )
            .map_err(|error| format!("measure mesh links: {error}"))?;
            self.collectives = CollectiveGroup::Cuda(cuda);
            links
        };
        if let Some(curve) = links.group(&ids) {
            // Two CPU ranks may share a physical identity. Their live endpoint
            // order is known here even when a persisted identity map is ambiguous.
            let bound = if self.is_host_staged()
                && ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id))
            {
                super::GroupLinkCurveBound::Calibrated(ResolvedGroupLinkCurve {
                    curve: curve.clone(),
                    source: LinkCalibrationSource::MeasuredGroup,
                    shared_contention_domains: Vec::new(),
                })
            } else {
                let bound = links.resolve_group_link_curve_bound(&ids);
                store_link_curve(&*ProgramStore::user(), &ids, kind, curve);
                bound
            };
            self.active_target(&bound)?;
        }
        Ok((self, links))
    }
}
