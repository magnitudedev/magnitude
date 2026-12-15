//! Unified `P >= 1` [`DeviceGroup`].
//!
//! - When `P == 1`, [`DeviceGroup`] holds its single [`Device`] inline with
//!   [`CollectiveGroup::Local`] (zero pinned buffers, zero waits, zero
//!   AllReduce graph nodes).
//! - When `P > 1`, [`DeviceGroup`] owns `P` opened [`Device`] handles in
//!   deterministic rank order `0..P-1` plus their [`CollectiveGroup`].

#[cfg(test)]
mod endpoint_tests;
mod measurement;
mod rendezvous;
mod whole_step;
pub use measurement::{store_link_curve, stored_link_curve, topology_interconnect, LinkCache};
#[cfg(feature = "fixtures")]
mod fixtures;
#[cfg(feature = "fixtures")]
pub mod synthetic;

use crate::api::device::DeviceInner;
use crate::memory::Charges;
use seismic_topology::BackendName;
use seismic_cuda::peer::PeerEntries;
type Tensor = Arc<TensorInner>;
type Device = Arc<DeviceInner>;

/// Retain the caller's original handles in rank order. Only this projection
/// enters the runtime, so no second array or duplicated device ownership is needed.
pub trait GroupDevice {
    type Grant;
    fn inner(&self) -> &Arc<DeviceInner>;
    fn charges(grant: &Self::Grant) -> &Charges;
}

fn peer_entries(device: &DeviceInner) -> PeerEntries {
    PeerEntries {
        device: device.memory.own_entry(seismic_topology::Contract::DeviceOnly),
        host: device.memory.host_store().own(),
    }
}

pub use seismic_collectives::{
    CollectiveDType, CollectiveError, CollectiveWirePrecision, ReduceRounding, ReduceWriteMode,
};
use seismic_collectives::{
    CollectiveGroup, CollectivePrecisionPolicy, CudaCollectiveConfig, CudaHostStagedEndpoint,
    DirectedCollectiveSlicesRequest, HostStagedConfig, HostStagedEndpoint,
    HostStagedParticipantInfo,
};
use seismic_lang::program::{CollectiveOp, MemoryScope, RankId, ReduceOp};
pub use seismic_measure::links::{
    CudaExchange, GroupLinkCurveBound, GroupLinkResolveError, LinkCalibrationSource, LinkCurve,
    LinkTransportKind, PairwiseLinks, ResolvedGroupLinkCurve, TransportCurve,
};
pub use seismic_schedule::planning::collective::{CollectiveImplementation, CollectiveRealization};

use crate::api::tensor::TensorInner;
use crate::execution::step_graph::{
    CollectiveEffectCompletion, CollectiveEffectDispatcher, CollectiveEffectSpec,
    DirectedCollectiveBinding, DirectedRankEndpoint, ReservedCollective,
};
use crate::execution::{
    CompiledStepPlan, RevalidatedStepRun, StepCancellationToken, StepCompletion,
    StepExecutionReceipt, StepGraphError, StepNodeAction, StepNodeId,
};
use seismic_schedule::planning::collective::{
    CollectiveBackend, CollectiveTarget as OpenedTarget, CollectiveTransport,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;

/// Backend-agnostic [`HostStagedEndpoint`] backed by a [`DeviceInner`] and
/// [`TensorInner`] host transfers (`read_to_host` / `write_from_host`).
///
/// Supports Vulkan, Metal, CPU, and mixed-vendor (`CUDA + Vulkan`, `Metal + CPU`)
/// participants over the shared host staging ring.
struct DeviceHostStagedEndpoint {
    info: HostStagedParticipantInfo,
    tensors: BTreeMap<u64, Tensor>,
}

impl DeviceHostStagedEndpoint {
    /// Construct a host-staged endpoint for `device` at logical rank `rank`.
    pub fn new(rank: usize, device: Device) -> Self {
        let exec = device.info();
        let backend = exec.backend();
        let device_id = match backend {
            BackendName::Cuda => match device.cuda_ordinal() {
                Some(ord) => format!("cuda:{ord}"),
                None => format!("cuda:{:?}", exec.id()),
            },
            BackendName::Vulkan => format!("vulkan:{:?}", exec.id()),
            BackendName::Metal => format!("metal:{:?}", exec.id()),
            BackendName::Cpu => format!("cpu:rank{rank}"),
        };
        Self {
            info: HostStagedParticipantInfo::for_backend(backend, device_id),
            tensors: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    fn register_tensor(&mut self, tensor: Tensor) -> u64 {
        let address = tensor.device_address();
        let handle = if address != 0 && !self.tensors.contains_key(&address) {
            address
        } else {
            (1..)
                .find(|h| !self.tensors.contains_key(h))
                .expect("available tensor handle")
        };
        self.tensors.insert(handle, tensor);
        handle
    }

    fn registered(&self, handle: u64) -> Result<&TensorInner, CollectiveError> {
        self.tensors.get(&handle).map(AsRef::as_ref).ok_or_else(|| {
            CollectiveError::Backend(format!(
                "endpoint {} has no registered tensor for handle {handle:#x}",
                self.info.device_id
            ))
        })
    }
}

impl HostStagedEndpoint for DeviceHostStagedEndpoint {
    fn info(&self) -> &HostStagedParticipantInfo {
        &self.info
    }

    fn gather_to_host(
        &mut self,
        _slot: usize,
        _sub: usize,
        _epoch: u32,
        device_buffer: u64,
        host_dst: &mut [u8],
    ) -> Result<(), CollectiveError> {
        if host_dst.is_empty() {
            return Ok(());
        }
        let tensor = self.registered(device_buffer)?;
        let bytes = tensor.read_to_host().map_err(|e| {
            CollectiveError::Backend(format!(
                "endpoint {} gather read_to_host failed: {e}",
                self.info.device_id
            ))
        })?;
        if bytes.len() < host_dst.len() {
            return Err(CollectiveError::InvalidShape(format!(
                "endpoint {} tensor byte length {} < gather payload {}",
                self.info.device_id,
                bytes.len(),
                host_dst.len()
            )));
        }
        host_dst.copy_from_slice(&bytes[..host_dst.len()]);
        Ok(())
    }

    fn scatter_from_host(
        &mut self,
        _slot: usize,
        _sub: usize,
        _epoch: u32,
        host_src: &[u8],
        device_buffer: u64,
    ) -> Result<(), CollectiveError> {
        if host_src.is_empty() {
            return Ok(());
        }
        let tensor = self.registered(device_buffer)?;
        let tensor_bytes = usize::try_from(tensor.byte_len()).map_err(|_| {
            CollectiveError::InvalidShape("tensor byte length exceeds usize".into())
        })?;
        if tensor_bytes < host_src.len() {
            return Err(CollectiveError::InvalidShape(format!(
                "endpoint {} tensor byte length {tensor_bytes} < scatter payload {}",
                self.info.device_id,
                host_src.len()
            )));
        }
        if tensor_bytes == host_src.len() {
            tensor.write_from_host(host_src).map_err(|e| {
                CollectiveError::Backend(format!(
                    "endpoint {} scatter write_from_host failed: {e}",
                    self.info.device_id
                ))
            })?;
        } else {
            let mut full = tensor.read_to_host().map_err(|e| {
                CollectiveError::Backend(format!(
                    "endpoint {} scatter read-modify-write failed: {e}",
                    self.info.device_id
                ))
            })?;
            full[..host_src.len()].copy_from_slice(host_src);
            tensor.write_from_host(&full).map_err(|e| {
                CollectiveError::Backend(format!(
                    "endpoint {} scatter write_from_host failed: {e}",
                    self.info.device_id
                ))
            })?;
        }
        Ok(())
    }

    fn drain_slot(&mut self, _slot: usize, _epoch: u32) -> Result<(), CollectiveError> {
        // `Tensor::read_to_host` and `Tensor::write_from_host` synchronize
        // device-local completion before returning.
        Ok(())
    }
}

/// Non-empty per-rank container with zero heap indirection for `P == 1`.
enum PerRank<T> {
    Single(T),
    Multi(Vec<T>),
}

impl<T> PerRank<T> {
    fn from_vec(mut items: Vec<T>) -> Result<Self, String> {
        match items.len() {
            0 => Err("DeviceGroup requires at least one device".into()),
            1 => Ok(Self::Single(items.pop().expect("len == 1"))),
            _ => Ok(Self::Multi(items)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multi(items) => items.len(),
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Single(item) => std::slice::from_ref(item),
            Self::Multi(items) => items.as_slice(),
        }
    }

    fn first(&self) -> &T {
        match self {
            Self::Single(item) => item,
            Self::Multi(items) => &items[0],
        }
    }
}

/// A calibrated opening. Only a live group can issue its selected routes.
#[derive(Clone, Debug, PartialEq)]
pub struct CollectiveTarget(OpenedTarget);

/// A cohort of selected routes for distinct nodes in a single opening.
#[derive(Clone, Debug)]
pub struct ExchangeProjection(BTreeMap<usize, CollectiveRealization>);

impl ExchangeProjection {
    pub fn exchanges(&self) -> &BTreeMap<usize, CollectiveRealization> {
        &self.0
    }
}

impl CollectiveTarget {
    pub fn owns(&self, route: &CollectiveRealization) -> bool {
        self.0.same_opening(route.target())
    }

    pub fn project<'a>(
        &self,
        routes: impl IntoIterator<Item = (usize, &'a CollectiveRealization)>,
    ) -> Result<ExchangeProjection, String> {
        let mut nodes = BTreeMap::new();
        for (node, route) in routes {
            if !self.owns(route) {
                return Err(format!("node {node} belongs to another collective opening"));
            }
            if nodes.insert(node, route.clone()).is_some() {
                return Err(format!("duplicate exchange node {node}"));
            }
        }
        Ok(ExchangeProjection(nodes))
    }

    pub fn same_opening(&self, other: &Self) -> bool {
        self.0.same_opening(&other.0)
    }

    pub fn select_allreduce_sum(
        &self,
        bytes: u64,
        exact: bool,
        semantic_id: [u8; 32],
        reserve: impl FnMut(&CollectiveRealization) -> Result<(), String>,
    ) -> Result<CollectiveRealization, String> {
        self.0
            .allreduce_sum(bytes, exact)?
            .select_for_group(semantic_id, reserve)
    }
}

/// Unified `P >= 1` device group pairing opened [`Device`] handles with their
/// [`CollectiveGroup`].
pub struct DeviceGroup<D: GroupDevice> {
    devices: PerRank<D>,
    collectives: CollectiveGroup,
    target: Option<OpenedTarget>,
    /// A failed rank drain invalidates the whole communicator, including
    /// devices which did not report their own local submission failure.
    unfenced: Option<String>,
}

impl<D: GroupDevice> DeviceGroup<D> {
    /// Construct the zero-overhead `P == 1` device group with
    /// `CollectiveGroup::Local` (0 pinned buffers, 0 waits, 0 AllReduce nodes).
    pub fn single(device: D) -> Self {
        Self {
            devices: PerRank::Single(device),
            collectives: CollectiveGroup::local(),
            unfenced: None,
            target: None,
        }
    }

    /// Construct a `P >= 1` device group with an explicit [`CollectiveGroup`].
    ///
    /// When `devices.len() == 1`, delegates to [`Self::single`] so `P == 1`
    /// never allocates collective buffers.
    fn new(devices: Vec<D>, collectives: CollectiveGroup) -> Result<Self, String> {
        if devices.is_empty() {
            return Err("DeviceGroup requires at least one device".into());
        }
        if devices.len() == 1 {
            if !collectives.is_local() {
                return Err("P == 1 DeviceGroup must use CollectiveGroup::Local".into());
            }
            return Ok(Self::single(devices.into_iter().next().expect("len == 1")));
        }
        Self::check_members(&devices, &collectives)?;
        let devices = PerRank::from_vec(devices)?;
        Ok(Self {
            devices,
            collectives,
            unfenced: None,
            target: None,
        })
    }

    /// Construct a `P >= 1` CUDA device group using `ordinals` in deterministic
    /// rank order `0..P-1`.
    fn cuda(devices: Vec<D>, config: CudaCollectiveConfig) -> Result<Self, CollectiveError> {
        if devices.len() <= 1 {
            let device = devices
                .into_iter()
                .next()
                .ok_or(CollectiveError::RankCountMismatch {
                    expected: 1,
                    actual: 0,
                })?;
            return Ok(Self::single(device));
        }
        if config.ordinals.len() != devices.len() {
            return Err(CollectiveError::RankCountMismatch {
                expected: devices.len(),
                actual: config.ordinals.len(),
            });
        }
        let entries = devices.iter().map(|device| peer_entries(device.inner())).collect();
        let collectives = CollectiveGroup::cuda(config, entries)?;
        Self::new(devices, collectives).map_err(|_| CollectiveError::GraphMismatch)
    }

    /// Single-owner constructor for any `P >= 1` device list across all backends:
    /// - `P == 1`: zero-overhead [`Self::single`] (`CollectiveGroup::Local`,
    ///   0 host threads).
    /// - All `BackendName::Cuda`: [`CollectiveGroup::cuda`] preserving all
    ///   CUDA `DirectP2p` / `DirectGraph` / pipelined-prefill fast paths.
    /// - Any Vulkan, Metal, CPU, or mixed-vendor (`CUDA + Vulkan`, etc.) group:
    ///   [`CollectiveGroup::host_staged_cross_backend`] using
    ///   [`CudaHostStagedEndpoint`] for CUDA ranks and
    ///   [`DeviceHostStagedEndpoint`] for non-CUDA ranks.
    pub fn from_devices(devices: Vec<D>) -> Result<Self, CollectiveError> {
        if devices.is_empty() {
            return Err(CollectiveError::RankCountMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if devices.len() == 1 {
            return Ok(Self::single(devices.into_iter().next().expect("len == 1")));
        }
        if devices.iter().any(|device| device.inner().qualification.is_some()) {
            return Err(CollectiveError::InvalidParticipant(
                "private openings are scoped to one rank".into(),
            ));
        }
        if devices
            .iter()
            .all(|dev| dev.inner().info().backend() == BackendName::Cuda)
        {
            let mut ordinals = Vec::with_capacity(devices.len());
            for (rank, dev) in devices.iter().enumerate() {
                let ordinal = dev.inner().cuda_ordinal().ok_or_else(|| {
                    CollectiveError::InvalidParticipant(format!(
                        "CUDA rank {rank} is missing a CUDA device ordinal"
                    ))
                })?;
                ordinals.push(ordinal);
            }
            return Self::cuda(devices, CudaCollectiveConfig::new(ordinals));
        }

        let config = HostStagedConfig::new();
        let mut endpoints: Vec<Box<dyn HostStagedEndpoint>> = Vec::with_capacity(devices.len());
        for (rank, dev) in devices.iter().enumerate() {
            if let Some(ordinal) = dev.inner().cuda_ordinal() {
                endpoints.push(Box::new(CudaHostStagedEndpoint::new(
                    ordinal,
                    config.ring_slots,
                    peer_entries(dev.inner()),
                )?));
            } else {
                endpoints.push(Box::new(DeviceHostStagedEndpoint::new(
                    rank,
                    dev.inner().clone(),
                )));
            }
        }
        let collectives = CollectiveGroup::host_staged_cross_backend(config, endpoints)?;
        Self::new(devices, collectives).map_err(CollectiveError::Backend)
    }

    /// Number of participating ranks (`P >= 1`).
    pub fn rank_count(&self) -> usize {
        self.devices.len()
    }

    /// True iff `P == 1`.
    pub fn is_single(&self) -> bool {
        self.devices.len() == 1
    }

    /// Rank 0's [`Device`].
    pub fn primary(&self) -> &D {
        self.devices.first()
    }

    /// All devices in rank order `0..P-1`.
    pub fn devices(&self) -> &[D] {
        self.devices.as_slice()
    }

    /// Rank `rank`'s [`Device`], or `None` if out of range.
    pub fn device(&self, rank: usize) -> Option<&D> {
        self.devices.as_slice().get(rank)
    }

    /// Ordered topology [`seismic_topology::Identity`] for every rank `0..P-1` in this
    /// group, in deterministic rank order. Returns `Err(rank)` if rank `rank`
    /// has no executor identity in its topology.
    pub fn rank_identities(&self) -> Result<Vec<seismic_topology::Identity>, usize> {
        self.devices()
            .iter()
            .enumerate()
            .map(|(rank, dev)| {
                dev.inner()
                    .topology()
                    .executor_identity(dev.inner().info().id())
                    .ok_or(rank)
            })
            .collect()
    }

    pub fn is_host_staged(&self) -> bool {
        self.collectives.as_host_staged().is_some()
    }

    pub fn is_mixed_backend(&self) -> bool {
        let first = self.primary().inner().info().backend();
        self.devices()
            .iter()
            .any(|d| d.inner().info().backend() != first)
    }

    pub fn wire_precision(&self) -> CollectiveWirePrecision {
        self.collectives.wire_precision()
    }

    pub fn set_wire_precision(&mut self, precision: CollectiveWirePrecision) {
        if self.wire_precision() != precision {
            self.target = None;
            self.collectives.set_wire_precision(precision);
        }
    }

    pub fn supports_pipelined_prefill(&self) -> bool {
        self.collectives.supports_pipelined_prefill()
    }

    pub fn is_pipelined_prefill_quarantined(&self) -> bool {
        self.collectives.is_pipelined_prefill_quarantined()
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn inject_fail_next_control_upload(&mut self, rank: usize, write_idx: usize) {
        self.collectives
            .inject_fail_next_control_upload(rank, write_idx);
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn inject_fail_next_control_drain(&mut self) {
        self.collectives.inject_fail_next_control_drain();
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn drained_control_upload_count(&self) -> u64 {
        self.collectives.drained_control_upload_count()
    }

    pub fn is_unfenced(&self) -> bool {
        self.unfenced.is_some()
    }

    fn check_links(&self, bound: &GroupLinkCurveBound) -> Result<(), String> {
        if let Some(reason) = &self.unfenced {
            return Err(reason.clone());
        }
        if self.is_single() {
            return Ok(());
        }
        let link = bound
            .require_calibrated()
            .map_err(|e| format!("collective link curve not calibrated: {e}"))?
            .ok_or("collective link curve not calibrated for multi-rank execution")?;
        if (link.curve.max_world_size as usize) < self.rank_count() {
            return Err(format!(
                "link curve covers {} of {} ranks",
                link.curve.max_world_size,
                self.rank_count()
            ));
        }
        Ok(())
    }

    fn check_members(devices: &[D], collectives: &CollectiveGroup) -> Result<(), String> {
        if collectives.rank_count() != devices.len() {
            return Err(format!(
                "CollectiveGroup rank count ({}) disagrees with DeviceGroup device count ({})",
                collectives.rank_count(),
                devices.len()
            ));
        }
        if let Some(cuda) = collectives.as_cuda() {
            for (rank, device) in devices.iter().enumerate() {
                if device.inner().cuda_ordinal() != Some(cuda.context(rank).ordinal()) {
                    return Err(format!(
                        "rank {rank} CUDA stream belongs to a different device"
                    ));
                }
            }
        }
        Ok(())
    }

    fn opened_backend(&self) -> Result<CollectiveBackend, String> {
        use seismic_collectives::CollectiveTransport as Active;
        if let Some(cuda) = self.collectives.as_cuda() {
            let transport = match cuda.transport() {
                Active::DirectP2p { .. } => CollectiveTransport::DirectP2p,
                Active::HostStaged { .. } => CollectiveTransport::HostStaged,
            };
            Ok(CollectiveBackend::Cuda {
                transport,
                staged_capacity: cuda.staged_capacity() as u64,
                lossy_wire: cuda.wire_precision() == CollectiveWirePrecision::LossyBf16,
            })
        } else if self.collectives.as_host_staged().is_some() {
            Ok(CollectiveBackend::Host)
        } else {
            Err("multi-rank collective has no opened implementation".into())
        }
    }

    fn decoder_target(&self, bound: &GroupLinkCurveBound) -> Result<OpenedTarget, String> {
        self.check_links(bound)?;
        let GroupLinkCurveBound::Calibrated(calibration) = bound else {
            return Err("decoder sums require a calibrated group".into());
        };
        self.open_target(calibration)
    }

    /// Project the unconstrained prices. Admission must reserve the winning
    /// pair before any rank may use this communicator.
    pub fn bind_decoder_sums(
        &mut self,
        bound: &GroupLinkCurveBound,
        payloads: [u64; 2],
        exact: bool,
    ) -> Result<[f64; 2], String> {
        let (target, seconds) = self.decoder_target(bound)?
            .with_decoder_sums(payloads, exact, Ok)?;
        self.target = Some(target);
        Ok(seconds)
    }

    /// Price a fresh communicator by actually backing its selected routes.
    /// Refusals are local to this opening and never reused as capacity limits.
    pub fn admit_decoder_sums(
        &mut self,
        bound: &GroupLinkCurveBound,
        payloads: [u64; 2],
        exact: bool,
    ) -> Result<[f64; 2], String> {
        let (target, seconds) = self.decoder_target(bound)?
            .with_decoder_sums(payloads, exact, |bytes| {
                self.reserve_decoder_bulk(bytes).inspect_err(|reason| {
                    tracing::warn!(bytes, %reason, "decoder backing refused on this opening");
                })
            })?;
        self.target = Some(target);
        Ok(seconds)
    }

    /// Back only the winning projection. On failure discard this opening.
    pub fn reserve_decoder_sums(&mut self) -> Result<(), (u64, String)> {
        let target = self.target.as_ref().expect("decoder sums bound before admission");
        let Some(bytes) = target.decoder_bulk_payload() else {
            return Ok(());
        };
        self.reserve_decoder_bulk(bytes).map(drop).map_err(|reason| (bytes, reason))
    }

    fn reserve_decoder_bulk(&mut self, bytes: u64) -> Result<u64, String> {
        let cuda = self.collectives.as_cuda_mut().expect("CUDA bulk on CUDA opening");
        let size = usize::try_from(bytes).map_err(|_| "decoder payload exceeds usize")?;
        cuda.reserve_opening_bulk(size).map(|capacity| capacity as u64).map_err(|err| err.to_string())
    }

    fn open_target(
        &self,
        calibration: &seismic_measure::links::ResolvedGroupLinkCurve,
    ) -> Result<OpenedTarget, String> {
        Self::check_members(self.devices(), &self.collectives)?;
        let ids = self
            .rank_identities()
            .map_err(|rank| format!("rank {rank} has no physical identity"))?;
        OpenedTarget::new(ids, self.opened_backend()?, calibration.clone())
    }

    /// Freeze rank order, selected device transport and calibration together.
    /// Reusing an identical bound preserves live compiled rank plans.
    pub fn collective_target(
        &mut self,
        bound: &GroupLinkCurveBound,
    ) -> Result<CollectiveTarget, String> {
        self.active_target(bound).map(CollectiveTarget)
    }

    fn active_target(&mut self, bound: &GroupLinkCurveBound) -> Result<OpenedTarget, String> {
        self.check_links(bound)?;
        let GroupLinkCurveBound::Calibrated(calibration) = bound else {
            return Err("multi-rank collective requires calibration".into());
        };
        let backend = self.opened_backend()?;
        if let Some(target) = &self.target {
            if target.calibration() == calibration && target.backend() == backend {
                return Ok(target.clone());
            }
        }
        let target = self.open_target(calibration)?;
        self.target = Some(target.clone());
        Ok(target)
    }

    /// Admit stream backing before starting a rank. The group is exclusively
    /// held through issue, so slot offsets refer to this exact sequence.
    pub fn reserve_exchange(
        &mut self,
        route: &CollectiveRealization,
        offset: usize,
    ) -> Result<(), String> {
        if let Some(reason) = &self.unfenced {
            return Err(reason.clone());
        }
        if !self
            .target
            .as_ref()
            .is_some_and(|t| t.same_opening(route.target()))
        {
            return Err("exchange belongs to a different communicator opening".into());
        }
        if let CollectiveImplementation::CudaAllReduce(exchange) = route.algorithm() {
            let bytes = usize::try_from(route.payload_bytes())
                .map_err(|_| "exchange length overflows usize")?;
            let cuda = self
                .collectives
                .as_cuda_mut()
                .ok_or("missing CUDA communicator")?;
            if let Err(err) = cuda.reserve_stream_exchange(exchange, bytes, offset) {
                if cuda.stream_quarantined() {
                    self.unfenced =
                        Some(format!("CUDA exchange reservation failed to drain: {err}"));
                }
                return Err(err.to_string());
            }
        }
        Ok(())
    }

    /// Split one logical step into rank-local participants and a single
    /// communicator owner. Run the owner on the caller while the ranks execute.
    /// Every rendezvous consumes one write mode in decoder order. A rank can
    /// finish, fail or unwind before its next node: dropping either end closes
    /// the channel and releases every peer waiting at that node.
    pub fn rank_dispatchers(
        &mut self,
        bound: &GroupLinkCurveBound,
        exchanges: Vec<(ReduceWriteMode, CollectiveRealization)>,
    ) -> Result<
        (
            impl FnOnce() -> Result<(), String> + '_,
            Vec<impl CollectiveEffectDispatcher + Send + 'static>,
        ),
        String,
    > {
        let target = self.active_target(bound)?;
        if exchanges
            .iter()
            .any(|(_, route)| !target.same_opening(route.target()))
        {
            return Err("a scheduled exchange belongs to a different communicator".into());
        }
        let n = self.rank_count();
        let ranks: Vec<_> = (0..n).map(|i| RankId(i as u32)).collect();
        let graph = exchanges.iter().any(|(_, route)| route.is_whole_step());
        if graph {
            let first = &exchanges[0].1;
            for (i, (mode, route)) in exchanges.iter().enumerate() {
                route.check_whole_step(first, i, exchanges.len(), mode.ptx_code())?;
            }
            if !self.collectives.supports_whole_step_graph() {
                return Err("communicator cannot capture whole-step graphs".into());
            }
        }
        let (senders, mut incoming) = rendezvous::cohort::<RankArrival>(n);
        let mut enrollment = graph.then(|| rendezvous::cohort(n));
        let (participants, links): (Vec<_>, Vec<_>) = ranks
            .iter()
            .zip(senders)
            .map(|(&rank, ready)| {
                let (release, result) = sync_channel(1);
                (
                    RankDispatcher {
                        enrollment: enrollment.as_mut().map(|(senders, _)| {
                            senders.next().expect("one graph endpoint per rank")
                        }),
                        target: target.clone(),
                        rank,
                        ready,
                        result,
                        world_size: n,
                    },
                    release,
                )
            })
            .unzip();

        let serve = move || {
            if let Some((_, enrollments)) = enrollment {
                drop(links);
                drop(incoming);
                return self.serve_graph(&exchanges, enrollments);
            }
            let mut arrivals = Vec::with_capacity(n);
            for (index, (mode, expected)) in exchanges.into_iter().enumerate() {
                arrivals.clear();
                let round = incoming
                    .gather()
                    .map_err(|rank| format!("rank {rank} left before collective {index}"))?;
                for (rank, next) in round.enumerate() {
                    if next.contract.realization != expected
                        || arrivals
                            .first()
                            .is_some_and(|first: &RankArrival| first.contract != next.contract)
                    {
                        return Err(format!("rank {rank} disagrees on collective {index}"));
                    }
                    arrivals.push(next);
                }
                let endpoints: Vec<_> = arrivals
                    .iter()
                    .zip(&ranks)
                    .map(|(arrival, &rank)| DirectedRankEndpoint {
                        rank,
                        src: Some(&arrival.src),
                        dst: Some(&arrival.dst),
                    })
                    .collect();
                let RankContract {
                    payload_bytes,
                    memory_scope,
                    exact_floor,
                    precision,
                    dtype,
                    ref realization,
                } = arrivals[0].contract;
                let spec = CollectiveEffectSpec {
                    realization: Some(realization.clone()),
                    node_id: arrivals[0].node_id,
                    op: CollectiveOp::AllReduce(ReduceOp::Sum),
                    ranks: &ranks,
                    payload_bytes,
                    memory_scope,
                    exact_floor,
                    precision,
                    dtype,
                    endpoints: &endpoints,
                };
                let mut staged = self
                    .execute_collective(&spec, mode, payload_bytes)?
                    .map(Vec::into_iter);
                for (rank, release) in links.iter().enumerate() {
                    let bytes = staged
                        .as_mut()
                        .map(|parts| parts.next().expect("one result per rank"));
                    release
                        .send(bytes)
                        .map_err(|_| format!("rank {rank} left during collective {index}"))?;
                }
            }
            Ok(())
        };
        Ok((serve, participants))
    }

    /// Execute a revalidated Seismic [`CompiledStepPlan`] with directed
    /// multi-rank collective bindings dispatched through this [`DeviceGroup`]
    /// as the single-owner [`CollectiveEffectDispatcher`].
    ///
    /// Fails closed before dispatching any work if `P >= 2` and
    /// `link_curve_bound` is uncalibrated.
    pub fn execute_step_with_collectives_async(
        &mut self,
        plan: &mut CompiledStepPlan,
        run: RevalidatedStepRun,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        collective_bindings: HashMap<StepNodeId, DirectedCollectiveBinding<'_>>,
        link_curve_bound: &GroupLinkCurveBound,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepCompletion, StepGraphError> {
        if !self.is_single() {
            self.active_target(link_curve_bound).map_err(|reason| {
                StepGraphError::CollectiveFailed {
                    node: collective_bindings
                        .keys()
                        .copied()
                        .min()
                        .unwrap_or(StepNodeId(0)),
                    reason,
                }
            })?;
        }
        let mut offset = 0;
        for node in plan.graph().nodes() {
            if let crate::execution::step_graph::StepNodeKind::Collective {
                realization: Some(route),
                ..
            } = &node.kind
            {
                self.reserve_exchange(route, offset).map_err(|reason| {
                    if self.is_unfenced() {
                        StepGraphError::Unfenced(reason)
                    } else {
                        StepGraphError::CollectiveFailed {
                            node: node.id,
                            reason,
                        }
                    }
                })?;
                offset += usize::from(matches!(
                    route.algorithm(),
                    CollectiveImplementation::CudaAllReduce(_)
                ));
            }
        }
        plan.execute_revalidated_with_collectives_async(
            run,
            actions,
            collective_bindings,
            Some(self as &mut dyn CollectiveEffectDispatcher),
            cancel,
        )
    }

    /// Synchronous `.wait()` wrapper over
    /// [`Self::execute_step_with_collectives_async`].
    pub fn execute_step_with_collectives(
        &mut self,
        plan: &mut CompiledStepPlan,
        run: RevalidatedStepRun,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        collective_bindings: HashMap<StepNodeId, DirectedCollectiveBinding<'_>>,
        link_curve_bound: &GroupLinkCurveBound,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepExecutionReceipt, StepGraphError> {
        self.execute_step_with_collectives_async(
            plan,
            run,
            actions,
            collective_bindings,
            link_curve_bound,
            cancel,
        )?
        .wait()
    }
}

#[derive(PartialEq)]
struct RankContract {
    realization: CollectiveRealization,
    payload_bytes: u64,
    memory_scope: MemoryScope,
    exact_floor: bool,
    precision: CollectivePrecisionPolicy,
    dtype: CollectiveDType,
}

struct RankArrival {
    node_id: StepNodeId,
    contract: RankContract,
    src: Arc<TensorInner>,
    dst: Arc<TensorInner>,
}

struct RankDispatcher {
    enrollment: Option<rendezvous::Endpoint<whole_step::Enrollment>>,
    target: OpenedTarget,
    rank: RankId,
    world_size: usize,
    ready: rendezvous::Endpoint<RankArrival>,
    result: Receiver<Option<Vec<u8>>>,
}

fn check_target(target: &OpenedTarget, spec: &CollectiveEffectSpec<'_>) -> Result<(), String> {
    let plan = spec
        .realization
        .as_ref()
        .ok_or("missing scheduled collective realization")?;
    if !target.same_opening(plan.target()) {
        return Err("collective was formed for another communicator or calibration".into());
    }
    plan.check(spec.op, spec.ranks, spec.payload_bytes, spec.exact_floor)?;
    let lossy = matches!(
        target.backend(),
        CollectiveBackend::Cuda {
            lossy_wire: true,
            ..
        }
    );
    if lossy != (spec.precision.wire_precision() == CollectiveWirePrecision::LossyBf16) {
        return Err("collective precision differs from its scheduled wire".into());
    }
    Ok(())
}

impl RankDispatcher {
    fn arrive(&self, spec: &CollectiveEffectSpec<'_>) -> Result<RankArrival, String> {
        if spec.op != CollectiveOp::AllReduce(ReduceOp::Sum)
            || spec.ranks.len() != self.world_size
            || !spec
                .ranks
                .iter()
                .enumerate()
                .all(|(i, rank)| rank.0 as usize == i)
        {
            return Err(
                "decoder reduction requires AllReduce(Sum) in communicator rank order".into(),
            );
        }
        let ep = &spec.endpoints[0];
        Ok(RankArrival {
            node_id: spec.node_id,
            contract: RankContract {
                realization: spec.realization.clone().ok_or("unplanned rank reduction")?,
                payload_bytes: spec.payload_bytes,
                memory_scope: spec.memory_scope,
                exact_floor: spec.exact_floor,
                precision: spec.precision,
                dtype: spec.dtype,
            },
            src: ep.src.ok_or("decoder reduction needs a source")?.clone(),
            dst: ep
                .dst
                .ok_or("decoder reduction needs a destination")?
                .clone(),
        })
    }
}

impl CollectiveEffectDispatcher for RankDispatcher {
    fn prepare_rank_graph(
        &mut self,
        specs: &[&CollectiveEffectSpec<'_>],
        capturable: bool,
    ) -> Result<Option<crate::execution::step_graph::RankCollectiveGraph>, String> {
        self.enroll(specs, capturable)
    }


    fn check_opening(&self, spec: &CollectiveEffectSpec<'_>) -> Result<(), String> {
        check_target(&self.target, spec)
    }

    fn local_rank(&self) -> Option<RankId> {
        Some(self.rank)
    }

    fn dispatch_reserved(
        &mut self,
        effect: &ReservedCollective<'_>,
    ) -> Result<CollectiveEffectCompletion, String> {
        let spec = effect.spec();
        if spec.realization.as_ref().is_some_and(CollectiveRealization::is_whole_step) {
            return Err("whole-step barrier cannot issue through stream dispatch".into());
        }
        let arrival = self.arrive(spec)?;
        self.ready
            .send(arrival)
            .map_err(|_| "collective owner closed before arrival")?;
        if let Some(bytes) = self
            .result
            .recv()
            .map_err(|_| "collective owner failed during reduction")?
        {
            effect.write_destination(0, &bytes)?;
        }
        Ok(CollectiveEffectCompletion::completed(spec.node_id))
    }
}

fn read_tensor_prefix(
    tensor: &TensorInner,
    expected_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    let mut bytes = tensor
        .read_to_host()
        .map_err(|e| format!("{label} read_to_host failed: {e}"))?;
    if bytes.len() < expected_bytes {
        return Err(format!(
            "{label} byte length {} < expected {expected_bytes}",
            bytes.len()
        ));
    }
    bytes.truncate(expected_bytes);
    Ok(bytes)
}

impl<D: GroupDevice> CollectiveEffectDispatcher for DeviceGroup<D> {
    fn check_opening(&self, spec: &CollectiveEffectSpec<'_>) -> Result<(), String> {
        if self.is_single() && spec.ranks == [RankId(0)] {
            return Ok(());
        }
        let target = self
            .target
            .as_ref()
            .ok_or("collective communicator is not calibrated")?;
        check_target(target, spec)
    }

    fn dispatch_reserved(
        &mut self,
        effect: &ReservedCollective<'_>,
    ) -> Result<CollectiveEffectCompletion, String> {
        let spec = effect.spec();
        if let Some(staged) =
            self.execute_collective(spec, ReduceWriteMode::OverwriteDst, effect.dst_bytes())?
        {
            let mut bytes = staged.iter();
            for (index, endpoint) in spec.endpoints.iter().enumerate() {
                if endpoint.dst.is_some() {
                    effect.write_destination(
                        index,
                        bytes.next().expect("one result per destination"),
                    )?;
                }
            }
        }
        Ok(CollectiveEffectCompletion::completed(spec.node_id))
    }
}

impl<D: GroupDevice> DeviceGroup<D> {
    /// CUDA writes directly into the reserved views. A host-staged reduction
    /// returns its bytes to each owning rank to write under that same lease.
    fn execute_collective(
        &mut self,
        spec: &CollectiveEffectSpec<'_>,
        write_mode: ReduceWriteMode,
        dst_bytes: u64,
    ) -> Result<Option<Vec<Vec<u8>>>, String> {
        if let Some(reason) = &self.unfenced {
            return Err(reason.clone());
        }
        self.check_opening(spec)?;
        let algorithm = spec
            .realization
            .as_ref()
            .map(CollectiveRealization::algorithm);
        let group_ranks = self.rank_count();
        for ep in spec.endpoints {
            let device = self
                .device(ep.rank.0 as usize)
                .ok_or_else(|| format!("rank {:?} outside group of {group_ranks}", ep.rank))?;
            for tensor in ep.src.into_iter().chain(ep.dst) {
                if !Arc::ptr_eq(tensor.device(), device.inner()) {
                    return Err(format!(
                        "rank {:?} endpoint belongs to a different device",
                        ep.rank
                    ));
                }
            }
        }
        let payload_bytes = usize::try_from(spec.payload_bytes).map_err(|_| {
            format!(
                "collective payload_bytes {} exceeds usize",
                spec.payload_bytes
            )
        })?;
        if payload_bytes == 0 {
            return Ok(None);
        }

        let dtype = spec.dtype;
        let precision = spec.precision;
        let elem_bytes = dtype.element_bytes();

        if let Some(CollectiveImplementation::CudaAllReduce(exchange)) = algorithm {
            if !payload_bytes.is_multiple_of(elem_bytes) {
                return Err("CUDA exchange payload is not element-aligned".into());
            }
            let streams: Option<Vec<*mut std::ffi::c_void>> = self
                .devices()
                .iter()
                .map(|dev| dev.inner().cuda_compute_stream_raw())
                .collect();
            let ptrs: Option<(Vec<u64>, Vec<u64>)> = spec
                .endpoints
                .iter()
                .map(|ep| {
                    let src = ep.src?;
                    let dst = ep.dst?;
                    let sp = src.device_address();
                    let dp = dst.device_address();
                    // An in-place reduction reads and writes the same
                    // element. Offset overlap can race another lane's read.
                    if sp == 0
                        || dp == 0
                        || !sp.is_multiple_of(elem_bytes as u64)
                        || !dp.is_multiple_of(elem_bytes as u64)
                        || (sp != dp && sp.abs_diff(dp) < spec.payload_bytes)
                    {
                        return None;
                    }
                    Some((sp, dp))
                })
                .collect::<Option<Vec<_>>>()
                .map(|pairs| pairs.into_iter().unzip());

            let cuda_streams = streams.ok_or("scheduled CUDA exchange has no compute streams")?;
            let (partial_ptrs, dst_ptrs) = ptrs.ok_or(
                "scheduled CUDA exchange requires valid, aligned, non-overlapping pointers",
            )?;
            let count = payload_bytes / elem_bytes;
            let access = spec.direct_access()?;
            // The rank devices own these streams and the held access
            // permits cover every pointer through ticket completion.
            let issued = unsafe {
                self.collectives
                    .as_cuda_mut()
                    .ok_or("scheduled CUDA exchange unavailable")?
                    .issue_stream_exchange(
                        exchange,
                        dtype,
                        count,
                        &partial_ptrs,
                        &dst_ptrs,
                        &cuda_streams,
                        write_mode,
                    )
            };
            if let Err(e) =
                issued.and_then(|ticket| self.collectives.wait_stream_collective(ticket))
            {
                let error = access.recover_compute(format!("CUDA stream AllReduce failed: {e}"));
                if let StepGraphError::Unfenced(reason) = &error {
                    self.unfenced = Some(reason.clone());
                }
                return Err(format!("{error:?}"));
            }
            return Ok(None);
        }

        if algorithm == Some(CollectiveImplementation::CudaPeerCopy) {
            let cuda = self
                .collectives
                .as_cuda()
                .ok_or("scheduled CUDA peer copy unavailable")?;
            let direct = spec.endpoints.iter().enumerate().all(|(i, ep)| {
                let src = ep.src.map(|t| t.device_address());
                let dst = ep.dst.map(|t| t.device_address());
                match (src, dst) {
                    (Some(0), _) | (_, Some(0)) => false,
                    (Some(sp), Some(dp)) => {
                        sp == dp.saturating_add(i as u64 * spec.payload_bytes)
                            || sp.saturating_add(spec.payload_bytes) <= dp
                            || dp.saturating_add(dst_bytes) <= sp
                    }
                    _ => true,
                }
            });
            if !direct {
                return Err("scheduled peer copy has invalid or overlapping endpoints".into());
            }
            let access = spec.direct_access()?;
            let issued = (|| -> Result<(), String> {
                for dst in spec.endpoints {
                    let Some(target) = dst.dst else { continue };
                    let rank = dst.rank.0 as usize;
                    let context = cuda.context(rank);
                    let stream = cuda.stream(rank);
                    for (slot, src) in spec.endpoints.iter().enumerate() {
                        let Some(source) = src.src else { continue };
                        let from = source.device_address();
                        let to = target.device_address() + slot as u64 * spec.payload_bytes;
                        if src.rank != dst.rank {
                            context
                                .memcpy_peer_async(
                                    to,
                                    context,
                                    from,
                                    cuda.context(src.rank.0 as usize),
                                    payload_bytes,
                                    stream,
                                )
                                .map_err(|e| format!("CUDA {:?} peer copy failed: {e}", spec.op))?;
                        } else if from != to {
                            context
                                .memcpy_dtod_async(to, from, payload_bytes, stream)
                                .map_err(|e| {
                                    format!("CUDA {:?} local copy failed: {e}", spec.op)
                                })?;
                        }
                    }
                }
                Ok(())
            })();
            // Even a failed enqueue can follow successful peer reads.
            // Join every destination before releasing any source.
            let mut failures = Vec::new();
            for ep in spec.endpoints.iter().filter(|ep| ep.dst.is_some()) {
                let rank = ep.rank.0 as usize;
                if let Err(e) = cuda.context(rank).stream_synchronize(cuda.stream(rank)) {
                    failures.push(format!("CUDA {:?} rank {rank} drain failed: {e}", spec.op));
                }
            }
            if !failures.is_empty() {
                if let Err(e) = issued {
                    failures.push(e);
                }
                let reason = failures.join(", ");
                access.quarantine(&reason);
                self.unfenced = Some(reason.clone());
                return Err(reason);
            }
            issued?;
            return Ok(None);
        }

        if !self.is_single() && algorithm != Some(CollectiveImplementation::HostRankOrder) {
            return Err("no host rank-order realization was selected".into());
        }
        let dst_bytes =
            usize::try_from(dst_bytes).map_err(|_| "collective destination exceeds usize")?;
        let mut src_storage = Vec::with_capacity(spec.endpoints.len());
        let mut dst_storage = Vec::with_capacity(spec.endpoints.len());
        for ep in spec.endpoints {
            if let Some(src) = ep.src {
                src_storage.push(read_tensor_prefix(src, payload_bytes, "collective source")?);
            }
            if let Some(dst) = ep.dst {
                dst_storage.push(if write_mode.is_overwrite() {
                    vec![0; dst_bytes]
                } else {
                    read_tensor_prefix(dst, dst_bytes, "collective residual")?
                });
            }
        }
        let src_slices: Vec<&[u8]> = src_storage.iter().map(Vec::as_slice).collect();
        let mut dst_slices: Vec<&mut [u8]> =
            dst_storage.iter_mut().map(Vec::as_mut_slice).collect();
        let mut req = DirectedCollectiveSlicesRequest {
            op: spec.op,
            ranks: spec.ranks,
            dtype,
            payload_bytes,
            exact_floor: spec.exact_floor,
            precision,
            write_mode,
            src_slices: &src_slices,
            dst_slices: &mut dst_slices,
        };
        self.collectives
            .execute_directed_collective_slices(&mut req)
            .map_err(|e| format!("directed collective {:?} failed: {e}", spec.op))?;

        Ok(Some(dst_storage))
    }
}
