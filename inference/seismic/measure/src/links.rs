//! Directed link capabilities, fitted transfer curves and group pricing.
//!
//! Both placement and launch planning consume the same evidence. Device
//! drivers provide observations through the collective measurement code.

use crate::{InvalidLine, Sums, Terms};
use seismic_lang::program::CollectiveOp;
use seismic_topology::{ConstraintId, ContentionDomainId, Identity, InterconnectKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Boundary used to split calibration samples before fitting the two regimes.
pub const DEFAULT_LOW_LATENCY_THRESHOLD_BYTES: usize = 128 * 1024;

#[derive(Debug, Error)]
pub enum LinkFitError {
    #[error("failed to fit link curve: insufficient distinct payload sizes")]
    Underdetermined,
    #[error("invalid fitted link line: {0}")]
    InvalidLine(#[from] InvalidLine),
}

/// Compute the payload crossover (in bytes) where the bulk regime becomes
/// faster than the low-latency regime: `(t0_bulk - t0_low) / (s_low - s_bulk)`.
/// Falls back to [`DEFAULT_LOW_LATENCY_THRESHOLD_BYTES`] when the two lines do
/// not intersect in `(0, ∞)`.
fn compute_crossover_bytes(low_latency: Terms<2>, bulk: Terms<2>) -> usize {
    let dt0 = bulk.fixed() - low_latency.fixed();
    let ds = low_latency.slope() - bulk.slope();
    if dt0 > 0.0 && ds > 0.0 {
        let cross = dt0 / ds;
        if cross.is_finite() && cross >= 1.0 && cross <= (usize::MAX as f64) {
            return cross.round() as usize;
        }
    }
    DEFAULT_LOW_LATENCY_THRESHOLD_BYTES
}

/// Default payload crossover (`128 KiB`) separating the low-latency decode
/// collective regime (`<= 128 KiB`) from the high-bandwidth bulk regime (`> 128 KiB`).
pub const LINK_REGIME_CROSSOVER_BYTES: u64 = DEFAULT_LOW_LATENCY_THRESHOLD_BYTES as u64;

const fn default_max_world_size() -> u32 {
    8
}

/// One linear collective cost line `(t_0, B_link)` for a single executed
/// transport regime (either low-latency decode or high-bandwidth prefill).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkRegime {
    /// Fixed per-collective latency `t_0` in seconds.
    pub latency_seconds: f64,
    /// Sustained collective algorithmic bandwidth `B_link` in bytes/sec.
    pub bandwidth_bytes_per_sec: f64,
}

impl LinkRegime {
    /// Construct a regime line from fixed latency `t_0` and bandwidth `B_link`.
    pub const fn new(latency_seconds: f64, bandwidth_bytes_per_sec: f64) -> Self {
        Self {
            latency_seconds,
            bandwidth_bytes_per_sec,
        }
    }

    /// Construct a regime line from `seismic_measure::Terms<2>`.
    pub fn from_terms(terms: Terms<2>) -> Self {
        let slope = terms.slope();
        let bw = if slope > 0.0 {
            1.0 / slope
        } else {
            f64::INFINITY
        };
        Self {
            latency_seconds: terms.fixed(),
            bandwidth_bytes_per_sec: bw,
        }
    }

    /// Convert this regime line into `seismic_measure::Terms<2>`, failing closed
    /// when latency is negative/non-finite or bandwidth is non-positive/NaN.
    pub fn try_to_terms(self) -> Result<Terms<2>, String> {
        if !self.latency_seconds.is_finite() || self.latency_seconds < 0.0 {
            return Err(format!(
                "invalid LinkRegime latency_seconds: {}",
                self.latency_seconds
            ));
        }
        let slope = if self.bandwidth_bytes_per_sec.is_infinite()
            && self.bandwidth_bytes_per_sec.is_sign_positive()
        {
            0.0
        } else if self.bandwidth_bytes_per_sec.is_finite()
            && self.bandwidth_bytes_per_sec > 0.0
        {
            1.0 / self.bandwidth_bytes_per_sec
        } else {
            return Err(format!(
                "invalid LinkRegime bandwidth_bytes_per_sec: {}",
                self.bandwidth_bytes_per_sec
            ));
        };
        Terms::new([self.latency_seconds, slope])
            .map_err(|e| format!("invalid LinkRegime terms: {e}"))
    }

    /// Convert this regime line into `seismic_measure::Terms<2>`, panicking on
    /// invariant violation rather than silently returning sentinel zero terms.
    pub fn to_terms(self) -> Terms<2> {
        self.try_to_terms()
            .expect("LinkRegime::to_terms requires finite non-negative latency and positive bandwidth")
    }

    /// Whether latency is finite non-negative and bandwidth is positive finite.
    pub fn is_valid(&self) -> bool {
        self.latency_seconds.is_finite()
            && self.latency_seconds >= 0.0
            && self.bandwidth_bytes_per_sec.is_finite()
            && self.bandwidth_bytes_per_sec > 0.0
    }

    /// Collective duration in seconds for `payload_bytes` on this regime line.
    pub fn seconds(&self, payload_bytes: u64) -> f64 {
        if payload_bytes == 0 {
            return 0.0;
        }
        let transfer = if self.bandwidth_bytes_per_sec > 0.0 {
            payload_bytes as f64 / self.bandwidth_bytes_per_sec
        } else {
            f64::INFINITY
        };
        self.latency_seconds + transfer
    }
}

/// Concrete stream AllReduce implementations available to a CUDA communicator.
/// Staged exchange uses a reserved per-rank slot. Bulk exchange uses DMA into
/// separate buffers and joins the producer streams by events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CudaExchange {
    Staged,
    Bulk,
}

impl CudaExchange {
    /// Protocol order for one forced measurement per opened stream exchange.
    pub const ALL: [Self; 2] = [Self::Staged, Self::Bulk];

    /// The measured group route switches at the capacity of the opened slots.
    pub const fn for_capacity(payload_bytes: u64, staged_capacity: u64) -> Self {
        if payload_bytes <= staged_capacity { Self::Staged } else { Self::Bulk }
    }
}

/// Physical transport mechanism backing one segment of a [`LinkCurve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinkTransportKind {
    /// Low-latency direct peer-to-peer loads/stores (NVLink / XGMI / PCIe P2P).
    DirectP2p,
    /// Asynchronous bulk ring DMA across peer links.
    RingDma,
    /// Asynchronous tree / butterfly DMA across peer links.
    TreeDma,
    /// Host-memory staged fallback when peer BAR/P2P is unavailable.
    HostStaged,
}

impl LinkTransportKind {
    /// Whether this transport executes remote memory operations capable of
    /// issuing peer atomics. DMA copy engines (`RingDma`/`TreeDma`) and
    /// `HostStaged` copy legs cannot execute peer atomics even when the
    /// endpoint context lists atomic capabilities.
    pub const fn supports_remote_atomics(self) -> bool {
        matches!(self, Self::DirectP2p)
    }
}

/// Collective communication algorithm selected from [`LinkCurve`] physics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollectiveAlgorithm {
    /// Single-rank degenerate case (`world_size <= 1`): zero link traffic.
    LocalNoOp,
    /// Single-step direct peer exchange / reduction (low-latency regime).
    DirectAllToAll,
    /// Bandwidth-optimal ring (`2*(P-1)` latency steps for AllReduce, `P-1` for AllGather/ReduceScatter).
    Ring,
    /// Logarithmic-latency recursive halving-doubling / tree (`ceil(log2 P)` steps).
    RecursiveHalvingDoubling,
    /// Point-to-point `SendRecv` between two ranks.
    PointToPoint,
}

impl CollectiveAlgorithm {
    /// Whether this collective algorithm preserves deterministic cross-rank
    /// reduction ordering for `world_size` ranks.
    ///
    /// Deterministic reduction order belongs to the algorithm and its
    /// implementation, never to a physical interconnect label. Note that
    /// deterministic order alone does **not** establish `Exact` reduction
    /// semantics (see [`Self::satisfies_exact_reduction`]).
    pub const fn preserves_deterministic_order(self, world_size: u32) -> bool {
        match self {
            Self::LocalNoOp
            | Self::PointToPoint
            | Self::Ring
            | Self::RecursiveHalvingDoubling => true,
            Self::DirectAllToAll => world_size <= 2,
        }
    }

    /// Whether this algorithm + implementation satisfies an `Exact` reduction
    /// contract: requires BOTH deterministic reduction order AND an
    /// exact/unrounded accumulation implementation (`exact_accumulator`).
    pub const fn satisfies_exact_reduction(self, world_size: u32, exact_accumulator: bool) -> bool {
        exact_accumulator && self.preserves_deterministic_order(world_size)
    }
}

/// Atomic operation kind authorized on a peer path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomicOpKind {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
    CompareExchange,
}

/// Element / value type for an authorized atomic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomicValueType {
    U32,
    I32,
    U64,
    I64,
    F16,
    Bf16,
    F32,
    F64,
}

/// Address space targeted by an authorized atomic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomicAddressSpace {
    GlobalDevice,
    RemotePeer,
    HostMapped,
}

/// Synchronization scope of an authorized atomic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomicScope {
    Device,
    PeerGroup,
    System,
}

/// Memory ordering of an authorized atomic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomicMemoryOrder {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

/// Coherency / visibility guarantee of an authorized atomic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomicVisibility {
    DeviceCoherent,
    SystemCoherent,
    RequiresFence,
}

/// Complete specification of one authorized atomic capability on a directed
/// peer path: operation, value type, address space, scope, order, and visibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AtomicCapability {
    pub op: AtomicOpKind,
    pub value_type: AtomicValueType,
    pub address_space: AtomicAddressSpace,
    pub scope: AtomicScope,
    pub order: AtomicMemoryOrder,
    pub visibility: AtomicVisibility,
}

/// Concrete peer operations explicitly authorized by the enabled endpoint
/// contexts on a single directed physical path (`from -> to`).
///
/// Peer copy (`peer_copy`) does **not** authorize remote loads/stores
/// (`remote_load_store`) or peer atomics (`atomics`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EndpointPeerOps {
    /// Direct peer DMA copy authorized from `from` to `to`.
    pub peer_copy: bool,
    /// Direct remote peer memory loads/stores authorized from `from` to `to`.
    pub remote_load_store: bool,
    /// Explicitly authorized peer atomic operations on this directed path.
    pub atomics: Vec<AtomicCapability>,
}

impl EndpointPeerOps {
    /// No peer operations authorized (fails closed for all direct peer transports).
    pub const fn none() -> Self {
        Self {
            peer_copy: false,
            remote_load_store: false,
            atomics: Vec::new(),
        }
    }

    /// Whether these endpoint authorizations permit `mechanism` on this directed path.
    pub const fn authorizes_transport(&self, mechanism: LinkTransportKind) -> bool {
        match mechanism {
            LinkTransportKind::DirectP2p => self.remote_load_store,
            LinkTransportKind::RingDma | LinkTransportKind::TreeDma => self.peer_copy,
            LinkTransportKind::HostStaged => true,
        }
    }

    /// Whether these endpoint authorizations explicitly permit `required` atomic.
    pub fn authorizes_atomic(&self, required: &AtomicCapability) -> bool {
        self.atomics.contains(required)
    }
}

/// Both fits describe the same ordered, synchronized copy operation.
/// Keep their crossover with the observations, independent of authorizations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectedRegimes {
    crossover_bytes: u64,
    small: LinkRegime,
    bulk: LinkRegime,
}

impl DirectedRegimes {
    fn at(self, bytes: u64) -> LinkRegime {
        if bytes <= self.crossover_bytes { self.small } else { self.bulk }
    }

    fn bound(self) -> LinkRegime {
        LinkRegime::new(
            self.small.latency_seconds.max(self.bulk.latency_seconds),
            self.small.bandwidth_bytes_per_sec.min(self.bulk.bandwidth_bytes_per_sec),
        )
    }
}

impl LinkRegime {
    fn copy_line(self, mechanism: LinkTransportKind) -> TransportCurve {
        TransportCurve {
            mechanism,
            latency_us: self.latency_seconds * 1e6,
            bandwidth_gb_s: self.bandwidth_bytes_per_sec * 1e-9,
            deterministic_order: true,
        }
    }
}

/// A measured peer DMA copy never implies remote load/store capability.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PeerTransport {
    Explicit(TransportCurve),
    MeasuredDma(DirectedRegimes),
}

impl From<TransportCurve> for PeerTransport {
    fn from(line: TransportCurve) -> Self {
        Self::Explicit(line)
    }
}

impl PeerTransport {
    pub fn at(self, bytes: u64) -> TransportCurve {
        match self {
            Self::Explicit(line) => line,
            Self::MeasuredDma(pair) => pair.at(bytes).copy_line(LinkTransportKind::RingDma),
        }
    }

    fn bound(self) -> TransportCurve {
        match self {
            Self::Explicit(line) => line,
            Self::MeasuredDma(pair) => pair.bound().copy_line(LinkTransportKind::RingDma),
        }
    }
}

/// A serial probe includes the event handoff. Its time identifies neither
/// individual leg, so only independently supplied lines can be composed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum HostStagedService {
    MeasuredSerial(DirectedRegimes),
    Legs { dtoh: TransportCurve, htod: TransportCurve },
}

impl HostStagedService {
    fn deterministic(self) -> bool {
        match self {
            Self::MeasuredSerial(_) => true,
            Self::Legs { dtoh, htod } => dtoh.deterministic_order && htod.deterministic_order,
        }
    }

    fn chunk_us(self, bytes: u64) -> f64 {
        match self {
            Self::MeasuredSerial(pair) => pair.at(bytes).seconds(bytes) * 1e6,
            Self::Legs { dtoh, htod } => dtoh.point_to_point_us(bytes) + htod.point_to_point_us(bytes),
        }
    }
}

/// One live pinned host buffer is charged across all sequential chunks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostStagedRoute {
    pub service: HostStagedService,
    /// Live pinned host buffer size in bytes required over the transfer's lifetime.
    pub pinned_buffer_bytes: u64,
    /// Scarce memory pools charged once for the live pinned buffer.
    pub buffer_constraints: Vec<ConstraintId>,
    /// Shared physical bandwidth contention domains traversed by both legs.
    pub contention_domains: Vec<ContentionDomainId>,
}

impl HostStagedRoute {
    /// Validate that the measured service is valid, a non-zero live pinned buffer is
    /// accounted for, and `ConstraintId::HostRam` is charged.
    pub fn validate(&self) -> Result<(), LinkCurveSelectError> {
        match self.service {
            HostStagedService::MeasuredSerial(pair) => {
                if !pair.small.is_valid() || !pair.bulk.is_valid() {
                    return Err(LinkCurveSelectError::InvalidLinkCurve(
                        "invalid host-staged serial measurement".into(),
                    ));
                }
            }
            HostStagedService::Legs { dtoh, htod } => {
                dtoh.validate()?;
                htod.validate()?;
            }
        }
        if self.pinned_buffer_bytes == 0 {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "HostStagedRoute::pinned_buffer_bytes must be > 0".into(),
            ));
        }
        if !self.buffer_constraints.contains(&ConstraintId::HostRam) {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "HostStagedRoute::buffer_constraints must include ConstraintId::HostRam".into(),
            ));
        }
        Ok(())
    }

    /// Number of sequential staging chunks required to move `payload_bytes`
    /// through a live pinned buffer of `pinned_buffer_bytes`.
    pub const fn chunk_count(&self, payload_bytes: u64) -> u64 {
        if payload_bytes == 0 || self.pinned_buffer_bytes == 0 {
            return 0;
        }
        payload_bytes.div_ceil(self.pinned_buffer_bytes)
    }

    /// Each full chunk pays one handoff. Only a nonempty tail pays another.
    pub fn transfer_us(&self, payload_bytes: u64) -> f64 {
        let full = payload_bytes / self.pinned_buffer_bytes;
        let tail = payload_bytes % self.pinned_buffer_bytes;
        let mut us = 0.0;
        if full != 0 {
            us = full as f64 * self.service.chunk_us(self.pinned_buffer_bytes);
        }
        if tail != 0 {
            us += self.service.chunk_us(tail);
        }
        us
    }

    /// A group bound has only one affine line. Bound the tail by both
    /// measured regimes, and the full chunks by their actual cost per byte.
    fn bound(&self) -> TransportCurve {
        let mut line = match self.service {
            HostStagedService::MeasuredSerial(pair) => pair.bound().copy_line(LinkTransportKind::HostStaged),
            HostStagedService::Legs { dtoh, htod } => TransportCurve {
                mechanism: LinkTransportKind::HostStaged,
                latency_us: dtoh.latency_us + htod.latency_us,
                bandwidth_gb_s: 1.0 / (dtoh.bandwidth_gb_s.recip() + htod.bandwidth_gb_s.recip()),
                deterministic_order: self.service.deterministic(),
            },
        };
        let full_us = self.service.chunk_us(self.pinned_buffer_bytes);
        let full_gb_s = self.pinned_buffer_bytes as f64 / (full_us * 1e3);
        line.bandwidth_gb_s = line.bandwidth_gb_s.min(full_gb_s);
        line
    }
}

/// Explicitly authorized hardware/group multicast capability.
///
/// Never invented from pairwise directed link curves: requires an explicit
/// `source_context`, an explicit destination group with legal group semantics
/// (never assuming arbitrary subsets unless `allow_subset_destinations` is
/// explicitly enabled), and shared scarce-memory + contention accounting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MulticastCapability {
    /// Source endpoint context authorized to initiate multicast on this group.
    pub source_context: Identity,
    /// Eligible destination rank identities that belong to this multicast group.
    pub eligible_destinations: Vec<Identity>,
    /// Whether hardware/group semantics legally permit targeting a strict
    /// non-empty subset of `eligible_destinations`. When `false`, the target
    /// destination set must match `eligible_destinations` as a group.
    #[serde(default)]
    pub allow_subset_destinations: bool,
    /// Shared scarce memory pools charged by the multicast group's backing/mapping.
    pub shared_constraints: Vec<ConstraintId>,
    /// Shared physical bandwidth contention domains traversed by the multicast.
    pub contention_domains: Vec<ContentionDomainId>,
}

impl MulticastCapability {
    /// True iff `source` matches `self.source_context` and `destinations` is a
    /// legal destination set for this multicast group.
    pub fn covers(&self, source: &Identity, destinations: &[Identity]) -> bool {
        if self.source_context != *source || destinations.is_empty() {
            return false;
        }
        if !destinations
            .iter()
            .all(|dst| self.eligible_destinations.contains(dst))
        {
            return false;
        }
        if self.allow_subset_destinations {
            true
        } else {
            self.eligible_destinations
                .iter()
                .all(|eligible| destinations.contains(eligible))
        }
    }
}

/// An explicitly authorized directed physical path `(from -> to)` carrying
/// endpoint-context authorizations, shared contention domains, authorized peer
/// transport curves, and an optional two-leg host-staged route.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuthorizedDirectedPath {
    pub from: Identity,
    pub to: Identity,
    /// Operations explicitly authorized by the enabled endpoint contexts on `from -> to`.
    pub ops: EndpointPeerOps,
    /// Shared physical bandwidth/routing contention domains traversed by this path.
    pub contention_domains: Vec<ContentionDomainId>,
    /// Measured peer transport curves available on this directed path; only
    /// entries authorized by `ops` are ever priced.
    pub peer_transports: Vec<PeerTransport>,
    /// Optional honest two-leg host-staged route (compared against peer
    /// transports on cost whenever permitted, and used when peer access is absent).
    pub host_staged: Option<HostStagedRoute>,
}

impl AuthorizedDirectedPath {
    /// Whether this directed path shares at least one physical contention domain
    /// with `other`.
    pub fn shares_contention_domain(&self, other: &Self) -> bool {
        self.contention_domains
            .iter()
            .any(|domain| other.contention_domains.contains(domain))
    }

    /// Price all explicitly authorized transports on this directed path — both
    /// authorized peer transports AND any permitted `HostStagedRoute` — and
    /// return the true minimum-cost legal transport.
    ///
    /// Fails closed with [`LinkCurveSelectError::NoAdmissibleTransport`] when
    /// no transport is authorized (or when `required_atomic` is not explicitly
    /// supported by both the endpoint context AND a remote-atomic-capable
    /// transport mechanism).
    pub fn price_transport(
        &self,
        payload_bytes: u64,
        required_atomic: Option<&AtomicCapability>,
    ) -> Result<(LinkTransportKind, f64), LinkCurveSelectError> {
        let mut best: Option<(LinkTransportKind, f64)> = None;
        self.visit_hop_prices(
            payload_bytes,
            required_atomic,
            CollectiveAlgorithm::PointToPoint,
            false,
            |mechanism, us| {
                if best.is_none_or(|(_, best_us)| us < best_us) {
                    best = Some((mechanism, us));
                }
            },
        )?;
        best.ok_or(LinkCurveSelectError::NoAdmissibleTransport {
            require_deterministic: false,
        })
    }

    /// Each admissible transport for one directed, already-sized copy.
    /// The caller must retain staging demand and contention through partitioning.
    pub fn collective_hop_prices(
        &self,
        payload_bytes: u64,
        algorithm: CollectiveAlgorithm,
        require_deterministic: bool,
    ) -> Result<Vec<(LinkTransportKind, f64)>, LinkCurveSelectError> {
        if matches!(
            algorithm,
            CollectiveAlgorithm::LocalNoOp | CollectiveAlgorithm::DirectAllToAll
        ) {
            return Err(LinkCurveSelectError::NoAdmissibleTransport {
                require_deterministic,
            });
        }
        let mut prices = Vec::new();
        self.visit_hop_prices(payload_bytes, None, algorithm, require_deterministic,
            |mechanism, us| prices.push((mechanism, us)))?;
        Ok(prices)
    }

    fn visit_hop_prices(
        &self,
        payload_bytes: u64,
        required_atomic: Option<&AtomicCapability>,
        algorithm: CollectiveAlgorithm,
        require_deterministic: bool,
        mut visit: impl FnMut(LinkTransportKind, f64),
    ) -> Result<(), LinkCurveSelectError> {
        for peer in &self.peer_transports {
            let t = peer.at(payload_bytes);
            t.validate()?;
            if t.mechanism == LinkTransportKind::HostStaged {
                continue;
            }
            if !self.ops.authorizes_transport(t.mechanism)
                || t.permits_collective(algorithm, require_deterministic)
                    .is_err()
            {
                continue;
            }
            if let Some(req) = required_atomic {
                // Endpoint atomic availability alone cannot turn a DMA copy into an atomic op.
                if !t.mechanism.supports_remote_atomics() || !self.ops.authorizes_atomic(req) {
                    continue;
                }
            }
            visit(t.mechanism, t.point_to_point_us(payload_bytes));
        }

        if required_atomic.is_none() {
            if let Some(staged) = self.host_staged.as_ref().filter(|route| {
                !require_deterministic || route.service.deterministic()
            }) {
                staged.validate()?;
                visit(LinkTransportKind::HostStaged, staged.transfer_us(payload_bytes));
            }
        }

        Ok(())
    }
}

/// Measured linear latency-bandwidth model for one physical transport mechanism:
/// `time_us(bytes) = latency_us + bytes / (bandwidth_gb_s * 1e3)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransportCurve {
    pub mechanism: LinkTransportKind,
    /// Fixed per-step startup / barrier latency in microseconds (`>= 0`).
    pub latency_us: f64,
    /// Sustained per-link unidirectional bandwidth in GB/s (`10^9 B/s`, strictly `> 0`).
    pub bandwidth_gb_s: f64,
    /// Whether this transport preserves deterministic cross-rank reduction ordering
    /// (e.g. non-atomic fixed-order reduction vs unordered atomic P2P accumulation).
    pub deterministic_order: bool,
}

impl TransportCurve {
    pub fn validate(&self) -> Result<(), LinkCurveSelectError> {
        if !self.latency_us.is_finite() || self.latency_us < 0.0 {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "TransportCurve::latency_us must be finite and >= 0".into(),
            ));
        }
        if !self.bandwidth_gb_s.is_finite() || self.bandwidth_gb_s <= 0.0 {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "TransportCurve::bandwidth_gb_s must be finite and > 0".into(),
            ));
        }
        Ok(())
    }

    fn permits_collective(
        &self,
        algorithm: CollectiveAlgorithm,
        require_deterministic: bool,
    ) -> Result<(), &'static str> {
        use CollectiveAlgorithm::*;
        match algorithm {
            LocalNoOp => Ok(()),
            _ if require_deterministic && !self.deterministic_order => {
                Err("non-deterministic transport under exact precision")
            }
            DirectAllToAll if self.mechanism != LinkTransportKind::DirectP2p => {
                Err("DirectAllToAll requires DirectP2p transport")
            }
            RecursiveHalvingDoubling if self.mechanism == LinkTransportKind::RingDma => {
                Err("RingDma transport only supports ring/p2p topology")
            }
            Ring if self.mechanism == LinkTransportKind::TreeDma => {
                Err("TreeDma transport only supports tree/p2p topology")
            }
            _ => Ok(()),
        }
    }

    /// Price a direct exchange on this peer transport. A single startup
    /// covers all peers, each of which receives one shard for AllGather or
    /// ReduceScatter and the full input for AllReduce.
    pub fn direct_exchange_us(
        &self,
        op: CollectiveOp,
        payload_bytes: u64,
        world_size: u32,
        require_deterministic: bool,
    ) -> Result<f64, &'static str> {
        self.permits_collective(CollectiveAlgorithm::DirectAllToAll, require_deterministic)?;
        if world_size < 2 || op == CollectiveOp::SendRecv {
            return Err("DirectAllToAll requires a multi-rank group exchange");
        }
        if require_deterministic
            && op.reduce_op().is_some()
            && !CollectiveAlgorithm::DirectAllToAll.preserves_deterministic_order(world_size)
        {
            return Err("non-deterministic peer reduction order under exact precision");
        }
        let ranks = f64::from(world_size);
        let bytes = (ranks - 1.0) * payload_bytes as f64;
        let transfer_bytes = if matches!(op, CollectiveOp::AllReduce(_)) {
            bytes
        } else {
            bytes / ranks
        };
        Ok(self.latency_us + transfer_bytes / (self.bandwidth_gb_s * 1e3))
    }

    /// Price each group algorithm on this transport. The planner needs every
    /// legal alternative and its rejection diagnostics. A quote needs only
    /// the minimum. Both use the same service times and eligibility rules.
    pub fn collective_times_us(
        &self,
        op: CollectiveOp,
        payload_bytes: u64,
        world_size: u32,
        require_deterministic: bool,
    ) -> impl Iterator<Item = (CollectiveAlgorithm, Result<f64, &'static str>)> + '_ {
        use CollectiveAlgorithm::*;
        let algorithms: &[CollectiveAlgorithm] = match (op, world_size) {
            (_, 0 | 1) => &[LocalNoOp],
            (CollectiveOp::SendRecv, _) => &[PointToPoint],
            _ => &[DirectAllToAll, RecursiveHalvingDoubling, Ring],
        };
        algorithms.iter().copied().map(move |alg| {
            let us = match alg {
                LocalNoOp => Ok(0.0),
                DirectAllToAll => {
                    self.direct_exchange_us(op, payload_bytes, world_size, require_deterministic)
                }
                PointToPoint => self
                    .permits_collective(alg, require_deterministic)
                    .map(|()| self.point_to_point_us(payload_bytes)),
                Ring | RecursiveHalvingDoubling => self
                    .permits_collective(alg, require_deterministic)
                    .map(|()| {
                        let ranks = f64::from(world_size);
                        let peers = ranks - 1.0;
                        let steps = if alg == Ring {
                            peers
                        } else {
                            ranks.log2().ceil()
                        };
                        let bytes = peers * payload_bytes as f64 / ranks;
                        let passes = if matches!(op, CollectiveOp::AllReduce(_)) {
                            2.0
                        } else {
                            1.0
                        };
                        passes * (steps * self.latency_us + bytes / (self.bandwidth_gb_s * 1e3))
                    }),
            };
            (alg, us)
        })
    }

    /// Analytical point-to-point transfer time in microseconds for `bytes`.
    #[inline]
    pub fn point_to_point_us(&self, bytes: u64) -> f64 {
        self.latency_us + (bytes as f64) / (self.bandwidth_gb_s * 1e3)
    }
}

/// Errors returned by [`LinkCurve::select_best`] and [`LinkCurve::validate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkCurveSelectError {
    InvalidLinkCurve(String),
    WorldSizeExceedsLink {
        world_size: u32,
        max_world_size: u32,
    },
    NoAdmissibleTransport {
        require_deterministic: bool,
    },
}

/// Submission belongs either to the elapsed exchange or to a separately
/// supplied once-per-step charge. An intercept alone cannot identify a
/// second cost outside the observation window.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SubmitAccounting {
    IncludedInExchange,
    SeparatePerStep { seconds: f64 },
}

/// Single canonical measured collective link curve shared across
/// `seismic-collectives`, `magnitude-cost-model`, `seismic-schedule::planning`, and
/// `seismic-runtime::execution`.
///
/// Covers both two-regime executed-line pricing (`decode_regime` for
/// `<= crossover_bytes`, `prefill_regime` for `> crossover_bytes`, plus
/// any separately supplied step charge) and multi-transport collective algorithm
/// selection (`transports`, `max_world_size`, [`Self::select_best`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkCurve {
    /// Physical interconnect kind governing contention domains.
    pub interconnect: InterconnectKind,
    /// Payload threshold in bytes separating `decode_regime` (`<= crossover_bytes`)
    /// from `prefill_regime` (`> crossover_bytes`).
    pub crossover_bytes: u64,
    /// Executed-regime line for low-latency payloads (`<= crossover_bytes`).
    pub decode_regime: LinkRegime,
    /// Executed-regime line for high-bandwidth bulk payloads (`> crossover_bytes`).
    pub prefill_regime: LinkRegime,
    submission: SubmitAccounting,
    /// Optional explicit per-transport curves for multi-transport collective selection.
    #[serde(default)]
    pub transports: Vec<TransportCurve>,
    /// Maximum world size supported by this link curve (`>= 1`).
    #[serde(default = "default_max_world_size")]
    pub max_world_size: u32,
}

impl LinkCurve {
    pub const fn submission(&self) -> SubmitAccounting {
        self.submission
    }

    /// Amount left to add once after pricing every exchange. A measured
    /// issue-through-wait interval already pays for the entire submission.
    pub const fn additional_submit_seconds(&self) -> f64 {
        match self.submission {
            SubmitAccounting::IncludedInExchange => 0.0,
            SubmitAccounting::SeparatePerStep { seconds } => seconds,
        }
    }


    /// A CUDA group probe records both forced implementations, including
    /// when they use the same transport. A single pair quote cannot do so.
    pub fn stream_transport(&self, exchange: CudaExchange) -> Option<&TransportCurve> {
        if self.transports.len() != CudaExchange::ALL.len() {
            return None;
        }
        CudaExchange::ALL.into_iter().zip(&self.transports)
            .find_map(|(protocol, line)| (protocol == exchange).then_some(line))
    }

    /// Construct a single-regime link curve where both sides of the crossover
    /// share the same `(t_0, B_link)` line. The supplied per-step cost
    /// must be independent of this exchange line.
    pub const fn single_regime(
        interconnect: InterconnectKind,
        latency_seconds: f64,
        bandwidth_bytes_per_sec: f64,
        exposed_submit_overhead_seconds: f64,
    ) -> Self {
        let regime = LinkRegime::new(latency_seconds, bandwidth_bytes_per_sec);
        Self {
            interconnect,
            crossover_bytes: LINK_REGIME_CROSSOVER_BYTES,
            decode_regime: regime,
            prefill_regime: regime,
            submission: SubmitAccounting::SeparatePerStep { seconds: exposed_submit_overhead_seconds },
            transports: Vec::new(),
            max_world_size: default_max_world_size(),
        }
    }

    /// Construct a two-regime link curve with distinct decode (`<= crossover_bytes`)
    /// and prefill (`> crossover_bytes`) lines. The supplied per-step cost
    /// must be independent of both exchange lines.
    pub const fn two_regime(
        interconnect: InterconnectKind,
        crossover_bytes: u64,
        decode_regime: LinkRegime,
        prefill_regime: LinkRegime,
        exposed_submit_overhead_seconds: f64,
    ) -> Self {
        Self {
            interconnect,
            crossover_bytes,
            decode_regime,
            prefill_regime,
            submission: SubmitAccounting::SeparatePerStep { seconds: exposed_submit_overhead_seconds },
            transports: Vec::new(),
            max_world_size: default_max_world_size(),
        }
    }

    /// Construct a multi-transport link curve from explicit [`TransportCurve`]s
    /// Construct a calibrated [`LinkCurve`] from measured [`TransportCurve`]s
    /// and `max_world_size`, failing closed when `transports` is empty or any
    /// transport carries non-finite/negative latency or non-positive bandwidth.
    pub fn try_from_transports(
        transports: Vec<TransportCurve>,
        max_world_size: u32,
    ) -> Result<Self, String> {
        if transports.is_empty() {
            return Err("LinkCurve requires at least one TransportCurve".into());
        }
        for t in &transports {
            if !t.latency_us.is_finite() || t.latency_us < 0.0 {
                return Err(format!(
                    "TransportCurve latency_us must be finite and >= 0 (got {})",
                    t.latency_us
                ));
            }
            if !t.bandwidth_gb_s.is_finite() || t.bandwidth_gb_s <= 0.0 {
                return Err(format!(
                    "TransportCurve bandwidth_gb_s must be finite and > 0 (got {})",
                    t.bandwidth_gb_s
                ));
            }
        }
        let interconnect = if transports
            .iter()
            .any(|t| matches!(t.mechanism, LinkTransportKind::DirectP2p))
        {
            InterconnectKind::PcieP2p
        } else if transports
            .iter()
            .any(|t| matches!(t.mechanism, LinkTransportKind::RingDma | LinkTransportKind::TreeDma))
        {
            InterconnectKind::NvLink
        } else {
            InterconnectKind::HostStaged
        };
        let low = transports
            .iter()
            .min_by(|a, b| a.latency_us.total_cmp(&b.latency_us))
            .copied()
            .expect("non-empty transports");
        let bulk = transports
            .iter()
            .max_by(|a, b| a.bandwidth_gb_s.total_cmp(&b.bandwidth_gb_s))
            .copied()
            .expect("non-empty transports");
        let decode_regime = LinkRegime::new(low.latency_us * 1e-6, low.bandwidth_gb_s * 1e9);
        let prefill_regime = LinkRegime::new(bulk.latency_us * 1e-6, bulk.bandwidth_gb_s * 1e9);
        let crossover_bytes =
            Self::transport_crossover_bytes(&low, &bulk).unwrap_or(LINK_REGIME_CROSSOVER_BYTES);
        Ok(Self {
            interconnect,
            crossover_bytes,
            decode_regime,
            prefill_regime,
            submission: SubmitAccounting::IncludedInExchange,
            transports,
            max_world_size,
        })
    }

    /// Construct a calibrated [`LinkCurve`] from non-empty measured [`TransportCurve`]s
    /// and `max_world_size`. Transport latencies already include issue.
    /// Panics on empty or invalid transports instead of fabricating zero regimes.
    pub fn from_transports(transports: Vec<TransportCurve>, max_world_size: u32) -> Self {
        Self::try_from_transports(transports, max_world_size)
            .expect("LinkCurve::from_transports requires non-empty valid TransportCurves")
    }

    /// Elapsed issue-through-completion observations with a single line.
    pub fn from_terms(interconnect: InterconnectKind, terms: Terms<2>) -> Self {
        Self::from_regime_terms(interconnect, terms, terms)
    }

    /// Both lines measure complete exchanges. Keep the intercept on the
    /// exchange that paid it, including when fitting an ordered copy.
    pub fn from_regime_terms(
        interconnect: InterconnectKind,
        low_latency: Terms<2>,
        bulk: Terms<2>,
    ) -> Self {
        Self {
            interconnect,
            crossover_bytes: compute_crossover_bytes(low_latency, bulk) as u64,
            decode_regime: LinkRegime::from_terms(low_latency),
            prefill_regime: LinkRegime::from_terms(bulk),
            submission: SubmitAccounting::IncludedInExchange,
            transports: Vec::new(),
            max_world_size: default_max_world_size(),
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

    /// Fit separate low-latency (`<= DEFAULT_LOW_LATENCY_THRESHOLD_BYTES`) and
    /// bulk (`> DEFAULT_LOW_LATENCY_THRESHOLD_BYTES`) lines from
    /// `(payload_bytes, seconds)` samples using `seismic_measure::Sums<2>`, and
    /// derive the measured regime crossover from their intersection.
    pub fn fit(
        interconnect: InterconnectKind,
        samples: &[(usize, f64)],
    ) -> Result<Self, LinkFitError> {
        let valid: Vec<(usize, f64)> = samples
            .iter()
            .copied()
            .filter(|&(_, s)| s.is_finite() && s > 0.0)
            .collect();
        let small: Vec<(usize, f64)> = valid
            .iter()
            .copied()
            .filter(|&(b, _)| b <= DEFAULT_LOW_LATENCY_THRESHOLD_BYTES)
            .collect();
        let large: Vec<(usize, f64)> = valid
            .iter()
            .copied()
            .filter(|&(b, _)| b > DEFAULT_LOW_LATENCY_THRESHOLD_BYTES)
            .collect();

        let low_latency_fit = Self::fit_single_regime(&small);
        let bulk_fit = Self::fit_single_regime(&large);

        match (low_latency_fit, bulk_fit) {
            (Some(low_latency), Some(bulk)) => Ok(Self::from_regime_terms(
                interconnect,
                low_latency,
                bulk,
            )),
            (Some(low_latency), None) => Ok(Self::from_terms(interconnect, low_latency)),
            (None, Some(bulk)) => {
                let low_latency = if !small.is_empty() {
                    let slope = bulk.slope();
                    let t0 = small
                        .iter()
                        .map(|&(b, s)| (s - (b as f64) * slope).max(0.0))
                        .sum::<f64>()
                        / (small.len() as f64);
                    Terms::new([t0, slope]).unwrap_or(bulk)
                } else {
                    bulk
                };
                Ok(Self::from_regime_terms(interconnect, low_latency, bulk))
            }
            (None, None) => {
                let mut sums = Sums::<2>::default();
                for &(bytes, seconds) in &valid {
                    let weight = 1.0 / (seconds * seconds);
                    sums.add([1.0, bytes as f64], seconds, weight);
                }
                let terms = sums.fit().ok_or(LinkFitError::Underdetermined)??;
                Ok(Self::from_terms(interconnect, terms))
            }
        }
    }

    /// Fit low-latency and bulk regimes from measured `(payload_bytes, seconds)`
    /// samples and attach ONLY the caller-authorized transport mechanisms that
    /// were actually executed to produce those samples.
    ///
    /// Unlike [`Self::fit`] (which records measured regime lines with empty
    /// `transports` because a fabric label alone does not authorize any
    /// transport), this constructor binds fitted evidence directly to explicit
    /// authorized [`TransportCurve`]s and `max_world_size` so [`Self::select_best`]
    /// can price the measured execution without fabricating capabilities.
    pub fn fit_authorized(
        interconnect: InterconnectKind,
        samples: &[(usize, f64)],
        low_mechanism: LinkTransportKind,
        bulk_mechanism: LinkTransportKind,
        deterministic_order: bool,
        max_world_size: u32,
    ) -> Result<Self, LinkFitError> {
        let mut curve = Self::fit(interconnect, samples)?;
        let low = TransportCurve {
            mechanism: low_mechanism,
            latency_us: curve.decode_regime.latency_seconds * 1e6,
            bandwidth_gb_s: curve.decode_regime.bandwidth_bytes_per_sec * 1e-9,
            deterministic_order,
        };
        let mut transports = vec![low];
        let bulk = TransportCurve {
            mechanism: bulk_mechanism,
            latency_us: curve.prefill_regime.latency_seconds * 1e6,
            bandwidth_gb_s: curve.prefill_regime.bandwidth_bytes_per_sec * 1e-9,
            deterministic_order,
        };
        if bulk != low {
            transports.push(bulk);
        }
        curve.transports = transports;
        curve.max_world_size = max_world_size.max(1);
        Ok(curve)
    }

    /// Convert this fitted curve's bulk regime into an explicit [`TransportCurve`]
    /// for a caller-authorized transport mechanism.
    pub fn bulk_transport_curve(
        &self,
        mechanism: LinkTransportKind,
        deterministic_order: bool,
    ) -> TransportCurve {
        TransportCurve {
            mechanism,
            latency_us: self.prefill_regime.latency_seconds * 1e6,
            bandwidth_gb_s: self.prefill_regime.bandwidth_bytes_per_sec * 1e-9,
            deterministic_order,
        }
    }

    /// Whether both regime lines and exposed submit overhead are finite and valid.
    pub fn is_valid(&self) -> bool {
        self.decode_regime.is_valid()
            && self.prefill_regime.is_valid()
            && self.additional_submit_seconds().is_finite()
            && self.additional_submit_seconds() >= 0.0
    }

    /// Validate multi-transport collective parameters.
    pub fn validate(&self) -> Result<(), LinkCurveSelectError> {
        if self.max_world_size == 0 {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "LinkCurve::max_world_size must be >= 1".into(),
            ));
        }
        if !self.transports.is_empty() {
            for t in &self.transports {
                t.validate()?;
            }
            return Ok(());
        }
        if !self.is_valid() {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "LinkCurve must contain valid transport curves or valid decode/prefill regimes"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Analytically derive the crossover payload size (in bytes) where transport `a`
    /// and transport `b` have equal single-step transfer time:
    /// `lat_a + B / (bw_a * 1e3) == lat_b + B / (bw_b * 1e3)`.
    ///
    /// Returns `None` if one transport strictly dominates the other for all payload sizes.
    pub fn transport_crossover_bytes(a: &TransportCurve, b: &TransportCurve) -> Option<u64> {
        let inv_bw_diff = (1.0 / a.bandwidth_gb_s) - (1.0 / b.bandwidth_gb_s);
        if !inv_bw_diff.is_finite() || inv_bw_diff.abs() < 1e-15 {
            return None;
        }
        let bytes = ((b.latency_us - a.latency_us) / inv_bw_diff) * 1e3;
        if bytes.is_finite() && bytes > 0.0 && bytes <= (u64::MAX as f64) {
            Some(bytes.round() as u64)
        } else {
            None
        }
    }

    /// Predict the minimum-time `(CollectiveAlgorithm, LinkTransportKind, predicted_us)`
    /// for `(op, payload_bytes, world_size)` subject to determinism constraints.
    ///
    /// Prices **only** explicitly authorized [`Self::transports`]. Never
    /// fabricates `DirectP2p`, `RingDma`, `HostStaged`, or
    /// `deterministic_order = true` from [`Self::interconnect`]; when
    /// `self.transports` is empty for `world_size > 1`, fails closed with
    /// [`LinkCurveSelectError::NoAdmissibleTransport`].
    pub fn select_best(
        &self,
        op: CollectiveOp,
        payload_bytes: u64,
        world_size: u32,
        require_deterministic: bool,
    ) -> Result<(CollectiveAlgorithm, LinkTransportKind, f64), LinkCurveSelectError> {
        self.validate()?;
        if world_size > self.max_world_size {
            return Err(LinkCurveSelectError::WorldSizeExceedsLink {
                world_size,
                max_world_size: self.max_world_size,
            });
        }
        if world_size <= 1 {
            return Ok((
                CollectiveAlgorithm::LocalNoOp,
                self.transports
                    .first()
                    .map_or(LinkTransportKind::HostStaged, |t| t.mechanism),
                0.0,
            ));
        }
        if self.transports.is_empty() {
            return Err(LinkCurveSelectError::NoAdmissibleTransport {
                require_deterministic,
            });
        }

        let mut best: Option<(CollectiveAlgorithm, LinkTransportKind, f64)> = None;
        for t in &self.transports {
            for (alg, price) in
                t.collective_times_us(op, payload_bytes, world_size, require_deterministic)
            {
                if let Ok(us) = price {
                    if best.is_none_or(|(_, _, b_us)| us < b_us) {
                        best = Some((alg, t.mechanism, us));
                    }
                }
            }
        }

        best.ok_or(LinkCurveSelectError::NoAdmissibleTransport {
            require_deterministic,
        })
    }

    /// Measured payload crossover (bytes) separating the low-latency regime
    /// from the high-bandwidth bulk regime.
    pub const fn crossover_bytes(&self) -> usize {
        self.crossover_bytes as usize
    }

    /// Predicted transfer / collective time in seconds for `payload_bytes`,
    /// evaluated strictly within the executed transport regime.
    pub fn seconds(&self, payload_bytes: u64) -> f64 {
        if payload_bytes == 0 {
            return 0.0;
        }
        self.directed_regimes().at(payload_bytes).seconds(payload_bytes)
    }

    /// Project the executed size regimes without granting any peer capability.
    pub fn directed_regimes(&self) -> DirectedRegimes {
        DirectedRegimes {
            crossover_bytes: self.crossover_bytes,
            small: self.decode_regime,
            bulk: self.prefill_regime,
        }
    }

    /// AllReduce duration in seconds for `rows` tokens of width `hidden` with
    /// `activation_bytes_per_elem` bytes per activation element, charging the
    /// collective strictly once on its executed regime line.
    pub fn allreduce_rows_seconds(
        &self,
        rows: u64,
        hidden: u64,
        activation_bytes_per_elem: u64,
    ) -> f64 {
        let payload = rows
            .saturating_mul(hidden)
            .saturating_mul(activation_bytes_per_elem);
        self.seconds(payload)
    }

    /// Low-latency intercept `t_0` in seconds.
    pub fn latency_seconds(&self) -> f64 {
        self.decode_regime.latency_seconds
    }

    /// High-bandwidth bulk asymptotic link bandwidth `B_link` in bytes/sec.
    pub fn bandwidth_bytes_per_sec(&self) -> f64 {
        self.prefill_regime.bandwidth_bytes_per_sec
    }

    /// Physical interconnect fabric class of this link.
    pub fn interconnect(&self) -> InterconnectKind {
        self.interconnect
    }

    /// Underlying low-latency-regime `seismic-measure` `Terms<2>`.
    pub fn low_latency_terms(&self) -> Terms<2> {
        self.decode_regime.to_terms()
    }

    /// Underlying bulk-regime `seismic-measure` `Terms<2>`.
    pub fn bulk_terms(&self) -> Terms<2> {
        self.prefill_regime.to_terms()
    }

    /// Underlying bulk `Terms<2>` (alias retained for single-regime callers).
    pub fn terms(&self) -> Terms<2> {
        self.bulk_terms()
    }
}

/// Source of calibration for a resolved group [`LinkCurve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinkCalibrationSource {
    /// Directly measured ordered-group collective curve from [`PairwiseLinks::group`].
    MeasuredGroup,
    /// Conservative bottleneck curve synthesized strictly from measured
    /// [`AuthorizedDirectedPath`] entries covering every directed pair `(from -> to)`
    /// in `ordered_ranks`.
    MeasuredAuthorizedPairs,
}

/// Calibrated group [`LinkCurve`] resolved strictly from measured authorized
/// [`PairwiseLinks`] (zero fabricated backend constants).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedGroupLinkCurve {
    pub curve: LinkCurve,
    pub source: LinkCalibrationSource,
    /// Physical contention domains shared by two or more directed edges in this group.
    pub shared_contention_domains: Vec<ContentionDomainId>,
}

/// Calibration-aware resolution of a multi-rank group's [`LinkCurve`] from
/// measured authorized [`PairwiseLinks`].
///
/// Replaces hardcoded backend-constant defaults (such as `6/24`, `18/48`, `25/12`
/// fabricated from `all_cuda`): never invents a [`LinkCurve`] when measured
/// authorized links are absent or incomplete.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GroupLinkCurveBound {
    /// Single-rank group (`world_size <= 1`): zero link traffic, no curve needed.
    LocalSingleRank,
    /// Calibrated from measured [`PairwiseLinks`] (measured group curve or
    /// conservative bottleneck over all measured authorized directed pairs).
    Calibrated(ResolvedGroupLinkCurve),
    /// Explicitly labeled uncalibrated bound: no [`LinkCurve`] is fabricated.
    /// Callers requiring a calibrated link curve fail closed via
    /// [`Self::require_calibrated`].
    Uncalibrated {
        world_size: u32,
        missing_directed_edges: Vec<(Identity, Identity)>,
        reason: String,
    },
}

/// Errors returned when failing closed on an uncalibrated or invalid group link resolution.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum GroupLinkResolveError {
    #[error("duplicate rank identity in ordered_ranks: {0:?}")]
    DuplicateRank(Identity),
    #[error("group link curve is uncalibrated for world_size={world_size}: {reason}")]
    Uncalibrated {
        world_size: u32,
        missing_directed_edges: Vec<(Identity, Identity)>,
        reason: String,
    },
}

impl GroupLinkCurveBound {
    /// Borrow the calibrated [`LinkCurve`], or `None` for `LocalSingleRank` / `Uncalibrated`.
    pub fn calibrated_curve(&self) -> Option<&LinkCurve> {
        match self {
            Self::Calibrated(resolved) => Some(&resolved.curve),
            Self::LocalSingleRank | Self::Uncalibrated { .. } => None,
        }
    }

    /// True iff this bound is explicitly uncalibrated (no fabricated curve).
    pub const fn is_uncalibrated(&self) -> bool {
        matches!(self, Self::Uncalibrated { .. })
    }

    /// Require calibration: returns `Ok(None)` for `P <= 1`, `Ok(Some(..))` for
    /// a calibrated group curve, and fails closed with [`GroupLinkResolveError::Uncalibrated`]
    /// when uncalibrated.
    pub fn require_calibrated(&self) -> Result<Option<&ResolvedGroupLinkCurve>, GroupLinkResolveError> {
        match self {
            Self::LocalSingleRank => Ok(None),
            Self::Calibrated(resolved) => Ok(Some(resolved)),
            Self::Uncalibrated {
                world_size,
                missing_directed_edges,
                reason,
            } => Err(GroupLinkResolveError::Uncalibrated {
                world_size: *world_size,
                missing_directed_edges: missing_directed_edges.clone(),
                reason: reason.clone(),
            }),
        }
    }
}

/// Measured directed pairwise links, explicitly authorized directed paths,
/// ordered group collective curves, and explicit multicast capabilities.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairwiseLinks {
    directed: BTreeMap<(Identity, Identity), LinkCurve>,
    groups: BTreeMap<Vec<Identity>, LinkCurve>,
    authorized_paths: BTreeMap<(Identity, Identity), AuthorizedDirectedPath>,
    multicasts: Vec<MulticastCapability>,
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

    /// Insert an explicitly authorized directed path `(from -> to)`.
    pub fn insert_authorized_path(&mut self, path: AuthorizedDirectedPath) {
        self.authorized_paths
            .insert((path.from.clone(), path.to.clone()), path);
    }

    /// Look up the explicitly authorized directed path from `from` to `to`.
    /// Never falls back to the reverse direction `(to -> from)`.
    pub fn authorized_path(
        &self,
        from: &Identity,
        to: &Identity,
    ) -> Option<&AuthorizedDirectedPath> {
        self.authorized_paths.get(&(from.clone(), to.clone()))
    }

    /// Register an explicit group multicast capability.
    pub fn insert_multicast(&mut self, capability: MulticastCapability) {
        self.multicasts.push(capability);
    }

    /// Look up an explicitly authorized multicast capability covering
    /// `(source, destinations)`. Never synthesizes a multicast capability from
    /// pairwise directed link curves.
    pub fn authorized_multicast(
        &self,
        source: &Identity,
        destinations: &[Identity],
    ) -> Option<&MulticastCapability> {
        self.multicasts
            .iter()
            .find(|cap| cap.covers(source, destinations))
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

    /// Resolve a group [`LinkCurve`] strictly from measured authorized entries
    /// in this [`PairwiseLinks`] table without ever fabricating backend constants.
    ///
    /// - `ordered_ranks.len() <= 1`: returns [`GroupLinkCurveBound::LocalSingleRank`].
    /// - `ordered_ranks.len() >= 2`:
    ///   1. Rejects duplicate rank identities as [`GroupLinkCurveBound::Uncalibrated`].
    ///   2. Prefers a valid measured group curve from [`Self::group`] with
    ///      non-empty authorized transports and `max_world_size >= world_size`.
    ///   3. Otherwise requires an [`AuthorizedDirectedPath`] for EVERY directed
    ///      pair `(from -> to)` (`i != j`, never reversing `to -> from`) and
    ///      derives the conservative bottleneck [`LinkCurve`] strictly from
    ///      common authorized transports (including honest two-leg
    ///      [`HostStagedRoute`] pricing) while reporting shared contention domains.
    ///   4. When any directed pair is missing or no common authorized transport
    ///      exists, returns [`GroupLinkCurveBound::Uncalibrated`] with the exact
    ///      missing edges — never fabricating latency/bandwidth constants.
    pub fn resolve_group_link_curve_bound(
        &self,
        ordered_ranks: &[Identity],
    ) -> GroupLinkCurveBound {
        let world_size = u32::try_from(ordered_ranks.len()).unwrap_or(u32::MAX);
        if world_size <= 1 {
            return GroupLinkCurveBound::LocalSingleRank;
        }
        for (i, id) in ordered_ranks.iter().enumerate() {
            if ordered_ranks[i + 1..].contains(id) {
                return GroupLinkCurveBound::Uncalibrated {
                    world_size,
                    missing_directed_edges: Vec::new(),
                    reason: format!("duplicate rank identity {id:?} in ordered_ranks"),
                };
            }
        }

        let shared_contention_domains = self.shared_contention_domains_for_group(ordered_ranks);

        if let Some(group_curve) = self.group(ordered_ranks) {
            if group_curve.validate().is_ok()
                && !group_curve.transports.is_empty()
                && group_curve.max_world_size >= world_size
            {
                return GroupLinkCurveBound::Calibrated(ResolvedGroupLinkCurve {
                    curve: group_curve.clone(),
                    source: LinkCalibrationSource::MeasuredGroup,
                    shared_contention_domains,
                });
            }
        }

        let mut missing_directed_edges = Vec::new();
        let mut per_edge_transports: Vec<Vec<TransportCurve>> = Vec::new();

        for (i, from) in ordered_ranks.iter().enumerate() {
            for (j, to) in ordered_ranks.iter().enumerate() {
                if i == j {
                    continue;
                }
                let Some(path) = self.authorized_path(from, to) else {
                    missing_directed_edges.push((from.clone(), to.clone()));
                    continue;
                };
                let mut edge_curves = Vec::new();
                for peer in &path.peer_transports {
                    let t = peer.bound();
                    if t.validate().is_ok()
                        && t.mechanism != LinkTransportKind::HostStaged
                        && path.ops.authorizes_transport(t.mechanism)
                    {
                        edge_curves.push(t);
                    }
                }
                if let Some(ref staged) = path.host_staged {
                    if staged.validate().is_ok() {
                        edge_curves.push(staged.bound());
                    }
                }
                per_edge_transports.push(edge_curves);
            }
        }

        if !missing_directed_edges.is_empty() {
            return GroupLinkCurveBound::Uncalibrated {
                world_size,
                missing_directed_edges,
                reason: "missing measured AuthorizedDirectedPath for one or more directed rank pairs".into(),
            };
        }

        let candidate_mechanisms = [
            LinkTransportKind::DirectP2p,
            LinkTransportKind::RingDma,
            LinkTransportKind::TreeDma,
            LinkTransportKind::HostStaged,
        ];
        let mut common_transports = Vec::new();
        for mech in candidate_mechanisms {
            let mut max_lat = 0.0f64;
            let mut min_bw = f64::INFINITY;
            let mut all_det = true;
            let mut present_on_all = !per_edge_transports.is_empty();
            for edge_curves in &per_edge_transports {
                let best_for_mech = edge_curves
                    .iter()
                    .filter(|t| t.mechanism == mech)
                    .min_by(|a, b| a.latency_us.total_cmp(&b.latency_us));
                match best_for_mech {
                    Some(tc) => {
                        max_lat = max_lat.max(tc.latency_us);
                        min_bw = min_bw.min(tc.bandwidth_gb_s);
                        all_det &= tc.deterministic_order;
                    }
                    None => {
                        present_on_all = false;
                        break;
                    }
                }
            }
            if present_on_all && min_bw.is_finite() && min_bw > 0.0 {
                common_transports.push(TransportCurve {
                    mechanism: mech,
                    latency_us: max_lat,
                    bandwidth_gb_s: min_bw,
                    deterministic_order: all_det,
                });
            }
        }

        if common_transports.is_empty() {
            return GroupLinkCurveBound::Uncalibrated {
                world_size,
                missing_directed_edges: Vec::new(),
                reason: "no common authorized transport across all measured directed rank pairs"
                    .into(),
            };
        }

        match LinkCurve::try_from_transports(common_transports, world_size) {
            Ok(curve) => GroupLinkCurveBound::Calibrated(ResolvedGroupLinkCurve {
                curve,
                source: LinkCalibrationSource::MeasuredAuthorizedPairs,
                shared_contention_domains,
            }),
            Err(reason) => GroupLinkCurveBound::Uncalibrated {
                world_size,
                missing_directed_edges: Vec::new(),
                reason,
            },
        }
    }

    /// Fail-closed group link curve resolver backed strictly by measured
    /// authorized [`PairwiseLinks`]. Returns `Ok(None)` for `P <= 1`,
    /// `Ok(Some(resolved))` when calibrated, and `Err(GroupLinkResolveError)`
    /// when uncalibrated or duplicate-ranked.
    pub fn resolve_group_link_curve(
        &self,
        ordered_ranks: &[Identity],
    ) -> Result<Option<ResolvedGroupLinkCurve>, GroupLinkResolveError> {
        for (i, id) in ordered_ranks.iter().enumerate() {
            if ordered_ranks[i + 1..].contains(id) {
                return Err(GroupLinkResolveError::DuplicateRank(id.clone()));
            }
        }
        match self.resolve_group_link_curve_bound(ordered_ranks) {
            GroupLinkCurveBound::LocalSingleRank => Ok(None),
            GroupLinkCurveBound::Calibrated(resolved) => Ok(Some(resolved)),
            GroupLinkCurveBound::Uncalibrated {
                world_size,
                missing_directed_edges,
                reason,
            } => Err(GroupLinkResolveError::Uncalibrated {
                world_size,
                missing_directed_edges,
                reason,
            }),
        }
    }

    fn shared_contention_domains_for_group(
        &self,
        ordered_ranks: &[Identity],
    ) -> Vec<ContentionDomainId> {
        let mut counts: BTreeMap<ContentionDomainId, usize> = BTreeMap::new();
        for (i, from) in ordered_ranks.iter().enumerate() {
            for (j, to) in ordered_ranks.iter().enumerate() {
                if i == j {
                    continue;
                }
                if let Some(path) = self.authorized_path(from, to) {
                    let mut edge_domains = path.contention_domains.clone();
                    if let Some(ref staged) = path.host_staged {
                        edge_domains.extend(staged.contention_domains.iter().cloned());
                    }
                    edge_domains.sort();
                    edge_domains.dedup();
                    for dom in edge_domains {
                        *counts.entry(dom).or_insert(0) += 1;
                    }
                }
            }
        }
        counts
            .into_iter()
            .filter_map(|(dom, n)| (n >= 2).then_some(dom))
            .collect()
    }
}
