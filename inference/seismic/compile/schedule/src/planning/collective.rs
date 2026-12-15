//! Logical collective requirements, directed transport alternatives for
//! inspection, and executable implementations on an opened communicator.

use serde::{Deserialize, Serialize};

pub use seismic_measure::links::{
    AuthorizedDirectedPath, CollectiveAlgorithm, CudaExchange, EndpointPeerOps, HostStagedRoute, HostStagedService, LinkCurve,
    LinkCurveSelectError, LinkTransportKind as CollectiveTransport, PairwiseLinks, TransportCurve,
};
use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::types::DType;
use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
use seismic_lang::program::{CollectiveOp, ExactFloorSet, MemoryScope, RankId};
use seismic_loop_ir::compute::Statement;
use seismic_loop_ir::{PureExpr, SymExpr, TensorId};
use super::region_compose::{eval_sym_with, extract_nonneg_int_const, ValEquiv};
use seismic_topology::{ConstraintId, Identity};

/// The communication mechanisms actually opened for a group. A calibrated
/// link alone does not imply that the corresponding executable is available.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum CollectiveBackend {
    Host,
    Cuda {
        transport: CollectiveTransport,
        staged_capacity: u64,
        lossy_wire: bool,
    },
}

/// Physical algorithms implemented by the step dispatcher. In particular,
/// gathering all ranks into host memory and reducing in rank order is neither
/// a ring nor a recursive exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum CollectiveImplementation {
    HostRankOrder,
    CudaAllReduce(CudaExchange),
    CudaPeerCopy,
    CudaWholeStep(WholeStepSite),
}

/// Bound only as a complete ordered cohort on one communicator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct WholeStepSite {
    cohort: [u8; 32],
    sample_us_bits: [u64; 3],
    ordinal: usize,
    count: usize,
    mode: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct OpenedGroup {
    members: Vec<Identity>,
    backend: CollectiveBackend,
    calibration: ResolvedGroupLinkCurve,
    // Ordered all-rank sums already priced during placement, keyed by
    // (payload, exactness). No other operation can inherit the choice.
    sums: Vec<(u64, bool, CollectiveImplementation)>,
}

/// Clones identify a particular opened communicator and calibration. Reopening
/// identical devices does not authorize issuing a previous group's plan.
#[derive(Clone, Debug)]
pub struct CollectiveTarget(std::sync::Arc<OpenedGroup>);

/// All realizations of one operation that this opening can actually issue.
/// Only the group may construct the set, including its membership and costs.
#[derive(Debug)]
pub struct CollectiveFrontier(Vec<CollectiveRealization>);

impl std::ops::Deref for CollectiveFrontier {
    type Target = [CollectiveRealization];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl CollectiveFrontier {
    fn order(&mut self) {
        use CollectiveImplementation::*;
        let preference = |route: &CollectiveRealization| match route.algorithm {
            CudaAllReduce(CudaExchange::Staged) => 0,
            CudaPeerCopy => 1,
            CudaAllReduce(CudaExchange::Bulk) => 2,
            HostRankOrder => 3,
            CudaWholeStep(_) => unreachable!("whole-step decisions bind all barriers together"),
        };
        self.0.sort_by(|a, b| {
            a.estimated_us.total_cmp(&b.estimated_us)
                .then_with(|| preference(a).cmp(&preference(b)))
        });
    }


    /// Select once, before any rank can compile or issue against the group.
    /// Durations are estimates, not a proof of equivalent footprints. Try the
    /// fastest protocol whose actual backing can be acquired. On an exact tie
    /// prefer the already opened slots over growing a separate DMA buffer.
    pub fn select_for_group(
        mut self,
        semantic_id: [u8; 32],
        mut reserve: impl FnMut(&CollectiveRealization) -> Result<(), String>,
    ) -> Result<CollectiveRealization, String> {
        self.order();
        let mut rejected = Vec::new();
        let unsearched = self.0.len() - 1;
        for mut route in self.0 {
            match reserve(&route) {
                Ok(()) => {
                    route.semantic_id = Some(semantic_id);
                    route.unsearched += unsearched;
                    return Ok(route);
                }
                Err(reason) => rejected.push(format!("{:?}: {reason}", route.algorithm)),
            }
        }
        Err(format!("no collective backing available: {}", rejected.join(", ")))
    }

    /// For direct callers that have exactly one legal implementation.
    /// Multiple alternatives require the group's common decision.
    pub fn only(mut self) -> Result<CollectiveRealization, String> {
        if self.0.len() != 1 {
            return Err("multiple executable collectives require a group decision".into());
        }
        Ok(self.0.pop().expect("one implementation"))
    }
}

impl PartialEq for CollectiveTarget {
    fn eq(&self, other: &Self) -> bool {
        self.same_opening(other)
    }
}

impl Eq for CollectiveTarget {}

impl std::hash::Hash for CollectiveTarget {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(std::sync::Arc::as_ptr(&self.0), state);
    }
}

impl CollectiveTarget {
    /// Price a full-group sum using the opening's actual rank order.
    pub fn allreduce_sum(&self, bytes: u64, exact: bool) -> Result<CollectiveFrontier, String> {
        let ranks = (0..self.0.members.len()).map(|rank| RankId(rank as u32)).collect::<Vec<_>>();
        self.alternatives(CollectiveOp::AllReduce(seismic_lang::program::ReduceOp::Sum), &ranks, bytes, exact)
    }

    pub fn new(
        members: Vec<Identity>,
        backend: CollectiveBackend,
        calibration: ResolvedGroupLinkCurve,
    ) -> Result<Self, String> {
        let curve = &calibration.curve;
        curve
            .validate()
            .map_err(|e| format!("invalid collective curve: {e:?}"))?;
        if members.len() < 2 || members.len() > curve.max_world_size as usize {
            return Err("collective membership outside calibrated group size".into());
        }
        Ok(Self(std::sync::Arc::new(OpenedGroup {
            members,
            backend,
            calibration,
            sums: Vec::new(),
        })))
    }

    /// Compare an observed complete graph replay with the ordered stream
    /// sequence available on this same opening. Never expose an independently
    /// selectable graph barrier. An exact tie keeps the existing stream plan.
    pub fn select_whole_step(
        &self,
        sequence: &[(u64, u32, [u8; 32])],
        exact: bool,
        cohort: [u8; 32],
        transport: CollectiveTransport,
        observed_us: [f64; 3],
    ) -> Result<Option<Vec<CollectiveRealization>>, String> {
        let CollectiveBackend::Cuda { transport: opened, lossy_wire: false, .. } = self.backend() else {
            return Err("whole-step replay requires an F32 CUDA opening".into());
        };
        if !(transport == CollectiveTransport::HostStaged
            || (transport == CollectiveTransport::DirectP2p && opened == transport))
            || sequence.is_empty() || observed_us.iter().any(|&us| !us.is_finite() || us <= 0.0)
        {
            return Err("invalid whole-step transport or measurement".into());
        }
        let mut sorted = observed_us;
        sorted.sort_by(f64::total_cmp);
        let elapsed_us = sorted[1];
        let mut routes = Vec::with_capacity(sequence.len());
        let mut stream_us = 0.0;
        for (ordinal, &(bytes, mode, id)) in sequence.iter().enumerate() {
            if bytes == 0 || !bytes.is_multiple_of(4) || mode > 5 {
                return Err("invalid F32 barrier shape or write mode".into());
            }
            let mut stream = self.allreduce_sum(bytes, exact)?;
            stream.order();
            stream_us += stream[0].estimated_us();
            let mut route = stream[0].clone();
            route.unsearched += stream.len();
            route.algorithm = CollectiveImplementation::CudaWholeStep(WholeStepSite {
                cohort, sample_us_bits: observed_us.map(f64::to_bits),
                ordinal, count: sequence.len(), mode,
            });
            route.semantic_id = Some(id);
            route.transport = transport;
            // The timer observes one indivisible replay. Charge it once,
            // without inventing marginal times for individual barriers.
            route.estimated_us = if ordinal == 0 { elapsed_us } else { 0.0 };
            routes.push(route);
        }
        Ok((elapsed_us < stream_us).then_some(routes))
    }

    pub fn same_opening(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn backend(&self) -> CollectiveBackend {
        self.0.backend
    }

    pub fn calibration(&self) -> &ResolvedGroupLinkCurve {
        &self.0.calibration
    }

    /// Both widths share one pair of slots. First ask for the smallest
    /// backing that realizes both independently optimal routes. A refusal
    /// bears only on that attempt. The other offered width can still back
    /// either or both routes, even when it is the larger allocation.
    pub fn with_decoder_sums(
        mut self,
        payloads: [u64; 2],
        exact: bool,
        mut reserve: impl FnMut(u64) -> Result<u64, String>,
    ) -> Result<(Self, [f64; 2]), String> {
        let bulk = CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk);
        let [decode, prefill] = payloads.map(|bytes| self.allreduce_sum(bytes, exact));
        let mut offers = [decode?, prefill?];
        for routes in &mut offers {
            routes.order();
        }
        let preferred = payloads.into_iter().zip(&offers)
            .filter_map(|(bytes, routes)| (routes[0].algorithm() == bulk).then_some(bytes))
            .max();
        let mut failures = Vec::new();
        let mut capacity = 0;
        if let Some(first) = preferred {
            let other = payloads.into_iter().zip(&offers).find_map(|(bytes, routes)| {
                (bytes != first && (bytes > first || routes[0].algorithm() == bulk)
                    && routes.iter().any(|route| route.algorithm() == bulk)).then_some(bytes)
            });
            for bytes in std::iter::once(first).chain(other) {
                match reserve(bytes) {
                    Ok(backed) => {
                        assert!(backed >= bytes, "a granted decoder pair must cover its request");
                        capacity = backed;
                        break;
                    }
                    Err(reason) => failures.push(format!("{bytes} bytes: {reason}")),
                }
            }
        }
        let mut seconds = [0.0; 2];
        let mut sums = Vec::new();
        for (i, bytes) in payloads.into_iter().enumerate() {
            let best = offers[i].iter().find(|route| route.algorithm() != bulk || bytes <= capacity)
                .ok_or_else(|| format!("no backed decoder sum for {bytes} bytes ({})", failures.join(", ")))?;
            seconds[i] = best.estimated_us() * 1e-6;
            sums.push((bytes, exact, best.algorithm()));
        }
        std::sync::Arc::make_mut(&mut self.0).sums = sums;
        Ok((self, seconds))
    }

    /// The two workload widths reuse the same pair of physical slots.
    pub fn decoder_bulk_payload(&self) -> Option<u64> {
        self.0.sums.iter().filter_map(|&(bytes, _, algorithm)| {
            (algorithm == CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk))
                .then_some(bytes)
        }).max()
    }

    /// Enumerate live alternatives. The group admits one common publication
    /// before each rank prices its local kernels and consumer dependencies.
    pub fn alternatives(
        &self,
        op: CollectiveOp,
        ranks: &[RankId],
        payload_bytes: u64,
        exact: bool,
    ) -> Result<CollectiveFrontier, String> {
        use seismic_lang::program::ReduceOp;
        use CollectiveImplementation::*;
        let p = self.0.members.len();
        let all = ranks.len() == p
            && ranks
                .iter()
                .enumerate()
                .all(|(i, rank)| rank.0 as usize == i);
        let pair = op == CollectiveOp::SendRecv
            && ranks.len() == 2
            && ranks[0] != ranks[1]
            && ranks.iter().all(|r| (r.0 as usize) < p);
        if (op == CollectiveOp::SendRecv && !pair) || (!all && !pair) {
            return Err("collective rank order does not match opened group".into());
        }
        let mut candidates = Vec::new();
        match self.0.backend {
            CollectiveBackend::Host => {
                candidates.push((HostRankOrder, CollectiveTransport::HostStaged));
            }
            CollectiveBackend::Cuda {
                transport,
                staged_capacity,
                lossy_wire,
            } => {
                if exact && lossy_wire {
                    return Err("exact collective cannot use a narrowed wire".into());
                }
                // Stream exchange copies the full representation. The graph-only
                // packed BF16 kernel cannot satisfy this stream contract.
                if op == CollectiveOp::AllReduce(ReduceOp::Sum)
                    && !lossy_wire
                    && matches!(
                        transport,
                        CollectiveTransport::DirectP2p | CollectiveTransport::HostStaged
                    )
                {
                    // The staged reducer reads mapped host slots even on
                    // P2P-capable devices. Pairwise DMA probes cannot price it.
                    if payload_bytes <= staged_capacity
                        && self.calibration().source == LinkCalibrationSource::MeasuredGroup
                    {
                        candidates.push((CudaAllReduce(CudaExchange::Staged), CollectiveTransport::HostStaged));
                    }
                    candidates.push((CudaAllReduce(CudaExchange::Bulk), transport));
                }
                if matches!(op, CollectiveOp::AllGather | CollectiveOp::SendRecv)
                    && transport == CollectiveTransport::DirectP2p
                    && !lossy_wire
                {
                    candidates.push((CudaPeerCopy, transport));
                }
                // Host slices are an explicit candidate, never an issue-time
                // fallback when pointers or peer access prove unusable.
                if candidates.is_empty() && self.calibration().source == LinkCalibrationSource::MeasuredAuthorizedPairs {
                    candidates.push((HostRankOrder, CollectiveTransport::HostStaged));
                }
            }
        }
        let calibration = self.calibration();
        let curve = &calibration.curve;
        let mut alternatives = candidates
            .into_iter()
            .filter_map(|(algorithm, transport)| {
                let allowed = |t: &TransportCurve| {
                    t.mechanism == transport && (!exact || t.deterministic_order)
                };
                let estimated_us = if calibration.source == LinkCalibrationSource::MeasuredGroup {
                    // Stream calibration retains two forced observations in
                    // protocol order. Both can use host memory with different
                    // timings. Peer copies cannot borrow a reduction curve.
                    match algorithm {
                        CudaAllReduce(exchange) => {
                            let line = curve.stream_transport(exchange)?;
                            if !allowed(line) { return None; }
                            line.point_to_point_us(payload_bytes)
                        }
                        HostRankOrder if curve.transports.iter().all(allowed) => {
                            curve.seconds(payload_bytes) * 1e6
                        }
                        _ => return None,
                    }
                } else {
                    // Directed pairs measure one peer, never mapped staging.
                    let line = curve.transports.iter()
                        .filter(|t| allowed(t))
                        .map(|t| t.point_to_point_us(payload_bytes))
                        .min_by(f64::total_cmp)?;
                    line * if pair { 1.0 } else { (p - 1) as f64 }
                };
                (estimated_us.is_finite() && estimated_us >= 0.0).then_some((
                    algorithm,
                    transport,
                    estimated_us,
                ))
            })
            .map(|(algorithm, transport, estimated_us)| CollectiveRealization {
                target: self.clone(),
                op,
                ranks: ranks.into(),
                payload_bytes,
                exact,
                algorithm,
                transport,
                estimated_us,
                semantic_id: None,
                unsearched: 0,
            })
            .collect::<Vec<_>>();
        if op == CollectiveOp::AllReduce(ReduceOp::Sum) {
            if let Some(&(_, _, selected)) = self.0.sums.iter()
                .find(|&&(bytes, strict, _)| bytes == payload_bytes && strict == exact)
            {
                let rivals = alternatives.len().saturating_sub(1);
                alternatives.retain(|route| route.algorithm == selected);
                for route in &mut alternatives {
                    route.unsearched = rivals;
                }
            }
        }
        if alternatives.is_empty() {
            return Err(format!(
                "no calibrated executable collective for {op:?} on {:?}",
                self.0.backend
            ));
        }
        Ok(CollectiveFrontier(alternatives))
    }
}

/// Selected once at formation. Private fields prevent changing a route or
/// reassigning it to a different payload after admission.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectiveRealization {
    target: CollectiveTarget,
    op: CollectiveOp,
    ranks: std::sync::Arc<[RankId]>,
    payload_bytes: u64,
    exact: bool,
    algorithm: CollectiveImplementation,
    transport: CollectiveTransport,
    estimated_us: f64,
    // Logical site, order, write semantics and representation, independent of
    // the rank-local numbering of compiled producer nodes.
    semantic_id: Option<[u8; 32]>,
    unsearched: usize,
}

impl Eq for CollectiveRealization {}

impl std::hash::Hash for CollectiveRealization {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.target.hash(state);
        self.op.hash(state);
        self.ranks.hash(state);
        self.payload_bytes.hash(state);
        self.exact.hash(state);
        self.algorithm.hash(state);
        self.transport.hash(state);
        let us_bits = if self.estimated_us == 0.0 {
            0.0_f64.to_bits()
        } else {
            self.estimated_us.to_bits()
        };
        us_bits.hash(state);
        self.semantic_id.hash(state);
        self.unsearched.hash(state);
    }
}

impl CollectiveRealization {
    /// The graph already hashes the logical operation and rank order. The
    /// additional physical key excludes process-local reference addresses.
    pub fn physical_key(&self) -> impl Serialize + '_ {
        (
            self.target.0.as_ref(),
            self.semantic_id,
            self.algorithm,
            self.transport,
            self.estimated_us.to_bits(),
        )
    }

    pub fn op(&self) -> CollectiveOp {
        self.op
    }
    pub fn ranks(&self) -> &[RankId] {
        &self.ranks
    }
    pub fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }
    pub fn exact(&self) -> bool {
        self.exact
    }
    pub fn target(&self) -> &CollectiveTarget {
        &self.target
    }
    pub fn is_whole_step(&self) -> bool {
        matches!(self.algorithm, CollectiveImplementation::CudaWholeStep(_))
    }

    pub fn check_whole_step(
        &self,
        first: &Self,
        ordinal: usize,
        count: usize,
        mode: u32,
    ) -> Result<(), String> {
        use CollectiveImplementation::CudaWholeStep;
        let (CudaWholeStep(site), CudaWholeStep(start)) = (self.algorithm, first.algorithm) else {
            return Err("stream and graph barriers cannot share a cohort".into());
        };
        if start.ordinal != 0 || start.count != count || site.count != count
            || site.ordinal != ordinal || site.mode != mode || site.cohort != start.cohort
            || !self.target.same_opening(&first.target) || self.transport != first.transport
            || site.sample_us_bits != start.sample_us_bits || self.exact != first.exact
        {
            return Err("barrier differs from the measured whole-step sequence".into());
        }
        Ok(())
    }

    pub fn algorithm(&self) -> CollectiveImplementation {
        self.algorithm
    }
    pub fn transport(&self) -> CollectiveTransport {
        self.transport
    }
    /// Alternative transport and kernel combinations the rank-local
    /// partition cannot explore after the group commits to a protocol.
    pub fn unsearched_protocols(&self) -> usize {
        self.unsearched
    }

    pub fn estimated_us(&self) -> f64 {
        self.estimated_us
    }
    pub fn check(
        &self,
        op: CollectiveOp,
        ranks: &[RankId],
        payload_bytes: u64,
        exact: bool,
    ) -> Result<(), String> {
        if self.op != op
            || self.ranks.as_ref() != ranks
            || self.payload_bytes != payload_bytes
            || self.exact != exact
        {
            return Err("collective binding differs from the scheduled operation, ranks, payload or precision".into());
        }
        Ok(())
    }
}

/// Resolved per-hop implementation for one directed edge `(src -> dst)` of a
/// scheduled collective, preserving the exact authorized transport and any
/// host-staging buffer lease required on that edge.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DirectedHopPlan {
    pub src: Identity,
    pub dst: Identity,
    pub transport: CollectiveTransport,
    /// Live pinned host-staging buffer lease in bytes when
    /// `transport == CollectiveTransport::HostStaged`, or `None` for direct
    /// peer transports.
    pub staging_buffer_bytes: Option<u64>,
    /// Scarce memory pools charged for the live staging buffer lease.
    #[serde(default)]
    pub staging_buffer_constraints: Vec<ConstraintId>,
}

/// One authorized collective candidate priced strictly from directed
/// [`PairwiseLinks`] authorizations, retaining every directed hop's exact
/// transport and staging buffer lease.
#[derive(Clone, Debug, PartialEq)]
pub struct AuthorizedCollectiveCandidate {
    pub algorithm: CollectiveAlgorithm,
    pub summary_transport: CollectiveTransport,
    pub hop_implementations: Vec<DirectedHopPlan>,
    pub predicted_us: f64,
}

impl AuthorizedCollectiveCandidate {
    pub(super) fn local() -> Self {
        Self {
            algorithm: CollectiveAlgorithm::LocalNoOp,
            summary_transport: CollectiveTransport::HostStaged,
            hop_implementations: Vec::new(),
            predicted_us: 0.0,
        }
    }
}

/// One logical communication effect. A group curve may describe an inspection
/// without resolved endpoint identities. A directed route needs every identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollectiveRequirement {
    pub op: CollectiveOp,
    pub src: TensorId,
    pub dst: TensorId,
    pub dtype: DType,
    pub payload_bytes: u64,
    pub world_size: u32,
    pub ranks: Vec<RankId>,
    pub ordered_ranks: Vec<Identity>,
    pub memory_scope: MemoryScope,
    pub deterministic_order: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CollectiveRequirementError {
    NotACollectiveStmt,
    RankMappingMismatch { stmt_ranks: usize, ordered_ranks: usize },
    DuplicateRank(RankId),
    UnresolvedPeer,
    UnknownPayloadBytes,
}

impl CollectiveRequirement {
    pub fn from_statement(
        stmt: &Statement,
        ordered_ranks: Option<&[Identity]>,
        facts: &ValEquiv,
        precision: &PrecisionContract,
        exact_floors: &ExactFloorSet,
        provenance: &DeclaredProvenance,
    ) -> Result<Self, CollectiveRequirementError> {
        use CollectiveRequirementError::*;
        let Statement::Collective {
            op, src, dst, elem_count, dtype, ranks, peer_rank, memory_scope,
            exact_floor, precision_target, ..
        } = stmt else {
            return Err(NotACollectiveStmt);
        };
        let payload_bytes = eval_sym_with(elem_count, &|symbol| match symbol {
            SymExpr::Param(id) => facts.known_const_of(*id),
            _ => None,
        })
        .and_then(|count| count.checked_mul(dtype.bytes() as u64))
        .ok_or(UnknownPayloadBytes)?;

        let mapped = ordered_ranks.unwrap_or_default();
        let count = ranks.len().max(mapped.len()).max(1);
        let needs_peers = op.requires_peer_rank()
            || matches!(memory_scope, MemoryScope::MultiGpu | MemoryScope::System);
        let mismatch = || RankMappingMismatch {
            stmt_ranks: ranks.len().max(if needs_peers { 2 } else { 1 }),
            ordered_ranks: mapped.len(),
        };
        if (ordered_ranks.is_some() && mapped.len().max(1) != count)
            || (!ranks.is_empty() && ranks.len() != count)
            || (needs_peers && count < 2)
            || (op.requires_peer_rank() && count != 2)
        {
            return Err(mismatch());
        }
        let world_size = u32::try_from(count).map_err(|_| mismatch())?;
        for (i, rank) in ranks.iter().enumerate() {
            if ranks[..i].contains(rank) {
                return Err(DuplicateRank(*rank));
            }
        }
        // A directed send is always source first. Never silently reinterpret
        // a dynamic or contradictory peer expression as a send to rank one.
        if let Some(peer) = peer_rank {
            let destination = match peer {
                PureExpr::Const(value) => extract_nonneg_int_const(value),
                PureExpr::Val(id) => facts.known_const_of(*id),
                _ => None,
            };
            if !op.requires_peer_rank()
                || destination != Some(ranks.get(1).map_or(1, |rank| u64::from(rank.0)))
            {
                return Err(UnresolvedPeer);
            }
        }
        Ok(Self {
            op: *op,
            src: *src,
            dst: *dst,
            dtype: *dtype,
            payload_bytes,
            world_size,
            ranks: ranks.clone(),
            ordered_ranks: mapped.to_vec(),
            memory_scope: *memory_scope,
            deterministic_order: exact_floors.requires_exact(
                precision, *exact_floor, precision_target.as_ref(), provenance,
            ),
        })
    }

    pub(super) fn admits_group_route(&self, curve: &LinkCurve) -> bool {
        self.world_size <= curve.max_world_size && curve.validate().is_ok()
            && curve.transports.iter().any(|line| {
                line.collective_times_us(
                    self.op, self.payload_bytes, self.world_size, self.deterministic_order,
                ).any(|(_, time)| time.is_ok())
            })
    }

    /// Check that at least one complete directed topology exists. Keep the
    /// alternatives factored until the provider needs the concrete routes.
    pub(super) fn admits_directed_route(&self, links: &PairwiseLinks) -> bool {
        self.world_size == 1 || algorithms(self.op).iter().any(|&algorithm| {
            DirectedExchange::for_algorithm(self, algorithm, links).is_ok()
        })
    }
}

fn algorithms(op: CollectiveOp) -> &'static [CollectiveAlgorithm] {
    use CollectiveAlgorithm::*;
    match op {
        CollectiveOp::SendRecv => &[PointToPoint],
        _ => &[DirectAllToAll, RecursiveHalvingDoubling, Ring],
    }
}

/// Consecutive groups of simultaneous transfers form a stage. Every choice of
/// one transport per hop is an alternative, including asymmetric staging.
struct DirectedExchange {
    choices: Vec<Vec<(DirectedHopPlan, f64)>>,
    stage_width: usize,
    passes: usize,
}

impl DirectedExchange {
    fn for_algorithm(
        requirement: &CollectiveRequirement,
        algorithm: CollectiveAlgorithm,
        links: &PairwiseLinks,
    ) -> Result<Self, &'static str> {
        use CollectiveAlgorithm::*;
        let ranks = &requirement.ordered_ranks;
        let p = ranks.len();
        if p < 2 || p != requirement.world_size as usize {
            return Err("missing directed rank mapping");
        }
        let op = requirement.op;
        let exact = requirement.deterministic_order;
        if exact && op.reduce_op().is_some()
            && !algorithm.preserves_deterministic_order(requirement.world_size)
        {
            return Err("non-deterministic peer reduction order");
        }
        let bytes = requirement.payload_bytes;
        let mut choices = Vec::new();
        let mut push = |from: usize, to: usize, size: u64| -> Result<(), &'static str> {
            let path = links.authorized_path(&ranks[from], &ranks[to])
                .ok_or("missing authorized directed edge")?;
            let prices = if algorithm == DirectAllToAll {
                if !path.ops.authorizes_transport(CollectiveTransport::DirectP2p) {
                    return Err("direct exchange requires remote access on every edge");
                }
                let mut prices = Vec::new();
                for peer in &path.peer_transports {
                    let line = peer.at(size);
                    line.validate().map_err(|_| "invalid peer curve")?;
                    if let Ok(us) = line.direct_exchange_us(op, size, requirement.world_size, exact) {
                        prices.push((line.mechanism, us));
                    }
                }
                prices
            } else {
                path.collective_hop_prices(size, algorithm, exact)
                    .map_err(|_| "invalid transport curve")?
            };
            let mut edge = Vec::with_capacity(prices.len());
            for (transport, us) in prices {
                let staging = if transport == CollectiveTransport::HostStaged {
                    Some(path.host_staged.as_ref().expect("authorized staging has a lease"))
                } else {
                    None
                };
                let hop = DirectedHopPlan {
                    src: path.from.clone(),
                    dst: path.to.clone(),
                    transport,
                    staging_buffer_bytes: staging.map(|s| s.pinned_buffer_bytes),
                    staging_buffer_constraints: staging.map_or_else(Vec::new, |s| s.buffer_constraints.clone()),
                };
                edge.push((hop, us));
            }
            if edge.is_empty() {
                return Err("no authorized transport on a required directed edge");
            }
            choices.push(edge);
            Ok(())
        };
        let passes = if matches!(op, CollectiveOp::AllReduce(_)) { 2 } else { 1 };
        let (stage_width, passes) = match algorithm {
            PointToPoint if p == 2 => {
                push(0, 1, bytes)?;
                (1, 1)
            }
            PointToPoint => return Err("SendRecv needs two ordered ranks"),
            DirectAllToAll => {
                for i in 0..p {
                    for j in 0..p {
                        if i != j {
                            push(i, j, bytes)?;
                        }
                    }
                }
                (p * (p - 1), 1)
            }
            RecursiveHalvingDoubling => {
                if !p.is_power_of_two() {
                    return Err("recursive exchange needs a power-of-two group");
                }
                for stage in 0..p.trailing_zeros() {
                    let chunk = bytes.div_ceil(1_u64 << (stage + 1));
                    for i in 0..p {
                        push(i, i ^ (1 << stage), chunk)?;
                    }
                }
                (p, passes)
            }
            Ring => {
                let chunk = bytes.div_ceil(p as u64);
                for i in 0..p {
                    push(i, (i + 1) % p, chunk)?;
                }
                (p, passes * (p - 1))
            }
            LocalNoOp => unreachable!("local identity has no directed hops"),
        };
        Ok(Self { choices, stage_width, passes })
    }

    fn append_routes(
        self,
        algorithm: CollectiveAlgorithm,
        candidates: &mut Vec<AuthorizedCollectiveCandidate>,
    ) {
        // A mixed-radix counter avoids intermediate cross products and a
        // recursive call stack proportional to the number of directed edges.
        let mut indices = vec![0; self.choices.len()];
        loop {
            let mut hops = Vec::with_capacity(indices.len());
            let mut service_us = 0.0;
            let mut bottleneck = 0.0_f64;
            for (i, edge) in self.choices.iter().enumerate() {
                let (hop, time) = &edge[indices[i]];
                hops.push(hop.clone());
                bottleneck = bottleneck.max(*time);
                if (i + 1) % self.stage_width == 0 {
                    service_us += bottleneck;
                    bottleneck = 0.0;
                }
            }
            // A summary is for diagnostics. Each hop owns its concrete route.
            let summary_transport = if hops.iter().any(|h| h.transport == CollectiveTransport::HostStaged) {
                CollectiveTransport::HostStaged
            } else {
                hops[0].transport
            };
            candidates.push(AuthorizedCollectiveCandidate {
                algorithm,
                summary_transport,
                hop_implementations: hops,
                predicted_us: self.passes as f64 * service_us,
            });
            if !indices.iter_mut().zip(&self.choices).rev().any(|(i, edge)| {
                *i = (*i + 1) % edge.len();
                *i != 0
            }) {
                break;
            }
        }
    }
}

/// Expand directed alternatives for inspection. The global partition owns
/// selection, including any trade between transfer time and staging demand.
pub fn enumerate_authorized_collective_candidates(
    requirement: &CollectiveRequirement,
    links: &PairwiseLinks,
) -> (Vec<AuthorizedCollectiveCandidate>, Vec<String>) {
    if requirement.world_size == 1 {
        return (vec![AuthorizedCollectiveCandidate::local()], Vec::new());
    }
    let mut candidates = Vec::new();
    let mut rejected = Vec::new();
    for &algorithm in algorithms(requirement.op) {
        match DirectedExchange::for_algorithm(requirement, algorithm, links) {
            Ok(exchange) => exchange.append_routes(algorithm, &mut candidates),
            Err(reason) => rejected.push(format!("{algorithm:?} rejected: {reason}")),
        }
    }
    (candidates, rejected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::program::ReduceOp;
    use seismic_topology::{BackendName, PhysicalIdentity};

    fn gpu_id(tag: u8) -> Identity {
        Identity {
            physical: PhysicalIdentity::Uuid([tag; 16]),
            backend: BackendName::Cuda,
            driver: "cuda 12080".into(),
        }
    }

    #[test]
    fn whole_step_prices_once_and_binds_every_site_to_the_measured_sequence() {
        let target = CollectiveTarget::new(
            vec![gpu_id(1), gpu_id(2)],
            CollectiveBackend::Cuda {
                transport: CollectiveTransport::DirectP2p, staged_capacity: 0, lossy_wire: false,
            },
            ResolvedGroupLinkCurve {
                curve: LinkCurve::from_transports(vec![TransportCurve {
                    mechanism: CollectiveTransport::DirectP2p, latency_us: 10.0,
                    bandwidth_gb_s: 20.0, deterministic_order: true,
                }], 2),
                source: LinkCalibrationSource::MeasuredAuthorizedPairs,
                shared_contention_domains: Vec::new(),
            },
        ).unwrap();
        let select = |cohort, time| target.select_whole_step(
            &[(32, 1, [1; 32]), (64, 2, [2; 32])], true, [cohort; 32],
            CollectiveTransport::DirectP2p, [time, time * 3.0, time / 2.0],
        );
        let routes = select(1, 12.0).unwrap().unwrap();
        assert_eq!(routes.iter().map(|r| r.estimated_us()).sum::<f64>(), 12.0);
        routes[1].check_whole_step(&routes[0], 1, 2, 2).unwrap();
        assert!(routes[1].check_whole_step(&routes[0], 0, 2, 2).is_err());
        assert!(routes[1].check_whole_step(&routes[0], 1, 2, 1).is_err());
        assert!(routes[1].check_whole_step(&routes[0], 1, 1, 2).is_err());
        assert!(routes[1].check_whole_step(&select(2, 12.0).unwrap().unwrap()[0], 1, 2, 2).is_err());
        assert!(select(1, 24.0).unwrap().is_none());
        assert!(select(1, f64::NAN).is_err());
    }

    #[test]
    fn opened_collective_rejects_unimplemented_transports_and_pins_rank_order() {
        use CollectiveImplementation::*;
        let p2p = CollectiveTransport::DirectP2p;
        let ring = CollectiveTransport::RingDma;
        let backend = CollectiveBackend::Cuda {
            transport: p2p,
            staged_capacity: 1024,
            lossy_wire: false,
        };
        let line = |mechanism, latency_us| TransportCurve {
            mechanism,
            latency_us,
            bandwidth_gb_s: 10.0,
            deterministic_order: true,
        };
        let open = |lines| {
            CollectiveTarget::new(
                vec![gpu_id(1), gpu_id(2)],
                backend,
                ResolvedGroupLinkCurve {
                    curve: LinkCurve::from_transports(lines, 2),
                    source: LinkCalibrationSource::MeasuredAuthorizedPairs,
                    shared_contention_domains: Vec::new(),
                },
            )
            .unwrap()
        };
        let op = CollectiveOp::AllReduce(ReduceOp::Sum);
        let ranks = [RankId(0), RankId(1)];
        let reversed = [RankId(1), RankId(0)];
        let unsupported = open(vec![line(ring, 0.1)]);
        assert!(unsupported.alternatives(op, &ranks, 16, true).is_err());
        let mixed = open(vec![line(ring, 0.1), line(p2p, 5.0)]);
        assert!(mixed.alternatives(op, &reversed, 16, true).is_err());
        assert!(mixed.alternatives(op, &[RankId(0)], 16, true).is_err());
        let available = mixed.alternatives(op, &ranks, 1024, true).unwrap();
        let direct = available.only().expect("pairwise P2P cannot authorize mapped host slots");
        assert_eq!(direct.algorithm(), CudaAllReduce(CudaExchange::Bulk));
        assert_eq!(direct.transport(), p2p);
        assert!(direct.estimated_us() >= 5.0);
        assert!(direct.check(op, &reversed, 1024, true).is_err());
        assert!(direct.check(op, &ranks, 1024, false).is_err());
        let bulk = mixed.alternatives(op, &ranks, 1028, true).unwrap();
        assert_eq!(bulk.len(), 1);
        assert_eq!(bulk[0].algorithm(), CudaAllReduce(CudaExchange::Bulk));
        let peer = mixed.alternatives(CollectiveOp::SendRecv, &reversed, 1028, true).unwrap();
        assert_eq!(peer.len(), 1);
        assert_eq!(peer[0].algorithm(), CudaPeerCopy);
    }

    #[test]
    fn decoder_backing_refusal_is_local_to_the_request_and_opening() {
        // Bulk is faster for the decode width only. The independently
        // offered prefill allocation can still hold the decode exchange.
        let fresh = || CollectiveTarget::new(
            vec![gpu_id(1), gpu_id(2)],
            CollectiveBackend::Cuda {
                transport: CollectiveTransport::DirectP2p,
                staged_capacity: 1 << 22,
                lossy_wire: false,
            },
            ResolvedGroupLinkCurve {
                curve: LinkCurve::from_transports(vec![
                    TransportCurve {
                        mechanism: CollectiveTransport::HostStaged,
                        latency_us: 100.0, bandwidth_gb_s: 100.0, deterministic_order: true,
                    },
                    TransportCurve {
                        mechanism: CollectiveTransport::DirectP2p,
                        latency_us: 1.0, bandwidth_gb_s: 10.0, deterministic_order: true,
                    },
                ], 2),
                source: LinkCalibrationSource::MeasuredGroup,
                shared_contention_domains: Vec::new(),
            },
        ).unwrap();
        let widths = [512 << 10, 2 << 20];
        let mut attempted = Vec::new();
        let (backed, seconds) = fresh().with_decoder_sums(widths, true, |bytes| {
            attempted.push(bytes);
            if bytes == widths[0] { Err("fragmented".into()) } else { Ok(bytes) }
        }).unwrap();
        assert_eq!(attempted, widths);
        assert_eq!(backed.decoder_bulk_payload(), Some(widths[0]));
        let (_, fresh_seconds) = fresh().with_decoder_sums(widths, true, |bytes| {
            assert_eq!(bytes, widths[0]);
            Ok(bytes)
        }).unwrap();
        assert_eq!(fresh_seconds, seconds);
        let mut attempts = 0;
        let (staged, _) = fresh().with_decoder_sums([widths[0]; 2], true, |_| {
            attempts += 1;
            Err("event allocation".into())
        }).unwrap();
        assert_eq!(attempts, 1);
        assert_eq!(staged.decoder_bulk_payload(), None);
        let refusal = fresh().with_decoder_sums([8 << 20; 2], true, |_| Err("table mapping".into()));
        assert!(refusal.unwrap_err().contains("table mapping"));
    }

    #[test]
    fn measured_bulk_exchange_can_win_while_the_staged_payload_still_fits() {
        let transport = CollectiveTransport::DirectP2p;
        let line = |latency_us, bandwidth_gb_s| TransportCurve {
            mechanism: transport,
            latency_us,
            bandwidth_gb_s,
            deterministic_order: true,
        };
        let group = |lossy_wire| {
            CollectiveTarget::new(
                vec![gpu_id(1), gpu_id(2)],
                CollectiveBackend::Cuda {
                    transport,
                    staged_capacity: 1 << 20,
                    lossy_wire,
                },
                ResolvedGroupLinkCurve {
                    curve: LinkCurve::from_transports(vec![
                        TransportCurve { mechanism: CollectiveTransport::HostStaged, ..line(1.0, 1.0) },
                        line(10.0, 10.0),
                    ], 2),
                    source: LinkCalibrationSource::MeasuredGroup,
                    shared_contention_domains: Vec::new(),
                },
            )
            .unwrap()
        };
        let target = group(false);
        let op = CollectiveOp::AllReduce(ReduceOp::Sum);
        let ranks = [RankId(0), RankId(1)];
        let small = target.alternatives(op, &ranks, 64, true).unwrap();
        let large = target.alternatives(op, &ranks, 64 << 10, true).unwrap();
        assert_eq!(small.len(), 2);
        assert_eq!(large.len(), 2);
        assert_eq!(small[0].algorithm(), CollectiveImplementation::CudaAllReduce(CudaExchange::Staged));
        assert_eq!(large[1].algorithm(), CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk));
        assert!(small[0].estimated_us() < small[1].estimated_us());
        assert!(large[0].estimated_us() > large[1].estimated_us());
        assert!(group(true).alternatives(op, &ranks, 64, true).is_err());

        let (bound, seconds) = group(false).with_decoder_sums([64, 64 << 10], true, Ok).unwrap();
        let denied = bound.decoder_bulk_payload();
        assert_eq!(denied, Some(64 << 10));
        let (retry, repriced) = group(false).with_decoder_sums([64, 64 << 10], true, |bytes| {
            assert_eq!(Some(bytes), denied);
            Err("transient".into())
        }).unwrap();
        assert_eq!(retry.decoder_bulk_payload(), None);
        assert_eq!(repriced[1], large[0].estimated_us() * 1e-6);
        assert!(repriced[1] > seconds[1]);
        // Both prefer bulk. If the wider pair fails, keep bulk only at
        // the width actually covered by the second, successful pair.
        let widths = [512 << 10, 1 << 20];
        let mut attempted = Vec::new();
        let (partial, times) = group(false).with_decoder_sums(widths, true, |bytes| {
            attempted.push(bytes);
            if bytes == widths[1] { Err("second slot refused".into()) } else { Ok(bytes) }
        }).unwrap();
        assert_eq!(attempted, [widths[1], widths[0]]);
        assert_eq!(partial.decoder_bulk_payload(), Some(widths[0]));
        let decode = partial.allreduce_sum(widths[0], true).unwrap();
        assert_eq!(decode[0].algorithm(), CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk));
        assert_eq!(times[0], decode[0].estimated_us() * 1e-6);
        let staged = partial.allreduce_sum(widths[1], true).unwrap();
        assert_eq!(staged[0].algorithm(), CollectiveImplementation::CudaAllReduce(CudaExchange::Staged));
        assert_eq!(times[1], staged[0].estimated_us() * 1e-6);
        // A successful smaller request can still cover the refused
        // width through the allocator's minimum or granularity.
        let rounded = [64 << 10, 128 << 10];
        let (recovered, _) = group(false).with_decoder_sums(rounded, true, |bytes| {
            if bytes == rounded[1] { Err("mapping".into()) } else { Ok(256 << 10) }
        }).unwrap();
        assert_eq!(recovered.decoder_bulk_payload(), Some(rounded[1]));
        assert!(!bound.same_opening(&retry));
        for (bytes, expected, time) in [(64, &small[0], seconds[0]), (64 << 10, &large[1], seconds[1])] {
            let planned = bound.alternatives(op, &ranks, bytes, true).unwrap();
            assert_eq!(planned.len(), 1);
            assert_eq!(planned[0].algorithm(), expected.algorithm());
            assert_eq!(planned[0].estimated_us() * 1e-6, time);
            assert_eq!(planned[0].unsearched_protocols(), 1);
            assert!(planned.select_for_group([0; 32], |_| Err("slot unavailable".into())).is_err());
        }
        assert_eq!(bound.alternatives(op, &ranks, 64, false).unwrap().len(), 2);
        assert_eq!(bound.alternatives(op, &ranks, 128, true).unwrap().len(), 2);
    }
}
