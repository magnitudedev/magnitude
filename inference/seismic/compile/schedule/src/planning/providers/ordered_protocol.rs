//! Vertical provider for `ScheduledOpKind::{Collective, Protocol, OrderedRegion}`.
//!
//! Single owner for:
//! 1. **Protocol (`propose_protocol_frontier`)**: ring / host-poll protocol legality
//!    (explicitly rejecting non-ring system atomics, enforcing `BindRequirement::RingSlotLayout`
//!    and acyclic `ProtocolGraph` ordering, emitting `DerivedFenceScope::Device` where required).
//! 2. **Collective (`propose_collective_frontier`)**: pricing collective algorithms
//!    (`Ring`, `Tree`, `Direct`) against `DeviceSpec` + `LinkCurve` via
//!    [`evaluate_physical_candidates`] and emitting required staging [`LocalTempRequest`]s
//!    through [`solve_launch_local_layout`].
//! 3. **OrderedRegion (`propose_ordered_region_frontier`)**: explicitly modeling deliberate
//!    serial / exact / data-dependent `SeqFor` / `While` regions with a recorded
//!    [`OrderedRegionReason`] (`ExactPrecisionRequired`, `DataDependentWhile`,
//!    `SideEffectingOrder`), preserving exact CPU/reference semantics and never silently
//!    downgrading without an explicit reason for `OriginLaunchManifest`.

mod control;

use std::fmt;

use seismic_measure::links::{
    CollectiveAlgorithm, LinkCurve, LinkCurveSelectError, LinkTransportKind as CollectiveTransport,
    PairwiseLinks,
};
use seismic_lang::program::{CollectiveOp, MemoryScope};
use seismic_loop_ir::compute::{MemoryEffect, PublishScope};
use seismic_loop_ir::{SymExpr, TensorId};
use seismic_operand::BindRequirement;
use seismic_topology::Identity;

use crate::TensorBindRequirement;
use crate::planner::{CandidateEligibility, PhysicalCandidateSpec};
use crate::scratch::{
    solve_launch_local_layout, DerivedFence, DerivedFenceScope,
    LocalTempRequest, ParticipantKind, ValueReplicationScope,
};
use crate::planning::collective::{
    enumerate_authorized_collective_candidates, AuthorizedCollectiveCandidate, DirectedHopPlan,
    CollectiveRequirement,
};
use crate::planning::plan_graph::{
    OrderedRegionSemantics, ScheduledOrderedRegion, ScheduledOp, ScheduledOpKind,
};
use crate::planning::protocol::{
    verify_protocol_graph_acyclic, ProtocolGraphError, ProtocolGraph, ProtocolNodeId,
    ProtocolOp,
};
use crate::planning::providers::{
    score_alternative_locally, ArenaId, ContinuationSignature, EffectBarrierContract,
    ExecutableAlternative, ExecutionPhaseSpec, FeasibleFrontier, FrontierAlternative, OrderedProtocolPayload,
    ProviderAlternativeId, ProviderPlanContext, TypedOpExecutionPayload,
};
use crate::planning::region_compose::ProofObligation;

pub const PROVIDER_NAME_PROTOCOL: &str = "ordered_protocol::protocol";
pub const PROVIDER_NAME_COLLECTIVE: &str = "ordered_protocol::collective";
pub const PROVIDER_NAME_ORDERED_REGION: &str = "ordered_protocol::ordered_region";

/// Hard error returned by the `ordered_protocol` vertical provider when an op
/// violates protocol legality, collective link constraints, local layout caps,
/// or lacks an explicit ordering reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderedProtocolProviderError {
    UnexpectedOpKind {
        expected: &'static str,
        found: &'static str,
    },
    NonRingSystemAtomicForbidden {
        target: String,
        tensor: TensorId,
        detail: String,
    },
    ProtocolGraphInvalid(ProtocolGraphError),
    ProtocolNodeMissing {
        node_id: ProtocolNodeId,
    },
    ProtocolNodeInvariantViolation {
        node_id: ProtocolNodeId,
        detail: String,
    },
    InvalidRingSlotSpec {
        detail: String,
    },
    CollectiveLinkError(LinkCurveSelectError),
    CollectiveRankMappingMismatch {
        stmt_ranks: usize,
        ordered_ranks: usize,
    },
    LocalLayoutFailed {
        variant_id: String,
        detail: String,
    },
    CandidateEvaluationFailed {
        detail: String,
    },
    NoExplicitOrderedReason {
        origin: String,
    },
}

impl fmt::Display for OrderedProtocolProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedOpKind { expected, found } => {
                write!(f, "expected {expected} op, found {found}")
            }
            Self::NonRingSystemAtomicForbidden {
                target,
                tensor,
                detail,
            } => write!(
                f,
                "non-ring system atomic on {tensor:?} forbidden on target '{target}': {detail}"
            ),
            Self::ProtocolGraphInvalid(err) => {
                write!(f, "protocol graph verification failed: {err:?}")
            }
            Self::ProtocolNodeMissing { node_id } => {
                write!(f, "protocol node {node_id:?} not found in ProtocolGraph")
            }
            Self::ProtocolNodeInvariantViolation { node_id, detail } => {
                write!(f, "protocol node {node_id:?} invariant violated: {detail}")
            }
            Self::InvalidRingSlotSpec { detail } => {
                write!(f, "invalid ring slot specification: {detail}")
            }
            Self::CollectiveLinkError(err) => {
                write!(f, "collective link curve error: {err:?}")
            }
            Self::CollectiveRankMappingMismatch {
                stmt_ranks,
                ordered_ranks,
            } => write!(
                f,
                "collective rank mapping mismatch: statement expects {stmt_ranks} ranks, got {ordered_ranks} ordered_ranks"
            ),
            Self::LocalLayoutFailed { variant_id, detail } => {
                write!(
                    f,
                    "local layout solve failed for '{variant_id}': {detail}"
                )
            }
            Self::CandidateEvaluationFailed { detail } => {
                write!(f, "physical candidate evaluation failed: {detail}")
            }
            Self::NoExplicitOrderedReason { origin } => write!(
                f,
                "ordered region '{origin}' has no explicit serial reason \
                 (ExactPrecisionRequired, DataDependentWhile, or SideEffectingOrder); \
                 refusing silent downgrade"
            ),
        }
    }
}

impl std::error::Error for OrderedProtocolProviderError {}

impl From<ProtocolGraphError> for OrderedProtocolProviderError {
    fn from(err: ProtocolGraphError) -> Self {
        Self::ProtocolGraphInvalid(err)
    }
}

impl From<LinkCurveSelectError> for OrderedProtocolProviderError {
    fn from(err: LinkCurveSelectError) -> Self {
        Self::CollectiveLinkError(err)
    }
}

fn op_kind_label(kind: &ScheduledOpKind) -> &'static str {
    match kind {
        ScheduledOpKind::Contract { .. } => "Contract",
        ScheduledOpKind::Reduce(_) => "Reduce",
        ScheduledOpKind::Scan(_) => "Scan",
        ScheduledOpKind::Map(_) => "Map",
        ScheduledOpKind::IndexedAccess(_) => "IndexedAccess",
        ScheduledOpKind::OrderedRegion(_) => "OrderedRegion",
        ScheduledOpKind::Collective { .. } => "Collective",
        ScheduledOpKind::Protocol { .. } => "Protocol",
    }
}

// ============================================================================
// 1. Protocol (Ring / Host-Poll / Publish) Vertical Provider
// ============================================================================

/// Physical ring-slot layout metadata required to emit `BindRequirement::RingSlotLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingSlotSpec {
    pub tensor: TensorId,
    pub align_bytes: u32,
    pub contiguous: bool,
    pub min_bytes: u64,
}

/// System-scope atomic site observed inside a protocol operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemAtomicSite {
    pub tensor: TensorId,
    /// `true` iff the target tensor is a verified ring-slot (`StorageAccess::Awaited`).
    pub is_ring_slot: bool,
}

/// Typed protocol legality input consumed by [`propose_protocol_frontier`].
#[derive(Clone, Copy, Debug)]
pub struct ProtocolSpec<'a> {
    pub protocol_graph: &'a ProtocolGraph,
    /// Whether the target backend supports in-dispatch host polling (e.g. Metal/CUDA)
    /// vs requiring submission-boundary splitting (e.g. Vulkan SPIR-V).
    pub supports_in_dispatch_host_poll: bool,
    pub ring_slots: &'a [RingSlotSpec],
    pub system_atomics: &'a [SystemAtomicSite],
}

/// Realized execution mode selected by [`propose_protocol_frontier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProtocolExecutionMode {
    /// Target supports in-dispatch host polling on verified ring slots.
    InDispatchHostPoll,
    /// Target lacks in-dispatch host polling; verified ring-protocol atomics are
    /// split onto the submission boundary with `DerivedFenceScope::Device`.
    SubmissionBoundarySplit,
    /// Device/cross-step publish or protocol-level collective visibility boundary.
    DevicePublish,
}

/// Frontier output returned by [`propose_protocol_frontier`].
#[derive(Clone, Debug)]
pub struct ProtocolFrontierResult {
    pub frontier: FeasibleFrontier,
    pub mode: ProtocolExecutionMode,
    pub topo_order: Vec<ProtocolNodeId>,
}

fn is_ring_protocol_op(op: &ProtocolOp) -> bool {
    matches!(
        op,
        ProtocolOp::RingSignal { .. }
            | ProtocolOp::RingAwait { .. }
            | ProtocolOp::RingStream { .. }
            | ProtocolOp::RingPeek { .. }
            | ProtocolOp::RingRetire { .. }
            | ProtocolOp::RingDrain { .. }
    )
}

fn required_payload_ring_tensors(op: &ProtocolOp) -> &[TensorId] {
    match op {
        ProtocolOp::RingSignal {
            payload_tensors, ..
        } => payload_tensors.as_slice(),
        ProtocolOp::RingAwait { .. }
        | ProtocolOp::RingStream { .. }
        | ProtocolOp::RingPeek { .. }
        | ProtocolOp::RingRetire { .. }
        | ProtocolOp::RingDrain { .. }
        | ProtocolOp::Publish { .. }
        | ProtocolOp::Collective { .. } => &[],
    }
}

/// A device visibility edge orders issues. Batch-local publication emits a
/// release store, and a completed issue makes its effects visible to the
/// successor. Only a threadgroup rendezvous consumes CTA barrier service.
fn workgroup_barriers(fences: &[DerivedFence]) -> crate::planner::EventDemand {
    crate::planner::EventDemand::Exact(
        fences.iter().filter(|f| f.scope == DerivedFenceScope::Threadgroup).count() as u64,
    )
}

/// Single-owner vertical provider for `ScheduledOpKind::Protocol`.
///
/// Enforces:
/// 1. Acyclic `ProtocolGraph` ordering via [`verify_protocol_graph_acyclic`] and
///    exact node presence + `RingPeek` acquire/no-CSE/no-LICM invariants.
/// 2. Ring / host-poll protocol legality: explicitly rejects any non-ring
///    system-scope atomic (never silently demoting arbitrary system atomics).
/// 3. Mandatory `BindRequirement::RingSlotLayout` and `ProofObligation::AlignedOrigin`
///    for payload-carrying ring ops and any explicitly supplied ring-slot bindings
///    (payload-free control/epoch ring ops compose legally without payload slot specs).
/// 4. Explicit `DerivedFenceScope::Device` where device/host visibility is required,
///    paired with [`solve_launch_local_layout`] and [`evaluate_physical_candidates`].
pub fn propose_protocol_frontier(
    op: &ScheduledOp,
    spec: &ProtocolSpec<'_>,
    ctx: &ProviderPlanContext<'_>,
) -> Result<ProtocolFrontierResult, OrderedProtocolProviderError> {
    let ScheduledOpKind::Protocol {
        node_id,
        op: proto_op,
    } = &op.kind
    else {
        return Err(OrderedProtocolProviderError::UnexpectedOpKind {
            expected: "Protocol",
            found: op_kind_label(&op.kind),
        });
    };

    // 1. Verify acyclic protocol graph ordering and node integrity.
    let topo_order = verify_protocol_graph_acyclic(
        spec.protocol_graph.nodes.len(),
        &spec.protocol_graph.edges,
    )?;
    let node = spec
        .protocol_graph
        .nodes
        .get(node_id.0)
        .filter(|n| n.id == *node_id)
        .ok_or(OrderedProtocolProviderError::ProtocolNodeMissing { node_id: *node_id })?;
    if &node.op != proto_op {
        return Err(OrderedProtocolProviderError::ProtocolNodeInvariantViolation {
            node_id: *node_id,
            detail: format!(
                "ProtocolGraph node op ({:?}) disagrees with ScheduledOp ({:?})",
                node.op, proto_op
            ),
        });
    }
    if matches!(proto_op, ProtocolOp::RingPeek { .. })
        && (node.memory_effect != MemoryEffect::AcquireRead
            || !node.forbid_cse
            || !node.forbid_licm_hoist)
    {
        return Err(OrderedProtocolProviderError::ProtocolNodeInvariantViolation {
            node_id: *node_id,
            detail: "RingPeek must carry MemoryEffect::AcquireRead with forbid_cse and forbid_licm_hoist"
                .to_string(),
        });
    }

    // 2. Reject any non-ring system-scope atomic (fail-closed; never blindly demote).
    for site in spec.system_atomics {
        if !site.is_ring_slot {
            return Err(OrderedProtocolProviderError::NonRingSystemAtomicForbidden {
                target: crate::planning::device_display_name(ctx.device),
                tensor: site.tensor,
                detail: if spec.supports_in_dispatch_host_poll {
                    "protocol provider admits only verified ring-slot system atomics".to_string()
                } else {
                    "non-ring SyncScope::System atomic is forbidden on non-in-dispatch-host-poll target"
                        .to_string()
                },
            });
        }
    }

    // 3. Enforce RingSlotLayout BindRequirement and alignment proofs.
    // Control-only ring ops (`RingSignal { payload_tensors: [] }`, `RingAwait`,
    // `RingStream`, `RingPeek`, `RingRetire`, `RingDrain`) operate on a
    // `RingId` descriptor rather than inline payload tensors and compose
    // legally with `ring_slots: &[]` (any explicitly supplied `RingSlotSpec`
    // is still validated and lowered into `BindRequirement::RingSlotLayout` +
    // `ProofObligation::AlignedOrigin`). Payload-carrying `RingSignal` ops
    // require a `RingSlotSpec` for every payload tensor.
    let origin_str = format!(
        "protocol_n{}_e{}_s{}",
        node_id.0, op.origin.entry_instance.0, op.origin.stmt_id.0
    );
    let is_ring = is_ring_protocol_op(proto_op);
    let required_payload_tensors = required_payload_ring_tensors(proto_op);
    if !required_payload_tensors.is_empty() && spec.ring_slots.is_empty() {
        return Err(OrderedProtocolProviderError::InvalidRingSlotSpec {
            detail: format!(
                "ring protocol op {:?} requires at least one RingSlotSpec for BindRequirement::RingSlotLayout",
                proto_op
            ),
        });
    }
    for &payload_tensor in required_payload_tensors {
        if !spec.ring_slots.iter().any(|s| s.tensor == payload_tensor) {
            return Err(OrderedProtocolProviderError::InvalidRingSlotSpec {
                detail: format!(
                    "ring protocol op {:?} payload tensor {:?} missing RingSlotSpec for BindRequirement::RingSlotLayout",
                    proto_op, payload_tensor
                ),
            });
        }
    }

    let mut bind_requirements = Vec::with_capacity(spec.ring_slots.len());
    let mut proof_obligations: Vec<ProofObligation> = Vec::with_capacity(spec.ring_slots.len());
    let mut total_ring_bytes: u64 = 0;

    for slot in spec.ring_slots {
        if !slot.contiguous {
            return Err(OrderedProtocolProviderError::InvalidRingSlotSpec {
                detail: format!(
                    "ring slot {:?} must be contiguous for BindRequirement::RingSlotLayout",
                    slot.tensor
                ),
            });
        }
        if slot.align_bytes < 8 || !slot.align_bytes.is_power_of_two() {
            return Err(OrderedProtocolProviderError::InvalidRingSlotSpec {
                detail: format!(
                    "ring slot {:?} align_bytes ({}) must be a power of two >= 8",
                    slot.tensor, slot.align_bytes
                ),
            });
        }
        if slot.min_bytes == 0 {
            return Err(OrderedProtocolProviderError::InvalidRingSlotSpec {
                detail: format!("ring slot {:?} min_bytes must be > 0", slot.tensor),
            });
        }
        bind_requirements.push(TensorBindRequirement {
            tensor: slot.tensor,
            requirement: BindRequirement::RingSlotLayout {
                align_bytes: slot.align_bytes,
                contiguous: slot.contiguous,
                min_bytes: slot.min_bytes,
            },
        });
        proof_obligations.push(ProofObligation::AlignedOrigin {
            origin: origin_str.clone(),
            tensor: slot.tensor,
            align_bytes: slot.align_bytes,
        });
        total_ring_bytes = total_ring_bytes.saturating_add(slot.min_bytes);
    }

    // 4. Determine protocol execution mode and required DerivedFenceScope::Device.
    let (mode, variant_id, needs_device_fence, fence_reason, rejected_reasons) = match proto_op {
        ProtocolOp::Publish {
            scope: PublishScope::CrossStep,
            ..
        } => (
            ProtocolExecutionMode::DevicePublish,
            "protocol_publish_cross_step".to_string(),
            true,
            "PublishScope::CrossStep requires device-wide visibility fence".to_string(),
            Vec::new(),
        ),
        ProtocolOp::Publish {
            scope: PublishScope::BatchLocal,
            ..
        } => {
            let needs_fence = op.effects.memory_effect != MemoryEffect::Pure;
            (
                ProtocolExecutionMode::DevicePublish,
                "protocol_publish_batch_local".to_string(),
                needs_fence,
                "PublishScope::BatchLocal release visibility across launches".to_string(),
                Vec::new(),
            )
        }
        ProtocolOp::Collective { memory_scope, .. } => {
            let needs_fence = matches!(
                memory_scope,
                MemoryScope::Device | MemoryScope::MultiGpu | MemoryScope::System
            );
            (
                ProtocolExecutionMode::DevicePublish,
                "protocol_collective_barrier".to_string(),
                needs_fence,
                format!("protocol collective scope {memory_scope:?} requires device fence"),
                Vec::new(),
            )
        }
        _ if is_ring => {
            if spec.supports_in_dispatch_host_poll {
                (
                    ProtocolExecutionMode::InDispatchHostPoll,
                    "protocol_ring_in_dispatch_poll".to_string(),
                    true,
                    format!(
                        "ring protocol {:?} requires device visibility fence for host/device coherency",
                        proto_op
                    ),
                    Vec::new(),
                )
            } else {
                (
                    ProtocolExecutionMode::SubmissionBoundarySplit,
                    "protocol_ring_submission_split".to_string(),
                    true,
                    format!(
                        "ring protocol {:?} split to submission boundary on non-host-poll target '{}'",
                        proto_op,
                        crate::planning::device_display_name(ctx.device)
                    ),
                    vec![format!(
                        "protocol_ring_in_dispatch_poll rejected: target '{}' does not support in-dispatch host polling; split verified ring protocol to submission boundary",
                        crate::planning::device_display_name(ctx.device)
                    )],
                )
            }
        }
        _ => unreachable!("all ProtocolOp variants covered"),
    };

    // 5. Solve CTA-local layout through the single-owner solver (lane-SSA cursor state: 0 SMEM).
    let local_temps = vec![LocalTempRequest {
        id: "protocol_epoch_cursor".to_string(),
        owner_origin: origin_str.clone(),
        scope: ValueReplicationScope::Lane,
        elem_bytes: 8,
        extents: vec![SymExpr::Const(1)],
        align_bytes: 8,
        live_interval: (0, 1),
        participant: ParticipantKind::LaneSsa,
        phase_deps: Vec::new(),
    }];
    let avail_smem = crate::physics::device_avail_smem_per_cta(ctx.device);
    let solved = solve_launch_local_layout(&local_temps, avail_smem, &|_| None)
        .map_err(|detail| OrderedProtocolProviderError::LocalLayoutFailed {
            variant_id: variant_id.clone(),
            detail,
        })?;
    proof_obligations.extend(solved.proof_obligations);
    let mut derived_fences = solved.derived_fences;
    if needs_device_fence {
        derived_fences.push(DerivedFence {
            after_phase: 0,
            before_phase: 1,
            scope: DerivedFenceScope::Device,
            reason: fence_reason,
        });
    }

    // 6. Price the protocol op via the single-owner physical candidate evaluator.
    let sg_width = ctx.device.capabilities().subgroup.fixed_width_or_scalar();
    let physical_spec = PhysicalCandidateSpec {
        id: variant_id.clone(),
        block_threads: sg_width,
        subgroup_width: sg_width,
        estimated_grid: [1, 1, 1],
        smem_bytes: solved.layout.total_smem_bytes,
        regs_per_thread: 16,
        union_tax_extra_regs: 0,
        compute: crate::planner::ComputeDemand::zero(),
        link_us: 0.0,
        // Lowered publication owns one StoreReleaseU64 status word.
        global_bytes: if matches!(proto_op, ProtocolOp::Publish { .. }) {
            std::mem::size_of::<u64>() as u64
        } else {
            total_ring_bytes.max(64)
        },
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: workgroup_barriers(&derived_fences),
        launch_count: 1,
    };

    let alternative = ExecutableAlternative {
        payload: TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Protocol {
            mode,
            topo_order: topo_order.clone(),
        }),
        diagnostic_label: PROVIDER_NAME_PROTOCOL,
        phases: vec![ExecutionPhaseSpec::single_launch(0, "protocol_exec")],
        selected_planes: Vec::new(),
        local_temps,
        eligibility: CandidateEligibility::generic(),
        proof_obligations,
        bind_requirements,
        physical_spec,
    };

    let local_cost_ns = score_alternative_locally(&alternative, ctx.device)
        .map_err(|detail| OrderedProtocolProviderError::CandidateEvaluationFailed { detail })?;
    let continuation = ContinuationSignature::global_row_major(None, 16, &alternative.eligibility);
    let effects = EffectBarrierContract::from_fences(&derived_fences, true, true);
    let frontier = FeasibleFrontier::from_candidates(
        vec![FrontierAlternative::new(
            alternative,
            solved.layout,
            derived_fences,
            continuation,
            effects,
            local_cost_ns,
        )],
        rejected_reasons,
    )
    .map_err(|detail| OrderedProtocolProviderError::CandidateEvaluationFailed { detail })?;

    Ok(ProtocolFrontierResult {
        frontier,
        mode,
        topo_order,
    })
}

// ============================================================================
// 2. Collective (Ring / Tree / Direct) Vertical Provider
// ============================================================================

/// Frontier output returned by [`propose_collective_frontier`] and
/// [`propose_collective_frontier_with_links`].
///
/// Carries ZERO local winner authority: every admissible `(algorithm, hops)`
/// candidate survives in [`Self::frontier`] for global cut + layout search,
/// retaining the exact resolved per-hop transport and staging lease list
/// (`hop_implementations`) for every surviving alternative.
#[derive(Clone, Debug)]
pub struct CollectiveFrontierResult {
    pub frontier: FeasibleFrontier,
    pub deterministic_order: bool,
    /// Resolved rank identity mapping used to authorize this collective frontier.
    pub ordered_ranks: Vec<Identity>,
    /// Per-alternative directed hop plans (`src -> dst`, exact authorized
    /// transport, and live staging buffer lease), keyed by [`ProviderAlternativeId`].
    pub hop_implementations: Vec<(ProviderAlternativeId, Vec<DirectedHopPlan>)>,
}

impl CollectiveFrontierResult {
    /// Look up the resolved per-hop implementation & staging lease list for a
    /// surviving frontier alternative.
    pub fn hop_implementations_for(
        &self,
        id: ProviderAlternativeId,
    ) -> Option<&[DirectedHopPlan]> {
        self.hop_implementations
            .iter()
            .find(|(alt_id, _)| *alt_id == id)
            .map(|(_, hops)| hops.as_slice())
    }
}

fn transport_slug(t: CollectiveTransport) -> &'static str {
    match t {
        CollectiveTransport::DirectP2p => "direct_p2p",
        CollectiveTransport::RingDma => "ring_dma",
        CollectiveTransport::TreeDma => "tree_dma",
        CollectiveTransport::HostStaged => "host_staged",
    }
}

fn algorithm_slug(alg: CollectiveAlgorithm) -> &'static str {
    match alg {
        CollectiveAlgorithm::LocalNoOp => "local_noop",
        CollectiveAlgorithm::DirectAllToAll => "direct",
        CollectiveAlgorithm::Ring => "ring",
        CollectiveAlgorithm::RecursiveHalvingDoubling => "tree",
        CollectiveAlgorithm::PointToPoint => "p2p",
    }
}

/// Build CTA-local staging [`LocalTempRequest`]s for one collective algorithm.
///
/// On targets with CTA-local SMEM (`max_smem_bytes_per_cta > 0`),
/// staging buffers are declared as `ParticipantKind::CrossLaneCollective` and
/// sized to fit within a conservative fraction of `max_smem_bytes_per_cta` so
/// `solve_launch_local_layout` owns all offsets, alignment, slot reuse, and
/// `DerivedFenceScope::Threadgroup` barriers.
fn build_collective_staging_temps(
    origin: &str,
    alg: CollectiveAlgorithm,
    payload_bytes: u64,
    world_size: u32,
    max_smem_bytes_per_cta: u32,
) -> Vec<LocalTempRequest> {
    if world_size <= 1 || alg == CollectiveAlgorithm::LocalNoOp {
        return Vec::new();
    }
    if max_smem_bytes_per_cta == 0 {
        return vec![LocalTempRequest {
            id: format!("{}_cpu_stage", algorithm_slug(alg)),
            owner_origin: origin.to_string(),
            scope: ValueReplicationScope::Lane,
            elem_bytes: 4,
            extents: vec![SymExpr::Const(1)],
            align_bytes: 4,
            live_interval: (0, 1),
            participant: ParticipantKind::LaneSsa,
            phase_deps: Vec::new(),
        }];
    }

    // Cap staging tile to at most 1/4 of CTA SMEM (aligned to 16 B, at least 64 B)
    // so multi-CTA occupancy stays above the latency-hiding knee.
    let cap_tile_bytes = ((max_smem_bytes_per_cta / 4) & !15).max(64);
    let chunk_bytes = (payload_bytes.div_ceil(u64::from(world_size.max(1))))
        .clamp(64, u64::from(cap_tile_bytes)) as u32;
    let elems_f32 = i64::from(chunk_bytes.div_ceil(4));

    match alg {
        CollectiveAlgorithm::Ring => vec![
            LocalTempRequest {
                id: "ring_send_stage".to_string(),
                owner_origin: origin.to_string(),
                scope: ValueReplicationScope::Cta,
                elem_bytes: 4,
                extents: vec![SymExpr::Const(elems_f32)],
                align_bytes: 16,
                live_interval: (0, 1),
                participant: ParticipantKind::CrossLaneCollective,
                phase_deps: Vec::new(),
            },
            // Non-overlapping live interval (2, 3) with phase_dep [1] lets
            // solve_launch_local_layout reuse the ring staging slot with an
            // explicit Threadgroup barrier between send and reduce phases.
            LocalTempRequest {
                id: "ring_reduce_stage".to_string(),
                owner_origin: origin.to_string(),
                scope: ValueReplicationScope::Cta,
                elem_bytes: 4,
                extents: vec![SymExpr::Const(elems_f32)],
                align_bytes: 16,
                live_interval: (2, 3),
                participant: ParticipantKind::CrossLaneCollective,
                phase_deps: vec![1],
            },
        ],
        CollectiveAlgorithm::RecursiveHalvingDoubling => vec![
            LocalTempRequest {
                id: "tree_partner_stage".to_string(),
                owner_origin: origin.to_string(),
                scope: ValueReplicationScope::Cta,
                elem_bytes: 4,
                extents: vec![SymExpr::Const(elems_f32)],
                align_bytes: 16,
                live_interval: (0, 1),
                participant: ParticipantKind::CrossLaneCollective,
                phase_deps: Vec::new(),
            },
            LocalTempRequest {
                id: "tree_accum_stage".to_string(),
                owner_origin: origin.to_string(),
                scope: ValueReplicationScope::Cta,
                elem_bytes: 4,
                extents: vec![SymExpr::Const(elems_f32)],
                align_bytes: 16,
                live_interval: (2, 3),
                participant: ParticipantKind::CrossLaneCollective,
                phase_deps: vec![1],
            },
        ],
        CollectiveAlgorithm::DirectAllToAll => vec![LocalTempRequest {
            id: "direct_peer_stage".to_string(),
            owner_origin: origin.to_string(),
            scope: ValueReplicationScope::Cta,
            elem_bytes: 4,
            extents: vec![SymExpr::Const(elems_f32)],
            align_bytes: 16,
            live_interval: (0, 1),
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: Vec::new(),
        }],
        CollectiveAlgorithm::PointToPoint => vec![LocalTempRequest {
            id: "p2p_stage".to_string(),
            owner_origin: origin.to_string(),
            scope: ValueReplicationScope::Cta,
            elem_bytes: 4,
            extents: vec![SymExpr::Const(elems_f32)],
            align_bytes: 16,
            live_interval: (0, 1),
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: Vec::new(),
        }],
        CollectiveAlgorithm::LocalNoOp => Vec::new(),
    }
}

/// Enumerate the legal directed routes, retaining their individual staging
/// leases for global partitioning. An inspection curve cannot substitute for
/// missing endpoint permissions.
pub fn propose_collective_frontier_with_links(
    op: &ScheduledOp,
    links: &PairwiseLinks,
    ordered_ranks: &[Identity],
    ctx: &ProviderPlanContext<'_>,
) -> Result<CollectiveFrontierResult, OrderedProtocolProviderError> {
    let mut requirement = collective_requirement(op, ctx)?;
    if requirement.world_size as usize != ordered_ranks.len().max(1)
        || (!requirement.ordered_ranks.is_empty() && requirement.ordered_ranks != ordered_ranks)
    {
        return Err(OrderedProtocolProviderError::CollectiveRankMappingMismatch {
            stmt_ranks: requirement.world_size as usize,
            ordered_ranks: ordered_ranks.len(),
        });
    }
    if requirement.ordered_ranks.is_empty() {
        requirement.ordered_ranks = ordered_ranks.to_vec();
    }
    let (candidates, rejected) = enumerate_authorized_collective_candidates(&requirement, links);
    price_collective_frontier(op, &requirement, candidates, rejected, ctx)
}

/// Inspect a homogeneous group curve before endpoint placement. A mapped
/// group must use its directed authorizations to preserve asymmetric routes.
pub fn propose_collective_frontier(
    op: &ScheduledOp,
    link_curve: &LinkCurve,
    ctx: &ProviderPlanContext<'_>,
) -> Result<CollectiveFrontierResult, OrderedProtocolProviderError> {
    let requirement = collective_requirement(op, ctx)?;
    if !requirement.ordered_ranks.is_empty() && requirement.world_size > 1 {
        return Err(OrderedProtocolProviderError::CollectiveRankMappingMismatch {
            stmt_ranks: requirement.world_size as usize,
            ordered_ranks: 0,
        });
    }
    let mut candidates = Vec::new();
    let mut rejected = Vec::new();
    if requirement.world_size == 1 {
        candidates.push(AuthorizedCollectiveCandidate::local());
    } else {
        link_curve.validate()?;
        if requirement.world_size > link_curve.max_world_size {
            return Err(LinkCurveSelectError::WorldSizeExceedsLink {
                world_size: requirement.world_size,
                max_world_size: link_curve.max_world_size,
            }.into());
        }
        for t in &link_curve.transports {
            for (algorithm, price) in t.collective_times_us(
                requirement.op,
                requirement.payload_bytes,
                requirement.world_size,
                requirement.deterministic_order,
            ) {
                match price {
                    Ok(predicted_us) => candidates.push(AuthorizedCollectiveCandidate {
                        algorithm,
                        summary_transport: t.mechanism,
                        hop_implementations: Vec::new(),
                        predicted_us,
                    }),
                    Err(reason) => rejected.push(format!(
                        "collective_{}_{} rejected: {reason}",
                        algorithm_slug(algorithm),
                        transport_slug(t.mechanism)
                    )),
                }
            }
        }
    }
    price_collective_frontier(op, &requirement, candidates, rejected, ctx)
}

fn collective_requirement(
    op: &ScheduledOp,
    ctx: &ProviderPlanContext<'_>,
) -> Result<CollectiveRequirement, OrderedProtocolProviderError> {
    let ScheduledOpKind::Collective { requirement, .. } = &op.kind else {
        return Err(OrderedProtocolProviderError::UnexpectedOpKind {
            expected: "Collective",
            found: op_kind_label(&op.kind),
        });
    };
    let mut requirement = requirement.clone();
    requirement.deterministic_order |= ctx.exact_precision;
    Ok(requirement)
}

/// Both directed-hop and uniform-group evidence arrive here with link service
/// already priced. Local staging, compute, memory and fences have one owner.
fn price_collective_frontier(
    op: &ScheduledOp,
    requirement: &CollectiveRequirement,
    candidates: Vec<AuthorizedCollectiveCandidate>,
    mut rejected: Vec<String>,
    ctx: &ProviderPlanContext<'_>,
) -> Result<CollectiveFrontierResult, OrderedProtocolProviderError> {
    let require_deterministic = requirement.deterministic_order;
    if candidates.is_empty() {
        return Err(OrderedProtocolProviderError::CollectiveLinkError(
            LinkCurveSelectError::NoAdmissibleTransport {
                require_deterministic,
            },
        ));
    }
    let world_size = requirement.world_size;
    let local = world_size == 1;
    let needs_cross_rank_fence = !local
        && matches!(
            requirement.memory_scope,
            MemoryScope::Device | MemoryScope::MultiGpu | MemoryScope::System
        );
    let origin = format!(
        "collective_e{}_s{}",
        op.origin.entry_instance.0, op.origin.stmt_id.0
    );
    let device = ctx.device;
    let avail_smem = crate::physics::device_avail_smem_per_cta(device);
    let subgroup_width = device.capabilities().subgroup.fixed_width_or_scalar();
    let block_threads = subgroup_width
        .saturating_mul(4)
        .min(device.limits().max_threads_per_cta.max(1));
    let grid_ctas = if local {
        1
    } else {
        u64::from(crate::physics::device_num_sms(device))
    };
    let global_bytes = match requirement.op {
        _ if local => 0,
        CollectiveOp::SendRecv => requirement.payload_bytes,
        _ => requirement.payload_bytes.saturating_mul(2),
    };
    let total_flops = if requirement.op.reduce_op().is_some() {
        (requirement.payload_bytes as f64 / f64::from(requirement.dtype.bytes()))
            * f64::from(world_size - 1)
    } else {
        0.0
    };
    let mut alternatives = Vec::with_capacity(candidates.len());
    let mut hops_by_slot = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let algorithm = candidate.algorithm;
        let transport = candidate.summary_transport;
        let mut id = format!(
            "collective_{}_{}",
            algorithm_slug(algorithm),
            transport_slug(transport)
        );
        // Partition associates hop leases with the variant id. Reversing
        // the staged edge can move those leases to another memory pool.
        for hop in &candidate.hop_implementations {
            id.push('_');
            id.push_str(transport_slug(hop.transport));
        }
        let local_temps = build_collective_staging_temps(
            &origin,
            algorithm,
            requirement.payload_bytes,
            world_size,
            avail_smem,
        );
        let solved =
            solve_launch_local_layout(&local_temps, avail_smem, &|_| None).map_err(|detail| {
                OrderedProtocolProviderError::LocalLayoutFailed {
                    variant_id: id.clone(),
                    detail,
                }
            })?;
        let mut fences = solved.derived_fences;
        let physical_spec = PhysicalCandidateSpec {
            id,
            block_threads,
            subgroup_width,
            estimated_grid: [grid_ctas, 1, 1],
            smem_bytes: solved.layout.total_smem_bytes,
            regs_per_thread: if local { 16 } else { 32 },
            union_tax_extra_regs: 0,
            compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
            link_us: candidate.predicted_us,
            global_bytes,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: workgroup_barriers(&fences),
            launch_count: 1,
        };
        if needs_cross_rank_fence {
            fences.push(DerivedFence {
                after_phase: 3,
                before_phase: 4,
                scope: DerivedFenceScope::Device,
                reason: format!(
                    "collective {:?} ({algorithm:?}/{transport:?}) cross-rank completion visibility",
                    requirement.op
                ),
            });
        }
        let phase = if local {
            "collective_noop"
        } else {
            "collective_exec"
        };
        let alternative = ExecutableAlternative {
            payload: TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Collective {
                algorithm,
                transport,
                deterministic_order: require_deterministic,
                block_threads,
            }),
            diagnostic_label: PROVIDER_NAME_COLLECTIVE,
            phases: vec![ExecutionPhaseSpec::single_launch(0, phase)],
            selected_planes: Vec::new(),
            local_temps,
            eligibility: CandidateEligibility::generic(),
            proof_obligations: solved.proof_obligations,
            bind_requirements: Vec::new(),
            physical_spec,
        };
        let local_cost_ns = match score_alternative_locally(&alternative, device) {
            Ok(cost) => cost,
            Err(err) => {
                rejected.push(format!("{}: {err}", alternative.physical_spec.id));
                continue;
            }
        };
        let continuation =
            ContinuationSignature::global_row_major(None, 16, &alternative.eligibility);
        let effects = EffectBarrierContract::from_fences(&fences, require_deterministic, !local);
        alternatives.push(FrontierAlternative::new(
            alternative,
            solved.layout,
            fences,
            continuation,
            effects,
            local_cost_ns,
        ));
        hops_by_slot.push(candidate.hop_implementations);
    }
    let frontier = FeasibleFrontier::from_candidates(alternatives, rejected)
        .map_err(|detail| OrderedProtocolProviderError::CandidateEvaluationFailed { detail })?;
    // The arena keeps insertion slots when pruning and sorting. A diagnostic
    // label can describe several different measured routes.
    let hop_implementations = frontier
        .iter()
        .map(|(id, _)| (id, std::mem::take(&mut hops_by_slot[id.to_index()])))
        .collect();
    Ok(CollectiveFrontierResult {
        frontier,
        deterministic_order: require_deterministic,
        ordered_ranks: requirement.ordered_ranks.clone(),
        hop_implementations,
    })
}

// ============================================================================
// 3. OrderedRegion (Exact / Serial / Data-Dependent) Vertical Provider
// ============================================================================

/// Explicit, non-silent reason why a region is scheduled as an ordered serial
/// region preserving exact CPU/reference semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum OrderedRegionReason {
    /// Exact floating-point / reduction order required (`exact_required` or `ctx.exact_precision`).
    ExactPrecisionRequired,
    /// Data-dependent `While` loop whose trip count cannot be parallelized statically.
    DataDependentWhile,
    /// Non-pure memory side effects (`AcquireRead`, `ReleaseWrite`, `AcqRel`) requiring program order.
    SideEffectingOrder,
}

impl OrderedRegionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactPrecisionRequired => "ExactPrecisionRequired",
            Self::DataDependentWhile => "DataDependentWhile",
            Self::SideEffectingOrder => "SideEffectingOrder",
        }
    }

    pub const fn rejection_explanation(self) -> &'static str {
        match self {
            Self::ExactPrecisionRequired => {
                "parallel_reordering_rejected: ExactPrecisionRequired — preserving exact serial CPU/reference evaluation order"
            }
            Self::DataDependentWhile => {
                "parallel_reordering_rejected: DataDependentWhile — data-dependent While loop requires sequential iteration"
            }
            Self::SideEffectingOrder => {
                "parallel_reordering_rejected: SideEffectingOrder — non-pure memory effects require exact program order"
            }
        }
    }
}

/// Replayable manifest fields corresponding 1:1 to `OriginLaunchManifest`,
/// ensuring every ordered region carries its explicit reason into runtime manifests.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OrderedRegionManifestRecord {
    pub origin: String,
    pub chosen_recipe: String,
    pub rejected_reasons: Vec<String>,
    pub smem_bytes: u32,
    pub barrier_count: u32,
}

/// Frontier output returned by [`propose_ordered_region_frontier`].
#[derive(Clone, Debug)]
pub struct OrderedRegionFrontierResult {
    pub frontier: FeasibleFrontier,
    pub primary_reason: OrderedRegionReason,
    pub all_reasons: Vec<OrderedRegionReason>,
    pub preserves_exact_cpu_reference: bool,
    pub manifest_record: OrderedRegionManifestRecord,
}

/// Single-owner vertical provider for `ScheduledOpKind::OrderedRegion`.
///
/// Deliberately models serial / exact / data-dependent `SeqFor` and `While`
/// regions with an explicit [`OrderedRegionReason`] (`ExactPrecisionRequired`,
/// `DataDependentWhile`, `SideEffectingOrder`), preserving exact CPU/reference
/// semantics. Hard-rejects any pure, non-exact `SeqFor` lacking an explicit
/// reason so no op can ever be silently downgraded without a recorded reason
/// in `OriginLaunchManifest`.
pub fn propose_ordered_region_frontier(
    op: &ScheduledOp,
    ctx: &ProviderPlanContext<'_>,
) -> Result<OrderedRegionFrontierResult, OrderedProtocolProviderError> {
    propose_ordered_group_frontier(op, ctx, op.kind.is_check(), None)
}

pub(crate) fn propose_ordered_group_frontier(
    op: &ScheduledOp,
    ctx: &ProviderPlanContext<'_>,
    checked: bool,
    source: Option<(&seismic_loop_ir::compute::Computation, &[ScheduledOp])>,
) -> Result<OrderedRegionFrontierResult, OrderedProtocolProviderError> {
    let ScheduledOpKind::OrderedRegion(ordered) = &op.kind else {
        return Err(OrderedProtocolProviderError::UnexpectedOpKind {
            expected: "OrderedRegion",
            found: op_kind_label(&op.kind),
        });
    };

    propose_ordered_region_frontier_inner(op, ordered, ctx, checked, source)
}

fn propose_ordered_region_frontier_inner(
    op: &ScheduledOp,
    ordered: &ScheduledOrderedRegion,
    ctx: &ProviderPlanContext<'_>,
    checked: bool,
    source: Option<(&seismic_loop_ir::compute::Computation, &[ScheduledOp])>,
) -> Result<OrderedRegionFrontierResult, OrderedProtocolProviderError> {
    let origin_str = format!(
        "ordered_region_e{}_s{}",
        ordered.origin.entry_instance.0, ordered.origin.stmt_id.0
    );

    let mut all_reasons: Vec<OrderedRegionReason> = Vec::new();
    if matches!(
        ordered.order_semantics,
        OrderedRegionSemantics::DataDependentWhile { .. }
    ) {
        all_reasons.push(OrderedRegionReason::DataDependentWhile);
    }
    if ordered.exact_required || ctx.exact_precision {
        all_reasons.push(OrderedRegionReason::ExactPrecisionRequired);
    }
    if ordered.memory_effect != MemoryEffect::Pure || op.effects.memory_effect != MemoryEffect::Pure
    {
        all_reasons.push(OrderedRegionReason::SideEffectingOrder);
    }

    // Fail closed: never silently downgrade an ordered region without an explicit reason.
    let Some(&primary_reason) = all_reasons.first() else {
        return Err(OrderedProtocolProviderError::NoExplicitOrderedReason { origin: origin_str });
    };

    let variant_id = format!("ordered_region::{}::serial_exact", primary_reason.as_str());
    let rejected_reasons: Vec<String> = all_reasons
        .iter()
        .map(|r| r.rejection_explanation().to_string())
        .collect();

    let statement = source.and_then(|(program, _)| {
        crate::planning::partition::find_stmt_by_id(&program.body, op.stmt_id)
    });
    // Count live controller words separately from body storage. Each
    // counted index occupies one word. A While carry may also be a U64.
    let words = match &ordered.order_semantics {
        OrderedRegionSemantics::DataDependentWhile { carry_count, .. } => {
            use seismic_loop_ir::compute::Statement;
            match statement {
                Some(Statement::While { carries, .. }) => carries.iter()
                    .map(|(_, dtype, _, _)| if *dtype == seismic_lang::types::DType::U64 { 2 } else { 1 })
                    .sum(),
                // Type-free structural inspections reserve the widest slot.
                _ => carry_count.saturating_mul(2),
            }
        }
        OrderedRegionSemantics::SequentialFor { axes, .. } => axes.len(),
        OrderedRegionSemantics::Check => 0,
    };
    let words = u32::try_from(words).map_err(|_| OrderedProtocolProviderError::LocalLayoutFailed {
        variant_id: variant_id.clone(), detail: "ordered carry count exceeds u32".into(),
    })?;
    let local_temps: Vec<_> = (words != 0).then(|| LocalTempRequest {
        id: "ordered_serial_carry".to_string(),
        owner_origin: origin_str.clone(),
        scope: ValueReplicationScope::Lane,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(i64::from(words))],
        align_bytes: 4,
        live_interval: (0, 1),
        participant: ParticipantKind::LaneSsa,
        phase_deps: vec![],
    }).into_iter().collect();

    let avail_smem = crate::physics::device_avail_smem_per_cta(ctx.device);
    let solved = solve_launch_local_layout(&local_temps, avail_smem, &|_| None)
        .map_err(|detail| OrderedProtocolProviderError::LocalLayoutFailed {
            variant_id: variant_id.clone(),
            detail,
        })?;

    let mut derived_fences = solved.derived_fences;
    // Checked control is single-participant. The status read at launch completion
    // orders successors. A device fence between phases would require a peer
    // to continue after a failure and cannot express this dependency.
    if !checked && all_reasons.contains(&OrderedRegionReason::SideEffectingOrder) {
        derived_fences.push(DerivedFence {
            after_phase: 0,
            before_phase: 1,
            scope: DerivedFenceScope::Device,
            reason: "SideEffectingOrder: preserve exact memory-effect visibility across serial region"
                .to_string(),
        });
    }

    // Single-CTA, single-subgroup serial realization preserving exact CPU/reference order.
    let sg_width = ctx.device.capabilities().subgroup.fixed_width_or_scalar();
    // PlanGraph walks the sequential body separately. A single terminal
    // map prices every definition, load and store at its exact trip count
    // (checked_map_work), leaving no FP work or traffic on the controller.
    // Both operations retain their obligations in the composed frontier.
    let work = match &ordered.order_semantics {
        OrderedRegionSemantics::SequentialFor { .. } => {
            let delegated = source.is_some_and(|(_, ops)| {
                let mut has_child = false;
                let mut all_delegated = true;
                for child in ops {
                    let guarded_by_this = child.guards.iter().any(|g| matches!(
                        g,
                        crate::planning::plan_graph::ControlGuard::SeqFor { stmt_id, .. }
                            if *stmt_id == op.stmt_id
                    ));
                    if guarded_by_this {
                        if matches!(
                            child.kind,
                            ScheduledOpKind::Map(_)
                                | ScheduledOpKind::Reduce(_)
                                | ScheduledOpKind::IndexedAccess(_)
                                | ScheduledOpKind::Contract { .. }
                                | ScheduledOpKind::Scan(_)
                                | ScheduledOpKind::OrderedRegion(_)
                        ) {
                            has_child = true;
                        } else {
                            all_delegated = false;
                        }
                    }
                }
                has_child && all_delegated
            });
            delegated.then(|| (0.0, 0, crate::planner::ArithmeticDemand::default()))
                .ok_or(crate::planner::MissingServiceRates::MOVEMENT_BODY)
        }
        _ => control::checked_control_work(&ordered.order_semantics, statement),
    };
    let unresolved = work.as_ref().err().copied().unwrap_or_default();
    let (total_flops, global_bytes, arithmetic) = work.unwrap_or_default();
    let physical_spec = PhysicalCandidateSpec {
        id: variant_id.clone(),
        block_threads: sg_width,
        subgroup_width: sg_width,
        estimated_grid: [1, 1, 1],
        smem_bytes: solved.layout.total_smem_bytes,
        regs_per_thread: words,
        union_tax_extra_regs: 0,
        compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: crate::planner::InstructionDemand { arithmetic, unresolved, ..Default::default() },
        workgroup_traffic: None,
        dynamic_barriers_per_cta: workgroup_barriers(&derived_fences),
        launch_count: 1,
    };

    let alternative = ExecutableAlternative {
        payload: TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::OrderedRegion {
            primary_reason,
            all_reasons: all_reasons.clone(),
            block_threads: sg_width,
        }),
        diagnostic_label: PROVIDER_NAME_ORDERED_REGION,
        phases: vec![ExecutionPhaseSpec::single_launch(0, "ordered_serial_exec")],
        selected_planes: Vec::new(),
        local_temps,
        eligibility: CandidateEligibility::generic(),
        proof_obligations: solved.proof_obligations,
        bind_requirements: Vec::new(),
        physical_spec,
    };

    let local_cost_ns = score_alternative_locally(&alternative, ctx.device)
        .map_err(|detail| OrderedProtocolProviderError::CandidateEvaluationFailed { detail })?;

    let manifest_record = OrderedRegionManifestRecord {
        origin: origin_str,
        chosen_recipe: variant_id.clone(),
        rejected_reasons: rejected_reasons.clone(),
        smem_bytes: solved.layout.total_smem_bytes,
        barrier_count: derived_fences.len() as u32,
    };

    let continuation = ContinuationSignature::global_row_major(None, 16, &alternative.eligibility);
    let effects = EffectBarrierContract::from_fences(&derived_fences, true, false);
    let frontier = FeasibleFrontier::from_candidates(
        vec![FrontierAlternative::new(
            alternative,
            solved.layout,
            derived_fences,
            continuation,
            effects,
            local_cost_ns,
        )],
        rejected_reasons,
    )
    .map_err(|detail| OrderedProtocolProviderError::CandidateEvaluationFailed { detail })?;

    Ok(OrderedRegionFrontierResult {
        frontier,
        primary_reason,
        all_reasons,
        preserves_exact_cpu_reference: true,
        manifest_record,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::plan_graph::{OpEffects, RegionId};
    use crate::planning::protocol::ProtocolAction;
    use crate::planning::region_compose::ValEquiv;
    use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};
    use seismic_loop_ir::compute::{LeaseValId, RingId};
    use seismic_loop_ir::{StmtId, WorkDomainId};
    use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
        OnChipHierarchySpec, PhysicalIdentity,
    };

    fn test_device_spec(supports_in_dispatch_host_poll: bool) -> DeviceSpec {
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x50; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 96 * 1024,
                max_static_smem_bytes_per_cta: 96 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("valid test DeviceSpec")
    }

    fn make_ring_signal_graph_and_op(
        payload_tensors: Vec<TensorId>,
    ) -> (ProtocolGraph, ScheduledOp) {
        let proto_op = ProtocolOp::RingSignal {
            ring: RingId(0),
            payload_tensors,
            lease_out: LeaseValId(0),
        };
        let graph = ProtocolGraph {
            nodes: vec![ProtocolAction {
                id: ProtocolNodeId(0),
                stmt_id: StmtId(43),
                op: proto_op.clone(),
                memory_effect: MemoryEffect::ReleaseWrite,
                forbid_cse: true,
                forbid_licm_hoist: true,
            }],
            edges: Vec::new(),
            topo_order: vec![ProtocolNodeId(0)],
        };
        let op = ScheduledOp {
            origin: SourceOrigin {
                entry_instance: EntryInstanceId(0),
                stmt_id: StmtId(43),
            },
            stmt_id: StmtId(43),
            region: RegionId(0),
            domain: WorkDomainId(0),
            guards: Vec::new(),
            effects: OpEffects {
                reads: Vec::new(),
                writes: Vec::new(),
                memory_effect: MemoryEffect::ReleaseWrite,
                barrier_epoch: 1,
            },
            obligations: Vec::new(),
            kind: ScheduledOpKind::Protocol {
                node_id: ProtocolNodeId(0),
                op: proto_op,
            },
        };
        (graph, op)
    }

    #[test]
    fn ring_signal_without_payload_composes_without_ring_slot_specs() {
        let (graph, op) = make_ring_signal_graph_and_op(Vec::new());
        let val_equiv = ValEquiv::default();

        // In-dispatch host-poll target (e.g. CUDA sm_120 / Metal).
        let cuda = test_device_spec(true);
        let ctx_cuda = ProviderPlanContext {
            device: &cuda,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let spec_poll = ProtocolSpec {
            protocol_graph: &graph,
            supports_in_dispatch_host_poll: true,
            ring_slots: &[],
            system_atomics: &[],
        };
        let plan = propose_protocol_frontier(&op, &spec_poll, &ctx_cuda)
            .expect("payload-free RingSignal must compose cleanly without RingSlotSpecs");
        assert_eq!(plan.mode, ProtocolExecutionMode::InDispatchHostPoll);
        let (best_id, _) = plan.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
        let entry = plan.frontier.get(best_id);
        assert!(
            entry.alternative.bind_requirements.is_empty(),
            "payload-free RingSignal without explicit ring_slots should not fabricate RingSlotLayout"
        );
        assert!(
            entry
                .derived_fences
                .iter()
                .any(|f| f.scope == DerivedFenceScope::Device),
            "payload-free RingSignal must still emit DerivedFenceScope::Device"
        );

        // Non-host-poll target (e.g. Vulkan) splits cleanly onto submission boundary.
        let vulkan = test_device_spec(false);
        let ctx_vulkan = ProviderPlanContext {
            device: &vulkan,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let spec_split = ProtocolSpec {
            protocol_graph: &graph,
            supports_in_dispatch_host_poll: false,
            ring_slots: &[],
            system_atomics: &[],
        };
        let split_plan = propose_protocol_frontier(&op, &spec_split, &ctx_vulkan)
            .expect("payload-free RingSignal must split cleanly on non-host-poll target");
        assert_eq!(split_plan.mode, ProtocolExecutionMode::SubmissionBoundarySplit);
    }

    #[test]
    fn ring_signal_with_payload_enforces_ring_slot_specs() {
        let (graph, op) = make_ring_signal_graph_and_op(vec![TensorId(10), TensorId(11)]);
        let val_equiv = ValEquiv::default();
        let cuda = test_device_spec(true);
        let ctx = ProviderPlanContext {
            device: &cuda,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };

        // Empty ring_slots must fail closed for payload-carrying RingSignal.
        let spec_empty = ProtocolSpec {
            protocol_graph: &graph,
            supports_in_dispatch_host_poll: true,
            ring_slots: &[],
            system_atomics: &[],
        };
        assert!(matches!(
            propose_protocol_frontier(&op, &spec_empty, &ctx),
            Err(OrderedProtocolProviderError::InvalidRingSlotSpec { .. })
        ));

        // Partial ring_slots (missing TensorId(11)) must fail closed.
        let partial_slots = [RingSlotSpec {
            tensor: TensorId(10),
            align_bytes: 16,
            contiguous: true,
            min_bytes: 128,
        }];
        let spec_partial = ProtocolSpec {
            protocol_graph: &graph,
            supports_in_dispatch_host_poll: true,
            ring_slots: &partial_slots,
            system_atomics: &[],
        };
        assert!(matches!(
            propose_protocol_frontier(&op, &spec_partial, &ctx),
            Err(OrderedProtocolProviderError::InvalidRingSlotSpec { .. })
        ));

        // Complete valid ring_slots must succeed and emit RingSlotLayout + AlignedOrigin.
        let full_slots = [
            RingSlotSpec {
                tensor: TensorId(10),
                align_bytes: 16,
                contiguous: true,
                min_bytes: 128,
            },
            RingSlotSpec {
                tensor: TensorId(11),
                align_bytes: 32,
                contiguous: true,
                min_bytes: 256,
            },
        ];
        let spec_full = ProtocolSpec {
            protocol_graph: &graph,
            supports_in_dispatch_host_poll: true,
            ring_slots: &full_slots,
            system_atomics: &[],
        };
        let plan = propose_protocol_frontier(&op, &spec_full, &ctx)
            .expect("payload-carrying RingSignal with complete valid RingSlotSpecs must succeed");
        let (best_id, _) = plan.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
        let entry = plan.frontier.get(best_id);
        let expected = full_slots.map(|slot| TensorBindRequirement {
            tensor: slot.tensor,
            requirement: BindRequirement::RingSlotLayout {
                align_bytes: slot.align_bytes,
                contiguous: slot.contiguous,
                min_bytes: slot.min_bytes,
            },
        });
        assert_eq!(entry.alternative.bind_requirements, expected);

        // Equal layout predicates on two payloads remain two obligations.
        let equal_slots = [full_slots[0], RingSlotSpec {
            tensor: full_slots[1].tensor,
            ..full_slots[0]
        }];
        let equal = propose_protocol_frontier(&op, &ProtocolSpec {
            ring_slots: &equal_slots,
            ..spec_full
        }, &ctx).unwrap();
        let (id, _) = equal.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
        assert_eq!(
            equal.frontier.get(id).alternative.bind_requirements,
            [
                expected[0].clone(),
                TensorBindRequirement {
                    tensor: TensorId(11),
                    requirement: expected[0].requirement.clone(),
                },
            ],
        );
        assert!(entry.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::AlignedOrigin {
                tensor: TensorId(10),
                align_bytes: 16,
                ..
            }
        )));
        assert!(entry.alternative.proof_obligations.iter().any(|ob| matches!(
            ob,
            ProofObligation::AlignedOrigin {
                tensor: TensorId(11),
                align_bytes: 32,
                ..
            }
        )));
    }
}
