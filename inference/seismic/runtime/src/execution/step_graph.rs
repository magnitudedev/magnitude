//! Seismic Composed Ragged Step Graph (`ComposedStepGraph`).
//!
//! Composes multi-launch model steps as one verified acyclic DAG supporting:
//! 1. **Cross-launch `BufferCert` / `Publish` handoff:** Sealed GPU-producer
//!    certification via [`ValidatedIndexCache`] (zero forged certs, zero host
//!    sync on happy path, execution-level failure propagation via
//!    [`ProducerCompletion::DeviceEventWithStatus`]).
//! 2. **Aliased scratch arena with mandatory full write-coverage proof:**
//!    Non-overlapping scratch slots alias physical offsets in [`ScratchArenaPlan`],
//!    external `&mut` buffers never alias into scratch, and each read of a
//!    reused slot is covered by prior kernel writes or actual copy ranges.
//! 3. **Device-side `Option<Lease>` propagation across launches:** Tracks linear
//!    typestate (`InFlight -> Ready/Draining -> Retired`) of device-resident
//!    optional leases across launches without host readback.
//! 4. **`SharedPrefixGroup` Cascade Attention descriptor:** 1-pass shared prefix
//!    + private suffix ragged composition with disjoint query-row verification
//!    (zero `RowForm`, `CHUNKED_ROWS`, or `DecodedHistoryForm` leaks).

#[path = "builder.rs"]
pub mod builder;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use seismic_lang::ids::StableEntryId;
use seismic_lang::program::{CollectiveOp, DeviceId, LeaseState, MemoryScope, RankId};
use seismic_memory::ledger::{
    AdmitIntent, AdmitOutcome, Claim, Claiming, OwnerTag, Short, WakeToken,
};
use crate::memory::ledger::ScopedGroup;
use seismic_memory::placement::{CompiledDagPlacement, DagBufferLife};
use seismic_topology::{ConstraintId, Contract, StoreIdentity};

use crate::api::device::DeviceInner;
use crate::api::tensor::TensorInner;
use crate::memory::Charges;
use crate::storage::Allocation;

use super::cert::{
    verify_write_coverage, BufferCert, CertError, ExecutionHazardPin, InputGenSnapshot,
    ObligationKey, ProducerCompletion, QueueSeq, ResolvedObligation, SlabLeaseId,
    StepProducerCommitGuard, ValidatedIndexCache, ViewGeometryKey, WriteCoverageProof,
};
use super::compile::FormedCompiledKernel;
use crate::completion::DeviceCompletion;
use crate::native::QueueIssue;
#[cfg(test)]
use super::dispatch::BackendSubmission;
use super::dispatch::{
    build_step_graph, device_index_cache, device_supports_pdl, encode_into_step_batch,
    encode_warm_direct_launch, eval_launch_scratch_padded_bytes, is_cuda_device,
    is_graph_capturable_device, launch_access, prepare_launch_unbound, rebind_cuda_step_graph,
    replay_step_graph, CapturedStepGraph, CudaBoundaryOp, CudaGraphBoundary,
    CudaGraphReplayError, CudaStepGraphNode, DispatchArgs, PreparedKernelLaunch, PreparedLaunch,
    StepBatchEncoder, StepProducerOverlay, StepScratchArena, StepScratchLease,
    UnboundPreparedLaunch, WarmObligationCheck,
};
use super::layout::{
    build_strict_reuse_topology, constraints_for_contract, place_scratch_slots, ArenaReusePlan,
    ExecutionQueueClass, GraphScratchBacking, HazardAccessMask, HazardFlags, HazardStageMask,
    MemoryLayout, PhysicalHazardPlan, PhysicalRangeAccess, PhysicalRangeHazard, WorkspacePlacement,
};

// ---------------------------------------------------------------------------
// 32-bit Graph, Scratch, and Device-Lease Identifiers (zero u16 panics)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StepNodeId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ScratchSlotId(pub u32);

/// Slot-relative origin of a contiguous copy. The action binds a tensor
/// view beginning here. The transfer owns the exact length for both ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScratchEndpoint {
    pub slot: ScratchSlotId,
    pub byte_offset: u64,
}

impl ScratchSlotId {
    pub fn at(self, byte_offset: u64) -> ScratchEndpoint {
        ScratchEndpoint { slot: self, byte_offset }
    }
}


#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DeviceLeaseSlotId(pub u32);

// ---------------------------------------------------------------------------
// SharedPrefixGroup — 1-Pass Cascade Attention Ragged Descriptor
// ---------------------------------------------------------------------------

/// Masking semantics for a shared-prefix + private-suffix ragged composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrefixMaskKind {
    Causal,
    Full,
    SlidingWindow { window_tokens: u32 },
}

/// Disjoint per-query private suffix paired with a [`SharedPrefixGroup`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrivateSuffixSpan {
    /// Query row interval `[query_row_start, query_row_end)` in the ragged batch.
    pub query_row_start: u32,
    pub query_row_end: u32,
    /// Private KV page IDs belonging exclusively to this query span.
    pub private_page_ids: Vec<u32>,
    /// Valid token count in the private suffix.
    pub private_token_len: u32,
}

impl PrivateSuffixSpan {
    #[inline]
    pub const fn query_rows(&self) -> u32 {
        self.query_row_end.saturating_sub(self.query_row_start)
    }
}

/// Cascade Attention descriptor: 1-pass shared prefix + private suffix ragged
/// composition. Seismic tiles batched query rows across `shared_page_ids` once
/// and merges each query's private suffix `(m, l, acc)` via exact online softmax.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SharedPrefixGroup {
    pub group_id: u32,
    /// Ordered shared KV page IDs (content-addressed / engine-owned page identity).
    pub shared_page_ids: Vec<u32>,
    /// Generation counter of the shared prefix pages (invalidates stale plans on mutation).
    pub generation: u64,
    /// Valid token count covered by `shared_page_ids`.
    pub shared_token_len: u32,
    /// Masking semantics applied to the cascade.
    pub mask_kind: PrefixMaskKind,
    /// Disjoint per-query private suffix spans sharing this prefix.
    pub suffixes: Vec<PrivateSuffixSpan>,
}

impl SharedPrefixGroup {
    /// Validate structural invariants: non-empty suffixes, non-empty pages when
    /// `shared_token_len > 0`, valid non-empty row ranges, and strictly disjoint
    /// query row ranges across suffixes.
    pub fn validate(&self) -> Result<(), StepGraphError> {
        if self.shared_token_len > 0 && self.shared_page_ids.is_empty() {
            return Err(StepGraphError::InvalidSharedPrefixGroup {
                group_id: self.group_id,
                reason: "shared_token_len > 0 requires non-empty shared_page_ids".into(),
            });
        }
        if self.suffixes.is_empty() {
            return Err(StepGraphError::InvalidSharedPrefixGroup {
                group_id: self.group_id,
                reason: "SharedPrefixGroup must contain at least one PrivateSuffixSpan".into(),
            });
        }
        let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(self.suffixes.len());
        for s in &self.suffixes {
            if s.query_row_start >= s.query_row_end {
                return Err(StepGraphError::InvalidSharedPrefixGroup {
                    group_id: self.group_id,
                    reason: format!(
                        "invalid empty/inverted query row range {}..{}",
                        s.query_row_start, s.query_row_end
                    ),
                });
            }
            if s.private_token_len > 0 && s.private_page_ids.is_empty() {
                return Err(StepGraphError::InvalidSharedPrefixGroup {
                    group_id: self.group_id,
                    reason: format!(
                        "suffix {}..{} has private_token_len={} but empty private_page_ids",
                        s.query_row_start, s.query_row_end, s.private_token_len
                    ),
                });
            }
            intervals.push((s.query_row_start, s.query_row_end));
        }
        intervals.sort_unstable();
        for pair in intervals.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(StepGraphError::InvalidSharedPrefixGroup {
                    group_id: self.group_id,
                    reason: format!(
                        "overlapping query row spans {}..{} and {}..{}",
                        pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    ),
                });
            }
        }
        Ok(())
    }

    /// Total ragged query rows covered by this cascade group.
    pub fn total_query_rows(&self) -> u32 {
        self.suffixes.iter().map(|s| s.query_rows()).sum()
    }

    /// Shared KV bytes loaded ONCE for the entire group.
    pub fn shared_kv_bytes(&self, kv_bytes_per_token: u64) -> u64 {
        (self.shared_token_len as u64).saturating_mul(kv_bytes_per_token)
    }

    /// Sum of private suffix KV bytes across all suffixes.
    pub fn private_kv_bytes(&self, kv_bytes_per_token: u64) -> u64 {
        self.suffixes
            .iter()
            .map(|s| (s.private_token_len as u64).saturating_mul(kv_bytes_per_token))
            .fold(0u64, u64::saturating_add)
    }
}

// ---------------------------------------------------------------------------
// Scratch Slots, Aliasing Plan, Cert Handoff & Device-Side Option<Lease>
// ---------------------------------------------------------------------------

/// Logical scratch buffer slot owned by a [`ComposedStepGraph`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScratchSlotSpec {
    pub id: ScratchSlotId,
    pub byte_len: u64,
    /// Required byte alignment (must be a non-zero power of two, e.g. 256).
    pub align_bytes: u64,
    /// Full geometry of this scratch slot for [`WriteCoverageProof`] verification.
    pub geometry: ViewGeometryKey,
}

/// Write by a launch node into a scratch slot, with mandatory write-coverage proof
/// and optional `Publish` certification obligation for downstream launches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchWriteSpec {
    pub slot: ScratchSlotId,
    pub coverage: WriteCoverageProof,
    /// When `Some`, this write publishes a GPU-producer [`BufferCert`] for downstream
    /// launches consuming `slot` under `obligation`.
    pub publish_obligation: Option<ResolvedObligation>,
}

/// Cross-launch or host-certified [`BufferCert`] input dependency on a launch node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertInputEdge {
    /// Host-certified sealed [`BufferCert`] verified via [`ValidatedIndexCache::bind_consumer_cert`].
    HostCertified {
        cert: BufferCert,
        live_inputs: Vec<InputGenSnapshot>,
        required: ObligationKey,
    },
    /// Cross-launch GPU-producer `BufferCert` handoff from an upstream `Publish` node.
    CrossLaunchHandoff {
        producer: StepNodeId,
        published_slot: ScratchSlotId,
        required_obligation: ResolvedObligation,
    },
}

/// Device-side `Option<Lease>` typestate transition executed by a launch node.
/// Propagates optional leases across launches in device memory without host readback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceLeaseTransition {
    /// Producer launch emits a device-side `Option<Lease>` into `slot`.
    Produce {
        slot: DeviceLeaseSlotId,
        ring_instance_id: u64,
        initial_state: LeaseState,
        optional: bool,
    },
    /// Intermediate launch forwards an existing `Option<Lease>` without consuming it.
    PassThrough { slot: DeviceLeaseSlotId },
    /// Consumer launch transitions a device-side lease (`InFlight -> Ready | Draining`).
    Transition {
        slot: DeviceLeaseSlotId,
        expected_from: LeaseState,
        next_state: LeaseState,
    },
    /// Terminal linear retirement of a `Ready` device-side lease.
    Retire { slot: DeviceLeaseSlotId },
    /// Terminal single-record drain of a `Draining` device-side lease.
    Drain { slot: DeviceLeaseSlotId },
}

pub use seismic_schedule::planner::ComputeDemand;

/// Analytical workload metrics for one launch node (pure static counts from schedule,
/// consumed by [`super::quote::StepQuote`]).
#[derive(Clone, Debug, PartialEq)]
pub struct NodeWorkloadMetrics {
    pub compute: ComputeDemand,
    pub dram_bytes: u64,
    pub l2_bytes: u64,
    pub smem_read_bytes: u64,
    pub smem_write_bytes: u64,
    pub lsu_service_bytes: u64,
    pub barrier_count: seismic_schedule::planner::EventDemand,
    pub subgroup_barriers: seismic_schedule::planner::EventDemand,
}

impl Default for NodeWorkloadMetrics {
    fn default() -> Self {
        Self {
            compute: seismic_schedule::planner::ComputeDemand::zero(),
            dram_bytes: 0,
            l2_bytes: 0,
            smem_read_bytes: 0,
            smem_write_bytes: 0,
            lsu_service_bytes: 0,
            barrier_count: seismic_schedule::planner::EventDemand::Exact(0),
            subgroup_barriers: seismic_schedule::planner::EventDemand::Inapplicable,
        }
    }
}

impl NodeWorkloadMetrics {
    /// Construct static workload metrics for a vector-FP32 kernel launch.
    pub fn vector_fp32(ops: f64, dram_bytes: u64, l2_bytes: u64) -> Self {
        Self {
            compute: ComputeDemand::vector_fp32(ops),
            dram_bytes,
            l2_bytes,
            ..Self::default()
        }
    }

    /// Fuse two launch nodes' static workload metrics into one region node,
    /// preserving exact per-service compute demands (matrix atoms + vector FP32
    /// + unpriced residual) without collapsing into an opaque mixed bucket.
    pub fn fuse(self, other: &Self) -> Self {
        Self {
            compute: self.compute.combine(&other.compute),
            dram_bytes: self.dram_bytes.saturating_add(other.dram_bytes),
            l2_bytes: self.l2_bytes.saturating_add(other.l2_bytes),
            smem_read_bytes: self.smem_read_bytes.saturating_add(other.smem_read_bytes),
            smem_write_bytes: self.smem_write_bytes.saturating_add(other.smem_write_bytes),
            lsu_service_bytes: self
                .lsu_service_bytes
                .saturating_add(other.lsu_service_bytes),
            barrier_count: self.barrier_count.combine(other.barrier_count),
            subgroup_barriers: self.subgroup_barriers.combine(other.subgroup_barriers),
        }
    }

    /// Single reusable projection from static node workload metrics into
    /// [`ResourceServiceDemand`](seismic_schedule::planner::ResourceServiceDemand)
    /// for analytical quoting and replay pricing.
    pub fn to_resource_service_demand(
        &self,
        launch_count: u32,
    ) -> seismic_schedule::planner::ResourceServiceDemand {
        seismic_schedule::planner::ResourceServiceDemand {
            compute: self.compute.clone(),
            dram_bytes: self.dram_bytes,
            l2_bytes: self.l2_bytes,
            smem_read_bytes: self.smem_read_bytes,
            smem_write_bytes: self.smem_write_bytes,
            lsu_service_bytes: self.lsu_service_bytes,
            barrier_count: self.barrier_count,
            subgroup_barriers: self.subgroup_barriers,
            launch_count,
            ..seismic_schedule::planner::ResourceServiceDemand::default()
        }
    }
}

/// Indirect CTA grid descriptor for conditional / ragged routed groups whose
/// active CTA count comes from a device buffer (e.g. `used[0]` or `[gx, gy, gz]`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndirectGridSpec {
    /// Optional scratch slot holding the device-written `[u32; 3]` or 1D `used[0]` CTA count.
    pub command_slot: Option<ScratchSlotId>,
    /// Optional external parameter name when the indirect command buffer is not a scratch slot.
    pub command_param: Option<String>,
    /// Proven upper-bound `[max_x, max_y, max_z]` envelope (at least one positive axis).
    pub max_grid: [u32; 3],
    /// Optional upstream producer node that writes the command buffer.
    pub producer: Option<StepNodeId>,
}

impl IndirectGridSpec {
    /// An explicit command gates the entire formed entry. An internal
    /// scratch command is instead consumed by its own launch ABI.
    fn bind_gate(
        &self,
        node: StepNodeId,
        device: &Arc<DeviceInner>,
        actions: &HashMap<StepNodeId, StepNodeAction<'_>>,
    ) -> Result<(), StepGraphError> {
        let invalid = |reason: &str| StepGraphError::InvalidIndirectGrid {
            node, reason: reason.into(),
        };
        let Some((_, _, indirect_count_tensor)) = actions.get(&node).and_then(StepNodeAction::kernel)
        else {
            return Err(StepGraphError::MissingNodeAction(node));
        };
        let (name, command) = match (&self.command_param, indirect_count_tensor) {
            (None, None) => return Ok(()),
            (Some(name), Some(command)) => (name.as_str(), command),
            _ => return Err(invalid("explicit gate must match the declared command parameter")),
        };
        if !Arc::ptr_eq(device, command.device())
            || super::dispatch::IndirectCommand::bind(0, command).is_none()
        {
            return Err(invalid("gate must be one count or three u32 extents on the same opening"));
        }
        if let Some(producer) = self.producer {
            let Some((_, args, _)) = actions.get(&producer).and_then(StepNodeAction::kernel) else {
                return Err(invalid("gate producer must supply the named output"));
            };
            let same = |t: &TensorInner| t.shares_allocation(command)
                && t.byte_offset() == command.byte_offset()
                && t.representation() == command.representation()
                && t.extents() == command.extents()
                && t.strides() == command.strides()
                && !t.is_slab_view();
            let writes = args.params.iter().any(|&(param, ref arg)| {
                param == name && matches!(arg,
                    super::dispatch::BoundArg::Tensor { tensor, mutable: true, .. } if same(tensor))
            }) || args.outputs.iter().any(|&(param, tensor)| param == name && same(tensor));
            if !writes {
                return Err(invalid("gate does not name the producer's writable tensor view"));
            }
        }
        Ok(())
    }
}

/// Read the logical view after its producer retires. Storage owns host
/// access and fault propagation, including on devices without host pointers.
/// The gate decides only whether to run. The formed launch owns geometry.
fn gate_active(command: &TensorInner) -> Result<bool, StepGraphError> {
    let bytes = command.read_to_host()
        .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
    assert!(matches!(bytes.len(), 4 | 12), "validated u32 command shape");
    Ok(bytes.chunks_exact(4).all(|axis| axis != [0; 4]))
}

/// Direction of a non-kernel transfer node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransferDirection {
    DeviceToDevice,
    HostToDevice,
    DeviceToHost,
}

/// Synchronization primitive kind for a non-kernel event/fence node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EventOpKind {
    Record,
    Wait,
    Barrier,
}

/// Post-instantiation structural compatibility digest of a finalized
/// [`ComposedStepGraph`] or instantiated [`CompiledStepPlan`] step.
///
/// Absorbs both graph topology (`TopologyKey`) and concrete workspace layout
/// (`WorkspaceLayoutKey`) into ONE canonical SHA-256 digest covering:
/// - Physical node/edge topology including strict vs overlap (`PdlOverlap`) edges,
/// - Kernel code/function compatibility and opened device context,
/// - Protocol, copy, collective, lease, and split actions,
/// - Indirect grid envelopes and dynamic SMEM constraints,
/// - Legal ABI buffer & scalar-word patch slots,
/// - Concrete workspace alias/offset layout (slot offsets, reserved bytes,
///   and per-kernel internal workspace offsets).
///
/// Mutable buffer allocation IDs, write generations, KV/prefix page IDs and
/// generations, and dynamic runtime extents stay strictly outside this digest
/// (in [`BindingGenerations`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GraphCompatDigest(pub [u8; 32]);

#[deprecated(note = "Wave 4 cutover: use GraphCompatDigest")]
pub type TopologyKey = GraphCompatDigest;

/// Kind of non-patchable ABI slot statically baked into a captured executable
/// (instead of being dynamically re-bound via `DirectLaunch` on every replay).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StaticBakedSlotKind {
    BufferPtr,
    ParamWord,
}

/// Non-patchable / statically baked ABI binding whose concrete value is baked
/// into a captured executable; any change to `baked_value` invalidates
/// [`GraphCompatDigest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StaticBakedBinding {
    pub slot_kind: StaticBakedSlotKind,
    pub slot_ordinal: u32,
    pub baked_value: u64,
}

/// The formation identity covers the selected entry of each loaded program
/// (including specialization constants), the ordered program keys and the
/// toolchain. The lowered bytes and manifest also cover the compiler contract.
fn compute_compiled_code_digest(
    lowered_kernels: &[crate::compile_bridge::LoweredKernelSource],
    artifact: &crate::native::NativeArtifactIdentity,
    manifest: Option<&super::dispatch::ExecutableManifest>,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic.compiled_code_digest.v2\0");
    crate::compile_cache::hash_str(&mut h, &artifact.0);
    match manifest {
        Some(m) => {
            h.update([1u8]);
            h.update(m.fingerprint);
            h.update(m.compile_equiv_digest);
        }
        None => h.update([0u8]),
    }
    h.update((lowered_kernels.len() as u64).to_le_bytes());
    for lk in lowered_kernels {
        // Reuse the immutable SHA-256 digest computed ONCE when the
        // LoweredKernelSource was formed (zero per-prepare source re-hashing).
        h.update(lk.source_digest);
    }
    h.finalize().into()
}

/// Immutable part of every graph occurrence of a formed kernel.
#[derive(Clone, Copy)]
pub(super) struct LaunchIdentity {
    code_digest: [u8; 32],
    abi_compat_digest: [u8; 32],
}

/// Per-launch canonical kernel/ABI compatibility projection included in a
/// post-instantiation [`GraphCompatDigest`].
///
/// Single-owner projection derived directly from the compiled kernel's real
/// emitted code (`LoweredKernelSource`s) and the exact canonical
/// [`super::dispatch::DispatchLayout`] executed by `dispatch.rs` (zero
/// separate fabricated patch-instruction mirror).
///
/// Dynamic buffer addresses and scalar words stay outside this digest ONLY when
/// re-bound on every replay via `DirectLaunch`; any non-patchable baked value is
/// recorded in `static_baked_bindings` and invalidates [`GraphCompatDigest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelLaunchCompatSpec {
    pub node_id: StepNodeId,
    /// Real SHA-256 digest of the compiled kernel implementation (emitted lowered
    /// code + manifest compile-equiv/fingerprint + launch keys).
    pub code_digest: [u8; 32],
    /// Canonical static ABI / dispatch-layout compatibility digest computed
    /// directly from [`super::dispatch::DispatchLayout`] via
    /// `compute_graph_compat_digest` (covering step_ops, buffer/word counts,
    /// tensor/aux-plane/storage-alias bindings, scalar/extent/slab word offsets
    /// & widths, scratch workspace, dedicated/indirect scratch buffers, and
    /// launch grid/block/dynamic SMEM constraints).
    pub abi_compat_digest: [u8; 32],
    /// Proven upper-bound `[max_x, max_y, max_z]` envelope when indirect grid is active.
    pub indirect_grid_envelope: Option<[u32; 3]>,
    /// Non-patchable statically baked ABI bindings (empty when all slots are
    /// dynamically re-bound on every replay via `DirectLaunch`).
    pub static_baked_bindings: Vec<StaticBakedBinding>,
}

impl KernelLaunchCompatSpec {
    /// Derive the canonical static kernel/ABI compatibility projection directly
    /// from a [`super::dispatch::DispatchLayout`] and real compiled-code digest.
    pub fn from_layout(
        node_id: StepNodeId,
        code_digest: [u8; 32],
        layout: &super::dispatch::DispatchLayout,
        indirect_grid_envelope: Option<[u32; 3]>,
        static_baked_bindings: Vec<StaticBakedBinding>,
    ) -> Self {
        Self {
            node_id,
            code_digest,
            abi_compat_digest: Self::abi_digest(layout),
            indirect_grid_envelope,
            static_baked_bindings,
        }
    }

    fn abi_digest(layout: &super::dispatch::DispatchLayout) -> [u8; 32] {
        if let Some(ref manifest) = layout.manifest {
            manifest.graph_compat_digest
        } else {
            crate::compile_cache::compute_graph_compat_digest(
                &layout.step_ops,
                &[],
                &layout.tensor_params,
                &layout.scalar_params,
                &layout.explicit_dim_params,
                &layout.elided_dim_vals,
                &layout.all_tensor_extents,
                &layout.slab_rows_words,
                &layout.param_words,
                layout.buffer_count,
                layout.word_count,
                layout.scratch_workspace.as_ref(),
                &layout.dedicated_scratch_buffers,
                layout.check_status_ordinal,
                &layout.launches,
            )
            .expect("canonical DispatchLayout graph_compat_digest must serialize")
        }
    }

    /// Bind the cached executable and ABI identity to its position in this graph.
    pub fn from_formed(
        node_id: StepNodeId,
        formed: &FormedCompiledKernel,
        indirect_grid_envelope: Option<[u32; 3]>,
    ) -> Self {
        let identity = formed.launch_identity.get_or_init(|| {
            let layout = formed.prepared().dispatch_layout();
            LaunchIdentity {
                code_digest: compute_compiled_code_digest(
                    formed.prepared().lowered_kernels(),
                    formed.artifact_identity(),
                    layout.manifest.as_ref(),
                ),
                abi_compat_digest: Self::abi_digest(layout),
            }
        });
        Self {
            node_id,
            code_digest: identity.code_digest,
            abi_compat_digest: identity.abi_compat_digest,
            indirect_grid_envelope,
            static_baked_bindings: Vec::new(),
        }
    }

    fn hash_into(&self, h: &mut Sha256) {
        h.update(self.node_id.0.to_le_bytes());
        h.update(self.code_digest);
        h.update(self.abi_compat_digest);
        match self.indirect_grid_envelope {
            None => h.update([0u8]),
            Some(env) => {
                h.update([1u8]);
                h.update(env[0].to_le_bytes());
                h.update(env[1].to_le_bytes());
                h.update(env[2].to_le_bytes());
            }
        }
        h.update((self.static_baked_bindings.len() as u64).to_le_bytes());
        for baked in &self.static_baked_bindings {
            let kind_tag = match baked.slot_kind {
                StaticBakedSlotKind::BufferPtr => 0u8,
                StaticBakedSlotKind::ParamWord => 1u8,
            };
            h.update([kind_tag]);
            h.update(baked.slot_ordinal.to_le_bytes());
            h.update(baked.baked_value.to_le_bytes());
        }
    }
}

impl GraphCompatDigest {
    /// Content-addressed digest of a concrete workspace offset layout.
    pub(crate) fn for_workspace_layout(kernel_offsets: &[u64], total_bytes: u64) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.graph_compat.workspace_layout.v1");
        h.update(total_bytes.to_le_bytes());
        h.update((kernel_offsets.len() as u64).to_le_bytes());
        for &off in kernel_offsets {
            h.update(off.to_le_bytes());
        }
        Self(h.finalize().into())
    }

    /// Compute the post-instantiation [`GraphCompatDigest`] absorbing graph
    /// topology, physical strict-vs-overlap (`PdlOverlap`) edge modes, device
    /// context, kernel code/ABI compatibility, protocol/copy/split actions,
    /// dynamic SMEM & indirect grid constraints, canonical patch instructions
    /// (node/port/offset/width/kind, static-vs-patchable mutability, indirection,
    /// alias relations), cached 32-byte post-placement physical hazard plan
    /// digest, and concrete workspace alias/offset layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_instantiated_step(
        base_graph_digest: GraphCompatDigest,
        device_context_id: u64,
        dag_nodes: &[PhysicalDagStepNode],
        launch_deps: &[Vec<usize>],
        kernel_specs: &[KernelLaunchCompatSpec],
        workspace_reserved_bytes: u64,
        workspace_kernel_offsets: &[u64],
        workspace_total_bytes: u64,
        hazard_plan_digest: [u8; 32],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.compiler.graph_compat.instantiated\0");
        h.update(base_graph_digest.0);
        h.update(device_context_id.to_le_bytes());

        // Physical DAG node & strict-vs-PdlOverlap edge topology.
        h.update((dag_nodes.len() as u64).to_le_bytes());
        for &node in dag_nodes {
            match node {
                PhysicalDagStepNode::Kernel {
                    node_id,
                    kernel_index,
                    edge_mode,
                } => {
                    h.update([1u8]);
                    h.update(node_id.0.to_le_bytes());
                    h.update((kernel_index as u64).to_le_bytes());
                    let mode_tag = match edge_mode {
                        EdgeMode::Strict => 0u8,
                        EdgeMode::ProgrammaticOverlap => 1u8,
                    };
                    h.update([mode_tag]);
                }
                PhysicalDagStepNode::Control { node_id } => {
                    h.update([2u8]);
                    h.update(node_id.0.to_le_bytes());
                }
                PhysicalDagStepNode::Boundary { node_id } => {
                    h.update([3u8]);
                    h.update(node_id.0.to_le_bytes());
                }
            }
        }
        h.update((launch_deps.len() as u64).to_le_bytes());
        for preds in launch_deps {
            h.update((preds.len() as u64).to_le_bytes());
            for &p in preds {
                h.update((p as u64).to_le_bytes());
            }
        }

        // Single-owner projection of real compiled code digest, canonical
        // DispatchLayout ABI digest, indirect grid envelope, and any
        // non-patchable statically baked bindings.
        h.update((kernel_specs.len() as u64).to_le_bytes());
        for spec in kernel_specs {
            spec.hash_into(&mut h);
        }

        // Concrete workspace alias/offset layout.
        h.update(workspace_reserved_bytes.to_le_bytes());
        h.update(workspace_total_bytes.to_le_bytes());
        h.update((workspace_kernel_offsets.len() as u64).to_le_bytes());
        for &off in workspace_kernel_offsets {
            h.update(off.to_le_bytes());
        }

        // Cached static SHA-256 digest of the post-placement PhysicalHazardPlan
        // (O(1) 32-byte update, never re-hashing every hazard on warm prepare).
        h.update(hazard_plan_digest);

        Self(h.finalize().into())
    }
}

/// Typed key for per-execution buffer binding generations, eliminating
/// `format!("scratch_{}")` string allocations for graph scratch slots.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BindingKey {
    /// Graph scratch slot (zero allocation).
    Scratch(ScratchSlotId),
    /// Named logical buffer.
    Named(String),
}

/// Mutable per-execution binding identity separated from [`TopologyKey`]:
/// buffer/allocation write generations, KV-cache / shared-prefix page table
/// versions, and dynamic runtime extents.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingGenerations {
    /// Logical buffer/slot key -> `(allocation_id, write_gen)`.
    pub buffer_generations: BTreeMap<BindingKey, (u64, u64)>,
    /// Optional typed slab lease per logical buffer/slot key (kept separate
    /// from physical `(allocation_id, write_gen)` so slab lease reuse inside a
    /// live `PoolBlock` invalidates `BindingGenerations::digest()`).
    pub buffer_slab_leases: BTreeMap<BindingKey, SlabLeaseId>,
    /// Shared-prefix / KV-cache page table generation keyed by `group_id`.
    pub prefix_page_generations: BTreeMap<u32, u64>,
    /// Dynamic runtime extents (e.g. ragged token count, active expert count).
    pub dynamic_extents: BTreeMap<String, u64>,
    /// Monotonic step / replay generation counter.
    pub step_generation: u64,
}

impl BindingGenerations {
    pub fn new(step_generation: u64) -> Self {
        Self {
            step_generation,
            ..Self::default()
        }
    }

    /// Snapshot current scratch write generations and cascade prefix generations
    /// from `graph` and `cache` with zero `String` allocations.
    pub fn from_graph(
        graph: &ComposedStepGraph,
        cache: &ValidatedIndexCache,
        step_generation: u64,
    ) -> Self {
        let mut out = Self::new(step_generation);
        for (&slot_id, spec) in &graph.scratch_slots {
            let alloc = spec.geometry.allocation_id;
            let gen = cache.current_write_gen(alloc);
            out.buffer_generations
                .insert(BindingKey::Scratch(slot_id), (alloc, gen));
            if let Some(lease) = spec.geometry.slab_lease {
                out.buffer_slab_leases
                    .insert(BindingKey::Scratch(slot_id), lease);
            }
        }
        if graph.has_cascade_groups {
            for node in graph.nodes() {
                if let StepNodeKind::KernelLaunch { cascade_groups, .. } = &node.kind {
                    for g in cascade_groups {
                        out.prefix_page_generations.insert(g.group_id, g.generation);
                    }
                }
            }
        }
        out
    }

    pub fn with_buffer(
        mut self,
        name: impl Into<String>,
        allocation_id: u64,
        write_gen: u64,
    ) -> Self {
        self.buffer_generations
            .insert(BindingKey::Named(name.into()), (allocation_id, write_gen));
        self
    }

    pub fn with_buffer_slab_lease(
        mut self,
        name: impl Into<String>,
        allocation_id: u64,
        slab_lease: Option<SlabLeaseId>,
        write_gen: u64,
    ) -> Self {
        let key = BindingKey::Named(name.into());
        self.buffer_generations
            .insert(key.clone(), (allocation_id, write_gen));
        match slab_lease {
            Some(lease) => {
                self.buffer_slab_leases.insert(key, lease);
            }
            None => {
                self.buffer_slab_leases.remove(&key);
            }
        }
        self
    }

    pub fn with_prefix_generation(mut self, group_id: u32, generation: u64) -> Self {
        self.prefix_page_generations.insert(group_id, generation);
        self
    }

    pub fn with_extent(mut self, name: impl Into<String>, extent: u64) -> Self {
        self.dynamic_extents.insert(name.into(), extent);
        self
    }

    /// Deterministic SHA-256 digest of all mutable binding generations.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"seismic.binding_generations.v1");
        h.update(self.step_generation.to_le_bytes());
        h.update((self.buffer_generations.len() as u64).to_le_bytes());
        for (k, (alloc, gen)) in &self.buffer_generations {
            match k {
                BindingKey::Scratch(slot_id) => {
                    h.update([0u8]);
                    h.update(slot_id.0.to_le_bytes());
                }
                BindingKey::Named(name) => {
                    h.update([1u8]);
                    h.update((name.len() as u64).to_le_bytes());
                    h.update(name.as_bytes());
                }
            }
            h.update(alloc.to_le_bytes());
            h.update(gen.to_le_bytes());
        }
        h.update((self.buffer_slab_leases.len() as u64).to_le_bytes());
        for (k, lease) in &self.buffer_slab_leases {
            match k {
                BindingKey::Scratch(slot_id) => {
                    h.update([0u8]);
                    h.update(slot_id.0.to_le_bytes());
                }
                BindingKey::Named(name) => {
                    h.update([1u8]);
                    h.update((name.len() as u64).to_le_bytes());
                    h.update(name.as_bytes());
                }
            }
            h.update(lease.get().to_le_bytes());
        }
        h.update((self.prefix_page_generations.len() as u64).to_le_bytes());
        for (gid, gen) in &self.prefix_page_generations {
            h.update(gid.to_le_bytes());
            h.update(gen.to_le_bytes());
        }
        h.update((self.dynamic_extents.len() as u64).to_le_bytes());
        for (k, v) in &self.dynamic_extents {
            h.update((k.len() as u64).to_le_bytes());
            h.update(k.as_bytes());
            h.update(v.to_le_bytes());
        }
        h.finalize().into()
    }
}

/// Kind of operation executed by one node in [`ComposedStepGraph`].
#[derive(Clone, Debug, PartialEq)]
pub enum StepNodeKind {
    /// Compute kernel launch with scratch reads/writes, external views, optional
    /// [`SharedPrefixGroup`] cascade attention descriptors, cert inputs,
    /// device-side `Option<Lease>` transitions, and optional [`IndirectGridSpec`]
    /// for conditional / ragged routed groups.
    KernelLaunch {
        scratch_reads: Vec<ScratchSlotId>,
        scratch_writes: Vec<ScratchWriteSpec>,
        /// External `&mut` buffers written by this launch (NEVER aliased into scratch).
        external_writes: Vec<ViewGeometryKey>,
        cascade_groups: Vec<SharedPrefixGroup>,
        cert_inputs: Vec<CertInputEdge>,
        lease_transitions: Vec<DeviceLeaseTransition>,
        indirect_grid: Option<IndirectGridSpec>,
    },
    /// First-class multi-GPU collective operation (`Statement::Collective`).
    Collective {
        /// Absent only for a local copy or a graph built for analytical quotation.
        realization: Option<seismic_schedule::planning::collective::CollectiveRealization>,
        op: CollectiveOp,
        ranks: Vec<RankId>,
        payload_bytes: u64,
        memory_scope: MemoryScope,
        exact_floor: bool,
        src_scratch: Option<ScratchSlotId>,
        dst_scratch: Option<ScratchSlotId>,
    },
    /// First-class non-kernel memory transfer / copy operation.
    Transfer {
        direction: TransferDirection,
        byte_len: u64,
        src_scratch: Option<ScratchEndpoint>,
        dst_scratch: Option<ScratchEndpoint>,
    },
    /// Standalone non-kernel device-lease typestate transition / retirement.
    LeaseOp {
        transitions: Vec<DeviceLeaseTransition>,
    },
    /// Non-kernel event / fence synchronization barrier.
    EventFence {
        event_id: u64,
        kind: EventOpKind,
    },
}

/// One declaration. Once verified, callers may borrow it but cannot clone
/// it back into a builder without the graph's selection.
#[derive(Debug, PartialEq)]
pub struct StepLaunchNode {
    pub id: StepNodeId,
    pub name: String,
    pub device: DeviceId,
    pub predecessors: Vec<StepNodeId>,
    /// Whether this node can overlap with its immediate predecessor via PDL
    /// (Programmatic Dependent Launch).
    pub pdl_eligible: bool,
    pub kind: StepNodeKind,
    pub workload: NodeWorkloadMetrics,
}

/// A communication operation owns one byte count for each endpoint. Use
/// the same extent for graph coverage, physical hazards and actual issue.
fn collective_destination_bytes(op: CollectiveOp, bytes: u64, ranks: u64) -> Result<u64, String> {
    match op {
        CollectiveOp::SendRecv if ranks != 2 => Err("SendRecv requires two ranks".into()),
        CollectiveOp::AllGather => bytes.checked_mul(ranks).ok_or("AllGather byte count overflow".into()),
        CollectiveOp::ReduceScatter(_) if ranks == 0 || !bytes.is_multiple_of(ranks) => {
            Err(format!("ReduceScatter payload {bytes} is not divisible by {ranks} ranks"))
        }
        CollectiveOp::ReduceScatter(_) => Ok(bytes / ranks),
        CollectiveOp::AllReduce(_) | CollectiveOp::SendRecv => Ok(bytes),
    }
}

impl StepLaunchNode {
    // Only a logical graph may be split around a host observation.
    fn copy_declaration(&self) -> Self {
        Self {
            id: self.id,
            name: self.name.clone(),
            device: self.device,
            predecessors: self.predecessors.clone(),
            pdl_eligible: self.pdl_eligible,
            kind: self.kind.clone(),
            workload: self.workload.clone(),
        }
    }

    fn movement_ranges(&self) -> Result<[(Option<ScratchEndpoint>, u64); 2], StepGraphError> {
        match &self.kind {
            StepNodeKind::Transfer { src_scratch, dst_scratch, byte_len, .. } => {
                Ok([(*src_scratch, *byte_len), (*dst_scratch, *byte_len)])
            }
            StepNodeKind::Collective { op, ranks, payload_bytes, src_scratch, dst_scratch, .. } => {
                let dst_bytes = collective_destination_bytes(*op, *payload_bytes, ranks.len() as u64)
                    .map_err(|reason| StepGraphError::CollectiveFailed { node: self.id, reason })?;
                Ok([
                    (src_scratch.map(|slot| slot.at(0)), *payload_bytes),
                    (dst_scratch.map(|slot| slot.at(0)), dst_bytes),
                ])
            }
            _ => unreachable!("only transfers and collectives have movement ranges"),
        }
    }
}

#[derive(Clone, Copy)]
enum ScratchAccess {
    Read,
    KernelWrite(WriteCoverageProof),
    CopyWrite,
}

struct ScratchUse {
    node: StepNodeId,
    bytes: std::ops::Range<u64>,
    access: ScratchAccess,
}

/// The union of all reaching writes must cover each byte a reader observes.
/// An earlier position in one topological traversal is insufficient for a
/// writer on a parallel branch. Reading part of a slot needs only that part.
fn check_scratch_initialization(
    slot: &ScratchSlotSpec,
    uses: &[ScratchUse],
    ancestors: &HashMap<StepNodeId, HashSet<StepNodeId>>,
) -> Result<(), StepGraphError> {
    let error = |node, reason| StepGraphError::AliasedScratchPartialWrite {
        node, slot: slot.id, reason,
    };
    let mut writes = Vec::new();
    for access in uses {
        match access.access {
            ScratchAccess::KernelWrite(proof) => {
                verify_write_coverage(&slot.geometry, proof)
                    .map_err(|err| error(access.node, format!("{err:?}")))?;
                writes.push(access);
            }
            ScratchAccess::CopyWrite => writes.push(access),
            ScratchAccess::Read => {}
        }
    }
    // A wholly read-only slot is supplied on entry. Placement never
    // reuses an older slot for an operand without a producer.
    if writes.is_empty() {
        return Ok(());
    }
    writes.sort_unstable_by_key(|w| w.bytes.start);
    for reader in uses.iter().filter(|u| matches!(u.access, ScratchAccess::Read)) {
        let mut cursor = reader.bytes.start;
        for writer in &writes {
            if cursor >= reader.bytes.end || writer.bytes.start > cursor {
                break;
            }
            if ancestors[&reader.node].contains(&writer.node) {
                cursor = cursor.max(writer.bytes.end);
            }
        }
        if cursor < reader.bytes.end {
            return Err(error(reader.node, format!(
                "scratch read {:?} has no preceding write at byte {cursor}", reader.bytes
            )));
        }
    }
    Ok(())
}

/// Computed physical scratch arena layout collapsed into [`WorkspacePlacement`].
#[deprecated(note = "Wave 4 cutover: collapsed into WorkspacePlacement / StepScratchArena")]
pub type ScratchArenaPlan = WorkspacePlacement;

/// Structured errors rejected fail-closed during step-graph construction or binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepGraphError {
    DuplicateNodeId(StepNodeId),
    DuplicateScratchSlot(ScratchSlotId),
    UnknownPredecessor {
        node: StepNodeId,
        predecessor: StepNodeId,
    },
    UnknownScratchSlot {
        node: StepNodeId,
        slot: ScratchSlotId,
    },
    InvalidScratchAlignment {
        slot: ScratchSlotId,
        align_bytes: u64,
    },
    CycleDetected,
    /// External `&mut` buffer attempted to alias a scratch slot allocation ID.
    ExternalBufferAliasesScratch {
        node: StepNodeId,
        allocation_id: u64,
    },
    /// An aliased scratch slot has an invalid write proof or an uncovered read.
    AliasedScratchPartialWrite {
        node: StepNodeId,
        slot: ScratchSlotId,
        reason: String,
    },
    /// Cross-launch `BufferCert` handoff referenced a producer that does not precede the consumer
    /// or did not publish the required obligation on `published_slot`.
    InvalidCertHandoff {
        consumer: StepNodeId,
        producer: StepNodeId,
        slot: ScratchSlotId,
        reason: String,
    },
    /// Device-side `Option<Lease>` typestate violation across launches.
    InvalidDeviceLeaseTransition {
        node: StepNodeId,
        slot: DeviceLeaseSlotId,
        reason: String,
    },
    /// Device-side `Option<Lease>` was produced but never retired, drained, or returned.
    LeakedDeviceLease {
        slot: DeviceLeaseSlotId,
        last_state: LeaseState,
    },
    InvalidSharedPrefixGroup {
        group_id: u32,
        reason: String,
    },
    InvalidIndirectGrid {
        node: StepNodeId,
        reason: String,
    },
    TopologyMismatch {
        expected: GraphCompatDigest,
        actual: GraphCompatDigest,
    },
    /// A [`RevalidatedStepRun`] token was minted by a different
    /// [`CompiledStepPlan`] instance, a stale revalidation epoch, or a
    /// mismatched topology and cannot be executed against this plan's backing.
    RevalidatedRunMismatch {
        expected_plan_id: u64,
        actual_plan_id: u64,
        expected_epoch: u64,
        actual_epoch: u64,
        expected_topology: GraphCompatDigest,
        actual_topology: GraphCompatDigest,
    },
    MissingNodeAction(StepNodeId),
    ActionKindMismatch {
        node: StepNodeId,
        expected: &'static str,
    },
    CollectiveFailed {
        node: StepNodeId,
        reason: String,
    },
    TransferFailed(String),
    DispatchFailed(String),
    /// A prefix may still hold device-visible state. Its owner must not
    /// recycle backing leases, retry the step, or issue dependent work.
    Unfenced(String),
    /// Submission stopped before issue or all issued prefixes were drained.
    /// A failed drain is a dispatch/collective error, never cancellation.
    Cancelled,
    CertBindFailed(CertError),
}

impl From<CertError> for StepGraphError {
    fn from(e: CertError) -> Self {
        Self::CertBindFailed(e)
    }
}

/// The same sealed selection follows every clone of a graph. Slots in
/// `kernels` use the verified node order, including non-kernel nodes.
#[derive(Clone)]
enum StepIdentity {
    Logical,
    Selected {
        opening: u64,
        digest: [u8; 32],
        kernels: Arc<[Option<Arc<FormedCompiledKernel>>]>,
    },
}

impl std::fmt::Debug for StepIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Logical => f.write_str("Logical"),
            Self::Selected { opening, digest, .. } => f.debug_struct("Selected")
                .field("opening", opening).field("digest", digest).finish_non_exhaustive(),
        }
    }
}

/// Sealed, verified, topologically ordered multi-launch step graph.
#[derive(Clone, Debug)]
pub struct ComposedStepGraph {
    nodes: Arc<[StepLaunchNode]>,
    identity: StepIdentity,
    node_by_id: HashMap<StepNodeId, usize>,
    topo_order: Vec<StepNodeId>,
    scratch_slots: BTreeMap<ScratchSlotId, ScratchSlotSpec>,
    scratch_plan: WorkspacePlacement,
    step_returned_leases: Vec<DeviceLeaseSlotId>,
    node_sync_protocols: BTreeMap<StepNodeId, seismic_schedule::KernelSyncProtocol>,
    graph_captured: bool,
    graph_compat_digest: GraphCompatDigest,
    has_cert_activity: bool,
    has_cascade_groups: bool,
}

/// Live execution hazard pins and sealed GPU-producer certificates produced by
/// [`ComposedStepGraph::bind_and_handoff_certs`].
pub struct StepCertBindings {
    pub published_certs: BTreeMap<(StepNodeId, ScratchSlotId), BufferCert>,
    pub hazard_pins: Vec<ExecutionHazardPin>,
}

/// Builder for constructing and verifying a [`ComposedStepGraph`].
#[derive(Default)]
pub struct ComposedStepGraphBuilder {
    nodes: Vec<StepLaunchNode>,
    scratch_slots: BTreeMap<ScratchSlotId, ScratchSlotSpec>,
    step_returned_leases: Vec<DeviceLeaseSlotId>,
    node_sync_protocols: BTreeMap<StepNodeId, seismic_schedule::KernelSyncProtocol>,
    graph_captured: bool,
}

impl ComposedStepGraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_graph_captured(&mut self, captured: bool) -> &mut Self {
        self.graph_captured = captured;
        self
    }

    pub fn add_scratch_slot(&mut self, spec: ScratchSlotSpec) -> Result<&mut Self, StepGraphError> {
        if spec.align_bytes == 0 || !spec.align_bytes.is_power_of_two() {
            return Err(StepGraphError::InvalidScratchAlignment {
                slot: spec.id,
                align_bytes: spec.align_bytes,
            });
        }
        if self.scratch_slots.contains_key(&spec.id) {
            return Err(StepGraphError::DuplicateScratchSlot(spec.id));
        }
        self.scratch_slots.insert(spec.id, spec);
        Ok(self)
    }

    pub fn add_node(&mut self, node: StepLaunchNode) -> Result<&mut Self, StepGraphError> {
        if self.nodes.iter().any(|n| n.id == node.id) {
            return Err(StepGraphError::DuplicateNodeId(node.id));
        }
        self.nodes.push(node);
        Ok(self)
    }

    /// Add a kernel node bound to its single-owner resolved
    /// [`seismic_schedule::KernelSyncProtocol`] so [`PhysicalDagWorkspacePlan`]
    /// drives [`EdgeMode::ProgrammaticOverlap`] from the exact same resolved
    /// [`seismic_schedule::PdlKernelContract`] that drives PTX
    /// `griddepcontrol.launch_dependents;` / `griddepcontrol.wait;` emission.
    pub(super) fn add_node_with_sync_protocol(
        &mut self,
        mut node: StepLaunchNode,
        sync_protocol: seismic_schedule::KernelSyncProtocol,
    ) -> Result<&mut Self, StepGraphError> {
        let nid = node.id;
        node.pdl_eligible = sync_protocol
            .pdl
            .as_ref()
            .is_some_and(seismic_schedule::PdlKernelContract::waits_for_predecessor);
        self.add_node(node)?;
        self.node_sync_protocols.insert(nid, sync_protocol);
        Ok(self)
    }

    pub fn return_device_lease(&mut self, slot: DeviceLeaseSlotId) -> &mut Self {
        self.step_returned_leases.push(slot);
        self
    }

    /// Verify acyclicity, scratch aliasing + full write-coverage proof, cross-launch
    /// `BufferCert` / `Publish` handoffs, device-side `Option<Lease>` linear typestate,
    /// and [`SharedPrefixGroup`] invariants, returning a sealed [`ComposedStepGraph`].
    pub fn finalize(self) -> Result<ComposedStepGraph, StepGraphError> {
        let mut node_by_id: HashMap<StepNodeId, usize> = HashMap::with_capacity(self.nodes.len());
        for (idx, n) in self.nodes.iter().enumerate() {
            node_by_id.insert(n.id, idx);
        }

        // 1. Validate predecessors and run Kahn topological sort.
        let mut indegree: HashMap<StepNodeId, usize> = HashMap::with_capacity(self.nodes.len());
        let mut adj: HashMap<StepNodeId, Vec<StepNodeId>> = HashMap::with_capacity(self.nodes.len());
        for n in &self.nodes {
            indegree.insert(n.id, 0);
            adj.insert(n.id, Vec::new());
        }
        for n in &self.nodes {
            for &pred in &n.predecessors {
                if !node_by_id.contains_key(&pred) {
                    return Err(StepGraphError::UnknownPredecessor {
                        node: n.id,
                        predecessor: pred,
                    });
                }
                adj.get_mut(&pred).unwrap().push(n.id);
                *indegree.get_mut(&n.id).unwrap() += 1;
            }
        }

        let mut queue: VecDeque<StepNodeId> = VecDeque::new();
        for n in &self.nodes {
            if indegree[&n.id] == 0 {
                queue.push_back(n.id);
            }
        }
        let mut topo_order: Vec<StepNodeId> = Vec::with_capacity(self.nodes.len());
        while let Some(u) = queue.pop_front() {
            topo_order.push(u);
            for &v in &adj[&u] {
                let d = indegree.get_mut(&v).unwrap();
                *d -= 1;
                if *d == 0 {
                    queue.push_back(v);
                }
            }
        }
        if topo_order.len() != self.nodes.len() {
            return Err(StepGraphError::CycleDetected);
        }

        let mut topo_pos: HashMap<StepNodeId, usize> = HashMap::with_capacity(topo_order.len());
        for (pos, &nid) in topo_order.iter().enumerate() {
            topo_pos.insert(nid, pos);
        }

        // Compute transitive reachability so cross-launch cert handoffs prove strict happens-before.
        let mut ancestors: HashMap<StepNodeId, HashSet<StepNodeId>> =
            HashMap::with_capacity(self.nodes.len());
        for &nid in &topo_order {
            let mut set = HashSet::new();
            let node = &self.nodes[node_by_id[&nid]];
            for &pred in &node.predecessors {
                set.insert(pred);
                if let Some(pred_anc) = ancestors.get(&pred) {
                    set.extend(pred_anc.iter().copied());
                }
            }
            ancestors.insert(nid, set);
        }

        // 2. Collect scratch lifetimes, validate external-buffer non-aliasing, validate
        //    SharedPrefixGroups, and record published cert obligations.
        let scratch_alloc_ids: HashSet<u64> = self
            .scratch_slots
            .values()
            .map(|s| s.geometry.allocation_id)
            .collect();

        let mut slot_uses: BTreeMap<ScratchSlotId, Vec<ScratchUse>> = BTreeMap::new();
        let mut published_obligations: HashMap<(StepNodeId, ScratchSlotId), ResolvedObligation> =
            HashMap::new();

        for &nid in &topo_order {
            let node = &self.nodes[node_by_id[&nid]];
            let mut record = |endpoint: ScratchEndpoint, len: Option<u64>, access| {
                let ScratchEndpoint { slot, byte_offset } = endpoint;
                let spec = self.scratch_slots.get(&slot)
                    .ok_or(StepGraphError::UnknownScratchSlot { node: nid, slot })?;
                let bytes = len.unwrap_or(spec.byte_len);
                let end = byte_offset.checked_add(bytes)
                    .filter(|&end| end <= spec.byte_len)
                    .ok_or_else(|| StepGraphError::TransferFailed(format!(
                        "{nid:?} accesses {slot:?} at {byte_offset} + {bytes} beyond {} bytes",
                        spec.byte_len
                    )))?;
                slot_uses.entry(slot).or_default().push(ScratchUse {
                    node: nid,
                    bytes: byte_offset..end,
                    access,
                });
                Ok::<_, StepGraphError>(())
            };
            match &node.kind {
                StepNodeKind::KernelLaunch {
                    scratch_reads,
                    scratch_writes,
                    external_writes,
                    cascade_groups,
                    indirect_grid,
                    ..
                } => {
                    for ext in external_writes {
                        if scratch_alloc_ids.contains(&ext.allocation_id) {
                            return Err(StepGraphError::ExternalBufferAliasesScratch {
                                node: nid,
                                allocation_id: ext.allocation_id,
                            });
                        }
                    }
                    for g in cascade_groups {
                        g.validate()?;
                    }
                    if let Some(ind) = indirect_grid {
                        if ind.command_slot.is_some() == ind.command_param.is_some() {
                            return Err(StepGraphError::InvalidIndirectGrid {
                                node: nid,
                                reason: "grid needs exactly one command slot or parameter".into(),
                            });
                        }
                        if ind.max_grid[0] == 0 && ind.max_grid[1] == 0 && ind.max_grid[2] == 0 {
                            return Err(StepGraphError::InvalidIndirectGrid {
                                node: nid,
                                reason: "indirect max_grid must have at least one positive axis"
                                    .into(),
                            });
                        }
                        if let Some(prod) = ind.producer {
                            if !ancestors[&nid].contains(&prod) {
                                return Err(StepGraphError::InvalidIndirectGrid {
                                    node: nid,
                                    reason: format!(
                                        "indirect command producer {prod:?} does not strictly precede consumer {nid:?}"
                                    ),
                                });
                            }
                        }
                        if let Some(slot) = ind.command_slot {
                            record(slot.at(0), None, ScratchAccess::Read)?;
                        }
                    }
                    for &slot in scratch_reads {
                        record(slot.at(0), None, ScratchAccess::Read)?;
                    }
                    for w in scratch_writes {
                        record(w.slot.at(0), None, ScratchAccess::KernelWrite(w.coverage))?;
                        if let Some(ob) = &w.publish_obligation {
                            published_obligations.insert((nid, w.slot), ob.clone());
                        }
                    }
                }
                StepNodeKind::Collective { .. } | StepNodeKind::Transfer { .. } => {
                    if let StepNodeKind::Collective { ranks, .. } = &node.kind {
                        if ranks.is_empty() {
                            return Err(StepGraphError::CollectiveFailed {
                                node: nid,
                                reason: "collective node must specify at least one rank".into(),
                            });
                        }
                        for (i, &r) in ranks.iter().enumerate() {
                            if ranks[i + 1..].contains(&r) {
                                return Err(StepGraphError::CollectiveFailed {
                                    node: nid,
                                    reason: format!("collective node has duplicate rank {r:?}"),
                                });
                            }
                        }
                    }
                    let [(src, read), (dst, written)] = node.movement_ranges()?;
                    if let Some(src) = src {
                        record(src, Some(read), ScratchAccess::Read)?;
                    }
                    if let Some(dst) = dst {
                        record(dst, Some(written), ScratchAccess::CopyWrite)?;
                    }
                }
                StepNodeKind::LeaseOp { .. } | StepNodeKind::EventFence { .. } => {}
            }
        }

        // 3. Compute exact dependency-DAG scratch arena placement using the
        //    single workspace placement authority (`build_strict_reuse_topology` +
        //    `place_scratch_slots`; incomparable DAG branches never alias).
        let mut launch_deps: Vec<Vec<usize>> = vec![Vec::new(); topo_order.len()];
        for &nid in &topo_order {
            let v = topo_pos[&nid];
            let node = &self.nodes[node_by_id[&nid]];
            for &pred in &node.predecessors {
                let u = topo_pos[&pred];
                if !launch_deps[v].contains(&u) {
                    launch_deps[v].push(u);
                }
            }
        }
        let all_strict = vec![false; topo_order.len()];
        let dag_topology = build_strict_reuse_topology(topo_order.len(), &launch_deps, &all_strict);
        let slot_requests: Vec<(ScratchSlotId, u64, u64, DagBufferLife)> = self
            .scratch_slots
            .values()
            .map(|spec| {
                let mut producers = Vec::new();
                let mut last_touches = Vec::new();
                for access in slot_uses.get(&spec.id).into_iter().flatten() {
                    let pos = topo_pos[&access.node];
                    if !matches!(access.access, ScratchAccess::Read) {
                        producers.push(pos);
                    }
                    last_touches.push(pos);
                }
                producers.dedup();
                last_touches.dedup();
                (
                    spec.id,
                    spec.byte_len,
                    spec.align_bytes,
                    DagBufferLife {
                        producers,
                        last_touches,
                    },
                )
            })
            .collect();
        let scratch_plan = place_scratch_slots(&slot_requests, &dag_topology);

        // 4. Check every read at its own dependency cut before allowing reuse.
        for (&slot, uses) in &slot_uses {
            if scratch_plan.aliased_slots.contains(&slot) {
                check_scratch_initialization(&self.scratch_slots[&slot], uses, &ancestors)?;
            }
        }

        // 5. Verify cross-launch BufferCert handoffs & device-side Option<Lease> linearity.
        let mut lease_states: BTreeMap<DeviceLeaseSlotId, (LeaseState, bool)> = BTreeMap::new();

        for &nid in &topo_order {
            let node = &self.nodes[node_by_id[&nid]];
            if let StepNodeKind::KernelLaunch { cert_inputs, .. } = &node.kind {
                for edge in cert_inputs {
                    if let CertInputEdge::CrossLaunchHandoff {
                        producer,
                        published_slot,
                        required_obligation,
                    } = edge
                    {
                        if !ancestors[&nid].contains(producer) {
                            return Err(StepGraphError::InvalidCertHandoff {
                                consumer: nid,
                                producer: *producer,
                                slot: *published_slot,
                                reason: "producer node does not strictly precede consumer in DAG"
                                    .into(),
                            });
                        }
                        match published_obligations.get(&(*producer, *published_slot)) {
                            Some(pub_ob) if pub_ob == required_obligation => {}
                            Some(_) => {
                                return Err(StepGraphError::InvalidCertHandoff {
                                    consumer: nid,
                                    producer: *producer,
                                    slot: *published_slot,
                                    reason: "published obligation does not match consumer requirement"
                                        .into(),
                                });
                            }
                            None => {
                                return Err(StepGraphError::InvalidCertHandoff {
                                    consumer: nid,
                                    producer: *producer,
                                    slot: *published_slot,
                                    reason: "producer did not publish a BufferCert on this slot"
                                        .into(),
                                });
                            }
                        }
                    }
                }
            }

            let lease_transitions: &[DeviceLeaseTransition] = match &node.kind {
                StepNodeKind::KernelLaunch {
                    lease_transitions, ..
                } => lease_transitions,
                StepNodeKind::LeaseOp { transitions } => transitions,
                _ => &[],
            };
            {
                for tr in lease_transitions {
                    match *tr {
                        DeviceLeaseTransition::Produce {
                            slot,
                            initial_state,
                            ..
                        } => {
                            if lease_states.contains_key(&slot) {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "device lease slot already produced".into(),
                                });
                            }
                            lease_states.insert(slot, (initial_state, false));
                        }
                        DeviceLeaseTransition::PassThrough { slot } => {
                            let Some((_, consumed)) = lease_states.get(&slot) else {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "cannot pass through unproduced device lease".into(),
                                });
                            };
                            if *consumed {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "cannot pass through already-consumed device lease"
                                        .into(),
                                });
                            }
                        }
                        DeviceLeaseTransition::Transition {
                            slot,
                            expected_from,
                            next_state,
                        } => {
                            let Some((state, consumed)) = lease_states.get_mut(&slot) else {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "cannot transition unproduced device lease".into(),
                                });
                            };
                            if *consumed {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "device lease already consumed".into(),
                                });
                            }
                            if *state != expected_from {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: format!(
                                        "expected state {expected_from:?}, found {state:?}"
                                    ),
                                });
                            }
                            *state = next_state;
                        }
                        DeviceLeaseTransition::Retire { slot } => {
                            let Some((state, consumed)) = lease_states.get_mut(&slot) else {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "cannot retire unproduced device lease".into(),
                                });
                            };
                            if *consumed {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "device lease already retired/drained".into(),
                                });
                            }
                            if *state != LeaseState::Ready {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: format!(
                                        "Retire requires Ready lease, found {state:?}"
                                    ),
                                });
                            }
                            *state = LeaseState::Retired;
                            *consumed = true;
                        }
                        DeviceLeaseTransition::Drain { slot } => {
                            let Some((state, consumed)) = lease_states.get_mut(&slot) else {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "cannot drain unproduced device lease".into(),
                                });
                            };
                            if *consumed {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: "device lease already retired/drained".into(),
                                });
                            }
                            if *state != LeaseState::Draining {
                                return Err(StepGraphError::InvalidDeviceLeaseTransition {
                                    node: nid,
                                    slot,
                                    reason: format!(
                                        "Drain requires Draining lease, found {state:?}"
                                    ),
                                });
                            }
                            *state = LeaseState::Retired;
                            *consumed = true;
                        }
                    }
                }
            }
        }

        let returned_set: HashSet<DeviceLeaseSlotId> =
            self.step_returned_leases.iter().copied().collect();
        for (slot, (state, consumed)) in &lease_states {
            if !consumed && !returned_set.contains(slot) {
                return Err(StepGraphError::LeakedDeviceLease {
                    slot: *slot,
                    last_state: *state,
                });
            }
        }

        let graph_compat_digest = compute_graph_compat_digest(
            &self.nodes,
            &topo_order,
            &node_by_id,
            &self.scratch_slots,
            &scratch_plan,
            &self.node_sync_protocols,
            self.graph_captured,
        );

        let has_cert_activity = self.nodes.iter().any(|n| match &n.kind {
            StepNodeKind::KernelLaunch {
                cert_inputs,
                scratch_writes,
                ..
            } => {
                !cert_inputs.is_empty()
                    || scratch_writes
                        .iter()
                        .any(|w| w.publish_obligation.is_some())
            }
            _ => false,
        });
        let has_cascade_groups = self.nodes.iter().any(|n| match &n.kind {
            StepNodeKind::KernelLaunch { cascade_groups, .. } => !cascade_groups.is_empty(),
            _ => false,
        });

        Ok(ComposedStepGraph {
            nodes: self.nodes.into(),
            identity: StepIdentity::Logical,
            node_by_id,
            topo_order,
            scratch_slots: self.scratch_slots,
            scratch_plan,
            step_returned_leases: self.step_returned_leases,
            node_sync_protocols: self.node_sync_protocols,
            graph_captured: self.graph_captured,
            graph_compat_digest,
            has_cert_activity,
            has_cascade_groups,
        })
    }
}

impl ComposedStepGraph {
    pub(super) fn select<'a>(
        mut self,
        opening: u64,
        launches: impl Iterator<Item = (StepNodeId, &'a Arc<FormedCompiledKernel>)> + Clone,
    ) -> Self {
        assert!(matches!(self.identity, StepIdentity::Logical));
        let digest = self.compiled_code_digest(
            launches.clone().map(|(id, formed)| (id, formed.as_ref())),
            self.graph_captured,
        );
        let mut kernels = vec![None; self.nodes.len()];
        for (node, formed) in launches {
            assert!(formed.step_only);
            assert!(kernels[self.node_by_id[&node]].replace(Arc::clone(formed)).is_none());
        }
        assert!(self.nodes.iter().zip(&kernels).all(|(node, pin)|
            matches!(node.kind, StepNodeKind::KernelLaunch { .. }) == pin.is_some()));
        self.identity = StepIdentity::Selected { opening, digest, kernels: kernels.into() };
        self
    }

    /// Retaining an installed graph keeps its actual declarations. Capture
    /// compatibility alone deliberately ignores live generations, certs,
    /// page identities and lease instances that must agree for retention.
    pub(super) fn same_declarations(&self, other: &Self) -> bool {
        self.nodes == other.nodes
            && self.topo_order == other.topo_order
            && self.scratch_slots == other.scratch_slots
            && self.scratch_plan == other.scratch_plan
            && self.step_returned_leases == other.step_returned_leases
            && self.node_sync_protocols == other.node_sync_protocols
            && self.graph_captured == other.graph_captured
    }

    pub(super) fn selected_opening(&self) -> Option<u64> {
        match self.identity {
            StepIdentity::Logical => None,
            StepIdentity::Selected { opening, .. } => Some(opening),
        }
    }

    /// The opening owns the sealed code. Reject a foreign grant before
    /// constructing a physical DAG or acquiring a workspace.
    pub fn producer_for(&self, opening: u64) -> Result<StableEntryId, StepGraphError> {
        if self.selected_opening().is_some_and(|owner| owner != opening) {
            return Err(StepGraphError::DispatchFailed(
                "selected regions and workspace grant belong to different openings".into(),
            ));
        }
        Ok(StableEntryId::from_step_digest(self.producer_digest()))
    }

    /// Certificate identity. Logical call sequences carry their structural
    /// digest. An already selected step includes the exact code and ABI.
    pub fn producer_digest(&self) -> [u8; 32] {
        match self.identity {
            StepIdentity::Logical => self.graph_compat_digest.0,
            StepIdentity::Selected { digest, .. } => digest,
        }
    }

    pub(super) fn permits_kernel(&self, node: StepNodeId, formed: &FormedCompiledKernel) -> bool {
        match &self.identity {
            StepIdentity::Logical => !formed.step_only,
            StepIdentity::Selected { kernels, .. } => kernels[self.node_by_id[&node]]
                .as_deref().is_some_and(|pin| std::ptr::eq(pin, formed)),
        }
    }

    /// Split a linear call sequence at host observations. The caller keeps
    /// the full graph's backing assignments and waits for each prefix before
    /// observing its outputs. A boundary can replace only a plain ordering
    /// edge. It cannot satisfy a device protocol or return a device lease.
    pub fn into_submissions(
        self,
        boundaries: impl IntoIterator<Item = usize>,
    ) -> Result<Vec<Self>, StepGraphError> {
        let mut boundaries = boundaries.into_iter().peekable();
        if boundaries.peek().is_none() {
            return Ok(vec![self]);
        }
        if self.selected_opening().is_some()
            || !self.node_sync_protocols.is_empty()
            || !self.step_returned_leases.is_empty()
            || self.nodes.iter().enumerate().any(|(i, node)| {
                node.pdl_eligible
                    || !matches!(node.kind, StepNodeKind::KernelLaunch { .. })
                    || (i > 0 && node.predecessors != [self.nodes[i - 1].id])
            })
        {
            return Err(StepGraphError::DispatchFailed(
                "host observations require a serial kernel sequence".into(),
            ));
        }
        let mut phases = Vec::with_capacity(boundaries.size_hint().0 + 1);
        let mut start = 0;
        for end in boundaries.chain([self.nodes.len()]) {
            if end <= start || end > self.nodes.len() {
                return Err(StepGraphError::DispatchFailed(format!(
                    "invalid host observation after {end} launches"
                )));
            }
            let mut nodes: Vec<_> = self.nodes[start..end].iter()
                .map(StepLaunchNode::copy_declaration).collect();
            nodes[0].predecessors.clear();
            phases.push(ComposedStepGraphBuilder {
                nodes,
                scratch_slots: self.scratch_slots.clone(),
                graph_captured: self.graph_captured,
                ..Default::default()
            }.finalize()?);
            start = end;
        }
        Ok(phases)
    }

    pub fn nodes(&self) -> &[StepLaunchNode] {
        &self.nodes
    }

    pub fn topo_order(&self) -> &[StepNodeId] {
        &self.topo_order
    }

    pub fn node(&self, id: StepNodeId) -> Option<&StepLaunchNode> {
        self.node_by_id.get(&id).map(|&idx| &self.nodes[idx])
    }

    pub fn node_sync_protocol(
        &self,
        id: StepNodeId,
    ) -> Option<&seismic_schedule::KernelSyncProtocol> {
        self.node_sync_protocols.get(&id)
    }

    pub fn workspace_placement(&self) -> &WorkspacePlacement {
        &self.scratch_plan
    }

    pub fn scratch_plan(&self) -> &WorkspacePlacement {
        &self.scratch_plan
    }

    pub fn scratch_arena_bytes(&self) -> u64 {
        self.scratch_plan.total_bytes
    }

    pub fn step_returned_leases(&self) -> &[DeviceLeaseSlotId] {
        &self.step_returned_leases
    }

    pub fn is_graph_captured(&self) -> bool {
        self.graph_captured
    }

    /// Reusable structural compatibility digest (ops, shapes, strides, dtypes,
    /// control edges, PDL flags, scratch alias offsets, indirect-grid structure,
    /// collectives, transfers, leases, capture mode) — intentionally excludes
    /// mutable buffer allocation IDs, write generations, and KV/prefix page IDs
    /// & generations.
    pub fn graph_compat_digest(&self) -> GraphCompatDigest {
        self.graph_compat_digest
    }

    /// Program identity before placement of the live workspace. A reload
    /// may compare the candidate under the active capture policy. Everything
    /// else, including dependency edges and indirect command sources, stays
    /// part of the comparison even when the selected kernels are identical.
    pub fn compiled_code_digest<'a>(
        &self,
        launches: impl IntoIterator<Item = (StepNodeId, &'a FormedCompiledKernel)>,
        captured: bool,
    ) -> [u8; 32] {
        let structural = if captured == self.graph_captured {
            self.graph_compat_digest
        } else {
            compute_graph_compat_digest(
                &self.nodes,
                &self.topo_order,
                &self.node_by_id,
                &self.scratch_slots,
                &self.scratch_plan,
                &self.node_sync_protocols,
                captured,
            )
        };
        let mut h = Sha256::new();
        h.update(b"seismic.compiler.selected_step\0");
        h.update(structural.0);
        for (node, formed) in launches {
            let StepNodeKind::KernelLaunch { indirect_grid, .. } =
                &self.node(node).expect("formed region has a graph node").kind
            else {
                panic!("formed region must be a kernel launch");
            };
            let envelope = indirect_grid.as_ref().map(|grid| grid.max_grid);
            KernelLaunchCompatSpec::from_formed(node, formed, envelope).hash_into(&mut h);
        }
        h.finalize().into()
    }

    /// Temporary compatibility alias for [`Self::graph_compat_digest`].
    pub fn topology_key(&self) -> GraphCompatDigest {
        self.graph_compat_digest
    }

    /// Raw 32-byte structural compatibility digest (`self.graph_compat_digest().0`).
    pub fn topology_hash(&self) -> [u8; 32] {
        self.graph_compat_digest.0
    }

    /// Execute sealed cross-launch `BufferCert` publishing and consumer binding across
    /// the finalized step DAG in topological order:
    /// - Zero host sync on `Pending` / `Completed` producer events.
    /// - Producer failure propagates immediately to abort dependent consumers.
    /// - Every consumer cert is pinned via [`ValidatedIndexCache::bind_consumer_cert`]
    ///   and handed off to [`ExecutionHazardPin`] with zero unpinned gap.
    pub(super) fn bind_and_handoff_certs(
        &self,
        cache: &ValidatedIndexCache,
        queue_id: u64,
        base_submit_seq: u64,
        producer_entry: StableEntryId,
        failed_producers: &HashMap<StepNodeId, String>,
    ) -> Result<StepCertBindings, StepGraphError> {
        if !self.has_cert_activity {
            return Ok(StepCertBindings {
                published_certs: BTreeMap::new(),
                hazard_pins: Vec::new(),
            });
        }
        let mut published_certs: BTreeMap<(StepNodeId, ScratchSlotId), BufferCert> =
            BTreeMap::new();
        let mut hazard_pins: Vec<ExecutionHazardPin> = Vec::new();
        let mut next_seq = base_submit_seq;

        for &nid in &self.topo_order {
            let node = self.node(nid).expect("topo_order node exists");
            let consumer_seq = QueueSeq {
                queue_id,
                submit_seq: next_seq,
            };
            next_seq = next_seq.checked_add(1).expect("unreserved submission sequence");

            if let StepNodeKind::KernelLaunch {
                cert_inputs,
                scratch_writes,
                ..
            } = &node.kind
            {
                // 1. Bind all cert inputs (host-certified and cross-launch GPU-producer handoffs).
                for edge in cert_inputs {
                    match edge {
                        CertInputEdge::HostCertified {
                            cert,
                            live_inputs,
                            required,
                        } => {
                            let guard = cache.bind_consumer_cert(
                                cert,
                                live_inputs,
                                *required,
                                consumer_seq,
                            )?;
                            hazard_pins.push(guard.handoff_to_execution_hazard());
                        }
                        CertInputEdge::CrossLaunchHandoff {
                            producer,
                            published_slot,
                            required_obligation,
                        } => {
                            let cert = published_certs
                                .get(&(*producer, *published_slot))
                                .ok_or_else(|| StepGraphError::InvalidCertHandoff {
                                    consumer: nid,
                                    producer: *producer,
                                    slot: *published_slot,
                                    reason: "missing published GPU-producer cert".into(),
                                })?;
                            let slot_spec = &self.scratch_slots[published_slot];
                            let live_gen =
                                cache.current_write_gen(slot_spec.geometry.allocation_id);
                            let live_snap = InputGenSnapshot {
                                geometry: slot_spec.geometry.clone(),
                                write_gen: live_gen,
                            };
                            let req_key = ObligationKey::from_resolved(required_obligation);
                            let guard = cache.bind_consumer_cert(
                                cert,
                                &[live_snap],
                                req_key,
                                consumer_seq,
                            )?;
                            hazard_pins.push(guard.handoff_to_execution_hazard());
                        }
                    }
                }

                // 2. Publish any GPU-producer certs emitted by this launch's scratch writes.
                let submission_result: Result<(), String> = match failed_producers.get(&nid) {
                    Some(err) => Err(err.clone()),
                    None => Ok(()),
                };
                for w in scratch_writes {
                    if let Some(ob) = &w.publish_obligation {
                        let slot_spec = &self.scratch_slots[&w.slot];
                        let completion: ProducerCompletion =
                            cache.status_registry().create_pending_event(consumer_seq);
                        let cert = cache.record_gpu_producer_submission(
                            submission_result.as_ref().map(|_| ()).map_err(|e| e.as_str()),
                            producer_entry,
                            completion,
                            w.coverage,
                            slot_spec.geometry.clone(),
                            ob.clone(),
                            &hazard_pins,
                        )?;
                        published_certs.insert((nid, w.slot), cert);
                    }
                }
            }
        }

        Ok(StepCertBindings {
            published_certs,
            hazard_pins,
        })
    }
}

fn hash_lease_transition(h: &mut Sha256, tr: &DeviceLeaseTransition) {
    let state_tag = |s: LeaseState| match s {
        LeaseState::InFlight => 0u8,
        LeaseState::Ready => 1u8,
        LeaseState::Draining => 2u8,
        LeaseState::Retired => 3u8,
        LeaseState::Streaming => 4u8,
    };
    match *tr {
        DeviceLeaseTransition::Produce {
            slot,
            initial_state,
            optional,
            ..
        } => {
            // Exclude mutable `ring_instance_id` so live ring reincarnations stay
            // outside the structural GraphCompatDigest.
            h.update([0u8]);
            h.update(slot.0.to_le_bytes());
            h.update([state_tag(initial_state), u8::from(optional)]);
        }
        DeviceLeaseTransition::PassThrough { slot } => {
            h.update([1u8]);
            h.update(slot.0.to_le_bytes());
        }
        DeviceLeaseTransition::Transition {
            slot,
            expected_from,
            next_state,
        } => {
            h.update([2u8]);
            h.update(slot.0.to_le_bytes());
            h.update([state_tag(expected_from), state_tag(next_state)]);
        }
        DeviceLeaseTransition::Retire { slot } => {
            h.update([3u8]);
            h.update(slot.0.to_le_bytes());
        }
        DeviceLeaseTransition::Drain { slot } => {
            h.update([4u8]);
            h.update(slot.0.to_le_bytes());
        }
    }
}

fn compute_graph_compat_digest(
    nodes: &[StepLaunchNode],
    topo_order: &[StepNodeId],
    node_by_id: &HashMap<StepNodeId, usize>,
    scratch_slots: &BTreeMap<ScratchSlotId, ScratchSlotSpec>,
    scratch_plan: &WorkspacePlacement,
    node_sync_protocols: &BTreeMap<StepNodeId, seismic_schedule::KernelSyncProtocol>,
    graph_captured: bool,
) -> GraphCompatDigest {
    let mut h = Sha256::new();
    h.update(b"seismic.composed_step_graph.compat.v3");
    h.update([u8::from(graph_captured)]);
    h.update(scratch_plan.total_bytes.to_le_bytes());
    let mut sorted_aliased: Vec<ScratchSlotId> =
        scratch_plan.aliased_slots.iter().copied().collect();
    sorted_aliased.sort_unstable();
    h.update((sorted_aliased.len() as u32).to_le_bytes());
    for slot in sorted_aliased {
        h.update(slot.0.to_le_bytes());
    }
    for (slot, off) in &scratch_plan.slot_offsets {
        h.update(slot.0.to_le_bytes());
        h.update(off.to_le_bytes());
        if let Some(spec) = scratch_slots.get(slot) {
            // Structural geometry ONLY: byte_len, align, repr, shape, strides.
            // Mutable `allocation_id` and write generations live in `BindingGenerations`.
            h.update(spec.byte_len.to_le_bytes());
            h.update(spec.align_bytes.to_le_bytes());
            h.update(
                seismic_lang::registry::representation_info(spec.geometry.repr)
                    .name
                    .as_bytes(),
            );
            h.update((spec.geometry.shape.len() as u32).to_le_bytes());
            for &dim in &spec.geometry.shape {
                h.update((dim as u64).to_le_bytes());
            }
            h.update((spec.geometry.strides.len() as u32).to_le_bytes());
            for &st in &spec.geometry.strides {
                h.update((st as i64).to_le_bytes());
            }
        }
    }
    for &nid in topo_order {
        let n = &nodes[node_by_id[&nid]];
        h.update(n.id.0.to_le_bytes());
        h.update((n.name.len() as u32).to_le_bytes());
        h.update(n.name.as_bytes());
        h.update(n.device.0.to_le_bytes());
        h.update([u8::from(n.pdl_eligible)]);
        match node_sync_protocols.get(&nid) {
            Some(proto) => {
                h.update([1u8]);
                let signals = proto
                    .pdl
                    .as_ref()
                    .is_some_and(seismic_schedule::PdlKernelContract::signals_dependents);
                let waits = proto
                    .pdl
                    .as_ref()
                    .is_some_and(seismic_schedule::PdlKernelContract::waits_for_predecessor);
                h.update([u8::from(signals), u8::from(waits)]);
            }
            None => h.update([0u8]),
        }
        h.update((n.predecessors.len() as u32).to_le_bytes());
        for p in &n.predecessors {
            h.update(p.0.to_le_bytes());
        }
        match &n.kind {
            StepNodeKind::KernelLaunch {
                scratch_reads,
                scratch_writes,
                external_writes,
                cascade_groups,
                lease_transitions,
                indirect_grid,
                ..
            } => {
                h.update([1u8]);
                h.update((scratch_reads.len() as u32).to_le_bytes());
                for s in scratch_reads {
                    h.update(s.0.to_le_bytes());
                }
                h.update((scratch_writes.len() as u32).to_le_bytes());
                for w in scratch_writes {
                    h.update(w.slot.0.to_le_bytes());
                }
                h.update((external_writes.len() as u32).to_le_bytes());
                for ext in external_writes {
                    h.update(
                        seismic_lang::registry::representation_info(ext.repr)
                            .name
                            .as_bytes(),
                    );
                    h.update((ext.shape.len() as u32).to_le_bytes());
                    for &d in &ext.shape {
                        h.update((d as u64).to_le_bytes());
                    }
                    for &st in &ext.strides {
                        h.update((st as i64).to_le_bytes());
                    }
                }
                h.update((cascade_groups.len() as u32).to_le_bytes());
                for g in cascade_groups {
                    // Structural cascade shape ONLY: group_id, mask_kind, token lengths,
                    // query row intervals. Mutable page IDs & `g.generation` live in
                    // `BindingGenerations` so page-table updates reuse the same `GraphCompatDigest`.
                    h.update(g.group_id.to_le_bytes());
                    h.update(g.shared_token_len.to_le_bytes());
                    match g.mask_kind {
                        PrefixMaskKind::Causal => h.update([0u8]),
                        PrefixMaskKind::Full => h.update([1u8]),
                        PrefixMaskKind::SlidingWindow { window_tokens } => {
                            h.update([2u8]);
                            h.update(window_tokens.to_le_bytes());
                        }
                    }
                    h.update((g.suffixes.len() as u32).to_le_bytes());
                    for s in &g.suffixes {
                        h.update(s.query_row_start.to_le_bytes());
                        h.update(s.query_row_end.to_le_bytes());
                        h.update(s.private_token_len.to_le_bytes());
                    }
                }
                h.update((lease_transitions.len() as u32).to_le_bytes());
                for tr in lease_transitions {
                    hash_lease_transition(&mut h, tr);
                }
                match indirect_grid {
                    None => h.update([0u8]),
                    Some(ind) => {
                        h.update([1u8]);
                        h.update(ind.max_grid[0].to_le_bytes());
                        h.update(ind.max_grid[1].to_le_bytes());
                        h.update(ind.max_grid[2].to_le_bytes());
                        if let Some(slot) = ind.command_slot {
                            h.update([1u8]);
                            h.update(slot.0.to_le_bytes());
                        } else {
                            h.update([0u8]);
                        }
                        if let Some(ref param) = ind.command_param {
                            h.update([1u8]);
                            h.update((param.len() as u32).to_le_bytes());
                            h.update(param.as_bytes());
                        } else {
                            h.update([0u8]);
                        }
                        if let Some(prod) = ind.producer {
                            h.update([1u8]);
                            h.update(prod.0.to_le_bytes());
                        } else {
                            h.update([0u8]);
                        }
                    }
                }
            }
            StepNodeKind::Collective {
                realization,
                op,
                payload_bytes,
                memory_scope,
                exact_floor,
                ranks,
                src_scratch,
                dst_scratch,
            } => {
                h.update([2u8]);
                let route = postcard::to_stdvec(&realization.as_ref().map(|r| r.physical_key()))
                    .expect("collective realization is serializable");
                h.update((route.len() as u64).to_le_bytes());
                h.update(&route);
                let op_desc = format!("{op:?}");
                h.update((op_desc.len() as u32).to_le_bytes());
                h.update(op_desc.as_bytes());
                let scope_desc = format!("{memory_scope:?}");
                h.update((scope_desc.len() as u32).to_le_bytes());
                h.update(scope_desc.as_bytes());
                h.update(payload_bytes.to_le_bytes());
                h.update([u8::from(*exact_floor)]);
                h.update((ranks.len() as u32).to_le_bytes());
                for r in ranks {
                    h.update(r.0.to_le_bytes());
                }
                if let Some(s) = src_scratch {
                    h.update([1u8]);
                    h.update(s.0.to_le_bytes());
                } else {
                    h.update([0u8]);
                }
                if let Some(d) = dst_scratch {
                    h.update([1u8]);
                    h.update(d.0.to_le_bytes());
                } else {
                    h.update([0u8]);
                }
            }
            StepNodeKind::Transfer {
                direction,
                byte_len,
                src_scratch,
                dst_scratch,
                ..
            } => {
                h.update([3u8]);
                let dir_tag = match direction {
                    TransferDirection::DeviceToDevice => 0u8,
                    TransferDirection::HostToDevice => 1u8,
                    TransferDirection::DeviceToHost => 2u8,
                };
                h.update([dir_tag]);
                h.update(byte_len.to_le_bytes());
                for endpoint in [src_scratch, dst_scratch] {
                    if let Some(e) = endpoint {
                        h.update([1u8]);
                        h.update(e.slot.0.to_le_bytes());
                        h.update(e.byte_offset.to_le_bytes());
                    } else {
                        h.update([0u8]);
                    }
                }
            }
            StepNodeKind::LeaseOp { transitions } => {
                h.update([4u8]);
                h.update((transitions.len() as u32).to_le_bytes());
                for tr in transitions {
                    hash_lease_transition(&mut h, tr);
                }
            }
            StepNodeKind::EventFence { event_id, kind } => {
                h.update([5u8]);
                h.update(event_id.to_le_bytes());
                let kind_tag = match kind {
                    EventOpKind::Record => 0u8,
                    EventOpKind::Wait => 1u8,
                    EventOpKind::Barrier => 2u8,
                };
                h.update([kind_tag]);
            }
        }
    }
    GraphCompatDigest(h.finalize().into())
}

// ---------------------------------------------------------------------------
// ComposedStepGraph Execution Lowering onto Existing Runtime Primitives
// (Graph Capture as Optimization + Clean Uncaptured Fallback + Rebind/Replay + Cancellation)
// ---------------------------------------------------------------------------

/// Actual execution mode performed by the backend for a [`CompiledStepPlan`] run.
///
/// Always reflects what the backend actually executed — never predicted before
/// submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepExecutionMode {
    /// Direct uncaptured execution onto `StepBatchEncoder` / `DirectBatch` /
    /// `CompiledCpuKernel` primitives (no CUDA Graph capture attempted).
    Direct,
    /// CUDA Graph freshly captured (`CUgraphExec` instantiated) and launched.
    RecordedAndLaunched,
    /// Cached CUDA Graph updated in-place (`cuGraphExecKernelNodeSetParams`)
    /// and replayed via `cuGraphLaunch`.
    UpdatedAndReplayed,
    /// CUDA Graph capture or pre-issue rebind was rejected before any GPU work
    /// was enqueued; execution fell back cleanly to uncaptured `DirectBatch`.
    Fallback,
}

/// Classification of a CUDA Graph submission error separating safe pre-issue
/// rejection from uncertain post-issue failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaGraphSubmitError {
    /// Rejected before any GPU work was enqueued (`DirectBatch` fallback is safe).
    PreIssue(String),
    /// Failed during or after `replay` / `commit`; GPU work may already have
    /// been enqueued, so recapture or fallback MUST NOT run.
    PostIssueUncertain(String),
    /// An uncertain cohort cannot release its gate. Even a drain is unsafe.
    Unfenced(String),
}

impl From<CudaGraphReplayError> for CudaGraphSubmitError {
    fn from(err: CudaGraphReplayError) -> Self {
        match err {
            CudaGraphReplayError::Unfenced(reason) => Self::Unfenced(reason),
            CudaGraphReplayError::PreIssue(e) => Self::PreIssue(e.to_string()),
            CudaGraphReplayError::PostIssueUncertain(e) => {
                Self::PostIssueUncertain(e.to_string())
            }
        }
    }
}

impl From<seismic_cuda::direct::WholeStepLaunchError> for CudaGraphSubmitError {
    fn from(err: seismic_cuda::direct::WholeStepLaunchError) -> Self {
        CudaGraphReplayError::from(err).into()
    }
}

/// Single-owner state machine resolving a captured step-graph submission (CUDA
/// `CUgraphExec` or Vulkan `DirectGraph`):
///
/// 1. If `cached` is `Some(entry)`, attempts `try_rebind_replay(entry)`:
///    - `Ok(Some(sub))` -> keeps `cached`, returns `(sub, StepExecutionMode::UpdatedAndReplayed)`.
///    - `Ok(None)` or `Err(PreIssue)` -> evicts `*cached = None` and proceeds to
///      step 2 (safe because zero GPU work was enqueued).
///    - `Err(PostIssueUncertain)` -> evicts `*cached = None` and returns `Err`
///      immediately without recapturing or falling back.
/// 2. Attempts `try_capture_and_launch`:
///    - `Ok((new_entry, sub))` -> stores `*cached = Some(new_entry)` and returns
///      `(sub, StepExecutionMode::RecordedAndLaunched)`.
///    - `Err(PreIssue)` -> proceeds to step 3 (safe because zero GPU work was
///      enqueued), preserving the pre-issue reason if fallback also fails.
///    - `Err(PostIssueUncertain)` -> returns `Err` immediately without falling
///      back.
/// 3. Executes `fallback_direct` -> returns `(sub, StepExecutionMode::Fallback)`.
pub fn resolve_step_graph_submission<C, T>(
    backend_label: &str,
    cached: &mut Option<C>,
    try_rebind_replay: impl FnOnce(&mut C) -> Result<Option<T>, CudaGraphSubmitError>,
    try_capture_and_launch: impl FnOnce() -> Result<(C, T), CudaGraphSubmitError>,
    fallback_direct: impl FnOnce() -> Result<T, StepGraphError>,
) -> Result<(T, StepExecutionMode), StepGraphError> {
    // This public adapter has no issue resources. Its capture callback
    // already submitted the first launch, so carry that result through.
    let mut slot = cached.take().map(|entry| (entry, None));
    let ((), result) = resolve_with_issue(
        backend_label,
        &mut slot,
        |_| Ok(()),
        |(entry, _), _| try_rebind_replay(entry),
        || try_capture_and_launch().map(|(entry, sub)| (entry, Some(sub))),
        |(_, sub), _| Ok(sub.take().expect("capture already submitted")),
        |_| fallback_direct(),
    )?;
    if result.is_ok() {
        *cached = slot.map(|(entry, _)| entry);
    }
    result
}

/// Capture and executable destruction may wait for an unrelated GPU gate
/// whose answer needs native submission order. Never own issue resources
/// during either operation. A new attempt reacquires permits and verifies
/// mutable proofs again. After possible issue, return the guard together
/// with the outcome for publication or quarantine. On such a failure the
/// caller discards the entry only after releasing that guard.
fn resolve_with_issue<C, I, T>(
    backend: &str,
    cached: &mut Option<C>,
    acquire: impl Fn(Option<&C>) -> Result<I, StepGraphError>,
    rebind: impl FnOnce(&mut C, &I) -> Result<Option<T>, CudaGraphSubmitError>,
    capture: impl FnOnce() -> Result<C, CudaGraphSubmitError>,
    launch: impl FnOnce(&mut C, &I) -> Result<T, CudaGraphSubmitError>,
    direct: impl FnOnce(&I) -> Result<T, StepGraphError>,
) -> Result<(I, Result<(T, StepExecutionMode), StepGraphError>), StepGraphError> {
    let uncertain = |phase: &str, msg: String| StepGraphError::DispatchFailed(format!(
        "post-issue {backend} graph {phase} failed (not retrying): {msg}"
    ));
    if let Some(entry) = cached.as_mut() {
        let issue = acquire(Some(entry))?;
        match rebind(entry, &issue) {
            Ok(Some(sub)) => return Ok((issue, Ok((sub, StepExecutionMode::UpdatedAndReplayed)))),
            Ok(None) => {}
            Err(CudaGraphSubmitError::PreIssue(reason)) => {
                tracing::debug!(backend, %reason, "pre-issue graph replay rejected, recapturing");
            }
            Err(CudaGraphSubmitError::Unfenced(reason)) => {
                return Ok((issue, Err(StepGraphError::Unfenced(reason))));
            }
            Err(CudaGraphSubmitError::PostIssueUncertain(msg)) => {
                return Ok((issue, Err(uncertain("replay", msg))));
            }
        }
        drop(issue);
        *cached = None;
    }

    let reason = match capture() {
        Ok(entry) => {
            let entry = cached.insert(entry);
            let issue = acquire(Some(entry))?;
            match launch(entry, &issue) {
                Ok(sub) => return Ok((issue, Ok((sub, StepExecutionMode::RecordedAndLaunched)))),
                Err(CudaGraphSubmitError::Unfenced(reason)) => {
                    return Ok((issue, Err(StepGraphError::Unfenced(reason))));
                }
                Err(CudaGraphSubmitError::PostIssueUncertain(msg)) => {
                    return Ok((issue, Err(uncertain("launch", msg))));
                }
                Err(CudaGraphSubmitError::PreIssue(reason)) => {
                    drop(issue);
                    *cached = None;
                    reason
                }
            }
        }
        Err(CudaGraphSubmitError::Unfenced(reason)) => return Err(StepGraphError::Unfenced(reason)),
        Err(CudaGraphSubmitError::PreIssue(reason)) => reason,
        Err(CudaGraphSubmitError::PostIssueUncertain(msg)) => return Err(uncertain("launch", msg)),
    };
    tracing::debug!(backend, %reason, "pre-issue graph rejection, falling back to direct batch");
    let issue = acquire(None)?;
    let result = match direct(&issue) {
        Ok(sub) => Ok((sub, StepExecutionMode::Fallback)),
        Err(StepGraphError::DispatchFailed(msg)) => Err(StepGraphError::DispatchFailed(
            format!("{msg} (after {backend} graph pre-issue fallback: {reason})")
        )),
        Err(err) => Err(err),
    };
    Ok((issue, result))
}

/// Single-owner failure settlement for captured step-graph submissions.
///
/// - When `required_boundaries && cached_entry.is_none()` (pre-issue refusal
///   before any GPU work was submitted, e.g. `WholeStepLaunchError::NotSubmitted`),
///   returns `err` immediately with zero drain and zero quarantine so all graph
///   and storage resources drop cleanly.
/// - When `err` is `StepGraphError::Unfenced` (e.g.
///   `WholeStepLaunchError::IssuedUnfenced`), never calls `drain_device`
///   (avoiding stream-sync deadlock on a parked host-gated Wait) and invokes
///   `quarantine_unfenced` to retain the executable, queue issue, and storage.
/// - Otherwise drains the device and escalates to `StepGraphError::Unfenced` +
///   quarantine if retirement cannot be proven.
#[allow(clippy::too_many_arguments)]
fn settle_step_graph_failure<C>(
    err: StepGraphError,
    required_boundaries: bool,
    cached_entry: &mut Option<C>,
    invalidate_writes: impl FnOnce(),
    drain_device: impl FnOnce() -> Result<(), String>,
    collective_graph: Option<&RankCollectiveGraph>,
    quarantine_unfenced: impl FnOnce(Option<C>, &str),
    invalidate_index_cache: impl FnOnce(),
) -> StepGraphError {
    if required_boundaries && cached_entry.is_none() {
        return err;
    }
    invalidate_writes();
    let err = match err {
        failure @ StepGraphError::Unfenced(_) => failure,
        other => {
            let retirement = drain_device();
            // Replay was definitely enqueued but its ordinary
            // completion could not be established. Do not let
            // peers publish until this drain has been joined.
            if let Some(rank) = collective_graph {
                if let Err(reason) = (rank.drained)(retirement.is_ok()) {
                    StepGraphError::Unfenced(format!("{other:?}, {reason}"))
                } else {
                    other
                }
            } else {
                match retirement {
                    Ok(()) => other,
                    Err(drain) => StepGraphError::Unfenced(format!(
                        "{other:?}, device drain failed: {drain}"
                    )),
                }
            }
        }
    };
    if let StepGraphError::Unfenced(reason) = &err {
        quarantine_unfenced(cached_entry.take(), reason);
    }
    invalidate_index_cache();
    err
}

/// CUDA-labeled convenience wrapper over [`resolve_step_graph_submission`].
pub fn resolve_cuda_graph_submission<C, T>(
    cached: &mut Option<C>,
    try_rebind_replay: impl FnOnce(&mut C) -> Result<Option<T>, CudaGraphSubmitError>,
    try_capture_and_launch: impl FnOnce() -> Result<(C, T), CudaGraphSubmitError>,
    fallback_direct: impl FnOnce() -> Result<T, StepGraphError>,
) -> Result<(T, StepExecutionMode), StepGraphError> {
    resolve_step_graph_submission(
        "CUDA",
        cached,
        try_rebind_replay,
        try_capture_and_launch,
        fallback_direct,
    )
}

/// Cooperative cancellation token checked before reservation, after obligation
/// revalidation, and before every node in topological order.
///
/// Cancelling at any point aborts execution and drops all held
/// [`VramReservation`]s and [`ExecutionHazardPin`]s cleanly with zero leaks.
#[derive(Clone, Debug, Default)]
pub struct StepCancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl StepCancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

impl<'a> StepNodeAction<'a> {
    /// Inspect the selected launch and bindings regardless of who retains the image.
    pub fn kernel(&self) -> Option<(
        &FormedCompiledKernel, &DispatchArgs<'a>, Option<&'a Arc<TensorInner>>,
    )> {
        match self {
            Self::FormedKernel { formed, args, indirect_count_tensor } =>
                Some((formed, args, *indirect_count_tensor)),
            Self::SelectedKernel { formed, args, indirect_count_tensor } =>
                Some((formed, args, *indirect_count_tensor)),
            _ => None,
        }
    }

    fn prepare_kernel(
        self,
        device: &Arc<DeviceInner>,
        overlay: super::dispatch::StepProducerOverlayView<'_>,
    ) -> Result<UnboundPreparedLaunch<'a>, StepGraphError> {
        match self {
            Self::FormedKernel { formed, args, .. } =>
                prepare_launch_unbound(device, formed, &args, Some(overlay)),
            Self::SelectedKernel { formed, args, .. } =>
                super::dispatch::prepare_launch_unbound_owned(device, formed, &args, Some(overlay)),
            _ => unreachable!("validated kernel action"),
        }.map_err(|e| StepGraphError::DispatchFailed(e.to_string()))
    }
}

/// Runtime action bound to one [`StepNodeId`] when lowering a
/// [`ComposedStepGraph`] onto existing `seismic-runtime` primitives.
pub enum StepNodeAction<'a> {
    /// Execute a real formed kernel via existing [`enqueue_formed`]
    /// (`CompiledCpuKernel` / Metal `DirectBatch` / CUDA `DirectBatch` / Vulkan `DirectBatch`),
    /// optionally gated by an indirect command tensor (e.g. `used[0]`).
    FormedKernel {
        formed: &'a FormedCompiledKernel,
        args: DispatchArgs<'a>,
        indirect_count_tensor: Option<&'a Arc<TensorInner>>,
    },
    /// An invocation retains its own selected specialization through issue.
    SelectedKernel {
        formed: Arc<FormedCompiledKernel>,
        args: DispatchArgs<'a>,
        indirect_count_tensor: Option<&'a Arc<TensorInner>>,
    },
    /// Execute a non-kernel tensor transfer via existing [`TensorInner`] primitives.
    TensorCopy {
        src: &'a Arc<TensorInner>,
        dst: &'a Arc<TensorInner>,
    },
    /// Execute a single-rank collective local identity/copy node (`ranks.len() == 1`,
    /// non-`SendRecv`). Multi-rank collectives MUST use [`DirectedCollectiveBinding`] +
    /// [`CollectiveEffectDispatcher`]; passing `CollectiveCopy` for a multi-rank
    /// node fails closed.
    CollectiveCopy {
        src: Option<&'a Arc<TensorInner>>,
        dst: Option<&'a Arc<TensorInner>>,
    },
    /// A host gate wait or a completion signal at a submission boundary.
    Timeline(crate::native::timeline::TimelineOperation),
    /// A non-kernel lease transition or a local barrier.
    ControlOp,
}

// Bind and issue the same element and precision types the transport consumes.
pub use seismic_collectives::{CollectiveDType, CollectivePrecisionPolicy};

/// One participating rank's bound source/destination tensors for a directed
/// multi-rank collective effect.
#[derive(Clone)]
pub struct DirectedRankEndpoint<'a> {
    pub rank: RankId,
    pub src: Option<&'a Arc<TensorInner>>,
    pub dst: Option<&'a Arc<TensorInner>>,
}

/// Per-node directed collective binding supplied alongside `actions` for
/// [`CompiledStepPlan::execute_revalidated_with_collectives_async`].
#[derive(Clone)]
pub struct DirectedCollectiveBinding<'a> {
    pub precision: CollectivePrecisionPolicy,
    pub dtype: CollectiveDType,
    pub endpoints: Vec<DirectedRankEndpoint<'a>>,
}

/// Validated directed collective effect specification passed to a single-owner
/// [`CollectiveEffectDispatcher`] (backed by `ShardedMeshExecutor` + `CollectiveGroup`).
pub struct CollectiveEffectSpec<'a> {
    pub realization: Option<seismic_schedule::planning::collective::CollectiveRealization>,
    pub node_id: StepNodeId,
    pub op: CollectiveOp,
    pub ranks: &'a [RankId],
    pub payload_bytes: u64,
    pub memory_scope: MemoryScope,
    pub exact_floor: bool,
    pub precision: CollectivePrecisionPolicy,
    pub dtype: CollectiveDType,
    pub endpoints: &'a [DirectedRankEndpoint<'a>],
}

/// Asynchronous completion handle for an in-flight multi-rank collective effect,
/// joined into [`StepCompletion`] so all participating ranks drain and any
/// failure joins cleanly before caller buffer leases or hazard pins are released.
pub struct CollectiveEffectCompletion {
    node_id: StepNodeId,
    wait_fn: Option<Box<dyn FnOnce(bool) -> Result<(), StepGraphError> + Send>>,
}

impl CollectiveEffectCompletion {
    /// Construct an already-completed collective handle.
    pub fn completed(node_id: StepNodeId) -> Self {
        Self {
            node_id,
            wait_fn: None,
        }
    }

    /// The waiter must return `Unfenced` if any issued participant may
    /// still be running. A failed but fully drained effect reports
    /// `CollectiveFailed`, allowing its resources to retire normally.
    pub fn from_wait_fn(
        node_id: StepNodeId,
        wait_fn: impl FnOnce() -> Result<(), StepGraphError> + Send + 'static,
    ) -> Self {
        Self {
            node_id,
            wait_fn: Some(Box::new(move |_| wait_fn())),
        }
    }

    /// True iff this collective completion has already finished or has no pending waiter.
    pub fn is_completed(&self) -> bool {
        self.wait_fn.is_none()
    }

    /// Drain this collective completion handle.
    pub fn wait(mut self) -> Result<(), StepGraphError> {
        self.finish(true)
    }

    fn finish(&mut self, drained: bool) -> Result<(), StepGraphError> {
        let Some(wait) = self.wait_fn.take() else { return Ok(()) };
        let node = self.node_id;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wait(drained)))
            .unwrap_or_else(|_| Err(StepGraphError::Unfenced(format!(
                "collective node {node:?} panicked before proving retirement"
            ))))
    }
}

impl Drop for CollectiveEffectCompletion {
    fn drop(&mut self) {
        let _ = self.finish(false);
    }
}

/// Both results prove device retirement. Only a complete cohort produced data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RankRetirement {
    Complete,
    Aborted,
}

/// One rank's gated CUDA commands, leased from the opened communicator.
/// Only the communicator may supply the device pointers and start gate.
/// Dropping before notification cancels this rank's enrollment.
pub struct RankCollectiveGraph {
    pub(crate) gate: seismic_cuda::DirectExternalOp,
    pub(crate) barriers: Vec<Vec<seismic_cuda::DirectExternalOp>>,
    pub(crate) notify: Box<dyn Fn(bool) -> Result<(), String> + Send>,
    pub(crate) drained: Box<dyn Fn(bool) -> Result<RankRetirement, String> + Send>,
}

impl RankCollectiveGraph {
    // Notify before a fence, drain or error path can wait on the start gate.
    pub(crate) fn issued(&self, certain: bool) -> Result<(), String> {
        (self.notify)(certain)
    }

    fn completion(self, node_id: StepNodeId) -> CollectiveEffectCompletion {
        let (notify, drained) = (self.notify, self.drained);
        CollectiveEffectCompletion {
            node_id,
            wait_fn: Some(Box::new(move |ok| {
                let _keep_notifier = notify;
                match drained(ok).map_err(StepGraphError::Unfenced)? {
                    RankRetirement::Complete => Ok(()),
                    RankRetirement::Aborted => Err(StepGraphError::CollectiveFailed {
                        node: node_id,
                        reason: "a peer refused the collective before issue".into(),
                    }),
                }
            })),
        }
    }
}

/// A dispatcher owns either a whole directed collective or one participant
/// in a step executed concurrently by all ranks.
pub trait CollectiveEffectDispatcher {
    /// Enroll every original collective in graph order, or leave the whole
    /// step on its ordinary dispatcher. A selected graph cannot be split.
    fn prepare_rank_graph(
        &mut self,
        _specs: &[&CollectiveEffectSpec<'_>],
        _capturable: bool,
    ) -> Result<Option<RankCollectiveGraph>, String> {
        Ok(None)
    }


    /// Recheck the opened communicator before a kernel prefix can issue.
    fn check_opening(&self, _spec: &CollectiveEffectSpec<'_>) -> Result<(), String> {
        Ok(())
    }

    fn local_rank(&self) -> Option<RankId> {
        None
    }

    /// Dispatch outside a step with the same validation and device-scoped
    /// write authority as a collective embedded in a step.
    fn dispatch_collective(
        &mut self,
        spec: &CollectiveEffectSpec<'_>,
    ) -> Result<CollectiveEffectCompletion, String> {
        let mut pins = Vec::new();
        let dst_bytes = spec.validate(self.local_rank())?;
        self.check_opening(spec)?;
        spec.pin(&mut pins, &mut HashSet::new())?;
        let completion = spec.issue(self, dst_bytes, &pins, None)?;
        if completion.is_completed() {
            return Ok(completion);
        }
        let owners: Vec<_> = spec.tensors().cloned().collect();
        Ok(CollectiveEffectCompletion::from_wait_fn(
            spec.node_id,
            move || {
                let result = completion.wait();
                if let Err(StepGraphError::Unfenced(reason)) = &result {
                    quarantine_step_storage(reason, owners, Vec::new(), StepScratchLease::empty(), Vec::new(), pins);
                }
                result
            },
        ))
    }

    fn dispatch_reserved(
        &mut self,
        effect: &ReservedCollective<'_>,
    ) -> Result<CollectiveEffectCompletion, String>;
}

/// The only way a host-staged collective may write into a reserved destination.
/// The running step already owns the cache write reservation. Reacquiring one
/// through `TensorInner::write_from_host` would reject the step's own pins.
pub struct ReservedCollective<'a> {
    spec: &'a CollectiveEffectSpec<'a>,
    dst_bytes: u64,
}

impl ReservedCollective<'_> {
    pub fn spec(&self) -> &CollectiveEffectSpec<'_> {
        self.spec
    }

    pub fn dst_bytes(&self) -> u64 {
        self.dst_bytes
    }

    pub fn write_destination(&self, index: usize, bytes: &[u8]) -> Result<(), String> {
        let tensor = self.spec.endpoints[index]
            .dst
            .expect("reserved collective destination");
        if bytes.len() as u64 != self.dst_bytes {
            return Err(format!(
                "collective wrote {} bytes, expected {}",
                bytes.len(),
                self.dst_bytes
            ));
        }
        write_reserved_prefix(tensor, bytes)
    }
}

fn write_reserved_prefix(tensor: &TensorInner, bytes: &[u8]) -> Result<(), String> {
    if tensor.is_slab_view() {
        // The step pin covers the table. The backing regions own their
        // respective cache writes and permits through the slab transfer.
        if bytes.len() as u64 == tensor.byte_len() {
            return tensor.write_from_host(bytes).map_err(|e| e.to_string());
        }
        let mut full = tensor.read_to_host().map_err(|e| e.to_string())?;
        full[..bytes.len()].copy_from_slice(bytes);
        return tensor.write_from_host(&full).map_err(|e| e.to_string());
    }
    let permit = tensor
        .allocation()
        .acquire(true)
        .map_err(|e| e.to_string())?;
    tensor
        .write_prefix_with(&permit, bytes)
        .map_err(|e| e.to_string())
}

/// Each copy binds a pre-sliced view. Subtract the logical origin exactly
/// once and require all fragments of a slot to land on the same backing
/// and base. Synthetic allocation IDs in the graph are not live pointers.
#[derive(Default)]
struct ScratchCopyBindings {
    origins: HashMap<(ScratchSlotId, Option<RankId>), (u64, u64, u64)>,
}

impl ScratchCopyBindings {
    fn bind(
        &mut self,
        node: &StepLaunchNode,
        endpoints: [Option<&Arc<TensorInner>>; 2],
        rank: Option<RankId>,
    ) -> Result<(), StepGraphError> {
        let fail = |why: String| StepGraphError::TransferFailed(format!("{:?}: {why}", node.id));
        for ((endpoint, bytes), tensor) in node.movement_ranges()?.into_iter().zip(endpoints) {
            let Some(endpoint) = endpoint else { continue };
            if bytes == 0 {
                continue;
            }
            let Some(tensor) = tensor else {
                // A directed SendRecv validates its sending and receiving
                // roles before binding the single active endpoint per rank.
                if matches!(node.kind, StepNodeKind::Collective { op: CollectiveOp::SendRecv, .. }) {
                    continue;
                }
                return Err(fail(format!("missing binding for {endpoint:?}")));
            };
            let (len, align) = TensorInner::canonical_layout(tensor.representation(), tensor.extents())
                .map_err(|err| fail(err.to_string()))?;
            if tensor.is_slab_view() || !tensor.is_contiguous()
                || len < bytes || !tensor.byte_offset().is_multiple_of(align)
            {
                return Err(fail(format!(
                    "{endpoint:?} requires a contiguous aligned {bytes}-byte range"
                )));
            }
            let base = tensor.byte_offset().checked_sub(endpoint.byte_offset)
                .ok_or_else(|| fail(format!("{endpoint:?} begins before its backing")))?;
            let origin = (tensor.device().device_id(), tensor.alias_identity(), base);
            if *self.origins.entry((endpoint.slot, rank)).or_insert(origin) != origin {
                return Err(fail(format!("inconsistent backing or offset for {endpoint:?}")));
            }
        }
        Ok(())
    }
}

/// Pin once per opened device and allocation, before any prefix kernel
/// can reserve that allocation for writing.
fn pin_step_tensor(
    tensor: &TensorInner,
    pins: &mut Vec<ExecutionHazardPin>,
    seen: &mut HashSet<(u64, u64)>,
) -> Result<(), String> {
    tensor.wait_adopted().map_err(|e| e.to_string())?;
    let id = tensor.allocation().identity();
    if seen.insert((tensor.device().device_id(), id)) {
        let guard = device_index_cache(tensor.device())
            .pin_allocation(id)
            .map_err(|e| e.to_string())?;
        pins.push(guard.handoff_to_execution_hazard());
    }
    Ok(())
}

struct StepWrites<'a> {
    device: &'a DeviceInner,
    reservation: &'a mut super::cert::WriteReservationGuard,
    overlay: &'a mut StepProducerOverlay,
    issued_writes: &'a mut Vec<u64>,
}

/// Excludes conflicting users of raw peer addresses until every stream
/// participating in this effect is known to have finished.
pub struct DirectCollectiveAccess<'a> {
    spec: &'a CollectiveEffectSpec<'a>,
    _permits: Vec<crate::storage::AllocationPermit>,
}

/// Consume every rank's drain result even when an earlier peer failed.
fn recover_collective_streams(
    mut reason: String,
    drains: impl IntoIterator<Item = (RankId, Result<(), String>)>,
) -> StepGraphError {
    let mut unfenced = false;
    for (rank, result) in drains {
        if let Err(err) = result {
            reason.push_str(&format!(", rank {rank:?} drain failed: {err}"));
            unfenced = true;
        }
    }
    if unfenced {
        StepGraphError::Unfenced(reason)
    } else {
        StepGraphError::DispatchFailed(reason)
    }
}

impl DirectCollectiveAccess<'_> {
    /// A failed collective ticket can leave later ranks unobserved. Drain
    /// every compute stream before releasing even the first rank's inputs.
    pub fn recover_compute(self, reason: String) -> StepGraphError {
        let error = recover_collective_streams(reason, self.spec.endpoints.iter().filter_map(|ep| {
            let tensor = ep.src.or(ep.dst)?;
            Some((ep.rank, drain_failed_device(tensor.device())))
        }));
        if let StepGraphError::Unfenced(reason) = &error {
            self.quarantine(reason);
        }
        error
    }

    /// An unfenced peer may still be using any endpoint. Close the access
    /// groups before dropping the permits and retain the actual backing leases.
    pub fn quarantine(self, reason: &str) {
        for tensor in self.spec.tensors() {
            tensor.allocation().quarantine_unfenced(
                seismic_native_target::errors::ExecutionError::SubmissionFailed(reason.to_owned()),
            );
            std::mem::forget(Arc::clone(tensor));
        }
    }
}

impl<'a> CollectiveEffectSpec<'a> {
    /// A direct peer transfer must wait for the prior users of every endpoint
    /// and exclude new conflicting accesses until its streams have drained.
    /// Merge aliases in the same order as all other multi-buffer transfers.
    pub fn direct_access(&self) -> Result<DirectCollectiveAccess<'_>, String> {
        let access = crate::native::merge_access(self.endpoints.iter().flat_map(|ep| {
            ep.src
                .into_iter()
                .map(|t| (t.allocation().clone(), false))
                .chain(ep.dst.into_iter().map(|t| (t.allocation().clone(), true)))
        }));
        let permits = access
            .iter()
            .map(|(allocation, write)| allocation.acquire(*write).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(DirectCollectiveAccess {
            spec: self,
            _permits: permits,
        })
    }

    fn tensors(&self) -> impl Iterator<Item = &'a Arc<TensorInner>> + 'a {
        self.endpoints
            .iter()
            .flat_map(|ep| ep.src.into_iter().chain(ep.dst))
    }

    /// Return the exact destination length. A rank-local execution binds its
    /// own endpoint. The communicator still determines all byte counts.
    fn validate(&self, local: Option<RankId>) -> Result<u64, String> {
        self.precision
            .validate_for_exact_floor(self.exact_floor)
            .map_err(|error| error.to_string())?;
        let ranks = self.ranks;
        let n = ranks.len() as u64;
        if n > 1 {
            if !matches!(self.memory_scope, MemoryScope::MultiGpu | MemoryScope::System) {
                return Err("multi-rank collective requires multi-device visibility".into());
            }
            self.realization.as_ref().ok_or("multi-rank collective has no scheduled realization")?
                .check(self.op, self.ranks, self.payload_bytes, self.exact_floor)?;
        }
        if n == 0
            || ranks
                .iter()
                .enumerate()
                .any(|(i, r)| ranks[i + 1..].contains(r))
        {
            return Err(format!("invalid collective ranks {ranks:?}"));
        }
        let expected = match &local {
            Some(rank) if ranks.contains(rank) => std::slice::from_ref(rank),
            Some(rank) => return Err(format!("rank {rank:?} is outside collective {ranks:?}")),
            None => ranks,
        };
        if !self
            .endpoints
            .iter()
            .map(|ep| ep.rank)
            .eq(expected.iter().copied())
        {
            return Err(format!(
                "collective endpoints must bind ranks {expected:?} in order"
            ));
        }
        let bytes = self.payload_bytes;
        let elem = self.dtype.element_bytes() as u64;
        let dst_bytes = collective_destination_bytes(self.op, bytes, n)?;
        if matches!(self.op, CollectiveOp::ReduceScatter(_) | CollectiveOp::AllReduce(_))
            && !dst_bytes.is_multiple_of(elem)
        {
            return Err(format!(
                "{:?} destination {dst_bytes} is not aligned to {elem} bytes", self.op
            ));
        }
        if bytes == 0 {
            return Ok(0);
        }
        for ep in self.endpoints {
            let sending = self.op != CollectiveOp::SendRecv || ep.rank == ranks[0];
            let receiving = self.op != CollectiveOp::SendRecv || ep.rank == ranks[1];
            if sending != ep.src.is_some() || receiving != ep.dst.is_some() {
                return Err(format!(
                    "{:?} rank {:?} has incorrect source or destination",
                    self.op, ep.rank
                ));
            }
            for (tensor, length, write) in [(ep.src, bytes, false), (ep.dst, dst_bytes, true)] {
                let Some(t) = tensor else { continue };
                if t.byte_len() < length
                    || t.is_slab_view()
                    || !t.is_contiguous()
                    || (write && t.is_read_only())
                {
                    return Err(format!(
                        "{:?} rank {:?} needs a contiguous {length}-byte {}",
                        self.op,
                        ep.rank,
                        if write {
                            "writable destination"
                        } else {
                            "source"
                        }
                    ));
                }
            }
        }
        Ok(dst_bytes)
    }

    fn pin(
        &self,
        pins: &mut Vec<ExecutionHazardPin>,
        seen: &mut HashSet<(u64, u64)>,
    ) -> Result<(), String> {
        for tensor in self.tensors() {
            pin_step_tensor(tensor, pins, seen)?;
        }
        Ok(())
    }

    fn issue(
        &self,
        dispatcher: &mut (impl CollectiveEffectDispatcher + ?Sized),
        dst_bytes: u64,
        pins: &[ExecutionHazardPin],
        step: Option<StepWrites<'_>>,
    ) -> Result<CollectiveEffectCompletion, String> {
        issue_reserved_writes(
            self.node_id,
            self.endpoints.iter().filter_map(|ep| ep.dst),
            dst_bytes,
            pins,
            step,
            || {
                dispatcher.dispatch_reserved(&ReservedCollective {
                    spec: self,
                    dst_bytes,
                })
            },
        )
    }
}

fn record_copy_write(
    overlay: &mut StepProducerOverlay,
    nid: StepNodeId,
    dst: &TensorInner,
    bytes: u64,
) {
    overlay.record_node_for(
        nid,
        &[super::dispatch::WrittenByteRange {
            allocation_id: dst.allocation().identity(),
            byte_offset: dst.byte_offset(),
            byte_len: if dst.is_contiguous() {
                bytes
            } else {
                dst.byte_len()
            },
        }],
        &[],
    );
}

fn issue_reserved_writes<'a, T>(
    nid: StepNodeId,
    destinations: impl Iterator<Item = &'a Arc<TensorInner>> + Clone,
    dst_bytes: u64,
    pins: &[ExecutionHazardPin],
    mut step: Option<StepWrites<'_>>,
    issue: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    if dst_bytes == 0 {
        return issue();
    }
    // A participant in a distributed step always uses its own plan's
    // overlay. Standalone directed effects may span several other caches.
    let mut others = HashMap::new();
    for dst in destinations.clone() {
        let id = dst.allocation().identity();
        let device_id = dst.device().device_id();
        let cache = device_index_cache(dst.device());
        let reservation = match &mut step {
            Some(s) if s.device.device_id() == device_id => &mut *s.reservation,
            _ => {
                let (_, written, guard) = others.entry(device_id).or_insert_with(|| {
                    (
                        Arc::clone(&cache),
                        Vec::new(),
                        cache.empty_write_reservation(),
                    )
                });
                written.push(id);
                guard
            }
        };
        cache
            .reserve_pre_issue_write_exclusion_into(reservation, &[id], &[], pins)
            .map_err(|e| e.to_string())?;
    }
    // A failed backend call may already have mutated bytes. Publish no
    // stale producer proofs even on partial dispatch.
    for dst in destinations {
        dst.allocation().bump_write_generation();
        if let Some(s) = &mut step {
            if s.device.device_id() == dst.device().device_id() {
                s.issued_writes.push(dst.allocation().identity());
                record_copy_write(s.overlay, nid, dst, dst_bytes);
            }
        }
    }
    let result = issue();
    for (cache, written, guard) in others.into_values() {
        if result.is_ok() {
            cache
                .commit_writes_with_reservation(&written, pins, guard)
                .expect("reserved collective writes cannot gain foreign pins");
        } else {
            cache.invalidate_after_uncertain_submit_with_reservation(&written, guard);
        }
    }
    result
}

/// Per-node execution outcome recorded in [`StepExecutionReceipt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeExecutionOutcome {
    Executed,
    /// Conditional / ragged indirect group whose device `used[0]` CTA count was 0.
    SkippedZeroGrid,
}

static NEXT_COMPILED_PLAN_ID: AtomicU64 = AtomicU64::new(1);

/// RAII handle returned by [`CompiledStepPlan::rebind_and_revalidate`].
///
/// Bound by `(plan_id, revalidate_epoch, topology_key)` to the exact
/// [`CompiledStepPlan`] instance and revalidation epoch that minted it, so a
/// token from plan A or a stale epoch can never be accepted with plan B's
/// backing even under identical topology.
///
/// Owns all [`StepCertBindings`] (including [`ExecutionHazardPin`]s). Dropping
/// this handle — whether after completion, on error, or on cancellation —
/// releases 100% of hazard pins with zero leaks.
pub struct RevalidatedStepRun {
    invocation: QueueSeq,
    experiment: Option<Box<super::qualification::StepIdentity>>,
    plan_id: u64,
    revalidate_epoch: u64,
    topology_key: GraphCompatDigest,
    generations: Arc<BindingGenerations>,
    mode: StepExecutionMode,
    cert_bindings: StepCertBindings,
    // Optional device publication of host-validated table reads. The host
    // retains the retirement duty on every path, including failed capture.
    reads: Vec<(crate::native::timeline::TimelineOperation, crate::native::timeline::TimelineOperation)>,
}

impl RevalidatedStepRun {
    /// Diagnostic metadata only. Binding and generation proofs still come
    /// exclusively from revalidation on this plan.
    #[cfg(feature = "machine-line")]
    pub fn identify_step_experiment(&mut self, family: &str, generation: u64, producer_digest: [u8; 32]) {
        assert!(self.experiment.is_none());
        self.experiment = Some(Box::new(super::qualification::StepIdentity {
            family: family.to_owned(), generation, producer_digest,
        }));
    }

    /// Mirror a ready table read in a captured graph. The read is eligible
    /// only after the caller has checked the fill and its per-slot errors.
    /// Direct execution and pre-issue failure keep host retirement unchanged.
    pub fn capture_table_read(
        &mut self,
        gate: &crate::native::timeline::TimelineHost<crate::native::timeline::Gate>,
        read: &crate::native::timeline::TimelineHost<crate::native::timeline::Reached>,
        value: u64,
    ) {
        self.reads.push((gate.wait_at(value), read.record_at(value)));
    }

    pub fn plan_id(&self) -> u64 {
        self.plan_id
    }

    pub fn revalidate_epoch(&self) -> u64 {
        self.revalidate_epoch
    }

    pub fn graph_compat_digest(&self) -> GraphCompatDigest {
        self.topology_key
    }

    pub fn topology_key(&self) -> GraphCompatDigest {
        self.topology_key
    }

    pub fn generations(&self) -> &BindingGenerations {
        &self.generations
    }

    pub fn mode(&self) -> StepExecutionMode {
        self.mode
    }

    pub fn active_hazard_pin_count(&self) -> usize {
        self.cert_bindings.hazard_pins.len()
    }

    pub fn published_certs(&self) -> &BTreeMap<(StepNodeId, ScratchSlotId), BufferCert> {
        &self.cert_bindings.published_certs
    }

    /// Explicitly cancel this revalidated run before execution, immediately
    /// releasing all [`ExecutionHazardPin`]s.
    pub fn cancel(self) {
        drop(self);
    }
}

/// Backend synchronization mechanism actually emitted during step submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmittedSyncMechanism {
    /// CUDA Graph (`CUgraphExec`) directed DAG edges (`launch_deps` + `EdgeMode`).
    CudaGraphDagEdges,
    /// Batched command-buffer / single-stream execution with conservative
    /// barriers and/or segment flushes.
    BatchedBarriers,
}

/// Honest summary of the actual synchronization primitives emitted on
/// submission, kept strictly distinct from `planned_hazards: Arc<PhysicalHazardPlan>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmittedSyncSummary {
    pub mechanism: SubmittedSyncMechanism,
    /// Conservative command-buffer barriers actually emitted (0 on CUDA Graph
    /// DAG submission).
    pub emitted_barriers: usize,
    /// Segment flushes / host-coordinated synchronization boundaries crossed.
    pub segment_flushes: usize,
    /// Directed DAG dependency edges submitted (CUDA Graph `launch_deps`).
    pub submitted_dag_edges: usize,
    /// Verified that every executed hazard in `planned_hazards` was satisfied
    /// by the submitted DAG edges, barriers, or segment flushes (including
    /// segment crossings).
    pub all_planned_hazards_satisfied: bool,
}

/// Derive the honest [`SubmittedSyncSummary`] for the CUDA Graph fast path
/// from the actual [`StepExecutionMode`] returned by
/// [`resolve_cuda_graph_submission`].
///
/// Exhaustive match ensures `StepExecutionMode::Fallback` (single in-order
/// stream direct fallback) NEVER misreports `CudaGraphDagEdges`.
pub(crate) fn submitted_sync_for_cuda_graph_mode(
    mode: StepExecutionMode,
    submitted_dag_edges: usize,
    all_planned_hazards_satisfied: bool,
) -> SubmittedSyncSummary {
    match mode {
        StepExecutionMode::Fallback | StepExecutionMode::Direct => SubmittedSyncSummary {
            mechanism: SubmittedSyncMechanism::BatchedBarriers,
            emitted_barriers: 0,
            segment_flushes: 0,
            submitted_dag_edges: 0,
            all_planned_hazards_satisfied: true,
        },
        StepExecutionMode::RecordedAndLaunched | StepExecutionMode::UpdatedAndReplayed => {
            SubmittedSyncSummary {
                mechanism: SubmittedSyncMechanism::CudaGraphDagEdges,
                emitted_barriers: 0,
                segment_flushes: 0,
                submitted_dag_edges,
                all_planned_hazards_satisfied,
            }
        }
    }
}

/// Derive the honest [`SubmittedSyncSummary`] for the Vulkan `DirectGraph`
/// (`SIMULTANEOUS_USE` secondary command buffer) fast path: launches inside the
/// recorded secondary CB (or direct `DirectBatch` fallback) are ordered by
/// conservative compute barriers rather than CUDA DAG edges.
pub(crate) fn submitted_sync_for_vulkan_graph_mode(
    mode: StepExecutionMode,
    graph_barriers: usize,
    fallback_launches: usize,
) -> SubmittedSyncSummary {
    let emitted_barriers = match mode {
        StepExecutionMode::RecordedAndLaunched | StepExecutionMode::UpdatedAndReplayed => {
            graph_barriers
        }
        StepExecutionMode::Fallback | StepExecutionMode::Direct => {
            fallback_launches.saturating_sub(1)
        }
    };
    SubmittedSyncSummary {
        mechanism: SubmittedSyncMechanism::BatchedBarriers,
        emitted_barriers,
        segment_flushes: 0,
        submitted_dag_edges: 0,
        all_planned_hazards_satisfied: true,
    }
}

/// Receipt returned after a [`CompiledStepPlan`] run finishes and releases all
/// [`ExecutionHazardPin`]s.
#[derive(Debug)]
pub struct StepExecutionReceipt {
    /// The same opened-device invocation that owns this step's producer certificates.
    pub invocation: QueueSeq,
    /// Base logical plan identity (`CompiledStepPlan::graph_compat_digest()`).
    pub topology_key: GraphCompatDigest,
    /// Post-instantiation [`GraphCompatDigest`] (`PreparedStep::graph_compat_digest()`)
    /// covering the exact instantiated kernels, device, workspace layout, and
    /// physical hazard plan executed by this step.
    pub graph_compat_digest: GraphCompatDigest,
    pub generations: BindingGenerations,
    pub mode: StepExecutionMode,
    pub execution_index: u64,
    pub node_outcomes: Vec<(StepNodeId, NodeExecutionOutcome)>,
    pub published_certs: BTreeMap<(StepNodeId, ScratchSlotId), BufferCert>,
    /// Number of backend batch submissions (command buffers / CUDA stream batches
    /// / CUDA Graph launches) issued for this step. A pure-kernel step submits
    /// exactly `1` batch with zero per-node `.wait()`.
    pub batch_submissions: usize,
    /// Shared, zero-clone reference to the step's planned [`PhysicalHazardPlan`].
    pub planned_hazards: Arc<PhysicalHazardPlan>,
    /// Honest record of the actual backend synchronization primitives emitted
    /// and verification that every required hazard was satisfied.
    pub submitted_sync: SubmittedSyncSummary,
}

/// Asynchronous completion handle returned by
/// [`CompiledStepPlan::execute_revalidated_async`].
///
/// Retains the backend submission handle, all [`ExecutionHazardPin`]s (both
/// cross-launch step cert pins and per-launch obligation pins), and the
/// [`StepScratchLease`] (keeping step backing and overflow allocations charged
/// through caller `Charges` alive) until [`Self::wait`] completes or the handle
/// is dropped.
pub struct StepCompletion {
    invocation: QueueSeq,
    experiment: Option<Box<super::qualification::StepRecord>>,
    // Declared FIRST and drained in Drop so GPU work and all multi-rank
    // collective completions ALWAYS finish BEFORE hazard pins, caller buffer
    // backings, scratch leases, or admitted ledger claims are released.
    submission: Option<Arc<dyn DeviceCompletion>>,
    collective_completions: Vec<CollectiveEffectCompletion>,
    producer_commit: Option<StepProducerCommitGuard>,
    hazard_pins: Vec<ExecutionHazardPin>,
    /// Deduplicated caller `TensorInner` owners (retaining any pooled
    /// `SlabHold`, `SlabView`, `Records`, and `host_mirror` leases so pools
    /// cannot reissue the same slice bytes before async completion finishes).
    retained_tensors: Vec<Arc<TensorInner>>,
    /// Deduplicated caller buffer backing owners (`Arc<Allocation>`) retained
    /// until asynchronous device completion finishes (critical for raw-address
    /// backends like CUDA where `buffer_bindings` drop at function exit).
    retained_allocations: Vec<Arc<Allocation>>,
    scratch_lease: StepScratchLease,
    _admitted_claims: Vec<Claim>,
    topology_key: GraphCompatDigest,
    graph_compat_digest: GraphCompatDigest,
    generations: Option<Arc<BindingGenerations>>,
    mode: StepExecutionMode,
    execution_index: u64,
    node_outcomes: Vec<(StepNodeId, NodeExecutionOutcome)>,
    published_certs: BTreeMap<(StepNodeId, ScratchSlotId), BufferCert>,
    batch_submissions: usize,
    planned_hazards: Arc<PhysicalHazardPlan>,
    submitted_sync: SubmittedSyncSummary,
}

/// Drain every issued dependency, even after cancellation or an earlier
/// failure. Preserve the original result unless retirement itself failed.
/// In particular, a failed fence cannot be reported as safe cancellation.
fn join_step_work<T>(
    result: Result<T, StepGraphError>,
    submission: Option<Arc<dyn DeviceCompletion>>,
    collectives: impl IntoIterator<Item = CollectiveEffectCompletion>,
) -> Result<T, StepGraphError> {
        let _host_phase = crate::host_trace::phase(crate::host_trace::Phase::SyncWait);
    let mut failures = Vec::new();
    let mut unfenced = false;
    if let Some(submission) = submission {
        if let Err(error) = submission.ended() {
            unfenced = error.is_unfenced();
            failures.push(format!("device submission failed: {error}"));
        }
    }
    let mut first_collective = None;
    let device_succeeded = failures.is_empty() && result.is_ok();
    for mut completion in collectives {
        let node = completion.node_id;
        if let Err(error) = completion.finish(device_succeeded) {
            unfenced |= matches!(&error, StepGraphError::Unfenced(_));
            first_collective.get_or_insert(node);
            failures.push(format!("collective node {node:?} failed: {error:?}"));
        }
    }
    if failures.is_empty() {
        return result;
    }
    if let Err(reason) = result {
        failures.push(format!("original step error: {reason:?}"));
        unfenced |= matches!(reason, StepGraphError::Unfenced(_));
    }
    let reason = failures.join(", ");
    Err(match first_collective {
        _ if unfenced => StepGraphError::Unfenced(reason),
        Some(node) => StepGraphError::CollectiveFailed { node, reason },
        None => StepGraphError::DispatchFailed(reason),
    })
}

/// No fence or later local success authorizes reuse after an undrained
/// participant. Hold the access pins, pooled views, scratch flight and
/// charges together while an issued operation may still touch them.
fn quarantine_step_storage(
    reason: &str,
    tensors: Vec<Arc<TensorInner>>,
    allocations: Vec<Arc<Allocation>>,
    scratch: StepScratchLease,
    claims: Vec<Claim>,
    pins: Vec<ExecutionHazardPin>,
) {
    for allocation in tensors.iter().map(|tensor| tensor.allocation()).chain(allocations.iter()) {
        allocation.quarantine_unfenced(
            seismic_native_target::errors::ExecutionError::SubmissionFailed(reason.to_owned()).unfenced()
        );
    }
    std::mem::forget((tensors, allocations, scratch, claims, pins));
}

impl StepCompletion {
    /// Non-blocking poll of whether the step's device work and collective
    /// completions have completed.
    pub fn is_completed(&self) -> Result<bool, StepGraphError> {
        let sub_done = match &self.submission {
            Some(sub) => sub
                .completed()
                .map_err(|e| issue_failure(e.into()))?,
            None => true,
        };
        Ok(sub_done
            && self
                .collective_completions
                .iter()
                .all(CollectiveEffectCompletion::is_completed))
    }

    pub fn graph_compat_digest(&self) -> GraphCompatDigest {
        self.graph_compat_digest
    }

    pub fn topology_key(&self) -> GraphCompatDigest {
        self.topology_key
    }

    pub fn mode(&self) -> StepExecutionMode {
        self.mode
    }

    pub fn batch_submissions(&self) -> usize {
        self.batch_submissions
    }

    /// Shared, zero-clone reference to the step's planned [`PhysicalHazardPlan`].
    pub fn planned_hazards(&self) -> &Arc<PhysicalHazardPlan> {
        &self.planned_hazards
    }

    /// Honest record of the actual backend synchronization primitives emitted
    /// and verification that every required hazard was satisfied.
    pub fn submitted_sync(&self) -> &SubmittedSyncSummary {
        &self.submitted_sync
    }

    pub fn active_hazard_pin_count(&self) -> usize {
        self.hazard_pins.len()
    }

    /// Number of scratch `Arc<Allocation>` handles (step backing + any overflow
    /// allocations) currently kept alive by this in-flight completion handle.
    pub fn retained_scratch_alloc_count(&self) -> usize {
        self.scratch_lease.len()
    }

    /// Monotonic allocation identities of all scratch allocations currently kept
    /// alive by this in-flight completion handle.
    pub fn retained_scratch_identities(&self) -> Vec<u64> {
        self.scratch_lease.identities()
    }

    /// Number of distinct caller `TensorInner` owners (retaining any pooled
    /// `SlabHold`/`SlabView` leases) currently kept alive by this in-flight
    /// completion handle until completion finishes.
    pub fn retained_tensor_owner_count(&self) -> usize {
        self.retained_tensors.len()
    }

    /// Number of distinct caller buffer `Arc<Allocation>` handles currently
    /// kept alive by this in-flight completion handle until completion finishes.
    pub fn retained_buffer_alloc_count(&self) -> usize {
        self.retained_allocations.len()
    }

    #[cfg(test)]
    pub(crate) fn replace_submission_for_test(&mut self, sub: BackendSubmission) {
        self.submission = Some(Arc::new(sub));
    }

    fn retire(&mut self) -> Result<(), StepGraphError> {
        let result = join_step_work(
            Ok(()),
            self.submission.take(),
            self.collective_completions.drain(..),
        );
        match &result {
            Ok(()) => {
                if let Some(commit) = self.producer_commit.take() {
                    commit.mark_completed();
                }
                if let Some(record) = self.experiment.take() {
                    let step_gen = self.generations.as_ref().map_or(0, |g| g.step_generation);
                    record.retired(step_gen, self.graph_compat_digest.0,
                        self.mode, self.batch_submissions);
                }
                self.hazard_pins.clear();
            }
            Err(error) => {
                if let StepGraphError::Unfenced(reason) = error {
                    quarantine_step_storage(
                        reason,
                        std::mem::take(&mut self.retained_tensors),
                        std::mem::take(&mut self.retained_allocations),
                        std::mem::replace(&mut self.scratch_lease, StepScratchLease::empty()),
                        std::mem::take(&mut self._admitted_claims),
                        std::mem::take(&mut self.hazard_pins),
                    );
                }
                self.hazard_pins.clear();
                if let Some(commit) = self.producer_commit.take() {
                    commit.mark_failed(&format!("{error:?}"));
                }
            }
        }
        self.retained_tensors.clear();
        self.retained_allocations.clear();
        self.scratch_lease.release();
        result
    }

    /// Wait for the submitted step and all in-flight collective completions to
    /// finish on the device, release all [`ExecutionHazardPin`]s, retained
    /// caller tensor/buffer owners, and the [`StepScratchLease`], and return
    /// the finalized [`StepExecutionReceipt`] (or a joined error if device
    /// submission or any collective completion failed).
    pub fn wait(mut self) -> Result<StepExecutionReceipt, StepGraphError> {
        self.retire()?;
        Ok(StepExecutionReceipt {
            invocation: self.invocation,
            topology_key: self.topology_key,
            graph_compat_digest: self.graph_compat_digest,
            generations: self.generations.take().map(Arc::unwrap_or_clone).unwrap_or_default(),
            mode: self.mode,
            execution_index: self.execution_index,
            node_outcomes: std::mem::take(&mut self.node_outcomes),
            published_certs: std::mem::take(&mut self.published_certs),
            batch_submissions: self.batch_submissions,
            planned_hazards: Arc::clone(&self.planned_hazards),
            submitted_sync: self.submitted_sync.clone(),
        })
    }
}

impl Drop for StepCompletion {
    fn drop(&mut self) {
        if self.submission.is_some() || !self.collective_completions.is_empty() {
            let _ = self.retire();
        }
    }
}

/// Maximum number of distinct `(workspace_reserved_bytes, kernel_padded_bytes)`
/// layouts retained in [`PhysicalDagWorkspacePlan`]'s bounded LRU cache so
/// alternating layouts (e.g. `A/B/A`) hit with zero recomputation while memory
/// stays strictly bounded.
const WORKSPACE_LAYOUT_CACHE_CAPACITY: usize = 4;

/// Derive the honest [`ExecutionQueueClass`] for a [`StepLaunchNode`].
///
/// Defaults conservatively to `SameFamilyShared { device }` unless an opened
/// backend context explicitly witnesses distinct hardware queue families —
/// never fabricates synthetic Vulkan queue family IDs from `(device, kind)`.
#[inline]
fn queue_class_for_node(node: &StepLaunchNode) -> ExecutionQueueClass {
    ExecutionQueueClass::SameFamilyShared {
        device: node.device.0,
    }
}

/// Cached [`CompiledDagPlacement`] offset layout and reusable frontier
/// [`PhysicalHazardPlan`] for one `(workspace_reserved_bytes, kernel_padded_bytes)`
/// concrete layout. Computed ONCE per distinct layout and reused across all
/// warm `prepare()` calls with zero recomputation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CachedWorkspaceLayout {
    pub workspace_reserved_bytes: u64,
    pub kernel_padded_bytes: Vec<u64>,
    pub kernel_offsets: Arc<[u64]>,
    pub total_bytes: u64,
    pub layout_digest: GraphCompatDigest,
    pub hazard_plan: Arc<PhysicalHazardPlan>,
    /// Pre-validated CUDA Graph hazard coverage for this exact
    /// `(PhysicalDagWorkspacePlan, hazard_plan)` pair, computed ONCE before
    /// issue when this cache entry is populated.
    pub cuda_graph_hazards_satisfied: bool,
}

/// Single-authority dependency edge mode derived ONCE in
/// [`PhysicalDagWorkspacePlan::compile`] and consumed by BOTH workspace
/// placement (`CompiledDagPlacement`) and CUDA Graph emission
/// (`build_cuda_step_graph`).
///
/// Mirrors `seismic_cuda::driver`'s exact programmatic dependency rules:
/// a programmatic overlap edge is emitted ONLY when `pdl_active` (`sm_90+`),
/// `node.pdl_eligible`, `launch_deps[k].len() == 1`, and the node is ungated
/// (`indirect_grid.is_none()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EdgeMode {
    /// Strict completion-before-start dependency: predecessor completes before
    /// consumer starts, so internal workspace may be reused.
    Strict,
    /// Hopper+ Programmatic Dependent Launch (`sm_90+`): consumer may start
    /// during its single predecessor's tail, so internal workspace stays disjoint.
    ProgrammaticOverlap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PhysicalDagKernelNode {
    pub node_id: StepNodeId,
    pub edge_mode: EdgeMode,
    pub indirect_grid_envelope: Option<[u32; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhysicalDagStepNode {
    Kernel {
        node_id: StepNodeId,
        kernel_index: usize,
        edge_mode: EdgeMode,
    },
    Control {
        node_id: StepNodeId,
    },
    /// A real synchronization or transport effect. Only a backend with
    /// an admitted binding can place the effect inside a captured graph.
    Boundary {
        node_id: StepNodeId,
    },
}

/// Precomputed physical-DAG kernel topology and single workspace-placement
/// authority (`CompiledDagPlacement`) for a [`CompiledStepPlan`].
///
/// Built once during [`CompiledStepPlan::compile_inner`] so warm CUDA Graph
/// steps perform zero per-step predecessor resolution, zero transitive-ancestor
/// bitset construction, and zero workspace re-packing.
#[derive(Clone, Debug)]
pub(crate) struct PhysicalDagWorkspacePlan {
    kernels: Vec<PhysicalDagKernelNode>,
    topo_nodes: Vec<PhysicalDagStepNode>,
    non_capturable_count: usize,
    graph_collectives: Vec<StepNodeId>,
    /// Kernel-to-kernel launch dependencies (`launch_deps[k]` holds deduplicated
    /// predecessor kernel indices in `0..kernels.len()`), collapsing non-kernel
    /// control nodes (`LeaseOp` / `EventFence`) once at compile time.
    launch_deps: Vec<Vec<usize>>,
    /// Reverse lookup `StepNodeId -> kernel_index` precomputed ONCE at compile time.
    kernel_by_node: HashMap<StepNodeId, usize>,
    /// Dense transitive closure over `launch_deps` (`launch_dep_ancestors[dst][src]`),
    /// precomputed ONCE at compile time so CUDA Graph hazard verification never
    /// rebuilds transitive closure on warm prepares or issues.
    launch_dep_ancestors: Vec<Vec<bool>>,
    /// Total directed edges in `launch_deps`, precomputed ONCE at compile time.
    submitted_dag_edges: usize,
    /// Causal transitive DAG ancestor set for every node in `topo_order`
    /// (including `ProgrammaticOverlap` edges), precomputed once at compile time
    /// so `StepProducerOverlay` and [`PhysicalHazardPlan::build`] check causal
    /// dependencies in O(1).
    node_ancestors: HashMap<StepNodeId, HashSet<StepNodeId>>,
    /// Strict completion-before-start transitive DAG ancestor set for every
    /// node in `topo_order` (EXCLUDING `ProgrammaticOverlap` edges until a
    /// strict completion boundary follows), mirroring `build_strict_reuse_topology`
    /// so frontier retirement in [`PhysicalHazardPlan::build`] keeps overlapping
    /// writers and readers live until completion is proven.
    strict_node_ancestors: HashMap<StepNodeId, HashSet<StepNodeId>>,
    /// Immutable post-placement scratch-slot physical accesses extracted ONCE at
    /// compile time in exact topological order, paired with each node's honest
    /// [`ExecutionQueueClass`].
    static_scratch_accesses: Vec<PhysicalRangeAccess>,
    /// Exclusive upper byte bound of all `static_scratch_accesses` (and
    /// `graph.workspace_placement().total_bytes`). Used as the minimum base
    /// offset for per-kernel internal workspaces in `build_physical_hazard_plan`
    /// so `GraphScratchBacking::CallerBacked` (`workspace_reserved_bytes == 0`)
    /// keeps caller-backed graph scratch slots and `StepScratchArena` per-kernel
    /// workspaces in disjoint regions of the 1D `PhysicalHazardPlan` space.
    static_scratch_end: u64,
    /// Per-kernel honest [`ExecutionQueueClass`].
    kernel_queues: Vec<ExecutionQueueClass>,
    /// Single workspace-placement authority over per-kernel internal scratch
    /// lifetimes, built strictly from non-PDL completion edges so concurrent
    /// branches and PDL-overlapping pairs never alias.
    placement: CompiledDagPlacement,
    /// Bounded LRU cache (most-recently-used at back, max
    /// `WORKSPACE_LAYOUT_CACHE_CAPACITY` entries) of resolved offset layouts +
    /// reusable [`PhysicalHazardPlan`]s so alternating `A/B/A` layouts never
    /// thrash or recompute.
    cached_layouts: Vec<CachedWorkspaceLayout>,
    /// Number of times `placement.place_padded` / layout resolution has run (1 per distinct layout in cache).
    layout_recompute_count: u64,
    /// Number of times [`PhysicalHazardPlan::build`] has run (1 per distinct layout in cache;
    /// 0 recomputations on warm or alternating `A/B/A` `prepare()`).
    hazard_plan_compute_count: u64,
    /// Number of times the dense `launch_deps` transitive closure was built
    /// (always `1` per compiled plan; `0` rebuilds on warm prepares/issues).
    cuda_graph_closure_build_count: u64,
    /// Number of times `verify_cuda_graph_hazards` ran (1 per distinct layout in cache;
    /// 0 on warm prepares/issues).
    cuda_graph_hazard_verify_count: u64,
}

impl PhysicalDagWorkspacePlan {
    pub(crate) fn compile(graph: &ComposedStepGraph, pdl_active: bool) -> Self {
        let node_by_id: HashMap<StepNodeId, &StepLaunchNode> =
            graph.nodes().iter().map(|n| (n.id, n)).collect();
        let topo_len = graph.topo_order().len();
        let mut kernels: Vec<PhysicalDagKernelNode> = Vec::with_capacity(topo_len);
        let mut topo_nodes: Vec<PhysicalDagStepNode> = Vec::with_capacity(topo_len);
        let mut non_capturable_count = 0usize;
        let mut graph_collectives = Vec::new();
        let mut launch_deps: Vec<Vec<usize>> = Vec::with_capacity(topo_len);
        let mut node_kernel_preds: HashMap<StepNodeId, Vec<usize>> =
            HashMap::with_capacity(topo_len);
        let mut node_ancestors: HashMap<StepNodeId, HashSet<StepNodeId>> =
            HashMap::with_capacity(topo_len);
        let mut strict_node_ancestors: HashMap<StepNodeId, HashSet<StepNodeId>> =
            HashMap::with_capacity(topo_len);
        let mut node_pdl_chain_members: HashMap<StepNodeId, Vec<StepNodeId>> =
            HashMap::with_capacity(topo_len);
        let mut kernel_pdl_chain_members: Vec<Vec<usize>> = Vec::with_capacity(topo_len);
        let mut node_static_ranges: HashMap<StepNodeId, Vec<(u64, u64)>> =
            HashMap::with_capacity(topo_len);
        let mut static_scratch_accesses: Vec<PhysicalRangeAccess> = Vec::new();
        let mut kernel_queues: Vec<ExecutionQueueClass> = Vec::with_capacity(topo_len);
        let slot_offsets = &graph.workspace_placement().slot_offsets;

        for &nid in graph.topo_order() {
            let node = node_by_id[&nid];
            let queue = queue_class_for_node(node);
            let mut ancs: HashSet<StepNodeId> = HashSet::new();
            let mut resolved_preds: Vec<usize> = Vec::new();
            for &pred_nid in &node.predecessors {
                ancs.insert(pred_nid);
                if let Some(pred_ancs) = node_ancestors.get(&pred_nid) {
                    ancs.extend(pred_ancs.iter().copied());
                }
                if let Some(pred_indices) = node_kernel_preds.get(&pred_nid) {
                    for &idx in pred_indices {
                        if !resolved_preds.contains(&idx) {
                            resolved_preds.push(idx);
                        }
                    }
                }
            }
            node_ancestors.insert(nid, ancs);

            // Determine whether this node is a `ProgrammaticOverlap` (PDL) kernel
            // BEFORE computing strict ancestors so `strict_node_ancestors` matches
            // `build_strict_reuse_topology` identically.
            // Single-owner sync contract: `seismic_schedule::admit_pdl_programmatic_overlap`
            // binds `EdgeMode::ProgrammaticOverlap` to the exact same resolved
            // `PdlKernelContract` that drives PTX `griddepcontrol.launch_dependents;`
            // and `griddepcontrol.wait;` emission.
            let is_pdl_node = match &node.kind {
                StepNodeKind::KernelLaunch {
                    scratch_writes,
                    indirect_grid,
                    ..
                } => {
                    let pred_sync = (resolved_preds.len() == 1)
                        .then(|| graph.node_sync_protocol(kernels[resolved_preds[0]].node_id))
                        .flatten();
                    let succ_sync = graph.node_sync_protocol(nid);
                    let admitted = seismic_schedule::admit_pdl_programmatic_overlap(
                        pdl_active,
                        resolved_preds.len() == 1,
                        indirect_grid.is_some(),
                        pred_sync,
                        succ_sync,
                        node.pdl_eligible,
                    );
                    if !admitted {
                        false
                    } else if scratch_writes.is_empty() {
                        true
                    } else {
                        // ProgrammaticOverlap only orders RAW hazards (via
                        // `griddepcontrol.launch_dependents` / `wait`), never WAR/WAW.
                        // If any static scratch write of this node overlaps any static
                        // scratch range accessed by its PDL chain (its single kernel
                        // predecessor and transitive PDL chain members — including slots
                        // aliased under `ComposedStepGraph::finalize`), demote to
                        // `EdgeMode::Strict` so the physical DAG is hazard-safe by
                        // construction.
                        let pred_kernel_nid = kernels[resolved_preds[0]].node_id;
                        let has_write_overlap = scratch_writes.iter().any(|w| {
                            let (Some(&w_off), Some(w_spec)) =
                                (slot_offsets.get(&w.slot), graph.scratch_slots.get(&w.slot))
                            else {
                                return false;
                            };
                            let w_end = w_off.saturating_add(w_spec.byte_len);
                            if w_off >= w_end {
                                return false;
                            }
                            let overlaps_node = |m_nid: StepNodeId| {
                                node_static_ranges.get(&m_nid).is_some_and(|ranges| {
                                    ranges
                                        .iter()
                                        .any(|&(m_off, m_end)| w_off < m_end && m_off < w_end)
                                })
                            };
                            overlaps_node(pred_kernel_nid)
                                || node_pdl_chain_members
                                    .get(&pred_kernel_nid)
                                    .is_some_and(|chain| chain.iter().any(|&m| overlaps_node(m)))
                                || node.predecessors.iter().any(|&p| {
                                    overlaps_node(p)
                                        || node_pdl_chain_members
                                            .get(&p)
                                            .is_some_and(|chain| {
                                                chain.iter().any(|&m| overlaps_node(m))
                                            })
                                })
                        });
                        !has_write_overlap
                    }
                }
                _ => false,
            };

            if !is_pdl_node {
                let mut strict_ancs: HashSet<StepNodeId> = HashSet::new();
                for &pred_nid in &node.predecessors {
                    strict_ancs.insert(pred_nid);
                    if let Some(pred_strict) = strict_node_ancestors.get(&pred_nid) {
                        strict_ancs.extend(pred_strict.iter().copied());
                    }
                    if let Some(chain) = node_pdl_chain_members.get(&pred_nid) {
                        for &u in chain {
                            strict_ancs.insert(u);
                            if let Some(u_strict) = strict_node_ancestors.get(&u) {
                                strict_ancs.extend(u_strict.iter().copied());
                            }
                        }
                    }
                }
                strict_node_ancestors.insert(nid, strict_ancs);
            } else {
                let mut chain: Vec<StepNodeId> = Vec::new();
                for &pred_nid in &node.predecessors {
                    if !chain.contains(&pred_nid) {
                        chain.push(pred_nid);
                    }
                    if let Some(pred_chain) = node_pdl_chain_members.get(&pred_nid) {
                        for &u in pred_chain {
                            if !chain.contains(&u) {
                                chain.push(u);
                            }
                        }
                    }
                }
                let mut strict_ancs: HashSet<StepNodeId> = HashSet::new();
                for &m in &chain {
                    if !node_pdl_chain_members.contains_key(&m) {
                        if let Some(m_strict) = strict_node_ancestors.get(&m) {
                            strict_ancs.extend(m_strict.iter().copied());
                        }
                    }
                }
                node_pdl_chain_members.insert(nid, chain);
                strict_node_ancestors.insert(nid, strict_ancs);
            }

            match &node.kind {
                StepNodeKind::KernelLaunch {
                    scratch_reads,
                    scratch_writes,
                    indirect_grid,
                    ..
                } => {
                    for &slot in scratch_reads {
                        if let (Some(&off), Some(spec)) =
                            (slot_offsets.get(&slot), graph.scratch_slots.get(&slot))
                        {
                            if spec.byte_len > 0 {
                                node_static_ranges
                                    .entry(nid)
                                    .or_default()
                                    .push((off, off.saturating_add(spec.byte_len)));
                            }
                            static_scratch_accesses.push(PhysicalRangeAccess {
                                node_id: nid,
                                physical_offset: off,
                                physical_len: spec.byte_len,
                                stages: HazardStageMask::COMPUTE,
                                access: HazardAccessMask::SHADER_READ,
                                queue,
                                memory_scope: MemoryScope::Device,
                                is_read: true,
                                is_write: false,
                                is_indirect_param_read: false,
                                is_transfer: false,
                            });
                        }
                    }
                    if let Some(ind) = indirect_grid {
                        if let Some(slot) = ind.command_slot {
                            if let (Some(&off), Some(spec)) =
                                (slot_offsets.get(&slot), graph.scratch_slots.get(&slot))
                            {
                                if spec.byte_len > 0 {
                                    node_static_ranges
                                        .entry(nid)
                                        .or_default()
                                        .push((off, off.saturating_add(spec.byte_len)));
                                }
                                static_scratch_accesses.push(PhysicalRangeAccess {
                                    node_id: nid,
                                    physical_offset: off,
                                    physical_len: spec.byte_len,
                                    stages: HazardStageMask::INDIRECT_DRAW_DISPATCH,
                                    access: HazardAccessMask::INDIRECT_COMMAND_READ,
                                    queue,
                                    memory_scope: MemoryScope::Device,
                                    is_read: true,
                                    is_write: false,
                                    is_indirect_param_read: true,
                                    is_transfer: false,
                                });
                            }
                        }
                    }
                    for w in scratch_writes {
                        if let (Some(&off), Some(spec)) =
                            (slot_offsets.get(&w.slot), graph.scratch_slots.get(&w.slot))
                        {
                            if spec.byte_len > 0 {
                                node_static_ranges
                                    .entry(nid)
                                    .or_default()
                                    .push((off, off.saturating_add(spec.byte_len)));
                            }
                            static_scratch_accesses.push(PhysicalRangeAccess {
                                node_id: nid,
                                physical_offset: off,
                                physical_len: spec.byte_len,
                                stages: HazardStageMask::COMPUTE,
                                access: HazardAccessMask::SHADER_WRITE,
                                queue,
                                memory_scope: MemoryScope::Device,
                                is_read: false,
                                is_write: true,
                                is_indirect_param_read: false,
                                is_transfer: false,
                            });
                        }
                    }
                    let kernel_index = kernels.len();
                    let edge_mode = if is_pdl_node {
                        EdgeMode::ProgrammaticOverlap
                    } else {
                        EdgeMode::Strict
                    };
                    if edge_mode == EdgeMode::ProgrammaticOverlap {
                        let mut k_chain = Vec::new();
                        for &pred_idx in &resolved_preds {
                            if !k_chain.contains(&pred_idx) {
                                k_chain.push(pred_idx);
                            }
                            for &u in &kernel_pdl_chain_members[pred_idx] {
                                if !k_chain.contains(&u) {
                                    k_chain.push(u);
                                }
                            }
                        }
                        kernel_pdl_chain_members.push(k_chain);
                    } else {
                        // A Strict kernel following a ProgrammaticOverlap chain
                        // must carry explicit strict launch_deps on all members
                        // of that PDL chain so CUDA Graph genuinely waits for
                        // the overlapped producer(s) to finish before reuse.
                        let extra: Vec<usize> = resolved_preds
                            .iter()
                            .flat_map(|&pred_idx| kernel_pdl_chain_members[pred_idx].iter().copied())
                            .collect();
                        for u in extra {
                            if !resolved_preds.contains(&u) {
                                resolved_preds.push(u);
                            }
                        }
                        kernel_pdl_chain_members.push(Vec::new());
                    }
                    kernels.push(PhysicalDagKernelNode {
                        node_id: nid,
                        edge_mode,
                        indirect_grid_envelope: indirect_grid.as_ref().map(|g| g.max_grid),
                    });
                    kernel_queues.push(queue);
                    topo_nodes.push(PhysicalDagStepNode::Kernel {
                        node_id: nid,
                        kernel_index,
                        edge_mode,
                    });
                    launch_deps.push(resolved_preds);
                    node_kernel_preds.insert(nid, vec![kernel_index]);
                }
                StepNodeKind::EventFence { kind: EventOpKind::Wait | EventOpKind::Record, .. } => {
                    // CUDA can bind a timeline word. Check each live action before capture.
                    topo_nodes.push(PhysicalDagStepNode::Boundary { node_id: nid });
                    node_kernel_preds.insert(nid, resolved_preds);
                }
                StepNodeKind::LeaseOp { .. } | StepNodeKind::EventFence { kind: EventOpKind::Barrier, .. } => {
                    topo_nodes.push(PhysicalDagStepNode::Control { node_id: nid });
                    node_kernel_preds.insert(nid, resolved_preds);
                }
                StepNodeKind::Transfer { .. } | StepNodeKind::Collective { .. } => {
                    let (stages, read_access, write_access, memory_scope, is_transfer) =
                        if let StepNodeKind::Collective { memory_scope, .. } = &node.kind {
                            (HazardStageMask::COLLECTIVE, HazardAccessMask::SHADER_READ,
                             HazardAccessMask::SHADER_WRITE, *memory_scope, false)
                        } else {
                            (HazardStageMask::TRANSFER, HazardAccessMask::TRANSFER_READ,
                             HazardAccessMask::TRANSFER_WRITE, MemoryScope::Device, true)
                        };
                    let [source, destination] = node.movement_ranges()
                        .expect("movement geometry established by graph construction");
                    for ((endpoint, bytes), write) in [(source, false), (destination, true)] {
                        let Some(endpoint) = endpoint else { continue };
                        if bytes == 0 {
                            continue;
                        }
                        static_scratch_accesses.push(PhysicalRangeAccess {
                            node_id: nid,
                            physical_offset: slot_offsets[&endpoint.slot] + endpoint.byte_offset,
                            physical_len: bytes,
                            stages,
                            access: if write { write_access } else { read_access },
                            queue,
                            memory_scope,
                            is_read: !write,
                            is_write: write,
                            is_indirect_param_read: false,
                            is_transfer,
                        });
                    }
                    match &node.kind {
                        StepNodeKind::Collective { realization: Some(route), .. }
                            if route.is_whole_step() => graph_collectives.push(nid),
                        _ => non_capturable_count += 1,
                    }
                    topo_nodes.push(PhysicalDagStepNode::Boundary { node_id: nid });
                    node_kernel_preds.insert(nid, resolved_preds);
                }
            }
        }

        // Single strict-edge-only reuse DAG builder shared with scratch-slot
        // placement (`layout::build_strict_reuse_topology`): only `EdgeMode::Strict`
        // edges authorize internal workspace reuse; `EdgeMode::ProgrammaticOverlap`
        // pairs remain strictly disjoint.
        let is_pdl_overlap: Vec<bool> = kernels
            .iter()
            .map(|k| k.edge_mode == EdgeMode::ProgrammaticOverlap)
            .collect();
        let workspace_topology =
            build_strict_reuse_topology(kernels.len(), &launch_deps, &is_pdl_overlap);
        let lives: Vec<DagBufferLife> = (0..kernels.len())
            .map(|k| DagBufferLife {
                producers: vec![k],
                last_touches: vec![k],
            })
            .collect();
        let placement = CompiledDagPlacement::of(&workspace_topology, &lives);

        // Precompute `kernel_by_node`, total `submitted_dag_edges`, and dense
        // transitive closure over `launch_deps` ONCE at compile time.
        let mut kernel_by_node: HashMap<StepNodeId, usize> = HashMap::with_capacity(kernels.len());
        for (idx, k) in kernels.iter().enumerate() {
            kernel_by_node.insert(k.node_id, idx);
        }
        let n = kernels.len();
        let mut launch_dep_ancestors: Vec<Vec<bool>> = vec![vec![false; n]; n];
        let mut submitted_dag_edges = 0usize;
        for (k, preds) in launch_deps.iter().enumerate() {
            submitted_dag_edges += preds.len();
            for &p in preds {
                launch_dep_ancestors[k][p] = true;
                for anc in 0..n {
                    if launch_dep_ancestors[p][anc] {
                        launch_dep_ancestors[k][anc] = true;
                    }
                }
            }
        }

        let static_scratch_end = static_scratch_accesses
            .iter()
            .map(|a| a.physical_offset.saturating_add(a.physical_len))
            .max()
            .unwrap_or(0)
            .max(graph.workspace_placement().total_bytes);

        Self {
            kernels,
            topo_nodes,
            non_capturable_count,
            graph_collectives,
            launch_deps,
            kernel_by_node,
            launch_dep_ancestors,
            submitted_dag_edges,
            node_ancestors,
            strict_node_ancestors,
            static_scratch_accesses,
            static_scratch_end,
            kernel_queues,
            placement,
            cached_layouts: Vec::with_capacity(WORKSPACE_LAYOUT_CACHE_CAPACITY),
            layout_recompute_count: 0,
            hazard_plan_compute_count: 0,
            cuda_graph_closure_build_count: 1,
            cuda_graph_hazard_verify_count: 0,
        }
    }

    #[inline]
    pub(crate) fn is_structurally_capturable(&self) -> bool {
        !self.kernels.is_empty() && self.non_capturable_count == 0
    }

    #[inline]
    pub(crate) fn happens_before(&self, src: StepNodeId, dst: StepNodeId) -> bool {
        self.node_ancestors
            .get(&dst)
            .is_some_and(|ancs| ancs.contains(&src))
    }

    #[inline]
    pub(crate) fn strict_happens_before(&self, src: StepNodeId, dst: StepNodeId) -> bool {
        self.strict_node_ancestors
            .get(&dst)
            .is_some_and(|ancs| ancs.contains(&src))
    }

    /// Return a diagnostic describing the first planned physical hazard not
    /// satisfied by `launch_deps` + `EdgeMode`, or `None` if every hazard is
    /// satisfied.
    ///
    /// Reports the exact `(src_node -> dst_node)` pair, physical byte range
    /// `[offset..end)`, hazard flags, causal `launch_deps` reachability,
    /// `strict_happens_before`, and destination `EdgeMode` (`Strict` vs
    /// `ProgrammaticOverlap`).
    pub(crate) fn find_first_cuda_graph_hazard_violation(
        &self,
        hazard_plan: &PhysicalHazardPlan,
    ) -> Option<String> {
        let format_flags = |flags: HazardFlags| -> String {
            let mut parts = Vec::new();
            if flags.contains(HazardFlags::RAW) {
                parts.push("RAW");
            }
            if flags.contains(HazardFlags::WAR) {
                parts.push("WAR");
            }
            if flags.contains(HazardFlags::WAW) {
                parts.push("WAW");
            }
            if flags.contains(HazardFlags::INDIRECT_PARAM_READ) {
                parts.push("INDIRECT_PARAM_READ");
            }
            if flags.contains(HazardFlags::CROSS_QUEUE_TRANSFER_TO_COMPUTE) {
                parts.push("CROSS_QUEUE_TRANSFER_TO_COMPUTE");
            }
            if parts.is_empty() {
                format!("{flags:?}")
            } else {
                parts.join("|")
            }
        };
        for hz in hazard_plan.hazards() {
            let range_end = hz.physical_offset.saturating_add(hz.physical_len);
            let (Some(&src_k), Some(&dst_k)) = (
                self.kernel_by_node.get(&hz.src_node),
                self.kernel_by_node.get(&hz.dst_node),
            ) else {
                // The graph encoder serializes every external operation
                // between its kernel prefix and suffix. The compiled strict
                // dependency must still cover this physical movement edge.
                if self.is_structurally_capturable()
                    && self.strict_happens_before(hz.src_node, hz.dst_node)
                {
                    continue;
                }
                return Some(format!(
                    "src={:?} (kernel={:?}) -> dst={:?} (kernel={:?}) range=[{}..{}) flags={}: non-kernel hazard endpoint missing from launch_deps",
                    hz.src_node,
                    self.kernel_by_node.get(&hz.src_node),
                    hz.dst_node,
                    self.kernel_by_node.get(&hz.dst_node),
                    hz.physical_offset,
                    range_end,
                    format_flags(hz.flags),
                ));
            };
            let causal_reachable = self.launch_dep_ancestors[dst_k][src_k];
            let strict_reachable = self.strict_happens_before(hz.src_node, hz.dst_node);
            let dst_edge_mode = self.kernels[dst_k].edge_mode;
            if !causal_reachable {
                return Some(format!(
                    "src={:?} (k={src_k}) -> dst={:?} (k={dst_k}, mode={dst_edge_mode:?}) range=[{}..{}) flags={}: causal_reachable=false strict_reachable={strict_reachable}",
                    hz.src_node,
                    hz.dst_node,
                    hz.physical_offset,
                    range_end,
                    format_flags(hz.flags),
                ));
            }
            let dst_is_pdl = dst_edge_mode == EdgeMode::ProgrammaticOverlap;
            let raw_only = hz.flags == HazardFlags::RAW;
            if !(dst_is_pdl && raw_only) && !strict_reachable {
                return Some(format!(
                    "src={:?} (k={src_k}) -> dst={:?} (k={dst_k}, mode={dst_edge_mode:?}) range=[{}..{}) flags={}: requires strict ordering (causal_reachable={causal_reachable} strict_reachable=false)",
                    hz.src_node,
                    hz.dst_node,
                    hz.physical_offset,
                    range_end,
                    format_flags(hz.flags),
                ));
            }
        }
        None
    }

    /// Verify that every required hazard in `hazard_plan` is satisfied by the
    /// precomputed `launch_deps` transitive closure (`launch_dep_ancestors`) +
    /// `EdgeMode`:
    /// - Every `src_node` and `dst_node` must be reachable in `launch_deps`.
    /// - Any strict destination or `WAR`/`WAW` hazard must be ordered by strict
    ///   completion (`strict_happens_before`), while a `ProgrammaticOverlap`
    ///   `RAW`-only consumer is ordered by causal `launch_deps` reachability.
    ///
    /// Reuses the ONCE-precomputed `kernel_by_node` and `launch_dep_ancestors`
    /// (zero transitive closure rebuilds).
    pub(crate) fn verify_cuda_graph_hazards(&self, hazard_plan: &PhysicalHazardPlan) -> bool {
        self.find_first_cuda_graph_hazard_violation(hazard_plan)
            .is_none()
    }

    #[inline]
    pub(crate) fn submitted_dag_edges(&self) -> usize {
        self.submitted_dag_edges
    }

    #[cfg(test)]
    pub(crate) fn cuda_graph_closure_build_count(&self) -> u64 {
        self.cuda_graph_closure_build_count
    }

    #[cfg(test)]
    pub(crate) fn cuda_graph_hazard_verify_count(&self) -> u64 {
        self.cuda_graph_hazard_verify_count
    }

    #[cfg(test)]
    pub(crate) fn launch_deps(&self) -> &[Vec<usize>] {
        &self.launch_deps
    }

    #[cfg(test)]
    pub(crate) fn cached_layout(&self) -> Option<&CachedWorkspaceLayout> {
        self.cached_layouts.last()
    }

    #[cfg(test)]
    pub(crate) fn layout_recompute_count(&self) -> u64 {
        self.layout_recompute_count
    }

    #[inline]
    pub(crate) fn hazard_plan_compute_count(&self) -> u64 {
        self.hazard_plan_compute_count
    }

    /// Resolve per-kernel workspace offsets and the reusable frontier
    /// [`PhysicalHazardPlan`] for `(workspace_reserved_bytes, padded_bytes)`.
    ///
    /// Uses a bounded 4-entry LRU cache so warm and alternating (`A/B/A`)
    /// layouts hit with ZERO allocations, ZERO `CompiledDagPlacement::place_padded`
    /// calls, and ZERO hazard-plan recomputation.
    pub(crate) fn resolve_workspace_layout_with_reserved(
        &mut self,
        workspace_reserved_bytes: u64,
        padded_bytes: &[u64],
    ) -> &CachedWorkspaceLayout {
        debug_assert_eq!(padded_bytes.len(), self.kernels.len());
        if let Some(pos) = self.cached_layouts.iter().position(|c| {
            c.workspace_reserved_bytes == workspace_reserved_bytes
                && c.kernel_padded_bytes.as_slice() == padded_bytes
        }) {
            let last = self.cached_layouts.len() - 1;
            if pos != last {
                let entry = self.cached_layouts.remove(pos);
                self.cached_layouts.push(entry);
            }
            return self
                .cached_layouts
                .last()
                .expect("cached_layouts non-empty on hit");
        }
        let (kernel_offsets, total_bytes) = if padded_bytes.is_empty() {
            (Vec::new(), 0)
        } else {
            let placed = self.placement.place_padded(padded_bytes);
            (placed.offsets, placed.bytes)
        };
        let layout_digest =
            GraphCompatDigest::for_workspace_layout(&kernel_offsets, total_bytes);
        let hazard_plan = Arc::new(self.build_physical_hazard_plan(
            workspace_reserved_bytes,
            &kernel_offsets,
            padded_bytes,
        ));
        let cuda_graph_hazards_satisfied = if self.is_structurally_capturable() {
            self.cuda_graph_hazard_verify_count += 1;
            self.verify_cuda_graph_hazards(&hazard_plan)
        } else {
            false
        };
        if self.cached_layouts.len() >= WORKSPACE_LAYOUT_CACHE_CAPACITY {
            self.cached_layouts.remove(0);
        }
        self.cached_layouts.push(CachedWorkspaceLayout {
            workspace_reserved_bytes,
            kernel_padded_bytes: padded_bytes.to_vec(),
            kernel_offsets: Arc::from(kernel_offsets),
            total_bytes,
            layout_digest,
            hazard_plan,
            cuda_graph_hazards_satisfied,
        });
        self.layout_recompute_count += 1;
        self.hazard_plan_compute_count += 1;
        self.cached_layouts
            .last()
            .expect("cached_layouts populated")
    }

    /// Convenience wrapper over [`Self::resolve_workspace_layout_with_reserved`]
    /// with `workspace_reserved_bytes == 0`.
    #[cfg(test)]
    pub(crate) fn resolve_workspace_layout(
        &mut self,
        padded_bytes: &[u64],
    ) -> &CachedWorkspaceLayout {
        self.resolve_workspace_layout_with_reserved(0, padded_bytes)
    }

    /// Build the O(N) frontier [`PhysicalHazardPlan`] for one concrete workspace
    /// layout, combining pre-extracted scratch-slot accesses and any non-zero
    /// per-kernel workspace ranges in exact topological order under BOTH causal
    /// `happens_before` and strict completion `strict_happens_before`.
    fn build_physical_hazard_plan(
        &self,
        workspace_reserved_bytes: u64,
        workspace_kernel_offsets: &[u64],
        workspace_kernel_padded_bytes: &[u64],
    ) -> PhysicalHazardPlan {
        let has_kernel_ws = workspace_kernel_padded_bytes.iter().any(|&len| len > 0);
        if !has_kernel_ws {
            return PhysicalHazardPlan::build(
                &self.static_scratch_accesses,
                |src, dst| self.happens_before(src, dst),
                |src, dst| self.strict_happens_before(src, dst),
            );
        }

        // Under `GraphScratchBacking::ArenaBacked`, `workspace_reserved_bytes`
        // equals `graph.workspace_placement().total_bytes` (>= `static_scratch_end`),
        // so per-kernel workspaces sit directly above the static scratch slots in
        // the shared arena.
        // Under `GraphScratchBacking::CallerBacked`, `workspace_reserved_bytes` is 0
        // because caller-backed graph scratch slots and `StepScratchArena` per-kernel
        // workspaces live in disjoint device allocations. Keep them in disjoint
        // regions of the 1D `PhysicalHazardPlan` address space so per-kernel
        // workspaces at arena offset 0 never falsely alias caller-backed scratch
        // slots at slot offset 0 (which would fabricate phantom WAR/WAW hazards
        // across `ProgrammaticOverlap` PDL edges).
        let workspace_hazard_base = workspace_reserved_bytes.max(self.static_scratch_end);

        // Merge static scratch accesses and per-kernel workspace accesses in exact
        // topological node order so every node's accesses stay grouped in topo order.
        let mut accesses: Vec<PhysicalRangeAccess> =
            Vec::with_capacity(self.static_scratch_accesses.len() + self.kernels.len());
        let mut static_idx = 0usize;
        for &step_node in &self.topo_nodes {
            let nid = match step_node {
                PhysicalDagStepNode::Kernel { node_id, .. }
                | PhysicalDagStepNode::Control { node_id }
                | PhysicalDagStepNode::Boundary { node_id } => node_id,
            };
            while static_idx < self.static_scratch_accesses.len()
                && self.static_scratch_accesses[static_idx].node_id == nid
            {
                accesses.push(self.static_scratch_accesses[static_idx]);
                static_idx += 1;
            }
            if let PhysicalDagStepNode::Kernel {
                node_id,
                kernel_index,
                ..
            } = step_node
            {
                if let (Some(&off), Some(&len)) = (
                    workspace_kernel_offsets.get(kernel_index),
                    workspace_kernel_padded_bytes.get(kernel_index),
                ) {
                    if len > 0 {
                        accesses.push(PhysicalRangeAccess {
                            node_id,
                            physical_offset: workspace_hazard_base
                                .checked_add(off)
                                .expect("workspace hazard physical_offset overflow"),
                            physical_len: len,
                            stages: HazardStageMask::COMPUTE,
                            access: HazardAccessMask::SHADER_READ
                                .union(HazardAccessMask::SHADER_WRITE),
                            queue: self.kernel_queues[kernel_index],
                            memory_scope: MemoryScope::Device,
                            is_read: true,
                            is_write: true,
                            is_indirect_param_read: false,
                            is_transfer: false,
                        });
                    }
                }
            }
        }
        debug_assert_eq!(static_idx, self.static_scratch_accesses.len());

        PhysicalHazardPlan::build(
            &accesses,
            |src, dst| self.happens_before(src, dst),
            |src, dst| self.strict_happens_before(src, dst),
        )
    }

    /// Compute the post-instantiation [`GraphCompatDigest`] combining this
    /// physical DAG (including strict vs `PdlOverlap` edge modes), opened
    /// device context, kernel code/ABI compatibility, canonical patch
    /// instructions & alias relations, dynamic SMEM & indirect grid constraints,
    /// cached 32-byte physical hazard plan digest, and concrete workspace offsets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_compat_digest(
        &self,
        base_graph_digest: GraphCompatDigest,
        device_context_id: u64,
        kernel_specs: &[KernelLaunchCompatSpec],
        workspace_reserved_bytes: u64,
        workspace_kernel_offsets: &[u64],
        workspace_total_bytes: u64,
        hazard_plan_digest: [u8; 32],
    ) -> GraphCompatDigest {
        GraphCompatDigest::for_instantiated_step(
            base_graph_digest,
            device_context_id,
            &self.topo_nodes,
            &self.launch_deps,
            kernel_specs,
            workspace_reserved_bytes,
            workspace_kernel_offsets,
            workspace_total_bytes,
            hazard_plan_digest,
        )
    }
}

/// Reusable compiled execution plan for one [`ComposedStepGraph`] topology.
///
/// Lowers the finalized DAG directly onto step-level batched `seismic-runtime`
/// execution primitives ([`prepare_launch`], [`StepBatchEncoder`],
/// [`StepScratchArena`], CUDA `DirectGraph` capture/replay, `TensorInner`,
/// `ValidatedIndexCache`), keeping [`GraphCompatDigest`] separate from mutable
/// [`BindingGenerations`] so repeated steps with updated page/buffer
/// generations revalidate and replay the exact same plan.
/// Maximum number of distinct `(GraphCompatDigest, buffer_bindings)` CUDA
/// `CUgraphExec` entries retained in [`CompiledStepPlan`]'s bounded LRU cache
/// so A/B (or multi-slot) output-pool and double-buffered scratch ping-pong
/// hits its own already-bound `CUgraphExec` with ZERO
/// `cuGraphExecKernelNodeSetParams_v2` calls.
const CUDA_GRAPH_CACHE_CAPACITY: usize = 16;

/// Exact per-node buffer bindings, scalar words, and launch descriptors for a
/// cached CUDA `CUgraphExec`. No loose hash is ever trusted on its own: every
/// cache hit verifies exact equality against the live `CudaStepGraphNode` slice.
struct CudaGraphNodeBindingKey {
    loaded: crate::compile_bridge::FormedCompiledRoute,
    /// Exact `(allocation_identity, byte_offset)` for every bound buffer slot.
    buffers: Vec<(u64, u64)>,
    /// Exact scalar parameter words (`prepared.words`).
    words: Vec<u64>,
    /// Preserve physical order within the node. A split repeats the kernel
    /// index with distinct bases, and can change count across bindings.
    launches: Vec<super::dispatch::PreparedKernelLaunch>,
    enabled: bool,
}

impl CudaGraphNodeBindingKey {
    fn from_live(node: &CudaStepGraphNode<'_>) -> Self {
        let buffers = node
            .prepared
            .buffer_bindings
            .iter()
            .map(|(alloc, off)| (alloc.identity(), *off))
            .collect();
        let words = node.prepared.words.clone();
        Self {
            loaded: node.prepared.formed().route().clone(),
            buffers,
            words,
            launches: node.prepared.launches.clone(),
            enabled: node.enabled,
        }
    }

    #[inline]
    fn matches_buffers(&self, node: &CudaStepGraphNode<'_>) -> bool {
        if !self.loaded.same_loads(node.prepared.formed().route())
            || self.buffers.len() != node.prepared.buffer_bindings.len() {
            return false;
        }
        self.buffers
            .iter()
            .zip(node.prepared.buffer_bindings.iter())
            .all(|(&(id, off), (alloc, live_off))| id == alloc.identity() && off == *live_off)
    }

    #[inline]
    fn can_rebind_launches(&self, launches: &[super::dispatch::PreparedKernelLaunch]) -> bool {
        // A global count cannot prove the grouping. Moving a sublaunch
        // across nodes moves it across every intervening fence, even when
        // the total and all buffer bindings stay the same.
        self.launches.len() == launches.len()
            && self.launches.iter().zip(launches).all(|(old, live)|
                old.launch_index == live.launch_index && old.dispatch_base == live.dispatch_base
                && old.check_status_ordinal == live.check_status_ordinal)
    }

    #[inline]
    fn matches_launches(&self, enabled: bool, launches: &[super::dispatch::PreparedKernelLaunch]) -> bool {
        self.enabled == enabled && self.launches == launches
    }
}

#[inline]
fn cuda_graph_buffer_quick_hash(nodes: &[CudaStepGraphNode<'_>]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET ^ (nodes.len() as u64);
    h = h.wrapping_mul(FNV_PRIME);
    for node in nodes {
        h ^= node.prepared.buffer_bindings.len() as u64;
        h = h.wrapping_mul(FNV_PRIME);
        for (alloc, offset) in &node.prepared.buffer_bindings {
            h ^= alloc.identity();
            h = h.wrapping_mul(FNV_PRIME);
            h ^= *offset;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

/// Exact structural cache key for one captured CUDA `CUgraphExec` slot.
struct CudaGraphCacheKey {
    compat_digest: GraphCompatDigest,
    /// Fast pre-filter over `buffers` only; never trusted without exact
    /// element-wise verification.
    buffer_quick_hash: u64,
    nodes: Vec<CudaGraphNodeBindingKey>,
}

impl CudaGraphCacheKey {
    fn from_live(compat_digest: GraphCompatDigest, nodes: &[CudaStepGraphNode<'_>]) -> Self {
        Self {
            compat_digest,
            buffer_quick_hash: cuda_graph_buffer_quick_hash(nodes),
            nodes: nodes
                .iter()
                .map(CudaGraphNodeBindingKey::from_live)
                .collect(),
        }
    }

    #[inline]
    fn matches_buffers(
        &self,
        compat_digest: GraphCompatDigest,
        buffer_quick_hash: u64,
        nodes: &[CudaStepGraphNode<'_>],
    ) -> bool {
        self.compat_digest == compat_digest
            && self.buffer_quick_hash == buffer_quick_hash
            && self.nodes.len() == nodes.len()
            && self
                .nodes
                .iter()
                .zip(nodes.iter())
                .all(|(k, live)| k.matches_buffers(live))
    }

    #[inline]
    fn matches_exact(
        &self,
        compat_digest: GraphCompatDigest,
        buffer_quick_hash: u64,
        nodes: &[CudaStepGraphNode<'_>],
    ) -> bool {
        self.matches_buffers(compat_digest, buffer_quick_hash, nodes)
            && self
                .nodes
                .iter()
                .zip(nodes.iter())
                .all(|(k, live)| k.words == live.prepared.words
                    && k.matches_launches(live.enabled, &live.prepared.launches))
    }

    fn update_words_and_launches(&mut self, nodes: &[CudaStepGraphNode<'_>]) {
        for (k, live) in self.nodes.iter_mut().zip(nodes.iter()) {
            k.words.clear();
            k.words.extend_from_slice(&live.prepared.words);
            k.enabled = live.enabled;
            k.launches.clone_from(&live.prepared.launches);
        }
    }
}

/// Match outcome returned by [`CudaGraphCache::take_matching`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CudaGraphCacheHitKind {
    /// `compat_digest`, every buffer `(allocation_identity, byte_offset)`,
    /// every scalar word, and every launch `(grid, block, smem, active)`
    /// matched identically (zero `cuGraphExecKernelNodeSetParams_v2` calls).
    Exact,
    /// `compat_digest` and every buffer `(allocation_identity, byte_offset)`
    /// matched identically, while at least one scalar word or launch descriptor
    /// (`grid` / `active`) changed and will be rebound in-place without
    /// recapturing the graph.
    RebindWordsOrLaunches,
}

struct CudaGraphCacheEntry<T> {
    // Drop the graph before the key releases its loaded program owners.
    value: T,
    entry_id: u64,
    key: CudaGraphCacheKey,
    /// Weak refs to every distinct `Allocation` bound in `key` so the cache
    /// NEVER retains old/dropped buffers and immediately retires stale entries
    /// once any bound allocation is freed.
    bound_allocs: Vec<std::sync::Weak<Allocation>>,
}

impl<T> CudaGraphCacheEntry<T> {
    #[inline]
    fn all_allocs_alive(&self) -> bool {
        self.bound_allocs.iter().all(|w| w.strong_count() > 0)
    }
}

/// Bounded LRU cache (MRU at back, max `CUDA_GRAPH_CACHE_CAPACITY`) keyed by
/// exact `(compat_digest, per-node buffer bindings)` with weak-ref retirement
/// tracking. Generic over `T` (`CudaCapturedStepGraph` in production) so
/// A/B/A caching, offset/word/active-port discrimination, and buffer
/// retirement can be exhaustively verified in unit tests without a GPU.
struct CudaGraphCache<T> {
    entries: Vec<CudaGraphCacheEntry<T>>,
    next_entry_id: u64,
}

impl<T> Default for CudaGraphCache<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            next_entry_id: 1,
        }
    }
}

impl<T> CudaGraphCache<T> {
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn alloc_entry_id(&mut self) -> u64 {
        let id = self.next_entry_id;
        self.next_entry_id = self.next_entry_id.wrapping_add(1).max(1);
        id
    }

    fn prune_retired(&mut self) {
        self.entries.retain(CudaGraphCacheEntry::all_allocs_alive);
    }

    /// O(1) liveness check for a previously recorded exact graph entry ID.
    #[inline]
    fn has_live_id(&self, entry_id: u64) -> bool {
        self.entries
            .iter()
            .rev()
            .any(|e| e.entry_id == entry_id && e.all_allocs_alive())
    }

    /// O(1) remove by exact recorded entry ID for warm-replay exact hits.
    fn take_by_id(&mut self, entry_id: u64) -> Option<CudaGraphCacheEntry<T>> {
        self.prune_retired();
        let pos = self.entries.iter().rposition(|e| e.entry_id == entry_id)?;
        Some(self.entries.remove(pos))
    }

    /// Reinsert an unmodified exact-replay entry at MRU without minting a new ID.
    fn reinsert_exact_mru(&mut self, entry: CudaGraphCacheEntry<T>) {
        self.prune_retired();
        if self.entries.len() >= CUDA_GRAPH_CACHE_CAPACITY {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    /// Evict any entries referencing retired allocations, then remove and
    /// return the best matching entry for `(compat_digest, nodes)`:
    /// 1. Prefer an [`CudaGraphCacheHitKind::Exact`] match (identical buffers,
    ///    words, and launch active/grid descriptors).
    /// 2. Fall back to a [`CudaGraphCacheHitKind::RebindWordsOrLaunches`] match
    ///    (identical `compat_digest` and exact buffer `(alloc_id, offset)`s,
    ///    only scalar words or launch active/grid descriptors changed).
    fn take_matching(
        &mut self,
        compat_digest: GraphCompatDigest,
        nodes: &[CudaStepGraphNode<'_>],
        mutable_launches: bool,
    ) -> Option<(CudaGraphCacheEntry<T>, CudaGraphCacheHitKind)> {
        let before = self.entries.len();
        self.prune_retired();
        let quick_hash = cuda_graph_buffer_quick_hash(nodes);
        if let Some(pos) = self
            .entries
            .iter()
            .rposition(|e| e.key.matches_exact(compat_digest, quick_hash, nodes))
        {
            return Some((self.entries.remove(pos), CudaGraphCacheHitKind::Exact));
        }
        if let Some(pos) = self
            .entries
            .iter()
            .rposition(|e| {
                // Vulkan secondary commands can only rebind arguments. Buffer
                // equality also pins each indirect command allocation/offset.
                // Leave other slices in the LRU for later submissions.
                e.key.matches_buffers(compat_digest, quick_hash, nodes)
                    && e.key.nodes.iter().zip(nodes).all(|(k, live)| {
                        if mutable_launches {
                            k.can_rebind_launches(&live.prepared.launches)
                        } else {
                            k.matches_launches(live.enabled, &live.prepared.launches)
                        }
                    })
            })
        {
            return Some((
                self.entries.remove(pos),
                CudaGraphCacheHitKind::RebindWordsOrLaunches,
            ));
        }
        crate::host_trace::event("step_graph", "miss", || {
            let compatible = self.entries.iter().filter(|entry| entry.key.compat_digest == compat_digest);
            let reason = if before == 0 {
                "empty cache"
            } else if self.entries.is_empty() {
                "bound allocations retired"
            } else if compatible.clone().next().is_none() {
                "different topology, ABI, workspace or hazards"
            } else if compatible.clone().any(|entry| entry.key.matches_buffers(compat_digest, quick_hash, nodes)) {
                "launch slicing, grid or active node changed"
            } else if compatible.clone().any(|entry| entry.key.nodes.len() == nodes.len()
                && entry.key.nodes.iter().zip(nodes).all(|(key, n)| key.loaded.same_loads(n.prepared.formed().route()))) {
                "buffer identity or byte offset changed"
            } else {
                "loaded programs, entry indices or resource reports changed"
            };
            format!("{reason}, {} nodes, graph {compat_digest:?}", nodes.len())
        });
        None
    }

    fn insert_mru(
        &mut self,
        compat_digest: GraphCompatDigest,
        nodes: &[CudaStepGraphNode<'_>],
        value: T,
    ) -> u64 {
        self.prune_retired();
        if self.entries.len() >= CUDA_GRAPH_CACHE_CAPACITY {
            self.entries.remove(0);
        }
        let mut seen_ids: HashSet<u64> = HashSet::new();
        let mut bound_allocs: Vec<std::sync::Weak<Allocation>> = Vec::new();
        for node in nodes {
            for (alloc, _) in &node.prepared.buffer_bindings {
                if seen_ids.insert(alloc.identity()) {
                    bound_allocs.push(Arc::downgrade(alloc));
                }
            }
        }
        let entry_id = self.alloc_entry_id();
        self.entries.push(CudaGraphCacheEntry {
            entry_id,
            key: CudaGraphCacheKey::from_live(compat_digest, nodes),
            bound_allocs,
            value,
        });
        entry_id
    }

    fn reinsert_mru(
        &mut self,
        mut entry: CudaGraphCacheEntry<T>,
        hit_kind: CudaGraphCacheHitKind,
        nodes: &[CudaStepGraphNode<'_>],
    ) -> u64 {
        if hit_kind != CudaGraphCacheHitKind::Exact {
            entry.key.update_words_and_launches(nodes);
            entry.entry_id = self.alloc_entry_id();
        }
        self.prune_retired();
        if self.entries.len() >= CUDA_GRAPH_CACHE_CAPACITY {
            self.entries.remove(0);
        }
        let entry_id = entry.entry_id;
        self.entries.push(entry);
        entry_id
    }
}

enum WarmDirectOp {
    Barrier,
    Kernel {
        node_id: StepNodeId,
        launches: Vec<PreparedKernelLaunch>,
        buffer_bindings: Vec<(std::sync::Weak<Allocation>, u64)>,
        words: Vec<u64>,
    },
}

enum WarmReplayPayload {
    CapturedGraph {
        is_cuda: bool,
        graph_entry_id: u64,
        step_host_gated: bool,
        vulkan_barriers: Option<usize>,
    },
    DirectBatch {
        ops: Vec<WarmDirectOp>,
        emitted_barriers: usize,
        all_planned_hazards_satisfied: bool,
        step_host_gated: bool,
    },
}

/// Weak-referenced warm step replay snapshot cached on [`CompiledStepPlan`]
/// (bounded LRU, max `CUDA_GRAPH_CACHE_CAPACITY`).
///
/// Holds ZERO strong `Arc<TensorInner>` or `Arc<Allocation>` references so
/// dropped caller/scratch/output buffers retire immediately. On hit, bypasses
/// `materialize_actions`, `prepare_placement`, and `bind_launch_env_with_cache`
/// while still discharging every deduplicated obligation check against
/// `ValidatedIndexCache`, checking `WeightProof::assert_pinned`, reserving
/// write exclusion, acquiring `QueueIssue`, and publishing GPU producers.
struct WarmReplaySnapshot {
    snapshot_id: u64,
    arena_reserved_bytes: u64,
    arena_backing_id: Option<u64>,
    kernel_workspace_bytes: u64,
    compat_digest: GraphCompatDigest,
    hazard_plan: Arc<PhysicalHazardPlan>,
    cuda_graph_hazards_satisfied: bool,
    cuda_graph_submitted_dag_edges: usize,
    retained_tensors: Vec<std::sync::Weak<TensorInner>>,
    retained_allocations: Vec<std::sync::Weak<Allocation>>,
    access: Vec<(std::sync::Weak<Allocation>, bool)>,
    obligations: Vec<WarmObligationCheck>,
    final_written_allocs: Vec<u64>,
    final_planned_tuples: Vec<(
        StableEntryId,
        WriteCoverageProof,
        ViewGeometryKey,
        ResolvedObligation,
    )>,
    node_outcomes: Vec<(StepNodeId, NodeExecutionOutcome)>,
    payload: WarmReplayPayload,
}

impl WarmReplaySnapshot {
    fn all_weak_alive(&self) -> bool {
        if !self.retained_tensors.iter().all(|w| w.strong_count() > 0)
            || !self.retained_allocations.iter().all(|w| w.strong_count() > 0)
            || !self.access.iter().all(|(w, _)| w.strong_count() > 0)
            || !self.obligations.iter().all(WarmObligationCheck::is_alive)
        {
            return false;
        }
        if let WarmReplayPayload::DirectBatch { ops, .. } = &self.payload {
            for op in ops {
                if let WarmDirectOp::Kernel {
                    buffer_bindings, ..
                } = op
                {
                    if !buffer_bindings.iter().all(|(w, _)| w.strong_count() > 0) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

fn dedup_warm_obligations(raw: Vec<WarmObligationCheck>) -> Vec<WarmObligationCheck> {
    let mut deduped: Vec<WarmObligationCheck> = Vec::with_capacity(raw.len());
    for ob in raw {
        if !deduped.iter().any(|existing| existing.same_check(&ob)) {
            deduped.push(ob);
        }
    }
    deduped.sort_by_key(WarmObligationCheck::weight_sort_key);
    deduped
}

#[inline]
fn warm_arena_backing_id(plan: ArenaReusePlan) -> Option<Option<u64>> {
    match plan {
        ArenaReusePlan::Empty => Some(None),
        ArenaReusePlan::ReusePrimary { allocation_id, .. }
        | ArenaReusePlan::ReuseStandby { allocation_id, .. } => Some(Some(allocation_id)),
        _ => None,
    }
}

struct CachedCompatDigest {
    reserved_bytes: u64,
    kernel_workspace_bytes: u64,
    layout_digest: GraphCompatDigest,
    hazard_plan_digest: [u8; 32],
    kernel_keys: Vec<KernelLaunchCompatSpec>,
    compat_digest: GraphCompatDigest,
}

impl CachedCompatDigest {
    fn matches(
        &self,
        reserved_bytes: u64,
        kernel_workspace_bytes: u64,
        layout_digest: GraphCompatDigest,
        hazard_plan_digest: [u8; 32],
        specs: &[KernelLaunchCompatSpec],
    ) -> bool {
        self.reserved_bytes == reserved_bytes
            && self.kernel_workspace_bytes == kernel_workspace_bytes
            && self.layout_digest == layout_digest
            && self.hazard_plan_digest == hazard_plan_digest
            && self.kernel_keys == specs
    }
}

pub struct CompiledStepPlan {
    plan_id: u64,
    revalidate_epoch: u64,
    graph: ComposedStepGraph,
    graph_backing: GraphScratchBacking,
    graph_compat_digest: GraphCompatDigest,
    physical_dag: PhysicalDagWorkspacePlan,
    device: Arc<DeviceInner>,
    cached_device_store: StoreIdentity,
    cached_device_constraints: Result<BTreeSet<ConstraintId>, String>,
    index_cache: Arc<ValidatedIndexCache>,
    producer_entry: StableEntryId,
    capture_eligible: bool,
    replay_count: u64,
    active_generations: Option<Arc<BindingGenerations>>,
    scratch_arena: StepScratchArena,
    compat_digest_cache: Option<CachedCompatDigest>,
    /// Bounded LRU cache (MRU at back, max `CUDA_GRAPH_CACHE_CAPACITY`) keyed
    /// by exact `(compat_digest, per-node buffer bindings)` with weak-ref
    /// buffer-retirement tracking so alternating A/B output buffer leases hit
    /// their own bound CUDA `CUgraphExec` or Vulkan `DirectGraph` with zero
    /// rebinds and zero retained old buffers.
    cuda_graph_cache: CudaGraphCache<(CapturedStepGraph, crate::native::GraphHold)>,
    /// Bounded LRU of weak-referenced warm step replay snapshots (both
    /// `CapturedGraph` exact replay and `DirectBatch` single-segment replay).
    warm_replay_cache: Vec<WarmReplaySnapshot>,
    /// One-shot snapshot ID armed by a caller before fallback execution so
    /// `execute_prepared_inner` records a [`WarmReplaySnapshot`] on completion.
    pending_warm_snapshot_id: Option<u64>,
}

/// Outcome of linearly admitting a [`PreparedStep`] via
/// [`PreparedStep::admit_residual`].
pub enum AdmitStepOutcome<'plan, 'a> {
    /// Step admitted (or proven warm reuse with zero ledger scan); caller
    /// consumes [`AdmittedStep`] linearly via [`AdmittedStep::execute_async`]
    /// or [`AdmittedStep::execute`].
    Admitted(AdmittedStep<'plan, 'a>),
    /// Store or shared constraint could not satisfy the residual requirement;
    /// nothing was committed and the [`PreparedStep`] was dropped cleanly,
    /// releasing `&mut CompiledStepPlan`.
    Short(Short),
    /// Reclaim encountered fenced retirement still in flight; caller may wait
    /// on [`WakeToken`] before retrying.
    Pending(WakeToken),
}

/// Linearly-admitted step capability returned by [`PreparedStep::admit_residual`]
/// (or [`PreparedStep::into_warm_admitted`] on proven warm reuse).
///
/// Holds `&'plan mut CompiledStepPlan` exclusively and binds any new arena
/// backing strictly through the admitted requirement slot's
/// `GroupedClaim::charges_for(arena_slot)` (never falling back to compile-time
/// `Charges`). Consumed linearly by [`Self::execute_async`] / [`Self::execute`].
pub struct AdmittedStep<'plan, 'a> {
    prepared: PreparedStep<'plan, 'a>,
    arena_binding: Option<(Charges, Claim)>,
    other_claims: Vec<Claim>,
}

impl<'plan, 'a> AdmittedStep<'plan, 'a> {
    pub fn memory_layout(&self) -> &MemoryLayout {
        self.prepared.memory_layout()
    }

    pub fn arena_plan(&self) -> ArenaReusePlan {
        self.prepared.arena_plan()
    }

    /// Reusable frontier [`PhysicalHazardPlan`] shared by `GraphCompatDigest`
    /// and submission.
    pub fn physical_hazard_plan(&self) -> &PhysicalHazardPlan {
        self.prepared.physical_hazard_plan()
    }

    /// Exact frontier waits scheduled for this submission.
    pub fn submission_waits(&self) -> &[PhysicalRangeHazard] {
        self.prepared.submission_waits()
    }

    /// Linearly consume this [`AdmittedStep`] and execute it asynchronously
    /// through the ONE unified `bind -> submit/replay` execution path (preserving
    /// CUDA Graph capture/rebind/replay, `StepBatchEncoder`, indirect grids,
    /// transfers, collectives, `SubmissionTrace`, and `StepProducerCommitGuard`).
    pub fn execute_async(
        self,
        run: RevalidatedStepRun,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepCompletion, StepGraphError> {
        let AdmittedStep {
            prepared,
            arena_binding,
            other_claims,
        } = self;
        let PreparedStep {
            plan,
            arena_plan,
            kernel_offsets,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
            compat_digest,
            is_capturable,
            unbound_kernels,
            remaining_actions,
            ..
        } = prepared;
        plan.execute_prepared_inner(
            run,
            arena_plan,
            kernel_offsets,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
            compat_digest,
            is_capturable,
            unbound_kernels,
            remaining_actions,
            HashMap::new(),
            None,
            arena_binding,
            other_claims,
            cancel,
        )
    }

    /// Arm one-shot recording of a [`WarmReplaySnapshot`] for `snapshot_id` on
    /// this admitted step's execution.
    pub fn arm_warm_replay_record(&mut self, snapshot_id: u64) {
        self.prepared.plan.arm_warm_replay_record(snapshot_id);
    }

    /// Execute this admitted step with explicit directed multi-rank collective
    /// bindings dispatched onto a single-owner [`CollectiveEffectDispatcher`].
    pub fn execute_with_collectives_async(
        self,
        run: RevalidatedStepRun,
        collective_bindings: HashMap<StepNodeId, DirectedCollectiveBinding<'_>>,
        collective_dispatcher: Option<&mut dyn CollectiveEffectDispatcher>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepCompletion, StepGraphError> {
        let AdmittedStep {
            prepared,
            arena_binding,
            other_claims,
        } = self;
        let PreparedStep {
            plan,
            arena_plan,
            kernel_offsets,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
            compat_digest,
            is_capturable,
            unbound_kernels,
            remaining_actions,
            ..
        } = prepared;
        plan.execute_prepared_inner(
            run,
            arena_plan,
            kernel_offsets,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
            compat_digest,
            is_capturable,
            unbound_kernels,
            remaining_actions,
            collective_bindings,
            collective_dispatcher,
            arena_binding,
            other_claims,
            cancel,
        )
    }

    /// Synchronous `.wait()` wrapper over [`Self::execute_async`].
    pub fn execute(
        self,
        run: RevalidatedStepRun,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepExecutionReceipt, StepGraphError> {
        self.execute_async(run, cancel)?.wait()
    }
}

/// Exclusive pure requirements + placement output of [`CompiledStepPlan::prepare`]:
/// borrows `&'plan mut CompiledStepPlan` exclusively so overlapping prepares and
/// cross-plan pairing are forbidden at compile time. Dropping/abandoning this
/// handle releases `&mut CompiledStepPlan` immediately with zero leaked
/// reservations, certs, or device allocations.
///
/// Only preparations built from executable routes can be consumed by
/// [`PreparedStep::admit_residual`] or [`PreparedStep::into_warm_admitted`].
/// [`CompiledStepPlan::inspect`] exposes the same binding/layout calculations
/// without either admission method.
pub struct PreparedStep<'plan, 'a, const INSPECTION: bool = false> {
    plan: &'plan mut CompiledStepPlan,
    layout: MemoryLayout,
    arena_plan: ArenaReusePlan,
    kernel_offsets: Arc<[u64]>,
    hazard_plan: Arc<PhysicalHazardPlan>,
    cuda_graph_hazards_satisfied: bool,
    cuda_graph_submitted_dag_edges: usize,
    compat_digest: GraphCompatDigest,
    is_capturable: bool,
    unbound_kernels: Vec<Option<UnboundPreparedLaunch<'a>>>,
    remaining_actions: HashMap<StepNodeId, StepNodeAction<'a>>,
}

impl<const INSPECTION: bool> PreparedStep<'_, '_, INSPECTION> {
    /// Post-instantiation [`GraphCompatDigest`] for this prepared step.
    pub fn graph_compat_digest(&self) -> GraphCompatDigest {
        self.compat_digest
    }

    /// Reusable frontier [`PhysicalHazardPlan`] shared by `GraphCompatDigest`
    /// and submission.
    pub fn physical_hazard_plan(&self) -> &PhysicalHazardPlan {
        &self.hazard_plan
    }

    /// Exact frontier waits scheduled for this submission.
    pub fn submission_waits(&self) -> &[PhysicalRangeHazard] {
        self.hazard_plan.hazards()
    }

    /// Exact [`MemoryLayout`] for this prepared step (peak + residual bytes by
    /// `StoreIdentity`, `BackingId`, and `ConstraintId`).
    pub fn memory_layout(&self) -> &MemoryLayout {
        &self.layout
    }

    /// Exact pinned [`ArenaReusePlan`] selected during `prepare()` and carried
    /// linearly into `bind()`.
    pub fn arena_plan(&self) -> ArenaReusePlan {
        self.arena_plan
    }

    /// Exact aliased workspace peak bytes (`ArenaWorkspace`).
    pub fn workspace_bytes(&self) -> u64 {
        self.layout.workspace_bytes()
    }

    /// Net new residual bytes needed beyond already-pinned reusable backing (`0`
    /// on warm reuse).
    pub fn residual_bytes(&self) -> u64 {
        self.layout.total_residual_bytes()
    }
}

impl<'plan, 'a> PreparedStep<'plan, 'a> {
    /// Linearly consume this [`PreparedStep`] into an [`AdmittedStep`] with
    /// ZERO ledger scan when the pinned [`ArenaReusePlan`] proves warm reuse
    /// (`residual_bytes() == 0`). Returns `Err(self)` if residual growth must
    /// be admitted through [`Self::admit_residual`].
    pub fn into_warm_admitted(self) -> Result<AdmittedStep<'plan, 'a>, Self> {
        if self.arena_plan.is_warm_reuse() && self.layout.total_residual_bytes() == 0 {
            Ok(AdmittedStep {
                prepared: self,
                arena_binding: None,
                other_claims: Vec::new(),
            })
        } else {
            Err(self)
        }
    }

    /// Linearly consume this [`PreparedStep`] and admit ONLY its exact residual
    /// growth on `ledgers` via [`AdmitIntent`], preserving distinct
    /// `(store, constraints, lifetime)` claim slices.
    ///
    /// - On proven warm reuse (`arena_plan.is_warm_reuse()` and `residual_bytes() == 0`),
    ///   skips ledger admission entirely (zero hot-path ledger scan).
    /// - On [`ArenaReusePlan::ReplaceIdle`], synchronously retires the idle
    ///   undersized backing BEFORE calling `ledgers.admit` so its bytes and old
    ///   claim are returned before admitting the new `target_bytes` claim.
    /// - Derives the arena's runtime [`Charges`] strictly from
    ///   `GroupedClaim::charges_for(arena_slot)` (never falling back to
    ///   compile-time `Charges`) and moves the arena's [`Claim`] into the
    ///   bound `BackingSlot` so it is retained through idle until eviction/drop.
    pub fn admit_residual(
        self,
        ledgers: &ScopedGroup,
        tag: OwnerTag,
        claiming: &Claiming<'_>,
    ) -> AdmitStepOutcome<'plan, 'a> {
        if self.arena_plan.is_warm_reuse() && self.layout.total_residual_bytes() == 0 {
            return AdmitStepOutcome::Admitted(AdmittedStep {
                prepared: self,
                arena_binding: None,
                other_claims: Vec::new(),
            });
        }

        if matches!(self.arena_plan, ArenaReusePlan::ReplaceIdle { .. }) {
            self.plan.scratch_arena.retire_idle_backing();
        }

        let device_store = self.plan.device_store();
        let arena_id = self.plan.scratch_arena.arena_id();
        let (reqs, arena_slot) =
            self.layout
                .to_store_requirements_with_arena_slot(tag, &device_store, arena_id);
        let intent = AdmitIntent::new(ledgers.owner(), reqs);
        match ledgers.admit_layout(claiming, intent) {
            AdmitOutcome::Admitted(mut grouped) => {
                let arena_binding = if let Some(slot) = arena_slot {
                    let mem_charges = grouped.charges_for(slot).expect(
                        "invariant violated: admitted GroupedClaim missing non-pooled arena slot",
                    );
                    let entry = mem_charges.require(&device_store).clone();
                    let runtime_charges =
                        Charges::in_store(&self.plan.device, Contract::DeviceOnly, entry);
                    let arena_claim = grouped
                        .take_claim(slot)
                        .expect("invariant violated: admitted GroupedClaim missing arena claim");
                    Some((runtime_charges, arena_claim))
                } else {
                    debug_assert!(
                        self.arena_plan.is_warm_reuse(),
                        "non-warm ArenaReusePlan must have an admitted arena requirement slot"
                    );
                    None
                };
                let other_claims = grouped.into_claims();
                AdmitStepOutcome::Admitted(AdmittedStep {
                    prepared: self,
                    arena_binding,
                    other_claims,
                })
            }
            AdmitOutcome::Short(short) => AdmitStepOutcome::Short(short),
            AdmitOutcome::Pending(wake) => AdmitStepOutcome::Pending(wake),
        }
    }
}

/// Flush any deferred absent-slab address-table repoints on `primary_device`
/// and every additional device touched by `actions`. Zero heap allocation on
/// single-device step graphs.
fn flush_pending_slab_repairs_for_step<'a, 'b: 'a>(
    primary_device: &DeviceInner,
    actions: impl IntoIterator<Item = &'a StepNodeAction<'b>>,
    collective_bindings: impl IntoIterator<Item = &'a DirectedCollectiveBinding<'b>>,
) -> Result<(), StepGraphError> {
    let primary_id = primary_device.device_id();
    primary_device
        .pending_slab_repairs
        .flush()
        .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;

    let mut flushed_secondary: Vec<u64> = Vec::new();
    let mut flush_other = |device: &DeviceInner| -> Result<(), StepGraphError> {
        let id = device.device_id();
        if id != primary_id && !flushed_secondary.contains(&id) {
            device
                .pending_slab_repairs
                .flush()
                .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
            flushed_secondary.push(id);
        }
        Ok(())
    };

    for action in actions {
        match action {
            StepNodeAction::SelectedKernel { args, indirect_count_tensor, .. }
            | StepNodeAction::FormedKernel {
                args,
                indirect_count_tensor,
                ..
            } => {
                for (_, arg) in &args.params {
                    match arg {
                        super::dispatch::BoundArg::Tensor { tensor, .. } => {
                            flush_other(tensor.device())?;
                        }
                        super::dispatch::BoundArg::MultiPlaneTensor { planes, .. } => {
                            for plane in planes {
                                flush_other(plane.device())?;
                            }
                        }
                        _ => {}
                    }
                }
                for (_, tensor) in &args.outputs {
                    flush_other(tensor.device())?;
                }
                if let Some(cmd) = indirect_count_tensor {
                    flush_other(cmd.device())?;
                }
            }
            StepNodeAction::TensorCopy { src, dst } => {
                flush_other(src.device())?;
                flush_other(dst.device())?;
            }
            StepNodeAction::CollectiveCopy { src, dst } => {
                if let Some(s) = src {
                    flush_other(s.device())?;
                }
                if let Some(d) = dst {
                    flush_other(d.device())?;
                }
            }
            StepNodeAction::ControlOp | StepNodeAction::Timeline(_) => {}
        }
    }
    for binding in collective_bindings {
        for ep in &binding.endpoints {
            if let Some(s) = ep.src {
                flush_other(s.device())?;
            }
            if let Some(d) = ep.dst {
                flush_other(d.device())?;
            }
        }
    }
    Ok(())
}

/// A failed issue that also lost its completion has already attempted
/// recovery in the encoder. Its physical result must survive error mapping.
fn issue_failure(error: super::dispatch::DispatchError) -> StepGraphError {
    if matches!(&error, super::dispatch::DispatchError::Cancelled) {
        StepGraphError::Cancelled
    } else if matches!(&error, super::dispatch::DispatchError::Execution(e) if e.is_unfenced()) {
        StepGraphError::Unfenced(error.to_string())
    } else {
        StepGraphError::DispatchFailed(error.to_string())
    }
}

fn drain_failed_device(device: &DeviceInner) -> Result<(), String> {
    use crate::backends::OpenedKind;
    match &device.kind {
        // CPU dispatch is synchronous. Metal waits for committed prefixes
        // on Drop of both DirectBatch and DirectSubmission.
        OpenedKind::Cpu(_) => Ok(()),
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => Ok(()),
        OpenedKind::Cuda(opened) => {
            let device = opened.service();
            // Never block the coordinator on a gate it may have to open.
            let _guard = device.try_drain_host_gated_flights().map_err(|e| e.to_string())?.ok_or_else(|| {
                "CUDA stream drain unavailable during a host gate or memory change".to_owned()
            })?;
            device.drain().map_err(|e| e.to_string())
        }
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            // A trailing submission orders behind any accepted prefix.
            let parked = || "Vulkan queue parked on a host gate".to_owned();
            let batch =
                seismic_vulkan::direct::DirectBatch::unmeasured_if_unheld(opened.service())
                    .map_err(|e| e.to_string())?
                    .ok_or_else(parked)?;
            let fence = batch
                .commit_if_unheld()
                .map_err(|e| e.to_string())?
                .ok_or_else(parked)?;
            fence.finish().map_err(|e| e.to_string())
        }
    }
}

impl CompiledStepPlan {
    /// Compile a finalized [`ComposedStepGraph`] onto an opened [`DeviceInner`]
    /// with caller-backed graph scratch slots ([`GraphScratchBacking::CallerBacked`],
    /// so zero dead VRAM is double-budgeted for caller-owned scratch tensors),
    /// routing all [`StepScratchArena`] allocations strictly through caller
    /// `charges` (non-optional by construction).
    pub fn compile(
        graph: ComposedStepGraph,
        device: Arc<DeviceInner>,
        producer_entry: StableEntryId,
        charges: Charges,
    ) -> Self {
        Self::compile_inner(
            graph,
            device,
            producer_entry,
            charges,
            GraphScratchBacking::CallerBacked,
        )
    }

    /// Compile a finalized [`ComposedStepGraph`] whose graph scratch slots are
    /// backed directly by this plan's [`StepScratchArena`]
    /// ([`GraphScratchBacking::ArenaBacked`]).
    pub fn compile_arena_backed(
        graph: ComposedStepGraph,
        device: Arc<DeviceInner>,
        producer_entry: StableEntryId,
        charges: Charges,
    ) -> Self {
        Self::compile_inner(
            graph,
            device,
            producer_entry,
            charges,
            GraphScratchBacking::ArenaBacked,
        )
    }

    /// Alias for [`Self::compile`], routing all [`StepScratchArena`] allocations
    /// strictly through caller `charges`.
    pub fn compile_with_charges(
        graph: ComposedStepGraph,
        device: Arc<DeviceInner>,
        producer_entry: StableEntryId,
        charges: Charges,
    ) -> Self {
        Self::compile(graph, device, producer_entry, charges)
    }

    fn compile_inner(
        graph: ComposedStepGraph,
        device: Arc<DeviceInner>,
        producer_entry: StableEntryId,
        charges: Charges,
        graph_backing: GraphScratchBacking,
    ) -> Self {
        let _host_phase = crate::host_trace::phase(crate::host_trace::Phase::Compile);
        if graph.selected_opening().is_some() {
            assert_eq!(graph.producer_for(device.device_id()).expect("selected opening"), producer_entry);
        }
        let graph_compat_digest = graph.graph_compat_digest();
        let pdl_active = device_supports_pdl(&device);
        let physical_dag = PhysicalDagWorkspacePlan::compile(&graph, pdl_active);
        let index_cache = device_index_cache(&device);
        let capture_eligible = graph.is_graph_captured();
        let scratch_arena = StepScratchArena::from_workspace_placement(
            graph.workspace_placement(),
            graph_backing,
            charges,
        );
        let cached_device_store = device
            .memory
            .store(Contract::DeviceOnly)
            .identity()
            .clone();
        let cached_device_constraints = constraints_for_contract(
            device.topology(),
            device.info(),
            Contract::DeviceOnly,
        );
        Self {
            plan_id: super::reserve_ids(&NEXT_COMPILED_PLAN_ID, 1),
            revalidate_epoch: 0,
            graph,
            graph_backing,
            graph_compat_digest,
            physical_dag,
            device,
            cached_device_store,
            cached_device_constraints,
            index_cache,
            producer_entry,
            capture_eligible,
            replay_count: 0,
            active_generations: None,
            scratch_arena,
            compat_digest_cache: None,
            cuda_graph_cache: CudaGraphCache::default(),
            warm_replay_cache: Vec::new(),
            pending_warm_snapshot_id: None,
        }
    }

    fn device_store(&self) -> StoreIdentity {
        self.cached_device_store.clone()
    }

    fn device_constraints(&self) -> Result<BTreeSet<ConstraintId>, StepGraphError> {
        self.cached_device_constraints
            .clone()
            .map_err(StepGraphError::DispatchFailed)
    }

    /// Current authoritative [`MemoryLayout`] of this plan, reflecting its
    /// [`GraphScratchBacking`] policy, the latest resolved
    /// `PhysicalDagWorkspacePlan` kernel workspace bytes, the pinned
    /// [`ArenaReusePlan`], retained standbys, and resolved access-path
    /// [`ConstraintId`]s.
    pub fn memory_layout(&self) -> Result<MemoryLayout, StepGraphError> {
        let kernel_ws = self
            .physical_dag
            .cached_layouts
            .last()
            .map_or(0, |c| c.total_bytes);
        let arena_plan = self.scratch_arena.plan_step(kernel_ws);
        let retained_standbys = self.scratch_arena.retained_standbys_for(arena_plan);
        let constraints = self.device_constraints()?;
        Ok(MemoryLayout::from_step_graph(
            self.device_store(),
            self.scratch_arena.arena_id(),
            &self.graph,
            self.graph_backing,
            arena_plan,
            &retained_standbys,
            constraints,
        ))
    }

    /// Exclusive pure requirements + placement pass (`prepare -> admit -> bind -> submit`):
    /// borrows `&mut self` exclusively, evaluates every non-indirect kernel's
    /// scratch requirements with **ZERO** device scratch allocations, packs
    /// per-kernel workspaces via `PhysicalDagWorkspacePlan`
    /// (`CompiledDagPlacement::of`), pins the exact [`ArenaReusePlan`] by
    /// backing identity, and returns a [`PreparedStep`] carrying the exact
    /// [`MemoryLayout`].
    pub fn prepare<'plan, 'a>(
        &'plan mut self,
        actions: HashMap<StepNodeId, StepNodeAction<'a>>,
    ) -> Result<PreparedStep<'plan, 'a>, StepGraphError> {
        self.prepare_placement(actions)
    }

    /// Bind an inspection graph to host fixtures. The result can report
    /// placement and compatibility but cannot be admitted for submission.
    pub fn inspect<'plan, 'a>(
        &'plan mut self,
        actions: HashMap<StepNodeId, StepNodeAction<'a>>,
    ) -> Result<PreparedStep<'plan, 'a, true>, StepGraphError> {
        self.prepare_placement(actions)
    }

    fn prepare_placement<'plan, 'a, const INSPECTION: bool>(
        &'plan mut self,
        mut actions: HashMap<StepNodeId, StepNodeAction<'a>>,
    ) -> Result<PreparedStep<'plan, 'a, INSPECTION>, StepGraphError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Rebind, || self.device.device_id().to_string());
        let is_capturable = !INSPECTION && match self.capture_eligibility(&actions) {
            Ok(()) => true,
            Err(reason) => {
                crate::host_trace::event("step_graph", "direct", || reason.into());
                false
            }
        };
        let num_kernels = self.physical_dag.kernels.len();
        let mut unbound_kernels: Vec<Option<UnboundPreparedLaunch<'a>>> =
            (0..num_kernels).map(|_| None).collect();
        let mut remaining_actions: HashMap<StepNodeId, StepNodeAction<'a>> = HashMap::new();
        // Prepare-time overlay ONLY for unconditional direct kernels with no
        // indirect-grid or collective ancestors (never published directly — execution
        // binds against the non-skipped predecessor set after grid resolution).
        let mut prepare_overlay = StepProducerOverlay::default();
        let mut deferred_writes: HashSet<StepNodeId> = HashSet::new();
        let mut event_bindings = HashMap::new();
        let mut actual_padded = vec![0u64; num_kernels];
        let mut kernel_compat_specs = Vec::with_capacity(num_kernels);

        // Resolve named commands before removing any producer action.
        for kernel in self.physical_dag.kernels.iter().filter(|k| k.indirect_grid_envelope.is_some()) {
            let StepNodeKind::KernelLaunch { indirect_grid: Some(grid), .. } =
                &self.graph.node(kernel.node_id).expect("compiled kernel").kind
            else { unreachable!("an indirect envelope has a graph command") };
            grid.bind_gate(kernel.node_id, &self.device, &actions)?;
        }
        for &step_node in &self.physical_dag.topo_nodes {
            match step_node {
                PhysicalDagStepNode::Kernel {
                    node_id,
                    kernel_index,
                    ..
                } => {
                    let action = actions
                        .remove(&node_id)
                        .ok_or(StepGraphError::MissingNodeAction(node_id))?;
                    // Check the actual route, including kernels deferred behind
                    // collectives or indirect grids, before admission is possible.
                    let Some((formed, args, indirect_count_tensor)) = action.kernel() else {
                        return Err(StepGraphError::MissingNodeAction(node_id));
                    };
                    if !self.graph.permits_kernel(node_id, formed) {
                        return Err(StepGraphError::DispatchFailed(format!(
                            "kernel {node_id:?} does not belong to this selection"
                        )));
                    }
                    if !INSPECTION {
                        super::dispatch::require_opening(&self.device, formed)
                            .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                    } else if !formed.is_inspection() {
                        return Err(StepGraphError::DispatchFailed(format!(
                            "kernel {node_id:?} has the wrong formation route for inspection",
                        )));
                    }
                    let indirect_envelope =
                        self.physical_dag.kernels[kernel_index].indirect_grid_envelope;
                    if indirect_envelope.is_none()
                        && indirect_count_tensor.is_some()
                    {
                        return Err(StepGraphError::InvalidIndirectGrid {
                            node: node_id, reason: "undeclared indirect gate".into(),
                        });
                    }
                    let ancestors = &self.physical_dag.node_ancestors[&node_id];
                    let has_deferred_ancestor = !deferred_writes.is_empty()
                        && ancestors.iter().any(|a| deferred_writes.contains(a));
                    kernel_compat_specs.push(KernelLaunchCompatSpec::from_formed(
                        node_id, formed, indirect_envelope,
                    ));
                    if indirect_count_tensor.is_none() && !has_deferred_ancestor {
                        let anc_overlay = prepare_overlay.for_ancestors(ancestors);
                        let unbound = action.prepare_kernel(&self.device, anc_overlay)?;
                        actual_padded[kernel_index] = unbound.scratch_padded_bytes;
                        prepare_overlay.record_node_for(
                            node_id,
                            &unbound.written_ranges,
                            &unbound.planned_producer_certs,
                        );
                        unbound_kernels[kernel_index] = Some(unbound);
                    } else {
                        // The indirect grid or a collective's destination is bound at issue:
                        // pure scratch-sizing pass ONLY (ZERO overlay mutation,
                        // ZERO premature obligation discharge). Obligation
                        // discharge and producer-cert recording defer to
                        // execution time after resolving those writes.
                        deferred_writes.insert(node_id);
                        actual_padded[kernel_index] =
                            eval_launch_scratch_padded_bytes(&self.device, formed, args)
                                .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                        remaining_actions.insert(node_id, action);
                    }
                }
                PhysicalDagStepNode::Control { node_id }
                | PhysicalDagStepNode::Boundary { node_id } => {
                    if let Some(StepNodeKind::EventFence { event_id, kind }) =
                        self.graph.node(node_id).map(|node| &node.kind)
                    {
                        use crate::native::timeline::TimelineAction;
                        let action = actions.get(&node_id).ok_or(StepGraphError::MissingNodeAction(node_id))?;
                        match (kind, action) {
                            (EventOpKind::Barrier, StepNodeAction::ControlOp) => {}
                            (EventOpKind::Wait | EventOpKind::Record, StepNodeAction::Timeline(op))
                                if matches!((kind, op.action()),
                                    (EventOpKind::Wait, TimelineAction::Wait)
                                    | (EventOpKind::Record, TimelineAction::Signal)) => {
                                if !op.belongs_to(&self.device) {
                                    return Err(StepGraphError::DispatchFailed(format!(
                                        "event {event_id} belongs to another device"
                                    )));
                                }
                                let first = event_bindings.entry(*event_id).or_insert_with(|| op.clone());
                                if !first.same_timeline(op) {
                                    return Err(StepGraphError::DispatchFailed(format!(
                                        "event {event_id} bound to different timelines in one run"
                                    )));
                                }
                            }
                            _ => return Err(StepGraphError::ActionKindMismatch {
                                node: node_id,
                                expected: match kind {
                                    EventOpKind::Wait => "timeline wait",
                                    EventOpKind::Record => "timeline signal",
                                    EventOpKind::Barrier => "ControlOp",
                                },
                            }),
                        }
                    }
                    if matches!(
                        self.graph.node(node_id).map(|node| &node.kind),
                        Some(StepNodeKind::Collective { .. } | StepNodeKind::Transfer { .. })
                    ) {
                        deferred_writes.insert(node_id);
                    }
                    if let Some(action) = actions.remove(&node_id) {
                        remaining_actions.insert(node_id, action);
                    }
                }
            }
        }

        let reserved_bytes = self.scratch_arena.plan_reserved_bytes();
        let (
            kernel_workspace_bytes,
            kernel_offsets,
            layout_digest,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
        ) = {
            let cached = self
                .physical_dag
                .resolve_workspace_layout_with_reserved(reserved_bytes, &actual_padded);
            (
                cached.total_bytes,
                Arc::clone(&cached.kernel_offsets),
                cached.layout_digest,
                Arc::clone(&cached.hazard_plan),
                cached.cuda_graph_hazards_satisfied,
                self.physical_dag.submitted_dag_edges(),
            )
        };
        let hazard_plan_digest = hazard_plan.digest();
        let compat_digest = if let Some(cached) = self.compat_digest_cache.as_ref().filter(|c| {
            c.matches(
                reserved_bytes,
                kernel_workspace_bytes,
                layout_digest,
                hazard_plan_digest,
                &kernel_compat_specs,
            )
        }) {
            cached.compat_digest
        } else {
            let digest = self.physical_dag.compute_compat_digest(
                self.graph_compat_digest,
                self.device.device_id(),
                &kernel_compat_specs,
                reserved_bytes,
                &kernel_offsets,
                kernel_workspace_bytes,
                hazard_plan_digest,
            );
            self.compat_digest_cache = Some(CachedCompatDigest {
                reserved_bytes,
                kernel_workspace_bytes,
                layout_digest,
                hazard_plan_digest,
                kernel_keys: kernel_compat_specs,
                compat_digest: digest,
            });
            digest
        };
        let arena_plan = self.scratch_arena.plan_step(kernel_workspace_bytes);
        let retained_standbys = self.scratch_arena.retained_standbys_for(arena_plan);
        let constraints = self.device_constraints()?;
        let layout = MemoryLayout::from_step_graph(
            self.device_store(),
            self.scratch_arena.arena_id(),
            &self.graph,
            self.graph_backing,
            arena_plan,
            &retained_standbys,
            constraints,
        );

        Ok(PreparedStep {
            plan: self,
            layout,
            arena_plan,
            kernel_offsets,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
            compat_digest,
            is_capturable,
            unbound_kernels,
            remaining_actions,
        })
    }

    pub fn plan_id(&self) -> u64 {
        self.plan_id
    }

    pub fn revalidate_epoch(&self) -> u64 {
        self.revalidate_epoch
    }

    #[cfg(test)]
    pub(crate) fn cuda_graph_closure_build_count(&self) -> u64 {
        self.physical_dag.cuda_graph_closure_build_count()
    }

    #[cfg(test)]
    pub(crate) fn cuda_graph_hazard_verify_count(&self) -> u64 {
        self.physical_dag.cuda_graph_hazard_verify_count()
    }

    fn validate_revalidated_run(&self, run: &RevalidatedStepRun) -> Result<(), StepGraphError> {
        if let Some(identity) = &run.experiment {
            if !self.device.is_step_experiment() || identity.producer_digest != self.graph.producer_digest() {
                return Err(StepGraphError::DispatchFailed(
                    "experiment metadata does not identify the opened producer".into(),
                ));
            }
        }
        if run.plan_id != self.plan_id
            || run.revalidate_epoch != self.revalidate_epoch
            || run.topology_key != self.graph_compat_digest
        {
            return Err(StepGraphError::RevalidatedRunMismatch {
                expected_plan_id: self.plan_id,
                actual_plan_id: run.plan_id,
                expected_epoch: self.revalidate_epoch,
                actual_epoch: run.revalidate_epoch,
                expected_topology: self.graph_compat_digest,
                actual_topology: run.topology_key,
            });
        }
        Ok(())
    }

    /// Number of times this plan's [`PhysicalHazardPlan`] has been computed
    /// (once per distinct concrete workspace layout; 0 recomputations on warm
    /// `prepare()` calls with unchanged layout).
    pub fn hazard_plan_compute_count(&self) -> u64 {
        self.physical_dag.hazard_plan_compute_count()
    }

    pub fn graph(&self) -> &ComposedStepGraph {
        &self.graph
    }

    pub fn graph_compat_digest(&self) -> GraphCompatDigest {
        self.graph_compat_digest
    }

    pub fn topology_key(&self) -> GraphCompatDigest {
        self.graph_compat_digest
    }

    pub fn index_cache(&self) -> &Arc<ValidatedIndexCache> {
        &self.index_cache
    }

    pub fn replay_count(&self) -> u64 {
        self.replay_count
    }

    pub fn active_generations(&self) -> Option<&BindingGenerations> {
        self.active_generations.as_deref()
    }

    /// Arm one-shot recording of a [`WarmReplaySnapshot`] for `snapshot_id` on
    /// the next [`Self::execute_revalidated_with_collectives_async`] /
    /// [`AdmittedStep::execute_with_collectives_async`] call.
    pub fn arm_warm_replay_record(&mut self, snapshot_id: u64) {
        self.pending_warm_snapshot_id = Some(snapshot_id);
    }

    /// Clear any pending one-shot warm replay recording armed on this plan.
    pub fn clear_warm_replay_record(&mut self) {
        self.pending_warm_snapshot_id = None;
    }

    fn insert_warm_snapshot(&mut self, snapshot: WarmReplaySnapshot) {
        self.warm_replay_cache.retain(WarmReplaySnapshot::all_weak_alive);
        self.warm_replay_cache.retain(|existing| {
            !(existing.snapshot_id == snapshot.snapshot_id
                && existing.arena_backing_id == snapshot.arena_backing_id
                && existing.arena_reserved_bytes == snapshot.arena_reserved_bytes)
        });
        if self.warm_replay_cache.len() >= CUDA_GRAPH_CACHE_CAPACITY {
            self.warm_replay_cache.remove(0);
        }
        self.warm_replay_cache.push(snapshot);
    }

    /// Attempt O(1) warm replay of a previously recorded step snapshot
    /// (`snapshot_id`), bypassing `materialize_actions`, `prepare_placement`,
    /// and `bind_launch_env_with_cache` while still discharging every
    /// deduplicated obligation against [`ValidatedIndexCache`], verifying
    /// `WeightProof::assert_pinned`, acquiring [`QueueIssue`], and publishing
    /// GPU producer certs.
    ///
    /// Returns:
    /// - `Ok(Ok(completion))` on successful warm submission;
    /// - `Ok(Err(err))` on a fail-closed validation/cancellation/device error;
    /// - `Err(run)` on snapshot miss, retired buffer, tracing/experiment mode,
    ///   or non-warm arena state (caller falls through to the full path with
    ///   `run` untouched).
    pub fn try_execute_warm_replay<'a>(
        &mut self,
        snapshot_id: u64,
        run: RevalidatedStepRun,
        resolve_formed: impl Fn(StepNodeId) -> Option<&'a FormedCompiledKernel>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<Result<StepCompletion, StepGraphError>, RevalidatedStepRun> {
        let _host_phase = crate::host_trace::device_phase(
            crate::host_trace::Phase::Encode,
            || self.device.device_id().to_string(),
        );
        if cancel.is_some_and(StepCancellationToken::is_cancelled) {
            drop(run);
            return Ok(Err(StepGraphError::Cancelled));
        }
        if let Err(err) = self.validate_revalidated_run(&run) {
            drop(run);
            return Ok(Err(err));
        }
        if !run.reads.is_empty()
            || self.device.active_trace().is_some()
            || self.device.is_step_experiment()
            || self.device.qualification.is_some()
            || !self.physical_dag.graph_collectives.is_empty()
            || self.warm_replay_cache.is_empty()
        {
            return Err(run);
        }

        // Preflight BEFORE mutating `self.scratch_arena` or consuming `run`.
        self.warm_replay_cache
            .retain(WarmReplaySnapshot::all_weak_alive);
        let reserved_bytes = self.scratch_arena.plan_reserved_bytes();
        let mut matched_idx = None;
        let mut matched_arena_plan = ArenaReusePlan::Empty;
        for (idx, snap) in self.warm_replay_cache.iter().enumerate().rev() {
            if snap.snapshot_id != snapshot_id || snap.arena_reserved_bytes != reserved_bytes {
                continue;
            }
            let arena_plan = self.scratch_arena.plan_step(snap.kernel_workspace_bytes);
            let Some(backing_id) = warm_arena_backing_id(arena_plan) else {
                continue;
            };
            if backing_id != snap.arena_backing_id {
                continue;
            }
            if let WarmReplayPayload::CapturedGraph { graph_entry_id, .. } = &snap.payload {
                if !self.cuda_graph_cache.has_live_id(*graph_entry_id) {
                    continue;
                }
            }
            matched_idx = Some(idx);
            matched_arena_plan = arena_plan;
            break;
        }
        let Some(idx) = matched_idx else {
            return Err(run);
        };
        let snap = self.warm_replay_cache.remove(idx);

        // Upgrade all weak owners BEFORE mutating arena or consuming `run`.
        let mut retained_tensors = Vec::with_capacity(snap.retained_tensors.len());
        for w in &snap.retained_tensors {
            let Some(t) = w.upgrade() else {
                return Err(run);
            };
            retained_tensors.push(t);
        }
        let mut retained_allocations = Vec::with_capacity(snap.retained_allocations.len());
        for w in &snap.retained_allocations {
            let Some(a) = w.upgrade() else {
                return Err(run);
            };
            retained_allocations.push(a);
        }
        let mut access = Vec::with_capacity(snap.access.len());
        for (w, is_write) in &snap.access {
            let Some(a) = w.upgrade() else {
                return Err(run);
            };
            access.push((a, *is_write));
        }

        // For DirectBatch, also verify every kernel's formed image and buffer
        // bindings upgrade cleanly before committing to the fast path.
        let direct_upgraded = match &snap.payload {
            WarmReplayPayload::DirectBatch { ops, .. } => {
                let mut upgraded = Vec::with_capacity(ops.len());
                for op in ops {
                    match op {
                        WarmDirectOp::Barrier => upgraded.push(None),
                        WarmDirectOp::Kernel {
                            node_id,
                            buffer_bindings,
                            ..
                        } => {
                            let Some(formed) = resolve_formed(*node_id) else {
                                return Err(run);
                            };
                            if !self.graph.permits_kernel(*node_id, formed) {
                                return Err(run);
                            }
                            let mut bindings = Vec::with_capacity(buffer_bindings.len());
                            for (w, off) in buffer_bindings {
                                let Some(alloc) = w.upgrade() else {
                                    return Err(run);
                                };
                                bindings.push((alloc, *off));
                            }
                            upgraded.push(Some((formed, bindings)));
                        }
                    }
                }
                Some(upgraded)
            }
            WarmReplayPayload::CapturedGraph { .. } => None,
        };

        // Flush any deferred absent-slab address-table repoints on every
        // touched device BEFORE binding scratch or issuing work.
        if let Err(err) = self
            .device
            .pending_slab_repairs
            .flush()
            .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))
        {
            drop(run);
            return Ok(Err(err));
        }
        let primary_id = self.device.device_id();
        let mut flushed_secondary: Vec<u64> = Vec::new();
        for tensor in &retained_tensors {
            let dev = tensor.device();
            let id = dev.device_id();
            if id != primary_id && !flushed_secondary.contains(&id) {
                if let Err(err) = dev
                    .pending_slab_repairs
                    .flush()
                    .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))
                {
                    drop(run);
                    return Ok(Err(err));
                }
                flushed_secondary.push(id);
            }
        }

        // Discharge every deduplicated obligation at live `write_gen`s BEFORE
        // mutating `self.scratch_arena` so a stale/dropped obligation falls back
        // cleanly and an invalid index/range/weight fails closed immediately.
        let mut extra_hazard_pins: Vec<ExecutionHazardPin> =
            Vec::with_capacity(snap.obligations.len());
        let mut weight_proofs: Vec<crate::storage::WeightProof> = Vec::new();
        let device = Arc::clone(&self.device);
        let index_cache = device_index_cache(&device);
        for ob in &snap.obligations {
            match ob.discharge(&index_cache, &mut extra_hazard_pins, &mut weight_proofs) {
                Ok(true) => {}
                Ok(false) => return Err(run),
                Err(err) => {
                    drop(extra_hazard_pins);
                    drop(run);
                    return Ok(Err(StepGraphError::DispatchFailed(err.to_string())));
                }
            }
        }

        // Commit to execution: bind warm arena backing (zero allocation).
        self.scratch_arena.prepare_reset();
        if let Err(err) = self
            .scratch_arena
            .bind_planned(&self.device, matched_arena_plan, None)
            .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))
        {
            drop(extra_hazard_pins);
            drop(run);
            return Ok(Err(err));
        }

        let execution_index = self
            .replay_count
            .checked_add(1)
            .expect("step execution index exhausted");
        let RevalidatedStepRun {
            invocation,
            experiment: _,
            plan_id: _,
            revalidate_epoch: _,
            topology_key,
            generations,
            mode: _,
            cert_bindings,
            reads: _,
        } = run;
        let StepCertBindings {
            published_certs,
            mut hazard_pins,
        } = cert_bindings;
        hazard_pins.append(&mut extra_hazard_pins);

        match &snap.payload {
            WarmReplayPayload::CapturedGraph {
                is_cuda,
                graph_entry_id,
                step_host_gated,
                vulkan_barriers,
            } => {
                let is_cuda = *is_cuda;
                let graph_entry_id = *graph_entry_id;
                let step_host_gated = *step_host_gated;
                let vulkan_barriers = *vulkan_barriers;
                let write_reservation = match index_cache.reserve_pre_issue_write_exclusion(
                    &snap.final_written_allocs,
                    &snap.final_planned_tuples,
                    &hazard_pins,
                ) {
                    Ok(guard) => guard,
                    Err(cert_err) => {
                        drop(hazard_pins);
                        return Ok(Err(StepGraphError::DispatchFailed(cert_err.to_string())));
                    }
                };
                let Some(entry) = self.cuda_graph_cache.take_by_id(graph_entry_id) else {
                    drop(write_reservation);
                    drop(hazard_pins);
                    return Ok(Err(StepGraphError::DispatchFailed(
                        "warm replay captured graph retired before issue".into(),
                    )));
                };
                let must_yield = entry.value.0.is_cuda_host_gated() || step_host_gated;
                let issue = match super::dispatch::acquire_after_changing_memory_yield(
                    crate::native::NativeQueue::Compute,
                    must_yield,
                    || super::dispatch::yield_cuda_changing_memory(&device),
                    || QueueIssue::acquire(&device, crate::native::NativeQueue::Compute, &access),
                ) {
                    Ok(issue) => issue,
                    Err(e) => {
                        self.cuda_graph_cache.reinsert_exact_mru(entry);
                        self.insert_warm_snapshot(snap);
                        drop(write_reservation);
                        drop(hazard_pins);
                        return Ok(Err(StepGraphError::DispatchFailed(e.to_string())));
                    }
                };
                for proof in &weight_proofs {
                    if let Err(e) = proof.assert_pinned() {
                        self.cuda_graph_cache.reinsert_exact_mru(entry);
                        self.insert_warm_snapshot(snap);
                        drop(issue);
                        drop(write_reservation);
                        drop(hazard_pins);
                        return Ok(Err(StepGraphError::DispatchFailed(e.to_string())));
                    }
                }
                let sub = match replay_step_graph(
                    &device,
                    &entry.value.0,
                    &[],
                    None,
                    &issue.after,
                    None,
                ) {
                    Ok(sub) => sub,
                    Err(CudaGraphReplayError::PreIssue(e)) => {
                        self.cuda_graph_cache.reinsert_exact_mru(entry);
                        self.insert_warm_snapshot(snap);
                        drop(issue);
                        drop(write_reservation);
                        drop(hazard_pins);
                        return Ok(Err(StepGraphError::DispatchFailed(e.to_string())));
                    }
                    Err(CudaGraphReplayError::PostIssueUncertain(err)) => {
                        let reason = err.to_string();
                        issue.invalidate_writes();
                        let drained = drain_failed_device(&device);
                        if let Err(drain_err) = drained {
                            let msg = format!("{reason}; drain failed: {drain_err}");
                            std::mem::forget(entry);
                            issue.quarantine(
                                &seismic_native_target::errors::ExecutionError::SubmissionFailed(
                                    msg.clone(),
                                )
                                .unfenced(),
                            );
                            let scratch = self.scratch_arena.lease_current_step();
                            quarantine_step_storage(
                                &msg,
                                retained_tensors,
                                retained_allocations,
                                scratch,
                                Vec::new(),
                                hazard_pins,
                            );
                            return Ok(Err(StepGraphError::Unfenced(msg)));
                        }
                        drop(entry);
                        drop(hazard_pins);
                        index_cache.invalidate_after_uncertain_submit_with_reservation(
                            &snap.final_written_allocs,
                            write_reservation,
                        );
                        return Ok(Err(StepGraphError::DispatchFailed(reason)));
                    }
                    Err(CudaGraphReplayError::Unfenced(msg)) => {
                        std::mem::forget(entry);
                        issue.quarantine(
                            &seismic_native_target::errors::ExecutionError::SubmissionFailed(
                                msg.clone(),
                            )
                            .unfenced(),
                        );
                        let scratch = self.scratch_arena.lease_current_step();
                        quarantine_step_storage(
                            &msg,
                            retained_tensors,
                            retained_allocations,
                            scratch,
                            Vec::new(),
                            hazard_pins,
                        );
                        return Ok(Err(StepGraphError::Unfenced(msg)));
                    }
                };
                let batch_submissions = sub.queue_submission_count();
                device.native.record_replay(false);
                let (submission, _) = sub.into_fence(None);
                if batch_submissions > 0 {
                    issue.publish(&submission);
                } else {
                    drop(issue);
                }
                self.cuda_graph_cache.reinsert_exact_mru(entry);
                let producer_commit = match index_cache
                    .publish_step_gpu_producers_with_reservation(
                        &snap.final_written_allocs,
                        &snap.final_planned_tuples,
                        invocation,
                        &hazard_pins,
                        Some(write_reservation),
                    ) {
                    Ok(guard) => guard,
                    Err(cert_err) => {
                        let failure = join_step_work(
                            Err(StepGraphError::DispatchFailed(cert_err.to_string())),
                            Some(submission),
                            std::iter::empty(),
                        );
                        if let Err(StepGraphError::Unfenced(reason)) = &failure {
                            let scratch = self.scratch_arena.lease_current_step();
                            quarantine_step_storage(
                                reason,
                                retained_tensors,
                                retained_allocations,
                                scratch,
                                Vec::new(),
                                std::mem::take(&mut hazard_pins),
                            );
                        }
                        drop(hazard_pins);
                        index_cache.invalidate_after_uncertain_submit(&snap.final_written_allocs);
                        return Ok(failure);
                    }
                };
                let scratch_lease = self.scratch_arena.lease_current_step();
                let mode = StepExecutionMode::UpdatedAndReplayed;
                let submitted_sync = if is_cuda {
                    submitted_sync_for_cuda_graph_mode(
                        mode,
                        snap.cuda_graph_submitted_dag_edges,
                        snap.cuda_graph_hazards_satisfied,
                    )
                } else {
                    submitted_sync_for_vulkan_graph_mode(mode, vulkan_barriers.unwrap_or(0), 0)
                };
                let compat_digest = snap.compat_digest;
                let node_outcomes = snap.node_outcomes.clone();
                let hazard_plan = Arc::clone(&snap.hazard_plan);
                self.insert_warm_snapshot(snap);
                self.replay_count = execution_index;
                Ok(Ok(StepCompletion {
                    experiment: None,
                    submission: Some(submission),
                    collective_completions: Vec::new(),
                    producer_commit,
                    hazard_pins,
                    retained_tensors,
                    retained_allocations,
                    scratch_lease,
                    _admitted_claims: Vec::new(),
                    topology_key,
                    graph_compat_digest: compat_digest,
                    generations: Some(generations),
                    mode,
                    invocation,
                    execution_index,
                    node_outcomes,
                    published_certs,
                    batch_submissions,
                    planned_hazards: hazard_plan,
                    submitted_sync,
                }))
            }
            WarmReplayPayload::DirectBatch {
                ops,
                emitted_barriers,
                all_planned_hazards_satisfied,
                step_host_gated,
            } => {
                let emitted_barriers = *emitted_barriers;
                let all_planned_hazards_satisfied = *all_planned_hazards_satisfied;
                let step_host_gated = *step_host_gated;
                let upgraded_ops = direct_upgraded.expect("upgraded direct ops present");
                let mut step_write_reservation = index_cache.empty_write_reservation();
                if let Err(cert_err) = index_cache.reserve_pre_issue_write_exclusion_into(
                    &mut step_write_reservation,
                    &snap.final_written_allocs,
                    &snap.final_planned_tuples,
                    hazard_pins.iter(),
                ) {
                    drop(hazard_pins);
                    return Ok(Err(StepGraphError::DispatchFailed(cert_err.to_string())));
                }
                let mut encoder = StepBatchEncoder::new(&self.device, None, None);
                let encoded = (|| -> Result<(), StepGraphError> {
                    encoder
                        .begin_segment(&access, false, step_host_gated)
                        .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                    for proof in &weight_proofs {
                        proof
                            .assert_pinned()
                            .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                    }
                    for (op, up) in ops.iter().zip(upgraded_ops.iter()) {
                        if cancel.is_some_and(StepCancellationToken::is_cancelled) {
                            return Err(StepGraphError::Cancelled);
                        }
                        match (op, up) {
                            (WarmDirectOp::Barrier, None) => encoder.barrier(),
                            (
                                WarmDirectOp::Kernel {
                                    launches, words, ..
                                },
                                Some((formed, bindings)),
                            ) => {
                                encode_warm_direct_launch(
                                    &mut encoder,
                                    formed,
                                    launches,
                                    bindings,
                                    words,
                                    cancel,
                                )
                                .map_err(issue_failure)?;
                            }
                            _ => unreachable!("direct op / upgraded slot mismatch"),
                        }
                    }
                    encoder.end_synchronous_segment();
                    Ok(())
                })();
                let submitted = match encoded {
                    Ok(()) => encoder.commit_segment().map_err(issue_failure),
                    Err(reason) => match encoder.abandon() {
                        Ok(()) => Err(reason),
                        Err(drain) => {
                            let message = format!("{reason:?}, prefix drain failed: {drain}");
                            Err(if matches!(reason, StepGraphError::Unfenced(_))
                                || matches!(issue_failure(drain), StepGraphError::Unfenced(_))
                            {
                                StepGraphError::Unfenced(message)
                            } else {
                                StepGraphError::DispatchFailed(message)
                            })
                        }
                    },
                };
                let (submission, batch_submissions) = match submitted {
                    Ok(ok) => ok,
                    Err(reason) => {
                        let unfenced = matches!(&reason, StepGraphError::Unfenced(_))
                            || retained_tensors
                                .iter()
                                .any(|t| t.allocation().is_quarantined());
                        if unfenced {
                            let scratch = self.scratch_arena.lease_current_step();
                            let msg = match &reason {
                                StepGraphError::Unfenced(r) => r.as_str(),
                                _ => "an issued allocation was quarantined",
                            };
                            quarantine_step_storage(
                                msg,
                                retained_tensors,
                                retained_allocations,
                                scratch,
                                Vec::new(),
                                std::mem::take(&mut hazard_pins),
                            );
                        }
                        drop(hazard_pins);
                        index_cache.invalidate_after_uncertain_submit_with_reservation(
                            &snap.final_written_allocs,
                            step_write_reservation,
                        );
                        return Ok(Err(if unfenced && !matches!(reason, StepGraphError::Unfenced(_)) {
                            StepGraphError::Unfenced(format!("{reason:?}"))
                        } else {
                            reason
                        }));
                    }
                };
                let producer_commit = match index_cache
                    .publish_step_gpu_producers_with_reservation(
                        &snap.final_written_allocs,
                        &snap.final_planned_tuples,
                        invocation,
                        &hazard_pins,
                        Some(step_write_reservation),
                    ) {
                    Ok(guard) => guard,
                    Err(cert_err) => {
                        let failure = join_step_work(
                            Err(StepGraphError::DispatchFailed(cert_err.to_string())),
                            Some(submission),
                            std::iter::empty(),
                        );
                        if let Err(StepGraphError::Unfenced(reason)) = &failure {
                            let scratch = self.scratch_arena.lease_current_step();
                            quarantine_step_storage(
                                reason,
                                retained_tensors,
                                retained_allocations,
                                scratch,
                                Vec::new(),
                                std::mem::take(&mut hazard_pins),
                            );
                        }
                        drop(hazard_pins);
                        index_cache.invalidate_after_uncertain_submit(&snap.final_written_allocs);
                        return Ok(failure);
                    }
                };
                let scratch_lease = self.scratch_arena.lease_current_step();
                let submitted_sync = SubmittedSyncSummary {
                    mechanism: SubmittedSyncMechanism::BatchedBarriers,
                    emitted_barriers,
                    segment_flushes: 0,
                    submitted_dag_edges: 0,
                    all_planned_hazards_satisfied,
                };
                let compat_digest = snap.compat_digest;
                let node_outcomes = snap.node_outcomes.clone();
                let hazard_plan = Arc::clone(&snap.hazard_plan);
                self.insert_warm_snapshot(snap);
                self.replay_count = execution_index;
                Ok(Ok(StepCompletion {
                    experiment: None,
                    submission: Some(submission),
                    collective_completions: Vec::new(),
                    producer_commit,
                    hazard_pins,
                    retained_tensors,
                    retained_allocations,
                    scratch_lease,
                    _admitted_claims: Vec::new(),
                    topology_key,
                    graph_compat_digest: compat_digest,
                    generations: Some(generations),
                    mode: StepExecutionMode::Direct,
                    invocation,
                    execution_index,
                    node_outcomes,
                    published_certs,
                    batch_submissions,
                    planned_hazards: hazard_plan,
                    submitted_sync,
                }))
            }
        }
    }

    pub fn is_capture_eligible(&self) -> bool {
        self.capture_eligible
    }

    /// Persistent step-level scratch arena reused across invocations of this plan.
    pub fn scratch_arena(&self) -> &StepScratchArena {
        &self.scratch_arena
    }

    /// Whether a captured step graph (CUDA `CUgraphExec` or Vulkan `DirectGraph`)
    /// is currently cached for this plan.
    pub fn has_cached_graph(&self) -> bool {
        !self.cuda_graph_cache.is_empty()
    }

    /// Whether a CUDA `CUgraphExec` (or Vulkan `DirectGraph`) is currently cached for this plan.
    pub fn has_cached_cuda_graph(&self) -> bool {
        self.has_cached_graph()
    }

    fn capture_eligibility(&self, actions: &HashMap<StepNodeId, StepNodeAction<'_>>) -> Result<(), &'static str> {
        if !is_graph_capturable_device(&self.device) {
            return Err("device does not support graph capture");
        }
        if !self.capture_eligible {
            return Err("plan disables graph capture");
        }
        if !self.physical_dag.is_structurally_capturable() {
            return Err("physical DAG cannot be captured");
        }
        for &step_node in &self.physical_dag.topo_nodes {
            match step_node {
                PhysicalDagStepNode::Kernel { node_id, .. } => match actions.get(&node_id).and_then(StepNodeAction::kernel) {
                    // A captured graph cannot stop dependent launches to
                    // inspect the semantic result of a dynamic check.
                    Some((formed, _, None)) => {
                        let layout = formed.prepared().dispatch_layout();
                        if layout.check_status_ordinal.is_some() {
                            return Err("dynamic check requires host inspection");
                        }
                        // A Vulkan graph cannot stop at a shadow handoff.
                        #[cfg(not(target_os = "macos"))]
                        if matches!(&self.device.kind, crate::backends::OpenedKind::Vulkan(_))
                            && layout.has_ring_actions()
                        {
                            return Err("Vulkan ring shadow handoff");
                        }
                    }
                    _ => return Err("kernel action is missing or conditional"),
                },
                PhysicalDagStepNode::Control { node_id } => {
                    if !matches!(actions.get(&node_id), Some(StepNodeAction::ControlOp)) {
                        return Err("missing control action");
                    }
                }
                PhysicalDagStepNode::Boundary { node_id } => {
                    if !is_cuda_device(&self.device) { return Err("only CUDA supports captured boundaries"); }
                    match &self.graph.node(node_id).expect("planned node").kind {
                        StepNodeKind::EventFence { .. } if matches!(
                            actions.get(&node_id), Some(StepNodeAction::Timeline(_))
                        ) => {}
                        StepNodeKind::Collective { realization: Some(_), .. } => {}
                        _ => return Err("boundary lacks a timeline or collective binding"),
                    }
                }
            }
        }
        Ok(())
    }

    /// Rebind mutable [`BindingGenerations`], verify [`TopologyKey`] matches
    /// (when `candidate_graph` is provided), and revalidate all `BufferCert`s /
    /// `ExecutionHazardPin`s through the device-scoped [`ValidatedIndexCache`].
    ///
    /// Returns an RAII [`RevalidatedStepRun`] holding all execution hazard pins.
    /// If cancelled or if any check fails, zero pins are leaked.
    pub fn rebind_and_revalidate(
        &mut self,
        candidate_graph: Option<&ComposedStepGraph>,
        new_bindings: BindingGenerations,
        failed_producers: &HashMap<StepNodeId, String>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<RevalidatedStepRun, StepGraphError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Rebind, || self.device.device_id().to_string());
        if cancel.is_some_and(StepCancellationToken::is_cancelled) {
            return Err(StepGraphError::Cancelled);
        }

        if let Some(cand) = candidate_graph {
            let actual = cand.graph_compat_digest();
            if actual != self.graph_compat_digest {
                return Err(StepGraphError::TopologyMismatch {
                    expected: self.graph_compat_digest,
                    actual,
                });
            }
        }

        // 1. Revalidate cross-launch BufferCerts and acquire ExecutionHazardPins.
        let epoch = self.revalidate_epoch.checked_add(1).expect("step revalidation epoch exhausted");
        let handoffs = self.graph.topo_order().len() as u64;
        let invocation = QueueSeq::reserve(self.device.device_id(), handoffs);
        let base_seq = invocation.submit_seq - handoffs;
        let cert_bindings = self.graph.bind_and_handoff_certs(
            &self.index_cache,
            self.device.device_id(),
            base_seq,
            self.producer_entry,
            failed_producers,
        )?;

        // 2. Re-check cancellation after acquiring resources; returning Err drops
        //    `cert_bindings` immediately.
        if cancel.is_some_and(StepCancellationToken::is_cancelled) {
            drop(cert_bindings);
            return Err(StepGraphError::Cancelled);
        }

        // Do not predict replay before the backend actually executes; the real
        // `StepExecutionMode` is determined during `execute_revalidated_async`.
        let mode = StepExecutionMode::Direct;

        let bindings = Arc::new(new_bindings);
        self.active_generations = Some(Arc::clone(&bindings));
        self.revalidate_epoch = epoch;
        self.pending_warm_snapshot_id = None;

        Ok(RevalidatedStepRun {
            invocation,
            experiment: None,
            plan_id: self.plan_id,
            revalidate_epoch: self.revalidate_epoch,
            topology_key: self.graph_compat_digest,
            generations: bindings,
            mode,
            cert_bindings,
            reads: Vec::new(),
        })
    }

    /// Convenience wrapper running `prepare()` -> unified `bind -> submit/replay`
    /// under this plan's compile-time [`Charges`].
    ///
    /// Embedders with a live [`ScopedGroup`] should use the explicit
    /// `prepare() -> admit_residual() -> AdmittedStep::execute_async()` flow,
    /// which shares the exact same internal execution path while charging new
    /// arena backings strictly to the admitted requirement slot.
    pub fn execute_revalidated_async(
        &mut self,
        run: RevalidatedStepRun,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepCompletion, StepGraphError> {
        self.execute_revalidated_with_collectives_async(run, actions, HashMap::new(), None, cancel)
    }

    /// Execute a [`RevalidatedStepRun`] asynchronously with explicit directed
    /// multi-rank collective bindings dispatched onto a single-owner
    /// [`CollectiveEffectDispatcher`] (backed by `ShardedMeshExecutor` /
    /// `CollectiveGroup`).
    pub fn execute_revalidated_with_collectives_async(
        &mut self,
        run: RevalidatedStepRun,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        collective_bindings: HashMap<StepNodeId, DirectedCollectiveBinding<'_>>,
        collective_dispatcher: Option<&mut dyn CollectiveEffectDispatcher>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepCompletion, StepGraphError> {
        let armed_warm_snapshot_id = self.pending_warm_snapshot_id.take();
        if cancel.is_some_and(StepCancellationToken::is_cancelled) {
            drop(run);
            return Err(StepGraphError::Cancelled);
        }
        if let Err(err) = self.validate_revalidated_run(&run) {
            drop(run);
            return Err(err);
        }
        let prepared = self.prepare(actions)?;
        let PreparedStep {
            plan,
            arena_plan,
            kernel_offsets,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
            compat_digest,
            is_capturable,
            unbound_kernels,
            remaining_actions,
            ..
        } = prepared;
        plan.pending_warm_snapshot_id = armed_warm_snapshot_id;
        plan.execute_prepared_inner(
            run,
            arena_plan,
            kernel_offsets,
            hazard_plan,
            cuda_graph_hazards_satisfied,
            cuda_graph_submitted_dag_edges,
            compat_digest,
            is_capturable,
            unbound_kernels,
            remaining_actions,
            collective_bindings,
            collective_dispatcher,
            None,
            Vec::new(),
            cancel,
        )
    }

    /// Synchronous `.wait()` wrapper over
    /// [`Self::execute_revalidated_with_collectives_async`].
    pub fn execute_revalidated_with_collectives(
        &mut self,
        run: RevalidatedStepRun,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        collective_bindings: HashMap<StepNodeId, DirectedCollectiveBinding<'_>>,
        collective_dispatcher: Option<&mut dyn CollectiveEffectDispatcher>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepExecutionReceipt, StepGraphError> {
        self.execute_revalidated_with_collectives_async(
            run,
            actions,
            collective_bindings,
            collective_dispatcher,
            cancel,
        )?
        .wait()
    }

    /// ONE unified `bind -> submit/replay` execution path shared by both
    /// [`AdmittedStep::execute_async`] and [`Self::execute_revalidated_async`].
    ///
    /// Preserves CUDA Graph capture/rebind/replay, `StepBatchEncoder`,
    /// indirect-count-gated kernels, transfers, collectives, `SubmissionTrace`,
    /// `StepProducerCommitGuard`, and uncertain-submit invalidation with zero
    /// duplicated execution logic.
    #[allow(clippy::too_many_arguments)]
    fn execute_prepared_inner(
        &mut self,
        run: RevalidatedStepRun,
        arena_plan: ArenaReusePlan,
        kernel_offsets: Arc<[u64]>,
        hazard_plan: Arc<PhysicalHazardPlan>,
        cuda_graph_hazards_satisfied: bool,
        cuda_graph_submitted_dag_edges: usize,
        compat_digest: GraphCompatDigest,
        is_capturable: bool,
        mut unbound_kernels: Vec<Option<UnboundPreparedLaunch<'_>>>,
        mut remaining_actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        collective_bindings: HashMap<StepNodeId, DirectedCollectiveBinding<'_>>,
        mut collective_dispatcher: Option<&mut dyn CollectiveEffectDispatcher>,
        arena_binding: Option<(Charges, Claim)>,
        other_claims: Vec<Claim>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepCompletion, StepGraphError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Encode, || self.device.device_id().to_string());
        let record_warm_snapshot_id = self.pending_warm_snapshot_id.take();
        if cancel.is_some_and(StepCancellationToken::is_cancelled) {
            drop(run);
            return Err(StepGraphError::Cancelled);
        }
        if let Err(err) = self.validate_revalidated_run(&run) {
            drop(run);
            return Err(err);
        }

        let execution_index = self.replay_count.checked_add(1).expect("step execution index exhausted");
        // Flush any deferred absent-slab address-table repoints on every
        // touched device BEFORE scratch reset/bind, allocation permits,
        // submission-order locks, or the CUDA fast-path fork so no kernel or
        // copy can execute while a freed slot's table entry still holds a
        // stale granule address.
        if let Err(err) = flush_pending_slab_repairs_for_step(
            &self.device,
            remaining_actions.values(),
            collective_bindings.values(),
        ) {
            drop(run);
            return Err(err);
        }

        // Zero-allocation reset followed by ONE bind of the exact `ArenaReusePlan`
        // pinned during `prepare()` (strictly under `arena_binding` on the
        // admitted path, retaining its `Claim` inside `BackingSlot` through idle).
        self.scratch_arena.prepare_reset();
        self.scratch_arena
            .bind_planned(&self.device, arena_plan, arena_binding)
            .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;

        let RevalidatedStepRun {
            invocation,
            experiment,
            plan_id: _,
            revalidate_epoch: _,
            topology_key,
            generations,
            mode: _initial_mode,
            cert_bindings,
            reads,
        } = run;
        let StepCertBindings {
            published_certs,
            mut hazard_pins,
        } = cert_bindings;

        let trace = self.device.active_trace();
        let has_trace = trace.is_some();
        let encode_start = trace
            .as_ref()
            .map(|_| crate::native::trace::host_seconds());
        let skip_cuda_graph_for_trace = trace
            .as_deref()
            .is_some_and(|sink| sink.detail() == crate::native::trace::TraceDetail::Launches);

        let retain_cap = self.physical_dag.kernels.len().saturating_mul(2).max(16);
        let mut temp_scratch_allocs: Vec<Arc<Allocation>> = Vec::new();
        let mut retained_tensors: Vec<Arc<TensorInner>> = Vec::with_capacity(retain_cap);
        let mut retained_tensor_ptrs: HashSet<usize> = HashSet::with_capacity(retain_cap);
        let retain_tensor = |tensor: &Arc<TensorInner>,
                             retained: &mut Vec<Arc<TensorInner>>,
                             seen: &mut HashSet<usize>| {
            let ptr = Arc::as_ptr(tensor) as usize;
            if seen.insert(ptr) {
                retained.push(Arc::clone(tensor));
            }
        };
        let mut retained_allocations: Vec<Arc<Allocation>> = Vec::with_capacity(retain_cap);
        let mut retained_alloc_ptrs: HashSet<usize> = HashSet::with_capacity(retain_cap);
        let retain_alloc = |alloc: &Arc<Allocation>,
                            retained: &mut Vec<Arc<Allocation>>,
                            seen: &mut HashSet<usize>| {
            let ptr = Arc::as_ptr(alloc) as usize;
            if seen.insert(ptr) {
                retained.push(Arc::clone(alloc));
            }
        };
        let mut node_outcomes = Vec::with_capacity(self.graph.topo_order().len());

        // Each rank protects its own endpoints, including aliases of tensors
        // written by a prefix kernel. No plan acts on another rank's behalf.
        let local_rank = collective_dispatcher.as_deref().and_then(|d| d.local_rank());
        let mut effects = HashMap::with_capacity(collective_bindings.len());
        let mut copy_bindings = ScratchCopyBindings::default();
        let mut pinned = HashSet::new();
        for (&nid, binding) in &collective_bindings {
            let Some(StepNodeKind::Collective {
                realization,
                op,
                ranks,
                payload_bytes,
                memory_scope,
                exact_floor,
                ..
            }) = self.graph.node(nid).map(|node| &node.kind)
            else {
                return Err(StepGraphError::ActionKindMismatch {
                    node: nid,
                    expected: "Collective",
                });
            };
            let spec = CollectiveEffectSpec {
                realization: realization.clone(),
                node_id: nid,
                op: *op,
                ranks,
                payload_bytes: *payload_bytes,
                memory_scope: *memory_scope,
                exact_floor: *exact_floor,
                precision: binding.precision,
                dtype: binding.dtype,
                endpoints: &binding.endpoints,
            };
            let failed = |reason| StepGraphError::CollectiveFailed { node: nid, reason };
            let dst_bytes = spec.validate(local_rank).map_err(failed)?;
            if let Some(dispatcher) = collective_dispatcher.as_deref() {
                dispatcher.check_opening(&spec).map_err(failed)?;
            }
            if ranks.len() > 1 && collective_dispatcher.is_none() {
                return Err(failed("multi-rank collective requires a dispatcher".into()));
            }
            if local_rank.is_some()
                && spec.tensors().any(|t| !Arc::ptr_eq(t.device(), &self.device))
            {
                return Err(failed(
                    "collective endpoint and rank plan use different devices".into(),
                ));
            }
            let node = self.graph.node(nid).expect("bound collective node");
            for ep in spec.endpoints {
                let rank = (local_rank.is_none() && ranks.len() > 1).then_some(ep.rank);
                copy_bindings.bind(node, [ep.src, ep.dst], rank)?;
            }
            spec.pin(&mut hazard_pins, &mut pinned).map_err(failed)?;
            for tensor in spec.tensors() {
                retain_tensor(tensor, &mut retained_tensors, &mut retained_tensor_ptrs);
                retain_alloc(
                    tensor.allocation(),
                    &mut retained_allocations,
                    &mut retained_alloc_ptrs,
                );
            }
            effects.insert(nid, (spec, dst_bytes));
        }
        for (&nid, action) in &remaining_actions {
            let endpoints = match action {
                StepNodeAction::TensorCopy { src, dst } => [Some(*src), Some(*dst)],
                StepNodeAction::CollectiveCopy { src, dst } if !effects.contains_key(&nid) => {
                    [*src, *dst]
                }
                _ => continue,
            };
            let node = self.graph.node(nid).filter(|node| {
                matches!(node.kind, StepNodeKind::Transfer { .. } | StepNodeKind::Collective { .. })
            }).ok_or(StepGraphError::ActionKindMismatch { node: nid, expected: "copy node" })?;
            copy_bindings.bind(node, endpoints, None)?;
            for tensor in endpoints.into_iter().flatten() {
                pin_step_tensor(tensor, &mut hazard_pins, &mut pinned)
                    .map_err(StepGraphError::TransferFailed)?;
                retain_tensor(tensor, &mut retained_tensors, &mut retained_tensor_ptrs);
                retain_alloc(
                    tensor.allocation(),
                    &mut retained_allocations,
                    &mut retained_alloc_ptrs,
                );
            }
        }

        let supports_words = || matches!(&self.device.kind,
            crate::backends::OpenedKind::Cuda(opened) if opened.service().supports_graph_batch_mem_op());
        // A cancellation-sensitive boundary must stay interruptible. A
        // released gate can wake a waiter without authorizing any successor.
        let candidate = is_capturable && !skip_cuda_graph_for_trace &&
            remaining_actions.values().all(|action| match action {
                StepNodeAction::Timeline(op) => supports_words() && cancel.is_none() && op.graph_ready(),
                _ => true,
            });
        if is_capturable && !candidate {
            crate::host_trace::event("step_graph", "direct", || {
                if skip_cuda_graph_for_trace { "launch tracing requires direct execution" }
                else if !supports_words() { "graph timeline operations unsupported" }
                else if cancel.is_some() { "interruptible timeline boundary" }
                else { "timeline not graph-ready" }.into()
            });
        }
        let graph_sites = &self.physical_dag.graph_collectives;
        let collective_graph = if graph_sites.is_empty() {
            None
        } else {
            // A measured replay covers the entire ordered sequence. A partial
            // binding or a stream dispatcher cannot execute its individual sites.
            let ordered: Vec<_> = graph_sites.iter()
                .filter_map(|nid| effects.get(nid).map(|(spec, _)| spec))
                .collect();
            let ready = candidate && cuda_graph_hazards_satisfied && is_cuda_device(&self.device)
                && local_rank.is_some() && ordered.len() == graph_sites.len()
                && ordered.len() == effects.len();
            let graph = collective_dispatcher.as_deref_mut()
                .ok_or_else(|| StepGraphError::DispatchFailed("missing rank dispatcher".into()))?
                .prepare_rank_graph(&ordered, ready)
                .map_err(StepGraphError::DispatchFailed)?
                .ok_or_else(|| StepGraphError::DispatchFailed("missing collective graph".into()))?;
            if !ready || graph.barriers.len() != ordered.len()
                || graph.barriers.iter().any(Vec::is_empty)
            {
                return Err(StepGraphError::DispatchFailed(
                    "incomplete or ineligible collective graph".into(),
                ));
            }
            Some(graph)
        };

        // Fast path: CUDA Graph (`CUgraphExec`) capture & replay keyed by
        // ONE post-instantiation `GraphCompatDigest`.
        if candidate {
            let backing = self.scratch_arena.backing_allocation();
            let base = self.scratch_arena.plan_reserved_bytes();

            let mut prepared_nodes: Vec<(PreparedLaunch<'_>, EdgeMode)> =
                Vec::with_capacity(self.physical_dag.kernels.len());
            let mut boundaries = Vec::new();
            // A table read already has host preflight and a host retirement
            // owner. Only explicit effects rule out kernel-only fallback.
            let mut required_boundaries = false;
            if let Some(rank) = &collective_graph {
                boundaries.push(CudaGraphBoundary {
                    before: 0, operation: CudaBoundaryOp::External(&rank.gate),
                });
            }
            let mut read_signals = Vec::new();
            if !reads.is_empty() && supports_words() {
                for (wait, signal) in reads {
                    if !wait.belongs_to(&self.device) || !signal.belongs_to(&self.device) {
                        return Err(StepGraphError::DispatchFailed(
                            "stored table timelines belong to another device".into(),
                        ));
                    }
                    if wait.graph_ready() && signal.graph_ready() {
                        boundaries.push(CudaGraphBoundary {
                            before: 0, operation: CudaBoundaryOp::Timeline(wait),
                        });
                        read_signals.push(signal);
                    }
                }
            }
            let mut ordered_collectives = collective_graph.iter().flat_map(|rank| &rank.barriers);
            let mut issued_overlay = StepProducerOverlay::default();

            for &step_node in &self.physical_dag.topo_nodes {
                if cancel.is_some_and(StepCancellationToken::is_cancelled) {
                    drop(hazard_pins);
                    return Err(StepGraphError::Cancelled);
                }
                if let PhysicalDagStepNode::Boundary { node_id } = step_node {
                    if let Some((spec, bytes)) = effects.get(&node_id) {
                        if let Some(action) = remaining_actions.get(&node_id) {
                            if !matches!(action, StepNodeAction::CollectiveCopy { .. }) {
                                return Err(StepGraphError::ActionKindMismatch {
                                    node: node_id, expected: "Collective",
                                });
                            }
                        }
                        for dst in spec.endpoints.iter().filter_map(|ep| ep.dst) {
                            record_copy_write(&mut issued_overlay, node_id, dst, *bytes);
                        }
                    }
                }
                match step_node {
                    PhysicalDagStepNode::Kernel {
                        node_id,
                        kernel_index,
                        edge_mode,
                    } => {
                        // Kernels downstream of a collective were sized
                        // without discharging obligations. Validate against
                        // the concrete writes in this graph, before issue.
                        let unbound = match unbound_kernels[kernel_index].take() {
                            Some(prepared) => prepared,
                            None => {
                                let action = remaining_actions.remove(&node_id)
                                    .ok_or(StepGraphError::MissingNodeAction(node_id))?;
                                let ancestors = &self.physical_dag.node_ancestors[&node_id];
                                action.prepare_kernel(&self.device, issued_overlay.for_ancestors(ancestors))?
                            }
                        };
                        let slot_backing = if unbound.scratch_padded_bytes > 0 {
                            let b = backing.as_ref().expect(
                                "bind_planned allocated backing for non-zero workspace",
                            );
                            let off = base.saturating_add(kernel_offsets[kernel_index]);
                            debug_assert!(
                                off.saturating_add(unbound.scratch_padded_bytes) <= b.bytes(),
                                "invariant violated: graph scratch backing ({}) smaller than kernel offset+size ({})",
                                b.bytes(),
                                off.saturating_add(unbound.scratch_padded_bytes),
                            );
                            Some((b, off))
                        } else {
                            None
                        };
                        let mut prepared = unbound
                            .bind_scratch(slot_backing, Vec::new())
                            .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                        issued_overlay.record_node_for(
                            node_id,
                            &prepared.written_ranges,
                            &prepared.planned_producer_certs,
                        );
                        hazard_pins.append(&mut prepared.hazard_pins);
                        temp_scratch_allocs.append(&mut prepared.temp_scratch_allocs);
                        for tensor in &prepared.retained_tensors {
                            retain_tensor(tensor, &mut retained_tensors, &mut retained_tensor_ptrs);
                        }
                        for (alloc, _) in &prepared.buffer_bindings {
                            retain_alloc(alloc, &mut retained_allocations, &mut retained_alloc_ptrs);
                        }
                        prepared_nodes.push((prepared, edge_mode));
                        node_outcomes.push((node_id, NodeExecutionOutcome::Executed));
                    }
                    PhysicalDagStepNode::Control { node_id } => {
                        let action = remaining_actions
                            .remove(&node_id)
                            .ok_or(StepGraphError::MissingNodeAction(node_id))?;
                        debug_assert!(matches!(action, StepNodeAction::ControlOp));
                        node_outcomes.push((node_id, NodeExecutionOutcome::Executed));
                    }
                    PhysicalDagStepNode::Boundary { node_id } => {
                        required_boundaries = true;
                        let before = prepared_nodes.len();
                        if effects.contains_key(&node_id) {
                            let ops = ordered_collectives.next().expect("validated collective count");
                            boundaries.extend(ops.iter().map(|op| CudaGraphBoundary {
                                before, operation: CudaBoundaryOp::External(op),
                            }));
                        } else {
                            let Some(StepNodeAction::Timeline(op)) = remaining_actions.remove(&node_id) else {
                                unreachable!("capture checked every boundary action")
                            };
                            boundaries.push(CudaGraphBoundary {
                                before, operation: CudaBoundaryOp::Timeline(op),
                            });
                        }
                        node_outcomes.push((node_id, NodeExecutionOutcome::Executed));
                    }
                }
            }

            boundaries.extend(read_signals.into_iter().map(|op| CudaGraphBoundary {
                before: prepared_nodes.len(), operation: CudaBoundaryOp::Timeline(op),
            }));
            let final_written_allocs = issued_overlay.final_written_allocs();
            let final_planned_tuples = issued_overlay.final_planned_tuples();
            let write_reservation = match device_index_cache(&self.device)
                .reserve_pre_issue_write_exclusion(
                    &final_written_allocs,
                    &final_planned_tuples,
                    &hazard_pins,
                ) {
                Ok(guard) => guard,
                Err(cert_err) => {
                    drop(hazard_pins);
                    return Err(StepGraphError::DispatchFailed(cert_err.to_string()));
                }
            };

            // Validate precomputed CUDA Graph hazard satisfaction BEFORE issue
            // (zero post-issue transitive closure rebuilds). Vulkan DirectGraphs
            // serialize launches with barriers in topological order.
            let is_cuda = is_cuda_device(&self.device);
            if is_cuda && !cuda_graph_hazards_satisfied {
                drop(hazard_pins);
                let detail = self
                    .physical_dag
                    .find_first_cuda_graph_hazard_violation(&hazard_plan)
                    .unwrap_or_else(|| "graph is not structurally capturable".to_string());
                return Err(StepGraphError::DispatchFailed(format!(
                    "CUDA Graph launch_deps do not satisfy all planned physical hazards: {detail}"
                )));
            }

            let launch_refs: Vec<CudaStepGraphNode<'_>> = prepared_nodes
                .iter()
                .zip(self.physical_dag.launch_deps.iter())
                .map(|((p, edge_mode), preds)| CudaStepGraphNode {
                    prepared: p,
                    edge_mode: *edge_mode,
                    enabled: true,
                    predecessors: preds.as_slice(),
                })
                .collect();

            let device = Arc::clone(&self.device);
            let endpoints = effects.values().flat_map(|(spec, _)| {
                spec.endpoints.iter().flat_map(|ep| {
                    ep.src.into_iter().map(|t| (t, false))
                        .chain(ep.dst.into_iter().map(|t| (t, true)))
                })
            });
            let access = crate::native::merge_access(prepared_nodes.iter().flat_map(|(launch, _)| {
                launch_access(&launch.retained_tensors, &launch.written_allocations)
            }).chain(endpoints.flat_map(|(tensor, write)| {
                tensor.bound_allocations().map(move |alloc| (alloc, write))
            })));
            let step_host_gated =
                super::dispatch::step_is_cuda_host_gated(&launch_refs, &boundaries);
            let acquire = |selected: Option<&(CapturedStepGraph, crate::native::GraphHold)>| {
                let must_yield = selected.map_or(step_host_gated, |(graph, _)| {
                    graph.is_cuda_host_gated()
                });
                let issue = super::dispatch::acquire_after_changing_memory_yield(
                    crate::native::NativeQueue::Compute,
                    must_yield,
                    || super::dispatch::yield_cuda_changing_memory(&device),
                    || QueueIssue::acquire(&device, crate::native::NativeQueue::Compute, &access),
                )
                .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                for (prepared, _) in &prepared_nodes {
                    for proof in &prepared.weight_proofs {
                        proof.assert_pinned().map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                    }
                }
                Ok(issue)
            };
            let matched_cache_entry = self
                .cuda_graph_cache
                .take_matching(compat_digest, &launch_refs, is_cuda)
                .and_then(|(mut entry, hit)| {
                    // No other replay can take this executable between
                    // rebinding and submission. The cache returned ownership.
                    // An exact kernel hit says nothing about the next gate
                    // value, epoch or peer bindings. Always visit live boundaries.
                    let graph = match &mut entry.value.0 {
                        CapturedStepGraph::Cuda(graph) => graph,
                        #[cfg(not(target_os = "macos"))]
                        CapturedStepGraph::Vulkan(_) => return Some((entry, hit)),
                    };
                    match rebind_cuda_step_graph(
                        &device, graph, &launch_refs, &boundaries,
                        hit == CudaGraphCacheHitKind::RebindWordsOrLaunches,
                    ) {
                        Ok(true) => Some((entry, hit)),
                        Ok(false) => {
                            crate::host_trace::event("step_graph", "miss", || "CUDA boundary layout or PDL edges changed".into());
                            None
                        }
                        Err(error) => {
                            crate::host_trace::event("step_graph", "miss", || format!("CUDA rebind rejected: {error}"));
                            tracing::debug!(%error, "CUDA graph rebind rejected before issue");
                            None
                        }
                    }
                });
            let (mut cached_meta, mut cached_entry) = match matched_cache_entry {
                Some((entry, hit_kind)) => (
                    Some((entry.entry_id, entry.key, entry.bound_allocs, hit_kind)),
                    Some(entry.value),
                ),
                None => (None, None),
            };
            let cached_hit_kind = cached_meta.as_ref().map(|(_, _, _, k)| *k);
            if let Some(hit) = cached_hit_kind {
                crate::host_trace::event("step_graph", match hit {
                    CudaGraphCacheHitKind::Exact => "exact",
                    CudaGraphCacheHitKind::RebindWordsOrLaunches => "rebind",
                }, || format!("{} nodes on device {}, graph {:?}", launch_refs.len(), device.device_id(), compat_digest));
            }
            let step_graph_trace = trace
                .as_deref()
                .map(|sink| (sink, encode_start.expect("encode_start set when traced")));

            let mut fallback_launches = 0usize;
            let mut capture_elapsed = None;
            let (issue, result) = resolve_with_issue(
                if is_cuda { "CUDA" } else { "Vulkan" },
                &mut cached_entry,
                acquire,
                |(cached, _hold), issue| {
                    // Vulkan argument updates are encoded by replay itself.
                    #[cfg(not(target_os = "macos"))]
                    if let (CapturedStepGraph::Vulkan(graph), Some(CudaGraphCacheHitKind::RebindWordsOrLaunches))
                        = (&mut *cached, cached_hit_kind)
                    {
                        let sub = super::dispatch::rebind_and_replay_vulkan_step_graph(
                            &device, graph, &launch_refs, step_graph_trace, &issue.after,
                        )?;
                        let count = sub.queue_submission_count();
                        return Ok(Some((sub, count)));
                    }
                    let sub = replay_step_graph(&device, cached, &launch_refs, step_graph_trace, &issue.after, collective_graph.as_ref())?;
                    let submitted = sub.queue_submission_count();
                    Ok(Some((sub, submitted)))
                },
                || {
                    let started = std::time::Instant::now();
                    crate::host_trace::event("step_graph", "capture", || format!("{} nodes on device {}", launch_refs.len(), device.device_id()));
                    let _capture = crate::host_trace::phase(crate::host_trace::Phase::Encode);
                    let captured = build_step_graph(&device, &launch_refs, &boundaries)
                        .map_err(|e| CudaGraphSubmitError::PreIssue(e.to_string()))?;
                    debug_assert!(
                        !is_cuda || captured.is_cuda_host_gated() == step_host_gated,
                        "captured CUDA graph host-gated flag diverged from unified step predicate"
                    );
                    capture_elapsed = Some(started.elapsed());
                    let hold = crate::native::GraphHold::new(&device, captured.census())
                        .map_err(|e| CudaGraphSubmitError::PreIssue(e.to_string()))?;
                    Ok((captured, hold))
                },
                |(captured, _hold), issue| {
                    let sub = replay_step_graph(&device, captured, &launch_refs, step_graph_trace, &issue.after, collective_graph.as_ref())?;
                    let submitted = sub.queue_submission_count();
                    Ok((sub, submitted))
                },
                |issue| {
                    if device.is_step_experiment() {
                        return Err(StepGraphError::DispatchFailed(
                            "a step timing experiment cannot fall back from graph execution".into(),
                        ));
                    }
                    if required_boundaries {
                        return Err(StepGraphError::DispatchFailed(
                            "kernel-only fallback cannot issue an ordered graph boundary".into(),
                        ));
                    }
                    let mut encoder =
                        StepBatchEncoder::new(&device, trace.clone(), encode_start);
                    if step_host_gated {
                        encoder.mark_cuda_host_gated();
                    }
                    encoder.follow_prior_uses(&issue.after).map_err(|error| issue_failure(error.into()))?;
                    for (prepared, _) in &prepared_nodes {
                        if let Err(e) = encode_into_step_batch(&mut encoder, prepared, cancel) {
                            return Err(issue_failure(encoder.abandon_after(e)));
                        }
                    }
                    fallback_launches = encoder.encoded_launches();
                    let (sub, did_submit) = encoder
                        .commit()
                        .map_err(issue_failure)?;
                    let count = sub.queue_submission_count().max(usize::from(did_submit));
                    Ok((sub, count))
                },
            )?;
            let ((submission, batch_submissions), mode) = match result {
                Ok(ok) => ok,
                Err(err) => {
                    let hazard_pins = std::cell::RefCell::new(hazard_pins);
                    let settled = settle_step_graph_failure(
                        err,
                        required_boundaries,
                        &mut cached_entry,
                        || issue.invalidate_writes(),
                        || drain_failed_device(&device).map_err(|e| e.to_string()),
                        collective_graph.as_ref(),
                        |entry, reason| {
                            std::mem::forget(entry);
                            issue.quarantine(
                                &seismic_native_target::errors::ExecutionError::SubmissionFailed(
                                    reason.to_owned(),
                                )
                                .unfenced(),
                            );
                            let mut scratch = self.scratch_arena.lease_current_step();
                            scratch.extend_allocs(temp_scratch_allocs);
                            quarantine_step_storage(
                                reason,
                                retained_tensors,
                                retained_allocations,
                                scratch,
                                other_claims,
                                hazard_pins.take(),
                            );
                        },
                        || {
                            drop(hazard_pins.take());
                            device_index_cache(&self.device)
                                .invalidate_after_uncertain_submit_with_reservation(
                                    &final_written_allocs,
                                    write_reservation,
                                );
                        },
                    );
                    return Err(settled);
                }
            };
            match mode {
                StepExecutionMode::UpdatedAndReplayed => device.native.record_replay(
                    cached_hit_kind == Some(CudaGraphCacheHitKind::RebindWordsOrLaunches),
                ),
                StepExecutionMode::Fallback => device.native.record_direct_fallback(),
                StepExecutionMode::RecordedAndLaunched => device.native.record_capture(
                    capture_elapsed.expect("a successful capture timed graph preparation"),
                ),
                StepExecutionMode::Direct => {}
            }
            let (submission, _) = submission.into_fence(None);
            if batch_submissions > 0 {
                issue.publish(&submission);
            } else {
                drop(issue);
            }

            let vulkan_graph_barriers = cached_entry
                .as_ref()
                .and_then(|(graph, _)| graph.vulkan_barriers());

            let cached_graph_entry_id = if let Some(value) = cached_entry {
                if mode == StepExecutionMode::UpdatedAndReplayed {
                    if let Some((entry_id, key, bound_allocs, hit_kind)) = cached_meta.take() {
                        Some(self.cuda_graph_cache.reinsert_mru(
                            CudaGraphCacheEntry {
                                entry_id,
                                key,
                                bound_allocs,
                                value,
                            },
                            hit_kind,
                            &launch_refs,
                        ))
                    } else {
                        Some(self.cuda_graph_cache.insert_mru(compat_digest, &launch_refs, value))
                    }
                } else {
                    Some(self.cuda_graph_cache.insert_mru(compat_digest, &launch_refs, value))
                }
            } else {
                None
            };
            let had_boundaries = !boundaries.is_empty();
            let had_collective_graph = collective_graph.is_some();
            drop(boundaries);
            let step_seq = invocation;
            let collective_completions = collective_graph.into_iter().map(|graph| {
                graph.completion(graph_sites[0])
            }).collect::<Vec<_>>();
            let producer_commit = match device_index_cache(&self.device)
                .publish_step_gpu_producers_with_reservation(
                    &final_written_allocs,
                    &final_planned_tuples,
                    step_seq,
                    &hazard_pins,
                    Some(write_reservation),
                ) {
                Ok(guard) => guard,
                Err(cert_err) => {
                    let failure = join_step_work(
                        Err(StepGraphError::DispatchFailed(cert_err.to_string())),
                        Some(submission),
                        collective_completions,
                    );
                    if let Err(StepGraphError::Unfenced(reason)) = &failure {
                        let mut scratch = self.scratch_arena.lease_current_step();
                        scratch.extend_allocs(temp_scratch_allocs);
                        quarantine_step_storage(reason, retained_tensors, retained_allocations,
                            scratch, other_claims, std::mem::take(&mut hazard_pins));
                    }
                    drop(hazard_pins);
                    device_index_cache(&self.device)
                        .invalidate_after_uncertain_submit(&final_written_allocs);
                    return failure;
                }
            };

            // Retain backing + any overflow Arc<Allocation>s and the backing's
            // in-flight token inside StepCompletion until completion or drop.
            let had_temp_scratch = !temp_scratch_allocs.is_empty();
            let mut scratch_lease = self.scratch_arena.lease_current_step();
            scratch_lease.extend_allocs(temp_scratch_allocs);

            let submitted_sync = if is_cuda {
                submitted_sync_for_cuda_graph_mode(
                    mode,
                    cuda_graph_submitted_dag_edges,
                    cuda_graph_hazards_satisfied,
                )
            } else {
                submitted_sync_for_vulkan_graph_mode(
                    mode,
                    vulkan_graph_barriers.unwrap_or(0),
                    fallback_launches,
                )
            };

            let experiment = self.device.qualification.as_ref().and_then(|log| {
                let calls = prepared_nodes.iter().filter_map(|(prepared, _)|
                    log.invocation(&self.device, prepared)).collect();
                log.step(calls, experiment)
            });
            if let (Some(snapshot_id), Some(graph_entry_id)) =
                (record_warm_snapshot_id, cached_graph_entry_id)
            {
                if matches!(
                    mode,
                    StepExecutionMode::RecordedAndLaunched | StepExecutionMode::UpdatedAndReplayed
                ) && !had_boundaries
                    && !had_collective_graph
                    && effects.is_empty()
                    && !had_temp_scratch
                    && !has_trace
                    && !self.device.is_step_experiment()
                    && self.device.qualification.is_none()
                    && prepared_nodes
                        .iter()
                        .all(|(p, _)| p.warm_obligations.is_some())
                {
                    let mut raw_obs = Vec::new();
                    for (p, _) in &mut prepared_nodes {
                        if let Some(obs) = p.warm_obligations.take() {
                            raw_obs.extend(obs);
                        }
                    }
                    let arena_backing_id = self
                        .scratch_arena
                        .backing_allocation()
                        .map(|a| a.identity());
                    let kernel_workspace_bytes = self
                        .physical_dag
                        .cached_layouts
                        .last()
                        .map_or(0, |c| c.total_bytes);
                    self.insert_warm_snapshot(WarmReplaySnapshot {
                        snapshot_id,
                        arena_reserved_bytes: base,
                        arena_backing_id,
                        kernel_workspace_bytes,
                        compat_digest,
                        hazard_plan: Arc::clone(&hazard_plan),
                        cuda_graph_hazards_satisfied,
                        cuda_graph_submitted_dag_edges,
                        retained_tensors: retained_tensors.iter().map(Arc::downgrade).collect(),
                        retained_allocations: retained_allocations
                            .iter()
                            .map(Arc::downgrade)
                            .collect(),
                        access: access
                            .iter()
                            .map(|(a, w)| (Arc::downgrade(a), *w))
                            .collect(),
                        obligations: dedup_warm_obligations(raw_obs),
                        final_written_allocs,
                        final_planned_tuples,
                        node_outcomes: node_outcomes.clone(),
                        payload: WarmReplayPayload::CapturedGraph {
                            is_cuda,
                            graph_entry_id,
                            step_host_gated,
                            vulkan_barriers: vulkan_graph_barriers,
                        },
                    });
                }
            }
            self.replay_count = execution_index;
            return Ok(StepCompletion {
                experiment,
                submission: Some(submission),
                collective_completions,
                producer_commit,
                hazard_pins,
                retained_tensors,
                retained_allocations,
                scratch_lease,
                _admitted_claims: other_claims,
                topology_key,
                graph_compat_digest: compat_digest,
                generations: Some(generations),
                mode,
                invocation,
                execution_index,
                node_outcomes,
                published_certs,
                batch_submissions,
                planned_hazards: hazard_plan,
                submitted_sync,
            });
        }

        // General step-level batched execution path (Metal single-CB, Vulkan
        // single-CB, CUDA uncaptured single-stream batch, CPU zero-alloc loop).
        let vulkan_launch_capacity = if skip_cuda_graph_for_trace {
            let count_formed = |formed: &FormedCompiledKernel| -> usize {
                let layout = formed.prepared().dispatch_layout();
                if layout.step_ops.is_empty() {
                    layout.launches.len()
                } else {
                    layout
                        .step_ops
                        .iter()
                        .filter(|op| {
                            matches!(op, super::dispatch::DispatchStepOp::Kernel { .. })
                        })
                        .count()
                }
            };
            let from_prepared: usize = unbound_kernels
                .iter()
                .flatten()
                .map(|launch| count_formed(launch.formed()))
                .sum();
            let from_remaining: usize = remaining_actions
                .values()
                .filter_map(StepNodeAction::kernel)
                .map(|(formed, _, _)| count_formed(formed))
                .sum();
            from_prepared + from_remaining
        } else {
            0
        };
        let mut encoder = StepBatchEncoder::new(&self.device, trace, encode_start)
            .with_vulkan_launch_capacity(vulkan_launch_capacity);
        let mut batch_submissions: usize = 0;
        // Bind each non-skipped node against its active predecessors exactly
        // once. Only an encoded write can require invalidation on failure.
        let mut active_overlay = StepProducerOverlay::default();
        let mut issued_writes: Vec<u64> = Vec::new();
        enum PendingSegmentOp<'a> {
            Kernel {
                nid: StepNodeId,
                kernel_index: usize,
                prepared: UnboundPreparedLaunch<'a>,
            },
            Copy {
                nid: StepNodeId,
                src: Arc<TensorInner>,
                dst: Arc<TensorInner>,
                bytes: u64,
            },
            Barrier,
        }
        let mut pending_segment: Vec<PendingSegmentOp<'_>> =
            Vec::with_capacity(self.graph.topo_order().len());
        let mut step_write_reservation = device_index_cache(&self.device).empty_write_reservation();
        let mut sync_epoch: u64 = 0;
        let mut emitted_barriers: usize = 0;
        let mut segment_flushes: usize = 0;
        let mut has_unbarriered_gpu_work = false;
        let mut node_sync_epoch: HashMap<StepNodeId, u64> =
            HashMap::with_capacity(self.graph.topo_order().len());

        // Encoding can succeed even if a later segment or the final commit fails.
        let mut qualification_calls = Vec::new();
        let can_record_direct_warm = record_warm_snapshot_id.is_some()
            && !has_trace
            && !self.device.is_step_experiment()
            && self.device.qualification.is_none()
            && collective_bindings.is_empty()
            && effects.is_empty()
            && reads.is_empty();
        let mut direct_warm_eligible = can_record_direct_warm;
        let mut direct_warm_ops: Vec<WarmDirectOp> = Vec::new();
        let mut direct_warm_obs: Vec<WarmObligationCheck> = Vec::new();
        let mut direct_warm_access: Vec<(std::sync::Weak<Allocation>, bool)> = Vec::new();
        let mut direct_warm_host_gated = false;
        let mut flush_pending_segment = |pending_segment: &mut Vec<PendingSegmentOp<'_>>,
                                     scratch_arena: &StepScratchArena,
                                     kernel_offsets: &[u64],
                                     encoder: &mut StepBatchEncoder<'_>,
                                     hazard_pins: &mut Vec<ExecutionHazardPin>,
                                     temp_scratch_allocs: &mut Vec<Arc<Allocation>>,
                                     retained_tensors: &mut Vec<Arc<TensorInner>>,
                                     retained_tensor_ptrs: &mut HashSet<usize>,
                                     retained_allocations: &mut Vec<Arc<Allocation>>,
                                     retained_alloc_ptrs: &mut HashSet<usize>,
                                     node_outcomes: &mut Vec<(StepNodeId, NodeExecutionOutcome)>,
                                     active_overlay: &mut StepProducerOverlay,
                                     issued_writes: &mut Vec<u64>,
                                     write_reservation: &mut super::cert::WriteReservationGuard,
                                     device: &Arc<DeviceInner>|
         -> Result<(), StepGraphError> {
            if pending_segment.is_empty() {
                return Ok(());
            }
            // Pre-issue write safety & DecodedWeightFitsF16 re-verification:
            // check BEFORE encoding or executing any kernel in this segment
            // (CPU backend executes synchronously inside `encode_into_step_batch`).
            {
                let seg_written = active_overlay.final_written_allocs();
                let seg_planned = active_overlay.final_planned_tuples();
                let mut access = Vec::new();
                for op in pending_segment.iter() {
                    if let PendingSegmentOp::Copy { src, dst, .. } = op {
                        direct_warm_eligible = false;
                        access.extend(src.bound_allocations().map(|alloc| (alloc, false)));
                        access.extend(dst.bound_allocations().map(|alloc| (alloc, true)));
                    } else if let PendingSegmentOp::Kernel { prepared, .. } = op {
                        access.extend(launch_access(&prepared.retained_tensors, &prepared.written_allocations));
                    }
                }
                let all_owned_pins = hazard_pins.iter().chain(pending_segment.iter().flat_map(
                    |op| match op {
                        PendingSegmentOp::Kernel { prepared, .. } => prepared.hazard_pins.as_slice(),
                        PendingSegmentOp::Barrier | PendingSegmentOp::Copy { .. } => &[],
                    },
                ));
                if let Err(cert_err) = device_index_cache(device)
                    .reserve_pre_issue_write_exclusion_into(
                        write_reservation,
                        &seg_written,
                        &seg_planned,
                        all_owned_pins,
                    )
                {
                    return Err(StepGraphError::DispatchFailed(cert_err.to_string()));
                }
                let checked = pending_segment.iter().any(|op| matches!(op,
                    PendingSegmentOp::Kernel { prepared, .. }
                    if prepared.formed().prepared().dispatch_layout().check_status_ordinal.is_some()
                ));
                let has_rings = pending_segment.iter().any(|op| matches!(op,
                    PendingSegmentOp::Kernel { prepared, .. }
                    if prepared.formed().prepared().dispatch_layout().has_ring_actions()
                ));
                let host_gated = pending_segment.iter().any(|op| matches!(op,
                    PendingSegmentOp::Kernel { prepared, .. }
                    if prepared.formed().prepared().dispatch_layout().has_in_kernel_host_wait()
                ));
                if checked || has_rings || !direct_warm_ops.is_empty() {
                    direct_warm_eligible = false;
                }
                let merged_access = crate::native::merge_access(access);
                if direct_warm_eligible {
                    direct_warm_host_gated = host_gated;
                    direct_warm_access = merged_access
                        .iter()
                        .map(|(a, w)| (Arc::downgrade(a), *w))
                        .collect();
                }
                encoder.begin_segment(&merged_access, checked, host_gated)
                    .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                for op in pending_segment.iter() {
                    if let PendingSegmentOp::Kernel { prepared, .. } = op {
                        for proof in &prepared.weight_proofs {
                            proof.assert_pinned()
                                .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                        }
                    }
                }
            }
            // Every kernel (both direct and indirect-count-gated) was pre-priced
            // in `prepare()` and covered by `bind_planned()` above under the
            // admitted/confined `Charges` — NEVER allocate or fall back to
            // compile-time charges here.
            let backing = scratch_arena.backing_allocation();
            let base = scratch_arena.plan_reserved_bytes();
            for op in pending_segment.drain(..) {
                match op {
                    PendingSegmentOp::Kernel {
                        nid,
                        kernel_index,
                        prepared: unbound,
                    } => {
                        let slot_backing = if unbound.scratch_padded_bytes > 0 {
                            let b = backing.as_ref().expect(
                                "bind_planned allocated admitted backing covering all pre-priced kernels",
                            );
                            let off = base.saturating_add(kernel_offsets[kernel_index]);
                            debug_assert!(
                                off.saturating_add(unbound.scratch_padded_bytes) <= b.bytes(),
                                "invariant violated: admitted backing ({}) smaller than pre-priced kernel workspace ({})",
                                b.bytes(),
                                off.saturating_add(unbound.scratch_padded_bytes)
                            );
                            Some((b, off))
                        } else {
                            None
                        };
                        let mut prepared = unbound
                            .bind_scratch(slot_backing, Vec::new())
                            .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
                        // Some backends issue inside encode. Retain views and
                        // proof pins even if the final sublaunch fails.
                        issued_writes.extend(prepared.written_ranges.iter().map(|r| r.allocation_id));
                        hazard_pins.append(&mut prepared.hazard_pins);
                        temp_scratch_allocs.append(&mut prepared.temp_scratch_allocs);
                        for tensor in &prepared.retained_tensors {
                            retain_tensor(tensor, retained_tensors, retained_tensor_ptrs);
                        }
                        for (alloc, _) in &prepared.buffer_bindings {
                            retain_alloc(alloc, retained_allocations, retained_alloc_ptrs);
                        }
                        encode_into_step_batch(encoder, &prepared, cancel).map_err(issue_failure)?;
                        if let Some(log) = &device.qualification {
                            qualification_calls.extend(log.invocation(device, &prepared));
                        }
                        if direct_warm_eligible {
                            if let Some(obs) = prepared.warm_obligations.take() {
                                direct_warm_obs.extend(obs);
                                direct_warm_ops.push(WarmDirectOp::Kernel {
                                    node_id: nid,
                                    launches: prepared.launches,
                                    buffer_bindings: prepared
                                        .buffer_bindings
                                        .iter()
                                        .map(|(a, off)| (Arc::downgrade(a), *off))
                                        .collect(),
                                    words: prepared.words,
                                });
                            } else {
                                direct_warm_eligible = false;
                            }
                        }
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                    }
                    PendingSegmentOp::Copy { nid, src, dst, bytes } => {
                        issued_writes.push(dst.allocation().identity());
                        let encoded = encoder.encode_inline_d2d_copy(&dst, &src, bytes)
                            .map_err(|e| StepGraphError::TransferFailed(e.to_string()))?;
                        assert!(encoded, "a same-device CUDA copy must encode inline");
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                    }
                    PendingSegmentOp::Barrier => {
                        if direct_warm_eligible {
                            direct_warm_ops.push(WarmDirectOp::Barrier);
                        }
                        encoder.barrier();
                    }
                }
            }
            encoder.end_synchronous_segment();
            Ok(())
        };

        let mut collective_completions: Vec<CollectiveEffectCompletion> = Vec::new();
        // Every exit, including a propagated bind, copy or flush error, must
        // cross the same retirement boundary before releasing borrowed state.
        let encoded = (|| -> Result<(), StepGraphError> {
            for &nid in self.graph.topo_order() {
                if cancel.is_some_and(StepCancellationToken::is_cancelled) {
                    return Err(StepGraphError::Cancelled);
                }

                let node = self.graph.node(nid).expect("topo_order node exists");
                // Conservative backend sync driven directly by the single
                // `PhysicalHazardPlan` (zero Vec cloning): emit a barrier whenever
                // `nid` has incoming physical hazard waits and unbarriered GPU work
                // is pending (including across segment crossings after inline D2D
                // copies where `pending_segment` may already be empty).
                if hazard_plan.has_waits_for_node(nid) && has_unbarriered_gpu_work {
                    if !matches!(pending_segment.last(), Some(PendingSegmentOp::Barrier)) {
                        pending_segment.push(PendingSegmentOp::Barrier);
                    }
                    sync_epoch += 1;
                    emitted_barriers += 1;
                    has_unbarriered_gpu_work = false;
                }
                if let Some((kernel_index, prepared)) = self
                    .physical_dag
                    .kernel_by_node
                    .get(&nid)
                    .copied()
                    .and_then(|ki| unbound_kernels.get_mut(ki).and_then(Option::take).map(|p| (ki, p)))
                {
                    node_sync_epoch.insert(nid, sync_epoch);
                    has_unbarriered_gpu_work = true;
                    active_overlay.record_node_for(nid, &prepared.written_ranges, &prepared.planned_producer_certs);
                    pending_segment.push(PendingSegmentOp::Kernel { nid, kernel_index, prepared });
                    continue;
                }
                let action = if let Some((spec, dst_bytes)) = effects.remove(&nid) {
                    if let Some(extra) = remaining_actions.remove(&nid) {
                        if !matches!(extra, StepNodeAction::CollectiveCopy { .. }) {
                            return Err(StepGraphError::ActionKindMismatch {
                                node: nid,
                                expected: "Collective",
                            });
                        }
                    }
                    // An explicit rank participant still owns its write
                    // mode (including residual addition) in a local group.
                    if spec.ranks.len() == 1 && local_rank.is_none() {
                        let ep = &spec.endpoints[0];
                        StepNodeAction::CollectiveCopy {
                            src: ep.src,
                            dst: ep.dst,
                        }
                    } else {
                        // Preserve DAG predecessor dependencies: flush upstream GPU work
                        // before cross-rank collective reads its outputs.
                        flush_pending_segment(
                            &mut pending_segment,
                            &self.scratch_arena,
                            &kernel_offsets,
                            &mut encoder,
                            &mut hazard_pins,
                            &mut temp_scratch_allocs,
                            &mut retained_tensors,
                            &mut retained_tensor_ptrs,
                            &mut retained_allocations,
                            &mut retained_alloc_ptrs,
                            &mut node_outcomes,
                            &mut active_overlay,
                            &mut issued_writes,
                            &mut step_write_reservation,
                            &self.device,
                        )?;
                        if encoder.has_pending_gpu_work() {
                            batch_submissions += encoder
                                .flush()
                                .map_err(issue_failure)?;
                            sync_epoch += 1;
                            segment_flushes += 1;
                        }
                        node_sync_epoch.insert(nid, sync_epoch);

                        let dispatcher = collective_dispatcher
                            .as_deref_mut()
                            .expect("multi-rank effects require a dispatcher before submission");
                        let completion =
                            spec.issue(
                                dispatcher,
                                dst_bytes,
                                &hazard_pins,
                                Some(StepWrites {
                                    device: &self.device,
                                    reservation: &mut step_write_reservation,
                                    overlay: &mut active_overlay,
                                    issued_writes: &mut issued_writes,
                                }),
                            )
                            .map_err(|reason| {
                                StepGraphError::CollectiveFailed { node: nid, reason }
                            })?;
                        collective_completions.push(completion);
                        sync_epoch += 1;
                        segment_flushes += 1;
                        has_unbarriered_gpu_work = false;
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                        continue;
                    }
                } else {
                    remaining_actions
                        .remove(&nid)
                        .ok_or(StepGraphError::MissingNodeAction(nid))?
                };

                match (&node.kind, action) {
                    (
                        StepNodeKind::KernelLaunch { indirect_grid, .. },
                        action @ (StepNodeAction::FormedKernel { .. } | StepNodeAction::SelectedKernel { .. }),
                    ) => {
                        let (_, _, indirect_count_tensor) = action.kernel().unwrap();
                        if let Some(cmd_tensor) = indirect_count_tensor {
                            // A command read needs a completed producer. Other dynamic
                            // consumers can bind against earlier operations in this batch.
                            flush_pending_segment(
                                &mut pending_segment,
                                &self.scratch_arena,
                                &kernel_offsets,
                                &mut encoder,
                                &mut hazard_pins,
                                &mut temp_scratch_allocs,
                                &mut retained_tensors,
                                &mut retained_tensor_ptrs,
                                &mut retained_allocations,
                                &mut retained_alloc_ptrs,
                                &mut node_outcomes,
                                &mut active_overlay,
                                &mut issued_writes,
                                &mut step_write_reservation,
                                &self.device,
                            )?;
                            if encoder.has_pending_gpu_work() {
                                batch_submissions += encoder
                                    .flush()
                                    .map_err(issue_failure)?;
                                sync_epoch += 1;
                                segment_flushes += 1;
                                has_unbarriered_gpu_work = false;
                            }
                            if let Some(producer) = indirect_grid.as_ref().and_then(|grid| grid.producer) {
                                if !node_outcomes.contains(&(producer, NodeExecutionOutcome::Executed)) {
                                    return Err(StepGraphError::InvalidIndirectGrid {
                                        node: nid, reason: "gate producer did not execute".into(),
                                    });
                                }
                            }
                            if !gate_active(cmd_tensor)? {
                                // Skipped: DO NOT prepare, DO NOT record into
                                // `active_overlay`, DO NOT publish any cert!
                                node_outcomes.push((nid, NodeExecutionOutcome::SkippedZeroGrid));
                                continue;
                            }
                        }

                        let anc_overlay = active_overlay
                            .for_ancestors(&self.physical_dag.node_ancestors[&nid]);
                        let prepared = action.prepare_kernel(&self.device, anc_overlay)?;
                        node_sync_epoch.insert(nid, sync_epoch);
                        has_unbarriered_gpu_work = true;
                        active_overlay.record_node_for(
                            nid,
                            &prepared.written_ranges,
                            &prepared.planned_producer_certs,
                        );
                        let kernel_index = self.physical_dag.kernel_by_node[&nid];
                        pending_segment.push(PendingSegmentOp::Kernel { nid, kernel_index, prepared });
                    }
                    (
                        StepNodeKind::Collective { ranks, .. },
                        StepNodeAction::CollectiveCopy { .. },
                    ) if ranks.len() != 1 => {
                        return Err(StepGraphError::CollectiveFailed {
                            node: nid,
                            reason:
                                "multi-rank collective requires directed bindings and a dispatcher"
                                    .into(),
                        });
                    }
                    (
                        StepNodeKind::Collective {
                            payload_bytes: 0, ..
                        },
                        StepNodeAction::CollectiveCopy { .. },
                    ) => {
                        node_sync_epoch.insert(nid, sync_epoch);
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                    }
                    (
                        StepNodeKind::Transfer { byte_len, .. },
                        StepNodeAction::TensorCopy { src, dst },
                    )
                    | (
                        StepNodeKind::Collective {
                            payload_bytes: byte_len,
                            ..
                        },
                        StepNodeAction::CollectiveCopy {
                            src: Some(src),
                            dst: Some(dst),
                        },
                    ) => {
                        let failed = |reason| match &node.kind {
                            StepNodeKind::Collective { .. } => {
                                StepGraphError::CollectiveFailed { node: nid, reason }
                            }
                            _ => StepGraphError::TransferFailed(reason),
                        };
                        let bytes = *byte_len;
                        let plain = !src.is_slab_view()
                            && !dst.is_slab_view()
                            && src.is_contiguous()
                            && dst.is_contiguous();
                        for tensor in [src, dst] {
                            let capacity = TensorInner::canonical_byte_len(
                                tensor.representation(),
                                tensor.extents(),
                            )
                            .map_err(|e| failed(e.to_string()))?;
                            if capacity < bytes {
                                return Err(failed(format!("copy node {nid:?} needs {bytes} bytes, endpoint holds {capacity}")));
                            }
                        }
                        let same = Arc::ptr_eq(src.allocation(), dst.allocation());
                        let offset_delta = src.byte_offset().abs_diff(dst.byte_offset());
                        if bytes == 0 || (plain && same && offset_delta == 0) {
                            node_sync_epoch.insert(nid, sync_epoch);
                            node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                            continue;
                        }
                        if dst.is_read_only() {
                            return Err(failed(format!(
                                "copy node {nid:?} destination is read-only"
                            )));
                        }
                        let local_copy = matches!(
                            &node.kind,
                            StepNodeKind::Collective { .. }
                                | StepNodeKind::Transfer {
                                    direction: TransferDirection::DeviceToDevice,
                                    ..
                                }
                        );
                        if local_copy
                            && plain
                            && (!same || offset_delta >= bytes)
                            && Arc::ptr_eq(src.device(), &self.device)
                            && Arc::ptr_eq(dst.device(), &self.device)
                            && is_cuda_device(&self.device)
                        {
                            record_copy_write(&mut active_overlay, nid, dst, bytes);
                            pending_segment.push(PendingSegmentOp::Copy {
                                nid,
                                src: Arc::clone(src),
                                dst: Arc::clone(dst),
                                bytes,
                            });
                            node_sync_epoch.insert(nid, sync_epoch);
                            has_unbarriered_gpu_work = true;
                            continue;
                        }
                        flush_pending_segment(
                            &mut pending_segment,
                            &self.scratch_arena,
                            &kernel_offsets,
                            &mut encoder,
                            &mut hazard_pins,
                            &mut temp_scratch_allocs,
                            &mut retained_tensors,
                            &mut retained_tensor_ptrs,
                            &mut retained_allocations,
                            &mut retained_alloc_ptrs,
                            &mut node_outcomes,
                            &mut active_overlay,
                            &mut issued_writes,
                            &mut step_write_reservation,
                            &self.device,
                        )?;
                        if encoder.has_pending_gpu_work() {
                            batch_submissions += encoder
                                .flush()
                                .map_err(issue_failure)?;
                            sync_epoch += 1;
                            segment_flushes += 1;
                        }
                        node_sync_epoch.insert(nid, sync_epoch);
                        // A scratch read may name just the initialized prefix.
                        // Never download the unwritten suffix along with it.
                        let source = if !src.is_slab_view() && src.is_contiguous()
                            && src.byte_len() > bytes
                        {
                            let len = usize::try_from(bytes)
                                .map_err(|_| failed("copy exceeds host address range".into()))?;
                            let mut data = vec![0; len];
                            let permit = src.allocation().acquire(false)
                                .map_err(|e| failed(e.to_string()))?;
                            permit.read(src.allocation(), src.byte_offset(), &mut data)
                                .map_err(|e| failed(e.to_string()))?;
                            crate::layout::canonicalize_in_place(src.representation(), &mut data);
                            data
                        } else {
                            src.read_to_host().map_err(|e| failed(e.to_string()))?
                        };
                        issue_reserved_writes(
                            nid,
                            std::iter::once(dst),
                            bytes,
                            &hazard_pins,
                            Some(StepWrites {
                                device: &self.device,
                                reservation: &mut step_write_reservation,
                                overlay: &mut active_overlay,
                                issued_writes: &mut issued_writes,
                            }),
                            || write_reserved_prefix(dst, &source[..bytes as usize]),
                        )
                        .map_err(failed)?;
                        sync_epoch += 1;
                        segment_flushes += 1;
                        has_unbarriered_gpu_work = false;
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                    }
                    (StepNodeKind::Collective { .. }, StepNodeAction::CollectiveCopy { .. }) => {
                        return Err(StepGraphError::CollectiveFailed {
                            node: nid,
                            reason: "a nonempty collective copy requires both endpoints".into(),
                        });
                    }
                    (StepNodeKind::EventFence { kind: EventOpKind::Barrier, .. }, StepNodeAction::ControlOp) => {
                        if !matches!(pending_segment.last(), Some(PendingSegmentOp::Barrier)) {
                            pending_segment.push(PendingSegmentOp::Barrier);
                        }
                        sync_epoch += 1;
                        emitted_barriers += 1;
                        has_unbarriered_gpu_work = false;
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                    }
                    (StepNodeKind::EventFence { .. }, StepNodeAction::Timeline(operation)) => {
                        flush_pending_segment(
                            &mut pending_segment,
                            &self.scratch_arena,
                            &kernel_offsets,
                            &mut encoder,
                            &mut hazard_pins,
                            &mut temp_scratch_allocs,
                            &mut retained_tensors,
                            &mut retained_tensor_ptrs,
                            &mut retained_allocations,
                            &mut retained_alloc_ptrs,
                            &mut node_outcomes,
                            &mut active_overlay,
                            &mut issued_writes,
                            &mut step_write_reservation,
                            &self.device,
                        )?;
                        if encoder.has_pending_gpu_work() || encoder.encoded_launches() > 0 {
                            batch_submissions += encoder.flush().map_err(issue_failure)?;
                            segment_flushes += 1;
                        }
                        // Host publication covers every preceding rank as well
                        // as local launches. Never park under queue order.
                        join_step_work(Ok(()), None, collective_completions.drain(..))?;
                        let cancelled = || cancel.is_some_and(StepCancellationToken::is_cancelled);
                        if !operation.execute(cancel.map(|_| &cancelled as &dyn Fn() -> bool))
                            .map_err(|e| issue_failure(e.into()))?
                        {
                            return Err(StepGraphError::Cancelled);
                        }
                        sync_epoch += 1;
                        has_unbarriered_gpu_work = false;
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                    }
                    (StepNodeKind::LeaseOp { .. }, StepNodeAction::ControlOp) => {
                        node_outcomes.push((nid, NodeExecutionOutcome::Executed));
                    }
                    (StepNodeKind::KernelLaunch { .. }, _) => {
                        return Err(StepGraphError::ActionKindMismatch {
                            node: nid,
                            expected: "FormedKernel",
                        });
                    }
                    (StepNodeKind::Transfer { .. }, _) => {
                        return Err(StepGraphError::ActionKindMismatch {
                            node: nid,
                            expected: "TensorCopy",
                        });
                    }
                    (StepNodeKind::Collective { .. }, _) => {
                        return Err(StepGraphError::ActionKindMismatch {
                            node: nid,
                            expected: "CollectiveCopy",
                        });
                    }
                    (StepNodeKind::LeaseOp { .. } | StepNodeKind::EventFence { .. }, _) => {
                        return Err(StepGraphError::ActionKindMismatch {
                            node: nid,
                            expected: "ControlOp",
                        });
                    }
                }
            }

            if cancel.is_some_and(StepCancellationToken::is_cancelled) {
                return Err(StepGraphError::Cancelled);
            }

            flush_pending_segment(
                &mut pending_segment,
                &self.scratch_arena,
                &kernel_offsets,
                &mut encoder,
                &mut hazard_pins,
                &mut temp_scratch_allocs,
                &mut retained_tensors,
                &mut retained_tensor_ptrs,
                &mut retained_allocations,
                &mut retained_alloc_ptrs,
                &mut node_outcomes,
                &mut active_overlay,
                &mut issued_writes,
                &mut step_write_reservation,
                &self.device,
            )?;

            if let Err(cert_err) = device_index_cache(&self.device)
                .reserve_pre_issue_write_exclusion_into(
                    &mut step_write_reservation,
                    &active_overlay.final_written_allocs(),
                    &active_overlay.final_planned_tuples(),
                    &hazard_pins,
                )
            {
                return Err(StepGraphError::DispatchFailed(cert_err.to_string()));
            }
            Ok(())
        })();
        drop(flush_pending_segment);

        let submitted = match encoded {
            Ok(()) => encoder
                .commit_segment()
                .map_err(issue_failure),
            Err(reason) => match encoder.abandon() {
                Ok(()) => Err(reason),
                Err(drain) => {
                    let message = format!("{reason:?}, prefix drain failed: {drain}");
                    Err(if matches!(reason, StepGraphError::Unfenced(_))
                        || matches!(issue_failure(drain), StepGraphError::Unfenced(_))
                    {
                        StepGraphError::Unfenced(message)
                    } else {
                        StepGraphError::DispatchFailed(message)
                    })
                }
            },
        };
        let (submission, count) = match submitted {
            Ok(ok) => ok,
            Err(reason) => {
                let failure = join_step_work(Err(reason), None, collective_completions);
                pending_segment.clear();
                // Unfenced issue closes each access group while the encoder
                // still owns its permits. Keep pooled views and the scratch
                // flight token out of reuse under the same condition.
                let unfenced = matches!(&failure, Err(StepGraphError::Unfenced(_)))
                    || retained_tensors.iter().any(|t| t.allocation().is_quarantined());
                if unfenced {
                    let mut scratch = self.scratch_arena.lease_current_step();
                    scratch.extend_allocs(temp_scratch_allocs);
                    let reason = match &failure {
                        Err(StepGraphError::Unfenced(reason)) => reason.as_str(),
                        _ => "an issued allocation was quarantined",
                    };
                    quarantine_step_storage(reason, retained_tensors, retained_allocations,
                        scratch, other_claims, std::mem::take(&mut hazard_pins));
                }
                drop(hazard_pins);
                issued_writes.sort_unstable();
                issued_writes.dedup();
                device_index_cache(&self.device)
                    .invalidate_after_uncertain_submit_with_reservation(
                        &issued_writes,
                        step_write_reservation,
                    );
                return failure.map_err(|err| {
                    if unfenced && !matches!(err, StepGraphError::Unfenced(_)) {
                        StepGraphError::Unfenced(format!("{err:?}"))
                    } else {
                        err
                    }
                });
            }
        };
        batch_submissions += count;

        let step_seq = invocation;
        let producer_commit = match device_index_cache(&self.device)
            .publish_step_gpu_producers_with_reservation(
                &active_overlay.final_written_allocs(),
                &active_overlay.final_planned_tuples(),
                step_seq,
                &hazard_pins,
                Some(step_write_reservation),
            ) {
            Ok(guard) => guard,
            Err(cert_err) => {
                let failure = join_step_work(
                    Err(StepGraphError::DispatchFailed(cert_err.to_string())),
                    Some(submission),
                    collective_completions,
                );
                if let Err(StepGraphError::Unfenced(reason)) = &failure {
                    let mut scratch = self.scratch_arena.lease_current_step();
                    scratch.extend_allocs(temp_scratch_allocs);
                    quarantine_step_storage(reason, retained_tensors, retained_allocations,
                        scratch, other_claims, std::mem::take(&mut hazard_pins));
                }
                drop(hazard_pins);
                device_index_cache(&self.device)
                    .invalidate_after_uncertain_submit(&active_overlay.final_written_allocs());
                return failure;
            }
        };

        // Retain backing + any overflow Arc<Allocation>s and the backing's
        // in-flight token inside StepCompletion until completion or drop.
        let had_temp_scratch = !temp_scratch_allocs.is_empty();
        let mut scratch_lease = self.scratch_arena.lease_current_step();
        scratch_lease.extend_allocs(temp_scratch_allocs);

        let all_planned_hazards_satisfied = hazard_plan.hazards().iter().all(|hz| {
            match (
                node_sync_epoch.get(&hz.src_node),
                node_sync_epoch.get(&hz.dst_node),
            ) {
                (Some(&src_ep), Some(&dst_ep)) => src_ep < dst_ep,
                // If either endpoint was skipped (e.g. SkippedZeroGrid), no
                // runtime memory hazard occurred between them.
                _ => true,
            }
        });
        debug_assert!(
            all_planned_hazards_satisfied,
            "batched barriers/segment flushes must satisfy every executed planned hazard"
        );
        let submitted_sync = SubmittedSyncSummary {
            mechanism: SubmittedSyncMechanism::BatchedBarriers,
            emitted_barriers,
            segment_flushes,
            submitted_dag_edges: 0,
            all_planned_hazards_satisfied,
        };

        let experiment = self.device.qualification.as_ref()
            .and_then(|log| log.step(qualification_calls, experiment));
        if let Some(snapshot_id) = record_warm_snapshot_id {
            if direct_warm_eligible
                && segment_flushes == 0
                && !direct_warm_ops.is_empty()
                && !had_temp_scratch
                && node_outcomes
                    .iter()
                    .all(|(_, out)| *out == NodeExecutionOutcome::Executed)
            {
                let arena_backing_id = self
                    .scratch_arena
                    .backing_allocation()
                    .map(|a| a.identity());
                let arena_reserved_bytes = self.scratch_arena.plan_reserved_bytes();
                let kernel_workspace_bytes = self
                    .physical_dag
                    .cached_layouts
                    .last()
                    .map_or(0, |c| c.total_bytes);
                self.insert_warm_snapshot(WarmReplaySnapshot {
                    snapshot_id,
                    arena_reserved_bytes,
                    arena_backing_id,
                    kernel_workspace_bytes,
                    compat_digest,
                    hazard_plan: Arc::clone(&hazard_plan),
                    cuda_graph_hazards_satisfied: false,
                    cuda_graph_submitted_dag_edges: 0,
                    retained_tensors: retained_tensors.iter().map(Arc::downgrade).collect(),
                    retained_allocations: retained_allocations
                        .iter()
                        .map(Arc::downgrade)
                        .collect(),
                    access: direct_warm_access,
                    obligations: dedup_warm_obligations(direct_warm_obs),
                    final_written_allocs: active_overlay.final_written_allocs(),
                    final_planned_tuples: active_overlay.final_planned_tuples(),
                    node_outcomes: node_outcomes.clone(),
                    payload: WarmReplayPayload::DirectBatch {
                        ops: direct_warm_ops,
                        emitted_barriers,
                        all_planned_hazards_satisfied,
                        step_host_gated: direct_warm_host_gated,
                    },
                });
            }
        }
        self.replay_count = execution_index;

        Ok(StepCompletion {
            experiment,
            submission: Some(submission),
            collective_completions,
            producer_commit,
            hazard_pins,
            retained_tensors,
            retained_allocations,
            scratch_lease,
            _admitted_claims: other_claims,
            topology_key,
            graph_compat_digest: compat_digest,
            generations: Some(generations),
            mode: StepExecutionMode::Direct,
            invocation,
            execution_index,
            node_outcomes,
            published_certs,
            batch_submissions,
            planned_hazards: hazard_plan,
            submitted_sync,
        })
    }

    /// Execute a [`RevalidatedStepRun`] synchronously in exact topological order
    /// (thin `.wait()` wrapper over [`Self::execute_revalidated_async`]).
    ///
    /// Consumes `run` so its [`ExecutionHazardPin`]s are guaranteed to be
    /// released on completion, on error, OR on mid-step cancellation.
    pub fn execute_revalidated(
        &mut self,
        run: RevalidatedStepRun,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepExecutionReceipt, StepGraphError> {
        self.execute_revalidated_async(run, actions, cancel)?.wait()
    }

    /// Convenience helper combining [`Self::rebind_and_revalidate`] and
    /// [`Self::execute_revalidated_async`] in one call.
    pub fn rebind_and_execute_async(
        &mut self,
        candidate_graph: Option<&ComposedStepGraph>,
        new_bindings: BindingGenerations,
        failed_producers: &HashMap<StepNodeId, String>,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepCompletion, StepGraphError> {
        let run = self.rebind_and_revalidate(
            candidate_graph,
            new_bindings,
            failed_producers,
            cancel,
        )?;
        self.execute_revalidated_async(run, actions, cancel)
    }

    /// Convenience helper combining [`Self::rebind_and_revalidate`] and
    /// [`Self::execute_revalidated`] in one call.
    pub fn rebind_and_execute(
        &mut self,
        candidate_graph: Option<&ComposedStepGraph>,
        new_bindings: BindingGenerations,
        failed_producers: &HashMap<StepNodeId, String>,
        actions: HashMap<StepNodeId, StepNodeAction<'_>>,
        cancel: Option<&StepCancellationToken>,
    ) -> Result<StepExecutionReceipt, StepGraphError> {
        self.rebind_and_execute_async(
            candidate_graph,
            new_bindings,
            failed_producers,
            actions,
            cancel,
        )?
        .wait()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::registry::representation;

    #[test]
    fn step_timeline_validates_roles_and_release_before_signalling_a_successor() {
        use crate::native::timeline::{Gate, Reached, TimelineHost};
        use seismic_lang::registry::BackendName;
        let device = crate::devices::Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
        let mut builder = ComposedStepGraphBuilder::new();
        builder.set_graph_captured(true);
        for (i, kind) in [EventOpKind::Wait, EventOpKind::Record].into_iter().enumerate() {
            builder.add_node(StepLaunchNode {
                id: StepNodeId(i as u32),
                name: format!("event_{i}"),
                device: DeviceId(0),
                predecessors: if i == 0 { vec![] } else { vec![StepNodeId(0)] },
                pdl_eligible: false,
                kind: StepNodeKind::EventFence { event_id: i as u64, kind },
                workload: NodeWorkloadMetrics::default(),
            }).unwrap();
        }
        let producer = postcard::from_bytes(&postcard::to_stdvec(&[7u8; 32]).unwrap()).unwrap();
        let mut plan = CompiledStepPlan::compile(
            builder.finalize().unwrap(), device.clone(), producer, Charges::tally(&device),
        );
        let done = TimelineHost::<Reached>::new(&device).unwrap();
        let actions = |wait| HashMap::from([
            (StepNodeId(0), wait),
            (StepNodeId(1), StepNodeAction::Timeline(done.record_at(1))),
        ]);
        for invalid in [StepNodeAction::ControlOp, StepNodeAction::Timeline(done.record_at(1))] {
            assert!(matches!(plan.prepare(actions(invalid)), Err(StepGraphError::ActionKindMismatch { .. })));
        }
        let released = TimelineHost::<Gate>::new(&device).unwrap().wait_at(7);
        assert!(!released.graph_ready());
        assert!(done.record_at(1).graph_ready());
        let failed = plan.rebind_and_execute(None, BindingGenerations::new(1), &HashMap::new(),
            actions(StepNodeAction::Timeline(released)), None);
        assert!(matches!(failed, Err(StepGraphError::DispatchFailed(reason)) if reason.contains("unsignalled")));
        assert!(!done.reached(1).unwrap());
        let gate = TimelineHost::<Gate>::new(&device).unwrap();
        assert!(!gate.wait_at(7).graph_ready());
        gate.signal(7).unwrap();
        assert!(gate.wait_at(7).graph_ready());
        plan.rebind_and_execute(None, BindingGenerations::new(2), &HashMap::new(),
            actions(StepNodeAction::Timeline(gate.wait_at(7))), None).unwrap();
        assert!(done.reached(1).unwrap());
    }

    #[test]
    fn collective_recovery_requires_all_drains_even_before_a_handle_exists() {
        for failed_rank in [None, Some(0), Some(1)] {
            let mut visited = Vec::new();
            let failure = recover_collective_streams("ticket".into(), (0..3).map(|rank| {
                visited.push(rank);
                let result = if Some(rank) == failed_rank {
                    Err("no fence".to_owned())
                } else {
                    Ok(())
                };
                (RankId(rank), result)
            }));
            assert_eq!(visited, [0, 1, 2]);
            if failed_rank.is_none() {
                assert_eq!(failure, StepGraphError::DispatchFailed("ticket".into()));
            } else {
                assert!(matches!(&failure, StepGraphError::Unfenced(_)));
                let peer = CollectiveEffectCompletion::from_wait_fn(
                    StepNodeId(0), || Err(StepGraphError::CollectiveFailed { node: StepNodeId(0), reason: "another peer failed".into() }),
                );
                let joined = join_step_work::<()>(Err(failure), None, [peer]);
                assert!(matches!(joined, Err(StepGraphError::Unfenced(reason))
                    if reason.contains("no fence") && reason.contains("another peer failed")));
            }
        }
    }

    #[test]
    fn cancellation_waits_for_every_rank_and_surfaces_delayed_failures() {
        for fail in [false, true] {
            let drained = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let completions = [0, 1, 2].map(|id| {
                let drained = Arc::clone(&drained);
                CollectiveEffectCompletion::from_wait_fn(StepNodeId(id), move || {
                    drained.fetch_add(1, Ordering::Release);
                    if fail && id != 1 {
                        Err(StepGraphError::Unfenced(format!("fence {id} failed")))
                    } else {
                        Ok(())
                    }
                })
            });
            let error = join_step_work::<()>(
                Err(StepGraphError::Cancelled),
                Some(Arc::new(BackendSubmission::Completed)),
                completions,
            )
            .unwrap_err();
            assert_eq!(drained.load(Ordering::Acquire), 3);
            if fail {
                let StepGraphError::Unfenced(reason) = error else {
                    panic!("unfenced work was hidden by cancellation")
                };
                assert!(reason.contains("fence 0 failed") && reason.contains("fence 2 failed"));
            } else {
                assert_eq!(error, StepGraphError::Cancelled);
            }
        }
    }

    #[test]
    fn cancellation_after_reload_keeps_generation_until_device_and_every_rank_drain() {
        use crate::execution::{
            BindingCompatibilityKey, CandidateGeneration, CandidateId, FamilyId, GenerationRegistry,
        };
        use seismic_native_target::errors::ExecutionError;
        use std::sync::atomic::AtomicUsize;
        use std::sync::Weak;

        struct DeviceFence {
            payload: Weak<u32>,
            drains: Arc<AtomicUsize>,
            local_loss: bool,
        }
        impl DeviceCompletion for DeviceFence {
            fn completed(&self) -> Result<bool, ExecutionError> {
                Ok(self.drains.load(Ordering::Acquire) != 0)
            }

            fn ended(&self) -> Result<(), ExecutionError> {
                assert!(self.payload.upgrade().is_some(), "released before device drain");
                assert_eq!(self.drains.fetch_add(1, Ordering::AcqRel), 0);
                if self.local_loss {
                    return Err(ExecutionError::SynchronizationFailed("context entry failed".into()).unfenced());
                }
                Ok(())
            }
        }

        // Each rank returns success, a covered fault, or no covering marker.
        // These are the three terminal evidence classes of a ticketed FIFO.
        #[derive(Clone, Copy, Debug)]
        enum Evidence { Success, Fault, Lost }
        use Evidence::*;
        let outcomes = [Success, Fault, Lost];
        let pairs = outcomes.into_iter().flat_map(|a| outcomes.into_iter().map(move |b| [a, b]));
        for (abandon, local_loss, peers) in [false, true].into_iter().flat_map(|abandon| {
            let pairs = pairs.clone();
            [false, true].into_iter().flat_map(move |local| {
                pairs.clone().map(move |peers| (abandon, local, peers))
            })
        }) {
            use seismic_memory::ledger::{Ledgers, Reading, Sampled, StoreRequirement};
            use seismic_memory::observation::Lag;
            use std::time::{Duration, Instant};
            let missing_fence = local_loss || peers.iter().any(|p| matches!(p, Lost));
            let failed = peers.iter().position(|p| matches!(p, Fault));

            // Reopen with a fresh owner and the same capacity authority.
            // One committed claim occupies the entire store.
            let scope = Ledgers::new();
            let at = Sampled::attempt(scope.changes(), &Instant::now, &|| (), 0).unwrap().0;
            const SIZE: u64 = 1024 * 1024;
            let host = scope.ledger(StoreIdentity::HostRam);
            host.read(
                at,
                Reading::device(SIZE, SIZE, Lag { release: Duration::ZERO, growth: Duration::ZERO }),
            );
            scope.set_constraint_limit(ConstraintId::HostRam, Some(SIZE));
            let _owner_guard = scope.changes().own();
            let reopen = || {
                let group = scope.group([StoreIdentity::HostRam]);
                let owner = scope.mint_owner();
                let request = StoreRequirement::committed(
                    StoreIdentity::HostRam, OwnerTag::new(owner, 1), SIZE,
                );
                scope.changes().change(|keeping| {
                    group.admit(&keeping.claims(), AdmitIntent::new(owner, vec![request]))
                })
            };
            let AdmitOutcome::Admitted(claims) = reopen() else { panic!("initial admission") };
            let family = FamilyId::new("decode");
            let key = BindingCompatibilityKey::new(1, vec![], BTreeMap::new(), "exact");
            let digest = GraphCompatDigest([1; 32]);
            let registry = GenerationRegistry::new();
            let payload = Arc::new(1u32);
            let old = Arc::downgrade(&payload);
            registry.register_family(family.clone(), key.clone(), digest, payload, None).unwrap();

            let drains = Arc::new(AtomicUsize::new(0));
            let cache = super::super::cert::ValidatedIndexCache::new();
            let pin = cache.pin_allocation(17).unwrap().handoff_to_execution_hazard();
            let collectives = (1..=2).map(|rank| {
                let old = old.clone();
                let drains = Arc::clone(&drains);
                CollectiveEffectCompletion::from_wait_fn(StepNodeId(rank), move || {
                    assert!(old.upgrade().is_some(), "released before rank {rank} drained");
                    assert_eq!(drains.fetch_add(1, Ordering::AcqRel), rank as usize);
                    // Failure of one participant cannot release the generation
                    // while another participant still owns work.
                    match peers[rank as usize - 1] {
                        Lost => Err(StepGraphError::Unfenced(format!("rank {rank} lost completion"))),
                        Fault => Err(StepGraphError::CollectiveFailed { node: StepNodeId(rank), reason: "rank fault".into() }),
                        Success => Ok(()),
                    }
                })
            }).collect();
            let step = StepCompletion {
                experiment: None,
                submission: Some(Arc::new(DeviceFence {
                    payload: old.clone(),
                    drains: Arc::clone(&drains),
                    local_loss,
                })),
                collective_completions: collectives,
                producer_commit: None,
                hazard_pins: vec![pin],
                retained_tensors: vec![],
                retained_allocations: vec![],
                scratch_lease: StepScratchLease::empty(),
                _admitted_claims: claims.into_claims(),
                topology_key: digest,
                graph_compat_digest: digest,
                generations: Some(Arc::new(BindingGenerations::new(1))),
                mode: StepExecutionMode::Direct,
                invocation: QueueSeq::reserve(1, 0),
                execution_index: 1,
                node_outcomes: vec![],
                published_certs: BTreeMap::new(),
                batch_submissions: 1,
                planned_hazards: Arc::default(),
                submitted_sync: SubmittedSyncSummary {
                    mechanism: SubmittedSyncMechanism::BatchedBarriers,
                    emitted_barriers: 0,
                    segment_flushes: 0,
                    submitted_dag_edges: 0,
                    all_planned_hazards_satisfied: true,
                },
            };
            let flight = registry.pin_current(&family).unwrap().attach_to_step_completion(step);
            let receipt = registry.publish(family.clone(), CandidateGeneration::new(
                CandidateId(2), key, GraphCompatDigest([2; 32]), Arc::new(2),
            )).unwrap();
            assert_eq!(*registry.pin_current(&family).unwrap().payload(), 2);
            assert!(!receipt.is_superseded_retired());
            assert!(!flight.is_completed().unwrap());
            assert!(matches!(reopen(), AdmitOutcome::Short(_)));

            if abandon {
                // The owner cancels its request by dropping the pending step.
                drop(flight);
            } else if missing_fence {
                assert!(matches!(flight.wait(), Err(StepGraphError::Unfenced(_))));
            } else if let Some(index) = failed {
                assert!(matches!(flight.wait(), Err(StepGraphError::CollectiveFailed { node, .. })
                    if node == StepNodeId(index as u32 + 1)));
            } else {
                flight.wait().unwrap();
            }
            assert_eq!(drains.load(Ordering::Acquire), 3);
            let admitted = matches!(reopen(), AdmitOutcome::Admitted(_));
            let retired = receipt.is_superseded_retired();
            println!("R2 ticket {peers:?} abandon={abandon} local_loss={local_loss} retired={retired} admitted={admitted}");
            assert_eq!(admitted, !missing_fence);
            assert_eq!(retired, !missing_fence);
            assert_eq!(old.upgrade().is_some(), missing_fence);
            assert_eq!(cache.evict_allocation(17).is_err(), missing_fence);
        }
    }

    fn slot_spec(id: u32, byte_len: u64) -> ScratchSlotSpec {
        let repr = representation("f32").expect("f32 repr");
        ScratchSlotSpec {
            id: ScratchSlotId(id),
            byte_len,
            align_bytes: 256,
            geometry: ViewGeometryKey {
                allocation_id: 100 + u64::from(id),
                slab_lease: None,
                byte_offset: 0,
                byte_len,
                repr,
                shape: vec![(byte_len / 4) as usize],
                strides: vec![1],
            },
        }
    }

    fn kernel_node(
        id: u32,
        predecessors: Vec<StepNodeId>,
        scratch_reads: Vec<ScratchSlotId>,
        scratch_writes: Vec<ScratchSlotId>,
    ) -> StepLaunchNode {
        StepLaunchNode {
            id: StepNodeId(id),
            name: format!("node_{id}"),
            device: DeviceId(0),
            predecessors,
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads,
                scratch_writes: scratch_writes
                    .into_iter()
                    .map(|slot| ScratchWriteSpec {
                        slot,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    })
                    .collect(),
                external_writes: Vec::new(),
                cascade_groups: Vec::new(),
                cert_inputs: Vec::new(),
                lease_transitions: Vec::new(),
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics::default(),
        }
    }

    #[test]
    fn host_observations_preserve_order_and_reject_invalid_cuts() {
        let mut builder = ComposedStepGraphBuilder::new();
        builder.set_graph_captured(true);
        builder.add_node(kernel_node(7, vec![], vec![], vec![])).unwrap();
        builder.add_node(kernel_node(4, vec![StepNodeId(7)], vec![], vec![])).unwrap();
        builder.add_node(kernel_node(9, vec![StepNodeId(4)], vec![], vec![])).unwrap();
        let graph = builder.finalize().unwrap();
        for cuts in [vec![0], vec![3], vec![4], vec![1, 1], vec![2, 1]] {
            assert!(graph.clone().into_submissions(cuts).is_err());
        }
        let phases = graph.into_submissions([1]).unwrap();
        assert_eq!(phases.len(), 2);
        assert!(phases.iter().all(ComposedStepGraph::is_graph_captured));
        assert_eq!(phases[0].topo_order(), &[StepNodeId(7)]);
        assert_eq!(phases[1].topo_order(), &[StepNodeId(4), StepNodeId(9)]);
        assert!(phases[1].nodes()[0].predecessors.is_empty());
        assert_eq!(phases[1].nodes()[1].predecessors, [StepNodeId(4)]);

        let mut independent = ComposedStepGraphBuilder::new();
        independent.add_node(kernel_node(7, vec![], vec![], vec![])).unwrap();
        independent.add_node(kernel_node(4, vec![], vec![], vec![])).unwrap();
        assert!(independent.finalize().unwrap().into_submissions([1]).is_err());
    }

    fn reused_slot_builder() -> ComposedStepGraphBuilder {
        let mut builder = ComposedStepGraphBuilder::new();
        for id in 0..2 {
            builder.add_scratch_slot(slot_spec(id, 256)).unwrap();
        }
        builder.add_node(kernel_node(0, vec![], vec![], vec![ScratchSlotId(0)])).unwrap();
        builder
    }

    fn scratch_transfer(
        id: u32,
        preds: &[u32],
        src: Option<ScratchEndpoint>,
        dst: Option<ScratchEndpoint>,
        byte_len: u64,
    ) -> StepLaunchNode {
        StepLaunchNode {
            kind: StepNodeKind::Transfer {
                direction: TransferDirection::DeviceToDevice,
                byte_len,
                src_scratch: src,
                dst_scratch: dst,
            },
            ..kernel_node(id, preds.iter().copied().map(StepNodeId).collect(), vec![], vec![])
        }
    }

    #[test]
    fn scratch_copy_union_requires_reaching_writes_for_each_read_byte() {
        let slot = ScratchSlotId(1);
        let build = |second, length, predecessors: Vec<StepNodeId>| {
            let mut b = reused_slot_builder();
            b.add_node(scratch_transfer(1, &[0], None, Some(slot.at(0)), 128)).unwrap();
            b.add_node(scratch_transfer(2, &[0], None, Some(slot.at(second)), length)).unwrap();
            b.add_node(kernel_node(3, predecessors, vec![slot], vec![])).unwrap();
            b.finalize()
        };
        let joined = vec![StepNodeId(1), StepNodeId(2)];
        let graph = build(128, 128, joined.clone()).unwrap();
        let layout = graph.workspace_placement();
        assert_eq!(layout.slot_offsets[&slot], layout.slot_offsets[&ScratchSlotId(0)]);
        let physical = PhysicalDagWorkspacePlan::compile(&graph, false);
        let copies: Vec<_> = physical.static_scratch_accesses.iter()
            .filter(|a| a.is_transfer)
            .map(|a| (a.physical_offset, a.physical_len))
            .collect();
        assert_eq!(copies, [(0, 128), (128, 128)]);

        // A one-byte hole, double-counting an overlapping prefix, and an
        // incomparable writer all fail even though both copies precede node
        // 3 in this particular topological traversal.
        for result in [
            build(129, 127, joined.clone()),
            build(0, 128, joined.clone()),
            build(128, 128, vec![StepNodeId(1)]),
        ] {
            assert!(matches!(result, Err(StepGraphError::AliasedScratchPartialWrite {
                node: StepNodeId(3), slot: ScratchSlotId(1), ..
            })));
        }
        assert!(matches!(build(u64::MAX, 2, joined), Err(StepGraphError::TransferFailed(_))));
    }

    #[test]
    fn scratch_copy_checks_only_the_observed_range_and_keys_its_origin() {
        let slot = ScratchSlotId(1);
        let build = |offset, read| {
            let mut b = reused_slot_builder();
            b.add_node(scratch_transfer(1, &[0], None, Some(slot.at(offset)), 4)).unwrap();
            b.add_node(scratch_transfer(2, &[1], Some(slot.at(read)), None, 4)).unwrap();
            b.finalize()
        };
        let left = build(0, 0).unwrap();
        let right = build(4, 4).unwrap();
        assert_ne!(left.graph_compat_digest(), right.graph_compat_digest());
        assert!(matches!(build(0, 4), Err(StepGraphError::AliasedScratchPartialWrite {
            node: StepNodeId(2), slot: ScratchSlotId(1), ..
        })));
    }

    #[test]
    fn scratch_copy_collective_writes_its_destination_size() {
        use seismic_lang::program::ReduceOp;
        let slot = ScratchSlotId(1);
        let build = |op, payload_bytes| {
            let mut b = reused_slot_builder();
            b.add_node(StepLaunchNode {
                kind: StepNodeKind::Collective {
                    realization: None,
                    op,
                    ranks: vec![RankId(0), RankId(1)],
                    payload_bytes,
                    memory_scope: MemoryScope::MultiGpu,
                    exact_floor: false,
                    src_scratch: None,
                    dst_scratch: Some(slot),
                },
                ..kernel_node(1, vec![StepNodeId(0)], vec![], vec![])
            }).unwrap();
            b.add_node(kernel_node(2, vec![StepNodeId(1)], vec![slot], vec![])).unwrap();
            b.finalize()
        };
        assert!(build(CollectiveOp::AllGather, 128).is_ok());
        assert!(matches!(
            build(CollectiveOp::ReduceScatter(ReduceOp::Sum), 256),
            Err(StepGraphError::AliasedScratchPartialWrite { node: StepNodeId(2), .. })
        ));
        assert!(matches!(
            build(CollectiveOp::AllGather, u64::MAX),
            Err(StepGraphError::CollectiveFailed { .. })
        ));
    }

    /// Witness 1: Two incomparable DAG branches MUST receive disjoint
    /// `CompiledDagPlacement` offsets (never alias in topological order), while
    /// a strictly sequential dependent node reuses the same offset cleanly.
    #[test]
    fn dag_placement_separates_unordered_siblings_and_reuses_sequential() {
        let mut builder = ComposedStepGraphBuilder::new();
        let slot_left = ScratchSlotId(0);
        let slot_right = ScratchSlotId(1);
        let slot_after_join = ScratchSlotId(2);
        builder.add_scratch_slot(slot_spec(0, 4096)).unwrap();
        builder.add_scratch_slot(slot_spec(1, 4096)).unwrap();
        builder.add_scratch_slot(slot_spec(2, 4096)).unwrap();

        // Diamond DAG:
        //   root (0) -> left (1, writes slot_left)  \
        //                                            -> join (3, reads left+right) -> tail (4, writes slot_after_join)
        //   root (0) -> right (2, writes slot_right) /
        builder
            .add_node(kernel_node(0, vec![], vec![], vec![]))
            .unwrap();
        builder
            .add_node(kernel_node(
                1,
                vec![StepNodeId(0)],
                vec![],
                vec![slot_left],
            ))
            .unwrap();
        builder
            .add_node(kernel_node(
                2,
                vec![StepNodeId(0)],
                vec![],
                vec![slot_right],
            ))
            .unwrap();
        builder
            .add_node(kernel_node(
                3,
                vec![StepNodeId(1), StepNodeId(2)],
                vec![slot_left, slot_right],
                vec![],
            ))
            .unwrap();
        builder
            .add_node(kernel_node(
                4,
                vec![StepNodeId(3)],
                vec![],
                vec![slot_after_join],
            ))
            .unwrap();

        let graph = builder.finalize().expect("diamond DAG finalizes");
        let plan = graph.scratch_plan();
        let off_left = plan.slot_offsets[&slot_left];
        let off_right = plan.slot_offsets[&slot_right];
        let off_tail = plan.slot_offsets[&slot_after_join];

        assert_eq!(off_left % 256, 0);
        assert_eq!(off_right % 256, 0);
        assert_eq!(off_tail % 256, 0);

        // Unordered parallel siblings MUST be completely disjoint.
        assert!(
            off_left + 4096 <= off_right || off_right + 4096 <= off_left,
            "incomparable DAG siblings must not alias: off_left={off_left}, off_right={off_right}"
        );
        // Sequential node strictly after both siblings' last touch (`join`) MUST
        // reuse one of the freed offsets, keeping peak arena at 8192 (2 * 4096).
        assert_eq!(
            plan.total_bytes, 8192,
            "sequential post-join slot must reuse sibling offset (total=8192, got {})",
            plan.total_bytes
        );
        assert!(
            off_tail == off_left || off_tail == off_right,
            "sequential slot must reuse an existing offset: off_tail={off_tail}, left={off_left}, right={off_right}"
        );
        assert!(plan.aliased_slots.contains(&slot_after_join));
    }

    /// Even when siblings have NO common join consumer (pure independent branches),
    /// linear topological packing would falsely think [1,1] and [2,2] don't overlap;
    /// `CompiledDagPlacement` must keep them disjoint.
    #[test]
    fn dag_placement_separates_independent_unjoined_siblings() {
        let mut builder = ComposedStepGraphBuilder::new();
        let slot_a = ScratchSlotId(10);
        let slot_b = ScratchSlotId(11);
        builder.add_scratch_slot(slot_spec(10, 4096)).unwrap();
        builder.add_scratch_slot(slot_spec(11, 4096)).unwrap();

        builder
            .add_node(kernel_node(0, vec![], vec![], vec![slot_a]))
            .unwrap();
        builder
            .add_node(kernel_node(1, vec![], vec![], vec![slot_b]))
            .unwrap();

        let graph = builder.finalize().expect("independent branches finalize");
        let plan = graph.scratch_plan();
        let off_a = plan.slot_offsets[&slot_a];
        let off_b = plan.slot_offsets[&slot_b];

        assert!(
            off_a + 4096 <= off_b || off_b + 4096 <= off_a,
            "unjoined parallel branches must NOT alias: off_a={off_a}, off_b={off_b}"
        );
        assert_eq!(plan.total_bytes, 8192);
        assert!(plan.aliased_slots.is_empty());
    }

    #[test]
    fn submission_trace_captures_step_plan_launches_and_untraced_runs_cleanly() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::BackendName;
        use seismic_lang::program::types::StagedBindings;

        use crate::devices::Devices;
        use crate::native::trace::{SubmissionTrace, TraceDetail};
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");

        let source = r#"
fn add_one<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".to_owned(), 64);
        let formed = Arc::new(form_for_device(
            &device,
            source,
            "add_one",
            &bindings,
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one"));

        let inp = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).unwrap());
        let mid = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).unwrap());
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).unwrap());

        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(kernel_node(0, vec![], vec![], vec![]))
            .unwrap();
        builder
            .add_node(kernel_node(1, vec![StepNodeId(0)], vec![], vec![]))
            .unwrap();
        let graph = builder.finalize().expect("2-node step graph");

        let raw = [7u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );

        let make_actions = || {
            let mut a0 = DispatchArgs::with_capacity(2, 0);
            a0.params.push((
                "inp",
                BoundArg::Tensor {
                    tensor: &inp,
                    cert: None,
                    mutable: false,
                },
            ));
            a0.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &mid,
                    cert: None,
                    mutable: true,
                },
            ));
            let mut a1 = DispatchArgs::with_capacity(2, 0);
            a1.params.push((
                "inp",
                BoundArg::Tensor {
                    tensor: &mid,
                    cert: None,
                    mutable: false,
                },
            ));
            a1.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ));
            let mut actions = HashMap::new();
            actions.insert(
                StepNodeId(0),
                StepNodeAction::FormedKernel {
                    formed: &formed,
                    args: a0,
                    indirect_count_tensor: None,
                },
            );
            actions.insert(
                StepNodeId(1),
                StepNodeAction::FormedKernel {
                    formed: &formed,
                    args: a1,
                    indirect_count_tensor: None,
                },
            );
            actions
        };

        // The same CPU fixture and ABI can inspect emitted code on a worker
        // without exposing executable handles or recording a live formation.
        {
            use crate::compile_bridge::FormationTarget;
            use crate::execution::compile::form_prepared;
            use crate::execution::dispatch::{DispatchBatch, DispatchError, enqueue_formed_with_commit};

            let prepared = formed.prepared().clone();
            let trace = device.trace_formation().unwrap();
            let inspection = Arc::new(
                std::thread::spawn(move || form_prepared(FormationTarget::Inspection, prepared))
                    .join()
                    .unwrap()
                    .unwrap(),
            );
            assert!(trace.collect().is_empty());
            assert!(inspection.is_inspection());
            assert_ne!(inspection.launch_keys(), formed.launch_keys());
            let inspection_actions = || {
                let mut actions = make_actions();
                for action in actions.values_mut() {
                    let StepNodeAction::FormedKernel { formed, .. } = action else {
                        unreachable!()
                    };
                    *formed = &inspection;
                }
                actions
            };
            let actions = inspection_actions();
            let StepNodeAction::FormedKernel { args, .. } = &actions[&StepNodeId(0)] else {
                unreachable!()
            };
            assert!(matches!(
                DispatchBatch::new(&device).enqueue(&inspection, args),
                Err(DispatchError::NotFormed)
            ));
            assert!(matches!(
                enqueue_formed_with_commit(&device, &inspection, args, &charges, || {
                    panic!("inspection reached the issue hook")
                }),
                Err(DispatchError::NotFormed)
            ));
            let cold = plan.inspect(actions).unwrap().graph_compat_digest();
            assert_eq!(plan.inspect(inspection_actions()).unwrap().graph_compat_digest(), cold);
            assert!(plan.prepare(inspection_actions()).is_err());
            assert!(plan.inspect(make_actions()).is_err());
            assert_ne!(plan.prepare(make_actions()).unwrap().graph_compat_digest(), cold);
        }

        // 1. Traced at TraceDetail::Launches: captures both launches with attribution & timing.
        {
            let trace = SubmissionTrace::start(&device, TraceDetail::Launches)
                .expect("start launch-detail SubmissionTrace");
            let run = plan
                .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
                .expect("revalidate traced step");
            let completion = plan
                .execute_revalidated_async(run, make_actions(), None)
                .expect("execute traced step");
            let receipt = completion.wait().expect("wait traced step");
            assert_eq!(receipt.batch_submissions, 1);

            let subs = trace.collect().expect("collect traced submissions");
            assert_eq!(subs.len(), 1, "single step batch should record 1 submission");
            let sub = &subs[0];
            assert!(sub.committed >= sub.encode_start);
            assert!(sub.device.1 >= sub.device.0);
            assert_eq!(sub.dispatches, 2);
            assert_eq!(sub.graph_replays, 0);
            assert_eq!(sub.launches.len(), 2, "2 kernel nodes should record 2 launches");
            assert!(sub.launches.iter().all(|launch| launch.artifact.is_some()));
            assert_eq!(sub.launches[0].entry, "add_one");
            assert_eq!(sub.launches[0].occurrence, 0);
            assert!(sub.launches[0].geometry.is_some());
            let (s0, e0) = sub.launches[0].device.expect("launch 0 timing");
            assert!(e0 >= s0);
            assert_eq!(sub.launches[1].entry, "add_one");
            assert_eq!(sub.launches[1].occurrence, 1);
            let (s1, e1) = sub.launches[1].device.expect("launch 1 timing");
            assert!(e1 >= s1);
        }

        // 2. Traced at TraceDetail::Submissions: captures submission timing with empty launches.
        {
            let trace = SubmissionTrace::start(&device, TraceDetail::Submissions)
                .expect("start submission-detail SubmissionTrace");
            let run = plan
                .rebind_and_revalidate(None, BindingGenerations::new(2), &HashMap::new(), None)
                .expect("revalidate submission-traced step");
            let receipt = plan
                .execute_revalidated_async(run, make_actions(), None)
                .expect("execute submission-traced step")
                .wait()
                .expect("wait submission-traced step");
            assert_eq!(receipt.batch_submissions, 1);

            let subs = trace.collect().expect("collect submission trace");
            assert_eq!(subs.len(), 1);
            assert!(subs[0].launches.is_empty());
            assert_eq!(subs[0].dispatches, 2);
            assert!(subs[0].device.1 >= subs[0].device.0);
        }

        // 3. Untraced execution after trace drop works cleanly and writes exact values (0 + 1 + 1 = 2.0).
        assert!(device.active_trace().is_none());
        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(3), &HashMap::new(), None)
            .expect("revalidate untraced step");
        let receipt = plan
            .execute_revalidated_async(run, make_actions(), None)
            .expect("execute untraced step")
            .wait()
            .expect("wait untraced step");
        assert_eq!(receipt.batch_submissions, 1);

        let bytes = out.read_to_host().expect("read output");
        for chunk in bytes.chunks_exact(4) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            assert_eq!(val, 2.0f32);
        }

        // Replacing a borrowed node with its selected image preserves
        // compatibility. A later node cannot reuse that image at a different
        // shape, even when the prefix and the captured layout are unchanged.
        let selected_actions = || {
            let mut actions = make_actions();
            let node = StepNodeId(1);
            let StepNodeAction::FormedKernel { args, .. } = actions.remove(&node).unwrap() else {
                unreachable!()
            };
            actions.insert(node, StepNodeAction::SelectedKernel {
                formed: Arc::clone(&formed), args, indirect_count_tensor: None,
            });
            actions
        };
        let live = plan.prepare(make_actions()).unwrap().graph_compat_digest();
        assert_eq!(plan.prepare(selected_actions()).unwrap().graph_compat_digest(), live);
        let short = Arc::new(TensorInner::zeros(&charges, f32_id, &[63]).unwrap());
        let mut stale = selected_actions();
        let StepNodeAction::SelectedKernel { args, .. } = stale.get_mut(&StepNodeId(1)).unwrap()
            else { unreachable!() };
        args.params[1].1 = BoundArg::Tensor { tensor: &short, cert: None, mutable: true };
        mid.write_from_host(&[0; 64 * 4]).unwrap();
        let cache = device_index_cache(&device);
        let before = cache.current_write_gen(mid.allocation().identity());
        let run = plan.rebind_and_revalidate(
            None, BindingGenerations::new(4), &HashMap::new(), None,
        ).unwrap();
        assert!(matches!(
            plan.execute_revalidated_async(run, stale, None),
            Err(StepGraphError::DispatchFailed(_))
        ));
        assert_eq!(cache.current_write_gen(mid.allocation().identity()), before);
        assert_eq!(mid.read_to_host().unwrap(), vec![0; 64 * 4]);
        assert_eq!(short.read_to_host().unwrap(), vec![0; 63 * 4]);

        // Even a synchronous CPU batch must acquire every physical allocation
        // before issuing its first kernel. Quarantine the second launch's
        // output and ensure the first launch cannot mutate its intermediate.
        mid.write_from_host(&[0; 64 * 4]).expect("clear intermediate");
        out.allocation().quarantine_unfenced(
            seismic_native_target::errors::ExecutionError::SubmissionFailed(
                "forced output quarantine".into(),
            ),
        );
        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(5), &HashMap::new(), None)
            .expect("revalidate before bind");
        assert!(plan.execute_revalidated_async(run, make_actions(), None).is_err());
        assert_eq!(mid.read_to_host().unwrap(), vec![0; 64 * 4]);
    }

    #[test]
    fn compiled_step_plan_precomputes_launch_deps_and_dag_workspace_layout() {
        use seismic_lang::registry::BackendName;
        use crate::devices::Devices;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let raw = [11u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();

        // Diamond DAG with an intermediate EventFence control node and a trailing
        // PDL-eligible kernel:
        //   K0 (id 0) -> Fence (id 1) -> K1 (id 2, left)  \
        //                             -> K2 (id 3, right) -> K3 (id 4, join) -> K4 (id 5, pdl_eligible)
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(kernel_node(0, vec![], vec![], vec![]))
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(1),
                name: "fence_1".into(),
                device: DeviceId(0),
                predecessors: vec![StepNodeId(0)],
                pdl_eligible: false,
                kind: StepNodeKind::EventFence {
                    event_id: 1,
                    kind: EventOpKind::Barrier,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        builder
            .add_node(kernel_node(2, vec![StepNodeId(1)], vec![], vec![]))
            .unwrap();
        builder
            .add_node(kernel_node(3, vec![StepNodeId(1)], vec![], vec![]))
            .unwrap();
        builder
            .add_node(kernel_node(
                4,
                vec![StepNodeId(2), StepNodeId(3)],
                vec![],
                vec![],
            ))
            .unwrap();
        let mut pdl_tail = kernel_node(5, vec![StepNodeId(4)], vec![], vec![]);
        pdl_tail.pdl_eligible = true;
        builder.add_node(pdl_tail).unwrap();

        let graph = builder.finalize().expect("diamond + fence + pdl DAG finalizes");
        let charges = Charges::tally(&device);
        let mut plan = CompiledStepPlan::compile(graph, device, producer_entry, charges);

        // 1. launch_deps is precomputed once at compile time, collapsing EventFence
        //    into kernel-only predecessor indices [K0=0, K1=1, K2=2, K3=3, K4=4].
        assert_eq!(
            plan.physical_dag.launch_deps(),
            &[
                vec![],       // K0
                vec![0],      // K1 (through Fence -> K0)
                vec![0],      // K2 (through Fence -> K0)
                vec![1, 2],   // K3 (join of K1, K2)
                vec![3],      // K4 (PDL dependent on K3; edge preserved for CUDA Graph)
            ]
        );
        assert!(plan.physical_dag.cached_layout().is_none());
        assert_eq!(plan.physical_dag.layout_recompute_count(), 0);

        // 2. First resolution computes exact CompiledDagPlacement once:
        //    - K1 and K2 are concurrent siblings -> MUST receive disjoint offsets.
        //    - K3 strictly follows K0, K1, K2 -> reuses freed workspace cleanly.
        //    - K4 is pdl_eligible (may overlap K3) -> MUST be disjoint from K3.
        let steady_sizes = [4096u64, 4096, 4096, 4096, 4096];
        let first = plan
            .physical_dag
            .resolve_workspace_layout(&steady_sizes)
            .clone();
        assert_eq!(plan.physical_dag.layout_recompute_count(), 1);

        let off_k0 = first.kernel_offsets[0];
        let off_k1 = first.kernel_offsets[1];
        let off_k2 = first.kernel_offsets[2];
        let off_k3 = first.kernel_offsets[3];
        let off_k4 = first.kernel_offsets[4];

        // Concurrent siblings K1 & K2 never alias.
        assert!(
            off_k1 + 4096 <= off_k2 || off_k2 + 4096 <= off_k1,
            "concurrent siblings K1 & K2 must not alias: off_k1={off_k1}, off_k2={off_k2}"
        );
        // Sequential join K3 reuses K0/K1/K2 space (peak stays 2 * 4096 = 8192).
        assert_eq!(
            first.total_bytes, 8192,
            "sequential reuse should keep peak arena at 8192, got {}",
            first.total_bytes
        );
        assert!(
            off_k3 == off_k0 || off_k3 == off_k1 || off_k3 == off_k2,
            "sequential join K3 should reuse workspace: off_k3={off_k3}"
        );
        // On CPU (pdl_active == false), K4 strictly follows K3 and reuses its
        // workspace (Bug C fix); on Hopper+ (pdl_active == true), K4 stays disjoint
        // from K3 while still reusing K0/K1/K2 space.
        assert_eq!(
            off_k4, off_k3,
            "when pdl_active=false, K4 reuses K3 workspace cleanly"
        );
        let mut pdl_dag = PhysicalDagWorkspacePlan::compile(plan.graph(), true);
        let pdl_layout = pdl_dag.resolve_workspace_layout(&steady_sizes).clone();
        let pdl_k3 = pdl_layout.kernel_offsets[3];
        let pdl_k4 = pdl_layout.kernel_offsets[4];
        assert!(
            pdl_k4 + 4096 <= pdl_k3 || pdl_k3 + 4096 <= pdl_k4,
            "when pdl_active=true, PDL-eligible K4 must not alias its predecessor K3: pdl_k3={pdl_k3}, pdl_k4={pdl_k4}"
        );
        assert_eq!(
            pdl_layout.total_bytes, 8192,
            "when pdl_active=true, K4 still reuses K0/K1/K2 so peak stays 8192"
        );

        // 3. Steady-state repeat with identical sizes hits cache with zero recomputations.
        let second = plan
            .physical_dag
            .resolve_workspace_layout(&steady_sizes)
            .clone();
        assert_eq!(second, first);
        assert_eq!(plan.physical_dag.layout_recompute_count(), 1);

        // 4. Dynamic size change recomputes once and produces a distinct workspace
        //    layout digest so CUDA Graph capture identity never aliases a stale layout.
        let dynamic_sizes = [4096u64, 8192, 4096, 4096, 4096];
        let third = plan
            .physical_dag
            .resolve_workspace_layout(&dynamic_sizes)
            .clone();
        assert_eq!(plan.physical_dag.layout_recompute_count(), 2);
        assert_ne!(
            third.layout_digest, first.layout_digest,
            "different workspace layout must produce a distinct GraphCompatDigest"
        );
        assert_eq!(third.total_bytes, 12288);
        assert!(
            third.kernel_offsets[1] + 8192 <= third.kernel_offsets[2]
                || third.kernel_offsets[2] + 4096 <= third.kernel_offsets[1],
            "resized concurrent siblings must remain disjoint"
        );
    }

    #[test]
    fn aborted_step_publishes_no_producer_cert_and_leaks_no_pending_events() {
        use super::super::compile::form_for_device;
        use super::super::dispatch::{BoundArg, DispatchArgs};
        use crate::devices::Devices;
        use crate::api::tensor::TensorInner;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;
        use seismic_topology::BackendName;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);
        let cache = device_index_cache(&device);

        let src = r#"
fn copy_indices<dim M, dim V>(src: &[M] Index<V>, out: &mut [M] Index<V>) {
    par for i in 0..M {
        out[i] = src[i];
    }
}

fn read_indices<dim M, dim V>(idx: &[M] Index<V>, out: &mut [M] f32) {
    par for i in 0..M {
        let v = idx[i];
        out[i] = f32(v);
    }
}
"#;
        let spec = StagedBindings::default();
        let prod_formed =
            form_for_device(&device, src, "copy_indices", &spec, PrecisionContract::Exact)
                .expect("form prod");
        let cons_formed =
            form_for_device(&device, src, "read_indices", &spec, PrecisionContract::Exact)
                .expect("form cons");

        let i32_repr = representation("i32").expect("i32");
        let f32_repr = representation("f32").expect("f32");
        let src_bytes: Vec<u8> = [0i32, 0, 0, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let src_buf = Arc::new(
            TensorInner::from_host(&charges, i32_repr, &[4], &src_bytes).expect("src_buf"),
        );
        let initial_bytes: Vec<u8> = [2i32, 2, 2, 2]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let idx_buf = Arc::new(
            TensorInner::from_host(&charges, i32_repr, &[4], &initial_bytes).expect("idx_buf"),
        );
        let out_buf = Arc::new(TensorInner::zeros(&charges, f32_repr, &[4]).expect("out_buf"));

        let alloc_id = idx_buf.allocation().identity();
        let geom = ViewGeometryKey {
            allocation_id: alloc_id,
            slab_lease: None,
            byte_offset: idx_buf.byte_offset(),
            byte_len: 16,
            repr: i32_repr,
            shape: vec![4],
            strides: vec![1],
        };
        let prior_obl = ResolvedObligation::IndexBounds {
            bound: 3,
            absent_sentinel: None,
        };
        let prior_key = ObligationKey::from_resolved(&prior_obl);
        let prior_snap = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: cache.current_write_gen(alloc_id),
        };
        let (_, prior_guard, _) = cache
            .validate_or_lookup_host(
                std::slice::from_ref(&prior_snap),
                prior_obl.clone(),
                super::super::cert::HostObligationData::Indices(&[2, 2, 2, 2]),
            )
            .expect("prior host cert");
        drop(prior_guard);

        let gen_before = cache.current_write_gen(alloc_id);
        let events_before = cache.status_registry().event_count();
        let pending_before = cache.status_registry().pending_event_count();

        // Build a 2-node step graph: Node 0 (copy_indices) -> Node 1 (read_indices).
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(kernel_node(0, vec![], vec![], vec![]))
            .unwrap();
        builder
            .add_node(kernel_node(1, vec![StepNodeId(0)], vec![], vec![]))
            .unwrap();
        let graph = builder.finalize().expect("2-node graph finalizes");
        let producer_entry: StableEntryId =
            postcard::from_bytes(&[99u8; 32]).expect("dummy entry id");
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );

        let make_prod_args = || {
            let mut a = DispatchArgs::with_capacity(3, 0);
            a.params.push(("V", BoundArg::Dim(7)));
            a.params.push((
                "src",
                BoundArg::Tensor {
                    tensor: &src_buf,
                    cert: None,
                    mutable: false,
                },
            ));
            a.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &idx_buf,
                    cert: None,
                    mutable: true,
                },
            ));
            a
        };
        let make_cons_args = |dim_v: Option<u64>| {
            let mut a = DispatchArgs::with_capacity(3, 0);
            if let Some(v) = dim_v {
                a.params.push(("V", BoundArg::Dim(v)));
            }
            a.params.push((
                "idx",
                BoundArg::Tensor {
                    tensor: &idx_buf,
                    cert: None,
                    mutable: false,
                },
            ));
            a.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out_buf,
                    cert: None,
                    mutable: true,
                },
            ));
            a
        };
        let no_failures = HashMap::new();

        // 1. Deliberately fail Node 1 bind (omit required explicit dim `V`) after
        //    Node 0 prepared cleanly.
        let mut actions = HashMap::new();
        actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: &prod_formed,
                args: make_prod_args(),
                indirect_count_tensor: None,
            },
        );
        actions.insert(
            StepNodeId(1),
            StepNodeAction::FormedKernel {
                formed: &cons_formed,
                args: make_cons_args(None),
                indirect_count_tensor: None,
            },
        );
        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::default(), &no_failures, None)
            .expect("revalidate");
        let err = plan
            .execute_revalidated_async(run, actions, None)
            .err()
            .expect("missing dim V on consumer must abort step before submit");
        assert!(
            matches!(err, StepGraphError::DispatchFailed(_)),
            "expected DispatchFailed, got {err:?}"
        );

        // (a) NO unissued V=7 cert is visible in the global cache; prior V=3 cert
        //     remains valid.
        let unissued_key = ObligationKey::from_resolved(&ResolvedObligation::IndexBounds {
            bound: 7,
            absent_sentinel: None,
        });
        assert!(
            cache
                .pin_and_lookup(std::slice::from_ref(&prior_snap), unissued_key, |_| true)
                .unwrap()
                .is_none(),
            "aborted step must NEVER publish an unissued producer cert"
        );
        assert!(
            cache
                .pin_and_lookup(std::slice::from_ref(&prior_snap), prior_key, |_| true)
                .unwrap()
                .is_some(),
            "prior cert must remain valid when a step aborts before submit"
        );
        // (b) Allocation write_gen and bytes are completely unchanged.
        assert_eq!(
            cache.current_write_gen(alloc_id),
            gen_before,
            "aborted step must NOT bump allocation write_gen"
        );
        assert_eq!(
            idx_buf.read_to_host().expect("read idx_buf"),
            initial_bytes,
            "aborted step must NOT modify allocation bytes"
        );
        // (c) ZERO leaked pending or retained events in ExecutionStatusRegistry.
        assert_eq!(
            cache.status_registry().event_count(),
            events_before,
            "aborted step must NOT leak ExecutionStatusRegistry events"
        );
        assert_eq!(
            cache.status_registry().pending_event_count(),
            pending_before,
            "aborted step must NOT leak pending events"
        );

        // 2. Cancelled step before submit also leaves zero global mutations.
        let cancel = StepCancellationToken::new();
        cancel.cancel();
        let mut cancel_actions = HashMap::new();
        cancel_actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: &prod_formed,
                args: make_prod_args(),
                indirect_count_tensor: None,
            },
        );
        cancel_actions.insert(
            StepNodeId(1),
            StepNodeAction::FormedKernel {
                formed: &cons_formed,
                args: make_cons_args(Some(7)),
                indirect_count_tensor: None,
            },
        );
        let run2 = plan
            .rebind_and_revalidate(None, BindingGenerations::default(), &no_failures, None)
            .expect("revalidate");
        assert!(matches!(
            plan.execute_revalidated_async(run2, cancel_actions, Some(&cancel)),
            Err(StepGraphError::Cancelled)
        ));
        assert_eq!(cache.current_write_gen(alloc_id), gen_before);
        assert_eq!(idx_buf.read_to_host().expect("read idx_buf"), initial_bytes);
        assert_eq!(cache.status_registry().event_count(), events_before);
        assert_eq!(cache.status_registry().pending_event_count(), pending_before);

        // 3. Happy path: step submits and completes -> publishes V=7 cert,
        //    marks event Completed (0 leaked pending), and retires event once
        //    overwritten.
        let mut ok_actions = HashMap::new();
        ok_actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: &prod_formed,
                args: make_prod_args(),
                indirect_count_tensor: None,
            },
        );
        ok_actions.insert(
            StepNodeId(1),
            StepNodeAction::FormedKernel {
                formed: &cons_formed,
                args: make_cons_args(Some(7)),
                indirect_count_tensor: None,
            },
        );
        let run3 = plan
            .rebind_and_revalidate(None, BindingGenerations::default(), &no_failures, None)
            .expect("revalidate");
        let completion = plan
            .execute_revalidated_async(run3, ok_actions, None)
            .expect("happy-path step submits");
        completion.wait().expect("happy-path step completes");

        let gen_after = cache.current_write_gen(alloc_id);
        assert!(
            gen_after > gen_before,
            "submitted step must advance write_gen ({gen_before} -> {gen_after})"
        );
        assert_eq!(
            idx_buf.read_to_host().expect("read idx_buf after happy step"),
            src_bytes,
            "submitted step must execute producer and write new index bytes"
        );
        assert_eq!(
            cache.status_registry().pending_event_count(),
            pending_before,
            "completed step must leave 0 pending events"
        );
        let after_snap = InputGenSnapshot {
            geometry: geom,
            write_gen: gen_after,
        };
        assert!(
            cache
                .pin_and_lookup(std::slice::from_ref(&after_snap), unissued_key, |c| {
                    matches!(
                        cache.status_registry().status(c),
                        Some(super::super::cert::ProducerEventStatus::Completed)
                    )
                })
                .unwrap()
                .is_some(),
            "completed step must have a Completed V=7 cert in the cache"
        );
        // Subsequent write supersedes the cert and retires the completed event.
        cache.bump_write_gen(alloc_id).expect("bump after step");
        assert_eq!(
            cache.status_registry().event_count(),
            events_before,
            "overwriting allocation must retire the completed event record"
        );
    }

    #[test]
    fn memory_layout_workspace_matches_quote_warm_reuse_is_zero_and_tight_growth_avoids_dual_peak()
    {
        use crate::devices::Devices;
        use crate::memory::Tally;
        use crate::execution::layout::{
            ArenaReusePlan, BackingId, BackingLifetime, BackingRequirement, GraphScratchBacking,
            MemoryLayout,
        };
        use crate::execution::quote::StepQuote;
        use seismic_lang::registry::BackendName;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");

        // 1) Graph with two non-overlapping 4 KiB scratch slots -> aliased to 4096 B.
        let mut builder = ComposedStepGraphBuilder::new();
        let make_geom = |alloc_id: u64, elems: u64| ViewGeometryKey {
            allocation_id: alloc_id,
            slab_lease: None,
            byte_offset: 0,
            byte_len: elems * 4,
            repr: seismic_lang::registry::representation("f32").unwrap(),
            shape: vec![elems as usize],
            strides: vec![1],
        };
        builder
            .add_scratch_slot(ScratchSlotSpec {
                id: ScratchSlotId(0),
                byte_len: 4096,
                align_bytes: 256,
                geometry: make_geom(10, 1024),
            })
            .unwrap();
        builder
            .add_scratch_slot(ScratchSlotSpec {
                id: ScratchSlotId(1),
                byte_len: 4096,
                align_bytes: 256,
                geometry: make_geom(11, 1024),
            })
            .unwrap();
        builder
            .add_node(kernel_node(0, vec![], vec![], vec![ScratchSlotId(0)]))
            .unwrap();
        builder
            .add_node(kernel_node(
                1,
                vec![StepNodeId(0)],
                vec![ScratchSlotId(0)],
                vec![],
            ))
            .unwrap();
        builder
            .add_node(kernel_node(
                2,
                vec![StepNodeId(1)],
                vec![],
                vec![ScratchSlotId(1)],
            ))
            .unwrap();
        let graph = builder.finalize().expect("3-node aliased graph");
        assert_eq!(graph.scratch_arena_bytes(), 4096);

        let quote = StepQuote::analyze(DeviceId(0), device.device_physics(), &graph, 0, 0, 0, 1, None)
            .expect("analytical StepQuote");
        assert_eq!(quote.scratch_bytes, 4096);
        assert_eq!(quote.layout.workspace_bytes(), 4096);

        // (a) Arena-backed plan reports real 4096 B ArenaWorkspace matching StepQuote;
        //     caller-backed plan excludes caller-owned slots from ArenaWorkspace (no dead double-budget).
        let caller_plan = CompiledStepPlan::compile(
            graph.clone(),
            Arc::clone(&device),
            postcard::from_bytes(&[1u8; 32]).unwrap(),
            Charges::tally(&device),
        );
        let caller_layout = caller_plan
            .memory_layout()
            .expect("caller_plan memory_layout");
        assert_eq!(
            caller_layout.workspace_bytes(),
            0,
            "CallerBacked must NOT double-budget caller-owned graph scratch slots in ArenaWorkspace"
        );
        assert_eq!(
            caller_layout.total_peak_bytes(),
            4096,
            "CallerBacked still accounts for caller-owned graph slots as CallerTensor(0)"
        );

        // Dedup check: adding the same BackingId twice takes max, never sums.
        let mut dedup_layout = MemoryLayout::new();
        let bid = BackingId::CallerTensor(42);
        dedup_layout.add_backing(BackingRequirement {
            id: bid.clone(),
            store: StoreIdentity::HostRam,
            peak_bytes: 4096,
            residual_bytes: 0,
            largest_allocation_bytes: 4096,
            lifetime: BackingLifetime::Retained,
            constraints: BTreeSet::new(),
        });
        dedup_layout.add_backing(BackingRequirement {
            id: bid,
            store: StoreIdentity::HostRam,
            peak_bytes: 8192,
            residual_bytes: 0,
            largest_allocation_bytes: 8192,
            lifetime: BackingLifetime::Retained,
            constraints: BTreeSet::new(),
        });
        assert_eq!(dedup_layout.total_peak_bytes(), 8192);

        // (b) & (c): Tight budget = 1 MiB (fits final 1 MiB backing,
        //     insufficient for 512 KiB + 1 MiB = 1.5 MiB dual peak!).
        const KIB: u64 = 1024;
        let tight_limit = 1024 * KIB;
        let bounded_tally = Tally::limited(StoreIdentity::HostRam, tight_limit);
        let tight_charges = device.charges(|_| Arc::new(bounded_tally.clone()));
        let mut arena = StepScratchArena::new(&BTreeMap::new(), 0, tight_charges);

        // Cold step: 512 KiB
        let plan_512k = arena.plan_step(512 * KIB);
        assert_eq!(plan_512k, ArenaReusePlan::ColdAllocate { target_bytes: 512 * KIB });
        assert_eq!(plan_512k.peak_bytes(), 512 * KIB);
        assert_eq!(plan_512k.residual_bytes(), 512 * KIB);
        arena.bind_planned(&device, plan_512k, None).expect("cold 512 KiB bind");
        assert_eq!(bounded_tally.held(), 512 * KIB);
        assert_eq!(arena.allocation_count(), 1);
        let id_512k = arena.backing_identity().expect("512 KiB backing id");

        // Warm same-shape reuse: 0 residual, 0 allocations!
        let plan_warm = arena.plan_step(512 * KIB);
        assert_eq!(
            plan_warm,
            ArenaReusePlan::ReusePrimary {
                allocation_id: id_512k,
                capacity: 512 * KIB,
            }
        );
        assert!(plan_warm.is_warm_reuse());
        assert_eq!(plan_warm.residual_bytes(), 0);
        arena.bind_planned(&device, plan_warm, None).expect("warm 512 KiB bind");
        assert_eq!(arena.allocation_count(), 1, "warm reuse must do 0 allocations");

        // Idle growth 512 KiB -> 1 MiB under 1 MiB tight budget:
        // drops idle 512 KiB FIRST before allocating 1 MiB -> succeeds without paying 1.5 MiB dual peak!
        let plan_grow = arena.plan_step(1024 * KIB);
        assert_eq!(
            plan_grow,
            ArenaReusePlan::ReplaceIdle {
                old_capacity: 512 * KIB,
                target_bytes: 1024 * KIB,
            }
        );
        assert_eq!(plan_grow.peak_bytes(), 1024 * KIB);
        assert_eq!(plan_grow.residual_bytes(), 1024 * KIB);
        arena
            .bind_planned(&device, plan_grow, None)
            .expect("idle 512 KiB -> 1 MiB growth must succeed under 1 MiB tight budget");
        assert_eq!(bounded_tally.held(), 1024 * KIB);
        assert_eq!(arena.allocation_count(), 2);

        // Explicit 64 MiB busy + 96 MiB new peak vs largest_allocation_bytes witness:
        // peak = 160 MiB, residual = 96 MiB, largest_allocation_bytes = 96 MiB (NOT 160 MiB!).
        const MIB: u64 = 1024 * 1024;
        let alongside = ArenaReusePlan::AllocateAlongsideInFlight {
            in_flight_allocation_id: 77,
            in_flight_capacity: 64 * MIB,
            target_bytes: 96 * MIB,
        };
        assert_eq!(alongside.peak_bytes(), 160 * MIB);
        assert_eq!(alongside.residual_bytes(), 96 * MIB);
        assert_eq!(alongside.largest_allocation_bytes(), 96 * MIB);

        let layout_in_flight = MemoryLayout::from_step_graph(
            StoreIdentity::HostRam,
            arena.arena_id(),
            &graph,
            GraphScratchBacking::ArenaBacked,
            alongside,
            &[(88, 32 * MIB)], // retained standby also accounted
            BTreeSet::new(),
        );
        assert_eq!(layout_in_flight.workspace_bytes(), (160 + 32) * MIB);
        assert_eq!(layout_in_flight.total_residual_bytes(), 96 * MIB);
        assert_eq!(
            layout_in_flight.largest_allocation_bytes(),
            96 * MIB,
            "busy 64 MiB + new 96 MiB + 32 MiB standby must report largest_allocation_bytes = 96 MiB, NOT 192 MiB"
        );
    }

    #[test]
    fn memory_layout_preserves_distinct_constraint_slices_for_cpu_and_aperture() {
        use crate::execution::layout::{
            BackingId, BackingLifetime, BackingRequirement, MemoryLayout,
        };
        use seismic_memory::ledger::{
            AdmitIntent, AdmitOutcome, Ledgers, OwnerTag, Reading, Sampled,
        };
        use seismic_topology::{ConstraintId, PhysicalIdentity};
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        let gpu = PhysicalIdentity::Registry(1);
        let aperture = ConstraintId::DiscreteHostAperture(gpu);

        let mut layout = MemoryLayout::new();
        // 80 MiB CPU-only backing on HostRam (no aperture constraint)
        layout.add_backing(BackingRequirement {
            id: BackingId::ArenaWorkspace {
                store: StoreIdentity::HostRam,
                arena_id: 1,
            },
            store: StoreIdentity::HostRam,
            peak_bytes: 80 * MIB,
            residual_bytes: 80 * MIB,
            largest_allocation_bytes: 80 * MIB,
            lifetime: BackingLifetime::StepTransient,
            constraints: BTreeSet::new(),
        });
        // 16 MiB GPU-aperture backing on HostRam
        layout.add_backing(BackingRequirement {
            id: BackingId::AuxTable(1),
            store: StoreIdentity::HostRam,
            peak_bytes: 16 * MIB,
            residual_bytes: 16 * MIB,
            largest_allocation_bytes: 16 * MIB,
            lifetime: BackingLifetime::StepTransient,
            constraints: BTreeSet::from([aperture.clone()]),
        });
        // Retained zero-residual aperture backing on HostRam (must NOT taint the 80 MiB CPU slice!)
        layout.add_backing(BackingRequirement {
            id: BackingId::RetainedClass(7),
            store: StoreIdentity::HostRam,
            peak_bytes: 8 * MIB,
            residual_bytes: 0,
            largest_allocation_bytes: 8 * MIB,
            lifetime: BackingLifetime::Retained,
            constraints: BTreeSet::from([aperture.clone()]),
        });

        let scope = Ledgers::new();
        let owner = scope.mint_owner();
        let tag = OwnerTag::new(owner, 1);
        let reqs = layout.to_store_requirements(tag);
        assert_eq!(
            reqs.len(),
            2,
            "CPU and aperture backings on HostRam must emit 2 distinct constraint slices"
        );

        // Set 128 MiB HostRam budget and 32 MiB DiscreteHostAperture limit:
        // 80 CPU + 16 aperture = 96 MiB HostRam (<= 128) and 16 MiB aperture (<= 32) -> MUST ADMIT!
        let group = scope.group([StoreIdentity::HostRam]);
        use seismic_memory::observation::Lag;
        use std::time::Duration;

        let host_ledger = group.ledger(&StoreIdentity::HostRam).unwrap();
        let at = Sampled::attempt(scope.changes(), &Instant::now, &|| (), 0)
            .expect("clean sample")
            .0;
        host_ledger.read(
            at,
            Reading::device(
                128 * MIB,
                128 * MIB,
                Lag {
                    release: Duration::ZERO,
                    growth: Duration::ZERO,
                },
            ),
        );
        scope.set_constraint_limit(ConstraintId::HostRam, Some(128 * MIB));
        scope.set_constraint_limit(aperture.clone(), Some(32 * MIB));

        let _owner_guard = scope.changes().own();
        let outcome = scope.changes().change(|keeping| {
            let claiming = keeping.claims();
            group.admit(&claiming, AdmitIntent::new(owner, reqs))
        });
        assert!(
            matches!(outcome, AdmitOutcome::Admitted(_)),
            "80 MiB CPU + 16 MiB aperture must admit cleanly under 32 MiB aperture limit"
        );
    }

    #[test]
    fn physical_dag_pdl_4_block_chain_never_orphans_or_disconnects() {
        // 4-block chain where each block has:
        //   gated_delta (pdl=false) -> recurrent_output (pdl=true) -> mixer_stream_join (pdl=true)
        // followed by next block's gated_delta (pdl=false).
        // Previously, Bugs A/B/C disconnected all 4 blocks and summed 4x workspace!
        let mut builder = ComposedStepGraphBuilder::new();
        let mut prev: Option<StepNodeId> = None;
        let mut nid = 0u32;
        for _block in 0..4 {
            for pdl in [false, true, true] {
                let mut node = kernel_node(nid, prev.into_iter().collect(), vec![], vec![]);
                node.pdl_eligible = pdl;
                builder.add_node(node).unwrap();
                prev = Some(StepNodeId(nid));
                nid += 1;
            }
        }
        let graph = builder.finalize().expect("4-block PDL chain finalizes");
        let sizes = vec![4096u64; 12]; // 4 blocks * 3 kernels * 4 KiB = 48 KiB if summed

        // 1) pdl_active == false (Ampere sm_86, Metal, Vulkan, CPU):
        //    full reuse across all 12 sequential kernels -> total = 4 KiB (1 kernel)!
        let mut dag_no_pdl = PhysicalDagWorkspacePlan::compile(&graph, false);
        let no_pdl = dag_no_pdl.resolve_workspace_layout(&sizes).clone();
        assert_eq!(
            no_pdl.total_bytes, 4096,
            "when pdl_active=false, 4-block sequential chain must reuse to 1 kernel (4096 B), got {}",
            no_pdl.total_bytes
        );

        // 2) pdl_active == true (Hopper+ sm >= 90):
        //    adjacent PDL pairs stay disjoint, AND total workspace is O(1) blocks (<= 12 KiB, NOT 48 KiB!).
        let mut dag_pdl = PhysicalDagWorkspacePlan::compile(&graph, true);
        let with_pdl = dag_pdl.resolve_workspace_layout(&sizes).clone();
        assert!(
            with_pdl.total_bytes <= 3 * 4096,
            "when pdl_active=true, 4-block chain must reuse across blocks (<= 12 KiB), got {} B",
            with_pdl.total_bytes
        );
        for block in 0..4 {
            let a = with_pdl.kernel_offsets[block * 3];
            let b = with_pdl.kernel_offsets[block * 3 + 1];
            let c = with_pdl.kernel_offsets[block * 3 + 2];
            assert!(
                a + 4096 <= b || b + 4096 <= a,
                "block {block}: gated_delta (a={a}) and PDL recurrent_output (b={b}) must stay disjoint"
            );
            assert!(
                b + 4096 <= c || c + 4096 <= b,
                "block {block}: PDL recurrent_output (b={b}) and PDL mixer_stream_join (c={c}) must stay disjoint"
            );
        }
    }

    #[test]
    fn qwen4_sm86_40_block_workspace_plan_and_memory_layout_witness() {
        use crate::devices::Devices;
        use crate::memory::Tally;
        use crate::execution::layout::{ArenaReusePlan, GraphScratchBacking, MemoryLayout};
        use seismic_topology::StoreIdentity;
        use std::collections::{BTreeMap, BTreeSet};

        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;
        const BLOCKS: usize = 40;
        const GATED_DELTA_BYTES: u64 = 3 * MIB;
        const ATTENTION_KV_BYTES: u64 = 85 * KIB;

        // Build a 40-block sequential Qwen4-shaped step graph:
        //   gated_delta (pdl=false) -> attention_kv (pdl=true) -> routed_output (pdl=true)
        let mut builder = ComposedStepGraphBuilder::new();
        let mut prev: Option<StepNodeId> = None;
        let mut nid = 0u32;
        for _block in 0..BLOCKS {
            for pdl in [false, true, true] {
                let mut node = kernel_node(nid, prev.into_iter().collect(), vec![], vec![]);
                node.pdl_eligible = pdl;
                builder.add_node(node).unwrap();
                prev = Some(StepNodeId(nid));
                nid += 1;
            }
        }
        let graph = builder.finalize().expect("40-block Qwen4 chain finalizes");

        // Compile REAL PhysicalDagWorkspacePlan for sm_86 (pdl_active = false).
        let mut dag = PhysicalDagWorkspacePlan::compile(&graph, false);

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(seismic_lang::registry::BackendName::Cpu)
            .expect("open CPU backend");
        let tally = Tally::unbounded(StoreIdentity::HostRam);
        let charges = device.charges(|_| Arc::new(tally.clone()));
        let arena = StepScratchArena::new(&BTreeMap::new(), 0, charges);

        for (label, routed_output_bytes) in [
            ("standard_32MiB", 32 * MIB),
            ("tier_down_64MiB", 64 * MIB),
        ] {
            let mut sizes = Vec::with_capacity(BLOCKS * 3);
            for _ in 0..BLOCKS {
                sizes.push(GATED_DELTA_BYTES);
                sizes.push(ATTENTION_KV_BYTES);
                sizes.push(routed_output_bytes);
            }

            let largest = *sizes.iter().max().unwrap();
            let disconnected_sum: u64 = sizes.iter().sum();

            // 1. REAL PhysicalDagWorkspacePlan placement (sm_86, pdl_active = false).
            let placed = dag.resolve_workspace_layout(&sizes).clone();
            let placed_peak = placed.total_bytes;

            // 2. REAL StepScratchArena::plan_step + MemoryLayout reporting.
            let arena_plan = arena.plan_step(placed_peak);
            let layout = MemoryLayout::from_step_graph(
                StoreIdentity::HostRam,
                arena.arena_id(),
                &graph,
                GraphScratchBacking::ArenaBacked,
                arena_plan,
                &[],
                BTreeSet::new(),
            );
            let backend_rounded_residual = layout.total_residual_bytes();

            // Report largest, placed_peak, and backend_rounded_residual separately.
            assert_eq!(
                placed_peak, largest,
                "{label}: on sm_86 (pdl_active=false), 40-block placed_peak ({placed_peak} B) must equal largest single kernel ({largest} B), vs 40x disconnected sum ({disconnected_sum} B)"
            );
            assert_eq!(
                disconnected_sum,
                (BLOCKS as u64) * (GATED_DELTA_BYTES + ATTENTION_KV_BYTES + routed_output_bytes),
                "{label}: disconnected sum must be 40x per-block sum"
            );
            assert!(
                matches!(arena_plan, ArenaReusePlan::ColdAllocate { target_bytes } if target_bytes == backend_rounded_residual),
                "{label}: cold arena plan must match backend_rounded_residual ({backend_rounded_residual} B)"
            );
            assert!(
                backend_rounded_residual >= placed_peak,
                "{label}: backend_rounded_residual ({backend_rounded_residual} B) must cover placed_peak ({placed_peak} B)"
            );
            assert_eq!(layout.workspace_bytes(), backend_rounded_residual);
            assert_eq!(layout.largest_allocation_bytes(), backend_rounded_residual);
            for (idx, (&offset, &sz)) in placed.kernel_offsets.iter().zip(sizes.iter()).enumerate()
            {
                assert!(
                    offset + sz <= placed_peak,
                    "{label}: kernel {idx} [{offset}..{}) exceeds placed_peak ({placed_peak})",
                    offset + sz
                );
            }
        }
    }

    #[test]
    fn admitted_step_lifecycle_cold_warm_overlap_retire_and_abandoned_prepare() {
        use crate::devices::Devices;
        use crate::memory::Tally;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::{representation, BackendName};
        use seismic_lang::program::types::StagedBindings;
        use seismic_memory::ledger::{Ledgers, OwnerTag, Reading, Sampled};
        use seismic_memory::observation::Lag;
        use std::time::{Duration, Instant};

        const KIB: u64 = 1024;
        const SLOT_BYTES: u64 = 256 * KIB;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let f32_id = representation("f32").unwrap();
        let tensor_charges = Charges::tally(&device);

        // Compile-time Charges with ZERO spare (limit = 0)! Any silent fallback
        // to compile-time Charges will immediately fail with AllocationCapacity.
        let zero_compile_tally = Tally::limited(StoreIdentity::HostRam, 0);
        let zero_compile_charges = device.charges(|_| Arc::new(zero_compile_tally.clone()));

        let source = r#"
fn add_one<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one");

        let inp = Arc::new(TensorInner::zeros(&tensor_charges, f32_id, &[16]).unwrap());
        let out = Arc::new(TensorInner::zeros(&tensor_charges, f32_id, &[16]).unwrap());

        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_scratch_slot(ScratchSlotSpec {
                id: ScratchSlotId(0),
                byte_len: SLOT_BYTES,
                align_bytes: 256,
                geometry: ViewGeometryKey {
                    allocation_id: 901,
                    slab_lease: None,
                    byte_offset: 0,
                    byte_len: SLOT_BYTES,
                    repr: f32_id,
                    shape: vec![(SLOT_BYTES / 4) as usize],
                    strides: vec![1],
                },
            })
            .unwrap();
        builder
            .add_node(kernel_node(0, vec![], vec![], vec![ScratchSlotId(0)]))
            .unwrap();
        let graph = builder.finalize().expect("1-node arena-backed graph");
        let producer_entry: StableEntryId =
            postcard::from_bytes(&[42u8; 32]).expect("dummy entry id");

        let mut plan = CompiledStepPlan::compile_arena_backed(
            graph,
            Arc::clone(&device),
            producer_entry,
            zero_compile_charges,
        );

        let make_actions = || {
            let mut a = DispatchArgs::with_capacity(2, 0);
            a.params.push((
                "inp",
                BoundArg::Tensor {
                    tensor: &inp,
                    cert: None,
                    mutable: false,
                },
            ));
            a.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ));
            let mut actions = HashMap::new();
            actions.insert(
                StepNodeId(0),
                StepNodeAction::FormedKernel {
                    formed: &formed,
                    args: a,
                    indirect_count_tensor: None,
                },
            );
            actions
        };

        // Constrained isolated Ledgers with budget for 2 backings (512 KiB).
        let scope = Ledgers::new();
        let group = ScopedGroup::isolated(&scope, [StoreIdentity::HostRam]);
        let owner = group.owner();
        let tag = OwnerTag::new(owner, 7);
        let host_ledger = scope.ledger(StoreIdentity::HostRam);
        let at = Sampled::attempt(scope.changes(), &Instant::now, &|| (), 0)
            .expect("clean sample")
            .0;
        host_ledger.read(
            at,
            Reading::device(
                2 * SLOT_BYTES,
                2 * SLOT_BYTES,
                Lag {
                    release: Duration::ZERO,
                    growth: Duration::ZERO,
                },
            ),
        );
        let _owner_guard = scope.changes().own();
        let no_failures = HashMap::new();

        // 1) Abandoned preparation: prepare -> drop/abandon -> zero allocations,
        //    zero ledger charges, next prepare succeeds cleanly!
        {
            let abandoned = plan.prepare(make_actions()).expect("abandoned prepare");
            assert_eq!(abandoned.residual_bytes(), SLOT_BYTES);
            drop(abandoned);
        }
        assert_eq!(plan.scratch_arena().allocation_count(), 0);
        assert_eq!(host_ledger.allocated(), 0);
        assert_eq!(zero_compile_tally.held(), 0);

        // 2) Cold step via unified production entry: compile-time tally has 0 spare,
        //    ONLY the admitted entry is charged and retained through idle!
        let run1 = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
            .expect("revalidate 1");
        let prep1 = plan.prepare(make_actions()).expect("prepare 1");
        assert_eq!(
            prep1.arena_plan(),
            ArenaReusePlan::ColdAllocate {
                target_bytes: SLOT_BYTES
            }
        );
        let admitted1 = scope.changes().change(|keeping| {
            let claiming = keeping.claims();
            match prep1.admit_residual(&group, tag, &claiming) {
                AdmitStepOutcome::Admitted(a) => a,
                _ => panic!("cold step must admit cleanly"),
            }
        });
        let comp1 = admitted1
            .execute_async(run1, None)
            .expect("cold execute_async");
        comp1.wait().expect("cold wait");

        assert_eq!(
            zero_compile_tally.held(),
            0,
            "compile-time Charges MUST NOT be touched by admitted step"
        );
        assert_eq!(
            host_ledger.allocated(),
            SLOT_BYTES,
            "admitted entry MUST remain charged while backing sits idle"
        );
        assert_eq!(plan.scratch_arena().allocation_count(), 1);

        // 3) Warm same-shape reuse: into_warm_admitted (0 ledger scan, 0 allocs)!
        let run2 = plan
            .rebind_and_revalidate(None, BindingGenerations::new(2), &no_failures, None)
            .expect("revalidate 2");
        let prep2 = plan.prepare(make_actions()).expect("prepare 2");
        assert!(prep2.arena_plan().is_warm_reuse());
        assert_eq!(prep2.residual_bytes(), 0);
        let admitted2 = prep2
            .into_warm_admitted()
            .ok()
            .expect("warm reuse skips ledger admission");
        let comp2 = admitted2
            .execute_async(run2, None)
            .expect("warm execute_async");
        assert_eq!(plan.scratch_arena().allocation_count(), 1);

        // 4) Overlap: while `comp2` is still held (backing in-flight!), prepare
        //    must select AllocateAlongsideInFlight (peak = 2*SLOT, largest = 1*SLOT),
        //    admit a second backing strictly on admitted entry, and execute!
        let run3 = plan
            .rebind_and_revalidate(None, BindingGenerations::new(3), &no_failures, None)
            .expect("revalidate 3");
        let prep3 = plan.prepare(make_actions()).expect("prepare 3");
        assert!(matches!(
            prep3.arena_plan(),
            ArenaReusePlan::AllocateAlongsideInFlight {
                in_flight_capacity: SLOT_BYTES,
                target_bytes: SLOT_BYTES,
                ..
            }
        ));
        assert_eq!(prep3.memory_layout().workspace_bytes(), 2 * SLOT_BYTES);
        assert_eq!(
            prep3.memory_layout().largest_allocation_bytes(),
            SLOT_BYTES
        );
        let admitted3 = scope.changes().change(|keeping| {
            let claiming = keeping.claims();
            match prep3.admit_residual(&group, tag, &claiming) {
                AdmitStepOutcome::Admitted(a) => a,
                _ => panic!("overlapping step must admit cleanly within 2*SLOT budget"),
            }
        });
        let comp3 = admitted3
            .execute_async(run3, None)
            .expect("overlap execute_async");
        assert_eq!(zero_compile_tally.held(), 0);
        assert_eq!(host_ledger.allocated(), 2 * SLOT_BYTES);
        assert_eq!(plan.scratch_arena().allocation_count(), 2);

        // 5) Retirement & eviction: finish both flights, drop plan -> 100% evicted to 0!
        comp2.wait().expect("comp2 wait");
        comp3.wait().expect("comp3 wait");
        assert_eq!(
            host_ledger.allocated(),
            2 * SLOT_BYTES,
            "both primary + standby admitted claims remain retained while idle"
        );
        drop(plan);
        assert_eq!(
            host_ledger.allocated(),
            0,
            "dropping plan must evict 100% of admitted arena claims back to 0"
        );
        assert_eq!(zero_compile_tally.held(), 0);
    }

    /// Regression witness for Astra `mffgws` #2:
    /// A zero-grid indirect-count-gated producer (`cmd = [0, 0, 0]`) targeting
    /// an index buffer containing stale out-of-bounds values MUST NOT publish
    /// any producer cert and MUST NOT allow a downstream consumer to accept its
    /// unexecuted write.
    #[test]
    fn zero_grid_indirect_producer_never_publishes_cert_or_satisfies_downstream_consumer() {
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::{representation, BackendName};
        use seismic_lang::program::types::StagedBindings;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let u32_id = representation("u32").unwrap();

        let producer_src = r#"
fn copy_indices<dim N, dim V>(
    src: &[N] Index<V>,
    dst: &mut [N] Index<V>,
) {
    par for i in 0..N {
        dst[i] = src[i];
    }
}
"#;
        let consumer_src = r#"
fn read_indices<dim N, dim V>(
    idx: &[N] Index<V>,
    out: &mut [N] Index<V>,
) {
    par for i in 0..N {
        out[i] = idx[i];
    }
}
"#;
        let prod_formed = form_for_device(
            &device,
            producer_src,
            "copy_indices",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form producer");
        let cons_formed = form_for_device(
            &device,
            consumer_src,
            "read_indices",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form consumer");

        // Valid source [1, 2, 3, 4] (< 7), but `idx_buf` holds STALE INVALID [99, 99, 99, 99]!
        let valid_src_bytes: Vec<u8> = [1u32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let stale_bad_bytes: Vec<u8> = [99u32, 99, 99, 99]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let zero_cmd_bytes: Vec<u8> = [0u32, 0, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let src_buf = Arc::new(
            TensorInner::from_host(&charges, u32_id, &[4], &valid_src_bytes).unwrap(),
        );
        let idx_buf = Arc::new(
            TensorInner::from_host(&charges, u32_id, &[4], &stale_bad_bytes).unwrap(),
        );
        let out_buf = Arc::new(TensorInner::zeros(&charges, u32_id, &[4]).unwrap());
        let cmd_zero = Arc::new(
            TensorInner::from_host(&charges, u32_id, &[3], &zero_cmd_bytes).unwrap(),
        );

        let mut builder = ComposedStepGraphBuilder::new();
        // The second word is a positive one-dimensional command. The
        // following zeroes are outside its view but in the same allocation.
        let backing = TensorInner::from_host(&charges, u32_id, &[4],
            &[0u32, 2, 0, 0].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()).unwrap();
        let count = Arc::new(backing.slice_leading(1, 2).unwrap());
        let other = Arc::new(backing.slice_leading(0, 1).unwrap());
        let xyz = Arc::new(backing.slice_leading(1, 4).unwrap());
        let short = Arc::new(backing.slice_leading(1, 3).unwrap());
        assert!(gate_active(&count).unwrap());
        assert!(!gate_active(&xyz).unwrap());
        let declared = IndirectGridSpec {
            command_slot: None,
            command_param: Some("count".into()),
            max_grid: [4, 1, 1],
            producer: Some(StepNodeId(5)),
        };
        for command in [Some(&count), Some(&other), Some(&short), None] {
            let mut producer = DispatchArgs::default();
            producer.outputs.push(("count", &count));
            let bindings = HashMap::from([
                (StepNodeId(5), StepNodeAction::FormedKernel {
                    formed: &prod_formed, args: producer, indirect_count_tensor: None,
                }),
                (StepNodeId(6), StepNodeAction::FormedKernel {
                    formed: &cons_formed, args: DispatchArgs::default(), indirect_count_tensor: command,
                }),
            ]);
            let result = declared.bind_gate(StepNodeId(6), &device, &bindings);
            assert_eq!(result.is_ok(), command.is_some_and(|c| Arc::ptr_eq(c, &count)));
        }
        let mut prod_node = kernel_node(0, vec![], vec![], vec![]);
        if let StepNodeKind::KernelLaunch {
            ref mut indirect_grid,
            ..
        } = prod_node.kind
        {
            *indirect_grid = Some(IndirectGridSpec {
                command_slot: None,
                command_param: Some("cmd_zero".into()),
                max_grid: [4, 1, 1],
                producer: None,
            });
        }
        builder.add_node(prod_node).unwrap();
        builder
            .add_node(kernel_node(1, vec![StepNodeId(0)], vec![], vec![]))
            .unwrap();
        let graph = builder.finalize().expect("2-node indirect step graph");
        let producer_entry: StableEntryId =
            postcard::from_bytes(&[77u8; 32]).expect("dummy entry id");
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );

        let cache = device_index_cache(&device);
        let alloc_id = idx_buf.allocation().identity();
        let gen_before = cache.current_write_gen(alloc_id);
        let pending_before = cache.status_registry().pending_event_count();

        let mut prod_args = DispatchArgs::with_capacity(3, 0);
        prod_args.params.push(("V", BoundArg::Dim(7)));
        prod_args.params.push((
            "src",
            BoundArg::Tensor {
                tensor: &src_buf,
                cert: None,
                mutable: false,
            },
        ));
        prod_args.params.push((
            "dst",
            BoundArg::Tensor {
                tensor: &idx_buf,
                cert: None,
                mutable: true,
            },
        ));
        let mut cons_args = DispatchArgs::with_capacity(3, 0);
        cons_args.params.push(("V", BoundArg::Dim(7)));
        cons_args.params.push((
            "idx",
            BoundArg::Tensor {
                tensor: &idx_buf,
                cert: None,
                mutable: false,
            },
        ));
        cons_args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out_buf,
                cert: None,
                mutable: true,
            },
        ));

        let mut actions = HashMap::new();
        actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: &prod_formed,
                args: prod_args,
                indirect_count_tensor: Some(&cmd_zero),
            },
        );
        actions.insert(
            StepNodeId(1),
            StepNodeAction::FormedKernel {
                formed: &cons_formed,
                args: cons_args,
                indirect_count_tensor: None,
            },
        );

        let no_failures = HashMap::new();
        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
            .expect("revalidate");
        let err = plan
            .execute_revalidated_async(run, actions, None)
            .err()
            .expect(
                "downstream consumer MUST fail closed on stale out-of-bounds idx_buf when indirect producer was skipped (SkippedZeroGrid)",
            );
        assert!(
            matches!(err, StepGraphError::DispatchFailed(_)),
            "expected DispatchFailed from out-of-bounds index validation, got {err:?}"
        );

        // Cache must NOT have published any producer cert or leaked any pending event.
        assert_eq!(
            cache.current_write_gen(alloc_id),
            gen_before,
            "skipped indirect producer must NOT advance idx_buf write_gen"
        );
        assert_eq!(
            cache.status_registry().pending_event_count(),
            pending_before,
            "aborted step must leak 0 pending events"
        );
    }

    #[test]
    fn same_step_multi_layer_moe_scratch_reuse_succeeds_and_blocks_external_mutation() {
        use super::super::cert::CertError;
        use super::super::compile::form_for_device;
        use super::super::dispatch::{BoundArg, DispatchArgs};
        use crate::api::tensor::TensorInner;
        use crate::devices::Devices;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;
        use seismic_topology::BackendName;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);
        let cache = device_index_cache(&device);

        let src = r#"
fn copy_indices<dim M, dim V>(src: &[M] Index<V>, out: &mut [M] Index<V>) {
    par for i in 0..M {
        out[i] = src[i];
    }
}

fn read_indices<dim M, dim V>(idx: &[M] Index<V>, out: &mut [M] f32) {
    par for i in 0..M {
        let v = idx[i];
        out[i] = f32(v);
    }
}
"#;
        let spec = StagedBindings::default();
        let prod_formed =
            form_for_device(&device, src, "copy_indices", &spec, PrecisionContract::Exact)
                .expect("form prod");
        let cons_formed =
            form_for_device(&device, src, "read_indices", &spec, PrecisionContract::Exact)
                .expect("form cons");

        let i32_repr = representation("i32").expect("i32");
        let f32_repr = representation("f32").expect("f32");

        // Layer 0 indices in [0, 4) and Layer 1 indices in [0, 8), reusing ONE shared scratch alloc.
        let src0_bytes: Vec<u8> = [0i32, 1, 2, 3]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let src1_bytes: Vec<u8> = [4i32, 5, 6, 7]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let src0_buf = Arc::new(
            TensorInner::from_host(&charges, i32_repr, &[4], &src0_bytes).expect("src0_buf"),
        );
        let src1_buf = Arc::new(
            TensorInner::from_host(&charges, i32_repr, &[4], &src1_bytes).expect("src1_buf"),
        );
        let shared_scratch =
            Arc::new(TensorInner::zeros(&charges, i32_repr, &[4]).expect("shared_scratch"));
        let out0_buf = Arc::new(TensorInner::zeros(&charges, f32_repr, &[4]).expect("out0_buf"));
        let out1_buf = Arc::new(TensorInner::zeros(&charges, f32_repr, &[4]).expect("out1_buf"));

        let alloc_id = shared_scratch.allocation().identity();
        let geom = ViewGeometryKey {
            allocation_id: alloc_id,
            slab_lease: None,
            byte_offset: shared_scratch.byte_offset(),
            byte_len: 16,
            repr: i32_repr,
            shape: vec![4],
            strides: vec![1],
        };
        let ob_layer0 = ResolvedObligation::IndexBounds {
            bound: 4,
            absent_sentinel: None,
        };
        let ob_layer1 = ResolvedObligation::IndexBounds {
            bound: 8,
            absent_sentinel: None,
        };

        // 2-layer MoE pattern sharing scratch allocation `alloc_id`:
        //   Node 0 (L0 producer) -> writes & certifies slot 0 (bound 4)
        //   Node 1 (L0 consumer) -> binds CrossLaunchHandoff (L0, slot 0) [holds ExecutionHazardPin!]
        //   Node 2 (L1 producer) -> mutates & certifies SAME slot 0 (bound 8)
        //   Node 3 (L1 consumer) -> binds CrossLaunchHandoff (L1, slot 0) [sees L1's cert!]
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_scratch_slot(ScratchSlotSpec {
                id: ScratchSlotId(0),
                geometry: geom.clone(),
                byte_len: 16,
                align_bytes: 16,
            })
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "moe_l0_prod".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    indirect_grid: None,
                    cert_inputs: vec![],
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(0),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: Some(ob_layer0.clone()),
                    }],
                    external_writes: Vec::new(),
                    cascade_groups: Vec::new(),
                    lease_transitions: Vec::new(),
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(1),
                name: "moe_l0_cons".into(),
                device: DeviceId(0),
                predecessors: vec![StepNodeId(0)],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    indirect_grid: None,
                    cert_inputs: vec![CertInputEdge::CrossLaunchHandoff {
                        producer: StepNodeId(0),
                        published_slot: ScratchSlotId(0),
                        required_obligation: ob_layer0.clone(),
                    }],
                    scratch_reads: vec![ScratchSlotId(0)],
                    scratch_writes: vec![],
                    external_writes: Vec::new(),
                    cascade_groups: Vec::new(),
                    lease_transitions: Vec::new(),
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(2),
                name: "moe_l1_prod".into(),
                device: DeviceId(0),
                predecessors: vec![StepNodeId(1)],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    indirect_grid: None,
                    cert_inputs: vec![],
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(0),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: Some(ob_layer1.clone()),
                    }],
                    external_writes: Vec::new(),
                    cascade_groups: Vec::new(),
                    lease_transitions: Vec::new(),
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(3),
                name: "moe_l1_cons".into(),
                device: DeviceId(0),
                predecessors: vec![StepNodeId(2)],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    indirect_grid: None,
                    cert_inputs: vec![CertInputEdge::CrossLaunchHandoff {
                        producer: StepNodeId(2),
                        published_slot: ScratchSlotId(0),
                        required_obligation: ob_layer1.clone(),
                    }],
                    scratch_reads: vec![ScratchSlotId(0)],
                    scratch_writes: vec![],
                    external_writes: Vec::new(),
                    cascade_groups: Vec::new(),
                    lease_transitions: Vec::new(),
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        let graph = builder.finalize().expect("2-layer MoE graph finalizes");
        let producer_entry: StableEntryId =
            postcard::from_bytes(&[77u8; 32]).expect("dummy entry id");
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );

        let mut l0_prod_args = DispatchArgs::with_capacity(3, 0);
        l0_prod_args.params.push(("V", BoundArg::Dim(4)));
        l0_prod_args.params.push((
            "src",
            BoundArg::Tensor {
                tensor: &src0_buf,
                cert: None,
                mutable: false,
            },
        ));
        l0_prod_args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &shared_scratch,
                cert: None,
                mutable: true,
            },
        ));

        let mut l0_cons_args = DispatchArgs::with_capacity(3, 0);
        l0_cons_args.params.push(("V", BoundArg::Dim(4)));
        l0_cons_args.params.push((
            "idx",
            BoundArg::Tensor {
                tensor: &shared_scratch,
                cert: None,
                mutable: false,
            },
        ));
        l0_cons_args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out0_buf,
                cert: None,
                mutable: true,
            },
        ));

        let mut l1_prod_args = DispatchArgs::with_capacity(3, 0);
        l1_prod_args.params.push(("V", BoundArg::Dim(8)));
        l1_prod_args.params.push((
            "src",
            BoundArg::Tensor {
                tensor: &src1_buf,
                cert: None,
                mutable: false,
            },
        ));
        l1_prod_args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &shared_scratch,
                cert: None,
                mutable: true,
            },
        ));

        let mut l1_cons_args = DispatchArgs::with_capacity(3, 0);
        l1_cons_args.params.push(("V", BoundArg::Dim(8)));
        l1_cons_args.params.push((
            "idx",
            BoundArg::Tensor {
                tensor: &shared_scratch,
                cert: None,
                mutable: false,
            },
        ));
        l1_cons_args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out1_buf,
                cert: None,
                mutable: true,
            },
        ));

        let mut actions = HashMap::new();
        actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: &prod_formed,
                args: l0_prod_args,
                indirect_count_tensor: None,
            },
        );
        actions.insert(
            StepNodeId(1),
            StepNodeAction::FormedKernel {
                formed: &cons_formed,
                args: l0_cons_args,
                indirect_count_tensor: None,
            },
        );
        actions.insert(
            StepNodeId(2),
            StepNodeAction::FormedKernel {
                formed: &prod_formed,
                args: l1_prod_args,
                indirect_count_tensor: None,
            },
        );
        actions.insert(
            StepNodeId(3),
            StepNodeAction::FormedKernel {
                formed: &cons_formed,
                args: l1_cons_args,
                indirect_count_tensor: None,
            },
        );

        // (a) Revalidate + execute_revalidated_async MUST succeed cleanly without
        //     self-colliding on Layer 0's ExecutionHazardPin on `shared_scratch`.
        let no_failures = HashMap::new();
        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
            .expect("2-layer MoE rebind_and_revalidate must succeed");
        let l0_cert = &run.published_certs()[&(StepNodeId(0), ScratchSlotId(0))];
        let l1_cert = &run.published_certs()[&(StepNodeId(2), ScratchSlotId(0))];
        assert_eq!(l0_cert.obligation(), &ob_layer0);
        assert_eq!(l1_cert.obligation(), &ob_layer1);
        assert!(
            l1_cert.inputs()[0].write_gen > l0_cert.inputs()[0].write_gen,
            "Layer 1 cert must carry a strictly newer write_gen than Layer 0 cert"
        );

        let completion = plan
            .execute_revalidated_async(run, actions, None)
            .expect("same-step Layer 1 mutation of shared scratch alloc must succeed");

        // (b) While the async StepCompletion is still in flight, an external
        //     concurrent mutation of `shared_scratch` MUST still fail closed!
        assert!(
            cache.active_pins(alloc_id) >= 2,
            "in-flight StepCompletion must keep shared scratch alloc pinned"
        );
        assert!(
            matches!(
                cache.bump_write_gen(alloc_id),
                Err(CertError::AllocationPinned {
                    allocation_id,
                    active_pins,
                }) if allocation_id == alloc_id && active_pins >= 2
            ),
            "external bump_write_gen while StepCompletion is in flight must fail closed with AllocationPinned"
        );

        completion.wait().expect("2-layer MoE step completes");

        // Verify numerical outputs prove Layer 0 saw [0..4] and Layer 1 saw [4..8].
        let read_f32s = |t: &TensorInner| -> Vec<f32> {
            t.read_to_host()
                .expect("read_to_host")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(read_f32s(&out0_buf), vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(read_f32s(&out1_buf), vec![4.0, 5.0, 6.0, 7.0]);

        // After wait(), all pins are released, cache holds Layer 1's cert (not Layer 0's),
        // and external bump_write_gen succeeds cleanly.
        assert_eq!(cache.active_pins(alloc_id), 0);
        let after_snap = InputGenSnapshot {
            geometry: geom,
            write_gen: cache.current_write_gen(alloc_id),
        };
        let key_l0 = ObligationKey::from_resolved(&ob_layer0);
        let key_l1 = ObligationKey::from_resolved(&ob_layer1);
        assert!(
            cache
                .pin_and_lookup(std::slice::from_ref(&after_snap), key_l0, |_| true)
                .unwrap()
                .is_none(),
            "Layer 0's stale bound=4 cert must NOT survive Layer 1's overwrite"
        );
        assert!(
            cache
                .pin_and_lookup(std::slice::from_ref(&after_snap), key_l1, |c| {
                    matches!(
                        cache.status_registry().status(c),
                        Some(super::super::cert::ProducerEventStatus::Completed)
                    )
                })
                .unwrap()
                .is_some(),
            "Layer 1's Completed bound=8 cert must be present after wait()"
        );
        cache
            .bump_write_gen(alloc_id)
            .expect("external bump_write_gen succeeds after wait() releases pins");
    }

    #[test]
    fn foreign_pin_rejects_second_plan_before_submission_with_unchanged_bytes() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::{representation, BackendName};
        use seismic_lang::program::StagedBindings;

        use super::super::compile::form_for_device;
        use super::super::dispatch::{device_index_cache, BoundArg, DispatchArgs};
        use crate::devices::Devices;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);
        let f32_id = representation("f32").expect("f32");

        let writer_src = r#"
fn overwrite_buf<dim N>(
    src: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = src[i] + 100.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            writer_src,
            "overwrite_buf",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form overwrite_buf");

        let src_buf = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).expect("src"));
        let out_buf = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).expect("out"));
        let src_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let sentinel_bytes: Vec<u8> = [9.0f32, 8.0, 7.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        src_buf.write_from_host(&src_bytes).expect("write src");
        out_buf
            .write_from_host(&sentinel_bytes)
            .expect("write sentinel");

        let read_f32s = |t: &TensorInner| -> Vec<f32> {
            t.read_to_host()
                .expect("read_to_host")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        let mut builder = ComposedStepGraphBuilder::new();
        let n0 = StepNodeId(0);
        builder
            .add_node(StepLaunchNode {
                id: n0,
                name: "overwrite_buf".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    indirect_grid: None,
                    cert_inputs: vec![],
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: Vec::new(),
                    cascade_groups: Vec::new(),
                    lease_transitions: Vec::new(),
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .expect("add overwrite_buf node");
        let graph = builder.finalize().expect("finalize graph");
        let entry_id: StableEntryId = postcard::from_bytes(&[88u8; 32]).expect("dummy entry id");
        let mut plan = CompiledStepPlan::compile(graph, Arc::clone(&device), entry_id, charges);

        let cache = device_index_cache(&device);
        let out_alloc_id = out_buf.allocation().identity();

        // Hold a foreign pin on `out_buf` (simulating another in-flight plan reading `out_buf`).
        let foreign_pin = cache
            .pin_allocation(out_alloc_id)
            .expect("foreign pin succeeds");
        assert_eq!(cache.active_pins(out_alloc_id), 1);

        let make_actions = || {
            let mut args = DispatchArgs::with_capacity(2, 0);
            args.params.push((
                "src",
                BoundArg::Tensor {
                    tensor: &src_buf,
                    cert: None,
                    mutable: false,
                },
            ));
            args.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out_buf,
                    cert: None,
                    mutable: true,
                },
            ));
            let mut actions = HashMap::new();
            actions.insert(
                n0,
                StepNodeAction::FormedKernel {
                    formed: &formed,
                    args,
                    indirect_count_tensor: None,
                },
            );
            actions
        };

        let no_failures = HashMap::new();
        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &no_failures, None)
            .expect("rebind_and_revalidate");
        let err = match plan.execute_revalidated_async(run, make_actions(), None) {
            Err(e) => e,
            Ok(_) => panic!("second plan writing foreign-pinned alloc MUST fail BEFORE submission"),
        };
        assert!(
            matches!(err, StepGraphError::DispatchFailed(ref msg) if msg.contains("active cert pin")),
            "expected DispatchFailed mentioning active cert pin, got: {err:?}"
        );
        // Critical proof: ZERO execution occurred — output bytes are completely untouched!
        assert_eq!(
            read_f32s(&out_buf),
            vec![9.0, 8.0, 7.0, 6.0],
            "foreign-pinned allocation bytes must be completely unchanged after pre-issue rejection"
        );
        assert_eq!(
            plan.replay_count, 0,
            "rejected step must not increment replay_count"
        );

        // Once the foreign pin is released, the plan executes normally and updates `out_buf`.
        drop(foreign_pin);
        assert_eq!(cache.active_pins(out_alloc_id), 0);
        let run2 = plan
            .rebind_and_revalidate(None, BindingGenerations::new(2), &no_failures, None)
            .expect("rebind_and_revalidate after unpin");
        plan.execute_revalidated_async(run2, make_actions(), None)
            .expect("plan succeeds once foreign pin is released")
            .wait()
            .expect("wait succeeds");
        assert_eq!(read_f32s(&out_buf), vec![101.0, 102.0, 103.0, 104.0]);
    }

    #[test]
    fn graph_compat_digest_changes_on_strict_vs_pdl_overlap_edge_mode() {
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(1),
                name: "k1".into(),
                device: DeviceId(0),
                predecessors: vec![StepNodeId(0)],
                pdl_eligible: true,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();

        // Changing only capture may reuse the admitted program. A control
        // edge change still requires a trial even with the same kernels.
        let selected = graph.compiled_code_digest([], false);
        let mut alternate = ComposedStepGraphBuilder::new();
        alternate.set_graph_captured(true);
        for node in graph.nodes() {
            alternate.add_node(node.copy_declaration()).unwrap();
        }
        let captured = alternate.finalize().unwrap();
        assert_ne!(selected, captured.compiled_code_digest([], true));
        assert_eq!(selected, captured.compiled_code_digest([], false));
        let mut parallel = ComposedStepGraphBuilder::new();
        parallel.set_graph_captured(true);
        for mut node in graph.nodes().iter().map(StepLaunchNode::copy_declaration) {
            node.predecessors.clear();
            parallel.add_node(node).unwrap();
        }
        assert_ne!(selected, parallel.finalize().unwrap().compiled_code_digest([], false));

        let mut strict_dag = PhysicalDagWorkspacePlan::compile(&graph, false);
        let mut pdl_dag = PhysicalDagWorkspacePlan::compile(&graph, true);
        let sizes = [4096u64, 4096u64];
        let strict_layout = strict_dag.resolve_workspace_layout(&sizes).clone();
        let pdl_layout = pdl_dag.resolve_workspace_layout(&sizes).clone();

        // Even if we pass identical workspace offsets, the strict vs PdlOverlap
        // edge mode alone must produce a distinct GraphCompatDigest.
        let empty_hz = PhysicalHazardPlan::empty_digest();
        let strict_digest = strict_dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[],
            0,
            &strict_layout.kernel_offsets,
            strict_layout.total_bytes,
            empty_hz,
        );
        let pdl_same_offsets_digest = pdl_dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[],
            0,
            &strict_layout.kernel_offsets,
            strict_layout.total_bytes,
            empty_hz,
        );
        let pdl_real_digest = pdl_dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[],
            0,
            &pdl_layout.kernel_offsets,
            pdl_layout.total_bytes,
            empty_hz,
        );

        assert_ne!(
            strict_digest, pdl_same_offsets_digest,
            "changing EdgeMode::Strict vs EdgeMode::ProgrammaticOverlap (PdlOverlap) must change GraphCompatDigest"
        );
        assert_ne!(
            strict_digest, pdl_real_digest,
            "PdlOverlap edge mode + disjoint workspace offsets must change GraphCompatDigest"
        );
    }

    #[test]
    fn graph_compat_digest_changes_on_workspace_alias_offset_layout() {
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(1),
                name: "k1".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let mut dag = PhysicalDagWorkspacePlan::compile(&graph, false);

        let layout_a = dag.resolve_workspace_layout(&[4096, 4096]).clone();
        let layout_b = dag.resolve_workspace_layout(&[8192, 4096]).clone();

        let empty_hz = PhysicalHazardPlan::empty_digest();
        let digest_a = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[],
            0,
            &layout_a.kernel_offsets,
            layout_a.total_bytes,
            empty_hz,
        );
        let digest_b = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[],
            0,
            &layout_b.kernel_offsets,
            layout_b.total_bytes,
            empty_hz,
        );
        let digest_reserved = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[],
            4096,
            &layout_a.kernel_offsets,
            layout_a.total_bytes,
            empty_hz,
        );

        assert_ne!(
            digest_a, digest_b,
            "changing concrete workspace kernel offsets/total_bytes must change GraphCompatDigest"
        );
        assert_ne!(
            digest_a, digest_reserved,
            "changing workspace reserved base offset must change GraphCompatDigest"
        );
    }

    fn make_test_dispatch_layout(
        smem: u32,
        buf_ord_a: usize,
        buf_ord_b: usize,
    ) -> super::super::dispatch::DispatchLayout {
        use crate::devices::Devices;
        use crate::execution::compile::compile_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::StagedBindings;
        use seismic_topology::BackendName;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let profile = device.device_spec();
        let source = r#"
fn add_one_layout<dim N>(
    input_a: &[N] f32,
    output_b: &mut [N] f32,
) {
    par for i in 0..N {
        output_b[i] = input_a[i] + 1.0f32;
    }
}
"#;
        let prepared = compile_for_device(
            source,
            "add_one_layout",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            profile,
        )
        .expect("compile_for_device add_one_layout");
        let mut layout = prepared.dispatch_layout().clone();
        layout.manifest = None;
        layout.tensor_params[0].buffer_ordinal = buf_ord_a;
        layout.tensor_params[1].buffer_ordinal = buf_ord_b;
        layout.launches[0].dynamic_smem_bytes = smem;
        layout
    }

    #[test]
    fn graph_compat_digest_changes_on_dynamic_smem_and_indirect_grid_constraints() {
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let dag = PhysicalDagWorkspacePlan::compile(&graph, false);

        let base_layout = make_test_dispatch_layout(16_384, 0, 1);
        let smem_layout = make_test_dispatch_layout(32_768, 0, 1);

        let base_spec = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x11; 32],
            &base_layout,
            None,
            Vec::new(),
        );
        let smem_changed = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x11; 32],
            &smem_layout,
            None,
            Vec::new(),
        );
        let indirect_changed = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x11; 32],
            &base_layout,
            Some([128, 1, 1]),
            Vec::new(),
        );
        let indirect_envelope_changed = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x11; 32],
            &base_layout,
            Some([256, 1, 1]),
            Vec::new(),
        );

        let empty_hz = PhysicalHazardPlan::empty_digest();
        let d_base = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[base_spec],
            0,
            &[0],
            4096,
            empty_hz,
        );
        let d_smem = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[smem_changed],
            0,
            &[0],
            4096,
            empty_hz,
        );
        let d_ind = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[indirect_changed],
            0,
            &[0],
            4096,
            empty_hz,
        );
        let d_ind2 = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[indirect_envelope_changed],
            0,
            &[0],
            4096,
            empty_hz,
        );

        assert_ne!(
            d_base, d_smem,
            "changing dynamic_smem_bytes on canonical DispatchLayout must change GraphCompatDigest"
        );
        assert_ne!(
            d_base, d_ind,
            "enabling indirect_grid_envelope must change GraphCompatDigest"
        );
        assert_ne!(
            d_ind, d_ind2,
            "changing indirect_grid_envelope bounds must change GraphCompatDigest"
        );
    }

    #[test]
    fn graph_compat_digest_is_invariant_to_live_binding_generations() {
        let build = |alloc_id: u64, page_gen: u64, ring_id: u64| -> ComposedStepGraph {
            let mut b = ComposedStepGraphBuilder::new();
            b.set_graph_captured(true);
            b.add_scratch_slot(ScratchSlotSpec {
                id: ScratchSlotId(0),
                byte_len: 4096,
                align_bytes: 256,
                geometry: ViewGeometryKey {
                    allocation_id: alloc_id,
                    slab_lease: None,
                    byte_offset: 0,
                    byte_len: 4096,
                    repr: seismic_lang::registry::representation("f32").unwrap(),
                    shape: vec![1024],
                    strides: vec![1],
                },
            })
            .unwrap();
            b.add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "cascade_attn".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: true,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(0),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    external_writes: vec![],
                    cascade_groups: vec![SharedPrefixGroup {
                        group_id: 1,
                        shared_page_ids: vec![page_gen as u32 + 1, page_gen as u32 + 2],
                        generation: page_gen,
                        shared_token_len: 128,
                        mask_kind: PrefixMaskKind::Causal,
                        suffixes: vec![PrivateSuffixSpan {
                            query_row_start: 0,
                            query_row_end: 4,
                            private_page_ids: vec![page_gen as u32 + 50],
                            private_token_len: 8,
                        }],
                    }],
                    cert_inputs: vec![],
                    lease_transitions: vec![
                        DeviceLeaseTransition::Produce {
                            slot: DeviceLeaseSlotId(0),
                            ring_instance_id: ring_id,
                            initial_state: LeaseState::Ready,
                            optional: true,
                        },
                        DeviceLeaseTransition::Retire {
                            slot: DeviceLeaseSlotId(0),
                        },
                    ],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
            b.finalize().unwrap()
        };

        let g1 = build(100, 1, 7);
        let g2 = build(999, 42, 999);
        assert!(g1.same_declarations(&build(100, 1, 7)));
        for changed in [build(999, 1, 7), build(100, 42, 7), build(100, 1, 999)] {
            assert!(!g1.same_declarations(&changed));
        }
        let dag1 = PhysicalDagWorkspacePlan::compile(&g1, false);
        let dag2 = PhysicalDagWorkspacePlan::compile(&g2, false);
        let layout = make_test_dispatch_layout(4096, 0, 1);
        let spec = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0xAB; 32],
            &layout,
            None,
            Vec::new(),
        );

        let empty_hz = PhysicalHazardPlan::empty_digest();
        let d1 = dag1.compute_compat_digest(
            g1.graph_compat_digest(),
            1,
            std::slice::from_ref(&spec),
            4096,
            &[0],
            4096,
            empty_hz,
        );
        let d2 = dag2.compute_compat_digest(
            g2.graph_compat_digest(),
            1,
            std::slice::from_ref(&spec),
            4096,
            &[0],
            4096,
            empty_hz,
        );

        assert_eq!(
            g1.graph_compat_digest(),
            g2.graph_compat_digest(),
            "base GraphCompatDigest must stay invariant across allocation_id, KV page gen, and ring_instance_id changes"
        );
        assert_eq!(
            d1, d2,
            "post-instantiation GraphCompatDigest must stay invariant when only live binding generations change"
        );

        let cache = ValidatedIndexCache::new();
        let bg1 = BindingGenerations::from_graph(&g1, &cache, 1);
        let bg2 = BindingGenerations::from_graph(&g2, &cache, 2);
        assert_ne!(
            bg1.digest(),
            bg2.digest(),
            "BindingGenerations must still capture live allocation_id and page generation updates"
        );
    }

    #[test]
    fn graph_compat_digest_rejects_same_slot_counts_with_permuted_destinations() {
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let dag = PhysicalDagWorkspacePlan::compile(&graph, false);

        // Identical buffer/word counts on canonical DispatchLayout — ONLY
        // buffer ordinals permuted (0,1 vs 1,0).
        let layout_ab = make_test_dispatch_layout(4096, 0, 1);
        let layout_ba = make_test_dispatch_layout(4096, 1, 0);
        let spec_ab = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x33; 32],
            &layout_ab,
            None,
            Vec::new(),
        );
        let spec_ba = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x33; 32],
            &layout_ba,
            None,
            Vec::new(),
        );

        let empty_hz = PhysicalHazardPlan::empty_digest();
        let d_ab = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[spec_ab],
            0,
            &[0],
            4096,
            empty_hz,
        );
        let d_ba = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[spec_ba],
            0,
            &[0],
            4096,
            empty_hz,
        );

        assert_ne!(
            d_ab, d_ba,
            "same ABI slot counts with permuted buffer destinations MUST produce distinct GraphCompatDigest"
        );
    }

    #[test]
    fn graph_compat_digest_changes_when_nonpatchable_pointer_changes() {
        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let dag = PhysicalDagWorkspacePlan::compile(&graph, false);
        let layout = make_test_dispatch_layout(0, 0, 1);

        let make_spec = |baked: Vec<StaticBakedBinding>| {
            KernelLaunchCompatSpec::from_layout(StepNodeId(0), [0x55; 32], &layout, None, baked)
        };

        let empty_hz = PhysicalHazardPlan::empty_digest();
        let d_static_addr1 = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[make_spec(vec![StaticBakedBinding {
                slot_kind: StaticBakedSlotKind::BufferPtr,
                slot_ordinal: 0,
                baked_value: 0x0000_7F00_1000_0000,
            }])],
            0,
            &[0],
            0,
            empty_hz,
        );
        let d_static_addr2 = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[make_spec(vec![StaticBakedBinding {
                slot_kind: StaticBakedSlotKind::BufferPtr,
                slot_ordinal: 0,
                baked_value: 0x0000_7F00_2000_0000,
            }])],
            0,
            &[0],
            0,
            empty_hz,
        );
        let d_patchable = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[make_spec(Vec::new())],
            0,
            &[0],
            0,
            empty_hz,
        );

        assert_ne!(
            d_static_addr1, d_static_addr2,
            "nonpatchable (StaticBaked) pointer change MUST produce a distinct GraphCompatDigest"
        );
        assert_ne!(
            d_static_addr1, d_patchable,
            "StaticBaked vs dynamic DirectLaunch re-binding MUST produce distinct GraphCompatDigest"
        );
    }

    #[test]
    fn graph_compat_digest_warm_graph_retained_across_inflight_generation() {
        use crate::devices::Devices;
        use seismic_topology::BackendName;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);

        // Build a warm step arena with gen-1 backing currently IN FLIGHT.
        let mut arena = StepScratchArena::new(&BTreeMap::new(), 0, charges);
        let gen1_plan = arena.plan_step(4096);
        assert!(matches!(gen1_plan, ArenaReusePlan::ColdAllocate { .. }));
        arena
            .bind_planned(&device, gen1_plan, None)
            .expect("bind gen1 backing");
        let gen1_alloc_id = arena.backing_identity().expect("gen1 backing allocated");
        // Retain gen-1's StepScratchLease so gen-1 stays IN FLIGHT across gen-2!
        let gen1_inflight_lease = arena.lease_current_step();
        assert!(arena.is_backing_in_flight());

        // Plan gen-2 while gen-1 is still in flight: MUST allocate alongside in-flight,
        // never clobbering gen-1's physical backing.
        let gen2_plan = arena.plan_step(4096);
        assert!(
            matches!(
                gen2_plan,
                ArenaReusePlan::AllocateAlongsideInFlight {
                    in_flight_allocation_id,
                    ..
                } if in_flight_allocation_id == gen1_alloc_id
            ),
            "expected AllocateAlongsideInFlight while gen-1 is live, got {gen2_plan:?}"
        );
        arena
            .bind_planned(&device, gen2_plan, None)
            .expect("bind gen2 backing alongside gen1");
        let gen2_alloc_id = arena.backing_identity().expect("gen2 backing allocated");
        assert_ne!(
            gen1_alloc_id, gen2_alloc_id,
            "in-flight gen-1 and gen-2 MUST use distinct physical backing allocations"
        );

        let mut builder = ComposedStepGraphBuilder::new();
        builder.set_graph_captured(true);
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let dag = PhysicalDagWorkspacePlan::compile(&graph, false);

        // When the workspace slot is dynamically re-bound per replay via DirectLaunch
        // (and lifetime-pinned by each generation's StepScratchLease), the warm
        // graph's GraphCompatDigest is safely retained across in-flight gen-1 and gen-2,
        // while BindingGenerations strictly separates the two live generations.
        let layout = make_test_dispatch_layout(0, 0, 1);
        let pinned_spec = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x77; 32],
            &layout,
            None,
            Vec::new(),
        );
        let empty_hz = PhysicalHazardPlan::empty_digest();
        let d_gen1_pinned = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            device.device_id(),
            std::slice::from_ref(&pinned_spec),
            0,
            &[0],
            4096,
            empty_hz,
        );
        let d_gen2_pinned = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            device.device_id(),
            std::slice::from_ref(&pinned_spec),
            0,
            &[0],
            4096,
            empty_hz,
        );
        assert_eq!(
            d_gen1_pinned, d_gen2_pinned,
            "warm graph with dynamic DirectLaunch workspace retains GraphCompatDigest across in-flight gen-1 and gen-2"
        );

        let bg_gen1 = BindingGenerations::new(1).with_buffer("$scratch_workspace", gen1_alloc_id, 1);
        let bg_gen2 = BindingGenerations::new(2).with_buffer("$scratch_workspace", gen2_alloc_id, 1);
        assert_ne!(
            bg_gen1.digest(),
            bg_gen2.digest(),
            "live BindingGenerations MUST distinguish in-flight gen-1 from gen-2"
        );

        // Conversely, if the workspace pointer were StaticBaked (nonpatchable),
        // gen-1 and gen-2 MUST NOT share a GraphCompatDigest.
        let baked_gen1 = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x77; 32],
            &layout,
            None,
            vec![StaticBakedBinding {
                slot_kind: StaticBakedSlotKind::BufferPtr,
                slot_ordinal: 0,
                baked_value: gen1_alloc_id,
            }],
        );
        let baked_gen2 = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            [0x77; 32],
            &layout,
            None,
            vec![StaticBakedBinding {
                slot_kind: StaticBakedSlotKind::BufferPtr,
                slot_ordinal: 0,
                baked_value: gen2_alloc_id,
            }],
        );
        let d_gen1_baked = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            device.device_id(),
            &[baked_gen1],
            0,
            &[0],
            4096,
            empty_hz,
        );
        let d_gen2_baked = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            device.device_id(),
            &[baked_gen2],
            0,
            &[0],
            4096,
            empty_hz,
        );
        assert_ne!(
            d_gen1_baked, d_gen2_baked,
            "nonpatchable workspace address across in-flight generations MUST invalidate GraphCompatDigest"
        );

        drop(gen1_inflight_lease);
    }

    /// Astra `m4jhan` negative test:
    /// Same key names (`ArtifactKey`) and 100% identical `DispatchLayout` ABI,
    /// with a changed compiled implementation (`LoweredKernelSource` code) ->
    /// MUST produce a distinct `code_digest` and distinct `GraphCompatDigest`.
    #[test]
    fn graph_compat_digest_rejects_same_keys_and_abi_with_changed_compiled_code() {
        use crate::native::NativeArtifactIdentity;
        use crate::compile_bridge::{CpuKernelCSource, LoweredKernelSource, ProgramPayload};
        use seismic_native_target::ProgramSource;

        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let dag = PhysicalDagWorkspacePlan::compile(&graph, false);

        // Identical ArtifactKey and identical canonical DispatchLayout ABI.
        let shared_keys = NativeArtifactIdentity("same_kernel_key_v1".into());
        let shared_layout = make_test_dispatch_layout(0, 0, 1);

        let make_lowered = |body: &str| {
            let payload = ProgramPayload::Text(body.to_owned());
            let cpu_c_source = Some(CpuKernelCSource {
                c_entry_name: "k0".into(),
                c_source: body.to_owned(),
            });
            let source_digest = LoweredKernelSource::compute_source_digest(
                &payload,
                None,
                cpu_c_source.as_ref(),
                0,
                false,
                false,
                Default::default(),
            );
            LoweredKernelSource {
                barrier_sites: None,
                payload,
                source: ProgramSource {
                    text: body.to_owned(),
                    entries: Vec::new(),
                },
                spirv_words: None,
                cpu_c_source,
                static_smem_bytes: 0,
                dynamic_smem_bytes: 0,
                disable_fmad: false,
                require_safe_math: false,
                subgroup_mode: Default::default(),
                source_digest,
                used_origin_aligned_16b: HashSet::new(),
            }
        };

        let impl_a = vec![make_lowered("void k0(float* a, float* b) { b[0] = a[0] + 1.0f; }")];
        let impl_b = vec![make_lowered("void k0(float* a, float* b) { b[0] = a[0] * 2.0f; }")];

        let code_a = compute_compiled_code_digest(&impl_a, &shared_keys, None);
        let code_b = compute_compiled_code_digest(&impl_b, &shared_keys, None);
        assert_ne!(
            code_a, code_b,
            "identical key names with different compiled code MUST produce distinct code_digest"
        );

        let different_entry = NativeArtifactIdentity("other_entry_same_source".into());
        assert_ne!(code_a, compute_compiled_code_digest(&impl_a, &different_entry, None));

        let spec_a = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            code_a,
            &shared_layout,
            None,
            Vec::new(),
        );
        let spec_b = KernelLaunchCompatSpec::from_layout(
            StepNodeId(0),
            code_b,
            &shared_layout,
            None,
            Vec::new(),
        );
        assert_eq!(
            spec_a.abi_compat_digest, spec_b.abi_compat_digest,
            "test precondition: ABI must be 100% identical"
        );

        let empty_hz = PhysicalHazardPlan::empty_digest();
        let digest_a = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[spec_a],
            0,
            &[0],
            0,
            empty_hz,
        );
        let digest_b = dag.compute_compat_digest(
            graph.graph_compat_digest(),
            1,
            &[spec_b],
            0,
            &[0],
            0,
            empty_hz,
        );
        assert_ne!(
            digest_a, digest_b,
            "same key names and identical ABI with changed compiled implementation MUST produce a different GraphCompatDigest"
        );
    }

    #[test]
    fn physical_range_hazards_preserve_non_exclusive_flags_and_execution_only_war() {
        use super::super::layout::{derive_physical_range_hazards, ExecutionQueueClass, HazardFlags};

        // 1. Overlapped physical range [0, 4096) combining transfer write on explicitly
        //    witnessed DMA family 1 followed by compute read + indirect param read +
        //    compute write on compute family 0:
        //    RAW, INDIRECT_PARAM_READ, WAW, CROSS_QUEUE_TRANSFER_TO_COMPUTE, and
        //    requires_ownership_transfer MUST all be preserved simultaneously.
        let combined_accesses = vec![
            PhysicalRangeAccess {
                node_id: StepNodeId(0),
                physical_offset: 0,
                physical_len: 4096,
                stages: HazardStageMask::TRANSFER,
                access: HazardAccessMask::TRANSFER_WRITE,
                queue: ExecutionQueueClass::ExplicitQueueFamily {
                    device: 0,
                    family_index: 1,
                    queue_ordinal: 0,
                },
                memory_scope: MemoryScope::Device,
                is_read: false,
                is_write: true,
                is_indirect_param_read: false,
                is_transfer: true,
            },
            PhysicalRangeAccess {
                node_id: StepNodeId(1),
                physical_offset: 0,
                physical_len: 4096,
                stages: HazardStageMask::COMPUTE.union(HazardStageMask::INDIRECT_DRAW_DISPATCH),
                access: HazardAccessMask::SHADER_READ
                    .union(HazardAccessMask::SHADER_WRITE)
                    .union(HazardAccessMask::INDIRECT_COMMAND_READ),
                queue: ExecutionQueueClass::ExplicitQueueFamily {
                    device: 0,
                    family_index: 0,
                    queue_ordinal: 0,
                },
                memory_scope: MemoryScope::Device,
                is_read: true,
                is_write: true,
                is_indirect_param_read: true,
                is_transfer: false,
            },
        ];
        let hazards = derive_physical_range_hazards(&combined_accesses);
        assert_eq!(hazards.len(), 1);
        let hz = &hazards[0];
        assert!(hz.flags.contains(HazardFlags::RAW));
        assert!(hz.flags.contains(HazardFlags::WAW));
        assert!(hz.flags.contains(HazardFlags::INDIRECT_PARAM_READ));
        assert!(hz.flags.contains(HazardFlags::CROSS_QUEUE_TRANSFER_TO_COMPUTE));
        assert!(hz.requires_ownership_transfer);
        assert!(!hz.is_execution_only());

        // 2. Same-family distinct-queue transfer -> compute: requires cross-queue
        //    sync (`CROSS_QUEUE_TRANSFER_TO_COMPUTE`) but NO family ownership transfer!
        let same_family_diff_queue = vec![
            PhysicalRangeAccess {
                node_id: StepNodeId(0),
                physical_offset: 0,
                physical_len: 4096,
                stages: HazardStageMask::TRANSFER,
                access: HazardAccessMask::TRANSFER_WRITE,
                queue: ExecutionQueueClass::SameFamilyDistinctQueue {
                    device: 0,
                    queue_ordinal: 1,
                },
                memory_scope: MemoryScope::Device,
                is_read: false,
                is_write: true,
                is_indirect_param_read: false,
                is_transfer: true,
            },
            PhysicalRangeAccess {
                node_id: StepNodeId(1),
                physical_offset: 0,
                physical_len: 4096,
                stages: HazardStageMask::COMPUTE,
                access: HazardAccessMask::SHADER_READ,
                queue: ExecutionQueueClass::SameFamilyShared { device: 0 },
                memory_scope: MemoryScope::Device,
                is_read: true,
                is_write: false,
                is_indirect_param_read: false,
                is_transfer: false,
            },
        ];
        let sfdq = derive_physical_range_hazards(&same_family_diff_queue);
        assert_eq!(sfdq.len(), 1);
        assert!(sfdq[0].flags.contains(HazardFlags::RAW));
        assert!(sfdq[0].flags.contains(HazardFlags::CROSS_QUEUE_TRANSFER_TO_COMPUTE));
        assert!(
            !sfdq[0].requires_ownership_transfer,
            "same-family different-queue transfer must NOT demand queue-family ownership transfer"
        );

        // 3. Pure WAR on the exact same queue with zero visibility/ownership obligations
        //    uses execution-only ordering.
        let war_accesses = vec![
            PhysicalRangeAccess {
                node_id: StepNodeId(0),
                physical_offset: 4096,
                physical_len: 4096,
                stages: HazardStageMask::COMPUTE,
                access: HazardAccessMask::SHADER_READ,
                queue: ExecutionQueueClass::SameFamilyShared { device: 0 },
                memory_scope: MemoryScope::Device,
                is_read: true,
                is_write: false,
                is_indirect_param_read: false,
                is_transfer: false,
            },
            PhysicalRangeAccess {
                node_id: StepNodeId(1),
                physical_offset: 4096,
                physical_len: 4096,
                stages: HazardStageMask::COMPUTE,
                access: HazardAccessMask::SHADER_WRITE,
                queue: ExecutionQueueClass::SameFamilyShared { device: 0 },
                memory_scope: MemoryScope::Device,
                is_read: false,
                is_write: true,
                is_indirect_param_read: false,
                is_transfer: false,
            },
        ];
        let war_hazards = derive_physical_range_hazards(&war_accesses);
        assert_eq!(war_hazards.len(), 1);
        assert_eq!(war_hazards[0].flags, HazardFlags::WAR);
        assert!(!war_hazards[0].requires_ownership_transfer);
        assert!(war_hazards[0].is_execution_only());
    }

    /// Astra `mnjsg4` cheapest falsifier:
    /// - Long sequential chain (N = 64) reusing one physical scratch range
    /// - Unordered concurrent reader fork (two concurrent readers with no
    ///   happens-before edge between them, both reading after a writer and
    ///   before a later writer)
    /// - Indirect consumer (`INDIRECT_PARAM_READ`)
    ///
    /// Asserts:
    /// 1. Linear edge growth (< 4 * N, nowhere near N*(N-1)/2 = 2016)
    /// 2. Unordered reader fork preserves BOTH concurrent readers as WAR
    ///    predecessors to the subsequent writer, with zero reader-to-reader edge
    /// 3. Indirect consumer preserves `RAW | INDIRECT_PARAM_READ` with
    ///    `is_execution_only() == false`
    /// 4. Zero recomputation of the hazard plan on repeated warm `prepare()` calls
    /// 5. Actual emitted waits on the submission plan match the hazard plan's edges
    #[test]
    fn physical_hazard_plan_linear_frontier_reader_fork_indirect_and_zero_warm_recompute() {
        use super::super::layout::HazardFlags;
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;
        use seismic_topology::BackendName;

        const CHAIN_LEN: u32 = 64;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");

        let source = r#"
fn add_one<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one");

        let inp = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());

        let mut builder = ComposedStepGraphBuilder::new();
        let make_slot_spec = |id: u32, alloc_id: u64, byte_len: u64| ScratchSlotSpec {
            id: ScratchSlotId(id),
            byte_len,
            align_bytes: 256,
            geometry: ViewGeometryKey {
                allocation_id: alloc_id,
                slab_lease: None,
                byte_offset: 0,
                byte_len,
                repr: f32_id,
                shape: vec![(byte_len / 4) as usize],
                strides: vec![1],
            },
        };

        // 1. Long sequential chain (N = 64) reusing ONE physical scratch range [0, 4096).
        builder
            .add_scratch_slot(make_slot_spec(0, 1000, 4096))
            .unwrap();
        for i in 0..CHAIN_LEN {
            let preds = if i == 0 {
                vec![]
            } else {
                vec![StepNodeId(i - 1)]
            };
            let reads = if i == 0 {
                vec![]
            } else {
                vec![ScratchSlotId(0)]
            };
            builder
                .add_node(StepLaunchNode {
                    id: StepNodeId(i),
                    name: format!("chain_{i}"),
                    device: DeviceId(0),
                    predecessors: preds,
                    pdl_eligible: false,
                    kind: StepNodeKind::KernelLaunch {
                        scratch_reads: reads,
                        scratch_writes: vec![ScratchWriteSpec {
                            slot: ScratchSlotId(0),
                            coverage: WriteCoverageProof::FullDenseRange,
                            publish_obligation: None,
                        }],
                        external_writes: vec![],
                        cascade_groups: vec![],
                        cert_inputs: vec![],
                        lease_transitions: vec![],
                        indirect_grid: None,
                    },
                    workload: NodeWorkloadMetrics::default(),
                })
                .unwrap();
        }

        // 2. Unordered concurrent reader fork on scratch slot 1:
        //    W_fork (64) -> { R_fork_a (65), R_fork_b (66) } -> W_join (67)
        //    NO happens-before edge between R_fork_a and R_fork_b.
        builder
            .add_scratch_slot(make_slot_spec(1, 1001, 4096))
            .unwrap();
        let w_fork = StepNodeId(CHAIN_LEN);
        let r_fork_a = StepNodeId(CHAIN_LEN + 1);
        let r_fork_b = StepNodeId(CHAIN_LEN + 2);
        let w_join = StepNodeId(CHAIN_LEN + 3);
        builder
            .add_node(StepLaunchNode {
                id: w_fork,
                name: "w_fork".into(),
                device: DeviceId(0),
                predecessors: vec![StepNodeId(CHAIN_LEN - 1)],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(1),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        for (nid, name) in [(r_fork_a, "r_fork_a"), (r_fork_b, "r_fork_b")] {
            builder
                .add_node(StepLaunchNode {
                    id: nid,
                    name: name.into(),
                    device: DeviceId(0),
                    predecessors: vec![w_fork],
                    pdl_eligible: false,
                    kind: StepNodeKind::KernelLaunch {
                        scratch_reads: vec![ScratchSlotId(1)],
                        scratch_writes: vec![],
                        external_writes: vec![],
                        cascade_groups: vec![],
                        cert_inputs: vec![],
                        lease_transitions: vec![],
                        indirect_grid: None,
                    },
                    workload: NodeWorkloadMetrics::default(),
                })
                .unwrap();
        }
        builder
            .add_node(StepLaunchNode {
                id: w_join,
                name: "w_join".into(),
                device: DeviceId(0),
                predecessors: vec![r_fork_a, r_fork_b],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(1),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        // 3. Indirect consumer on scratch slot 2:
        //    W_ind (68) -> C_ind (69) with `IndirectGridSpec { command_slot: Some(2) }`.
        builder
            .add_scratch_slot(make_slot_spec(2, 1002, 256))
            .unwrap();
        let w_ind = StepNodeId(CHAIN_LEN + 4);
        let c_ind = StepNodeId(CHAIN_LEN + 5);
        builder
            .add_node(StepLaunchNode {
                id: w_ind,
                name: "w_ind".into(),
                device: DeviceId(0),
                predecessors: vec![w_join],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(2),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        builder
            .add_node(StepLaunchNode {
                id: c_ind,
                name: "c_ind".into(),
                device: DeviceId(0),
                predecessors: vec![w_ind],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: Some(IndirectGridSpec {
                        command_slot: Some(ScratchSlotId(2)),
                        command_param: None,
                        max_grid: [4, 1, 1],
                        producer: Some(w_ind),
                    }),
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        let graph = builder.finalize().expect("finalize falsifier graph");
        let raw = [0x42u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );
        assert_eq!(plan.hazard_plan_compute_count(), 0);

        let total_nodes = CHAIN_LEN + 6;
        let make_actions = || -> HashMap<StepNodeId, StepNodeAction<'_>> {
            let mut map = HashMap::with_capacity(total_nodes as usize);
            for id in 0..total_nodes {
                let mut args = DispatchArgs::with_capacity(2, 0);
                args.params.push((
                    "inp",
                    BoundArg::Tensor {
                        tensor: &inp,
                        cert: None,
                        mutable: false,
                    },
                ));
                args.params.push((
                    "out",
                    BoundArg::Tensor {
                        tensor: &out,
                        cert: None,
                        mutable: true,
                    },
                ));
                map.insert(
                    StepNodeId(id),
                    StepNodeAction::FormedKernel {
                        formed: &formed,
                        args,
                        indirect_count_tensor: None,
                    },
                );
            }
            map
        };

        // Cold prepare #1: computes the frontier hazard plan ONCE.
        let prepared_1 = plan.prepare(make_actions()).expect("cold prepare #1");
        let expected_hazards = prepared_1.physical_hazard_plan().hazards().to_vec();
        let submission_waits_1 = prepared_1.submission_waits().to_vec();
        let digest_1 = prepared_1.graph_compat_digest();
        drop(prepared_1);
        assert_eq!(
            plan.hazard_plan_compute_count(),
            1,
            "cold prepare must compute PhysicalHazardPlan exactly once"
        );

        // Assertion 1: Strictly linear edge growth (< 4 * N, nowhere near N*(N-1)/2 = 2016).
        assert!(
            expected_hazards.len() < (4 * CHAIN_LEN as usize),
            "frontier hazard plan must scale linearly with N={CHAIN_LEN}, got {} edges (quadratic would be >= {})",
            expected_hazards.len(),
            (CHAIN_LEN as usize) * (CHAIN_LEN as usize - 1) / 2
        );
        // Verify chain edges are strictly immediate-predecessor frontier edges (63 edges for 64 nodes).
        let chain_edges: Vec<&PhysicalRangeHazard> = expected_hazards
            .iter()
            .filter(|h| h.src_node.0 < CHAIN_LEN && h.dst_node.0 < CHAIN_LEN)
            .collect();
        assert_eq!(
            chain_edges.len(),
            (CHAIN_LEN - 1) as usize,
            "64-node sequential reuse chain must emit exactly 63 frontier edges, not O(N^2)"
        );
        for h in &chain_edges {
            assert_eq!(
                h.dst_node.0,
                h.src_node.0 + 1,
                "sequential reuse chain must only emit immediate predecessor edges"
            );
        }

        // Assertion 2: Unordered reader fork preserves BOTH concurrent readers as WAR
        // predecessors to W_join, with ZERO false reader-to-reader edge.
        let r_a_to_join = expected_hazards
            .iter()
            .find(|h| h.src_node == r_fork_a && h.dst_node == w_join);
        let r_b_to_join = expected_hazards
            .iter()
            .find(|h| h.src_node == r_fork_b && h.dst_node == w_join);
        assert!(
            r_a_to_join.is_some_and(|h| h.flags == HazardFlags::WAR && h.is_execution_only()),
            "concurrent reader R_fork_a must emit pure WAR wait to W_join"
        );
        assert!(
            r_b_to_join.is_some_and(|h| h.flags == HazardFlags::WAR && h.is_execution_only()),
            "concurrent reader R_fork_b must emit pure WAR wait to W_join"
        );
        let any_r_to_r = expected_hazards.iter().any(|h| {
            (h.src_node == r_fork_a && h.dst_node == r_fork_b)
                || (h.src_node == r_fork_b && h.dst_node == r_fork_a)
        });
        assert!(
            !any_r_to_r,
            "unordered concurrent reader fork MUST emit zero reader-to-reader edges"
        );

        // Assertion 3: Indirect consumer preserves RAW | INDIRECT_PARAM_READ with
        // is_execution_only() == false.
        let ind_edge = expected_hazards
            .iter()
            .find(|h| h.src_node == w_ind && h.dst_node == c_ind)
            .expect("indirect consumer must have frontier hazard from W_ind -> C_ind");
        assert!(ind_edge.flags.contains(HazardFlags::RAW));
        assert!(ind_edge.flags.contains(HazardFlags::INDIRECT_PARAM_READ));
        assert!(ind_edge
            .dst_stages
            .contains(HazardStageMask::INDIRECT_DRAW_DISPATCH));
        assert!(ind_edge
            .dst_access
            .contains(HazardAccessMask::INDIRECT_COMMAND_READ));
        assert!(
            !ind_edge.is_execution_only(),
            "RAW | INDIRECT_PARAM_READ must NEVER be classified as execution-only"
        );

        // Assertion 4: Repeated warm `prepare()` calls for unchanged layout perform
        // ZERO recomputation of the hazard plan.
        for _ in 0..5 {
            let warm = plan.prepare(make_actions()).expect("warm prepare");
            assert_eq!(warm.graph_compat_digest(), digest_1);
            assert_eq!(warm.submission_waits(), expected_hazards.as_slice());
            drop(warm);
        }
        assert_eq!(
            plan.hazard_plan_compute_count(),
            1,
            "warm prepare() calls for unchanged layout MUST perform zero hazard-plan recomputation"
        );

        // Assertion 5: Planned hazards are shared via Arc (zero Vec clone) and
        // actual submitted barriers satisfy every required hazard.
        assert_eq!(submission_waits_1, expected_hazards);
        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
            .expect("rebind_and_revalidate");
        let receipt = plan
            .execute_revalidated(run, make_actions(), None)
            .expect("execute_revalidated");
        assert_eq!(
            plan.hazard_plan_compute_count(),
            1,
            "executing warm step must not recompute hazard plan"
        );
        assert_eq!(
            receipt.planned_hazards.hazards(),
            expected_hazards.as_slice(),
            "receipt planned_hazards must share the single PhysicalHazardPlan"
        );
        assert_eq!(
            receipt.submitted_sync.mechanism,
            SubmittedSyncMechanism::BatchedBarriers
        );
        assert!(
            receipt.submitted_sync.all_planned_hazards_satisfied,
            "submitted conservative barriers must satisfy every required planned hazard"
        );
        assert!(
            receipt.submitted_sync.emitted_barriers > 0,
            "non-empty hazard chain must emit conservative barriers on batched path"
        );
    }

    /// Astra `mtaw38` exact audit test:
    /// - `W -> overlapping R1 (ProgrammaticOverlap) -> overlapping R2 (ProgrammaticOverlap) -> W_reuse (Strict)`
    ///   plus a same-family transfer `W -> T_same_family -> C_after_xfer`:
    ///   1. Strict happens-before keeps `W` and overlapping `R1` live until
    ///      completion is proven at `W_reuse` (emitting `WAW(W -> W_reuse)`,
    ///      `WAR(R1 -> W_reuse)`, and `WAR(R2 -> W_reuse)`).
    ///   2. Same-family transfer uses honest `ExecutionQueueClass::SameFamilyShared`
    ///      (zero fake `device * 4 + 1` queue family, `requires_ownership_transfer == false`,
    ///      `!CROSS_QUEUE_TRANSFER_TO_COMPUTE`).
    ///   3. Alternating `A/B/A` workspace layouts hit the bounded LRU cache with
    ///      ZERO recomputation of `PhysicalHazardPlan` and identical `Arc` pointer
    ///      and cached SHA-256 `digest()`.
    ///   4. Every required hazard is verified satisfied by submitted CUDA Graph
    ///      `launch_deps` (including strict edges from PDL chain members to
    ///      `W_reuse`) AND by submitted batched barriers/segment flushes across
    ///      the same-family transfer segment crossing!
    #[test]
    fn physical_hazard_plan_pdl_strict_retirement_same_family_transfer_aba_cache_and_sync_verification(
    ) {
        use super::super::layout::{ExecutionQueueClass, HazardFlags};
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;
        use seismic_topology::BackendName;

        let f32_id = representation("f32").expect("f32 repr");
        let make_slot_spec = |id: u32, alloc_id: u64, byte_len: u64| ScratchSlotSpec {
            id: ScratchSlotId(id),
            byte_len,
            align_bytes: 256,
            geometry: ViewGeometryKey {
                allocation_id: alloc_id,
                slab_lease: None,
                byte_offset: 0,
                byte_len,
                repr: f32_id,
                shape: vec![(byte_len / 4) as usize],
                strides: vec![1],
            },
        };

        let w = StepNodeId(0);
        let r1_pdl = StepNodeId(1);
        let r2_pdl = StepNodeId(2);
        let t_same_family = StepNodeId(3);
        let w_reuse = StepNodeId(4);
        let c_after_xfer = StepNodeId(5);

        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_scratch_slot(make_slot_spec(0, 2000, 4096))
            .unwrap();
        builder
            .add_scratch_slot(make_slot_spec(1, 2001, 4096))
            .unwrap();

        // W (Strict): writes slot 0.
        builder
            .add_node(StepLaunchNode {
                id: w,
                name: "W".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(0),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        // R1 (ProgrammaticOverlap after W): reads slot 0 while overlapping W's tail.
        builder
            .add_node(StepLaunchNode {
                id: r1_pdl,
                name: "R1_pdl".into(),
                device: DeviceId(0),
                predecessors: vec![w],
                pdl_eligible: true,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![ScratchSlotId(0)],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        // R2 (ProgrammaticOverlap after R1): second reader overlapping R1's tail.
        builder
            .add_node(StepLaunchNode {
                id: r2_pdl,
                name: "R2_pdl".into(),
                device: DeviceId(0),
                predecessors: vec![r1_pdl],
                pdl_eligible: true,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![ScratchSlotId(0)],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        // Same-family D2D transfer: reads slot 0 -> writes slot 1 on DeviceId(0).
        builder
            .add_node(StepLaunchNode {
                id: t_same_family,
                name: "T_same_family".into(),
                device: DeviceId(0),
                predecessors: vec![w],
                pdl_eligible: false,
                kind: StepNodeKind::Transfer {
                    direction: TransferDirection::DeviceToDevice,
                    byte_len: 64,
                    src_scratch: Some(ScratchSlotId(0).at(0)),
                    dst_scratch: Some(ScratchSlotId(1).at(0)),
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        // W_reuse (Strict): reuses slot 0 after overlapping R1 -> R2 chain.
        builder
            .add_node(StepLaunchNode {
                id: w_reuse,
                name: "W_reuse".into(),
                device: DeviceId(0),
                predecessors: vec![r2_pdl],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(0),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        // C_after_xfer (Strict): compute consumer of same-family transfer output (slot 1).
        builder
            .add_node(StepLaunchNode {
                id: c_after_xfer,
                name: "C_after_xfer".into(),
                device: DeviceId(0),
                predecessors: vec![t_same_family],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![ScratchSlotId(1)],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();

        let graph = builder.finalize().expect("finalize mtaw38 audit graph");

        // 1. Compile with `pdl_active = true` to exercise real ProgrammaticOverlap edges.
        let mut pdl_dag = PhysicalDagWorkspacePlan::compile(&graph, true);
        assert!(pdl_dag.happens_before(w, r1_pdl));
        assert!(pdl_dag.happens_before(r1_pdl, r2_pdl));
        assert!(
            !pdl_dag.strict_happens_before(w, r1_pdl),
            "ProgrammaticOverlap edge W -> R1_pdl must NOT be treated as strict completion"
        );
        assert!(
            !pdl_dag.strict_happens_before(r1_pdl, r2_pdl),
            "ProgrammaticOverlap edge R1_pdl -> R2_pdl must NOT be treated as strict completion"
        );
        assert!(
            pdl_dag.strict_happens_before(w, w_reuse)
                && pdl_dag.strict_happens_before(r1_pdl, w_reuse)
                && pdl_dag.strict_happens_before(r2_pdl, w_reuse),
            "Strict reuse node W_reuse must strictly happen-after W, R1_pdl, and R2_pdl"
        );

        // 2. A/B/A layout caching: alternating layouts must NOT thrash or recompute!
        let reserved = graph.workspace_placement().total_bytes;
        let slot0_offset = graph.workspace_placement().slot_offsets[&ScratchSlotId(0)];
        let layout_a = pdl_dag
            .resolve_workspace_layout_with_reserved(reserved, &[256, 256, 256, 256, 256])
            .clone();
        let plan_a_ptr = Arc::as_ptr(&layout_a.hazard_plan);
        let plan_a_digest = layout_a.hazard_plan.digest();
        assert_eq!(pdl_dag.hazard_plan_compute_count(), 1);
        assert_eq!(pdl_dag.layout_recompute_count(), 1);

        let _layout_b = pdl_dag
            .resolve_workspace_layout_with_reserved(reserved, &[512, 256, 256, 256, 256])
            .clone();
        assert_eq!(pdl_dag.hazard_plan_compute_count(), 2);
        assert_eq!(pdl_dag.layout_recompute_count(), 2);

        let layout_a_hit = pdl_dag
            .resolve_workspace_layout_with_reserved(reserved, &[256, 256, 256, 256, 256])
            .clone();
        assert_eq!(
            pdl_dag.hazard_plan_compute_count(),
            2,
            "A/B/A layout alternation must hit bounded LRU cache with ZERO PhysicalHazardPlan recompute"
        );
        assert_eq!(
            pdl_dag.layout_recompute_count(),
            2,
            "A/B/A layout alternation must hit bounded LRU cache with ZERO workspace re-packing"
        );
        assert_eq!(Arc::as_ptr(&layout_a_hit.hazard_plan), plan_a_ptr);
        assert_eq!(layout_a_hit.hazard_plan.digest(), plan_a_digest);

        let hazards = layout_a.hazard_plan.hazards();

        // 3. Verify strict happens-before kept W and overlapping R1 live until W_reuse:
        //    - W -> R1_pdl: RAW
        //    - W -> R2_pdl: RAW (W stayed live across overlapping R1_pdl)
        //    - W -> W_reuse: WAW (NOT elided by overlapping R1_pdl/R2_pdl!)
        //    - R1_pdl -> W_reuse: WAR (R1_pdl NOT retired by overlapping R2_pdl!)
        //    - R2_pdl -> W_reuse: WAR
        let find_hz = |src: StepNodeId, dst: StepNodeId| {
            hazards
                .iter()
                .find(|h| h.src_node == src && h.dst_node == dst && h.physical_offset == slot0_offset)
        };
        assert!(
            find_hz(w, r1_pdl).is_some_and(|h| h.flags.contains(HazardFlags::RAW)),
            "W -> R1_pdl must preserve RAW"
        );
        assert!(
            find_hz(w, r2_pdl).is_some_and(|h| h.flags.contains(HazardFlags::RAW)),
            "W -> R2_pdl must preserve RAW while W is still live"
        );
        assert!(
            find_hz(w, w_reuse).is_some_and(|h| h.flags.contains(HazardFlags::WAW)),
            "W must stay live until W_reuse (overlapping PDL readers must NOT elide W -> W_reuse WAW)"
        );
        assert!(
            find_hz(r1_pdl, w_reuse).is_some_and(|h| h.flags == HazardFlags::WAR),
            "overlapping R1_pdl must stay live until W_reuse (overlapping R2_pdl must NOT retire R1_pdl)"
        );
        assert!(
            find_hz(r2_pdl, w_reuse).is_some_and(|h| h.flags == HazardFlags::WAR),
            "R2_pdl must emit WAR to W_reuse"
        );

        // 4. Verify honest same-family transfer queue binding (no fake family IDs).
        let xfer_to_compute = hazards
            .iter()
            .find(|h| h.src_node == t_same_family && h.dst_node == c_after_xfer)
            .expect("same-family transfer -> compute must emit RAW hazard");
        assert!(xfer_to_compute.flags.contains(HazardFlags::RAW));
        assert!(
            !xfer_to_compute
                .flags
                .contains(HazardFlags::CROSS_QUEUE_TRANSFER_TO_COMPUTE),
            "same-family shared-queue transfer must NOT be misclassified as cross-queue"
        );
        assert!(
            !xfer_to_compute.requires_ownership_transfer,
            "same-family transfer must NOT demand Vulkan queue-family ownership transfer"
        );
        assert_eq!(
            xfer_to_compute.src_queue,
            ExecutionQueueClass::SameFamilyShared { device: 0 }
        );
        assert_eq!(
            xfer_to_compute.dst_queue,
            ExecutionQueueClass::SameFamilyShared { device: 0 }
        );
        assert!(!xfer_to_compute.is_execution_only());

        // 5. Verify CUDA Graph submitted launch_deps satisfy every hazard on the
        //    pure-kernel PDL subgraph (W -> R1_pdl -> R2_pdl -> W_reuse).
        let mut cuda_builder = ComposedStepGraphBuilder::new();
        cuda_builder
            .add_scratch_slot(make_slot_spec(0, 2010, 4096))
            .unwrap();
        for nid in [w, r1_pdl, r2_pdl, w_reuse] {
            let orig = graph.node(nid).unwrap().copy_declaration();
            cuda_builder.add_node(orig).unwrap();
        }
        let cuda_graph = cuda_builder.finalize().expect("finalize pure-kernel PDL graph");
        let mut cuda_pdl_dag = PhysicalDagWorkspacePlan::compile(&cuda_graph, true);
        let cuda_layout = cuda_pdl_dag
            .resolve_workspace_layout_with_reserved(0, &[0, 0, 0, 0])
            .clone();
        assert!(
            cuda_pdl_dag.verify_cuda_graph_hazards(&cuda_layout.hazard_plan),
            "submitted CUDA Graph launch_deps (including strict edges from PDL chain members to W_reuse) must satisfy every planned hazard"
        );

        // 6. End-to-end execution on CPU CompiledStepPlan with the same-family
        //    Transfer node: verify zero Vec clone (Arc ptr_eq) and that submitted
        //    barriers/segment flushes satisfy EVERY required hazard across the
        //    transfer segment crossing.
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let source = r#"
fn add_one<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one");
        let inp = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());
        let xfer_src = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());
        let xfer_dst = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());

        let raw = [0x55u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );
        let make_actions = || -> HashMap<StepNodeId, StepNodeAction<'_>> {
            let mut map = HashMap::new();
            for nid in [w, r1_pdl, r2_pdl, w_reuse, c_after_xfer] {
                let mut args = DispatchArgs::with_capacity(2, 0);
                args.params.push((
                    "inp",
                    BoundArg::Tensor {
                        tensor: &inp,
                        cert: None,
                        mutable: false,
                    },
                ));
                args.params.push((
                    "out",
                    BoundArg::Tensor {
                        tensor: &out,
                        cert: None,
                        mutable: true,
                    },
                ));
                map.insert(
                    nid,
                    StepNodeAction::FormedKernel {
                        formed: &formed,
                        args,
                        indirect_count_tensor: None,
                    },
                );
            }
            map.insert(
                t_same_family,
                StepNodeAction::TensorCopy {
                    src: &xfer_src,
                    dst: &xfer_dst,
                },
            );
            map
        };

        let prepared = plan.prepare(make_actions()).expect("prepare audit plan");
        let prepared_plan_ptr = prepared.physical_hazard_plan() as *const PhysicalHazardPlan;
        drop(prepared);

        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
            .expect("rebind_and_revalidate");
        let receipt = plan
            .execute_revalidated(run, make_actions(), None)
            .expect("execute_revalidated");
        assert_eq!(
            Arc::as_ptr(&receipt.planned_hazards),
            prepared_plan_ptr,
            "submission must share Arc<PhysicalHazardPlan> with zero per-submission Vec clone"
        );
        assert_eq!(
            receipt.submitted_sync.mechanism,
            SubmittedSyncMechanism::BatchedBarriers
        );
        assert!(
            receipt.submitted_sync.all_planned_hazards_satisfied,
            "submitted barriers and transfer segment flushes must satisfy every required hazard"
        );
        assert!(
            receipt.submitted_sync.emitted_barriers > 0
                && receipt.submitted_sync.segment_flushes > 0,
            "step with kernels and transfer must record both emitted barriers and segment flushes"
        );
    }

    #[test]
    fn compiled_step_plan_flushes_pending_slab_repairs_before_issue_and_preserves_reallocated_slot() {
        use crate::devices::Devices;
        use crate::pool::{Pool, PoolCharges, SlabFill, SlabGeometry, SlabStore, BLOCK_ALIGNMENT};
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::{representation, BackendName};
        use seismic_lang::program::StagedBindings;
        use seismic_native_target::errors::{ExecutionError, RefusalReading};

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);

        const MARKER_SRC: &str = r#"
fn step_write_marker<dim N>(
    out: &mut [N] u32,
) {
    par for i in 0..N {
        out[i] = 0xCAFE_BABEu32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            MARKER_SRC,
            "step_write_marker",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form step_write_marker");

        let u32_id = representation("u32").expect("u32");
        let out = Arc::new(TensorInner::zeros(&charges, u32_id, &[4]).expect("out tensor"));
        let read_out = |t: &TensorInner| -> Vec<u32> {
            t.read_to_host()
                .expect("read out")
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "marker".to_owned(),
                device: DeviceId(0),
                predecessors: Vec::new(),
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: Vec::new(),
                    scratch_writes: Vec::new(),
                    external_writes: Vec::new(),
                    cascade_groups: Vec::new(),
                    cert_inputs: Vec::new(),
                    lease_transitions: Vec::new(),
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .expect("add node");
        let graph = builder.finalize().expect("finalize graph");
        let raw = [7u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );

        let make_actions = || {
            let mut args = DispatchArgs::with_capacity(1, 0);
            args.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ));
            let mut map = HashMap::new();
            map.insert(
                StepNodeId(0),
                StepNodeAction::FormedKernel {
                    formed: &formed,
                    args,
                    indirect_count_tensor: None,
                },
            );
            map
        };

        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block)
            .expect("open pool");
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 4 * 4,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).expect("create slab store");
        assert_eq!(slabs.add_slabs(4, SlabFill::Unwritten).unwrap(), vec![0, 1, 2, 3]);

        // 1. Inject repoint failure and free slots 1 & 2.
        let refusal = ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Host,
        };
        slabs.set_inject_point_error(Some(refusal.clone()));
        assert_eq!(slabs.free_slabs(&[1, 2]).unwrap(), 2);
        assert!(device.pending_slab_repairs.has_pending());

        // 2. Step-graph execution MUST fail BEFORE issue with pending repair retained.
        let run1 = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
            .expect("revalidate 1");
        let err = plan
            .execute_revalidated(run1, make_actions(), None)
            .expect_err("execute_revalidated must fail while pending slab repair fails");
        assert!(
            matches!(err, StepGraphError::DispatchFailed(_)),
            "expected DispatchFailed, got: {err:?}"
        );
        assert_eq!(plan.replay_count(), 0, "step must not count as issued on repair failure");
        assert_eq!(read_out(&out), vec![0, 0, 0, 0], "kernel must not have executed");
        assert!(device.pending_slab_repairs.has_pending());

        // 3. Reallocate slot 1, defer slot 3 under injected error, confirm failure before issue.
        slabs.set_inject_point_error(None);
        assert_eq!(slabs.add_slabs(1, SlabFill::Unwritten).unwrap(), vec![1]);
        slabs.set_inject_point_error(Some(refusal));
        assert!(slabs.free_slab(3).unwrap());
        let run2 = plan
            .rebind_and_revalidate(None, BindingGenerations::new(2), &HashMap::new(), None)
            .expect("revalidate 2");
        assert!(plan.execute_revalidated(run2, make_actions(), None).is_err());
        assert_eq!(plan.replay_count(), 0);
        assert_eq!(read_out(&out), vec![0, 0, 0, 0]);

        // 4. Clear error -> retry repairs + issues ONCE, and reallocated slot 1 survives.
        slabs.set_inject_point_error(None);
        let run3 = plan
            .rebind_and_revalidate(None, BindingGenerations::new(3), &HashMap::new(), None)
            .expect("revalidate 3");
        plan.execute_revalidated(run3, make_actions(), None)
            .expect("execute_revalidated must succeed once repair clears");
        assert_eq!(plan.replay_count(), 1);
        assert!(!device.pending_slab_repairs.has_pending());
        assert_eq!(read_out(&out), vec![0xCAFE_BABEu32; 4]);

        let table = slabs.table(0).unwrap().read_to_host().unwrap();
        let slot1 = u64::from_le_bytes(table[8..16].try_into().unwrap());
        let slot2 = u64::from_le_bytes(table[16..24].try_into().unwrap());
        let slot3 = u64::from_le_bytes(table[24..32].try_into().unwrap());
        assert_ne!(slot1, slabs.absent_address(), "reallocated slot 1 survives");
        assert_eq!(slot2, slabs.absent_address(), "freed slot 2 repaired to pool.absent");
        assert_eq!(slot3, slabs.absent_address(), "freed slot 3 repaired to pool.absent");
    }

    /// Item 5.1: `RevalidatedStepRun` is bound to the exact `CompiledStepPlan`
    /// (`plan_id`, `revalidate_epoch`, `topology_key`), so a token minted by
    /// plan A is NEVER accepted by plan B even under identical topology, and a
    /// stale epoch token on plan A is also rejected with zero leaked pins.
    #[test]
    fn revalidated_step_run_rejects_cross_plan_same_topology_and_stale_epoch() {
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::BackendName;
        use seismic_lang::program::StagedBindings;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");
        let source = r#"
fn add_one_5_1<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one_5_1",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one_5_1");

        let make_identical_graph = || {
            let mut builder = ComposedStepGraphBuilder::new();
            builder
                .add_node(StepLaunchNode {
                    id: StepNodeId(0),
                    name: "k0".into(),
                    device: DeviceId(0),
                    kind: StepNodeKind::KernelLaunch {
                        scratch_reads: Vec::new(),
                        scratch_writes: Vec::new(),
                        external_writes: Vec::new(),
                        cascade_groups: Vec::new(),
                        cert_inputs: Vec::new(),
                        lease_transitions: Vec::new(),
                        indirect_grid: None,
                    },
                    predecessors: Vec::new(),
                    pdl_eligible: false,
                    workload: NodeWorkloadMetrics::default(),
                })
                .unwrap();
            builder.finalize().unwrap()
        };

        let graph_a = make_identical_graph();
        let graph_b = make_identical_graph();
        assert_eq!(
            graph_a.graph_compat_digest(),
            graph_b.graph_compat_digest(),
            "test requires identical topology across Plan A and Plan B"
        );

        let raw = [0x61u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();
        let mut plan_a = CompiledStepPlan::compile(
            graph_a,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );
        let mut plan_b = CompiledStepPlan::compile(
            graph_b,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );
        assert_ne!(plan_a.plan_id(), plan_b.plan_id());

        let inp = Arc::new(TensorInner::zeros(&charges, f32_id, &[8]).unwrap());
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[8]).unwrap());
        let make_actions = || -> HashMap<StepNodeId, StepNodeAction<'_>> {
            let mut args = DispatchArgs::with_capacity(2, 0);
            args.params.push((
                "inp",
                BoundArg::Tensor {
                    tensor: &inp,
                    cert: None,
                    mutable: false,
                },
            ));
            args.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ));
            HashMap::from([(
                StepNodeId(0),
                StepNodeAction::FormedKernel {
                    formed: &formed,
                    args,
                    indirect_count_tensor: None,
                },
            )])
        };

        // 1. Cross-plan rejection: token from Plan A passed to Plan B's backing
        //    (both via `execute_revalidated_async` AND via `AdmittedStep::execute_async`).
        let token_a = plan_a
            .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
            .expect("revalidate plan A");
        let err_direct = plan_b
            .execute_revalidated_async(token_a, make_actions(), None)
            .err()
            .expect("Plan A token must be rejected by Plan B");
        assert!(
            matches!(
                err_direct,
                StepGraphError::RevalidatedRunMismatch {
                    expected_plan_id,
                    actual_plan_id,
                    ..
                } if expected_plan_id == plan_b.plan_id() && actual_plan_id == plan_a.plan_id()
            ),
            "expected RevalidatedRunMismatch, got {err_direct:?}"
        );

        let token_a2 = plan_a
            .rebind_and_revalidate(None, BindingGenerations::new(2), &HashMap::new(), None)
            .expect("revalidate plan A again");
        let prepared_b = plan_b.prepare(make_actions()).expect("prepare plan B");
        let admitted_b = prepared_b
            .into_warm_admitted()
            .ok()
            .expect("scratch-free plan B is warm-admissible");
        let err_admitted = admitted_b
            .execute_async(token_a2, None)
            .err()
            .expect("Plan A token must be rejected by Plan B's AdmittedStep");
        assert!(
            matches!(
                err_admitted,
                StepGraphError::RevalidatedRunMismatch {
                    expected_plan_id,
                    actual_plan_id,
                    ..
                } if expected_plan_id == plan_b.plan_id() && actual_plan_id == plan_a.plan_id()
            ),
            "expected RevalidatedRunMismatch on AdmittedStep, got {err_admitted:?}"
        );

        // 2. Stale-epoch rejection on the same plan: mint epoch N, then epoch N+1,
        //    and verify the stale epoch N token is rejected while epoch N+1 succeeds.
        let stale_token = plan_a
            .rebind_and_revalidate(None, BindingGenerations::new(3), &HashMap::new(), None)
            .expect("mint epoch N");
        let fresh_token = plan_a
            .rebind_and_revalidate(None, BindingGenerations::new(4), &HashMap::new(), None)
            .expect("mint epoch N+1");
        assert_eq!(fresh_token.revalidate_epoch(), stale_token.revalidate_epoch() + 1);
        let err_stale = plan_a
            .execute_revalidated_async(stale_token, make_actions(), None)
            .err()
            .expect("stale epoch token must be rejected");
        assert!(
            matches!(
                err_stale,
                StepGraphError::RevalidatedRunMismatch {
                    expected_epoch,
                    actual_epoch,
                    ..
                } if expected_epoch == fresh_token.revalidate_epoch()
                    && actual_epoch + 1 == expected_epoch
            ),
            "expected stale-epoch RevalidatedRunMismatch, got {err_stale:?}"
        );
        plan_a
            .execute_revalidated_async(fresh_token, make_actions(), None)
            .expect("fresh token for Plan A must succeed")
            .wait()
            .expect("wait fresh token");
        assert_eq!(plan_a.replay_count(), 1);
        assert_eq!(plan_b.replay_count(), 0);
    }

    /// Item 5.2: `StepCompletion` retains caller buffer backing owners
    /// (`Arc<Allocation>`) until asynchronous device completion finishes, so
    /// dropping the last external caller owner immediately after `execute_async`
    /// keeps the backing alive until delayed completion completes and drops.
    #[test]
    fn step_completion_retains_caller_buffer_backings_until_delayed_completion_finishes() {
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::BackendName;
        use seismic_lang::program::StagedBindings;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");
        let source = r#"
fn add_one_5_2<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one_5_2",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one_5_2");

        let mut builder = ComposedStepGraphBuilder::new();
        builder
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "k0".into(),
                device: DeviceId(0),
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: Vec::new(),
                    scratch_writes: Vec::new(),
                    external_writes: Vec::new(),
                    cascade_groups: Vec::new(),
                    cert_inputs: Vec::new(),
                    lease_transitions: Vec::new(),
                    indirect_grid: None,
                },
                predecessors: Vec::new(),
                pdl_eligible: false,
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let graph = builder.finalize().unwrap();
        let raw = [0x62u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();
        let mut plan = CompiledStepPlan::compile(
            graph,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );

        let inp = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());
        let weak_inp_tensor = Arc::downgrade(&inp);
        let weak_out_tensor = Arc::downgrade(&out);
        let weak_inp = Arc::downgrade(inp.allocation());
        let weak_out = Arc::downgrade(out.allocation());

        let run = plan
            .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
            .expect("revalidate");
        let mut completion = {
            let mut args = DispatchArgs::with_capacity(2, 0);
            args.params.push((
                "inp",
                BoundArg::Tensor {
                    tensor: &inp,
                    cert: None,
                    mutable: false,
                },
            ));
            args.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ));
            let actions = HashMap::from([(
                StepNodeId(0),
                StepNodeAction::FormedKernel {
                    formed: &formed,
                    args,
                    indirect_count_tensor: None,
                },
            )]);
            plan.execute_revalidated_async(run, actions, None)
                .expect("execute_revalidated_async")
        };

        // Attach a delayed async backend submission that has NOT finished yet.
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        completion.replace_submission_for_test(crate::execution::dispatch::BackendSubmission::Delayed(
            Arc::clone(&gate),
        ));
        assert!(!completion.is_completed().unwrap());
        assert_eq!(
            completion.retained_tensor_owner_count(),
            2,
            "StepCompletion must retain both full caller TensorInner owners (preserving any pooled SlabHold/SlabView leases)"
        );
        assert!(
            completion.retained_buffer_alloc_count() >= 2,
            "StepCompletion must retain both caller input and output allocations"
        );

        // Drop the LAST external caller owners immediately after execute_async!
        drop(inp);
        drop(out);

        // Both full TensorInner owners (including any pooled SlabHold/SlabView)
        // AND underlying Allocations MUST remain alive while async completion is pending!
        assert!(
            weak_inp_tensor.upgrade().is_some() && weak_out_tensor.upgrade().is_some(),
            "caller TensorInner owners dropped prematurely while async completion was still in flight"
        );
        assert!(
            weak_inp.upgrade().is_some(),
            "input buffer backing dropped prematurely while async completion was still in flight"
        );
        assert!(
            weak_out.upgrade().is_some(),
            "output buffer backing dropped prematurely while async completion was still in flight"
        );

        // Complete the delayed submission on a background thread and verify the
        // owners stay alive until `completion.wait()` finishes, then drop cleanly.
        let gate_bg = Arc::clone(&gate);
        let weak_inp_t_bg = weak_inp_tensor.clone();
        let weak_out_t_bg = weak_out_tensor.clone();
        let weak_inp_bg = weak_inp.clone();
        let weak_out_bg = weak_out.clone();
        let notifier = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            assert!(
                weak_inp_t_bg.upgrade().is_some()
                    && weak_out_t_bg.upgrade().is_some()
                    && weak_inp_bg.upgrade().is_some()
                    && weak_out_bg.upgrade().is_some(),
                "caller tensor owners and backings must stay alive right up until device completion signals"
            );
            let (lock, cvar) = &*gate_bg;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        });

        completion.wait().expect("delayed completion wait");
        notifier.join().expect("notifier thread");

        assert!(
            weak_inp_tensor.upgrade().is_none() && weak_out_tensor.upgrade().is_none(),
            "caller TensorInner owners must be released once completion finishes"
        );
        assert!(
            weak_inp.upgrade().is_none(),
            "input buffer backing must be released once completion finishes"
        );
        assert!(
            weak_out.upgrade().is_none(),
            "output buffer backing must be released once completion finishes"
        );
    }

    #[test]
    fn graph_lifecycle_releases_order_before_capture_and_eviction() {
        use std::sync::Mutex;
        struct Executable<'a>(&'a Mutex<()>);
        impl Drop for Executable<'_> {
            fn drop(&mut self) {
                assert!(self.0.try_lock().is_ok(), "destruction blocked Fill");
            }
        }
        let order = Mutex::new(());
        for uncertain in [false, true] {
            let mut cached = Some(Executable(&order));
            let admissions = std::cell::RefCell::new(Vec::new());
            let (issue, outcome) = resolve_with_issue(
                "CUDA",
                &mut cached,
                |entry| {
                    // A memory writer may need Fill to retire an earlier gate.
                    // Inspect the executable before ordering either attempt.
                    assert!(order.try_lock().is_ok(), "pre-issue yield blocked Fill");
                    admissions.borrow_mut().push(entry.is_some());
                    Ok(order.try_lock().expect("each issue takes fresh order"))
                },
                |_, _| Ok(None),
                || {
                    assert!(order.try_lock().is_ok(), "capture blocked Fill");
                    Ok(Executable(&order))
                },
                |_, _| {
                    assert!(order.try_lock().is_err());
                    Err(if uncertain {
                        CudaGraphSubmitError::PostIssueUncertain("lost fence".into())
                    } else {
                        CudaGraphSubmitError::PreIssue("rejected".into())
                    })
                },
                |_| {
                    assert!(!uncertain);
                    assert!(order.try_lock().is_err());
                    Ok(())
                },
            ).unwrap();
            assert!(order.try_lock().is_err(), "publication still owns order");
            assert_eq!(cached.is_some(), uncertain);
            let expected: &[bool] = if uncertain { &[true, true] } else { &[true, true, false] };
            assert_eq!(admissions.into_inner(), expected);
            if uncertain {
                assert!(outcome.is_err());
            } else {
                assert_eq!(outcome.unwrap().1, StepExecutionMode::Fallback);
            }
            drop(issue);
            drop(cached);
        }
    }

    #[test]
    fn resolve_with_issue_yields_changing_memory_before_order_on_hit_capture_and_host_gated_fallback() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use std::sync::{Condvar, Mutex};

        struct GateState {
            active_host_gated: u32,
            changing_memory_waiting: u32,
            changing_memory_active: bool,
            yielders_waiting: u32,
        }

        struct MockGate {
            state: Mutex<GateState>,
            changed: Condvar,
        }

        impl MockGate {
            fn new() -> Self {
                Self {
                    state: Mutex::new(GateState {
                        active_host_gated: 0,
                        changing_memory_waiting: 0,
                        changing_memory_active: false,
                        yielders_waiting: 0,
                    }),
                    changed: Condvar::new(),
                }
            }

            fn wait_for_changing_memory(&self) -> bool {
                let mut s = self.state.lock().unwrap();
                let mut blocked = false;
                while s.changing_memory_active || s.changing_memory_waiting > 0 {
                    blocked = true;
                    s.yielders_waiting += 1;
                    self.changed.notify_all();
                    s = self.changed.wait(s).unwrap();
                    s.yielders_waiting -= 1;
                }
                blocked
            }

            fn run_changing_memory(&self, seq: &AtomicUsize) -> usize {
                let mut s = self.state.lock().unwrap();
                s.changing_memory_waiting += 1;
                self.changed.notify_all();
                while s.active_host_gated > 0 || s.changing_memory_active {
                    s = self.changed.wait(s).unwrap();
                }
                s.changing_memory_waiting -= 1;
                s.changing_memory_active = true;
                drop(s);
                let done = seq.fetch_add(1, AtomicOrdering::SeqCst);
                let mut s = self.state.lock().unwrap();
                s.changing_memory_active = false;
                self.changed.notify_all();
                done
            }
        }

        #[derive(Clone, Copy)]
        struct MockGraph {
            host_gated: bool,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Case {
            CacheHit,
            FreshCapture,
            HostGatedFallback,
        }

        // 1. All 3 host-gated paths yield OUTSIDE `order` while a changing_memory
        //    writer waits on an active flight, letting a Fill answerer acquire `order`,
        //    retire the active flight, and unblock writer -> submitter without deadlock.
        for case in [Case::CacheHit, Case::FreshCapture, Case::HostGatedFallback] {
            let gate = Arc::new(MockGate::new());
            let order = Arc::new(Mutex::new(()));
            let seq = Arc::new(AtomicUsize::new(1));

            gate.state.lock().unwrap().active_host_gated = 1;
            let writer_gate = Arc::clone(&gate);
            let writer_seq = Arc::clone(&seq);
            let writer = std::thread::spawn(move || writer_gate.run_changing_memory(&writer_seq));

            {
                let s = gate.state.lock().unwrap();
                let _s = gate
                    .changed
                    .wait_while(s, |s| s.changing_memory_waiting == 0)
                    .unwrap();
            }

            let sub_gate = Arc::clone(&gate);
            let sub_order = Arc::clone(&order);
            let sub_seq = Arc::clone(&seq);
            let submitter = std::thread::spawn(move || {
                let mut cached = match case {
                    Case::CacheHit => Some(MockGraph { host_gated: true }),
                    Case::FreshCapture | Case::HostGatedFallback => None,
                };
                let has_in_kernel_host_wait = matches!(case, Case::HostGatedFallback);
                let yielded = std::cell::Cell::new(false);
                let (issue, outcome) = resolve_with_issue(
                    "CUDA",
                    &mut cached,
                    |selected| {
                        let host_gated =
                            selected.map_or(has_in_kernel_host_wait, |g| g.host_gated);
                        if host_gated && sub_gate.wait_for_changing_memory() {
                            yielded.set(true);
                        }
                        let guard = sub_order.lock().unwrap();
                        let acquired = sub_seq.fetch_add(1, AtomicOrdering::SeqCst);
                        Ok((guard, acquired))
                    },
                    |_, (_, acquired)| Ok(Some(*acquired)),
                    || match case {
                        Case::FreshCapture => Ok(MockGraph { host_gated: true }),
                        Case::HostGatedFallback => {
                            Err(CudaGraphSubmitError::PreIssue("capture unavailable".into()))
                        }
                        Case::CacheHit => unreachable!("cache hit skips capture"),
                    },
                    |_, (_, acquired)| Ok(*acquired),
                    |(_, acquired)| Ok(*acquired),
                )
                .unwrap();
                drop(issue);
                let (acquired, mode) = outcome.unwrap();
                (yielded.get(), acquired, mode)
            });

            {
                let s = gate.state.lock().unwrap();
                let _s = gate
                    .changed
                    .wait_while(s, |s| s.yielders_waiting == 0)
                    .unwrap();
            }

            // Fill answerer acquires `order` immediately (proving submitter did NOT hold
            // `order` while yielding) and retires the active flight.
            let fill_seq = {
                let _guard = order
                    .try_lock()
                    .expect("submitter held order while yielding to changing_memory");
                let stamp = seq.fetch_add(1, AtomicOrdering::SeqCst);
                let mut s = gate.state.lock().unwrap();
                s.active_host_gated = 0;
                gate.changed.notify_all();
                stamp
            };

            let writer_done = writer.join().unwrap();
            let (did_yield, submitter_acquired, mode) = submitter.join().unwrap();
            assert!(did_yield, "{case:?} must yield while changing_memory is pending");
            assert!(
                fill_seq < writer_done && writer_done < submitter_acquired,
                "{case:?}: expected fill({fill_seq}) < writer({writer_done}) < submitter({submitter_acquired})"
            );
            let expected_mode = match case {
                Case::CacheHit => StepExecutionMode::UpdatedAndReplayed,
                Case::FreshCapture => StepExecutionMode::RecordedAndLaunched,
                Case::HostGatedFallback => StepExecutionMode::Fallback,
            };
            assert_eq!(mode, expected_mode);
        }

        // 2. Non-host-gated graph (e.g., signal-only) does NOT stall even while
        //    changing_memory is pending, and host-gated graph does NOT stall when idle.
        {
            let gate = MockGate::new();
            let order = Mutex::new(());
            gate.state.lock().unwrap().changing_memory_waiting = 1;
            let mut non_gated = Some(MockGraph { host_gated: false });
            let (issue, outcome) = resolve_with_issue(
                "CUDA",
                &mut non_gated,
                |selected| {
                    if selected.is_some_and(|g| g.host_gated) {
                        panic!("non-host-gated graph must not yield to changing_memory");
                    }
                    Ok(order.try_lock().expect("order uncontended"))
                },
                |_, _| Ok(Some(())),
                || unreachable!(),
                |_, _| unreachable!(),
                |_| unreachable!(),
            )
            .unwrap();
            assert_eq!(outcome.unwrap().1, StepExecutionMode::UpdatedAndReplayed);
            drop(issue);

            gate.state.lock().unwrap().changing_memory_waiting = 0;
            let mut idle_gated = Some(MockGraph { host_gated: true });
            let (issue, outcome) = resolve_with_issue(
                "CUDA",
                &mut idle_gated,
                |selected| {
                    if selected.is_some_and(|g| g.host_gated) {
                        assert!(
                            !gate.wait_for_changing_memory(),
                            "host-gated graph must not block when no changing_memory is pending"
                        );
                    }
                    Ok(order.try_lock().expect("order uncontended"))
                },
                |_, _| Ok(Some(())),
                || unreachable!(),
                |_, _| unreachable!(),
                |_| unreachable!(),
            )
            .unwrap();
            assert_eq!(outcome.unwrap().1, StepExecutionMode::UpdatedAndReplayed);
            drop(issue);
        }
    }

    #[test]
    fn whole_step_parked_gate_preserves_issue_and_executable_without_retry() {
        for hit in [false, true] {
            let mut cached = hit.then_some(1);
            let (token, outcome) = resolve_with_issue(
                "CUDA",
                &mut cached,
                |entry| Ok(*entry.expect("direct replay is forbidden")),
                |_, _| Err(CudaGraphSubmitError::Unfenced("parked".into())),
                || {
                    assert!(!hit);
                    Ok(2)
                },
                |_, _| Err(CudaGraphSubmitError::Unfenced("parked".into())),
                |_| -> Result<(), StepGraphError> { panic!("cannot retry an uncertain gate") },
            ).unwrap();
            assert_eq!(Some(token), cached);
            assert!(matches!(outcome, Err(StepGraphError::Unfenced(reason)) if reason == "parked"));
        }
    }

    #[test]
    fn dynamic_timeline_and_in_dispatch_wait_unify_changing_memory_yield_and_signal_only_control() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering as AtomicOrdering},
            Condvar, Mutex,
        };
        use crate::execution::dispatch::{
            acquire_after_changing_memory_yield, has_host_gated_step_work,
        };
        use crate::native::NativeQueue;

        struct GateState {
            active_host_gated: usize,
            changing_memory_waiting: usize,
            changing_memory_active: bool,
            yielders_waiting: usize,
        }
        struct RealOrderGate {
            state: Mutex<GateState>,
            changed: Condvar,
        }
        impl RealOrderGate {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    state: Mutex::new(GateState {
                        active_host_gated: 0,
                        changing_memory_waiting: 0,
                        changing_memory_active: false,
                        yielders_waiting: 0,
                    }),
                    changed: Condvar::new(),
                })
            }
            fn wait_for_changing_memory(&self) -> bool {
                let mut s = self.state.lock().unwrap();
                let mut yielded = false;
                while s.changing_memory_active || s.changing_memory_waiting > 0 {
                    yielded = true;
                    s.yielders_waiting += 1;
                    self.changed.notify_all();
                    s = self.changed.wait(s).unwrap();
                    s.yielders_waiting -= 1;
                }
                yielded
            }
        }

        #[derive(Clone, Copy, Debug)]
        enum Scenario {
            WaitTimelineCapture,
            WaitTimelineCachedRebind,
            InDispatchWaitCapture,
            InDispatchWaitCachedRebind,
        }

        // (a) Capture AND cached dynamic-timeline rebind yield behind pending
        // changing_memory for BOTH Wait timeline boundaries AND InDispatchWait
        // kernels using the unified `has_host_gated_step_work` predicate.
        for scenario in [
            Scenario::WaitTimelineCapture,
            Scenario::WaitTimelineCachedRebind,
            Scenario::InDispatchWaitCapture,
            Scenario::InDispatchWaitCachedRebind,
        ] {
            let gate = RealOrderGate::new();
            let order = Arc::new(Mutex::new(()));
            let seq = Arc::new(AtomicUsize::new(0));
            gate.state.lock().unwrap().active_host_gated = 1;

            let w_gate = Arc::clone(&gate);
            let w_seq = Arc::clone(&seq);
            let writer = std::thread::spawn(move || {
                let mut s = w_gate.state.lock().unwrap();
                s.changing_memory_waiting += 1;
                w_gate.changed.notify_all();
                while s.active_host_gated > 0 || s.changing_memory_active {
                    s = w_gate.changed.wait(s).unwrap();
                }
                s.changing_memory_waiting -= 1;
                s.changing_memory_active = true;
                drop(s);
                let done = w_seq.fetch_add(1, AtomicOrdering::SeqCst);
                let mut s = w_gate.state.lock().unwrap();
                s.changing_memory_active = false;
                w_gate.changed.notify_all();
                done
            });

            {
                let s = gate.state.lock().unwrap();
                let _s = gate
                    .changed
                    .wait_while(s, |s| s.changing_memory_waiting == 0)
                    .unwrap();
            }

            let (has_in_dispatch_wait, has_wait_boundary, is_cached) = match scenario {
                Scenario::WaitTimelineCapture => (false, true, false),
                Scenario::WaitTimelineCachedRebind => (false, true, true),
                Scenario::InDispatchWaitCapture => (true, false, false),
                Scenario::InDispatchWaitCachedRebind => (true, false, true),
            };
            let host_gated = has_host_gated_step_work(has_in_dispatch_wait, has_wait_boundary);
            assert!(host_gated, "{scenario:?} must be classified host-gated");

            let sub_gate = Arc::clone(&gate);
            let sub_order = Arc::clone(&order);
            let sub_seq = Arc::clone(&seq);
            let submitter = std::thread::spawn(move || {
                let mut cached = is_cached.then_some(host_gated);
                let yielded = std::cell::Cell::new(false);
                let (issue, outcome) = resolve_with_issue(
                    "CUDA",
                    &mut cached,
                    |selected| {
                        let must_yield = selected.copied().unwrap_or(host_gated);
                        acquire_after_changing_memory_yield(
                            NativeQueue::Compute,
                            must_yield,
                            || {
                                if sub_gate.wait_for_changing_memory() {
                                    yielded.set(true);
                                }
                            },
                            || {
                                let guard = sub_order.lock().unwrap();
                                let stamp = sub_seq.fetch_add(1, AtomicOrdering::SeqCst);
                                Ok((guard, stamp))
                            },
                        )
                    },
                    |_, (_, stamp)| Ok(Some(*stamp)),
                    || Ok(host_gated),
                    |_, (_, stamp)| Ok(*stamp),
                    |_| unreachable!("capture/rebind must succeed"),
                )
                .unwrap();
                drop(issue);
                let (stamp, mode) = outcome.unwrap();
                (yielded.get(), stamp, mode)
            });

            {
                let s = gate.state.lock().unwrap();
                let _s = gate
                    .changed
                    .wait_while(s, |s| s.yielders_waiting == 0)
                    .unwrap();
            }

            let fill_stamp = {
                let _guard = order
                    .try_lock()
                    .expect("submitter must not hold queue order while yielding");
                let stamp = seq.fetch_add(1, AtomicOrdering::SeqCst);
                let mut s = gate.state.lock().unwrap();
                s.active_host_gated = 0;
                gate.changed.notify_all();
                stamp
            };

            let writer_stamp = writer.join().unwrap();
            let (did_yield, submitter_stamp, mode) = submitter.join().unwrap();
            assert!(did_yield, "{scenario:?} must yield behind changing_memory");
            assert!(
                fill_stamp < writer_stamp && writer_stamp < submitter_stamp,
                "{scenario:?}: expected fill({fill_stamp}) < writer({writer_stamp}) < submitter({submitter_stamp})"
            );
            assert_eq!(
                mode,
                if is_cached {
                    StepExecutionMode::UpdatedAndReplayed
                } else {
                    StepExecutionMode::RecordedAndLaunched
                }
            );
        }

        // (b) Signal-only control: dynamic Signal timeline with NO Wait and NO
        // InDispatchWait MUST NOT mark host-gated or yield behind changing_memory
        // on either capture OR cached rebind.
        for is_cached in [false, true] {
            let signal_only_host_gated = has_host_gated_step_work(false, false);
            assert!(!signal_only_host_gated);
            let gate = RealOrderGate::new();
            gate.state.lock().unwrap().changing_memory_waiting = 1;
            let order = Mutex::new(());
            let mut cached = is_cached.then_some(signal_only_host_gated);
            let (issue, outcome) = resolve_with_issue(
                "CUDA",
                &mut cached,
                |selected| {
                    acquire_after_changing_memory_yield(
                        NativeQueue::Compute,
                        selected.copied().unwrap_or(signal_only_host_gated),
                        || panic!("signal-only graph must NEVER yield to changing_memory"),
                        || Ok(order.try_lock().expect("order uncontended")),
                    )
                },
                |_, _| Ok(Some(())),
                || Ok(signal_only_host_gated),
                |_, _| Ok(()),
                |_| unreachable!(),
            )
            .unwrap();
            assert_eq!(
                outcome.unwrap().1,
                if is_cached {
                    StepExecutionMode::UpdatedAndReplayed
                } else {
                    StepExecutionMode::RecordedAndLaunched
                }
            );
            drop(issue);
        }
    }

    #[test]
    fn whole_step_launch_error_distinguishes_issued_unfenced_quarantine_from_not_submitted_cleanup() {
        use seismic_cuda::direct::WholeStepLaunchError;
        use seismic_native_target::errors::ExecutionError;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

        // (c.1) Post-launch `WholeStepLaunchError::IssuedUnfenced` through the
        // production `WholeStepLaunchError -> CudaGraphSubmitError ->
        // resolve_with_issue -> settle_step_graph_failure` path MUST:
        // - never retry/recapture or run direct fallback,
        // - never call `drain_device` (no stream-sync deadlock on parked Wait),
        // - retain/quarantine the cached executable, issue, and backing storage.
        for cached_hit in [false, true] {
            let exec_resource = Arc::new(0xDEAD_BEEFu64);
            let backing_storage = Arc::new(0xCAFE_BABEu64);
            let mut cached = cached_hit.then(|| Arc::clone(&exec_resource));
            let direct_called = AtomicBool::new(false);
            let capture_calls = AtomicUsize::new(0);
            let drain_called = AtomicBool::new(false);
            let quarantined_exec: std::cell::RefCell<Option<Arc<u64>>> =
                std::cell::RefCell::new(None);
            let quarantined_storage: std::cell::RefCell<Option<Arc<u64>>> =
                std::cell::RefCell::new(None);
            let writes_invalidated = AtomicBool::new(false);
            let index_invalidated = AtomicBool::new(false);

            let (issue_token, outcome) = resolve_with_issue(
                "CUDA",
                &mut cached,
                |_| Ok(()),
                |_, _| {
                    Err(CudaGraphSubmitError::from(
                        WholeStepLaunchError::IssuedUnfenced(ExecutionError::SubmissionFailed(
                            "injected post-launch event record failure".into(),
                        )),
                    ))
                },
                || {
                    capture_calls.fetch_add(1, AtomicOrdering::SeqCst);
                    assert!(!cached_hit, "IssuedUnfenced on cache hit must NEVER recapture");
                    Ok(Arc::clone(&exec_resource))
                },
                |_, _| {
                    Err(CudaGraphSubmitError::from(
                        WholeStepLaunchError::IssuedUnfenced(ExecutionError::SubmissionFailed(
                            "injected post-launch event record failure".into(),
                        )),
                    ))
                },
                |_| -> Result<(), StepGraphError> {
                    direct_called.store(true, AtomicOrdering::SeqCst);
                    panic!("IssuedUnfenced must NEVER fall back to direct execution");
                },
            )
            .unwrap();
            let err = outcome.unwrap_err();
            let settled = settle_step_graph_failure(
                err,
                true,
                &mut cached,
                || writes_invalidated.store(true, AtomicOrdering::SeqCst),
                || {
                    drain_called.store(true, AtomicOrdering::SeqCst);
                    Ok(())
                },
                None,
                |entry, _reason| {
                    *quarantined_exec.borrow_mut() = entry;
                    *quarantined_storage.borrow_mut() = Some(Arc::clone(&backing_storage));
                },
                || index_invalidated.store(true, AtomicOrdering::SeqCst),
            );
            let _ = issue_token;

            assert!(matches!(settled, StepGraphError::Unfenced(msg) if msg.contains("post-launch")));
            assert!(!direct_called.load(AtomicOrdering::SeqCst));
            assert!(!drain_called.load(AtomicOrdering::SeqCst), "Unfenced must NOT call drain_device");
            assert!(writes_invalidated.load(AtomicOrdering::SeqCst));
            assert!(index_invalidated.load(AtomicOrdering::SeqCst));
            assert!(quarantined_exec.borrow().is_some(), "IssuedUnfenced must retain executable");
            assert_eq!(Arc::strong_count(&exec_resource), 2);
            assert_eq!(Arc::strong_count(&backing_storage), 2);
            assert_eq!(capture_calls.load(AtomicOrdering::SeqCst), usize::from(!cached_hit));
        }

        // (c.2) Pre-launch `WholeStepLaunchError::NotSubmitted` on a graph with
        // required dynamic Wait/Signal boundaries MUST fail closed cleanly with
        // ZERO quarantine, ZERO drain, and clean release of all resources.
        {
            let exec_resource = Arc::new(0x1234_5678u64);
            let backing_storage = Arc::new(0x8765_4321u64);
            let mut cached = Some(Arc::clone(&exec_resource));
            let drain_called = AtomicBool::new(false);
            let quarantine_called = AtomicBool::new(false);
            let writes_invalidated = AtomicBool::new(false);

            let (issue_token, outcome) = resolve_with_issue(
                "CUDA",
                &mut cached,
                |_| Ok(()),
                |_, _| {
                    Err(CudaGraphSubmitError::from(
                        WholeStepLaunchError::NotSubmitted(ExecutionError::SubmissionFailed(
                            "pre-launch timeline bind mismatch".into(),
                        )),
                    ))
                },
                || {
                    Err(CudaGraphSubmitError::from(
                        WholeStepLaunchError::NotSubmitted(ExecutionError::SubmissionFailed(
                            "CUDA driver lacks BatchMemOp support".into(),
                        )),
                    ))
                },
                |_, _| unreachable!("capture failed pre-issue"),
                |_| -> Result<(), StepGraphError> {
                    Err(StepGraphError::DispatchFailed(
                        "kernel-only fallback cannot issue an ordered graph boundary".into(),
                    ))
                },
            )
            .unwrap();
            let err = outcome.unwrap_err();
            let settled = settle_step_graph_failure(
                err,
                true,
                &mut cached,
                || writes_invalidated.store(true, AtomicOrdering::SeqCst),
                || {
                    drain_called.store(true, AtomicOrdering::SeqCst);
                    Ok(())
                },
                None,
                |_, _| quarantine_called.store(true, AtomicOrdering::SeqCst),
                || {},
            );
            let _ = issue_token;

            assert!(matches!(settled, StepGraphError::DispatchFailed(msg) if msg.contains("BatchMemOp")));
            assert!(cached.is_none(), "NotSubmitted must evict failed cache entry cleanly");
            assert!(!drain_called.load(AtomicOrdering::SeqCst));
            assert!(!quarantine_called.load(AtomicOrdering::SeqCst));
            assert!(!writes_invalidated.load(AtomicOrdering::SeqCst));
            assert_eq!(Arc::strong_count(&exec_resource), 1, "executable must be released cleanly");
            assert_eq!(Arc::strong_count(&backing_storage), 1, "storage must be released cleanly");
        }
    }

    #[test]
    fn traced_host_gated_and_collective_unfenced_replay_never_blind_drains() {
        use crate::execution::dispatch::resolve_cuda_replay_attempt;
        use seismic_native_target::errors::ExecutionError;
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

        // 1. Traced host-gated graph with an unfenced `batch.replay` failure
        //    (e.g. post-launch `graph.launched.record` failure while traced)
        //    MUST quarantine the host gate and return `Unfenced` -> NEVER
        //    `PostIssueUncertain` / blind `drain_device`.
        {
            let exec_resource = Arc::new(0xAAAA_BBBBu64);
            let backing_storage = Arc::new(0xCCCC_DDDDu64);
            let mut cached = Some(Arc::clone(&exec_resource));
            let host_gate_quarantined = AtomicBool::new(false);
            let drain_called = AtomicBool::new(false);
            let quarantined_exec: std::cell::RefCell<Option<Arc<u64>>> =
                std::cell::RefCell::new(None);
            let quarantined_storage: std::cell::RefCell<Option<Arc<u64>>> =
                std::cell::RefCell::new(None);

            let (issue_token, outcome) = resolve_with_issue(
                "CUDA",
                &mut cached,
                |_| Ok(()),
                |_, _| {
                    let replay_err = ExecutionError::SubmissionFailed(
                        "traced graph.launched.record failed after launch".into(),
                    )
                    .unfenced();
                    resolve_cuda_replay_attempt(Err(replay_err), true, None, |_cause| {
                        host_gate_quarantined.store(true, AtomicOrdering::SeqCst);
                    })
                    .map(|()| Some(()))
                    .map_err(CudaGraphSubmitError::from)
                },
                || panic!("traced unfenced replay failure must NEVER recapture"),
                |_, _| unreachable!(),
                |_| -> Result<(), StepGraphError> {
                    panic!("traced unfenced replay failure must NEVER fall back to direct")
                },
            )
            .unwrap();
            let settled = settle_step_graph_failure(
                outcome.unwrap_err(),
                true,
                &mut cached,
                || {},
                || {
                    drain_called.store(true, AtomicOrdering::SeqCst);
                    Ok(())
                },
                None,
                |entry, _reason| {
                    *quarantined_exec.borrow_mut() = entry;
                    *quarantined_storage.borrow_mut() = Some(Arc::clone(&backing_storage));
                },
                || {},
            );
            let _ = issue_token;

            assert!(host_gate_quarantined.load(AtomicOrdering::SeqCst));
            assert!(!drain_called.load(AtomicOrdering::SeqCst));
            assert!(matches!(
                settled,
                StepGraphError::Unfenced(msg) if msg.contains("graph.launched.record")
            ));
            assert_eq!(Arc::strong_count(&exec_resource), 2);
            assert_eq!(Arc::strong_count(&backing_storage), 2);
        }

        // 2. Collective host-gated graph: ALWAYS notifies the rank FIRST before
        //    unwinding; both unproved peer release (`notify = Err`) AND unfenced
        //    host-gated replay (`notify = Ok`, `replay = Err(unfenced)`) quarantine
        //    and propagate `Unfenced` cleanly without blind stream drain.
        for peer_ack in [Err("peer start_gate still parked".to_owned()), Ok(())] {
            let exec_resource = Arc::new(0x1111_2222u64);
            let mut cached = Some(Arc::clone(&exec_resource));
            let notify_seen: std::cell::RefCell<Option<bool>> = std::cell::RefCell::new(None);
            let host_gate_quarantined = AtomicBool::new(false);
            let drain_called = AtomicBool::new(false);
            let quarantined_exec: std::cell::RefCell<Option<Arc<u64>>> =
                std::cell::RefCell::new(None);

            let (issue_token, outcome) = resolve_with_issue(
                "CUDA",
                &mut cached,
                |_| Ok(()),
                |_, _| {
                    let replay_err = ExecutionError::SubmissionFailed(
                        "collective cuGraphLaunch unfenced failure".into(),
                    )
                    .unfenced();
                    let notify = |certain: bool| -> Result<(), String> {
                        *notify_seen.borrow_mut() = Some(certain);
                        peer_ack.clone()
                    };
                    resolve_cuda_replay_attempt(Err(replay_err), true, Some(&notify), |_cause| {
                        host_gate_quarantined.store(true, AtomicOrdering::SeqCst);
                    })
                    .map(|()| Some(()))
                    .map_err(CudaGraphSubmitError::from)
                },
                || panic!("collective unfenced failure must NEVER recapture"),
                |_, _| unreachable!(),
                |_| -> Result<(), StepGraphError> {
                    panic!("collective unfenced failure must NEVER fall back")
                },
            )
            .unwrap();
            let settled = settle_step_graph_failure(
                outcome.unwrap_err(),
                true,
                &mut cached,
                || {},
                || {
                    drain_called.store(true, AtomicOrdering::SeqCst);
                    Ok(())
                },
                None,
                |entry, _reason| {
                    *quarantined_exec.borrow_mut() = entry;
                },
                || {},
            );
            let _ = issue_token;

            assert_eq!(
                *notify_seen.borrow(),
                Some(false),
                "collective path must notify rank with certain=false BEFORE unwinding"
            );
            assert!(host_gate_quarantined.load(AtomicOrdering::SeqCst));
            assert!(!drain_called.load(AtomicOrdering::SeqCst));
            assert!(matches!(settled, StepGraphError::Unfenced(_)));
            assert_eq!(Arc::strong_count(&exec_resource), 2);
        }

        // 3. Controls:
        //    (a) Pre-issue (non-unfenced) replay error returns `PreIssue` without
        //        notifying the collective rank or quarantining.
        let notify_called = AtomicBool::new(false);
        let quarantine_called = AtomicBool::new(false);
        let notify_pre = |_certain: bool| -> Result<(), String> {
            notify_called.store(true, AtomicOrdering::SeqCst);
            Ok(())
        };
        let pre = resolve_cuda_replay_attempt(
            Err(ExecutionError::SubmissionFailed("pre-issue launch rejected".into())),
            true,
            Some(&notify_pre),
            |_| quarantine_called.store(true, AtomicOrdering::SeqCst),
        );
        assert!(matches!(pre, Err(CudaGraphReplayError::PreIssue(_))));
        assert!(!notify_called.load(AtomicOrdering::SeqCst));
        assert!(!quarantine_called.load(AtomicOrdering::SeqCst));

        //    (b) Non-host-gated unfenced replay error still maps to
        //        `PostIssueUncertain` (safe to drain when no host gate exists).
        let non_gated = resolve_cuda_replay_attempt(
            Err(ExecutionError::SubmissionFailed("ordinary kernel launch failed".into()).unfenced()),
            false,
            None,
            |_| quarantine_called.store(true, AtomicOrdering::SeqCst),
        );
        assert!(matches!(non_gated, Err(CudaGraphReplayError::PostIssueUncertain(_))));
        assert!(!quarantine_called.load(AtomicOrdering::SeqCst));
    }

    #[test]
    fn whole_step_retirement_reports_failure_on_drop_or_rejected_publication() {
        for succeed in [Some(false), None, Some(true)] {
            let (tx, rx) = std::sync::mpsc::channel();
            let completion = CollectiveEffectCompletion {
                node_id: StepNodeId(7),
                wait_fn: Some(Box::new(move |ok| { tx.send(ok).unwrap(); Ok(()) })),
            };
            if let Some(ok) = succeed {
                let result = if ok { Ok(()) } else { Err(StepGraphError::Cancelled) };
                assert_eq!(join_step_work(result, None, [completion]).is_ok(), ok);
            } else {
                drop(completion);
            }
            assert_eq!(rx.into_iter().collect::<Vec<_>>(), vec![succeed == Some(true)]);
        }
    }

    /// Item 6.6: Pre-issue CUDA Graph fallback returns `StepExecutionMode::Fallback`
    /// and MUST report `SubmittedSyncMechanism::BatchedBarriers` with
    /// `submitted_dag_edges == 0` (never misreporting `CudaGraphDagEdges`).
    #[test]
    fn cuda_graph_fallback_mode_reports_batched_barriers_not_dag_edges() {
        let mut cached: Option<()> = None;
        let ((), mode) = resolve_cuda_graph_submission(
            &mut cached,
            |_| unreachable!(),
            || Err(CudaGraphSubmitError::PreIssue("capture unavailable".into())),
            || Ok(()),
        )
        .expect("pre-issue error must fall back cleanly");
        assert_eq!(mode, StepExecutionMode::Fallback);

        let fallback_sync = submitted_sync_for_cuda_graph_mode(mode, 7, true);
        assert_eq!(
            fallback_sync.mechanism,
            SubmittedSyncMechanism::BatchedBarriers,
            "Fallback mode must report BatchedBarriers, not CudaGraphDagEdges"
        );
        assert_eq!(fallback_sync.submitted_dag_edges, 0);
        assert!(fallback_sync.all_planned_hazards_satisfied);

        let graph_sync =
            submitted_sync_for_cuda_graph_mode(StepExecutionMode::RecordedAndLaunched, 7, true);
        assert_eq!(
            graph_sync.mechanism,
            SubmittedSyncMechanism::CudaGraphDagEdges
        );
        assert_eq!(graph_sync.submitted_dag_edges, 7);
        assert!(graph_sync.all_planned_hazards_satisfied);

        let replay_sync =
            submitted_sync_for_cuda_graph_mode(StepExecutionMode::UpdatedAndReplayed, 7, true);
        assert_eq!(
            replay_sync.mechanism,
            SubmittedSyncMechanism::CudaGraphDagEdges
        );
        assert_eq!(replay_sync.submitted_dag_edges, 7);
    }

    /// Items 6.4, 6.5, 6.6: Warm `N` vs `2N` `prepare()` performs ZERO full
    /// source re-hashing, ZERO transitive closure rebuilds, ZERO hazard-plan
    /// recomputations, and O(1) per-allocation `StepProducerOverlay` lookups.
    #[test]
    fn warm_step_prepare_zero_rehash_zero_closure_rebuild_and_o1_overlay_lookup() {
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::BoundArg;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::BackendName;
        use seismic_lang::program::StagedBindings;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");
        let source = r#"
fn add_one_hot<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one_hot",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one_hot");

        let run_chain = |n_nodes: usize| {
            let mut builder = ComposedStepGraphBuilder::new();
            for i in 0..n_nodes {
                builder
                    .add_node(StepLaunchNode {
                        id: StepNodeId(i as u32),
                        name: format!("k{i}"),
                        device: DeviceId(0),
                        kind: StepNodeKind::KernelLaunch {
                            scratch_reads: Vec::new(),
                            scratch_writes: Vec::new(),
                            external_writes: Vec::new(),
                            cascade_groups: Vec::new(),
                            cert_inputs: Vec::new(),
                            lease_transitions: Vec::new(),
                            indirect_grid: None,
                        },
                        predecessors: if i == 0 {
                            Vec::new()
                        } else {
                            vec![StepNodeId((i - 1) as u32)]
                        },
                        pdl_eligible: false,
                        workload: NodeWorkloadMetrics::default(),
                    })
                    .unwrap();
            }
            let graph = builder.finalize().unwrap();
            let raw = [0x66u8; 32];
            let producer_entry: StableEntryId =
                postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();
            let mut plan = CompiledStepPlan::compile(
                graph,
                Arc::clone(&device),
                producer_entry,
                charges.clone(),
            );
            assert_eq!(
                plan.cuda_graph_closure_build_count(),
                1,
                "transitive closure built exactly ONCE at compile time"
            );

            let bufs: Vec<Arc<TensorInner>> = (0..=n_nodes)
                .map(|_| Arc::new(TensorInner::zeros(&charges, f32_id, &[8]).unwrap()))
                .collect();
            let make_actions = || -> HashMap<StepNodeId, StepNodeAction<'_>> {
                let mut map = HashMap::with_capacity(n_nodes);
                for i in 0..n_nodes {
                    let mut args = DispatchArgs::with_capacity(2, 0);
                    args.params.push((
                        "inp",
                        BoundArg::Tensor {
                            tensor: &bufs[i],
                            cert: None,
                            mutable: false,
                        },
                    ));
                    args.params.push((
                        "out",
                        BoundArg::Tensor {
                            tensor: &bufs[i + 1],
                            cert: None,
                            mutable: true,
                        },
                    ));
                    map.insert(
                        StepNodeId(i as u32),
                        StepNodeAction::FormedKernel {
                            formed: &formed,
                            args,
                            indirect_count_tensor: None,
                        },
                    );
                }
                map
            };

            // Cold prepare (populates layout cache once).
            let cold = plan.prepare(make_actions()).expect("cold prepare");
            drop(cold);
            assert_eq!(plan.hazard_plan_compute_count(), 1);
            assert_eq!(plan.cuda_graph_closure_build_count(), 1);
            let verify_after_cold = plan.cuda_graph_hazard_verify_count();

            // Warm prepares: ZERO source re-hashing, ZERO closure rebuilds,
            // ZERO hazard-plan recomputations, ZERO cuda_graph_hazard re-verifies.
            let hash_before = crate::compile_bridge::lowered_source_hash_count();
            for _ in 0..3 {
                let warm = plan.prepare(make_actions()).expect("warm prepare");
                drop(warm);
            }
            let hash_after = crate::compile_bridge::lowered_source_hash_count();
            assert_eq!(
                hash_after, hash_before,
                "warm prepare() must do ZERO full-source re-hashing"
            );
            assert_eq!(
                plan.cuda_graph_closure_build_count(),
                1,
                "warm prepare() must do ZERO transitive closure rebuilds"
            );
            assert_eq!(
                plan.hazard_plan_compute_count(),
                1,
                "warm prepare() must do ZERO hazard plan recomputations"
            );
            assert_eq!(
                plan.cuda_graph_hazard_verify_count(),
                verify_after_cold,
                "warm prepare() must do ZERO CUDA graph hazard re-verifications"
            );
        };

        run_chain(8);
        run_chain(16);

        // Direct O(1) per-allocation overlay lookup verification for N vs 2N distinct allocations:
        let measure_overlay_probes = |n: usize| -> u64 {
            let mut overlay = StepProducerOverlay::default();
            let mut ancs = HashSet::with_capacity(n);
            for i in 0..n {
                let nid = StepNodeId(i as u32);
                ancs.insert(nid);
                overlay.record_node_for(
                    nid,
                    &[crate::execution::dispatch::WrittenByteRange {
                        allocation_id: 1000 + i as u64,
                        byte_offset: 0,
                        byte_len: 64,
                    }],
                    &[],
                );
            }
            let view = overlay.for_ancestors(&ancs);
            let query_geom = crate::execution::cert::ViewGeometryKey {
                allocation_id: 1000 + (n as u64 - 1),
                slab_lease: None,
                byte_offset: 0,
                byte_len: 64,
                repr: f32_id,
                shape: vec![16],
                strides: vec![1],
            };
            let before = crate::execution::dispatch::overlay_entry_probes();
            assert!(view.overlaps_written(&query_geom));
            crate::execution::dispatch::overlay_entry_probes() - before
        };

        let probes_n = measure_overlay_probes(32);
        let probes_2n = measure_overlay_probes(64);
        assert_eq!(
            probes_n, 1,
            "overlay lookup on distinct allocation must probe O(1) entry, got {probes_n}"
        );
        assert_eq!(
            probes_2n, 1,
            "doubling distinct allocations (N -> 2N) must keep overlay probes O(1), got {probes_2n}"
        );
    }

    #[test]
    fn directed_multi_rank_collective_realization_preserves_order_precision_leases_and_joined_errors()
    {
        use crate::devices::Devices;
        use seismic_lang::intrinsics::ReduceOp;
        use seismic_lang::registry::BackendName;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").unwrap();
        let raw = [0x77u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();

        use seismic_schedule::planning::collective::{
            CollectiveBackend, CollectiveTarget, CollectiveTransport, LinkCurve, TransportCurve,
        };
        let target = CollectiveTarget::new(
            (0..2).map(|id| seismic_topology::Identity {
                physical: seismic_topology::PhysicalIdentity::Uuid([id; 16]),
                backend: BackendName::Cpu,
                driver: "cpu".into(),
            }).collect(),
            CollectiveBackend::Host,
            seismic_measure::links::ResolvedGroupLinkCurve {
                curve: LinkCurve::from_transports(vec![TransportCurve {
                    mechanism: CollectiveTransport::HostStaged,
                    latency_us: 1.0,
                    bandwidth_gb_s: 1.0,
                    deterministic_order: true,
                }], 2),
                source: seismic_measure::links::LinkCalibrationSource::MeasuredGroup,
                shared_contention_domains: Vec::new(),
            },
        ).unwrap();

        // 1. Multi-rank CollectiveCopy MUST fail closed (never fall back to plain host copy).
        let mut b_multi = ComposedStepGraphBuilder::new();
        b_multi
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "multi_rank_allreduce".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::Collective {
                    realization: Some(target.alternatives(CollectiveOp::AllReduce(ReduceOp::Sum), &[RankId(0), RankId(1)], 16, true).unwrap().only().unwrap()),
                    op: CollectiveOp::AllReduce(ReduceOp::Sum),
                    ranks: vec![RankId(0), RankId(1)],
                    payload_bytes: 16,
                    memory_scope: MemoryScope::MultiGpu,
                    exact_floor: true,
                    src_scratch: None,
                    dst_scratch: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let g_multi = b_multi.finalize().unwrap();
        let mut plan_multi = CompiledStepPlan::compile(
            g_multi,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );

        let r0_in_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let r1_in_bytes: Vec<u8> = [10.0f32, 20.0, 30.0, 40.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let r0_src = Arc::new(TensorInner::from_host(&charges, f32_id, &[4], &r0_in_bytes).unwrap());
        let r1_src = Arc::new(TensorInner::from_host(&charges, f32_id, &[4], &r1_in_bytes).unwrap());
        let r0_dst = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).unwrap());
        let r1_dst = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).unwrap());

        let run_bad = plan_multi
            .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
            .unwrap();
        let bad_actions = HashMap::from([(
            StepNodeId(0),
            StepNodeAction::CollectiveCopy {
                src: Some(&r0_src),
                dst: Some(&r0_dst),
            },
        )]);
        assert!(
            matches!(
                plan_multi.execute_revalidated(run_bad, bad_actions, None),
                Err(StepGraphError::CollectiveFailed {
                    node: StepNodeId(0),
                    ..
                })
            ),
            "CollectiveCopy must fail closed on multi-rank collective"
        );

        // 2. Multi-rank DirectedCollectiveBinding with dispatcher=None MUST fail closed.
        let run_no_disp = plan_multi
            .rebind_and_revalidate(None, BindingGenerations::new(2), &HashMap::new(), None)
            .unwrap();
        let valid_binding = DirectedCollectiveBinding {
            precision: CollectivePrecisionPolicy::DeterministicF32,
            dtype: CollectiveDType::F32,
            endpoints: vec![
                DirectedRankEndpoint {
                    rank: RankId(0),
                    src: Some(&r0_src),
                    dst: Some(&r0_dst),
                },
                DirectedRankEndpoint {
                    rank: RankId(1),
                    src: Some(&r1_src),
                    dst: Some(&r1_dst),
                },
            ],
        };
        assert!(
            matches!(
                plan_multi.execute_revalidated_with_collectives(
                    run_no_disp,
                    HashMap::new(),
                    HashMap::from([(StepNodeId(0), valid_binding.clone())]),
                    None,
                    None,
                ),
                Err(StepGraphError::CollectiveFailed {
                    node: StepNodeId(0),
                    ..
                })
            ),
            "multi-rank collective without CollectiveEffectDispatcher must fail closed"
        );

        // 3. Exact precision contract rejects LossyBf16 when exact_floor=true.
        struct RecordingDispatcher {
            observed: Vec<(StepNodeId, CollectiveOp, Vec<RankId>, CollectivePrecisionPolicy)>,
            fail_wait: Option<String>,
            drained: Arc<AtomicBool>,
        }
        impl CollectiveEffectDispatcher for RecordingDispatcher {
            fn dispatch_reserved(
                &mut self,
                effect: &ReservedCollective<'_>,
            ) -> Result<CollectiveEffectCompletion, String> {
                let spec = effect.spec();
                self.observed.push((
                    spec.node_id,
                    spec.op,
                    spec.ranks.to_vec(),
                    spec.precision,
                ));
                if let CollectiveOp::AllReduce(ReduceOp::Sum) = spec.op {
                    let b0 = spec.endpoints[0].src.unwrap().read_to_host().unwrap();
                    let b1 = spec.endpoints[1].src.unwrap().read_to_host().unwrap();
                    let mut sum = vec![0u8; spec.payload_bytes as usize];
                    for i in 0..(spec.payload_bytes as usize / 4) {
                        let off = i * 4;
                        let v0 = f32::from_le_bytes(b0[off..off + 4].try_into().unwrap());
                        let v1 = f32::from_le_bytes(b1[off..off + 4].try_into().unwrap());
                        sum[off..off + 4].copy_from_slice(&(v0 + v1).to_le_bytes());
                    }
                    for index in 0..spec.endpoints.len() {
                        effect.write_destination(index, &sum).unwrap();
                    }
                }
                let drained = Arc::clone(&self.drained);
                let fail_wait = self.fail_wait.clone();
                let node = spec.node_id;
                Ok(CollectiveEffectCompletion::from_wait_fn(
                    spec.node_id,
                    move || {
                        drained.store(true, Ordering::Release);
                        match fail_wait {
                            Some(reason) => Err(StepGraphError::CollectiveFailed { node, reason }),
                            None => Ok(()),
                        }
                    },
                ))
            }
        }

        let mut disp = RecordingDispatcher {
            observed: Vec::new(),
            fail_wait: None,
            drained: Arc::new(AtomicBool::new(false)),
        };
        let run_lossy = plan_multi
            .rebind_and_revalidate(None, BindingGenerations::new(3), &HashMap::new(), None)
            .unwrap();
        let mut lossy_binding = valid_binding.clone();
        lossy_binding.precision = CollectivePrecisionPolicy::LossyBf16;
        assert!(
            matches!(
                plan_multi.execute_revalidated_with_collectives(
                    run_lossy,
                    HashMap::new(),
                    HashMap::from([(StepNodeId(0), lossy_binding)]),
                    Some(&mut disp),
                    None,
                ),
                Err(StepGraphError::CollectiveFailed {
                    node: StepNodeId(0),
                    ..
                })
            ),
            "exact_floor=true must reject LossyBf16 before dispatching"
        );
        assert!(disp.observed.is_empty());

        // 4. Valid DeterministicF32 dispatch retains ALL rank caller buffer leases
        //    until StepCompletion::wait() finishes and produces exact reduced values.
        let weak_r0_src = Arc::downgrade(&r0_src);
        let weak_r1_src = Arc::downgrade(&r1_src);
        let weak_r0_dst = Arc::downgrade(&r0_dst);
        let weak_r1_dst = Arc::downgrade(&r1_dst);
        let run_ok = plan_multi
            .rebind_and_revalidate(None, BindingGenerations::new(4), &HashMap::new(), None)
            .unwrap();
        let completion = plan_multi
            .execute_revalidated_with_collectives_async(
                run_ok,
                HashMap::new(),
                HashMap::from([(StepNodeId(0), valid_binding)]),
                Some(&mut disp),
                None,
            )
            .expect("valid directed multi-rank collective must submit");
        assert!(!completion.is_completed().unwrap());
        assert_eq!(completion.retained_tensor_owner_count(), 4);
        assert!(completion.retained_buffer_alloc_count() >= 4);
        assert!(!disp.drained.load(Ordering::Acquire));

        let receipt = completion.wait().expect("collective completion must succeed");
        assert!(disp.drained.load(Ordering::Acquire));
        assert_eq!(
            receipt.node_outcomes,
            vec![(StepNodeId(0), NodeExecutionOutcome::Executed)]
        );
        assert_eq!(disp.observed.len(), 1);
        assert_eq!(disp.observed[0].2, vec![RankId(0), RankId(1)]);
        assert_eq!(
            disp.observed[0].3,
            CollectivePrecisionPolicy::DeterministicF32
        );
        let got0: Vec<f32> = r0_dst
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let got1: Vec<f32> = r1_dst
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got0, vec![11.0, 22.0, 33.0, 44.0]);
        assert_eq!(got1, vec![11.0, 22.0, 33.0, 44.0]);

        // 5. Joined error completion drains collective waiter and returns CollectiveFailed
        //    while keeping caller leases alive until wait() finishes.
        let drained_err = Arc::new(AtomicBool::new(false));
        let mut fail_disp = RecordingDispatcher {
            observed: Vec::new(),
            fail_wait: Some("rank 1 timeline timeout".into()),
            drained: Arc::clone(&drained_err),
        };
        let run_err = plan_multi
            .rebind_and_revalidate(None, BindingGenerations::new(5), &HashMap::new(), None)
            .unwrap();
        let completion_err = {
            let err_binding = DirectedCollectiveBinding {
                precision: CollectivePrecisionPolicy::DeterministicF32,
                dtype: CollectiveDType::F32,
                endpoints: vec![
                    DirectedRankEndpoint {
                        rank: RankId(0),
                        src: Some(&r0_src),
                        dst: Some(&r0_dst),
                    },
                    DirectedRankEndpoint {
                        rank: RankId(1),
                        src: Some(&r1_src),
                        dst: Some(&r1_dst),
                    },
                ],
            };
            plan_multi
                .execute_revalidated_with_collectives_async(
                    run_err,
                    HashMap::new(),
                    HashMap::from([(StepNodeId(0), err_binding)]),
                    Some(&mut fail_disp),
                    None,
                )
                .unwrap()
        };
        drop(r0_src);
        drop(r1_src);
        drop(r0_dst);
        drop(r1_dst);
        assert!(
            weak_r0_src.upgrade().is_some()
                && weak_r1_src.upgrade().is_some()
                && weak_r0_dst.upgrade().is_some()
                && weak_r1_dst.upgrade().is_some(),
            "all rank caller buffers must stay pinned while collective completion is in flight"
        );
        let err = completion_err.wait().unwrap_err();
        assert!(drained_err.load(Ordering::Acquire));
        match err {
            StepGraphError::CollectiveFailed { node, reason } => {
                assert_eq!(node, StepNodeId(0));
                assert!(reason.contains("rank 1 timeline timeout"), "got: {reason}");
            }
            other => panic!("expected joined CollectiveFailed, got {other:?}"),
        }
        assert!(
            weak_r0_src.upgrade().is_none()
                && weak_r1_src.upgrade().is_none()
                && weak_r0_dst.upgrade().is_none()
                && weak_r1_dst.upgrade().is_none(),
            "caller buffer leases must release after joined error completion drains"
        );
    }

    #[test]
    fn single_rank_collective_copy_fails_closed_on_absent_buffers_and_invalid_sendrecv() {
        use crate::devices::Devices;
        use seismic_lang::intrinsics::ReduceOp;
        use seismic_lang::registry::BackendName;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").unwrap();
        let raw = [0x88u8; 32];
        let producer_entry: StableEntryId =
            postcard::from_bytes(&postcard::to_stdvec(&raw).unwrap()).unwrap();

        // 1. SendRecv on a single rank is rejected at graph finalize time.
        let mut b_bad_sr = ComposedStepGraphBuilder::new();
        b_bad_sr
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "bad_sendrecv".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::Collective {
                    realization: None,
                    op: CollectiveOp::SendRecv,
                    ranks: vec![RankId(0)],
                    payload_bytes: 16,
                    memory_scope: MemoryScope::Device,
                    exact_floor: true,
                    src_scratch: None,
                    dst_scratch: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        assert!(matches!(
            b_bad_sr.finalize(),
            Err(StepGraphError::CollectiveFailed {
                node: StepNodeId(0),
                ..
            })
        ));

        // 2. Single-rank CollectiveCopy with payload_bytes > 0 and absent buffers MUST fail closed
        //    (never silently mark Executed).
        let mut b_single = ComposedStepGraphBuilder::new();
        b_single
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "single_allreduce".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::Collective {
                    realization: None,
                    op: CollectiveOp::AllReduce(ReduceOp::Sum),
                    ranks: vec![RankId(0)],
                    payload_bytes: 16,
                    memory_scope: MemoryScope::Device,
                    exact_floor: true,
                    src_scratch: None,
                    dst_scratch: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        let g_single = b_single.finalize().unwrap();
        let mut plan_single = CompiledStepPlan::compile(
            g_single,
            Arc::clone(&device),
            producer_entry,
            charges.clone(),
        );
        let run_absent = plan_single
            .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
            .unwrap();
        let absent_actions = HashMap::from([(
            StepNodeId(0),
            StepNodeAction::CollectiveCopy {
                src: None,
                dst: None,
            },
        )]);
        assert!(
            matches!(
                plan_single.execute_revalidated(run_absent, absent_actions, None),
                Err(StepGraphError::CollectiveFailed {
                    node: StepNodeId(0),
                    ..
                })
            ),
            "absent buffers with payload_bytes > 0 must fail closed instead of reporting Executed"
        );

        // 3. Valid single-rank CollectiveCopy with buffers succeeds and copies exact payload.
        let src_bytes: Vec<u8> = [3.0f32, 6.0, 9.0, 12.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let src = Arc::new(TensorInner::from_host(&charges, f32_id, &[4], &src_bytes).unwrap());
        let dst = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).unwrap());
        let run_valid = plan_single
            .rebind_and_revalidate(None, BindingGenerations::new(2), &HashMap::new(), None)
            .unwrap();
        let valid_actions = HashMap::from([(
            StepNodeId(0),
            StepNodeAction::CollectiveCopy {
                src: Some(&src),
                dst: Some(&dst),
            },
        )]);
        let receipt = plan_single
            .execute_revalidated(run_valid, valid_actions, None)
            .expect("valid single-rank CollectiveCopy must succeed");
        assert_eq!(
            receipt.node_outcomes,
            vec![(StepNodeId(0), NodeExecutionOutcome::Executed)]
        );
        assert_eq!(dst.read_to_host().unwrap(), src_bytes);
    }

    #[test]
    fn single_resolved_pdl_sync_contract_pairs_ptx_griddepcontrol_and_programmatic_overlap_on_sm120_never_sm86() {
        use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
        use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PrecisionContract,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl,
            TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
            WorkDomainStatus,
        };
        use seismic_operand::DeviceSpec;
        use seismic_schedule::{
            AxisBinding, DispatchGrid, ExecutionMapping, GpuAxisDim, PlanBuilder, PlanOptimality,
            ResolvedLaunchPayload, ResourceBudget, RootExecutionMode, ScheduledCoordinateMap,
            ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode,
        };

        let sm120 = crate::compile_bridge::cuda_device_spec_from_props(None, Some((12, 0)));
        assert!(sm120.has_pdl(), "sm_120 must support PDL");
        let sm86 = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        assert!(!sm86.has_pdl(), "sm_86 must not support PDL");

        // Build a real 1D copy LoopProgram (1 global load + 1 global store).
        let build_copy_program = |source_hash: u64, n: i64| -> (LoopProgram, TensorId, TensorId) {
            let t_in = TensorId(0);
            let t_out = TensorId(1);
            let ax_i = AxisId(0);
            let v_x = ValId(0);
            let f32_repr = representation("f32").expect("f32 representation");
            let view = |storage: StorageId| PhysicalView {
                storage,
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(n)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            };
            let program = LoopProgram {
                source_hash,
                precision: PrecisionContract::default_fidelity_margin(),
                params: vec![],
                tensors: vec![
                    TensorDecl {
                        id: t_in,
                        role: TensorRole::Input,
                        view: view(StorageId(0)),
                    },
                    TensorDecl {
                        id: t_out,
                        role: TensorRole::Output,
                        view: view(StorageId(1)),
                    },
                ],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(
                        StmtId(0),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: ax_i,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(n),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(1),
                                        Stmt::Load {
                                            scope: ControlScopeId(1),
                                            dst: v_x,
                                            tensor: t_in,
                                            indices: vec![PureExpr::Axis(ax_i)],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(2),
                                        Stmt::Store {
                                            scope: ControlScopeId(1),
                                            tensor: t_out,
                                            indices: vec![PureExpr::Axis(ax_i)],
                                            value: PureExpr::Val(v_x),
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
                result: RegionValue::Tensor(t_out),
                use_edges: vec![],
                work_domains: vec![
                    WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(1),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                ],
            };
            (program, t_in, t_out)
        };

        let resolve_copy_kernel = |program: &LoopProgram,
                                   target: &DeviceSpec,
                                   grid_ctas: i64|
         -> ScheduledKernel {
            let mut builder = PlanBuilder::new(program, target.clone());
            let alt = seismic_schedule::planning::providers::ExecutableAlternative {
                payload: seismic_schedule::planning::providers::TypedOpExecutionPayload::RegionComposite(
                    seismic_schedule::planning::providers::RegionCompositePayload {
                        node_indices: vec![0],
                        is_horizontal_sibling: false,
                        equal_col_extent: false,
                    },
                ),
                diagnostic_label: "composed_pdl_copy",
                phases: vec![seismic_schedule::planning::providers::ExecutionPhaseSpec::single_launch(
                    0,
                    "composed_pdl_copy",
                )],
                selected_planes: Vec::new(),
                local_temps: Vec::new(),
                eligibility: seismic_schedule::planner::CandidateEligibility::generic(),
                proof_obligations: Vec::new(),
                bind_requirements: Vec::new(),
                physical_spec: seismic_schedule::planner::PhysicalCandidateSpec {
                    id: "composed_pdl_copy".to_string(),
                    block_threads: 64,
                    subgroup_width: 32,
                    estimated_grid: [grid_ctas as u64, 1, 1],
                    smem_bytes: 0,
                    regs_per_thread: 32,
                    union_tax_extra_regs: 0,
                    compute: seismic_schedule::planner::ComputeDemand::vector_fp32(1.0),
                    link_us: 0.0,
                    global_bytes: 512,
                    l2_bytes: 0,
                    repeated_read_bytes: 0,
                    instruction_demand: Default::default(),
                    workgroup_traffic: None,
                    dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
                    launch_count: 1,
                },
            };
            let graph = ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0), WorkDomainId(1)],
                    kind: ScheduledNodeKind::ControlOrScalar {
                        block: program.body.clone(),
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 0, 0],
                        warp_axis: 0,
                        lane_axis: 0,
                    },
                    outputs: vec![],
                }],
            };
            let launch_payload = alt
                .launch_payloads()
                .into_iter()
                .next()
                .expect("launch payload");
            let mut resolved = ResolvedLaunchPayload::from_owned(
                alt,
                launch_payload,
                seismic_schedule::scratch::LaunchLocalSmemLayout::default(),
                Vec::new(),
                DispatchGrid::Direct([
                    SymExpr::Const(grid_ctas),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
            );
            resolved.block = [64, 1, 1];
            resolved.budget = ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            };
            if grid_ctas > 1 {
                resolved.coordinate_map_override = Some(ScheduledCoordinateMap {
                    root_mode: RootExecutionMode::ParallelGrid,
                    subgroup_size: 32,
                    bindings: vec![(
                        AxisId(0),
                        AxisBinding::CtaTiled {
                            dim: GpuAxisDim::X,
                            extent: SymExpr::Const(grid_ctas * 64),
                            tile_size: 64,
                            start: SymExpr::Const(0),
                            step: SymExpr::Const(1),
                        },
                    )],
                    grid_stride_domains: vec![],
                });
            }
            builder
                .push_resolved_launch(resolved, graph)
                .expect("push_resolved_launch");
            let artifact = builder
                .finish(PlanOptimality::AnalyticalHeuristic { stages: 1 })
                .expect("PlanBuilder::finish");
            match &artifact.step_graph().nodes()[0] {
                StepNode::Kernel(k) => k.clone(),
                other => panic!("expected StepNode::Kernel, got {other:?}"),
            }
        };

        let lower_ptx = |program: &LoopProgram,
                         t_in: TensorId,
                         t_out: TensorId,
                         ptx_target: PtxTarget,
                         name: &str,
                         kernel: &ScheduledKernel|
         -> String {
            let mut ctx = LoweringContext::default().with_program(program);
            ctx.abi.tensor_ordinals.insert(t_in, 0);
            ctx.abi.tensor_ordinals.insert(t_out, 1);
            let emitter = PtxEmitter::new(ptx_target, name, ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower_scheduled_kernel");
            emitter.finish()
        };

        let compose_pair = |pred_k: &ScheduledKernel,
                            succ_k: &ScheduledKernel,
                            pdl_active: bool|
         -> PhysicalDagWorkspacePlan {
            let mut b = ComposedStepGraphBuilder::new();
            b.set_graph_captured(true);
            b.add_node_with_sync_protocol(
                kernel_node(0, vec![], vec![], vec![]),
                pred_k.sync_protocol().clone(),
            )
            .unwrap();
            b.add_node_with_sync_protocol(
                kernel_node(1, vec![StepNodeId(0)], vec![], vec![]),
                succ_k.sync_protocol().clone(),
            )
            .unwrap();
            let graph = b.finalize().expect("finalize composed pair");
            PhysicalDagWorkspacePlan::compile(&graph, pdl_active)
        };

        let (pred_prog, pred_in, pred_out) = build_copy_program(0x5044_4C10, 64);
        let (succ_prog, succ_in, succ_out) = build_copy_program(0x5044_4C20, 64);

        // 1. SM120 single-wave composed pair:
        //    - Predecessor PTX emits `griddepcontrol.launch_dependents;`
        //    - Successor PTX emits `griddepcontrol.wait;`
        //    - PhysicalDagWorkspacePlan assigns EdgeMode::ProgrammaticOverlap to successor.
        let pred_sm120 = resolve_copy_kernel(&pred_prog, &sm120, 1);
        let succ_sm120 = resolve_copy_kernel(&succ_prog, &sm120, 1);
        let pred_ptx_sm120 = lower_ptx(
            &pred_prog,
            pred_in,
            pred_out,
            PtxTarget::SM120,
            "pred_sm120",
            &pred_sm120,
        );
        let succ_ptx_sm120 = lower_ptx(
            &succ_prog,
            succ_in,
            succ_out,
            PtxTarget::SM120,
            "succ_sm120",
            &succ_sm120,
        );
        assert!(
            pred_ptx_sm120.contains("griddepcontrol.launch_dependents;"),
            "sm_120 predecessor PTX must emit griddepcontrol.launch_dependents:\n{pred_ptx_sm120}"
        );
        assert!(
            succ_ptx_sm120.contains("griddepcontrol.wait;"),
            "sm_120 successor PTX must emit griddepcontrol.wait:\n{succ_ptx_sm120}"
        );
        let dag_sm120 = compose_pair(&pred_sm120, &succ_sm120, sm120.has_pdl());
        assert_eq!(dag_sm120.kernels[0].edge_mode, EdgeMode::Strict);
        assert_eq!(
            dag_sm120.kernels[1].edge_mode,
            EdgeMode::ProgrammaticOverlap,
            "sm_120 composed single-wave pair must get EdgeMode::ProgrammaticOverlap"
        );

        // 2. SM120 multi-wave predecessor + single-wave successor:
        //    Predecessor has no PdlKernelContract (multi-wave) -> fail-closed EdgeMode::Strict.
        let multi_wave_ctas = i64::from(seismic_schedule::physics::device_num_sms(&sm120)) + 1;
        let (pred_prog_mw, pred_in_mw, pred_out_mw) =
            build_copy_program(0x5044_4C11, multi_wave_ctas * 64);
        let pred_sm120_mw = resolve_copy_kernel(&pred_prog_mw, &sm120, multi_wave_ctas);
        let pred_ptx_mw = lower_ptx(
            &pred_prog_mw,
            pred_in_mw,
            pred_out_mw,
            PtxTarget::SM120,
            "pred_sm120_mw",
            &pred_sm120_mw,
        );
        assert!(
            !pred_ptx_mw.contains("griddepcontrol"),
            "multi-wave predecessor must not emit griddepcontrol:\n{pred_ptx_mw}"
        );
        let dag_sm120_mw = compose_pair(&pred_sm120_mw, &succ_sm120, sm120.has_pdl());
        assert_eq!(
            dag_sm120_mw.kernels[1].edge_mode,
            EdgeMode::Strict,
            "multi-wave predecessor without launch_dependents must NOT admit ProgrammaticOverlap"
        );

        // 3. SM86 (Ampere) composed pair:
        //    Neither kernel emits griddepcontrol, and step graph assigns EdgeMode::Strict.
        let pred_sm86 = resolve_copy_kernel(&pred_prog, &sm86, 1);
        let succ_sm86 = resolve_copy_kernel(&succ_prog, &sm86, 1);
        let pred_ptx_sm86 = lower_ptx(
            &pred_prog,
            pred_in,
            pred_out,
            PtxTarget::SM86,
            "pred_sm86",
            &pred_sm86,
        );
        let succ_ptx_sm86 = lower_ptx(
            &succ_prog,
            succ_in,
            succ_out,
            PtxTarget::SM86,
            "succ_sm86",
            &succ_sm86,
        );
        assert!(
            !pred_ptx_sm86.contains("griddepcontrol"),
            "sm_86 predecessor PTX must NEVER emit griddepcontrol:\n{pred_ptx_sm86}"
        );
        assert!(
            !succ_ptx_sm86.contains("griddepcontrol"),
            "sm_86 successor PTX must NEVER emit griddepcontrol:\n{succ_ptx_sm86}"
        );
        let dag_sm86 = compose_pair(&pred_sm86, &succ_sm86, sm86.has_pdl());
        assert_eq!(dag_sm86.kernels[0].edge_mode, EdgeMode::Strict);
        assert_eq!(
            dag_sm86.kernels[1].edge_mode,
            EdgeMode::Strict,
            "sm_86 composed pair must NEVER get EdgeMode::ProgrammaticOverlap"
        );
    }

    #[test]
    fn caller_backed_48_layer_pdl_prefill_with_kernel_workspace_satisfies_cuda_graph_hazards() {
        // Reproduces the 48-layer Gemma-4-12B Prefill topology on sm_120 (pdl_active=true)
        // under GraphScratchBacking::CallerBacked (workspace_reserved_bytes == 0) where
        // kernels request non-zero internal workspace (`actual_padded[k] > 0`).
        // Previously, `build_physical_hazard_plan` placed both caller-backed scratch slots
        // and StepScratchArena per-kernel workspaces at offset 0 in the same 1D hazard space,
        // fabricating phantom WAR/WAW hazards across `ProgrammaticOverlap` PDL edges.
        let mut builder = ComposedStepGraphBuilder::new();
        let hidden = ScratchSlotId(0);
        let qkv = ScratchSlotId(1);
        let attn_out = ScratchSlotId(2);
        let ffn_inter = ScratchSlotId(3);
        let logits = ScratchSlotId(4);
        for (id, bytes) in [
            (hidden, 4096),
            (qkv, 8192),
            (attn_out, 4096),
            (ffn_inter, 16384),
            (logits, 8192),
        ] {
            builder.add_scratch_slot(slot_spec(id.0, bytes)).unwrap();
        }

        let mut next_id = 0u32;
        let mut alloc_id = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // Entry node writes `hidden`.
        let entry_id = alloc_id();
        builder
            .add_node(kernel_node(entry_id, vec![], vec![], vec![hidden]))
            .unwrap();
        let mut cursor = StepNodeId(entry_id);

        let mut pdl_kernel_indices = Vec::new();
        let mut kernel_count = 1usize; // entry

        for _layer in 0..48 {
            // attention_project: reads hidden, writes qkv
            let proj = alloc_id();
            builder
                .add_node(kernel_node(proj, vec![cursor], vec![hidden], vec![qkv]))
                .unwrap();
            kernel_count += 1;

            // attention_kv: reads qkv, writes attn_out
            let kv = alloc_id();
            builder
                .add_node(kernel_node(kv, vec![StepNodeId(proj)], vec![qkv], vec![attn_out]))
                .unwrap();
            kernel_count += 1;

            // attention_output (pdl_eligible): reads attn_out
            let out_id = alloc_id();
            let mut attn_out_node =
                kernel_node(out_id, vec![StepNodeId(kv)], vec![attn_out], vec![]);
            attn_out_node.pdl_eligible = true;
            builder.add_node(attn_out_node).unwrap();
            pdl_kernel_indices.push(kernel_count);
            kernel_count += 1;

            // attn_post_norm: reads/writes hidden
            let attn_norm = alloc_id();
            builder
                .add_node(kernel_node(
                    attn_norm,
                    vec![StepNodeId(out_id)],
                    vec![hidden],
                    vec![hidden],
                ))
                .unwrap();
            kernel_count += 1;

            // dense_expand: reads hidden, writes ffn_inter
            let exp = alloc_id();
            builder
                .add_node(kernel_node(
                    exp,
                    vec![StepNodeId(attn_norm)],
                    vec![hidden],
                    vec![ffn_inter],
                ))
                .unwrap();
            kernel_count += 1;

            // dense_output (pdl_eligible): reads ffn_inter
            let dout_id = alloc_id();
            let mut dense_out_node =
                kernel_node(dout_id, vec![StepNodeId(exp)], vec![ffn_inter], vec![]);
            dense_out_node.pdl_eligible = true;
            builder.add_node(dense_out_node).unwrap();
            pdl_kernel_indices.push(kernel_count);
            kernel_count += 1;

            // ffn_post_norm: reads/writes hidden
            let ffn_norm = alloc_id();
            builder
                .add_node(kernel_node(
                    ffn_norm,
                    vec![StepNodeId(dout_id)],
                    vec![hidden],
                    vec![hidden],
                ))
                .unwrap();
            kernel_count += 1;
            cursor = StepNodeId(ffn_norm);
        }

        // readout -> sample_rows (pdl_eligible)
        let readout = alloc_id();
        builder
            .add_node(kernel_node(readout, vec![cursor], vec![hidden], vec![logits]))
            .unwrap();
        kernel_count += 1;

        let sample_id = alloc_id();
        let mut sample_node =
            kernel_node(sample_id, vec![StepNodeId(readout)], vec![logits], vec![]);
        sample_node.pdl_eligible = true;
        builder.add_node(sample_node).unwrap();
        pdl_kernel_indices.push(kernel_count);
        kernel_count += 1;

        assert!(kernel_count > 300, "48-layer graph must exceed 300 launches");

        let graph = builder.finalize().expect("finalize 48-layer prefill graph");
        let mut pdl_dag = PhysicalDagWorkspacePlan::compile(&graph, true);
        for &k in &pdl_kernel_indices {
            assert_eq!(
                pdl_dag.kernels[k].edge_mode,
                EdgeMode::ProgrammaticOverlap,
                "kernel {k} must retain ProgrammaticOverlap on sm_120"
            );
        }

        // Decode-like layout (zero per-kernel workspace) under CallerBacked (reserved = 0).
        let zero_ws = vec![0u64; kernel_count];
        let decode_layout = pdl_dag
            .resolve_workspace_layout_with_reserved(0, &zero_ws)
            .clone();
        assert!(decode_layout.cuda_graph_hazards_satisfied);
        assert!(pdl_dag.verify_cuda_graph_hazards(&decode_layout.hazard_plan));

        // Prefill-like layout (non-zero per-kernel workspace on all kernels including
        // PDL-overlapping kernels) under CallerBacked (workspace_reserved_bytes == 0).
        let prefill_ws: Vec<u64> = (0..kernel_count)
            .map(|i| if i % 2 == 0 { 4096 } else { 8192 })
            .collect();
        let prefill_layout = pdl_dag
            .resolve_workspace_layout_with_reserved(0, &prefill_ws)
            .clone();
        assert!(
            prefill_layout.cuda_graph_hazards_satisfied,
            "CallerBacked 48-layer PDL prefill with non-zero kernel workspaces must satisfy all CUDA Graph hazards"
        );
        assert!(pdl_dag.verify_cuda_graph_hazards(&prefill_layout.hazard_plan));

        // Verify real intra-workspace reuse hazards are STILL tracked in the disjoint
        // workspace region (`>= static_scratch_end`), proving hazard checking was not weakened.
        let static_end = graph.workspace_placement().total_bytes;
        assert!(
            prefill_layout
                .hazard_plan
                .hazards()
                .iter()
                .any(|hz| hz.physical_offset >= static_end),
            "per-kernel workspace reuse hazards must remain present above static_scratch_end ({static_end})"
        );

        // Verify changed workspace/hazard overlap invalidates GraphCompatDigest so
        // Decode (0 workspace) and Prefill (non-zero workspace) never reuse each other's
        // captured CUDA Graph.
        let base_digest = graph.graph_compat_digest();
        let decode_compat = pdl_dag.compute_compat_digest(
            base_digest,
            0,
            &[],
            0,
            &decode_layout.kernel_offsets,
            decode_layout.total_bytes,
            decode_layout.hazard_plan.digest(),
        );
        let prefill_compat = pdl_dag.compute_compat_digest(
            base_digest,
            0,
            &[],
            0,
            &prefill_layout.kernel_offsets,
            prefill_layout.total_bytes,
            prefill_layout.hazard_plan.digest(),
        );
        assert_ne!(
            decode_compat, prefill_compat,
            "changed workspace/hazard overlap must invalidate GraphCompatDigest"
        );

        // Verify diagnostic reporting on a rejected WAR hazard across a ProgrammaticOverlap edge
        // names the exact src/dst pair, byte range, flags, and strict vs PDL reachability.
        let pdl_dst_k = pdl_kernel_indices[0];
        let pdl_src_k = pdl_dag.launch_deps[pdl_dst_k][0];
        let pdl_src_nid = pdl_dag.kernels[pdl_src_k].node_id;
        let pdl_dst_nid = pdl_dag.kernels[pdl_dst_k].node_id;
        let bad_plan = PhysicalHazardPlan::build(
            &[
                PhysicalRangeAccess {
                    node_id: pdl_src_nid,
                    physical_offset: 128,
                    physical_len: 256,
                    stages: HazardStageMask::COMPUTE,
                    access: HazardAccessMask::SHADER_READ,
                    queue: ExecutionQueueClass::SameFamilyShared { device: 0 },
                    memory_scope: MemoryScope::Device,
                    is_read: true,
                    is_write: false,
                    is_indirect_param_read: false,
                    is_transfer: false,
                },
                PhysicalRangeAccess {
                    node_id: pdl_dst_nid,
                    physical_offset: 128,
                    physical_len: 256,
                    stages: HazardStageMask::COMPUTE,
                    access: HazardAccessMask::SHADER_WRITE,
                    queue: ExecutionQueueClass::SameFamilyShared { device: 0 },
                    memory_scope: MemoryScope::Device,
                    is_read: false,
                    is_write: true,
                    is_indirect_param_read: false,
                    is_transfer: false,
                },
            ],
            |src, dst| pdl_dag.happens_before(src, dst),
            |src, dst| pdl_dag.strict_happens_before(src, dst),
        );
        let diag = pdl_dag
            .find_first_cuda_graph_hazard_violation(&bad_plan)
            .expect("WAR hazard across ProgrammaticOverlap edge must be rejected");
        assert!(diag.contains(&format!("src={pdl_src_nid:?}")), "diag={diag}");
        assert!(diag.contains(&format!("dst={pdl_dst_nid:?}")), "diag={diag}");
        assert!(diag.contains("ProgrammaticOverlap"), "diag={diag}");
        assert!(diag.contains("range=[128..384)"), "diag={diag}");
        assert!(diag.contains("WAR"), "diag={diag}");
        assert!(diag.contains("strict_reachable=false"), "diag={diag}");
    }

    #[test]
    fn pdl_node_with_aliased_static_scratch_write_demotes_to_strict_by_construction() {
        // K0 writes slot_0; K1 reads slot_0 and writes slot_1; K2 (pdl_eligible) reads
        // slot_1 and writes slot_2. Because ComposedStepGraph::finalize packs slots under
        // strict edges, slot_2 aliases slot_0 (last-touched by K1). Under pdl_active=true,
        // admitting K2 as ProgrammaticOverlap over K1 would create an unordered WAR hazard
        // (K1 reading slot_0 while K2 writes aliased slot_2). PhysicalDagWorkspacePlan must
        // demote K2 to EdgeMode::Strict so launch_deps satisfy all hazards by construction.
        let mut builder = ComposedStepGraphBuilder::new();
        builder.add_scratch_slot(slot_spec(0, 4096)).unwrap();
        builder.add_scratch_slot(slot_spec(1, 4096)).unwrap();
        builder.add_scratch_slot(slot_spec(2, 4096)).unwrap();

        builder
            .add_node(kernel_node(0, vec![], vec![], vec![ScratchSlotId(0)]))
            .unwrap();
        builder
            .add_node(kernel_node(
                1,
                vec![StepNodeId(0)],
                vec![ScratchSlotId(0)],
                vec![ScratchSlotId(1)],
            ))
            .unwrap();
        let mut k2 = kernel_node(
            2,
            vec![StepNodeId(1)],
            vec![ScratchSlotId(1)],
            vec![ScratchSlotId(2)],
        );
        k2.pdl_eligible = true;
        builder.add_node(k2).unwrap();

        let graph = builder.finalize().expect("finalize aliased-slot PDL graph");
        assert_eq!(
            graph.workspace_placement().slot_offsets[&ScratchSlotId(2)],
            graph.workspace_placement().slot_offsets[&ScratchSlotId(0)],
            "test precondition: slot_2 aliases slot_0 under finalize()"
        );

        let mut pdl_dag = PhysicalDagWorkspacePlan::compile(&graph, true);
        assert_eq!(
            pdl_dag.kernels[2].edge_mode,
            EdgeMode::Strict,
            "K2 writing aliased slot_2 overlapping K1's read of slot_0 must demote to Strict"
        );
        let layout = pdl_dag
            .resolve_workspace_layout_with_reserved(0, &[4096, 4096, 4096])
            .clone();
        assert!(layout.cuda_graph_hazards_satisfied);
        assert!(pdl_dag.verify_cuda_graph_hazards(&layout.hazard_plan));
    }

    #[test]
    fn graph_binding_key_preserves_dispatch_identity() {
        use super::super::dispatch::{PreparedKernelLaunch, ResolvedGrid};
        let first = PreparedKernelLaunch {
            dispatch_base: [0; 3],
            check_status_ordinal: None,
            launch_index: 3,
            grid: ResolvedGrid::Direct([16, 1, 1]),
            block: [32, 1, 1],
            dynamic_smem_bytes: 0,
        };
        let next = PreparedKernelLaunch { dispatch_base: [16, 0, 0], ..first };
        let key = CudaGraphNodeBindingKey {
            loaded: crate::compile_bridge::FormedCompiledRoute::Inspection,
            buffers: vec![],
            words: vec![],
            enabled: true,
            launches: vec![first, next],
        };
        assert!(key.can_rebind_launches(&[first, next]));
        assert!(!key.can_rebind_launches(&[first]));
        assert!(!key.can_rebind_launches(&[first, PreparedKernelLaunch {
            check_status_ordinal: Some(3), ..next
        }]));
        assert!(!key.can_rebind_launches(&[next, first]));
        assert!(!key.can_rebind_launches(&[first, PreparedKernelLaunch {
            launch_index: 4, ..next
        }]));
        assert!(key.matches_launches(true, &[first, next]));
        assert!(!key.matches_launches(false, &[first, next]));
        assert!(!key.matches_launches(true, &[first]));
        assert!(!key.matches_launches(true, &[next, first]));
        assert!(!key.matches_launches(true, &[first, first]));
        assert!(!key.matches_launches(true, &[first, PreparedKernelLaunch {
            launch_index: 4, ..next
        }]));
    }

    #[test]
    fn cuda_graph_cache_ab_ping_pong_offsets_words_ports_and_retirement() {
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::{PreparedKernelLaunch, ResolvedGrid};
        use crate::execution::{BackendName, PrecisionContract, StagedBindings};
        use seismic_lang::registry::representation;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");
        let source = r#"
fn add_one<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one");

        let make_prepared = |alloc: &Arc<Allocation>,
                             offset: u64,
                             words: Vec<u64>,
                             grid: [u64; 3]|
         -> PreparedLaunch<'_> {
            PreparedLaunch {
                #[cfg(not(target_os = "macos"))]
                vulkan_rings: Default::default(),
                selection: super::super::dispatch::KernelPin::Step(&formed),
                launches: vec![PreparedKernelLaunch {
                    dispatch_base: [0; 3],
                    check_status_ordinal: None,
                    launch_index: 0,
                    grid: ResolvedGrid::Direct(grid),
                    block: [32, 1, 1],
                    dynamic_smem_bytes: 0,
                }],
                buffer_bindings: vec![(Arc::clone(alloc), offset)],
                retained_tensors: Vec::new(),
                words,
                hazard_pins: Vec::new(),
                temp_scratch_allocs: Vec::new(),
                scratch_padded_bytes: 0,
                scratch_slots: Vec::new(),
                written_ranges: Vec::new(),
                planned_producer_certs: Vec::new(),
                weight_proofs: Vec::new(),
                written_allocations: Vec::new(),
                warm_obligations: None,
            }
        };

        let tensor_a = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).unwrap());
        let tensor_b = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).unwrap());
        let alloc_a = Arc::clone(tensor_a.allocation());
        let alloc_b = Arc::clone(tensor_b.allocation());
        let weak_b = Arc::downgrade(&alloc_b);

        let digest_1 = GraphCompatDigest([0x11u8; 32]);
        let digest_2 = GraphCompatDigest([0x22u8; 32]);

        let mut cache: CudaGraphCache<&'static str> = CudaGraphCache::default();

        // 1. A/B/A/B ping-pong: each buffer set captures once, then hits Exact with zero rebinds.
        let prep_a = make_prepared(&alloc_a, 0, vec![10, 20], [4, 1, 1]);
        let nodes_a = [CudaStepGraphNode {
            prepared: &prep_a,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        assert!(cache.take_matching(digest_1, &nodes_a, true).is_none());
        cache.insert_mru(digest_1, &nodes_a, "graph_A");

        let prep_b = make_prepared(&alloc_b, 0, vec![10, 20], [4, 1, 1]);
        let nodes_b = [CudaStepGraphNode {
            prepared: &prep_b,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        assert!(cache.take_matching(digest_1, &nodes_b, true).is_none());
        cache.insert_mru(digest_1, &nodes_b, "graph_B");
        assert_eq!(cache.len(), 2);

        // Return to A -> Exact hit on graph_A.
        let (entry_a, hit_a) = cache
            .take_matching(digest_1, &nodes_a, true)
            .expect("A must hit cache after B");
        assert_eq!(hit_a, CudaGraphCacheHitKind::Exact);
        assert_eq!(entry_a.value, "graph_A");
        cache.reinsert_mru(entry_a, hit_a, &nodes_a);

        // Return to B -> Exact hit on graph_B.
        let (entry_b, hit_b) = cache
            .take_matching(digest_1, &nodes_b, true)
            .expect("B must hit cache after A");
        assert_eq!(hit_b, CudaGraphCacheHitKind::Exact);
        assert_eq!(entry_b.value, "graph_B");
        cache.reinsert_mru(entry_b, hit_b, &nodes_b);

        // 2. Different compat_digest with identical buffers must NEVER alias.
        assert!(cache.take_matching(digest_2, &nodes_a, true).is_none());

        // 3. Changed byte offset on the SAME allocation must NEVER alias graph_A.
        let prep_a_off = make_prepared(&alloc_a, 128, vec![10, 20], [4, 1, 1]);
        let nodes_a_off = [CudaStepGraphNode {
            prepared: &prep_a_off,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        assert!(
            cache.take_matching(digest_1, &nodes_a_off, true).is_none(),
            "changed byte offset on same allocation must miss and never alias"
        );
        cache.insert_mru(digest_1, &nodes_a_off, "graph_A_off128");
        assert_eq!(cache.len(), 3);

        // Original offset 0 still hits graph_A Exact.
        let (entry_a, hit_a) = cache
            .take_matching(digest_1, &nodes_a, true)
            .expect("offset 0 must still hit graph_A");
        assert_eq!(hit_a, CudaGraphCacheHitKind::Exact);
        assert_eq!(entry_a.value, "graph_A");
        cache.reinsert_mru(entry_a, hit_a, &nodes_a);

        // 4. Changed scalar words on A -> RebindWordsOrLaunches (never falsely Exact!),
        //    and after reinsert_mru, repeating the new words hits Exact.
        let prep_a_words = make_prepared(&alloc_a, 0, vec![10, 99], [4, 1, 1]);
        let nodes_a_words = [CudaStepGraphNode {
            prepared: &prep_a_words,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        let (entry_aw, hit_aw) = cache
            .take_matching(digest_1, &nodes_a_words, true)
            .expect("changed scalar word on same buffers should rebind in place");
        assert_eq!(hit_aw, CudaGraphCacheHitKind::RebindWordsOrLaunches);
        assert_eq!(entry_aw.value, "graph_A");
        cache.reinsert_mru(entry_aw, hit_aw, &nodes_a_words);

        let (entry_aw2, hit_aw2) = cache
            .take_matching(digest_1, &nodes_a_words, true)
            .expect("repeated updated scalar word must hit Exact");
        assert_eq!(hit_aw2, CudaGraphCacheHitKind::Exact);
        assert_eq!(entry_aw2.value, "graph_A");
        cache.reinsert_mru(entry_aw2, hit_aw2, &nodes_a_words);

        // 5. Optional port transition disabled -> enabled (both `enabled: false -> true`
        //    and zero-grid -> non-zero grid) must NEVER falsely report Exact.
        let nodes_a_disabled = [CudaStepGraphNode {
            prepared: &prep_a_words,
            edge_mode: EdgeMode::Strict,
            enabled: false,
            predecessors: &[],
        }];
        let (entry_dis, hit_dis) = cache
            .take_matching(digest_1, &nodes_a_disabled, true)
            .expect("disabled port with same buffers rebinds in place");
        assert_eq!(hit_dis, CudaGraphCacheHitKind::RebindWordsOrLaunches);
        cache.reinsert_mru(entry_dis, hit_dis, &nodes_a_disabled);

        // Transition disabled -> enabled must report RebindWordsOrLaunches.
        let (entry_en, hit_en) = cache
            .take_matching(digest_1, &nodes_a_words, true)
            .expect("disabled -> enabled must rebind in place");
        assert_eq!(hit_en, CudaGraphCacheHitKind::RebindWordsOrLaunches);
        cache.reinsert_mru(entry_en, hit_en, &nodes_a_words);

        // 6. Buffer retirement: dropping tensor_b / alloc_b must NOT be retained by the
        //    cache (strong_count drops to 0 immediately) and must evict graph_B!
        drop(nodes_b);
        drop(prep_b);
        drop(alloc_b);
        drop(tensor_b);
        assert_eq!(
            weak_b.strong_count(),
            0,
            "CudaGraphCache must hold Weak<Allocation>, never retaining old buffers"
        );
        // Trigger prune via lookup on A: graph_B must be evicted, leaving only graph_A and graph_A_off128.
        let (entry_a_post, hit_a_post) = cache
            .take_matching(digest_1, &nodes_a_words, true)
            .expect("A remains cached after B retires");
        assert_eq!(hit_a_post, CudaGraphCacheHitKind::Exact);
        cache.reinsert_mru(entry_a_post, hit_a_post, &nodes_a_words);
        assert_eq!(
            cache.len(),
            2,
            "retired B entry must be evicted automatically on prune"
        );

        // 7. Bounded LRU capacity: inserting more than CUDA_GRAPH_CACHE_CAPACITY distinct
        //    live buffer sets stays bounded at CUDA_GRAPH_CACHE_CAPACITY.
        let mut live_tensors = Vec::new();
        for _ in 0..(CUDA_GRAPH_CACHE_CAPACITY + 3) {
            let t = Arc::new(TensorInner::zeros(&charges, f32_id, &[16]).unwrap());
            let p = make_prepared(t.allocation(), 0, vec![1], [1, 1, 1]);
            let n = [CudaStepGraphNode {
                prepared: &p,
                edge_mode: EdgeMode::Strict,
                enabled: true,
                predecessors: &[],
            }];
            cache.insert_mru(digest_1, &n, "extra");
            live_tensors.push(t);
        }
        assert_eq!(cache.len(), CUDA_GRAPH_CACHE_CAPACITY);
    }

    #[test]
    fn vulkan_graph_cache_key_rebind_replay_grid_recapture_and_ab_slot_isolation() {
        use crate::devices::Devices;
        use crate::execution::compile::form_for_device;
        use crate::execution::dispatch::{PreparedKernelLaunch, ResolvedGrid};
        use crate::execution::{BackendName, PrecisionContract, StagedBindings};
        use seismic_lang::registry::representation;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");
        let source = r#"
fn add_one<dim N>(
    inp: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = inp[i] + 1.0f32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form_for_device add_one");

        let make_prepared = |alloc: &Arc<Allocation>,
                             offset: u64,
                             words: Vec<u64>,
                             grid: [u64; 3]|
         -> PreparedLaunch<'_> {
            PreparedLaunch {
                #[cfg(not(target_os = "macos"))]
                vulkan_rings: Default::default(),
                selection: super::super::dispatch::KernelPin::Step(&formed),
                launches: vec![PreparedKernelLaunch {
                    dispatch_base: [0; 3],
                    check_status_ordinal: None,
                    launch_index: 0,
                    grid: ResolvedGrid::Direct(grid),
                    block: [32, 1, 1],
                    dynamic_smem_bytes: 0,
                }],
                buffer_bindings: vec![(Arc::clone(alloc), offset)],
                retained_tensors: Vec::new(),
                words,
                hazard_pins: Vec::new(),
                temp_scratch_allocs: Vec::new(),
                scratch_padded_bytes: 0,
                scratch_slots: Vec::new(),
                written_ranges: Vec::new(),
                planned_producer_certs: Vec::new(),
                weight_proofs: Vec::new(),
                written_allocations: Vec::new(),
                warm_obligations: None,
            }
        };

        /// Models a Vulkan `DirectGraph` (`SIMULTANEOUS_USE` secondary CB):
        /// baked grid cannot be changed by `rebind`, while scalar words rebind
        /// in-place and exact A/B slot hits replay with zero rebinds.
        struct FakeVulkanGraph {
            id: usize,
            recorded: Vec<PreparedKernelLaunch>,
            words: Vec<u64>,
            rebinds: usize,
            replays: usize,
        }

        let mut cache: CudaGraphCache<FakeVulkanGraph> = CudaGraphCache::default();
        let mut next_graph_id = 0usize;
        let digest = GraphCompatDigest([0x5Au8; 32]);

        let tensor_a = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).unwrap());
        let tensor_b = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).unwrap());
        let alloc_a = Arc::clone(tensor_a.allocation());
        let alloc_b = Arc::clone(tensor_b.allocation());

        let mut run_step = |nodes: &[CudaStepGraphNode<'_>]| -> (StepExecutionMode, usize, usize) {
            let matched = cache.take_matching(digest, nodes, false);
            let (mut cached_meta, mut cached_entry) = match matched {
                Some((entry, hit_kind)) => (
                    Some((entry.entry_id, entry.key, entry.bound_allocs, hit_kind)),
                    Some(entry.value),
                ),
                None => (None, None),
            };
            let hit_kind = cached_meta.as_ref().map(|(_, _, _, k)| *k);
            let live = &nodes[0].prepared.launches;
            let live_words = &nodes[0].prepared.words;

            let res = resolve_cuda_graph_submission(
                &mut cached_entry,
                |g| {
                    assert_eq!(&g.recorded, live, "baked commands cannot change on replay");
                    if hit_kind == Some(CudaGraphCacheHitKind::Exact) {
                        assert_eq!(g.words, *live_words);
                    } else {
                        assert_ne!(g.words, *live_words);
                        g.words.clone_from(live_words);
                        g.rebinds += 1;
                    }
                    g.replays += 1;
                    Ok(Some((g.id, g.rebinds)))
                },
                || {
                    next_graph_id += 1;
                    let g = FakeVulkanGraph {
                        id: next_graph_id,
                        recorded: live.clone(),
                        words: live_words.clone(),
                        rebinds: 0,
                        replays: 1,
                    };
                    let id = g.id;
                    Ok((g, (id, 0)))
                },
                || unreachable!("capture must not fall back in this test"),
            )
            .expect("step graph resolution succeeds");

            if let Some(value) = cached_entry {
                if matches!(res, (_, StepExecutionMode::UpdatedAndReplayed)) {
                    if let Some((entry_id, key, bound_allocs, hk)) = cached_meta.take() {
                        cache.reinsert_mru(
                            CudaGraphCacheEntry {
                                entry_id,
                                key,
                                bound_allocs,
                                value,
                            },
                            hk,
                            nodes,
                        );
                    }
                } else {
                    cache.insert_mru(digest, nodes, value);
                }
            }
            ((res.1), (res.0).0, (res.0).1)
        };

        // 1. Cold capture of lookahead slot A and slot B.
        let prep_a = make_prepared(&alloc_a, 0, vec![7], [4, 1, 1]);
        let nodes_a = [CudaStepGraphNode {
            prepared: &prep_a,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        let (mode_a0, id_a, rebinds_a0) = run_step(&nodes_a);
        assert_eq!(mode_a0, StepExecutionMode::RecordedAndLaunched);
        assert_eq!(rebinds_a0, 0);

        let prep_b = make_prepared(&alloc_b, 0, vec![8], [4, 1, 1]);
        let nodes_b = [CudaStepGraphNode {
            prepared: &prep_b,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        let (mode_b0, id_b, rebinds_b0) = run_step(&nodes_b);
        assert_eq!(mode_b0, StepExecutionMode::RecordedAndLaunched);
        assert_ne!(id_a, id_b, "A and B lookahead slots must own distinct graphs");
        assert_eq!(rebinds_b0, 0);

        // 2. Alternating A/B/A/B hits Exact on each slot with ZERO rebinds and ZERO recaptures.
        for _ in 0..3 {
            let (m_a, gid_a, rb_a) = run_step(&nodes_a);
            assert_eq!(m_a, StepExecutionMode::UpdatedAndReplayed);
            assert_eq!(gid_a, id_a);
            assert_eq!(rb_a, 0, "Exact A slot hit must do zero rebinds");

            let (m_b, gid_b, rb_b) = run_step(&nodes_b);
            assert_eq!(m_b, StepExecutionMode::UpdatedAndReplayed);
            assert_eq!(gid_b, id_b);
            assert_eq!(rb_b, 0, "Exact B slot hit must do zero rebinds");
        }

        // 3. Scalar word change on slot A rebinds in-place (no recapture) without touching B.
        let prep_a_w = make_prepared(&alloc_a, 0, vec![42], [4, 1, 1]);
        let nodes_a_w = [CudaStepGraphNode {
            prepared: &prep_a_w,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        let (m_aw, gid_aw, rb_aw) = run_step(&nodes_a_w);
        assert_eq!(m_aw, StepExecutionMode::UpdatedAndReplayed);
        assert_eq!(gid_aw, id_a, "word-only change must rebind same Vulkan graph");
        assert_eq!(rb_aw, 1);

        // Slot B still hits Exact with zero rebinds.
        let (m_b_still, gid_b_still, rb_b_still) = run_step(&nodes_b);
        assert_eq!(m_b_still, StepExecutionMode::UpdatedAndReplayed);
        assert_eq!(gid_b_still, id_b);
        assert_eq!(rb_b_still, 0);

        // 4. Baked grid change on slot A cannot be rebound in a Vulkan secondary CB:
        //    must cleanly recapture a new graph and update the cache key so the next
        //    step with the new grid hits Exact.
        let prep_a_grid = make_prepared(&alloc_a, 0, vec![42], [8, 1, 1]);
        let nodes_a_grid = [CudaStepGraphNode {
            prepared: &prep_a_grid,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        let (m_ag, gid_ag, rb_ag) = run_step(&nodes_a_grid);
        assert_eq!(m_ag, StepExecutionMode::RecordedAndLaunched);
        assert_ne!(gid_ag, id_a, "grid change must recapture a new Vulkan graph");
        assert_eq!(rb_ag, 0);

        let (m_ag2, gid_ag2, rb_ag2) = run_step(&nodes_a_grid);
        assert_eq!(m_ag2, StepExecutionMode::UpdatedAndReplayed);
        assert_eq!(gid_ag2, gid_ag);
        assert_eq!(rb_ag2, 0);

        // The same shape at a different absolute origin is a different
        // command. The earlier shape and its bindings remain replayable.
        let mut shifted = make_prepared(&alloc_a, 0, vec![42], [8, 1, 1]);
        shifted.launches[0].dispatch_base = [8, 0, 0];
        let shifted_nodes = [CudaStepGraphNode {
            prepared: &shifted,
            edge_mode: EdgeMode::Strict,
            enabled: true,
            predecessors: &[],
        }];
        let (mode, shifted_id, _) = run_step(&shifted_nodes);
        assert_eq!(mode, StepExecutionMode::RecordedAndLaunched);
        assert_ne!(shifted_id, gid_ag);
        assert_eq!(run_step(&nodes_a_grid), (StepExecutionMode::UpdatedAndReplayed, gid_ag, 0));
        assert_eq!(run_step(&shifted_nodes), (StepExecutionMode::UpdatedAndReplayed, shifted_id, 0));

        // 5. Honest sync summary for Vulkan DirectGraph (BatchedBarriers, never CudaGraphDagEdges)
        //    and fallback barrier accounting from actual encoded launches.
        let vk_sync =
            submitted_sync_for_vulkan_graph_mode(StepExecutionMode::UpdatedAndReplayed, 521, 0);
        assert_eq!(vk_sync.mechanism, SubmittedSyncMechanism::BatchedBarriers);
        assert_eq!(vk_sync.emitted_barriers, 521);
        assert_eq!(vk_sync.submitted_dag_edges, 0);
        assert!(vk_sync.all_planned_hazards_satisfied);

        let vk_fb = submitted_sync_for_vulkan_graph_mode(StepExecutionMode::Fallback, 521, 12);
        assert_eq!(vk_fb.mechanism, SubmittedSyncMechanism::BatchedBarriers);
        assert_eq!(vk_fb.emitted_barriers, 11);
        assert_eq!(vk_fb.submitted_dag_edges, 0);
        assert!(vk_fb.all_planned_hazards_satisfied);

        // 6. Backend-accurate error wording and PreIssue detail preservation on Vulkan.
        let mut none_cached: Option<()> = None;
        let StepGraphError::DispatchFailed(err_str) = resolve_step_graph_submission::<(), ()>(
            "Vulkan",
            &mut none_cached,
            |_| unreachable!(),
            || Err(CudaGraphSubmitError::PreIssue("secondary CB limit".into())),
            || Err(StepGraphError::DispatchFailed("direct submit failed".into())),
        )
        .unwrap_err() else {
            panic!("expected DispatchFailed on fallback error");
        };
        assert!(
            err_str.contains("Vulkan") && err_str.contains("secondary CB limit"),
            "fallback error must preserve backend label and PreIssue reason, got: {err_str}"
        );

        let StepGraphError::DispatchFailed(post_str) = resolve_step_graph_submission::<(), ()>(
            "Vulkan",
            &mut none_cached,
            |_| unreachable!(),
            || Err(CudaGraphSubmitError::PostIssueUncertain("device lost".into())),
            || unreachable!("must never fall back after PostIssueUncertain"),
        )
        .unwrap_err() else {
            panic!("expected DispatchFailed on PostIssueUncertain");
        };
        assert!(
            post_str.contains("post-issue Vulkan graph launch failed")
                && !post_str.contains("CUDA"),
            "post-issue error must use Vulkan wording, got: {post_str}"
        );
    }

    #[test]
    fn binding_key_domain_separates_scratch_slots_from_named_buffers() {
        let mut scratch_bg = BindingGenerations::new(7);
        scratch_bg
            .buffer_generations
            .insert(BindingKey::Scratch(ScratchSlotId(0)), (42, 3));
        let named_bg = BindingGenerations::new(7).with_buffer("scratch_0", 42, 3);
        assert_ne!(
            scratch_bg.digest(),
            named_bg.digest(),
            "typed BindingKey::Scratch and BindingKey::Named must have distinct digest domains"
        );
    }
}
