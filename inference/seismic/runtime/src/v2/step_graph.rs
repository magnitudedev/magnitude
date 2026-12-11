//! Seismic v2 Composed Ragged Step Graph (`ComposedStepGraph`).
//!
//! Composes multi-launch model steps as one verified acyclic DAG supporting:
//! 1. **Cross-launch `BufferCert` / `Publish` handoff:** Sealed GPU-producer
//!    certification via [`ValidatedIndexCache`] (zero forged certs, zero host
//!    sync on happy path, execution-level failure propagation via
//!    [`ProducerCompletion::DeviceEventWithStatus`]).
//! 2. **Aliased scratch arena with mandatory full write-coverage proof:**
//!    Non-overlapping scratch slots alias physical offsets in [`ScratchArenaPlan`],
//!    external `&mut` buffers NEVER alias into scratch, and the first write to
//!    any aliased scratch slot MUST carry a verified full [`WriteCoverageProof`]
//!    so stale NaNs from prior requests can never leak.
//! 3. **Device-side `Option<Lease>` propagation across launches:** Tracks linear
//!    typestate (`InFlight -> Ready/Draining -> Retired`) of device-resident
//!    optional leases across launches without host readback.
//! 4. **`SharedPrefixGroup` Cascade Attention descriptor:** 1-pass shared prefix
//!    + private suffix ragged composition with disjoint query-row verification
//!    (zero `RowForm`, `CHUNKED_ROWS`, or `DecodedHistoryForm` leaks).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use seismic_lang::ids::StableEntryId;
use seismic_lang::v2::{CollectiveOp, DeviceId, LeaseState, MemoryScope, RankId};

use super::cert::{
    verify_write_coverage, BufferCert, CertError, ExecutionHazardPin, InputGenSnapshot,
    ObligationKey, ProducerCompletion, QueueSeq, ResolvedObligation, ValidatedIndexCache,
    ViewGeometryKey, WriteCoverageProof,
};

// ---------------------------------------------------------------------------
// 32-bit Graph, Scratch, and Device-Lease Identifiers (zero u16 panics)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StepNodeId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ScratchSlotId(pub u32);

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
#[derive(Clone, Debug)]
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

/// Analytical workload metrics for one launch node (pure static counts from schedule,
/// consumed by [`super::quote::StepQuote`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NodeWorkloadMetrics {
    pub flops: u64,
    pub dram_bytes: u64,
    pub l2_bytes: u64,
    pub uses_tensor_core: bool,
    pub uses_int8_tc: bool,
}

/// Kind of operation executed by one node in [`ComposedStepGraph`].
#[derive(Clone, Debug)]
pub enum StepNodeKind {
    /// Compute kernel launch with scratch reads/writes, external views, optional
    /// [`SharedPrefixGroup`] cascade attention descriptors, cert inputs, and
    /// device-side `Option<Lease>` transitions.
    KernelLaunch {
        scratch_reads: Vec<ScratchSlotId>,
        scratch_writes: Vec<ScratchWriteSpec>,
        /// External `&mut` buffers written by this launch (NEVER aliased into scratch).
        external_writes: Vec<ViewGeometryKey>,
        cascade_groups: Vec<SharedPrefixGroup>,
        cert_inputs: Vec<CertInputEdge>,
        lease_transitions: Vec<DeviceLeaseTransition>,
    },
    /// First-class multi-GPU collective operation (`StmtV2::Collective`).
    Collective {
        op: CollectiveOp,
        ranks: Vec<RankId>,
        payload_bytes: u64,
        memory_scope: MemoryScope,
        exact_floor: bool,
        src_scratch: Option<ScratchSlotId>,
        dst_scratch: Option<ScratchSlotId>,
    },
}

/// One node in a [`ComposedStepGraph`].
#[derive(Clone, Debug)]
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

/// Computed physical scratch arena layout from non-overlapping slot lifetimes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchArenaPlan {
    /// Physical byte offset assigned to each [`ScratchSlotId`].
    pub slot_offsets: BTreeMap<ScratchSlotId, u64>,
    /// Set of slots that physically alias memory with at least one other slot.
    pub aliased_slots: HashSet<ScratchSlotId>,
    /// Exact peak scratch arena byte size (0 if no scratch slots).
    pub total_bytes: u64,
}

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
    /// First write to an aliased scratch slot lacked a verified full write-coverage proof
    /// (would risk leaking stale NaNs from a prior request).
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
    CertBindFailed(CertError),
}

impl From<CertError> for StepGraphError {
    fn from(e: CertError) -> Self {
        Self::CertBindFailed(e)
    }
}

/// Sealed, verified, topologically ordered multi-launch step graph.
#[derive(Clone, Debug)]
pub struct ComposedStepGraph {
    nodes: Vec<StepLaunchNode>,
    topo_order: Vec<StepNodeId>,
    scratch_slots: BTreeMap<ScratchSlotId, ScratchSlotSpec>,
    scratch_plan: ScratchArenaPlan,
    step_returned_leases: Vec<DeviceLeaseSlotId>,
    graph_captured: bool,
    topology_hash: [u8; 32],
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

        // lifetime interval [first_pos, last_pos] in topological order per scratch slot.
        let mut slot_lifetime: BTreeMap<ScratchSlotId, (usize, usize)> = BTreeMap::new();
        let mut slot_first_write: HashMap<ScratchSlotId, (StepNodeId, WriteCoverageProof)> =
            HashMap::new();
        let mut published_obligations: HashMap<(StepNodeId, ScratchSlotId), ResolvedObligation> =
            HashMap::new();

        for (pos, &nid) in topo_order.iter().enumerate() {
            let node = &self.nodes[node_by_id[&nid]];
            match &node.kind {
                StepNodeKind::KernelLaunch {
                    scratch_reads,
                    scratch_writes,
                    external_writes,
                    cascade_groups,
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
                    for &slot in scratch_reads {
                        if !self.scratch_slots.contains_key(&slot) {
                            return Err(StepGraphError::UnknownScratchSlot { node: nid, slot });
                        }
                        slot_lifetime
                            .entry(slot)
                            .and_modify(|(_, last)| *last = (*last).max(pos))
                            .or_insert((pos, pos));
                    }
                    for w in scratch_writes {
                        if !self.scratch_slots.contains_key(&w.slot) {
                            return Err(StepGraphError::UnknownScratchSlot {
                                node: nid,
                                slot: w.slot,
                            });
                        }
                        slot_lifetime
                            .entry(w.slot)
                            .and_modify(|(_, last)| *last = (*last).max(pos))
                            .or_insert((pos, pos));
                        slot_first_write
                            .entry(w.slot)
                            .or_insert((nid, w.coverage));
                        if let Some(ob) = &w.publish_obligation {
                            published_obligations.insert((nid, w.slot), ob.clone());
                        }
                    }
                }
                StepNodeKind::Collective {
                    src_scratch,
                    dst_scratch,
                    ..
                } => {
                    for slot in src_scratch.iter().chain(dst_scratch.iter()) {
                        if !self.scratch_slots.contains_key(slot) {
                            return Err(StepGraphError::UnknownScratchSlot {
                                node: nid,
                                slot: *slot,
                            });
                        }
                        slot_lifetime
                            .entry(*slot)
                            .and_modify(|(_, last)| *last = (*last).max(pos))
                            .or_insert((pos, pos));
                    }
                }
            }
        }

        // 3. Compute greedy lifetime-based scratch arena aliasing plan.
        let scratch_plan = plan_scratch_arena(&self.scratch_slots, &slot_lifetime);

        // 4. Enforce Guard #10: first write to any ALIASED scratch slot MUST carry a
        //    verified full write-coverage proof (`verify_write_coverage`).
        for &slot in &scratch_plan.aliased_slots {
            let slot_spec = &self.scratch_slots[&slot];
            if let Some((writer_node, coverage)) = slot_first_write.get(&slot) {
                if let Err(err) = verify_write_coverage(&slot_spec.geometry, *coverage) {
                    return Err(StepGraphError::AliasedScratchPartialWrite {
                        node: *writer_node,
                        slot,
                        reason: format!("{err:?}"),
                    });
                }
            }
        }

        // 5. Verify cross-launch BufferCert handoffs & device-side Option<Lease> linearity.
        let mut lease_states: BTreeMap<DeviceLeaseSlotId, (LeaseState, bool)> = BTreeMap::new();

        for &nid in &topo_order {
            let node = &self.nodes[node_by_id[&nid]];
            if let StepNodeKind::KernelLaunch {
                cert_inputs,
                lease_transitions,
                ..
            } = &node.kind
            {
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

        let topology_hash = compute_topology_hash(
            &self.nodes,
            &topo_order,
            &node_by_id,
            &scratch_plan,
            self.graph_captured,
        );

        Ok(ComposedStepGraph {
            nodes: self.nodes,
            topo_order,
            scratch_slots: self.scratch_slots,
            scratch_plan,
            step_returned_leases: self.step_returned_leases,
            graph_captured: self.graph_captured,
            topology_hash,
        })
    }
}

impl ComposedStepGraph {
    pub fn nodes(&self) -> &[StepLaunchNode] {
        &self.nodes
    }

    pub fn topo_order(&self) -> &[StepNodeId] {
        &self.topo_order
    }

    pub fn node(&self, id: StepNodeId) -> Option<&StepLaunchNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn scratch_plan(&self) -> &ScratchArenaPlan {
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

    /// Full DAG topology digest (nodes, predecessor edges, PDL flags, scratch alias
    /// offsets, `SharedPrefixGroup` page IDs & generations, collectives, capture mode).
    pub fn topology_hash(&self) -> [u8; 32] {
        self.topology_hash
    }

    /// Execute sealed cross-launch `BufferCert` publishing and consumer binding across
    /// the finalized step DAG in topological order:
    /// - Zero host sync on `Pending` / `Completed` producer events.
    /// - Producer failure propagates immediately to abort dependent consumers.
    /// - Every consumer cert is pinned via [`ValidatedIndexCache::bind_consumer_cert`]
    ///   and handed off to [`ExecutionHazardPin`] with zero unpinned gap.
    pub fn bind_and_handoff_certs(
        &self,
        cache: &ValidatedIndexCache,
        queue_id: u64,
        base_submit_seq: u64,
        producer_entry: StableEntryId,
        failed_producers: &HashMap<StepNodeId, String>,
    ) -> Result<StepCertBindings, StepGraphError> {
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
            next_seq += 1;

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

/// Greedy lifetime-interval offset packer for scratch slots.
fn plan_scratch_arena(
    slots: &BTreeMap<ScratchSlotId, ScratchSlotSpec>,
    lifetimes: &BTreeMap<ScratchSlotId, (usize, usize)>,
) -> ScratchArenaPlan {
    // Active/placed blocks: (slot_id, offset, end_offset, start_pos, end_pos)
    let mut placed: Vec<(ScratchSlotId, u64, u64, usize, usize)> = Vec::new();
    let mut slot_offsets: BTreeMap<ScratchSlotId, u64> = BTreeMap::new();
    let mut aliased_slots: HashSet<ScratchSlotId> = HashSet::new();
    let mut total_bytes: u64 = 0;

    // Sort slots by (start_pos, descending byte_len) for deterministic tight packing.
    let mut ordered: Vec<(ScratchSlotId, usize, usize, u64, u64)> = slots
        .values()
        .map(|s| {
            let (lo, hi) = lifetimes.get(&s.id).copied().unwrap_or((0, 0));
            (s.id, lo, hi, s.byte_len, s.align_bytes)
        })
        .collect();
    ordered.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.3.cmp(&a.3)).then_with(|| a.0.cmp(&b.0)));

    for (id, lo, hi, byte_len, align) in ordered {
        // Collect occupied byte intervals of all live-overlapping placed slots.
        let mut live_ranges: Vec<(u64, u64)> = placed
            .iter()
            .filter(|(_, _, _, p_lo, p_hi)| !(hi < *p_lo || lo > *p_hi))
            .map(|(_, off, end, _, _)| (*off, *end))
            .collect();
        live_ranges.sort_unstable();

        // Find lowest aligned offset that doesn't overlap any live range.
        let mut candidate: u64 = 0;
        for &(r_lo, r_hi) in &live_ranges {
            let cand_end = candidate.saturating_add(byte_len);
            if cand_end <= r_lo {
                break;
            }
            if candidate < r_hi {
                candidate = align_up(r_hi, align);
            }
        }
        let end = candidate.saturating_add(byte_len);

        // Check if this placement physically aliases with any previously placed (non-overlapping in time) slot.
        for &(prev_id, prev_off, prev_end, _, _) in &placed {
            if candidate < prev_end && end > prev_off {
                aliased_slots.insert(id);
                aliased_slots.insert(prev_id);
            }
        }

        placed.push((id, candidate, end, lo, hi));
        slot_offsets.insert(id, candidate);
        total_bytes = total_bytes.max(end);
    }

    ScratchArenaPlan {
        slot_offsets,
        aliased_slots,
        total_bytes,
    }
}

#[inline]
fn align_up(value: u64, align: u64) -> u64 {
    let mask = align - 1;
    value.saturating_add(mask) & !mask
}

fn compute_topology_hash(
    nodes: &[StepLaunchNode],
    topo_order: &[StepNodeId],
    node_by_id: &HashMap<StepNodeId, usize>,
    scratch_plan: &ScratchArenaPlan,
    graph_captured: bool,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic.v2.composed_step_graph.v1");
    h.update([u8::from(graph_captured)]);
    h.update(scratch_plan.total_bytes.to_le_bytes());
    for (slot, off) in &scratch_plan.slot_offsets {
        h.update(slot.0.to_le_bytes());
        h.update(off.to_le_bytes());
    }
    for &nid in topo_order {
        let n = &nodes[node_by_id[&nid]];
        h.update(n.id.0.to_le_bytes());
        h.update(n.device.0.to_le_bytes());
        h.update([u8::from(n.pdl_eligible)]);
        h.update((n.predecessors.len() as u32).to_le_bytes());
        for p in &n.predecessors {
            h.update(p.0.to_le_bytes());
        }
        match &n.kind {
            StepNodeKind::KernelLaunch {
                cascade_groups,
                lease_transitions,
                ..
            } => {
                h.update([1u8]);
                h.update((cascade_groups.len() as u32).to_le_bytes());
                for g in cascade_groups {
                    h.update(g.group_id.to_le_bytes());
                    h.update(g.generation.to_le_bytes());
                    h.update(g.shared_token_len.to_le_bytes());
                    for pid in &g.shared_page_ids {
                        h.update(pid.to_le_bytes());
                    }
                    for s in &g.suffixes {
                        h.update(s.query_row_start.to_le_bytes());
                        h.update(s.query_row_end.to_le_bytes());
                        h.update(s.private_token_len.to_le_bytes());
                    }
                }
                h.update((lease_transitions.len() as u32).to_le_bytes());
            }
            StepNodeKind::Collective {
                payload_bytes,
                exact_floor,
                ranks,
                ..
            } => {
                h.update([2u8]);
                h.update(payload_bytes.to_le_bytes());
                h.update([u8::from(*exact_floor)]);
                for r in ranks {
                    h.update(r.0.to_le_bytes());
                }
            }
        }
    }
    h.finalize().into()
}
