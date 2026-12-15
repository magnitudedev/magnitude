//! Unified step and graph memory layout (`BackingId`, `MemoryLayout`, `ArenaReusePlan`).
//!
//! Single authoritative sizing surface shared by [`super::step_graph::CompiledStepPlan`],
//! [`super::quote::StepQuote`], and embedder placement/admission:
//! - Models concrete physical backings ([`BackingId`]), deduplicating aliased
//!   backings by `BackingId` (never summing duplicate IDs) and distinguishing
//!   simultaneous arenas and retained standbys on the same store via `arena_id`.
//! - Never double-budgets caller-backed graph scratch slots: caller-owned slots
//!   are modeled as [`BackingId::CallerTensor`] (`residual_bytes == 0`) and
//!   excluded from [`BackingId::ArenaWorkspace`].
//! - Separates total `peak_bytes` from `largest_allocation_bytes` (e.g. an
//!   in-flight 64 MiB backing alongside a new 96 MiB backing has `peak = 160 MiB`
//!   and `largest = 96 MiB`).
//! - Fails closed on unknown/stale topology paths when deriving [`ConstraintId`]s.
//! - Preserves distinct `(StoreIdentity, BTreeSet<ConstraintId>, BackingLifetime)`
//!   claim slices when emitting [`StoreRequirement`]s so unrelated constraints
//!   on the same store are never unioned across backings.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use seismic_lang::program::MemoryScope;
use seismic_memory::ledger::{OwnerTag, StoreRequirement};
use seismic_memory::placement::{CompiledDagPlacement, DagBufferLife, DagTopology};
use seismic_memory::BUFFER_ALIGNMENT;
use seismic_topology::{ConstraintId, Contract, DeviceTopology, Executor, StoreIdentity};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::step_graph::{ComposedStepGraph, ScratchSlotId, StepNodeId};

/// Minimum physical arena allocation size in bytes (`StepScratchArena` invariant).
pub const ARENA_MIN_ALLOC_BYTES: u64 = 4096;

/// Required alignment for step scratch arena allocations in bytes.
pub const ARENA_ALIGN_BYTES: u64 = 256;

/// Single authoritative power-of-two upward alignment helper shared by workspace
/// placement, `StepScratchArena`, and launch scratch sizing.
#[inline]
pub fn align_up_pow2(value: u64, align: u64) -> u64 {
    debug_assert!(align != 0 && align.is_power_of_two());
    if value == 0 {
        0
    } else {
        let mask = align - 1;
        value.saturating_add(mask) & !mask
    }
}

#[inline]
pub fn align_up_256(bytes: u64) -> u64 {
    align_up_pow2(bytes, ARENA_ALIGN_BYTES)
}

/// Computed physical workspace offset layout from non-overlapping lifetimes
/// over strict happens-before DAG edges.
///
/// Single authoritative concrete offset placement shared by
/// [`ComposedStepGraph`] and [`super::dispatch::StepScratchArena`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkspacePlacement {
    /// Physical byte offset assigned to each [`ScratchSlotId`].
    pub slot_offsets: BTreeMap<ScratchSlotId, u64>,
    /// Set of slots that physically alias memory with at least one other slot.
    pub aliased_slots: HashSet<ScratchSlotId>,
    /// Exact peak scratch arena byte size (0 if no scratch slots).
    pub total_bytes: u64,
}

/// Build the single authoritative strict-happens-before [`DagTopology`] used for
/// workspace storage reuse.
///
/// Only strict completion-before-start edges (`!is_pdl_overlap[k]`) authorize
/// storage reuse:
/// - Strict nodes connect `(pred, k)` and `(u, k)` for every `u` in
///   `pdl_chain_members[pred]` (zero orphaned predecessors).
/// - Programmatic overlap (`PdlOverlap`) nodes omit `(pred, k)` (keeping
///   overlapping pairs strictly disjoint) while inheriting `non_pdl_strict_preds`
///   of their chain heads so consecutive overlap nodes never disconnect
///   multi-block DAGs.
pub(crate) fn build_strict_reuse_topology(
    node_count: usize,
    launch_deps: &[Vec<usize>],
    is_pdl_overlap: &[bool],
) -> DagTopology {
    debug_assert_eq!(launch_deps.len(), node_count);
    debug_assert_eq!(is_pdl_overlap.len(), node_count);

    let mut workspace_edges: Vec<(usize, usize)> = Vec::new();
    let mut pdl_chain_members: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    let mut non_pdl_strict_preds: Vec<Vec<usize>> = vec![Vec::new(); node_count];

    for (k, preds) in launch_deps.iter().enumerate() {
        if !is_pdl_overlap[k] {
            let mut strict_preds: Vec<usize> = Vec::new();
            for &pred in preds {
                if !strict_preds.contains(&pred) {
                    strict_preds.push(pred);
                }
                if is_pdl_overlap[pred] {
                    for &u in &pdl_chain_members[pred] {
                        if !strict_preds.contains(&u) {
                            strict_preds.push(u);
                        }
                    }
                }
            }
            for &u in &strict_preds {
                workspace_edges.push((u, k));
            }
            non_pdl_strict_preds[k] = strict_preds;
        } else {
            let mut members: Vec<usize> = Vec::new();
            for &pred in preds {
                if !members.contains(&pred) {
                    members.push(pred);
                }
                if is_pdl_overlap[pred] {
                    for &u in &pdl_chain_members[pred] {
                        if !members.contains(&u) {
                            members.push(u);
                        }
                    }
                }
            }
            let mut strict_ancs: Vec<usize> = Vec::new();
            for &m in &members {
                if !is_pdl_overlap[m] {
                    for &gp in &non_pdl_strict_preds[m] {
                        if !strict_ancs.contains(&gp) {
                            strict_ancs.push(gp);
                        }
                    }
                }
            }
            for gp in strict_ancs {
                workspace_edges.push((gp, k));
            }
            pdl_chain_members[k] = members;
        }
    }

    DagTopology {
        node_count,
        edges: workspace_edges,
        barriers: Vec::new(),
    }
}

/// Single authoritative concrete offset packer for scratch slots over a
/// strict-reuse [`DagTopology`] via [`CompiledDagPlacement::of`].
///
/// Computes aligned global offsets, detects physical aliasing intervals, and
/// returns the exact aligned peak byte size without charging any ledger bytes.
pub(crate) fn place_scratch_slots(
    slots: &[(ScratchSlotId, u64, u64, DagBufferLife)],
    topology: &DagTopology,
) -> WorkspacePlacement {
    if slots.is_empty() {
        return WorkspacePlacement::default();
    }

    let mut lives: Vec<DagBufferLife> = Vec::with_capacity(slots.len());
    let mut padded_bytes: Vec<u64> = Vec::with_capacity(slots.len());

    for &(_, byte_len, align_bytes, ref life) in slots {
        lives.push(life.clone());
        let padded = if byte_len == 0 {
            0
        } else {
            let extra_align = align_bytes.saturating_sub(BUFFER_ALIGNMENT);
            align_up_pow2(byte_len.saturating_add(extra_align), BUFFER_ALIGNMENT)
        };
        padded_bytes.push(padded);
    }

    let placement = CompiledDagPlacement::of(topology, &lives);
    let placed = placement.place_padded(&padded_bytes);

    let mut slot_offsets: BTreeMap<ScratchSlotId, u64> = BTreeMap::new();
    let mut intervals: Vec<(ScratchSlotId, u64, u64)> = Vec::with_capacity(slots.len());
    let mut total_bytes: u64 = placed.bytes;

    for (idx, &(slot_id, byte_len, align_bytes, _)) in slots.iter().enumerate() {
        let raw_off = placed.offsets[idx];
        let align = align_bytes.max(BUFFER_ALIGNMENT);
        let off = if byte_len == 0 {
            0
        } else {
            align_up_pow2(raw_off, align)
        };
        let end = off.saturating_add(byte_len);
        slot_offsets.insert(slot_id, off);
        if byte_len > 0 {
            intervals.push((slot_id, off, end));
            total_bytes = total_bytes.max(align_up_pow2(end, BUFFER_ALIGNMENT));
        }
    }

    let mut aliased_slots: HashSet<ScratchSlotId> = HashSet::new();
    for i in 0..intervals.len() {
        let (id_i, off_i, end_i) = intervals[i];
        for &(id_j, off_j, end_j) in &intervals[(i + 1)..] {
            if off_i < end_j && end_i > off_j {
                aliased_slots.insert(id_i);
                aliased_slots.insert(id_j);
            }
        }
    }

    WorkspacePlacement {
        slot_offsets,
        aliased_slots,
        total_bytes,
    }
}

/// Pipeline stage mask bits for physical hazard synchronization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HazardStageMask(pub u32);

impl HazardStageMask {
    pub const COMPUTE: Self = Self(1 << 0);
    pub const TRANSFER: Self = Self(1 << 1);
    pub const INDIRECT_DRAW_DISPATCH: Self = Self(1 << 2);
    pub const HOST: Self = Self(1 << 3);
    pub const COLLECTIVE: Self = Self(1 << 4);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Memory access mask bits for physical hazard synchronization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HazardAccessMask(pub u32);

impl HazardAccessMask {
    pub const SHADER_READ: Self = Self(1 << 0);
    pub const SHADER_WRITE: Self = Self(1 << 1);
    pub const TRANSFER_READ: Self = Self(1 << 2);
    pub const TRANSFER_WRITE: Self = Self(1 << 3);
    pub const INDIRECT_COMMAND_READ: Self = Self(1 << 4);
    pub const HOST_READ: Self = Self(1 << 5);
    pub const HOST_WRITE: Self = Self(1 << 6);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Composable, non-mutually-exclusive hazard flags over an overlapped concrete
/// physical byte range (computed AFTER reuse/alias placement).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HazardFlags(pub u8);

impl HazardFlags {
    pub const RAW: Self = Self(1 << 0);
    pub const WAR: Self = Self(1 << 1);
    pub const WAW: Self = Self(1 << 2);
    pub const INDIRECT_PARAM_READ: Self = Self(1 << 3);
    pub const CROSS_QUEUE_TRANSFER_TO_COMPUTE: Self = Self(1 << 4);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Honest execution queue binding class for physical hazard derivation.
///
/// Never fabricates synthetic Vulkan queue family IDs from `(device, kind)`:
/// defaults conservatively to same-family/shared unless an opened backend
/// context explicitly witnesses distinct hardware queue families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExecutionQueueClass {
    /// Same device, shared default queue family and primary execution queue
    /// (e.g. single-stream CUDA, single-queue Metal/Vulkan/CPU, or same-family
    /// inline D2D transfer on the primary queue).
    SameFamilyShared { device: u32 },
    /// Same device and same hardware queue family, but a distinct queue/stream
    /// ordinal: requires inter-queue synchronization (event/semaphore) but NO
    /// Vulkan queue-family ownership transfer.
    SameFamilyDistinctQueue { device: u32, queue_ordinal: u32 },
    /// Explicitly witnessed hardware queue family on `device` (only constructed
    /// when an opened backend context explicitly witnesses distinct queue
    /// families, e.g. dedicated Vulkan DMA transfer family vs compute family).
    ExplicitQueueFamily {
        device: u32,
        family_index: u32,
        queue_ordinal: u32,
    },
}

impl ExecutionQueueClass {
    /// True when both accesses execute on the exact same device, family, and
    /// queue/stream.
    #[inline]
    pub const fn same_queue(self, other: Self) -> bool {
        match (self, other) {
            (Self::SameFamilyShared { device: d1 }, Self::SameFamilyShared { device: d2 }) => {
                d1 == d2
            }
            (
                Self::SameFamilyDistinctQueue {
                    device: d1,
                    queue_ordinal: q1,
                },
                Self::SameFamilyDistinctQueue {
                    device: d2,
                    queue_ordinal: q2,
                },
            ) => d1 == d2 && q1 == q2,
            (
                Self::ExplicitQueueFamily {
                    device: d1,
                    family_index: f1,
                    queue_ordinal: q1,
                },
                Self::ExplicitQueueFamily {
                    device: d2,
                    family_index: f2,
                    queue_ordinal: q2,
                },
            ) => d1 == d2 && f1 == f2 && q1 == q2,
            _ => false,
        }
    }

    /// True when both accesses share the same device and hardware queue family
    /// (even if on distinct queues/streams within that family).
    #[inline]
    pub const fn same_family(self, other: Self) -> bool {
        match (self, other) {
            (Self::SameFamilyShared { device: d1 }, Self::SameFamilyShared { device: d2 })
            | (
                Self::SameFamilyShared { device: d1 },
                Self::SameFamilyDistinctQueue { device: d2, .. },
            )
            | (
                Self::SameFamilyDistinctQueue { device: d1, .. },
                Self::SameFamilyShared { device: d2 },
            )
            | (
                Self::SameFamilyDistinctQueue { device: d1, .. },
                Self::SameFamilyDistinctQueue { device: d2, .. },
            ) => d1 == d2,
            (
                Self::ExplicitQueueFamily {
                    device: d1,
                    family_index: f1,
                    ..
                },
                Self::ExplicitQueueFamily {
                    device: d2,
                    family_index: f2,
                    ..
                },
            ) => d1 == d2 && f1 == f2,
            _ => false,
        }
    }

    /// True ONLY when crossing distinct devices or explicitly witnessed distinct
    /// hardware queue families (never fabricated for same-family transfers).
    #[inline]
    pub const fn requires_family_ownership_transfer(self, other: Self) -> bool {
        !self.same_family(other)
    }
}

/// One node's concrete physical byte-range access AFTER workspace reuse/alias placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalRangeAccess {
    pub node_id: StepNodeId,
    pub physical_offset: u64,
    pub physical_len: u64,
    pub stages: HazardStageMask,
    pub access: HazardAccessMask,
    pub queue: ExecutionQueueClass,
    pub memory_scope: MemoryScope,
    pub is_read: bool,
    pub is_write: bool,
    pub is_indirect_param_read: bool,
    pub is_transfer: bool,
}

/// Preserved stage+access/queue-binding/scope/ownership hazard over an overlapped
/// concrete physical byte range AFTER reuse/alias placement.
///
/// `RAW`, `WAR`, `WAW`, `INDIRECT_PARAM_READ`, and `CROSS_QUEUE_TRANSFER_TO_COMPUTE`
/// are never mutually exclusive and are unioned per `(src_node, dst_node, physical_range)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PhysicalRangeHazard {
    pub src_node: StepNodeId,
    pub dst_node: StepNodeId,
    pub physical_offset: u64,
    pub physical_len: u64,
    pub flags: HazardFlags,
    pub src_stages: HazardStageMask,
    pub dst_stages: HazardStageMask,
    pub src_access: HazardAccessMask,
    pub dst_access: HazardAccessMask,
    pub src_queue: ExecutionQueueClass,
    pub dst_queue: ExecutionQueueClass,
    pub memory_scope: MemoryScope,
    pub requires_ownership_transfer: bool,
}

impl PhysicalRangeHazard {
    /// True ONLY for a pure WAR hazard on the exact same queue/stream with zero
    /// visibility, indirect-read, cross-queue, or ownership-transfer obligations.
    #[inline]
    pub const fn is_execution_only(&self) -> bool {
        self.flags.0 == HazardFlags::WAR.0
            && !self.requires_ownership_transfer
            && self.src_queue.same_queue(self.dst_queue)
    }
}

fn hash_execution_queue_class(h: &mut Sha256, q: ExecutionQueueClass) {
    match q {
        ExecutionQueueClass::SameFamilyShared { device } => {
            h.update([0u8]);
            h.update(device.to_le_bytes());
        }
        ExecutionQueueClass::SameFamilyDistinctQueue {
            device,
            queue_ordinal,
        } => {
            h.update([1u8]);
            h.update(device.to_le_bytes());
            h.update(queue_ordinal.to_le_bytes());
        }
        ExecutionQueueClass::ExplicitQueueFamily {
            device,
            family_index,
            queue_ordinal,
        } => {
            h.update([2u8]);
            h.update(device.to_le_bytes());
            h.update(family_index.to_le_bytes());
            h.update(queue_ordinal.to_le_bytes());
        }
    }
}

fn compute_hazard_plan_digest(hazards: &[PhysicalRangeHazard]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic.compiler.physical_hazard_plan\0");
    h.update((hazards.len() as u64).to_le_bytes());
    for hz in hazards {
        h.update(hz.src_node.0.to_le_bytes());
        h.update(hz.dst_node.0.to_le_bytes());
        h.update(hz.physical_offset.to_le_bytes());
        h.update(hz.physical_len.to_le_bytes());
        h.update([hz.flags.0]);
        h.update(hz.src_stages.0.to_le_bytes());
        h.update(hz.dst_stages.0.to_le_bytes());
        h.update(hz.src_access.0.to_le_bytes());
        h.update(hz.dst_access.0.to_le_bytes());
        hash_execution_queue_class(&mut h, hz.src_queue);
        hash_execution_queue_class(&mut h, hz.dst_queue);
        let scope_tag = match hz.memory_scope {
            MemoryScope::Cta => 0u8,
            MemoryScope::Device => 1u8,
            MemoryScope::MultiGpu => 2u8,
            MemoryScope::System => 3u8,
        };
        h.update([scope_tag, u8::from(hz.requires_ownership_transfer)]);
    }
    h.finalize().into()
}

/// Reusable, frontier-derived physical hazard dependency plan computed ONCE per
/// distinct concrete workspace layout (scratch-slot offsets + per-kernel
/// workspace offsets) and shared by BOTH `GraphCompatDigest` (via its cached
/// 32-byte `digest`) and step submission/synchronization verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalHazardPlan {
    /// Canonical, deterministically ordered frontier hazard edges.
    pub hazards: Vec<PhysicalRangeHazard>,
    /// Per-destination-node index of incoming hazard waits (`dst_node -> indices
    /// into `hazards``), giving O(1) lookup during submission.
    incoming_by_dst: BTreeMap<StepNodeId, Vec<usize>>,
    /// Static SHA-256 digest of `hazards`, computed ONCE when built so warm
    /// `prepare()` calls hash 32 bytes instead of re-hashing every hazard.
    digest: [u8; 32],
}

impl Default for PhysicalHazardPlan {
    fn default() -> Self {
        Self {
            hazards: Vec::new(),
            incoming_by_dst: BTreeMap::new(),
            digest: Self::empty_digest(),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct QueueReaderFrontier {
    readers: BTreeMap<StepNodeId, PhysicalRangeAccess>,
    last_inserted: Option<StepNodeId>,
}

#[derive(Clone, Debug, Default)]
struct RangeFrontierSegment {
    end: u64,
    /// Most recent writers covering `[start, end)` not superseded by any later
    /// strictly happens-before writer.
    last_writers: BTreeMap<StepNodeId, PhysicalRangeAccess>,
    /// Outstanding readers on `[start, end)` partitioned by queue binding,
    /// keeping O(log K) deduplication and avoiding quadratic scans on wide
    /// concurrent reader forks.
    readers_by_queue: BTreeMap<ExecutionQueueClass, QueueReaderFrontier>,
}

fn split_frontier_segment(segments: &mut BTreeMap<u64, RangeFrontierSegment>, point: u64) {
    let split_key = segments
        .range(..point)
        .next_back()
        .and_then(|(&start, seg)| (point < seg.end).then_some(start));
    if let Some(start) = split_key {
        let right = {
            let left = segments
                .get_mut(&start)
                .expect("split_key came from segments");
            let right_end = left.end;
            left.end = point;
            RangeFrontierSegment {
                end: right_end,
                last_writers: left.last_writers.clone(),
                readers_by_queue: left.readers_by_queue.clone(),
            }
        };
        segments.insert(point, right);
    }
}

fn upsert_frontier_map(
    map: &mut BTreeMap<StepNodeId, PhysicalRangeAccess>,
    access: PhysicalRangeAccess,
) {
    map.entry(access.node_id)
        .and_modify(|existing| {
            existing.stages = existing.stages.union(access.stages);
            existing.access = existing.access.union(access.access);
            existing.is_read |= access.is_read;
            existing.is_write |= access.is_write;
            existing.is_indirect_param_read |= access.is_indirect_param_read;
            existing.is_transfer |= access.is_transfer;
        })
        .or_insert(access);
}

fn merge_physical_hazard(
    merged: &mut BTreeMap<(StepNodeId, StepNodeId, u64, u64), PhysicalRangeHazard>,
    src: &PhysicalRangeAccess,
    dst: &PhysicalRangeAccess,
    overlap_start: u64,
    overlap_len: u64,
    flags: HazardFlags,
) {
    if flags.is_empty() {
        return;
    }
    let requires_ownership_transfer = src.queue.requires_family_ownership_transfer(dst.queue);
    let key = (src.node_id, dst.node_id, overlap_start, overlap_len);
    merged
        .entry(key)
        .and_modify(|existing| {
            existing.flags = existing.flags.union(flags);
            existing.src_stages = existing.src_stages.union(src.stages);
            existing.dst_stages = existing.dst_stages.union(dst.stages);
            existing.src_access = existing.src_access.union(src.access);
            existing.dst_access = existing.dst_access.union(dst.access);
            existing.requires_ownership_transfer |= requires_ownership_transfer;
        })
        .or_insert(PhysicalRangeHazard {
            src_node: src.node_id,
            dst_node: dst.node_id,
            physical_offset: overlap_start,
            physical_len: overlap_len,
            flags,
            src_stages: src.stages,
            dst_stages: dst.stages,
            src_access: src.access,
            dst_access: dst.access,
            src_queue: src.queue,
            dst_queue: dst.queue,
            memory_scope: dst.memory_scope,
            requires_ownership_transfer,
        });
}

impl PhysicalHazardPlan {
    /// Cached SHA-256 digest of an empty [`PhysicalHazardPlan`].
    pub fn empty_digest() -> [u8; 32] {
        compute_hazard_plan_digest(&[])
    }

    /// Build a reusable frontier-based [`PhysicalHazardPlan`] over concrete
    /// post-placement physical byte-range accesses, separating:
    /// - `happens_before(src, dst)`: causal DAG reachability (including
    ///   `ProgrammaticOverlap` edges) used to detect required hazards.
    /// - `strict_happens_before(src, dst)`: strict completion-before-start
    ///   reachability (excluding `ProgrammaticOverlap` edges unless a strict
    ///   completion boundary follows) used for frontier retirement and
    ///   `covered_by_war` WAW elision so overlapping writers/readers stay live
    ///   until completion is proven.
    ///
    /// Maintains per-subrange `last_writers` and per-queue `readers_by_queue`
    /// frontiers so sequential reuse chains of length `N` emit `O(N)` edges in
    /// `O(N)` work, while wide concurrent reader forks insert in `O(log K)`
    /// without quadratic rescanning and preserve all concurrent readers as WAR
    /// predecessors to any subsequent happens-after writer.
    pub fn build(
        accesses: &[PhysicalRangeAccess],
        happens_before: impl Fn(StepNodeId, StepNodeId) -> bool,
        strict_happens_before: impl Fn(StepNodeId, StepNodeId) -> bool,
    ) -> Self {
        const SMALL_READER_FRONTIER_PRUNE_LIMIT: usize = 8;

        let mut segments: BTreeMap<u64, RangeFrontierSegment> = BTreeMap::new();
        let mut merged: BTreeMap<(StepNodeId, StepNodeId, u64, u64), PhysicalRangeHazard> =
            BTreeMap::new();

        for b in accesses {
            if b.physical_len == 0 {
                continue;
            }
            let b_reads = b.is_read || b.is_indirect_param_read;
            if !b_reads && !b.is_write {
                continue;
            }
            let b_start = b.physical_offset;
            let b_end = b.physical_offset.saturating_add(b.physical_len);
            if b_start >= b_end {
                continue;
            }

            split_frontier_segment(&mut segments, b_start);
            split_frontier_segment(&mut segments, b_end);

            // Ensure `[b_start, b_end)` is completely covered by contiguous segments.
            let mut gaps: Vec<(u64, u64)> = Vec::new();
            let mut cursor = b_start;
            for (&seg_start, seg) in segments.range(b_start..b_end) {
                if cursor < seg_start {
                    gaps.push((cursor, seg_start));
                }
                cursor = seg.end;
            }
            if cursor < b_end {
                gaps.push((cursor, b_end));
            }
            for (g_start, g_end) in gaps {
                segments.insert(
                    g_start,
                    RangeFrontierSegment {
                        end: g_end,
                        last_writers: BTreeMap::new(),
                        readers_by_queue: BTreeMap::new(),
                    },
                );
            }

            for (&seg_start, seg) in segments.range_mut(b_start..b_end) {
                let seg_len = seg.end - seg_start;

                // 1. WAR against outstanding readers that happen-before `b`.
                let mut war_readers: Vec<StepNodeId> = Vec::new();
                if b.is_write {
                    for qf in seg.readers_by_queue.values() {
                        for r in qf.readers.values() {
                            if r.node_id != b.node_id && happens_before(r.node_id, b.node_id) {
                                merge_physical_hazard(
                                    &mut merged,
                                    r,
                                    b,
                                    seg_start,
                                    seg_len,
                                    HazardFlags::WAR,
                                );
                                war_readers.push(r.node_id);
                            }
                        }
                    }
                }

                // 2. RAW / WAW / INDIRECT_PARAM_READ / CROSS_QUEUE_TRANSFER_TO_COMPUTE
                //    against active `last_writers` that happen-before `b`.
                for w in seg.last_writers.values() {
                    if w.node_id == b.node_id || !happens_before(w.node_id, b.node_id) {
                        continue;
                    }
                    let mut flags = HazardFlags::default();
                    if b.is_read {
                        flags = flags.union(HazardFlags::RAW);
                    }
                    if b.is_indirect_param_read {
                        flags = flags.union(HazardFlags::INDIRECT_PARAM_READ);
                    }
                    if b.is_write {
                        // A prior writer `w` is covered by a WAR reader `r` ONLY
                        // when `w` strictly completed before `r` started AND `r`
                        // strictly completed before `b` started. Overlapping PDL
                        // readers never retire `w` early.
                        let covered_by_war = !b_reads
                            && war_readers.iter().any(|&r_nid| {
                                strict_happens_before(w.node_id, r_nid)
                                    && strict_happens_before(r_nid, b.node_id)
                            });
                        if !covered_by_war {
                            flags = flags.union(HazardFlags::WAW);
                        }
                    }
                    if !flags.is_empty()
                        && w.is_transfer
                        && w.is_write
                        && !b.is_transfer
                        && !w.queue.same_queue(b.queue)
                    {
                        flags = flags.union(HazardFlags::CROSS_QUEUE_TRANSFER_TO_COMPUTE);
                    }
                    merge_physical_hazard(&mut merged, w, b, seg_start, seg_len, flags);
                }

                // 3. Advance the frontier for `[seg_start, seg.end)` using ONLY
                //    `strict_happens_before` so overlapping `ProgrammaticOverlap`
                //    writers and readers stay live until completion is proven.
                if b.is_write {
                    seg.last_writers
                        .retain(|&w_nid, _| !strict_happens_before(w_nid, b.node_id));
                    seg.readers_by_queue.retain(|_, qf| {
                        qf.readers
                            .retain(|&r_nid, _| !strict_happens_before(r_nid, b.node_id));
                        if qf
                            .last_inserted
                            .is_some_and(|last| !qf.readers.contains_key(&last))
                        {
                            qf.last_inserted = qf.readers.keys().next_back().copied();
                        }
                        !qf.readers.is_empty()
                    });
                    upsert_frontier_map(&mut seg.last_writers, *b);
                }
                if b_reads {
                    let qf = seg.readers_by_queue.entry(b.queue).or_default();
                    if qf.readers.contains_key(&b.node_id) {
                        // Same node reading the range again: O(log K) merge, zero rescan.
                        upsert_frontier_map(&mut qf.readers, *b);
                    } else {
                        let should_prune = qf.readers.len() <= SMALL_READER_FRONTIER_PRUNE_LIMIT
                            || qf.last_inserted.is_some_and(|prev| {
                                strict_happens_before(prev, b.node_id)
                            });
                        if should_prune {
                            qf.readers.retain(|&r_nid, _| {
                                r_nid == b.node_id || !strict_happens_before(r_nid, b.node_id)
                            });
                        }
                        upsert_frontier_map(&mut qf.readers, *b);
                        qf.last_inserted = Some(b.node_id);
                    }
                }
            }
        }

        let hazards: Vec<PhysicalRangeHazard> = merged.into_values().collect();
        let mut incoming_by_dst: BTreeMap<StepNodeId, Vec<usize>> = BTreeMap::new();
        for (idx, hz) in hazards.iter().enumerate() {
            incoming_by_dst.entry(hz.dst_node).or_default().push(idx);
        }
        let digest = compute_hazard_plan_digest(&hazards);
        Self {
            hazards,
            incoming_by_dst,
            digest,
        }
    }

    /// Build a [`PhysicalHazardPlan`] treating distinct nodes in `accesses` as
    /// strictly linearly ordered by first appearance (convenience for standalone
    /// linear sequences without an explicit DAG).
    pub fn build_linear(accesses: &[PhysicalRangeAccess]) -> Self {
        let mut first_pos: BTreeMap<StepNodeId, usize> = BTreeMap::new();
        for (idx, a) in accesses.iter().enumerate() {
            first_pos.entry(a.node_id).or_insert(idx);
        }
        let ordered = |src: StepNodeId, dst: StepNodeId| {
            first_pos
                .get(&src)
                .zip(first_pos.get(&dst))
                .is_some_and(|(&s, &d)| s < d)
        };
        Self::build(accesses, ordered, ordered)
    }

    #[inline]
    pub fn hazards(&self) -> &[PhysicalRangeHazard] {
        &self.hazards
    }

    /// Static SHA-256 digest of this hazard plan, computed once at build time.
    #[inline]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.hazards.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hazards.is_empty()
    }

    /// Incoming frontier hazard waits that must complete before `dst` executes.
    pub fn waits_for_node(&self, dst: StepNodeId) -> impl Iterator<Item = &PhysicalRangeHazard> {
        self.incoming_by_dst
            .get(&dst)
            .into_iter()
            .flat_map(|indices| indices.iter().map(|&idx| &self.hazards[idx]))
    }

    /// True if `dst` has at least one incoming frontier hazard wait.
    #[inline]
    pub fn has_waits_for_node(&self, dst: StepNodeId) -> bool {
        self.incoming_by_dst
            .get(&dst)
            .is_some_and(|indices| !indices.is_empty())
    }
}

/// Derive frontier [`PhysicalRangeHazard`]s across overlapped concrete physical
/// byte ranges AFTER reuse/alias placement for a linearly ordered access sequence.
///
/// For DAG-ordered step graphs with concurrent branches or programmatic overlap,
/// use [`PhysicalHazardPlan::build`] directly with the DAG's causal and strict
/// happens-before relations.
pub fn derive_physical_range_hazards(accesses: &[PhysicalRangeAccess]) -> Vec<PhysicalRangeHazard> {
    PhysicalHazardPlan::build_linear(accesses).hazards
}

/// Exact physical backing size that `StepScratchArena` will allocate for a
/// logical workspace requirement of `needed_bytes` (`0` if `needed_bytes == 0`,
/// else `align_up_256(needed_bytes.max(4096))`).
#[inline]
pub fn arena_backing_bytes(needed_bytes: u64) -> u64 {
    if needed_bytes == 0 {
        0
    } else {
        align_up_256(needed_bytes.max(ARENA_MIN_ALLOC_BYTES))
    }
}

/// Exact physical bytes that `device`'s backend charges to a ledger `Entry`
/// for a single `Contract::DeviceOnly` allocation of logical size
/// `logical_bytes`.
///
/// Mirrors each backend's `allocate_contract(Contract::DeviceOnly, ...)` entry
/// charge so bounded claims always cover the native block allocation with zero
/// shortfall:
/// - **CPU**: `Carver` allocates whole host-page blocks of at least 16 pages
///   (`CARVED_BLOCK_PAGES`) for requests `<= 1 MiB` and whole host pages above.
/// - **Metal**: whole host pages (`NativeAllocations::granularity`).
/// - **CUDA / Vulkan**: `charge_block_for` charges `logical_bytes` directly to
///   the admitted `Entry`.
#[inline]
pub fn backing_bytes_for_device(
    device: &crate::api::device::DeviceInner,
    logical_bytes: u64,
) -> u64 {
    if logical_bytes == 0 {
        return 0;
    }
    let page = device.info.limits().allocations().granularity.max(1);
    match device.info.backend() {
        seismic_topology::BackendName::Cpu => {
            const CPU_CARVED_BLOCK_PAGES: u64 = 16;
            const CPU_CARVED_LIMIT: u64 = 1 << 20;
            let pages = logical_bytes.div_ceil(page);
            let block_pages = if logical_bytes <= CPU_CARVED_LIMIT {
                pages.max(CPU_CARVED_BLOCK_PAGES)
            } else {
                pages
            };
            block_pages.saturating_mul(page)
        }
        seismic_topology::BackendName::Metal => logical_bytes.div_ceil(page).saturating_mul(page),
        seismic_topology::BackendName::Cuda | seismic_topology::BackendName::Vulkan => {
            logical_bytes
        }
    }
}

/// Exact physical bytes that `device`'s backend charges to a ledger `Entry`
/// for a `Contract::DeviceOnly` `StepScratchArena` backing of logical size
/// `needed_bytes`.
#[inline]
pub fn arena_backing_bytes_for_device(
    device: &crate::api::device::DeviceInner,
    needed_bytes: u64,
) -> u64 {
    backing_bytes_for_device(device, arena_backing_bytes(needed_bytes))
}

/// Derive the authoritative [`ConstraintId`] set for `contract` on `(topology, executor)`
/// directly from its resolved [`seismic_topology::AccessPathId`].
///
/// Fails closed with `Err` if the executor has no placement path for `contract`
/// or the path is absent from `topology` (never silently returning an empty set).
pub fn constraints_for_contract(
    topology: &DeviceTopology,
    executor: &Executor,
    contract: Contract,
) -> Result<BTreeSet<ConstraintId>, String> {
    let path = executor.paths(contract).first().copied().ok_or_else(|| {
        format!(
            "executor `{}` has no access path for contract {contract:?}",
            executor.selector()
        )
    })?;
    let list = topology.path_constraints(path).ok_or_else(|| {
        format!(
            "access path {path:?} for executor `{}` contract {contract:?} is unknown in topology revision",
            executor.selector()
        )
    })?;
    Ok(list.into_iter().collect())
}

/// Whether a [`ComposedStepGraph`]'s declared scratch slots are backed by
/// caller-owned tensors (excluded from `ArenaWorkspace`) or by the plan's own
/// `StepScratchArena`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GraphScratchBacking {
    /// Caller binds its own tensor buffers for graph scratch slots; `ArenaWorkspace`
    /// covers only per-kernel internal workspaces (zero dead double-budgeting).
    #[default]
    CallerBacked,
    /// `StepScratchArena` itself backs the graph's `ScratchArenaPlan` slots plus
    /// per-kernel internal workspaces.
    ArenaBacked,
}

/// Lifetime class of a backing inside a [`MemoryLayout`], preserved as part of
/// each distinct `(store, constraints, lifetime)` claim slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackingLifetime {
    /// Transient step workspace or temporary backing.
    #[default]
    StepTransient,
    /// Persistent / retained backing (e.g. weights, KV slab, warm reusable arena).
    Retained,
    /// Backing kept alive until asynchronous fence retirement completes.
    Deferred,
}

/// Exact arena backing decision computed once during `prepare()` and carried
/// linearly into `bind()`, modeling warm reuse, idle replacement, and in-flight
/// replacement peak explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaReusePlan {
    /// Step requires 0 workspace bytes; zero allocation, zero admission.
    Empty,
    /// Primary backing is idle and `capacity >= target_bytes`: warm reuse!
    /// Zero allocation, zero admission (zero hot-path ledger scan).
    ReusePrimary { allocation_id: u64, capacity: u64 },
    /// Primary backing is in-flight, and idle standby with `allocation_id` has
    /// `capacity >= target_bytes`: pinned by identity for this step with zero
    /// allocation and zero admission.
    ReuseStandby { allocation_id: u64, capacity: u64 },
    /// Primary backing is idle and undersized (`old_capacity < target_bytes`):
    /// synchronous retirement drops `old_capacity` BEFORE admitting and allocating
    /// `target_bytes`. Physical peak = `target_bytes`, single allocation =
    /// `target_bytes`, and fresh admitted claim = `target_bytes` (after retiring
    /// `old_capacity` back to the ledger).
    ReplaceIdle {
        old_capacity: u64,
        target_bytes: u64,
    },
    /// Primary backing is in-flight (or retained elsewhere) and no idle standby
    /// covers `target_bytes`: old `in_flight_capacity` MUST stay live while
    /// allocating `target_bytes`.
    /// Physical peak = `in_flight_capacity + target_bytes`;
    /// largest single allocation = `max(in_flight_capacity, target_bytes)`;
    /// residual = `target_bytes`.
    AllocateAlongsideInFlight {
        in_flight_allocation_id: u64,
        in_flight_capacity: u64,
        target_bytes: u64,
    },
    /// Cold first step (no backing allocated yet): allocate `target_bytes`.
    ColdAllocate { target_bytes: u64 },
}

impl ArenaReusePlan {
    /// True when the step is covered by an already-resident idle backing (or
    /// needs 0 bytes) and requires zero allocation and zero ledger admission.
    #[inline]
    pub const fn is_warm_reuse(&self) -> bool {
        matches!(
            self,
            Self::Empty | Self::ReusePrimary { .. } | Self::ReuseStandby { .. }
        )
    }

    /// Physical peak bytes live on the store during bind/execution for this
    /// arena's active backing(s) (excluding any additional retained standbys).
    #[inline]
    pub const fn peak_bytes(&self) -> u64 {
        match *self {
            Self::Empty => 0,
            Self::ReusePrimary { capacity, .. } | Self::ReuseStandby { capacity, .. } => capacity,
            Self::ReplaceIdle { target_bytes, .. } | Self::ColdAllocate { target_bytes } => {
                target_bytes
            }
            Self::AllocateAlongsideInFlight {
                in_flight_capacity,
                target_bytes,
                ..
            } => in_flight_capacity.saturating_add(target_bytes),
        }
    }

    /// Net residual bytes that must be admitted for the new allocation.
    #[inline]
    pub const fn residual_bytes(&self) -> u64 {
        match *self {
            Self::Empty | Self::ReusePrimary { .. } | Self::ReuseStandby { .. } => 0,
            Self::ReplaceIdle { target_bytes, .. }
            | Self::AllocateAlongsideInFlight { target_bytes, .. }
            | Self::ColdAllocate { target_bytes } => target_bytes,
        }
    }

    /// Largest single physical backing allocation in this plan (never inflated
    /// to the sum of separate concurrent backings).
    #[inline]
    pub const fn largest_allocation_bytes(&self) -> u64 {
        match *self {
            Self::Empty => 0,
            Self::ReusePrimary { capacity, .. } | Self::ReuseStandby { capacity, .. } => capacity,
            Self::ReplaceIdle { target_bytes, .. } | Self::ColdAllocate { target_bytes } => {
                target_bytes
            }
            Self::AllocateAlongsideInFlight {
                in_flight_capacity,
                target_bytes,
                ..
            } => {
                if in_flight_capacity >= target_bytes {
                    in_flight_capacity
                } else {
                    target_bytes
                }
            }
        }
    }

    /// Single allocation size that `bind` will request (`0` on warm reuse).
    #[inline]
    pub const fn new_allocation_bytes(&self) -> u64 {
        self.residual_bytes()
    }
}

/// Concrete physical backing class accounted inside a [`MemoryLayout`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackingId {
    /// Caller-owned input/output/state/scratch tensor backing.
    CallerTensor(u64),
    /// Aliased step scratch & per-kernel workspace arena backing on one physical
    /// store. Distinct `arena_id` distinguishes simultaneous arenas and retained
    /// standby/in-flight backings on the same store.
    ArenaWorkspace {
        store: StoreIdentity,
        arena_id: u64,
    },
    /// Retained model/cache class (e.g. weights, KV slab, recurrent state).
    RetainedClass(u64),
    /// Device-side output lease / ring buffer storage.
    OutputLease(u64),
    /// Auxiliary device table (e.g. page tables, view record tables).
    AuxTable(u64),
    /// Backend graph capture / executable storage (e.g. CUDA Graph).
    CaptureStorage(u64),
}

/// One backing's peak, residual, and largest single-allocation byte requirement
/// on `store`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackingRequirement {
    pub id: BackingId,
    pub store: StoreIdentity,
    /// Total peak bytes required by this backing during the step.
    pub peak_bytes: u64,
    /// Net new bytes required beyond already-resident / reusable backing (`0` on warm reuse).
    pub residual_bytes: u64,
    /// Largest single physical allocation for this backing (may be strictly less
    /// than `peak_bytes` if representing a composite, and never forced `>= peak`).
    pub largest_allocation_bytes: u64,
    /// Lifetime class of this backing (preserved in claim slice grouping).
    pub lifetime: BackingLifetime,
    /// Shared resource constraints (`ConstraintId`) applicable to this backing's
    /// resolved access path and wiring/commit kind. `ConstraintId::HostRam` is
    /// derived centrally whenever `store == StoreIdentity::HostRam`.
    pub constraints: BTreeSet<ConstraintId>,
}

impl BackingRequirement {
    pub fn effective_constraints(&self) -> BTreeSet<ConstraintId> {
        let mut set = self.constraints.clone();
        if self.store == StoreIdentity::HostRam {
            set.insert(ConstraintId::HostRam);
        }
        set
    }
}

/// One distinct `(store, constraints, lifetime)` claim slice derived from a
/// [`MemoryLayout`], preserving constraint isolation across unrelated backings
/// on the same physical store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimSlice {
    pub store: StoreIdentity,
    pub constraints: BTreeSet<ConstraintId>,
    pub lifetime: BackingLifetime,
    pub peak_bytes: u64,
    pub residual_bytes: u64,
}

/// Per-store summary of peak, residual, and largest single allocation bytes,
/// broken down by [`BackingId`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreLayoutSummary {
    pub peak_bytes: u64,
    pub residual_bytes: u64,
    pub largest_allocation_bytes: u64,
    /// `BackingId -> (peak_bytes, residual_bytes)`.
    pub by_backing: BTreeMap<BackingId, (u64, u64)>,
}

/// Exact memory layout for a step or composed plan across all touched stores
/// and shared [`ConstraintId`]s.
///
/// Backings are deduplicated by [`BackingId`] so aliased references to the same
/// physical backing are never summed twice, and claim slices preserve distinct
/// `(StoreIdentity, BTreeSet<ConstraintId>, BackingLifetime)` tuples.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryLayout {
    backings: BTreeMap<BackingId, BackingRequirement>,
}

impl MemoryLayout {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one [`BackingRequirement`] into this layout.
    ///
    /// Deduplicates aliased [`BackingId`]s: if `req.id` is already present,
    /// keeps the single backing taking the maximum peak/residual/largest-alloc
    /// and unioning only that same backing's constraints (never summing
    /// duplicate IDs and never forcing `largest >= peak`).
    pub fn add_backing(&mut self, req: BackingRequirement) {
        match self.backings.get_mut(&req.id) {
            Some(existing) => {
                debug_assert_eq!(
                    existing.store, req.store,
                    "duplicate BackingId {:?} recorded on different stores",
                    req.id
                );
                existing.peak_bytes = existing.peak_bytes.max(req.peak_bytes);
                existing.residual_bytes = existing.residual_bytes.max(req.residual_bytes);
                existing.largest_allocation_bytes = existing
                    .largest_allocation_bytes
                    .max(req.largest_allocation_bytes);
                existing.constraints.extend(req.constraints);
            }
            None => {
                self.backings.insert(req.id.clone(), req);
            }
        }
    }

    /// Build the authoritative [`MemoryLayout`] for a finalized
    /// [`ComposedStepGraph`] on `store` using an explicit [`ArenaReusePlan`],
    /// any retained standby/in-flight backings `(backing_id_tag, bytes)`, and
    /// [`GraphScratchBacking`] policy.
    ///
    /// - Under [`GraphScratchBacking::CallerBacked`], graph scratch slots are
    ///   recorded as [`BackingId::CallerTensor`] (`residual_bytes = 0`) and
    ///   EXCLUDED from [`BackingId::ArenaWorkspace`], eliminating dead
    ///   double-budgeting.
    /// - Under [`ArenaReusePlan::AllocateAlongsideInFlight`], the in-flight
    ///   backing and the new backing are recorded under **distinct**
    ///   `BackingId::ArenaWorkspace` IDs so `peak = in_flight + target` while
    ///   `largest_allocation_bytes = max(in_flight, target)`.
    /// - Any retained standby backings are recorded as distinct retained
    ///   `BackingId::ArenaWorkspace` entries (`residual_bytes = 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_step_graph(
        store: StoreIdentity,
        arena_id: u64,
        graph: &ComposedStepGraph,
        graph_backing: GraphScratchBacking,
        arena_plan: ArenaReusePlan,
        retained_standbys: &[(u64, u64)],
        constraints: BTreeSet<ConstraintId>,
    ) -> Self {
        let mut layout = Self::new();

        if graph_backing == GraphScratchBacking::CallerBacked && graph.scratch_arena_bytes() > 0 {
            layout.add_backing(BackingRequirement {
                id: BackingId::CallerTensor(0),
                store: store.clone(),
                peak_bytes: graph.scratch_arena_bytes(),
                residual_bytes: 0,
                largest_allocation_bytes: graph.scratch_arena_bytes(),
                lifetime: BackingLifetime::Retained,
                constraints: constraints.clone(),
            });
        }

        // Record any retained standby backings (e.g. idle standbys or an
        // in-flight primary while a standby is reused) with distinct IDs so
        // total memory footprint is never under-reported.
        for &(alloc_id, bytes) in retained_standbys {
            if bytes == 0 {
                continue;
            }
            let standby_tag = (arena_id << 32) ^ alloc_id ^ 0x5A5A_0000_0000_0000;
            layout.add_backing(BackingRequirement {
                id: BackingId::ArenaWorkspace {
                    store: store.clone(),
                    arena_id: standby_tag,
                },
                store: store.clone(),
                peak_bytes: bytes,
                residual_bytes: 0,
                largest_allocation_bytes: bytes,
                lifetime: BackingLifetime::Retained,
                constraints: constraints.clone(),
            });
        }

        match arena_plan {
            ArenaReusePlan::Empty => {}
            ArenaReusePlan::ReusePrimary { capacity, .. }
            | ArenaReusePlan::ReuseStandby { capacity, .. } => {
                layout.add_backing(BackingRequirement {
                    id: BackingId::ArenaWorkspace {
                        store: store.clone(),
                        arena_id,
                    },
                    store,
                    peak_bytes: capacity,
                    residual_bytes: 0,
                    largest_allocation_bytes: capacity,
                    lifetime: BackingLifetime::Retained,
                    constraints,
                });
            }
            ArenaReusePlan::ReplaceIdle { target_bytes, .. }
            | ArenaReusePlan::ColdAllocate { target_bytes } => {
                layout.add_backing(BackingRequirement {
                    id: BackingId::ArenaWorkspace {
                        store: store.clone(),
                        arena_id,
                    },
                    store,
                    peak_bytes: target_bytes,
                    residual_bytes: target_bytes,
                    largest_allocation_bytes: target_bytes,
                    lifetime: BackingLifetime::StepTransient,
                    constraints,
                });
            }
            ArenaReusePlan::AllocateAlongsideInFlight {
                in_flight_allocation_id,
                in_flight_capacity,
                target_bytes,
            } => {
                // Separate BackingIds for the still-live in-flight backing and
                // the new allocation: peak = in_flight + target, largest = max(in_flight, target).
                let in_flight_tag =
                    (arena_id << 32) ^ in_flight_allocation_id ^ 0xA5A5_0000_0000_0000;
                layout.add_backing(BackingRequirement {
                    id: BackingId::ArenaWorkspace {
                        store: store.clone(),
                        arena_id: in_flight_tag,
                    },
                    store: store.clone(),
                    peak_bytes: in_flight_capacity,
                    residual_bytes: 0,
                    largest_allocation_bytes: in_flight_capacity,
                    lifetime: BackingLifetime::Deferred,
                    constraints: constraints.clone(),
                });
                layout.add_backing(BackingRequirement {
                    id: BackingId::ArenaWorkspace {
                        store: store.clone(),
                        arena_id,
                    },
                    store,
                    peak_bytes: target_bytes,
                    residual_bytes: target_bytes,
                    largest_allocation_bytes: target_bytes,
                    lifetime: BackingLifetime::StepTransient,
                    constraints,
                });
            }
        }
        layout
    }

    /// Pure analytical layout for `StepQuote::analyze` where graph scratch slots
    /// are sized as an arena-backed workspace without a live `StepScratchArena`.
    pub fn analytical_for_graph(
        store: StoreIdentity,
        graph: &ComposedStepGraph,
        kernel_workspace_bytes: u64,
        constraints: BTreeSet<ConstraintId>,
    ) -> Self {
        let total = graph
            .scratch_arena_bytes()
            .saturating_add(kernel_workspace_bytes);
        let mut layout = Self::new();
        layout.add_backing(BackingRequirement {
            id: BackingId::ArenaWorkspace {
                store: store.clone(),
                arena_id: 0,
            },
            store,
            peak_bytes: total,
            residual_bytes: total,
            largest_allocation_bytes: total,
            lifetime: BackingLifetime::StepTransient,
            constraints,
        });
        layout
    }

    pub fn backings(&self) -> &BTreeMap<BackingId, BackingRequirement> {
        &self.backings
    }

    pub fn store(&self, id: &StoreIdentity) -> Option<StoreLayoutSummary> {
        self.stores().remove(id)
    }

    pub fn stores(&self) -> BTreeMap<StoreIdentity, StoreLayoutSummary> {
        let mut out: BTreeMap<StoreIdentity, StoreLayoutSummary> = BTreeMap::new();
        for req in self.backings.values() {
            let s = out.entry(req.store.clone()).or_default();
            s.peak_bytes = s.peak_bytes.saturating_add(req.peak_bytes);
            s.residual_bytes = s.residual_bytes.saturating_add(req.residual_bytes);
            s.largest_allocation_bytes = s
                .largest_allocation_bytes
                .max(req.largest_allocation_bytes);
            s.by_backing
                .insert(req.id.clone(), (req.peak_bytes, req.residual_bytes));
        }
        out
    }

    /// Per-constraint `(peak_bytes, residual_bytes)` subset sums across all
    /// backings carrying each [`ConstraintId`].
    pub fn constraints(&self) -> BTreeMap<ConstraintId, (u64, u64)> {
        let mut out: BTreeMap<ConstraintId, (u64, u64)> = BTreeMap::new();
        for req in self.backings.values() {
            for cid in req.effective_constraints() {
                let entry = out.entry(cid).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(req.peak_bytes);
                entry.1 = entry.1.saturating_add(req.residual_bytes);
            }
        }
        out
    }

    pub fn constraint_peak(&self, id: &ConstraintId) -> u64 {
        self.constraints().get(id).map_or(0, |&(p, _)| p)
    }

    pub fn constraint_residual(&self, id: &ConstraintId) -> u64 {
        self.constraints().get(id).map_or(0, |&(_, r)| r)
    }

    /// Exact aliased workspace bytes across all [`BackingId::ArenaWorkspace`]
    /// entries in this layout.
    pub fn workspace_bytes(&self) -> u64 {
        self.backings
            .values()
            .filter(|req| matches!(req.id, BackingId::ArenaWorkspace { .. }))
            .fold(0u64, |acc, req| acc.saturating_add(req.peak_bytes))
    }

    /// Largest single backing allocation in this layout.
    pub fn largest_allocation_bytes(&self) -> u64 {
        self.backings
            .values()
            .map(|req| req.largest_allocation_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Total peak bytes across all stores.
    pub fn total_peak_bytes(&self) -> u64 {
        self.backings
            .values()
            .fold(0u64, |acc, req| acc.saturating_add(req.peak_bytes))
    }

    /// Total residual (net new) bytes across all stores.
    pub fn total_residual_bytes(&self) -> u64 {
        self.backings
            .values()
            .fold(0u64, |acc, req| acc.saturating_add(req.residual_bytes))
    }

    /// Distinct `(store, constraints, lifetime)` claim slices, preserving
    /// constraint isolation across unrelated backings on the same store.
    pub fn claim_slices(&self) -> Vec<ClaimSlice> {
        let mut grouped: BTreeMap<
            (StoreIdentity, BTreeSet<ConstraintId>, BackingLifetime),
            (u64, u64),
        > = BTreeMap::new();
        for req in self.backings.values() {
            let key = (
                req.store.clone(),
                req.effective_constraints(),
                req.lifetime,
            );
            let entry = grouped.entry(key).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(req.peak_bytes);
            entry.1 = entry.1.saturating_add(req.residual_bytes);
        }
        grouped
            .into_iter()
            .map(
                |((store, constraints, lifetime), (peak_bytes, residual_bytes))| ClaimSlice {
                    store,
                    constraints,
                    lifetime,
                    peak_bytes,
                    residual_bytes,
                },
            )
            .collect()
    }

    /// Convert all non-zero residual claim slices into distinct
    /// [`StoreRequirement`]s for [`seismic_memory::ledger::AdmitIntent`],
    /// preserving per-slice constraint isolation (never unioning constraints
    /// across unrelated backings on the same store).
    pub fn to_store_requirements(&self, tag: OwnerTag) -> Vec<StoreRequirement> {
        self.claim_slices()
            .into_iter()
            .filter(|slice| slice.residual_bytes > 0)
            .map(|slice| {
                StoreRequirement::committed(slice.store, tag, slice.residual_bytes)
                    .with_constraints(slice.constraints)
            })
            .collect()
    }

    /// Like [`Self::to_store_requirements`], additionally returning the exact
    /// requirement slot index covering `BackingId::ArenaWorkspace { store, arena_id }`
    /// (if that backing has non-zero residual bytes) so callers can project
    /// [`seismic_memory::ledger::GroupedClaim::charges_for`] directly by slot.
    pub fn to_store_requirements_with_arena_slot(
        &self,
        tag: OwnerTag,
        store: &StoreIdentity,
        arena_id: u64,
    ) -> (Vec<StoreRequirement>, Option<usize>) {
        let target_key = self
            .backings
            .get(&BackingId::ArenaWorkspace {
                store: store.clone(),
                arena_id,
            })
            .filter(|req| req.residual_bytes > 0)
            .map(|req| {
                (
                    req.store.clone(),
                    req.effective_constraints(),
                    req.lifetime,
                )
            });

        let mut reqs = Vec::new();
        let mut arena_slot = None;
        for slice in self.claim_slices() {
            if slice.residual_bytes == 0 {
                continue;
            }
            if target_key
                .as_ref()
                .is_some_and(|(s, c, l)| s == &slice.store && c == &slice.constraints && *l == slice.lifetime)
            {
                arena_slot = Some(reqs.len());
            }
            reqs.push(
                StoreRequirement::committed(slice.store, tag, slice.residual_bytes)
                    .with_constraints(slice.constraints),
            );
        }
        (reqs, arena_slot)
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;
    use seismic_memory::placement::ReachBitset;

    fn slot(id: u32, bytes: u64, align: u64, producers: &[usize], last: &[usize])
        -> (ScratchSlotId, u64, u64, DagBufferLife)
    {
        (ScratchSlotId(id), bytes, align, DagBufferLife {
            producers: producers.to_vec(), last_touches: last.to_vec(),
        })
    }

    #[test]
    fn strict_reuse_exhausts_four_launch_dags_and_overlap_chains() {
        // An ancestor finishes before a descendant starts exactly when
        // at least one path between them crosses a strict issue boundary.
        let pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)];
        for edges in 0..64 {
            for mask in 0..8 {
                let overlap = [false, mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
                let mut deps = vec![Vec::new(); 4];
                let mut paths = [[false; 4]; 4];
                let mut strict = paths;
                for (bit, (a, b)) in pairs.into_iter().enumerate() {
                    if edges & (1 << bit) == 0 { continue; }
                    deps[b].push(a);
                    for u in 0..=a {
                        if u == a || paths[u][a] {
                            paths[u][b] = true;
                            strict[u][b] |= strict[u][a] || !overlap[b];
                        }
                    }
                }
                let topology = build_strict_reuse_topology(4, &deps, &overlap);
                let closure = ReachBitset::of(&topology);
                for (a, b) in pairs {
                    assert_eq!(closure.reaches(a, b), strict[a][b], "{deps:?} {overlap:?} {a}->{b}");
                    let slots = [slot(8, 1, 1, &[a], &[a]), slot(2, 1, 1, &[b], &[b])];
                    let placed = place_scratch_slots(&slots, &topology);
                    assert_eq!(placed.total_bytes, if strict[a][b] { 1 } else { 2 } * BUFFER_ALIGNMENT);
                    assert_eq!(placed.slot_offsets[&slots[0].0] == placed.slot_offsets[&slots[1].0],
                        strict[a][b]);
                    assert_eq!(placed.aliased_slots, if strict[a][b] {
                        HashSet::from([slots[0].0, slots[1].0])
                    } else { HashSet::new() });
                }
            }
        }
    }

    #[test]
    fn strict_reuse_requires_all_readers_before_all_producers() {
        let align = 4 * BUFFER_ALIGNMENT;
        let slots = [
            slot(4, 7, align, &[0], &[1, 2]),
            slot(9, 13, align, &[3, 4], &[5]),
            slot(7, 0, align, &[], &[]),
        ];
        for mask in 0..16 {
            let incoming = |offset| (1usize..=2)
                .filter(|i| mask & (1 << (offset + i - 1)) != 0).collect();
            let deps = [vec![], vec![0], vec![0], incoming(0usize), incoming(2), vec![3, 4]];
            let graph = build_strict_reuse_topology(6, &deps, &[false; 6]);
            let placement = place_scratch_slots(&slots, &graph);
            let [a, b, z] = slots.each_ref().map(|s| placement.slot_offsets[&s.0]);
            assert_eq!((a % align, b % align, z), (0, 0, 0));
            assert_eq!(a == b, mask == 15);
            assert_eq!(placement.aliased_slots.len(), if mask == 15 { 2 } else { 0 });
            assert!(!placement.aliased_slots.contains(&slots[2].0));
            assert!(placement.total_bytes >= (a + 7).max(b + 13));
            assert_eq!(place_scratch_slots(&[], &graph), WorkspacePlacement::default());
        }
    }
}
