//! Unified `BankPool`: single-owner typed slot roles over compatible physical
//! extents (`ExtentClass`).
//!
//! Replaces statically partitioned VRAM silos (`stage_rings` / `Record::StageIdle`,
//! `borrowed_stage` hacks, and ad-hoc role tracking) with one per-slot state
//! machine `(slot_id, generation, role, leases)` enforcing:
//!
//! - **Extent compatibility:** physical extents are pooled strictly by matching
//!   `(tier, alignment, granule_bytes, addressable_limit)` (`ExtentClass`).
//!   Graph-arena addresses embedded in live/replayable graphs are structurally
//!   unrepresentable here (arena slack returns only through its owner at a
//!   proven retirement boundary).
//! - **Source held through last read:** a slot with active `read_leases > 0`
//!   cannot be overwritten, reassigned, evicted, or freed.
//! - **Destination exclusive through copy completion & publication:** a slot
//!   in an `Exclusive` write/copy role cannot admit readers until completion
//!   is proven by a HAL [`FenceProof`] and published.
//! - **`POLICY_WHOLE` home protection:** a `whole_home` slot cannot be moved
//!   or reassigned while any old direct-address consumer can still run.
//! - **HAL completion proof (`FenceProof`):** keyed by `(device_id, timeline_id,
//!   epoch, value)` with modular wrap comparison for low-word GPU timelines
//!   (e.g. 32-bit CUDA events/timelines). An epoch bump detects stale actions
//!   and NEVER substitutes for a GPU reader fence.
//! - **Explicit retirement/refusal outcomes (`TransferOutcome`):** distinguishes
//!   `Unissued`, `PartiallyIssued`, `Completed(FenceProof)`, and `Indeterminate`.
//!   Terminal failure quarantines ONLY the failed generation under its
//!   `owner_scope`.
//! - **Forward-progress guarantee:** speculative role claims (`Stage`,
//!   `PromptWindow`) preserve simultaneous `min_working_set + writeback_escape`
//!   so decode demand and writeback can never be starved.

use crate::planning::BankTier;

/// Physical compatibility descriptor for a pooled extent class.
///
/// Two bank groups may share physical slots with zero-copy role transitions
/// if and only if they have the exact same `ExtentClass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExtentClass {
    /// Memory domain / heap (`BankTier::Bank` vs `BankTier::Host`).
    pub tier: BankTier,
    /// Required byte alignment of every record in this extent.
    pub alignment: u64,
    /// Contiguous physical record size / stride in bytes.
    pub granule_bytes: u64,
    /// Maximum logical slot index addressable by kernels bound to this extent.
    pub addressable_limit: u64,
}

impl ExtentClass {
    pub(crate) const fn compatible_with(&self, other: &Self) -> bool {
        self.tier as u8 == other.tier as u8
            && self.alignment == other.alignment
            && self.granule_bytes == other.granule_bytes
            && self.addressable_limit == other.addressable_limit
    }
}

/// Unique physical slot identifier inside [`BankPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SlotId {
    pub group: usize,
    pub slot: usize,
}

/// Typed logical role of a physical slot in [`BankPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotRole {
    /// Unassigned physical storage, immediately claimable for any role.
    Free,
    /// Permanent resident expert (`whole_home == true` marks a `POLICY_WHOLE`
    /// direct-address home record that cannot move while direct-address
    /// consumers can run).
    Held { whole_home: bool },
    /// Opportunistic lookahead staging copy (`LinkMover` into `MAP_STAGE`).
    /// Dynamically claimed from the unified pool and returned to `Free` on
    /// retirement — zero static `stage_rings` VRAM carving.
    Stage,
    /// On-demand decode landing (`DecodeFront -> DMA -> DecodeBack`) eligible
    /// for O(1) zero-copy promotion `TailStage -> Held` on `Completed(proof)`.
    TailStage,
    /// Prompt scratch window lease (`Lent` during prefill, zero-copy return
    /// to `Free` once the prompt group retires).
    PromptWindow,
    /// Background promotion copy (`HostTier -> Bank`).
    Promoting,
    /// Prompt seed fill copy (`Scratch -> Bank`).
    Filling,
    /// Unmapped expert draining active readers and/or optional D2H writeback.
    Releasing,
    /// Newly backed slot awaiting device slab-table repoint publication.
    Pending,
    /// Unbacked hole (no physical storage committed).
    Absent,
    /// Permanently quarantined after `PartiallyIssued` or `Indeterminate`
    /// hardware outcome. Scoped strictly to `(failed_generation, owner_scope)`
    /// so teardown/purge never affects unrelated owners or healthy slots.
    Quarantined { failed_generation: u64, owner_scope: u64 },
}

/// HAL stream/queue completion proof keyed by `(device_id, timeline_id, epoch, value)`.
///
/// An epoch bump detects stale actions and NEVER substitutes for a GPU reader
/// fence: [`Self::satisfies`] requires exact equality of `(device_id,
/// timeline_id, epoch)` AND modular `self.value >= required.value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FenceProof {
    pub device_id: u64,
    pub timeline_id: u64,
    pub epoch: u64,
    pub value: u64,
}

impl FenceProof {
    /// Modular wrap-safe comparison (`observed >= target` in `bit_width`-bit
    /// unsigned arithmetic, e.g. `bit_width = 32` for CUDA low-word timelines
    /// or `64` for full 64-bit timelines).
    ///
    /// Uses standard serial-number half-space comparison:
    /// `((observed - target) & mask) < (1 << (bit_width - 1))`.
    pub(crate) const fn reached_modular(observed: u64, target: u64, bit_width: u32) -> bool {
        assert!(bit_width >= 2 && bit_width <= 64, "fence bit width must lie in 2..=64");
        if bit_width == 64 {
            observed.wrapping_sub(target) < (1u64 << 63)
        } else {
            let mask = (1u64 << bit_width) - 1;
            let half = 1u64 << (bit_width - 1);
            (observed.wrapping_sub(target) & mask) < half
        }
    }

    /// Whether `self` (an observed completed fence on the hardware) proves
    /// completion of `required` on the exact same `(device_id, timeline_id, epoch)`.
    pub(crate) const fn satisfies(&self, required: &Self, bit_width: u32) -> bool {
        self.device_id == required.device_id
            && self.timeline_id == required.timeline_id
            && self.epoch == required.epoch
            && Self::reached_modular(self.value, required.value, bit_width)
    }
}

/// Explicit retirement / refusal outcome for a transfer touching a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransferOutcome {
    /// No hardware copy/kernel was issued; safe to return immediately to `Free`.
    Unissued,
    /// Hardware issue failed mid-batch; accepted writes may exist in flight.
    /// Slot MUST be quarantined for its failed generation.
    PartiallyIssued,
    /// Hardware completion proven by [`FenceProof`]; safe to publish or recycle
    /// once all attached read leases release.
    Completed(FenceProof),
    /// Timeout, device loss, or unknown hardware completion state.
    /// Slot MUST be quarantined for its failed generation.
    Indeterminate,
}

/// Current ownership / reader lease state of a single physical slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LeaseState {
    /// Neither an exclusive writer nor any active reader holds the slot.
    Idle,
    /// Exclusive destination ownership during copy/fill/repoint, keyed by
    /// the slot's active `generation`. No reader may attach until published.
    Exclusive { owner_generation: u64 },
    /// One or more DMA/kernel readers hold the slot read-only. Source cannot
    /// be overwritten or freed until `count == 0`.
    SharedReaders { count: u32, last_fence: Option<FenceProof> },
}

/// Per-slot state machine record inside [`BankPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotMeta {
    pub slot_id: SlotId,
    pub generation: u64,
    pub role: SlotRole,
    pub leases: LeaseState,
}

impl SlotMeta {
    fn new(group: usize, slot: usize, role: SlotRole) -> Self {
        Self {
            slot_id: SlotId { group, slot },
            generation: 0,
            role,
            leases: LeaseState::Idle,
        }
    }

    pub(crate) const fn has_readers(&self) -> bool {
        matches!(self.leases, LeaseState::SharedReaders { count, .. } if count > 0)
    }

    pub(crate) const fn is_exclusive(&self) -> bool {
        matches!(self.leases, LeaseState::Exclusive { .. })
    }

    pub(crate) const fn is_quarantined(&self) -> bool {
        matches!(self.role, SlotRole::Quarantined { .. })
    }

    pub(crate) const fn is_whole_home(&self) -> bool {
        matches!(self.role, SlotRole::Held { whole_home: true })
    }
}

/// Per-group forward-progress reservation parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgressReserve {
    /// Simultaneous minimum working set required for the next legal pass
    /// (`request_records(group)`).
    pub min_working_set: usize,
    /// Escape-route slots reserved for D2H writeback / eviction progress
    /// (`>= 1` on tiered discrete GPUs, `0` on single-store UMA).
    pub writeback_escape: usize,
}

impl ProgressReserve {
    pub(crate) const fn total(&self) -> usize {
        self.min_working_set.saturating_add(self.writeback_escape)
    }
}

/// Unified per-group slot pool managed by [`BankPool`].
struct GroupPool {
    extent: ExtentClass,
    reserve: ProgressReserve,
    slots: Vec<SlotMeta>,
    free_count: usize,
    present_count: usize,
    stage_count: usize,
    tail_stage_count: usize,
    prompt_window_count: usize,
    quarantined_count: usize,
}

impl GroupPool {
    fn new(group: usize, count: usize, extent: ExtentClass, reserve: ProgressReserve) -> Self {
        let mut slots = Vec::with_capacity(count);
        for slot in 0..count {
            slots.push(SlotMeta::new(group, slot, SlotRole::Free));
        }
        Self {
            extent,
            reserve,
            slots,
            free_count: count,
            present_count: count,
            stage_count: 0,
            tail_stage_count: 0,
            prompt_window_count: 0,
            quarantined_count: 0,
        }
    }

    fn adjust_counts(&mut self, old: SlotRole, new: SlotRole) {
        let dec = |role: SlotRole, pool: &mut Self| match role {
            SlotRole::Free => pool.free_count -= 1,
            SlotRole::Stage => pool.stage_count -= 1,
            SlotRole::TailStage => pool.tail_stage_count -= 1,
            SlotRole::PromptWindow => pool.prompt_window_count -= 1,
            SlotRole::Quarantined { .. } => pool.quarantined_count -= 1,
            SlotRole::Absent => {}
            _ => {}
        };
        let inc = |role: SlotRole, pool: &mut Self| match role {
            SlotRole::Free => pool.free_count += 1,
            SlotRole::Stage => pool.stage_count += 1,
            SlotRole::TailStage => pool.tail_stage_count += 1,
            SlotRole::PromptWindow => pool.prompt_window_count += 1,
            SlotRole::Quarantined { .. } => pool.quarantined_count += 1,
            SlotRole::Absent => {}
            _ => {}
        };
        dec(old, self);
        inc(new, self);
        if old == SlotRole::Absent && new != SlotRole::Absent {
            self.present_count += 1;
        } else if old != SlotRole::Absent && new == SlotRole::Absent {
            self.present_count -= 1;
        }
    }
}

/// Unified `BankPool`: single owner of physical slot roles, generations,
/// read/write leases, `POLICY_WHOLE` home guards, and owner-scoped quarantine
/// across all bank groups.
pub(crate) struct BankPool {
    groups: Vec<GroupPool>,
    /// Whether any old direct-address `POLICY_WHOLE` consumer can still run.
    whole_direct_consumers_active: bool,
    /// Owner scope identifier attached to quarantines created by this pool.
    owner_scope: u64,
}

impl BankPool {
    pub(crate) fn new(
        counts: &[usize],
        extents: &[ExtentClass],
        reserves: &[ProgressReserve],
        owner_scope: u64,
    ) -> Self {
        assert_eq!(counts.len(), extents.len(), "each bank group has an ExtentClass");
        assert_eq!(counts.len(), reserves.len(), "each bank group has a ProgressReserve");
        let groups = counts
            .iter()
            .enumerate()
            .map(|(g, &c)| GroupPool::new(g, c, extents[g], reserves[g]))
            .collect();
        Self {
            groups,
            whole_direct_consumers_active: false,
            owner_scope,
        }
    }

    /// Construct a default `BankPool` with uniform placeholder extents (used
    /// by offline/unit `BankRecords` paths without physical device descriptors).
    pub(crate) fn with_uniform_counts(counts: &[usize], owner_scope: u64) -> Self {
        let extents: Vec<ExtentClass> = counts
            .iter()
            .map(|&c| ExtentClass {
                tier: BankTier::Bank,
                alignment: 256,
                granule_bytes: 1,
                addressable_limit: c as u64,
            })
            .collect();
        let reserves = vec![ProgressReserve { min_working_set: 0, writeback_escape: 0 }; counts.len()];
        Self::new(counts, &extents, &reserves, owner_scope)
    }

    pub(crate) fn extent(&self, group: usize) -> ExtentClass {
        self.groups[group].extent
    }

    /// Whether two groups share a compatible physical extent class and may
    /// share pool budget / zero-copy slot roles.
    pub(crate) fn compatible_groups(&self, a: usize, b: usize) -> bool {
        self.groups[a].extent.compatible_with(&self.groups[b].extent)
    }

    pub(crate) fn owner_scope(&self) -> u64 {
        self.owner_scope
    }

    pub(crate) fn set_whole_direct_consumers_active(&mut self, active: bool) {
        self.whole_direct_consumers_active = active;
    }

    pub(crate) fn meta(&self, id: SlotId) -> SlotMeta {
        self.groups[id.group].slots[id.slot]
    }

    pub(crate) fn generation(&self, id: SlotId) -> u64 {
        self.groups[id.group].slots[id.slot].generation
    }

    pub(crate) fn free_count(&self, group: usize) -> usize {
        self.groups[group].free_count
    }

    pub(crate) fn present_count(&self, group: usize) -> usize {
        self.groups[group].present_count
    }

    pub(crate) fn stage_count(&self, group: usize) -> usize {
        self.groups[group].stage_count
    }

    pub(crate) fn tail_stage_count(&self, group: usize) -> usize {
        self.groups[group].tail_stage_count
    }

    pub(crate) fn quarantined_count(&self, group: usize) -> usize {
        self.groups[group].quarantined_count
    }

    /// Remaining speculative (`Stage` / `PromptWindow`) headroom in `group`
    /// that preserves `min_working_set + writeback_escape` for the next legal
    /// pass and writeback escape route.
    pub(crate) fn speculative_headroom(&self, group: usize) -> usize {
        let g = &self.groups[group];
        let available_non_quarantined = g
            .present_count
            .saturating_sub(g.quarantined_count)
            .saturating_sub(g.stage_count)
            .saturating_sub(g.prompt_window_count);
        available_non_quarantined
            .saturating_sub(g.reserve.total())
            .min(g.free_count)
    }

    /// Grow `group` to include `slot` (from `Absent` or beyond current length)
    /// in `role` (`SlotRole::Free` or `SlotRole::Pending`).
    pub(crate) fn grow_slot(&mut self, id: SlotId, role: SlotRole) {
        assert!(
            matches!(role, SlotRole::Free | SlotRole::Pending),
            "grow_slot only accepts Free or Pending, got {role:?}"
        );
        let g = &mut self.groups[id.group];
        if id.slot >= g.slots.len() {
            let old_len = g.slots.len();
            g.slots.resize_with(id.slot + 1, || SlotMeta::new(id.group, 0, SlotRole::Absent));
            for s in old_len..g.slots.len() {
                g.slots[s].slot_id = SlotId { group: id.group, slot: s };
            }
        }
        let meta = &mut g.slots[id.slot];
        assert_eq!(meta.role, SlotRole::Absent, "grow_slot on non-absent slot {id:?}");
        assert_eq!(meta.leases, LeaseState::Idle, "grow_slot on leased slot {id:?}");
        meta.generation += 1;
        meta.role = role;
        g.adjust_counts(SlotRole::Absent, role);
    }

    /// Acquire a shared read lease on `id` at expected `generation`.
    /// Panics if the slot is currently exclusively owned by a writer/copy,
    /// quarantined, or if `expected_generation` does not match the live generation.
    pub(crate) fn acquire_read_lease(&mut self, id: SlotId, expected_generation: u64) {
        let meta = &mut self.groups[id.group].slots[id.slot];
        assert!(!meta.is_quarantined(), "cannot acquire read lease on quarantined slot {id:?}");
        assert!(
            !meta.is_exclusive(),
            "destination slot {id:?} is exclusive during copy/publication; cannot attach reader"
        );
        assert_eq!(
            meta.generation, expected_generation,
            "stale generation {expected_generation} != live {} on slot {id:?}",
            meta.generation
        );
        meta.leases = match meta.leases {
            LeaseState::Idle => LeaseState::SharedReaders { count: 1, last_fence: None },
            LeaseState::SharedReaders { count, last_fence } => {
                LeaseState::SharedReaders { count: count + 1, last_fence }
            }
            LeaseState::Exclusive { .. } => unreachable!(),
        };
    }

    /// Release one shared read lease on `id`, recording the reader's proven
    /// completion [`FenceProof`] when provided.
    pub(crate) fn release_read_lease(&mut self, id: SlotId, fence: Option<FenceProof>) {
        let meta = &mut self.groups[id.group].slots[id.slot];
        let LeaseState::SharedReaders { count, last_fence } = meta.leases else {
            panic!("release_read_lease on slot {id:?} with no active readers: {:?}", meta.leases);
        };
        let next_fence = fence.or(last_fence);
        meta.leases = if count <= 1 {
            LeaseState::Idle
        } else {
            LeaseState::SharedReaders { count: count - 1, last_fence: next_fence }
        };
    }

    /// Transition a slot to a new [`SlotRole`], enforcing every lifetime,
    /// lease, `POLICY_WHOLE`, and quarantine invariant by construction.
    /// Returns the slot's new monotonic `generation`.
    pub(crate) fn transition(&mut self, id: SlotId, new_role: SlotRole) -> u64 {
        let whole_active = self.whole_direct_consumers_active;
        let g = &mut self.groups[id.group];
        let meta = &mut g.slots[id.slot];
        let old_role = meta.role;

        assert!(
            !matches!(old_role, SlotRole::Quarantined { .. }),
            "quarantined slot {id:?} cannot transition to {new_role:?}"
        );
        if matches!(old_role, SlotRole::Held { whole_home: true })
            && !matches!(new_role, SlotRole::Held { whole_home: true })
        {
            assert!(
                !whole_active,
                "POLICY_WHOLE home slot {id:?} cannot move while old direct-address consumers can run"
            );
        }
        // Source held through last DMA/kernel read: any write/reassign/free
        // transition requires zero active readers.
        let overwrites_or_frees = matches!(
            new_role,
            SlotRole::Free
                | SlotRole::Stage
                | SlotRole::TailStage
                | SlotRole::PromptWindow
                | SlotRole::Promoting
                | SlotRole::Filling
                | SlotRole::Absent
        );
        if overwrites_or_frees && old_role != new_role {
            assert!(
                !meta.has_readers(),
                "cannot transition slot {id:?} ({old_role:?} -> {new_role:?}) while read_leases are active"
            );
        }

        meta.generation += 1;
        let gen = meta.generation;
        meta.role = new_role;
        meta.leases = match new_role {
            SlotRole::Promoting | SlotRole::Filling | SlotRole::TailStage | SlotRole::Stage => {
                LeaseState::Exclusive { owner_generation: gen }
            }
            SlotRole::Free | SlotRole::Absent | SlotRole::Pending | SlotRole::PromptWindow => {
                LeaseState::Idle
            }
            SlotRole::Held { .. } | SlotRole::Releasing => {
                if meta.is_exclusive() {
                    LeaseState::Idle
                } else {
                    meta.leases
                }
            }
            SlotRole::Quarantined { .. } => LeaseState::Idle,
        };
        g.adjust_counts(old_role, new_role);
        gen
    }

    /// Complete a transfer on `id` with an explicit [`TransferOutcome`]:
    /// - `Unissued` -> returns slot immediately to `SlotRole::Free`.
    /// - `Completed(proof)` -> verifies `proof` satisfies `required_fence`
    ///   (same `(device_id, timeline_id, epoch)` + modular `value`), releases
    ///   exclusive writer lease, and transitions to `on_complete` (e.g.
    ///   zero-copy `TailStage -> Held { whole_home: false }` or `SlotRole::Free`).
    /// - `PartiallyIssued | Indeterminate` -> quarantines strictly the failed
    ///   generation under `self.owner_scope`.
    pub(crate) fn retire_transfer(
        &mut self,
        id: SlotId,
        expected_generation: u64,
        outcome: TransferOutcome,
        required_fence: Option<(FenceProof, u32)>,
        on_complete: SlotRole,
    ) -> SlotRole {
        let scope = self.owner_scope;
        let meta = self.groups[id.group].slots[id.slot];
        assert_eq!(
            meta.generation, expected_generation,
            "retire_transfer stale generation {expected_generation} != live {} on slot {id:?}",
            meta.generation
        );
        match outcome {
            TransferOutcome::Unissued => {
                self.transition(id, SlotRole::Free);
                SlotRole::Free
            }
            TransferOutcome::Completed(proof) => {
                if let Some((required, bit_width)) = required_fence {
                    if !proof.satisfies(&required, bit_width) {
                        let q = SlotRole::Quarantined {
                            failed_generation: expected_generation,
                            owner_scope: scope,
                        };
                        self.transition(id, q);
                        return q;
                    }
                }
                self.transition(id, on_complete);
                on_complete
            }
            TransferOutcome::PartiallyIssued | TransferOutcome::Indeterminate => {
                let q = SlotRole::Quarantined {
                    failed_generation: expected_generation,
                    owner_scope: scope,
                };
                self.transition(id, q);
                q
            }
        }
    }

    /// Owner-scoped quarantine teardown: clears quarantined slots belonging
    /// strictly to `owner_scope` (returning them to `Absent` once the owning
    /// device/domain tears down). Never touches slots owned by any other scope.
    pub(crate) fn purge_quarantined_for_owner(&mut self, owner_scope: u64) -> usize {
        let mut purged = 0usize;
        for g in &mut self.groups {
            let mut group_purged = 0usize;
            for meta in &mut g.slots {
                if matches!(
                    meta.role,
                    SlotRole::Quarantined { owner_scope: s, .. } if s == owner_scope
                ) {
                    meta.role = SlotRole::Absent;
                    meta.leases = LeaseState::Idle;
                    meta.generation += 1;
                    group_purged += 1;
                }
            }
            g.quarantined_count -= group_purged;
            g.present_count -= group_purged;
            purged += group_purged;
        }
        purged
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_extent(granule_bytes: u64) -> ExtentClass {
        ExtentClass {
            tier: BankTier::Bank,
            alignment: 256,
            granule_bytes,
            addressable_limit: 64,
        }
    }

    #[test]
    fn extent_compatibility_and_zero_copy_role_transitions() {
        let e0 = test_extent(4 << 20);
        let e1 = test_extent(4 << 20);
        let e2 = test_extent(8 << 20);
        let mut pool = BankPool::new(
            &[8, 8, 4],
            &[e0, e1, e2],
            &[
                ProgressReserve { min_working_set: 2, writeback_escape: 1 },
                ProgressReserve { min_working_set: 2, writeback_escape: 1 },
                ProgressReserve { min_working_set: 1, writeback_escape: 0 },
            ],
            1,
        );
        assert!(pool.compatible_groups(0, 1));
        assert!(!pool.compatible_groups(0, 2));

        // Zero-copy Free -> TailStage -> Held -> PromptWindow -> Free with monotonic generation.
        let s0 = SlotId { group: 0, slot: 0 };
        let g1 = pool.transition(s0, SlotRole::TailStage);
        assert!(pool.meta(s0).is_exclusive());
        assert_eq!(pool.tail_stage_count(0), 1);

        let fence = FenceProof { device_id: 0, timeline_id: 1, epoch: 1, value: 42 };
        let final_role = pool.retire_transfer(
            s0,
            g1,
            TransferOutcome::Completed(fence),
            Some((fence, 32)),
            SlotRole::Held { whole_home: false },
        );
        assert_eq!(final_role, SlotRole::Held { whole_home: false });
        assert!(!pool.meta(s0).is_exclusive());
        assert_eq!(pool.tail_stage_count(0), 0);
        let g2 = pool.generation(s0);
        assert!(g2 > g1);

        // Acquire & release a read lease before transitioning Held -> PromptWindow -> Free.
        pool.acquire_read_lease(s0, g2);
        assert!(pool.meta(s0).has_readers());
        pool.release_read_lease(s0, Some(fence));
        assert!(!pool.meta(s0).has_readers());

        let g3 = pool.transition(s0, SlotRole::PromptWindow);
        assert!(g3 > g2);
        let g4 = pool.transition(s0, SlotRole::Free);
        assert!(g4 > g3);
        assert_eq!(pool.free_count(0), 8);
    }

    #[test]
    fn fence_proof_modular_32bit_wrap_and_epoch_rejection() {
        // 32-bit CUDA low-word wrap around u32::MAX -> 0.
        assert!(FenceProof::reached_modular(0, u32::MAX as u64, 32));
        assert!(FenceProof::reached_modular(5, u32::MAX as u64 - 2, 32));
        assert!(!FenceProof::reached_modular(u32::MAX as u64 - 2, 5, 32));

        let req = FenceProof { device_id: 0, timeline_id: 7, epoch: 3, value: u32::MAX as u64 };
        let ok = FenceProof { device_id: 0, timeline_id: 7, epoch: 3, value: 2 };
        let wrong_epoch = FenceProof { device_id: 0, timeline_id: 7, epoch: 4, value: 2 };
        let wrong_timeline = FenceProof { device_id: 0, timeline_id: 8, epoch: 3, value: 2 };
        assert!(ok.satisfies(&req, 32));
        // Epoch bump detects stale actions and NEVER substitutes for a GPU reader fence.
        assert!(!wrong_epoch.satisfies(&req, 32));
        assert!(!wrong_timeline.satisfies(&req, 32));
    }

    #[test]
    fn retirement_outcomes_and_owner_scoped_quarantine() {
        let mut pool = BankPool::new(
            &[4],
            &[test_extent(4 << 20)],
            &[ProgressReserve { min_working_set: 1, writeback_escape: 1 }],
            77,
        );
        // Unissued -> immediately Free.
        let s0 = SlotId { group: 0, slot: 0 };
        let g0 = pool.transition(s0, SlotRole::TailStage);
        assert_eq!(
            pool.retire_transfer(s0, g0, TransferOutcome::Unissued, None, SlotRole::Free),
            SlotRole::Free
        );
        assert_eq!(pool.quarantined_count(0), 0);

        // PartiallyIssued -> Quarantined strictly for failed generation under owner_scope 77.
        let s1 = SlotId { group: 0, slot: 1 };
        let g1 = pool.transition(s1, SlotRole::TailStage);
        assert_eq!(
            pool.retire_transfer(s1, g1, TransferOutcome::PartiallyIssued, None, SlotRole::Free),
            SlotRole::Quarantined { failed_generation: g1, owner_scope: 77 }
        );
        // Indeterminate -> Quarantined.
        let s2 = SlotId { group: 0, slot: 2 };
        let g2 = pool.transition(s2, SlotRole::Stage);
        assert_eq!(
            pool.retire_transfer(s2, g2, TransferOutcome::Indeterminate, None, SlotRole::Free),
            SlotRole::Quarantined { failed_generation: g2, owner_scope: 77 }
        );
        assert_eq!(pool.quarantined_count(0), 2);
        // Purging a different owner scope touches nothing.
        assert_eq!(pool.purge_quarantined_for_owner(99), 0);
        assert_eq!(pool.quarantined_count(0), 2);
        // Purging owner_scope 77 reclaims both quarantined slots to Absent.
        assert_eq!(pool.purge_quarantined_for_owner(77), 2);
        assert_eq!(pool.quarantined_count(0), 0);
        assert_eq!(pool.meta(s1).role, SlotRole::Absent);
        assert_eq!(pool.meta(s2).role, SlotRole::Absent);
    }

    #[test]
    fn speculative_headroom_preserves_min_working_set_and_writeback_escape() {
        // 6 total slots, reserve = 3 (min_working_set=2 + writeback_escape=1) -> headroom = 3.
        let mut pool = BankPool::new(
            &[6],
            &[test_extent(4 << 20)],
            &[ProgressReserve { min_working_set: 2, writeback_escape: 1 }],
            1,
        );
        assert_eq!(pool.speculative_headroom(0), 3);
        pool.transition(SlotId { group: 0, slot: 0 }, SlotRole::Stage);
        pool.transition(SlotId { group: 0, slot: 1 }, SlotRole::Stage);
        pool.transition(SlotId { group: 0, slot: 2 }, SlotRole::Stage);
        assert_eq!(pool.speculative_headroom(0), 0, "must preserve min_working_set + writeback_escape");
    }

    #[test]
    #[should_panic(expected = "POLICY_WHOLE home slot")]
    fn policy_whole_home_cannot_move_while_direct_consumers_active() {
        let mut pool = BankPool::with_uniform_counts(&[4], 1);
        let s0 = SlotId { group: 0, slot: 0 };
        pool.transition(s0, SlotRole::Held { whole_home: true });
        pool.set_whole_direct_consumers_active(true);
        pool.transition(s0, SlotRole::PromptWindow);
    }

    #[test]
    #[should_panic(expected = "while read_leases are active")]
    fn source_held_through_last_read_lease() {
        let mut pool = BankPool::with_uniform_counts(&[4], 1);
        let s0 = SlotId { group: 0, slot: 0 };
        let g = pool.transition(s0, SlotRole::Held { whole_home: false });
        pool.acquire_read_lease(s0, g);
        pool.transition(s0, SlotRole::TailStage);
    }
}
