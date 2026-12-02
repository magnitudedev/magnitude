//! Multi-GPU peer Tier-0 `ExpertBank` (`P >= 1`).
//!
//! Generalizes Tier-0 VRAM residency to `P >= 1` peer GPU stores (`Vec<Tier0Store>`):
//! - **Disjoint unique residency** pools VRAM across all `P` GPUs (`Σ K_{0,g}`),
//!   slashing host/SSD misses `U_i` to match `Reuse::shadows` at combined capacity.
//! - **Slack-funded hot-expert shadow overlap** maintains a concrete per-rank
//!   bitmask `resident_ranks: u64` per expert, funded strictly via
//!   [`SpareVramOrder`] (`SpareVramKind::HotExpertOverlap`) **only** when
//!   `P > 1` and the workload is GPU-bound, and evicted **first** under KV or
//!   unique-expert pressure cleanly down to `0%` before any unique expert is
//!   touched.
//! - **`P = 1` zero-overhead fast path**: single `Tier0Store`, zero shadow
//!   entries, empty `SpareVramOrder`, and `resident_ranks` in `{0, 1}`.

use magnitude_cost_model::{SpareVramEntry, SpareVramKind, SpareVramOrder};
use std::collections::HashMap;

/// Maximum number of peer GPU ranks supported by the concrete `u64`
/// `resident_ranks` residency bitmask.
pub const MAX_MESH_RANKS: usize = 64;

/// Unique identifier for one routed expert within a streamed model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

impl ExpertKey {
    #[inline]
    pub const fn new(layer: u32, expert: u32) -> Self {
        Self { layer, expert }
    }
}

/// Physical Tier-0 slot holding an expert on a specific peer GPU rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tier0Location {
    pub rank: u8,
    pub slot: u32,
}

/// Ownership role of a slot in a peer GPU's [`Tier0Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotKind {
    /// Primary unique copy of the expert (disjoint across all `P` GPUs).
    Unique,
    /// Slack-funded shadow copy replicated onto a peer GPU to cut routing
    /// imbalance; always evicted before any [`SlotKind::Unique`] slot.
    Shadow,
}

/// One occupied slot inside a peer GPU's [`Tier0Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotEntry {
    pub key: ExpertKey,
    pub kind: SlotKind,
    /// Monotonic transport lease generation (`TransferId`) for transport-owned
    /// landings (`0` for pooled logical placements).
    pub lease_generation: u64,
}

/// Outcome of recording a transport-owned physical VRAM landing into
/// [`MeshExpertBank`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportLandingOutcome {
    /// Recorded `key` at the exact transport-owned `(rank, group, slot)` with
    /// `lease_generation`.
    Recorded {
        location: Tier0Location,
        group: u32,
        lease_generation: u64,
    },
    /// Rejected because `(rank, group, slot)` (or `key` on `rank`) already has
    /// a newer or equal `lease_generation` (`current_generation >= lease_generation`).
    StaleRejected { current_generation: u64 },
}

/// Per-GPU Tier-0 VRAM slot store (`K_{0,g}` unique slots + optional
/// slack-funded shadow overlap slots), keyed physically by `(group, slot)`.
#[derive(Clone, Debug)]
pub struct Tier0Store {
    rank: u8,
    unique_capacity: usize,
    overlap_capacity: usize,
    slot_bytes: u64,
    /// Single physical slot authority keyed by `(group, slot)`.
    slots: HashMap<(u32, u32), SlotEntry>,
    /// High-water transport `lease_generation` accepted per `(group, slot)`,
    /// preventing delayed/stale completions from overwriting newer ownership.
    slot_generations: HashMap<(u32, u32), u64>,
    /// Rank-wide authoritative reconciliation watermark: any ordinary landing
    /// with `lease_generation <= reconcile_watermark` is stale even for slots
    /// that were vacant both before and after reconciliation.
    reconcile_watermark: u64,
    /// Free logical slots in group `0` for pooled allocation (`insert_unique` / `insert_shadow`).
    free_slots: Vec<u32>,
    /// Next fresh group-0 slot index when shadow overlap grows beyond `unique_capacity`.
    next_group0_slot: u32,
    /// Reverse index `ExpertKey -> (group, slot)`.
    index: HashMap<ExpertKey, (u32, u32)>,
    unique_used: usize,
    overlap_used: usize,
}

impl Tier0Store {
    /// Construct an empty Tier-0 store on `rank` with `unique_capacity`
    /// primary slots of `slot_bytes` bytes each and zero overlap slots.
    pub fn new(rank: u8, unique_capacity: usize, slot_bytes: u64) -> Self {
        assert!(
            (rank as usize) < MAX_MESH_RANKS,
            "invariant violated: rank {rank} exceeds MAX_MESH_RANKS ({MAX_MESH_RANKS})"
        );
        assert!(slot_bytes > 0, "invariant violated: Tier0Store slot_bytes must be > 0");
        let free_slots = (0..unique_capacity as u32).rev().collect();
        Self {
            rank,
            unique_capacity,
            overlap_capacity: 0,
            slot_bytes,
            slots: HashMap::with_capacity(unique_capacity),
            slot_generations: HashMap::with_capacity(unique_capacity),
            reconcile_watermark: 0,
            free_slots,
            next_group0_slot: u32::try_from(unique_capacity).expect("slot capacity fits u32"),
            index: HashMap::with_capacity(unique_capacity),
            unique_used: 0,
            overlap_used: 0,
        }
    }

    #[inline]
    pub fn rank(&self) -> u8 {
        self.rank
    }

    #[inline]
    pub fn unique_capacity(&self) -> usize {
        self.unique_capacity
    }

    #[inline]
    pub fn overlap_capacity(&self) -> usize {
        self.overlap_capacity
    }

    #[inline]
    pub fn total_capacity(&self) -> usize {
        self.unique_capacity + self.overlap_capacity
    }

    #[inline]
    pub fn unique_used(&self) -> usize {
        self.unique_used
    }

    #[inline]
    pub fn overlap_used(&self) -> usize {
        self.overlap_used
    }

    #[inline]
    pub fn unique_free(&self) -> usize {
        self.unique_capacity.saturating_sub(self.unique_used)
    }

    #[inline]
    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    #[inline]
    pub fn slot_of(&self, key: ExpertKey) -> Option<(u32, SlotKind)> {
        let &phys = self.index.get(&key)?;
        let entry = self
            .slots
            .get(&phys)
            .expect("invariant violated: indexed slot is empty");
        debug_assert_eq!(entry.key, key);
        Some((phys.1, entry.kind))
    }

    /// Full physical `(group, slot, lease_generation, kind)` identity for `key`
    /// on this rank, if resident.
    #[inline]
    pub fn physical_slot_of(&self, key: ExpertKey) -> Option<(u32, u32, u64, SlotKind)> {
        let &(group, slot) = self.index.get(&key)?;
        let entry = self
            .slots
            .get(&(group, slot))
            .expect("invariant violated: indexed slot is empty");
        debug_assert_eq!(entry.key, key);
        Some((group, slot, entry.lease_generation, entry.kind))
    }

    /// Iterate over all unique experts currently held in this store.
    pub fn unique_entries(&self) -> impl Iterator<Item = (u32, ExpertKey)> + '_ {
        self.slots.iter().filter_map(|(&(_, slot), entry)| {
            (entry.kind == SlotKind::Unique).then_some((slot, entry.key))
        })
    }

    /// Insert a unique expert into a free unique slot (group 0 pooled).
    fn insert_unique(&mut self, key: ExpertKey) -> u32 {
        assert!(
            self.unique_used < self.unique_capacity,
            "invariant violated: rank {} unique store full ({}/{})",
            self.rank,
            self.unique_used,
            self.unique_capacity
        );
        assert!(
            !self.index.contains_key(&key),
            "invariant violated: expert {key:?} already present on rank {}",
            self.rank
        );
        let slot = self
            .free_slots
            .pop()
            .expect("invariant violated: no free slot for unique insert");
        self.slots.insert(
            (0, slot),
            SlotEntry {
                key,
                kind: SlotKind::Unique,
                lease_generation: 0,
            },
        );
        self.index.insert(key, (0, slot));
        self.unique_used += 1;
        slot
    }

    /// Grow overlap capacity by 1 and insert a shadow copy of `key` (group 0 pooled).
    fn insert_shadow(&mut self, key: ExpertKey) -> u32 {
        assert!(
            !self.index.contains_key(&key),
            "invariant violated: expert {key:?} already present on rank {}",
            self.rank
        );
        self.overlap_capacity += 1;
        let slot = if let Some(free) = self.free_slots.pop() {
            free
        } else {
            let next = self.next_group0_slot;
            self.next_group0_slot = self
                .next_group0_slot
                .checked_add(1)
                .expect("slot index fits u32");
            next
        };
        self.slots.insert(
            (0, slot),
            SlotEntry {
                key,
                kind: SlotKind::Shadow,
                lease_generation: 0,
            },
        );
        self.index.insert(key, (0, slot));
        self.overlap_used += 1;
        slot
    }

    /// Remove `key` from this store, returning its freed slot and kind.
    fn remove(&mut self, key: ExpertKey) -> Option<(u32, SlotKind)> {
        let (group, slot) = self.index.remove(&key)?;
        let entry = self
            .slots
            .remove(&(group, slot))
            .expect("invariant violated: indexed slot was empty on remove");
        debug_assert_eq!(entry.key, key);
        match entry.kind {
            SlotKind::Unique => {
                self.unique_used -= 1;
            }
            SlotKind::Shadow => {
                self.overlap_used -= 1;
                self.overlap_capacity -= 1;
            }
        }
        if group == 0 {
            self.free_slots.push(slot);
        }
        Some((slot, entry.kind))
    }

    /// Vacate physical `(group, slot)` at a quiescent reconcile boundary and
    /// advance its high-water generation to `reconcile_generation` so delayed
    /// pre-reconcile completions for this slot are rejected.
    fn vacate_transport_slot(
        &mut self,
        group: u32,
        slot: u32,
        reconcile_generation: u64,
    ) -> Option<(ExpertKey, SlotKind)> {
        let prev_gen = self.slot_generations.get(&(group, slot)).copied().unwrap_or(0);
        self.slot_generations
            .insert((group, slot), prev_gen.max(reconcile_generation));
        let entry = self.slots.remove(&(group, slot))?;
        self.index.remove(&entry.key);
        match entry.kind {
            SlotKind::Unique => {
                self.unique_used -= 1;
            }
            SlotKind::Shadow => {
                self.overlap_used -= 1;
                self.overlap_capacity -= 1;
            }
        }
        if group == 0 {
            self.free_slots.push(slot);
        }
        Some((entry.key, entry.kind))
    }

    /// Record `key` at the exact transport-owned physical `(group, slot)` with
    /// monotonic `lease_generation` (`TransferId`), rejecting stale completions
    /// whose `lease_generation` is `<=` the current high-water generation for
    /// `(group, slot)` (or for `key` on this rank).
    fn place_at_transport_slot(
        &mut self,
        key: ExpertKey,
        group: u32,
        slot: u32,
        lease_generation: u64,
    ) -> Result<Option<(ExpertKey, SlotKind)>, u64> {
        let floor_gen = self
            .slot_generations
            .get(&(group, slot))
            .copied()
            .unwrap_or(0)
            .max(self.reconcile_watermark);
        if floor_gen > 0 && lease_generation <= floor_gen {
            return Err(floor_gen);
        }
        if self.slot_generations.contains_key(&(group, slot)) && lease_generation == 0 {
            return Err(0);
        }
        if let Some(&old_phys) = self.index.get(&key) {
            if let Some(old_entry) = self.slots.get(&old_phys) {
                if old_entry.lease_generation > lease_generation {
                    return Err(old_entry.lease_generation);
                }
            }
            let _ = self.remove(key);
        }
        let displaced = if let Some(prev) = self.slots.remove(&(group, slot)) {
            self.index.remove(&prev.key);
            match prev.kind {
                SlotKind::Unique => {
                    self.unique_used -= 1;
                }
                SlotKind::Shadow => {
                    self.overlap_used -= 1;
                    self.overlap_capacity -= 1;
                }
            }
            Some((prev.key, prev.kind))
        } else {
            if group == 0 {
                if let Some(pos) = self.free_slots.iter().position(|&s| s == slot) {
                    self.free_slots.swap_remove(pos);
                }
            }
            None
        };
        self.slot_generations.insert((group, slot), lease_generation);
        self.slots.insert(
            (group, slot),
            SlotEntry {
                key,
                kind: SlotKind::Unique,
                lease_generation,
            },
        );
        self.index.insert(key, (group, slot));
        self.unique_used += 1;
        if self.unique_used > self.unique_capacity {
            self.unique_capacity = self.unique_used;
        }
        Ok(displaced)
    }
}

/// Concrete per-expert Tier-0 residency state across `P >= 1` peer GPUs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertResidencyMask {
    /// Bit `g` is set iff peer GPU `g` currently holds this expert in Tier-0 VRAM.
    pub resident_ranks: u64,
    /// Primary (unique) owner rank, or `None` when not resident in Tier-0.
    pub primary_rank: Option<u8>,
}

impl ExpertResidencyMask {
    #[inline]
    pub const fn is_resident(self) -> bool {
        self.resident_ranks != 0
    }

    #[inline]
    pub const fn is_exclusive(self) -> bool {
        self.resident_ranks.count_ones() == 1
    }

    #[inline]
    pub const fn is_overlap(self) -> bool {
        self.resident_ranks.count_ones() > 1
    }

    #[inline]
    pub const fn rank_count(self) -> u32 {
        self.resident_ranks.count_ones()
    }

    #[inline]
    pub const fn has_rank(self, rank: usize) -> bool {
        rank < MAX_MESH_RANKS && ((self.resident_ranks >> rank) & 1) != 0
    }

    /// Bitmask of peer ranks holding slack-funded shadow copies of this expert.
    #[inline]
    pub const fn shadow_mask(self) -> u64 {
        match self.primary_rank {
            Some(primary) => self.resident_ranks & !(1u64 << primary),
            None => 0,
        }
    }
}

/// Result of admitting one routed expert into the pooled peer Tier-0 bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// Expert was already resident in Tier-0 on at least one peer GPU.
    Hit { resident_ranks: u64, primary_rank: u8 },
    /// Expert missed Tier-0 and was placed into a unique slot, optionally
    /// evicting the globally lowest-ranked unique victim across all `P` GPUs.
    MissPlaced { location: Tier0Location, evicted: Option<(ExpertKey, Tier0Location)> },
    /// Combined Tier-0 unique capacity is zero; expert remains on host/drive.
    MissBypassed,
}

/// One funded shadow overlap grant tracked in lockstep with [`SpareVramOrder`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShadowGrant {
    key: ExpertKey,
    shadow_rank: u8,
    slot_bytes: u64,
    seconds_saved: f64,
    value_per_byte: f64,
}

/// Multi-GPU peer Tier-0 expert bank (`P >= 1`).
///
/// Pools disjoint unique residency across `Vec<Tier0Store>` and layers
/// slack-funded hot-expert shadow overlap on top via [`SpareVramOrder`].
pub struct MeshExpertBank {
    stores: Vec<Tier0Store>,
    layers: usize,
    experts_per_layer: usize,
    slot_bytes: u64,
    /// Flat `[layer * experts_per_layer + expert]` residency masks for O(1) lookup.
    residency: Vec<ExpertResidencyMask>,
    /// Normalized service-rate weights per rank (`sum == 1.0`).
    device_weights: Vec<f64>,
    /// Active hot-expert shadow grants, kept sorted descending by `value_per_byte`
    /// in exact 1:1 correspondence with `spare_order`.
    shadow_grants: Vec<ShadowGrant>,
    /// Unified spare-VRAM marginal-value ranking owning all funded
    /// `SpareVramKind::HotExpertOverlap` debits.
    spare_order: SpareVramOrder,
    /// Bitmask of ranks whose Tier-0 snapshot was deferred (`Pending`) and has
    /// not yet settled: any rank with its bit set is excluded from Tier-0 hit
    /// lookups (`residency`, `resident_mask`, `location_on`, `physical_location_on`)
    /// until `reconcile_rank_tier0_snapshot` publishes a settled snapshot.
    resync_pending_mask: u64,
    unique_hits: u64,
    unique_misses: u64,
}

impl MeshExpertBank {
    /// Construct a peer Tier-0 expert bank across `per_rank_unique_slots.len()`
    /// GPUs (`1 <= P <= MAX_MESH_RANKS`).
    pub fn new(
        layers: usize,
        experts_per_layer: usize,
        slot_bytes: u64,
        per_rank_unique_slots: &[usize],
        device_weights: &[f64],
    ) -> Self {
        let num_ranks = per_rank_unique_slots.len();
        assert!(
            (1..=MAX_MESH_RANKS).contains(&num_ranks),
            "invariant violated: MeshExpertBank requires 1..={MAX_MESH_RANKS} ranks, got {num_ranks}"
        );
        assert_eq!(
            device_weights.len(),
            num_ranks,
            "invariant violated: device_weights length ({}) != num_ranks ({num_ranks})",
            device_weights.len()
        );
        assert!(layers > 0 && experts_per_layer > 0, "invariant violated: empty MoE geometry");
        assert!(slot_bytes > 0, "invariant violated: slot_bytes must be > 0");
        let weight_sum: f64 = device_weights.iter().copied().sum();
        assert!(
            weight_sum.is_finite()
                && weight_sum > 0.0
                && device_weights.iter().all(|&w| w.is_finite() && w > 0.0),
            "invariant violated: device_weights must be finite and positive: {device_weights:?}"
        );
        let normalized_weights: Vec<f64> = device_weights.iter().map(|&w| w / weight_sum).collect();
        let stores = per_rank_unique_slots
            .iter()
            .enumerate()
            .map(|(rank, &cap)| Tier0Store::new(rank as u8, cap, slot_bytes))
            .collect();
        let total_experts = layers
            .checked_mul(experts_per_layer)
            .expect("invariant violated: layers * experts_per_layer overflowed usize");
        Self {
            stores,
            layers,
            experts_per_layer,
            slot_bytes,
            residency: vec![ExpertResidencyMask::default(); total_experts],
            device_weights: normalized_weights,
            shadow_grants: Vec::new(),
            spare_order: SpareVramOrder::default(),
            resync_pending_mask: 0,
            unique_hits: 0,
            unique_misses: 0,
        }
    }

    /// Zero-overhead `P = 1` single-GPU constructor.
    pub fn single_device(
        layers: usize,
        experts_per_layer: usize,
        slot_bytes: u64,
        unique_slots: usize,
    ) -> Self {
        Self::new(layers, experts_per_layer, slot_bytes, &[unique_slots], &[1.0])
    }

    #[inline]
    pub fn num_ranks(&self) -> usize {
        self.stores.len()
    }

    #[inline]
    pub fn is_single_device(&self) -> bool {
        self.stores.len() == 1
    }

    #[inline]
    pub fn layers(&self) -> usize {
        self.layers
    }

    #[inline]
    pub fn experts_per_layer(&self) -> usize {
        self.experts_per_layer
    }

    #[inline]
    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    #[inline]
    pub fn stores(&self) -> &[Tier0Store] {
        &self.stores
    }

    #[inline]
    pub fn device_weights(&self) -> &[f64] {
        &self.device_weights
    }

    /// Combined Tier-0 unique capacity `Σ K_{0,g}` pooled across all `P` GPUs.
    #[inline]
    pub fn total_unique_capacity(&self) -> usize {
        self.stores.iter().map(Tier0Store::unique_capacity).sum()
    }

    /// Total unique experts currently resident across all `P` GPUs.
    #[inline]
    pub fn total_unique_used(&self) -> usize {
        self.stores.iter().map(Tier0Store::unique_used).sum()
    }

    /// Total slack-funded shadow overlap slots across all `P` GPUs (always 0 when `P == 1`).
    #[inline]
    pub fn total_overlap_slots(&self) -> usize {
        self.stores.iter().map(Tier0Store::overlap_used).sum()
    }

    /// Number of distinct resident experts that currently hold at least one shadow copy.
    pub fn overlap_expert_count(&self) -> usize {
        if self.is_single_device() {
            return 0;
        }
        self.residency.iter().filter(|entry| entry.is_overlap()).count()
    }

    /// Shadow overlap slots divided by combined unique Tier-0 capacity (`0.0` when `P == 1`).
    pub fn overlap_vram_fraction(&self) -> f64 {
        let cap = self.total_unique_capacity();
        if cap == 0 || self.is_single_device() {
            return 0.0;
        }
        self.total_overlap_slots() as f64 / cap as f64
    }

    #[inline]
    pub fn spare_order(&self) -> &SpareVramOrder {
        &self.spare_order
    }

    #[inline]
    pub fn unique_hits(&self) -> u64 {
        self.unique_hits
    }

    #[inline]
    pub fn unique_misses(&self) -> u64 {
        self.unique_misses
    }

    pub fn miss_rate(&self) -> f64 {
        let total = self.unique_hits + self.unique_misses;
        if total == 0 {
            0.0
        } else {
            self.unique_misses as f64 / total as f64
        }
    }

    pub fn reset_stats(&mut self) {
        self.unique_hits = 0;
        self.unique_misses = 0;
    }

    #[inline]
    fn flat_index(&self, key: ExpertKey) -> usize {
        let layer = key.layer as usize;
        let expert = key.expert as usize;
        assert!(
            layer < self.layers && expert < self.experts_per_layer,
            "invariant violated: expert {key:?} outside ({}, {})",
            self.layers,
            self.experts_per_layer
        );
        layer * self.experts_per_layer + expert
    }

    /// Concrete residency mask and primary rank for `key`, excluding any rank
    /// whose Tier-0 snapshot is currently pending settlement (`resync_pending_mask`).
    #[inline]
    pub fn residency(&self, key: ExpertKey) -> ExpertResidencyMask {
        let raw = self.residency[self.flat_index(key)];
        if self.resync_pending_mask == 0 {
            return raw;
        }
        let resident_ranks = raw.resident_ranks & !self.resync_pending_mask;
        let primary_rank = raw
            .primary_rank
            .filter(|&r| ((resident_ranks >> r) & 1) != 0)
            .or_else(|| (resident_ranks != 0).then(|| resident_ranks.trailing_zeros() as u8));
        ExpertResidencyMask {
            resident_ranks,
            primary_rank,
        }
    }

    /// Concrete per-rank residency bitmask for `key`, excluding pending-resync ranks.
    #[inline]
    pub fn resident_mask(&self, key: ExpertKey) -> u64 {
        self.residency[self.flat_index(key)].resident_ranks & !self.resync_pending_mask
    }

    /// Zero-copy read-only view of `layer`'s Tier-0 residency masks
    /// (`len == experts_per_layer`), automatically masking out any rank whose
    /// Tier-0 snapshot is currently pending settlement (`!resync_pending_mask`).
    #[inline]
    pub fn layer_residency(&self, layer: usize) -> LayerResidencyView<'_> {
        assert!(layer < self.layers, "invariant violated: layer {layer} >= {}", self.layers);
        let start = layer * self.experts_per_layer;
        LayerResidencyView {
            raw: &self.residency[start..start + self.experts_per_layer],
            valid_rank_mask: !self.resync_pending_mask,
        }
    }

    /// Slot ID holding `key` on `rank`, if resident there (unique or shadow)
    /// and `rank` is not pending Tier-0 resync.
    #[inline]
    pub fn location_on(&self, key: ExpertKey, rank: usize) -> Option<u32> {
        if self.is_rank_resync_pending(rank) {
            return None;
        }
        self.stores.get(rank)?.slot_of(key).map(|(slot, _)| slot)
    }

    /// Full physical `(group, slot, lease_generation)` identity holding `key`
    /// on `rank`, if resident there and `rank` is not pending Tier-0 resync.
    #[inline]
    pub fn physical_location_on(&self, key: ExpertKey, rank: usize) -> Option<(u32, u32, u64)> {
        if self.is_rank_resync_pending(rank) {
            return None;
        }
        self.stores
            .get(rank)?
            .physical_slot_of(key)
            .map(|(g, s, gen, _)| (g, s, gen))
    }

    /// Mark `rank` as pending Tier-0 resync without advancing its
    /// `reconcile_watermark`: stale Tier-0 occupancy on `rank` is excluded from
    /// lookups until a settled snapshot reconciles it.
    pub fn mark_rank_resync_pending(&mut self, rank: usize) {
        assert!(
            rank < self.stores.len(),
            "invariant violated: rank {rank} >= {}",
            self.stores.len()
        );
        self.resync_pending_mask |= 1u64 << rank;
    }

    /// Whether `rank`'s Tier-0 snapshot is currently pending settlement.
    #[inline]
    pub fn is_rank_resync_pending(&self, rank: usize) -> bool {
        rank < MAX_MESH_RANKS && ((self.resync_pending_mask >> rank) & 1) != 0
    }

    /// Whether any rank has a pending Tier-0 resync that must be retried before
    /// the next decode route.
    #[inline]
    pub fn has_pending_resync(&self) -> bool {
        self.resync_pending_mask != 0
    }

    /// Explicitly place a unique expert on `rank` (must not already be resident
    /// and `rank` must have a free unique slot).
    pub fn place_unique_on(&mut self, key: ExpertKey, rank: usize) -> Tier0Location {
        let idx = self.flat_index(key);
        assert!(
            !self.residency[idx].is_resident(),
            "invariant violated: expert {key:?} is already resident with mask {:#x}",
            self.residency[idx].resident_ranks
        );
        let slot = self.stores[rank].insert_unique(key);
        self.residency[idx] = ExpertResidencyMask {
            resident_ranks: 1u64 << rank,
            primary_rank: Some(rank as u8),
        };
        Tier0Location { rank: rank as u8, slot }
    }

    /// Record a genuine physical VRAM Tier-0 landing owned by `ExpertTransport`
    /// at the exact `(rank, group, slot, lease_generation)` where `key` landed.
    ///
    /// - Keys physical mirror slots by `(group, slot)` per rank so same-number
    ///   slots in distinct groups never displace each other.
    /// - Validates `lease_generation` (`TransferId`) so stale/delayed
    ///   completions arriving after slot reuse are rejected without
    ///   overwriting newer ownership.
    pub fn record_transport_landing(
        &mut self,
        key: ExpertKey,
        rank: usize,
        group: u32,
        slot: u32,
        lease_generation: u64,
    ) -> TransportLandingOutcome {
        assert!(
            rank < self.stores.len(),
            "invariant violated: rank {rank} >= {}",
            self.stores.len()
        );
        let key_idx = self.flat_index(key);
        let displaced = match self.stores[rank].place_at_transport_slot(
            key,
            group,
            slot,
            lease_generation,
        ) {
            Ok(d) => d,
            Err(current_generation) => {
                return TransportLandingOutcome::StaleRejected { current_generation };
            }
        };
        if let Some((victim_key, victim_kind)) = displaced {
            let victim_idx = self.flat_index(victim_key);
            let mask = &mut self.residency[victim_idx];
            mask.resident_ranks &= !(1u64 << rank);
            if mask.primary_rank == Some(rank as u8) {
                mask.primary_rank = if mask.resident_ranks == 0 {
                    None
                } else {
                    Some(mask.resident_ranks.trailing_zeros() as u8)
                };
            }
            if victim_kind == SlotKind::Shadow {
                let before = self.shadow_grants.len();
                self.shadow_grants
                    .retain(|g| !(g.key == victim_key && g.shadow_rank as usize == rank));
                if self.shadow_grants.len() != before {
                    self.rebuild_spare_order();
                }
            }
        }
        let mask = &mut self.residency[key_idx];
        mask.resident_ranks |= 1u64 << rank;
        if mask.primary_rank.is_none() {
            mask.primary_rank = Some(rank as u8);
        }
        TransportLandingOutcome::Recorded {
            location: Tier0Location {
                rank: rank as u8,
                slot,
            },
            group,
            lease_generation,
        }
    }

    /// Reconcile `rank`'s physical Tier-0 residency with an authoritative
    /// quiescent snapshot `[(group, physical_stack, expert, slot_id)]` at a
    /// strictly monotonic `reconcile_generation` drawn from `ExpertTransport`'s
    /// `TransferId` sequence:
    /// - Replaces any occupied slot whose occupant changed (`A -> B`).
    /// - Evicts any previously resident slot absent from `snapshot` (`A -> vacant`)
    ///   and stamps its high-water generation to `reconcile_generation` so
    ///   delayed pre-reconcile completions are rejected.
    /// Current quiescent reconciliation watermark for `rank`.
    pub fn reconcile_watermark(&self, rank: usize) -> u64 {
        self.stores[rank].reconcile_watermark
    }

    pub fn reconcile_rank_tier0_snapshot(
        &mut self,
        rank: usize,
        snapshot: &[(u32, u32, u32, u32)],
        reconcile_generation: u64,
    ) {
        assert!(
            rank < self.stores.len(),
            "invariant violated: rank {rank} >= {}",
            self.stores.len()
        );
        assert!(
            reconcile_generation > self.stores[rank].reconcile_watermark,
            "invariant violated: reconcile_generation {reconcile_generation} <= rank {rank} reconcile_watermark {}",
            self.stores[rank].reconcile_watermark
        );
        let live_slots: std::collections::HashSet<(u32, u32)> =
            snapshot.iter().map(|&(g, _, _, s)| (g, s)).collect();
        let vacant: Vec<(u32, u32)> = self.stores[rank]
            .slots
            .keys()
            .copied()
            .filter(|gs| !live_slots.contains(gs))
            .collect();
        for (group, slot) in vacant {
            if let Some((victim_key, victim_kind)) =
                self.stores[rank].vacate_transport_slot(group, slot, reconcile_generation)
            {
                let victim_idx = self.flat_index(victim_key);
                let mask = &mut self.residency[victim_idx];
                mask.resident_ranks &= !(1u64 << rank);
                if mask.primary_rank == Some(rank as u8) {
                    mask.primary_rank = if mask.resident_ranks == 0 {
                        None
                    } else {
                        Some(mask.resident_ranks.trailing_zeros() as u8)
                    };
                }
                if victim_kind == SlotKind::Shadow {
                    let before = self.shadow_grants.len();
                    self.shadow_grants
                        .retain(|g| !(g.key == victim_key && g.shadow_rank as usize == rank));
                    if self.shadow_grants.len() != before {
                        self.rebuild_spare_order();
                    }
                }
            }
        }
        for &(group, physical_stack, expert, slot) in snapshot {
            let outcome = self.record_transport_landing(
                ExpertKey::new(physical_stack, expert),
                rank,
                group,
                slot,
                reconcile_generation,
            );
            debug_assert!(
                matches!(outcome, TransportLandingOutcome::Recorded { .. }),
                "quiescent reconcile_generation {reconcile_generation} must strictly dominate prior slot generations"
            );
        }
        let store = &mut self.stores[rank];
        store.reconcile_watermark = store.reconcile_watermark.max(reconcile_generation);
        self.resync_pending_mask &= !(1u64 << rank);
    }

    /// Access `key` under pooled disjoint unique residency across all `P` GPUs.
    ///
    /// - If `key` is resident on any peer GPU, records a hit and returns
    ///   [`AdmitOutcome::Hit`].
    /// - Otherwise records a miss, places `key` into a free unique slot (filling
    ///   ranks proportionally to `unique_capacity` / `device_weights`), or evicts
    ///   the globally lowest-scored unique expert across all `P` GPUs (removing
    ///   any of its shadow copies first to preserve the no-orphan-shadow
    ///   invariant).
    pub fn admit_unique_pooled(
        &mut self,
        key: ExpertKey,
        score: impl Fn(ExpertKey) -> f64,
    ) -> AdmitOutcome {
        let idx = self.flat_index(key);
        let current = self.residency[idx];
        if current.is_resident() {
            self.unique_hits += 1;
            return AdmitOutcome::Hit {
                resident_ranks: current.resident_ranks,
                primary_rank: current.primary_rank.expect("resident expert has primary rank"),
            };
        }
        self.unique_misses += 1;
        if self.total_unique_capacity() == 0 {
            return AdmitOutcome::MissBypassed;
        }

        // Fast path: pick a rank with a free unique slot, balancing load
        // proportionally to device weights (e.g. 34/66 on 3090+5090).
        if let Some(rank) = self.pick_free_unique_rank() {
            let location = self.place_unique_on(key, rank);
            return AdmitOutcome::MissPlaced { location, evicted: None };
        }

        // Pooled eviction across all P peer GPUs: evict globally lowest-scored
        // unique expert (exact match to Reuse::shadows at capacity Σ K_{0,g}).
        let mut victim: Option<(f64, ExpertKey, usize)> = None;
        for (rank, store) in self.stores.iter().enumerate() {
            for (_, candidate) in store.unique_entries() {
                let cand_score = score(candidate);
                assert!(
                    cand_score.is_finite(),
                    "invariant violated: non-finite eviction score for {candidate:?}"
                );
                let replace = match victim {
                    None => true,
                    Some((best_score, best_key, _)) => {
                        cand_score < best_score
                            || (cand_score == best_score && candidate < best_key)
                    }
                };
                if replace {
                    victim = Some((cand_score, candidate, rank));
                }
            }
        }
        let (_, victim_key, victim_rank) =
            victim.expect("invariant violated: full bank must hold at least one unique expert");

        // Remove any shadow copies of the evicted victim first (no orphan shadows).
        self.remove_shadows_of(victim_key);
        let (victim_slot, victim_kind) = self.stores[victim_rank]
            .remove(victim_key)
            .expect("invariant violated: victim missing from its store");
        debug_assert_eq!(victim_kind, SlotKind::Unique);
        let victim_idx = self.flat_index(victim_key);
        self.residency[victim_idx] = ExpertResidencyMask::default();

        let location = self.place_unique_on(key, victim_rank);
        AdmitOutcome::MissPlaced {
            location,
            evicted: Some((victim_key, Tier0Location { rank: victim_rank as u8, slot: victim_slot })),
        }
    }

    /// Fund slack-funded hot-expert shadow overlap across peer GPUs via
    /// [`SpareVramOrder`].
    ///
    /// Strictly gated on `P > 1` AND `gpu_bound`: when `P == 1` or the workload
    /// is path-bound (host/SSD-bound), returns `0` immediately without debiting
    /// any spare VRAM.
    ///
    /// `hot_candidates` lists `(key, seconds_saved)` pairs for hot resident
    /// experts; returns the number of new shadow slots installed.
    pub fn fund_hot_overlap(
        &mut self,
        gpu_bound: bool,
        remaining_spare_bytes: &mut [u64],
        hot_candidates: &[(ExpertKey, f64)],
    ) -> usize {
        assert_eq!(
            remaining_spare_bytes.len(),
            self.stores.len(),
            "invariant violated: remaining_spare_bytes length mismatch"
        );
        if self.is_single_device() || !gpu_bound || hot_candidates.is_empty() {
            return 0;
        }

        let mut ranked: Vec<(ExpertKey, f64)> = hot_candidates
            .iter()
            .copied()
            .filter(|&(key, saved)| {
                saved.is_finite() && saved > 0.0 && self.residency(key).is_resident()
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let num_ranks = self.stores.len();
        let mut installed = 0usize;
        for (key, total_seconds_saved) in ranked {
            let mask = self.residency(key);
            let missing_peers: Vec<usize> = (0..num_ranks)
                .filter(|&r| !mask.has_rank(r) && remaining_spare_bytes[r] >= self.slot_bytes)
                .collect();
            if missing_peers.is_empty() {
                continue;
            }
            let per_peer_saved = total_seconds_saved / missing_peers.len() as f64;
            for peer in missing_peers {
                remaining_spare_bytes[peer] -= self.slot_bytes;
                let _slot = self.stores[peer].insert_shadow(key);
                let idx = self.flat_index(key);
                self.residency[idx].resident_ranks |= 1u64 << peer;
                self.shadow_grants.push(ShadowGrant {
                    key,
                    shadow_rank: peer as u8,
                    slot_bytes: self.slot_bytes,
                    seconds_saved: per_peer_saved,
                    value_per_byte: per_peer_saved / self.slot_bytes as f64,
                });
                installed += 1;
            }
        }

        if installed > 0 {
            self.rebuild_spare_order();
        }
        installed
    }

    /// Evict lowest-value hot-expert shadow overlap entries holding bytes on
    /// `rank` until at least `bytes_needed` bytes are reclaimed on `rank` (or
    /// all overlap on `rank` is evicted), restoring freed bytes into
    /// `remaining_spare_bytes`. Never touches unique experts.
    pub fn evict_overlap_on_rank(
        &mut self,
        rank: usize,
        bytes_needed: u64,
        remaining_spare_bytes: &mut [u64],
    ) -> u64 {
        assert!(rank < self.stores.len(), "invariant violated: rank {rank} out of bounds");
        assert_eq!(
            remaining_spare_bytes.len(),
            self.stores.len(),
            "invariant violated: remaining_spare_bytes length mismatch"
        );
        if self.is_single_device() || bytes_needed == 0 || self.shadow_grants.is_empty() {
            return 0;
        }
        let evicted = self
            .spare_order
            .evict_to_reclaim_on_rank(rank, bytes_needed, remaining_spare_bytes);
        if evicted.is_empty() {
            return 0;
        }
        // `shadow_grants` is sorted in the exact same order as `spare_order.entries()`,
        // so evicting `evicted.len()` matching entries from the tail removes the exact
        // shadow slots reclaimed by `SpareVramOrder`.
        let mut to_remove = evicted.len();
        let mut reclaimed = 0u64;
        for idx in (0..self.shadow_grants.len()).rev() {
            if to_remove == 0 {
                break;
            }
            if self.shadow_grants[idx].shadow_rank as usize == rank {
                let grant = self.shadow_grants.remove(idx);
                self.remove_shadow_slot(grant.key, grant.shadow_rank as usize);
                reclaimed = reclaimed.saturating_add(grant.slot_bytes);
                to_remove -= 1;
            }
        }
        debug_assert_eq!(to_remove, 0, "invariant violated: shadow_grants out of sync with SpareVramOrder");
        self.rebuild_spare_order();
        reclaimed
    }

    /// Evict lowest-value hot-expert shadow overlap entries globally across all
    /// ranks until at least `bytes_needed` total bytes are reclaimed (or all
    /// overlap is evicted), restoring freed bytes into `remaining_spare_bytes`.
    /// Never touches unique experts.
    pub fn evict_overlap_global(
        &mut self,
        bytes_needed: u64,
        remaining_spare_bytes: &mut [u64],
    ) -> u64 {
        assert_eq!(
            remaining_spare_bytes.len(),
            self.stores.len(),
            "invariant violated: remaining_spare_bytes length mismatch"
        );
        if self.is_single_device() || bytes_needed == 0 || self.shadow_grants.is_empty() {
            return 0;
        }
        let evicted = self
            .spare_order
            .evict_to_reclaim_with_balances(bytes_needed, remaining_spare_bytes);
        if evicted.is_empty() {
            return 0;
        }
        let mut reclaimed = 0u64;
        for _ in 0..evicted.len() {
            let grant = self
                .shadow_grants
                .pop()
                .expect("invariant violated: shadow_grants shorter than SpareVramOrder");
            self.remove_shadow_slot(grant.key, grant.shadow_rank as usize);
            reclaimed = reclaimed.saturating_add(grant.slot_bytes);
        }
        self.rebuild_spare_order();
        reclaimed
    }

    /// Evict all funded hot-expert shadow overlap cleanly down to `0%`,
    /// restoring every byte back into `remaining_spare_bytes`.
    pub fn evict_all_overlap(&mut self, remaining_spare_bytes: &mut [u64]) -> u64 {
        self.evict_overlap_global(u64::MAX, remaining_spare_bytes)
    }

    fn pick_free_unique_rank(&self) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for (rank, store) in self.stores.iter().enumerate() {
            if store.unique_free() == 0 {
                continue;
            }
            // Normalized fill pressure relative to device weight so unique
            // experts naturally settle near the target bandwidth/capacity ratio.
            let pressure = store.unique_used() as f64 / self.device_weights[rank];
            let replace = match best {
                None => true,
                Some((best_p, best_r)) => {
                    pressure < best_p || (pressure == best_p && rank < best_r)
                }
            };
            if replace {
                best = Some((pressure, rank));
            }
        }
        best.map(|(_, rank)| rank)
    }

    fn remove_shadow_slot(&mut self, key: ExpertKey, shadow_rank: usize) {
        let removed = self.stores[shadow_rank].remove(key);
        debug_assert!(
            matches!(removed, Some((_, SlotKind::Shadow))),
            "invariant violated: expected shadow slot for {key:?} on rank {shadow_rank}"
        );
        let idx = self.flat_index(key);
        self.residency[idx].resident_ranks &= !(1u64 << shadow_rank);
    }

    fn remove_shadows_of(&mut self, key: ExpertKey) {
        if self.shadow_grants.is_empty() {
            return;
        }
        let mut removed_any = false;
        let mut i = 0;
        while i < self.shadow_grants.len() {
            if self.shadow_grants[i].key == key {
                let grant = self.shadow_grants.remove(i);
                self.remove_shadow_slot(grant.key, grant.shadow_rank as usize);
                removed_any = true;
            } else {
                i += 1;
            }
        }
        if removed_any {
            self.rebuild_spare_order();
        }
    }

    fn rebuild_spare_order(&mut self) {
        self.shadow_grants.sort_by(|a, b| {
            b.value_per_byte
                .total_cmp(&a.value_per_byte)
                .then_with(|| a.slot_bytes.cmp(&b.slot_bytes))
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| a.shadow_rank.cmp(&b.shadow_rank))
        });
        let entries: Vec<SpareVramEntry> = self
            .shadow_grants
            .iter()
            .map(|grant| {
                SpareVramEntry::funded(
                    SpareVramKind::HotExpertOverlap,
                    vec![(grant.shadow_rank as usize, grant.slot_bytes)],
                    grant.seconds_saved,
                )
            })
            .collect();
        self.spare_order = SpareVramOrder::new(entries);
        #[cfg(debug_assertions)]
        for (rank, store) in self.stores.iter().enumerate() {
            debug_assert_eq!(
                self.spare_order.funded_bytes_on_rank(rank),
                store.overlap_used() as u64 * self.slot_bytes,
                "invariant violated: SpareVramOrder bytes mismatch Tier0Store overlap on rank {rank}"
            );
        }
    }
}

/// Zero-copy read-only view of one physical stack's Tier-0 residency masks,
/// automatically excluding any rank whose Tier-0 snapshot is pending
/// settlement (`!resync_pending_mask`).
///
/// Because [`MeshExpertBank::layer_residency`] returns this view instead of a
/// raw slice, both `balance_step_picks` and `MeshExpertBank::location_on`
/// observe the exact same effective residency by construction with zero copies
/// on decode.
#[derive(Clone, Copy, Debug)]
pub struct LayerResidencyView<'a> {
    raw: &'a [ExpertResidencyMask],
    valid_rank_mask: u64,
}

impl LayerResidencyView<'_> {
    #[inline]
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Effective per-rank residency bitmask for `expert`, excluding any rank
    /// currently pending Tier-0 resync.
    #[inline]
    pub fn resident_mask(&self, expert: usize) -> u64 {
        self.raw[expert].resident_ranks & self.valid_rank_mask
    }

    /// Whether `rank` is effectively resident for `expert` (and not pending
    /// Tier-0 resync).
    #[inline]
    pub fn has_rank(&self, expert: usize, rank: usize) -> bool {
        rank < MAX_MESH_RANKS && ((self.resident_mask(expert) >> rank) & 1) != 0
    }
}

/// Outcome of draining and snapshotting one rank's physical GPU Tier-0
/// residency outside the [`MeshExpertBank`] mutex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RankTier0Sync {
    /// This rank has no streamed expert bank.
    NoBank,
    /// Seed commits, `LinkMover` promotions, or `DemandLanding` slots are still
    /// pending settlement; defer snapshot publication and watermark together.
    Pending,
    /// Settled authoritative `Record::Held` snapshot (including empty) paired
    /// with a strictly monotonic `TransferId` generation reserved outside the
    /// `MeshExpertBank` lock.
    Settled {
        snapshot: Vec<(u32, u32, u32, u32)>,
        generation: u64,
    },
}

/// Lock-inversion-free two-phase Tier-0 reconciliation for [`MeshExpertBank`]:
///
/// 1. Calls `collect_rank(r)` for every rank **WITHOUT holding `mesh_bank`'s
///    mutex**, so `DecodeReactor::drain()` -> `commit_mesh_completion()` can
///    freely acquire `mesh_bank` without self-deadlock. Any `Err` propagates
///    immediately without advancing any watermark.
/// 2. Acquires `mesh_bank` ONLY for pure in-memory reconciliation:
///    - `Settled { snapshot, generation }` reconciles (even when `snapshot` is
///      empty), advances `reconcile_watermark`, and clears `resync_pending`.
///    - `Pending` marks `resync_pending` without advancing `reconcile_watermark`
///      so stale Tier-0 occupancy is never served while settlement is pending.
pub(crate) fn sync_mesh_bank_tier0_with<F>(
    mesh_bank: &std::sync::Mutex<MeshExpertBank>,
    num_ranks: usize,
    mut collect_rank: F,
) -> Result<(), String>
where
    F: FnMut(usize) -> Result<RankTier0Sync, String>,
{
    let mut collected = Vec::with_capacity(num_ranks);
    for r_idx in 0..num_ranks {
        collected.push(collect_rank(r_idx)?);
    }
    let mut guard = mesh_bank.lock().expect("MeshExpertBank lock poisoned");
    for (r_idx, outcome) in collected.into_iter().enumerate() {
        match outcome {
            RankTier0Sync::NoBank => {}
            RankTier0Sync::Pending => {
                guard.mark_rank_resync_pending(r_idx);
            }
            RankTier0Sync::Settled {
                snapshot,
                generation,
            } => {
                guard.reconcile_rank_tier0_snapshot(r_idx, &snapshot, generation);
            }
        }
    }
    Ok(())
}
