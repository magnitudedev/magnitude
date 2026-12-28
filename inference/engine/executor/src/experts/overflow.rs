//! Pageable (unpinned) host RAM overflow cache for a discrete GPU's expert
//! host tier (`Placer::Tier`).
//!
//! On platforms whose discrete GPU driver caps host-mapped/pinned memory well
//! below physical RAM (Windows WDDM CUDA `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`
//! capped at 50% of RAM, or Vulkan GTT capped at 50% of RAM), the pinned
//! `HostTier` stops growing even while the `HostRam` ledger still has several
//! gigabytes of unused headroom — causing ongoing SSD reads while host RAM sits
//! underutilized (#460, #377).
//!
//! `HostOverflow` uses that remaining `HostRam` headroom as plain pageable
//! `Box<[u8]>` storage (zero `cuMemHostRegister`, zero WDDM `SharedSystemMemory`
//! / Vulkan GTT footprint), holding already-converted resident expert bytes in
//! the exact `TierTensor` layout:
//! - **Eviction capture:** when `HostTier` evicts a cold `Host::Kept` record
//!   (`Residency::refill_tier`), its converted bytes are copied into
//!   `HostOverflow` (~35 µs) instead of being discarded to SSD.
//! - **Zero-SSD restore:** on a demand miss (`decode.rs`) or read-ahead miss
//!   (`prefetch.rs`), the lock-free presence bitset skips posting an NVMe disk
//!   read and restores the already-converted bytes directly into the claimed
//!   `HostTier` record (~35 µs, 0 SSD bytes, 0 CPU format conversion).
//! - **Idle background warming:** once pinned `HostTier` has filled its free
//!   slots and no steps are active, idle cover reads remaining lacked experts,
//!   converts them once, and stores them directly in `HostOverflow`. Whenever
//!   `VRAM + HostTier + HostOverflow >= total_experts`, 100% of the model
//!   resides in RAM + VRAM with zero SSD reads during decode.
//! - **Memory-pressure relief:** backed by a `CacheKind::Table` claim on the
//!   `HostRam` ledger (`HostOverflowReclaimer`) so `HostOverflow` yields
//!   synchronously (even mid-flight) before pinned `HostTier` ever shrinks.

use super::landing::TierTensor;
use super::staging::Staged;
use crate::memory::ledger::{CacheReclaimer, Cached, ReclaimError, ReclaimOutcome, ReliefBoundary};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Already-converted resident bytes of one expert's routed tensors (exact
/// `TierTensor` record layout, one `Box<[u8]>` per routed tensor).
#[derive(Clone, Debug)]
pub(in crate::experts) struct OverflowPayload {
    pub tensors: Vec<Box<[u8]>>,
}

impl OverflowPayload {
    /// Total resident bytes held across all routed tensors of this expert.
    pub fn bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.len() as u64).sum()
    }
}

struct GroupOverflow {
    capacity: usize,
    entry_bytes: u64,
    next_tick: u64,
    entries: HashMap<Staged, (u64, Arc<OverflowPayload>)>,
    /// Lazy LRU queue: `(staged, tick)`. Popped entries whose `tick` does not
    /// match `entries[&staged].0` are stale duplicates and skipped in O(1).
    lru: VecDeque<(Staged, u64)>,
    /// Experts currently being idle-warmed directly into this group's overflow.
    warming: HashSet<Staged>,
}

impl GroupOverflow {
    fn new(entry_bytes: u64) -> Self {
        Self {
            capacity: 0,
            entry_bytes,
            next_tick: 1,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            warming: HashSet::new(),
        }
    }

    fn free_slots(&self) -> usize {
        self.capacity.saturating_sub(self.entries.len().saturating_add(self.warming.len()))
    }

    fn pop_lru(&mut self) -> Option<(Staged, Arc<OverflowPayload>)> {
        while let Some((staged, tick)) = self.lru.pop_front() {
            if let Some(&(cur_tick, _)) = self.entries.get(&staged) {
                if cur_tick == tick {
                    let (_, payload) = self.entries.remove(&staged)?;
                    return Some((staged, payload));
                }
            }
        }
        None
    }

    fn compact_lru_if_needed(&mut self) {
        if self.lru.len() > self.entries.len().saturating_mul(4).saturating_add(64) {
            let mut live: Vec<(u64, Staged)> = self
                .entries
                .iter()
                .map(|(&staged, &(tick, _))| (tick, staged))
                .collect();
            live.sort_unstable_by_key(|&(tick, _)| tick);
            self.lru.clear();
            for (tick, staged) in live {
                self.lru.push_back((staged, tick));
            }
        }
    }
}

struct OverflowState {
    groups: Vec<GroupOverflow>,
}

/// Snapshot of `HostOverflow` activity since the previous request summary.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::experts) struct OverflowSummary {
    pub hits: u64,
    pub captures: u64,
    pub warmed: u64,
    pub bytes_saved: u64,
    pub held_entries: usize,
    pub capacity_entries: usize,
    pub bytes_held: u64,
}

/// Single-owner pageable RAM overflow cache shared lock-freely with `Look`
/// (request-service thread), `Decode`/`Residency`/`Prefetch` (watcher thread),
/// and `HostOverflowReclaimer` (`HostRam` ledger).
pub(crate) struct HostOverflow {
    layer_offsets: Vec<usize>,
    layer_groups: Vec<usize>,
    present: Box<[AtomicBool]>,
    layer_held: Box<[AtomicUsize]>,
    state: Mutex<OverflowState>,
    total_capacity: AtomicUsize,
    held_entries: AtomicUsize,
    bytes_held: AtomicU64,
    hits: AtomicU64,
    captures: AtomicU64,
    warmed: AtomicU64,
    bytes_saved: AtomicU64,
    last_summary: Mutex<(u64, u64, u64, u64)>,
}

impl HostOverflow {
    /// Create an initially disabled (0-capacity) overflow cache sized to track
    /// `layer_experts[stack]` experts per physical stack mapped to
    /// `layer_groups[stack]`, with `group_entry_bytes[group]` bytes per expert.
    pub fn new(layer_experts: &[usize], layer_groups: &[usize], group_entry_bytes: &[u64]) -> Self {
        assert_eq!(layer_experts.len(), layer_groups.len(), "layer_experts and layer_groups length mismatch");
        let mut layer_offsets = Vec::with_capacity(layer_experts.len());
        let mut total_experts = 0usize;
        for &count in layer_experts {
            layer_offsets.push(total_experts);
            total_experts += count;
        }
        let present = (0..total_experts).map(|_| AtomicBool::new(false)).collect();
        let layer_held = (0..layer_experts.len()).map(|_| AtomicUsize::new(0)).collect();
        let groups = group_entry_bytes.iter().map(|&bytes| GroupOverflow::new(bytes)).collect();
        Self {
            layer_offsets,
            layer_groups: layer_groups.to_vec(),
            present,
            layer_held,
            state: Mutex::new(OverflowState { groups }),
            total_capacity: AtomicUsize::new(0),
            held_entries: AtomicUsize::new(0),
            bytes_held: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            captures: AtomicU64::new(0),
            warmed: AtomicU64::new(0),
            bytes_saved: AtomicU64::new(0),
            last_summary: Mutex::new((0, 0, 0, 0)),
        }
    }

    /// Empty no-op overflow cache (zero layers, zero capacity) for `Placer::Bank`
    /// or tests without a discrete host tier.
    pub fn empty() -> Self {
        Self::new(&[], &[], &[])
    }

    #[inline]
    fn presence_word(&self, (layer, expert): Staged) -> Option<&AtomicBool> {
        let base = *self.layer_offsets.get(layer)?;
        self.present.get(base + expert)
    }

    /// Whether any group currently has non-zero overflow capacity.
    #[inline]
    pub fn active(&self) -> bool {
        self.total_capacity.load(Ordering::Acquire) > 0
    }

    /// Lock-free presence check for `(stack, expert)` (hot path in `decode.rs`).
    #[inline]
    pub fn contains(&self, staged: Staged) -> bool {
        if !self.active() {
            return false;
        }
        self.presence_word(staged).is_some_and(|w| w.load(Ordering::Acquire))
    }

    /// Current total resident bytes held across all groups.
    #[inline]
    pub fn bytes_held(&self) -> u64 {
        self.bytes_held.load(Ordering::Acquire)
    }

    /// Current total capacity in expert entries across all groups.
    #[inline]
    pub fn total_capacity(&self) -> usize {
        self.total_capacity.load(Ordering::Acquire)
    }

    /// Current held expert entries across all groups.
    #[inline]
    pub fn held_entries(&self) -> usize {
        self.held_entries.load(Ordering::Acquire)
    }

    /// Current held expert entries in physical stack `layer`.
    #[inline]
    pub fn held_in_layer(&self, layer: usize) -> usize {
        self.layer_held.get(layer).map_or(0, |c| c.load(Ordering::Acquire))
    }

    /// Total capacity bytes across all groups (`sum(capacity_g * entry_bytes_g)`).
    pub fn capacity_bytes(&self) -> u64 {
        let state = self.state.lock().expect("host overflow state");
        state
            .groups
            .iter()
            .map(|g| (g.capacity as u64).saturating_mul(g.entry_bytes))
            .sum()
    }

    /// Exact byte cost of setting per-group overflow capacities to `capacities`.
    pub fn bytes_for_capacities(&self, capacities: &[usize]) -> u64 {
        let state = self.state.lock().expect("host overflow state");
        assert_eq!(
            capacities.len(),
            state.groups.len(),
            "overflow capacity group count mismatch"
        );
        state
            .groups
            .iter()
            .zip(capacities)
            .map(|(g, &cap)| (cap as u64).saturating_mul(g.entry_bytes))
            .sum()
    }

    /// Set per-group maximum entry capacities, evicting excess LRU entries
    /// immediately when shrinking. Returns total bytes still held.
    pub fn set_capacities(&self, capacities: &[usize]) -> u64 {
        let mut dropped = Vec::new();
        let bytes_held = {
            let mut state = self.state.lock().expect("host overflow state");
            assert_eq!(
                capacities.len(),
                state.groups.len(),
                "overflow capacity group count mismatch"
            );
            let mut total_cap = 0usize;
            let mut total_held = 0usize;
            let mut total_bytes = 0u64;
            for (group, &cap) in state.groups.iter_mut().zip(capacities) {
                group.capacity = cap;
                while group.entries.len() > cap {
                    if let Some((staged, payload)) = group.pop_lru() {
                        if let Some(word) = self.presence_word(staged) {
                            word.store(false, Ordering::Release);
                        }
                        if let Some(count) = self.layer_held.get(staged.0) {
                            count.fetch_sub(1, Ordering::AcqRel);
                        }
                        dropped.push(payload);
                    } else {
                        break;
                    }
                }
                total_cap += cap;
                total_held += group.entries.len();
                total_bytes += group.entries.values().map(|(_, p)| p.bytes()).sum::<u64>();
            }
            self.total_capacity.store(total_cap, Ordering::Release);
            self.held_entries.store(total_held, Ordering::Release);
            self.bytes_held.store(total_bytes, Ordering::Release);
            total_bytes
        };
        drop(dropped);
        bytes_held
    }

    /// Synchronously shrink `HostOverflow` capacity to release at least `need`
    /// reserved bytes (first trimming unused capacity slots without evicting
    /// live experts, then evicting LRU entries round-robin across groups so
    /// background warming cannot re-grow into pressured RAM). Returns the exact
    /// reduction in reserved capacity bytes (`before_cap_bytes - after_cap_bytes`).
    pub fn shrink_bytes(&self, need: u64) -> u64 {
        if need == 0 || !self.active() {
            return 0;
        }
        let mut dropped = Vec::new();
        let freed = {
            let mut state = self.state.lock().expect("host overflow state");
            let before_cap: u64 = state
                .groups
                .iter()
                .map(|g| (g.capacity as u64).saturating_mul(g.entry_bytes))
                .sum();
            let mut freed = 0u64;
            // Pass 1: trim unused capacity slots (no live data lost).
            for group in &mut state.groups {
                if freed >= need {
                    break;
                }
                let unused = group.capacity.saturating_sub(group.entries.len());
                if unused == 0 || group.entry_bytes == 0 {
                    continue;
                }
                let want_slots = ((need - freed).div_ceil(group.entry_bytes) as usize).min(unused);
                group.capacity -= want_slots;
                freed = freed.saturating_add((want_slots as u64).saturating_mul(group.entry_bytes));
            }
            // Pass 2: evict LRU entries round-robin across groups until `freed >= need`.
            let mut progressed = true;
            while freed < need && progressed {
                progressed = false;
                for group in &mut state.groups {
                    if freed >= need {
                        break;
                    }
                    if let Some((staged, payload)) = group.pop_lru() {
                        if let Some(word) = self.presence_word(staged) {
                            word.store(false, Ordering::Release);
                        }
                        if let Some(count) = self.layer_held.get(staged.0) {
                            count.fetch_sub(1, Ordering::AcqRel);
                        }
                        group.capacity = group.capacity.saturating_sub(1);
                        freed = freed.saturating_add(group.entry_bytes.max(payload.bytes()));
                        dropped.push(payload);
                        progressed = true;
                    } else if group.capacity > 0 {
                        let unused = group.capacity;
                        group.capacity = 0;
                        freed = freed.saturating_add((unused as u64).saturating_mul(group.entry_bytes));
                        progressed = true;
                    }
                }
            }
            let after_cap: u64 = state
                .groups
                .iter()
                .map(|g| (g.capacity as u64).saturating_mul(g.entry_bytes))
                .sum();
            let total_cap: usize = state.groups.iter().map(|g| g.capacity).sum();
            let total_held: usize = state.groups.iter().map(|g| g.entries.len()).sum();
            let total_bytes: u64 = state
                .groups
                .iter()
                .flat_map(|g| g.entries.values().map(|(_, p)| p.bytes()))
                .sum();
            self.total_capacity.store(total_cap, Ordering::Release);
            self.held_entries.store(total_held, Ordering::Release);
            self.bytes_held.store(total_bytes, Ordering::Release);
            before_cap.saturating_sub(after_cap)
        };
        drop(dropped);
        freed
    }

    /// Whether `group` has non-zero overflow capacity and does not already hold
    /// `staged`.
    #[inline]
    pub fn wants_capture(&self, group: usize, staged: Staged) -> bool {
        if !self.active() || self.contains(staged) {
            return false;
        }
        let state = self.state.lock().expect("host overflow state");
        state.groups.get(group).is_some_and(|g| g.capacity > 0)
    }

    /// Remaining free (unheld and not currently warming) entries in `group`.
    pub fn free_slots(&self, group: usize) -> usize {
        if !self.active() {
            return 0;
        }
        let state = self.state.lock().expect("host overflow state");
        state.groups.get(group).map_or(0, GroupOverflow::free_slots)
    }

    /// Whether `staged` is currently being idle-warmed into overflow.
    pub fn is_warming(&self, group: usize, staged: Staged) -> bool {
        if !self.active() {
            return false;
        }
        let state = self.state.lock().expect("host overflow state");
        state.groups.get(group).is_some_and(|g| g.warming.contains(&staged))
    }

    /// Reserve a free slot in `group` for idle warming `staged` directly from
    /// disk into `HostOverflow`. Returns `false` if already present, already
    /// warming, or no free slot remains.
    pub fn claim_warm(&self, group: usize, staged: Staged) -> bool {
        if !self.active() {
            return false;
        }
        let mut state = self.state.lock().expect("host overflow state");
        let Some(g) = state.groups.get_mut(group) else {
            return false;
        };
        if g.free_slots() == 0 || g.entries.contains_key(&staged) || g.warming.contains(&staged) {
            return false;
        }
        g.warming.insert(staged)
    }

    /// Complete (or cancel, when `payload` is `None`) an idle warm claimed by
    /// [`Self::claim_warm`].
    pub(in crate::experts) fn finish_warm(&self, group: usize, staged: Staged, payload: Option<Arc<OverflowPayload>>) {
        match payload {
            Some(payload) => self.insert(group, staged, payload, true),
            None => {
                let mut state = self.state.lock().expect("host overflow state");
                if let Some(g) = state.groups.get_mut(group) {
                    g.warming.remove(&staged);
                }
            }
        }
    }

    /// Insert `payload` for `staged` into `group`, evicting the LRU entry if
    /// `group` is at capacity.
    pub(in crate::experts) fn insert(&self, group: usize, staged: Staged, payload: Arc<OverflowPayload>, is_warm: bool) {
        let mut evicted = None;
        {
            let mut state = self.state.lock().expect("host overflow state");
            let Some(g) = state.groups.get_mut(group) else {
                return;
            };
            g.warming.remove(&staged);
            if g.capacity == 0 {
                return;
            }
            let added_bytes = payload.bytes();
            let tick = g.next_tick;
            g.next_tick = g.next_tick.wrapping_add(1);
            if let Some((_, old)) = g.entries.insert(staged, (tick, payload)) {
                let old_bytes = old.bytes();
                if added_bytes >= old_bytes {
                    self.bytes_held.fetch_add(added_bytes - old_bytes, Ordering::AcqRel);
                } else {
                    self.bytes_held.fetch_sub(old_bytes - added_bytes, Ordering::AcqRel);
                }
                evicted = Some(old);
            } else {
                self.held_entries.fetch_add(1, Ordering::AcqRel);
                if let Some(count) = self.layer_held.get(staged.0) {
                    count.fetch_add(1, Ordering::AcqRel);
                }
                self.bytes_held.fetch_add(added_bytes, Ordering::AcqRel);
            }
            g.lru.push_back((staged, tick));
            if let Some(word) = self.presence_word(staged) {
                word.store(true, Ordering::Release);
            }
            while g.entries.len() > g.capacity {
                if let Some((ev_staged, ev_payload)) = g.pop_lru() {
                    if let Some(word) = self.presence_word(ev_staged) {
                        word.store(false, Ordering::Release);
                    }
                    self.held_entries.fetch_sub(1, Ordering::AcqRel);
                    if let Some(count) = self.layer_held.get(ev_staged.0) {
                        count.fetch_sub(1, Ordering::AcqRel);
                    }
                    self.bytes_held.fetch_sub(ev_payload.bytes(), Ordering::AcqRel);
                    evicted = Some(ev_payload);
                } else {
                    break;
                }
            }
            g.compact_lru_if_needed();
        }
        drop(evicted);
        if is_warm {
            self.warmed.fetch_add(1, Ordering::Relaxed);
        } else {
            self.captures.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Look up `staged` in `HostOverflow` and clone its `Arc<OverflowPayload>`
    /// without counting a restore hit or removing the entry yet (call
    /// [`Self::finish_restore`] once copying into `HostTier` succeeds).
    pub(in crate::experts) fn peek(&self, staged: Staged) -> Option<Arc<OverflowPayload>> {
        if !self.contains(staged) {
            return None;
        }
        let group = *self.layer_groups.get(staged.0)?;
        let mut state = self.state.lock().expect("host overflow state");
        let g = state.groups.get_mut(group)?;
        let tick = g.next_tick;
        g.next_tick = g.next_tick.wrapping_add(1);
        let entry = g.entries.get_mut(&staged)?;
        entry.0 = tick;
        let payload = Arc::clone(&entry.1);
        g.lru.push_back((staged, tick));
        g.compact_lru_if_needed();
        Some(payload)
    }

    /// Record a completed restore from `HostOverflow` into `HostTier` and
    /// remove `staged` so `VRAM ⊥ HostTier ⊥ HostOverflow` stays disjoint.
    pub(in crate::experts) fn finish_restore(&self, staged: Staged, bytes: u64) {
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.bytes_saved.fetch_add(bytes, Ordering::Relaxed);
        self.remove(staged);
    }

    /// Look up `staged` in `HostOverflow` and clone its `Arc<OverflowPayload>`
    /// (O(1), lock held only for the hash lookup + refcount bump).
    #[cfg(test)]
    pub(in crate::experts) fn get(&self, staged: Staged) -> Option<Arc<OverflowPayload>> {
        let payload = self.peek(staged)?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.bytes_saved.fetch_add(payload.bytes(), Ordering::Relaxed);
        Some(payload)
    }

    /// Remove `staged` from `HostOverflow` (e.g. when promoted into VRAM or
    /// restored into a covering tier, preserving `VRAM ⊥ HostTier ⊥ HostOverflow`).
    pub fn remove(&self, staged: Staged) {
        if !self.contains(staged) {
            return;
        }
        let Some(&group) = self.layer_groups.get(staged.0) else {
            return;
        };
        let removed = {
            let mut state = self.state.lock().expect("host overflow state");
            let Some(g) = state.groups.get_mut(group) else {
                return;
            };
            if let Some((_, payload)) = g.entries.remove(&staged) {
                if let Some(word) = self.presence_word(staged) {
                    word.store(false, Ordering::Release);
                }
                self.held_entries.fetch_sub(1, Ordering::AcqRel);
                if let Some(count) = self.layer_held.get(staged.0) {
                    count.fetch_sub(1, Ordering::AcqRel);
                }
                self.bytes_held.fetch_sub(payload.bytes(), Ordering::AcqRel);
                Some(payload)
            } else {
                None
            }
        };
        drop(removed);
    }

    /// Non-blockingly copy the already-converted resident bytes of `HostTier`
    /// record `record` into a pageable [`OverflowPayload`].
    ///
    /// Safe inside `residency` / `NoBlockingAllocationGuard`: acquires every
    /// tensor's slab hold via [`Records::try_hold`](super::source::Records::try_hold)
    /// first and returns `None` without calling `AdoptFence::wait` if any slab
    /// still has an unsettled compaction copy (`Slots::adopt`).
    ///
    /// # Safety
    /// `record` must hold a complete, immutable resident expert (`Host::Kept`
    /// or `Host::Answering`, never `Host::Landing`) for the duration of this call.
    pub(in crate::experts) unsafe fn try_copy_from_tier(
        tier_tensors: &[TierTensor],
        record: u32,
    ) -> Option<OverflowPayload> {
        let mut held_all = Vec::with_capacity(tier_tensors.len());
        for tt in tier_tensors {
            let len = usize::try_from(tt.records.bytes()).expect("tier record bytes fit host usize");
            let held = tt.records.try_hold(u64::from(record))?;
            held_all.push((held, len));
        }
        let mut tensors = Vec::with_capacity(held_all.len());
        for (held, len) in held_all {
            // SAFETY: caller guarantees `record` holds a complete immutable resident expert
            // and `try_hold` proved the slab's adoption copy has settled.
            let src = unsafe { std::slice::from_raw_parts(held.address().as_ptr(), len) };
            let mut dst = vec![0u8; len].into_boxed_slice();
            dst.copy_from_slice(src);
            tensors.push(dst);
        }
        Some(OverflowPayload { tensors })
    }

    /// Non-blockingly copy the already-converted resident bytes of `payload`
    /// directly into a claimed `HostTier` landing record `record`.
    ///
    /// Safe inside `residency` / `NoBlockingAllocationGuard`: acquires every
    /// tensor's slab hold via [`Records::try_hold`](super::source::Records::try_hold)
    /// before writing any byte, returning `false` without partial writes or
    /// `AdoptFence::wait` if any slab still has an unsettled compaction copy.
    ///
    /// # Safety
    /// `record` must be exclusively claimed as `Host::Landing` (unmapped, no
    /// concurrent device or CPU reader/writer) for the duration of this call.
    pub(in crate::experts) unsafe fn try_copy_to_tier(
        payload: &OverflowPayload,
        tier_tensors: &[TierTensor],
        record: u32,
    ) -> bool {
        assert_eq!(
            payload.tensors.len(),
            tier_tensors.len(),
            "overflow payload tensor count mismatch"
        );
        let mut held_all = Vec::with_capacity(tier_tensors.len());
        for (src, tt) in payload.tensors.iter().zip(tier_tensors) {
            let len = usize::try_from(tt.records.bytes()).expect("tier record bytes fit host usize");
            assert_eq!(src.len(), len, "overflow payload tensor byte length mismatch");
            let Some(held) = tt.records.try_hold(u64::from(record)) else {
                return false;
            };
            held_all.push((src, held));
        }
        for (src, held) in held_all {
            // SAFETY: caller guarantees exclusive write ownership of `Host::Landing` record
            // and `try_hold` proved the slab's adoption copy has settled.
            let dst = unsafe { std::slice::from_raw_parts_mut(held.address().as_ptr(), src.len()) };
            dst.copy_from_slice(src);
        }
        true
    }

    /// Delta telemetry since the last call (for per-request logging).
    pub(in crate::experts) fn take_request_summary(&self) -> OverflowSummary {
        let hits = self.hits.load(Ordering::Relaxed);
        let captures = self.captures.load(Ordering::Relaxed);
        let warmed = self.warmed.load(Ordering::Relaxed);
        let bytes_saved = self.bytes_saved.load(Ordering::Relaxed);
        let mut prev = self.last_summary.lock().expect("host overflow summary");
        let summary = OverflowSummary {
            hits: hits.saturating_sub(prev.0),
            captures: captures.saturating_sub(prev.1),
            warmed: warmed.saturating_sub(prev.2),
            bytes_saved: bytes_saved.saturating_sub(prev.3),
            held_entries: self.held_entries(),
            capacity_entries: self.total_capacity(),
            bytes_held: self.bytes_held(),
        };
        *prev = (hits, captures, warmed, bytes_saved);
        summary
    }
}

/// Ledger `CacheReclaimer` for [`HostOverflow`]: yields pageable RAM entries
/// synchronously (at both `Idle` and `InFlight` boundaries, since overflow is
/// never GPU-mapped) and returns freed pages to the OS before pinned `HostTier`
/// ever shrinks.
pub(crate) struct HostOverflowReclaimer {
    overflow: Arc<HostOverflow>,
    claim: Mutex<Option<Cached>>,
}

impl HostOverflowReclaimer {
    pub fn new(overflow: Arc<HostOverflow>) -> Self {
        Self { overflow, claim: Mutex::new(None) }
    }

    pub fn attach_claim(&self, cached: Cached) {
        *self.claim.lock().expect("overflow reclaimer claim") = Some(cached);
    }

    pub fn release_claim(&self) {
        let _ = self.claim.lock().expect("overflow reclaimer claim").take();
    }
}

impl CacheReclaimer for HostOverflowReclaimer {
    fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
        let freed = self.overflow.shrink_bytes(need);
        if freed == 0 {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let _ = seismic::return_freed_pages();
        let remaining_cap_bytes = self.overflow.capacity_bytes();
        let mut claim = self.claim.lock().expect("overflow reclaimer claim");
        if let Some(cached) = claim.as_mut() {
            if remaining_cap_bytes == 0 {
                drop(claim.take());
            } else {
                cached.shrink_to(remaining_cap_bytes);
            }
        }
        Ok(ReclaimOutcome::Reclaimed(freed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payload(val: u8, len: usize) -> Arc<OverflowPayload> {
        Arc::new(OverflowPayload { tensors: vec![vec![val; len].into_boxed_slice()] })
    }

    #[test]
    fn overflow_insert_lru_get_remove_and_shrink() {
        let ov = HostOverflow::new(&[8, 8], &[0, 0], &[1024]);
        assert!(!ov.active());
        assert!(!ov.contains((0, 1)));

        ov.set_capacities(&[3]);
        assert!(ov.active());
        assert_eq!(ov.free_slots(0), 3);

        ov.insert(0, (0, 1), payload(1, 1024), false);
        ov.insert(0, (0, 2), payload(2, 1024), false);
        ov.insert(0, (1, 3), payload(3, 1024), true);
        assert_eq!(ov.held_entries(), 3);
        assert_eq!((ov.held_in_layer(0), ov.held_in_layer(1)), (2, 1));
        assert_eq!(ov.bytes_held(), 3072);
        assert_eq!(ov.free_slots(0), 0);
        assert!(ov.contains((0, 1)));

        // Touch (0, 1) so (0, 2) becomes LRU.
        let got = ov.get((0, 1)).expect("hit (0, 1)");
        assert_eq!(got.tensors[0][0], 1);

        // Inserting (1, 4) evicts LRU (0, 2), keeping (0, 1) and (1, 3).
        ov.insert(0, (1, 4), payload(4, 1024), false);
        assert!(!ov.contains((0, 2)), "LRU entry (0, 2) must be evicted");
        assert!(ov.contains((0, 1)), "recently hit (0, 1) must remain");
        assert!(ov.contains((1, 3)));
        assert!(ov.contains((1, 4)));
        assert_eq!(ov.held_entries(), 3);
        assert_eq!((ov.held_in_layer(0), ov.held_in_layer(1)), (1, 2));

        // Shrink by 2048 bytes evicts 2 entries and reduces capacity.
        let freed = ov.shrink_bytes(2048);
        assert_eq!(freed, 2048);
        assert_eq!(ov.held_entries(), 1);
        assert_eq!((ov.held_in_layer(0), ov.held_in_layer(1)), (0, 1));
        assert_eq!(ov.total_capacity(), 1);
        assert_eq!(ov.bytes_held(), 1024);

        // Remove last entry.
        ov.remove((1, 4));
        assert_eq!(ov.held_entries(), 0);
        assert_eq!((ov.held_in_layer(0), ov.held_in_layer(1)), (0, 0));
        assert_eq!(ov.bytes_held(), 0);
    }

    #[test]
    fn overflow_warm_claim_prevents_duplicates_and_respects_capacity() {
        let ov = HostOverflow::new(&[4], &[0], &[512]);
        ov.set_capacities(&[2]);
        assert!(ov.claim_warm(0, (0, 0)));
        assert!(!ov.claim_warm(0, (0, 0)), "duplicate warm claim must be rejected");
        assert_eq!(ov.free_slots(0), 1);
        assert!(ov.claim_warm(0, (0, 1)));
        assert_eq!(ov.free_slots(0), 0);
        assert!(!ov.claim_warm(0, (0, 2)), "over-capacity warm claim must be rejected");

        // Cancelling a warm frees the slot immediately.
        ov.finish_warm(0, (0, 1), None);
        assert_eq!(ov.free_slots(0), 1);
        assert!(!ov.contains((0, 1)));

        // Completing a warm populates the entry and updates presence bitset.
        ov.finish_warm(0, (0, 0), Some(payload(7, 512)));
        assert!(ov.contains((0, 0)));
        assert_eq!(ov.held_entries(), 1);
        assert_eq!(ov.free_slots(0), 1);
    }

    #[test]
    fn overflow_reclaimer_trims_unused_capacity_before_evicting_entries() {
        let ov = Arc::new(HostOverflow::new(&[4], &[0], &[1024]));
        ov.set_capacities(&[4]);
        ov.insert(0, (0, 0), payload(1, 1024), false);
        ov.insert(0, (0, 1), payload(2, 1024), false);
        assert_eq!(ov.capacity_bytes(), 4096);
        assert_eq!(ov.held_entries(), 2);

        let reclaimer = HostOverflowReclaimer::new(ov.clone());
        // Reclaiming 2048 bytes trims the 2 unused slots without evicting any held expert.
        let outcome = reclaimer.reclaim(2048, ReliefBoundary::InFlight).unwrap();
        assert_eq!(outcome, ReclaimOutcome::Reclaimed(2048));
        assert_eq!(ov.capacity_bytes(), 2048);
        assert_eq!(ov.held_entries(), 2);
        assert!(ov.contains((0, 0)) && ov.contains((0, 1)));

        // Reclaiming 1024 more evicts LRU (0, 0) and keeps (0, 1).
        let outcome = reclaimer.reclaim(1024, ReliefBoundary::Idle).unwrap();
        assert_eq!(outcome, ReclaimOutcome::Reclaimed(1024));
        assert_eq!(ov.capacity_bytes(), 1024);
        assert_eq!(ov.held_entries(), 1);
        assert!(!ov.contains((0, 0)));
        assert!(ov.contains((0, 1)));

        // Reclaiming the rest empties overflow; a subsequent reclaim reports AtFloor.
        let outcome = reclaimer.reclaim(4096, ReliefBoundary::Idle).unwrap();
        assert_eq!(outcome, ReclaimOutcome::Reclaimed(1024));
        assert_eq!(ov.capacity_bytes(), 0);
        assert!(!ov.active());
        let floor = reclaimer.reclaim(1024, ReliefBoundary::Idle).unwrap();
        assert_eq!(floor, ReclaimOutcome::AtFloor);
    }

    /// Reproduces #527 (0.3.30): copying from/to a pooled `HostTier` slab
    /// carrying an unsettled `AdoptFence` (installed by `Pool::return_freed`
    /// -> `Slots::adopt` right after `memory released ... holding=Host`)
    /// inside a `NoBlockingAllocationGuard` scope (such as `expert-requests`
    /// holding `residency::lock`) must never call `AdoptFence::wait`.
    #[test]
    fn overflow_copy_with_unsettled_adopt_fence_under_no_blocking_allocation_does_not_panic() {
        use crate::experts::source::{RecordStore, Records};

        struct SingleSlabStore {
            store: Arc<seismic::SlabTensor>,
            region: usize,
        }

        impl RecordStore for SingleSlabStore {
            fn view(&self, record: u64) -> Option<seismic::Tensor> {
                self.store.slab_region(record as usize, self.region).unwrap()
            }

            fn count(&self) -> u64 {
                self.store.capacity() as u64
            }
        }

        let devices = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&devices, seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let regions = [
            seismic::SlabRegion { element: seismic::Element::i32(), row_shape: vec![16] },
            seismic::SlabRegion { element: seismic::Element::i32(), row_shape: vec![16] },
        ];
        let layout = seismic::SlabLayout::for_regions(1, 2, &regions).unwrap();
        let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
        let block_bytes = 2 * granule;
        let pool = seismic::Pool::open(&seismic::PoolCharges::one(&charges), seismic::Contract::Shared, granule, block_bytes).unwrap();
        let store = Arc::new(seismic::SlabTensor::in_pool(&charges, &pool, 1, 2, &regions).unwrap());
        assert_eq!(store.add_slab(seismic::SlabFill::Zeroed).unwrap(), 0);

        let record_bytes = 16 * 4u64;
        let tier_tensors: Vec<TierTensor> = (0..2)
            .map(|region| {
                let records = Records::pooled(
                    Arc::new(SingleSlabStore { store: store.clone(), region }),
                    record_bytes,
                );
                TierTensor::new(records, seismic::Element::i32(), seismic::Element::i32(), [1, 16], record_bytes).unwrap()
            })
            .collect();

        // Attach an unsettled `AdoptFence` to slot 0 (simulating `Slots::adopt`
        // during a concurrent `holding=Host` shrink).
        let gate = store.attach_pending_adopt_for_test(0);

        // While unsettled under `NoBlockingAllocationGuard`, blocking `hold()`
        // (what `copy_from_tier` / `copy_to_tier` previously called) panics on
        // `AdoptFence::wait`, whereas `try_copy_from_tier` and `try_copy_to_tier`
        // must decline cleanly without calling `AdoptFence::wait` or partially
        // writing bytes.
        let src = OverflowPayload {
            tensors: vec![
                vec![0xABu8; record_bytes as usize].into_boxed_slice(),
                vec![0xCDu8; record_bytes as usize].into_boxed_slice(),
            ],
        };
        {
            let _no_alloc = seismic::memory::enter_no_blocking_allocation();
            let panic_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = tier_tensors[0].records.hold(0);
            }))
            .expect_err("blocking Records::hold on an unsettled slab inside NoBlockingAllocationGuard must panic");
            let msg = panic_err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic_err.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                msg.contains("AdoptFence::wait called inside a no-blocking-allocation scope"),
                "expected exact #527 AdoptFence::wait panic, got: {msg}"
            );
            assert!(
                unsafe { HostOverflow::try_copy_from_tier(&tier_tensors, 0) }.is_none(),
                "unsettled adopt fence must decline capture without panicking"
            );
            assert!(
                !unsafe { HostOverflow::try_copy_to_tier(&src, &tier_tensors, 0) },
                "unsettled adopt fence must decline restore without panicking"
            );
        }

        // Once the adopt fence settles, both capture and restore succeed
        // lock-free inside `NoBlockingAllocationGuard` and round-trip exact bytes.
        gate.settle();
        {
            let _no_alloc = seismic::memory::enter_no_blocking_allocation();
            assert!(unsafe { HostOverflow::try_copy_to_tier(&src, &tier_tensors, 0) });
            let captured = unsafe { HostOverflow::try_copy_from_tier(&tier_tensors, 0) }
                .expect("settled slab must capture cleanly");
            assert_eq!(captured.tensors, src.tensors);
        }
    }
}
