//! Single-owner device-VRAM mirror of read-mostly expert-streaming control
//! tables (`policy`, `tier`, and `map` words `0..5`) on discrete CUDA.
//!
//! # Ownership & Happens-Before Protocol
//! - Host readers (`MapView`, `Residency`, `Directory`, `Telemetry`) continue
//!   reading their host-pinned `Words` (`Tensor::shared`).
//! - GPU kernels (`routed_route_streamed`, `routed_select_streamed`,
//!   `routed_stage_host`, etc.) bind the device-VRAM mirror tensors exclusively
//!   through `ExpertBank::part`.
//! - Word ownership in `map_dev[group]` (`[GM, MAP_WORDS]` i32, 24 B/entry) is
//!   strictly disjoint by construction:
//!   - Words `0..5` (`MAP_FROM`, `MAP_UNTIL`, `MAP_RECORD` = 20 contiguous
//!     bytes) are owned exclusively by `StampedMap`, patched at step boundaries
//!     via `Device::submit_fill_copies` on `NativeQueue::Fill` (ordered before
//!     subsequent `NativeQueue::Compute` work by Seismic's allocation hazards).
//!   - Word `5` (`MAP_STAGE` = 4 bytes) is owned exclusively by `LinkMover`'s
//!     Copy-Engine `TransferItem::Signal`, written directly into `map_dev` and
//!     never overwritten by host patches.
//! - Dirty tracking uses monotonic atomic epochs (`dirty_epoch` vs
//!   `flushed_epoch`) so steady-state decode (`0` mutations) executes a single
//!   lock-free `AtomicU64::load(Acquire)` comparison and issues zero H2D copies,
//!   zero locks, and zero synchronization.
//! - Incremental `tier` and `map` patches snapshot into a pre-allocated ring of
//!   pinned host staging buffers (`StagingSlot`) and submit non-blocking
//!   `Device::submit_fill_copies` (`NativeQueue::Fill`); previous slot
//!   completions are reaped without stalling unless all 8 slots remain active.

use crate::planning::{BankLayout, ExpertBankPlan};
use crate::residency::WeightImportError;
use magnitude_kernels::constants::{MAP_STAGE, MAP_WORDS};
use seismic::{CallError, Charges, Contract, Device, Element, NativeGraphCompletion, Tensor, TransferRun};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const STAGING_SLOTS: usize = 8;
const STAGING_CAP_WORDS: u64 = 16_384; // 64 KiB/slot -> at most 512 KiB host ring for normal models

/// Number of leading bytes in each `map` entry owned by `StampedMap`
/// (`MAP_FROM` [0..2], `MAP_UNTIL` [2..4], `MAP_RECORD` [4..5] = 20 bytes).
/// Word `5` (`MAP_STAGE`) is owned exclusively by `LinkMover`'s Copy-Engine
/// signal and is never touched by host patches.
pub(in crate::experts) const MAP_HOST_PREFIX_BYTES: u64 = MAP_STAGE * 4;
const _: () = assert!(MAP_STAGE == 5, "MAP_STAGE must immediately follow MAP_FROM, MAP_UNTIL, MAP_RECORD");
const _: () = assert!(MAP_WORDS == 6, "map entry layout must be 6 i32 words");

/// Immutable host-shadow snapshot of one `StampedMap` row's words `0..5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct MapRowSnapshot {
    pub(in crate::experts) from: u64,
    pub(in crate::experts) until: u64,
    pub(in crate::experts) record: i32,
}

/// Coordinates of one `StampedMap`'s slice inside [`DeviceTableMirror`].
#[derive(Clone)]
pub(in crate::experts) struct MapMirror {
    mirror: Arc<DeviceTableMirror>,
    group: usize,
    home: u64,
}

impl MapMirror {
    pub(in crate::experts) fn new(mirror: Arc<DeviceTableMirror>, group: usize, home: u64) -> Self {
        Self { mirror, group, home }
    }

    /// Record that `expert`'s words `0..5` changed on the host shadow and must
    /// be patched into `map_dev` with the given coherent row `snapshot` before
    /// the next step launches.
    pub(in crate::experts) fn mark_dirty(&self, expert: usize, snapshot: MapRowSnapshot) {
        self.mirror.mark_map_dirty(self.group, self.home + expert as u64, snapshot);
    }

    /// Device-VRAM slice of this stack's map for `LinkMover`'s Copy-Engine
    /// `MAP_STAGE` signal (`TransferItem::Signal`).
    pub(in crate::experts) fn signal_tensor(&self, layer_rep: usize) -> Tensor {
        self.mirror.slot_map_dev(layer_rep).clone()
    }
}

enum SyncError {
    /// Unsubmitted error or proven-fenced partial issue failure: unsubmitted
    /// dirty state is restored and a later sync may safely retry.
    Retryable(String),
    /// `CallError::Unfenced` or an unproven completion drain failure: async
    /// DMA may still be reading staging/host buffers, so both the staging slot
    /// and mirror are permanently poisoned rather than retrying or mutating
    /// `shared_words()`.
    Unfenced(String),
}

impl SyncError {
    fn into_message(self) -> String {
        match self {
            Self::Retryable(msg) | Self::Unfenced(msg) => msg,
        }
    }

    fn is_unfenced(&self) -> bool {
        matches!(self, Self::Unfenced(_))
    }
}

struct SyncBatch {
    completion: NativeGraphCompletion,
    issue_failed: bool,
}

impl SyncBatch {
    fn from_completion(completion: NativeGraphCompletion) -> Self {
        let issue_failed = completion.has_issue_failure();
        Self { completion, issue_failed }
    }
}

struct SlotCompletion {
    completion: NativeGraphCompletion,
    /// `submit_fill_copies` returns `Ok(completion)` with `has_issue_failure()`
    /// when a prefix was submitted to `NativeQueue::Fill` before encoding
    /// failed. Retain it so the staging buffer is not freed or reused early,
    /// while ignoring the already-reported issue error on later slot drain
    /// (unless the prefix's own fence failed via `CallError::Unfenced`).
    reported_issue_failure: bool,
}

impl SlotCompletion {
    fn is_complete(&self) -> bool {
        self.completion.is_complete()
    }

    fn classify_wait(
        reported_issue_failure: bool,
        context: &str,
        result: Result<(), CallError>,
    ) -> Result<(), SyncError> {
        match result {
            Ok(()) => Ok(()),
            Err(error) if reported_issue_failure && !matches!(error, CallError::Unfenced { .. }) => Ok(()),
            Err(error) => Err(SyncError::Unfenced(format!("{context}: {error}"))),
        }
    }

    fn wait_drained(self, context: &str) -> Result<(), SyncError> {
        Self::classify_wait(self.reported_issue_failure, context, self.completion.wait())
    }
}

struct StagingSlot {
    /// Declared before `tensor` so Drop awaits any active `NativeQueue::Fill`
    /// transfer before releasing the pinned host staging buffer.
    inflight: Option<SlotCompletion>,
    /// Set before awaiting `inflight` and cleared only after quiescence is
    /// proven, permanently retiring this slot on any unproven drain failure or
    /// `CallError::Unfenced`.
    poisoned: bool,
    tensor: Tensor,
}

impl Drop for StagingSlot {
    fn drop(&mut self) {
        if let Some(slot) = self.inflight.take() {
            let _ = slot.completion.wait();
        }
    }
}

struct StagingRing {
    slots: Vec<StagingSlot>,
    cursor: usize,
}

impl StagingRing {
    fn open(charges: &Charges, largest_words: u64, total_words: u64) -> Result<Self, WeightImportError> {
        let slot_words = if total_words == 0 {
            0
        } else {
            total_words.min(STAGING_CAP_WORDS).max(largest_words)
        };
        let mut slots = Vec::with_capacity(STAGING_SLOTS);
        if slot_words > 0 {
            for _ in 0..STAGING_SLOTS {
                let tensor = Tensor::shared(charges, Element::i32(), &[slot_words])
                    .map_err(|error| WeightImportError::of_allocation(Contract::Words, crate::resources::AllocationError::Tensor(error)))?;
                slots.push(StagingSlot {
                    inflight: None,
                    poisoned: false,
                    tensor,
                });
            }
        }
        Ok(Self { slots, cursor: 0 })
    }

    fn acquire(&mut self) -> Result<usize, SyncError> {
        self.acquire_with(|done| done.wait_drained("device mirror fill wait failed"))
    }

    fn acquire_with(
        &mut self,
        wait: impl FnOnce(SlotCompletion) -> Result<(), SyncError>,
    ) -> Result<usize, SyncError> {
        let len = self.slots.len();
        debug_assert!(len > 0, "acquire called on empty staging ring");
        let drain_idx = (0..len)
            .map(|offset| (self.cursor + offset) % len)
            .find(|&idx| {
                !self.slots[idx].poisoned
                    && self.slots[idx]
                        .inflight
                        .as_ref()
                        .is_none_or(SlotCompletion::is_complete)
            })
            .or_else(|| {
                (0..len)
                    .map(|offset| (self.cursor + offset) % len)
                    .find(|&idx| !self.slots[idx].poisoned)
            })
            .ok_or_else(|| {
                SyncError::Unfenced("all device mirror staging slots are poisoned".into())
            })?;
        if self.slots[drain_idx].inflight.is_some() {
            // Retire the slot until drain quiescence is proven so an unproven
            // failure can never return this staging buffer for `shared_words()` reuse.
            self.slots[drain_idx].poisoned = true;
            let done = self.slots[drain_idx]
                .inflight
                .take()
                .expect("checked is_some above");
            wait(done)?;
            self.slots[drain_idx].poisoned = false;
        }
        self.cursor = (drain_idx + 1) % len;
        Ok(drain_idx)
    }

    fn slot_words_cap(&self) -> usize {
        self.slots.first().map_or(0, |s| (s.tensor.byte_len() / 4) as usize)
    }
}

/// Single-owner device-VRAM mirror for `policy`, `tier`, and `map` tables.
pub(in crate::experts) struct DeviceTableMirror {
    device: Device,
    dirty_epoch: AtomicU64,
    flushed_epoch: AtomicU64,
    /// Latched on `CallError::Unfenced` or an unproven slot drain failure so no
    /// subsequent `sync` mutates staging buffers or issues behind unfenced DMA.
    poisoned: AtomicBool,
    sync_lock: Mutex<()>,
    policy_host: Vec<Tensor>,
    policy_dev: Vec<Tensor>,
    policy_dirty: Vec<AtomicBool>,
    tier_host: Vec<Option<Tensor>>,
    tier_dev: Vec<Option<Tensor>>,
    tier_dirty: Vec<AtomicBool>,
    map_host: Vec<Tensor>,
    map_dev: Vec<Tensor>,
    slot_maps_dev: Vec<Tensor>,
    map_dirty: Mutex<BTreeMap<(usize, u64), MapRowSnapshot>>,
    /// Keeps staging tensors accessible to `visit_storage` without locking.
    staging_tensors: Vec<Tensor>,
    staging: Mutex<StagingRing>,
}

impl DeviceTableMirror {
    pub(in crate::experts) fn from_parts(
        charges: &Charges,
        policy_host: Vec<Tensor>,
        policy_dev: Vec<Tensor>,
        policy_dirty: Vec<AtomicBool>,
        tier_host: Vec<Option<Tensor>>,
        tier_dev: Vec<Option<Tensor>>,
        tier_dirty: Vec<AtomicBool>,
        map_host: Vec<Tensor>,
        map_dev: Vec<Tensor>,
        slot_maps_dev: Vec<Tensor>,
    ) -> Result<Arc<Self>, WeightImportError> {
        let mut largest_words: u64 = 0;
        let mut total_words: u64 = 0;
        for tier in tier_host.iter().flatten() {
            let words = tier.byte_len() / 4;
            largest_words = largest_words.max(words);
            total_words = total_words.saturating_add(words);
        }
        for map in &map_host {
            let rows = map.byte_len() / (MAP_WORDS * 4);
            let patch_words = rows.saturating_mul(MAP_STAGE);
            if patch_words > 0 {
                largest_words = largest_words.max(MAP_STAGE);
                total_words = total_words.saturating_add(patch_words);
            }
        }
        // Reserve one staging slot for `policy`-only submissions when no tier/map exists so
        // `NativeGraphCompletion` is still retained in the ring without synchronous `.wait()`.
        let ring = StagingRing::open(charges, largest_words.max(1), total_words.max(1))?;
        let staging_tensors: Vec<Tensor> = ring.slots.iter().map(|slot| slot.tensor.clone()).collect();
        Ok(Arc::new(Self {
            device: charges.device().clone(),
            dirty_epoch: AtomicU64::new(1),
            flushed_epoch: AtomicU64::new(0),
            poisoned: AtomicBool::new(false),
            sync_lock: Mutex::new(()),
            policy_host,
            policy_dev,
            policy_dirty,
            tier_host,
            tier_dev,
            tier_dirty,
            map_host,
            map_dev,
            slot_maps_dev,
            map_dirty: Mutex::new(BTreeMap::new()),
            staging_tensors,
            staging: Mutex::new(ring),
        }))
    }

    /// Allocate device-VRAM mirrors for every streamed layer's `policy`,
    /// physical stack's `tier`, and group's `map`, reusing the exact geometry
    /// of `layout`.
    pub(in crate::experts) fn open(
        charges: &Charges,
        plan: &ExpertBankPlan,
        layout: &BankLayout<Tensor>,
    ) -> Result<Arc<Self>, WeightImportError> {
        let alloc = |shape: &[u64]| -> Result<Tensor, WeightImportError> {
            Tensor::zeros(charges, Element::i32(), shape)
                .map_err(|error| WeightImportError::of_allocation(Contract::Words, crate::resources::AllocationError::Tensor(error)))
        };
        let alloc_mirrored = |host: &Tensor| -> Result<Tensor, WeightImportError> {
            Tensor::mirrored(charges, host)
                .map_err(|error| WeightImportError::of_allocation(Contract::Words, crate::resources::AllocationError::Tensor(error)))
        };
        let mut policy_host = Vec::with_capacity(layout.layers.len());
        let mut policy_dev = Vec::with_capacity(layout.layers.len());
        let mut policy_dirty = Vec::with_capacity(layout.layers.len());
        let mut tier_host = Vec::with_capacity(layout.layers.len());
        let mut tier_dev = Vec::with_capacity(layout.layers.len());
        let mut tier_dirty = Vec::with_capacity(layout.layers.len());
        for layer in &layout.layers {
            let p_dev = alloc_mirrored(&layer.policy)?;
            policy_host.push(layer.policy.clone());
            policy_dev.push(p_dev);
            policy_dirty.push(AtomicBool::new(true));
            match &layer.tier {
                Some(tier) => {
                    tier_host.push(Some(tier.clone()));
                    // `BankPart::TierMap` is never bound as a `NodeCondition`, so allocate it as
                    // ordinary writable device storage (`Tensor::zeros`) rather than `mirrored`,
                    // allowing async snapshots from `StagingSlot` rather than racing live host writes.
                    tier_dev.push(Some(alloc(tier.extents())?));
                    tier_dirty.push(AtomicBool::new(true));
                }
                None => {
                    tier_host.push(None);
                    tier_dev.push(None);
                    tier_dirty.push(AtomicBool::new(false));
                }
            }
        }
        let mut map_host = Vec::with_capacity(layout.groups.len());
        let mut map_dev = Vec::with_capacity(layout.groups.len());
        for group in &layout.groups {
            map_host.push(group.map.clone());
            map_dev.push(alloc(group.map.extents())?);
        }
        let mut slot_maps_dev = Vec::with_capacity(plan.layers().len());
        for (index, layer) in plan.layers().iter().enumerate() {
            let home = plan.home(index);
            let slice = map_dev[layer.group]
                .slice_leading(home, home + layer.experts)
                .map_err(|error| format!("a layer's mirrored slot map view failed: {error}"))?;
            slot_maps_dev.push(slice);
        }
        Self::from_parts(
            charges,
            policy_host,
            policy_dev,
            policy_dirty,
            tier_host,
            tier_dev,
            tier_dirty,
            map_host,
            map_dev,
            slot_maps_dev,
        )
    }

    /// Initial full-table sync at bank open (before any step or `LinkMover`
    /// signal runs), publishing initialized `policy`, `tier`, and `map` words
    /// (`MAP_RECORD = -1`, `MAP_STAGE = 0`, `MAP_FROM = 0`, `MAP_UNTIL = 0`).
    pub(in crate::experts) fn sync_initial(&self) -> Result<(), String> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err("device mirror permanently poisoned after unfenced DMA".into());
        }
        let _sync_guard = self.sync_lock.lock().expect("mirror sync lock");
        if self.poisoned.load(Ordering::Acquire) {
            return Err("device mirror permanently poisoned after unfenced DMA".into());
        }
        let target_epoch = self.dirty_epoch.load(Ordering::Acquire);
        let mut runs = Vec::new();
        for (index, flag) in self.policy_dirty.iter().enumerate() {
            flag.store(false, Ordering::Relaxed);
            runs.push(TransferRun {
                source: &self.policy_host[index],
                source_offset: 0,
                destination: &self.policy_dev[index],
                destination_offset: 0,
                bytes: self.policy_host[index].byte_len(),
            });
        }
        for (index, flag) in self.tier_dirty.iter().enumerate() {
            flag.store(false, Ordering::Relaxed);
            if let (Some(src), Some(dst)) = (&self.tier_host[index], &self.tier_dev[index]) {
                runs.push(TransferRun {
                    source: src,
                    source_offset: 0,
                    destination: dst,
                    destination_offset: 0,
                    bytes: src.byte_len(),
                });
            }
        }
        for group in 0..self.map_host.len() {
            runs.push(TransferRun {
                source: &self.map_host[group],
                source_offset: 0,
                destination: &self.map_dev[group],
                destination_offset: 0,
                bytes: self.map_host[group].byte_len(),
            });
        }
        self.map_dirty.lock().expect("mirror map dirty").clear();
        if !runs.is_empty() {
            let completion = match self.device.submit_fill_copies(&runs) {
                Ok(completion) => completion,
                Err(error @ CallError::Unfenced { .. }) => {
                    self.poisoned.store(true, Ordering::Release);
                    return Err(format!("initial device mirror sync unfenced: {error}"));
                }
                Err(error) => return Err(format!("initial device mirror sync failed: {error}")),
            };
            if let Err(error) = completion.wait() {
                self.poisoned.store(true, Ordering::Release);
                return Err(format!("initial device mirror sync wait failed: {error}"));
            }
        }
        self.flushed_epoch.store(target_epoch, Ordering::Release);
        Ok(())
    }

    pub(in crate::experts) fn mark_policy_dirty(&self, layer: usize) {
        self.policy_dirty[layer].store(true, Ordering::Release);
        self.dirty_epoch.fetch_add(1, Ordering::Release);
    }

    pub(in crate::experts) fn mark_tier_dirty(&self, layer_rep: usize) {
        self.tier_dirty[layer_rep].store(true, Ordering::Release);
        self.dirty_epoch.fetch_add(1, Ordering::Release);
    }

    pub(in crate::experts) fn mark_map_dirty(&self, group: usize, global_row: u64, snapshot: MapRowSnapshot) {
        let mut guard = self.map_dirty.lock().expect("mirror map dirty");
        guard.insert((group, global_row), snapshot);
        self.dirty_epoch.fetch_add(1, Ordering::Release);
    }

    /// Flush every dirty host-shadow mutation into device VRAM asynchronously
    /// via `Device::submit_fill_copies` (`NativeQueue::Fill` with automatic
    /// allocation-hazard ordering before subsequent `NativeQueue::Compute`
    /// launches), returning the number of `TransferRun`s submitted (`0` in
    /// steady-state decode with zero locks and zero H2D traffic).
    ///
    /// Incremental `tier` and `map` slices snapshot into `StagingSlot`s under
    /// atomic/tear-free reads so concurrent CPU updates never race with async
    /// DMA. On error, unsubmitted dirty state is restored and `flushed_epoch`
    /// is left untouched so a subsequent retry publishes everything cleanly.
    pub(in crate::experts) fn sync(&self) -> Result<usize, String> {
        self.sync_classified(|runs| match self.device.submit_fill_copies(runs) {
            Ok(completion) => Ok(SyncBatch::from_completion(completion)),
            Err(error @ CallError::Unfenced { .. }) => {
                Err(SyncError::Unfenced(format!("device mirror sync unfenced: {error}")))
            }
            Err(error) => Err(SyncError::Retryable(format!("device mirror sync failed: {error}"))),
        })
        .map_err(SyncError::into_message)
    }

    #[cfg(test)]
    fn sync_with(
        &self,
        mut submit: impl FnMut(&[TransferRun<'_>]) -> Result<SyncBatch, String>,
    ) -> Result<usize, String> {
        self.sync_classified(|runs| submit(runs).map_err(SyncError::Retryable))
            .map_err(SyncError::into_message)
    }

    fn sync_classified(
        &self,
        mut submit: impl FnMut(&[TransferRun<'_>]) -> Result<SyncBatch, SyncError>,
    ) -> Result<usize, SyncError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(SyncError::Unfenced(
                "device mirror permanently poisoned after unfenced DMA".into(),
            ));
        }
        if self.dirty_epoch.load(Ordering::Acquire) == self.flushed_epoch.load(Ordering::Acquire) {
            return Ok(0);
        }
        let _sync_guard = self.sync_lock.lock().expect("mirror sync lock");
        if self.poisoned.load(Ordering::Acquire) {
            return Err(SyncError::Unfenced(
                "device mirror permanently poisoned after unfenced DMA".into(),
            ));
        }
        let target_epoch = self.dirty_epoch.load(Ordering::Acquire);
        if target_epoch == self.flushed_epoch.load(Ordering::Acquire) {
            return Ok(0);
        }

        let mut taken_policies = Vec::new();
        for (index, flag) in self.policy_dirty.iter().enumerate() {
            if flag.swap(false, Ordering::AcqRel) {
                taken_policies.push(index);
            }
        }
        let mut taken_tiers = Vec::new();
        for (index, flag) in self.tier_dirty.iter().enumerate() {
            if flag.swap(false, Ordering::AcqRel) && self.tier_host[index].is_some() && self.tier_dev[index].is_some() {
                taken_tiers.push(index);
            }
        }
        let dirty_entries: Vec<((usize, u64), MapRowSnapshot)> = {
            let mut guard = self.map_dirty.lock().expect("mirror map dirty");
            std::mem::take(&mut *guard).into_iter().collect()
        };

        if taken_policies.is_empty() && taken_tiers.is_empty() && dirty_entries.is_empty() {
            self.flushed_epoch.store(target_epoch, Ordering::Release);
            return Ok(0);
        }

        let restore_dirty = |remaining_policies: &[usize],
                             remaining_tiers: &[usize],
                             remaining_maps: &[((usize, u64), MapRowSnapshot)]| {
            for &index in remaining_policies {
                self.policy_dirty[index].store(true, Ordering::Release);
            }
            for &index in remaining_tiers {
                self.tier_dirty[index].store(true, Ordering::Release);
            }
            if !remaining_maps.is_empty() {
                let mut guard = self.map_dirty.lock().expect("mirror map dirty");
                for &(key, snapshot) in remaining_maps {
                    // Preserve any newer `StampedMap` snapshot published after `sync_with` drained `map_dirty`.
                    guard.entry(key).or_insert(snapshot);
                }
            }
        };

        let mut ring = self.staging.lock().expect("mirror staging ring");
        let cap_words = ring.slot_words_cap();
        let mut submitted_runs = 0usize;
        let mut policy_pos = 0usize;
        let mut tier_pos = 0usize;
        let mut map_pos = 0usize;

        while policy_pos < taken_policies.len() || tier_pos < taken_tiers.len() || map_pos < dirty_entries.len() {
            let slot_idx = match ring.acquire() {
                Ok(idx) => idx,
                Err(error) => {
                    if error.is_unfenced() {
                        self.poisoned.store(true, Ordering::Release);
                    } else {
                        restore_dirty(
                            &taken_policies[policy_pos..],
                            &taken_tiers[tier_pos..],
                            &dirty_entries[map_pos..],
                        );
                    }
                    return Err(error);
                }
            };
            let batch_policy_start = policy_pos;
            let batch_tier_start = tier_pos;
            let batch_map_start = map_pos;
            let mut staged_words = 0usize;
            // (source_offset_bytes, dst_tensor, dst_offset_bytes, bytes)
            let mut staged_ops: Vec<(u64, &Tensor, u64, u64)> = Vec::new();
            let policy_batch_end = taken_policies.len();

            {
                let dst_words = ring.slots[slot_idx]
                    .tensor
                    .shared_words()
                    .map_err(|error| SyncError::Retryable(format!("mirror staging words failed: {error}")))?;

                while tier_pos < taken_tiers.len() {
                    let index = taken_tiers[tier_pos];
                    let src = self.tier_host[index].as_ref().expect("checked above");
                    let dst = self.tier_dev[index].as_ref().expect("checked above");
                    let words_len = (src.byte_len() / 4) as usize;
                    if staged_words > 0 && staged_words + words_len > cap_words {
                        break;
                    }
                    let src_words = src
                        .shared_words()
                        .map_err(|error| SyncError::Retryable(format!("tier host words failed: {error}")))?;
                    for (dst_slot, src_slot) in dst_words[staged_words..staged_words + words_len]
                        .iter()
                        .zip(src_words.iter())
                    {
                        dst_slot.store(src_slot.load(Ordering::Acquire), Ordering::Relaxed);
                    }
                    staged_ops.push(((staged_words as u64) * 4, dst, 0, src.byte_len()));
                    staged_words += words_len;
                    tier_pos += 1;
                }

                while map_pos < dirty_entries.len() {
                    let patch_words = MAP_STAGE as usize;
                    if staged_words > 0 && staged_words + patch_words > cap_words {
                        break;
                    }
                    let ((group, row), snapshot) = dirty_entries[map_pos];
                    let row_word_base = row * MAP_WORDS;
                    let slice = &dst_words[staged_words..staged_words + patch_words];
                    slice[0].store(snapshot.from as u32, Ordering::Relaxed);
                    slice[1].store((snapshot.from >> 32) as u32, Ordering::Relaxed);
                    slice[2].store(snapshot.until as u32, Ordering::Relaxed);
                    slice[3].store((snapshot.until >> 32) as u32, Ordering::Relaxed);
                    slice[4].store(snapshot.record as u32, Ordering::Relaxed);
                    staged_ops.push((
                        (staged_words as u64) * 4,
                        &self.map_dev[group],
                        row_word_base * 4,
                        MAP_HOST_PREFIX_BYTES,
                    ));
                    staged_words += patch_words;
                    map_pos += 1;
                }
            }

            if staged_words > 0 {
                std::sync::atomic::fence(Ordering::Release);
            }

            let staging_tensor = &ring.slots[slot_idx].tensor;
            let mut runs = Vec::with_capacity((policy_batch_end - batch_policy_start) + staged_ops.len());
            for &index in &taken_policies[batch_policy_start..policy_batch_end] {
                runs.push(TransferRun {
                    source: &self.policy_host[index],
                    source_offset: 0,
                    destination: &self.policy_dev[index],
                    destination_offset: 0,
                    bytes: self.policy_host[index].byte_len(),
                });
            }
            for (src_off, dst, dst_off, bytes) in staged_ops {
                runs.push(TransferRun {
                    source: staging_tensor,
                    source_offset: src_off,
                    destination: dst,
                    destination_offset: dst_off,
                    bytes,
                });
            }
            policy_pos = policy_batch_end;

            let batch_count = runs.len();
            let batch = match submit(&runs) {
                Ok(batch) => batch,
                Err(error) => {
                    if error.is_unfenced() {
                        ring.slots[slot_idx].poisoned = true;
                        self.poisoned.store(true, Ordering::Release);
                    } else {
                        restore_dirty(
                            &taken_policies[batch_policy_start..],
                            &taken_tiers[batch_tier_start..],
                            &dirty_entries[batch_map_start..],
                        );
                    }
                    return Err(error);
                }
            };
            let issue_failed = batch.issue_failed;
            ring.slots[slot_idx].inflight = Some(SlotCompletion {
                completion: batch.completion,
                reported_issue_failure: issue_failed,
            });
            if issue_failed {
                restore_dirty(
                    &taken_policies[batch_policy_start..],
                    &taken_tiers[batch_tier_start..],
                    &dirty_entries[batch_map_start..],
                );
                return Err(SyncError::Retryable(
                    "device mirror sync failed after partial submission".into(),
                ));
            }
            submitted_runs += batch_count;
        }

        self.flushed_epoch.store(target_epoch, Ordering::Release);
        Ok(submitted_runs)
    }

    pub(in crate::experts) fn policy_dev(&self, layer: usize) -> &Tensor {
        &self.policy_dev[layer]
    }

    pub(in crate::experts) fn tier_dev(&self, layer_rep: usize) -> Option<&Tensor> {
        self.tier_dev[layer_rep].as_ref()
    }

    pub(in crate::experts) fn map_dev(&self, group: usize) -> &Tensor {
        &self.map_dev[group]
    }

    pub(in crate::experts) fn slot_map_dev(&self, layer: usize) -> &Tensor {
        &self.slot_maps_dev[layer]
    }

    pub(in crate::experts) fn visit_storage(&self, visit: &mut dyn FnMut(&Tensor)) {
        for tensor in &self.policy_dev {
            visit(tensor);
        }
        for tensor in self.tier_dev.iter().flatten() {
            visit(tensor);
        }
        for tensor in &self.map_dev {
            visit(tensor);
        }
        for tensor in &self.staging_tensors {
            visit(tensor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::Words;
    use crate::experts::map::{LandingMap, StampedMap, stage_word};
    use crate::experts::watcher::{MapStep, Steps, UnmapStep};
    use magnitude_kernels::constants::{MAP_FROM, MAP_RECORD, MAP_UNTIL, POLICY_RESOLVED, POLICY_WHOLE, POLICY_WORDS};

    fn cpu_device() -> Device {
        crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap()
    }

    fn make_test_mirror(device: &Device, experts: u64) -> (Arc<DeviceTableMirror>, Words, Words, Words) {
        let charges = Charges::tally(device);
        let policy_host = Words::aligned_cpu_tensor(device, POLICY_WORDS);
        let policy_dev = Tensor::mirrored(&charges, &policy_host).unwrap();
        let tier_host = Words::aligned_cpu_tensor(device, experts);
        let tier_dev = Tensor::zeros(&charges, Element::i32(), &[experts]).unwrap();
        let map_host = Words::aligned_cpu_tensor(device, experts * MAP_WORDS)
            .reshape(&[experts, MAP_WORDS])
            .unwrap();
        let map_dev = Tensor::zeros(&charges, Element::i32(), &[experts, MAP_WORDS]).unwrap();
        let slot_map_dev = map_dev.slice_leading(0, experts).unwrap();
        let policy_w = Words::new(policy_host.clone(), POLICY_WORDS, 0).unwrap();
        let tier_w = Words::new(tier_host.clone(), experts, -1).unwrap();
        let map_w = Words::new(map_host.clone(), experts * MAP_WORDS, 0).unwrap();
        let mirror = DeviceTableMirror::from_parts(
            &charges,
            vec![policy_host],
            vec![policy_dev],
            vec![AtomicBool::new(true)],
            vec![Some(tier_host)],
            vec![Some(tier_dev)],
            vec![AtomicBool::new(true)],
            vec![map_host],
            vec![map_dev],
            vec![slot_map_dev],
        )
        .unwrap();
        (mirror, policy_w, tier_w, map_w)
    }

    fn wait_dev_settled(mirror: &DeviceTableMirror) {
        let mut ring = mirror.staging.lock().unwrap();
        for slot in &mut ring.slots {
            if let Some(done) = slot.inflight.take() {
                done.wait_drained("test mirror wait failed")
                    .map_err(super::SyncError::into_message)
                    .unwrap();
            }
        }
    }

    fn read_i32s(tensor: &Tensor) -> Vec<i32> {
        let bytes = tensor.read_to_host().unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn steady_state_sync_issues_zero_copies_and_dirty_policy_tier_sync_cleanly() {
        let device = cpu_device();
        let (mirror, policy_w, tier_w, _map_w) = make_test_mirror(&device, 4);
        mirror.sync_initial().unwrap();
        assert_eq!(mirror.sync().unwrap(), 0, "steady state after initial sync must issue 0 copies");

        policy_w.store(POLICY_WHOLE as usize, 1);
        mirror.mark_policy_dirty(0);
        assert_eq!(mirror.sync().unwrap(), 1, "only dirty policy layer is copied");
        wait_dev_settled(&mirror);
        assert_eq!(read_i32s(mirror.policy_dev(0))[POLICY_WHOLE as usize], 1);
        assert_eq!(mirror.sync().unwrap(), 0, "subsequent steady-state sync issues 0 copies");

        let tier_landing = LandingMap::tier_mirrored(tier_w, mirror.clone(), 0);
        tier_landing.store(2, Some(7));
        assert_eq!(mirror.sync().unwrap(), 1, "dirty tier stack is copied");
        wait_dev_settled(&mirror);
        assert_eq!(read_i32s(mirror.tier_dev(0).unwrap()), vec![-1, -1, 7, -1]);
        assert_eq!(mirror.sync().unwrap(), 0);
    }

    #[test]
    fn map_dirty_patch_preserves_word5_map_stage_bytes() {
        let device = cpu_device();
        let (mirror, _policy_w, _tier_w, map_w) = make_test_mirror(&device, 4);
        let stamped = StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0);
        mirror.sync_initial().unwrap();

        // Simulate LinkMover Copy-Engine writing word 5 (MAP_STAGE) directly into map_dev for expert 1.
        let ce_stage = stage_word(42, 9);
        let mut dev_words = read_i32s(mirror.map_dev(0));
        dev_words[1 * MAP_WORDS as usize + MAP_STAGE as usize] = ce_stage;
        let bytes: Vec<u8> = dev_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mirror.map_dev(0).clone().write_from_host(&bytes).unwrap();

        // Mutate words 0..5 via StampedMap on host shadow and sync to map_dev.
        stamped.map(1, 5, MapStep::at(10));
        assert_eq!(mirror.sync().unwrap(), 1, "exactly one 20-byte prefix patch for expert 1");
        wait_dev_settled(&mirror);

        let after = read_i32s(mirror.map_dev(0));
        let base = 1 * MAP_WORDS as usize;
        assert_eq!(after[base + MAP_RECORD as usize], 5);
        assert_eq!(
            u64::from(after[base + MAP_FROM as usize] as u32)
                | (u64::from(after[base + MAP_FROM as usize + 1] as u32) << 32),
            10
        );
        assert_eq!(
            u64::from(after[base + MAP_UNTIL as usize] as u32)
                | (u64::from(after[base + MAP_UNTIL as usize + 1] as u32) << 32),
            u64::MAX
        );
        assert_eq!(
            after[base + MAP_STAGE as usize], ce_stage,
            "20-byte host prefix patch must NEVER clobber LinkMover's word 5 (MAP_STAGE)"
        );
    }

    #[test]
    fn unmap_from_with_device_mirror_clamps_until_to_unbegun() {
        let device = cpu_device();
        let (mirror, _policy_w, _tier_w, map_w) = make_test_mirror(&device, 4);
        let stamped = Arc::new(StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0));
        let steps = Arc::new(Steps::new(
            crate::planning::FlightDepth::PIPELINED,
            1,
            crate::experts::exchange::Pulse::new(),
        ));
        // Advance unbegun to step 5 by mapping at step 1 and requesting unmap at step 2 (< unbegun).
        let landing = LandingMap::Bank { map: stamped.clone(), steps: steps.clone() };
        stamped.map(0, 3, MapStep::at(0));
        mirror.sync_initial().unwrap();
        // `steps.unbegun` starts at 1; request unmap at step 0 (< unbegun = 1).
        landing.unmap_from(0, 3, Some(UnmapStep::at(0)));
        assert_eq!(
            stamped.view().until(0),
            1,
            "with a device mirror active, unmap_from must clamp UNTIL to unbegun so in-flight steps q < unbegun cannot see recycled records"
        );
        assert_eq!(mirror.sync().unwrap(), 1);
    }

    #[test]
    fn failed_sync_retains_dirty_snapshot_merges_subsequent_mutation_and_preserves_map_stage() {
        let device = cpu_device();
        let (mirror, policy_w, tier_w, map_w) = make_test_mirror(&device, 4);
        let stamped = StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0);
        mirror.sync_initial().unwrap();

        // Simulate LinkMover Copy-Engine MAP_STAGE writes on experts 0 and 1.
        let ce_stage_0 = stage_word(11, 2) as i32;
        let ce_stage_1 = stage_word(11, 5) as i32;
        let mut init = read_i32s(mirror.map_dev(0));
        init[MAP_STAGE as usize] = ce_stage_0;
        init[MAP_WORDS as usize + MAP_STAGE as usize] = ce_stage_1;
        let bytes: Vec<u8> = init.iter().flat_map(|w| w.to_le_bytes()).collect();
        mirror.map_dev(0).clone().write_from_host(&bytes).unwrap();

        // First batch of mutations: policy, tier[0], and map expert 0.
        policy_w.store(POLICY_WHOLE as usize, 1);
        mirror.mark_policy_dirty(0);
        tier_w.store(0, 17);
        mirror.mark_tier_dirty(0);
        stamped.map(0, 4, MapStep::at(7));

        // Inject a fallible submit/wait error: dirty state must be restored.
        let err = mirror.sync_with(|_| Err("injected fill copy error".into())).unwrap_err();
        assert!(err.contains("injected fill copy error"));

        // Second concurrent/subsequent mutation: tier[1] and map expert 1.
        tier_w.store(1, 29);
        mirror.mark_tier_dirty(0);
        stamped.map(1, 9, MapStep::at(8));

        // Retry must publish BOTH the restored first batch and the second mutation.
        assert_eq!(mirror.sync().unwrap(), 4);
        wait_dev_settled(&mirror);
        assert_eq!(read_i32s(mirror.policy_dev(0))[POLICY_WHOLE as usize], 1);
        let tier_after = read_i32s(mirror.tier_dev(0).unwrap());
        assert_eq!(tier_after[0], 17);
        assert_eq!(tier_after[1], 29);

        let map_after = read_i32s(mirror.map_dev(0));
        assert_eq!(map_after[MAP_RECORD as usize], 4);
        assert_eq!(map_after[MAP_STAGE as usize], ce_stage_0, "retry must preserve CE-owned MAP_STAGE on expert 0");
        assert_eq!(map_after[MAP_WORDS as usize + MAP_RECORD as usize], 9);
        assert_eq!(
            map_after[MAP_WORDS as usize + MAP_STAGE as usize], ce_stage_1,
            "retry must preserve CE-owned MAP_STAGE on expert 1"
        );
        assert_eq!(mirror.sync().unwrap(), 0, "clean steady state after retry");
    }

    #[test]
    fn policy_mirror_syncs_both_whole_and_resolved_transitions() {
        let device = cpu_device();
        let (mirror, policy_w, _tier_w, _map_w) = make_test_mirror(&device, 4);
        mirror.sync_initial().unwrap();

        for (whole, resolved) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
            policy_w.store(POLICY_WHOLE as usize, whole);
            policy_w.store(POLICY_RESOLVED as usize, resolved);
            mirror.mark_policy_dirty(0);
            assert_eq!(mirror.sync().unwrap(), 1);
            wait_dev_settled(&mirror);
            let dev_words = read_i32s(mirror.policy_dev(0));
            assert_eq!(dev_words[POLICY_WHOLE as usize], whole);
            assert_eq!(dev_words[POLICY_RESOLVED as usize], resolved);
        }
    }

    #[test]
    fn async_staging_ring_preserves_snapshot_across_subsequent_host_mutations_and_wraps_cleanly() {
        let device = cpu_device();
        let (mirror, _policy_w, tier_w, map_w) = make_test_mirror(&device, 8);
        let stamped = StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0);
        mirror.sync_initial().unwrap();

        // Capture StagingSlot snapshot values without draining first and mutate host tables right after.
        let mut captured_tier: Vec<(usize, Vec<u32>)> = Vec::new();
        for round in 0..(STAGING_SLOTS * 2 + 3) {
            let val = (round + 1) as i32;
            tier_w.store(round % 8, val);
            mirror.mark_tier_dirty(0);
            stamped.map(round % 8, val as usize, MapStep::at(round as u64 + 1));

            let runs_submitted = mirror
                .sync_with(|runs| {
                    for run in runs {
                        let words = run.source.shared_words().unwrap();
                        let start = (run.source_offset / 4) as usize;
                        let count = (run.bytes / 4) as usize;
                        if run.bytes == 8 * 4 {
                            captured_tier.push((
                                round,
                                words[start..start + count]
                                    .iter()
                                    .map(|w| w.load(Ordering::Relaxed))
                                    .collect(),
                            ));
                        }
                    }
                    let completion = device
                        .submit_fill_copies(runs)
                        .map_err(|error| format!("test fill copy failed: {error}"))?;
                    Ok(SyncBatch::from_completion(completion))
                })
                .unwrap();
            assert_eq!(runs_submitted, 2);

            // Overwrite host shadow IMMEDIATELY before Device::submit_fill_copies completes:
            // previously staged StagingSlot words must remain unaffected.
            tier_w.store(round % 8, -99);
            assert_eq!(captured_tier.last().unwrap().1[round % 8] as i32, val);
        }
        wait_dev_settled(&mirror);
    }

    #[test]
    fn concurrent_steps_and_mirror_sync_never_deadlock_across_lock_orders() {
        let device = cpu_device();
        let (mirror, policy_w, tier_w, map_w) = make_test_mirror(&device, 4);
        let stamped = StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0);
        let steps = Arc::new(Steps::new(
            crate::planning::FlightDepth::PIPELINED,
            1,
            crate::experts::exchange::Pulse::new(),
        ));
        let residency_like = Arc::new(Mutex::new(()));
        mirror.sync_initial().unwrap();

        std::thread::scope(|scope| {
            // Thread A simulates `Residency`: acquires `Residency` -> `Steps::unbegun` -> mutates tables.
            let m_a = Arc::clone(&mirror);
            let s_a = Arc::clone(&steps);
            let r_a = Arc::clone(&residency_like);
            let a = scope.spawn(move || {
                for iter in 0..200 {
                    let _res = r_a.lock().unwrap();
                    s_a.unbegun(|_| {
                        policy_w.store(POLICY_WHOLE as usize, (iter & 1) as i32);
                        m_a.mark_policy_dirty(0);
                    });
                    tier_w.store(iter % 4, iter as i32);
                    m_a.mark_tier_dirty(0);
                    stamped.map(iter % 4, iter + 1, MapStep::at(iter as u64 + 1));
                }
            });

            // Thread B simulates `ExpertBank::begin`: touches `Residency` then calls `mirror.sync()` outside `Steps`.
            let m_b = Arc::clone(&mirror);
            let r_b = Arc::clone(&residency_like);
            let b = scope.spawn(move || {
                for _ in 0..200 {
                    drop(r_b.lock().unwrap());
                    m_b.sync().unwrap();
                }
            });

            // Thread C simulates concurrent `Requests::serve` / `begin` lock checks.
            let s_c = Arc::clone(&steps);
            let c = scope.spawn(move || {
                for _ in 0..200 {
                    let _ = s_c.lending();
                }
            });

            a.join().unwrap();
            b.join().unwrap();
            c.join().unwrap();
        });
        wait_dev_settled(&mirror);
        mirror.sync().unwrap();
        wait_dev_settled(&mirror);
    }

    #[test]
    fn partial_issue_failure_retains_completion_restores_dirty_and_recovers_across_ring_wrap() {
        let device = cpu_device();
        let (mirror, policy_w, tier_w, map_w) = make_test_mirror(&device, 4);
        let stamped = StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0);
        mirror.sync_initial().unwrap();
        let initial_epoch = mirror.flushed_epoch.load(Ordering::Acquire);

        policy_w.store(POLICY_WHOLE as usize, 1);
        mirror.mark_policy_dirty(0);
        tier_w.store(0, 42);
        mirror.mark_tier_dirty(0);
        stamped.map(0, 7, MapStep::at(12));

        let err = mirror
            .sync_with(|runs| {
                // Submit only the prefix run to model a partially-committed CUDA fill copy batch.
                let completion = device
                    .submit_fill_copies(&runs[..1])
                    .map_err(|error| format!("prefix fill copy failed: {error}"))?;
                Ok(SyncBatch { completion, issue_failed: true })
            })
            .unwrap_err();
        assert!(err.contains("partial submission"), "unexpected error: {err}");
        assert_eq!(
            mirror.flushed_epoch.load(Ordering::Acquire),
            initial_epoch,
            "partial issue failure must not advance flushed_epoch"
        );
        {
            let ring = mirror.staging.lock().unwrap();
            let slot = ring.slots[0]
                .inflight
                .as_ref()
                .expect("slot 0 must retain submitted prefix completion");
            assert!(slot.reported_issue_failure);
        }
        assert!(mirror.policy_dirty[0].load(Ordering::Acquire));
        assert!(mirror.tier_dirty[0].load(Ordering::Acquire));
        assert_eq!(
            mirror.map_dirty.lock().unwrap().get(&(0, 0)),
            Some(&MapRowSnapshot { from: 12, until: u64::MAX, record: 7 })
        );

        // Retry with clean `sync()` advances to slot 1 and publishes restored dirty state.
        assert_eq!(mirror.sync().unwrap(), 3);
        wait_dev_settled(&mirror);
        assert_eq!(read_i32s(mirror.policy_dev(0))[POLICY_WHOLE as usize], 1);
        assert_eq!(read_i32s(mirror.tier_dev(0).unwrap())[0], 42);
        let map_after = read_i32s(mirror.map_dev(0));
        assert_eq!(map_after[MAP_RECORD as usize], 7);
        assert_eq!(
            u64::from(map_after[MAP_FROM as usize] as u32)
                | (u64::from(map_after[MAP_FROM as usize + 1] as u32) << 32),
            12
        );
        assert_eq!(mirror.sync().unwrap(), 0);

        // Drive another full ring of dirty syncs without manual `wait_dev_settled` so slot 0 wraps
        // back into `StagingRing::acquire` via `wait_drained` cleanly.
        for iter in 0..(STAGING_SLOTS + 2) {
            stamped.map(0, 10 + iter, MapStep::at(20 + iter as u64));
            assert_eq!(mirror.sync().unwrap(), 1);
        }
        wait_dev_settled(&mirror);
        let final_map = read_i32s(mirror.map_dev(0));
        assert_eq!(final_map[MAP_RECORD as usize], 10 + (STAGING_SLOTS + 1) as i32);
        assert_eq!(mirror.sync().unwrap(), 0);
    }

    #[test]
    fn concurrent_map_writes_and_mirror_sync_never_publish_torn_row_snapshot() {
        struct SetTrueOnDrop<'a>(&'a AtomicBool);
        impl Drop for SetTrueOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let device = cpu_device();
        let (mirror, _policy_w, _tier_w, map_w) = make_test_mirror(&device, 4);
        let stamped = Arc::new(StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0));
        mirror.sync_initial().unwrap();
        let writer_started = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let syncer_exited = Arc::new(AtomicBool::new(false));
        let sync_iters = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        std::thread::scope(|scope| {
            let s_writer = Arc::clone(&stamped);
            let started_w = Arc::clone(&writer_started);
            let done_w = Arc::clone(&finished);
            let exited_w = Arc::clone(&syncer_exited);
            let iters_w = Arc::clone(&sync_iters);
            let writer = scope.spawn(move || {
                let _stop_syncer = SetTrueOnDrop(&done_w);
                started_w.store(true, Ordering::Release);
                for target_syncs in 1..=24usize {
                    let mut spins = 0usize;
                    while !exited_w.load(Ordering::Acquire)
                        && iters_w.load(Ordering::Acquire) < target_syncs
                        && spins < 8_000
                    {
                        s_writer.map(0, 5, MapStep::at(1_000));
                        s_writer.map(0, 2, MapStep::at(0));
                        s_writer.unmap(0, UnmapStep::at(0));
                        spins += 1;
                        if spins % 16 == 0 {
                            std::thread::yield_now();
                        }
                    }
                    if exited_w.load(Ordering::Acquire)
                        || iters_w.load(Ordering::Acquire) < target_syncs
                    {
                        break;
                    }
                }
            });

            let m_syncer = Arc::clone(&mirror);
            let started_s = Arc::clone(&writer_started);
            let done_s = Arc::clone(&finished);
            let exited_s = Arc::clone(&syncer_exited);
            let iters_s = Arc::clone(&sync_iters);
            let syncer = scope.spawn(move || {
                let _stop_writer = SetTrueOnDrop(&exited_s);
                while !done_s.load(Ordering::Acquire) && !started_s.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                while !done_s.load(Ordering::Acquire) {
                    let count = m_syncer
                        .sync_with(|runs| {
                            for run in runs {
                                if run.bytes == MAP_HOST_PREFIX_BYTES {
                                    let words = run.source.shared_words().unwrap();
                                    let base = (run.source_offset / 4) as usize;
                                    let w0 = words[base].load(Ordering::Relaxed);
                                    let w1 = words[base + 1].load(Ordering::Relaxed);
                                    let w2 = words[base + 2].load(Ordering::Relaxed);
                                    let w3 = words[base + 3].load(Ordering::Relaxed);
                                    let w4 = words[base + 4].load(Ordering::Relaxed);
                                    let from = u64::from(w0) | (u64::from(w1) << 32);
                                    let until = u64::from(w2) | (u64::from(w3) << 32);
                                    let record = w4 as i32;
                                    assert!(
                                        (from == 1_000 && until == u64::MAX && record == 5)
                                            || (from == 0 && until == u64::MAX && record == 2)
                                            || (from == 0 && until == 0 && record == 2),
                                        "observed torn map snapshot: from={from} until={until} record={record}"
                                    );
                                }
                            }
                            let completion = device
                                .submit_fill_copies(runs)
                                .map_err(|error| format!("test fill copy failed: {error}"))?;
                            Ok(SyncBatch::from_completion(completion))
                        })
                        .unwrap();
                    if count > 0 {
                        iters_s.fetch_add(1, Ordering::Release);
                    }
                }
            });

            writer.join().unwrap();
            syncer.join().unwrap();
        });

        assert!(sync_iters.load(Ordering::Acquire) >= 12);
        let _ = mirror.sync().unwrap();
        wait_dev_settled(&mirror);
        assert_eq!(mirror.sync().unwrap(), 0);
        let final_map = read_i32s(mirror.map_dev(0));
        assert_eq!(final_map[MAP_FROM as usize], 0);
        assert_eq!(final_map[MAP_FROM as usize + 1], 0);
        assert_eq!(final_map[MAP_UNTIL as usize], 0);
        assert_eq!(final_map[MAP_UNTIL as usize + 1], 0);
        assert_eq!(final_map[MAP_RECORD as usize], 2);
    }

    #[test]
    fn unfenced_sync_and_unproven_drain_poison_mirror_and_slot_preventing_reuse() {
        let device = cpu_device();
        let (mirror, _policy_w, _tier_w, map_w) = make_test_mirror(&device, 4);
        let stamped = StampedMap::new_mirrored(map_w, MapMirror::new(mirror.clone(), 0, 0), 0);
        mirror.sync_initial().unwrap();

        // Populate slot 0 with an in-flight completion so `StagingRing::acquire` must drain it.
        stamped.map(0, 7, MapStep::at(10));
        assert_eq!(mirror.sync().unwrap(), 1);
        assert!(mirror.staging.lock().unwrap().slots[0].inflight.is_some());

        // An unproven wait failure during `acquire_with` must keep the slot poisoned
        // rather than clearing `inflight` and returning the slot for reuse.
        {
            let mut ring = mirror.staging.lock().unwrap();
            ring.cursor = 0;
            let err = ring
                .acquire_with(|done| {
                    super::SlotCompletion::classify_wait(
                        done.reported_issue_failure,
                        "synthetic drain wait failure",
                        Err(CallError::Execution(
                            seismic::ExecutionError::SynchronizationFailed(
                                "synthetic unproven wait".into(),
                            ),
                        )),
                    )
                })
                .err()
                .expect("unproven drain wait failure must error");
            assert!(err.is_unfenced());
            assert!(
                ring.slots[0].poisoned,
                "failed drain must leave staging slot permanently poisoned"
            );
            assert!(ring.slots[0].inflight.is_none());
            // Poisoning all remaining slots must reject future acquires cleanly.
            for slot in &mut ring.slots {
                slot.poisoned = true;
            }
            let exhausted = ring.acquire().err().expect("all-poisoned ring must reject acquire");
            assert!(exhausted.is_unfenced());
        }

        // Fresh mirror hitting `CallError::Unfenced` poisons both slot and mirror so
        // later retries never mutate staging words or submit behind unfenced DMA.
        let (mirror2, policy_w2, _tier_w2, map_w2) = make_test_mirror(&device, 4);
        let stamped2 = StampedMap::new_mirrored(map_w2, MapMirror::new(mirror2.clone(), 0, 0), 0);
        mirror2.sync_initial().unwrap();
        stamped2.map(0, 3, MapStep::at(5));
        let sentinel = 0x55AA_1234u32;
        mirror2.staging.lock().unwrap().slots[0].tensor.shared_words().unwrap()[0]
            .store(sentinel, Ordering::Relaxed);
        let err = mirror2
            .sync_classified(|_| Err(super::SyncError::Unfenced("synthetic CallError::Unfenced".into())))
            .err()
            .expect("unfenced submit must fail");
        assert!(err.is_unfenced());
        assert!(mirror2.poisoned.load(Ordering::Acquire));
        assert!(mirror2.staging.lock().unwrap().slots[0].poisoned);

        // Subsequent mutations & `sync()` / `sync_initial()` reject immediately without
        // touching staging `shared_words()` or invoking submit.
        policy_w2.store(POLICY_WHOLE as usize, 1);
        mirror2.mark_policy_dirty(0);
        let mut called = false;
        let retry_err = mirror2
            .sync_with(|_| {
                called = true;
                unreachable!("poisoned mirror must not call submit")
            })
            .unwrap_err();
        assert!(retry_err.contains("poisoned"));
        assert!(!called);
        assert!(mirror2.sync().unwrap_err().contains("poisoned"));
        assert!(mirror2.sync_initial().unwrap_err().contains("poisoned"));
    }
}
