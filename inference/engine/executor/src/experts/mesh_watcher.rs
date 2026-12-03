//! Single-publisher `MeshWatcher` protocol and rank-0 draft-window prefetch
//! scheduler.
//!
//! - **Single-publisher routing**: Only rank `0` ([`PUBLISHER_RANK`]) publishes
//!   route requests to [`MeshWatcher`], eliminating `P×` duplicate host work.
//!   [`MeshWatcher`] resolves each pick once into `(owner_rank, slot_id)` and
//!   publishes the packed entries into a lock-free [`SharedRouteTable`]
//!   (`Release`/`Acquire` per flight slot) readable concurrently by all `P`
//!   peer ranks.
//! - **Draft-window prefetch (`D(g)`)**: While rank `0` runs token drafting for
//!   `draft_window_seconds`, peer GPUs `1..P` and the shared SSD are idle.
//!   [`schedule_draft_window_prefetch`] packs high-probability next-pass
//!   experts into the idle peer GPU links and SSD within `D(g)` at zero GPU
//!   cost.

use super::mesh_bank::{ExpertKey, MeshExpertBank, MAX_MESH_RANKS};
use super::mesh_dispatch::{balance_step_picks, RoutedPick, StepBalance};
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

/// The sole peer GPU rank authorized to publish route requests to [`MeshWatcher`].
pub const PUBLISHER_RANK: usize = 0;

/// Resolved location of one routed pick published in [`SharedRouteTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResolvedLocation {
    /// Expert is resident in Tier-0 VRAM on `owner_rank` at `slot_id`.
    Tier0 { owner_rank: u8, slot_id: u32 },
    /// Expert missed Tier-0 and is held in the shared host tier at `tier_slot`.
    HostTier { tier_slot: u32 },
    /// Expert missed Tier-0 and is assigned to the shared host CPU site.
    CpuSite { tier_slot: u32 },
    /// Expert missed both Tier-0 and host tier and must be served from the
    /// backing file tier (NVMe / SSD).
    FileTier,
    /// Pick is genuinely absent / masked out (`-1`).
    Absent,
}

const TAG_ABSENT: u64 = 0;
const TAG_TIER0: u64 = 1;
const TAG_HOST_TIER: u64 = 2;
const TAG_CPU_SITE: u64 = 3;
const TAG_FILE_TIER: u64 = 4;

/// Pack a [`ResolvedLocation`] into one 64-bit atomic word for shared-memory
/// publication across all `P` peer ranks.
#[inline]
pub const fn pack_location(loc: ResolvedLocation) -> u64 {
    match loc {
        ResolvedLocation::Absent => TAG_ABSENT << 40,
        ResolvedLocation::Tier0 { owner_rank, slot_id } => {
            (TAG_TIER0 << 40) | ((owner_rank as u64) << 32) | (slot_id as u64)
        }
        ResolvedLocation::HostTier { tier_slot } => (TAG_HOST_TIER << 40) | (tier_slot as u64),
        ResolvedLocation::CpuSite { tier_slot } => (TAG_CPU_SITE << 40) | (tier_slot as u64),
        ResolvedLocation::FileTier => TAG_FILE_TIER << 40,
    }
}

/// Unpack a 64-bit atomic word read from [`SharedRouteTable`].
#[inline]
pub fn unpack_location(word: u64) -> ResolvedLocation {
    let tag = (word >> 40) & 0x7;
    let owner_rank = ((word >> 32) & 0xff) as u8;
    let slot_id = (word & 0xffff_ffff) as u32;
    match tag {
        TAG_ABSENT => ResolvedLocation::Absent,
        TAG_TIER0 => ResolvedLocation::Tier0 { owner_rank, slot_id },
        TAG_HOST_TIER => ResolvedLocation::HostTier { tier_slot: slot_id },
        TAG_CPU_SITE => ResolvedLocation::CpuSite { tier_slot: slot_id },
        TAG_FILE_TIER => ResolvedLocation::FileTier,
        _ => panic!("invariant violated: unknown packed route tag {tag}"),
    }
}

/// Error returned when reading a flight slot from [`SharedRouteTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    /// No snapshot for `step` has been published yet.
    NotPublished,
    /// A write for `<= step` is currently in progress on this modulo slot
    /// (odd seqlock generation); the caller should retry.
    InProgress,
    /// The modulo flight slot was overwritten by a newer flight (`> step`)
    /// before this reader finished copying `step`'s snapshot.
    Expired,
}

/// One published routing table entry pairing its canonical `(row, pick, expert)`
/// identity with its [`ResolvedLocation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PublishedPick {
    pub pick: RoutedPick,
    pub location: ResolvedLocation,
}

/// One flight slot in [`SharedRouteTable`], protected by a single-writer
/// seqlock (`seq` odd while writing, even when stable).
struct RouteFlightSlot {
    /// Seqlock generation: `0` = never written, odd = write in progress,
    /// even (> 0) = coherent published snapshot.
    seq: AtomicU64,
    /// Step sequence of the published snapshot (`0` = never published).
    published_step: AtomicU64,
    layer: AtomicU32,
    entry_count: AtomicU32,
    entries: Vec<AtomicU64>,
    entry_rows: Vec<AtomicU32>,
    entry_picks: Vec<AtomicU32>,
    entry_experts: Vec<AtomicU32>,
}

impl RouteFlightSlot {
    fn new(max_entries: usize) -> Self {
        let entries = (0..max_entries).map(|_| AtomicU64::new(0)).collect();
        let entry_rows = (0..max_entries).map(|_| AtomicU32::new(0)).collect();
        let entry_picks = (0..max_entries).map(|_| AtomicU32::new(0)).collect();
        let entry_experts = (0..max_entries).map(|_| AtomicU32::new(0)).collect();
        Self {
            seq: AtomicU64::new(0),
            published_step: AtomicU64::new(0),
            layer: AtomicU32::new(0),
            entry_count: AtomicU32::new(0),
            entries,
            entry_rows,
            entry_picks,
            entry_experts,
        }
    }
}

/// Lock-free shared routing table written by one exclusive rank-0
/// [`RoutePublisher`] and read coherently by all `P` peer GPU ranks via a
/// per-slot seqlock.
pub struct SharedRouteTable {
    flight: usize,
    max_entries: usize,
    slots: Vec<RouteFlightSlot>,
}

impl SharedRouteTable {
    pub fn new(flight: usize, max_entries: usize) -> Self {
        assert!(flight > 0, "invariant violated: SharedRouteTable flight must be > 0");
        assert!(max_entries > 0, "invariant violated: SharedRouteTable max_entries must be > 0");
        let slots = (0..flight).map(|_| RouteFlightSlot::new(max_entries)).collect();
        Self { flight, max_entries, slots }
    }

    #[inline]
    pub fn flight(&self) -> usize {
        self.flight
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Publish resolved locations with canonical `(row, pick, expert)`
    /// identities for `step` (must be `> 0`) and `layer`.
    /// Caller must hold the exclusive [`RoutePublisher`] handle.
    fn publish_entries(&self, step: u64, layer: u32, entries: &[PublishedPick]) {
        self.publish_entries_inner(step, layer, entries, || {});
    }

    #[cfg(test)]
    pub(crate) fn publish_with_hook(
        &self,
        step: u64,
        layer: u32,
        locations: &[ResolvedLocation],
        on_in_progress: impl FnOnce(),
    ) {
        let entries: Vec<PublishedPick> = locations
            .iter()
            .enumerate()
            .map(|(i, &location)| PublishedPick {
                pick: RoutedPick::with_pick(0, i as u32, 0),
                location,
            })
            .collect();
        self.publish_entries_inner(step, layer, &entries, on_in_progress);
    }

    fn publish_entries_inner(
        &self,
        step: u64,
        layer: u32,
        entries: &[PublishedPick],
        on_in_progress: impl FnOnce(),
    ) {
        assert!(step > 0, "invariant violated: step sequence must be > 0");
        assert!(
            entries.len() <= self.max_entries,
            "invariant violated: {} route entries exceed table capacity {}",
            entries.len(),
            self.max_entries
        );
        let slot = &self.slots[(step as usize) % self.flight];
        let old_seq = slot.seq.load(Ordering::Relaxed);
        debug_assert_eq!(
            old_seq & 1,
            0,
            "invariant violated: concurrent publish detected on seqlock"
        );
        // Enter write section (odd generation) before touching any payload word.
        slot.seq.store(old_seq + 1, Ordering::Relaxed);
        fence(Ordering::Release);

        slot.published_step.store(step, Ordering::Release);
        slot.layer.store(layer, Ordering::Relaxed);
        slot.entry_count.store(entries.len() as u32, Ordering::Relaxed);
        for (i, entry) in entries.iter().enumerate() {
            slot.entries[i].store(pack_location(entry.location), Ordering::Relaxed);
            slot.entry_rows[i].store(entry.pick.row, Ordering::Relaxed);
            slot.entry_picks[i].store(entry.pick.pick, Ordering::Relaxed);
            slot.entry_experts[i].store(entry.pick.expert, Ordering::Relaxed);
        }

        on_in_progress();

        // Complete write section (even generation) with release semantics.
        slot.seq.store(old_seq + 2, Ordering::Release);
    }

    /// Read a coherent snapshot of the resolved table for `step` (locations only).
    pub fn read(&self, step: u64) -> Result<(u32, Vec<ResolvedLocation>), ReadError> {
        let (layer, entries) = self.read_entries_inner(step, || {})?;
        Ok((layer, entries.into_iter().map(|e| e.location).collect()))
    }

    /// Read a coherent snapshot of the resolved table for `step`, preserving
    /// every published entry's canonical `(row, pick, expert)` identity.
    pub fn read_entries(&self, step: u64) -> Result<(u32, Vec<PublishedPick>), ReadError> {
        self.read_entries_inner(step, || {})
    }

    #[cfg(test)]
    pub(crate) fn read_with_hook(
        &self,
        step: u64,
        on_after_tag: impl FnOnce(),
    ) -> Result<(u32, Vec<ResolvedLocation>), ReadError> {
        let (layer, entries) = self.read_entries_inner(step, on_after_tag)?;
        Ok((layer, entries.into_iter().map(|e| e.location).collect()))
    }

    fn read_entries_inner(
        &self,
        step: u64,
        on_after_tag: impl FnOnce(),
    ) -> Result<(u32, Vec<PublishedPick>), ReadError> {
        if step == 0 {
            return Err(ReadError::NotPublished);
        }
        let slot = &self.slots[(step as usize) % self.flight];
        let seq1 = slot.seq.load(Ordering::Acquire);
        if seq1 == 0 {
            return Err(ReadError::NotPublished);
        }
        if (seq1 & 1) != 0 {
            // A write is actively in progress on this modulo slot: only
            // classify as Expired once a newer flight (> step) has claimed it;
            // an in-progress write for `<= step` is retryable (`InProgress`).
            let cur = slot.published_step.load(Ordering::Acquire);
            return if cur > step {
                Err(ReadError::Expired)
            } else {
                Err(ReadError::InProgress)
            };
        }

        let observed_step = slot.published_step.load(Ordering::Relaxed);
        if observed_step < step {
            return Err(ReadError::NotPublished);
        }
        if observed_step > step {
            return Err(ReadError::Expired);
        }

        on_after_tag();

        let layer = slot.layer.load(Ordering::Relaxed);
        let count = (slot.entry_count.load(Ordering::Relaxed) as usize).min(self.max_entries);
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let location = unpack_location(slot.entries[i].load(Ordering::Relaxed));
            let row = slot.entry_rows[i].load(Ordering::Relaxed);
            let pick = slot.entry_picks[i].load(Ordering::Relaxed);
            let expert = slot.entry_experts[i].load(Ordering::Relaxed);
            out.push(PublishedPick {
                pick: RoutedPick::with_pick(row, pick, expert),
                location,
            });
        }

        fence(Ordering::Acquire);
        let seq2 = slot.seq.load(Ordering::Acquire);
        if seq2 != seq1 {
            return Err(ReadError::Expired);
        }
        Ok((layer, out))
    }
}

/// One layer's routing request published strictly by rank `0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshRouteRequest {
    pub step: u64,
    pub layer: u32,
    pub rows: u32,
    pub picks: Vec<RoutedPick>,
}

/// Summary returned after [`RoutePublisher::resolve_and_publish`] resolves a
/// request and writes the shared table.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedStepSummary {
    pub step: u64,
    pub layer: u32,
    pub balance: StepBalance,
    pub tier0_hits: usize,
    pub host_tier_hits: usize,
    pub cpu_sited: usize,
    pub file_misses: usize,
}

/// Single-publisher multi-GPU watcher coordinator.
///
/// Only rank `0` can claim the exclusive [`RoutePublisher`] to publish
/// requests (at most one active handle at a time, released on drop); all `P`
/// ranks obtain a [`RouteReader`] over the same [`SharedRouteTable`].
pub struct MeshWatcher {
    num_ranks: usize,
    table: Arc<SharedRouteTable>,
    publisher_claimed: AtomicBool,
    requests_published: AtomicU64,
    requests_resolved: AtomicU64,
}

impl MeshWatcher {
    pub fn new(num_ranks: usize, flight: usize, max_entries: usize) -> Self {
        assert!(
            (1..=MAX_MESH_RANKS).contains(&num_ranks),
            "invariant violated: MeshWatcher requires 1..={MAX_MESH_RANKS} ranks, got {num_ranks}"
        );
        Self {
            num_ranks,
            table: Arc::new(SharedRouteTable::new(flight, max_entries)),
            publisher_claimed: AtomicBool::new(false),
            requests_published: AtomicU64::new(0),
            requests_resolved: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn num_ranks(&self) -> usize {
        self.num_ranks
    }

    #[inline]
    pub fn table(&self) -> &Arc<SharedRouteTable> {
        &self.table
    }

    #[inline]
    pub fn requests_published(&self) -> u64 {
        self.requests_published.load(Ordering::Acquire)
    }

    #[inline]
    pub fn requests_resolved(&self) -> u64 {
        self.requests_resolved.load(Ordering::Acquire)
    }

    /// Claim the exclusive single-publisher handle for `rank`.
    ///
    /// Returns `Some(RoutePublisher)` **only** for `rank == PUBLISHER_RANK` (0)
    /// when no publisher handle is currently live, and `None` for every peer
    /// rank `1..P` or if a rank-0 publisher is already active. Dropping the
    /// handle releases the exclusive claim.
    pub fn publisher(&self, rank: usize) -> Option<RoutePublisher<'_>> {
        assert!(rank < self.num_ranks, "invariant violated: rank {rank} >= {}", self.num_ranks);
        if rank != PUBLISHER_RANK {
            return None;
        }
        self.publisher_claimed
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| RoutePublisher { watcher: self })
    }

    /// Obtain a shared-table reader handle for any rank `0..P`.
    pub fn reader(&self, rank: usize) -> RouteReader<'_> {
        assert!(rank < self.num_ranks, "invariant violated: rank {rank} >= {}", self.num_ranks);
        RouteReader { rank: rank as u8, table: &self.table }
    }
}

/// Exclusive rank-0-only publisher handle into [`MeshWatcher`].
pub struct RoutePublisher<'a> {
    watcher: &'a MeshWatcher,
}

impl Drop for RoutePublisher<'_> {
    fn drop(&mut self) {
        self.watcher.publisher_claimed.store(false, Ordering::Release);
    }
}

impl RoutePublisher<'_> {
    /// Resolve `req` once across `bank` (using deterministic overlap balancing
    /// with `rates` and `row_cost_ratio`), classify misses via `host_lookup`
    /// and `cpu_assigned`, and publish the packed `(owner_rank, slot_id)` table
    /// for all `P` ranks to read.
    pub fn resolve_and_publish(
        &self,
        req: &MeshRouteRequest,
        bank: &MeshExpertBank,
        rates: &[f64],
        row_cost_ratio: f64,
        host_lookup: impl Fn(ExpertKey) -> Option<u32>,
        cpu_assigned: impl Fn(ExpertKey) -> bool,
    ) -> ResolvedStepSummary {
        assert_eq!(
            bank.num_ranks(),
            self.watcher.num_ranks,
            "invariant violated: MeshExpertBank rank count ({}) != MeshWatcher ({})",
            bank.num_ranks(),
            self.watcher.num_ranks
        );
        self.watcher.requests_published.fetch_add(1, Ordering::Relaxed);

        let masks = bank.layer_residency(req.layer as usize);
        let balance = balance_step_picks(&req.picks, masks, rates, row_cost_ratio);

        let mut resolved = Vec::with_capacity(req.picks.len());
        let (mut tier0_hits, mut host_tier_hits, mut cpu_sited, mut file_misses) = (0, 0, 0, 0);

        for &pick in &req.picks {
            let key = ExpertKey::new(req.layer, pick.expert);
            let loc = if let Some(owner_rank) = balance.rank_of(pick.expert) {
                let slot_id = bank
                    .location_on(key, owner_rank as usize)
                    .expect("invariant violated: balanced rank must hold expert slot");
                tier0_hits += 1;
                ResolvedLocation::Tier0 { owner_rank, slot_id }
            } else if let Some(tier_slot) = host_lookup(key) {
                if cpu_assigned(key) {
                    cpu_sited += 1;
                    ResolvedLocation::CpuSite { tier_slot }
                } else {
                    host_tier_hits += 1;
                    ResolvedLocation::HostTier { tier_slot }
                }
            } else {
                file_misses += 1;
                ResolvedLocation::FileTier
            };
            resolved.push(PublishedPick {
                pick,
                location: loc,
            });
        }

        self.watcher.table.publish_entries(req.step, req.layer, &resolved);
        self.watcher.requests_resolved.fetch_add(1, Ordering::Release);

        ResolvedStepSummary {
            step: req.step,
            layer: req.layer,
            balance,
            tier0_hits,
            host_tier_hits,
            cpu_sited,
            file_misses,
        }
    }
}

/// Peer-rank reader handle into [`SharedRouteTable`].
pub struct RouteReader<'a> {
    rank: u8,
    table: &'a SharedRouteTable,
}

impl RouteReader<'_> {
    #[inline]
    pub fn rank(&self) -> u8 {
        self.rank
    }

    /// Read a coherent snapshot of the full resolved routing table for `step`
    /// (locations only).
    pub fn read_step(&self, step: u64) -> Result<(u32, Vec<ResolvedLocation>), ReadError> {
        self.table.read(step)
    }

    /// Read a coherent snapshot of the full resolved routing table for `step`,
    /// preserving each entry's canonical `(row, pick, expert)` identity.
    pub fn read_step_entries(&self, step: u64) -> Result<(u32, Vec<PublishedPick>), ReadError> {
        self.table.read_entries(step)
    }

    /// Read only the `(pick_index, slot_id)` entries assigned to `self.rank`
    /// in Tier-0 for `step`.
    pub fn read_local_tier0_picks(&self, step: u64) -> Result<Vec<(usize, u32)>, ReadError> {
        let (_, entries) = self.table.read(step)?;
        let local = entries
            .into_iter()
            .enumerate()
            .filter_map(|(idx, loc)| match loc {
                ResolvedLocation::Tier0 { owner_rank, slot_id } if owner_rank == self.rank => {
                    Some((idx, slot_id))
                }
                _ => None,
            })
            .collect();
        Ok(local)
    }
}

/// Source tier of a candidate expert eligible for draft-window prefetch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrefetchSource {
    /// Already resident in host RAM (needs peer GPU PCIe link + host memory).
    HostTier,
    /// Only on SSD (needs drive + host memory + peer GPU PCIe link).
    Drive,
}

/// Candidate next-pass expert considered for staging during rank-0 token
/// drafting `D(g)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefetchCandidate {
    pub key: ExpertKey,
    /// Calibrated probability (`0.0..=1.0`) that the next verify pass uses `key`.
    pub probability: f64,
    pub source: PrefetchSource,
    /// Optional preferred target GPU rank (`None` = pick peer rank with most
    /// remaining link slack, preferring idle ranks `1..P` first).
    pub preferred_rank: Option<usize>,
}

/// Resource rates and idle budget of one rank-0 token-drafting window `D(g)`.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftPrefetchWindow {
    /// Duration `D(g)` of the rank-0 drafting phase (seconds).
    pub window_seconds: f64,
    /// Minimum calibrated probability to admit a speculative prefetch.
    pub min_admission_prob: f64,
    /// Seconds to read one expert from the shared SSD (`b / P_drive`).
    pub drive_expert_seconds: f64,
    /// Seconds of shared host-memory (DDR5) traffic per prefetched expert.
    pub host_memory_expert_seconds: f64,
    /// Per-rank seconds to transfer one expert over GPU `g`'s PCIe link (`len == P`).
    pub link_expert_seconds: Vec<f64>,
    /// Pre-existing link busy time on rank `0` during drafting (e.g. `0.0` when
    /// draft model is resident on rank `0`, or `window_seconds` if rank `0`'s
    /// link is unavailable).
    pub rank0_link_busy_seconds: f64,
}

/// One expert scheduled for staging during the rank-0 draft window `D(g)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScheduledPrefetch {
    pub key: ExpertKey,
    pub target_rank: u8,
    pub source: PrefetchSource,
    pub probability: f64,
}

/// Schedule of next-pass experts staged into idle peer GPU links and SSD during
/// rank-0 token drafting `D(g)` at zero GPU compute cost.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftPrefetchSchedule {
    pub items: Vec<ScheduledPrefetch>,
    pub drive_used_seconds: f64,
    pub host_memory_used_seconds: f64,
    pub per_rank_link_used_seconds: Vec<f64>,
    pub expected_misses_saved: f64,
}

/// Schedule next-pass expert prefetches into idle peer GPU links (`1..P`, plus
/// rank `0` if it has link slack) and the shared SSD during rank-0 token
/// drafting `D(g)`.
pub fn schedule_draft_window_prefetch(
    window: &DraftPrefetchWindow,
    bank: &MeshExpertBank,
    candidates: &[PrefetchCandidate],
) -> DraftPrefetchSchedule {
    let num_ranks = window.link_expert_seconds.len();
    assert_eq!(
        num_ranks,
        bank.num_ranks(),
        "invariant violated: DraftPrefetchWindow rank count ({num_ranks}) != bank ({})",
        bank.num_ranks()
    );
    assert!(
        window.window_seconds.is_finite() && window.window_seconds >= 0.0,
        "invariant violated: window_seconds must be finite and >= 0"
    );
    assert!(
        window.link_expert_seconds.iter().all(|&t| t.is_finite() && t > 0.0),
        "invariant violated: link_expert_seconds must be finite and positive"
    );

    let mut per_rank_link_used = vec![0.0f64; num_ranks];
    per_rank_link_used[0] = window.rank0_link_busy_seconds.min(window.window_seconds);

    if window.window_seconds == 0.0 || candidates.is_empty() {
        return DraftPrefetchSchedule {
            items: Vec::new(),
            drive_used_seconds: 0.0,
            host_memory_used_seconds: 0.0,
            per_rank_link_used_seconds: per_rank_link_used,
            expected_misses_saved: 0.0,
        };
    }

    // Filter to non-resident candidates clearing the admission probability bar,
    // sorted descending by probability (highest expected miss reduction first).
    let mut ranked: Vec<PrefetchCandidate> = candidates
        .iter()
        .copied()
        .filter(|c| {
            c.probability.is_finite()
                && c.probability >= window.min_admission_prob
                && !bank.residency(c.key).is_resident()
        })
        .collect();
    ranked.sort_by(|a, b| b.probability.total_cmp(&a.probability).then_with(|| a.key.cmp(&b.key)));

    let mut items = Vec::new();
    let mut drive_used = 0.0f64;
    let mut host_mem_used = 0.0f64;
    let mut expected_saved = 0.0f64;

    for cand in ranked {
        let drive_cost = match cand.source {
            PrefetchSource::Drive => window.drive_expert_seconds,
            PrefetchSource::HostTier => 0.0,
        };
        if drive_used + drive_cost > window.window_seconds + 1e-12 {
            continue;
        }
        if host_mem_used + window.host_memory_expert_seconds > window.window_seconds + 1e-12 {
            continue;
        }

        // Choose target rank: preferred_rank if specified and has link slack,
        // otherwise the rank with most remaining link slack (preferring idle
        // peer ranks `1..P` over rank `0` on ties).
        let target_rank = if let Some(pref) = cand.preferred_rank {
            assert!(pref < num_ranks, "invariant violated: preferred_rank {pref} >= {num_ranks}");
            (per_rank_link_used[pref] + window.link_expert_seconds[pref]
                <= window.window_seconds + 1e-12)
                .then_some(pref)
        } else {
            let mut best: Option<(usize, f64)> = None;
            // Iterate peer ranks 1..P first, then rank 0 so idle peer GPUs
            // absorb staging ahead of rank 0 during drafting.
            for r in (1..num_ranks).chain(std::iter::once(0)) {
                let after = per_rank_link_used[r] + window.link_expert_seconds[r];
                if after > window.window_seconds + 1e-12 {
                    continue;
                }
                let slack = window.window_seconds - after;
                if best.is_none_or(|(_, best_slack)| slack > best_slack) {
                    best = Some((r, slack));
                }
            }
            best.map(|(r, _)| r)
        };

        let Some(rank) = target_rank else {
            continue;
        };

        drive_used += drive_cost;
        host_mem_used += window.host_memory_expert_seconds;
        per_rank_link_used[rank] += window.link_expert_seconds[rank];
        expected_saved += cand.probability;
        items.push(ScheduledPrefetch {
            key: cand.key,
            target_rank: rank as u8,
            source: cand.source,
            probability: cand.probability,
        });
    }

    DraftPrefetchSchedule {
        items,
        drive_used_seconds: drive_used,
        host_memory_used_seconds: host_mem_used,
        per_rank_link_used_seconds: per_rank_link_used,
        expected_misses_saved: expected_saved,
    }
}
