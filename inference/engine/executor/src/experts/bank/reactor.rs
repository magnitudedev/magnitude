//! Persistent zero-switch 3-tier decode DMA reactor (`DecodeReactor`).
//!
//! Serves ONLY residual `HOST_WORK` (`FILE_PENDING`, `CPU_SITED`, or `CE_DMA`
//! overflow when `N_host_misses >= N_ce_min`) for unified streamed decode
//! graphs (`RunStage::Whole` on CUDA `Placer::Tier`):
//!
//! 1. On the fast path (`VRAM_HIT` + `HOST_STAGE` only, `flags == 0`),
//!    `routed_stage_host` self-signals `land_gate = g_L` on the GPU via
//!    `st.release.sys.global.u32` and never writes `ready_ring[slot].ready_gen`.
//!    `DecodeReactor` does zero host work and zero PCIe round-trips; the GPU's
//!    top-level `BatchMemOp(WRITE_VALUE_32: completed_gen = g_L)` advances the
//!    completion cursor past `g_L`.
//! 2. On the residual `HOST_WORK` path (`flags != 0`), `routed_stage_host`
//!    publishes `ready_ring[slot].ready_gen = g_L` (`st.release.sys.global.u64`).
//!    `DecodeReactor` observes `ready_gen == g_L`, retires any prior
//!    `DecodeLanding`s whose `gen <= completed_gen`, calls
//!    `ExpertBank::land_decode_misses_unified(...)` (preserving SM-staged
//!    `back_sources` entries), and signals `land_gate = g_L` via the Copy
//!    stream (`cuStreamWriteValue32` + WDDM flush) or host write.
//! 3. On any error, `DecodeReactor` ALWAYS signals `land_gate = g_L` so the
//!    GPU compute stream can never deadlock on `BatchMemOp(WAIT_VALUE_32)`,
//!    and surfaces the error in `drain_through` / `drain`.

use super::ExpertBank;
use crate::experts::mesh_bank::{ExpertKey, MeshExpertBank, TransportLandingOutcome};
use crate::experts::mesh_dispatch::{MeshSite, RoutedPick, serve_mesh_misses};
use crate::experts::mesh_watcher::{
    MeshRouteRequest, MeshWatcher, PUBLISHER_RANK, PublishedPick, ReadError, ResolvedLocation,
};
use crate::experts::transport::{DecodeLanding, ExpertTransport, LandedVramSlot};
use magnitude_cost_model::{ExpertLines, Hits, InterconnectKind, Miss, Pass};
use magnitude_kernels::constants::{
    READY_FLAG_FILE_PENDING, READY_RING_FILE_GATE_ADDR, READY_RING_FLAGS, READY_RING_GATE_ADDR,
    READY_RING_GEN, READY_RING_LAYER, READY_RING_MASK_HITS, READY_RING_READY_GEN, READY_RING_ROWS,
    READY_RING_SEQUENCE, READY_RING_SLOT, READY_RING_STAGE_BASE, SOURCE_SITE,
};
use seismic::{Device, Tensor, Timeline};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

/// Provenance of the per-rank service rates used for [`MeshWatcher`] overlap
/// balancing (`balance_step_picks`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeshRateSource {
    /// Every rank's rate came from calibrated `ExpertBank::priced_lines()`
    /// (`1e9 / measured_weights_ns` experts/sec).
    Measured,
    /// At least one rank lacked calibrated `priced_lines()`, so all ranks
    /// uniformly use `ExpertLines::reference` (`1e9 / reference_weights_ns`
    /// experts/sec) for unit-consistent comparison.
    #[default]
    Reference,
}

impl MeshRateSource {
    const fn to_u8(self) -> u8 {
        match self {
            Self::Reference => 0,
            Self::Measured => 1,
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Measured,
            _ => Self::Reference,
        }
    }
}

/// Trace record for a missed expert that completed DMA transfer into a real
/// physical VRAM Tier-0 slot and finished `DecodeBack` consumption on `rank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissedExpertTrace {
    pub step: u64,
    pub layer: u32,
    pub expert: u32,
    pub rank: usize,
    pub group: u32,
    pub slot_id: u32,
    pub slot_generation: u64,
    pub flight_ring_slot: usize,
    pub flight_gen: u64,
    pub completed_gen_at_issue: u64,
}

/// Snapshot of multi-GPU streamed [`MeshExpertBank`] execution counters
/// observed across all decode flights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshBankStats {
    pub steps_resolved: u64,
    pub tier0_hits: u64,
    pub host_misses: u64,
    pub transfers_served: u64,
    pub experts_consumed: u64,
    pub rate_source: MeshRateSource,
}

const MAX_MISSED_TRACES: usize = 512;

/// Shared atomic counters updated by [`MeshReactorPeer`] on every streamed
/// decode flight.
#[derive(Default)]
pub(crate) struct MeshBankCounters {
    pub steps_resolved: AtomicU64,
    pub tier0_hits: AtomicU64,
    pub host_misses: AtomicU64,
    pub transfers_served: AtomicU64,
    pub experts_consumed: AtomicU64,
    rate_source: AtomicU8,
    pub missed_traces: Mutex<Vec<MissedExpertTrace>>,
}

impl MeshBankCounters {
    pub(crate) fn with_rate_source(rate_source: MeshRateSource) -> Self {
        Self {
            rate_source: AtomicU8::new(rate_source.to_u8()),
            ..Self::default()
        }
    }

    pub(crate) fn snapshot(&self) -> MeshBankStats {
        MeshBankStats {
            steps_resolved: self.steps_resolved.load(Ordering::Acquire),
            tier0_hits: self.tier0_hits.load(Ordering::Acquire),
            host_misses: self.host_misses.load(Ordering::Acquire),
            transfers_served: self.transfers_served.load(Ordering::Acquire),
            experts_consumed: self.experts_consumed.load(Ordering::Acquire),
            rate_source: MeshRateSource::from_u8(self.rate_source.load(Ordering::Acquire)),
        }
    }

    pub(crate) fn record_missed_trace(&self, trace: MissedExpertTrace) {
        let mut traces = self
            .missed_traces
            .lock()
            .expect("mesh missed_traces lock poisoned");
        if traces.len() < MAX_MISSED_TRACES {
            traces.push(trace);
        }
    }

    pub(crate) fn missed_traces(&self) -> Vec<MissedExpertTrace> {
        self.missed_traces
            .lock()
            .expect("mesh missed_traces lock poisoned")
            .clone()
    }
}

/// Per-`(step, layer)` participation snapshot across all `P` peer ranks.
#[derive(Default)]
struct FlightParticipation {
    /// Bitmask of ranks `0..P` that have posted their participation for `(step, layer)`.
    posted_mask: u64,
    /// Per-`(row, pick, expert)` bitmasks: `(front_hit_mask, back_miss_mask)`.
    picks: HashMap<RoutedPick, (u64, u64)>,
}

struct OmittedPickState {
    num_ranks: usize,
    all_ranks_mask: u64,
    /// Per-rank highest completed step (`len == num_ranks`).
    rank_completed: Vec<u64>,
    /// Monotonic watermark equal to `min_{r in 0..P} rank_completed[r]`.
    /// Entries with `step <= pruned_through` are retired and any delayed
    /// query/post for `step <= pruned_through` is rejected rather than
    /// reopening an expired key.
    pruned_through: u64,
    /// Generations explicitly cancelled/aborted by any mesh rank (via
    /// `cancel_flight(g)` or missing-bank fault), waking peers blocked in
    /// `resolve_omitted(g, ...)` or `wait_for_mesh_step(g)` immediately.
    aborted_steps: BTreeSet<u64>,
    flights: HashMap<(u64, usize), FlightParticipation>,
}

/// Outcome of resolving an omitted pick `(step, layer, identity)` once all `P`
/// ranks have posted participation for `(step, layer)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OmittedResolution {
    /// At least one participating rank had an actual `FrontHit` on `identity`
    /// (already executed in `DecodeHits`).
    FrontHitHandled { peer_is_front_hit: bool },
    /// No participating rank had a `FrontHit`; `owner_rank` (lowest set bit of
    /// `back_miss_mask`) is the sole owner of the back-only miss.
    BackMissOwner { owner_rank: usize },
    /// Step was already pruned (`step <= pruned_through`) or no rank observed it.
    ExpiredOrAbsent,
}

/// Flight-scoped `(step, layer)` `P`-rank participation table for asymmetric
/// omitted picks (picks absent on publisher rank 0 and absent from `site_map`).
///
/// - Each rank posts its local `front_hits` and `back_misses` for `(step, layer)`
///   before destructive masking.
/// - Ordinary already-assigned picks NEVER wait on this table.
/// - When an omitted pick actually needs arbitration, waits on `cv` (with
///   cancellation/close checks) until all `P` ranks have posted for `(step, layer)`:
///   - If any participating rank posted a `FrontHit` (`front_hit_mask != 0`),
///     every `BackMiss` rank masks out (strictly 1 contribution, arrival-order
///     independent).
///   - Otherwise (`front_hit_mask == 0`), the lowest set bit of `back_miss_mask`
///     is the sole owner (even if a non-participating rank holds the expert in
///     Tier-0!).
/// - Pruning advances strictly to `min_{r in 0..P} rank_completed[r]`, and any
///   delayed claim/query for `step <= pruned_through` is rejected.
pub(crate) struct OmittedPickRegistry {
    state: Mutex<OmittedPickState>,
    cv: Condvar,
}

impl OmittedPickRegistry {
    pub(crate) fn new(num_ranks: usize) -> Self {
        assert!(
            (1..=64).contains(&num_ranks),
            "invariant violated: OmittedPickRegistry requires 1..=64 ranks, got {num_ranks}"
        );
        let all_ranks_mask = if num_ranks == 64 {
            u64::MAX
        } else {
            (1u64 << num_ranks) - 1
        };
        Self {
            state: Mutex::new(OmittedPickState {
                num_ranks,
                all_ranks_mask,
                rank_completed: vec![0; num_ranks],
                pruned_through: 0,
                aborted_steps: BTreeSet::new(),
                flights: HashMap::new(),
            }),
            cv: Condvar::new(),
        }
    }

    /// Wake any peer threads waiting for `(step, layer)` participation on
    /// cancellation or teardown.
    pub(crate) fn notify_cancelled(&self) {
        let _guard = self
            .state
            .lock()
            .expect("omitted pick registry lock poisoned");
        self.cv.notify_all();
    }

    /// Record a generation-scoped abort for `step` (e.g. when any mesh rank
    /// cancels `step` via `cancel_flight(step)` after bind/attach/flush refusal)
    /// and wake all peers waiting on `step`.
    pub(crate) fn abort_step(&self, step: u64) {
        if step == 0 {
            return;
        }
        let mut guard = self
            .state
            .lock()
            .expect("omitted pick registry lock poisoned");
        guard.aborted_steps.insert(step);
        self.cv.notify_all();
    }

    /// Whether `step` has been aborted by any mesh rank.
    pub(crate) fn is_step_aborted(&self, step: u64) -> bool {
        self.state
            .lock()
            .expect("omitted pick registry lock poisoned")
            .aborted_steps
            .contains(&step)
    }

    /// Post `rank`'s local participation (`front_hits` and `back_misses`) for
    /// `(step, layer)` before destructive masking. Returns `false` if
    /// `step <= pruned_through` (already retired).
    pub(crate) fn post_participation(
        &self,
        step: u64,
        layer: usize,
        rank: usize,
        front_hits: &[RoutedPick],
        back_misses: &[RoutedPick],
    ) -> bool {
        let mut guard = self
            .state
            .lock()
            .expect("omitted pick registry lock poisoned");
        assert!(
            rank < guard.num_ranks,
            "invariant violated: rank {rank} >= {}",
            guard.num_ranks
        );
        if step <= guard.pruned_through {
            return false;
        }
        let bit = 1u64 << rank;
        let entry = guard.flights.entry((step, layer)).or_default();
        for &id in front_hits {
            entry.picks.entry(id).or_default().0 |= bit;
        }
        for &id in back_misses {
            entry.picks.entry(id).or_default().1 |= bit;
        }
        entry.posted_mask |= bit;
        if entry.posted_mask == guard.all_ranks_mask {
            self.cv.notify_all();
        }
        true
    }

    /// Wait until all `P` ranks have posted participation for `(step, layer)`
    /// (checking `cancelled` and `is_closed` so faults/teardown never hang),
    /// then resolve the sole canonical owner of omitted `identity`.
    fn resolve_omitted(
        &self,
        step: u64,
        layer: usize,
        identity: RoutedPick,
        peer_rank: usize,
        cancelled: &AtomicBool,
        mut is_closed: impl FnMut() -> bool,
    ) -> Result<OmittedResolution, String> {
        let mut guard = self
            .state
            .lock()
            .expect("omitted pick registry lock poisoned");
        loop {
            if guard.aborted_steps.contains(&step) {
                return Err(format!(
                    "rank {peer_rank} omitted-pick resolution aborted for cancelled step {step} layer {layer}"
                ));
            }
            if step <= guard.pruned_through {
                return Ok(OmittedResolution::ExpiredOrAbsent);
            }
            if let Some(flight) = guard.flights.get(&(step, layer)) {
                if flight.posted_mask == guard.all_ranks_mask {
                    let (front_mask, back_mask) =
                        flight.picks.get(&identity).copied().unwrap_or((0, 0));
                    if front_mask != 0 {
                        return Ok(OmittedResolution::FrontHitHandled {
                            peer_is_front_hit: ((front_mask >> peer_rank) & 1) != 0,
                        });
                    }
                    if back_mask != 0 {
                        return Ok(OmittedResolution::BackMissOwner {
                            owner_rank: back_mask.trailing_zeros() as usize,
                        });
                    }
                    return Ok(OmittedResolution::ExpiredOrAbsent);
                }
            }
            if cancelled.load(Ordering::Acquire) || is_closed() {
                return Err(format!(
                    "rank {peer_rank} cancelled/closed while waiting for omitted-pick participation at step {step} layer {layer}"
                ));
            }
            let (next_guard, _) = self
                .cv
                .wait_timeout(guard, Duration::from_millis(1))
                .expect("omitted pick registry lock poisoned");
            guard = next_guard;
        }
    }

    /// Record that `rank` completed `completed_step`, advancing the shared
    /// monotonic `pruned_through` watermark strictly to
    /// `min_{r in 0..P} rank_completed[r]` and pruning only entries with
    /// `step <= pruned_through`.
    pub(crate) fn record_rank_completed(&self, rank: usize, completed_step: u64) -> u64 {
        let mut guard = self
            .state
            .lock()
            .expect("omitted pick registry lock poisoned");
        assert!(
            rank < guard.num_ranks,
            "invariant violated: rank {rank} >= {}",
            guard.num_ranks
        );
        if completed_step > guard.rank_completed[rank] {
            guard.rank_completed[rank] = completed_step;
            let new_min = guard.rank_completed.iter().copied().min().unwrap_or(0);
            if new_min > guard.pruned_through {
                guard.pruned_through = new_min;
                let limit = guard.pruned_through;
                guard.flights.retain(|&(s, _), _| s > limit);
                guard.aborted_steps.retain(|&s| s > limit);
                self.cv.notify_all();
            }
        }
        guard.pruned_through
    }

    pub(crate) fn pruned_through(&self) -> u64 {
        self.state
            .lock()
            .expect("omitted pick registry lock poisoned")
            .pruned_through
    }
}

/// Multi-GPU peer coordination state attached to a rank's [`DecodeReactor`]
/// when `P >= 2` ranks share a streamed [`MeshExpertBank`] + [`MeshWatcher`].
///
/// On `P == 1`, `ReactorShared::mesh` is unset (`None`), keeping the single-GPU
/// fast path completely untouched.
pub(crate) struct MeshReactorPeer {
    pub rank: usize,
    pub watcher: Arc<MeshWatcher>,
    pub bank: Arc<Mutex<MeshExpertBank>>,
    pub rates: Vec<f64>,
    /// Per-layer, per-rank fallback `ExpertLines` (`[layer][rank]`) used when a
    /// rank's `ExpertBank` does not yet have live measured `priced_lines()`.
    pub per_layer_gpu_lines: Vec<Vec<ExpertLines>>,
    /// Weak handles to all `P` ranks' `ExpertBank`s so rank 0 reads live
    /// measured `priced_lines()` per-rank and per-layer when available.
    pub rank_banks: Vec<Weak<ExpertBank>>,
    pub interconnect: InterconnectKind,
    /// Shared per-step miss-site map written by rank 0 (`PUBLISHER_RANK`) from
    /// `serve_mesh_misses` and read by peer ranks `0..P`.
    pub miss_sites: Arc<Mutex<HashMap<(u64, usize), HashMap<u32, MeshSite>>>>,
    /// Highest step whose `miss_sites` entry has been committed by rank 0
    /// (Release/Acquire paired so peer ranks never race reading `miss_sites`).
    pub miss_sites_step: Arc<AtomicU64>,
    /// Generation- and layer-scoped single-owner registry for omitted picks
    /// absent from rank 0's publication and `miss_sites`.
    pub omitted_picks: Arc<OmittedPickRegistry>,
    /// Shared cancellation flag set whenever any rank faults or tears down so
    /// peer ranks waiting in `read_step` / `miss_sites_step` terminate cleanly.
    pub cancelled: Arc<AtomicBool>,
    /// Shared atomic counters for Tier-0 hits, host/file misses, transfers, and
    /// consumed experts across all ranks.
    pub counters: Arc<MeshBankCounters>,
}

/// Bound per-flight tensors and timeline handles for one unified streamed
/// decode block (`RunStage::Whole` on CUDA `Placer::Tier`).
pub(crate) struct UnifiedDecodeFlight {
    pub front_sources: Tensor,
    pub back_sources: Tensor,
    pub file_sources: Tensor,
    pub ready_slot: Tensor,
    pub land_gate: Timeline<seismic::timeline::Gate>,
    pub file_gate: Timeline<seismic::timeline::Gate>,
    pub completed_gen: Timeline<seismic::timeline::Reached>,
    pub gen: u64,
}

/// Deferred multi-GPU completion record keyed by flight generation `gen`.
/// Held until `completed_gen >= gen` proves `DecodeBack` finished reading the
/// flight's slots before admitting Tier-0 ownership or incrementing
/// `transfers_served` / `experts_consumed` / `missed_traces`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PendingMeshCompletion {
    step: u64,
    /// Genuine physical VRAM Tier-0 landings returned by `ExpertTransport`
    /// (`OwnWrite` batches only; empty for temporary SM-stage / bypass).
    landed_vram: Vec<LandedVramSlot>,
    completed_transfers: u64,
    consumed_non_absent: u64,
    flight_ring_slot: usize,
    flight_gen: u64,
    completed_gen_at_issue: u64,
}

/// One in-flight decode completion entry owned by [`DecodeReactor`], pairing an
/// optional [`DecodeLanding`] with an optional [`PendingMeshCompletion`].
///
/// Both halves share ONE single retirement owner gated strictly on
/// `completed_gen >= gen`: neither `DecodeLanding` slot release nor
/// `PendingMeshCompletion` admission/consumption may retire before
/// `DecodeBack(gen)` is proven complete.
struct PendingFlightRetirement {
    gen: u64,
    landing: Option<DecodeLanding>,
    mesh: Option<PendingMeshCompletion>,
}

struct ReactorState {
    /// Highest generation `g` that the reactor has either serviced or observed
    /// completed (self-gated) on the GPU.
    settled_gen: u64,
    /// Reserved flight generations cancelled before GPU submission committed
    /// (e.g. bind/attach/flush failure), skipped immediately if `reactor_loop`
    /// reaches them so refusal drain never hangs on an unsubmitted GPU gate.
    cancelled_gens: BTreeSet<u64>,
    /// Single FIFO queue of in-flight decode retirements (`DecodeLanding` +
    /// `PendingMeshCompletion`), retired strictly when `completed_gen >= gen`
    /// and quarantined on unproven teardown.
    pending_retirements: VecDeque<PendingFlightRetirement>,
    /// Persistent terminal reactor fault (survives all drainers and rejects
    /// subsequent `prepare_flight` calls).
    error: Option<String>,
    /// Generation-scoped reactor errors keyed strictly by the failed generation
    /// so `drain_through(target_gen)` only surfaces errors with `gen <= target_gen`.
    errors: BTreeMap<u64, String>,
}

struct ReactorShared {
    submitted_gen: AtomicU64,
    /// Highest generation `g` whose multi-GPU participation (and rank-0
    /// `MeshWatcher` publication, or cancellation) has completed on this rank.
    /// Ring slot reuse on every mesh rank waits for BOTH
    /// `completed_gen >= prev_gen` AND `participated_gen >= prev_gen` so a
    /// precompleted GPU flight can never overwrite an unrecorded ring descriptor.
    participated_gen: AtomicU64,
    /// Diagnostic & park-state phase of `reactor_loop`:
    /// 0=init, 1=parked_idle, 2=polling_ready, 3=in_land_decode_misses,
    /// 4=in_signal_decode_gate, 5=retiring_completed.
    phase: std::sync::atomic::AtomicU32,
    cursor_gen: AtomicU64,
    /// Measured per-layer GPU flight duration `t_layer_compute` in nanoseconds
    /// (`0` before the first active flight completes), tracked as a 3-sample
    /// sliding median so a single cold graph-record or OS stall never poisons
    /// adaptive spin/yield/wait quanta.
    layer_compute_ns: AtomicU64,
    recent_layer_ns: [AtomicU64; 3],
    recent_layer_idx: AtomicU64,
    /// Lock-free shutdown flag checked in the hot spin loop without taking
    /// `state`.
    closed: AtomicBool,
    bank: OnceLock<Weak<ExpertBank>>,
    mesh: OnceLock<MeshReactorPeer>,
    transport: Arc<ExpertTransport>,
    state: Mutex<ReactorState>,
    cv: Condvar,
}

impl ReactorShared {
    /// Whether this reactor participates in a multi-GPU streamed mesh (`P >= 2`).
    #[inline]
    fn has_mesh(&self) -> bool {
        self.mesh.get().is_some()
    }

    /// Record a persistent terminal fault on this reactor:
    /// - Marks `peer.cancelled = true` (when multi-GPU mesh is attached) so
    ///   peer ranks never stall waiting on this rank.
    /// - Persists the first fault in `state.error` permanently (never cleared
    ///   by `.take()` so every subsequent drainer and `prepare_flight` observes
    ///   the fault).
    /// - Marks `self.closed = true` and wakes all waiters.
    fn record_terminal_fault(&self, msg: String) -> String {
        if let Some(peer) = self.mesh.get() {
            peer.cancelled.store(true, Ordering::Release);
            peer.omitted_picks.notify_cancelled();
        }
        let persisted = {
            let mut state = self.state.lock().expect("decode reactor state");
            if state.error.is_none() {
                state.error = Some(msg);
            }
            let persisted = state
                .error
                .clone()
                .expect("invariant violated: terminal fault missing after set");
            // Publish `closed = true` ONLY AFTER `state.error` is persisted
            // under `state` so no concurrent `drain_through` can observe
            // `closed == true` with `state.error == None` and return `Ok(())`.
            self.closed.store(true, Ordering::SeqCst);
            self.cv.notify_all();
            persisted
        };
        self.transport.revoke_all_unified_decode_sequences();
        persisted
    }

    /// Return the persistent terminal fault if this reactor has faulted.
    fn persistent_error(&self) -> Option<String> {
        self.state.lock().expect("decode reactor state").error.clone()
    }

    /// Update `layer_compute_ns` with an observed flight duration (in ns)
    /// using a 3-sample sliding median so single warm-up / graph-record
    /// outliers are rejected immediately.
    fn observe_layer_compute(&self, observed: Duration) {
        let obs_ns = observed.as_nanos().min(u64::MAX as u128) as u64;
        if obs_ns == 0 {
            return;
        }
        let idx = self.recent_layer_idx.fetch_add(1, Ordering::Relaxed);
        self.recent_layer_ns[(idx % 3) as usize].store(obs_ns, Ordering::Relaxed);
        let count = (idx + 1).min(3) as usize;
        let mut buf = [0u64; 3];
        for (i, slot) in buf.iter_mut().enumerate().take(count) {
            *slot = self.recent_layer_ns[i].load(Ordering::Relaxed);
        }
        buf[..count].sort_unstable();
        let median = buf[(count - 1) / 2];
        self.layer_compute_ns.store(median.max(1), Ordering::Relaxed);
    }

    /// Adaptive active-spin budget bounded by measured `t_layer_compute / 4`
    /// (capped at 200 µs so the reactor never steals a CPU core on low-core
    /// hosts while still catching fast GPU completions in <1 µs). On macOS
    /// (Apple Silicon UMA), returns zero so the CPU never steals shared SoC
    /// power budget from the active Metal GPU.
    fn spin_budget(&self) -> Duration {
        #[cfg(target_os = "macos")]
        {
            Duration::ZERO
        }
        #[cfg(not(target_os = "macos"))]
        {
            Duration::from_nanos((self.layer_compute_ns.load(Ordering::Relaxed) / 4).min(200_000))
        }
    }

    /// Adaptive condvar wait quantum when polling GPU completion:
    /// `t_layer_compute / 16` clamped to `[1 µs, 20 µs]` so the reactor never
    /// enters a self-amplifying multi-millisecond sleep feedback loop when
    /// `t_layer_compute` includes PCIe `ce_tail` latency.
    fn poll_quantum(&self) -> Duration {
        let ns = self.layer_compute_ns.load(Ordering::Relaxed);
        Duration::from_nanos((ns / 16).clamp(1_000, 20_000))
    }
}

pub(crate) struct DecodeReactor {
    land_gate: Timeline<seismic::timeline::Gate>,
    land_gate_dev_addr: u64,
    file_gate: Timeline<seismic::timeline::Gate>,
    file_gate_dev_addr: u64,
    completed_gen: Timeline<seismic::timeline::Reached>,
    /// Serializes `prepare_flight` reservation (`persistent_error` check ->
    /// `next_gen` load -> `wait_slot_reusable` -> descriptor write -> store)
    /// so concurrent `&self` callers can never claim the same generation/slot
    /// or overwrite each other's ring descriptor.
    prepare_lock: Mutex<()>,
    next_gen: AtomicU64,
    slot_last_gen: Box<[AtomicU64]>,
    shared: Arc<ReactorShared>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl DecodeReactor {
    /// Start a persistent zero-switch decode DMA reactor for `device`.
    pub(crate) fn start(device: &Device, transport: Arc<ExpertTransport>) -> Result<Self, String> {
        let land_gate = Timeline::<seismic::timeline::Gate>::new(device)
            .map_err(|err| format!("failed to create decode land gate timeline: {err}"))?;
        let land_gate_dev_addr = land_gate.device_address().ok_or_else(|| {
            "decode land gate timeline has no device address on CUDA backend".to_string()
        })?;
        let file_gate = Timeline::<seismic::timeline::Gate>::new(device)
            .map_err(|err| format!("failed to create decode file gate timeline: {err}"))?;
        let file_gate_dev_addr = file_gate.device_address().ok_or_else(|| {
            "decode file gate timeline has no device address on CUDA backend".to_string()
        })?;
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(device)
            .map_err(|err| format!("failed to create decode completed_gen timeline: {err}"))?;
        let slot_count = transport.decode_source_slot_count().max(1);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker_gate = land_gate.clone();
        let worker_file_gate = file_gate.clone();
        let worker_completed = completed_gen.clone();
        let worker = seismic::threads::spawn("decode-dma-reactor", move || {
            reactor_loop(worker_shared, worker_gate, worker_file_gate, worker_completed);
        })
        .map_err(|err| format!("failed to spawn decode-dma-reactor thread: {err}"))?;
        Ok(Self {
            land_gate,
            land_gate_dev_addr,
            file_gate,
            file_gate_dev_addr,
            completed_gen,
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..slot_count).map(|_| AtomicU64::new(0)).collect(),
            shared,
            worker: Some(worker),
        })
    }

    /// Attach the owning [`ExpertBank`] weak reference once `Arc::new(bank)`
    /// is constructed in `ExpertBank::open`.
    pub(crate) fn attach_bank(&self, bank: Weak<ExpertBank>) {
        let _ = self.shared.bank.set(bank);
    }

    /// Attach multi-GPU [`MeshReactorPeer`] coordination state (`P >= 2` only).
    pub(crate) fn attach_mesh_peer(&self, peer: MeshReactorPeer) {
        let _ = self.shared.mesh.set(peer);
    }

    /// Serialize generation + ring-slot reservation under `prepare_lock`:
    /// checks `persistent_error`, waits until the target slot is reusable,
    /// invokes `populate(gen, slot)` to write the ring descriptor, and commits
    /// `next_gen` / `slot_last_gen[slot]` only on success so any failure leaves
    /// the prior reservation and descriptor intact.
    fn reserve_flight_slot<T>(
        &self,
        is_reached: impl FnMut(u64) -> Result<bool, String>,
        current_completed: impl FnMut() -> u64,
        gate_signalled: impl FnMut(u64) -> Option<bool>,
        populate: impl FnOnce(u64, usize) -> Result<T, String>,
    ) -> Result<T, String> {
        let _guard = self.prepare_lock.lock().expect("decode reactor prepare lock");
        if let Some(err) = self.shared.persistent_error() {
            return Err(err);
        }
        let gen = self.next_gen.load(Ordering::Acquire);
        let slot = ((gen - 1) as usize) % self.slot_last_gen.len();

        let prev_gen = self.slot_last_gen[slot].load(Ordering::Acquire);
        if prev_gen > 0 {
            wait_slot_reusable(
                &self.shared,
                slot,
                prev_gen,
                is_reached,
                current_completed,
                gate_signalled,
            )?;
        }

        let value = populate(gen, slot)?;
        self.next_gen.store(gen + 1, Ordering::Release);
        self.slot_last_gen[slot].store(gen, Ordering::Release);
        Ok(value)
    }

    /// Serialized preparation of one unified streamed decode flight:
    /// - Rejects immediately with the persistent fault if the reactor has
    ///   faulted (never touching any ring descriptor).
    /// - Waits until BOTH GPU retirement (`completed_gen.reached(prev_gen)`)
    ///   AND required publisher consumption (`participated_gen >= prev_gen` on
    ///   mesh ranks) prove `slot` is safe to reuse; any timeline query error
    ///   records a persistent terminal fault and returns `Err` WITHOUT
    ///   overwriting `slot_last_gen` or the ring descriptor.
    /// - Completes all fallible lookups (`stage_base`, `decode_ready_slot_words`,
    ///   `decode_slot_views`) before mutating `next_gen`, `slot_last_gen`, or
    ///   `ready_words` so any early error leaves no generation hole.
    /// - Caller commits via `commit_flight(g_L)` after GPU submission succeeds,
    ///   or `cancel_flight(g_L)` on refusal.
    pub(crate) fn prepare_flight(
        &self,
        group: usize,
        layer: usize,
        sequence: u64,
        rows: u64,
        mask_hits_back: bool,
    ) -> Result<UnifiedDecodeFlight, String> {
        self.reserve_flight_slot(
            |g| self.completed_gen.reached(g).map_err(|e| e.to_string()),
            || self.completed_gen.current().unwrap_or(0),
            |g| self.land_gate.signalled(g).ok(),
            |gen, slot| {
                let stage_base = self.shared.transport.stage_base(group)?;
                let ready_words = self.shared.transport.decode_ready_slot_words(slot)?;
                let (front_sources, back_sources, file_sources, ready_slot) =
                    self.shared.transport.decode_slot_views(layer, slot, rows)?;

                ready_words.store_u64(READY_RING_READY_GEN as usize, 0);
                ready_words.store_u64(READY_RING_GEN as usize, gen);
                ready_words.store(READY_RING_LAYER as usize, layer as i32);
                ready_words.store(READY_RING_ROWS as usize, rows as i32);
                ready_words.store_u64(READY_RING_SEQUENCE as usize, sequence);
                ready_words.store(READY_RING_FLAGS as usize, 0);
                ready_words.store(READY_RING_SLOT as usize, slot as i32);
                ready_words.store_u64(READY_RING_GATE_ADDR as usize, self.land_gate_dev_addr);
                ready_words.store_u64(
                    READY_RING_FILE_GATE_ADDR as usize,
                    if mask_hits_back { self.file_gate_dev_addr } else { 0 },
                );
                ready_words.store(READY_RING_STAGE_BASE as usize, stage_base as i32);
                ready_words.store(
                    READY_RING_MASK_HITS as usize,
                    if mask_hits_back { 1 } else { 0 },
                );
                self.shared
                    .transport
                    .mark_unified_decode_sequence(layer, sequence)?;
                std::sync::atomic::fence(Ordering::Release);

                // Do NOT publish `submitted_gen` here: the caller commits via
                // `commit_flight(gen)` only after the GPU submission succeeds,
                // or calls `cancel_flight(gen)` on bind/attach/submit refusal
                // so `drain()` can never hang waiting on an unsubmitted GPU gate.
                Ok(UnifiedDecodeFlight {
                    front_sources,
                    back_sources,
                    file_sources,
                    ready_slot,
                    land_gate: self.land_gate.clone(),
                    file_gate: self.file_gate.clone(),
                    completed_gen: self.completed_gen.clone(),
                    gen,
                })
            },
        )
    }

    /// Commit a reserved flight after its GPU submission succeeded: publishes
    /// `submitted_gen` (`SeqCst`) and wakes `reactor_loop` only if it is parked
    /// (`phase == 1`), giving zero lost wakeups and zero mutex contention while
    /// the reactor is active.
    pub(crate) fn commit_flight(&self, gen: u64) {
        self.shared.submitted_gen.fetch_max(gen, Ordering::SeqCst);
        if self.shared.phase.load(Ordering::SeqCst) == 1 {
            let _guard = self.shared.state.lock().expect("decode reactor state");
            self.shared.cv.notify_all();
        }
    }

    /// Cancel a reserved flight that was never submitted to the GPU (bind,
    /// attach, park registration, or flush failed), releasing its slot
    /// reservation, recording `gen` so later commits skip it cleanly, and
    /// publishing a generation-scoped abort to peer mesh ranks so no peer
    /// waiting on `gen` can hang.
    pub(crate) fn cancel_flight(&self, gen: u64) {
        if gen == 0 {
            return;
        }
        let slot = ((gen - 1) as usize) % self.slot_last_gen.len();
        if let Ok(ready_words) = self.shared.transport.decode_ready_slot_words(slot) {
            if ready_words.load_u64(READY_RING_GEN as usize) == gen {
                let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
                let sequence = ready_words.load_u64(READY_RING_SEQUENCE as usize);
                self.shared
                    .transport
                    .clear_unified_decode_sequence(layer, sequence);
            }
        }
        let _ = self.slot_last_gen[slot].compare_exchange(
            gen,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if let Some(peer) = self.shared.mesh.get() {
            peer.omitted_picks.abort_step(gen);
        }
        let mut state = self.shared.state.lock().expect("decode reactor state");
        state.cancelled_gens.insert(gen);
        self.shared.cv.notify_all();
    }

    /// Wait until all unified decode flights through `target_gen` have settled
    /// in the reactor, retire any `pending_landings` with `gen <= target_gen`,
    /// and return any reactor error.
    pub(crate) fn drain_through(&self, target_gen: u64) -> Result<(), String> {
        let mut state = self.shared.state.lock().expect("decode reactor state");
        let started = Instant::now();
        let mut warned = false;
        while state.settled_gen < target_gen
            && !self.shared.closed.load(Ordering::Acquire)
            && state.error.is_none()
        {
            if !warned {
                let remaining = Duration::from_secs(5).saturating_sub(started.elapsed());
                let (guard, timeout) = self
                    .shared
                    .cv
                    .wait_timeout(state, remaining)
                    .expect("decode reactor state");
                state = guard;
                if timeout.timed_out()
                    && state.settled_gen < target_gen
                    && !self.shared.closed.load(Ordering::Acquire)
                    && state.error.is_none()
                {
                    warned = true;
                    tracing::warn!(
                        target_gen,
                        settled_gen = state.settled_gen,
                        completed = self.completed_gen.current().unwrap_or(0),
                        elapsed_s = started.elapsed().as_secs_f64(),
                        "DecodeReactor::drain_through stalled >5s"
                    );
                }
            } else {
                state = self.shared.cv.wait(state).expect("decode reactor state");
            }
        }
        let completed_result = self
            .completed_gen
            .current()
            .map_err(|err| format!("decode completed_gen timeline query failed in drain_through: {err}"));
        // Never `.take()` `state.error`: keep terminal faults persistent across
        // all drainers and subsequent `prepare_flight` calls.
        let gen_err = {
            let later = state.errors.split_off(&(target_gen.saturating_add(1)));
            let matching = std::mem::replace(&mut state.errors, later);
            matching.into_values().next()
        };
        let err = state.error.clone().or(gen_err);
        drop(state);

        let timeline_err = match drain_proven_retirements(&self.shared, target_gen, completed_result) {
            Ok(_) => None,
            Err(e) => Some(self.shared.record_terminal_fault(e)),
        };
        match err.or(timeline_err) {
            Some(msg) => Err(msg),
            None => Ok(()),
        }
    }

    /// Highest flight generation reserved/issued by this reactor (`0` before
    /// the first flight), including all-hit flights and cancelled generations.
    pub(crate) fn last_issued_gen(&self) -> u64 {
        self.next_gen.load(Ordering::Acquire).saturating_sub(1)
    }

    /// Wait until all submitted unified decode flights have settled, retire
    /// all proven-complete landings, and return any persistent reactor error.
    pub(crate) fn drain(&self) -> Result<(), String> {
        if let Some(err) = self.shared.persistent_error() {
            return Err(err);
        }
        let target = self.shared.submitted_gen.load(Ordering::Acquire);
        if target == 0 {
            return Ok(());
        }
        self.drain_through(target)
    }
}

/// Wait until ring `slot` (last used by `prev_gen`) is proven safe to reuse:
/// - `completed_gen` has reached `prev_gen` (GPU finished reading `slot`), AND
/// - on every multi-GPU mesh rank (`P >= 2`), `participated_gen >= prev_gen`
///   (this rank has finished reading the ring descriptor, posting its
///   participation, and — on rank 0 — publishing `prev_gen` to `MeshWatcher`).
///
/// Any timeline query error records a persistent terminal fault on `shared` and
/// returns `Err` immediately so the caller never overwrites the old ring
/// descriptor.
fn wait_slot_reusable(
    shared: &ReactorShared,
    slot: usize,
    prev_gen: u64,
    mut is_reached: impl FnMut(u64) -> Result<bool, String>,
    mut current_completed: impl FnMut() -> u64,
    mut gate_signalled: impl FnMut(u64) -> Option<bool>,
) -> Result<(), String> {
    let started = Instant::now();
    let mut warned = false;
    let mut spins = 0u32;
    let need_participation = shared.has_mesh();
    loop {
        if let Some(err) = shared.persistent_error() {
            return Err(err);
        }
        if shared.transport.is_ended() {
            return Err("serving ended while waiting for decode ring slot reuse".to_string());
        }
        let gpu_done = match is_reached(prev_gen) {
            Ok(done) => done,
            Err(err) => {
                return Err(shared.record_terminal_fault(format!(
                    "decode completed_gen timeline query failed while waiting for slot {slot} (prev_gen={prev_gen}) reuse: {err}"
                )));
            }
        };
        let part_done =
            !need_participation || shared.participated_gen.load(Ordering::Acquire) >= prev_gen;
        if gpu_done && part_done {
            return Ok(());
        }
        if spins < 256 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            if !warned && started.elapsed() >= Duration::from_secs(5) {
                warned = true;
                let ready_words = shared.transport.decode_ready_slot_words(slot).ok();
                let ready_gen = ready_words.map(|w| w.load_u64(READY_RING_READY_GEN as usize));
                let flags = ready_words.map(|w| w.load(READY_RING_FLAGS as usize));
                let slot_layer = ready_words.map(|w| w.load(READY_RING_LAYER as usize));
                let slot_rows = ready_words.map(|w| w.load(READY_RING_ROWS as usize));
                let slot_stage_base =
                    ready_words.map(|w| w.load(READY_RING_STAGE_BASE as usize));
                let (settled, err) = {
                    let st = shared.state.lock().expect("decode reactor state");
                    (st.settled_gen, st.error.clone())
                };
                tracing::warn!(
                    slot,
                    prev_gen,
                    current = current_completed(),
                    participated = shared.participated_gen.load(Ordering::Acquire),
                    gate_signalled = ?gate_signalled(prev_gen),
                    ready_gen = ?ready_gen,
                    flags = ?flags,
                    slot_layer = ?slot_layer,
                    slot_rows = ?slot_rows,
                    slot_stage_base = ?slot_stage_base,
                    settled,
                    reactor_phase = shared.phase.load(Ordering::Acquire),
                    reactor_cursor = shared.cursor_gen.load(Ordering::Acquire),
                    reactor_err = ?err,
                    elapsed_s = started.elapsed().as_secs_f64(),
                    "DecodeReactor::prepare_flight stalled >5s waiting for slot reuse"
                );
            }
            std::thread::yield_now();
        }
    }
}

/// Pop every [`PendingFlightRetirement`] whose `gen <= proven_limit`.
fn pop_proven_retirements(
    state: &mut ReactorState,
    proven_limit: u64,
) -> Vec<PendingFlightRetirement> {
    let mut ready = Vec::new();
    while state
        .pending_retirements
        .front()
        .is_some_and(|entry| entry.gen <= proven_limit)
    {
        if let Some(entry) = state.pending_retirements.pop_front() {
            ready.push(entry);
        }
    }
    ready
}

/// Single retirement owner for both [`DecodeLanding`] and
/// [`PendingMeshCompletion`]: retires ONLY flights already proven complete
/// (`completed_gen >= gen`).
fn retire_proven_flights(
    shared: &ReactorShared,
    flights: Vec<PendingFlightRetirement>,
    publish_telemetry: bool,
) {
    let bank = shared.bank.get().and_then(Weak::upgrade);
    let peer = shared.mesh.get();
    for flight in flights {
        if let Some(landing) = flight.landing {
            if let Some(ref bank) = bank {
                if publish_telemetry {
                    bank.complete_decode_landing(landing);
                } else {
                    bank.complete_decode_landing_deferred(landing);
                }
            } else {
                let _ = landing.release_transport(&shared.transport);
            }
        }
        if let (Some(peer), Some(completion)) = (peer, flight.mesh) {
            commit_mesh_completion(peer, completion);
        }
    }
}

/// Quarantine every unproven flight (`gen > completed_gen` or timeline query
/// failed) on teardown: pins/quarantines every `DecodeLanding` slot so a
/// delayed GPU can never read a recycled slot, and drops unproven
/// `PendingMeshCompletion` without admitting Tier-0 ownership or consumption.
fn quarantine_unproven_flights(flights: Vec<PendingFlightRetirement>, reason: &str) {
    for flight in flights {
        if let Some(landing) = flight.landing {
            landing.quarantine(reason);
        }
    }
}

/// Retire proven flights up to `min(completed, target_gen)`, propagating
/// timeline query errors without retiring any unproven flight.
fn drain_proven_retirements(
    shared: &ReactorShared,
    target_gen: u64,
    completed_result: Result<u64, String>,
) -> Result<usize, String> {
    let completed = completed_result?;
    let proven_limit = completed.min(target_gen);
    let to_retire = {
        let mut state = shared.state.lock().expect("decode reactor state");
        pop_proven_retirements(&mut state, proven_limit)
    };
    let count = to_retire.len();
    retire_proven_flights(shared, to_retire, true);
    Ok(count)
}

/// Single teardown owner for `DecodeReactor::drop`: retires proven-complete
/// flights (`gen <= completed`) and quarantines all unproven flights
/// (`gen > completed` or when `completed_gen` cannot be queried).
fn teardown_pending_retirements(
    shared: &ReactorShared,
    completed_result: Result<u64, String>,
) -> (usize, usize) {
    match completed_result {
        Ok(completed) => {
            let (proven, unproven) = {
                let mut state = shared.state.lock().expect("decode reactor state");
                let proven = pop_proven_retirements(&mut state, completed);
                let unproven: Vec<PendingFlightRetirement> =
                    state.pending_retirements.drain(..).collect();
                (proven, unproven)
            };
            let retired_count = proven.len();
            let quarantined_count = unproven.len();
            retire_proven_flights(shared, proven, true);
            if !unproven.is_empty() {
                quarantine_unproven_flights(
                    unproven,
                    "DecodeReactor dropped before completed_gen proved DecodeBack finished",
                );
            }
            (retired_count, quarantined_count)
        }
        Err(err) => {
            let unproven: Vec<PendingFlightRetirement> = {
                let mut state = shared.state.lock().expect("decode reactor state");
                state.pending_retirements.drain(..).collect()
            };
            let quarantined_count = unproven.len();
            if !unproven.is_empty() {
                quarantine_unproven_flights(
                    unproven,
                    &format!("DecodeReactor dropped with completed_gen timeline error: {err}"),
                );
            }
            (0, quarantined_count)
        }
    }
}

impl Drop for DecodeReactor {
    fn drop(&mut self) {
        if let Some(peer) = self.shared.mesh.get() {
            peer.cancelled.store(true, Ordering::Release);
            peer.omitted_picks.notify_cancelled();
        }
        self.shared.closed.store(true, Ordering::SeqCst);
        self.shared.transport.revoke_all_unified_decode_sequences();
        {
            let _state = self.shared.state.lock().expect("decode reactor state");
            self.shared.cv.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let completed_result = self
            .completed_gen
            .current()
            .map_err(|err| err.to_string());
        let _ = teardown_pending_retirements(&self.shared, completed_result);
    }
}

/// Single production retirement + cursor-advance step inside [`reactor_loop`].
///
/// - Retires every proven-complete [`PendingFlightRetirement`] (`gen <= completed`).
/// - On single-GPU (`P == 1`, `!shared.has_mesh()`), advances `cursor` past
///   `completed` (`cursor = completed + 1`).
/// - On ALL multi-GPU mesh ranks (`P >= 2`, `shared.has_mesh()`), separates GPU
///   retirement from per-generation participation/publication: NEVER jumps
///   `cursor` past an unrecorded generation even when `completed >= cursor` so
///   every rank posts participation and advances `rank_completed[r]`.
///
/// Returns `true` if `cursor` advanced past `completed` (single-GPU fast path).
fn retire_completed_and_maybe_advance_cursor(
    shared: &ReactorShared,
    completed: u64,
    cursor: &mut u64,
) -> bool {
    if completed == 0 {
        return false;
    }
    let has_mesh = shared.has_mesh();
    let mut cursor_advanced = false;
    let retired = {
        let mut state = shared.state.lock().expect("decode reactor state");
        let ready = pop_proven_retirements(&mut state, completed);
        if !has_mesh && completed >= *cursor {
            *cursor = completed + 1;
            state.settled_gen = state.settled_gen.max(completed);
            state.cancelled_gens.retain(|&g| g > completed);
            cursor_advanced = true;
        }
        if cursor_advanced || !ready.is_empty() {
            shared.cv.notify_all();
        }
        ready
    };
    if !retired.is_empty() {
        shared.phase.store(5, Ordering::Release);
        retire_proven_flights(shared, retired, false);
    }
    cursor_advanced
}

/// Single production transition for a self-gated (`flags == 0`) or
/// precompleted (`completed >= cursor`) generation in [`reactor_loop`].
///
/// Runs `record_step(cursor)` on every mesh rank (posting participation on all
/// ranks `0..P`, publishing the route snapshot strictly on rank 0) BEFORE
/// advancing `participated_gen`, `settled_gen`, and `cursor += 1`. On error,
/// records a persistent terminal fault and returns `Err`.
fn advance_self_gated_generation(
    shared: &ReactorShared,
    cursor: &mut u64,
    record_step: impl FnOnce(u64) -> Result<Option<PendingMeshCompletion>, String>,
) -> Result<(), String> {
    let gen = *cursor;
    let completion = match record_step(gen) {
        Ok(c) => c,
        Err(err) => {
            return Err(shared.record_terminal_fault(err));
        }
    };
    let mut state = shared.state.lock().expect("decode reactor state");
    if let Some(completion) = completion {
        state.pending_retirements.push_back(PendingFlightRetirement {
            gen,
            landing: None,
            mesh: Some(completion),
        });
    }
    state.settled_gen = state.settled_gen.max(gen);
    if shared.has_mesh() {
        shared.participated_gen.fetch_max(gen, Ordering::Release);
    }
    *cursor += 1;
    shared.cv.notify_all();
    Ok(())
}

/// Unwrap a hardware timeline `current()` reading into a monotonic 64-bit
/// generation in `[prev_completed, submitted]`, handling both full 64-bit
/// timelines (Vulkan/Metal/CPU) and 32-bit low-word wrapping timelines (CUDA).
fn unwrap_completed_gen(prev_completed: u64, raw_current: u64, submitted: u64) -> u64 {
    if raw_current >= prev_completed && raw_current <= submitted {
        return raw_current;
    }
    let delta = (raw_current as u32).wrapping_sub(prev_completed as u32) as i32;
    if delta > 0 {
        prev_completed.saturating_add(delta as u64).min(submitted)
    } else {
        prev_completed
    }
}

fn reactor_loop(
    shared: Arc<ReactorShared>,
    land_gate: Timeline<seismic::timeline::Gate>,
    file_gate: Timeline<seismic::timeline::Gate>,
    completed_gen: Timeline<seismic::timeline::Reached>,
) {
    let slot_count = shared.transport.decode_source_slot_count().max(1);
    seismic_io::waited_on();
    let mut cursor: u64 = 1;
    let mut completed_u64: u64 = 0;
    let mut wait_started: Option<Instant> = None;

    // Lock-free per-layer GPU timeline tracking (zero GPU overhead).
    let mut prev_gen: u64 = 0;
    let mut prev_is_reactor: bool = false;
    let mut prev_had_file: bool = false;
    let mut prev_mask_hits_back: bool = false;
    let mut prev_sig_at: Option<Instant> = None;
    let mut prev_gate_open_at: Option<Instant> = None;
    let mut prev_completed_at: Option<Instant> = None;
    let mut self_gated_start_at: Option<Instant> = None;

    let add_tl = |idx: usize, delta: u64| {
        if delta > 0 {
            if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
                bank.add_decode_timeline(idx, delta);
            }
        }
    };

    loop {
        // 1. Check GPU completion cursor (modularly unwrapping 32-bit CUDA
        //    low-word wrap) and retire any proven-complete flights
        //    (`completed_gen >= gen`) through the single retirement owner.
        let submitted_now = shared.submitted_gen.load(Ordering::Acquire);
        match completed_gen.current() {
            Ok(raw_completed) => {
                completed_u64 =
                    unwrap_completed_gen(completed_u64, raw_completed, submitted_now.max(cursor));
            }
            Err(err) => {
                let _ = shared.record_terminal_fault(format!(
                    "decode completed_gen timeline query failed: {err}"
                ));
                break;
            }
        }
        let completed = completed_u64;

        // 0. Sample lock-free transitions for `prev_gen` (`land_gate` open & `completed_gen`).
        if prev_gen > 0 {
            let final_gate = if prev_mask_hits_back { &file_gate } else { &land_gate };
            if prev_is_reactor && prev_gate_open_at.is_none() && final_gate.signalled(prev_gen).unwrap_or(false) {
                let now = Instant::now();
                prev_gate_open_at = Some(now);
                if let Some(sig) = prev_sig_at {
                    let ns = now.saturating_duration_since(sig).as_nanos().min(u64::MAX as u128) as u64;
                    add_tl(if prev_had_file { 0 } else { 1 }, ns);
                }
            }
            if prev_completed_at.is_none() && completed >= prev_gen {
                let now = Instant::now();
                prev_completed_at = Some(now);
                if prev_is_reactor {
                    let gate_at = match prev_gate_open_at {
                        Some(t) => t,
                        None => {
                            prev_gate_open_at = Some(now);
                            if let Some(sig) = prev_sig_at {
                                let ns = now.saturating_duration_since(sig).as_nanos().min(u64::MAX as u128) as u64;
                                add_tl(if prev_had_file { 0 } else { 1 }, ns);
                            }
                            now
                        }
                    };
                    let back_ns = now.saturating_duration_since(gate_at).as_nanos().min(u64::MAX as u128) as u64;
                    add_tl(2, back_ns);
                } else if let Some(sg_start) = self_gated_start_at {
                    let sg_ns = now.saturating_duration_since(sg_start).as_nanos().min(u64::MAX as u128) as u64;
                    add_tl(4, sg_ns);
                }
            }
        }

        let has_mesh = shared.has_mesh();
        if retire_completed_and_maybe_advance_cursor(&shared, completed, &mut cursor) {
            if let Some(started) = wait_started.take() {
                shared.observe_layer_compute(started.elapsed());
            }
        }

        shared.cursor_gen.store(cursor, Ordering::Release);
        let submitted = shared.submitted_gen.load(Ordering::Acquire);
        if cursor > submitted {
            shared.phase.store(1, Ordering::SeqCst);
            let state = shared.state.lock().expect("decode reactor state");
            if shared.closed.load(Ordering::SeqCst) {
                break;
            }
            if cursor > shared.submitted_gen.load(Ordering::SeqCst) {
                if state.pending_retirements.is_empty() {
                    // Pure event-driven wait when idle with no pending retirements:
                    // woken immediately by `commit_flight` or `Drop`.
                    let _guard = shared.cv.wait(state).expect("decode reactor state");
                } else {
                    // Retire pending landings as `completed_gen` advances,
                    // bounded by measured `t_layer_compute`.
                    let (_guard, _) = shared
                        .cv
                        .wait_timeout(state, shared.poll_quantum())
                        .expect("decode reactor state");
                }
            }
            shared.phase.store(2, Ordering::Release);
            wait_started = None;
            continue;
        }
        // Skip any reserved generation cancelled before GPU submission committed.
        {
            let mut state = shared.state.lock().expect("decode reactor state");
            if state.cancelled_gens.remove(&cursor) {
                state.settled_gen = state.settled_gen.max(cursor);
                if has_mesh {
                    shared.participated_gen.fetch_max(cursor, Ordering::Release);
                    if let Some(peer) = shared.mesh.get() {
                        peer.omitted_picks.abort_step(cursor);
                        let _ = peer.omitted_picks.record_rank_completed(peer.rank, cursor);
                    }
                }
                cursor += 1;
                shared.cv.notify_all();
                wait_started = None;
                continue;
            }
        }

        // 2. On single-GPU (`!has_mesh`), check the GPU self-gate fast path first.
        //    On `P >= 2` (`has_mesh`), always fall through to the single
        //    `self_gated` owner below so every mesh rank records all-hit
        //    participation and publishes `MeshWatcher`.
        shared.phase.store(2, Ordering::Release);
        if !has_mesh {
            match land_gate.signalled(cursor) {
                Ok(true) => {
                    if let Some(started) = wait_started.take() {
                        shared.observe_layer_compute(started.elapsed());
                    }
                    let mut state = shared.state.lock().expect("decode reactor state");
                    state.settled_gen = state.settled_gen.max(cursor);
                    cursor += 1;
                    shared.cv.notify_all();
                    continue;
                }
                Ok(false) => {}
                Err(err) => {
                    let _ = shared.record_terminal_fault(format!(
                        "decode land_gate timeline query failed at gen {cursor}: {err}"
                    ));
                    break;
                }
            }
        }
        let slot = ((cursor - 1) as usize) % slot_count;
        let ready_words = match shared.transport.decode_ready_slot_words(slot) {
            Ok(w) => w,
            Err(err) => {
                let _ = shared.record_terminal_fault(err);
                break;
            }
        };
        let ready_gen = ready_words.load_u64(READY_RING_READY_GEN as usize);
        std::sync::atomic::fence(Ordering::Acquire);

        if ready_gen == cursor {
            if let Some(started) = wait_started.take() {
                shared.observe_layer_compute(started.elapsed());
            }
            let wait_start = Instant::now();
            let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
            let rows = ready_words.load(READY_RING_ROWS as usize) as u64;
            let sequence = ready_words.load_u64(READY_RING_SEQUENCE as usize);
            let mask_hits_back = ready_words.load(READY_RING_MASK_HITS as usize) != 0;
            let flags = ready_words.load(READY_RING_FLAGS as usize);
            let had_file = (flags & (READY_FLAG_FILE_PENDING as i32)) != 0;
            if let Some(t_comp) = prev_completed_at {
                let gap_ns = wait_start.saturating_duration_since(t_comp).as_nanos().min(u64::MAX as u128) as u64;
                if layer == 0 {
                    add_tl(5, gap_ns);
                } else {
                    add_tl(3, gap_ns);
                }
            }
            add_tl(if had_file { 6 } else { 7 }, 1);

            // Harvest any proven-complete prior flights (`gen <= done_now`) to
            // fold their landings into this layer's residency lock and commit
            // their mesh completions through the same completion gate.
            let done_now = match completed_gen.current() {
                Ok(raw_completed) => {
                    let submitted_now = shared.submitted_gen.load(Ordering::Acquire);
                    completed_u64 = unwrap_completed_gen(completed_u64, raw_completed, submitted_now);
                    completed_u64
                }
                Err(err) => {
                    let _ = land_gate.signal(cursor);
                    let _ = file_gate.signal(cursor);
                    let _ = shared.record_terminal_fault(format!(
                        "decode completed_gen timeline query failed: {err}"
                    ));
                    break;
                }
            };
            let proven_prev = {
                let mut state = shared.state.lock().expect("decode reactor state");
                pop_proven_retirements(&mut state, done_now)
            };
            let mut prev_landings = Vec::new();
            let mut done_mesh = Vec::new();
            for entry in proven_prev {
                if let Some(landing) = entry.landing {
                    prev_landings.push(landing);
                }
                if let Some(completion) = entry.mesh {
                    done_mesh.push(completion);
                }
            }
            if let Some(peer) = shared.mesh.get() {
                for completion in done_mesh {
                    commit_mesh_completion(peer, completion);
                }
            }

            let host_sig_at = std::cell::Cell::new(None::<Instant>);
            let sig_done_at = std::cell::Cell::new(None::<Instant>);
            let outcome: Result<(DecodeLanding, Option<PendingMeshCompletion>), String> = (|| {
                let bank = shared
                    .bank
                    .get()
                    .and_then(Weak::upgrade)
                    .ok_or_else(|| "decode reactor bank dropped while flight active".to_string())?;
                shared.phase.store(3, Ordering::Release);
                let mesh_res = if let Some(peer) = shared.mesh.get() {
                    Some(resolve_mesh_back_sources(
                        peer,
                        &bank,
                        cursor,
                        layer,
                        rows,
                        slot,
                        mask_hits_back,
                        || shared.closed.load(Ordering::Acquire),
                    )?)
                } else {
                    None
                };
                let (landing, mut pending_mesh) = execute_mesh_flight(
                    shared.mesh.get(),
                    cursor,
                    mesh_res.as_ref(),
                    || {
                        let landing = bank.land_decode_misses_unified(
                            layer,
                            sequence,
                            rows,
                            prev_landings,
                            mask_hits_back,
                            has_mesh,
                            slot,
                            |has_own_dma, joined_syncs| {
                                shared.phase.store(4, Ordering::Release);
                                let res = bank.transport().signal_decode_gate(
                                    &land_gate,
                                    cursor,
                                    has_own_dma,
                                    joined_syncs,
                                );
                                let now = Instant::now();
                                host_sig_at.set(Some(now));
                                if !mask_hits_back {
                                    sig_done_at.set(Some(now));
                                    bank.record_dma_host_wait(wait_start.elapsed());
                                }
                                res
                            },
                            |has_own_dma, joined_syncs| {
                                shared.phase.store(4, Ordering::Release);
                                let res = bank.transport().signal_decode_gate(
                                    &file_gate,
                                    cursor,
                                    has_own_dma,
                                    joined_syncs,
                                );
                                let now = Instant::now();
                                sig_done_at.set(Some(now));
                                if had_file {
                                    if let Some(h_at) = host_sig_at.get() {
                                        let overlap_us = now.saturating_duration_since(h_at).as_micros();
                                        tracing::trace!(
                                            layer,
                                            sequence,
                                            gen = cursor,
                                            overlap_window_us = overlap_us,
                                            "chunked DecodeBack_Host overlapped with Phase-B NVMe+H2D"
                                        );
                                    }
                                }
                                bank.record_dma_host_wait(wait_start.elapsed());
                                res
                            },
                        )?;
                        let has_dma = !landing.syncs.is_empty();
                        let landed_vram = if shared.mesh.get().is_some() {
                            landing.landed_vram_slots()
                        } else {
                            Vec::new()
                        };
                        let dma_transfers = landing.census.dma_landed + landing.census.dma_joined;
                        Ok((landing, has_dma, landed_vram, dma_transfers))
                    },
                    |_| Ok(()),
                )?;
                if let Some(ref mut pm) = pending_mesh {
                    pm.flight_ring_slot = slot;
                    pm.flight_gen = cursor;
                    pm.completed_gen_at_issue = done_now;
                }
                Ok((landing, pending_mesh))
            })();

            match outcome {
                Ok((landing, pending_mesh)) => {
                    let mut state = shared.state.lock().expect("decode reactor state");
                    state.pending_retirements.push_back(PendingFlightRetirement {
                        gen: cursor,
                        landing: Some(landing),
                        mesh: pending_mesh,
                    });
                    state.settled_gen = state.settled_gen.max(cursor);
                    if has_mesh {
                        shared.participated_gen.fetch_max(cursor, Ordering::Release);
                    }
                    prev_gen = cursor;
                    prev_is_reactor = true;
                    prev_had_file = had_file;
                    prev_mask_hits_back = mask_hits_back;
                    prev_sig_at = sig_done_at.get().or_else(|| Some(Instant::now()));
                    prev_gate_open_at = None;
                    prev_completed_at = None;
                    cursor += 1;
                    shared.cv.notify_all();
                }
                Err(err) => {
                    // Drop any staged `RawFileEntry` holds so `StagingPool`
                    // slots are never trapped on a faulted flight, and always
                    // raise BOTH `land_gate` and `file_gate` so
                    // `DecodeBack_Host` and `DecodeBack_File` on the GPU compute
                    // stream never deadlock on `WAIT_VALUE_32`.
                    shared
                        .transport
                        .clear_unified_decode_sequence(layer, sequence);
                    let _ = land_gate.signal(cursor);
                    let _ = file_gate.signal(cursor);
                    let _ = shared.record_terminal_fault(err);
                    break;
                }
            }
        } else {
            let self_gated = match land_gate.signalled(cursor) {
                Ok(signalled) => signalled || completed >= cursor,
                Err(err) => {
                    let _ = shared.record_terminal_fault(format!(
                        "decode land_gate timeline query failed at gen {cursor}: {err}"
                    ));
                    break;
                }
            };
            if self_gated {
                // Fast path: `routed_stage_host(cursor)` self-gated on GPU (`flags == 0`),
                // including when `completed >= cursor` already finished on GPU before the
                // reactor woke up. On ALL multi-GPU mesh ranks (`P >= 2`), post this rank's
                // all-hit participation (and publish the route snapshot strictly on rank 0)
                // BEFORE advancing `participated_gen` and `cursor`, and enqueue a
                // `PendingMeshCompletion` so `record_rank_completed` advances `pruned_through`.
                if let Some(started) = wait_started.take() {
                    shared.observe_layer_compute(started.elapsed());
                }
                let now = Instant::now();
                let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
                let rows = ready_words.load(READY_RING_ROWS as usize) as u64;
                let staged_n = shared.transport.count_unique_host_ram_front(slot, layer, rows);
                add_tl(8, 1);
                add_tl(9, staged_n);
                self_gated_start_at = if layer == 0 {
                    if let Some(t_comp) = prev_completed_at {
                        let gap_ns = now.saturating_duration_since(t_comp).as_nanos().min(u64::MAX as u128) as u64;
                        add_tl(5, gap_ns);
                    }
                    Some(now)
                } else {
                    Some(prev_completed_at.unwrap_or(now))
                };
                prev_gen = cursor;
                prev_is_reactor = false;
                prev_had_file = false;
                prev_mask_hits_back = false;
                prev_sig_at = None;
                prev_gate_open_at = Some(now);
                prev_completed_at = None;
                if advance_self_gated_generation(&shared, &mut cursor, |gen| {
                    if let Some(peer) = shared.mesh.get() {
                        let bank = shared.bank.get().and_then(Weak::upgrade).ok_or_else(|| {
                            peer.omitted_picks.abort_step(gen);
                            format!(
                                "rank {} decode reactor bank dropped before self-gated step {gen} could record participation",
                                peer.rank
                            )
                        })?;
                        return handle_mesh_all_hit_step(peer, &bank, gen, layer, rows, slot, staged_n);
                    }
                    Ok(None)
                })
                .is_err()
                {
                    break;
                }
            } else {
                // Either `routed_stage_host(cursor)` has not finished yet, or it
                // self-gated (`flags == 0`) and `DecodeBack(cursor)` is running.
                // Adaptive wait bounded by measured `t_layer_compute`, with
                // lock-free shutdown check on the hot path.
                if shared.closed.load(Ordering::Acquire) {
                    break;
                }
                let started = *wait_started.get_or_insert_with(Instant::now);
                let elapsed = started.elapsed();
                if elapsed < shared.spin_budget() {
                    std::hint::spin_loop();
                } else {
                    let state = shared.state.lock().expect("decode reactor state");
                    if shared.closed.load(Ordering::Acquire) {
                        break;
                    }
                    let (_guard, _) = shared
                        .cv
                        .wait_timeout(state, shared.poll_quantum())
                        .expect("decode reactor state");
                }
            }
        }
    }
}

/// Pre-DMA resolution outcome for one rank on one streamed decode flight.
/// Held across `land_decode_misses_unified` + `signal_decode_gate`, then
/// packaged into [`PendingMeshCompletion`] and committed ONLY once
/// `completed_gen >= step` proves `DecodeBack` finished reading the flight.
#[derive(Debug, Default)]
struct MeshStepResolution {
    /// Count of host-tier misses already SM-staged into `stage_base + s` on
    /// this rank by `routed_stage_host` and retained for GPU `DecodeBack`.
    /// Never admitted as Tier-0 VRAM ownership in `MeshExpertBank`.
    sm_staged_here: u64,
    /// Count of non-absent picks handed to GPU compute on this rank.
    consumed_non_absent: u64,
}

/// Execute transfer landing + `land_gate` signal and stage a deferred
/// [`PendingMeshCompletion`] ONLY when both succeed.
///
/// - Never commits Tier-0 admission, transfer counts, or `experts_consumed`
///   before `completed_gen >= step` proves `DecodeBack` finished.
/// - On any transfer or gate failure, marks `peer.cancelled` and returns `Err`
///   with zero Tier-0 admission, zero transfer count, and zero consumption.
fn execute_mesh_flight<T>(
    peer: Option<&MeshReactorPeer>,
    step: u64,
    resolution: Option<&MeshStepResolution>,
    land: impl FnOnce() -> Result<(T, bool, Vec<LandedVramSlot>, u64), String>,
    signal_gate: impl FnOnce(bool) -> Result<(), String>,
) -> Result<(T, Option<PendingMeshCompletion>), String> {
    let (landing, has_dma, landed_vram, dma_transfers) = match land() {
        Ok(v) => v,
        Err(err) => {
            if let Some(peer) = peer {
                peer.cancelled.store(true, Ordering::Release);
            }
            return Err(err);
        }
    };
    if let Err(err) = signal_gate(has_dma) {
        if let Some(peer) = peer {
            peer.cancelled.store(true, Ordering::Release);
        }
        return Err(err);
    }
    let pending = match (peer, resolution) {
        (Some(_), Some(res)) => Some(PendingMeshCompletion {
            step,
            landed_vram,
            completed_transfers: dma_transfers + res.sm_staged_here,
            consumed_non_absent: res.consumed_non_absent,
            flight_ring_slot: 0,
            flight_gen: step,
            completed_gen_at_issue: 0,
        }),
        _ => None,
    };
    Ok((landing, pending))
}

/// Commit transport-owned Tier-0 VRAM landings, missed-expert traces, and
/// honest transfer/consumption counters ONLY AFTER `completed_gen >= step`
/// proves `DecodeBack` finished reading the flight.
///
/// - Admits ONLY genuine physical VRAM Tier-0 landings (`completion.landed_vram`)
///   using the exact transport-owned `(rank, slot_id, lease_generation)` —
///   never independently allocates a shadow slot, never fabricates a
///   generation counter, and never admits temporary SM-stage or bypass misses.
fn commit_mesh_completion(peer: &MeshReactorPeer, completion: PendingMeshCompletion) {
    if !completion.landed_vram.is_empty() {
        let mut mesh_bank = peer.bank.lock().expect("MeshExpertBank lock poisoned");
        for landed in &completion.landed_vram {
            match mesh_bank.record_transport_landing(
                ExpertKey::new(landed.layer, landed.expert),
                peer.rank,
                landed.group,
                landed.slot_id,
                landed.lease_generation,
            ) {
                TransportLandingOutcome::Recorded {
                    location,
                    lease_generation,
                    ..
                } => {
                    debug_assert_eq!(location.rank as usize, peer.rank);
                    debug_assert_eq!(location.slot, landed.slot_id);
                    peer.counters.record_missed_trace(MissedExpertTrace {
                        step: completion.step,
                        layer: landed.layer,
                        expert: landed.expert,
                        rank: location.rank as usize,
                        group: landed.group,
                        slot_id: location.slot,
                        slot_generation: lease_generation,
                        flight_ring_slot: completion.flight_ring_slot,
                        flight_gen: completion.flight_gen,
                        completed_gen_at_issue: completion.completed_gen_at_issue,
                    });
                }
                TransportLandingOutcome::StaleRejected { .. } => {
                    // Delayed completion for a physical `(group, slot)` already
                    // reused by a newer `lease_generation`; never overwrite
                    // newer ownership or emit a stale trace.
                }
            }
        }
    }
    if completion.completed_transfers > 0 {
        peer.counters
            .transfers_served
            .fetch_add(completion.completed_transfers, Ordering::Relaxed);
    }
    if completion.consumed_non_absent > 0 {
        peer.counters
            .experts_consumed
            .fetch_add(completion.consumed_non_absent, Ordering::Relaxed);
    }
    // Record this rank's completion in the shared all-participant watermark;
    // `pruned_through` advances ONLY to `min_{r in 0..P} rank_completed[r]`.
    let _ = peer
        .omitted_picks
        .record_rank_completed(peer.rank, completion.step);
}

/// Wait for rank 0 to publish `step` in `SharedRouteTable` (with canonical
/// `(row, pick, expert)` identities) and commit `miss_sites_step >= step`,
/// checking `peer.cancelled` and `is_closed()` on every spin so a rank-0 fault
/// or teardown can never spin forever.
fn wait_for_mesh_step(
    peer: &MeshReactorPeer,
    step: u64,
    mut is_closed: impl FnMut() -> bool,
) -> Result<Vec<PublishedPick>, String> {
    let reader = peer.watcher.reader(peer.rank);
    let mut spins = 0u32;
    let (_published_layer, entries) = loop {
        if peer.omitted_picks.is_step_aborted(step) {
            return Err(format!(
                "rank {} mesh decode aborted for cancelled step {step} while waiting for MeshWatcher",
                peer.rank
            ));
        }
        if peer.cancelled.load(Ordering::Acquire) || is_closed() {
            return Err(format!(
                "rank {} mesh decode cancelled/closed while waiting for MeshWatcher step {step}",
                peer.rank
            ));
        }
        match reader.read_step_entries(step) {
            Ok(res) => break res,
            Err(ReadError::NotPublished | ReadError::InProgress) => {
                if spins < 256 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
            Err(ReadError::Expired) => {
                return Err(format!(
                    "rank {} MeshWatcher route snapshot expired for step {step}",
                    peer.rank
                ));
            }
        }
    };

    let mut site_spins = 0u32;
    while peer.miss_sites_step.load(Ordering::Acquire) < step {
        if peer.omitted_picks.is_step_aborted(step) {
            return Err(format!(
                "rank {} mesh decode aborted for cancelled step {step} while waiting for miss_sites",
                peer.rank
            ));
        }
        if peer.cancelled.load(Ordering::Acquire) || is_closed() {
            return Err(format!(
                "rank {} mesh decode cancelled/closed while waiting for miss_sites step {step}",
                peer.rank
            ));
        }
        if site_spins < 256 {
            std::hint::spin_loop();
            site_spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
    Ok(entries)
}

/// Core production self-gated all-hit handler for ANY mesh rank `0..P`:
/// posts local all-hit participation into `OmittedPickRegistry`, publishes the
/// canonical route snapshot strictly on rank 0 (`PUBLISHER_RANK`), and returns
/// the deferred [`PendingMeshCompletion`] unconditionally so
/// `record_rank_completed(peer.rank, step)` always advances `pruned_through`.
fn record_mesh_all_hit_picks(
    peer: &MeshReactorPeer,
    step: u64,
    visit_layer: usize,
    physical_stack: usize,
    rows: u64,
    picks: Vec<RoutedPick>,
    cpu_assigned_experts: &BTreeSet<u32>,
    host_lookup: impl Fn(ExpertKey) -> Option<u32>,
    staged_n: u64,
) -> Result<Option<PendingMeshCompletion>, String> {
    let stack_u32 = u32::try_from(physical_stack)
        .map_err(|_| "streamed physical stack index exceeds u32")?;
    let non_absent = picks.len() as u64;
    // Every mesh rank posts its all-hit participation keyed by logical
    // `visit_layer` (matching `resolve_mesh_back_sources`) so mixed-rank
    // looped visits never wait on mismatched keys in `OmittedPickRegistry`.
    let _ = peer
        .omitted_picks
        .post_participation(step, visit_layer, peer.rank, &picks, &[]);
    if peer.rank == PUBLISHER_RANK {
        let req = MeshRouteRequest {
            step,
            layer: stack_u32,
            rows: rows as u32,
            picks,
        };
        let mesh_bank = peer.bank.lock().expect("MeshExpertBank lock poisoned");
        let publisher = peer
            .watcher
            .publisher(peer.rank)
            .ok_or_else(|| "rank 0 failed to claim MeshWatcher publisher".to_string())?;
        let summary = publisher.resolve_and_publish(
            &req,
            &mesh_bank,
            &peer.rates,
            0.0,
            host_lookup,
            |key| cpu_assigned_experts.contains(&key.expert),
        );
        peer.miss_sites_step.store(step, Ordering::Release);
        peer.counters.steps_resolved.fetch_add(1, Ordering::Relaxed);
        peer.counters
            .tier0_hits
            .fetch_add(summary.tier0_hits as u64, Ordering::Relaxed);
        let miss_count = (summary.host_tier_hits + summary.cpu_sited + summary.file_misses) as u64;
        peer.counters
            .host_misses
            .fetch_add(miss_count, Ordering::Relaxed);
    }
    // `staged_n` is this rank's exact unique physical host-RAM stagings from
    // `count_unique_host_ram_front` (same units as `sm_staged_here` on the
    // ordinary path); deferred until this rank's completion advances.
    Ok(Some(PendingMeshCompletion {
        step,
        landed_vram: Vec::new(),
        completed_transfers: staged_n,
        consumed_non_absent: non_absent,
        flight_ring_slot: 0,
        flight_gen: step,
        completed_gen_at_issue: 0,
    }))
}

/// Handle a self-gated step (`s_flags == 0`: Tier-0 hits and/or SM self-staged
/// host-RAM misses) on ANY mesh rank `0..P` by decoding `front_sources` and
/// delegating to [`record_mesh_all_hit_picks`].
fn handle_mesh_all_hit_step(
    peer: &MeshReactorPeer,
    bank: &ExpertBank,
    step: u64,
    layer: usize,
    rows: u64,
    slot: usize,
    staged_n: u64,
) -> Result<Option<PendingMeshCompletion>, String> {
    let physical_stack = bank.plan().stack_of(layer);
    let selected = bank.transport().decode_selected();
    if selected == 0 {
        return record_mesh_all_hit_picks(
            peer,
            step,
            layer,
            physical_stack,
            rows,
            Vec::new(),
            &BTreeSet::new(),
            |_| None,
            staged_n,
        );
    }
    let count = (rows as usize) * selected;
    let front = bank.transport().front_sources_words(slot);
    let site_base = (SOURCE_SITE as usize) * count;
    let mut picks = Vec::with_capacity(count);
    let mut cpu_assigned_experts: BTreeSet<u32> = BTreeSet::new();
    for idx in 0..count {
        let row = (idx / selected) as u32;
        let pick_slot = (idx % selected) as u32;
        let raw = front.load(idx);
        if raw == -1 {
            continue;
        }
        let expert = bank.decode_source_expert(layer, raw).ok_or_else(|| {
            format!(
                "rank {} all-hit front_sources[{idx}] = {raw} at layer {layer} did not map to a real expert ID",
                peer.rank
            )
        })?;
        if front.load(site_base + idx) >= 0 {
            cpu_assigned_experts.insert(expert);
        }
        picks.push(RoutedPick::with_pick(row, pick_slot, expert));
    }
    record_mesh_all_hit_picks(
        peer,
        step,
        layer,
        physical_stack,
        rows,
        picks,
        &cpu_assigned_experts,
        |key| bank.host_tier_slot(layer, key.expert),
        staged_n,
    )
}

/// Action taken for one local pick `(row, pick, expert)` on `peer_rank` after
/// matching against the canonical [`PublishedPick`] snapshot from rank 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalPickAction {
    /// Already computed by `DecodeFront` on this rank; mask `back[idx] = -1`
    /// and count as consumed.
    MaskAlreadyHandled,
    /// Owned by a peer rank or unassigned absent; mask `back[idx] = -1` and
    /// do NOT count as consumed.
    MaskOtherRank,
    /// Bind `back[idx]` directly to the published Tier-0 VRAM `slot_id` (and
    /// clear `site_base + idx = -1`), counting as consumed.
    BindTier0Slot(u32),
    /// Keep `back[idx]` intact (negative miss code, SM-stage slot, or local
    /// hit) for `land_decode_misses_unified` / `DecodeBack`.
    KeepLocalBack { consumed: bool, count_sm_stage: bool },
}

/// Match one consumer's local pick against rank 0's canonical
/// `(row, pick, expert) -> ResolvedLocation` map (never zipping locally
/// filtered vectors).
///
/// - Ordinary already-assigned picks (`Tier0`, `CpuSite`, `Absent`, or
///   `HostTier`/`FileTier` present in `site_map`) NEVER invoke
///   `resolve_omitted` (zero wait, zero cross-rank coordination).
/// - Omitted picks (`None` in `published_by_identity`) and unassigned
///   `HostTier` misses arbitrate strictly through the flight-scoped `P`-rank
///   participation snapshot (`resolve_omitted`):
///   - If any participating rank posted a `FrontHit` on `(row, pick, expert)`,
///     every `BackMiss` rank returns `MaskOtherRank` (100% arrival-order
///     independent, strictly 1 contribution).
///   - Otherwise (`front_hit_mask == 0`), the lowest participating `BackMiss`
///     rank is the sole owner (even if a non-participating rank holds the expert
///     in Tier-0!).
#[allow(clippy::too_many_arguments)]
fn bind_local_pick(
    peer_rank: usize,
    identity: RoutedPick,
    front_hit: bool,
    mask_hits_back: bool,
    published_by_identity: &HashMap<RoutedPick, ResolvedLocation>,
    site_map: Option<&HashMap<u32, MeshSite>>,
    verify_local_slot: impl FnOnce(u32) -> bool,
    resolve_omitted: impl FnOnce() -> Result<OmittedResolution, String>,
) -> Result<LocalPickAction, String> {
    let mut resolver = Some(resolve_omitted);
    let mut resolve_once = || {
        resolver
            .take()
            .expect("invariant violated: omitted resolver called twice")()
    };
    let site_assigned = |site_map: Option<&HashMap<u32, MeshSite>>| -> Option<bool> {
        site_map.and_then(|m| m.get(&identity.expert)).map(|site| match *site {
            MeshSite::GpuLink { rank } | MeshSite::GpuCopy { rank } => rank == peer_rank,
            MeshSite::Cpu => peer_rank == PUBLISHER_RANK,
        })
    };
    match published_by_identity.get(&identity).copied() {
        Some(ResolvedLocation::Tier0 {
            owner_rank,
            slot_id,
        }) => {
            if owner_rank as usize == peer_rank {
                if mask_hits_back && front_hit {
                    Ok(LocalPickAction::MaskAlreadyHandled)
                } else if verify_local_slot(slot_id) {
                    Ok(LocalPickAction::BindTier0Slot(slot_id))
                } else {
                    Ok(LocalPickAction::KeepLocalBack {
                        consumed: true,
                        count_sm_stage: false,
                    })
                }
            } else {
                Ok(LocalPickAction::MaskOtherRank)
            }
        }
        Some(ResolvedLocation::HostTier { .. }) => {
            if let Some(assigned_here) = site_assigned(site_map) {
                return Ok(if assigned_here {
                    LocalPickAction::KeepLocalBack {
                        consumed: true,
                        count_sm_stage: true,
                    }
                } else {
                    LocalPickAction::MaskOtherRank
                });
            }
            match resolve_once()? {
                OmittedResolution::BackMissOwner { owner_rank } if owner_rank == peer_rank => {
                    Ok(LocalPickAction::KeepLocalBack {
                        consumed: true,
                        count_sm_stage: true,
                    })
                }
                _ => Ok(LocalPickAction::MaskOtherRank),
            }
        }
        Some(ResolvedLocation::CpuSite { .. }) => {
            if peer_rank == PUBLISHER_RANK {
                Ok(LocalPickAction::KeepLocalBack {
                    consumed: true,
                    count_sm_stage: false,
                })
            } else {
                Ok(LocalPickAction::MaskOtherRank)
            }
        }
        Some(ResolvedLocation::FileTier) => {
            let assigned_here = site_assigned(site_map).unwrap_or(peer_rank == PUBLISHER_RANK);
            Ok(if assigned_here {
                LocalPickAction::KeepLocalBack {
                    consumed: true,
                    count_sm_stage: false,
                }
            } else {
                LocalPickAction::MaskOtherRank
            })
        }
        Some(ResolvedLocation::Absent) => Ok(LocalPickAction::MaskOtherRank),
        None => {
            // Canonical `(row, pick, expert)` was absent (`-1`) on rank 0 while
            // present locally on `peer_rank`. If `site_map` explicitly assigned
            // `expert` (from another row/pick of the same expert), obey it;
            // otherwise resolve from the flight-scoped `P`-rank participation
            // snapshot (actual `FrontHit` vs `BackMiss` participation, NOT
            // Tier-0 residency).
            if let Some(assigned_here) = site_assigned(site_map) {
                if !front_hit {
                    return Ok(if assigned_here {
                        LocalPickAction::KeepLocalBack {
                            consumed: true,
                            count_sm_stage: true,
                        }
                    } else {
                        LocalPickAction::MaskOtherRank
                    });
                }
            }
            match resolve_once()? {
                OmittedResolution::FrontHitHandled { peer_is_front_hit } => {
                    if peer_is_front_hit {
                        if mask_hits_back {
                            Ok(LocalPickAction::MaskAlreadyHandled)
                        } else {
                            Ok(LocalPickAction::KeepLocalBack {
                                consumed: true,
                                count_sm_stage: false,
                            })
                        }
                    } else {
                        Ok(LocalPickAction::MaskOtherRank)
                    }
                }
                OmittedResolution::BackMissOwner { owner_rank } => {
                    if owner_rank == peer_rank {
                        Ok(LocalPickAction::KeepLocalBack {
                            consumed: true,
                            count_sm_stage: true,
                        })
                    } else {
                        Ok(LocalPickAction::MaskOtherRank)
                    }
                }
                OmittedResolution::ExpiredOrAbsent => Ok(LocalPickAction::MaskOtherRank),
            }
        }
    }
}

/// Multi-GPU (`P >= 2`) `MeshWatcher` + `MeshExpertBank` + `serve_mesh_misses`
/// resolution for one unified streamed decode flight `step` at `layer`.
///
/// - Rank `0` (`PUBLISHER_RANK`) resolves the step's real expert IDs once via
///   `MeshWatcher::publisher(0).resolve_and_publish` using actual host-tier
///   and CPU-site backing, runs `serve_mesh_misses` on Tier-0 misses with
///   per-layer/per-rank `ExpertLines`, and publishes the resolved snapshot
///   without mutating `MeshExpertBank` ownership before DMA completes.
/// - Every rank `r in 0..P` reads `MeshWatcher::reader(r).read_step(step)`
///   with cancellation checks and masks out picks owned by other ranks.
/// - Post-DMA ownership admission and honest `transfers_served` /
///   `experts_consumed` increments happen in [`commit_mesh_post_dma`] ONLY
///   after `land_decode_misses_unified` + `signal_decode_gate` succeed.
#[allow(clippy::too_many_arguments)]
fn resolve_mesh_back_sources(
    peer: &MeshReactorPeer,
    bank: &ExpertBank,
    step: u64,
    layer: usize,
    rows: u64,
    slot: usize,
    mask_hits_back: bool,
    mut is_closed: impl FnMut() -> bool,
) -> Result<MeshStepResolution, String> {
    let selected = bank.transport().decode_selected();
    if selected == 0 {
        return Ok(MeshStepResolution::default());
    }
    let count = (rows as usize) * selected;
    let back = bank.transport().back_sources_words(slot);
    let front = bank.transport().front_sources_words(slot);
    let back_is_dev_mirrored = bank.transport().has_back_sources_dev(slot);
    let site_base = (SOURCE_SITE as usize) * count;

    // Decode every non-absent pick's REAL expert ID from `front_sources`
    // (`>= 0` VRAM hit slot or `<= -2` host-tier record, preserved intact even
    // when `routed_stage_host` SM-staged `back_sources[idx]` to `stage_base + s`).
    // On discrete CUDA (`back_is_dev_mirrored`), `routed_stage_host` writes GPU
    // `back_sources_dev` rather than host `back_sources_words`, so host `back`
    // must never be read as input and is initialized cleanly from `front`.
    let group = bank.plan().layers().get(layer).map(|l| l.group).unwrap_or(0);
    let stage_base = bank.transport().stage_base(group).unwrap_or(u64::MAX) as i32;
    let mut pick_indices: Vec<usize> = Vec::with_capacity(count);
    let mut pick_experts: Vec<u32> = Vec::with_capacity(count);
    let mut local_front_hits: Vec<RoutedPick> = Vec::new();
    let mut local_back_misses: Vec<RoutedPick> = Vec::new();
    let mut cpu_assigned_experts: BTreeSet<u32> = BTreeSet::new();
    for idx in 0..count {
        let front_raw = front.load(idx);
        let site_word = front.load(site_base + idx);
        let raw = if front_raw != -1 {
            front_raw
        } else if back_is_dev_mirrored {
            back.store(idx, -1);
            back.store(
                site_base + idx,
                if mask_hits_back && site_word == -2 { -1 } else { site_word },
            );
            -1
        } else {
            back.load(idx)
        };
        if raw == -1 {
            continue;
        }
        let expert = bank.decode_source_expert(layer, raw).ok_or_else(|| {
            format!(
                "rank {} source word[{idx}] = {raw} (front={front_raw}, back={}) at layer {layer} did not map to a real expert ID",
                peer.rank,
                back.load(idx),
            )
        })?;
        if site_word >= 0 {
            cpu_assigned_experts.insert(expert);
        }
        let identity = RoutedPick::with_pick((idx / selected) as u32, (idx % selected) as u32, expert);
        if front_raw >= 0 {
            local_front_hits.push(identity);
        } else {
            local_back_misses.push(identity);
        }
        pick_indices.push(idx);
        pick_experts.push(expert);
    }
    // Post this rank's local participation for `(step, layer)` before any
    // destructive masking so omitted picks have a coherent `P`-rank snapshot.
    let _ = peer.omitted_picks.post_participation(
        step,
        layer,
        peer.rank,
        &local_front_hits,
        &local_back_misses,
    );

    // Build deterministic pick list with canonical `(row, pick, expert)`
    // identities for `MeshWatcher` publication on rank 0, keyed by canonical
    // `physical_stack` so looped/shared-stack visits never alias or index OOB.
    let physical_stack = bank.plan().stack_of(layer) as u32;
    if peer.rank == PUBLISHER_RANK {
        let picks: Vec<RoutedPick> = pick_indices
            .iter()
            .zip(&pick_experts)
            .map(|(&idx, &expert)| {
                RoutedPick::with_pick((idx / selected) as u32, (idx % selected) as u32, expert)
            })
            .collect();
        let req = MeshRouteRequest {
            step,
            layer: physical_stack,
            rows: rows as u32,
            picks,
        };
        let mesh_bank = peer.bank.lock().expect("MeshExpertBank lock poisoned");
        let publisher = peer
            .watcher
            .publisher(peer.rank)
            .ok_or_else(|| "rank 0 failed to claim MeshWatcher publisher".to_string())?;
        let summary = publisher.resolve_and_publish(
            &req,
            &mesh_bank,
            &peer.rates,
            0.0,
            |key| bank.host_tier_slot(layer, key.expert),
            |key| cpu_assigned_experts.contains(&key.expert),
        );
        drop(mesh_bank);
        peer.counters.steps_resolved.fetch_add(1, Ordering::Relaxed);
        peer.counters
            .tier0_hits
            .fetch_add(summary.tier0_hits as u64, Ordering::Relaxed);
        let miss_count = (summary.host_tier_hits + summary.cpu_sited + summary.file_misses) as u64;
        peer.counters
            .host_misses
            .fetch_add(miss_count, Ordering::Relaxed);
        if !summary.balance.misses.is_empty() {
            let p = peer.rank_banks.len();
            let fallback_layer = peer
                .per_layer_gpu_lines
                .get(layer)
                .or_else(|| peer.per_layer_gpu_lines.first())
                .ok_or_else(|| "missing per_layer_gpu_lines in MeshReactorPeer".to_string())?;
            let layer_lines: Vec<ExpertLines> = (0..p)
                .map(|r| {
                    peer.rank_banks[r]
                        .upgrade()
                        .and_then(|b| b.priced_lines())
                        .and_then(|priced| priced.get(layer).copied())
                        .unwrap_or(fallback_layer[r])
                })
                .collect();
            let mut per_gpu_hits: Vec<Vec<Hits>> = vec![Vec::new(); p];
            for entry in &summary.balance.assigned {
                let g = entry.assigned_rank as usize;
                if g < p {
                    per_gpu_hits[g].push(Hits {
                        rows: f64::from(entry.row_count),
                        experts: 1.0,
                    });
                }
            }
            let misses: Vec<Miss> = summary
                .balance
                .misses
                .iter()
                .map(|&(_, row_count)| Miss {
                    rows: f64::from(row_count),
                    ready_seconds: 0.0,
                })
                .collect();
            let served = serve_mesh_misses(
                &layer_lines,
                peer.interconnect,
                0.0,
                Pass::Decode,
                &per_gpu_hits,
                &misses,
            );
            // Publish ONLY the planned miss-site assignments (indexed by real
            // expert ID); NEVER admit into `MeshExpertBank` or increment
            // `transfers_served` before DMA completes!
            let mut site_map = HashMap::with_capacity(misses.len());
            for (&(exp, _), &site) in summary.balance.misses.iter().zip(&served.sites) {
                site_map.insert(exp, site);
            }
            let mut guard = peer.miss_sites.lock().expect("mesh miss_sites lock");
            guard.retain(|&(s, _), _| s + 16 >= step);
            guard.insert((step, layer), site_map);
        }
        peer.miss_sites_step.store(step, Ordering::Release);
    }

    // All ranks `0..P` read the published snapshot with canonical
    // `(row, pick, expert)` identities and cancellation/shutdown checks.
    let published = wait_for_mesh_step(peer, step, &mut is_closed)?;
    let published_by_identity: HashMap<RoutedPick, ResolvedLocation> = published
        .into_iter()
        .map(|entry| (entry.pick, entry.location))
        .collect();
    let site_map = {
        let guard = peer.miss_sites.lock().expect("mesh miss_sites lock");
        guard.get(&(step, layer)).cloned()
    };

    let mut resolution = MeshStepResolution::default();
    let mut sm_stage_seen: BTreeSet<u32> = BTreeSet::new();
    for (&idx, &expert) in pick_indices.iter().zip(&pick_experts) {
        let identity = RoutedPick::with_pick(
            (idx / selected) as u32,
            (idx % selected) as u32,
            expert,
        );
        let front_raw = front.load(idx);
        let front_hit = front_raw >= 0;
        let action = bind_local_pick(
            peer.rank,
            identity,
            front_hit,
            mask_hits_back,
            &published_by_identity,
            site_map.as_ref(),
            |slot_id| bank.decode_source_expert(layer, slot_id as i32) == Some(expert),
            || {
                peer.omitted_picks.resolve_omitted(
                    step,
                    layer,
                    identity,
                    peer.rank,
                    &peer.cancelled,
                    &mut is_closed,
                )
            },
        )?;
        match action {
            LocalPickAction::MaskAlreadyHandled => {
                resolution.consumed_non_absent += 1;
                back.store(idx, -1);
                back.store(site_base + idx, -1);
            }
            LocalPickAction::MaskOtherRank => {
                back.store(idx, -1);
                back.store(site_base + idx, -1);
            }
            LocalPickAction::BindTier0Slot(slot_id) => {
                resolution.consumed_non_absent += 1;
                back.store(idx, slot_id as i32);
                back.store(site_base + idx, -1);
            }
            LocalPickAction::KeepLocalBack {
                consumed,
                count_sm_stage,
            } => {
                if back_is_dev_mirrored {
                    let back_word = if mask_hits_back && front_raw >= 0 {
                        -1
                    } else {
                        front_raw
                    };
                    let site_word = front.load(site_base + idx);
                    back.store(idx, back_word);
                    back.store(
                        site_base + idx,
                        if mask_hits_back && site_word == -2 { -1 } else { site_word },
                    );
                }
                if consumed {
                    resolution.consumed_non_absent += 1;
                }
                if !back_is_dev_mirrored
                    && count_sm_stage
                    && back.load(idx) >= stage_base
                    && sm_stage_seen.insert(expert)
                {
                    resolution.sm_staged_here += 1;
                }
            }
        }
    }
    std::sync::atomic::fence(Ordering::Release);
    Ok(resolution)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// If a reserved unified decode flight is cancelled before GPU submission
    /// commits (e.g. bind/attach/flush refusal), `submitted_gen` is never
    /// published for that generation so `drain()` returns immediately without
    /// hanging, and a subsequent committed flight still settles cleanly.
    #[test]
    fn cancelled_unsubmitted_flight_never_hangs_drain_and_subsequent_commit_settles() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker_gate = land_gate.clone();
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let worker_file_gate = file_gate.clone();
        let worker_completed = completed_gen.clone();
        let worker = seismic::threads::spawn("test-decode-reactor", move || {
            reactor_loop(worker_shared, worker_gate, worker_file_gate, worker_completed);
        })
        .unwrap();
        let reactor = DecodeReactor {
            land_gate: land_gate.clone(),
            land_gate_dev_addr: 0,
            file_gate,
            file_gate_dev_addr: 0,
            completed_gen: completed_gen.clone(),
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..crate::experts::transport::decode_source_slots_for(4, 2))
                .map(|_| AtomicU64::new(0))
                .collect(),
            shared,
            worker: Some(worker),
        };

        // Reserve gen 1, then cancel it (simulating bind/attach/flush failure).
        let gen1 = reactor.next_gen.fetch_add(1, Ordering::Relaxed);
        reactor.slot_last_gen[0].store(gen1, Ordering::Release);
        reactor.cancel_flight(gen1);
        assert_eq!(reactor.slot_last_gen[0].load(Ordering::Acquire), 0);
        assert_eq!(reactor.shared.submitted_gen.load(Ordering::Acquire), 0);
        // Refusal drain must return immediately without hanging.
        reactor.drain().unwrap();

        // Next flight (gen 2) commits and completes on GPU (self-gated via land_gate + completed_gen):
        // reactor must skip cancelled gen 1 and settle gen 2 cleanly.
        let gen2 = reactor.next_gen.fetch_add(1, Ordering::Relaxed);
        assert_eq!(gen2, 2);
        land_gate.signal(gen2).unwrap();
        completed_gen.reach(gen2).unwrap();
        reactor.commit_flight(gen2);
        reactor.drain_through(gen2).unwrap();
        reactor.drain().unwrap();
    }

    fn make_test_mesh_peer(
        rank: usize,
        watcher: Arc<MeshWatcher>,
        bank: Arc<Mutex<MeshExpertBank>>,
        miss_sites: Arc<Mutex<HashMap<(u64, usize), HashMap<u32, MeshSite>>>>,
        miss_sites_step: Arc<AtomicU64>,
        cancelled: Arc<AtomicBool>,
        counters: Arc<MeshBankCounters>,
    ) -> MeshReactorPeer {
        let lines = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);
        MeshReactorPeer {
            rank,
            watcher,
            bank,
            rates: vec![1.0, 1.0],
            per_layer_gpu_lines: vec![vec![lines, lines]],
            rank_banks: vec![Weak::new(), Weak::new()],
            interconnect: InterconnectKind::HostStaged,
            miss_sites,
            miss_sites_step,
            omitted_picks: Arc::new(OmittedPickRegistry::new(2)),
            cancelled,
            counters,
        }
    }

    /// Astra `m74gqf` #1a: inject real failures at BOTH the transfer path AND
    /// the gate-signal path through the actual production helper
    /// `execute_mesh_flight` -> prove zero transfer count, zero Tier-0
    /// admission, zero consumption, zero traces, and `peer.cancelled == true`.
    #[test]
    fn mesh_flight_refusal_at_transfer_and_gate_zero_admission_and_consumption() {
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            8,
            1024,
            &[4, 4],
            &[1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );
        let resolution = MeshStepResolution {
            sm_staged_here: 1,
            consumed_non_absent: 2,
        };

        // 1. Transfer failure through `execute_mesh_flight`.
        let err = execute_mesh_flight::<()>(
            Some(&peer0),
            1,
            Some(&resolution),
            || Err("injected DMA transfer failure".into()),
            |_| panic!("gate must not be signalled when transfer fails"),
        )
        .expect_err("transfer failure must return Err");
        assert!(err.contains("injected DMA transfer failure"));
        assert!(peer0.cancelled.load(Ordering::Acquire));
        let snap = counters.snapshot();
        assert_eq!(snap.transfers_served, 0);
        assert_eq!(snap.experts_consumed, 0);
        assert!(counters.missed_traces().is_empty());
        assert!(!bank.lock().unwrap().residency(ExpertKey::new(0, 5)).is_resident());

        // 2. Gate-signal failure after transfer succeeded through `execute_mesh_flight`.
        peer0.cancelled.store(false, Ordering::Release);
        let err = execute_mesh_flight::<()>(
            Some(&peer0),
            2,
            Some(&resolution),
            || {
                Ok((
                    (),
                    true,
                    vec![LandedVramSlot {
                        group: 0,
                        layer: 0,
                        expert: 5,
                        slot_id: 3,
                        lease_generation: 77,
                    }],
                    1,
                ))
            },
            |_| Err("injected land_gate signal failure".into()),
        )
        .expect_err("gate failure must return Err");
        assert!(err.contains("injected land_gate signal failure"));
        assert!(peer0.cancelled.load(Ordering::Acquire));
        let snap = counters.snapshot();
        assert_eq!(snap.transfers_served, 0);
        assert_eq!(snap.experts_consumed, 0);
        assert!(counters.missed_traces().is_empty());
        assert!(
            !bank.lock().unwrap().residency(ExpertKey::new(0, 5)).is_resident(),
            "gate failure must never admit Tier-0 ownership"
        );
    }

    /// Astra `m74gqf` #1b + `m9qcsc` #1: delayed `completed_gen` — step lands
    /// a real `DecodeLanding` pinning `DestSlot { group: 0, slot: 6 }` and
    /// signals `land_gate`, but `completed_gen` has NOT yet advanced -> prove
    /// the real `DecodeLanding` stays pinned in `ExpertTransport`, ZERO
    /// premature Tier-0 admission, ZERO premature consumption, and ZERO
    /// premature trace until `completed_gen` advances; then prove both the
    /// `DecodeLanding` pin release AND exact transport-owned
    /// `(rank, group, slot_id, lease_generation)` admission & trace fire once
    /// `completed_gen` advances.
    #[test]
    fn mesh_completion_deferred_until_completed_gen_advances_with_transport_slot() {
        use crate::experts::transport::{DecodeLayerCensus, DestSlot, IssuedDemandBatch};

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let pinned_dest = DestSlot { group: 0, slot: 6 };
        let mut tx = IssuedDemandBatch::new(Arc::clone(&transport), 0, 1);
        for lease in transport.pin_hit_records(0, &[6]) {
            tx.record_hit_lease(lease);
        }
        let real_landing = tx.into_landing(DecodeLayerCensus::default());
        assert!(
            !transport.can_reuse_slot(pinned_dest),
            "real DecodeLanding must pin DestSlot (0, 6) while in flight"
        );

        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            8,
            1024,
            &[8, 8],
            &[1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::with_rate_source(MeshRateSource::Measured));
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );

        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport: Arc::clone(&transport),
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        assert!(shared.mesh.set(peer0).is_ok());

        let worker_shared = Arc::clone(&shared);
        let worker_gate = land_gate.clone();
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let worker_file_gate = file_gate.clone();
        let worker_completed = completed_gen.clone();
        let worker = seismic::threads::spawn("test-mesh-delayed-completed-gen", move || {
            reactor_loop(worker_shared, worker_gate, worker_file_gate, worker_completed);
        })
        .unwrap();
        let reactor = DecodeReactor {
            land_gate: land_gate.clone(),
            land_gate_dev_addr: 0,
            file_gate,
            file_gate_dev_addr: 0,
            completed_gen: completed_gen.clone(),
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..8).map(|_| AtomicU64::new(0)).collect(),
            shared: Arc::clone(&shared),
            worker: Some(worker),
        };

        // Run production helper for flight gen 1: transfer lands expert 5 at
        // transport-owned physical VRAM (group=0, slot=6, lease_generation=42)
        // and signals `land_gate = 1`, while `completed_gen` remains 0.
        let resolution = MeshStepResolution {
            sm_staged_here: 0,
            consumed_non_absent: 2,
        };
        let (landing, pending) = execute_mesh_flight(
            shared.mesh.get(),
            1,
            Some(&resolution),
            || {
                Ok((
                    real_landing,
                    true,
                    vec![LandedVramSlot {
                        group: 0,
                        layer: 0,
                        expert: 5,
                        slot_id: 6,
                        lease_generation: 42,
                    }],
                    1,
                ))
            },
            |_| land_gate.signal(1).map_err(|e| e.to_string()),
        )
        .expect("flight land + gate signal should succeed");
        let pending = pending.expect("mesh peer produces deferred PendingMeshCompletion");
        {
            let mut st = shared.state.lock().unwrap();
            st.pending_retirements.push_back(PendingFlightRetirement {
                gen: 1,
                landing: Some(landing),
                mesh: Some(pending),
            });
            st.settled_gen = 1;
            shared.cv.notify_all();
        }

        // Even after `land_gate` is signalled and `drain_through(1)` runs,
        // `completed_gen` is still 0 -> real DecodeLanding MUST stay pinned,
        // and ZERO premature admission/consumption/trace!
        reactor.drain_through(1).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        assert!(
            !transport.can_reuse_slot(pinned_dest),
            "DecodeLanding MUST remain pinned until completed_gen >= 1"
        );
        let snap_before = counters.snapshot();
        assert_eq!(snap_before.rate_source, MeshRateSource::Measured);
        assert_eq!(snap_before.transfers_served, 0);
        assert_eq!(snap_before.experts_consumed, 0);
        assert!(counters.missed_traces().is_empty());
        assert!(
            !bank.lock().unwrap().residency(ExpertKey::new(0, 5)).is_resident(),
            "Tier-0 must NOT be admitted before completed_gen advances"
        );

        // Now advance `completed_gen` to 1 proving `DecodeBack(1)` finished.
        completed_gen.reach(1).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while counters.snapshot().experts_consumed == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }

        assert!(
            transport.can_reuse_slot(pinned_dest),
            "DecodeLanding pin must release once completed_gen >= 1"
        );
        let snap_after = counters.snapshot();
        assert_eq!(snap_after.transfers_served, 1);
        assert_eq!(snap_after.experts_consumed, 2);
        {
            let mb = bank.lock().unwrap();
            assert!(mb.residency(ExpertKey::new(0, 5)).is_resident());
            assert_eq!(
                mb.physical_location_on(ExpertKey::new(0, 5), 0),
                Some((0, 6, 42)),
                "MeshExpertBank must record exact transport-owned (group=0, slot_id=6, lease_gen=42)"
            );
        }
        let traces = counters.missed_traces();
        assert_eq!(traces.len(), 1);
        assert_eq!(
            traces[0],
            MissedExpertTrace {
                step: 1,
                layer: 0,
                expert: 5,
                rank: 0,
                group: 0,
                slot_id: 6,
                slot_generation: 42,
                flight_ring_slot: 0,
                flight_gen: 1,
                completed_gen_at_issue: 0,
            }
        );
    }

    /// Astra `m9qcsc` #1: timeline query error propagation AND unproven-teardown
    /// quarantine — when `completed_gen` cannot prove `DecodeBack` finished
    /// (either `completed_gen < gen` or timeline query returns `Err`),
    /// `drain_proven_retirements` propagates `Err` without releasing any slot,
    /// and `teardown_pending_retirements` quarantines every unproven
    /// `DecodeLanding` so its slot can never be recycled while a delayed GPU
    /// may still read it, and never commits unproven `PendingMeshCompletion`.
    #[test]
    fn reactor_unproven_teardown_quarantines_landings_and_propagates_timeline_errors() {
        use crate::experts::transport::{DecodeLayerCensus, DestSlot, IssuedDemandBatch};

        let transport = ExpertTransport::new(None);
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            8,
            1024,
            &[8, 8],
            &[1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(1),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport: Arc::clone(&transport),
            state: Mutex::new(ReactorState {
                settled_gen: 1,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        assert!(shared.mesh.set(peer0).is_ok());

        // Pin DestSlot (0, 9) inside a real DecodeLanding for gen 1.
        let dest_unproven = DestSlot { group: 0, slot: 9 };
        let mut tx1 = IssuedDemandBatch::new(Arc::clone(&transport), 0, 1);
        for lease in transport.pin_hit_records(0, &[9]) {
            tx1.record_hit_lease(lease);
        }
        let landing1 = tx1.into_landing(DecodeLayerCensus::default());
        shared
            .state
            .lock()
            .unwrap()
            .pending_retirements
            .push_back(PendingFlightRetirement {
                gen: 1,
                landing: Some(landing1),
                mesh: Some(PendingMeshCompletion {
                    step: 1,
                    landed_vram: vec![LandedVramSlot {
                        group: 0,
                        layer: 0,
                        expert: 4,
                        slot_id: 9,
                        lease_generation: 11,
                    }],
                    completed_transfers: 1,
                    consumed_non_absent: 1,
                    ..Default::default()
                }),
            });

        // 1. Timeline query error in `drain_proven_retirements` propagates Err
        //    and leaves the landing pinned and unretired.
        let err = drain_proven_retirements(&shared, 1, Err("timeline device lost".into()))
            .expect_err("timeline query error must propagate");
        assert!(err.contains("timeline device lost"));
        assert!(!transport.can_reuse_slot(dest_unproven));
        assert_eq!(shared.state.lock().unwrap().pending_retirements.len(), 1);

        // 2. Unproven teardown (`completed_gen = 0 < gen = 1`) quarantines the
        //    landing permanently (never reusable!) and never commits mesh state.
        let (retired, quarantined) = teardown_pending_retirements(&shared, Ok(0));
        assert_eq!(retired, 0);
        assert_eq!(quarantined, 1);
        assert!(
            !transport.can_reuse_slot(dest_unproven),
            "unproven DecodeLanding must be quarantined on teardown, never recycled"
        );
        assert_eq!(counters.snapshot().experts_consumed, 0);
        assert_eq!(counters.snapshot().transfers_served, 0);
        assert!(!bank.lock().unwrap().residency(ExpertKey::new(0, 4)).is_resident());

        // 3. Teardown with timeline error also quarantines pending flights.
        let dest_err = DestSlot { group: 0, slot: 10 };
        let mut tx2 = IssuedDemandBatch::new(Arc::clone(&transport), 0, 2);
        for lease in transport.pin_hit_records(0, &[10]) {
            tx2.record_hit_lease(lease);
        }
        shared
            .state
            .lock()
            .unwrap()
            .pending_retirements
            .push_back(PendingFlightRetirement {
                gen: 2,
                landing: Some(tx2.into_landing(DecodeLayerCensus::default())),
                mesh: None,
            });
        let (retired2, quarantined2) =
            teardown_pending_retirements(&shared, Err("timeline lost on drop".into()));
        assert_eq!(retired2, 0);
        assert_eq!(quarantined2, 1);
        assert!(!transport.can_reuse_slot(dest_err));
    }

    /// Astra `m9qcsc` #2: physical mirror slots are keyed by `(group, slot)`
    /// per rank and guarded by monotonic `lease_generation` (`TransferId`) so:
    /// (a) `(group=0, slot=0)` and `(group=1, slot=0)` coexist without
    ///     displacing each other, and
    /// (b) a delayed/stale completion arriving after slot reuse is rejected
    ///     without overwriting newer ownership or emitting a stale trace.
    #[test]
    fn mesh_bank_coexists_same_slot_across_groups_and_rejects_stale_generation() {
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            2,
            8,
            1024,
            &[4, 4],
            &[1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );

        // (a) Simultaneous same-number slot 0 across two distinct groups (0 and 1).
        commit_mesh_completion(
            &peer0,
            PendingMeshCompletion {
                step: 1,
                landed_vram: vec![
                    LandedVramSlot {
                        group: 0,
                        layer: 0,
                        expert: 1,
                        slot_id: 0,
                        lease_generation: 10,
                    },
                    LandedVramSlot {
                        group: 1,
                        layer: 1,
                        expert: 2,
                        slot_id: 0,
                        lease_generation: 11,
                    },
                ],
                completed_transfers: 2,
                consumed_non_absent: 2,
                ..Default::default()
            },
        );
        {
            let mb = bank.lock().unwrap();
            assert_eq!(
                mb.physical_location_on(ExpertKey::new(0, 1), 0),
                Some((0, 0, 10)),
                "group 0 slot 0 must stay resident"
            );
            assert_eq!(
                mb.physical_location_on(ExpertKey::new(1, 2), 0),
                Some((1, 0, 11)),
                "group 1 slot 0 must coexist without displacing group 0 slot 0"
            );
            assert_eq!(mb.total_unique_used(), 2);
        }
        assert_eq!(counters.missed_traces().len(), 2);

        // (b) Reuse `(group=0, slot=0)` with expert (0, 3) at newer generation 20.
        commit_mesh_completion(
            &peer0,
            PendingMeshCompletion {
                step: 2,
                landed_vram: vec![LandedVramSlot {
                    group: 0,
                    layer: 0,
                    expert: 3,
                    slot_id: 0,
                    lease_generation: 20,
                }],
                completed_transfers: 1,
                consumed_non_absent: 1,
                ..Default::default()
            },
        );
        {
            let mb = bank.lock().unwrap();
            assert!(!mb.residency(ExpertKey::new(0, 1)).is_resident());
            assert_eq!(
                mb.physical_location_on(ExpertKey::new(0, 3), 0),
                Some((0, 0, 20))
            );
            assert_eq!(
                mb.physical_location_on(ExpertKey::new(1, 2), 0),
                Some((1, 0, 11)),
                "reusing group 0 slot 0 must never disturb group 1 slot 0"
            );
        }
        assert_eq!(counters.missed_traces().len(), 3);

        // Now a delayed/stale completion for `(group=0, slot=0)` with older
        // generation 15 arrives after reuse at generation 20 -> MUST be rejected!
        commit_mesh_completion(
            &peer0,
            PendingMeshCompletion {
                step: 3,
                landed_vram: vec![LandedVramSlot {
                    group: 0,
                    layer: 0,
                    expert: 1,
                    slot_id: 0,
                    lease_generation: 15,
                }],
                completed_transfers: 0,
                consumed_non_absent: 0,
                ..Default::default()
            },
        );
        {
            let mb = bank.lock().unwrap();
            assert!(
                !mb.residency(ExpertKey::new(0, 1)).is_resident(),
                "stale completion must not re-admit displaced expert"
            );
            assert_eq!(
                mb.physical_location_on(ExpertKey::new(0, 3), 0),
                Some((0, 0, 20)),
                "stale completion must not overwrite newer lease_generation=20"
            );
        }
        assert_eq!(
            counters.missed_traces().len(),
            3,
            "rejected stale completion must not emit a MissedExpertTrace"
        );
    }

    /// Astra `m9qcsc` #3: explicit `ResolvedLocation::FileTier` marks assigned
    /// file-backed back work `consumed = true`, and asymmetric local-only
    /// non-front misses omitted from rank 0 are kept and counted honestly.
    #[test]
    fn mesh_file_tier_miss_and_asymmetric_miss_only_routing_consumed_honestly() {
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let mb = MeshExpertBank::new(1, 16, 1024, &[8, 8], &[1.0, 1.0]);

        // (a) File-backed miss: expert 5 misses both Tier-0 and host tier.
        //     Rank 0 publishes `ResolvedLocation::FileTier` (not `Absent`).
        let req = MeshRouteRequest {
            step: 1,
            layer: 0,
            rows: 1,
            picks: vec![RoutedPick::with_pick(0, 0, 5)],
        };
        let summary = watcher.publisher(0).unwrap().resolve_and_publish(
            &req,
            &mb,
            &[1.0, 1.0],
            0.0,
            |_| None,
            |_| false,
        );
        assert_eq!(summary.file_misses, 1);
        let (_, published) = watcher.reader(1).read_step_entries(1).unwrap();
        assert_eq!(published.len(), 1);
        assert_eq!(published[0].location, ResolvedLocation::FileTier);
        let pub_map: HashMap<RoutedPick, ResolvedLocation> = published
            .into_iter()
            .map(|e| (e.pick, e.location))
            .collect();

        // Assign file-backed miss expert 5 to rank 1 via `site_map`.
        let mut site_map = HashMap::new();
        site_map.insert(5u32, MeshSite::GpuLink { rank: 1 });

        let omitted = OmittedPickRegistry::new(2);
        let cancelled = AtomicBool::new(false);
        // Rank 1 keeps the file-backed miss AND counts `consumed = true`,
        // without touching `OmittedPickRegistry` (already assigned in `site_map`).
        assert_eq!(
            bind_local_pick(
                1,
                RoutedPick::with_pick(0, 0, 5),
                false,
                true,
                &pub_map,
                Some(&site_map),
                |_| false,
                || panic!("site_map-assigned FileTier must never invoke omitted resolver")
            )
            .unwrap(),
            LocalPickAction::KeepLocalBack {
                consumed: true,
                count_sm_stage: false,
            }
        );
        // Rank 0 masks it out (owned by rank 1).
        assert_eq!(
            bind_local_pick(
                0,
                RoutedPick::with_pick(0, 0, 5),
                false,
                true,
                &pub_map,
                Some(&site_map),
                |_| false,
                || panic!("site_map-assigned FileTier must never invoke omitted resolver")
            )
            .unwrap(),
            LocalPickAction::MaskOtherRank
        );

        // (b) Asymmetric local-only non-front miss omitted from rank 0:
        //     rank 0 posts empty participation, rank 1 posts back-only miss (0, 1, 7).
        //     Rank 1 MUST keep it and count `consumed = true` (not mask it out!).
        let omitted_id = RoutedPick::with_pick(0, 1, 7);
        assert!(omitted.post_participation(1, 0, 0, &[], &[]));
        assert!(omitted.post_participation(1, 0, 1, &[], &[omitted_id]));
        assert_eq!(
            bind_local_pick(
                1,
                omitted_id,
                false,
                true,
                &pub_map,
                Some(&site_map),
                |_| false,
                || omitted.resolve_omitted(1, 0, omitted_id, 1, &cancelled, || false)
            )
            .unwrap(),
            LocalPickAction::KeepLocalBack {
                consumed: true,
                count_sm_stage: true,
            }
        );
        // If `site_map` explicitly assigned expert 7 to rank 0 instead, rank 1
        // must mask it out to prevent duplicate compute.
        site_map.insert(7u32, MeshSite::GpuLink { rank: 0 });
        assert_eq!(
            bind_local_pick(
                1,
                omitted_id,
                false,
                true,
                &pub_map,
                Some(&site_map),
                |_| false,
                || panic!("site_map-assigned pick must never invoke omitted resolver")
            )
            .unwrap(),
            LocalPickAction::MaskOtherRank
        );
    }

    /// Astra `m74gqf` #1c: temporary SM-stage and `MissBypassed` landings
    /// (empty `landed_vram`) must NEVER admit Tier-0 ownership into
    /// `MeshExpertBank` and must NEVER fabricate a `slot_id = 0` trace.
    #[test]
    fn mesh_sm_stage_and_bypass_never_admit_tier0_or_fabricate_slot0() {
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            8,
            1024,
            &[4, 4],
            &[1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );

        let resolution = MeshStepResolution {
            sm_staged_here: 2,
            consumed_non_absent: 2,
        };
        let ((), pending) = execute_mesh_flight::<()>(
            Some(&peer0),
            3,
            Some(&resolution),
            || Ok(((), false, Vec::new(), 0)),
            |_| Ok(()),
        )
        .unwrap();
        commit_mesh_completion(&peer0, pending.unwrap());

        let snap = counters.snapshot();
        assert_eq!(snap.transfers_served, 2);
        assert_eq!(snap.experts_consumed, 2);
        assert!(
            counters.missed_traces().is_empty(),
            "SM-stage / bypass must never fabricate a slot_id=0 MissedExpertTrace"
        );
        let mb = bank.lock().unwrap();
        assert_eq!(
            mb.total_unique_used(),
            0,
            "SM-stage / bypass must never admit Tier-0 ownership"
        );
    }

    /// Astra `m74gqf` #2: canonical `(row, pick, expert)` identity matching
    /// under asymmetric local absent picks across ranks — zero dropped tails,
    /// zero shifted rows, and exact published `slot_id` binding.
    #[test]
    fn mesh_canonical_identity_binds_asymmetric_absent_picks_without_shift_or_drop() {
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let mut mb = MeshExpertBank::new(1, 16, 1024, &[16, 16], &[1.0, 1.0]);
        mb.record_transport_landing(ExpertKey::new(0, 1), 0, 0, 4, 1);
        mb.record_transport_landing(ExpertKey::new(0, 2), 1, 0, 7, 2);
        mb.record_transport_landing(ExpertKey::new(0, 3), 0, 0, 9, 3);
        mb.record_transport_landing(ExpertKey::new(0, 4), 1, 0, 2, 4);
        mb.record_transport_landing(ExpertKey::new(0, 5), 0, 0, 6, 5);

        // Case A: Rank 0 had a local absent pick at (row=0, pick=1, exp=2), so
        // rank 0 publishes only picks (0,0,1), (0,2,3), (1,0,4), (1,1,5).
        // Rank 1 has local hits on (0,1,2) and (1,0,4), local non-absent on
        // (0,2,3) and (1,1,5), and local absent on (0,0,1).
        let req_a = MeshRouteRequest {
            step: 1,
            layer: 0,
            rows: 2,
            picks: vec![
                RoutedPick::with_pick(0, 0, 1),
                RoutedPick::with_pick(0, 2, 3),
                RoutedPick::with_pick(1, 0, 4),
                RoutedPick::with_pick(1, 1, 5),
            ],
        };
        watcher.publisher(0).unwrap().resolve_and_publish(
            &req_a,
            &mb,
            &[1.0, 1.0],
            0.0,
            |_| None,
            |_| false,
        );
        let (_, published_a) = watcher.reader(1).read_step_entries(1).unwrap();
        let map_a: HashMap<RoutedPick, ResolvedLocation> = published_a
            .into_iter()
            .map(|e| (e.pick, e.location))
            .collect();

        let omitted_a = OmittedPickRegistry::new(2);
        let cancelled_a = AtomicBool::new(false);
        assert!(omitted_a.post_participation(1, 0, 0, &[], &[]));
        assert!(omitted_a.post_participation(1, 0, 1, &[RoutedPick::with_pick(0, 1, 2)], &[]));
        // Pick (0,1,2): absent on rank 0, local Tier-0 front hit on rank 1 ->
        // handled on rank 1 (NOT misbound to rank 0's (0,0,1)!).
        assert_eq!(
            bind_local_pick(1, RoutedPick::with_pick(0, 1, 2), true, true, &map_a, None, |_| true, || omitted_a.resolve_omitted(1, 0, RoutedPick::with_pick(0, 1, 2), 1, &cancelled_a, || false)).unwrap(),
            LocalPickAction::MaskAlreadyHandled
        );
        // Pick (0,2,3): owned by rank 0 -> masked on rank 1.
        assert_eq!(
            bind_local_pick(1, RoutedPick::with_pick(0, 2, 3), false, true, &map_a, None, |_| true, || panic!("Tier0 must not invoke omitted resolver")).unwrap(),
            LocalPickAction::MaskOtherRank
        );
        // Pick (1,0,4): owned by rank 1 at published slot_id=2 -> bound directly
        // to slot_id=2 (NOT discarded or shifted!).
        assert_eq!(
            bind_local_pick(1, RoutedPick::with_pick(1, 0, 4), false, true, &map_a, None, |s| s == 2, || panic!("Tier0 must not invoke omitted resolver")).unwrap(),
            LocalPickAction::BindTier0Slot(2)
        );
        // Pick (1,1,5): tail pick owned by rank 0 -> masked on rank 1 (NOT dropped!).
        assert_eq!(
            bind_local_pick(1, RoutedPick::with_pick(1, 1, 5), false, true, &map_a, None, |_| true, || panic!("Tier0 must not invoke omitted resolver")).unwrap(),
            LocalPickAction::MaskOtherRank
        );

        // Case B: Rank 0 publishes all 5 picks while rank 1 only has local
        // non-absent picks [(0,1,2), (1,0,4), (1,1,5)] (local absent on picks
        // (0,0,1) and (0,2,3)).
        let req_b = MeshRouteRequest {
            step: 2,
            layer: 0,
            rows: 2,
            picks: vec![
                RoutedPick::with_pick(0, 0, 1),
                RoutedPick::with_pick(0, 1, 2),
                RoutedPick::with_pick(0, 2, 3),
                RoutedPick::with_pick(1, 0, 4),
                RoutedPick::with_pick(1, 1, 5),
            ],
        };
        watcher.publisher(0).unwrap().resolve_and_publish(
            &req_b,
            &mb,
            &[1.0, 1.0],
            0.0,
            |_| None,
            |_| false,
        );
        let (_, published_b) = watcher.reader(1).read_step_entries(2).unwrap();
        let map_b: HashMap<RoutedPick, ResolvedLocation> = published_b
            .into_iter()
            .map(|e| (e.pick, e.location))
            .collect();

        assert_eq!(
            bind_local_pick(1, RoutedPick::with_pick(0, 1, 2), false, true, &map_b, None, |s| s == 7, || panic!("Tier0 must not invoke omitted resolver")).unwrap(),
            LocalPickAction::BindTier0Slot(7)
        );
        assert_eq!(
            bind_local_pick(1, RoutedPick::with_pick(1, 0, 4), false, true, &map_b, None, |s| s == 2, || panic!("Tier0 must not invoke omitted resolver")).unwrap(),
            LocalPickAction::BindTier0Slot(2)
        );
        assert_eq!(
            bind_local_pick(1, RoutedPick::with_pick(1, 1, 5), false, true, &map_b, None, |_| true, || panic!("Tier0 must not invoke omitted resolver")).unwrap(),
            LocalPickAction::MaskOtherRank
        );
    }

    /// Astra `m3py6y` #1: failed ring-wrap timeline query
    /// (`completed_gen.reached(prev_gen) == Err`) must record a persistent
    /// terminal fault, leave the old ring slot untouched, and cause TWO
    /// sequential drainers PLUS the next `prepare_flight` to all return the
    /// persistent fault.
    #[test]
    fn reactor_ring_wrap_timeline_error_preserves_descriptor_and_persists_fault() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(1),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 1,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let reactor = DecodeReactor {
            land_gate,
            land_gate_dev_addr: 0,
            file_gate: Timeline::<seismic::timeline::Gate>::new(&device).unwrap(),
            file_gate_dev_addr: 0,
            completed_gen,
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(2),
            slot_last_gen: (0..8)
                .map(|i| AtomicU64::new(if i == 0 { 1 } else { 0 }))
                .collect(),
            shared: Arc::clone(&shared),
            worker: None,
        };

        // Inject a failed ring-wrap timeline query on slot 0 (prev_gen = 1).
        let err = wait_slot_reusable(
            &reactor.shared,
            0,
            1,
            |_| Err("injected ring-wrap timeline fault".into()),
            || 0,
            |_| None,
        )
        .expect_err("ring-wrap timeline query Err must fail instead of returning Ok");
        assert!(err.contains("injected ring-wrap timeline fault"));

        // Old ring slot reservation & generation cursor remain completely untouched.
        assert_eq!(reactor.slot_last_gen[0].load(Ordering::Acquire), 1);
        assert_eq!(reactor.next_gen.load(Ordering::Acquire), 2);

        // Two sequential drainers MUST both observe the exact persistent fault.
        let drain1 = reactor
            .drain_through(1)
            .expect_err("first drainer must see persistent fault");
        assert!(drain1.contains("injected ring-wrap timeline fault"));
        let drain2 = reactor
            .drain_through(1)
            .expect_err("second drainer must still see persistent fault (never cleared by take)");
        assert_eq!(drain2, drain1);
        let drain3 = reactor
            .drain()
            .expect_err("drain() must also see persistent fault");
        assert_eq!(drain3, drain1);

        // Subsequent `prepare_flight` MUST fail immediately with the persistent
        // fault without mutating `next_gen` or `slot_last_gen`.
        let prep_err = reactor
            .prepare_flight(0, 0, 2, 1, true)
            .err()
            .expect("prepare_flight after terminal fault must return Err");
        assert_eq!(prep_err, drain1);
        assert_eq!(reactor.slot_last_gen[0].load(Ordering::Acquire), 1);
        assert_eq!(reactor.next_gen.load(Ordering::Acquire), 2);
    }

    /// Astra `m3py6y` #2: rank-0 all-hit precompleted (`completed_gen >= g`
    /// BEFORE reactor wakes) + rank-1 miss on `g`, followed by `g + 1` ->
    /// GPU retirement never skips `cursor` past an unpublished generation on
    /// publisher rank 0, ring-slot reuse waits for BOTH `completed_gen` and
    /// `published_gen`, and BOTH `g` and `g + 1` publish and finish cleanly.
    #[test]
    fn mesh_publisher_precompleted_all_hit_publishes_g_and_g_plus_1_for_peer_miss() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            16,
            1024,
            &[8, 8],
            &[1.0, 1.0],
        )));
        {
            let mut mb = bank.lock().unwrap();
            mb.record_transport_landing(ExpertKey::new(0, 1), 0, 0, 4, 1);
            mb.record_transport_landing(ExpertKey::new(0, 2), 0, 0, 5, 2);
        }
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );
        let peer1 = make_test_mesh_peer(
            1,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );

        let shared0 = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        assert!(shared0.mesh.set(peer0).is_ok());
        assert!(shared0.has_mesh());

        // Precomplete BOTH g = 1 and g = 2 on GPU BEFORE rank 0 publishes them!
        land_gate.signal(1).unwrap();
        completed_gen.reach(1).unwrap();
        land_gate.signal(2).unwrap();
        completed_gen.reach(2).unwrap();
        shared0.submitted_gen.store(2, Ordering::Release);

        // Verify ring-slot reuse on rank 0 is blocked while `published_gen (0) < prev_gen (1)`
        // even though `completed_gen.reached(1) == Ok(true)`.
        let shared_wait = Arc::clone(&shared0);
        let gate_wait = land_gate.clone();
        let comp_wait = completed_gen.clone();
        let reuse_done = Arc::new(AtomicBool::new(false));
        let reuse_done_t = Arc::clone(&reuse_done);
        let reuse_handle = std::thread::spawn(move || {
            wait_slot_reusable(
                &shared_wait,
                0,
                1,
                |g| comp_wait.reached(g).map_err(|e| e.to_string()),
                || comp_wait.current().unwrap_or(0),
                |g| gate_wait.signalled(g).ok(),
            )
            .unwrap();
            reuse_done_t.store(true, Ordering::Release);
        });
        std::thread::sleep(Duration::from_millis(5));
        assert!(
            !reuse_done.load(Ordering::Acquire),
            "rank 0 must NOT reuse slot 0 before published_gen >= 1 even when completed_gen >= 1"
        );

        // Rank 1 missed on g = 1 and then g = 2; spawn rank 1 waiting for both steps.
        let peer1_handle = std::thread::spawn(move || {
            let e1 = wait_for_mesh_step(&peer1, 1, || false).expect("rank 1 must receive step 1");
            let e2 = wait_for_mesh_step(&peer1, 2, || false).expect("rank 1 must receive step 2");
            (e1, e2)
        });

        // Simulate rank 0's sole production retirement + self-gated publication
        // transitions for g = 1 then g = 2 when `completed_gen` is already 2.
        // Restoring the old `completed >= cursor` skip would jump `cursor` to 3
        // on the first call, failing `assert_eq!(cursor, expected_step)` and
        // starving rank 1.
        let mut cursor = 1u64;
        for (expected_step, expert_id) in [(1u64, 1u32), (2u64, 2u32)] {
            let completed = completed_gen.current().unwrap();
            assert!(completed >= cursor);
            retire_completed_and_maybe_advance_cursor(&shared0, completed, &mut cursor);
            assert_eq!(
                cursor, expected_step,
                "publisher cursor must never skip unpublished gen {expected_step}"
            );

            advance_self_gated_generation(&shared0, &mut cursor, |gen| {
                assert_eq!(gen, expected_step);
                let peer0 = shared0.mesh.get().unwrap();
                let req = MeshRouteRequest {
                    step: gen,
                    layer: 0,
                    rows: 1,
                    picks: vec![RoutedPick::with_pick(0, 0, expert_id)],
                };
                {
                    let mb = peer0.bank.lock().unwrap();
                    let _ = peer0.watcher.publisher(0).unwrap().resolve_and_publish(
                        &req,
                        &mb,
                        &peer0.rates,
                        0.0,
                        |_| None,
                        |_| false,
                    );
                }
                peer0.miss_sites_step.store(gen, Ordering::Release);
                Ok(Some(PendingMeshCompletion {
                    step: gen,
                    landed_vram: Vec::new(),
                    completed_transfers: 0,
                    consumed_non_absent: 1,
                    ..Default::default()
                }))
            })
            .expect("self-gated publication transition must succeed");
        }
        // Final retirement pass for g = 2 via the production transition.
        retire_completed_and_maybe_advance_cursor(
            &shared0,
            completed_gen.current().unwrap(),
            &mut cursor,
        );

        reuse_handle.join().expect("slot reuse thread must unblock once published_gen >= 1");
        assert!(reuse_done.load(Ordering::Acquire));

        let (entries1, entries2) = peer1_handle.join().expect("rank 1 must finish both g and g+1");
        assert_eq!(entries1.len(), 1);
        assert_eq!(entries1[0].pick, RoutedPick::with_pick(0, 0, 1));
        assert_eq!(
            entries1[0].location,
            ResolvedLocation::Tier0 {
                owner_rank: 0,
                slot_id: 4
            }
        );
        assert_eq!(entries2.len(), 1);
        assert_eq!(entries2[0].pick, RoutedPick::with_pick(0, 0, 2));
        assert_eq!(
            entries2[0].location,
            ResolvedLocation::Tier0 {
                owner_rank: 0,
                slot_id: 5
            }
        );
        assert_eq!(counters.snapshot().experts_consumed, 2);
    }

    /// Astra `m3py6y` #3 + `mwc2wq` #1 + `mmsfjf` + `ma6fuj` #1:
    /// Flight-scoped `P = 3` participation table across:
    /// 1. Dual back-only misses on ranks 1 & 2 (`front = -1, back = E`) while
    ///    rank 0 omits `E` -> strictly 1 rank runs `E` (`consumed = true`) and
    ///    the other masks out.
    /// 2. Rank 0 is resident in Tier-0 (`primary_rank = 0`) but OMITS `(row, pick, E)`,
    ///    rank 1 has back-only `E`, rank 2 is absent -> rank 1 MUST run `E`
    ///    (`KeepLocalBack { consumed: true }`, zero silent drop!).
    /// 3. Stale `gen - 1` participation on rank 2 is strictly isolated from `gen`.
    #[test]
    fn mesh_p3_omitted_miss_has_strictly_single_owner_across_all_ranks() {
        let empty_published = Arc::new(HashMap::<RoutedPick, ResolvedLocation>::new());
        let registry = Arc::new(OmittedPickRegistry::new(3));
        let cancelled = Arc::new(AtomicBool::new(false));

        // 1. P=3 dual back-only misses on ranks 1 and 2 (`front = -1, back = E`)
        //    when rank 0 omits `E`: all 3 ranks post concurrently and resolve.
        for expert in 0..8u32 {
            let step = 10u64 + u64::from(expert);
            let layer = 0usize;
            let identity = RoutedPick::with_pick(0, 1, expert);
            let barrier = Arc::new(std::sync::Barrier::new(3));
            let mut handles = Vec::new();
            // Rank 0 omits `E` (posts empty participation).
            {
                let reg = Arc::clone(&registry);
                let b = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    assert!(reg.post_participation(step, layer, 0, &[], &[]));
                    None
                }));
            }
            for rank in [1usize, 2usize] {
                let reg = Arc::clone(&registry);
                let pub_map = Arc::clone(&empty_published);
                let c = Arc::clone(&cancelled);
                let b = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    assert!(reg.post_participation(step, layer, rank, &[], &[identity]));
                    let action = bind_local_pick(
                        rank,
                        identity,
                        false,
                        true,
                        &pub_map,
                        None,
                        |_| false,
                        || reg.resolve_omitted(step, layer, identity, rank, &c, || false),
                    )
                    .unwrap();
                    Some((rank, action))
                }));
            }
            let results: Vec<(usize, LocalPickAction)> = handles
                .into_iter()
                .filter_map(|h| h.join().expect("rank thread must not panic"))
                .collect();
            let owners: Vec<usize> = results
                .iter()
                .filter_map(|&(r, a)| {
                    matches!(
                        a,
                        LocalPickAction::KeepLocalBack {
                            consumed: true,
                            count_sm_stage: true,
                        }
                    )
                    .then_some(r)
                })
                .collect();
            let masked: Vec<usize> = results
                .iter()
                .filter_map(|&(r, a)| (a == LocalPickAction::MaskOtherRank).then_some(r))
                .collect();
            assert_eq!(owners, vec![1], "lowest BackMiss rank 1 must be sole owner");
            assert_eq!(masked, vec![2], "rank 2 must mask out");
        }

        // 2. Rank 0 holds `E` in Tier-0 (`primary_rank = 0`) in MeshExpertBank,
        //    but OMITS `(row, pick, E)` on this flight; rank 1 has back-only `E`
        //    and rank 2 is absent -> rank 1 MUST run `E` (residency != participation!).
        let mut mb = MeshExpertBank::new(2, 16, 1024, &[8, 8, 8], &[1.0, 1.0, 1.0]);
        let resident_on_r0 = 6u32;
        mb.record_transport_landing(ExpertKey::new(0, resident_on_r0), 0, 0, 2, 1);
        assert_eq!(
            mb.residency(ExpertKey::new(0, resident_on_r0)).primary_rank,
            Some(0)
        );
        let id_r0_omitted = RoutedPick::with_pick(0, 2, resident_on_r0);
        assert!(registry.post_participation(30, 0, 0, &[], &[])); // rank 0 omitted it!
        assert!(registry.post_participation(30, 0, 1, &[], &[id_r0_omitted]));
        assert!(registry.post_participation(30, 0, 2, &[], &[]));
        let action_r1 = bind_local_pick(
            1,
            id_r0_omitted,
            false,
            true,
            &empty_published,
            None,
            |_| false,
            || registry.resolve_omitted(30, 0, id_r0_omitted, 1, &cancelled, || false),
        )
        .unwrap();
        assert_eq!(
            action_r1,
            LocalPickAction::KeepLocalBack {
                consumed: true,
                count_sm_stage: true,
            },
            "rank 1 must run E when rank 0 is Tier-0 resident but omitted this pick"
        );

        // 3. Stale earlier-generation (`gen - 1`) participation on rank 2 is
        //    strictly isolated from `cur_gen` and `layer + 1`.
        let stale_gen = 50u64;
        let cur_gen = 51u64;
        let layer = 1usize;
        let identity = RoutedPick::with_pick(0, 1, 3);
        assert!(registry.post_participation(stale_gen, layer, 0, &[], &[]));
        assert!(registry.post_participation(stale_gen, layer, 1, &[], &[]));
        assert!(registry.post_participation(stale_gen, layer, 2, &[identity], &[]));

        assert!(registry.post_participation(cur_gen, layer, 0, &[], &[]));
        assert!(registry.post_participation(cur_gen, layer, 1, &[], &[identity]));
        assert!(registry.post_participation(cur_gen, layer, 2, &[], &[]));
        let action_cur = bind_local_pick(
            1,
            identity,
            false,
            true,
            &empty_published,
            None,
            |_| false,
            || registry.resolve_omitted(cur_gen, layer, identity, 1, &cancelled, || false),
        )
        .unwrap();
        assert_eq!(
            action_cur,
            LocalPickAction::KeepLocalBack {
                consumed: true,
                count_sm_stage: true,
            },
            "stale gen-1 participation on rank 2 must never affect cur_gen"
        );
    }

    /// Astra `ma6fuj` #1: mixed `FrontHit` + `BackMiss` omitted pick on `P = 3`
    /// (rank 0 omits `E`, rank 1 has actual `FrontHit`, rank 2 has `BackMiss`) ->
    /// test BOTH arrival orders (rank 1 first then rank 2, AND rank 2 first then
    /// rank 1) via the flight-scoped `OmittedPickRegistry` and assert strictly
    /// 1 total contribution (rank 1 `MaskAlreadyHandled`, rank 2 `MaskOtherRank`).
    #[test]
    fn mesh_p3_mixed_front_hit_and_back_miss_omitted_pick_arrival_order_independent() {
        let empty_published = Arc::new(HashMap::<RoutedPick, ResolvedLocation>::new());
        let identity = RoutedPick::with_pick(0, 1, 4);
        let cancelled = Arc::new(AtomicBool::new(false));

        // Order A: rank 1 (FrontHit) posts & resolves first, then rank 2 (BackMiss).
        {
            let reg = Arc::new(OmittedPickRegistry::new(3));
            assert!(reg.post_participation(1, 0, 0, &[], &[]));
            assert!(reg.post_participation(1, 0, 1, &[identity], &[]));
            let reg_r1 = Arc::clone(&reg);
            let pub_r1 = Arc::clone(&empty_published);
            let c_r1 = Arc::clone(&cancelled);
            let h1 = std::thread::spawn(move || {
                bind_local_pick(
                    1,
                    identity,
                    true,
                    true,
                    &pub_r1,
                    None,
                    |_| true,
                    || reg_r1.resolve_omitted(1, 0, identity, 1, &c_r1, || false),
                )
                .unwrap()
            });
            std::thread::sleep(Duration::from_millis(2));
            assert!(reg.post_participation(1, 0, 2, &[], &[identity]));
            let r2 = bind_local_pick(
                2,
                identity,
                false,
                true,
                &empty_published,
                None,
                |_| false,
                || reg.resolve_omitted(1, 0, identity, 2, &cancelled, || false),
            )
            .unwrap();
            let r1 = h1.join().unwrap();
            assert_eq!(r1, LocalPickAction::MaskAlreadyHandled);
            assert_eq!(r2, LocalPickAction::MaskOtherRank);
        }

        // Order B: rank 2 (BackMiss) posts & enters resolver FIRST, then rank 1 (FrontHit).
        {
            let reg = Arc::new(OmittedPickRegistry::new(3));
            assert!(reg.post_participation(2, 0, 0, &[], &[]));
            assert!(reg.post_participation(2, 0, 2, &[], &[identity]));
            let reg_r2 = Arc::clone(&reg);
            let pub_r2 = Arc::clone(&empty_published);
            let c_r2 = Arc::clone(&cancelled);
            let h2 = std::thread::spawn(move || {
                bind_local_pick(
                    2,
                    identity,
                    false,
                    true,
                    &pub_r2,
                    None,
                    |_| false,
                    || reg_r2.resolve_omitted(2, 0, identity, 2, &c_r2, || false),
                )
                .unwrap()
            });
            std::thread::sleep(Duration::from_millis(2));
            assert!(reg.post_participation(2, 0, 1, &[identity], &[]));
            let r1 = bind_local_pick(
                1,
                identity,
                true,
                true,
                &empty_published,
                None,
                |_| true,
                || reg.resolve_omitted(2, 0, identity, 1, &cancelled, || false),
            )
            .unwrap();
            let r2 = h2.join().unwrap();
            assert_eq!(r1, LocalPickAction::MaskAlreadyHandled);
            assert_eq!(r2, LocalPickAction::MaskOtherRank);
        }
    }

    /// Astra `ma6fuj` #2: shared all-participant completion watermark
    /// `pruned_through = min_{r in 0..P} rank_completed[r]` — when rank 0
    /// completes step 10 while rank 1 is still at step 2, `pruned_through == 2`
    /// so step 3..10 entries stay live and rank 1 resolves step 3 cleanly; once
    /// rank 1 completes step 10, `pruned_through == 10` and delayed step <= 10
    /// is rejected without reopening expired keys.
    #[test]
    fn omitted_pick_registry_pruned_watermark_rejects_delayed_reopen() {
        let empty_published: HashMap<RoutedPick, ResolvedLocation> = HashMap::new();
        let registry = OmittedPickRegistry::new(2);
        let cancelled = AtomicBool::new(false);
        let identity = RoutedPick::with_pick(0, 1, 9);

        // Post step 3 on both ranks.
        assert!(registry.post_participation(3, 0, 0, &[], &[]));
        assert!(registry.post_participation(3, 0, 1, &[], &[identity]));

        // Rank 0 completes step 10 while rank 1 has only completed step 2.
        assert_eq!(registry.record_rank_completed(0, 10), 0);
        assert_eq!(registry.record_rank_completed(1, 2), 2);
        assert_eq!(registry.pruned_through(), 2);

        // Step 3 (> min watermark 2) MUST still be live and resolvable by rank 1!
        assert_eq!(
            bind_local_pick(
                1,
                identity,
                false,
                true,
                &empty_published,
                None,
                |_| false,
                || registry.resolve_omitted(3, 0, identity, 1, &cancelled, || false),
            )
            .unwrap(),
            LocalPickAction::KeepLocalBack {
                consumed: true,
                count_sm_stage: true,
            }
        );

        // Once rank 1 also completes step 10, `pruned_through` advances to 10.
        assert_eq!(registry.record_rank_completed(1, 10), 10);
        assert_eq!(registry.pruned_through(), 10);

        // Delayed post/resolve for step <= 10 MUST be rejected (never reopen!).
        assert!(!registry.post_participation(10, 0, 1, &[], &[identity]));
        assert!(!registry.post_participation(3, 0, 1, &[], &[identity]));
        assert_eq!(
            registry
                .resolve_omitted(10, 0, identity, 1, &cancelled, || false)
                .unwrap(),
            OmittedResolution::ExpiredOrAbsent
        );
        assert_eq!(
            bind_local_pick(
                1,
                identity,
                false,
                true,
                &empty_published,
                None,
                |_| false,
                || registry.resolve_omitted(10, 0, identity, 1, &cancelled, || false),
            )
            .unwrap(),
            LocalPickAction::MaskOtherRank
        );

        // Step 11 (> pruned_through 10) posts and resolves cleanly.
        assert!(registry.post_participation(11, 0, 0, &[], &[]));
        assert!(registry.post_participation(11, 0, 1, &[], &[identity]));
        assert_eq!(
            registry
                .resolve_omitted(11, 0, identity, 1, &cancelled, || false)
                .unwrap(),
            OmittedResolution::BackMissOwner { owner_rank: 1 }
        );
    }

    /// Astra `mzmvmc`: `P = 3` symmetry through real production reactor
    /// transitions (`retire_completed_and_maybe_advance_cursor`,
    /// `advance_self_gated_generation`, `wait_slot_reusable`):
    /// - Rank 2 is precompleted all-hit (`completed_gen >= g` before reactor wakes).
    /// - Rank 0 omits `E` (all-hit on its own picks).
    /// - Rank 1 has `E` back-only (`front = -1, back = E`).
    /// Proves:
    /// 1. Rank 2 does NOT skip `cursor` past `g` even when `completed_gen >= g`.
    /// 2. Rank 2 posts participation via `advance_self_gated_generation`, waking
    ///    rank 1 to resolve `E` (`KeepLocalBack { consumed: true }`) WITHOUT
    ///    cancellation.
    /// 3. `wait_slot_reusable` succeeds on all 3 ranks once both
    ///    `completed_gen >= g` and `participated_gen >= g`.
    /// 4. `pruned_through` advances from `0` to `g` once all 3 ranks retire `g`.
    #[test]
    fn mesh_p3_precompleted_all_hit_rank2_unblocks_rank1_and_advances_watermark() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let watcher = Arc::new(MeshWatcher::new(3, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            16,
            1024,
            &[8, 8, 8],
            &[1.0, 1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let omitted_picks = Arc::new(OmittedPickRegistry::new(3));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let lines = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);

        let make_shared = |rank: usize| {
            let peer = MeshReactorPeer {
                rank,
                watcher: Arc::clone(&watcher),
                bank: Arc::clone(&bank),
                rates: vec![1.0, 1.0, 1.0],
                per_layer_gpu_lines: vec![vec![lines, lines, lines]],
                rank_banks: vec![Weak::new(), Weak::new(), Weak::new()],
                interconnect: InterconnectKind::HostStaged,
                miss_sites: Arc::clone(&miss_sites),
                miss_sites_step: Arc::clone(&miss_sites_step),
                omitted_picks: Arc::clone(&omitted_picks),
                cancelled: Arc::clone(&cancelled),
                counters: Arc::clone(&counters),
            };
            let shared = Arc::new(ReactorShared {
                submitted_gen: AtomicU64::new(1),
                participated_gen: AtomicU64::new(0),
                phase: std::sync::atomic::AtomicU32::new(0),
                cursor_gen: AtomicU64::new(1),
                layer_compute_ns: AtomicU64::new(0),
                recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                recent_layer_idx: AtomicU64::new(0),
                closed: AtomicBool::new(false),
                bank: OnceLock::new(),
                mesh: OnceLock::new(),
                transport: ExpertTransport::new(None),
                state: Mutex::new(ReactorState {
                    settled_gen: 0,
                    cancelled_gens: BTreeSet::new(),
                    pending_retirements: VecDeque::new(),
                    error: None,
                    errors: BTreeMap::new(),
                }),
                cv: Condvar::new(),
            });
            assert!(shared.mesh.set(peer).is_ok());
            shared
        };

        let shared0 = make_shared(0);
        let shared1 = make_shared(1);
        let shared2 = make_shared(2);

        let comp0 = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let comp1 = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let comp2 = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let gate0 = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let gate1 = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let gate2 = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();

        let step = 1u64;
        let layer = 0usize;
        let omitted_id = RoutedPick::with_pick(0, 1, 7);

        // Precomplete rank 2 all-hit BEFORE rank 2's reactor wakes!
        gate2.signal(step).unwrap();
        comp2.reach(step).unwrap();

        // Rank 2's production retirement step MUST NOT skip `cursor = 1`!
        let mut cursor2 = 1u64;
        retire_completed_and_maybe_advance_cursor(&shared2, comp2.current().unwrap(), &mut cursor2);
        assert_eq!(
            cursor2, 1,
            "mesh peer rank 2 must NOT skip cursor past unrecorded all-hit gen 1"
        );

        // Rank 0 runs the REAL production self-gated all-hit handler
        // (`record_mesh_all_hit_picks`, omitting `omitted_id`).
        let mut cursor0 = 1u64;
        advance_self_gated_generation(&shared0, &mut cursor0, |gen| {
            let p0 = shared0.mesh.get().unwrap();
            record_mesh_all_hit_picks(p0, gen, layer, layer, 1, Vec::new(), &BTreeSet::new(), |_| None, 0)
        })
        .unwrap();
        gate0.signal(step).unwrap();
        comp0.reach(step).unwrap();

        // Spawn rank 1 resolving its back-only omitted pick `omitted_id` (will
        // wait until rank 2 executes its production self-gated transition!).
        let s1_t = Arc::clone(&shared1);
        let r1_handle = std::thread::spawn(move || {
            let p1 = s1_t.mesh.get().unwrap();
            assert!(p1
                .omitted_picks
                .post_participation(step, layer, 1, &[], &[omitted_id]));
            let published = wait_for_mesh_step(p1, step, || false).unwrap();
            let pub_map: HashMap<RoutedPick, ResolvedLocation> = published
                .into_iter()
                .map(|e| (e.pick, e.location))
                .collect();
            let action = bind_local_pick(
                1,
                omitted_id,
                false,
                true,
                &pub_map,
                None,
                |_| false,
                || {
                    p1.omitted_picks.resolve_omitted(
                        step,
                        layer,
                        omitted_id,
                        1,
                        &p1.cancelled,
                        || false,
                    )
                },
            )
            .unwrap();
            {
                let mut st = s1_t.state.lock().unwrap();
                st.pending_retirements.push_back(PendingFlightRetirement {
                    gen: step,
                    landing: None,
                    mesh: Some(PendingMeshCompletion {
                        step,
                        landed_vram: Vec::new(),
                        completed_transfers: 0,
                        consumed_non_absent: 1,
                        ..Default::default()
                    }),
                });
                st.settled_gen = st.settled_gen.max(step);
            }
            s1_t.participated_gen.fetch_max(step, Ordering::Release);
            action
        });

        // Rank 2 executes the REAL production self-gated all-hit handler
        // (`record_mesh_all_hit_picks`): posts all-hit participation (waking
        // rank 1!) and returns its `PendingMeshCompletion` unconditionally.
        advance_self_gated_generation(&shared2, &mut cursor2, |gen| {
            let p2 = shared2.mesh.get().unwrap();
            record_mesh_all_hit_picks(p2, gen, layer, layer, 1, Vec::new(), &BTreeSet::new(), |_| None, 0)
        })
        .unwrap();
        assert_eq!(cursor2, 2);

        // Rank 1 resolves `omitted_id` cleanly WITHOUT cancellation!
        let r1_action = r1_handle.join().expect("rank 1 must unblock and resolve E");
        assert_eq!(
            r1_action,
            LocalPickAction::KeepLocalBack {
                consumed: true,
                count_sm_stage: true,
            }
        );
        assert!(!cancelled.load(Ordering::Acquire));

        // Rank 1 completes on GPU, then all 3 ranks run production retirement.
        gate1.signal(step).unwrap();
        comp1.reach(step).unwrap();

        let mut cursor1 = 2u64;
        assert_eq!(omitted_picks.pruned_through(), 0);
        retire_completed_and_maybe_advance_cursor(&shared0, comp0.current().unwrap(), &mut cursor0);
        retire_completed_and_maybe_advance_cursor(&shared1, comp1.current().unwrap(), &mut cursor1);
        assert_eq!(
            omitted_picks.pruned_through(),
            0,
            "pruned_through must stay 0 until rank 2 also retires gen 1"
        );
        retire_completed_and_maybe_advance_cursor(&shared2, comp2.current().unwrap(), &mut cursor2);
        assert_eq!(
            omitted_picks.pruned_through(),
            1,
            "pruned_through must advance to 1 once all 3 ranks retire gen 1"
        );

        // Ring-slot reuse succeeds on ALL 3 ranks once both `completed_gen >= 1`
        // and `participated_gen >= 1`.
        for (s, c, g) in [
            (&shared0, &comp0, &gate0),
            (&shared1, &comp1, &gate1),
            (&shared2, &comp2, &gate2),
        ] {
            wait_slot_reusable(
                s,
                0,
                step,
                |gen| c.reached(gen).map_err(|e| e.to_string()),
                || c.current().unwrap_or(0),
                |gen| g.signalled(gen).ok(),
            )
            .expect("ring-slot reuse must succeed on every mesh rank after participation + completion");
        }
    }

    /// Astra `mkjq39`: partial mesh submission failure (`cancel_flight(g)`) on
    /// either a peer rank (while another peer awaits omitted-pick participation)
    /// OR publisher rank 0 (while a peer awaits `MeshWatcher` route), plus
    /// missing-bank error propagation in the self-gated mesh callback ->
    /// bounded waits terminate cleanly with abort/fault errors (zero hang, zero
    /// false `participated_gen` advance).
    #[test]
    fn mesh_cancel_flight_generation_scoped_abort_unblocks_peers_and_missing_bank_faults() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let watcher = Arc::new(MeshWatcher::new(3, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            16,
            1024,
            &[8, 8, 8],
            &[1.0, 1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let omitted_picks = Arc::new(OmittedPickRegistry::new(3));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let lines = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);

        let make_reactor = |rank: usize| {
            let peer = MeshReactorPeer {
                rank,
                watcher: Arc::clone(&watcher),
                bank: Arc::clone(&bank),
                rates: vec![1.0, 1.0, 1.0],
                per_layer_gpu_lines: vec![vec![lines, lines, lines]],
                rank_banks: vec![Weak::new(), Weak::new(), Weak::new()],
                interconnect: InterconnectKind::HostStaged,
                miss_sites: Arc::clone(&miss_sites),
                miss_sites_step: Arc::clone(&miss_sites_step),
                omitted_picks: Arc::clone(&omitted_picks),
                cancelled: Arc::clone(&cancelled),
                counters: Arc::clone(&counters),
            };
            let shared = Arc::new(ReactorShared {
                submitted_gen: AtomicU64::new(0),
                participated_gen: AtomicU64::new(0),
                phase: std::sync::atomic::AtomicU32::new(0),
                cursor_gen: AtomicU64::new(1),
                layer_compute_ns: AtomicU64::new(0),
                recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                recent_layer_idx: AtomicU64::new(0),
                closed: AtomicBool::new(false),
                bank: OnceLock::new(),
                mesh: OnceLock::new(),
                transport: ExpertTransport::new(None),
                state: Mutex::new(ReactorState {
                    settled_gen: 0,
                    cancelled_gens: BTreeSet::new(),
                    pending_retirements: VecDeque::new(),
                    error: None,
                    errors: BTreeMap::new(),
                }),
                cv: Condvar::new(),
            });
            assert!(shared.mesh.set(peer).is_ok());
            DecodeReactor {
                land_gate: Timeline::<seismic::timeline::Gate>::new(&device).unwrap(),
                land_gate_dev_addr: 0,
                file_gate: Timeline::<seismic::timeline::Gate>::new(&device).unwrap(),
                file_gate_dev_addr: 0,
                completed_gen: Timeline::<seismic::timeline::Reached>::new(&device).unwrap(),
                prepare_lock: Mutex::new(()),
                next_gen: AtomicU64::new(1),
                slot_last_gen: (0..8).map(|_| AtomicU64::new(0)).collect(),
                shared,
                worker: None,
            }
        };

        let reactor0 = make_reactor(0);
        let reactor1 = make_reactor(1);
        let reactor2 = make_reactor(2);

        // (a) Peer rank 2 bind refusal (`cancel_flight(1)`) while rank 1 waits
        //     in `resolve_omitted(1, ...)` -> must abort cleanly within 2s!
        let id1 = RoutedPick::with_pick(0, 1, 5);
        assert!(omitted_picks.post_participation(1, 0, 0, &[], &[]));
        assert!(omitted_picks.post_participation(1, 0, 1, &[], &[id1]));
        let (tx_a, rx_a) = std::sync::mpsc::channel();
        let s1_a = Arc::clone(&reactor1.shared);
        let h_a = std::thread::spawn(move || {
            let p1 = s1_a.mesh.get().unwrap();
            let res = p1
                .omitted_picks
                .resolve_omitted(1, 0, id1, 1, &p1.cancelled, || false);
            let _ = tx_a.send(res);
        });
        std::thread::sleep(Duration::from_millis(5));
        reactor2.cancel_flight(1);
        let err_a = rx_a
            .recv_timeout(Duration::from_secs(2))
            .expect("rank 1 must wake within 2s when rank 2 cancels gen 1")
            .expect_err("cancelled gen 1 must return Err");
        assert!(err_a.contains("aborted"), "unexpected err: {err_a}");
        h_a.join().unwrap();

        // (b) Publisher rank 0 bind refusal (`cancel_flight(2)`) while rank 1
        //     waits in `wait_for_mesh_step(&peer1, 2, || false)` -> must abort within 2s!
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        let s1_b = Arc::clone(&reactor1.shared);
        let h_b = std::thread::spawn(move || {
            let p1 = s1_b.mesh.get().unwrap();
            let res = wait_for_mesh_step(p1, 2, || false);
            let _ = tx_b.send(res);
        });
        std::thread::sleep(Duration::from_millis(5));
        reactor0.cancel_flight(2);
        let err_b = rx_b
            .recv_timeout(Duration::from_secs(2))
            .expect("rank 1 must wake within 2s when publisher rank 0 cancels gen 2")
            .expect_err("cancelled gen 2 must return Err");
        assert!(err_b.contains("aborted"), "unexpected err: {err_b}");
        h_b.join().unwrap();

        // (c) Missing bank on self-gated mesh step -> must return Err, record
        //     persistent terminal fault, abort gen 3, and NOT advance `participated_gen`!
        let mut cursor2 = 3u64;
        let err_c = advance_self_gated_generation(&reactor2.shared, &mut cursor2, |gen| {
            let peer = reactor2.shared.mesh.get().unwrap();
            let _bank = reactor2
                .shared
                .bank
                .get()
                .and_then(Weak::upgrade)
                .ok_or_else(|| {
                    peer.omitted_picks.abort_step(gen);
                    format!(
                        "rank {} decode reactor bank dropped before self-gated step {gen} could record participation",
                        peer.rank
                    )
                })?;
            Ok(None)
        })
        .expect_err("missing bank on mesh self-gated step must fail instead of returning Ok(None)");
        assert!(err_c.contains("bank dropped"), "unexpected err: {err_c}");
        assert!(omitted_picks.is_step_aborted(3));
        assert_eq!(reactor2.shared.participated_gen.load(Ordering::Acquire), 0);
        assert_eq!(cursor2, 3);
        assert!(reactor2.shared.persistent_error().is_some());
    }

    /// Astra `mwc2wq` #2: two simultaneous `prepare_flight` (`reserve_flight_slot`)
    /// calls on `&DecodeReactor` are strictly serialized by `prepare_lock`,
    /// receiving distinct generations and ring slots with zero descriptor
    /// overwrite or concurrent overlap.
    #[test]
    fn reactor_concurrent_prepare_flight_serializes_generations_and_slots() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let reactor = Arc::new(DecodeReactor {
            land_gate,
            land_gate_dev_addr: 0,
            file_gate: Timeline::<seismic::timeline::Gate>::new(&device).unwrap(),
            file_gate_dev_addr: 0,
            completed_gen,
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..8).map(|_| AtomicU64::new(0)).collect(),
            shared,
            worker: None,
        });

        let start_barrier = Arc::new(std::sync::Barrier::new(2));
        let in_write = Arc::new(AtomicBool::new(false));
        let descriptors = Arc::new(Mutex::new([0u64; 8]));

        let mut handles = Vec::new();
        for _ in 0..2 {
            let r = Arc::clone(&reactor);
            let b = Arc::clone(&start_barrier);
            let iw = Arc::clone(&in_write);
            let desc = Arc::clone(&descriptors);
            handles.push(std::thread::spawn(move || {
                b.wait();
                r.reserve_flight_slot(
                    |_| Ok(true),
                    || 0,
                    |_| Some(false),
                    |gen, slot| {
                        assert!(
                            !iw.swap(true, Ordering::AcqRel),
                            "concurrent descriptor write detected: prepare_lock failed to serialize!"
                        );
                        // Hold the critical section briefly so any missing lock
                        // would deterministically overlap.
                        std::thread::sleep(Duration::from_millis(5));
                        {
                            let mut d = desc.lock().unwrap();
                            assert_eq!(
                                d[slot], 0,
                                "ring slot {slot} descriptor overwritten while reserved!"
                            );
                            d[slot] = gen;
                        }
                        iw.store(false, Ordering::Release);
                        Ok((gen, slot))
                    },
                )
                .unwrap()
            }));
        }

        let mut results: Vec<(u64, usize)> = handles
            .into_iter()
            .map(|h| h.join().expect("prepare thread must not panic"))
            .collect();
        results.sort_unstable();
        assert_eq!(results, vec![(1, 0), (2, 1)]);
        assert_eq!(reactor.next_gen.load(Ordering::Acquire), 3);
        assert_eq!(reactor.slot_last_gen[0].load(Ordering::Acquire), 1);
        assert_eq!(reactor.slot_last_gen[1].load(Ordering::Acquire), 2);
        let d = descriptors.lock().unwrap();
        assert_eq!(d[0], 1);
        assert_eq!(d[1], 2);
    }

    /// Astra `mm6udz` #3: if rank 0 faults before publishing `step`, peer rank 1
    /// blocked in `wait_for_mesh_step` (`read_step` / `miss_sites_step`) must
    /// observe cancellation and terminate cleanly with `Err` instead of
    /// spinning forever.
    #[test]
    fn mesh_peer_terminates_cleanly_on_rank0_fault_and_cancellation() {
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(1, 8, 1024, &[2, 2], &[1.0, 1.0])));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());

        let peer1 = make_test_mesh_peer(
            1,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );

        let handle = std::thread::spawn(move || wait_for_mesh_step(&peer1, 1, || false));
        // Give rank 1 a moment to enter the `read_step` spin loop, then fault rank 0.
        std::thread::sleep(Duration::from_millis(5));
        cancelled.store(true, Ordering::Release);

        let res = handle.join().expect("peer rank 1 thread must not panic");
        let err = res.expect_err("peer rank 1 must return Err when rank 0 faults");
        assert!(
            err.contains("cancelled/closed"),
            "unexpected peer cancellation error: {err}"
        );
    }

    /// Astra `myfds9`: looped/shared-stack visits `[S0, S1, S0]` over 2
    /// physical stacks must canonicalize seed, mesh lookup, and later
    /// transport landings/evictions through the single physical stack identity
    /// (`0..2`), verifying initial hit (visit 0), distinct-stack hit (visit 1),
    /// aliased hit (visit 2 -> S0), and eviction/reuse visible through both
    /// visits 0 and 2 without disturbing S1.
    #[test]
    fn mesh_looped_shared_physical_stack_seed_alias_hit_and_eviction_reuse() {
        let visit_to_stack = [0u32, 1u32, 0u32]; // [S0, S1, S0]
        let num_stacks = 2usize;
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            num_stacks,
            16,
            1024,
            &[4, 4],
            &[1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );

        // Seed once per physical stack at lease_generation = 0:
        // S0 expert 3 -> (rank 0, group 0, slot 2), S1 expert 5 -> (rank 0, group 0, slot 4).
        {
            let mut mb = bank.lock().unwrap();
            assert!(matches!(
                mb.record_transport_landing(ExpertKey::new(0, 3), 0, 0, 2, 0),
                TransportLandingOutcome::Recorded { .. }
            ));
            assert!(matches!(
                mb.record_transport_landing(ExpertKey::new(1, 5), 0, 0, 4, 0),
                TransportLandingOutcome::Recorded { .. }
            ));
        }

        let lookup_visit = |step: u64, visit: usize, expert: u32| -> usize {
            let stack = visit_to_stack[visit];
            let req = MeshRouteRequest {
                step,
                layer: stack,
                rows: 1,
                picks: vec![RoutedPick::with_pick(0, 0, expert)],
            };
            let mb = bank.lock().unwrap();
            let summary = watcher
                .publisher(0)
                .unwrap()
                .resolve_and_publish(&req, &mb, &peer0.rates, 0.0, |_| None, |_| false);
            summary.tier0_hits
        };

        // 1. Visit 0 (S0) hits expert 3; visit 1 (S1) hits expert 5 and misses expert 3.
        assert_eq!(lookup_visit(1, 0, 3), 1, "visit 0 (S0) must hit seeded expert 3");
        assert_eq!(lookup_visit(2, 1, 5), 1, "visit 1 (S1) must hit seeded expert 5");
        assert_eq!(lookup_visit(3, 1, 3), 0, "visit 1 (S1) must not alias S0 expert 3");
        // 2. Visit 2 (aliased S0!) hits expert 3 with zero out-of-bounds or alias loss.
        assert_eq!(lookup_visit(4, 2, 3), 1, "visit 2 (aliased S0) must hit seeded expert 3");

        // 3. Evict/reuse physical (rank 0, group 0, slot 2) with S0 expert 7 at gen 10.
        commit_mesh_completion(
            &peer0,
            PendingMeshCompletion {
                step: 5,
                landed_vram: vec![LandedVramSlot {
                    group: 0,
                    layer: 0, // physical stack S0
                    expert: 7,
                    slot_id: 2,
                    lease_generation: 10,
                }],
                completed_transfers: 1,
                consumed_non_absent: 1,
                ..Default::default()
            },
        );

        // Both visit 0 and visit 2 immediately observe S0 expert 3 evicted and
        // S0 expert 7 resident in Tier-0, while S1 expert 5 remains undisturbed.
        assert_eq!(lookup_visit(6, 0, 3), 0, "visit 0 (S0) must see expert 3 evicted");
        assert_eq!(lookup_visit(7, 2, 3), 0, "visit 2 (S0) must see expert 3 evicted");
        assert_eq!(lookup_visit(8, 0, 7), 1, "visit 0 (S0) must hit newly landed expert 7");
        assert_eq!(lookup_visit(9, 2, 7), 1, "visit 2 (S0) must hit newly landed expert 7");
        assert_eq!(lookup_visit(10, 1, 5), 1, "visit 1 (S1) expert 5 must remain undisturbed");
    }

    /// Astra `md5kgd` #1: quiescent `reconcile_rank_tier0_snapshot` must:
    /// 1. Replace `A -> B` in the same physical `(group, slot)` across resync.
    /// 2. Clear `A -> vacant` when a previously occupied slot disappears.
    /// 3. Reject delayed stale completions from before the resync (`gen <= sync_gen`)
    ///    for both replaced and vacated slots, while accepting later landings (`gen > sync_gen`).
    #[test]
    fn mesh_bank_reconcile_replaces_occupant_vacates_absent_and_rejects_stale_completion() {
        let mut bank = MeshExpertBank::new(2, 16, 1024, &[4, 4], &[1.0, 1.0]);

        // Initial reconcile at gen = 1: slot 2 holds (stack 0, expert 3), slot 4 holds (stack 1, expert 5).
        bank.reconcile_rank_tier0_snapshot(0, &[(0, 0, 3, 2), (0, 1, 5, 4)], 1);
        assert_eq!(bank.physical_location_on(ExpertKey::new(0, 3), 0), Some((0, 2, 1)));
        assert_eq!(bank.physical_location_on(ExpertKey::new(1, 5), 0), Some((0, 4, 1)));

        // Second reconcile at gen = 2: slot 2 changes A(3) -> B(7); slot 4 becomes vacant (A(5) -> vacant).
        bank.reconcile_rank_tier0_snapshot(0, &[(0, 0, 7, 2)], 2);
        assert!(!bank.residency(ExpertKey::new(0, 3)).is_resident(), "A(3) must be displaced by B(7)");
        assert_eq!(bank.physical_location_on(ExpertKey::new(0, 7), 0), Some((0, 2, 2)));
        assert!(!bank.residency(ExpertKey::new(1, 5)).is_resident(), "vacated slot 4 must clear A(5)");
        assert_eq!(bank.physical_location_on(ExpertKey::new(1, 5), 0), None);

        // Delayed pre-resync completions (gen = 1 <= 2) must be rejected on BOTH replaced & vacated slots.
        assert_eq!(
            bank.record_transport_landing(ExpertKey::new(0, 3), 0, 0, 2, 1),
            TransportLandingOutcome::StaleRejected { current_generation: 2 }
        );
        assert_eq!(
            bank.record_transport_landing(ExpertKey::new(1, 5), 0, 0, 4, 1),
            TransportLandingOutcome::StaleRejected { current_generation: 2 }
        );
        assert_eq!(bank.physical_location_on(ExpertKey::new(0, 7), 0), Some((0, 2, 2)));
        assert!(!bank.residency(ExpertKey::new(1, 5)).is_resident());

        // Subsequent real transport landing at gen = 3 > 2 succeeds cleanly.
        assert!(matches!(
            bank.record_transport_landing(ExpertKey::new(1, 9), 0, 0, 4, 3),
            TransportLandingOutcome::Recorded { lease_generation: 3, .. }
        ));
        assert_eq!(bank.physical_location_on(ExpertKey::new(1, 9), 0), Some((0, 4, 3)));
    }

    /// Astra `md5kgd` #2: on looped visit 2 of `[S0, S1, S0]` (`visit_layer = 2`,
    /// `physical_stack = 0`), when rank 0 is all-hit (`record_mesh_all_hit_picks`)
    /// and rank 1 has a back-only omitted pick, both ranks MUST coordinate in
    /// `OmittedPickRegistry` under the SAME logical `visit_layer = 2` while
    /// residency lookup uses `physical_stack = 0`, resolving bounded without hang.
    #[test]
    fn mesh_looped_mixed_rank_visit2_all_hit_and_omitted_back_pick_resolves_bounded() {
        let visit_layer = 2usize;
        let physical_stack = 0usize;
        let step = 1u64;
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(2, 16, 1024, &[4, 4], &[1.0, 1.0])));
        bank.lock()
            .unwrap()
            .reconcile_rank_tier0_snapshot(0, &[(0, physical_stack as u32, 3, 2)], 1);

        let omitted_picks = Arc::new(OmittedPickRegistry::new(2));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());

        let make_peer = |rank: usize| MeshReactorPeer {
            rank,
            watcher: Arc::clone(&watcher),
            bank: Arc::clone(&bank),
            rates: vec![1.0, 1.0],
            per_layer_gpu_lines: vec![vec![
                magnitude_cost_model::ExpertLines::reference(1024);
                2
            ]],
            rank_banks: Vec::new(),
            interconnect: magnitude_cost_model::InterconnectKind::HostStaged,
            miss_sites: Arc::clone(&miss_sites),
            miss_sites_step: Arc::clone(&miss_sites_step),
            omitted_picks: Arc::clone(&omitted_picks),
            cancelled: Arc::clone(&cancelled),
            counters: Arc::clone(&counters),
        };
        let peer0 = make_peer(0);
        let peer1 = make_peer(1);

        let r0_hit = RoutedPick::with_pick(0, 0, 3);
        let r1_omitted = RoutedPick::with_pick(0, 1, 9);

        // Rank 1 posts its back-only omitted pick on `visit_layer = 2` and waits
        // on `resolve_omitted(step, visit_layer, ...)`.
        assert!(peer1
            .omitted_picks
            .post_participation(step, visit_layer, 1, &[], &[r1_omitted]));

        let p1_handle = std::thread::spawn(move || {
            peer1.omitted_picks.resolve_omitted(
                step,
                visit_layer,
                r1_omitted,
                1,
                &peer1.cancelled,
                || false,
            )
        });

        // Rank 0 runs production `record_mesh_all_hit_picks` with `visit_layer = 2`
        // and `physical_stack = 0`: posts participation on `visit_layer = 2` (waking
        // rank 1!) and resolves Tier-0 residency on `physical_stack = 0` (`tier0_hits == 1`).
        let t0 = Instant::now();
        let pending = record_mesh_all_hit_picks(
            &peer0,
            step,
            visit_layer,
            physical_stack,
            1,
            vec![r0_hit],
            &BTreeSet::new(),
            |_| None,
            0,
        )
        .expect("record_mesh_all_hit_picks must succeed");
        assert!(pending.is_some());

        let outcome = p1_handle
            .join()
            .expect("rank 1 thread must not panic")
            .expect("rank 1 omitted pick must resolve cleanly");
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "mixed-rank looped visit 2 resolution stalled: {:?}",
            t0.elapsed()
        );
        assert_eq!(outcome, OmittedResolution::BackMissOwner { owner_rank: 1 });
        assert_eq!(counters.snapshot().tier0_hits, 1);
    }

    /// Astra `mrc25r`: an authoritative quiescent `empty -> empty` reconcile at
    /// generation 10 on rank 0 must advance rank 0's `reconcile_watermark` to 10
    /// so a delayed landing at generation 9 for an untouched/vacant slot `(0, 3)`
    /// is rejected, a newer landing at generation 11 on rank 0 is accepted, and
    /// rank 1 remains completely isolated (still accepts generation 9).
    #[test]
    fn mesh_bank_reconcile_empty_watermark_rejects_untouched_slot_and_isolates_ranks() {
        let mut bank = MeshExpertBank::new(2, 16, 1024, &[4, 4], &[1.0, 1.0]);

        // Empty mirror, empty authoritative snapshot on rank 0 at generation 10.
        bank.reconcile_rank_tier0_snapshot(0, &[], 10);

        // Delayed landing on rank 0 at generation 9 for untouched slot (0, 3) -> rejected!
        assert_eq!(
            bank.record_transport_landing(ExpertKey::new(0, 4), 0, 0, 3, 9),
            TransportLandingOutcome::StaleRejected {
                current_generation: 10
            }
        );
        assert!(!bank.residency(ExpertKey::new(0, 4)).is_resident());

        // Newer landing on rank 0 at generation 11 -> accepted!
        assert!(matches!(
            bank.record_transport_landing(ExpertKey::new(0, 4), 0, 0, 3, 11),
            TransportLandingOutcome::Recorded {
                lease_generation: 11,
                ..
            }
        ));
        assert_eq!(
            bank.physical_location_on(ExpertKey::new(0, 4), 0),
            Some((0, 3, 11))
        );

        // Rank 1 is isolated from rank 0's reconcile_watermark -> gen 9 accepted!
        assert!(matches!(
            bank.record_transport_landing(ExpertKey::new(0, 5), 1, 0, 3, 9),
            TransportLandingOutcome::Recorded {
                lease_generation: 9,
                ..
            }
        ));
        assert_eq!(
            bank.physical_location_on(ExpertKey::new(0, 5), 1),
            Some((0, 3, 9))
        );
    }

    /// Adaptive wait budgets scale directly with measured `t_layer_compute`
    /// and never use hardcoded spin/sleep constants.
    #[test]
    fn adaptive_wait_scales_with_measured_layer_compute() {
        let transport = ExpertTransport::new(None);
        let shared = ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        };
        assert_eq!(shared.spin_budget(), Duration::ZERO);
        assert_eq!(shared.poll_quantum(), Duration::from_micros(1));

        // Observe a 400 µs GPU layer compute time.
        shared.observe_layer_compute(Duration::from_micros(400));
        #[cfg(not(target_os = "macos"))]
        assert_eq!(shared.spin_budget(), Duration::from_micros(100));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));

        assert_eq!(crate::experts::transport::decode_source_slots_for(2, 2), 4);
        assert_eq!(crate::experts::transport::decode_source_slots_for(4, 2), 8);
        assert_eq!(crate::experts::transport::decode_source_slots_for(48, 2), 8);
        assert_eq!(crate::experts::transport::decode_source_slots_for(96, 9), 8);
        assert_eq!(crate::experts::transport::decode_source_slots_for(0, 0), 1);

        shared.observe_layer_compute(Duration::from_secs(2));
        shared.observe_layer_compute(Duration::from_micros(400));
        #[cfg(not(target_os = "macos"))]
        assert_eq!(shared.spin_budget(), Duration::from_micros(100));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));

        // Sustained 2 ms inter-layer gaps (e.g. PCIe ce_tail + DecodeBack)
        // must cap spin_budget at 200 µs and poll_quantum at 20 µs.
        shared.observe_layer_compute(Duration::from_millis(2));
        shared.observe_layer_compute(Duration::from_millis(2));
        #[cfg(not(target_os = "macos"))]
        assert_eq!(shared.spin_budget(), Duration::from_micros(200));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));
    }

    /// Regression for H13 lost-wakeup deadlock: hammering `commit_flight`
    /// across rapid idle-park (`cv.wait`) transitions must never lose a wakeup
    /// or stall `drain_through`.
    #[test]
    fn commit_flight_never_loses_wakeup_across_idle_park_transitions() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker_gate = land_gate.clone();
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let worker_file_gate = file_gate.clone();
        let worker_completed = completed_gen.clone();
        let worker = seismic::threads::spawn("test-decode-reactor-wakeup", move || {
            reactor_loop(worker_shared, worker_gate, worker_file_gate, worker_completed);
        })
        .expect("spawn test-decode-reactor-wakeup");
        let reactor = DecodeReactor {
            land_gate: land_gate.clone(),
            land_gate_dev_addr: 0,
            file_gate,
            file_gate_dev_addr: 0,
            completed_gen: completed_gen.clone(),
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..crate::experts::transport::decode_source_slots_for(4, 2))
                .map(|_| AtomicU64::new(0))
                .collect(),
            shared,
            worker: Some(worker),
        };
        for i in 1..=200u64 {
            let gen = reactor.next_gen.fetch_add(1, Ordering::Relaxed);
            assert_eq!(gen, i);
            land_gate.signal(gen).unwrap();
            completed_gen.reach(gen).unwrap();
            reactor.commit_flight(gen);
            reactor.drain_through(gen).unwrap();
        }
        reactor.drain().unwrap();
    }

    /// If `prepare_flight` fails before constructing a `UnifiedDecodeFlight`
    /// (e.g. `stage_base`, `decode_ready_slot_words`, or `decode_slot_views`
    /// returns `Err`), no uncancelled generation hole is left behind and no
    /// `slot_last_gen` entry is poisoned; later committed flights settle cleanly.
    #[test]
    fn prepare_flight_early_error_leaves_no_generation_hole_and_subsequent_commit_settles() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(0),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker_gate = land_gate.clone();
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let worker_file_gate = file_gate.clone();
        let worker_completed = completed_gen.clone();
        let worker = seismic::threads::spawn("test-decode-reactor-early-err", move || {
            reactor_loop(worker_shared, worker_gate, worker_file_gate, worker_completed);
        })
        .unwrap();
        let reactor = DecodeReactor {
            land_gate: land_gate.clone(),
            land_gate_dev_addr: 0,
            file_gate,
            file_gate_dev_addr: 0,
            completed_gen: completed_gen.clone(),
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..crate::experts::transport::decode_source_slots_for(4, 2))
                .map(|_| AtomicU64::new(0))
                .collect(),
            shared,
            worker: Some(worker),
        };

        // `stage_base(0)` fails before allocating a generation.
        assert!(reactor.prepare_flight(0, 0, 1, 1, false).is_err());
        assert_eq!(reactor.next_gen.load(Ordering::Acquire), 1);
        assert_eq!(reactor.slot_last_gen[0].load(Ordering::Acquire), 0);
        assert_eq!(reactor.shared.submitted_gen.load(Ordering::Acquire), 0);
        reactor.drain().unwrap();

        // Subsequent flight commits and settles cleanly with no missing generation.
        let gen1 = reactor.next_gen.fetch_add(1, Ordering::Relaxed);
        assert_eq!(gen1, 1);
        land_gate.signal(gen1).unwrap();
        completed_gen.reach(gen1).unwrap();
        reactor.commit_flight(gen1);
        reactor.drain_through(gen1).unwrap();
        reactor.drain().unwrap();
    }

    /// A terminal error on generation `g` belongs strictly to `g`: draining
    /// an earlier generation `g_prev < g` must succeed without consuming or
    /// losing `g`'s error, and draining through `g` must surface `g`'s error.
    #[test]
    fn reactor_error_belongs_strictly_to_failed_generation() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(2),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(3),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 2,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::from([(2u64, "gen 2 DMA failure".to_string())]),
            }),
            cv: Condvar::new(),
        });
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let reactor = DecodeReactor {
            land_gate,
            land_gate_dev_addr: 0,
            file_gate,
            file_gate_dev_addr: 0,
            completed_gen,
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(3),
            slot_last_gen: (0..4)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            shared,
            worker: None,
        };

        // Gen 1 succeeded: draining through gen 1 must return Ok(()) and NOT steal gen 2's error.
        reactor.drain_through(1).unwrap();
        // Gen 2 failed: draining through gen 2 must surface gen 2's error.
        let err = reactor.drain_through(2).unwrap_err();
        assert!(err.contains("gen 2 DMA failure"), "unexpected error: {err}");
        // Once surfaced for gen 2, no phantom error remains.
        reactor.drain_through(2).unwrap();
    }

    /// CUDA `completed_gen.current()` wraps at 2^32; `unwrap_completed_gen`
    /// must advance monotonically across the u32 boundary using modular
    /// retirement while preserving full 64-bit timelines.
    #[test]
    fn unwrap_completed_gen_handles_cuda_u32_wrap_modularly() {
        let prev = 0x0000_0000_FFFF_FFFEu64;
        let submitted = 0x0000_0001_0000_0005u64;
        // CUDA low-word wrapped past u32::MAX to 2 -> unwrapped 0x1_0000_0002.
        assert_eq!(unwrap_completed_gen(prev, 2, submitted), 0x0000_0001_0000_0002);
        // Stale reading behind prev -> must not regress or jump forward.
        assert_eq!(unwrap_completed_gen(prev, 0xFFFF_FFFD, submitted), prev);
        // Full 64-bit timeline (Vulkan/Metal/CPU) advances directly.
        assert_eq!(unwrap_completed_gen(10, 15, 20), 15);
    }

    /// Astra `mb63n4` (a): `sync_mesh_bank_tier0_with` drains `DecodeReactor`
    /// (whose `drain_proven_retirements -> commit_mesh_completion` locks
    /// `MeshExpertBank`) **BEFORE** acquiring `MeshExpertBank`, proving zero
    /// self-deadlock / lock inversion.
    #[test]
    fn tier0_sync_drains_reactor_mesh_completion_without_mutex_inversion() {
        use crate::experts::mesh_bank::{RankTier0Sync, sync_mesh_bank_tier0_with};

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let watcher = Arc::new(MeshWatcher::new(2, 8, 16));
        let bank = Arc::new(Mutex::new(MeshExpertBank::new(
            1,
            16,
            1024,
            &[8, 8],
            &[1.0, 1.0],
        )));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(MeshBankCounters::default());
        let peer0 = make_test_mesh_peer(
            0,
            Arc::clone(&watcher),
            Arc::clone(&bank),
            Arc::clone(&miss_sites),
            Arc::clone(&miss_sites_step),
            Arc::clone(&cancelled),
            Arc::clone(&counters),
        );

        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(1),
            participated_gen: AtomicU64::new(1),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(2),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport: Arc::clone(&transport),
            state: Mutex::new(ReactorState {
                settled_gen: 1,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::from([PendingFlightRetirement {
                    gen: 1,
                    landing: None,
                    mesh: Some(PendingMeshCompletion {
                        step: 1,
                        landed_vram: vec![LandedVramSlot {
                            group: 0,
                            layer: 0,
                            expert: 7,
                            slot_id: 3,
                            lease_generation: 5,
                        }],
                        completed_transfers: 1,
                        consumed_non_absent: 1,
                        flight_ring_slot: 0,
                        flight_gen: 1,
                        completed_gen_at_issue: 0,
                    }),
                }]),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        assert!(shared.mesh.set(peer0).is_ok());
        completed_gen.reach(1).unwrap();
        let reactor = DecodeReactor {
            land_gate,
            land_gate_dev_addr: 0,
            file_gate,
            file_gate_dev_addr: 0,
            completed_gen,
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(2),
            slot_last_gen: (0..4).map(|_| AtomicU64::new(0)).collect(),
            shared,
            worker: None,
        };

        // Run `sync_mesh_bank_tier0_with` on a thread with a 2s join bound:
        // `reactor.drain()` invokes `commit_mesh_completion` which locks `bank`.
        // If `sync_mesh_bank_tier0_with` held `bank` across `collect_rank`, this
        // would self-deadlock immediately!
        let bank_t = Arc::clone(&bank);
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = sync_mesh_bank_tier0_with(&bank_t, 2, |r_idx| {
                if r_idx == 0 {
                    reactor.drain()?;
                    let gen = transport.reserve_transfer_generation() + 10;
                    Ok(RankTier0Sync::Settled {
                        snapshot: vec![(0u32, 0u32, 7u32, 3u32)],
                        generation: gen,
                    })
                } else {
                    Ok(RankTier0Sync::NoBank)
                }
            });
            let _ = tx.send(res);
        });
        let sync_res = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("sync_mesh_bank_tier0_with must not self-deadlock on MeshExpertBank mutex");
        handle.join().unwrap();
        sync_res.expect("sync should succeed");

        assert_eq!(counters.snapshot().transfers_served, 1);
        let mb = bank.lock().unwrap();
        assert!(!mb.has_pending_resync());
        assert!(mb.residency(ExpertKey::new(0, 7)).is_resident());
        assert_eq!(mb.location_on(ExpertKey::new(0, 7), 0), Some(3));
    }

    /// Astra `mb63n4` (b): `Pending -> Settled` before first decode:
    /// - When post-prefill returns `Pending`, stale occupancy on that rank is
    ///   NEVER served by `residency` / `resident_mask` / `location_on` /
    ///   `physical_location_on`, and `reconcile_watermark` does NOT advance.
    /// - When pre-decode resync returns `Settled`, `resync_pending` clears,
    ///   watermark advances, and first decode hits the exact settled slot.
    /// - Authoritative `Settled { snapshot: vec![], generation }` clears stale
    ///   occupancy and advances the watermark cleanly (including at load).
    #[test]
    fn tier0_sync_pending_excludes_stale_occupancy_and_settles_before_first_decode() {
        use crate::experts::mesh_bank::{RankTier0Sync, sync_mesh_bank_tier0_with};

        let bank = Mutex::new(MeshExpertBank::new(1, 16, 1024, &[8, 8], &[1.0, 1.0]));
        // Seed stale occupancy on rank 1: expert 2 at (group=0, slot=4, gen=5).
        {
            let mut mb = bank.lock().unwrap();
            mb.reconcile_rank_tier0_snapshot(1, &[(0, 0, 2, 4)], 5);
            assert_eq!(mb.physical_location_on(ExpertKey::new(0, 2), 1), Some((0, 4, 5)));
            assert_eq!(mb.reconcile_watermark(1), 5);
        }

        // Post-prefill boundary: rank 1 still has pending commitments -> `Pending`.
        sync_mesh_bank_tier0_with(&bank, 2, |r_idx| {
            Ok(if r_idx == 1 {
                RankTier0Sync::Pending
            } else {
                RankTier0Sync::NoBank
            })
        })
        .unwrap();
        {
            let mb = bank.lock().unwrap();
            assert!(mb.has_pending_resync());
            assert!(mb.is_rank_resync_pending(1));
            assert_eq!(
                mb.reconcile_watermark(1),
                5,
                "Pending must NOT advance reconcile_watermark"
            );
            assert!(
                !mb.residency(ExpertKey::new(0, 2)).is_resident(),
                "stale occupancy on pending rank 1 must NOT be served by residency()"
            );
            assert_eq!(mb.resident_mask(ExpertKey::new(0, 2)), 0);
            assert_eq!(mb.location_on(ExpertKey::new(0, 2), 1), None);
            assert_eq!(mb.physical_location_on(ExpertKey::new(0, 2), 1), None);
        }

        // Pre-decode resync: rank 1 settles with new occupant expert 9 at slot 4 (gen 12).
        sync_mesh_bank_tier0_with(&bank, 2, |r_idx| {
            Ok(if r_idx == 1 {
                RankTier0Sync::Settled {
                    snapshot: vec![(0, 0, 9, 4)],
                    generation: 12,
                }
            } else {
                RankTier0Sync::NoBank
            })
        })
        .unwrap();
        {
            let mb = bank.lock().unwrap();
            assert!(!mb.has_pending_resync());
            assert_eq!(mb.reconcile_watermark(1), 12);
            assert!(!mb.residency(ExpertKey::new(0, 2)).is_resident());
            assert!(mb.residency(ExpertKey::new(0, 9)).is_resident());
            assert_eq!(
                mb.physical_location_on(ExpertKey::new(0, 9), 1),
                Some((0, 4, 12)),
                "first decode must hit exact settled (rank, group, slot, expert)"
            );
        }

        // Authoritative empty settled snapshot clears rank 1 and advances watermark.
        sync_mesh_bank_tier0_with(&bank, 2, |r_idx| {
            Ok(if r_idx == 1 {
                RankTier0Sync::Settled {
                    snapshot: Vec::new(),
                    generation: 20,
                }
            } else {
                RankTier0Sync::NoBank
            })
        })
        .unwrap();
        {
            let mb = bank.lock().unwrap();
            assert!(!mb.has_pending_resync());
            assert_eq!(mb.reconcile_watermark(1), 20);
            assert!(!mb.residency(ExpertKey::new(0, 9)).is_resident());
        }
    }

    /// Astra `mb63n4` (c): an injected `DecodeReactor::drain()` terminal fault
    /// propagates its exact root cause through `sync_mesh_bank_tier0_with`
    /// without advancing any watermark or disguising the fault as `Pending`.
    #[test]
    fn tier0_sync_propagates_reactor_drain_fault_root_cause() {
        use crate::experts::mesh_bank::{RankTier0Sync, sync_mesh_bank_tier0_with};

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(1),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 1,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let _ = shared.record_terminal_fault("injected CUDA copy stream fault on rank 0".into());
        let reactor = DecodeReactor {
            land_gate,
            land_gate_dev_addr: 0,
            file_gate,
            file_gate_dev_addr: 0,
            completed_gen,
            prepare_lock: Mutex::new(()),
            next_gen: AtomicU64::new(2),
            slot_last_gen: (0..4).map(|_| AtomicU64::new(0)).collect(),
            shared,
            worker: None,
        };

        let bank = Mutex::new(MeshExpertBank::new(1, 16, 1024, &[8, 8], &[1.0, 1.0]));
        let err = sync_mesh_bank_tier0_with(&bank, 2, |r_idx| {
            if r_idx == 0 {
                reactor.drain()?;
            }
            Ok(RankTier0Sync::Settled {
                snapshot: Vec::new(),
                generation: 99,
            })
        })
        .expect_err("terminal reactor drain fault must propagate out of Tier-0 sync");
        assert!(
            err.contains("injected CUDA copy stream fault on rank 0"),
            "exact root cause lost: {err}"
        );
        let mb = bank.lock().unwrap();
        assert_eq!(mb.reconcile_watermark(0), 0);
        assert_eq!(mb.reconcile_watermark(1), 0);
        assert!(!mb.has_pending_resync());
    }

    /// Regression test: on `P >= 2`, when `land_gate.signalled(cursor)` is
    /// already `true` (`flags == 0` self-gated fast path), `reactor_loop` MUST
    /// route through the single `self_gated` owner (`advance_self_gated_generation`)
    /// rather than skipping mesh participation/publication. Because this test
    /// attaches a `MeshReactorPeer` without a live `ExpertBank`, hitting the
    /// single `self_gated` owner surfaces the exact missing-bank participation
    /// fault and aborts step 1 instead of silently advancing `cursor` without
    /// advancing `participated_gen` or publishing to `MeshWatcher`.
    #[test]
    fn reactor_loop_self_gated_land_gate_enters_mesh_participation_owner() {
        use crate::experts::mesh_bank::MeshExpertBank;
        use crate::experts::mesh_watcher::MeshWatcher;

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
        // Pre-signal `land_gate(1)` so the `flags == 0` self-gated path fires
        // immediately on cursor 1.
        land_gate.signal(1).unwrap();

        let charges = seismic::Charges::tally(&device);
        let ready_len = magnitude_kernels::constants::READY_RING_WORDS;
        let ready = Tensor::words(&charges, seismic::Element::i32(), &[ready_len]).unwrap();
        let front = Tensor::words(&charges, seismic::Element::i32(), &[8]).unwrap();
        let back = Tensor::words(&charges, seismic::Element::i32(), &[8]).unwrap();
        let file_src = Tensor::words(&charges, seismic::Element::i32(), &[8]).unwrap();
        let slot = crate::experts::transport::DecodeSourceSlot {
            front_sources_words: crate::experts::Words::new(front.clone(), 8, 0).unwrap(),
            front_sources: front,
            back_sources_words: crate::experts::Words::new(back.clone(), 8, 0).unwrap(),
            back_sources: back,
            back_sources_dev: None,
            file_sources_words: crate::experts::Words::new(file_src.clone(), 8, 0).unwrap(),
            file_sources: file_src,
            file_sources_dev: None,
            ready_slot_words: crate::experts::Words::new(ready.clone(), ready_len, 0).unwrap(),
            ready_slot: ready,
        };
        let regions = [seismic::SlabRegion {
            element: seismic::Element::bool(),
            row_shape: vec![64],
        }];
        let layout = seismic::SlabLayout::for_regions(1, 4, &regions).unwrap();
        let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
        let scope = crate::memory::ledger::Ledgers::strict();
        let _owner = scope.changes().own();
        let ledger = scope.ledger(
            seismic::StoreIdentity::HostRam,
            Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }),
        );
        ledger.read(
            ledger.sampled(Instant::now()),
            crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG),
        );
        let changes = scope.changes().clone();
        let entries = ledger.pool_block(
            crate::memory::ledger::PoolClass::Records,
            std::num::NonZeroU64::new(granule).unwrap(),
        );
        let pool_charges = entries.charges(&device, seismic::Contract::Shared);
        let pool = seismic::Pool::open(&pool_charges, seismic::Contract::Shared, granule, granule).unwrap();
        let make_stores = || {
            let c = seismic::Charges::tally(&device);
            let slab = seismic::SlabTensor::in_pool(&c, &pool, 1, 2, &regions).unwrap();
            let stores = Arc::new(super::super::Stores::new(
                vec![(pool.clone(), seismic::BlockSize { bytes: granule, held: granule, absent: granule })],
                vec![0],
                vec![(slab, 0, vec![64])],
            ));
            changes.change(|_| {
                stores.claim_to(0, 2).unwrap();
            });
            stores
        };
        let decode = crate::experts::transport::DecodeDmaState::new(
            seismic::Transfer::new(&device).unwrap(),
            make_stores(),
            make_stores(),
            vec![slot],
            vec![0],
            vec![0],
            &[4],
            &[false],
            Vec::new(),
            Arc::new(crate::experts::events::Events::default()),
        );
        let transport = ExpertTransport::new(Some(decode));
        let shared = Arc::new(ReactorShared {
            submitted_gen: AtomicU64::new(1),
            participated_gen: AtomicU64::new(0),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            mesh: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                cancelled_gens: BTreeSet::new(),
                pending_retirements: VecDeque::new(),
                error: None,
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        });
        let omitted = Arc::new(OmittedPickRegistry::new(2));
        let _ = shared.mesh.set(MeshReactorPeer {
            rank: 0,
            watcher: Arc::new(MeshWatcher::new(2, 4, 8)),
            bank: Arc::new(Mutex::new(MeshExpertBank::new(1, 8, 1024, &[4, 4], &[1.0, 1.0]))),
            rates: vec![1.0, 1.0],
            per_layer_gpu_lines: vec![vec![
                ExpertLines::reference(1024),
                ExpertLines::reference(1024),
            ]],
            rank_banks: Vec::new(),
            interconnect: InterconnectKind::HostStaged,
            miss_sites: Arc::new(Mutex::new(HashMap::new())),
            miss_sites_step: Arc::new(AtomicU64::new(0)),
            omitted_picks: Arc::clone(&omitted),
            cancelled: Arc::new(AtomicBool::new(false)),
            counters: Arc::new(MeshBankCounters::default()),
        });

        let worker_shared = Arc::clone(&shared);
        let worker = std::thread::spawn(move || {
            reactor_loop(worker_shared, land_gate, file_gate, completed_gen);
        });
        worker.join().unwrap();

        let err = shared
            .persistent_error()
            .expect("self-gated land_gate on P>=2 must enter mesh participation owner");
        assert!(
            err.contains("before self-gated step 1 could record participation"),
            "unexpected error: {err}"
        );
        assert!(
            omitted.is_step_aborted(1),
            "step 1 must be aborted in OmittedPickRegistry on missing-bank self-gated fault"
        );
    }

    /// Astra `m957t4` #2a: `record_terminal_fault` MUST persist `state.error`
    /// BEFORE publishing `closed = true` so a concurrent drainer waking on
    /// `closed` ALWAYS observes the original fault and NEVER returns `Ok(())`.
    #[test]
    fn record_terminal_fault_persists_error_before_publishing_closed_for_drainers() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        for _ in 0..64 {
            let land_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
            let file_gate = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
            let completed_gen = Timeline::<seismic::timeline::Reached>::new(&device).unwrap();
            let transport = ExpertTransport::new(None);
            let shared = Arc::new(ReactorShared {
                submitted_gen: AtomicU64::new(1),
                participated_gen: AtomicU64::new(0),
                phase: std::sync::atomic::AtomicU32::new(0),
                cursor_gen: AtomicU64::new(1),
                layer_compute_ns: AtomicU64::new(0),
                recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                recent_layer_idx: AtomicU64::new(0),
                closed: AtomicBool::new(false),
                bank: OnceLock::new(),
                mesh: OnceLock::new(),
                transport,
                state: Mutex::new(ReactorState {
                    settled_gen: 0,
                    cancelled_gens: BTreeSet::new(),
                    pending_retirements: VecDeque::new(),
                    error: None,
                    errors: BTreeMap::new(),
                }),
                cv: Condvar::new(),
            });
            let reactor = DecodeReactor {
                land_gate,
                land_gate_dev_addr: 0,
                file_gate,
                file_gate_dev_addr: 0,
                completed_gen,
                prepare_lock: Mutex::new(()),
                next_gen: AtomicU64::new(2),
                slot_last_gen: (0..4).map(|_| AtomicU64::new(0)).collect(),
                shared: Arc::clone(&shared),
                worker: None,
            };
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b_fault = Arc::clone(&barrier);
            let s_fault = Arc::clone(&shared);
            let faulter = std::thread::spawn(move || {
                b_fault.wait();
                s_fault.record_terminal_fault("injected terminal reactor fault".into())
            });
            barrier.wait();
            let res = reactor.drain_through(1);
            let _ = faulter.join().unwrap();
            let err = res.expect_err("drainer observing closed during fault must never return Ok");
            assert!(
                err.contains("injected terminal reactor fault"),
                "drainer lost original fault: {err}"
            );
        }
    }

    /// Astra `mf8bkw`: `count_unique_host_ram_records` uses the shared ABI cap
    /// `DECODE_STAGE_SLOTS_MAX` and deduplicates repeated host-RAM records across
    /// rows; `record_mesh_all_hit_picks` defers that per-rank physical staging
    /// count (`staged_n`) outside `PUBLISHER_RANK` so two rows referencing one
    /// host record on rank 1 only produce `transfers_served == 1` after rank 1
    /// completion (`0` before), while a true Tier-0 hit contributes `0`.
    #[test]
    fn self_gated_staged_n_counts_unique_per_rank_host_records_on_completion() {
        // Two rows both selecting the same host record (-5) + one Tier-0 hit (3):
        let staged_r1 = ExpertTransport::count_unique_host_ram_records([-5, -5, 3], 0);
        assert_eq!(staged_r1, 1, "duplicate host record across 2 rows must stage once");
        let staged_tier0 = ExpertTransport::count_unique_host_ram_records([0, 3, -1], 0);
        assert_eq!(staged_tier0, 0, "true Tier-0 hits and absent picks must stage zero");

        let counters = Arc::new(MeshBankCounters::default());
        let mb = Arc::new(Mutex::new(MeshExpertBank::new(2, 16, 1024, &[4, 4], &[1.0, 1.0])));
        let mw = Arc::new(MeshWatcher::new(2, 8, 16));
        let omitted = Arc::new(OmittedPickRegistry::new(2));
        let cancelled = Arc::new(AtomicBool::new(false));
        let miss_sites = Arc::new(Mutex::new(HashMap::new()));
        let miss_sites_step = Arc::new(AtomicU64::new(0));
        let make_peer = |rank: usize| MeshReactorPeer {
            rank,
            watcher: Arc::clone(&mw),
            bank: Arc::clone(&mb),
            rates: vec![1.0, 1.0],
            per_layer_gpu_lines: vec![vec![
                magnitude_cost_model::ExpertLines::reference(1024);
                2
            ]],
            rank_banks: Vec::new(),
            interconnect: magnitude_cost_model::InterconnectKind::HostStaged,
            miss_sites: Arc::clone(&miss_sites),
            miss_sites_step: Arc::clone(&miss_sites_step),
            omitted_picks: Arc::clone(&omitted),
            cancelled: Arc::clone(&cancelled),
            counters: Arc::clone(&counters),
        };
        let peer0 = make_peer(0);
        let peer1 = make_peer(1);

        // Rank 0: true Tier-0 hit (`staged_n == 0`).
        let p0 = record_mesh_all_hit_picks(
            &peer0,
            1,
            0,
            0,
            2,
            vec![
                RoutedPick::with_pick(0, 0, 1),
                RoutedPick::with_pick(1, 0, 1),
            ],
            &BTreeSet::new(),
            |_| None,
            staged_tier0,
        )
        .unwrap()
        .expect("rank 0 pending completion");
        commit_mesh_completion(&peer0, p0);
        assert_eq!(
            counters.snapshot().transfers_served,
            0,
            "true Tier-0 hit must contribute 0 physical transfers"
        );

        // Rank 1 (non-publisher!): 2 rows referencing 1 unique host record (`staged_n == 1`).
        let p1 = record_mesh_all_hit_picks(
            &peer1,
            1,
            0,
            0,
            2,
            vec![
                RoutedPick::with_pick(0, 0, 5),
                RoutedPick::with_pick(1, 0, 5),
            ],
            &BTreeSet::new(),
            |_| Some(5),
            staged_r1,
        )
        .unwrap()
        .expect("rank 1 pending completion");
        assert_eq!(
            counters.snapshot().transfers_served,
            0,
            "deferred completion must not credit transfers_served before rank 1 completes"
        );
        commit_mesh_completion(&peer1, p1);
        assert_eq!(
            counters.snapshot().transfers_served,
            1,
            "rank 1 completion must credit exactly 1 unique physical host stage for 2 duplicate rows"
        );
    }
}
