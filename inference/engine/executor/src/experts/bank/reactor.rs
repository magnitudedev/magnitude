//! Persistent zero-switch 3-tier decode DMA reactor (`DecodeReactor`).
//!
//! Serves ONLY residual `HOST_WORK` (`FILE_PENDING`, `CPU_SITED`, or `CE_DMA`
//! overflow when `N_host_misses >= N_ce_min`) for unified streamed decode
//! graphs (`RunStage::Whole` on `Placer::Tier` backends with async tier DMA),
//! layered cleanly on the single-owner [`FlightMode`] / [`FlightGates`] /
//! [`FlightSlotRing`] contract in [`super::flight`]:
//!
//! 1. On the fast path (`VRAM_HIT` + `HOST_STAGE` only, `flags == 0`):
//!    - On device-addressable backends (CUDA), `routed_stage_host` self-signals
//!      `land_gate = g_L` (+ `file_gate = g_L`) on the GPU via
//!      `st.release.sys.global.u32` and never writes `ready_ring[slot].ready_gen`.
//!    - On `vk::Semaphore` backends (Vulkan, `land_gate_dev_addr == 0`),
//!      `routed_stage_host` publishes `ready_slot` with `flags == 0` and
//!      `DecodeReactor` signals the flight's gates via `FlightMode::signal_zero_dma`
//!      (propagating any gate-signal failure as a terminal flight error).
//! 2. On the residual `HOST_WORK` path (`flags != 0`), `routed_stage_host`
//!    mirrors `front_sources` to `front_sources_host` when `FILE_PENDING | CE_DMA`
//!    is set, writes `READY_RING_STAGE_COUNT` and `READY_RING_FLAGS`, and
//!    publishes `ready_ring[slot].ready_gen = g_L` after `__threadfence_system()`.
//!    `DecodeReactor` services Wave 1 (`land_gate`), waits on `host_done` when
//!    bounded multi-wave reuse is needed, services Wave 2 (`file_gate`), and
//!    retires pending landings ONLY after `completed_gen` proves the GPU's final
//!    reader has finished.
//! 3. On any error, `DecodeReactor` records the error strictly for `g_L`,
//!    wakes waiters, best-effort unblocks `land_gate` + `file_gate` so the GPU
//!    compute stream never deadlocks, and keeps affected staging leased until
//!    quiescence.

use super::flight::{
    unwrap_completed_gen, FlightGates, FlightMode, FlightSlotRing, UnifiedDecodeFlight,
};
use super::ExpertBank;
use crate::experts::transport::{DecodeLanding, ExpertTransport};
use magnitude_kernels::constants::{
    READY_FLAG_CE_DMA, READY_FLAG_CPU_SITED, READY_FLAG_FILE_PENDING, READY_RING_FILE_GATE_ADDR,
    READY_RING_FLAGS, READY_RING_GATE_ADDR, READY_RING_GEN, READY_RING_LAYER, READY_RING_MASK_HITS,
    READY_RING_READY_GEN, READY_RING_ROWS, READY_RING_SEQUENCE, READY_RING_SLOT,
    READY_RING_MESH_ACK, READY_RING_MESH_STAGE, READY_RING_STAGE_BASE, READY_RING_STAGE_COUNT,
    READY_RING_WORDS,
};
use seismic::Device;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

// The kernel publishes the stage count independently of the request/ack pair.
// These words share a ready slot with non-mesh producers.
const _: () = {
    assert!(READY_RING_STAGE_COUNT < READY_RING_MESH_STAGE);
    assert!(READY_RING_MESH_STAGE < READY_RING_MESH_ACK);
    assert!(READY_RING_MESH_ACK < READY_RING_WORDS);
};

struct ReactorState {
    /// Highest generation `g` that the reactor has either serviced or observed
    /// completed (self-gated) on the GPU.
    settled_gen: u64,
    /// Highest generation `g` proven finished by the GPU's `completed_gen`
    /// timeline (unwrapped monotonically across 32-bit CUDA wrap). Pending
    /// landings are NEVER retired past `completed_gen_observed`.
    completed_gen_observed: u64,
    /// Reserved flight generations cancelled before GPU submission committed
    /// (e.g. bind/attach/flush failure), skipped immediately if `reactor_loop`
    /// reaches them so refusal drain never hangs on an unsubmitted GPU gate.
    cancelled_gens: BTreeSet<u64>,
    /// Landings from `HOST_WORK` flights whose `DecodeBack(g)` is still in
    /// flight on GPU, retired in FIFO order strictly as `completed_gen_observed`
    /// advances past each landing's generation.
    pending_landings: VecDeque<(u64, DecodeLanding)>,
    /// Terminal reactor errors keyed strictly by the failed generation so
    /// `drain_through(target_gen)` only surfaces errors with `gen <= target_gen`.
    errors: BTreeMap<u64, String>,
    /// Persistent terminal progress/completion fault `(fault_gen, message)`.
    /// Unlike per-generation `errors`, this is NEVER consumed by a single
    /// `drain_through` caller, so every concurrent or subsequent drainer of an
    /// affected or unfinished generation observes the fault.
    terminal_error: Option<(u64, String)>,
    /// Generations of completed landings popped from `pending_landings` that
    /// are currently undergoing host lease/slot retirement outside `state`.
    /// `drain_through(target_gen)` waits only while any entry has
    /// `gen <= target_gen`, letting unrelated later generations retire
    /// concurrently without blocking earlier barriers.
    retiring_generations: Vec<u64>,
}

pub(super) struct CompletedLandings<'a> {
    landings: Vec<DecodeLanding>,
    _retiring: RetiringGuard<'a>,
}

impl<'a> CompletedLandings<'a> {
    fn take_landings(&mut self) -> Vec<DecodeLanding> {
        std::mem::take(&mut self.landings)
    }

    /// Release transport leases/deferred syncs for every landing in this batch
    /// and convert their slots into watcher finishes. Callers must drop this
    /// bundle immediately after the watcher finishes updating residency so
    /// `retiring_generations` clears before follow-on `FILE_ANSWER`/host waits.
    pub(super) fn release_into_finishes(
        &mut self,
        transport: &ExpertTransport,
    ) -> Vec<crate::experts::watcher::DemandLandingToFinish> {
        self.take_landings()
            .into_iter()
            .filter_map(|prev| {
                let (layer, sequence, slots) = prev.release_transport(transport);
                (!slots.is_empty()).then_some(crate::experts::watcher::DemandLandingToFinish {
                    layer,
                    sequence,
                    slots,
                })
            })
            .collect()
    }
}

struct RetiringGuard<'a> {
    shared: &'a ReactorShared,
    gens: Vec<u64>,
}

impl Drop for RetiringGuard<'_> {
    fn drop(&mut self) {
        if self.gens.is_empty() {
            return;
        }
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for &gen in &self.gens {
            if let Some(pos) = state.retiring_generations.iter().position(|&g| g == gen) {
                state.retiring_generations.swap_remove(pos);
            }
        }
        self.shared.cv.notify_all();
    }
}

impl ReactorState {
    /// Advance `completed_gen_observed` from a raw hardware timeline reading.
    fn observe_completed(&mut self, raw_completed: u64, submitted: u64) -> u64 {
        self.completed_gen_observed =
            unwrap_completed_gen(self.completed_gen_observed, raw_completed, submitted);
        self.completed_gen_observed
    }

    /// Whether any popped landing with `gen <= target_gen` is currently
    /// undergoing host-side lease/directory retirement outside `state`.
    fn has_retiring_through(&self, target_gen: u64) -> bool {
        self.retiring_generations.iter().any(|&gen| gen <= target_gen)
    }

    /// Whether any pending landing with `gen <= target_gen` still has an
    /// unproven GPU reader (`gen > completed_gen_observed`).
    fn has_uncompleted_landing_through(&self, target_gen: u64) -> bool {
        self.pending_landings
            .front()
            .is_some_and(|(gen, _)| *gen <= target_gen && *gen > self.completed_gen_observed)
    }
}

struct ReactorShared {
    ring: FlightSlotRing,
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
    transport: Arc<ExpertTransport>,
    state: Mutex<ReactorState>,
    cv: Condvar,
}

impl ReactorShared {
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

    /// Pop all pending landings proven complete (`gen <= max_gen.min(completed_gen_observed)`)
    /// and register their generations in `state.retiring_generations` under one
    /// [`CompletedLandings`] guard. Every caller (`reactor_loop`, `drain_through`,
    /// follow-on landing harvest, and `Drop`) enters this single path so host
    /// retirement always participates in the generation-scoped capacity barrier.
    fn take_completed_landings_locked<'a>(
        &'a self,
        state: &mut ReactorState,
        max_gen: u64,
    ) -> CompletedLandings<'a> {
        let retire_through = max_gen.min(state.completed_gen_observed);
        let mut landings = Vec::new();
        let mut gens = Vec::new();
        while state
            .pending_landings
            .front()
            .is_some_and(|(gen, _)| *gen <= retire_through)
        {
            if let Some((gen, landing)) = state.pending_landings.pop_front() {
                state.retiring_generations.push(gen);
                gens.push(gen);
                landings.push(landing);
            }
        }
        CompletedLandings {
            landings,
            _retiring: RetiringGuard { shared: self, gens },
        }
    }
}

/// Sample all layers of a step together, without phase-locking to one layer
/// or issuing additional timeline queries. Totals are per bank and grouped
/// by the incoming flight. A gate wait is always for its predecessor.
#[derive(Default)]
struct PrepareTimes {
    calls: AtomicU64,
    waited: AtomicU64,
    total_ns: AtomicU64,
    gate_ns: AtomicU64,
    slot_ns: AtomicU64,
}

struct PrepareStats {
    device: String,
    times: [PrepareTimes; 4],
}

impl PrepareStats {
    fn for_device(device: &Device) -> Option<Box<Self>> {
        if device.info().backend() != seismic::BackendName::Cuda
            || !std::env::var_os("MAGNITUDE_MESH_BATCH").is_some_and(|v| v == "1")
            || !(crate::operators::routed::streamed::mesh_direct_wide_enabled()
                || std::env::var_os("MAGNITUDE_MESH_PREPARE_STATS").is_some_and(|v| v == "1"))
        {
            return None;
        }
        Some(Box::new(Self {
            device: device.info().selector().to_string(),
            times: Default::default(),
        }))
    }

    fn sample(rows: u64, sequence: u64) -> bool {
        rows > 1 && (sequence <= 2 || sequence.is_multiple_of(8))
    }

    fn bucket(&self, direct: bool, resolved: bool) -> &PrepareTimes {
        &self.times[usize::from(direct) * 2 + usize::from(resolved)]
    }

    fn record(&self, sequence: u64, direct: bool, resolved: bool, total: Duration, gate: Duration, slot: Duration) {
        let bucket = self.bucket(direct, resolved);
        let add = |counter: &AtomicU64, duration: Duration| {
            let ns = duration.as_nanos() as u64;
            counter.fetch_add(ns, Ordering::Relaxed).wrapping_add(ns)
        };
        let total_ns = add(&bucket.total_ns, total);
        let gate_ns = add(&bucket.gate_ns, gate);
        let slot_ns = add(&bucket.slot_ns, slot);
        if !gate.is_zero() || !slot.is_zero() {
            bucket.waited.fetch_add(1, Ordering::Relaxed);
        }
        let calls = bucket.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if calls == 1 || calls == 24 || calls.is_multiple_of(192) {
            let waited = bucket.waited.load(Ordering::Relaxed);
            let wait_pct = 100.0 * (gate_ns as f64 + slot_ns as f64) / total_ns.max(1) as f64;
            tracing::info!(
                "mesh-prepare-flight device={} sequence={sequence} direct={direct} resolved={resolved} samples={calls} waited={waited} prepare_us={} prior_gate_us={} slot_reuse_us={} wait_pct={wait_pct:.2}",
                self.device, total_ns / 1000, gate_ns / 1000, slot_ns / 1000,
            );
        }
    }
}

// Nonzero only for a generation the CUDA kernel may service without DMA.
// ACK is cleared on every slot reuse. It is *never* a substitute for the
// completed-gen fence, which protects both the slot and the staging tail.
fn mesh_stage_stamp(generation: u64) -> i32 {
    0x5140_0000 | ((generation as i32) & 0x000f_ffff)
}

fn mesh_stage_capable(
    enabled: bool, rows: u64, direct: bool, resolved: bool,
    land_addr: u64, split: bool, file_addr: u64,
) -> bool {
    enabled && (2..=16).contains(&rows) && !direct && resolved
        && land_addr != 0 && (!split || file_addr != 0)
}

fn mesh_stage_confirmed(prev: u64, request: i32, ack: i32, same_shape: bool) -> bool {
    prev != 0 && same_shape && request == mesh_stage_stamp(prev) && ack == request
}

pub(crate) struct DecodeReactor {
    resident_stage: bool,
    prepare_stats: Option<Box<PrepareStats>>,
    gates: FlightGates,
    shared: Arc<ReactorShared>,
    worker: Option<std::thread::JoinHandle<()>>,
    release_worker: Option<std::thread::JoinHandle<()>>,
}

impl DecodeReactor {
    /// Start a persistent zero-switch decode DMA reactor for `device`.
    pub(crate) fn start(device: &Device, transport: Arc<ExpertTransport>) -> Result<Self, String> {
        let gates = FlightGates::new(device)?;
        Self::start_with_gates(device, gates, transport)
    }

    fn start_with_gates(
        device: &Device,
        gates: FlightGates,
        transport: Arc<ExpertTransport>,
    ) -> Result<Self, String> {
        let slot_count = transport.decode_source_slot_count().max(1);
        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(slot_count),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                completed_gen_observed: 0,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        let (release_tx, release_rx) =
            std::sync::mpsc::channel::<crate::experts::transport::DecodeDropGarbage>();
        shared.transport.install_decode_drop_sink(release_tx);
        let release_worker = seismic::threads::spawn("decode-dma-release", move || {
            while let Ok(garbage) = release_rx.recv() {
                drop(garbage);
            }
        })
        .map_err(|err| {
            shared.transport.clear_decode_drop_sink();
            format!("failed to spawn decode-dma-release thread: {err}")
        })?;
        let worker_shared = Arc::clone(&shared);
        let worker_gates = gates.clone();
        let worker = match seismic::threads::spawn("decode-dma-reactor", move || {
            seismic_io::waited_on();
            reactor_loop(worker_shared, worker_gates);
        }) {
            Ok(worker) => worker,
            Err(err) => {
                shared.transport.clear_decode_drop_sink();
                let _ = release_worker.join();
                return Err(format!("failed to spawn decode-dma-reactor thread: {err}"));
            }
        };
        {
            // Hold a `Weak<ReactorShared>` so `ExpertTransport::decode_reactor_probe`
            // never forms a strong `ReactorShared <-> ExpertTransport` cycle by
            // construction, even before `DecodeReactor::drop` clears the probe.
            let probe_shared = Arc::downgrade(&shared);
            let probe_completed = gates.completed_gen.clone();
            shared.transport.install_decode_reactor_probe(Arc::new(move || {
                let Some(probe_shared) = probe_shared.upgrade() else {
                    return crate::experts::transport::DecodeReactorProgress {
                        submitted: 0,
                        settled: 0,
                        completed: probe_completed.current().unwrap_or(0),
                        cursor: 0,
                        phase: 0,
                    };
                };
                let submitted = probe_shared.ring.submitted(Ordering::Acquire);
                let settled = probe_shared
                    .state
                    .try_lock()
                    .map(|s| s.settled_gen)
                    .unwrap_or(0);
                let completed = probe_completed.current().unwrap_or(0);
                let cursor = probe_shared.cursor_gen.load(Ordering::Acquire);
                let phase = probe_shared.phase.load(Ordering::Acquire);
                crate::experts::transport::DecodeReactorProgress {
                    submitted,
                    settled,
                    completed,
                    cursor,
                    phase,
                }
            }));
        }
        Ok(Self {
            resident_stage: device.info().backend() == seismic::BackendName::Cuda
                && std::env::var_os("MAGNITUDE_MESH_BATCH").is_some_and(|v| v == "1")
                && std::env::var_os("MAGNITUDE_MESH_RESIDENT_STAGE").is_some_and(|v| v == "1"),
            prepare_stats: PrepareStats::for_device(device),
            gates,
            shared,
            worker: Some(worker),
            release_worker: Some(release_worker),
        })
    }

    /// Attach the owning [`ExpertBank`] weak reference once `Arc::new(bank)`
    /// is constructed in `ExpertBank::open`.
    pub(crate) fn attach_bank(&self, bank: Weak<ExpertBank>) {
        let _ = self.shared.bank.set(bank);
    }

    /// Lock-free preparation of one unified streamed decode flight:
    /// - Validates `stage_base` before allocating a generation.
    /// - Allocates monotonic generation `g_L` and ring slot via [`FlightSlotRing`],
    ///   guarded by an RAII rollback guard so any early failure cancels `g_L`
    ///   without leaving a generation hole or clobbering a live slot.
    /// - Waits lock-free until `completed_gen` proves (`Ok(true)`) the slot's
    ///   previous final reader has finished (`FlightSlotRing::slot_reusable`),
    ///   propagating any timeline query error without reusing the slot.
    /// - Performs all fallible slot/view lookups before publishing `slot`
    ///   or writing `ready_words`.
    /// - Caller commits via `commit_flight(g_L)` after GPU submission succeeds,
    ///   or `cancel_flight(g_L)` on refusal.
    pub(crate) fn prepare_flight(
        &self,
        group: usize,
        layer: usize,
        sequence: u64,
        rows: u64,
        mask_hits_back: bool,
        direct_tier: bool,
        layer_resolved: bool,
    ) -> Result<UnifiedDecodeFlight, String> {
        let sample = self.prepare_stats.as_deref()
            .filter(|_| PrepareStats::sample(rows, sequence))
            .map(|stats| (stats, Instant::now()));
        let mut gate_wait = Duration::ZERO;
        let mut slot_wait = Duration::ZERO;
        let stage_base = self.shared.transport.stage_base(group)?;
        if self.shared.closed.load(Ordering::Acquire) {
            return Err("decode reactor closed after terminal fault".to_string());
        }
        // On device-addressable backends (CUDA, `land_gate_dev_addr != 0`),
        // never queue a new layer graph while the previous submitted layer may
        // still have a host-gated `WAIT_VALUE_32` parked on `dma.transfer` on
        // `compute_stream` (`prev_needs_pace == true`, i.e. `!direct_tier` CE
        // DMA or `!layer_resolved` where file misses can occur). When the prior
        // flight is guaranteed self-gated (`direct_tier && layer_resolved` ->
        // `!prev_needs_pace`), it never invokes `dma.transfer` and cannot
        // Hyper-Q deadlock, so layers pipeline freely into the CUDA pushbuffer
        // without per-layer CPU-GPU synchronization stalls.
        // Always test the preceding flight's own committed policy below.
        // Only decide *this* flight's policy after safe ring-slot reuse.
        if self.gates.land_gate_dev_addr != 0 {
            let (prev_submitted, prev_mask_hits, prev_needs_pace) =
                self.shared.ring.submitted_with_flags(Ordering::Acquire);
            if prev_submitted > 0 && prev_needs_pace {
                let prev_done = self
                    .gates
                    .completed_gen
                    .reached(prev_submitted)
                    .map_err(|err| {
                        format!(
                            "completed_gen query failed while pacing flight behind gen {prev_submitted}: {err}"
                        )
                    })?;
                if !prev_done {
                    let prev_mode = FlightMode::from_mask_hits_back(prev_mask_hits);
                    let prev_gate = prev_mode.final_gate(&self.gates);
                    let started = Instant::now();
                    let mut blocked = false;
                    let spin_budget = self.shared.spin_budget();
                    let mut yields = 0u32;
                    let mut warned = false;
                    loop {
                        match prev_gate.signalled(prev_submitted) {
                            Ok(true) => break,
                            Ok(false) => blocked = true,
                            Err(err) => {
                                return Err(format!(
                                    "final gate query failed while pacing flight behind gen {prev_submitted}: {err}"
                                ));
                            }
                        }
                        if self.shared.closed.load(Ordering::Acquire) {
                            return Err(
                                "decode reactor closed while waiting for prior flight gate"
                                    .to_string(),
                            );
                        }
                        if self.shared.transport.is_ended() {
                            return Err(
                                "serving ended while waiting for prior flight gate".to_string(),
                            );
                        }
                        let elapsed = started.elapsed();
                        if elapsed < spin_budget {
                            std::hint::spin_loop();
                        } else {
                            if !warned && elapsed >= Duration::from_secs(5) {
                                warned = true;
                                tracing::warn!(
                                    prev_submitted,
                                    completed = self.gates.completed_gen.current().unwrap_or(0),
                                    reactor_phase = self.shared.phase.load(Ordering::Acquire),
                                    reactor_cursor =
                                        self.shared.cursor_gen.load(Ordering::Acquire),
                                    elapsed_s = elapsed.as_secs_f64(),
                                    "DecodeReactor::prepare_flight stalled >5s waiting for prior flight final gate"
                                );
                            }
                            if yields < 64 {
                                yields += 1;
                                std::thread::yield_now();
                            } else {
                                let guard =
                                    self.shared.state.lock().expect("decode reactor state");
                                if !self.shared.closed.load(Ordering::Acquire)
                                    && !self.shared.transport.is_ended()
                                {
                                    let _ = self
                                        .shared
                                        .cv
                                        .wait_timeout(guard, self.shared.poll_quantum())
                                        .expect("decode reactor state");
                                }
                            }
                        }
                    }
                    if blocked && sample.is_some() {
                        gate_wait = started.elapsed();
                    }
                }
            }
        }
        let mode = FlightMode::from_mask_hits_back(mask_hits_back);

        let (gen, slot) = self.shared.ring.allocate_generation();

        struct CancelOnDrop<'a> {
            reactor: &'a DecodeReactor,
            gen: u64,
            armed: bool,
        }
        impl Drop for CancelOnDrop<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.reactor.cancel_flight(self.gen);
                }
            }
        }
        let mut cancel_guard = CancelOnDrop {
            reactor: self,
            gen,
            armed: true,
        };

        // Wait lock-free until the GPU's top-level `WRITE_VALUE_32(completed_gen)`
        // proves the previous flight using `slot` has finished `DecodeBack`.
        // A failed timeline query propagates immediately without reusing `slot`.
        let prev_gen = self.shared.ring.prev_gen_in_slot(slot);
        if prev_gen > 0 {
            let started = Instant::now();
            let mut blocked = false;
            let spin_budget = self.shared.spin_budget();
            let mut yields = 0u32;
            let mut warned = false;
            loop {
                match self.shared.ring.slot_reusable(slot, &self.gates.completed_gen) {
                    Ok(true) => break,
                    Ok(false) => blocked = true,
                    Err(err) => return Err(err),
                }
                if self.shared.closed.load(Ordering::Acquire) {
                    return Err("decode reactor closed while waiting for decode ring slot reuse".to_string());
                }
                if self.shared.transport.is_ended() {
                    return Err("serving ended while waiting for decode ring slot reuse".to_string());
                }
                let elapsed = started.elapsed();
                if elapsed < spin_budget {
                    std::hint::spin_loop();
                } else {
                    if !warned && elapsed >= Duration::from_secs(5) {
                        warned = true;
                        let ready_words = self.shared.transport.decode_ready_slot_words(slot).ok();
                        let ready_gen = ready_words.map(|w| w.load_u64(READY_RING_READY_GEN as usize));
                        let flags = ready_words.map(|w| w.load(READY_RING_FLAGS as usize));
                        let slot_layer = ready_words.map(|w| w.load(READY_RING_LAYER as usize));
                        let slot_rows = ready_words.map(|w| w.load(READY_RING_ROWS as usize));
                        let slot_stage_base = ready_words.map(|w| w.load(READY_RING_STAGE_BASE as usize));
                        let gate_signalled = self.gates.land_gate.signalled(prev_gen).ok();
                        let (settled, err) = {
                            let st = self.shared.state.lock().expect("decode reactor state");
                            (
                                st.settled_gen,
                                st.errors.first_key_value().map(|(&g, e)| (g, e.clone())),
                            )
                        };
                        tracing::warn!(
                            slot,
                            prev_gen,
                            current = self.gates.completed_gen.current().unwrap_or(0),
                            gate_signalled = ?gate_signalled,
                            ready_gen = ?ready_gen,
                            flags = ?flags,
                            slot_layer = ?slot_layer,
                            slot_rows = ?slot_rows,
                            slot_stage_base = ?slot_stage_base,
                            settled,
                            reactor_phase = self.shared.phase.load(Ordering::Acquire),
                            reactor_cursor = self.shared.cursor_gen.load(Ordering::Acquire),
                            reactor_err = ?err,
                            elapsed_s = elapsed.as_secs_f64(),
                            "DecodeReactor::prepare_flight stalled >5s waiting for slot reuse"
                        );
                    }
                    if yields < 64 {
                        yields += 1;
                        std::thread::yield_now();
                    } else {
                        let guard = self.shared.state.lock().expect("decode reactor state");
                        if !self.shared.closed.load(Ordering::Acquire)
                            && !self.shared.transport.is_ended()
                        {
                            let _ = self
                                .shared
                                .cv
                                .wait_timeout(guard, self.shared.poll_quantum())
                                .expect("decode reactor state");
                        }
                    }
                }
            }
            if blocked && sample.is_some() {
                slot_wait = started.elapsed();
            }
        }

        // Complete all fallible lookups BEFORE publishing `slot` or writing
        // `ready_words`. Any early `?` above or here drops `cancel_guard`,
        // which cancels `gen` cleanly without mutating the slot.
        let ready_words = self.shared.transport.decode_ready_slot_words(slot)?;
        let (front_sources, front_sources_host, back_sources, file_sources, ready_slot) =
            self.shared.transport.decode_slot_views(layer, slot, rows)?;
        self.shared
            .transport
            .mark_unified_decode_sequence(layer, sequence)?;

        let mesh_stage = mesh_stage_capable(
            self.resident_stage, rows, direct_tier, layer_resolved,
            self.gates.land_gate_dev_addr, mask_hits_back, mode.file_gate_dev_addr(&self.gates),
        );
        // No pacing exemption on unresolved layers. In the additional
        // resolved variant, the same GPU classification either SM-stages
        // the entire unique set or leaves it mapped. Neither result queues
        // a DMA. Require a successful device handshake of matching shape on
        // this very slot before submitting the NEXT layer without a CPU wait.
        let confirmed = mesh_stage && prev_gen > 0 && mesh_stage_confirmed(
            prev_gen,
            ready_words.load(READY_RING_MESH_STAGE as usize),
            ready_words.load(READY_RING_MESH_ACK as usize),
            ready_words.load(READY_RING_ROWS as usize) == rows as i32
                && ready_words.load(READY_RING_MASK_HITS as usize) == mode.mask_hits_word(),
        );
        let needs_pace = !layer_resolved || (!direct_tier && !confirmed);
        self.shared.ring.publish_slot(slot, gen, direct_tier, mask_hits_back, needs_pace);
        ready_words.store(READY_RING_MESH_ACK as usize, 0);
        ready_words.store(READY_RING_MESH_STAGE as usize, if mesh_stage { mesh_stage_stamp(gen) } else { 0 });
        if rows > 1 && crate::experts::mesh_expert_group_enabled() {
            let totals = crate::experts::mesh_expert_totals();
            let prepared = if direct_tier { &totals.direct_prepared } else { &totals.staged_prepared };
            prepared.fetch_add(1, Ordering::Relaxed);
        }
        ready_words.store_u64(READY_RING_READY_GEN as usize, 0);
        ready_words.store_u64(READY_RING_GEN as usize, gen);
        ready_words.store(READY_RING_LAYER as usize, layer as i32);
        ready_words.store(READY_RING_ROWS as usize, rows as i32);
        ready_words.store_u64(READY_RING_SEQUENCE as usize, sequence);
        ready_words.store(READY_RING_FLAGS as usize, 0);
        ready_words.store(READY_RING_STAGE_COUNT as usize, 0);
        ready_words.store(READY_RING_SLOT as usize, slot as i32);
        ready_words.store_u64(READY_RING_GATE_ADDR as usize, self.gates.land_gate_dev_addr);
        ready_words.store_u64(
            READY_RING_FILE_GATE_ADDR as usize,
            mode.file_gate_dev_addr(&self.gates),
        );
        ready_words.store(READY_RING_STAGE_BASE as usize, stage_base as i32);
        ready_words.store(READY_RING_MASK_HITS as usize, mode.mask_hits_word());
        std::sync::atomic::fence(Ordering::Release);
        if let Some((stats, started)) = sample {
            if mesh_stage && layer.is_multiple_of(24) && sequence.is_multiple_of(64) {
                tracing::info!(device = %stats.device, sequence, layer, rows, confirmed, mask_hits_back, needs_pace,
                    "mesh-resident-stage");
            }
            stats.record(sequence, direct_tier, layer_resolved, started.elapsed(), gate_wait, slot_wait);
        }

        // From here to return is infallible; caller assumes ownership of `gen`
        // via `UnifiedDecodeFlight` (`commit_flight` / `cancel_flight`).
        cancel_guard.armed = false;

        Ok(UnifiedDecodeFlight {
            front_sources,
            front_sources_host,
            back_sources,
            file_sources,
            ready_slot,
            front_done: self.gates.front_done.clone(),
            land_gate: self.gates.land_gate.clone(),
            host_done: self.gates.host_done.clone(),
            file_gate: self.gates.file_gate.clone(),
            completed_gen: self.gates.completed_gen.clone(),
            gen,
        })
    }

    /// Commit a reserved flight after its GPU submission succeeded: publishes
    /// `submitted_gen` (`SeqCst`) and wakes `reactor_loop` only if it is parked
    /// (`phase == 1`), giving zero lost wakeups and zero mutex contention while
    /// the reactor is active. If the reactor has already closed on a terminal
    /// fault, immediately unblocks `land_gate` and `file_gate` through `gen` so
    /// the already-submitted GPU wave cannot park behind a dead worker.
    pub(crate) fn commit_flight(&self, gen: u64) {
        self.shared.ring.commit(gen);
        if self.shared.closed.load(Ordering::SeqCst) {
            self.gates.signal_error_unblock(gen);
            return;
        }
        if self.shared.phase.load(Ordering::SeqCst) == 1 {
            let _guard = self.shared.state.lock().expect("decode reactor state");
            self.shared.cv.notify_all();
        }
    }

    /// Cancel a reserved flight that was never submitted to the GPU (bind,
    /// attach, park registration, or flush failed), releasing its slot
    /// reservation iff `gen` is still its owner and recording `gen` so later
    /// commits skip it cleanly.
    pub(crate) fn cancel_flight(&self, gen: u64) {
        if gen == 0 {
            return;
        }
        let slot = ((gen - 1) as usize) % self.shared.ring.slot_count();
        if let Ok(ready_words) = self.shared.transport.decode_ready_slot_words(slot) {
            if ready_words.load_u64(READY_RING_GEN as usize) == gen {
                let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
                let sequence = ready_words.load_u64(READY_RING_SEQUENCE as usize);
                self.shared
                    .transport
                    .clear_unified_decode_sequence(layer, sequence);
            }
        }
        let _ = self.shared.ring.release_cancelled_slot(gen);
        let mut state = self.shared.state.lock().expect("decode reactor state");
        state.cancelled_gens.insert(gen);
        self.shared.cv.notify_all();
    }

    /// Record a terminal submission fault through `max_gen` and immediately
    /// raise both `land_gate` and `file_gate` so any GPU prefix that reached
    /// `WAIT_VALUE_32` cannot hang while trailing unissued flights never block
    /// `drain()`.
    pub(crate) fn fail_flights(&self, max_gen: u64, err: &str) {
        let mut state = self.shared.state.lock().expect("decode reactor state");
        close_and_unblock_locked(
            &self.shared,
            &self.gates,
            &mut state,
            max_gen,
            max_gen,
            Some(err.to_string()),
        );
    }

    /// Wait until all unified decode flights through `target_gen` have settled
    /// in the reactor AND every pending landing with `gen <= target_gen` has
    /// proven GPU completion (`completed_gen >= gen`) before retiring it,
    /// returning any reactor error for `gen <= target_gen`.
    pub(crate) fn drain_through(&self, target_gen: u64) -> Result<(), String> {
        self.drain_through_with_retire(target_gen, |shared, retired| {
            retire_landings(shared, retired, false);
        })
    }

    fn drain_through_with_retire(
        &self,
        target_gen: u64,
        retire: impl FnOnce(&ReactorShared, Vec<DecodeLanding>),
    ) -> Result<(), String> {
        let (to_retire, retire_guard, err) = {
            let mut state = self.shared.state.lock().expect("decode reactor state");
            let started = Instant::now();
            let mut warned = false;
            while state.settled_gen < target_gen && !self.shared.closed.load(Ordering::Acquire) {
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
                    {
                        warned = true;
                        tracing::warn!(
                            target_gen,
                            settled_gen = state.settled_gen,
                            completed = self.gates.completed_gen.current().unwrap_or(0),
                            elapsed_s = started.elapsed().as_secs_f64(),
                            "DecodeReactor::drain_through stalled >5s"
                        );
                    }
                } else {
                    state = self.shared.cv.wait(state).expect("decode reactor state");
                }
            }

            // Before retiring any pending landing with `gen <= target_gen`, require
            // hardware evidence (`completed_gen >= gen`) that the GPU's final
            // `DecodeBack` reader has finished reading those VRAM slots.
            while state.has_uncompleted_landing_through(target_gen)
                && !self.shared.closed.load(Ordering::Acquire)
            {
                let submitted_now = self.shared.ring.submitted(Ordering::Acquire).max(target_gen);
                match self.gates.completed_gen.current() {
                    Ok(raw) => {
                        state.observe_completed(raw, submitted_now);
                        if !state.has_uncompleted_landing_through(target_gen) {
                            break;
                        }
                    }
                    Err(err) => {
                        let msg = format!(
                            "completed_gen timeline query failed while draining through gen {target_gen}: {err}"
                        );
                        close_and_unblock_locked(
                            &self.shared,
                            &self.gates,
                            &mut state,
                            target_gen,
                            submitted_now,
                            Some(msg),
                        );
                        break;
                    }
                }
                if self.shared.transport.is_ended() {
                    let msg = format!(
                        "serving ended before completed_gen proved final GPU use through gen {target_gen}"
                    );
                    close_and_unblock_locked(
                        &self.shared,
                        &self.gates,
                        &mut state,
                        target_gen,
                        submitted_now,
                        Some(msg),
                    );
                    break;
                }
                if !warned && started.elapsed() >= Duration::from_secs(5) {
                    warned = true;
                    tracing::warn!(
                        target_gen,
                        settled_gen = state.settled_gen,
                        completed = state.completed_gen_observed,
                        elapsed_s = started.elapsed().as_secs_f64(),
                        "DecodeReactor::drain_through waiting >5s for GPU completed_gen"
                    );
                }
                let (guard, _) = self
                    .shared
                    .cv
                    .wait_timeout(state, self.shared.poll_quantum())
                    .expect("decode reactor state");
                state = guard;
            }

            // Wait until any in-flight host retirement with `gen <= target_gen`
            // (from `reactor_loop`, another `drain_through`, or a follow-on
            // landing harvest) completes outside the lock before returning.
            while state.has_retiring_through(target_gen) {
                state = self.shared.cv.wait(state).expect("decode reactor state");
            }

            let unfinished =
                state.settled_gen < target_gen || state.has_uncompleted_landing_through(target_gen);
            let per_gen_err = {
                let later = state.errors.split_off(&(target_gen.saturating_add(1)));
                let matching = std::mem::replace(&mut state.errors, later);
                matching.into_values().next()
            };
            // Persistent terminal fault is NEVER consumed: every concurrent or
            // subsequent drainer of an affected or unfinished generation gets Err.
            let terminal_err = state.terminal_error.as_ref().and_then(|(fault_gen, msg)| {
                (*fault_gen <= target_gen || unfinished).then(|| msg.clone())
            });
            let err = per_gen_err.or(terminal_err).or_else(|| {
                unfinished.then(|| {
                    format!(
                        "decode reactor closed before completing gen {target_gen} (settled={}, completed={})",
                        state.settled_gen, state.completed_gen_observed
                    )
                })
            });
            // Atomically pop remaining proven-complete landings through
            // `target_gen` and register them in `retiring_generations` before
            // dropping `state`, so concurrent `drain_through(<= target_gen)`
            // callers wait until `retire_guard` drops.
            let mut to_retire = self
                .shared
                .take_completed_landings_locked(&mut state, target_gen);
            let landings = to_retire.take_landings();
            (landings, to_retire, err)
        };

        if !to_retire.is_empty() {
            retire(&self.shared, to_retire);
        }
        drop(retire_guard);
        match err {
            Some(msg) => Err(msg),
            None => Ok(()),
        }
    }

    /// Highest flight generation reserved/issued by this reactor (`0` before
    /// the first flight), including all-hit flights and cancelled generations.
    pub(crate) fn last_issued_gen(&self) -> u64 {
        self.shared.ring.next_gen_peek().saturating_sub(1)
    }

    /// Highest flight generation settled on this reactor (`0` before the first
    /// settled flight).
    pub(crate) fn settled_gen(&self) -> u64 {
        self.shared
            .state
            .lock()
            .expect("decode reactor state")
            .settled_gen
    }

    /// Wait until all submitted unified decode flights have settled, retire
    /// all completed pending landings, and return any reactor error.
    pub(crate) fn drain(&self) -> Result<(), String> {
        let target = self.shared.ring.submitted(Ordering::Acquire);
        if target == 0 {
            return Ok(());
        }
        self.drain_through(target)
    }
}

impl Drop for DecodeReactor {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().expect("decode reactor state");
            close_and_unblock_locked(&self.shared, &self.gates, &mut state, 0, 0, None);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let (proven_complete, _proven_retiring, unproven) = {
            let mut state = self.shared.state.lock().expect("decode reactor state");
            let submitted = self.shared.ring.submitted(Ordering::Acquire);
            if let Ok(raw) = self.gates.completed_gen.current() {
                state.observe_completed(raw, submitted);
            }
            let mut proven = self
                .shared
                .take_completed_landings_locked(&mut state, u64::MAX);
            // Any remaining landings have `gen > completed_gen_observed` (their
            // GPU reader was not proven finished, e.g. after a failed completion
            // query or aborted shutdown). Explicitly quarantine them with their
            // syncs (preserving `BackSubmitted` joined reader pins in Registry)
            // and NEVER return their VRAM slots to `Residency::Free`.
            let unproven: Vec<DecodeLanding> = state
                .pending_landings
                .drain(..)
                .map(|(_, landing)| landing)
                .collect();
            if !unproven.is_empty() {
                tracing::warn!(
                    quarantined = unproven.len(),
                    completed = state.completed_gen_observed,
                    "DecodeReactor::drop quarantining unproven pending landings until device teardown"
                );
            }
            let proven_complete = proven.take_landings();
            (proven_complete, proven, unproven)
        };
        for landing in unproven {
            landing.quarantine("decode reactor dropped before GPU completed_gen");
        }
        retire_landings(&self.shared, proven_complete, false);
        self.shared.transport.clear_decode_reactor_probe();
        self.shared.transport.clear_decode_drop_sink();
        if let Some(release_worker) = self.release_worker.take() {
            let _ = release_worker.join();
        }
    }
}

/// Single owner for closing the reactor and unblocking any GPU waves waiting on
/// `land_gate` or `file_gate`. Paired with `commit_flight`'s `SeqCst` order
/// (`ring.commit(gen)` -> `closed.load(SeqCst)` vs `closed.store(true, SeqCst)`
/// -> `ring.submitted(SeqCst)`), neither already-submitted nor late-committing
/// GPU waves can park behind a dead worker.
fn close_and_unblock_locked(
    shared: &ReactorShared,
    gates: &FlightGates,
    state: &mut ReactorState,
    fault_gen: u64,
    submitted: u64,
    err: Option<String>,
) {
    if let Some(msg) = err {
        state.terminal_error.get_or_insert((fault_gen, msg.clone()));
        state.errors.entry(fault_gen).or_insert(msg);
    }
    shared.closed.store(true, Ordering::SeqCst);
    shared.transport.revoke_all_unified_decode_sequences();
    shared.cv.notify_all();
    let release_to = submitted
        .max(shared.ring.submitted(Ordering::SeqCst))
        .max(fault_gen);
    if release_to > 0 {
        gates.signal_error_unblock(release_to);
    }
}

fn record_terminal_progress_fault(
    shared: &ReactorShared,
    gates: &FlightGates,
    cursor: u64,
    submitted: u64,
    err: String,
) {
    let mut state = shared.state.lock().expect("decode reactor state");
    close_and_unblock_locked(shared, gates, &mut state, cursor, submitted, Some(err));
}

fn retire_landings(shared: &ReactorShared, retired: Vec<DecodeLanding>, deferred: bool) {
    if retired.is_empty() {
        return;
    }
    if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
        for landing in retired {
            if deferred {
                bank.complete_decode_landing_deferred(landing);
            } else {
                bank.complete_decode_landing(landing);
            }
        }
    } else {
        for landing in retired {
            let _ = landing.release_transport(&shared.transport);
        }
    }
}

fn retire_completed_landings(shared: &ReactorShared, retired: Vec<DecodeLanding>) {
    retire_landings(shared, retired, true);
}

fn query_front_done(gates: &FlightGates, gen: u64) -> Result<bool, String> {
    match &gates.front_done {
        Some(front_done) => front_done
            .reached(gen)
            .map_err(|err| format!("front_done timeline query failed for gen {gen}: {err}")),
        None => Ok(true),
    }
}

fn reactor_loop(shared: Arc<ReactorShared>, gates: FlightGates) {
    reactor_loop_with(
        shared,
        gates,
        |g| {
            g.completed_gen
                .current()
                .map_err(|err| format!("completed_gen timeline query failed: {err}"))
        },
        |g, gen| {
            g.land_gate
                .signalled(gen)
                .map_err(|err| format!("land_gate signalled query failed for gen {gen}: {err}"))
        },
    );
}

fn reactor_loop_with(
    shared: Arc<ReactorShared>,
    gates: FlightGates,
    query_completed: impl FnMut(&FlightGates) -> Result<u64, String>,
    query_land_gate: impl FnMut(&FlightGates, u64) -> Result<bool, String>,
) {
    reactor_loop_with_retire(shared, gates, query_completed, query_land_gate, retire_completed_landings);
}

fn reactor_loop_with_retire(
    shared: Arc<ReactorShared>,
    gates: FlightGates,
    mut query_completed: impl FnMut(&FlightGates) -> Result<u64, String>,
    mut query_land_gate: impl FnMut(&FlightGates, u64) -> Result<bool, String>,
    mut retire: impl FnMut(&ReactorShared, Vec<DecodeLanding>),
) {
    let slot_count = shared.ring.slot_count();
    seismic_io::waited_on();
    let mut cursor: u64 = 1;
    let mut completed_u64: u64 = 0;
    let mut wait_started: Option<Instant> = None;

    // Lock-free per-layer GPU timeline tracking (zero GPU overhead).
    let mut prev_gen: u64 = 0;
    let mut prev_is_reactor: bool = false;
    let mut prev_had_file: bool = false;
    let mut prev_mode: FlightMode = FlightMode::SingleWave;
    let mut prev_sig_at: Option<Instant> = None;
    let mut prev_gate_open_at: Option<Instant> = None;
    let mut prev_completed_at: Option<Instant> = None;
    let mut self_gated_start_at: Option<Instant> = None;
    let mut last_tl_epoch: u64 = 0;

    let add_tl = |idx: usize, delta: u64| {
        if delta > 0 {
            if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
                bank.add_decode_timeline(idx, delta);
            }
        }
    };

    loop {
        if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
            let epoch = bank.decode_timeline_epoch();
            if epoch != last_tl_epoch {
                last_tl_epoch = epoch;
                prev_gen = 0;
                prev_sig_at = None;
                prev_gate_open_at = None;
                prev_completed_at = None;
                self_gated_start_at = None;
            }
        }
        // 1. Check GPU completion cursor (modularly unwrapping 32-bit CUDA
        //    low-word wrap) and retire any completed landings. A timeline query
        //    error is terminal: record it, wake all waiters, and stop.
        let submitted_now = shared.ring.submitted(Ordering::Acquire);
        let raw_completed = match query_completed(&gates) {
            Ok(raw) => raw,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        completed_u64 = unwrap_completed_gen(completed_u64, raw_completed, submitted_now);
        let completed = completed_u64;

        // 0. Sample lock-free transitions for `prev_gen` (final gate open & `completed_gen`).
        if prev_gen > 0 {
            let final_gate = prev_mode.final_gate(&gates);
            if prev_is_reactor
                && prev_gate_open_at.is_none()
                && final_gate.signalled(prev_gen).unwrap_or(false)
            {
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
        if completed > 0 {
            let (retired, _retiring, cursor_advanced) = {
                let mut state = shared.state.lock().expect("decode reactor state");
                state.completed_gen_observed = state.completed_gen_observed.max(completed);
                let mut batch = shared.take_completed_landings_locked(&mut state, completed);
                let retired = batch.take_landings();
                let cursor_advanced = completed >= cursor;
                if cursor_advanced {
                    cursor = completed + 1;
                    state.settled_gen = state.settled_gen.max(completed);
                    state.cancelled_gens.retain(|&g| g > completed);
                }
                if cursor_advanced || !retired.is_empty() {
                    shared.cv.notify_all();
                }
                (retired, batch, cursor_advanced)
            };
            if cursor_advanced {
                if let Some(started) = wait_started.take() {
                    shared.observe_layer_compute(started.elapsed());
                }
            }
            if !retired.is_empty() {
                shared.phase.store(5, Ordering::Release);
                retire(&shared, retired);
            }
        }

        shared.cursor_gen.store(cursor, Ordering::Release);
        let submitted = shared.ring.submitted(Ordering::Acquire);
        if cursor > submitted {
            shared.phase.store(1, Ordering::SeqCst);
            let state = shared.state.lock().expect("decode reactor state");
            if shared.closed.load(Ordering::SeqCst) {
                break;
            }
            if cursor > shared.ring.submitted(Ordering::SeqCst) {
                if state.pending_landings.is_empty() {
                    // Pure event-driven wait when idle with no pending landings:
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
                cursor += 1;
                shared.cv.notify_all();
                wait_started = None;
                continue;
            }
        }

        // 2. Check GPU self-gate fast path first, then poll `ready_ring[slot].ready_gen` (Acquire) for `cursor`.
        shared.phase.store(2, Ordering::Release);
        let self_gated_before = match query_land_gate(&gates, cursor) {
            Ok(signalled) => signalled,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        if self_gated_before {
            // Fast path: `routed_stage_host(cursor)` self-gated on GPU (`flags == 0`).
            if let Some(started) = wait_started.take() {
                shared.observe_layer_compute(started.elapsed());
            }
            let mut state = shared.state.lock().expect("decode reactor state");
            state.settled_gen = state.settled_gen.max(cursor);
            cursor += 1;
            shared.cv.notify_all();
            continue;
        }
        // On boundary-parked backends (Vulkan, `gates.front_done.is_some()`),
        // `routed_stage_host`'s `gl_ScopeDevice` barrier does NOT flush GPU L2
        // to host RAM; only `DecodeFront`'s trailing `SHADER_WRITE -> HOST_READ`
        // barrier + `front_done` timeline signal proves `ready_slot`,
        // `front_sources_host`, and `file` are host-visible (#663).
        let front_ready = match query_front_done(&gates, cursor) {
            Ok(ready) => ready,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        let slot = ((cursor - 1) as usize) % slot_count;
        let ready_words = match shared.transport.decode_ready_slot_words(slot) {
            Ok(w) => w,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        let ready_gen = if front_ready {
            let gen = ready_words.load_u64(READY_RING_READY_GEN as usize);
            std::sync::atomic::fence(Ordering::Acquire);
            gen
        } else {
            0
        };

        if front_ready && ready_gen == cursor {
            if let Some(started) = wait_started.take() {
                shared.observe_layer_compute(started.elapsed());
            }
            let wait_start = Instant::now();
            let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
            let rows = ready_words.load(READY_RING_ROWS as usize) as u64;
            let sequence = ready_words.load_u64(READY_RING_SEQUENCE as usize);
            let mask_hits_back = ready_words.load(READY_RING_MASK_HITS as usize) != 0;
            let mode = FlightMode::from_mask_hits_back(mask_hits_back);
            let flags = ready_words.load(READY_RING_FLAGS as usize);
            let direct_tier = shared.ring.slot_direct_tier(slot);
            let stage_count = ready_words.load(READY_RING_STAGE_COUNT as usize);
            let needs_dma_or_file = (flags
                & ((READY_FLAG_FILE_PENDING | READY_FLAG_CE_DMA) as i32))
                != 0;
            if needs_dma_or_file && shared.ring.unpaced_stage(slot, cursor) {
                // Fail closed if the resident-map or kernel contract was
                // violated. A later compute graph might already be queued.
                // Never enqueue a DMA behind an unpaced WAIT_VALUE_32.
                record_terminal_progress_fault(
                    &shared, &gates, cursor, submitted_now,
                    format!("mesh-resident-stage unexpected DMA/file work: layer={layer}, gen={cursor}, flags={flags}"),
                );
                break;
            }
            if !needs_dma_or_file {
                let staged_n = validate_sm_stage_count(stage_count, direct_tier, layer);
                // Fast path when `routed_stage_host` already classified all
                // GPU-executed misses as VRAM hits, direct-tier zero-copy
                // reads, or SM-staged: wake the CPU site noticer if inline
                // CPU-sited experts were emitted, expose the completed
                // `DecodeFront` boundary on boundary-parked backends (Vulkan,
                // `land_gate_dev_addr == 0`) BEFORE releasing `land_gate` so
                // `Prefetch::read_rings` observes `decode_front_visible`
                // strictly before any subsequent layer can enter, then open
                // this mode's gate(s) with zero DMA — propagating any gate
                // signal error as a terminal flight error.
                let cpu_sited = (flags & (READY_FLAG_CPU_SITED as i32)) != 0;
                if cpu_sited || gates.land_gate_dev_addr == 0 {
                    if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
                        if cpu_sited {
                            bank.wake_site_noticer();
                        }
                        if gates.land_gate_dev_addr == 0 {
                            bank.mark_decode_front_visible_if_kept(layer, sequence);
                        }
                    }
                }
                if let Err(err) = mode.signal_zero_dma(&gates, cursor) {
                    shared
                        .transport
                        .clear_unified_decode_sequence(layer, sequence);
                    gates.signal_error_unblock(cursor);
                    let mut state = shared.state.lock().expect("decode reactor state");
                    state.errors.entry(cursor).or_insert(err);
                    state.settled_gen = state.settled_gen.max(cursor);
                    cursor += 1;
                    shared.cv.notify_all();
                    continue;
                }
                let now = Instant::now();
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
                prev_mode = mode;
                prev_sig_at = None;
                prev_gate_open_at = Some(now);
                prev_completed_at = None;
                let mut state = shared.state.lock().expect("decode reactor state");
                state.settled_gen = state.settled_gen.max(cursor);
                cursor += 1;
                shared.cv.notify_all();
                continue;
            }
            assert_eq!(
                stage_count, 0,
                "HOST_WORK flight (flags={flags:#x}) published non-zero SM stage_count ({stage_count}) on layer {layer}"
            );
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

            // Harvest any completed prior landings to fold into this layer's residency lock.
            match query_completed(&gates) {
                Ok(raw_completed) => {
                    let submitted_now = shared.ring.submitted(Ordering::Acquire);
                    completed_u64 = unwrap_completed_gen(completed_u64, raw_completed, submitted_now);
                }
                Err(err) => {
                    record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                    break;
                }
            }
            let done_now = completed_u64;
            let host_sig_at = std::cell::Cell::new(None::<Instant>);
            let sig_done_at = std::cell::Cell::new(None::<Instant>);
            let outcome: Result<DecodeLanding, String> = (|| {
                let bank = shared
                    .bank
                    .get()
                    .and_then(Weak::upgrade)
                    .ok_or_else(|| "decode reactor bank dropped while flight active".to_string())?;
                let prev_landings = {
                    let mut state = shared.state.lock().expect("decode reactor state");
                    state.completed_gen_observed = state.completed_gen_observed.max(done_now);
                    shared.take_completed_landings_locked(&mut state, done_now)
                };
                shared.phase.store(3, Ordering::Release);
                let landing = bank.land_decode_misses_unified(
                    layer,
                    sequence,
                    rows,
                    prev_landings,
                    mask_hits_back,
                    direct_tier,
                    slot,
                    |has_own_dma, joined_syncs| {
                        shared.phase.store(4, Ordering::Release);
                        let res = bank.transport().signal_decode_gate(
                            &gates.land_gate,
                            cursor,
                            has_own_dma,
                            joined_syncs,
                        );
                        let now = Instant::now();
                        host_sig_at.set(Some(now));
                        if mode.completes_host_wait_on_wave1() {
                            sig_done_at.set(Some(now));
                            bank.record_dma_host_wait(wait_start.elapsed());
                        }
                        res
                    },
                    || {
                        mode.wait_wave1_release(&gates, cursor, shared.spin_budget(), || {
                            shared.closed.load(Ordering::Acquire) || shared.transport.is_ended()
                        })
                    },
                    |has_own_dma, joined_syncs| {
                        shared.phase.store(4, Ordering::Release);
                        let res = bank.transport().signal_decode_gate(
                            &gates.file_gate,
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
                Ok(landing)
            })();

            let mut state = shared.state.lock().expect("decode reactor state");
            match outcome {
                Ok(landing) => {
                    if rows > 1 && crate::experts::mesh_expert_group_enabled() {
                        let totals = crate::experts::mesh_expert_totals();
                        let elapsed = wait_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                        totals.reactor_landings.fetch_add(1, Ordering::Relaxed);
                        totals.dma_fresh.fetch_add(landing.census.dma_landed, Ordering::Relaxed);
                        totals.joined.fetch_add(landing.census.dma_joined, Ordering::Relaxed);
                        totals.overflow.fetch_add(landing.census.dma_overflow, Ordering::Relaxed);
                        totals.host_ns.fetch_add(elapsed, Ordering::Relaxed);
                    }
                    state.pending_landings.push_back((cursor, landing));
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
                    gates.signal_error_unblock(cursor);
                    state.errors.entry(cursor).or_insert(err);
                }
            }
            state.settled_gen = state.settled_gen.max(cursor);
            prev_gen = cursor;
            prev_is_reactor = true;
            prev_had_file = had_file;
            prev_mode = mode;
            prev_sig_at = sig_done_at.get().or_else(|| Some(Instant::now()));
            prev_gate_open_at = None;
            prev_completed_at = None;
            cursor += 1;
            shared.cv.notify_all();
        } else {
            let self_gated_after = match query_land_gate(&gates, cursor) {
                Ok(signalled) => signalled,
                Err(err) => {
                    record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                    break;
                }
            };
            if self_gated_after {
                // Fast path: `routed_stage_host(cursor)` self-gated on GPU (`flags == 0`).
                if let Some(started) = wait_started.take() {
                    shared.observe_layer_compute(started.elapsed());
                }
                let now = Instant::now();
                let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
                let mode = FlightMode::from_mask_hits_back(
                    ready_words.load(READY_RING_MASK_HITS as usize) != 0,
                );
                // `s_flags == 0` skips mirroring `front_sources` to
                // `front_sources_host`, so never read stale host-mirror words here.
                add_tl(8, 1);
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
                prev_mode = mode;
                prev_sig_at = None;
                prev_gate_open_at = Some(now);
                prev_completed_at = None;
                let mut state = shared.state.lock().expect("decode reactor state");
                state.settled_gen = state.settled_gen.max(cursor);
                cursor += 1;
                shared.cv.notify_all();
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

/// Validate `READY_RING_STAGE_COUNT` published by `routed_stage_host` on a
/// zero-DMA flight:
/// - Under `direct_tier`, host-RAM misses are read zero-copy directly from
///   mapped `tier_*`, so `stage_count` must be `0`.
/// - Under SM staging (`!direct_tier`), `stage_count` must lie within
///   `0..=DECODE_STAGE_SLOTS_MAX`.
fn validate_sm_stage_count(stage_count: i32, direct_tier: bool, layer: usize) -> u64 {
    const CAP: i32 = magnitude_cost_model::DECODE_STAGE_SLOTS_MAX as i32;
    assert!(
        !direct_tier || stage_count == 0,
        "direct-tier flight published non-zero SM stage_count ({stage_count}) on layer {layer}"
    );
    assert!(
        (0..=CAP).contains(&stage_count),
        "SM host-RAM stage_count ({stage_count}) out of bounds 0..={CAP} on layer {layer}"
    );
    stage_count as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r10_resident_requires_complete_map_staged_cuda_and_all_gates() {
        for n in 0..=17 {
            for bits in 0..64 {
                let flag = |k: u32| (bits & (1_i32 << k)) != 0;
                let got = mesh_stage_capable(flag(0), n, flag(1), flag(2),
                    flag(3) as u64, flag(4), flag(5) as u64);
                assert_eq!(got, (2..=16).contains(&n) && bits & 15 == 13 && bits & 48 != 16);
            }
        }
    }

    #[test]
    fn mesh_r10_resident_guard_tracks_owner_and_excludes_direct_or_paced() {
        let ring = FlightSlotRing::new(1);
        assert!(!ring.unpaced_stage(0, 0));
        for generation in 1..=8 {
            let (g, s) = ring.allocate_generation();
            assert_eq!(g, generation);
            let direct = g % 2 == 1;
            let paced = g % 4 >= 2;
            ring.publish_slot(s, g, direct, g > 4, paced);
            assert_eq!(ring.unpaced_stage(s, g), !direct && !paced);
            assert!(!ring.unpaced_stage(s, g - 1));
            assert!(ring.release_cancelled_slot(g));
            assert!(!ring.unpaced_stage(s, g));
        }
    }

    #[test]
    fn mesh_r10_resident_ack_is_specific_to_previous_completed_slot() {
        for g in [1, 2, 255, 1 << 20, 1 << 32, u64::MAX] {
            let tag = mesh_stage_stamp(g);
            assert_ne!(tag, 0);
            assert!(mesh_stage_confirmed(g, tag, tag, true));
            assert!(!mesh_stage_confirmed(g, tag, 0, true));
            assert!(!mesh_stage_confirmed(g, tag, tag, false));
            assert!(!mesh_stage_confirmed(g, tag, mesh_stage_stamp(g-1), true));
            assert!(!mesh_stage_confirmed(g, 0, tag, true));
            assert!(!mesh_stage_confirmed(0, tag, tag, true));
        }
    }

    #[test]
    fn mesh_prepare_stats_separate_policy_states_and_waits() {
        let stats = PrepareStats { device: "test".to_owned(), times: Default::default() };
        assert!(!PrepareStats::sample(1, 8));
        assert!(!PrepareStats::sample(16, 7));
        assert!(PrepareStats::sample(16, 8));
        let us = Duration::from_micros;
        stats.record(8, true, false, us(18), us(11), us(2));
        stats.record(8, true, false, us(6), us(0), us(0));
        stats.record(8, false, true, us(9), us(0), us(8));
        let unresolved = stats.bucket(true, false);
        assert_eq!(unresolved.calls.load(Ordering::Relaxed), 2);
        assert_eq!(unresolved.waited.load(Ordering::Relaxed), 1);
        assert_eq!(unresolved.total_ns.load(Ordering::Relaxed), 24_000);
        assert_eq!(unresolved.gate_ns.load(Ordering::Relaxed), 11_000);
        assert_eq!(unresolved.slot_ns.load(Ordering::Relaxed), 2_000);
        assert_eq!(stats.bucket(false, true).slot_ns.load(Ordering::Relaxed), 8_000);
        assert_eq!(stats.bucket(true, true).calls.load(Ordering::Relaxed), 0);
        assert_eq!(stats.bucket(false, false).calls.load(Ordering::Relaxed), 0);
    }

    fn test_reactor(
        name: &str,
        slot_count: usize,
        spawn: bool,
    ) -> (DecodeReactor, FlightGates) {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(slot_count),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                completed_gen_observed: 0,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        let worker = if spawn {
            let worker_shared = Arc::clone(&shared);
            let worker_gates = gates.clone();
            Some(
                seismic::threads::spawn(name, move || {
                    reactor_loop(worker_shared, worker_gates);
                })
                .unwrap(),
            )
        } else {
            None
        };
        let reactor = DecodeReactor {
            gates: gates.clone(),
            shared,
            worker,
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        };
        (reactor, gates)
    }

    /// If a reserved unified decode flight is cancelled before GPU submission
    /// commits (e.g. bind/attach/flush refusal), `submitted_gen` is never
    /// published for that generation so `drain()` returns immediately without
    /// hanging, and a subsequent committed flight still settles cleanly.
    #[test]
    fn cancelled_unsubmitted_flight_never_hangs_drain_and_subsequent_commit_settles() {
        let (reactor, gates) = test_reactor(
            "test-decode-reactor",
            crate::experts::transport::decode_source_slots_for(4, 2),
            true,
        );

        // Reserve gen 1, then cancel it (simulating bind/attach/flush failure).
        let (gen1, slot1) = reactor.shared.ring.allocate_generation();
        reactor.shared.ring.publish_slot(slot1, gen1, false, false, true);
        reactor.cancel_flight(gen1);
        assert_eq!(reactor.shared.ring.prev_gen_in_slot(0), 0);
        assert_eq!(reactor.shared.ring.submitted(Ordering::Acquire), 0);
        // Refusal drain must return immediately without hanging.
        reactor.drain().unwrap();

        // Next flight (gen 2) commits and completes on GPU (self-gated via land_gate + completed_gen):
        // reactor must skip cancelled gen 1 and settle gen 2 cleanly.
        let (gen2, _) = reactor.shared.ring.allocate_generation();
        assert_eq!(gen2, 2);
        gates.land_gate.signal(gen2).unwrap();
        gates.completed_gen.reach(gen2).unwrap();
        reactor.commit_flight(gen2);
        reactor.drain_through(gen2).unwrap();
        reactor.drain().unwrap();
    }

    /// Adaptive wait budgets scale directly with measured `t_layer_compute`
    /// and never use hardcoded spin/sleep constants.
    #[test]
    fn adaptive_wait_scales_with_measured_layer_compute() {
        let transport = ExpertTransport::new(None);
        let shared = ReactorShared {
            ring: FlightSlotRing::new(4),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                completed_gen_observed: 0,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        };
        assert_eq!(shared.spin_budget(), Duration::ZERO);
        assert_eq!(shared.poll_quantum(), Duration::from_micros(1));

        // Observe a 400 µs GPU layer compute time.
        shared.observe_layer_compute(Duration::from_micros(400));
        let expected_spin = |us: u64| {
            if cfg!(target_os = "macos") {
                Duration::ZERO
            } else {
                Duration::from_micros(us)
            }
        };
        assert_eq!(shared.spin_budget(), expected_spin(100));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));

        assert_eq!(crate::experts::transport::decode_source_slots_for(2, 2), 4);
        assert_eq!(crate::experts::transport::decode_source_slots_for(4, 2), 8);
        assert_eq!(crate::experts::transport::decode_source_slots_for(48, 2), 48);
        assert_eq!(crate::experts::transport::decode_source_slots_for(96, 9), 64);
        assert_eq!(crate::experts::transport::decode_source_slots_for(0, 0), 1);

        shared.observe_layer_compute(Duration::from_secs(2));
        shared.observe_layer_compute(Duration::from_micros(400));
        assert_eq!(shared.spin_budget(), expected_spin(100));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));

        // Sustained 2 ms inter-layer gaps (e.g. PCIe ce_tail + DecodeBack)
        // must cap spin_budget at 200 µs and poll_quantum at 20 µs.
        shared.observe_layer_compute(Duration::from_millis(2));
        shared.observe_layer_compute(Duration::from_millis(2));
        assert_eq!(shared.spin_budget(), expected_spin(200));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));
    }

    /// Regression for H13 lost-wakeup deadlock: hammering `commit_flight`
    /// across rapid idle-park (`cv.wait`) transitions must never lose a wakeup
    /// or stall `drain_through`.
    #[test]
    fn commit_flight_never_loses_wakeup_across_idle_park_transitions() {
        let (reactor, gates) = test_reactor(
            "test-decode-reactor-wakeup",
            crate::experts::transport::decode_source_slots_for(4, 2),
            true,
        );
        for i in 1..=200u64 {
            let (gen, _) = reactor.shared.ring.allocate_generation();
            assert_eq!(gen, i);
            gates.land_gate.signal(gen).unwrap();
            gates.completed_gen.reach(gen).unwrap();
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
        let (reactor, gates) = test_reactor(
            "test-decode-reactor-early-err",
            crate::experts::transport::decode_source_slots_for(4, 2),
            true,
        );

        // `stage_base(0)` fails before allocating a generation.
        assert!(reactor.prepare_flight(0, 0, 1, 1, false, false, false).is_err());
        assert_eq!(reactor.shared.ring.next_gen_peek(), 1);
        assert_eq!(reactor.shared.ring.prev_gen_in_slot(0), 0);
        assert_eq!(reactor.shared.ring.submitted(Ordering::Acquire), 0);
        reactor.drain().unwrap();

        // Subsequent flight commits and settles cleanly with no missing generation.
        let (gen1, _) = reactor.shared.ring.allocate_generation();
        assert_eq!(gen1, 1);
        gates.land_gate.signal(gen1).unwrap();
        gates.completed_gen.reach(gen1).unwrap();
        reactor.commit_flight(gen1);
        reactor.drain_through(gen1).unwrap();
        reactor.drain().unwrap();
    }

    #[test]
    fn commit_flight_before_submit_error_fails_and_drains_cleanly() {
        let (reactor, gates) = test_reactor(
            "test-decode-reactor-precommit-fail",
            crate::experts::transport::decode_source_slots_for(4, 2),
            true,
        );

        // Pre-submit `commit_flight` followed by `submit()` returning `Err`:
        // `fail_flights(gen)` must close & unblock both gates so
        // `drain_through(gen)` wakes and returns the submission error.
        let (gen1, _) = reactor.shared.ring.allocate_generation();
        assert_eq!(gen1, 1);
        reactor.commit_flight(gen1);
        reactor.fail_flights(gen1, "GPU compute sequence submission failed");
        assert!(gates.land_gate.signalled(gen1).unwrap());
        assert!(gates.file_gate.signalled(gen1).unwrap());
        assert!(reactor.drain_through(gen1).is_err());

        // Pre-submit `commit_flight` when `DirectBatch::end_with` falls back
        // synchronously to `stream.synchronize()` while the reactor serves the
        // flight: reactor stays awake and `drain_through` completes `Ok(())`.
        let (reactor2, gates2) = test_reactor(
            "test-decode-reactor-precommit-sync",
            crate::experts::transport::decode_source_slots_for(4, 2),
            true,
        );
        let (gen2, _) = reactor2.shared.ring.allocate_generation();
        assert_eq!(gen2, 1);
        reactor2.commit_flight(gen2);
        gates2.land_gate.signal(gen2).unwrap();
        gates2.completed_gen.reach(gen2).unwrap();
        reactor2.drain_through(gen2).unwrap();
        reactor2.drain().unwrap();
    }

    /// A terminal error on generation `g` belongs strictly to `g`: draining
    /// an earlier generation `g_prev < g` must succeed without consuming or
    /// losing `g`'s error, and draining through `g` must surface `g`'s error.
    #[test]
    fn reactor_error_belongs_strictly_to_failed_generation() {
        let (reactor, _gates) = test_reactor("test-decode-reactor-err", 4, false);
        reactor.shared.ring.set_test_state(3, 2);
        reactor.shared.cursor_gen.store(3, Ordering::Release);
        {
            let mut st = reactor.shared.state.lock().unwrap();
            st.settled_gen = 2;
            st.errors.insert(2, "gen 2 DMA failure".to_string());
        }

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

    /// Discriminator test: `drain_through(gen)` MUST NOT retire a pending
    /// `DecodeLanding` merely because `settled_gen >= gen`; it must wait until
    /// `completed_gen` proves the GPU's final `DecodeBack` reader has finished.
    #[test]
    fn drain_through_waits_for_completed_gen_before_retiring_pending_landing() {
        let (reactor, gates) = test_reactor("test-decode-reactor-drain-gpu", 4, false);
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(4, 1);
        let landing = transport
            .land_decode_misses_slot(
                0,
                0,
                1,
                1,
                false,
                0,
                None,
                false,
                false,
                false,
                |_g, _tiers, _, _| Vec::new(),
                |_| {},
                || {},
                || {},
                || false,
                |_, _, _, _| {},
                |_, _| Ok(()),
                || Ok(()),
            )
            .expect("empty landing");

        reactor.shared.ring.set_test_state(2, 1);
        {
            let mut st = reactor.shared.state.lock().unwrap();
            st.settled_gen = 1;
            st.pending_landings.push_back((1, landing));
        }

        // Delayed GPU completion: `completed_gen` does not reach 1 for 15ms.
        let completed_flag = Arc::new(AtomicBool::new(false));
        let flag_for_thread = Arc::clone(&completed_flag);
        let gpu_gates = gates.clone();
        let gpu = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            flag_for_thread.store(true, Ordering::Release);
            gpu_gates.completed_gen.reach(1).unwrap();
        });

        reactor.drain_through(1).unwrap();
        assert!(
            completed_flag.load(Ordering::Acquire),
            "drain_through returned and retired landing before GPU completed_gen reached 1"
        );
        {
            let st = reactor.shared.state.lock().unwrap();
            assert!(
                st.pending_landings.is_empty(),
                "landing must be retired once completed_gen >= 1"
            );
            assert_eq!(st.completed_gen_observed, 1);
        }
        gpu.join().unwrap();
    }

    /// Discriminator test (`mg8vrc` #1): when a CUDA all-hit self-gated flight
    /// encounters a persistent `land_gate.signalled` query failure, `reactor_loop`
    /// MUST record a terminal progress fault, mark the reactor closed, wake a
    /// concurrent `drain_through` with that error (never hanging), and reject
    /// subsequent `prepare_flight` calls.
    #[test]
    fn all_hit_land_gate_query_failure_wakes_concurrent_drain_through_with_error() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let transport = ExpertTransport::new(None);
        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(4),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                completed_gen_observed: 0,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker_gates = gates.clone();
        let worker = seismic::threads::spawn("test-all-hit-query-fault", move || {
            reactor_loop_with(
                worker_shared,
                worker_gates,
                |g| g.completed_gen.current().map_err(|e| e.to_string()),
                |_g, gen| Err(format!("injected land_gate query fault for gen {gen}")),
            );
        })
        .unwrap();
        let reactor = Arc::new(DecodeReactor {
            gates,
            shared,
            worker: Some(worker),
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        });

        let (gen1, _) = reactor.shared.ring.allocate_generation();
        let (gen2, _) = reactor.shared.ring.allocate_generation();
        let (gen3, _) = reactor.shared.ring.allocate_generation();
        assert_eq!((gen1, gen2, gen3), (1, 2, 3));
        let drain_reactor = Arc::clone(&reactor);
        let drainer = std::thread::spawn(move || drain_reactor.drain_through(gen2));
        reactor.commit_flight(gen1);
        reactor.commit_flight(gen2);

        let err = drainer.join().unwrap().unwrap_err();
        assert!(
            err.contains("injected land_gate query fault for gen 1"),
            "unexpected drain error: {err}"
        );
        assert!(reactor.shared.closed.load(Ordering::Acquire));
        assert!(
            reactor.gates.land_gate.signalled(gen2).unwrap(),
            "terminal progress fault must signal land_gate through all submitted gens"
        );
        assert!(
            reactor.gates.file_gate.signalled(gen2).unwrap(),
            "terminal progress fault must signal file_gate through all submitted gens"
        );
        // A flight already GPU-submitted before the fault that commits AFTER
        // the worker closed must immediately unblock both gates through gen3.
        reactor.commit_flight(gen3);
        assert!(
            reactor.gates.land_gate.signalled(gen3).unwrap(),
            "late commit_flight after terminal fault must signal land_gate through gen3"
        );
        assert!(
            reactor.gates.file_gate.signalled(gen3).unwrap(),
            "late commit_flight after terminal fault must signal file_gate through gen3"
        );
        assert!(
            reactor.prepare_flight(0, 0, 1, 1, false, false, false).is_err(),
            "faulted reactor must reject new flights"
        );
    }

    /// Discriminator test (`mg8vrc` #2 + `mgq4ka` #2): dropping `DecodeReactor`
    /// while a worker is blocked on delayed `host_done` AND while both a proven
    /// landing (gen 1) and an unproven landing with a REAL joined reader (gen 2)
    /// are pending MUST:
    /// 1. Cancel `wait_host_done` via `shared.closed` so `Drop` terminates promptly.
    /// 2. Retire gen 1 (releasing its joined reader pin in `Registry` so its
    ///    slot becomes reusable).
    /// 3. Explicitly quarantine gen 2 with `ComputeUse::BackSubmitted`, keeping
    ///    its joined reader pin alive in `Registry` EVEN AFTER the LAST
    ///    `Arc<ReactorShared>` owner has dropped (retaining ONLY `transport` for
    ///    registry inspection)!
    #[test]
    fn drop_during_delayed_host_done_and_unproven_completion_quarantines_unproven_landings() {
        use crate::experts::transport::{ComputeUse, DestSlot, ExpertKey, SourceRef};

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(4, 1);

        // Register two real in-flight hints in `transport`'s Registry that the
        // unified path (`source_lease = None, hits_submitted = true`) joins.
        let key1 = ExpertKey { group: 0, layer: 0, expert: 1 };
        let src1 = SourceRef { tier_record: 1, generation: 0 };
        let slot1 = DestSlot { group: 0, slot: 3 };
        let hint1 = transport.register_in_flight_hint(key1, src1, slot1, None);

        let key2 = ExpertKey { group: 0, layer: 0, expert: 2 };
        let src2 = SourceRef { tier_record: 2, generation: 0 };
        let slot2 = DestSlot { group: 0, slot: 4 };
        let hint2 = transport.register_in_flight_hint(key2, src2, slot2, None);

        let make_joined_landing = |seq: u64, tier_record: usize| {
            let front = transport.front_sources_words(0);
            let back = transport.back_sources_words(0);
            let site_base = (magnitude_kernels::constants::SOURCE_SITE as usize) * 4;
            for c in 0..4 {
                let w = if c == 0 { -2 - (tier_record as i32) } else { 0 };
                front.store(c, w);
                front.store(site_base + c, -1);
                back.store(c, w);
                back.store(site_base + c, -1);
            }
            let landing = transport
                .land_decode_misses_slot(
                    0,
                    0,
                    seq,
                    1,
                    false,
                    0,
                    None,
                    true,
                    true,
                    false,
                    |_g, _tiers, _, _| Vec::new(),
                    |_| {},
                    || {},
                    || {},
                    || false,
                    |_, _, _, _| {},
                    |_, _| Ok(()),
                    || Ok(()),
                )
                .expect("joined unified landing");
            assert_eq!(
                landing.compute_use(),
                ComputeUse::BackSubmitted,
                "unified DecodeReactor landing must carry BackSubmitted ownership"
            );
            landing
        };

        // Transition both hints to `Landed` so `join_by_tier_records` joins them
        // as real joined readers (`is_joinable() == true`).
        transport.complete_dma(hint1);
        transport.complete_dma(hint2);

        let landing1 = make_joined_landing(1, 1);
        let landing2 = make_joined_landing(2, 2);

        // Detach hint ownership; BOTH slots MUST stay pinned by the two real
        // joined unified readers!
        assert!(
            !transport.try_release_hint_slot(slot1),
            "joined reader 1 must pin slot1 before Drop"
        );
        assert!(
            !transport.try_release_hint_slot(slot2),
            "joined reader 2 must pin slot2 before Drop"
        );
        assert!(!transport.can_reuse_slot(slot1));
        assert!(!transport.can_reuse_slot(slot2));

        let host_done_cancelled = Arc::new(AtomicBool::new(false));
        {
            let shared = Arc::new(ReactorShared {
                ring: FlightSlotRing::new(4),
                phase: std::sync::atomic::AtomicU32::new(0),
                cursor_gen: AtomicU64::new(1),
                layer_compute_ns: AtomicU64::new(0),
                recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                recent_layer_idx: AtomicU64::new(0),
                closed: AtomicBool::new(false),
                bank: OnceLock::new(),
                transport: Arc::clone(&transport),
                state: Mutex::new(ReactorState {
                    settled_gen: 2,
                    completed_gen_observed: 0,
                    cancelled_gens: BTreeSet::new(),
                    pending_landings: VecDeque::from([(1u64, landing1), (2u64, landing2)]),
                    errors: BTreeMap::new(),
                    terminal_error: None,
                    retiring_generations: Vec::new(),
                }),
                cv: Condvar::new(),
            });
            // Gen 1 completed on GPU; gen 2 is still unproven (`completed_gen == 1`).
            gates.completed_gen.reach(1).unwrap();
            shared.ring.set_test_state(3, 2);

            let wait_shared = Arc::clone(&shared);
            let wait_gates = gates.clone();
            let cancelled_flag = Arc::clone(&host_done_cancelled);
            let worker = seismic::threads::spawn("test-drop-wait-host-done", move || {
                let res = FlightMode::SplitWave.wait_wave1_release(
                    &wait_gates,
                    2,
                    Duration::from_micros(50),
                    || wait_shared.closed.load(Ordering::Acquire),
                );
                if res.is_err() {
                    cancelled_flag.store(true, Ordering::Release);
                }
            })
            .unwrap();

            let reactor = DecodeReactor {
                gates,
                shared,
                worker: Some(worker),
                resident_stage: false,
                prepare_stats: None,
                release_worker: None,
            };
            let drop_start = Instant::now();
            drop(reactor);
            assert!(
                drop_start.elapsed() < Duration::from_secs(1),
                "Drop must cancel wait_host_done promptly via shared.closed"
            );
        }
        // LAST `Arc<ReactorShared>` owner has now dropped; ONLY `transport` remains.
        assert!(
            host_done_cancelled.load(Ordering::Acquire),
            "worker blocked in wait_host_done must exit cleanly on Drop"
        );
        assert!(
            transport.try_release_hint_slot(slot1) && transport.can_reuse_slot(slot1),
            "proven gen 1 joined reader must be released on Drop"
        );
        assert!(
            !transport.try_release_hint_slot(slot2) && !transport.can_reuse_slot(slot2),
            "unproven gen 2 BackSubmitted joined reader must stay pinned in Registry after last ReactorShared drops"
        );
    }

    /// Discriminator test (`mgq4ka` #1): a terminal fault MUST persist across
    /// multiple concurrent/sequential `drain_through` callers (never consumed
    /// by the first caller), AND a terminal fault at `N + 1` while a pending
    /// landing at `N` is still uncompleted MUST NOT return `Ok` to `drain_through(N)`.
    #[test]
    fn terminal_fault_persists_for_multiple_drainers_and_rejects_uncompleted_prior_landing() {
        let (reactor, _gates) = test_reactor("test-persistent-terminal-fault", 4, false);
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(4, 1);
        let landing_n = transport
            .land_decode_misses_slot(
                0,
                0,
                1,
                1,
                false,
                0,
                None,
                true,
                false,
                false,
                |_g, _tiers, _, _| Vec::new(),
                |_| {},
                || {},
                || {},
                || false,
                |_, _, _, _| {},
                |_, _| Ok(()),
                || Ok(()),
            )
            .expect("landing N");

        // Gen 1 (`N`) settled with a pending landing whose GPU `completed_gen`
        // is still 0; a terminal progress fault occurs at gen 2 (`N + 1`).
        reactor.shared.ring.set_test_state(3, 2);
        {
            let mut st = reactor.shared.state.lock().unwrap();
            st.settled_gen = 1;
            st.pending_landings.push_back((1, landing_n));
        }
        record_terminal_progress_fault(
            &reactor.shared,
            &reactor.gates,
            2,
            2,
            "injected terminal progress fault at gen 2".to_string(),
        );

        // 1. Draining `N` (gen 1) MUST fail because gen 1's pending landing is
        //    still unproven (`completed_gen_observed == 0`) when the reactor
        //    closed with a terminal fault at `N + 1`.
        let err_n = reactor.drain_through(1).unwrap_err();
        assert!(
            err_n.contains("injected terminal progress fault at gen 2"),
            "drain(N) must surface fault when N has unproven landing: {err_n}"
        );
        // Gen 1's unproven landing must remain pending (not retired).
        assert_eq!(reactor.shared.state.lock().unwrap().pending_landings.len(), 1);

        // 2. Two concurrent/sequential drainers of gen 2 MUST BOTH observe the
        //    persistent terminal fault (never `Ok(())` on the second drainer!).
        let reactor = Arc::new(reactor);
        let r1 = Arc::clone(&reactor);
        let r2 = Arc::clone(&reactor);
        let t1 = std::thread::spawn(move || r1.drain_through(2));
        let t2 = std::thread::spawn(move || r2.drain_through(2));
        let e1 = t1.join().unwrap().unwrap_err();
        let e2 = t2.join().unwrap().unwrap_err();
        assert!(e1.contains("injected terminal progress fault at gen 2"), "e1={e1}");
        assert!(e2.contains("injected terminal progress fault at gen 2"), "e2={e2}");
        // Sequential third drainer still sees the persistent terminal fault.
        let e3 = reactor.drain_through(2).unwrap_err();
        assert!(e3.contains("injected terminal progress fault at gen 2"), "e3={e3}");
    }

    fn make_joined_slot_landing(
        transport: &Arc<ExpertTransport>,
        seq: u64,
        tier_record: usize,
        expert: usize,
        slot: crate::experts::transport::DestSlot,
    ) -> DecodeLanding {
        use crate::experts::transport::{ComputeUse, ExpertKey, SourceRef};

        let key = ExpertKey { group: 0, layer: 0, expert };
        let src = SourceRef { tier_record, generation: 0 };
        let hint = transport.register_in_flight_hint(key, src, slot, None);
        transport.complete_dma(hint);

        let front = transport.front_sources_words(0);
        let back = transport.back_sources_words(0);
        let site_base = (magnitude_kernels::constants::SOURCE_SITE as usize) * 4;
        for c in 0..4 {
            let w = if c == 0 { -2 - (tier_record as i32) } else { 0 };
            front.store(c, w);
            front.store(site_base + c, -1);
            back.store(c, w);
            back.store(site_base + c, -1);
        }
        let landing = transport
            .land_decode_misses_slot(
                0,
                0,
                seq,
                1,
                false,
                0,
                None,
                true,
                true,
                false,
                |_g, _tiers, _, _| Vec::new(),
                |_| {},
                || {},
                || {},
                || false,
                |_, _, _, _| {},
                |_, _| Ok(()),
                || Ok(()),
            )
            .expect("joined unified landing");
        assert_eq!(landing.compute_use(), ComputeUse::BackSubmitted);
        assert!(!transport.try_release_hint_slot(slot));
        assert!(!transport.can_reuse_slot(slot));
        landing
    }

    struct RetirePause {
        state: Mutex<(bool, bool)>,
        cv: Condvar,
    }

    impl RetirePause {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new((false, false)),
                cv: Condvar::new(),
            })
        }

        fn enter(&self) {
            let mut flags = self.state.lock().unwrap();
            flags.0 = true;
            self.cv.notify_all();
            while !flags.1 {
                flags = self.cv.wait(flags).unwrap();
            }
        }

        fn wait_entered(&self) {
            let mut flags = self.state.lock().unwrap();
            while !flags.0 {
                flags = self.cv.wait(flags).unwrap();
            }
        }

        fn release(&self) {
            let mut flags = self.state.lock().unwrap();
            flags.1 = true;
            self.cv.notify_all();
        }
    }

    fn spawn_flagged_drain(
        reactor: &Arc<DecodeReactor>,
        target_gen: u64,
    ) -> (Arc<AtomicBool>, std::thread::JoinHandle<Result<(), String>>) {
        let done = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&done);
        let r = Arc::clone(reactor);
        let handle = std::thread::spawn(move || {
            let res = r.drain_through(target_gen);
            flag.store(true, Ordering::Release);
            res
        });
        (done, handle)
    }

    /// Discriminator test (`mns998` #2): `reactor_loop` pops completed landings
    /// from `pending_landings` and updates `settled_gen`/`completed_gen_observed`
    /// under `state` before dropping the lock to run `release_transport` /
    /// directory slot retirement. `drain_through(gen)` must block on
    /// `has_retiring_through(gen)` until host-side retirement finishes so slots
    /// and leases are released before `drain_through` returns as a capacity barrier.
    #[test]
    fn drain_through_waits_for_in_flight_host_retirement_after_pending_pop() {
        use crate::experts::transport::DestSlot;

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(4, 1);

        let slot1 = DestSlot { group: 0, slot: 3 };
        let landing = make_joined_slot_landing(&transport, 1, 1, 1, slot1);

        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(4),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport: Arc::clone(&transport),
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                completed_gen_observed: 0,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::from([(1u64, landing)]),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        shared.ring.set_test_state(2, 1);
        gates.completed_gen.reach(1).unwrap();

        let pause = RetirePause::new();
        let worker_pause = Arc::clone(&pause);
        let worker_shared = Arc::clone(&shared);
        let worker_gates = gates.clone();
        let worker = seismic::threads::spawn("test-retire-barrier", move || {
            reactor_loop_with_retire(
                worker_shared,
                worker_gates,
                |g| g.completed_gen.current().map_err(|e| e.to_string()),
                |_g, _gen| Ok(true),
                move |s, retired| {
                    worker_pause.enter();
                    retire_completed_landings(s, retired);
                },
            );
        })
        .unwrap();
        let reactor = Arc::new(DecodeReactor {
            gates,
            shared,
            worker: Some(worker),
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        });

        pause.wait_entered();
        {
            let st = reactor.shared.state.lock().unwrap();
            assert!(st.pending_landings.is_empty());
            assert_eq!(st.settled_gen, 1);
            assert_eq!(st.completed_gen_observed, 1);
            assert_eq!(st.retiring_generations, vec![1]);
        }
        assert!(!transport.can_reuse_slot(slot1));

        let (drainer_done, drainer) = spawn_flagged_drain(&reactor, 1);
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !drainer_done.load(Ordering::Acquire),
            "drain_through returned before in-flight host retirement completed"
        );
        assert!(!transport.can_reuse_slot(slot1));

        pause.release();
        drainer.join().unwrap().unwrap();
        assert!(
            transport.can_reuse_slot(slot1),
            "slot1 must already be reusable immediately upon drain_through returning"
        );
        assert!(reactor.shared.state.lock().unwrap().retiring_generations.is_empty());
    }

    /// Generation-scoped retiring barrier (`mdjdsy` #1):
    /// 1. A concurrent `drain_through(1)` blocks while another `drain_through`
    ///    caller popped `gen = 1` and is actively retiring it outside the lock.
    /// 2. `drain_through(1)` does NOT block on an unrelated later generation
    ///    (`gen = 2`) retiring concurrently (`gen > target_gen`).
    #[test]
    fn drain_through_retiring_barrier_is_generation_scoped() {
        use crate::experts::transport::DestSlot;

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(4, 1);

        let slot1 = DestSlot { group: 0, slot: 2 };
        let slot2 = DestSlot { group: 0, slot: 3 };
        let landing1 = make_joined_slot_landing(&transport, 1, 1, 1, slot1);
        let landing2 = make_joined_slot_landing(&transport, 2, 2, 2, slot2);

        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(4),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(3),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport: Arc::clone(&transport),
            state: Mutex::new(ReactorState {
                settled_gen: 2,
                completed_gen_observed: 2,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::from([(1u64, landing1), (2u64, landing2)]),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        shared.ring.set_test_state(3, 2);
        gates.completed_gen.reach(2).unwrap();
        let reactor = Arc::new(DecodeReactor {
            gates,
            shared,
            worker: None,
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        });

        // 1. Concurrent drainer for `<= 1` blocks while `drain_through_with_retire(1)`
        //    holds `RetiringGuard([1])` across host retirement.
        let p1 = RetirePause::new();
        let p1_worker = Arc::clone(&p1);
        let r1 = Arc::clone(&reactor);
        let t1 = std::thread::spawn(move || {
            r1.drain_through_with_retire(1, move |s, retired| {
                p1_worker.enter();
                retire_landings(s, retired, false);
            })
        });
        p1.wait_entered();
        assert_eq!(reactor.shared.state.lock().unwrap().retiring_generations, vec![1]);

        let (t2_done, t2) = spawn_flagged_drain(&reactor, 1);
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !t2_done.load(Ordering::Acquire),
            "concurrent drain_through(1) must block while another drainer retires gen 1"
        );
        assert!(!transport.can_reuse_slot(slot1));

        p1.release();
        t1.join().unwrap().unwrap();
        t2.join().unwrap().unwrap();
        assert!(transport.can_reuse_slot(slot1));
        assert!(reactor.shared.state.lock().unwrap().retiring_generations.is_empty());

        // 2. While unrelated later `gen = 2` is actively retiring (`[2]`),
        //    `drain_through(1)` returns immediately without blocking on `gen = 2`,
        //    whereas `drain_through(2)` blocks until `gen = 2` retires.
        let p2 = RetirePause::new();
        let p2_worker = Arc::clone(&p2);
        let r3 = Arc::clone(&reactor);
        let t3 = std::thread::spawn(move || {
            r3.drain_through_with_retire(2, move |s, retired| {
                p2_worker.enter();
                retire_landings(s, retired, false);
            })
        });
        p2.wait_entered();
        assert_eq!(reactor.shared.state.lock().unwrap().retiring_generations, vec![2]);

        reactor
            .drain_through(1)
            .expect("drain_through(1) must not block on unrelated in-flight gen 2 retirement");
        assert!(!transport.can_reuse_slot(slot2));

        let (t4_done, t4) = spawn_flagged_drain(&reactor, 2);
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !t4_done.load(Ordering::Acquire),
            "drain_through(2) must still block while gen 2 is retiring"
        );

        p2.release();
        t3.join().unwrap().unwrap();
        t4.join().unwrap().unwrap();
        assert!(transport.can_reuse_slot(slot2));
        assert!(reactor.shared.state.lock().unwrap().retiring_generations.is_empty());
    }

    /// Discriminator test: `prev_retiring` travels inside `pending_prev`
    /// (`CompletedLandings`) into `land_decode_misses_unified_with` and drops
    /// immediately once the first blocking `claim_demand_slots` finishes retiring
    /// `gen 1` — so `drain_through(1)` returns while `gen 2` stays paused
    /// waiting on Phase-B `FILE_ANSWER`, and `bank` + `transport` share the
    /// exact same `IoPlane` (`transport.io_plane()`).
    #[test]
    fn drain_through_returns_while_next_gen_waits_on_file_answer_after_prev_claim() {
        use crate::experts::transport::DestSlot;
        use magnitude_kernels::constants;

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let (transport, file, events) = crate::experts::transport::make_decode_dma_transport(8, 1);
        let harness = crate::experts::watcher::tests::harness::decode_watcher_with_transport(
            "prev-retire-before-file-answer",
            Arc::clone(&transport),
        );

        let site_base = (constants::SOURCE_SITE as usize) * 8;
        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(4),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(3),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport: Arc::clone(&transport),
            state: Mutex::new(ReactorState {
                settled_gen: 1,
                completed_gen_observed: 1,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });

        // 1. Flight `gen = 1` allocates one real Directory VRAM demand slot (`tr = 0`)
        //    via blocking `Watcher::claim_demand_slots` (disjoint from `gen 2`'s
        //    misses `tr = 1..5` so `join_by_tier_records` cannot swallow `gen 2`
        //    below the 5-miss blocking threshold, and immune to `try_lock_deferred`
        //    startup contention).
        let front1 = transport.front_sources_words(0);
        let back1 = transport.back_sources_words(0);
        for c in 0..8 {
            let w = if c == 0 { -2 } else { -1 };
            front1.store(c, w);
            front1.store(site_base + c, -1);
            back1.store(c, w);
            back1.store(site_base + c, -1);
        }
        file.store(1, 0, constants::FILE_COUNT, 0);
        file.answer(1, 0, false);

        let landing1 = transport
            .land_decode_misses_slot(
                0,
                0,
                1,
                1,
                true,
                0,
                None,
                true,
                false,
                false,
                |g, tier_records, replenish_target, _nonblocking| {
                    harness.watcher.claim_demand_slots(
                        g,
                        0,
                        1,
                        1,
                        tier_records,
                        &[],
                        replenish_target,
                        None,
                        false,
                    )
                },
                |aborted| harness.watcher.abort_demand_slots(aborted),
                || {},
                || {},
                || false,
                |_, _, _, _| {},
                |_, _| Ok(()),
                || Ok(()),
            )
            .expect("gen 1 unified landing");
        let slot1_word = back1.load(0);
        assert!(
            (0..8).contains(&slot1_word),
            "gen 1 must allocate a real Directory VRAM slot (< 8), got {slot1_word}"
        );
        let slot1 = DestSlot {
            group: 0,
            slot: slot1_word as usize,
        };
        assert!(!transport.can_reuse_slot(slot1));

        {
            let mut st = shared.state.lock().unwrap();
            st.pending_landings.push_back((1u64, landing1));
        }
        shared.ring.set_test_state(3, 1);
        gates.completed_gen.reach(1).unwrap();
        let reactor = DecodeReactor {
            gates,
            shared,
            worker: None,
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        };

        let prev_landings = {
            let mut st = reactor.shared.state.lock().unwrap();
            reactor.shared.take_completed_landings_locked(&mut st, 1)
        };
        assert_eq!(
            reactor.shared.state.lock().unwrap().retiring_generations,
            vec![1]
        );

        // 2. Flight `gen = 2` triggers a blocking Phase A `claim_demand_slots`
        //    (5 host-RAM misses > 4 tail slots) which finishes `gen 1` and drops
        //    its `RetiringGuard([1])`, then pauses waiting for Phase B `FILE_ANSWER`.
        let front2 = transport.front_sources_words(1);
        let back2 = transport.back_sources_words(1);
        for c in 0..8 {
            let w = if c < 5 { -3 - (c as i32) } else { -1 };
            front2.store(c, w);
            front2.store(site_base + c, -1);
            back2.store(c, w);
            back2.store(site_base + c, -1);
        }
        file.store(2, 0, constants::FILE_COUNT, 1);
        file.store(2, 0, constants::FILE_ENTRY(0) + constants::FILE_CHOICE, 20);
        file.store(2, 0, constants::FILE_ENTRY(0) + constants::FILE_RECORD, -8);
        file.request(2, 0);

        let h2d = crate::experts::copies::LINK_H2D;
        let nvme = seismic_io::LINK_STORAGE_NVME;
        let host_gate_hit = AtomicBool::new(false);
        let gen2_done = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let t_plane = transport.io_plane();
            let driver = scope.spawn(|| {
                struct AnswerOnPanic<'a> {
                    file: &'a crate::experts::exchange::ExchangeTable,
                    events: &'a crate::experts::events::Events,
                    answered: bool,
                }
                impl Drop for AnswerOnPanic<'_> {
                    fn drop(&mut self) {
                        if !self.answered {
                            self.file.answer(2, 0, true);
                            self.events.notify();
                        }
                    }
                }
                let mut answer_guard = AnswerOnPanic {
                    file: &file,
                    events: &events,
                    answered: false,
                };
                // Wait until `gen 2` finishes Phase A claim/gate and enters Phase B wait.
                let deadline = Instant::now() + Duration::from_secs(5);
                while t_plane
                    .active_demand_phase(nvme)
                    .is_none_or(|p| p.step != 2)
                {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for gen 2 to enter Phase B FILE_ANSWER wait"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                }

                assert!(host_gate_hit.load(Ordering::Acquire));
                assert!(
                    !t_plane.has_demand_claim(h2d),
                    "Phase-B NVMe wait must suspend H2D claim on transport.io_plane()"
                );
                assert!(
                    !gen2_done.load(Ordering::Acquire),
                    "gen 2 must still be paused waiting for FILE_ANSWER"
                );
                assert!(
                    reactor
                        .shared
                        .state
                        .lock()
                        .unwrap()
                        .retiring_generations
                        .is_empty(),
                    "gen 1 retiring guard must clear immediately after Phase A claim_demand_slots"
                );

                // Critical assertion: `drain_through(1)` returns immediately while
                // `gen 2` remains paused waiting on `FILE_ANSWER`.
                reactor
                    .drain_through(1)
                    .expect("drain_through(1) must return once gen 1 retired in gen 2's first claim");
                assert!(!gen2_done.load(Ordering::Acquire));

                // Now answer `FILE_ANSWER` and let `gen 2` finish cleanly.
                assert!(transport.publish_decode_file_ready(0, 2, &[0], -8));
                file.answer(2, 0, false);
                answer_guard.answered = true;
                events.notify();
            });

            let landing2 = super::super::land_decode_misses_unified_with(
                0,
                0,
                2,
                1,
                &harness.watcher,
                &transport,
                prev_landings,
                true,
                false,
                1,
                |_, _| {
                    assert!(
                        t_plane.has_demand_claim(h2d),
                        "bank/mod.rs must claim H2D on transport.io_plane()"
                    );
                    host_gate_hit.store(true, Ordering::Release);
                    Ok(())
                },
                || Ok(()),
                |_, _| {
                    assert!(t_plane.has_demand_claim(h2d));
                    Ok(())
                },
            )
            .expect("gen 2 unified landing");
            gen2_done.store(true, Ordering::Release);
            driver.join().unwrap();

            assert!(!t_plane.has_demand_claim(h2d));
            assert_eq!(t_plane.active_demand_phase(nvme), None);
            assert!(
                (0..5).any(|c| back2.load(c) == slot1_word),
                "gen 1's slot {slot1_word} must finish back to Free during gen 2's first claim so gen 2 can reclaim it"
            );
            let (l2, s2, slots2) = landing2.release_transport(&transport);
            harness
                .watcher
                .finish_demand_landings(l2, s2, &slots2, true);
        });
    }

    #[test]
    fn prepare_flight_records_explicit_direct_tier_without_heuristic() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(4, 1);
        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(4),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                completed_gen_observed: 0,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        let reactor = DecodeReactor {
            gates,
            shared,
            worker: None,
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        };

        // Explicit `direct_tier = false` is preserved even when `!mask_hits_back`.
        let f1 = reactor.prepare_flight(0, 0, 1, 1, false, false, false).unwrap();
        assert_eq!(f1.gen, 1);
        assert!(!reactor.shared.ring.slot_direct_tier(0));
        reactor.cancel_flight(f1.gen);

        // Explicit `direct_tier = true` is preserved even when `mask_hits_back = true`.
        let f2 = reactor.prepare_flight(0, 0, 2, 1, true, true, true).unwrap();
        assert_eq!(f2.gen, 2);
        assert!(reactor.shared.ring.slot_direct_tier(1));
        reactor.cancel_flight(f2.gen);

        // Self-gated direct-tier resolved flights (`direct_tier = true, layer_resolved = true`)
        // set `needs_pace = false` so the next layer pipelines without blocking on `prev_gate`,
        // even on a device-addressable backend (`land_gate_dev_addr != 0`).
        let mut device_gates = reactor.gates.clone();
        device_gates.land_gate_dev_addr = 0x1000;
        let device_reactor = DecodeReactor {
            gates: device_gates,
            shared: Arc::clone(&reactor.shared),
            worker: None,
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        };
        let f3 = device_reactor
            .prepare_flight(0, 0, 3, 1, false, true, true)
            .expect("self-gated layer 0");
        device_reactor.commit_flight(f3.gen);
        // Without signalling `land_gate(f3.gen)`, preparing the next layer MUST
        // return immediately because `f3` had `needs_pace == false`.
        let f4 = device_reactor
            .prepare_flight(0, 0, 3, 1, false, true, true)
            .expect("self-gated layer 1 must pipeline without blocking on prior land_gate");
        assert_eq!(f4.gen, f3.gen + 1);
        device_reactor.cancel_flight(f4.gen);
    }

    #[test]
    fn nonblocking_unified_landing_retires_prev_before_file_answer() {
        use magnitude_kernels::constants;

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let gates = FlightGates::new(&device).unwrap();
        let (transport, file, events) = crate::experts::transport::make_decode_dma_transport(8, 1);
        let harness = crate::experts::watcher::tests::harness::decode_watcher_with_transport(
            "nonblocking-prev-retire",
            Arc::clone(&transport),
        );

        let site_base = (constants::SOURCE_SITE as usize) * 8;
        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(4),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(3),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport: Arc::clone(&transport),
            state: Mutex::new(ReactorState {
                settled_gen: 1,
                completed_gen_observed: 1,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });

        let front1 = transport.front_sources_words(0);
        let back1 = transport.back_sources_words(0);
        for c in 0..8 {
            let w = if c == 0 { -2 } else { -1 };
            front1.store(c, w);
            front1.store(site_base + c, -1);
            back1.store(c, w);
            back1.store(site_base + c, -1);
        }
        file.store(1, 0, constants::FILE_COUNT, 0);
        file.answer(1, 0, false);

        let landing1 = transport
            .land_decode_misses_slot(
                0,
                0,
                1,
                1,
                true,
                0,
                None,
                true,
                false,
                false,
                |g, tier_records, replenish_target, _nonblocking| {
                    harness.watcher.claim_demand_slots(
                        g,
                        0,
                        1,
                        1,
                        tier_records,
                        &[],
                        replenish_target,
                        None,
                        false,
                    )
                },
                |aborted| harness.watcher.abort_demand_slots(aborted),
                || {},
                || {},
                || false,
                |_, _, _, _| {},
                |_, _| Ok(()),
                || Ok(()),
            )
            .expect("gen 1 unified landing");
        {
            let mut st = shared.state.lock().unwrap();
            st.pending_landings.push_back((1u64, landing1));
        }
        shared.ring.set_test_state(3, 1);
        gates.completed_gen.reach(1).unwrap();
        let reactor = DecodeReactor {
            gates,
            shared,
            worker: None,
            resident_stage: false,
            prepare_stats: None,
            release_worker: None,
        };

        let prev_landings = {
            let mut st = reactor.shared.state.lock().unwrap();
            reactor.shared.take_completed_landings_locked(&mut st, 1)
        };
        assert_eq!(
            reactor.shared.state.lock().unwrap().retiring_generations,
            vec![1]
        );

        // Zero Phase-A host-RAM misses so `claim_demand_slots` is bypassed and
        // `nonblocking` (`split_hits = true`) must retire `prev_landings` at
        // `on_phase_a_ready` / `on_file_wait_enter` before `FILE_ANSWER`.
        let front2 = transport.front_sources_words(1);
        let back2 = transport.back_sources_words(1);
        for c in 0..8 {
            front2.store(c, -1);
            front2.store(site_base + c, -1);
            back2.store(c, -1);
            back2.store(site_base + c, -1);
        }
        file.store(2, 0, constants::FILE_COUNT, 1);
        file.store(2, 0, constants::FILE_ENTRY(0) + constants::FILE_CHOICE, 20);
        file.store(2, 0, constants::FILE_ENTRY(0) + constants::FILE_RECORD, -8);
        file.request(2, 0);

        let nvme = seismic_io::LINK_STORAGE_NVME;
        let gen2_done = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let t_plane = transport.io_plane();
            let driver = scope.spawn(|| {
                struct AnswerOnPanic<'a> {
                    file: &'a crate::experts::exchange::ExchangeTable,
                    events: &'a crate::experts::events::Events,
                    answered: bool,
                }
                impl Drop for AnswerOnPanic<'_> {
                    fn drop(&mut self) {
                        if !self.answered {
                            self.file.answer(2, 0, true);
                            self.events.notify();
                        }
                    }
                }
                let mut answer_guard = AnswerOnPanic {
                    file: &file,
                    events: &events,
                    answered: false,
                };
                let deadline = Instant::now() + Duration::from_secs(5);
                while t_plane.active_demand_phase(nvme).is_none()
                    || !reactor
                        .shared
                        .state
                        .lock()
                        .unwrap()
                        .retiring_generations
                        .is_empty()
                {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for nonblocking Phase-B wait to retire gen 1"
                    );
                    std::thread::yield_now();
                }

                reactor
                    .drain_through(1)
                    .expect("drain_through(1) must return while nonblocking gen 2 waits on FILE_ANSWER");
                assert!(!gen2_done.load(Ordering::Acquire));

                assert!(transport.publish_decode_file_ready(0, 2, &[0], -8));
                file.answer(2, 0, false);
                answer_guard.answered = true;
                events.notify();
            });

            let landing2 = super::super::land_decode_misses_unified_with(
                0,
                0,
                2,
                1,
                &harness.watcher,
                &transport,
                prev_landings,
                true,
                false,
                1,
                |_, _| Ok(()),
                || Ok(()),
                |_, _| Ok(()),
            )
            .expect("gen 2 nonblocking unified landing");
            gen2_done.store(true, Ordering::Release);
            driver.join().unwrap();

            let (l2, s2, slots2) = landing2.release_transport(&transport);
            harness
                .watcher
                .finish_demand_landings(l2, s2, &slots2, true);
        });
    }

    /// `DecodeReactor::prepare_flight`, `cancel_flight`, and `fail_flights`
    /// MUST drive `ExpertTransport`'s unified decode authorization so
    /// `has_gpu_repack` is active for prepared unified flights, cleared on
    /// cancellation, and revoked on terminal fault/shutdown.
    #[test]
    fn prepare_cancel_and_close_drive_unified_decode_gpu_repack_authorization() {
        use crate::experts::events::Events;
        use crate::experts::exchange::{ExchangeTable, Pulse};
        use crate::experts::bank::Stores;
        use crate::experts::transport::{DecodeDmaState, DecodeSourceSlot, GpuRepackPlan};
        use crate::experts::Words;
        use seismic::{Charges, Element, Tensor, Transfer};

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).expect("discover"),
            seismic::BackendName::Cpu,
        )
        .expect("CPU device");
        let regions = [seismic::SlabRegion { element: Element::bool(), row_shape: vec![64] }];
        let layout = seismic::SlabLayout::for_regions(1, 8, &regions).expect("slab layout");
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
            crate::memory::ledger::PoolClass::PRIMARY_RECORDS,
            std::num::NonZeroU64::new(granule).expect("granule"),
        );
        let pool_charges = entries.charges(&device, seismic::Contract::Shared);
        let pool = seismic::Pool::open(&pool_charges, seismic::Contract::Shared, granule, granule)
            .expect("pool");
        let make_stores = || {
            let charges = Charges::tally(&device);
            let slab = seismic::SlabTensor::in_pool(&charges, &pool, 1, 2, &regions).expect("slab");
            let stores = Arc::new(Stores::new(
                vec![(pool.clone(), seismic::BlockSize { bytes: granule, held: granule, absent: granule })],
                vec![0],
                vec![(slab, 0, vec![64])],
            ));
            changes.change(|_| {
                stores.claim_to(0, 2).expect("claim_to");
            });
            stores
        };
        let charges = Charges::tally(&device);
        let file_table_desc = magnitude_kernels::SlotTable::file(4, 4);
        let file_tensor =
            Tensor::words(&charges, Element::i32(), &[file_table_desc.words()]).expect("file");
        let file = ExchangeTable::new(
            file_tensor,
            file_table_desc,
            &Pulse::of(seismic::BackendName::Cpu),
        )
        .expect("ExchangeTable");
        let make_slot = || {
            let words_count = magnitude_kernels::constants::SOURCE_ROWS
                * magnitude_kernels::constants::VERIFY_ROWS
                * 4;
            let front = Tensor::words(&charges, Element::i32(), &[words_count]).expect("front");
            let back = Tensor::words(&charges, Element::i32(), &[words_count]).expect("back");
            let file_src = Tensor::words(&charges, Element::i32(), &[words_count]).expect("file_src");
            let ready_len = magnitude_kernels::constants::READY_RING_WORDS;
            let ready = Tensor::words(&charges, Element::i32(), &[ready_len]).expect("ready");
            DecodeSourceSlot {
                front_sources_words: Words::new(front.clone(), words_count, 0).unwrap(),
                front_sources: front,
                front_sources_dev: None,
                back_sources_words: Words::new(back.clone(), words_count, 0).unwrap(),
                back_sources: back,
                back_sources_dev: None,
                file_sources_words: Words::new(file_src.clone(), words_count, 0).unwrap(),
                file_sources: file_src,
                file_sources_dev: None,
                ready_slot_words: Words::new(ready.clone(), ready_len, 0).unwrap(),
                ready_slot: ready,
            }
        };
        let mut decode = DecodeDmaState::new(
            Transfer::new(&device).expect("transfer"),
            make_stores(),
            make_stores(),
            vec![make_slot(), make_slot()],
            vec![0],
            vec![0],
            &[4],
            &[false],
            vec![file],
            Arc::new(Events::default()),
        );
        decode.gpu_repack = Some(GpuRepackPlan {
            groups: vec![Some(Vec::new())],
            d2h_transfer: Transfer::new(&device).expect("d2h transfer"),
        });
        let transport = Arc::new(ExpertTransport::new(Some(decode)));
        let reactor = DecodeReactor::start(&device, Arc::clone(&transport))
            .expect("DecodeReactor::start");

        assert!(
            !transport.has_gpu_repack(0, 0, 10),
            "unprepared sequence must not authorize gpu_repack"
        );
        let flight1 = reactor
            .prepare_flight(0, 0, 10, 1, false, false, false)
            .expect("prepare_flight seq 10");
        assert!(
            transport.has_gpu_repack(0, 0, 10),
            "prepare_flight must authorize gpu_repack for unified decode"
        );
        reactor.cancel_flight(flight1.gen);
        assert!(
            !transport.has_gpu_repack(0, 0, 10),
            "cancel_flight must clear gpu_repack authorization"
        );

        let flight2 = reactor
            .prepare_flight(0, 0, 11, 1, false, false, false)
            .expect("prepare_flight seq 11");
        assert!(transport.has_gpu_repack(0, 0, 11));
        reactor.fail_flights(flight2.gen, "injected terminal fault");
        assert!(
            !transport.has_gpu_repack(0, 0, 11),
            "terminal close must revoke all unified decode authorizations"
        );
        assert!(
            reactor.prepare_flight(0, 0, 12, 1, false, false, false).is_err(),
            "prepare_flight after terminal close must fail"
        );
    }

    /// Regression test for BUG-T3-2: attaching `Copies` into `ExpertTransport`'s
    /// `DecodeDmaState::shared_copies` and installing `DecodeReactor`'s probe
    /// must stay strictly acyclic so dropping `DecodeReactor` + `ExpertTransport`
    /// releases `Stores` and closes `PoolClass::Records(0)` cleanly, allowing a
    /// sequential second streamed load to open `PoolClass::Records(0)` on the
    /// same `Ledgers` scope without panicking.
    #[test]
    fn decode_reactor_and_attached_copies_drop_releases_records_pool_for_sequential_reload() {
        use crate::experts::bank::Stores;
        use crate::experts::copies::Copies;
        use crate::experts::events::Events;
        use crate::experts::exchange::{ExchangeTable, Pulse};
        use crate::experts::transport::{DecodeDmaState, DecodeSourceSlot};
        use crate::experts::Words;
        use seismic::{Charges, Element, Tensor, Transfer};

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).expect("discover"),
            seismic::BackendName::Cpu,
        )
        .expect("CPU device");
        let regions = [seismic::SlabRegion { element: Element::bool(), row_shape: vec![64] }];
        let layout = seismic::SlabLayout::for_regions(1, 8, &regions).expect("slab layout");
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
        let charges = Charges::tally(&device);

        // Two sequential load -> drop -> reload cycles on the SAME `Ledgers`
        // scope and `PoolClass::Records(0)` slot.
        for cycle in 0..2 {
            let entries = ledger.pool_block(
                crate::memory::ledger::PoolClass::Records(0),
                std::num::NonZeroU64::new(granule).expect("granule"),
            );
            let pool_charges = entries.charges(&device, seismic::Contract::Shared);
            let pool = seismic::Pool::open(&pool_charges, seismic::Contract::Shared, granule, granule)
                .expect("open Records(0) pool");
            let make_stores = || {
                let slab = seismic::SlabTensor::in_pool(&charges, &pool, 1, 2, &regions).expect("slab");
                let stores = Arc::new(Stores::new(
                    vec![(pool.clone(), seismic::BlockSize { bytes: granule, held: granule, absent: granule })],
                    vec![0],
                    vec![(slab, 0, vec![64])],
                ));
                changes.change(|_| {
                    stores.claim_to(0, 2).expect("claim_to");
                });
                stores
            };
            let host_stores = make_stores();
            let bank_stores = make_stores();
            let weak_host_stores = Arc::downgrade(&host_stores);
            let weak_bank_stores = Arc::downgrade(&bank_stores);
            drop(pool);
            drop(pool_charges);

            let file_table_desc = magnitude_kernels::SlotTable::file(4, 4);
            let file_tensor =
                Tensor::words(&charges, Element::i32(), &[file_table_desc.words()]).expect("file");
            let file = ExchangeTable::new(
                file_tensor,
                file_table_desc,
                &Pulse::of(seismic::BackendName::Cpu),
            )
            .expect("ExchangeTable");
            let words_count = magnitude_kernels::constants::SOURCE_ROWS
                * magnitude_kernels::constants::VERIFY_ROWS
                * 4;
            let front = Tensor::words(&charges, Element::i32(), &[words_count]).expect("front");
            let back = Tensor::words(&charges, Element::i32(), &[words_count]).expect("back");
            let file_src = Tensor::words(&charges, Element::i32(), &[words_count]).expect("file_src");
            let ready_len = magnitude_kernels::constants::READY_RING_WORDS;
            let ready = Tensor::words(&charges, Element::i32(), &[ready_len]).expect("ready");
            let slot = DecodeSourceSlot {
                front_sources_words: Words::new(front.clone(), words_count, 0).unwrap(),
                front_sources: front,
                front_sources_dev: None,
                back_sources_words: Words::new(back.clone(), words_count, 0).unwrap(),
                back_sources: back,
                back_sources_dev: None,
                file_sources_words: Words::new(file_src.clone(), words_count, 0).unwrap(),
                file_sources: file_src,
                file_sources_dev: None,
                ready_slot_words: Words::new(ready.clone(), ready_len, 0).unwrap(),
                ready_slot: ready,
            };
            let events = Arc::new(Events::default());
            let decode = DecodeDmaState::new(
                Transfer::new(&device).expect("transfer"),
                host_stores,
                bank_stores,
                vec![slot],
                vec![0],
                vec![0],
                &[4],
                &[false],
                vec![file],
                Arc::clone(&events),
            );
            let transport = ExpertTransport::new(Some(decode));
            let weak_transport = Arc::downgrade(&transport);
            let copies = Copies::with_transport(
                Transfer::new(&device).expect("copies transfer"),
                events,
                Arc::downgrade(&transport),
            );
            transport.attach_copies(copies);

            let reactor = DecodeReactor::start(&device, Arc::clone(&transport))
                .expect("DecodeReactor::start");
            let weak_shared = Arc::downgrade(&reactor.shared);

            drop(reactor);
            assert!(
                weak_shared.upgrade().is_none(),
                "cycle {cycle}: ReactorShared must drop immediately with DecodeReactor (no probe cycle)"
            );
            drop(transport);
            assert!(
                weak_transport.upgrade().is_none(),
                "cycle {cycle}: ExpertTransport must drop cleanly without Copies <-> ExpertTransport cycle"
            );
            assert!(
                weak_bank_stores.upgrade().is_none(),
                "cycle {cycle}: bank_stores must drop so Records(0) pool closes"
            );
            assert!(
                weak_host_stores.upgrade().is_none(),
                "cycle {cycle}: host_stores must drop so Records(0) pool closes"
            );
        }
    }

    #[test]
    fn validate_sm_stage_count_enforces_direct_tier_and_abi_cap() {
        let cap = magnitude_cost_model::DECODE_STAGE_SLOTS_MAX as i32;
        assert_eq!(validate_sm_stage_count(0, true, 0), 0);
        assert_eq!(validate_sm_stage_count(0, false, 0), 0);
        assert_eq!(validate_sm_stage_count(cap, false, 0), cap as u64);

        assert!(
            std::panic::catch_unwind(|| validate_sm_stage_count(1, true, 0)).is_err(),
            "direct_tier flight must reject non-zero SM stage_count"
        );
        assert!(
            std::panic::catch_unwind(|| validate_sm_stage_count(cap + 1, false, 0)).is_err(),
            "SM stage_count exceeding DECODE_STAGE_SLOTS_MAX must panic"
        );
        assert!(
            std::panic::catch_unwind(|| validate_sm_stage_count(-1, false, 0)).is_err(),
            "negative SM stage_count must panic"
        );
    }

    /// Regression test for live RTX 3060 `qwen3.8-flash-next` crash:
    /// a multi-row verify pass (`rows = 9, K = 10` -> 90 choices) on a
    /// `direct_tier = true` layer with `> DECODE_STAGE_SLOTS_MAX (64)` unique
    /// host-RAM misses and inline CPU-sited work (`READY_FLAG_CPU_SITED`,
    /// `READY_RING_STAGE_COUNT = 0`) must settle cleanly through `DecodeReactor`
    /// without panicking or misattributing direct-tier reads as SM-staged, and
    /// a non-direct SM-stage flight with `READY_RING_STAGE_COUNT = 5` must also
    /// settle cleanly.
    #[test]
    fn direct_tier_cpu_sited_flight_with_over_64_unique_host_ram_misses_settles_without_panic() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(10, 9);
        let reactor = DecodeReactor::start(&device, Arc::clone(&transport)).expect("start reactor");

        // Flight 1: `direct_tier = true`, `rows = 9, K = 10`, 75 unique host-RAM
        // records (`-2 ..= -76` > DECODE_STAGE_SLOTS_MAX = 64), CPU-sited, no file miss.
        let f1 = reactor
            .prepare_flight(0, 0, 1, 9, false, true, false)
            .expect("prepare direct_tier flight");
        let slot1 = reactor.shared.ring.slot_for(f1.gen);
        let front1 = transport.front_sources_words(slot1);
        for c in 0..90usize {
            let word = if c < 75 { -2 - (c as i32) } else { (c - 75) as i32 };
            front1.store(c, word);
        }
        let ready1 = transport.decode_ready_slot_words(slot1).expect("ready1");
        ready1.store(READY_RING_FLAGS as usize, READY_FLAG_CPU_SITED as i32);
        ready1.store(READY_RING_STAGE_COUNT as usize, 0);
        std::sync::atomic::fence(Ordering::Release);
        ready1.store_u64(READY_RING_READY_GEN as usize, f1.gen);
        reactor.commit_flight(f1.gen);

        reactor
            .drain_through(f1.gen)
            .expect("direct_tier flight with >64 unique host-RAM records must settle cleanly");
        assert!(
            f1.land_gate.signalled(f1.gen).expect("land_gate query"),
            "zero-DMA SingleWave direct_tier CPU-sited flight must signal land_gate"
        );
        f1.completed_gen.reach(f1.gen).expect("reach f1");

        // Flight 2: `direct_tier = false`, SplitWave SM-staged zero-DMA flight with
        // `flags = 0` (Vulkan zero-flag path) and `stage_count = 5`.
        let f2 = reactor
            .prepare_flight(0, 0, 2, 2, true, false, false)
            .expect("prepare SM-stage flight");
        let slot2 = reactor.shared.ring.slot_for(f2.gen);
        let ready2 = transport.decode_ready_slot_words(slot2).expect("ready2");
        ready2.store(READY_RING_FLAGS as usize, 0);
        ready2.store(READY_RING_STAGE_COUNT as usize, 5);
        std::sync::atomic::fence(Ordering::Release);
        ready2.store_u64(READY_RING_READY_GEN as usize, f2.gen);
        reactor.commit_flight(f2.gen);

        reactor
            .drain_through(f2.gen)
            .expect("non-direct SM-stage flight with stage_count=5 must settle cleanly");
        assert!(f2.land_gate.signalled(f2.gen).expect("land_gate query"));
        assert!(
            f2.file_gate.signalled(f2.gen).expect("file_gate query"),
            "zero-DMA SplitWave SM-stage flight must signal file_gate"
        );
        f2.completed_gen.reach(f2.gen).expect("reach f2");
    }

    /// Regression test for Issue #663 (AMD Vulkan discrete unified decode):
    /// on boundary-parked backends (`gates.front_done.is_some()`), `DecodeReactor`
    /// MUST NOT consume `ready_slot` or signal `land_gate` while `front_done`
    /// has not yet reached `cursor`, even if `READY_RING_READY_GEN` has already
    /// landed in host memory ahead of unflushed GPU L2 lines (`front_sources_host`,
    /// `READY_RING_FLAGS`, `READY_RING_STAGE_COUNT`, `file`). Only once
    /// `front_done` reaches `cursor` (after `DecodeFront`'s trailing
    /// `SHADER_WRITE -> HOST_READ` barrier) may the flight settle.
    #[test]
    fn boundary_parked_front_done_gates_ready_slot_until_decode_front_completes() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let (transport, _file, _events) = crate::experts::transport::make_decode_dma_transport(8, 2);
        let gates = FlightGates::with_front_done(&device).expect("boundary-parked gates");
        let reactor = DecodeReactor::start_with_gates(&device, gates, Arc::clone(&transport))
            .expect("start boundary-parked reactor");

        let f1 = reactor
            .prepare_flight(0, 0, 1, 2, true, false, false)
            .expect("prepare flight");
        let front_done = f1
            .front_done
            .as_ref()
            .expect("boundary-parked flight carries front_done")
            .clone();
        let slot1 = reactor.shared.ring.slot_for(f1.gen);
        let ready1 = transport.decode_ready_slot_words(slot1).expect("ready1");

        // Simulate AMD RDNA2 PCIe reordering: `READY_RING_READY_GEN` lands in
        // host memory BEFORE `front_done` signals (while `READY_RING_STAGE_COUNT`
        // still carries an out-of-range/stale value in unflushed GPU L2).
        ready1.store(READY_RING_FLAGS as usize, 0);
        ready1.store(READY_RING_STAGE_COUNT as usize, -999);
        std::sync::atomic::fence(Ordering::Release);
        ready1.store_u64(READY_RING_READY_GEN as usize, f1.gen);
        reactor.commit_flight(f1.gen);

        // Give the reactor thread multiple poll cycles; it must remain gated on
        // `front_done` and neither panic on stale `stage_count` nor signal gates.
        std::thread::sleep(Duration::from_millis(25));
        assert!(
            !f1.land_gate.signalled(f1.gen).expect("land_gate query"),
            "DecodeReactor must not observe ready_slot or open land_gate before front_done reaches gen"
        );
        assert!(
            !f1.file_gate.signalled(f1.gen).expect("file_gate query"),
            "DecodeReactor must not open file_gate before front_done reaches gen"
        );

        // Now flush the coherent descriptor words and signal `front_done` as
        // `DecodeFront`'s `vkQueueSubmit2` does after `SHADER_WRITE -> HOST_READ`.
        ready1.store(READY_RING_STAGE_COUNT as usize, 3);
        std::sync::atomic::fence(Ordering::Release);
        front_done.reach(f1.gen).expect("signal front_done");

        reactor
            .drain_through(f1.gen)
            .expect("flight must settle cleanly once front_done reaches gen");
        assert!(f1.land_gate.signalled(f1.gen).expect("land_gate query"));
        assert!(f1.file_gate.signalled(f1.gen).expect("file_gate query"));
        f1.completed_gen.reach(f1.gen).expect("reach f1");
    }
}
