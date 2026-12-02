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
use crate::experts::transport::{DecodeLanding, ExpertTransport};
use magnitude_kernels::constants::{
    READY_FLAG_FILE_PENDING, READY_RING_FILE_GATE_ADDR, READY_RING_FLAGS, READY_RING_GATE_ADDR,
    READY_RING_GEN, READY_RING_LAYER, READY_RING_MASK_HITS, READY_RING_READY_GEN, READY_RING_ROWS,
    READY_RING_SEQUENCE, READY_RING_SLOT, READY_RING_STAGE_BASE,
};
use seismic::{Device, Tensor, Timeline};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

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

struct ReactorState {
    /// Highest generation `g` that the reactor has either serviced or observed
    /// completed (self-gated) on the GPU.
    settled_gen: u64,
    /// Reserved flight generations cancelled before GPU submission committed
    /// (e.g. bind/attach/flush failure), skipped immediately if `reactor_loop`
    /// reaches them so refusal drain never hangs on an unsubmitted GPU gate.
    cancelled_gens: BTreeSet<u64>,
    /// Landings from `HOST_WORK` flights whose `DecodeBack(g)` is still in
    /// flight on GPU, retired in FIFO order as `completed_gen` advances.
    pending_landings: VecDeque<(u64, DecodeLanding)>,
    /// Terminal reactor errors keyed strictly by the failed generation so
    /// `drain_through(target_gen)` only surfaces errors with `gen <= target_gen`.
    errors: BTreeMap<u64, String>,
}

struct ReactorShared {
    submitted_gen: AtomicU64,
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
}

pub(crate) struct DecodeReactor {
    land_gate: Timeline<seismic::timeline::Gate>,
    land_gate_dev_addr: u64,
    file_gate: Timeline<seismic::timeline::Gate>,
    file_gate_dev_addr: u64,
    completed_gen: Timeline<seismic::timeline::Reached>,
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
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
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

    /// Lock-free preparation of one unified streamed decode flight:
    /// - Validates `stage_base` before allocating a generation.
    /// - Allocates monotonic generation `g_L` and ring slot `(g_L - 1) % 8`,
    ///   guarded by an RAII rollback guard so any early failure cancels `g_L`
    ///   without leaving a generation hole.
    /// - Waits lock-free until `completed_gen` has reached the slot's previous
    ///   generation (almost always already reached with 8 slots).
    /// - Performs all fallible slot/view lookups before mutating `slot_last_gen`
    ///   or `ready_slot`, then populates the host-mapped `ready_slot` descriptor
    ///   header before `cuGraphLaunch`.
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
        let stage_base = self.shared.transport.stage_base(group)?;

        let gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
        let slot = ((gen - 1) as usize) % self.slot_last_gen.len();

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
        let prev_gen = self.slot_last_gen[slot].load(Ordering::Acquire);
        if prev_gen > 0 {
            let started = Instant::now();
            let spin_budget = self.shared.spin_budget();
            let mut warned = false;
            while !self.completed_gen.reached(prev_gen).unwrap_or(true) {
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
                        let gate_signalled = self.land_gate.signalled(prev_gen).ok();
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
                            current = self.completed_gen.current().unwrap_or(0),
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
                    std::thread::yield_now();
                }
            }
        }

        // Complete all fallible lookups BEFORE publishing `slot_last_gen[slot]`
        // or writing `ready_words`. Any early `?` above or here drops
        // `cancel_guard`, which cancels `gen` cleanly without mutating the slot.
        let ready_words = self.shared.transport.decode_ready_slot_words(slot)?;
        let (front_sources, back_sources, file_sources, ready_slot) =
            self.shared.transport.decode_slot_views(layer, slot, rows)?;

        self.slot_last_gen[slot].store(gen, Ordering::Release);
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
        std::sync::atomic::fence(Ordering::Release);

        // From here to return is infallible; caller assumes ownership of `gen`
        // via `UnifiedDecodeFlight` (`commit_flight` / `cancel_flight`).
        cancel_guard.armed = false;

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
    /// reservation and recording `gen` so later commits skip it cleanly.
    pub(crate) fn cancel_flight(&self, gen: u64) {
        if gen == 0 {
            return;
        }
        let slot = ((gen - 1) as usize) % self.slot_last_gen.len();
        let _ = self.slot_last_gen[slot].compare_exchange(
            gen,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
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
                        completed = self.completed_gen.current().unwrap_or(0),
                        elapsed_s = started.elapsed().as_secs_f64(),
                        "DecodeReactor::drain_through stalled >5s"
                    );
                }
            } else {
                state = self.shared.cv.wait(state).expect("decode reactor state");
            }
        }
        let mut to_retire = Vec::new();
        while state
            .pending_landings
            .front()
            .is_some_and(|(gen, _)| *gen <= target_gen)
        {
            if let Some((_, landing)) = state.pending_landings.pop_front() {
                to_retire.push(landing);
            }
        }
        let err = {
            let later = state.errors.split_off(&(target_gen.saturating_add(1)));
            let matching = std::mem::replace(&mut state.errors, later);
            matching.into_values().next()
        };
        drop(state);

        if let Some(bank) = self.shared.bank.get().and_then(Weak::upgrade) {
            for landing in to_retire {
                bank.complete_decode_landing(landing);
            }
        } else {
            for landing in to_retire {
                let _ = landing.release_transport(&self.shared.transport);
            }
        }
        match err {
            Some(msg) => Err(msg),
            None => Ok(()),
        }
    }

    /// Wait until all submitted unified decode flights have settled, retire
    /// all pending landings, and return any reactor error.
    pub(crate) fn drain(&self) -> Result<(), String> {
        let target = self.shared.submitted_gen.load(Ordering::Acquire);
        if target == 0 {
            return Ok(());
        }
        self.drain_through(target)
    }
}

impl Drop for DecodeReactor {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::SeqCst);
        {
            let _state = self.shared.state.lock().expect("decode reactor state");
            self.shared.cv.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let remaining: Vec<DecodeLanding> = {
            let mut state = self.shared.state.lock().expect("decode reactor state");
            state
                .pending_landings
                .drain(..)
                .map(|(_, landing)| landing)
                .collect()
        };
        if let Some(bank) = self.shared.bank.get().and_then(Weak::upgrade) {
            for landing in remaining {
                bank.complete_decode_landing(landing);
            }
        } else {
            for landing in remaining {
                let _ = landing.release_transport(&self.shared.transport);
            }
        }
    }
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
        //    low-word wrap) and retire any completed landings.
        let submitted_now = shared.submitted_gen.load(Ordering::Acquire);
        if let Ok(raw_completed) = completed_gen.current() {
            completed_u64 = unwrap_completed_gen(completed_u64, raw_completed, submitted_now);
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
        if completed > 0 {
            let mut retired = Vec::new();
            let mut cursor_advanced = false;
            {
                let mut state = shared.state.lock().expect("decode reactor state");
                while state
                    .pending_landings
                    .front()
                    .is_some_and(|(gen, _)| *gen <= completed)
                {
                    if let Some((_, landing)) = state.pending_landings.pop_front() {
                        retired.push(landing);
                    }
                }
                if completed >= cursor {
                    cursor = completed + 1;
                    state.settled_gen = state.settled_gen.max(completed);
                    state.cancelled_gens.retain(|&g| g > completed);
                    cursor_advanced = true;
                }
                if cursor_advanced || !retired.is_empty() {
                    shared.cv.notify_all();
                }
            }
            if cursor_advanced {
                if let Some(started) = wait_started.take() {
                    shared.observe_layer_compute(started.elapsed());
                }
            }
            if !retired.is_empty() {
                shared.phase.store(5, Ordering::Release);
                if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
                    for landing in retired {
                        bank.complete_decode_landing_deferred(landing);
                    }
                } else {
                    for landing in retired {
                        let _ = landing.release_transport(&shared.transport);
                    }
                }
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
        if land_gate.signalled(cursor).unwrap_or(false) {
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
        let slot = ((cursor - 1) as usize) % slot_count;
        let ready_words = match shared.transport.decode_ready_slot_words(slot) {
            Ok(w) => w,
            Err(err) => {
                let mut state = shared.state.lock().expect("decode reactor state");
                state.errors.entry(cursor).or_insert(err);
                shared.closed.store(true, Ordering::SeqCst);
                shared.cv.notify_all();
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

            // Harvest any completed prior landings to fold into this layer's residency lock.
            if let Ok(raw_completed) = completed_gen.current() {
                let submitted_now = shared.submitted_gen.load(Ordering::Acquire);
                completed_u64 = unwrap_completed_gen(completed_u64, raw_completed, submitted_now);
            }
            let done_now = completed_u64;
            let prev_landings: Vec<DecodeLanding> = {
                let mut state = shared.state.lock().expect("decode reactor state");
                let mut list = Vec::new();
                while state
                    .pending_landings
                    .front()
                    .is_some_and(|(gen, _)| *gen <= done_now)
                {
                    if let Some((_, landing)) = state.pending_landings.pop_front() {
                        list.push(landing);
                    }
                }
                list
            };

            let host_sig_at = std::cell::Cell::new(None::<Instant>);
            let sig_done_at = std::cell::Cell::new(None::<Instant>);
            let outcome: Result<DecodeLanding, String> = (|| {
                let bank = shared
                    .bank
                    .get()
                    .and_then(Weak::upgrade)
                    .ok_or_else(|| "decode reactor bank dropped while flight active".to_string())?;
                shared.phase.store(3, Ordering::Release);
                let landing = bank.land_decode_misses_unified(
                    layer,
                    sequence,
                    rows,
                    prev_landings,
                    mask_hits_back,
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
                Ok(landing)
            })();

            let mut state = shared.state.lock().expect("decode reactor state");
            match outcome {
                Ok(landing) => {
                    state.pending_landings.push_back((cursor, landing));
                }
                Err(err) => {
                    // Always raise BOTH `land_gate` and `file_gate` on error so
                    // `DecodeBack_Host` and `DecodeBack_File` on the GPU compute
                    // stream never deadlock on `WAIT_VALUE_32`.
                    let _ = land_gate.signal(cursor);
                    let _ = file_gate.signal(cursor);
                    state.errors.entry(cursor).or_insert(err);
                }
            }
            state.settled_gen = state.settled_gen.max(cursor);
            prev_gen = cursor;
            prev_is_reactor = true;
            prev_had_file = had_file;
            prev_mask_hits_back = mask_hits_back;
            prev_sig_at = sig_done_at.get().or_else(|| Some(Instant::now()));
            prev_gate_open_at = None;
            prev_completed_at = None;
            cursor += 1;
            shared.cv.notify_all();
        } else if land_gate.signalled(cursor).unwrap_or(false) {
            // Fast path: `routed_stage_host(cursor)` self-gated on GPU (`flags == 0`).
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
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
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

    /// Adaptive wait budgets scale directly with measured `t_layer_compute`
    /// and never use hardcoded spin/sleep constants.
    #[test]
    fn adaptive_wait_scales_with_measured_layer_compute() {
        let transport = ExpertTransport::new(None);
        let shared = ReactorShared {
            submitted_gen: AtomicU64::new(0),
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
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        };
        assert_eq!(shared.spin_budget(), Duration::ZERO);
        assert_eq!(shared.poll_quantum(), Duration::from_micros(1));

        // Observe a 400 µs GPU layer compute time.
        shared.observe_layer_compute(Duration::from_micros(400));
        assert_eq!(shared.spin_budget(), Duration::from_micros(100));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));

        assert_eq!(crate::experts::transport::decode_source_slots_for(2, 2), 4);
        assert_eq!(crate::experts::transport::decode_source_slots_for(4, 2), 8);
        assert_eq!(crate::experts::transport::decode_source_slots_for(48, 2), 8);
        assert_eq!(crate::experts::transport::decode_source_slots_for(96, 9), 8);
        assert_eq!(crate::experts::transport::decode_source_slots_for(0, 0), 1);

        shared.observe_layer_compute(Duration::from_secs(2));
        shared.observe_layer_compute(Duration::from_micros(400));
        assert_eq!(shared.spin_budget(), Duration::from_micros(100));
        assert_eq!(shared.poll_quantum(), Duration::from_micros(20));

        // Sustained 2 ms inter-layer gaps (e.g. PCIe ce_tail + DecodeBack)
        // must cap spin_budget at 200 µs and poll_quantum at 20 µs.
        shared.observe_layer_compute(Duration::from_millis(2));
        shared.observe_layer_compute(Duration::from_millis(2));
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
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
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
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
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
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(3),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 2,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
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
}
