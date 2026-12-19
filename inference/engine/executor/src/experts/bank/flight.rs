//! Single-owner generation/slot flight contract and executable wave mode
//! for unified 3-tier streamed decode (`DecodeFront -> DMA -> DecodeBack`).
//!
//! This module is the sole authority for:
//! 1. **Producer/consumer source-table port semantics** ([`UnifiedDecodeFlight`]):
//!    - `front_sources`: device-VRAM mirror (`front_sources_dev`) on discrete
//!      backends so `routed_route_streamed`, `DecodeHits` (`late == 2`), and
//!      `routed_down_project` run strictly in GPU L2/VRAM.
//!    - `front_sources_host`: host-mapped pinned snapshot written by
//!      `routed_stage_host` ONLY when waking `DecodeReactor` for DMA/file work
//!      (`READY_FLAG_FILE_PENDING | READY_FLAG_CE_DMA`), ordered before
//!      `__threadfence_system()` + `st.release.sys` of `READY_RING_READY_GEN`.
//!    - `back_sources`: Wave 1 (`DecodeBack_Host` / unmasked `back_sources_dev`).
//!    - `file_sources`: Wave 2 (`DecodeBack_File` when `FlightMode::SplitWave`,
//!      reusing Wave 1 VRAM slots after `host_done`) or misses-only VRAM sources
//!      (`late == 3` when `FlightMode::SingleWave`, eliminating `late == 4`).
//!    - `ready_slot`: per-slot host-mapped descriptor header published by
//!      `routed_stage_host` and consumed by `DecodeReactor`.
//! 2. **Executable per-flight wave mode & hardware gates** ([`FlightMode`],
//!    [`FlightGates`]): directly drives `ready_slot` gate binding, zero-DMA
//!    signaling, Wave 1 `host_done` reclamation, and final-gate observation —
//!    propagating every timeline error rather than swallowing it.
//! 3. **Monotonic generation & ring-slot ownership** ([`FlightSlotRing`]):
//!    enforces wrap-safe completion retirement (`unwrap_completed_gen`),
//!    slot reuse strictly gated on `Ok(true)` from `completed_gen.reached`,
//!    and atomic cancellation of failed partial issues without clobbering
//!    live slots.

use seismic::{Device, Tensor, Timeline};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Bound per-flight tensors and timeline handles for one unified streamed
/// decode block (`RunStage::Whole` on `Placer::Tier` backends with async tier DMA).
pub(crate) struct UnifiedDecodeFlight {
    pub front_sources: Tensor,
    pub front_sources_host: Tensor,
    pub back_sources: Tensor,
    pub file_sources: Tensor,
    pub ready_slot: Tensor,
    /// Boundary-parked (`!parks_in_kernels`, Vulkan) `DecodeFront` completion
    /// timeline signalled immediately before `land_gate`: proves `DecodeFront`
    /// and its trailing `SHADER_WRITE -> HOST_READ` barrier have completed
    /// before `DecodeReactor` reads `ready_slot`, `front_sources_host`, or
    /// exposes `file` to `Look::look`. `None` on in-kernel-parked backends (CUDA).
    pub front_done: Option<Timeline<seismic::timeline::Reached>>,
    pub land_gate: Timeline<seismic::timeline::Gate>,
    pub host_done: Timeline<seismic::timeline::Reached>,
    pub file_gate: Timeline<seismic::timeline::Gate>,
    pub completed_gen: Timeline<seismic::timeline::Reached>,
    pub gen: u64,
}

/// Executable wave structure of one unified streamed decode flight.
/// Directly drives descriptor binding, zero-DMA gate signaling, Wave 1
/// `host_done` reclamation, and final-gate completion tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlightMode {
    /// Single-wave `DecodeBack` (`late == 3` reading misses-only `file_sources_dev`):
    /// `land_gate` -> `DecodeBack` -> `completed_gen`.
    SingleWave,
    /// Bounded two-wave split-hits:
    /// `land_gate` -> `DecodeBack_Host` -> `host_done` -> Wave 2 reclaiming
    /// Wave 1 VRAM slots -> `file_gate` -> `DecodeBack_File` -> `completed_gen`.
    SplitWave,
}

impl FlightMode {
    pub(crate) const fn from_mask_hits_back(mask_hits_back: bool) -> Self {
        if mask_hits_back {
            Self::SplitWave
        } else {
            Self::SingleWave
        }
    }

    pub(crate) const fn mask_hits_word(self) -> i32 {
        match self {
            Self::SingleWave => 0,
            Self::SplitWave => 1,
        }
    }

    /// Device address of `file_gate` written into `READY_RING_FILE_GATE_ADDR`
    /// (`0` for single-wave flights or backends without device-addressable gates).
    pub(crate) const fn file_gate_dev_addr(self, gates: &FlightGates) -> u64 {
        match self {
            Self::SingleWave => 0,
            Self::SplitWave => gates.file_gate_dev_addr,
        }
    }

    /// The final GPU-side gate whose opening releases the last `DecodeBack`
    /// pass of this flight.
    pub(crate) fn final_gate<'a>(
        self,
        gates: &'a FlightGates,
    ) -> &'a Timeline<seismic::timeline::Gate> {
        match self {
            Self::SingleWave => &gates.land_gate,
            Self::SplitWave => &gates.file_gate,
        }
    }

    /// Whether host wait latency finishes when Wave 1 (`land_gate`) opens.
    pub(crate) const fn completes_host_wait_on_wave1(self) -> bool {
        matches!(self, Self::SingleWave)
    }

    /// Signal the gate(s) required on the successful zero-DMA fast path
    /// (Vulkan `flags == 0` / `CPU_SITED`-only), propagating any timeline error.
    pub(crate) fn signal_zero_dma(self, gates: &FlightGates, gen: u64) -> Result<(), String> {
        signal_zero_dma_with(
            self,
            gen,
            |g| {
                gates
                    .land_gate
                    .signal(g)
                    .map_err(|err| format!("land_gate signal failed for gen {g}: {err}"))
            },
            |g| {
                gates
                    .file_gate
                    .signal(g)
                    .map_err(|err| format!("file_gate signal failed for gen {g}: {err}"))
            },
        )
    }

    /// Wait until Wave 1 (`DecodeBack_Host`) has signaled `host_done >= gen`,
    /// proving every Wave 1 VRAM slot has zero remaining GPU readers and is
    /// safe to reclaim and reuse for Wave 2 (`file_sources`).
    pub(crate) fn wait_wave1_release(
        self,
        gates: &FlightGates,
        gen: u64,
        spin_budget: Duration,
        is_ended: impl Fn() -> bool,
    ) -> Result<(), String> {
        match self {
            Self::SplitWave => gates.wait_host_done(gen, spin_budget, is_ended),
            Self::SingleWave => {
                Err(format!("invariant violated: wait_wave1_release called on SingleWave gen {gen}"))
            }
        }
    }
}

/// Signal the gate(s) for `mode` on the successful zero-DMA path, propagating
/// errors from either gate rather than discarding them.
pub(crate) fn signal_zero_dma_with(
    mode: FlightMode,
    gen: u64,
    signal_land: impl FnOnce(u64) -> Result<(), String>,
    signal_file: impl FnOnce(u64) -> Result<(), String>,
) -> Result<(), String> {
    signal_land(gen)?;
    if mode == FlightMode::SplitWave {
        signal_file(gen)?;
    }
    Ok(())
}

/// Hardware timeline handles owned by one unified streamed decode bank.
#[derive(Clone)]
pub(crate) struct FlightGates {
    /// Boundary-parked (`!parks_in_kernels`, Vulkan) `DecodeFront` completion
    /// timeline signalled on `DecodeFront`'s existing submission right before
    /// `land_gate`. `None` on in-kernel-parked backends (CUDA), where
    /// `__threadfence_system()` + `st.release.sys` orders host visibility.
    pub front_done: Option<Timeline<seismic::timeline::Reached>>,
    pub land_gate: Timeline<seismic::timeline::Gate>,
    pub land_gate_dev_addr: u64,
    pub host_done: Timeline<seismic::timeline::Reached>,
    pub file_gate: Timeline<seismic::timeline::Gate>,
    pub file_gate_dev_addr: u64,
    pub completed_gen: Timeline<seismic::timeline::Reached>,
}

impl FlightGates {
    /// Allocate the hardware timelines for `device`. Backends that expose
    /// device-addressable 32-bit gate words (CUDA) enable GPU self-gating;
    /// boundary-parked backends (`!parks_in_kernels`, Vulkan) additionally
    /// allocate `front_done` so `DecodeReactor` waits for `DecodeFront`'s
    /// submission and trailing host-read barrier before reading `ready_slot`
    /// or `front_sources_host`.
    pub(crate) fn new(device: &Device) -> Result<Self, String> {
        let front_done = (!device.backend().parks_in_kernels())
            .then(|| {
                Timeline::<seismic::timeline::Reached>::new(device)
                    .map_err(|err| format!("failed to create decode front_done timeline: {err}"))
            })
            .transpose()?;
        let land_gate = Timeline::<seismic::timeline::Gate>::new(device)
            .map_err(|err| format!("failed to create decode land gate timeline: {err}"))?;
        let land_gate_dev_addr = land_gate.device_address().unwrap_or(0);
        let host_done = Timeline::<seismic::timeline::Reached>::new(device)
            .map_err(|err| format!("failed to create decode host_done timeline: {err}"))?;
        let file_gate = Timeline::<seismic::timeline::Gate>::new(device)
            .map_err(|err| format!("failed to create decode file gate timeline: {err}"))?;
        let file_gate_dev_addr = file_gate.device_address().unwrap_or(0);
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(device)
            .map_err(|err| format!("failed to create decode completed_gen timeline: {err}"))?;
        Ok(Self {
            front_done,
            land_gate,
            land_gate_dev_addr,
            host_done,
            file_gate,
            file_gate_dev_addr,
            completed_gen,
        })
    }

    #[cfg(test)]
    pub(crate) fn with_front_done(device: &Device) -> Result<Self, String> {
        let mut gates = Self::new(device)?;
        if gates.front_done.is_none() {
            gates.front_done = Some(
                Timeline::<seismic::timeline::Reached>::new(device)
                    .map_err(|err| format!("failed to create decode front_done timeline: {err}"))?,
            );
        }
        Ok(gates)
    }

    /// Best-effort unblock of BOTH `land_gate` and `file_gate` after a terminal
    /// flight error has already been recorded, so the GPU compute stream never
    /// deadlocks on `WAIT_VALUE_32`.
    pub(crate) fn signal_error_unblock(&self, gen: u64) {
        let _ = self.land_gate.signal(gen);
        let _ = self.file_gate.signal(gen);
    }

    /// Wait until GPU `DecodeBack_Host(gen)` has signaled `host_done >= gen`,
    /// proving every Wave 1 VRAM demand slot has zero remaining GPU readers and
    /// is safe to reclaim and reuse for Wave 2 (`file_sources`). Propagates any
    /// timeline query error instead of authorizing reclamation.
    pub(crate) fn wait_host_done(
        &self,
        gen: u64,
        spin_budget: Duration,
        is_ended: impl Fn() -> bool,
    ) -> Result<(), String> {
        wait_host_done_with(
            gen,
            spin_budget,
            is_ended,
            || {
                self.host_done
                    .reached(gen)
                    .map_err(|err| format!("host_done timeline query failed for gen {gen}: {err}"))
            },
            || self.host_done.current().unwrap_or(0),
        )
    }
}

/// Core polling loop for `host_done` that propagates timeline query errors
/// instead of treating a failed query as reached.
pub(crate) fn wait_host_done_with(
    gen: u64,
    spin_budget: Duration,
    is_ended: impl Fn() -> bool,
    mut check_reached: impl FnMut() -> Result<bool, String>,
    current_for_warn: impl Fn() -> u64,
) -> Result<(), String> {
    const YIELD_LIMIT: u32 = 64;
    let started = Instant::now();
    let mut yields = 0u32;
    let mut warned = false;
    loop {
        if check_reached()? {
            return Ok(());
        }
        if is_ended() {
            return Err("serving ended while waiting for Wave 1 host_done".to_string());
        }
        let elapsed = started.elapsed();
        if elapsed < spin_budget {
            std::hint::spin_loop();
        } else {
            if !warned && elapsed >= Duration::from_secs(5) {
                warned = true;
                tracing::warn!(
                    gen,
                    host_done = current_for_warn(),
                    elapsed_s = elapsed.as_secs_f64(),
                    "FlightGates::wait_host_done stalled >5s waiting for Wave 1 DecodeBack_Host"
                );
            }
            if yields < YIELD_LIMIT {
                yields += 1;
                std::thread::yield_now();
            } else {
                let pause = if elapsed >= Duration::from_millis(5) {
                    Duration::from_micros(500)
                } else {
                    Duration::from_micros(100)
                };
                std::thread::sleep(pause);
            }
        }
    }
}

/// Unwrap a hardware timeline `current()` reading into a monotonic 64-bit
/// generation in `[prev_completed, submitted]`, handling both full 64-bit
/// timelines (Vulkan/Metal/CPU) and 32-bit low-word wrapping timelines (CUDA).
pub(crate) fn unwrap_completed_gen(prev_completed: u64, raw_current: u64, submitted: u64) -> u64 {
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

/// Single owner of monotonic flight generations and ring-slot reuse safety.
pub(crate) struct FlightSlotRing {
    next_gen: AtomicU64,
    slot_last_gen: Box<[AtomicU64]>,
    slot_direct_tier: Box<[AtomicBool]>,
    slot_mask_hits: Box<[AtomicBool]>,
    slot_needs_pace: Box<[AtomicBool]>,
    /// Packed `(submitted_gen << 2) | (u64::from(submitted_needs_pace) << 1) | u64::from(submitted_mask_hits)`.
    ///
    /// Binding `mask_hits_back` and `needs_pace` atomically to `submitted_gen`
    /// prevents ring-slot aliasing when a later uncommitted flight overwrites
    /// the same ring slot without advancing `submitted_gen`.
    submitted_state: AtomicU64,
}

impl FlightSlotRing {
    pub(crate) fn new(slot_count: usize) -> Self {
        let slot_count = slot_count.max(1);
        Self {
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..slot_count).map(|_| AtomicU64::new(0)).collect(),
            slot_direct_tier: (0..slot_count).map(|_| AtomicBool::new(false)).collect(),
            slot_mask_hits: (0..slot_count).map(|_| AtomicBool::new(false)).collect(),
            slot_needs_pace: (0..slot_count).map(|_| AtomicBool::new(false)).collect(),
            submitted_state: AtomicU64::new(0),
        }
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.slot_last_gen.len()
    }

    pub(crate) fn slot_for(&self, gen: u64) -> usize {
        ((gen - 1) as usize) % self.slot_last_gen.len()
    }

    pub(crate) fn allocate_generation(&self) -> (u64, usize) {
        let gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
        (gen, self.slot_for(gen))
    }

    pub(crate) fn prev_gen_in_slot(&self, slot: usize) -> u64 {
        self.slot_last_gen[slot].load(Ordering::Acquire)
    }

    /// Whether `slot` has no live GPU reader: either unused (`prev_gen == 0`)
    /// or `completed_gen` has reached `prev_gen`. Propagates timeline errors
    /// so a failed query never authorizes reusing a live ring slot.
    pub(crate) fn slot_reusable(
        &self,
        slot: usize,
        completed_gen: &Timeline<seismic::timeline::Reached>,
    ) -> Result<bool, String> {
        self.slot_reusable_with(slot, |prev| {
            completed_gen
                .reached(prev)
                .map_err(|err| format!("completed_gen timeline query failed for gen {prev}: {err}"))
        })
    }

    pub(crate) fn slot_reusable_with(
        &self,
        slot: usize,
        check_reached: impl FnOnce(u64) -> Result<bool, String>,
    ) -> Result<bool, String> {
        let prev = self.prev_gen_in_slot(slot);
        if prev == 0 {
            return Ok(true);
        }
        check_reached(prev)
    }

    /// Record `gen` and its graph-emitted `direct_tier` / `mask_hits_back` /
    /// `needs_pace` contract as the live owner of `slot`. Caller MUST have
    /// verified [`Self::slot_reusable`] returned `Ok(true)` and completed all
    /// fallible lookups first.
    pub(crate) fn publish_slot(
        &self,
        slot: usize,
        gen: u64,
        direct_tier: bool,
        mask_hits_back: bool,
        needs_pace: bool,
    ) {
        self.slot_direct_tier[slot].store(direct_tier, Ordering::Release);
        self.slot_mask_hits[slot].store(mask_hits_back, Ordering::Release);
        self.slot_needs_pace[slot].store(needs_pace, Ordering::Release);
        self.slot_last_gen[slot].store(gen, Ordering::Release);
    }

    pub(crate) fn slot_direct_tier(&self, slot: usize) -> bool {
        self.slot_direct_tier[slot].load(Ordering::Acquire)
    }

    /// Used only after the ready generation has been acquired. Check the
    /// host-side contract, independent of the flags written by the device.
    pub(crate) fn unpaced_stage(&self, slot: usize, generation: u64) -> bool {
        self.slot_last_gen[slot].load(Ordering::Acquire) == generation
            && generation != 0
            && !self.slot_direct_tier[slot].load(Ordering::Acquire)
            && !self.slot_needs_pace[slot].load(Ordering::Acquire)
    }

    /// Release `gen`'s slot reservation if and only if `gen` is still the
    /// slot's published owner (never clobbers a live prior or newer flight).
    pub(crate) fn release_cancelled_slot(&self, gen: u64) -> bool {
        if gen == 0 {
            return false;
        }
        let slot = self.slot_for(gen);
        let released = self.slot_last_gen[slot]
            .compare_exchange(gen, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if released {
            self.slot_direct_tier[slot].store(false, Ordering::Release);
            self.slot_mask_hits[slot].store(false, Ordering::Release);
            self.slot_needs_pace[slot].store(false, Ordering::Release);
        }
        released
    }

    pub(crate) fn commit(&self, gen: u64) {
        assert!(
            gen < (1u64 << 62),
            "flight generation exceeds 62-bit packed submitted state"
        );
        let (mask_hits, needs_pace) = if gen > 0 {
            let slot = self.slot_for(gen);
            (
                self.slot_mask_hits[slot].load(Ordering::Acquire),
                self.slot_needs_pace[slot].load(Ordering::Acquire),
            )
        } else {
            (false, false)
        };
        let packed = (gen << 2) | (u64::from(needs_pace) << 1) | u64::from(mask_hits);
        self.submitted_state.fetch_max(packed, Ordering::SeqCst);
    }

    pub(crate) fn submitted(&self, order: Ordering) -> u64 {
        self.submitted_state.load(order) >> 2
    }

    /// Atomically return `(submitted_gen, submitted_mask_hits, submitted_needs_pace)`
    /// for the highest committed flight without consulting any reusable ring slot.
    pub(crate) fn submitted_with_flags(&self, order: Ordering) -> (u64, bool, bool) {
        let packed = self.submitted_state.load(order);
        (packed >> 2, (packed & 1) != 0, (packed & 2) != 0)
    }

    pub(crate) fn next_gen_peek(&self) -> u64 {
        self.next_gen.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_test_state(&self, next_gen: u64, submitted_gen: u64) {
        self.next_gen.store(next_gen, Ordering::Release);
        let (mask_hits, needs_pace) = if submitted_gen > 0 {
            let slot = self.slot_for(submitted_gen);
            (
                self.slot_mask_hits[slot].load(Ordering::Acquire),
                self.slot_needs_pace[slot].load(Ordering::Acquire),
            )
        } else {
            (false, false)
        };
        self.submitted_state.store(
            (submitted_gen << 2) | (u64::from(needs_pace) << 1) | u64::from(mask_hits),
            Ordering::Release,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::transport::make_decode_dma_transport;
    use magnitude_kernels::constants;

    /// Combined single-owner discriminator test:
    /// Exercises ONE captured ring slot (`slot_count == 1`) across:
    ///   1. Hit-only flight (gen 1, zero DMA, `front_sources_host` untouched)
    ///   2. Mixed host + file misses exceeding one wave (gen 2, bounded 2-wave
    ///      `DecodeBack_Host -> host_done -> DecodeBack_File` with delayed
    ///      consumer proving Wave 1 slots are never reused before `host_done`
    ///      and slot 0 is never reused before `completed_gen`, zero overflow,
    ///      peak slots strictly within admitted staging)
    ///   3. Failed partial issue (`release_cancelled_slot`) while slot 0 is
    ///      still live (must NOT clobber gen 2) and after `completed_gen`
    ///      (cleanly releases gen 4 so gen 5 reuses slot 0)
    ///   4. Hit-only flight again (gen 5, same slot 0, zero stale misses)
    ///   5. 32-bit CUDA generation wrap (`0xFFFF_FFFE -> 0x1_0000_0002`)
    #[test]
    fn unified_flight_owner_hit_multiwave_hit_with_delayed_consumer_wrap_and_failed_issue() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).expect("discover devices"),
            seismic::BackendName::Cpu,
        )
        .expect("CPU device");
        let gates = FlightGates::new(&device).expect("flight gates");
        let ring = FlightSlotRing::new(1);
        let (transport, _file, _events) = make_decode_dma_transport(4, 2);
        let front = transport.front_sources_words(0);
        let back = transport.back_sources_words(0);
        let file_src = transport.file_sources_words(0);

        // Verify executable FlightMode drives gate selection & descriptor words.
        assert_eq!(FlightMode::from_mask_hits_back(false), FlightMode::SingleWave);
        assert_eq!(FlightMode::from_mask_hits_back(true), FlightMode::SplitWave);
        assert_eq!(FlightMode::SingleWave.mask_hits_word(), 0);
        assert_eq!(FlightMode::SplitWave.mask_hits_word(), 1);
        assert_eq!(FlightMode::SingleWave.file_gate_dev_addr(&gates), 0);
        assert!(FlightMode::SingleWave.completes_host_wait_on_wave1());
        assert!(!FlightMode::SplitWave.completes_host_wait_on_wave1());
        assert!(FlightMode::SingleWave
            .wait_wave1_release(&gates, 1, Duration::ZERO, || false)
            .is_err());

        // --- Flight 1: Hit-only (gen 1, slot 0) ---
        let (gen1, slot1) = ring.allocate_generation();
        assert_eq!((gen1, slot1), (1, 0));
        assert!(ring.slot_reusable(slot1, &gates.completed_gen).unwrap());
        ring.publish_slot(slot1, gen1, false, false, true);
        ring.commit(gen1);
        // While gen 1 is in flight, slot 0 MUST NOT be reusable.
        assert!(!ring.slot_reusable(slot1, &gates.completed_gen).unwrap());
        // Hit-only zero-DMA signal and completion.
        FlightMode::SplitWave.signal_zero_dma(&gates, gen1).unwrap();
        gates.completed_gen.reach(gen1).unwrap();
        assert!(ring.slot_reusable(slot1, &gates.completed_gen).unwrap());

        // --- Flight 2: Mixed host misses exceeding one wave (gen 2, SAME slot 0) ---
        let (gen2, slot2) = ring.allocate_generation();
        assert_eq!((gen2, slot2), (2, 0));
        assert!(ring.slot_reusable(slot2, &gates.completed_gen).unwrap());
        ring.publish_slot(slot2, gen2, false, false, true);
        ring.commit(gen2);
        assert!(!ring.slot_reusable(slot2, &gates.completed_gen).unwrap());

        // 8 unique host-RAM misses across 8 choices (2 rows x K=4), with only
        // `stage_slots` (4) VRAM slots available and 0 Directory Free slots,
        // forcing bounded 2-wave execution (4 in Wave 1 -> host_done -> 4 in Wave 2).
        let stage_slots = 4usize;
        let unique_misses = 8usize;
        let total_choices = 8usize;
        let site_base = (constants::SOURCE_SITE as usize) * total_choices;
        for c in 0..total_choices {
            let word = if c < unique_misses { -2 - (c as i32) } else { 0 };
            front.store(c, word);
            front.store(site_base + c, -1);
            back.store(c, if c < unique_misses { word } else { -1 });
            back.store(site_base + c, -1);
            file_src.store(c, 99); // poison to verify overwrite
        }

        // Delayed GPU consumer thread: waits for `land_gate >= 2`, sleeps 5ms
        // simulating `DecodeBack_Host` reading Wave 1 slots, then signals `host_done = 2`.
        let consumer_gates = gates.clone();
        let consumer_released_host_done =
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let consumer_flag = std::sync::Arc::clone(&consumer_released_host_done);
        let consumer = std::thread::spawn(move || {
            while !consumer_gates.land_gate.signalled(gen2).unwrap_or(false) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(5));
            consumer_flag.store(true, Ordering::Release);
            consumer_gates.host_done.reach(gen2).unwrap();
        });

        let landing = transport
            .land_decode_misses_slot(
                0,
                0,
                2,
                2,
                true,
                slot2,
                None,
                true,
                true,
                false,
                |_g, tiers, _, _nonblocking| {
                    vec![
                        crate::experts::directory::DemandSlotClaim::Overflow { staged: None };
                        tiers.len()
                    ]
                },
                |_aborted| {},
                || {},
                || {},
                || false,
                |_, _, _, _| {},
                |_own, _joined| gates.land_gate.signal(gen2).map_err(|e| e.to_string()),
                || {
                    FlightMode::SplitWave.wait_wave1_release(
                        &gates,
                        gen2,
                        Duration::from_micros(50),
                        || false,
                    )?;
                    assert!(
                        consumer_released_host_done.load(Ordering::Acquire),
                        "Wave 2 must not proceed before delayed consumer signals host_done"
                    );
                    Ok(())
                },
            )
            .expect("multi-wave flight 2");
        consumer.join().unwrap();
        gates.file_gate.signal(gen2).unwrap();

        assert_eq!(
            landing.census.dma_overflow, 0,
            "bounded 2-wave reuse must eliminate overflow"
        );
        assert_eq!(landing.census.dma_landed, unique_misses as u64);
        let mut wave1 = 0usize;
        let mut wave2 = 0usize;
        for c in 0..unique_misses {
            let b = back.load(c);
            let f = file_src.load(c);
            assert!((b >= 0 && f == -1) || (b == -1 && f >= 0));
            if b >= 0 {
                wave1 += 1;
            } else {
                wave2 += 1;
            }
        }
        assert_eq!(
            wave1, stage_slots,
            "Wave 1 peak slots bounded by admitted stage_slots"
        );
        assert_eq!(
            wave2,
            unique_misses - stage_slots,
            "Wave 2 reuses Wave 1 slots"
        );

        // --- Failed partial issue while gen 2's DecodeBack_File is STILL LIVE ---
        assert!(!ring.slot_reusable(slot2, &gates.completed_gen).unwrap());
        let (gen3_failed, slot3) = ring.allocate_generation();
        assert_eq!((gen3_failed, slot3), (3, 0));
        // Cancelling gen 3 before publish MUST NOT clobber live gen 2 on slot 0!
        assert!(!ring.release_cancelled_slot(gen3_failed));
        assert_eq!(ring.prev_gen_in_slot(0), gen2);
        assert!(!ring.slot_reusable(0, &gates.completed_gen).unwrap());

        // Final reader finishes (`completed_gen = gen2`): slot 0 becomes reusable!
        gates.completed_gen.reach(gen2).unwrap();
        assert!(ring.slot_reusable(0, &gates.completed_gen).unwrap());
        let _ = landing.release_transport(&transport);

        // Failed partial issue AFTER publish (e.g. submit refusal) cleanly releases slot 0.
        let (gen4_failed, slot4) = ring.allocate_generation();
        assert_eq!((gen4_failed, slot4), (4, 0));
        ring.publish_slot(slot4, gen4_failed, true, true, false);
        assert!(ring.slot_direct_tier(slot4));
        assert!(ring.release_cancelled_slot(gen4_failed));
        assert!(!ring.slot_direct_tier(slot4));
        assert_eq!(ring.prev_gen_in_slot(0), 0);
        assert!(ring.slot_reusable(0, &gates.completed_gen).unwrap());

        // --- Flight 3: Hit-only again on SAME slot 0 (gen 5) ---
        let (gen5, slot5) = ring.allocate_generation();
        assert_eq!((gen5, slot5), (5, 0));
        ring.publish_slot(slot5, gen5, false, true, true);
        ring.commit(gen5);
        for c in 0..total_choices {
            front.store(c, (c % 4) as i32);
            back.store(c, (c % 4) as i32);
            file_src.store(c, -1);
        }
        FlightMode::SplitWave.signal_zero_dma(&gates, gen5).unwrap();
        gates.completed_gen.reach(gen5).unwrap();
        assert!(ring.slot_reusable(slot5, &gates.completed_gen).unwrap());
        for c in 0..total_choices {
            assert_eq!(
                file_src.load(c),
                -1,
                "hit-only reuse must leave zero stale misses"
            );
        }

        // --- 32-bit CUDA generation wrap ---
        let prev = 0x0000_0000_FFFF_FFFEu64;
        let submitted = 0x0000_0001_0000_0005u64;
        assert_eq!(
            unwrap_completed_gen(prev, 2, submitted),
            0x0000_0001_0000_0002
        );
        assert_eq!(unwrap_completed_gen(prev, 0xFFFF_FFFD, submitted), prev);
        assert_eq!(unwrap_completed_gen(10, 15, 20), 15);
    }

    /// Discriminator test: failed `completed_gen` or `host_done` timeline
    /// queries MUST propagate an error and NEVER authorize ring-slot reuse
    /// or Wave 1 VRAM reclamation, and a failed second gate (`file_gate`)
    /// signal on the zero-DMA path MUST propagate an error.
    #[test]
    fn timeline_query_and_second_gate_signal_failures_never_silently_succeed() {
        let ring = FlightSlotRing::new(1);
        let (gen1, slot0) = ring.allocate_generation();
        ring.publish_slot(slot0, gen1, false, false, true);

        // 1. Failed `completed_gen` query must refuse ring reuse and keep slot leased.
        let reuse_err = ring
            .slot_reusable_with(slot0, |prev| {
                Err(format!("injected completed_gen fault on gen {prev}"))
            })
            .unwrap_err();
        assert!(reuse_err.contains("injected completed_gen fault on gen 1"));
        assert_eq!(
            ring.prev_gen_in_slot(slot0),
            gen1,
            "failed query must leave slot leased to gen 1"
        );

        // 2. Failed `host_done` query must refuse Wave 1 reclamation.
        let host_done_err = wait_host_done_with(
            gen1,
            Duration::ZERO,
            || false,
            || Err("injected host_done fault".to_string()),
            || 0,
        )
        .unwrap_err();
        assert!(host_done_err.contains("injected host_done fault"));

        // 3. Failed second gate (`file_gate`) signal on SplitWave zero-DMA path
        //    must propagate error; SingleWave does not signal `file_gate`.
        let mut land_signalled = false;
        let second_gate_err = signal_zero_dma_with(
            FlightMode::SplitWave,
            gen1,
            |_| {
                land_signalled = true;
                Ok(())
            },
            |_| Err("injected file_gate signal fault".to_string()),
        )
        .unwrap_err();
        assert!(land_signalled);
        assert!(second_gate_err.contains("injected file_gate signal fault"));

        // SingleWave succeeds without invoking `file_gate`.
        signal_zero_dma_with(
            FlightMode::SingleWave,
            gen1,
            |_| Ok(()),
            |_| Err("single-wave must not touch file_gate".to_string()),
        )
        .unwrap();
    }

    /// Regression for ring-slot aliasing on uncommitted flights: when a
    /// `SingleWave` flight (`gen = 2`, `slot = 1`, `mask_hits_back = false`)
    /// commits and completes, and a later `SplitWave` flight (`gen = 4`, same
    /// `slot = 1`, `mask_hits_back = true`) publishes into slot 1 but exits
    /// without `commit()` or `cancel()` (e.g. `FailedRankDisposition::Uncertain`),
    /// `submitted_with_mask_hits` MUST still report `(2, false)` so the next
    /// `prepare_flight` never spins on `file_gate.signalled(2)`.
    #[test]
    fn submitted_mask_hits_is_bound_to_committed_gen_across_ring_slot_aliasing() {
        let ring = FlightSlotRing::new(2);
        let (gen1, slot1) = ring.allocate_generation();
        assert_eq!((gen1, slot1), (1, 0));
        ring.publish_slot(slot1, gen1, false, true, true);
        ring.commit(gen1);
        assert_eq!(ring.submitted_with_flags(Ordering::Acquire), (1, true, true));

        let (gen2, slot2) = ring.allocate_generation();
        assert_eq!((gen2, slot2), (2, 1));
        ring.publish_slot(slot2, gen2, true, false, false);
        ring.commit(gen2);
        assert_eq!(ring.submitted_with_flags(Ordering::Acquire), (2, false, false));

        let (gen3, slot3) = ring.allocate_generation();
        assert_eq!((gen3, slot3), (3, 0));
        let (gen4, slot4) = ring.allocate_generation();
        assert_eq!((gen4, slot4), (4, 1));
        // Overwrite slot 1 with an uncommitted SplitWave flight (`mask_hits_back = true, needs_pace = true`).
        ring.publish_slot(slot4, gen4, false, true, true);
        assert_eq!(
            ring.submitted_with_flags(Ordering::Acquire),
            (2, false, false),
            "uncommitted slot-aliasing flight must not mutate committed wave/pace mode"
        );

        // Committing a higher generation updates generation, wave mode, and pace mode atomically.
        let (gen5, slot5) = ring.allocate_generation();
        assert_eq!((gen5, slot5), (5, 0));
        ring.publish_slot(slot5, gen5, false, true, true);
        ring.commit(gen5);
        assert_eq!(ring.submitted_with_flags(Ordering::Acquire), (5, true, true));

        // Stale out-of-order commit never downgrades packed submitted state.
        ring.commit(gen2);
        assert_eq!(ring.submitted_with_flags(Ordering::Acquire), (5, true, true));
    }
}
