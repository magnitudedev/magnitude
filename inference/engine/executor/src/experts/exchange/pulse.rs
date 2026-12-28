//! The host's pulse (streaming_words.seismic's SLOT_PULSE): the proof a
//! spinning wait reads that its host lives. Metal never ends a dead
//! process's running kernel, so a wait whose pulse stands still for
//! PULSE_SPINS spins ends as on its failure.
//!
//! Each load has one ([`Pulse`], its steps': `Steps::pulse`), and every
//! table of the load's exchange ([`super::ExchangeTable`]) joins it as it is made:
//! no table a device can wait on goes unpulsed. Its thread advances every
//! live table's pulse every PULSE_MS, from the first table's making until
//! the last drops. A wait ends only once its pulse stood still for its
//! patience, PULSE_SPINS spins at its device's own cost of a spin (longer
//! across a discrete device's bus, whose spins read host memory over it),
//! at least the least patience (PULSE_SPINS spins at the fastest spin
//! measured, 105 ms),
//! so a beat that comes later than that less one period ([`late`]: the
//! host starved, a loaded machine) is the only way a live host's wait can
//! end before its answer: it is counted ([`Pulse::late_beats`]), and a wait
//! that does end so stores its step as its slot's SLOT_EXPIRED, by which
//! the host interrupts exactly that step, its seeds never mapped
//! (`ExpertStep`, `Core::advance`), and re-runs it from its accepted state
//! (the scheduler's round driver). A late beat no wait was spinning
//! through interrupts nothing, nor does a shorter stall, nor any while no
//! table lives: no wait reads the pulse.
//! A test that plays the device itself drives its pulse
//! ([`Pulse::driven`]), so a late beat is its input, never its host's load.
//! Where parks are submission boundaries (Vulkan,
//! `seismic::BackendName::parks_in_kernels` false) a wait reads its slot
//! once, after the host opened its park, and never its pulse: the load's
//! pulse is unread ([`Pulse::of`]), beats nothing and runs no thread: no
//! wait of it ends on its pulse, so none stores an expiry and no step of
//! it is interrupted.
//!
//! The live tables own the thread. The pulse keeps each one's words while
//! it lives and beats them under its lock, so the thread never holds a
//! table (nor the device its words are of), and the last table to drop
//! ends the thread and joins it: while no table lives, no pulse thread
//! runs, so none outlives its load.

use super::Words;
use magnitude_kernels::{SlotTable, constants};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Process-global registry of live [`Pulse`] instances, aborted by
/// [`abort_all_for_process_exit`] before GPU exit quiescence so in-kernel
/// streaming waits (`streaming_await_slot`, `streaming_land_poll`) terminate
/// immediately with `SLOT_FAILED` instead of continuing SSD streaming.
static ACTIVE_PULSES: Mutex<Vec<Weak<Inner>>> = Mutex::new(Vec::new());

/// The shortest spin of a device's wait measured (an idle M4 Pro's, 70 ns,
/// 2026-11-02), at which PULSE_SPINS spins are the device's least patience.
const FASTEST_SPIN: Duration = Duration::from_nanos(70);

/// How late a beat may come before a wait may have ended: the device's
/// least patience, less one period for the beat's own way to the device.
fn late() -> Duration {
    FASTEST_SPIN * constants::PULSE_SPINS as u32 - Duration::from_millis(constants::PULSE_MS)
}

/// A table's place in a pulse: its words are beaten for as long as it
/// lives, and the last place to drop joins the pulse's thread.
pub(super) struct Pulsed {
    inner: Arc<Inner>,
    id: u64,
}

/// A live table: its words and slot/lane geometry.
struct Beaten {
    id: u64,
    words: Words,
    table: SlotTable,
}

impl Beaten {
    /// Store `beat` as every lane's SLOT_PULSE: a wait reads only that it
    /// moves, so no beat orders anything.
    fn beat_all(&self, beat: i32) {
        let words = self.words.in_place();
        for slot in 0..self.table.slots() {
            for lane in 0..self.table.lanes() {
                let idx = (self.table.lane(slot, lane) + constants::SLOT_PULSE) as usize;
                words[idx].store(beat as u32, Ordering::Relaxed);
            }
        }
    }

    /// Store `beat` only for the currently active `sequences` (skipping
    /// multi-lane scratch tables when no grouped step is in flight). Tiny
    /// tables (`slots <= 16`, e.g. per-layer CPU site tables) beat all slots
    /// unconditionally at negligible cost so slot indexing cannot drift.
    fn beat_steps(&self, beat: i32, sequences: &[u64], grouped: bool) {
        if self.table.lanes() > 1 && !grouped {
            return;
        }
        let slots = self.table.slots();
        if slots <= 16 {
            self.beat_all(beat);
            return;
        }
        let words = self.words.in_place();
        let lanes = self.table.lanes();
        for &sequence in sequences {
            let slot = sequence % slots;
            for lane in 0..lanes {
                let idx = (self.table.lane(slot, lane) + constants::SLOT_PULSE) as usize;
                words[idx].store(beat as u32, Ordering::Relaxed);
            }
        }
    }

    /// Answer every lane of `step`'s slot with `step | FAILED` (monotonically,
    /// leaving any lane already answered for `step` untouched) so in-kernel
    /// waits (`streaming_await_slot`, `streaming_land_poll`,
    /// `streaming_scratch_grids`) terminate immediately on spin 0 and skip
    /// remaining rounds/layers.
    fn fail_step(&self, step: u64) {
        if step == 0 {
            return;
        }
        let slot = step % self.table.slots();
        let failed = step | super::FAILED;
        for lane in 0..self.table.lanes() {
            let idx = (self.table.lane(slot, lane) + constants::SLOT_ANSWER) as usize;
            self.words
                .update_u64(idx, |held| (held & !super::FAILED < step).then_some(failed));
        }
    }

    /// Answer any `(slot, lane)` carrying a non-zero `SLOT_REQUEST` with
    /// `request | FAILED` (monotonically), catching requests that may not be
    /// listed in `PulseScope::Steps`.
    fn fail_requested(&self) {
        for slot in 0..self.table.slots() {
            for lane in 0..self.table.lanes() {
                let req_idx = (self.table.lane(slot, lane) + constants::SLOT_REQUEST) as usize;
                let step = self.words.load_u64(req_idx);
                if step != 0 {
                    let ans_idx = (self.table.lane(slot, lane) + constants::SLOT_ANSWER) as usize;
                    let failed = step | super::FAILED;
                    self.words
                        .update_u64(ans_idx, |held| (held & !super::FAILED < step).then_some(failed));
                }
            }
        }
    }

    /// Every lane's SLOT_EXPIRED, in lane order: what the device's waits
    /// stored as they ended on their still pulse.
    #[cfg(test)]
    fn expiries(&self) -> Vec<u64> {
        (0..self.table.slots())
            .flat_map(|slot| (0..self.table.lanes()).map(move |lane| (slot, lane)))
            .map(|(slot, lane)| self.words.load_u64((self.table.lane(slot, lane) + constants::SLOT_EXPIRED) as usize))
            .collect()
    }
}

impl Drop for Pulsed {
    /// Its words leave the pulse; the last table's drop ends the thread
    /// and joins it.
    fn drop(&mut self) {
        let thread = {
            let mut beating = self.inner.beating.lock().expect("a pulse never panics");
            if let Beater::Unread = beating.beater {
                return;
            }
            beating.tables.retain(|table| table.id != self.id);
            if !beating.tables.is_empty() {
                return;
            }
            if let Beater::Running = beating.beater {
                beating.beater = Beater::Stopped;
            }
            beating.generation += 1;
            self.inner.changed.notify_all();
            beating.thread.take()
        };
        if let Some(thread) = thread {
            thread.join().expect("the exchange's pulse never panics");
        }
    }
}

#[cfg(test)]
impl Pulsed {
    /// Stall the calling host thread while its host is starved
    /// ([`Pulse::starve`]), as a starved host's threads stall: an answer
    /// to the place's table waits out the starvation before it is written.
    pub(super) fn starved(&self) {
        let mut beating = self.inner.beating.lock().expect("a pulse never panics");
        while let Some(wait) = beating.starved.as_ref().and_then(|starved| starved.until.checked_duration_since(Instant::now())) {
            beating = self.inner.changed.wait_timeout(beating, wait).expect("a pulse never panics").0;
        }
    }

    /// Whether this pulse's host is currently starved by a test
    /// ([`Pulse::starve`]): active until cleared on a wait expiry or its
    /// deadline elapses.
    pub(super) fn is_starved(&self) -> bool {
        let beating = self.inner.beating.lock().expect("a pulse never panics");
        beating.starved.as_ref().is_some_and(|starved| Instant::now() < starved.until)
    }
}

/// What beats a pulse.
enum Beater {
    /// Nothing: no table lives, so no wait reads the pulse and none can end
    /// before its answer, however long since the last beat.
    Stopped,
    /// Its thread, every PULSE_MS, while a table lives.
    Running,
    /// Nothing, ever: no wait of the load reads its pulse, so none can end
    /// on it, and none stores an expiry (SLOT_EXPIRED) for the host to
    /// interrupt its step by ([`Pulse::unread`]).
    Unread,
    /// The test, by [`Pulse::beat_after`]: when a beat comes is its input,
    /// never the host's load. For tables no device waits on (a test that
    /// plays the device).
    #[cfg(test)]
    Driven,
}

/// Which slots and tables a live pulse beats.
enum PulseScope {
    /// Zero steps in flight: pulse thread parks with zero wakeups.
    Idle,
    /// Beat every slot and lane of every table (default for standalone tables
    /// and tests).
    All,
    /// Beat only the active in-flight `sequences` (`seq % table.slots()`),
    /// skipping multi-lane scratch tables when `!grouped`.
    Steps { sequences: Vec<u64>, grouped: bool },
}

impl PulseScope {
    fn is_active(&self) -> bool {
        !matches!(self, Self::Idle)
    }
}

/// The tables a pulse beats, what beats them, its thread while a table
/// lives and the generation it serves (each last table's drop ends one, so
/// a thread it ends never beats a table joined after), which slots are
/// currently active (an idle load parks its thread with zero wakeups), the
/// last beat, and when it came.
struct Beating {
    tables: Vec<Beaten>,
    next_id: u64,
    beater: Beater,
    thread: Option<JoinHandle<()>>,
    generation: u64,
    scope: PulseScope,
    beat: i32,
    beaten: Instant,
    /// A test's starvation of the host ([`Pulse::starve`]).
    #[cfg(test)]
    starved: Option<Starved>,
}

/// A host starved by a test ([`Pulse::starve`]): until a wait of the device
/// records its expiry, the live tables' expiries as it began, or at most
/// `until`.
#[cfg(test)]
struct Starved {
    until: Instant,
    expiries: Vec<Vec<u64>>,
}

#[cfg(test)]
impl Beating {
    /// Whether the host is starved still: before its bound, and no wait has
    /// stored an expiry since it began. Ended, it is cleared and its stalled
    /// answers woken.
    fn starving(&mut self, changed: &Condvar) -> bool {
        let Some(starved) = &self.starved else {
            return false;
        };
        let expired = || self.tables.iter().zip(&starved.expiries).any(|(table, before)| table.expiries() != *before);
        if Instant::now() < starved.until && !expired() {
            return true;
        }
        self.starved = None;
        changed.notify_all();
        false
    }
}

impl Beating {
    /// Beat every live table within `self.scope` with the next beat, which
    /// came `gap` after the last: counted in `late` when later than [`late`].
    fn beat_tables(&mut self, gap: Duration, late_beats: &AtomicU64) {
        if gap > late() {
            late_beats.fetch_add(1, Ordering::AcqRel);
            tracing::warn!(
                "the exchange's pulse beat {gap:?} after its last beat, past {:?}, within a beat of the device's least patience; \
                 a step whose wait ended meanwhile is interrupted and re-run.",
                late()
            );
        }
        self.beat_scope_now();
    }

    fn beat_scope_now(&mut self) {
        self.beat = self.beat.wrapping_add(1);
        let beat = self.beat;
        match &self.scope {
            PulseScope::Idle => {}
            PulseScope::All => {
                for table in &self.tables {
                    table.beat_all(beat);
                }
            }
            PulseScope::Steps { sequences, grouped } => {
                for table in &self.tables {
                    table.beat_steps(beat, sequences, *grouped);
                }
            }
        }
    }
}

struct Inner {
    beating: Mutex<Beating>,
    /// Woken as the last table drops, which ends the thread.
    changed: Condvar,
    /// The beats that came late.
    late: AtomicU64,
    /// True on boundary-parked backends (`!parks_in_kernels`, Vulkan), where
    /// running GPU work sees no host write until the next submission boundary.
    boundary_parked: bool,
}

/// A load's pulse: every table of its exchange beats while it lives.
pub(crate) struct Pulse {
    inner: Arc<Inner>,
}

impl Pulse {
    /// A pulse its thread beats.
    pub(crate) fn new() -> Self {
        Self::beaten_by(Beater::Stopped)
    }

    /// The pulse of a load no wait of which reads it: its waits wait at
    /// parks the host opens, and read their slots once.
    fn unread() -> Self {
        Self::beaten_by(Beater::Unread)
    }

    /// The pulse of a load on `backend`: beaten where its waits spin in
    /// their kernels, unread where they park at submission boundaries.
    pub(crate) fn of(backend: seismic::BackendName) -> Self {
        if backend.parks_in_kernels() { Self::new() } else { Self::unread() }
    }

    /// Whether this pulse belongs to a boundary-parked backend
    /// (`!parks_in_kernels`, Vulkan), where host writes to non-protocol
    /// device-read storage become visible only at submission boundaries.
    pub(crate) fn is_boundary_parked(&self) -> bool {
        self.inner.boundary_parked
    }

    /// A pulse the test beats ([`Self::beat_after`]).
    #[cfg(test)]
    pub(crate) fn driven() -> Self {
        Self::beaten_by(Beater::Driven)
    }

    fn beaten_by(beater: Beater) -> Self {
        let boundary_parked = matches!(beater, Beater::Unread);
        let beating = Beating {
            tables: Vec::new(),
            next_id: 0,
            beater,
            thread: None,
            generation: 0,
            scope: PulseScope::All,
            beat: 1,
            beaten: Instant::now(),
            #[cfg(test)]
            starved: None,
        };
        let inner = Arc::new(Inner {
            beating: Mutex::new(beating),
            changed: Condvar::new(),
            late: AtomicU64::new(0),
            boundary_parked,
        });
        {
            let mut active = ACTIVE_PULSES
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            active.retain(|entry| entry.strong_count() > 0);
            active.push(Arc::downgrade(&inner));
        }
        Self { inner }
    }

    #[cfg(test)]
    fn abort_for_exit(&self) {
        self.inner.abort_for_exit();
    }

    /// Whether any step may currently wait on a table of this pulse.
    ///
    /// While inactive (zero steps in flight), the pulse thread parks on its
    /// condvar with zero wakeups and idle time is not counted as a late beat.
    /// On activation, every live table is beaten immediately before the thread
    /// wakes so newly submitted steps observe a fresh beat with zero wake
    /// latency.
    pub(crate) fn set_active(&self, active: bool) {
        let mut beating = self.inner.beating.lock().expect("a pulse never panics");
        if matches!(beating.beater, Beater::Unread) {
            return;
        }
        #[cfg(test)]
        if matches!(beating.beater, Beater::Driven) {
            return;
        }
        let target_active = active;
        if beating.scope.is_active() == target_active && (!target_active || matches!(beating.scope, PulseScope::All)) {
            return;
        }
        beating.scope = if target_active { PulseScope::All } else { PulseScope::Idle };
        if target_active {
            beating.beaten = Instant::now();
            #[cfg(test)]
            let starved = beating.starved.is_some();
            #[cfg(not(test))]
            let starved = false;
            if !starved && !beating.tables.is_empty() {
                beating.beat_scope_now();
            }
        }
        self.inner.changed.notify_all();
    }

    /// Update the active in-flight step sequences beaten by this pulse.
    ///
    /// When `sequences` is empty the pulse parks (`PulseScope::Idle`). When
    /// non-empty, only the active step slots (`seq % table.slots()`) are
    /// beaten — skipping multi-lane scratch tables when `!grouped` — and the
    /// active slots are beaten immediately on update so newly submitted steps
    /// observe a fresh beat with zero wake latency.
    pub(crate) fn set_steps(&self, sequences: &[u64], grouped: bool) {
        if sequences.is_empty() {
            self.set_active(false);
            return;
        }
        let mut beating = self.inner.beating.lock().expect("a pulse never panics");
        if matches!(beating.beater, Beater::Unread) {
            return;
        }
        #[cfg(test)]
        if matches!(beating.beater, Beater::Driven) {
            return;
        }
        let was_idle = !beating.scope.is_active();
        beating.scope = PulseScope::Steps {
            sequences: sequences.to_vec(),
            grouped,
        };
        if was_idle {
            beating.beaten = Instant::now();
        }
        #[cfg(test)]
        let starved = beating.starved.is_some();
        #[cfg(not(test))]
        let starved = false;
        if !starved && !beating.tables.is_empty() {
            beating.beat_scope_now();
        }
        if was_idle {
            self.inner.changed.notify_all();
        }
    }

    /// How many beats have come late ([`late`]) since the pulse was made.
    pub(crate) fn late_beats(&self) -> u64 {
        self.inner.late.load(Ordering::Acquire)
    }

    /// `words` (laid out as `table`) joined to the pulse, beaten at once and
    /// then with every beat while the returned place lives.
    pub(super) fn join(&self, words: Words, table: SlotTable) -> Result<Pulsed, String> {
        let mut beating = self.inner.beating.lock().expect("a pulse never panics");
        let id = beating.next_id;
        beating.next_id += 1;
        if let Beater::Unread = beating.beater {
            return Ok(Pulsed { inner: self.inner.clone(), id });
        }
        let beaten = Beaten { id, words, table };
        beaten.beat_all(beating.beat);
        beating.tables.push(beaten);
        if let Beater::Stopped = beating.beater {
            beating.beaten = Instant::now();
            let (inner, generation) = (self.inner.clone(), beating.generation);
            // A thread its last table's drop ended is joined by that drop,
            // which no longer needs it here.
            let spawned = seismic::threads::spawn("expert-exchange-pulse", move || beat(&inner, generation));
            match spawned {
                Ok(thread) => beating.thread = Some(thread),
                Err(error) => {
                    beating.tables.pop();
                    return Err(format!("the exchange's pulse: {error}"));
                }
            }
            beating.beater = Beater::Running;
        }
        Ok(Pulsed { inner: self.inner.clone(), id })
    }

    /// Starve the host from now until a wait of the device ends on its
    /// still pulse, storing its expiry, or for at most `duration`: its pulse
    /// does not beat, and a host thread about to answer any of its tables
    /// stalls until the starvation ends, so the first wait that spins past
    /// its patience, however long a spin of this device takes, ends on it.
    /// Begun before a step is submitted, it holds whatever answers the
    /// step's waits, however soon the host has them (a test's).
    #[cfg(test)]
    pub(crate) fn starve(&self, duration: Duration) {
        let mut beating = self.inner.beating.lock().expect("a pulse never panics");
        let expiries = beating.tables.iter().map(Beaten::expiries).collect();
        beating.starved = Some(Starved { until: Instant::now() + duration, expiries });
    }

    /// Beat a driven pulse's live tables `gap` after its last beat, as its
    /// thread would have: counted when late ([`late`]).
    #[cfg(test)]
    pub(crate) fn beat_after(&self, gap: Duration) {
        let mut beating = self.inner.beating.lock().expect("a pulse never panics");
        assert!(matches!(beating.beater, Beater::Driven), "only a driven pulse is beaten by its test");
        beating.beat_tables(gap, &self.inner.late);
    }
}

impl Inner {
    /// Stop beating and mark every active step and open request lane across all
    /// live exchange tables as `SLOT_FAILED`, unblocking any spinning Metal/CUDA
    /// streaming kernels immediately before GPU command-queue quiescence.
    fn abort_for_exit(&self) {
        let mut beating = self
            .beating
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if matches!(beating.beater, Beater::Running) {
            beating.beater = Beater::Stopped;
            beating.generation += 1;
        }
        let sequences: Vec<u64> = match &beating.scope {
            PulseScope::Steps { sequences, .. } => sequences.clone(),
            PulseScope::Idle | PulseScope::All => Vec::new(),
        };
        for table in &beating.tables {
            for &seq in &sequences {
                table.fail_step(seq);
            }
            table.fail_requested();
        }
        drop(beating);
        self.changed.notify_all();
    }
}

/// Abort every live [`Pulse`] and fail all active/requested exchange lanes
/// across all joined tables prior to GPU exit quiescence.
pub(crate) fn abort_all_for_process_exit() {
    let live: Vec<Arc<Inner>> = {
        let mut active = ACTIVE_PULSES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut upgraded = Vec::new();
        active.retain(|entry| match entry.upgrade() {
            Some(inner) => {
                upgraded.push(inner);
                true
            }
            None => false,
        });
        upgraded
    };
    for inner in live {
        inner.abort_for_exit();
    }
}

/// A pulse's thread for `generation`: parks indefinitely while inactive (zero
/// steps in flight), and while active beats every live table every PULSE_MS
/// under the pulse's lock until the last table drops (which ends the
/// generation, wakes it and joins it); a beat later than [`late`] is counted
/// ([`Pulse::late_beats`]).
fn beat(inner: &Inner, generation: u64) {
    let period = Duration::from_millis(constants::PULSE_MS);
    let mut beating = inner.beating.lock().expect("a pulse never panics");
    loop {
        beating = inner
            .changed
            .wait_while(beating, |beating| beating.generation == generation && !beating.scope.is_active())
            .expect("a pulse never panics");
        if beating.generation != generation {
            return;
        }
        beating = inner
            .changed
            .wait_timeout_while(beating, period, |beating| beating.generation == generation && beating.scope.is_active())
            .expect("a pulse never panics")
            .0;
        if beating.generation != generation {
            return;
        }
        if !beating.scope.is_active() {
            continue;
        }
        // A starved host's pulse stands still; its next beat comes late.
        #[cfg(test)]
        if beating.starving(&inner.changed) {
            continue;
        }
        let now = Instant::now();
        let gap = now.duration_since(beating.beaten);
        beating.beaten = now;
        beating.beat_tables(gap, &inner.late);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::{BackendName, Devices, Element, Tensor};

    /// An inactive pulse parks without beating or counting idle time as late;
    /// activating it beats every live table immediately and resumes periodic
    /// beats until deactivated again.
    #[test]
    fn idle_pulse_parks_without_beating_and_beats_immediately_on_activation() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let table = SlotTable::file(2, 1);
        let words = Words::new(
            Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[table.words()]).unwrap(),
            table.words(),
            0,
        )
        .unwrap();
        let pulse = Pulse::new();
        pulse.set_active(false);
        let _pulsed = pulse.join(words.clone(), table).unwrap();

        let beat_word = || words.load((table.lane(0, 0) + constants::SLOT_PULSE) as usize);
        let initial = beat_word();
        assert_ne!(initial, 0, "joining writes an initial beat");

        // Wait past `late()` while inactive: no beats advance, no late beats counted.
        std::thread::sleep(late() + Duration::from_millis(3 * constants::PULSE_MS));
        assert_eq!(beat_word(), initial, "idle pulse must not beat while inactive");
        assert_eq!(pulse.late_beats(), 0, "idle time must not count as late beats");

        // Activation beats immediately (zero wake latency) and resumes periodic beats.
        pulse.set_active(true);
        let on_activate = beat_word();
        assert_ne!(on_activate, initial, "activation must beat immediately");
        assert_eq!(pulse.late_beats(), 0, "reactivation after idle must not count as late");

        let deadline = Instant::now() + Duration::from_millis(50 * constants::PULSE_MS);
        while beat_word() == on_activate {
            assert!(Instant::now() < deadline, "active pulse did not resume periodic beating");
            std::thread::sleep(Duration::from_millis(constants::PULSE_MS));
        }

        // Deactivating parks the pulse again.
        pulse.set_active(false);
        let after_stop = beat_word();
        std::thread::sleep(Duration::from_millis(5 * constants::PULSE_MS));
        assert_eq!(beat_word(), after_stop, "deactivated pulse must stop beating");
    }

    /// Step-scoped pulsing beats only active step slots (`seq % slots`) and
    /// skips multi-lane scratch tables when `!grouped`, while beating small
    /// tables (`slots <= 16`) and multi-lane scratch tables when `grouped`.
    #[test]
    fn step_scoped_pulse_beats_only_active_slots_and_skips_scratch_during_decode() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let decode_table = SlotTable::file(64, 1);
        let scratch_table = SlotTable::scratch(64, 4);
        let tiny_table = SlotTable::file(4, 1);

        let make_words = |table: SlotTable| {
            Words::new(
                Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[table.words()]).unwrap(),
                table.words(),
                0,
            )
            .unwrap()
        };
        let decode_words = make_words(decode_table);
        let scratch_words = make_words(scratch_table);
        let tiny_words = make_words(tiny_table);

        let pulse = Pulse::new();
        pulse.set_active(false);
        let _p1 = pulse.join(decode_words.clone(), decode_table).unwrap();
        let _p2 = pulse.join(scratch_words.clone(), scratch_table).unwrap();
        let _p3 = pulse.join(tiny_words.clone(), tiny_table).unwrap();

        let read_beat = |words: &Words, table: SlotTable, slot: u64, lane: u64| {
            words.load((table.lane(slot, lane) + constants::SLOT_PULSE) as usize)
        };
        let decode_init = read_beat(&decode_words, decode_table, 0, 0);
        let scratch_init = read_beat(&scratch_words, scratch_table, 3, 2);
        let tiny_init = read_beat(&tiny_words, tiny_table, 2, 0);

        // Decode step sequence 67 maps to slot 3 (67 % 64), non-grouped.
        pulse.set_steps(&[67], false);
        assert_ne!(
            read_beat(&decode_words, decode_table, 3, 0),
            decode_init,
            "active decode slot must be beaten immediately"
        );
        assert_eq!(
            read_beat(&decode_words, decode_table, 4, 0),
            decode_init,
            "inactive decode slots must not be touched"
        );
        assert_eq!(
            read_beat(&scratch_words, scratch_table, 3, 2),
            scratch_init,
            "multi-lane scratch table must be skipped during non-grouped decode"
        );
        assert_ne!(
            read_beat(&tiny_words, tiny_table, 2, 0),
            tiny_init,
            "tiny tables (slots <= 16) beat all slots unconditionally"
        );

        // Grouped step beats active slot across every lane of multi-lane scratch table.
        pulse.set_steps(&[67], true);
        for lane in 0..scratch_table.lanes() {
            assert_ne!(
                read_beat(&scratch_words, scratch_table, 3, lane),
                scratch_init,
                "grouped step must beat every lane of active scratch slot"
            );
        }
        assert_eq!(
            read_beat(&scratch_words, scratch_table, 4, 0),
            scratch_init,
            "inactive scratch slots stay untouched during grouped step"
        );

        // Empty step set parks the pulse cleanly.
        pulse.set_steps(&[], false);
        let after_stop = read_beat(&decode_words, decode_table, 3, 0);
        std::thread::sleep(Duration::from_millis(5 * constants::PULSE_MS));
        assert_eq!(read_beat(&decode_words, decode_table, 3, 0), after_stop);
    }

    #[test]
    fn abort_for_exit_fails_active_step_and_requested_lanes() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let scratch_table = SlotTable::scratch(8, 3);
        let words = Words::new(
            Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[scratch_table.words()]).unwrap(),
            scratch_table.words(),
            0,
        )
        .unwrap();
        let pulse = Pulse::new();
        let _pulsed = pulse.join(words.clone(), scratch_table).unwrap();

        // Active step 11 (slot 3): lane 0 already answered cleanly, lanes 1..2 unanswered.
        let slot3 = 11u64 % scratch_table.slots();
        words.store_u64((scratch_table.lane(slot3, 0) + constants::SLOT_ANSWER) as usize, 11);
        // Another slot (slot 5) has an explicit SLOT_REQUEST = 13 not listed in sequences.
        let slot5 = 13u64 % scratch_table.slots();
        words.store_u64((scratch_table.lane(slot5, 1) + constants::SLOT_REQUEST) as usize, 13);

        pulse.set_steps(&[11], true);
        pulse.abort_for_exit();

        let read_ans = |slot: u64, lane: u64| {
            words.load_u64((scratch_table.lane(slot, lane) + constants::SLOT_ANSWER) as usize)
        };
        assert_eq!(read_ans(slot3, 0), 11, "already-answered lane stays cleanly answered");
        for lane in 1..scratch_table.lanes() {
            assert_eq!(
                read_ans(slot3, lane),
                11 | super::super::FAILED,
                "unanswered active-step lane {lane} must be marked SLOT_FAILED"
            );
        }
        assert_eq!(
            read_ans(slot5, 1),
            13 | super::super::FAILED,
            "pending requested lane must be marked SLOT_FAILED"
        );
    }
}
