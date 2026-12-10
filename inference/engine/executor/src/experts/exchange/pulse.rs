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
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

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

/// A live table: its words, and every lane's SLOT_PULSE among them, grouped
/// contiguously by slot (`slot * lanes .. (slot + 1) * lanes`).
struct Beaten {
    id: u64,
    words: Words,
    slots: usize,
    lanes: usize,
    pulses: Vec<usize>,
}

impl Beaten {
    /// Store `beat` as every lane's SLOT_PULSE: a wait reads only that it
    /// moves, so no beat orders anything.
    fn beat(&self, beat: i32) {
        let words = self.words.in_place();
        for &pulse in &self.pulses {
            words[pulse].store(beat as u32, Ordering::Relaxed);
        }
    }

    /// Store `beat` only in the `count` contiguous slots starting at
    /// `first_slot` (wrapping modulo `self.slots`): avoids O(chain_places)
    /// pinned-memory writes on the submission thread when activating a single
    /// step or small prompt group on a high-context load.
    fn beat_slots(&self, beat: i32, first_slot: usize, count: usize) {
        if self.slots == 0 || count == 0 {
            return;
        }
        if count >= self.slots {
            self.beat(beat);
            return;
        }
        let words = self.words.in_place();
        for offset in 0..count {
            let slot = (first_slot + offset) % self.slots;
            let start = slot * self.lanes;
            for &pulse in &self.pulses[start..start + self.lanes] {
                words[pulse].store(beat as u32, Ordering::Relaxed);
            }
        }
    }

    /// Every lane's SLOT_EXPIRED, in lane order: what the device's waits
    /// stored as they ended on their still pulse.
    #[cfg(test)]
    fn expiries(&self) -> Vec<u64> {
        let expired = constants::SLOT_EXPIRED as usize - constants::SLOT_PULSE as usize;
        self.pulses.iter().map(|&pulse| self.words.load_u64(pulse + expired)).collect()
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

/// The tables a pulse beats, what beats them, its thread while a table
/// lives and the generation it serves (each last table's drop ends one, so
/// a thread it ends never beats a table joined after), whether any step is
/// active (an idle load parks its thread with zero wakeups), the last beat,
/// and when it came.
struct Beating {
    tables: Vec<Beaten>,
    next_id: u64,
    beater: Beater,
    thread: Option<JoinHandle<()>>,
    generation: u64,
    active: bool,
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
    /// Beat every live table with the next beat, which came `gap` after
    /// the last: counted in `late` when later than [`late`].
    fn beat_tables(&mut self, gap: Duration, late_beats: &AtomicU64) {
        if gap > late() {
            late_beats.fetch_add(1, Ordering::AcqRel);
            tracing::warn!(
                "the exchange's pulse beat {gap:?} after its last beat, past {:?}, within a beat of the device's least patience; \
                 a step whose wait ended meanwhile is interrupted and re-run.",
                late()
            );
        }
        self.beat = self.beat.wrapping_add(1);
        for table in &self.tables {
            table.beat(self.beat);
        }
    }
}

struct Inner {
    beating: Mutex<Beating>,
    /// Woken as the last table drops, which ends the thread.
    changed: Condvar,
    /// The beats that came late.
    late: AtomicU64,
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

    /// A pulse the test beats ([`Self::beat_after`]).
    #[cfg(test)]
    pub(crate) fn driven() -> Self {
        Self::beaten_by(Beater::Driven)
    }

    fn beaten_by(beater: Beater) -> Self {
        let beating = Beating {
            tables: Vec::new(),
            next_id: 0,
            beater,
            thread: None,
            generation: 0,
            active: true,
            beat: 1,
            beaten: Instant::now(),
            #[cfg(test)]
            starved: None,
        };
        Self { inner: Arc::new(Inner { beating: Mutex::new(beating), changed: Condvar::new(), late: AtomicU64::new(0) }) }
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
        if beating.active == active {
            return;
        }
        beating.active = active;
        if active {
            beating.beaten = Instant::now();
            #[cfg(test)]
            let starved = beating.starved.is_some();
            #[cfg(not(test))]
            let starved = false;
            if !starved && !beating.tables.is_empty() {
                beating.beat = beating.beat.wrapping_add(1);
                for table in &beating.tables {
                    table.beat(beating.beat);
                }
            }
        }
        self.inner.changed.notify_all();
    }

    /// Activate the pulse for `count` newly submitted slots starting at
    /// `first_slot`, beating only those slots synchronously on the submitting
    /// thread before waking the pulse thread so high-context loads with
    /// thousands of chain places pay O(count) rather than O(chain_places)
    /// activation latency.
    pub(crate) fn activate_slots(&self, first_slot: usize, count: usize) {
        let mut beating = self.inner.beating.lock().expect("a pulse never panics");
        if matches!(beating.beater, Beater::Unread) {
            return;
        }
        #[cfg(test)]
        if matches!(beating.beater, Beater::Driven) {
            return;
        }
        if beating.active {
            return;
        }
        beating.active = true;
        beating.beaten = Instant::now();
        #[cfg(test)]
        let starved = beating.starved.is_some();
        #[cfg(not(test))]
        let starved = false;
        if !starved && !beating.tables.is_empty() {
            beating.beat = beating.beat.wrapping_add(1);
            for table in &beating.tables {
                table.beat_slots(beating.beat, first_slot, count);
            }
        }
        self.inner.changed.notify_all();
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
        let slots = table.slots() as usize;
        let lanes = table.lanes() as usize;
        let pulses = (0..table.slots())
            .flat_map(|slot| (0..table.lanes()).map(move |lane| (slot, lane)))
            .map(|(slot, lane)| (table.lane(slot, lane) + constants::SLOT_PULSE) as usize)
            .collect();
        let beaten = Beaten { id, words, slots, lanes, pulses };
        beaten.beat(beating.beat);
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
            .wait_while(beating, |beating| beating.generation == generation && !beating.active)
            .expect("a pulse never panics");
        if beating.generation != generation {
            return;
        }
        beating = inner
            .changed
            .wait_timeout_while(beating, period, |beating| beating.generation == generation && beating.active)
            .expect("a pulse never panics")
            .0;
        if beating.generation != generation {
            return;
        }
        if !beating.active {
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

    /// `activate_slots` beats only the requested slot range synchronously
    /// (leaving untouched slots unchanged until the periodic thread fires)
    /// while waking the periodic thread cleanly.
    #[test]
    fn activate_slots_beats_only_requested_slots_synchronously() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let table = SlotTable::file(8, 1);
        let words = Words::new(
            Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[table.words()]).unwrap(),
            table.words(),
            0,
        )
        .unwrap();
        let pulse = Pulse::new();
        pulse.set_active(false);
        let _pulsed = pulse.join(words.clone(), table).unwrap();

        let slot_word = |slot: u64, lane: u64| words.load((table.lane(slot, lane) + constants::SLOT_PULSE) as usize);
        let initial = slot_word(0, 0);
        // Wrap around the tail (slots 7 and 0) before the periodic timer elapses.
        pulse.activate_slots(7, 2);
        assert_ne!(slot_word(7, 0), initial, "slot 7 must be beaten immediately");
        assert_ne!(slot_word(0, 0), initial, "wrapped slot 0 must be beaten immediately");
        assert_eq!(slot_word(3, 0), initial, "unrequested slot 3 must not be touched synchronously");
        assert_eq!(pulse.late_beats(), 0);
        pulse.set_active(false);
    }
}
