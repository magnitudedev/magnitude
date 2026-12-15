//! Host mailbox for the bank service, its watcher and the CPU site.
//! A lane's request and answer carry an atomic step number. The answer
//! advances monotonically. Its high bit records a terminal failure.
//! A device request is owned by the runtime channel in `stream_ring`.

use crate::experts::layout::{Mailbox, MailboxTable};
mod pulse;
mod watchdog;

pub(crate) use pulse::Pulse;
pub(in crate::experts) use watchdog::{Bound, Bounds, Kind, Park, Parked, Probe, Progress, Trip, Watchdog, Watched, Witness, abort};

use super::Words;

/// The failure flag of an answer: bit 63, SLOT_FAILED of its high word.
pub(crate) const FAILED: u64 = (Mailbox::FAILED as u64) << 32;

/// What a lane's answer holds for a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// The step's answer: its payload is whole.
    Answered,
    /// The step's failure.
    Failed,
}

/// One table of the exchange, host-shared, laid out as its kind's
/// [`MailboxTable`].
#[derive(Clone)]
pub(crate) struct ExchangeTable {
    words: Words,
    table: MailboxTable,
    /// Its place in the host's pulse, which beats it while it lives.
    _pulsed: std::sync::Arc<pulse::Pulsed>,
}

impl ExchangeTable {
    /// The table `table` over `tensor`'s words, every one zero (no lane is
    /// requested for any step: steps begin at one), joined to its load's
    /// `pulse`: no table a device can wait on goes unpulsed.
    pub(crate) fn new(tensor: seismic::Tensor, table: MailboxTable, pulse: &Pulse) -> Result<Self, String> {
        let words = Words::new(tensor, table.words(), 0)?;
        Ok(Self { _pulsed: std::sync::Arc::new(pulse.join(words.clone(), table)?), words, table })
    }

    pub(crate) fn table(&self) -> MailboxTable {
        self.table
    }

    /// The device whose steps it serves.
    pub(crate) fn device(&self) -> seismic::Device {
        self.words.tensor.device()
    }

    fn at(&self, step: u64, lane: u64, index: u64) -> usize {
        assert!(index < self.table.width(), "word {index} of a lane of {}", self.table.width());
        (self.table.lane(step, lane) + index) as usize
    }

    /// The step lane `lane` of `step`'s slot is requested for.
    pub(crate) fn request_of(&self, step: u64, lane: u64) -> u64 {
        self.words.load_u64(self.at(step, lane, Mailbox::REQUEST))
    }

    /// Whether lane `lane` of `step`'s slot is requested for `step`.
    pub(crate) fn requested(&self, step: u64, lane: u64) -> bool {
        self.request_of(step, lane) == step
    }

    /// The earliest of `steps` lane `lane` is requested for that `live`
    /// admits. It reads only those steps' slots, so what a look costs follows
    /// the steps it can find, not the slots of the flight.
    pub(crate) fn earliest_requested(&self, steps: std::ops::Range<u64>, lane: u64, live: impl Fn(u64) -> bool) -> Option<u64> {
        steps.into_iter().find(|&step| self.requested(step, lane) && live(step))
    }

    /// Request lane `lane` for `step`, after its payload: as the device does,
    /// for a request the host makes (a measurement's, a qualification's, a
    /// test's), or for a wait whose request is its arrival where the device
    /// cannot store it before its park (`watcher::parks`). The lane's
    /// SLOT_VIOLATED is cleared first, as the device's request does.
    pub(crate) fn request(&self, step: u64, lane: u64) {
        self.store(step, lane, Mailbox::VIOLATED, 0);
        self.words.store_u64(self.at(step, lane, Mailbox::REQUEST), step);
    }

    /// What lane `lane`'s answer holds for `step`: none while it holds an
    /// earlier step's.
    pub(crate) fn answer_of(&self, step: u64, lane: u64) -> Option<Answer> {
        match self.words.load_u64(self.at(step, lane, Mailbox::ANSWER)) {
            held if held == step => Some(Answer::Answered),
            held if held == step | FAILED => Some(Answer::Failed),
            _ => None,
        }
    }

    /// The exchange's one wait rule (`slot_answered`): `step`'s wait on lane
    /// `lane` is over once the lane is not requested for it (nothing is
    /// awaited) or its answer holds the step or its failure.
    pub(crate) fn answered(&self, step: u64, lane: u64) -> bool {
        !self.requested(step, lane) || self.answer_of(step, lane).is_some()
    }

    /// Answer lane `lane` for `step` (`failed`: with the failure flag),
    /// after its payload: the answer only moves forward, so an answer for a
    /// step no later than the one it holds, its failure included, leaves
    /// it. Whether it published. While a test starves the host
    /// (`Pulse::starve`), the answering thread stalls until it ends.
    pub(crate) fn answer(&self, step: u64, lane: u64, failed: bool) -> bool {
        #[cfg(test)]
        self._pulsed.starved();
        let value = if failed { step | FAILED } else { step };
        self.words.update_u64(self.at(step, lane, Mailbox::ANSWER), |held| (held & !FAILED < step).then_some(value))
    }

    /// Whether `step`'s wait on lane `lane` ended on its still pulse, before
    /// its answer: the waiting kernel stored the step as the lane's
    /// SLOT_EXPIRED as it gave up (`streaming_await_slot`), which nothing
    /// else writes. Read once the device is past the step.
    pub(crate) fn expired(&self, step: u64, lane: u64) -> bool {
        self.words.load_u64(self.at(step, lane, Mailbox::EXPIRED)) == step
    }

    /// What a kernel stores in SLOT_VIOLATED for `step`: its low word with
    /// VIOLATED_STAMP set, which no zeroed word equals.
    fn violation(step: u64) -> i32 {
        (step as u32 | Mailbox::VIOLATED_STAMP as u32) as i32
    }

    /// Whether a kernel found a state the protocol never reaches while
    /// `step` waited on lane `lane`: it stored the step's low word as the
    /// lane's SLOT_VIOLATED (`streaming_land_await`), which nothing else
    /// writes. Read once the device is past the step, where it panics.
    pub(crate) fn violated(&self, step: u64, lane: u64) -> bool {
        self.load(step, lane, Mailbox::VIOLATED) == Self::violation(step)
    }

    /// Store `step` violated on lane `lane`, as a kernel does: for a test
    /// that plays the device.
    #[cfg(test)]
    pub(crate) fn violate(&self, step: u64, lane: u64) {
        self.store(step, lane, Mailbox::VIOLATED, Self::violation(step));
    }

    /// End `step`'s wait on lane `lane` on its still pulse, as its kernel
    /// does (`streaming_await_slot`): for a test that plays the device.
    #[cfg(test)]
    pub(crate) fn expire(&self, step: u64, lane: u64) {
        self.words.store_u64(self.at(step, lane, Mailbox::EXPIRED), step);
    }

    /// Slot `slot`'s lane `lane` as it holds them, its request's step and
    /// its answer: what a reader with no step at hand reads (a pool watching
    /// its slots, a watchdog).
    pub(crate) fn held(&self, slot: u64, lane: u64) -> (u64, u64) {
        assert!(slot < self.table.slots(), "slot {slot} of {}", self.table.slots());
        (
            self.words.load_u64(self.at(slot, lane, Mailbox::REQUEST)),
            self.words.load_u64(self.at(slot, lane, Mailbox::ANSWER)),
        )
    }

    /// Payload word `index` of lane `lane` of `step`'s slot.
    pub(crate) fn load(&self, step: u64, lane: u64, index: u64) -> i32 {
        self.words.load(self.at(step, lane, index))
    }

    /// Store payload word `index` of lane `lane` of `step`'s slot.
    pub(crate) fn store(&self, step: u64, lane: u64, index: u64, value: i32) {
        self.words.store(self.at(step, lane, index), value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::layout::ScratchRequest;
    use seismic::{BackendName, Devices, Element, Tensor};

    #[test]
    fn only_a_current_request_without_a_matching_answer_waits() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let table = MailboxTable::file(1, 1);
        let slots = ExchangeTable::new(Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[table.words()]).unwrap(), table, &Pulse::new()).unwrap();
        let q = (7u64 << 32) | 5;
        let states = [0, q - 1, q, q + 1, q | FAILED, (q - 1) | FAILED, (q + 1) | FAILED];
        for &request in &states[..4] {
            for &answer in &states {
                slots.words.store_u64(Mailbox::REQUEST as usize, request);
                slots.words.store_u64(Mailbox::ANSWER as usize, answer);
                assert_eq!(slots.answered(q, 0), request != q || answer & !FAILED == q, "request {request:#x} answer {answer:#x}");
            }
        }
    }

    /// An answer only moves forward: a later step's leaves it, the step's
    /// failure after its answer does not overwrite it, and a failure is
    /// final for its step.
    #[test]
    fn an_answer_only_moves_forward() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let table = MailboxTable::scratch(2, 2);
        let slots = ExchangeTable::new(Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[table.words()]).unwrap(), table, &Pulse::new()).unwrap();
        let lane = ScratchRequest::round(0);
        slots.request(5, lane);
        assert!(!slots.answered(5, lane));
        assert!(slots.answered(5, 0), "the request's lane is not requested");
        assert!(slots.answer(5, lane, false));
        assert_eq!(slots.answer_of(5, lane), Some(Answer::Answered));
        assert!(!slots.answer(5, lane, true), "answered: a failure leaves it");
        assert!(!slots.answer(3, lane, false), "an earlier step's");
        assert!(slots.answer(7, lane, true));
        assert_eq!(slots.answer_of(7, lane), Some(Answer::Failed));
        assert!(!slots.answer(7, lane, false), "failed: final");
        assert_eq!(slots.answer_of(6, lane), None);
        // Every lane's words begin at a whole u64.
        assert_eq!(table.width() % 2, 0);
        assert_eq!(table.lane(7, lane) % 2, 0);
    }

    /// A table pulses by construction, no watchdog or load around it: every
    /// lane of every slot holds a beat from the moment it is made, and a new
    /// one within a few PULSE_MS, for as long as it lives.
    #[test]
    fn a_table_pulses_from_its_making() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let table = MailboxTable::scratch(3, 2);
        let slots = ExchangeTable::new(Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[table.words()]).unwrap(), table, &Pulse::new()).unwrap();
        let beats = || {
            (0..table.slots())
                .flat_map(|slot| (0..table.lanes()).map(move |lane| (slot, lane)))
                .map(|(slot, lane)| slots.load(slot, lane, Mailbox::PULSE))
                .collect::<Vec<_>>()
        };
        let first = beats();
        assert!(first.iter().all(|&beat| beat != 0), "every lane beats at once: {first:?}");
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50 * magnitude_kernels::entries::constants::PULSE_MS);
        loop {
            let now = beats();
            if now.iter().zip(&first).all(|(now, first)| now != first) {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "every lane beats again: {first:?} then {now:?}");
            std::thread::sleep(std::time::Duration::from_millis(magnitude_kernels::entries::constants::PULSE_MS));
        }
    }
}
