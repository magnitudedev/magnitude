//! A streamed layer's map (`streaming_words.seismic`'s map): for each of
//! its experts the bank record holding it and the steps it holds it for,
//! `[FROM, UNTIL)`. It has one writer ([`StampedMap`], not `Clone`): beside
//! a host tier the bank's records (`experts::records`), where the host
//! places the one store's landing map ([`LandingMap::Bank`]); every reader
//! holds a [`MapView`]. An entry stored from or until the first step not yet
//! begun is stored under the lock every step begins under
//! ([`Steps::unbegun`]): a step it names as not yet begun begins only after
//! its stores, so the device reads them for every step at or past it.
//!
//! - Map: RECORD, then FROM, then UNTIL all ones, each a release store; the
//!   device reads UNTIL, then FROM, then RECORD, each an acquire load
//!   (`streaming_held`). A step that reads the new UNTIL reads the new FROM
//!   and RECORD; one that reads the old UNTIL either is past it (an
//!   unmapped entry's old record is reused only once every step it was
//!   mapped for is past its layer) or reads a record that holds the
//!   expert, old or new. So a mapping may take effect from a step already
//!   begun that has not resolved the layer yet.
//! - Unmap: UNTIL alone. The record is reused only once every step of its
//!   `[FROM, UNTIL)` has passed the map's layer in the device's order or
//!   ended (`Steps::served`): a step before FROM never resolves the entry
//!   to it, and one from UNTIL on reads the unmapping, stored before it
//!   begins or before it resolves the layer; or, where the device itself
//!   writes the record (a prompt group's seeds and the conveyor's claims),
//!   once the device is past those steps in its order.
//!
//! A step is one u64 at an even word, stored and loaded as one 64-bit
//! access, so no reader assembles a step the host never held.

use super::Words;
use super::directory::Point;
use super::mirror::{MapMirror, MapRowSnapshot};
use super::watcher::{MapStep, Step, Steps, Unbegun, UnmapStep};
use magnitude_kernels::constants::{MAP_FROM, MAP_RECORD, MAP_STAGE, MAP_UNTIL, MAP_WORDS};
use std::sync::Mutex;

/// Encode an opportunistic DMA staging publication for `(step, record)` into
/// the 32-bit `MAP_STAGE` word: high 16 bits = `step & 0xFFFF`, low 16 bits =
/// `record + 1` (so `0` is always unstaged).
pub(in crate::experts) fn stage_word(step: Step, record: usize) -> i32 {
    assert!(record < u16::MAX as usize, "staged bank record {record} exceeds 16-bit MAP_STAGE slot");
    ((((step as u32) & 0xFFFF) << 16) | ((record as u32) + 1)) as i32
}

/// Decode a `MAP_STAGE` word for `step`: `Some(record)` when the slot is
/// non-zero and its 16-bit step tag matches `step & 0xFFFF`, else `None`.
#[cfg(test)]
pub(in crate::experts) fn decode_stage_word(word: i32, step: Step) -> Option<usize> {
    let raw = word as u32;
    let slot = raw & 0xFFFF;
    (slot != 0 && (raw >> 16) == ((step as u32) & 0xFFFF)).then(|| (slot - 1) as usize)
}

/// UNTIL while mapped: every step.
const ALWAYS: Step = Step::MAX;

/// A layer's map, `[E, MAP_WORDS]` words, entry `e` its expert `e`'s, as
/// its readers read it: what a step's pass resolves, which the host's hits
/// and telemetry read too. Only its writer ([`StampedMap`]) stores it.
#[derive(Clone)]
pub(in crate::experts) struct MapView {
    words: Words,
    signal_tensor: Option<seismic::Tensor>,
}

impl MapView {
    /// Its experts.
    pub fn experts(&self) -> usize {
        self.words.len() / MAP_WORDS as usize
    }

    /// The underlying host-shared map tensor.
    pub fn tensor(&self) -> &seismic::Tensor {
        self.words.tensor()
    }

    /// The tensor `LinkMover`'s Copy-Engine `TransferItem::Signal` writes
    /// `MAP_STAGE` (word 5) into: the device-VRAM mirror slice when active,
    /// else the host-shared map tensor.
    pub fn signal_tensor(&self) -> &seismic::Tensor {
        self.signal_tensor.as_ref().unwrap_or_else(|| self.words.tensor())
    }

    fn word(expert: usize, word: u64) -> usize {
        expert * MAP_WORDS as usize + word as usize
    }

    fn load(&self, expert: usize, word: u64) -> i32 {
        self.words.load(Self::word(expert, word))
    }

    fn load_step(&self, expert: usize, word: u64) -> Step {
        self.words.load_u64(Self::word(expert, word))
    }

    /// The step `expert`'s entry is mapped from: no step before it
    /// resolves the entry to its record.
    pub fn from(&self, expert: usize) -> Step {
        self.load_step(expert, MAP_FROM)
    }

    /// The step `expert`'s entry is unmapped from: no step from it on
    /// resolves the entry to its record.
    pub fn until(&self, expert: usize) -> Step {
        self.load_step(expert, MAP_UNTIL)
    }

    /// The record the map holds `expert` in while mapped, none unmapped.
    pub fn held(&self, expert: usize) -> Option<usize> {
        let record = usize::try_from(self.load(expert, MAP_RECORD)).ok()?;
        (self.load_step(expert, MAP_UNTIL) == ALWAYS).then_some(record)
    }

    /// The record step `step` holds `expert` in, as the device resolves it
    /// (`streaming_held`): none outside its entry's `[FROM, UNTIL)`. What
    /// the host decides a step's hits by, so it reads no record the
    /// device's step does not, and leaves none unfilled that it reads.
    pub fn resolve(&self, expert: usize, step: Step) -> Option<usize> {
        let until = self.load_step(expert, MAP_UNTIL);
        let from = self.load_step(expert, MAP_FROM);
        (from <= step && step < until)
            .then(|| usize::try_from(self.load(expert, MAP_RECORD)).expect("a mapped entry names a record"))
    }
}

/// A layer's map's one writer. It is not `Clone`: whoever holds it is the
/// one writer of the map, beside a host tier the bank's records
/// (`experts::records`), where the host places the one store's landing map
/// ([`LandingMap::Bank`]); every reader holds a [`MapView`].
pub(in crate::experts) struct StampedMap {
    view: MapView,
    mirror: Option<MapMirror>,
    write_lock: Mutex<()>,
}

impl StampedMap {
    /// The map over `words`, every entry unmapped (no record, held for no
    /// step), before any step reads it.
    pub fn new(words: Words) -> Self {
        let map = Self { view: MapView { words, signal_tensor: None }, mirror: None, write_lock: Mutex::new(()) };
        for expert in 0..map.view.experts() {
            map.store(expert, MAP_RECORD, -1);
            map.store(expert, MAP_STAGE, 0);
            map.store_step(expert, MAP_FROM, 0);
            map.store_step(expert, MAP_UNTIL, 0);
        }
        map
    }

    /// [`Self::new`] backed by a device-VRAM mirror (`MapMirror`) for GPU reads
    /// and Copy-Engine `MAP_STAGE` signals.
    pub fn new_mirrored(words: Words, mirror: MapMirror, layer_rep: usize) -> Self {
        let signal_tensor = Some(mirror.signal_tensor(layer_rep));
        let map = Self { view: MapView { words, signal_tensor }, mirror: Some(mirror), write_lock: Mutex::new(()) };
        for expert in 0..map.view.experts() {
            map.store(expert, MAP_RECORD, -1);
            map.store(expert, MAP_STAGE, 0);
            map.store_step(expert, MAP_FROM, 0);
            map.store_step(expert, MAP_UNTIL, 0);
        }
        map
    }

    /// Whether GPU consumers read a step-boundary-synced device mirror of this map.
    pub fn has_device_mirror(&self) -> bool {
        self.mirror.is_some()
    }

    /// What its readers read.
    pub fn view(&self) -> &MapView {
        &self.view
    }

    fn store(&self, expert: usize, word: u64, value: i32) {
        self.view.words.store(MapView::word(expert, word), value);
    }

    fn store_step(&self, expert: usize, word: u64, step: Step) {
        self.view.words.store_u64(MapView::word(expert, word), step);
    }

    /// Map `expert` to `record` for every step from `from` on.
    pub fn map(&self, expert: usize, record: usize, from: MapStep) {
        self.store_map(expert, record, from.step());
    }

    /// Store `expert`'s entry naming `record` from step `from` on: RECORD,
    /// FROM, then UNTIL all ones.
    fn store_map(&self, expert: usize, record: usize, from: Step) {
        let _guard = self.write_lock.lock().expect("stamped map write");
        self.store_map_locked(expert, record, from);
    }

    fn store_map_locked(&self, expert: usize, record: usize, from: Step) {
        let record = i32::try_from(record).expect("bank records fit i32");
        self.store(expert, MAP_RECORD, record);
        self.store_step(expert, MAP_FROM, from);
        self.store_step(expert, MAP_UNTIL, ALWAYS);
        if let Some(mirror) = &self.mirror {
            mirror.mark_dirty(expert, MapRowSnapshot { from, until: ALWAYS, record });
        }
    }

    /// Map `expert` to `record`, which holds it whole, from `from` on, or
    /// from its entry's FROM where its entry covers an earlier step: a step
    /// its old mapping covers may yet resolve the layer (a prompt step whose
    /// hit the host planned at its request reads no scratch slot), and it
    /// reads the expert in its new record, as does a step between the old
    /// UNTIL and `from` that resolves the layer after this. The entry's
    /// FROM, which its release reads, so covers every step that may read
    /// the record.
    pub fn map_covering(&self, expert: usize, record: usize, from: MapStep) {
        let _guard = self.write_lock.lock().expect("stamped map write");
        let (covered, until, from) = (self.view.from(expert), self.view.until(expert), from.step());
        self.store_map_locked(expert, record, if covered < until { from.min(covered) } else { from });
    }

    /// Unmap `expert` for every step from `until` on.
    pub fn unmap(&self, expert: usize, until: UnmapStep) {
        let _guard = self.write_lock.lock().expect("stamped map write");
        self.unmap_locked(expert, until);
    }

    fn unmap_locked(&self, expert: usize, until: UnmapStep) {
        let until = until.step();
        self.store_step(expert, MAP_UNTIL, until);
        if let Some(mirror) = &self.mirror {
            let from = self.view.from(expert);
            let record = self.view.load(expert, MAP_RECORD);
            mirror.mark_dirty(expert, MapRowSnapshot { from, until, record });
        }
    }

    /// Unmap `expert` from `until` on where its entry names `record` for a
    /// later step: an unmapping only ever ends an entry earlier, and never
    /// one that names another record (its expert mapped since, whose old
    /// record no resolution after that store names).
    pub fn unmap_record(&self, expert: usize, record: usize, until: UnmapStep) {
        let _guard = self.write_lock.lock().expect("stamped map write");
        let names = usize::try_from(self.view.load(expert, MAP_RECORD)).is_ok_and(|named| named == record);
        if names && until.step() < self.view.load_step(expert, MAP_UNTIL) {
            self.unmap_locked(expert, until);
        }
    }
}

/// Where a layer's landings map the records they land in: across a link
/// its tier map (`tier[e]`, a record of its group's host tier, or -1); on
/// unified memory its map, which names the bank records the host lands
/// into, each mapped from the first step not yet begun.
#[derive(Clone)]
pub(in crate::experts) enum LandingMap {
    Tier(Words),
    Bank { map: std::sync::Arc<StampedMap>, steps: std::sync::Arc<Steps> },
}

impl LandingMap {
    /// Map `expert` to `record`, or unmap it (none), from the first step
    /// not yet begun.
    pub fn store(&self, expert: usize, record: Option<u32>) {
        match self {
            Self::Tier(_) => self.store_unbegun(expert, record, None),
            Self::Bank { steps, .. } => steps.unbegun(|at| self.store_unbegun(expert, record, Some(at))),
        }
    }

    /// [`Self::store`] where the caller holds the lock every step begins
    /// under, `at` the first step not yet begun (a stamped map's, which a
    /// plain word needs none of).
    pub fn store_unbegun(&self, expert: usize, record: Option<u32>, at: Option<&Unbegun>) {
        match self {
            Self::Tier(tier) => tier.store(expert, record.map_or(-1, |record| record as i32)),
            Self::Bank { map, .. } => {
                let at = at.expect("a stamped map is stored from the first step not yet begun");
                match record {
                    Some(record) => map.map(expert, record as usize, at.into()),
                    None => map.unmap(expert, at.into()),
                }
            }
        }
    }

    /// Map `expert` to `record`, its bytes whole, from the first step that
    /// has yet to resolve the map's layer, `layer`, the device known at
    /// `reached` (`Unresolved::from`, under the lock every step begins
    /// under), so a step begun that reaches the layer after it hits it.
    ///
    /// On boundary-parked backends (`steps.boundary_parked()`, Vulkan), host
    /// writes to non-protocol `Contract::Upload` bank records are only visible
    /// to GPU compute shaders after a submission-boundary
    /// `HOST_WRITE -> COMPUTE_SHADER` barrier (`DirectBatch::open`), so
    /// already-submitted steps (`< unbegun`) must not resolve the newly
    /// CPU-written record; drain WC store buffers (`SeqCst`) and publish from
    /// `unbegun`.
    pub fn map_reached(&self, expert: usize, record: u32, reached: Point, layer: usize) {
        match self {
            Self::Tier(tier) => tier.store(expert, record as i32),
            Self::Bank { map, steps } => {
                if steps.boundary_parked() {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    steps.unbegun(|at| map.map(expert, record as usize, at.into()));
                } else {
                    steps.unresolved(reached, |unresolved| map.map(expert, record as usize, unresolved.from(layer).into()));
                }
            }
        }
    }

    /// Map `expert` to `record`, its bytes whole, from step `from` on (a
    /// park's, the first step of the parked step's group or a later one
    /// whose resolution of the map's layer the device has not reached,
    /// `Park::unresolved`, so a step begun that has yet to resolve the
    /// layer hits it; or the step an entry taken back was mapped from), or
    /// from the first step not yet begun where that is earlier.
    ///
    /// On boundary-parked backends (`steps.boundary_parked()`, Vulkan), clamp
    /// publication to `unbegun` after a `SeqCst` fence so already-submitted
    /// GPU batches whose leading `HOST_WRITE -> COMPUTE_SHADER` barrier has
    /// already run cannot read stale or WC-buffered cache lines via
    /// non-coherent weight loads.
    pub fn map_from(&self, expert: usize, record: u32, from: MapStep) {
        match self {
            Self::Tier(tier) => tier.store(expert, record as i32),
            Self::Bank { map, steps } => {
                if steps.boundary_parked() {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    steps.unbegun(|at| map.map(expert, record as usize, at.into()));
                } else {
                    steps.unbegun(|at| map.map(expert, record as usize, from.min(at.into())));
                }
            }
        }
    }

    /// Map `expert` to `record`, its bytes whole, from `from` on or from its
    /// entry's existing `FROM` where its entry already covers an earlier step
    /// ([`StampedMap::map_covering`]): relocating an expert out of a lent
    /// record must not shrink the step range already covered before the
    /// scratch group.
    pub fn map_covering(&self, expert: usize, record: u32, from: MapStep) {
        match self {
            Self::Tier(tier) => tier.store(expert, record as i32),
            Self::Bank { map, steps } => {
                if steps.boundary_parked() {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
                steps.unbegun(|at| map.map_covering(expert, record as usize, from.min(at.into())));
            }
        }
    }

    /// Unmap `expert` from its record `record` from step `from` on where
    /// given (a park's, the first step whose resolution of the map's layer
    /// the device has not reached, `Park::unresolved`, so the record is
    /// free at once; or a prompt group's first, which runs after every step
    /// before it), or from the first step not yet begun where that is
    /// earlier or none is given, where the entry still names `record`
    /// ([`StampedMap::unmap_record`], under the lock a landing's mapping
    /// takes too: a graced record's expert may have been mapped anew
    /// since). A plain word, for every resolution from now: it is unmapped
    /// only from a kept record, which it names (an unmapping of it is read
    /// by every later resolution, so a grace needs no restamp).
    pub fn unmap_from(&self, expert: usize, record: u32, from: Option<UnmapStep>) {
        match self {
            Self::Tier(tier) => tier.store(expert, -1),
            Self::Bank { map, steps } => steps.unbegun(|at| {
                let until = if map.has_device_mirror() {
                    at.into()
                } else {
                    from.map_or(at.into(), |from| from.min(at.into()))
                };
                map.unmap_record(expert, record as usize, until)
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(experts: u64) -> StampedMap {
        let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let words = experts * MAP_WORDS;
        let tensor = seismic::Tensor::shared(&seismic::Charges::tally(&cpu), seismic::Element::i32(), &[experts, MAP_WORDS]).unwrap();
        StampedMap::new(Words::new(tensor, words, 7).unwrap())
    }

    /// A new map holds nothing; a mapped entry holds its record until it is
    /// unmapped, its steps held as pairs past 32 bits.
    #[test]
    fn an_entry_holds_its_record_between_its_map_and_its_unmap() {
        let map = map(3);
        let view = map.view().clone();
        assert_eq!((0..3).map(|expert| view.held(expert)).collect::<Vec<_>>(), [None; 3]);
        map.map(1, 5, MapStep::at((1 << 33) + 2));
        assert_eq!(view.held(1), Some(5));
        assert_eq!(view.load_step(1, MAP_FROM), (1 << 33) + 2);
        map.unmap(1, UnmapStep::at((1 << 33) + 9));
        assert_eq!(view.held(1), None);
        assert_eq!(view.load_step(1, MAP_UNTIL), (1 << 33) + 9);
        assert_eq!(view.load(1, MAP_RECORD), 5, "an unmap leaves the record and FROM");
    }

    /// A map entry's words as the device reads them, against the host's
    /// remapping of an expert unmapped before: its old record `0`, held for
    /// steps `[0, 10)` and reused since (the steps below 10 are past), now
    /// mapped to record `1` from step 5 (a step begun that has not resolved
    /// the layer). Every interleaving of the host's three release stores
    /// with the device's three acquire loads, each word reading old or new
    /// by whether its store came first: a step at 12 must resolve record 1
    /// or nothing, never the reused record 0. The device's order (UNTIL,
    /// FROM, RECORD) against the host's (RECORD, FROM, UNTIL) holds it;
    /// the former order (RECORD read first, FROM and UNTIL stored first)
    /// does not.
    #[test]
    fn no_interleaving_of_a_remap_resolves_a_reused_record() {
        const RECORD: usize = 0;
        const FROM: usize = 1;
        const UNTIL: usize = 2;
        let old = [0u64, 0, 10];
        let new = [1u64, 5, u64::MAX];
        let step = 12;
        // Each merge of the host's stores and the device's loads, as the
        // positions of the loads among the six.
        let torn = |stores: [usize; 3], loads: [usize; 3]| {
            let mut torn = Vec::new();
            for first in 0..6 {
                for second in first + 1..6 {
                    for third in second + 1..6 {
                        let at = [first, second, third];
                        let mut stored = [false; 3];
                        let (mut store, mut load, mut read) = (0, 0, [0u64; 3]);
                        for position in 0..6 {
                            if at.contains(&position) {
                                let word = loads[load];
                                read[word] = if stored[word] { new[word] } else { old[word] };
                                load += 1;
                            } else {
                                stored[stores[store]] = true;
                                store += 1;
                            }
                        }
                        let held = (read[FROM] <= step && step < read[UNTIL]).then_some(read[RECORD]);
                        if held == Some(old[RECORD]) {
                            torn.push(at);
                        }
                    }
                }
            }
            torn
        };
        assert!(torn([RECORD, FROM, UNTIL], [UNTIL, FROM, RECORD]).is_empty(), "the protocol's orders");
        assert!(!torn([FROM, UNTIL, RECORD], [RECORD, UNTIL, FROM]).is_empty(), "the former orders tear");
    }

    /// Regression for Issue #612: on boundary-parked backends (Vulkan,
    /// `!parks_in_kernels`), `LandingMap::Bank::map_reached` and `map_from`
    /// must publish CPU-written bank records from `unbegun` rather than into
    /// already-submitted steps `< unbegun`, whose `DirectBatch::open`
    /// `HOST_WRITE -> COMPUTE_SHADER` barrier has already executed.
    /// In-kernel backends (`parks_in_kernels`) continue publishing to
    /// unresolved in-flight steps.
    #[test]
    fn boundary_parked_bank_map_clamps_publication_to_unbegun() {
        let in_kernel_steps = std::sync::Arc::new(Steps::new(
            crate::planning::FlightDepth::PIPELINED,
            4,
            crate::experts::exchange::Pulse::of(seismic::BackendName::Cuda),
        ));
        let step1 = in_kernel_steps.begin_group(1, None);
        let in_kernel = LandingMap::Bank {
            map: std::sync::Arc::new(map(4)),
            steps: in_kernel_steps.clone(),
        };
        let LandingMap::Bank { map: ref ik_map, .. } = in_kernel else { unreachable!() };
        in_kernel.map_reached(0, 10, Point::START, 0);
        assert_eq!(ik_map.view().resolve(0, step1), Some(10), "in-kernel backend maps into unresolved in-flight step");
        in_kernel.map_from(1, 11, MapStep::at(step1));
        assert_eq!(ik_map.view().resolve(1, step1), Some(11), "in-kernel backend maps from parked step");

        let vk_steps = std::sync::Arc::new(Steps::new(
            crate::planning::FlightDepth::PIPELINED,
            4,
            crate::experts::exchange::Pulse::of(seismic::BackendName::Vulkan),
        ));
        let vk_in_flight = vk_steps.begin_group(1, None);
        let vk_next = vk_steps.next_unbegun();
        assert!(vk_in_flight < vk_next);
        let vk_landing = LandingMap::Bank {
            map: std::sync::Arc::new(map(4)),
            steps: vk_steps.clone(),
        };
        let LandingMap::Bank { map: ref vk_map, .. } = vk_landing else { unreachable!() };
        vk_landing.map_reached(0, 10, Point::START, 0);
        assert_eq!(
            vk_map.view().resolve(0, vk_in_flight),
            None,
            "boundary-parked Vulkan must not expose CPU-written record to already-submitted step < unbegun"
        );
        assert_eq!(
            vk_map.view().resolve(0, vk_next),
            Some(10),
            "boundary-parked Vulkan exposes CPU-written record from unbegun onward"
        );
        vk_landing.map_from(1, 11, MapStep::at(vk_in_flight));
        assert_eq!(
            vk_map.view().resolve(1, vk_in_flight),
            None,
            "boundary-parked Vulkan map_from must clamp to unbegun"
        );
        assert_eq!(vk_map.view().resolve(1, vk_next), Some(11));
    }
}
