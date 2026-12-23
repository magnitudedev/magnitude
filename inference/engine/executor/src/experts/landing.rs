//! A file miss's landing: the expert's stored record, read into a landing
//! record (a staging record, `source::Records`), becomes a record of its
//! group in the bank's resident form, then is mapped and each choice that
//! named it answered (`Answer`): its record word in the request's slot of
//! the layer's file table, and the slot itself once every absent expert is.
//! A read that failed lands nothing and answers -1. Who converts it is
//! fixed by who places the bank's records (`Placer`), never chosen per
//! request:
//!
//! - **Into a host tier** (`Placer::Tier`, a discrete device), and every
//!   read ahead's landing (a hint's, the tier fill's, which no launch waits
//!   on as it lands): the host converts it piece by piece into a ready tier
//!   record (`RowConversion::piece`, whole stored tiles partitioned once
//!   per tier tensor, byte-equal to every device's
//!   repack), then maps it: the layer's tier map names it (`tier[e] = t`, a
//!   release store, only now that its bytes are whole), then answers. It
//!   runs on the host compute executor (`compute`), submitted where its
//!   read ends (the read engine's worker that ends it, `Ticket::on_end`) or
//!   by the watcher where the stored record is already whole in staging:
//!   its pieces convert on any of the executor's workers, then its end maps
//!   the record and answers ([`Converting`]), so no host round trip but the
//!   landing itself is on a miss's path.
//! - **Into the bank** (`Placer::Bank`, unified memory), every demand read
//!   a step's landing launch waits on (`routed_land`): the device converts
//!   it ([`DeviceLanding`]). Each expert's read ends on its own, and its end
//!   appends its entry (staging record, bank record) to the layer's landing
//!   list ([`LandingList`]) and answers its choices, the request's last
//!   absent expert the slot too; the launch's threadgroups, parked on the
//!   list's head, convert each entry as it lands, in landing order, while
//!   the request's later reads run, so past the last read byte only the
//!   last record's conversion remains on the path. The device stores each
//!   entry's DONE once its every item is placed, which frees its staging
//!   record; the device past the launch proves the record's bytes whole,
//!   which maps it and ends the landing.
//!
//! The watcher learns a landing once its end is recorded ([`Ended`],
//! `Directory::landed`).

use super::compute::Urgency;
use super::host_records::Grant;
use super::source::Records;
use super::watcher::Step;
use magnitude_kernels::constants;
use seismic::cpu::repack::RowConversion;

/// What a choice's source word (SOURCE_RECORD) names, by who places the
/// bank's records (`Placer`): -1 no record (the expert absent); where the
/// device does, beside a host tier, tier record t of -2 - t, and a bank
/// record r >= 0 the device's own memory, which the host does not address;
/// where the host does (unified memory, one store), bank record r itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum Source {
    /// No record: the expert is absent.
    Absent,
    /// A record of the device's own memory.
    Device,
    /// The host view's record.
    Host(usize),
}

impl Source {
    /// What `word` names where `placer` places. Where the host places, no
    /// word is below -1: the device writes none.
    pub(in crate::experts) fn of(placer: crate::planning::Placer, word: i32) -> Self {
        use crate::planning::Placer;
        match (placer, word) {
            (_, -1) => Self::Absent,
            (Placer::Tier, 0..) => Self::Device,
            (Placer::Tier, ..=-2) => Self::Host((-2 - word) as usize),
            (Placer::Bank, 0..) => Self::Host(word as usize),
            (Placer::Bank, ..=-2) => panic!("source {word} names no record where the bank places its own"),
        }
    }
}

/// The source word of host view record `record` where `placer` places
/// ([`Source::of`]'s inverse).
pub(in crate::experts) fn host_source(placer: crate::planning::Placer, record: usize) -> i32 {
    match placer {
        crate::planning::Placer::Tier => -2 - record as i32,
        crate::planning::Placer::Bank => record as i32,
    }
}

/// Derive the per-piece source byte size for host-side expert conversion from
/// the record's byte size and available worker threads, bounded to a single
/// L2-resident working set (`<= 256 KiB`) and aligned to at least one quant
/// tile (`row_bytes`).
fn conversion_piece_bytes(record_bytes: usize, worker_threads: usize, row_bytes: usize) -> usize {
    const L2_WORKING_SET: usize = 256 << 10;
    let workers = worker_threads.max(1);
    let per_worker = record_bytes.div_ceil(workers).min(L2_WORKING_SET);
    per_worker.max(row_bytes.max(1))
}

#[cfg(test)]
mod m16_conversion_piece_tests {
    use super::*;

    #[test]
    fn conversion_piece_scales_with_record_bytes_and_workers() {
        // 1 MiB record across 16 workers -> 64 KiB/piece (not hardcoded 128 KiB).
        assert_eq!(conversion_piece_bytes(1 << 20, 16, 4096), 64 << 10);
        // 1 MiB record across 4 workers -> 256 KiB/piece (L2-bounded).
        assert_eq!(conversion_piece_bytes(1 << 20, 4, 4096), 256 << 10);
        // 8 MiB record across 4 workers -> capped at 256 KiB L2 working set.
        assert_eq!(conversion_piece_bytes(8 << 20, 4, 4096), 256 << 10);
        // Never smaller than one quant tile row.
        assert_eq!(conversion_piece_bytes(2048, 8, 4096), 4096);
    }
}

/// A landing launch's landing list (streaming_words.seismic's: a decode
/// layer's, `routed_land`; a scratch round's of a layer, `routed_round`),
/// as its one host writer appends to it. Each record whose read landed is
/// an entry, in landing order: the record it converts from (LANDING_FROM:
/// a staging or conveyor record, or a scratch slot s as -1 - s), the record
/// it converts into (LANDING_TO), then the head (LANDING_HEAD: the step's
/// low word, and the count landed above it) in one 64-bit release store,
/// so the launch's threadgroups, each parked on the head for the entry it
/// claimed, convert every entry as it lands. A head whose low word is
/// another step's counts none: the first entry of a step is its first
/// head. The device stores an entry's DONE (LANDING_DONE, the step's low
/// word) once it has placed the entry's every item, so its record
/// converted from is read; the host never resets it, comparing it with the
/// step's low word.
pub(crate) struct LandingList {
    words: super::Words,
    /// What an entry may name: its from record below `from` (or one of
    /// `lent` scratch slots), its to record below `to`.
    bounds: super::ListBounds,
    entries: usize,
    /// The step the head lists and the entries appended for it, one
    /// appender at a time.
    head: std::sync::Mutex<(Step, usize)>,
}

impl LandingList {
    /// `words`, a landing list of every entry its words hold
    /// (LANDING_ENTRY), naming records within `bounds`. Words that end
    /// within an entry are an invariant violation.
    pub fn new(words: super::Words, bounds: super::ListBounds) -> Self {
        let (first, stride) = (constants::LANDING_ENTRY(0), constants::LANDING_ENTRY(1) - constants::LANDING_ENTRY(0));
        let entries = (words.len() as u64 - first) / stride;
        assert_eq!(constants::LANDING_ENTRY(entries), words.len() as u64, "a landing list's words hold whole entries");
        Self { words, bounds, entries: entries as usize, head: std::sync::Mutex::new((0, 0)) }
    }

    /// The most entries the list holds.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// The word `word` of entry `entry`.
    fn word(entry: usize, word: u64) -> usize {
        (constants::LANDING_ENTRY(entry as u64) + word) as usize
    }

    /// Append `(from, to)` for step `sequence` with zero per-tensor lead
    /// offsets (used by `routed_round` scratch rounds).
    pub fn append(&self, sequence: Step, from: i32, to: i32) -> Option<usize> {
        self.append_with_leads(sequence, from, to, [0, 0, 0])
    }

    /// Append `(from, to, leads)` for step `sequence`: its entry and per-tensor
    /// `[gate, up, down]` byte lead offsets inside the staged record, then the
    /// head counting it. None where the list lists a later step already: the
    /// device is past this step's launch, which converts nothing more. An
    /// entry past the list, or a pair outside its bounds, is an invariant
    /// violation.
    pub fn append_with_leads(&self, sequence: Step, from: i32, to: i32, leads: [u32; 3]) -> Option<usize> {
        let mut head = self.head.lock().expect("a landing list's head");
        if sequence < head.0 {
            return None;
        }
        if sequence > head.0 {
            *head = (sequence, 0);
        }
        let entry = head.1;
        assert!(entry < self.entries, "landing entry {entry} of a list of {}", self.entries);
        assert!(self.bounds.admits(from, to), "landing entry {entry}, ({from}, {to}), outside {:?}", self.bounds);
        self.words.store(Self::word(entry, constants::LANDING_FROM), from);
        self.words.store(Self::word(entry, constants::LANDING_TO), to);
        self.words.store(Self::word(entry, constants::LANDING_LEAD_GATE), i32::try_from(leads[0]).expect("gate lead fits i32"));
        self.words.store(Self::word(entry, constants::LANDING_LEAD_UP), i32::try_from(leads[1]).expect("up lead fits i32"));
        self.words.store(Self::word(entry, constants::LANDING_LEAD_DOWN), i32::try_from(leads[2]).expect("down lead fits i32"));
        head.1 += 1;
        let low = super::watcher::low_word(sequence) as u32;
        self.words.store_u64(constants::LANDING_HEAD as usize, u64::from(low) | (head.1 as u64) << 32);
        Some(entry)
    }

    /// Whether the device stored entry `entry`'s DONE for step `sequence`:
    /// it placed the entry's every item, so its record converted from is
    /// read.
    pub fn done(&self, sequence: Step, entry: usize) -> bool {
        self.words.load(Self::word(entry, constants::LANDING_DONE)) == super::watcher::low_word(sequence)
    }

    /// The entries the head counts for step `sequence`, each (from, to), as
    /// the device reads them.
    #[cfg(test)]
    pub fn listed(&self, sequence: Step) -> Vec<(i32, i32)> {
        let head = self.words.load_u64(constants::LANDING_HEAD as usize);
        let count = match head as u32 == super::watcher::low_word(sequence) as u32 {
            true => (head >> 32) as usize,
            false => 0,
        };
        (0..count)
            .map(|entry| (self.words.load(Self::word(entry, constants::LANDING_FROM)), self.words.load(Self::word(entry, constants::LANDING_TO))))
            .collect()
    }

    /// Place entry `entry` as the device does once it converted it: its
    /// DONE, the step's low word.
    #[cfg(test)]
    pub fn place(&self, sequence: Step, entry: usize) {
        self.words.store(Self::word(entry, constants::LANDING_DONE), super::watcher::low_word(sequence));
    }
}

/// Where a [`DeviceLanding`] is: its read running; its entry appended to
/// its landing list, whose DONE frees its staging record, once seen;
/// ended.
enum Device {
    Reading,
    Appended { entry: usize, grant: Grant, done: bool },
    Ended,
}

/// A miss the device converts (`routed_land`, where the bank places): its
/// read's end appends its entry to its layer's landing list
/// ([`Self::append`]) and answers its choices; the launch converts it as
/// it lands and stores the entry's DONE, which frees its staging record
/// ([`Self::converted`]); the device past the launch proves its bytes
/// whole, which maps its record ([`Self::end`]). Until then its record is
/// a landing's, held by the directory as any landing's. One that drops
/// without its end never landed, as a [`Converting`].
pub(in crate::experts) struct DeviceLanding {
    list: std::sync::Arc<LandingList>,
    at: super::directory::Point,
    state: std::sync::Mutex<Device>,
    ended: Ended,
    account: std::sync::Arc<LandingAccount>,
    /// True on boundary-parked backends (Vulkan, `!parks_in_kernels`), where
    /// `routed_land` stamps `LANDING_DONE` from workgroup 0 without cross-WG
    /// arrival synchronization and relies on the host reading `LANDING_DONE`
    /// only once the submission has completed (`self.at < past`).
    boundary_parked: bool,
}

impl DeviceLanding {
    /// The device converts a landing of the request at `at` listed in
    /// `list`, its layer's.
    pub fn new(
        list: std::sync::Arc<LandingList>,
        at: super::directory::Point,
        ended: Ended,
        account: std::sync::Arc<LandingAccount>,
        boundary_parked: bool,
    ) -> Self {
        Self { list, at, state: std::sync::Mutex::new(Device::Reading), ended, account, boundary_parked }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Device> {
        self.state.lock().expect("a device landing")
    }

    /// Its read landed whole in staging record `staged` with per-tensor byte
    /// lead offsets `tensor_leads` (`[gate, up, down]` for gated layers,
    /// `[up, down]` for ungated layers), for the bank record `grant` takes:
    /// append its entry. Whether it did: not once the list lists a later step,
    /// the device past this one's launch, when it ends not landed.
    pub fn append(&self, grant: Grant, staged: u32, tensor_leads: &[usize]) -> bool {
        let to_u32 = |lead: usize| u32::try_from(lead).expect("staging lead fits u32");
        let leads = match tensor_leads {
            [] => [0, 0, 0],
            [a] => [to_u32(*a), 0, 0],
            [up, down] => [0, to_u32(*up), to_u32(*down)],
            [gate, up, down] => [to_u32(*gate), to_u32(*up), to_u32(*down)],
            other => panic!("DeviceLanding expects at most 3 routed tensor leads, got {}", other.len()),
        };
        let to = i32::try_from(grant.record()).expect("bank records fit i32");
        let from = i32::try_from(staged).expect("staging records fit i32");
        let mut state = self.state();
        assert!(matches!(*state, Device::Reading), "a device landing appends once");
        match self.list.append_with_leads(self.at.sequence, from, to, leads) {
            Some(entry) => {
                *state = Device::Appended { entry, grant, done: false };
                true
            }
            None => {
                *state = Device::Ended;
                drop(state);
                self.ended.set(false);
                false
            }
        }
    }

    /// Whether the device stored its entry's DONE: its staging record is
    /// read, and frees. On boundary-parked backends (`boundary_parked == true`,
    /// Vulkan), `LANDING_DONE` is stamped without cross-workgroup arrival
    /// synchronization and is valid only once `past` advances past `self.at`.
    pub fn converted(&self, past: super::directory::Point) -> bool {
        if self.boundary_parked && self.at >= past {
            return false;
        }
        match &mut *self.state() {
            Device::Appended { entry, done, .. } => {
                *done = *done || self.list.done(self.at.sequence, *entry);
                *done
            }
            Device::Reading | Device::Ended => false,
        }
    }

    /// Whether the device is past its launch at `past`: then its record is
    /// mapped and its end set landed where the device stored its DONE, else
    /// (the launch stopped before it: its slot failed, or its wait expired)
    /// its end set not landed. One still reading ends once its read does.
    pub fn end(&self, past: super::directory::Point) {
        if self.at >= past {
            return;
        }
        let mut state = self.state();
        let Device::Appended { entry, done, .. } = &*state else {
            return;
        };
        let landed = *done || self.list.done(self.at.sequence, *entry);
        let Device::Appended { grant, .. } = std::mem::replace(&mut *state, Device::Ended) else {
            unreachable!("matched above");
        };
        drop(state);
        if landed {
            grant.map();
            self.account.device.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.ended.set(landed);
    }
}

impl Drop for DeviceLanding {
    fn drop(&mut self) {
        if self.ended.get().is_none() {
            self.ended.set(false);
        }
    }
}

/// How a stored record becomes its resident form: as stored, its bytes, or
/// by its row conversion over records of `rows` rows of `k` values.
#[derive(Clone, Copy, Debug)]
pub(in crate::experts) enum Conversion {
    Stored,
    Rows { conversion: &'static RowConversion, rows: usize, k: usize },
}

impl Conversion {
    /// Convert a complete stored record `stored` into the resident byte slice
    /// `into`, byte-identical to [`LandedRecord::convert`].
    pub(in crate::experts) fn convert_into(self, stored: &[u8], into: &mut [u8]) {
        match self {
            Conversion::Stored => into[..stored.len()].copy_from_slice(stored),
            Conversion::Rows { conversion, rows, k } => {
                let row = conversion.source_bytes(conversion.tile(), k);
                let piece_bytes = conversion_piece_bytes(stored.len(), 1, row);
                let tiles = std::num::NonZeroUsize::new((piece_bytes / row).max(1))
                    .expect("at least one tile a piece");
                for (from, to) in conversion.pieces(k, rows, tiles).expect("a tier tensor's rows convert") {
                    conversion
                        .piece(k, rows, from, stored, &mut into[to])
                        .expect("a tier tensor's pieces convert");
                }
            }
        }
    }
}

/// Source rows (bytes for a direct copy) and the disjoint destination
/// bytes one worker writes, relative to the start of each record.
type ConversionPiece = (std::ops::Range<usize>, std::ops::Range<usize>);

/// A decode miss can be the only job ready. Split it across workers.
/// The prompt conveyor submits whole experts in bulk. Give each piece
/// a full L2 working set there so the workers spend less time taking
/// pieces under the shared compute queue lock.
struct ConversionPieces {
    pipelined: Box<[ConversionPiece]>,
    conveyor: Box<[ConversionPiece]>,
}

/// One routed tensor of a group's host tier: its records, and how a stored
/// record of it converts into one.
#[derive(Clone)]
pub(in crate::experts) struct TierTensor {
    pub records: Records,
    pub conversion: Conversion,
    // Every expert in this group has the same layout. Share just the
    // ranges so a read completion can post work without querying CPU
    // availability or allocating a piece list on the way to FILE_ANSWER.
    pieces: std::sync::Arc<ConversionPieces>,
}

impl TierTensor {
    /// The records of `records` converting stored records of `source` into
    /// `resident`, `matrix` rows of values each, `stored` bytes: as stored,
    /// or by the CPU backend's registered row conversion, whose bytes equal
    /// every device repack's; why neither holds.
    pub fn new(records: Records, source: seismic::Element, resident: seismic::Element, matrix: [u64; 2], stored: u64) -> Result<Self, String> {
        let form = format!("{} -> {} [{}, {}]", source.name(), resident.name(), matrix[0], matrix[1]);
        if source == resident {
            return match stored <= records.bytes() {
                true => {
                    let bytes = usize::try_from(stored).expect("a stored record the host addresses");
                    let copy = || Box::new([(0..bytes, 0..bytes)]);
                    let pieces = ConversionPieces { pipelined: copy(), conveyor: copy() };
                    Ok(Self { records, conversion: Conversion::Stored, pieces: pieces.into() })
                }
                false => Err(format!("{form}: a stored record exceeds its tier record")),
            };
        }
        let conversion = seismic::cpu::repack::resolve(source.name(), resident.name())
            .ok_or_else(|| format!("{form}: no host conversion into a row layout"))?;
        let [rows, k] = matrix.map(|extent| extent as usize);
        let converted = conversion
            .stored_row_bytes(k)
            .map(|row| rows.next_multiple_of(conversion.tile()) * row)
            .ok_or_else(|| format!("{form}: the target holds no such row"))?;
        if conversion.source_bytes(rows, k) as u64 != stored || converted as u64 > records.bytes() {
            return Err(format!("{form}: a stored record does not convert into one tier record"));
        }
        let row = conversion.source_bytes(conversion.tile(), k);
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let split = |parallelism| {
            let piece_bytes = conversion_piece_bytes(stored as usize, parallelism, row);
            let tiles = std::num::NonZeroUsize::new((piece_bytes / row).max(1)).expect("at least one tile a piece");
            conversion.pieces(k, rows, tiles).expect("a tier tensor's rows convert").collect()
        };
        let pieces = ConversionPieces { pipelined: split(workers), conveyor: split(1) };
        Ok(Self { records, conversion: Conversion::Rows { conversion, rows, k }, pieces: pieces.into() })
    }

    /// Its record `record` alone, which a landing into it writes: held
    /// whole while the landing is in flight, which a shrink never evicts
    /// (`HostRecords::evictable`).
    pub fn landed(&self, record: u32) -> LandedRecord {
        let records = Records::new(vec![Some(self.records.tensor(u64::from(record)).clone())], self.records.bytes()).expect("a held tier record is a record of its own");
        LandedRecord(Self { records, conversion: self.conversion, pieces: self.pieces.clone() })
    }
}

/// The one tier record of a tensor a landing writes ([`TierTensor::landed`]).
pub(in crate::experts) struct LandedRecord(TierTensor);

impl LandedRecord {
    fn pieces(&self) -> &ConversionPieces {
        &self.0.pieces
    }

    /// Convert piece `(from, to)` of stored record `stored` (the whole
    /// record, which a row conversion's piece reads its rows `from` of)
    /// into the tier record.
    ///
    /// # Safety
    ///
    /// No read lands in `stored` and no device work reads or writes the
    /// record until its landing ends, and no other piece of it writes `to`.
    unsafe fn convert(&self, stored: &[u8], (from, to): ConversionPiece) {
        let LandedRecord(TierTensor { records, conversion, .. }) = self;
        // SAFETY: the caller's; the pieces' ranges are disjoint, so this one
        // alone writes `to`.
        assert!(to.end as u64 <= records.bytes(), "a piece past its tier record");
        let held = records.hold(0);
        let into = unsafe { std::slice::from_raw_parts_mut(held.address().as_ptr().add(to.start), to.len()) };
        match *conversion {
            Conversion::Stored => into.copy_from_slice(&stored[from]),
            Conversion::Rows { conversion, rows, k } => {
                conversion.piece(k, rows, from, stored, into).expect("a tier tensor's pieces convert")
            }
        }
        // Drain per-core x86 write-combining buffers when `records` is backed
        // by uncached `Contract::Upload` memory (e.g. Vulkan unified bank
        // slabs) before any cross-core gate signal or map store.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// One routed tensor of an expert's landing: its staging `records` and record
/// index `staged`, the `lead` byte offset inside that staging record where the
/// stored payload begins (`0` unless widened via `AlignedRange`), its stored
/// `bytes`, and the destination `tier` record.
pub(in crate::experts) struct LandingTensor {
    pub staging: Records,
    pub staged: u64,
    pub lead: usize,
    pub bytes: u64,
    pub tier: LandedRecord,
}

/// One expert's landing, its claim's `grant` (its expert and tier record):
/// from each routed tensor's staging record into the grant's tier record of
/// the tensor (that record alone, [`TierTensor::landed`]), then mapped by the
/// grant ([`Converting`] / [`PipelinedLanding`], [`Grant::map`]).
pub(in crate::experts) struct Landing {
    pub tensors: Vec<LandingTensor>,
    pub grant: Grant,
}

/// Whether a landing has ended and how: unset while it converts, then
/// whether it landed (its record mapped) or not (its read failed, or its
/// conversion never ended). Set once, before any answer it publishes, so a
/// device past its answer proves it set; setting it is one of its load's
/// events (`Events`).
#[derive(Clone)]
pub(in crate::experts) struct Ended {
    landed: std::sync::Arc<std::sync::OnceLock<bool>>,
    events: std::sync::Arc<super::events::Events>,
    completed: Option<(
        super::staging::Staged,
        std::sync::Arc<std::sync::Mutex<Vec<super::staging::Staged>>>,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    )>,
}

impl Ended {
    /// A landing's end, unset, which is an event of `events` once set.
    pub fn new(events: &std::sync::Arc<super::events::Events>) -> Self {
        Self { landed: Default::default(), events: events.clone(), completed: None }
    }

    /// Like [`Self::new`], also pushing `staged` into `completed` and setting
    /// `has_completed` with `Release` ordering when [`Self::set`] fires so
    /// `Prefetch::settle` runs in `O(completions)` instead of scanning all
    /// in-flight entries on empty wakes.
    pub fn new_notifying(
        events: &std::sync::Arc<super::events::Events>,
        staged: super::staging::Staged,
        completed: std::sync::Arc<std::sync::Mutex<Vec<super::staging::Staged>>>,
        has_completed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Self {
            landed: Default::default(),
            events: events.clone(),
            completed: Some((staged, completed, has_completed)),
        }
    }

    /// How it ended, none while it runs.
    pub fn get(&self) -> Option<bool> {
        self.landed.get().copied()
    }

    /// It ended, landed or not.
    pub fn set(&self, landed: bool) {
        self.landed.set(landed).expect("a landing ends once");
        if let Some((staged, queue, flag)) = &self.completed {
            queue.lock().expect("completed landings queue").push(*staged);
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
        self.events.notify();
    }
}

/// A landing as the executor runs it (`compute::Job`): every routed
/// tensor's pieces, then its end: the record mapped, its end set landed,
/// then `then` (its answers, as its submitter chose them). One that drops
/// without its end (a piece panicked, or the executor stopped first) ends
/// not landed: every landing ends.
pub(in crate::experts) struct Converting {
    landing: Landing,
    ended: Ended,
    /// Each piece: its tensor, and its (stored, tier) byte ranges.
    pieces: Vec<(usize, ConversionPiece)>,
    then: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// How urgently its pieces run (`compute::Job::want`): a step's
    /// miss's, or a hint's until a request names its expert.
    urgency: std::sync::Arc<Urgency>,
    /// Set by the submitter to cancel this conversion before completion:
    /// remaining pieces skip work, the tier record is not mapped, and
    /// `ended` is set `false`.
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The load's landings' account; when it was submitted and when a
    /// worker began its first piece; its pieces' worker time so far, in
    /// nanoseconds.
    account: std::sync::Arc<LandingAccount>,
    submitted: std::time::Instant,
    began: std::sync::OnceLock<std::time::Instant>,
    worked: std::sync::atomic::AtomicU64,
}

/// One kind of landing's terms over a load, each summed in nanoseconds
/// over the landings it is measured on: its read (from its request's
/// notice to its read's end; only a landing a request named when it was
/// read has one), then on the executor its wait (from its submission to
/// its first piece begun), its conversion (from then to its end, the path
/// a waiting choice sees), and its pieces' worker time (summed over the
/// workers that ran them at once: what the conversion costs the host, not
/// how long it takes).
#[derive(Default)]
pub(in crate::experts) struct LandingTerms {
    landings: std::sync::atomic::AtomicU64,
    reads: std::sync::atomic::AtomicU64,
    read: std::sync::atomic::AtomicU64,
    queued: std::sync::atomic::AtomicU64,
    converting: std::sync::atomic::AtomicU64,
    worked: std::sync::atomic::AtomicU64,
}

/// The host's landings' account over a load, by their urgency as they
/// ended (waited: a step waited for it; else a hint's no request named),
/// the landings the device converted, and the landings that waited for a
/// record past grace and how long; logged as the watcher stops.
#[derive(Default)]
pub(in crate::experts) struct LandingAccount {
    demand: LandingTerms,
    hinted: LandingTerms,
    pub waits: std::sync::atomic::AtomicU64,
    pub waited: std::sync::atomic::AtomicU64,
    /// The landings the device converted (`routed_land` or GPU `routed_round`).
    pub device: std::sync::atomic::AtomicU64,
    /// Resident bytes converted on the device by completed GPU prefill batches.
    pub device_bytes: std::sync::atomic::AtomicU64,
}

impl LandingAccount {
    pub fn add(counter: &std::sync::atomic::AtomicU64, elapsed: std::time::Duration) {
        counter.fetch_add(elapsed.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// A step's miss's read, from its request's notice to its end.
    pub fn read(&self, elapsed: std::time::Duration) {
        Self::add(&self.demand.read, elapsed);
        self.demand.reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// One line of the account: each kind's landings, and each term's mean
    /// over the landings it is measured on.
    pub fn line(&self) -> String {
        let load = |counter: &std::sync::atomic::AtomicU64| counter.load(std::sync::atomic::Ordering::Relaxed);
        let ms = |nanos: u64, over: u64| nanos as f64 / 1e6 / over.max(1) as f64;
        let terms = |name: &str, terms: &LandingTerms| {
            let landings = load(&terms.landings);
            format!(
                "{name} {landings}: read {:.3} ms (mean of {}), queued {:.3} ms, converting {:.3} ms, worker time {:.3} ms",
                ms(load(&terms.read), load(&terms.reads)),
                load(&terms.reads),
                ms(load(&terms.queued), landings),
                ms(load(&terms.converting), landings),
                ms(load(&terms.worked), landings),
            )
        };
        let device = load(&self.device);
        let device_bytes = load(&self.device_bytes);
        let device_str = if device_bytes > 0 {
            format!("on the device {device} ({:.1} MB)", device_bytes as f64 / 1e6)
        } else {
            format!("on the device {device}")
        };
        format!(
            "landings, each term a landing's mean: {}; {}; {device_str}; waits for a record {} ({:.1} ms in all)",
            terms("demand", &self.demand),
            terms("hinted", &self.hinted),
            load(&self.waits),
            ms(load(&self.waited), 1),
        )
    }
}

impl Converting {
    /// `landing` converted at `urgency`, mapped, `ended` set landed, then
    /// `then`.
    ///
    /// # Safety
    ///
    /// The stored records are whole and no read lands in them, and no
    /// device work reads or writes the tier record (it is ready: unmapped
    /// past every step that could resolve it), until it ends.
    pub unsafe fn new(
        landing: Landing,
        urgency: std::sync::Arc<Urgency>,
        account: std::sync::Arc<LandingAccount>,
        ended: Ended,
        then: impl FnOnce() + Send + 'static,
    ) -> Self {
        let pieces = landing
            .tensors
            .iter()
            .enumerate()
            .flat_map(|(index, tensor)| tensor.tier.pieces().conveyor.iter().cloned().map(move |piece| (index, piece)))
            .collect();
        Self {
            landing,
            ended,
            pieces,
            then: std::sync::Mutex::new(Some(Box::new(then))),
            urgency,
            cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            account,
            submitted: std::time::Instant::now(),
            began: std::sync::OnceLock::new(),
            worked: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// A handle that cancels this conversion before completion: setting it
    /// skips remaining pieces, leaves the tier record unmapped, and sets
    /// `ended` to `false`.
    pub fn cancel_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.cancelled.clone()
    }
}

impl Drop for Converting {
    /// A landing dropped before its end never landed: its record mapped
    /// nothing, and its end says so.
    fn drop(&mut self) {
        if self.ended.get().is_none() {
            self.ended.set(false);
        }
    }
}

// SAFETY: the workers that run its pieces share it: each piece reads its
// stored record and writes its own range of the tier record, disjoint from
// every other piece's (`LandedRecord::pieces`), and the end runs alone, after
// every piece.
unsafe impl Sync for Converting {}

impl super::compute::Job for Converting {
    fn pieces(&self) -> usize {
        self.pieces.len()
    }

    fn piece(&self, index: usize) {
        if self.cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let (tensor_idx, piece) = self.pieces[index].clone();
        let tensor = &self.landing.tensors[tensor_idx];
        // SAFETY: `new`'s: the stored record is whole and nothing lands in
        // it, nothing reads the tier record, and this piece alone writes
        // its range.
        let started = std::time::Instant::now();
        self.began.get_or_init(|| started);
        let held = tensor.staging.hold(tensor.staged);
        unsafe { tensor.tier.convert(held.as_slice_at(tensor.lead, tensor.bytes), piece) };
        LandingAccount::add(&self.worked, started.elapsed());
    }

    /// Every piece is converted, so the record's bytes are whole: map it
    /// ([`Grant::map`]), then answer. If cancelled before completion, skip
    /// mapping and mark `ended` as `false` so `Directory::unlanded` returns
    /// the tier record cleanly.
    fn end(&self) {
        if self.cancelled.load(std::sync::atomic::Ordering::Acquire) {
            self.ended.set(false);
            return;
        }
        let (waited, hastened_at) = self.urgency.waited_since();
        let terms = match waited {
            true => &self.account.demand,
            false => &self.account.hinted,
        };
        let began = *self.began.get().expect("a landing's end follows its pieces");
        let submitted = hastened_at.map_or(self.submitted, |at| self.submitted.max(at));
        LandingAccount::add(&terms.queued, began.saturating_duration_since(submitted));
        LandingAccount::add(&terms.converting, began.elapsed());
        terms.worked.fetch_add(self.worked.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
        terms.landings.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.landing.grant.map();
        self.ended.set(true);
        if let Some(then) = self.then.lock().expect("a landing's end").take() {
            then();
        }
    }

    fn want(&self) -> seismic_io::Want {
        self.urgency.get()
    }

    fn priority_key(&self) -> u64 {
        self.urgency.key()
    }
}

/// Shared completion barrier for a per-tensor pipelined expert landing:
/// each routed tensor (`gate`, `up`, `down`) is submitted to [`super::compute::Compute`]
/// as a [`TensorConverting`] job the instant its own NVMe read finishes,
/// overlapping conversion of completed tensors with sibling NVMe reads.
/// The expert's tier record is mapped and `ended` is set ONLY once every
/// tensor has either finished converting or been accounted failed/cancelled,
/// guaranteeing staging is never freed while any worker still reads it.
struct PipelinedState {
    grant: std::sync::Mutex<Option<Grant>>,
    ended: Ended,
    then: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    urgency: std::sync::Arc<Urgency>,
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    failed: std::sync::atomic::AtomicBool,
    remaining: std::sync::atomic::AtomicUsize,
    account: std::sync::Arc<LandingAccount>,
    submitted: std::sync::OnceLock<std::time::Instant>,
    began: std::sync::OnceLock<std::time::Instant>,
    worked: std::sync::atomic::AtomicU64,
}

impl PipelinedState {
    fn tensor_done(&self) {
        if self.remaining.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) != 1 {
            return;
        }
        let ok = !self.failed.load(std::sync::atomic::Ordering::Acquire)
            && !self.cancelled.load(std::sync::atomic::Ordering::Acquire);
        let grant = self.grant.lock().expect("a pipelined landing's grant").take();
        if !ok {
            drop(grant);
            self.ended.set(false);
            return;
        }
        let (waited, hastened_at) = self.urgency.waited_since();
        let terms = match waited {
            true => &self.account.demand,
            false => &self.account.hinted,
        };
        if let (Some(&submitted), Some(&began)) = (self.submitted.get(), self.began.get()) {
            let submitted = hastened_at.map_or(submitted, |at| submitted.max(at));
            LandingAccount::add(&terms.queued, began.saturating_duration_since(submitted));
            LandingAccount::add(&terms.converting, began.elapsed());
        }
        terms.worked.fetch_add(self.worked.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
        terms.landings.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(grant) = grant {
            grant.map();
        }
        self.ended.set(true);
        if let Some(then) = self.then.lock().expect("a pipelined landing's end").take() {
            then();
        }
    }
}

impl Drop for PipelinedState {
    fn drop(&mut self) {
        if self.ended.get().is_none() {
            self.ended.set(false);
        }
    }
}

/// Handle coordinating per-tensor pipelined conversion of one expert's
/// `tensor_count` routed tensors.
#[derive(Clone)]
pub(in crate::experts) struct PipelinedLanding {
    state: std::sync::Arc<PipelinedState>,
}

/// Lazy host-tier fallback payload for a direct GPU-repacked demand miss:
/// untouched on the normal VRAM-allocated path (dropped unmapped when GPU H2D
/// retires, releasing `StagingPool` immediately with zero CPU conversion), and
/// submitted at `Urgency::waited()` ONLY if `DemandSlotClaim::Overflow` occurs.
struct RawHostFallback {
    grant: Grant,
    tensors: Vec<LandingTensor>,
    account: std::sync::Arc<LandingAccount>,
    compute: super::compute::Compute,
    then: Box<dyn FnOnce() + Send>,
}

struct RawDirectState {
    fallback: std::sync::Mutex<Option<RawHostFallback>>,
    ended: Ended,
}

impl RawDirectState {
    /// Submit the deferred HostTier CPU conversion at demand priority for a
    /// rare VRAM `Overflow`, transferring `ended` ownership to `PipelinedLanding`.
    fn run_fallback(&self) {
        let Some(fb) = self.fallback.lock().expect("raw direct fallback").take() else {
            return;
        };
        let pipelined = PipelinedLanding::new(
            fb.grant,
            fb.tensors.len(),
            Urgency::waited(),
            fb.account,
            self.ended.clone(),
            fb.then,
        );
        for tensor in fb.tensors {
            // SAFETY: NVMe read has finished, staging is held until `ended` is
            // set by `pipelined`, and the HostTier record is unmapped until
            // `grant.map()` fires at `pipelined` completion.
            unsafe { pipelined.submit_tensor(tensor, &fb.compute) };
        }
    }
}

enum RawH2dHoldInner {
    Pipelined(std::sync::Arc<PipelinedState>),
    Direct(std::sync::Arc<RawDirectState>),
}

/// Guard keeping a demand landing's raw staging record pinned until GPU raw
/// H2D + repack has retired on `DecodeBack`.
pub(in crate::experts) struct RawH2dHold {
    inner: RawH2dHoldInner,
}

/// Ownership ticket for a full-duplex async D2H HostTier warm copy: maps
/// `grant` and marks `ended` landed (`true`) ONLY once the D2H transfer event
/// completes; dropping without calling [`Self::finish(true)`] cleanly drops
/// `grant` unmapped and marks `ended` unlanded (`false`).
pub(in crate::experts) struct D2hWarmTicket {
    grant: Option<Grant>,
    ended: Ended,
    then: Option<Box<dyn FnOnce() + Send>>,
}

impl D2hWarmTicket {
    /// Complete the HostTier warm copy: `ok == true` maps `HostTier` and fires
    /// `ended.set(true)`; `ok == false` drops `grant` unmapped and fires
    /// `ended.set(false)`.
    pub fn finish(mut self, ok: bool) {
        let grant = self.grant.take();
        let then = self.then.take();
        if ok {
            if let Some(grant) = grant {
                grant.map();
            }
            if self.ended.get().is_none() {
                self.ended.set(true);
            }
            if let Some(then) = then {
                then();
            }
        } else {
            drop(grant);
            if self.ended.get().is_none() {
                self.ended.set(false);
            }
        }
    }
}

impl Drop for D2hWarmTicket {
    fn drop(&mut self) {
        let _ = self.grant.take();
        let _ = self.then.take();
        if self.ended.get().is_none() {
            self.ended.set(false);
        }
    }
}

impl RawH2dHold {
    /// Take ownership of the HostTier `Grant` + `Ended` handle to warm
    /// `HostTier` via full-duplex async D2H after GPU `repack_weight` lands
    /// into VRAM. Returns `None` if already taken or not a `Direct` hold.
    pub fn take_d2h_ticket(&self) -> Option<D2hWarmTicket> {
        let RawH2dHoldInner::Direct(state) = &self.inner else {
            return None;
        };
        let fb = state.fallback.lock().expect("raw direct fallback").take()?;
        Some(D2hWarmTicket {
            grant: Some(fb.grant),
            ended: state.ended.clone(),
            then: Some(fb.then),
        })
    }

    /// Detach any unused fallback [`LandingTensor`]s (for off-thread drop so
    /// the caller never runs synchronous backend `Allocation::drop`) and
    /// immediately drop the unused `HostTier` [`Grant`] + mark `ended`
    /// unlanded (`false`) so `Prefetch::settle` recycles `StagingPool` and
    /// `HostTier` without waiting for `DecodeBack` retirement.
    ///
    /// Idempotent: returns empty if fallback was already taken by
    /// [`Self::take_d2h_ticket`], `run_fallback`, or a prior call.
    pub fn finish_unlanded_tensors(&self) -> Vec<LandingTensor> {
        let RawH2dHoldInner::Direct(state) = &self.inner else {
            return Vec::new();
        };
        let Some(fb) = state.fallback.lock().expect("raw direct fallback").take() else {
            return Vec::new();
        };
        let RawHostFallback {
            grant,
            tensors,
            account: _,
            compute: _,
            then: _,
        } = fb;
        drop(grant);
        if state.ended.get().is_none() {
            state.ended.set(false);
        }
        tensors
    }

    /// Create a direct zero-CPU-repack hold whose `StagingPool` record is
    /// released immediately when GPU H2D retires (dropping `grant` unmapped so
    /// `Directory::unlanded` frees the `HostTier` slot cleanly), while retaining
    /// lazy `Urgency::waited()` CPU fallback for rare VRAM `Overflow`.
    pub fn direct(
        grant: Grant,
        tensors: Vec<LandingTensor>,
        account: std::sync::Arc<LandingAccount>,
        compute: super::compute::Compute,
        ended: Ended,
        then: impl FnOnce() + Send + 'static,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            inner: RawH2dHoldInner::Direct(std::sync::Arc::new(RawDirectState {
                fallback: std::sync::Mutex::new(Some(RawHostFallback {
                    grant,
                    tensors,
                    account,
                    compute,
                    then: Box::new(then),
                })),
                ended,
            })),
        })
    }
}

impl Drop for RawH2dHold {
    fn drop(&mut self) {
        match &self.inner {
            RawH2dHoldInner::Pipelined(state) => state.tensor_done(),
            RawH2dHoldInner::Direct(state) => {
                // If `run_fallback` was never called (normal VRAM-allocated
                // path or aborted flight), drop `grant` unmapped and mark
                // `ended` false so `Prefetch::settle` immediately releases
                // `StagingPool` and frees the unused `HostTier` slot.
                let unused = state.fallback.lock().expect("raw direct fallback").take();
                if unused.is_some() {
                    drop(unused);
                    if state.ended.get().is_none() {
                        state.ended.set(false);
                    }
                }
            }
        }
    }
}

/// One raw stored tensor region in pinned host staging ready for direct H2D
/// copy + GPU `repack_weight` on `Placer::Tier`.
#[derive(Clone)]
pub(in crate::experts) struct RawRegionSource {
    pub tensor: seismic::Tensor,
    pub lead: u64,
    pub bytes: u64,
}

/// Raw stored expert payload published directly from NVMe read completion to
/// Phase B decode DMA so `file_gate` bypasses host CPU `RowConversion`.
#[derive(Clone)]
pub(in crate::experts) struct RawFileEntry {
    pub tier_record: usize,
    pub regions: Vec<RawRegionSource>,
    pub hold: Option<std::sync::Arc<RawH2dHold>>,
    pub urgency: std::sync::Arc<Urgency>,
    pub ended: Ended,
}

impl RawFileEntry {
    /// Fallback for rare VRAM slot overflow: trigger HostTier CPU conversion
    /// at demand priority and wait until the HostTier record is whole and mapped.
    pub fn wait_host_ready(&mut self, events: &super::events::Events) -> bool {
        if let Some(hold) = self.hold.take() {
            match &hold.inner {
                RawH2dHoldInner::Direct(state) => state.run_fallback(),
                RawH2dHoldInner::Pipelined(_) => self.urgency.hasten(),
            }
            drop(hold);
        } else {
            self.urgency.hasten();
        }
        loop {
            if let Some(landed) = self.ended.get() {
                return landed;
            }
            let seen = events.seen();
            if let Some(landed) = self.ended.get() {
                return landed;
            }
            events.wait_at_most(seen, std::time::Duration::from_millis(1));
        }
    }
}

impl PipelinedLanding {
    pub fn new(
        grant: Grant,
        tensor_count: usize,
        urgency: std::sync::Arc<Urgency>,
        account: std::sync::Arc<LandingAccount>,
        ended: Ended,
        then: impl FnOnce() + Send + 'static,
    ) -> Self {
        Self::new_inner(grant, tensor_count, 0, urgency, account, ended, then).0
    }

    /// Like [`Self::new`], reserving one extra hold token ([`RawH2dHold`]) so
    /// `ended` (and `StagingPool::release`) cannot fire until both the
    /// background HostTier conversion and the direct GPU raw H2D consumer drop
    /// their hold.
    pub fn with_extra_hold(
        grant: Grant,
        tensor_count: usize,
        urgency: std::sync::Arc<Urgency>,
        account: std::sync::Arc<LandingAccount>,
        ended: Ended,
        then: impl FnOnce() + Send + 'static,
    ) -> (Self, std::sync::Arc<RawH2dHold>) {
        let (landing, hold) = Self::new_inner(grant, tensor_count, 1, urgency, account, ended, then);
        (landing, hold.expect("extra_holds == 1 always produces RawH2dHold"))
    }

    fn new_inner(
        grant: Grant,
        tensor_count: usize,
        extra_holds: usize,
        urgency: std::sync::Arc<Urgency>,
        account: std::sync::Arc<LandingAccount>,
        ended: Ended,
        then: impl FnOnce() + Send + 'static,
    ) -> (Self, Option<std::sync::Arc<RawH2dHold>>) {
        let total = tensor_count + extra_holds;
        let state = std::sync::Arc::new(PipelinedState {
            grant: std::sync::Mutex::new(Some(grant)),
            ended,
            then: std::sync::Mutex::new(Some(Box::new(then))),
            urgency,
            cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            failed: std::sync::atomic::AtomicBool::new(false),
            remaining: std::sync::atomic::AtomicUsize::new(total),
            account,
            submitted: std::sync::OnceLock::new(),
            began: std::sync::OnceLock::new(),
            worked: std::sync::atomic::AtomicU64::new(0),
        });
        let hold = (extra_holds > 0).then(|| std::sync::Arc::new(RawH2dHold { inner: RawH2dHoldInner::Pipelined(state.clone()) }));
        if total == 0 {
            if let Some(grant) = state.grant.lock().expect("a pipelined landing's grant").take() {
                grant.map();
            }
            state.ended.set(true);
            if let Some(then) = state.then.lock().expect("a pipelined landing's end").take() {
                then();
            }
        }
        (Self { state }, hold)
    }

    /// Submit one completed tensor's conversion job to `compute`.
    ///
    /// # Safety
    ///
    /// `tensor`'s staging record has finished reading and will not be reused
    /// until `ended` is set, and no device work reads or writes `tensor.tier`.
    pub unsafe fn submit_tensor(&self, tensor: LandingTensor, compute: &super::compute::Compute) {
        if self.state.failed.load(std::sync::atomic::Ordering::Acquire)
            || self.state.cancelled.load(std::sync::atomic::Ordering::Acquire)
        {
            self.state.tensor_done();
            return;
        }
        self.state.submitted.get_or_init(std::time::Instant::now);
        let job = std::sync::Arc::new(TensorConverting {
            state: self.state.clone(),
            tensor,
            ended: std::sync::atomic::AtomicBool::new(false),
        });
        compute.submit(job);
    }

    /// Record that one tensor's read failed: cancels any sibling conversions
    /// and accounts this tensor without submitting a job.
    pub fn fail_tensor(&self) {
        self.state.failed.store(true, std::sync::atomic::Ordering::Release);
        self.state.cancelled.store(true, std::sync::atomic::Ordering::Release);
        self.state.tensor_done();
    }
}

/// One routed tensor's conversion job submitted as soon as its NVMe read ends.
struct TensorConverting {
    state: std::sync::Arc<PipelinedState>,
    tensor: LandingTensor,
    ended: std::sync::atomic::AtomicBool,
}

// SAFETY: each piece reads `self.tensor.staging` and writes its own disjoint
// range of `self.tensor.tier`.
unsafe impl Sync for TensorConverting {}

impl Drop for TensorConverting {
    fn drop(&mut self) {
        if !self.ended.swap(true, std::sync::atomic::Ordering::AcqRel) {
            self.state.cancelled.store(true, std::sync::atomic::Ordering::Release);
            self.state.tensor_done();
        }
    }
}

impl super::compute::Job for TensorConverting {
    fn pieces(&self) -> usize {
        self.tensor.tier.pieces().pipelined.len()
    }

    fn piece(&self, index: usize) {
        if self.state.cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let started = std::time::Instant::now();
        self.state.began.get_or_init(|| started);
        let held = self.tensor.staging.hold(self.tensor.staged);
        // SAFETY: `PipelinedLanding::submit_tensor`'s contract.
        unsafe { self.tensor.tier.convert(held.as_slice_at(self.tensor.lead, self.tensor.bytes), self.tensor.tier.pieces().pipelined[index].clone()) };
        LandingAccount::add(&self.state.worked, started.elapsed());
    }

    fn end(&self) {
        if !self.ended.swap(true, std::sync::atomic::Ordering::AcqRel) {
            self.state.tensor_done();
        }
    }

    fn want(&self) -> seismic_io::Want {
        self.state.urgency.get()
    }

    fn priority_key(&self) -> u64 {
        self.state.urgency.key()
    }
}

/// The choices of a layer's file request one landing answers: their indices
/// in the request of step `sequence`, in its slot of the layer's file table
/// of the exchange.
#[derive(Clone)]
pub(in crate::experts) struct Answer {
    /// The layer whose request it answers.
    pub layer: usize,
    pub file: super::ExchangeTable,
    pub sequence: Step,
    pub choices: Vec<usize>,
    /// The request's absent experts not yet answered, shared by each of
    /// their answers: the last one answers the slot.
    pub pending: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Shared failure latch across all absent experts of this request: once
    /// any choice is rejected (e.g. revoked raw GPU repack handoff), the final
    /// `file.answer` fails the slot regardless of completion order.
    pub failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Who placed what it answers (`Extents::placer`).
    pub placer: crate::planning::Placer,
    /// The watcher's steps, whose ownership of the step's slot an answer is
    /// written under (`Steps::while_owned`).
    pub steps: std::sync::Arc<super::watcher::Steps>,
    /// The load's parks, which an answer settles (a landing launch's park
    /// opens at the slot's answer where parks are submission boundaries).
    pub parks: std::sync::Arc<super::Parks>,
    /// The load's transport, notified per landed expert so Phase B decode DMA
    /// streams ready host-tier records over PCIe immediately without waiting
    /// for slower straggler NVMe reads in the same layer.
    pub transport: std::sync::Arc<super::transport::ExpertTransport>,
}

impl Answer {
    /// Answer each choice with the source its expert landed in (none: its
    /// read failed): its entry's FILE_RECORD (where the device
    /// places, tier record t as -2 - t; where the host does, bank record r
    /// itself; -1 for none); and, as the request's last absent expert
    /// answered, the slot, after every record word. It writes while the step
    /// owns its slot: a landing ending after its step did writes nothing, so
    /// no later step's answer has a second writer.
    pub fn publish(&self, record: Option<u32>) {
        let source = record.map_or(-1, |record| host_source(self.placer, record as usize));
        let sequence = self.sequence;
        self.steps.while_owned(sequence, |_| {
            for &choice in &self.choices {
                self.file.store(sequence, 0, constants::FILE_ENTRY(choice as u64) + constants::FILE_RECORD, source);
            }
            let _woke_decode = self.transport.publish_decode_file_ready(self.layer, sequence, &self.choices, source);
            let slot = self.pending.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1;
            if slot {
                let failed = self.failed.load(std::sync::atomic::Ordering::Acquire);
                self.file.answer(sequence, 0, failed);
                self.transport.notify_decode_file_ready();
                self.steps.events().notify();
            }
            seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("answer"), sequence as u64, (self.layer as i64, record.is_some() as i64, slot as i64));
        });
        self.parks.settle();
    }

    /// Answer each choice immediately upon NVMe read completion with raw
    /// pinned-staging regions (`raw`) so Phase B decode DMA can upload raw
    /// stored bytes and run GPU `repack_weight` on the transfer stream without
    /// waiting for host CPU `RowConversion`.
    pub fn publish_raw(&self, record: u32, raw: RawFileEntry) {
        let source = host_source(self.placer, record as usize);
        let sequence = self.sequence;
        self.steps.while_owned(sequence, |_| {
            let woke_decode = self.transport.publish_decode_file_ready_raw(self.layer, sequence, &self.choices, source, raw);
            let effective_source = if woke_decode { source } else { -1 };
            for &choice in &self.choices {
                self.file.store(sequence, 0, constants::FILE_ENTRY(choice as u64) + constants::FILE_RECORD, effective_source);
            }
            if !woke_decode {
                self.failed.store(true, std::sync::atomic::Ordering::Release);
            }
            let slot = self.pending.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1;
            if slot {
                let failed = self.failed.load(std::sync::atomic::Ordering::Acquire);
                self.file.answer(sequence, 0, failed);
                self.transport.notify_decode_file_ready();
            }
            if slot || woke_decode {
                self.steps.events().notify();
            }
            seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("answer"), sequence as u64, (self.layer as i64, i64::from(woke_decode), slot as i64));
        });
        self.parks.settle();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::compute::Job;
    use crate::experts::events::Events;
    use crate::experts::host_records::{HostRecords, InboundTable, Resolution, Taking};
    use crate::experts::map::LandingMap;
    use crate::experts::Words;
    use seismic::{BackendName, Element, Tensor};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[test]
    fn quantized_landings_share_ranges_but_write_separate_records() {
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let source = Element::named("gguf_iq3_xxs").unwrap();
        let resident = Element::named("iq3xxs@rows16").unwrap();
        let conversion = seismic::cpu::repack::resolve(source.name(), resident.name()).unwrap();
        // A partial final tile, with enough input for multiple pieces even on one CPU.
        let (rows, k) = (641usize, 2560usize);
        let stored = conversion.source_bytes(rows, k);
        let bytes = rows.next_multiple_of(conversion.tile()) * conversion.stored_row_bytes(k).unwrap();
        let tensor = Tensor::shared(&charges, Element::i32(), &[2, bytes as u64 / 4]).unwrap();
        let records = Records::rows(&tensor, bytes as u64, 2).unwrap();
        let tier = TierTensor::new(records, source, resident, [rows as u64, k as u64], stored as u64).unwrap();
        let first = tier.landed(0);
        let second = tier.landed(1);
        assert!(std::ptr::eq(first.pieces(), second.pieces()));
        assert!(first.pieces().conveyor.len() > 1);
        assert!(first.pieces().pipelined.len() >= first.pieces().conveyor.len());

        let mut expected = vec![0; 2 * bytes];
        for (i, record) in [first, second].iter().enumerate() {
            let input = (0..stored).map(|j| ((j + i) % 251) as u8).collect::<Vec<_>>();
            conversion.piece(k, rows, 0..rows, &input, &mut expected[i * bytes..][..bytes]).unwrap();
            // SAFETY: the input is complete and only this thread touches the records.
            let pieces = record.pieces();
            let ranges = if i == 0 { &pieces.pipelined } else { &pieces.conveyor };
            for piece in ranges.iter().rev() {
                unsafe { record.convert(&input, piece.clone()) };
            }
        }
        let mut actual = vec![0; expected.len()];
        // SAFETY: both conversions have finished.
        unsafe { tensor.read_shared(0, &mut actual).unwrap() };
        assert!(actual == expected, "the two whole records must match, including tail padding");
    }

    fn test_converting(cancel_before_piece: bool) -> (Ended, bool, i32) {
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let staging_tensor = Tensor::shared(&charges, Element::i32(), &[1, 4]).unwrap();
        unsafe { staging_tensor.write_shared(0, &[0xAB; 16]).unwrap() };
        let staging = Records::rows(&staging_tensor, 16, 1).unwrap();

        let tier_tensor = Tensor::shared(&charges, Element::i32(), &[1, 4]).unwrap();
        let tier_records = Records::rows(&tier_tensor, 16, 1).unwrap();
        let landed_record = TierTensor::new(tier_records, Element::i32(), Element::i32(), [1, 4], 16).unwrap().landed(0);

        let map_words = Words::on_cpu(&device, 2, -1);
        let mut host = HostRecords::new(
            1,
            1,
            vec![(0, 2, Some(LandingMap::plain_tier(map_words.clone())))],
            Resolution::AfterStore,
            (0, 0),
            Arc::new(InboundTable::new(&[2])),
        );
        let crate::experts::host_records::Claim::Taken(grant) = host.claim((0, 0), 0, Taking::Out, (|_, _| (), |_, _| true)) else {
            panic!("claim ready tier record");
        };

        let events = Arc::new(Events::default());
        let ended = Ended::new(&events);
        let then_ran = Arc::new(AtomicBool::new(false));
        let then_flag = then_ran.clone();
        let landing = Landing {
            tensors: vec![LandingTensor { staging, staged: 0, lead: 0, bytes: 16, tier: landed_record }],
            grant,
        };
        let converting = unsafe {
            Converting::new(
                landing,
                Urgency::ahead(seismic_io::Want::undated(0.)),
                Arc::new(LandingAccount::default()),
                ended.clone(),
                move || {
                    then_flag.store(true, Ordering::Release);
                },
            )
        };
        if cancel_before_piece {
            converting.cancel_handle().store(true, Ordering::Release);
        }
        for i in 0..converting.pieces() {
            converting.piece(i);
        }
        converting.end();
        (ended, then_ran.load(Ordering::Acquire), map_words.load(0))
    }

    /// Cancelling a `Converting` job before completion skips conversion pieces,
    /// leaves the tier map unmapped (`-1`), does not invoke `then`, and sets
    /// `ended` to `false` so `Directory::unlanded` returns the tier record.
    #[test]
    fn cancelled_converting_skips_mapping_and_ends_unlanded() {
        let (ended, then_ran, mapped) = test_converting(true);
        assert_eq!(ended.get(), Some(false));
        assert!(!then_ran, "then callback must not run when cancelled");
        assert_eq!(mapped, -1, "tier record must remain unmapped when cancelled");

        let (ended, then_ran, mapped) = test_converting(false);
        assert_eq!(ended.get(), Some(true));
        assert!(then_ran, "then callback runs when uncancelled");
        assert_eq!(mapped, 0, "tier record mapped when uncancelled");
    }

    /// `PipelinedLanding` converts each tensor (`gate`, `up`, `down`) as it
    /// arrives from NVMe at its `lead` byte offset, keeps the expert unmapped
    /// until all 3 tensors finish converting, and leaves it unmapped if any
    /// tensor fails after an earlier tensor already converted.
    #[test]
    fn pipelined_landing_converts_per_tensor_with_lead_and_exact_completion() {
        use crate::experts::compute::{ComputeThreads, HostCompute};

        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let compute = HostCompute::start(Vec::new(), &ComputeThreads::placeable(2)).unwrap();
        let handle = compute.handle();

        // 3 tensors with non-zero lead offsets (simulating AlignedRange staging).
        let leads = [32usize, 64usize, 96usize];
        let payload = 64u64;
        let slot_bytes = 256u64;
        let mut staging_recs = Vec::new();
        let mut tier_tensors = Vec::new();
        let mut expected = Vec::new();
        for (t, &lead) in leads.iter().enumerate() {
            let st = Tensor::shared(&charges, Element::i32(), &[1, slot_bytes / 4]).unwrap();
            let data: Vec<u8> = (0..payload as usize).map(|i| ((t * 53 + i + 7) % 251) as u8).collect();
            unsafe { st.write_shared(lead as u64, &data).unwrap() };
            staging_recs.push(Records::rows(&st, slot_bytes, 1).unwrap());

            let tt = Tensor::shared(&charges, Element::i32(), &[1, payload / 4]).unwrap();
            let tr = Records::rows(&tt, payload, 1).unwrap();
            tier_tensors.push((tt, TierTensor::new(tr, Element::i32(), Element::i32(), [1, payload / 4], payload).unwrap()));
            expected.push(data);
        }

        let map_words = Words::on_cpu(&device, 2, -1);
        let mut host = HostRecords::new(
            1,
            1,
            vec![(0, 2, Some(LandingMap::plain_tier(map_words.clone())))],
            Resolution::AfterStore,
            (0, 0),
            Arc::new(InboundTable::new(&[2])),
        );
        let crate::experts::host_records::Claim::Taken(grant) = host.claim((0, 0), 0, Taking::Out, (|_, _| (), |_, _| true)) else {
            panic!("claim ready tier record");
        };

        let events = Arc::new(Events::default());
        let ended = Ended::new(&events);
        let then_ran = Arc::new(AtomicBool::new(false));
        let then_flag = then_ran.clone();
        let pipelined = PipelinedLanding::new(
            grant,
            3,
            Urgency::waited(),
            Arc::new(LandingAccount::default()),
            ended.clone(),
            move || {
                then_flag.store(true, Ordering::Release);
            },
        );

        // Submit tensors 0 and 1 first: expert must NOT be mapped yet!
        for t in 0..2 {
            let lt = LandingTensor {
                staging: staging_recs[t].clone(),
                staged: 0,
                lead: leads[t],
                bytes: payload,
                tier: tier_tensors[t].1.landed(0),
            };
            unsafe { pipelined.submit_tensor(lt, &handle) };
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert_eq!(ended.get(), None, "must not end until 3rd tensor completes");
        assert_eq!(map_words.load(0), -1, "must not map until 3rd tensor completes");
        assert!(!then_ran.load(Ordering::Acquire));

        // Submit tensor 2: now all 3 complete, mapping the expert with exact byte parity.
        let lt2 = LandingTensor {
            staging: staging_recs[2].clone(),
            staged: 0,
            lead: leads[2],
            bytes: payload,
            tier: tier_tensors[2].1.landed(0),
        };
        unsafe { pipelined.submit_tensor(lt2, &handle) };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while ended.get().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(ended.get(), Some(true));
        assert!(then_ran.load(Ordering::Acquire));
        assert_eq!(map_words.load(0), 0);
        for t in 0..3 {
            let mut got = vec![0u8; payload as usize];
            unsafe { tier_tensors[t].0.read_shared(0, &mut got).unwrap() };
            assert_eq!(got, expected[t], "tensor {t} converted bytes must match source at lead {}", leads[t]);
        }

        // Failure case: tensor 0 converts, tensor 1 fails -> expert must NOT be mapped.
        let map_fail = Words::on_cpu(&device, 2, -1);
        let mut host_fail = HostRecords::new(
            1,
            1,
            vec![(0, 2, Some(LandingMap::plain_tier(map_fail.clone())))],
            Resolution::AfterStore,
            (0, 0),
            Arc::new(InboundTable::new(&[2])),
        );
        let crate::experts::host_records::Claim::Taken(grant_fail) = host_fail.claim((0, 0), 0, Taking::Out, (|_, _| (), |_, _| true)) else {
            panic!("claim ready tier record");
        };
        let ended_fail = Ended::new(&events);
        let pipe_fail = PipelinedLanding::new(
            grant_fail,
            2,
            Urgency::waited(),
            Arc::new(LandingAccount::default()),
            ended_fail.clone(),
            || panic!("then must not run on failed pipelined landing"),
        );
        let lt0 = LandingTensor {
            staging: staging_recs[0].clone(),
            staged: 0,
            lead: leads[0],
            bytes: payload,
            tier: tier_tensors[0].1.landed(0),
        };
        unsafe { pipe_fail.submit_tensor(lt0, &handle) };
        pipe_fail.fail_tensor();
        while ended_fail.get().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(ended_fail.get(), Some(false));
        assert_eq!(map_fail.load(0), -1, "failed pipelined landing must leave tier record unmapped");
    }

    #[test]
    fn pipelined_landing_with_extra_hold_waits_for_raw_h2d_hold_before_mapping_and_ending() {
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let events = Arc::new(Events::default());
        let map = Words::on_cpu(&device, 2, -1);
        let mut host = HostRecords::new(
            1,
            1,
            vec![(0, 2, Some(LandingMap::plain_tier(map.clone())))],
            Resolution::AfterStore,
            (0, 0),
            Arc::new(InboundTable::new(&[2])),
        );
        let crate::experts::host_records::Claim::Taken(grant) =
            host.claim((0, 0), 0, Taking::Out, (|_, _| (), |_, _| true))
        else {
            panic!("claim ready tier record");
        };
        let ended = Ended::new(&events);
        let urgency = Urgency::ahead(seismic_io::Want::undated(0.0));
        let (pipelined, hold) = PipelinedLanding::with_extra_hold(
            grant,
            0,
            urgency.clone(),
            Arc::new(LandingAccount::default()),
            ended.clone(),
            || {},
        );
        // Zero tensors converted, but RawH2dHold is still alive: must NOT map or end yet.
        assert_eq!(ended.get(), None, "ended must stay None while RawH2dHold is alive");
        assert_eq!(map.load(0), -1, "HostTier map must stay -1 while RawH2dHold is alive");
        drop(pipelined);
        assert_eq!(ended.get(), None);
        drop(hold);
        assert_eq!(ended.get(), Some(true), "dropping RawH2dHold must complete ended");
        assert_eq!(map.load(0), 0, "HostTier map must publish tier record once hold drops");
    }

    /// Astra `m957t4` #1: when one choice's `Answer::publish_raw` is rejected
    /// (revoked/unauthorized raw handoff) in a multi-choice file request, the
    /// final `file.answer` MUST fail the exchange slot regardless of whether
    /// the rejected `publish_raw` completes before or after an ordinary
    /// `Answer::publish`.
    #[test]
    fn answer_publish_raw_rejection_fails_slot_in_both_completion_orders() {
        use crate::experts::compute::{ComputeThreads, HostCompute};
        use crate::experts::exchange::{Answer as ExchangeAnswer, ExchangeTable, Pulse};
        use crate::experts::transport::ExpertTransport;
        use crate::experts::watcher::Steps;
        use crate::experts::Parks;
        use crate::planning::{FlightDepth, Placer};
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        let device =
            crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu)
                .unwrap();
        let host_compute = HostCompute::start(Vec::new(), &ComputeThreads::placeable(1)).unwrap();
        let compute = host_compute.handle();

        for reject_first in [true, false] {
            let charges = seismic::Charges::tally(&device);
            let file_desc = magnitude_kernels::SlotTable::file(4, 2);
            let file_tensor = Tensor::words(&charges, Element::i32(), &[file_desc.words()]).unwrap();
            let file = ExchangeTable::new(file_tensor, file_desc, &Pulse::of(BackendName::Cpu)).unwrap();
            let steps = Arc::new(Steps::new(FlightDepth::SERIAL, 1, Pulse::of(BackendName::Cpu)));
            let events = steps.events().clone();
            let parks = Arc::new(Parks::new(
                seismic::Timeline::new(&device).unwrap(),
                Vec::new(),
                events.clone(),
            ));
            // Registry-only transport (no active unified decode flight):
            // `publish_decode_file_ready_raw` always rejects and returns `false`.
            let transport = ExpertTransport::new(None);
            let seq = steps.begin_group(1, None);
            steps.own_played(seq);

            let mut host = HostRecords::new(
                1,
                1,
                vec![(0, 2, None)],
                Resolution::AfterStore,
                (0, 0),
                Arc::new(InboundTable::new(&[2])),
            );
            let crate::experts::host_records::Claim::Taken(grant) =
                host.claim((0, 0), 0, Taking::Out, (|_, _| (), |_, _| true))
            else {
                panic!("claim ready tier record");
            };
            let ended = Ended::new(&events);
            let hold = RawH2dHold::direct(
                grant,
                Vec::new(),
                Arc::new(LandingAccount::default()),
                compute.clone(),
                ended.clone(),
                || {},
            );
            let raw = RawFileEntry {
                tier_record: 0,
                regions: Vec::new(),
                hold: Some(hold),
                urgency: Urgency::waited(),
                ended: ended.clone(),
            };

            let pending = Arc::new(AtomicUsize::new(2));
            let failed = Arc::new(AtomicBool::new(false));
            let ans_raw = Answer {
                layer: 0,
                file: file.clone(),
                sequence: seq,
                choices: vec![0],
                pending: Arc::clone(&pending),
                failed: Arc::clone(&failed),
                placer: Placer::Tier,
                steps: Arc::clone(&steps),
                parks: Arc::clone(&parks),
                transport: Arc::clone(&transport),
            };
            let ans_plain = Answer {
                layer: 0,
                file: file.clone(),
                sequence: seq,
                choices: vec![1],
                pending: Arc::clone(&pending),
                failed: Arc::clone(&failed),
                placer: Placer::Tier,
                steps: Arc::clone(&steps),
                parks: Arc::clone(&parks),
                transport: Arc::clone(&transport),
            };

            if reject_first {
                ans_raw.publish_raw(0, raw);
                assert_eq!(file.answer_of(seq, 0), None, "slot must not answer while 1 choice pending");
                ans_plain.publish(Some(1));
            } else {
                ans_plain.publish(Some(1));
                assert_eq!(file.answer_of(seq, 0), None, "slot must not answer while 1 choice pending");
                ans_raw.publish_raw(0, raw);
            }

            assert_eq!(
                file.load(seq, 0, constants::FILE_ENTRY(0) + constants::FILE_RECORD),
                -1,
                "rejected raw choice must store -1 (reject_first={reject_first})"
            );
            assert_eq!(
                file.answer_of(seq, 0),
                Some(ExchangeAnswer::Failed),
                "final slot answer must be Failed in both completion orders (reject_first={reject_first})"
            );
            assert_eq!(
                ended.get(),
                Some(false),
                "rejected RawH2dHold must drop immediately (reject_first={reject_first})"
            );
        }
    }

    /// Boundary-parked backends (Vulkan, `boundary_parked = true`) stamp
    /// `LANDING_DONE` from workgroup 0 without cross-WG arrival barriers;
    /// `DeviceLanding::converted(past)` must therefore refuse to observe
    /// `LANDING_DONE` (and release staging) while `self.at >= past`, whereas
    /// in-kernel-parked backends (`boundary_parked = false`) observe it mid-flight.
    #[test]
    fn boundary_parked_device_landing_defers_converted_until_submission_completes() {
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let events = Arc::new(Events::default());
        let at = crate::experts::directory::Point::whole(7, 1, 7);
        let before = crate::experts::directory::Point::whole(7, 1, 7);
        let after = crate::experts::directory::Point::whole(7, 2, 7);

        for boundary_parked in [true, false] {
            let words = Words::on_cpu(&device, constants::LANDING_ENTRY(1), 0);
            let list = Arc::new(LandingList::new(
                words,
                super::super::ListBounds { from: 4, to: 4, lent: 0 },
            ));
            let map = Words::on_cpu(&device, 2, -1);
            let mut host = HostRecords::new(
                1,
                1,
                vec![(0, 2, Some(LandingMap::plain_tier(map)))],
                Resolution::BeforeStamp,
                (0, 0),
                Arc::new(InboundTable::new(&[2])),
            );
            let crate::experts::host_records::Claim::Taken(grant) =
                host.claim((0, 0), 0, Taking::Out, (|_, _| (), |_, _| true))
            else {
                panic!("claim landing record");
            };
            let ended = Ended::new(&events);
            let landing = DeviceLanding::new(
                list.clone(),
                at,
                ended,
                Arc::new(LandingAccount::default()),
                boundary_parked,
            );
            assert!(landing.append(grant, 0, &[0, 0, 0]));
            list.place(at.sequence, 0);

            assert_eq!(
                landing.converted(before),
                !boundary_parked,
                "mid-flight converted() must be gated by past on boundary-parked backends (boundary_parked={boundary_parked})"
            );
            assert!(
                landing.converted(after),
                "converted() must observe LANDING_DONE once past advances beyond self.at (boundary_parked={boundary_parked})"
            );
        }
    }
}
