//! What every part of serving reads: the load's layers and groups, the
//! directory, the source, and how far the device is retired.

use crate::experts::layout::RouteHeader;
use super::{Steps, low_word};
use super::steps::Owned;
use crate::experts::{ExchangeTable, Words};
use crate::experts::conveyor::Conveyor;
use crate::experts::directory::{Directory, Point};
use crate::experts::landing::{Landing, LandingTensor, TierTensor};
use crate::experts::host_records::Grant;
use crate::experts::map::MapView;
use crate::experts::source::{ExpertSource, Outcome, Read, Records};
use crate::experts::transport::FileLandingPlanes;
use crate::planning::RegionWords;
use std::sync::Arc;

/// One routed tensor of a streamed layer as the model file stores it:
/// expert `e`'s record is its `parts`, each read into staging pool `pool`,
/// one after another (`planning::StoredStack`).
#[derive(Clone, Debug)]
pub(in crate::experts) struct StoredTensor {
    pub parts: Vec<StoredPart>,
    pub pool: usize,
}

/// One part of a stored record: expert `e`'s `bytes` at `base + e · pitch`
/// of file `file` (`planning::StoredPart`).
#[derive(Clone, Copy, Debug)]
pub(in crate::experts) struct StoredPart {
    pub file: usize,
    pub base: u64,
    pub pitch: u64,
    pub bytes: u64,
}

impl StoredTensor {
    /// Resolve a stored stack once. All serving paths share the open files
    /// and the same per-part offsets, including split planar formats.
    pub(in crate::experts) fn bind(
        stack: &crate::planning::StoredStack,
        pool: usize,
        files: &mut Vec<std::path::PathBuf>,
    ) -> Result<Self, String> {
        let mut parts = Vec::with_capacity(stack.parts.len());
        for part in &stack.parts {
            let file = files.iter().position(|path| *path == part.path).unwrap_or_else(|| {
                files.push(part.path.clone());
                files.len() - 1
            });
            let base = part.offset.checked_add(part.first).ok_or("expert part offset overflow")?;
            let last = stack.experts.saturating_sub(1);
            last.checked_mul(part.pitch)
                .and_then(|offset| base.checked_add(offset))
                .and_then(|offset| offset.checked_add(part.bytes))
                .ok_or("expert stack extent overflow")?;
            parts.push(StoredPart { file, base, pitch: part.pitch, bytes: part.bytes });
        }
        Ok(Self { parts, pool })
    }

    /// One expert's record as stored: its parts' bytes.
    pub fn bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.bytes).sum()
    }

    /// The reads that bring expert `expert`'s record into record `record`
    /// of `records`: one a part, each where the parts before it end.
    pub fn reads<'a>(&'a self, tensor: usize, expert: usize, records: &'a Records, record: u64) -> impl Iterator<Item = Read> + 'a {
        let single_part = self.parts.len() == 1;
        self.parts.iter().scan(0, move |within, part| {
            let at = *within;
            *within += part.bytes;
            Some(
                Read::new(part.file, part.base + expert as u64 * part.pitch, part.bytes, records, record, at)
                    .for_tensor(tensor, single_part),
            )
        })
    }
}

/// A streamed layer's words and records (one visit in decoder order).
pub(in crate::experts) struct Layer {
    pub group: usize,
    /// Physical expert stack (`0..num_stacks`) this visit reads.
    pub stack: usize,
    /// Subsequent visit layer in decoder order sharing the same `stack`, if any.
    pub next_visit: Option<usize>,
    /// Whether this streamed layer belongs to a separate draft model
    /// (`WeightScope::DraftSublayer`): target decode steps write routing
    /// records only for non-draft layers, and draft decode steps only for
    /// draft layers.
    pub draft: bool,
    /// Its experts: its map's extent.
    pub experts: usize,
    /// Its scratch window slots (`ExpertBankPlan::layer_window`).
    pub layer_window: usize,
    /// Its host-shared window table (`BankPart::WindowTable`), one `[experts]`
    /// row per scratch window.
    pub windows: Vec<Words>,
    /// Its map (`BankPart::SlotMap`) as the device reads it: its one
    /// writer is the bank's records beside a host tier
    /// (`experts::records`), the one store's host records where the host
    /// places (`experts::host_records`).
    pub map: MapView,
    /// Its file and scratch kinds' tables of the exchange
    /// (`BankPart::FileTable`, `ScratchTable`).
    pub file: ExchangeTable,
    pub scratch: ExchangeTable,
    /// Its routing records, one for each step in flight
    /// (`RegionWords::flight`), routing words each
    /// (`RegionWords::routing_words`).
    pub routing: Words,
    /// Its key records, one `[VERIFY_ROWS, experts]` slot for each step in
    /// flight beside its routing records (`BankPart::Keys`): every row's
    /// selection key of every expert, which placement ranks by.
    pub keys: Words,
    /// Its front ring (`BankPart::Front`, `RegionWords::ring_words`): every
    /// choice of its last step's front rows there, with its weight.
    pub front: Words,
    /// Its policy words (`BankPart::Policy`): those a run's encoding reads
    /// written between flights (`Residency::publish_policy`), its line words
    /// at any turn (`Residency::publish_lines`).
    pub policy: Words,
    /// This visit has an admitted CPU endpoint. Pricing may still be pending.
    pub cpu_site: bool,
    /// Each routed tensor of its record, in record order, shared with the
    /// load's read table ([`ReadTable`]).
    pub stored: Arc<[StoredTensor]>,
    /// Its scratch view of each routed tensor, in record order, as the host
    /// addresses it, where it does (on unified memory): a slot no pass
    /// reads may carry a stored expert, read into its base
    /// (`Conveyor::take`).
    pub slots: Option<Vec<Records>>,
    /// Device scratch views for each routed tensor of this layer (leading
    /// extent `layer_window`), used by async-DMA prefill (`PrefillFill` on
    /// `Copies`) to copy `HostTier -> ScratchRing` and `ScratchRing -> Bank`.
    pub scratch_tensors: Option<Vec<seismic::Tensor>>,
    /// Its scratch form of each routed tensor, in record order
    /// (`ExpertBankPlan::layer_scratch_forms`): layers of one form lay each
    /// slot in the same bytes.
    pub scratch_form: Vec<usize>,
    /// Its decode landing launch's landing list (`routed_land`), where the
    /// bank places and so the device converts its misses
    /// (`landing::DeviceLanding`).
    pub landing: Option<std::sync::Arc<crate::experts::landing::LandingList>>,
    /// Each scratch round's landing list (`routed_round`): the layer's own,
    /// so a round's launch at the next layer, which a step reaches before
    /// the host appends for it there, finds no entry of this layer's under
    /// the step's head.
    pub rounds: Vec<crate::experts::landing::LandingList>,
    /// The records its scratch lists name.
    pub lists: ListRecords,
    /// Its scratch request's tier list (the request's experts the host tier
    /// keeps whole, which the fill's tier copy reads) and seed list (a
    /// prompt group's last step's seeds, which its seed copy and commit
    /// read), both stamped with the step they were written for
    /// (`Scratch::fix_rounds`). Each layer's own: a step whose request here
    /// was never answered (its wait expired, or the request failed) finds
    /// only lists of earlier steps here, and copies nothing, where a list
    /// shared by the layers would hold an earlier layer's, stamped with the
    /// same step, whose seeds name records of that layer's group.
    pub tiered: Words,
    pub seeds: Words,
}

/// The records a layer's scratch lists name, its device readers' extents
/// ([`crate::experts::ListBounds`]): its group's bank records (`BANK`) and
/// its group's host tier records (`TR`, none without a tier).
#[derive(Clone, Copy, Debug)]
pub(in crate::experts) struct ListRecords {
    pub bank: u64,
    pub tier: u64,
}

impl Layer {
    /// The stored bytes of one of its experts.
    pub fn expert_bytes(&self) -> u64 {
        self.stored.iter().map(StoredTensor::bytes).sum()
    }

    /// Clear every scratch window row to `-1` (skipped) before a scratch-served
    /// pass set fills the entries of the experts it routes.
    pub fn clear_windows(&self) {
        for window in &self.windows {
            for expert in 0..self.experts {
                window.store(expert, -1);
            }
        }
    }

    /// Restore the resident default (`windows[0] = -2`, `windows[1..] = -1`)
    /// once the device is past a scratch-served layer, so a later resident
    /// group resolves every expert from its map in window 0.
    pub fn reset_windows(&self) {
        for (index, window) in self.windows.iter().enumerate() {
            let value = if index == 0 { -2 } else { -1 };
            for expert in 0..self.experts {
                window.store(expert, value);
            }
        }
    }
}

/// One step's routing record at a streamed layer (`routed_route_streamed`),
/// as the step's route wrote it: the one reader of its words.
pub(super) struct RoutingRecord {
    /// Each choice's expert and the source its route resolved it to.
    choices: Vec<(i32, i32)>,
    /// Its step's front rows' guess kinds (RING_GUESSES, STEP_GUESSES's
    /// fields) where its route wrote it; none of a whole layer's, which
    /// writes none.
    guesses: Option<u32>,
}

/// Whether choice `index` of a routing record (`selected` choices a row, in
/// row order as the route writes them) is a front row's (`front`,
/// STEP_FRONT's bits).
fn front_choice(front: u32, selected: usize, index: usize) -> bool {
    front >> (index / selected) & 1 == 1
}

/// A routing record's words as they were while its step held its slot
/// ([`RoutingRecord::copy`]), not yet checked: a check that fails panics,
/// which must not happen under the steps' lock.
pub(super) struct CopiedRecord {
    sequence: super::Step,
    written: i32,
    count: i32,
    guesses: i32,
    /// Every choice's words the record has room for.
    choices: Vec<(i32, i32)>,
}

impl RoutingRecord {
    /// The words of the record of the step `owned` holds among `words`, of
    /// records shaped by `shape`, copied whole while it holds it: no later
    /// step of its slot begins meanwhile, so the device writes none of them
    /// (`Steps::while_owned`).
    pub(super) fn copy(owned: &Owned, words: &Words, shape: RegionWords) -> CopiedRecord {
        let sequence = owned.sequence();
        let base = (sequence % shape.flight) as usize * shape.routing_words() as usize;
        let word = |at: u64| words.load(base + at as usize);
        CopiedRecord {
            sequence,
            written: word(RouteHeader::SEQUENCE),
            count: word(RouteHeader::COUNT),
            guesses: word(RouteHeader::GUESSES),
            choices: (0..shape.choices).map(|choice| (word(RouteHeader::expert(choice)), word(shape.routing_source(choice)))).collect(),
        }
    }

    /// The record `copied` holds at `layer`, of records shaped by `shape`.
    /// The route publishes it before anything reads it: a record of another
    /// step, or of a count that is none of its choices, is the device's
    /// broken invariant.
    pub(super) fn read(copied: CopiedRecord, shape: RegionWords, layer: usize) -> Self {
        let CopiedRecord { sequence, written, count, guesses, mut choices } = copied;
        assert_eq!(written, low_word(sequence), "step {sequence}'s routing record at layer {layer} is another step's ({written})");
        let count = usize::try_from(count)
            .ok()
            .filter(|&count| count as u64 <= shape.choices)
            .unwrap_or_else(|| panic!("step {sequence}'s routing record at layer {layer} counts {count} of {} choices", shape.choices));
        choices.truncate(count);
        Self { choices, guesses: Some(guesses as u32) }
    }

    /// Non-panicking variant of [`Self::read`] for opportunistic live-route
    /// inspection during inter-layer prefetch, returning `None` if the layer
    /// has not yet published `copied.sequence`'s routing record.
    pub(super) fn try_read(copied: CopiedRecord, shape: RegionWords) -> Option<Self> {
        let CopiedRecord { sequence, written, count, guesses, mut choices } = copied;
        if written != low_word(sequence) {
            return None;
        }
        let count = usize::try_from(count).ok().filter(|&c| c as u64 <= shape.choices)?;
        choices.truncate(count);
        Some(Self { choices, guesses: Some(guesses as u32) })
    }

    /// A whole layer's: its route writes none, so it holds no choice.
    pub(super) fn unwritten() -> Self {
        Self { choices: Vec::new(), guesses: None }
    }

    /// Whether its route wrote it ([`Self::unwritten`] is a whole layer's).
    pub(super) fn written(&self) -> bool {
        self.guesses.is_some()
    }

    /// Its step's front rows' guess kinds (STEP_GUESSES's fields) as its
    /// route wrote them; none of a whole layer's.
    pub(super) fn guesses(&self) -> Option<u32> {
        self.guesses
    }

    /// The choices it holds.
    pub(super) fn count(&self) -> usize {
        self.choices.len()
    }

    /// Each choice's expert and the source its route resolved it to.
    pub(super) fn choices(&self) -> impl Iterator<Item = (i32, i32)> + '_ {
        self.choices.iter().copied()
    }

    /// `(row, expert)` pairs for every non-front choice (`front`, STEP_FRONT's
    /// bits; `selected` choices per row, in row order). Used by `NameLedger`
    /// to learn live per-token and bigram routing patterns (`Source::Token`).
    pub(super) fn row_experts(&self, front: u32, selected: usize) -> Vec<(u8, u16)> {
        if selected == 0 {
            return Vec::new();
        }
        self.choices
            .iter()
            .enumerate()
            .filter_map(|(index, &(expert, _))| {
                if front_choice(front, selected, index) {
                    return None;
                }
                let row = u8::try_from(index / selected).ok()?;
                let expert = u16::try_from(expert).ok()?;
                Some((row, expert))
            })
            .collect()
    }

    /// Its choices of rows that are not front rows (`front`, STEP_FRONT's
    /// bits; `selected` choices a row, in row order as the route writes
    /// them).
    pub(super) fn exact(mut self, front: u32, selected: usize) -> Self {
        let mut index = 0;
        self.choices.retain(|_| {
            index += 1;
            !front_choice(front, selected, index - 1)
        });
        self
    }
}

/// A bank group's per-record words, over every record its tensors reserve,
/// and the records committed at the start.
pub(in crate::experts) struct Group {
    /// Worst-case landing demand admitted to the physical pool.
    pub landing_capacity: usize,
    /// Each record's seed commit (`routed_seed_commit`): the step whose
    /// seed the device copied into it.
    pub commits: Words,
    /// The tensors the host lands file misses into, in its record's order:
    /// its host tier's across a link, the bank's own on unified memory (the
    /// one store).
    pub tier: Option<Vec<TierTensor>>,
    /// Each routed tensor's bank records beside a host tier (`Placer::Tier`),
    /// resolved on demand from the live slab store (`Records::pooled`) so idle
    /// bank slabs hold no persistent view and the pool can vacate their blocks
    /// on shrink or reclaim.
    pub bank: Vec<Records>,
    /// The bank records the directory places into (none where landings
    /// land into the bank itself).
    pub records: usize,
}

impl Group {
    /// The physical bytes one complete tier transfer actually submits.
    pub(super) fn tier_record_bytes(&self) -> Option<u64> {
        Some(self.tier.as_ref()?.iter().map(|tensor| tensor.records.bytes()).sum())
    }

    /// Resolve the bank record view for routed tensor `tensor` at slot
    /// `record` on demand for the duration of a promotion or write-back copy.
    pub(super) fn bank_view(&self, tensor: usize, record: usize) -> seismic::Tensor {
        self.bank
            .get(tensor)
            .unwrap_or_else(|| {
                panic!(
                    "invariant violated: a promotion copies into record {record} (tensor {tensor}), \
                     which residency holds no bank records for"
                )
            })
            .tensor(record as u64)
    }
}

/// The placed parts' words (`BankPart::placed`) of the places the bank
/// holds (`ExpertBank::hold_places`): every place's scratch flags, and of
/// each streamed layer its group reads, `[records, places]` instances of
/// `E` words each.
pub(in crate::experts) struct PlacedWords {
    pub flags: Vec<Words>,
    pub layers: Vec<PlacedLayerWords>,
}

/// A streamed layer's placed words: its group reads, an instance every
/// `stride` words (`ExpertBankPlan::place_stride`).
pub(in crate::experts) struct PlacedLayerWords {
    pub group_reads: Words,
    pub stride: usize,
}

/// The load's words the watcher writes besides its layers'.
pub(in crate::experts) struct LoadWords {
    /// Each chain place's scratch flags.
    pub flags: Vec<Words>,
}

/// The bank's extents the watcher serves by.
#[derive(Clone, Copy)]
pub(in crate::experts) struct Extents {
    /// The widest streamed layer's experts.
    pub widest: usize,
    /// Scratch windows per pass set (`ExpertBankPlan::windows`).
    pub windows: u64,
    /// Convert rounds per window (`ExpertBankPlan::window_rounds`).
    pub window_rounds: u64,
    /// Maximum launches a single pass graph covers (`Passes::launches`).
    pub pass_launches: usize,
    /// Records of a scratch round.
    pub round_records: usize,
    /// The request regions' layout.
    pub words: RegionWords,
    /// `K`: a decode row's choices, so choice `c` is row `c / K`'s.
    pub selected: usize,
    /// Load's actual max decode batch (`ExpertBankPlan::decode_rows`: `1` when
    /// non-speculative single-slot, up to `VERIFY_ROWS` when speculative verify
    /// is active).
    pub decode_rows: usize,
    /// The staging records reads ahead leave free for demand
    /// (`ExpertBankPlan::demand_records`).
    pub demand: usize,
    /// Who places into the bank (`ExpertBankPlan::placer`): where the
    /// device does, landings are into tier records, answered as -2 - t;
    /// where the host does, into bank records, answered as themselves.
    pub placer: crate::planning::Placer,
    /// Whether prefill uses host-side repack + `Copies` async DMA +
    /// `ScratchRing` (`ExpertBankPlan::tier_copy_dma`: CUDA `Placer::Tier`),
    /// eliminating GPU-spinning `routed_round` and `routed_copy`.
    pub tier_copy_dma: bool,
    /// Whether the load traces its routes (`ExpertBankPlan::recording`).
    pub recording: bool,
}

/// The records a scratch round of the request at `until` listed: free once
/// its converts have read them, which the device's arrival at a following
/// round proves (`after`: each `(step, lane)` whose request on the layer's
/// scratch table follows the round's converts), or once the device is past
/// `until`.
pub(super) struct Taken {
    pub(super) records: Vec<Listed>,
    pub(super) until: Point,
    pub(super) after: Vec<(super::Step, u64)>,
}

/// A record a scratch round listed: the conveyor record expert `expert` of
/// `layer` is held in.
pub(super) struct Listed {
    pub(super) layer: usize,
    pub(super) expert: usize,
}

impl Listed {
    /// Free the record into the conveyor.
    pub(super) fn release(self, conveyor: &mut Conveyor) {
        conveyor.release(self.layer, self.expert)
    }
}

/// A staging pool: its records, which reads land in.
pub(in crate::experts) struct Pool {
    pub staging: Records,
}

/// Where every stored expert's reads come from and land, fixed at load: the
/// source, each layer's routed tensors' file ranges (`(layer, expert)` to
/// its ranges, [`StoredTensor`]) and each staging pool's records. Residency
/// reads through it, and so does the request service's look, which submits
/// a request's reads before residency's lock (`decode::Look`).
pub(super) struct ReadTable {
    source: ExpertSource,
    staging: Vec<Records>,
    stored: Vec<Arc<[StoredTensor]>>,
}

impl ReadTable {
    /// `source`'s reads of `layers`' experts into `pools`.
    pub(super) fn new(source: ExpertSource, pools: Vec<Pool>, layers: &[Layer]) -> Self {
        Self {
            source,
            staging: pools.into_iter().map(|pool| pool.staging).collect(),
            stored: layers.iter().map(|layer| layer.stored.clone()).collect(),
        }
    }

    /// Newly claimed experts land straight in the channel payload. The
    /// watcher validated each rank-local expert while claiming its slot.
    pub(super) fn read_landing<G>(
        &self,
        layer: usize,
        experts: impl ExactSizeIterator<Item = usize> + Clone,
        planes: &FileLandingPlanes,
        waiting: impl FnOnce(u64, std::time::Instant) -> G,
    ) -> Result<(), String> {
        planes.read_records(&self.source, &self.stored[layer], experts, waiting)
    }

    /// Host conversions consume the per-tensor lead reported by the read
    /// ticket. Typed device landings above use exact zero-lead records.
    pub(super) fn demand_alignment(&self, _layer: usize) -> crate::experts::source::ReadAlignment {
        crate::experts::source::ReadAlignment::AllowAlignedLead
    }

    /// The model's files, read through.
    pub(super) fn source(&self) -> &ExpertSource {
        &self.source
    }

    /// Staging pool `pool`'s records.
    pub(super) fn staging(&self, pool: usize) -> &Records {
        &self.staging[pool]
    }

    /// The exclusive upper bound on staging record indices valid for every
    /// pool `layer` reads into.
    pub(super) fn staging_limit(&self, layer: usize) -> u32 {
        self.stored[layer]
            .iter()
            .map(|stored| self.staging[stored.pool].count())
            .min()
            .and_then(|count| u32::try_from(count).ok())
            .unwrap_or(0)
    }

    /// The reads that bring expert `expert` of `layer` into staging record
    /// `record` of each of its pools.
    pub(super) fn reads(&self, layer: usize, expert: usize, record: u32) -> Vec<Read> {
        self.reads_into(layer, expert, |pool| (&self.staging[pool], u64::from(record)))
    }

    /// Number of routed tensors stored for `layer` (e.g. 3 for gate/up/down).
    pub(super) fn tensor_count(&self, layer: usize) -> usize {
        self.stored[layer].len()
    }

    /// The reads that bring expert `expert` of `layer` into record `into`
    /// names (its records and index) of each of its pools, by pool.
    pub(super) fn reads_into<'a>(&self, layer: usize, expert: usize, into: impl Fn(usize) -> (&'a Records, u64)) -> Vec<Read> {
        self.stored[layer]
            .iter()
            .enumerate()
            .flat_map(|(tensor, stored)| {
                let (records, record) = into(stored.pool);
                stored.reads(tensor, expert, records, record)
            })
            .collect()
    }
}

impl FileLandingPlanes {
    /// One read-engine request per file across the entire batch of misses.
    /// Only the occupied prefix is borrowed. Its lease prevents device
    /// readers until the ticket has drained and the host publishes Ready.
    fn read_records<G>(
        &self,
        source: &ExpertSource,
        stored: &[StoredTensor],
        experts: impl ExactSizeIterator<Item = usize> + Clone,
        waiting: impl FnOnce(u64, std::time::Instant) -> G,
    ) -> Result<(), String> {
        let planes = self.staging_gate.iter().chain([&self.staging_up, &self.staging_down]);
        if stored.len() != 2 + usize::from(self.staging_gate.is_some()) {
            return Err("FileLanding wrong number of routed tensors".into());
        }
        let mut reads = Vec::with_capacity(stored.len() * experts.len());
        for (tensor, (stack, plane)) in stored.iter().zip(planes).enumerate() {
            let count = experts.len() as u64;
            let prefix = plane.record_region(0, count)
                .map_err(|e| format!("FileLanding staging tensor {tensor}: {e}"))?;
            let records = Records::rows(&prefix, stack.bytes(), count)
                .map_err(|e| format!("FileLanding exact record extent mismatch for tensor {tensor}: {e}"))?;
            for (row, expert) in experts.clone().enumerate() {
                reads.extend(stack.reads(tensor, expert, &records, row as u64));
            }
        }
        let bytes = reads.iter().map(Read::bytes).sum();
        let submitted = std::time::Instant::now();
        let ticket = source.request(reads, seismic_io::Want::now())?;
        let _waiting = waiting(bytes, submitted);
        match ticket.wait() {
            Outcome::Read => Ok(()),
            Outcome::Failed(reason) => Err(format!("FileLanding read: {reason}")),
            Outcome::Panicked(panic) => panic!("expert read worker panicked: {panic:?}"),
        }
    }

    #[cfg(test)]
    pub(crate) fn stage_from_stacks(
        &self,
        stacks: &[&crate::planning::StoredStack],
        experts: &[usize],
    ) -> Result<(), String> {
        let mut files = Vec::new();
        let mut stored = Vec::new();
        for stack in stacks {
            if experts.iter().any(|&expert| expert as u64 >= stack.experts) {
                return Err("expert outside stack".into());
            }
            stored.push(StoredTensor::bind(stack, stored.len(), &mut files)?);
        }
        let urgent = seismic_io::Urgent {
            parts: stored.iter().flat_map(|stack| stack.parts.iter().map(|part| part.bytes)).collect(),
            records: experts.len() as u64,
        };
        let source = ExpertSource::open(&files, &urgent)?;
        self.read_records(&source, &stored, experts.iter().copied(), |_, _| ())
    }
}

/// A request's point in the device's order, with its position there: the
/// layer runs the device makes before it (`Steps::at`). Pieces run in
/// submission order, each layer-major over its steps, so point `(p, l, q)`
/// of a piece of a group from `g` of `k` steps, its layers from `f`, follows
/// the runs before the piece, then `(l − f)·k` of its own, then `q − g`. A
/// group run whole is one piece, whose `g·L` runs before it (of a bank of
/// `L` layers) are the steps' before it (sequences begin at 1, each step
/// `L` runs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct At {
    pub(in crate::experts) point: Point,
    position: u64,
}

impl At {
    /// `point`, `position` runs into the device's order.
    pub(super) fn new(point: Point, position: u64) -> Self {
        Self { point, position }
    }

    /// A whole-step point at `(sequence, layer)` with position 0 (used by
    /// host-side cross-burst naming before a step's device order is assigned,
    /// and by unit tests).
    pub(in crate::experts) const fn whole(sequence: super::Step, layer: usize) -> Self {
        Self { point: Point::whole(sequence, layer, sequence), position: 0 }
    }

    /// The layer runs from `self` to `later`: what a read submitted at
    /// `self` hides of a request at `later`, its lead.
    pub(super) fn runs_until(self, later: Self) -> u64 {
        later
            .position
            .checked_sub(self.position)
            .unwrap_or_else(|| panic!("a read submitted at {:?}, after its request at {:?}", self.point, later.point))
    }
}

/// What every part of serving reads and the requests write: the source,
/// the directory, the layers and groups, and the records taken until the
/// device is past them.
pub(super) struct Core {
    pub(super) table: Arc<ReadTable>,
    pub(super) directory: Directory,
    pub(super) layers: Vec<Layer>,
    /// For each physical stack `0..num_stacks`, its visit layer indices in decoder order.
    pub(super) stack_visits: Vec<Vec<usize>>,
    pub(super) groups: Vec<Group>,
    pub(super) extents: Extents,
    /// The steps begun, under whose lock every map entry is written
    /// (`Steps::unbegun`).
    pub(super) steps: Arc<Steps>,
    /// The frontier retired through: residency's own record of what it
    /// has retired (`Residency::retire`), never whether a step has ended,
    /// which steps end beside serving (`Steps::frontier`).
    pub(super) retired: super::Step,
    pub(super) taken: Vec<Taken>,
    /// Static EP expert ownership range `[start, end)` for non-draft layers on
    /// `P >= 2` ranks (`None` when unsharded).
    pub(super) owned_experts: Option<(usize, usize)>,
    /// Pageable RAM overflow cache beside a discrete `Placer::Tier` host tier
    /// (empty/disabled on unified memory or when pinned `HostTier` is uncapped).
    pub(super) overflow: Arc<crate::experts::overflow::HostOverflow>,
}

impl Core {
    /// Whether this rank owns `expert` at streamed visit layer `layer`
    /// (always `true` when unsharded or for draft layers).
    #[inline]
    pub(super) fn owns_layer_expert(&self, layer: usize, expert: usize) -> bool {
        match self.owned_experts {
            None => true,
            Some((start, end)) => self.layers[layer].draft || (start..end).contains(&expert),
        }
    }

    /// Whether this rank owns `expert` at physical stack `stack`.
    #[inline]
    pub(super) fn owns_stack_expert(&self, stack: usize, expert: usize) -> bool {
        self.owns_layer_expert(self.stack_rep(stack), expert)
    }
    /// Physical expert stack index for visit layer `visit`.
    pub(super) fn stack(&self, visit: usize) -> usize {
        self.layers[visit].stack
    }

    /// Representative (first) visit layer index for physical stack `stack`.
    pub(super) fn stack_rep(&self, stack: usize) -> usize {
        self.stack_visits[stack][0]
    }

    /// All visit layer indices sharing physical stack `stack`, in decoder order.
    pub(super) fn visits_of(&self, stack: usize) -> &[usize] {
        &self.stack_visits[stack]
    }

    /// The device is at `progress`: the records taken before it, now free.
    pub(super) fn take_past(&mut self, progress: Point) -> Vec<Listed> {
        let (done, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.taken)
            .into_iter()
            .partition(|taken| taken.until < progress);
        self.taken = kept;
        done.into_iter().flat_map(|taken| taken.records).collect()
    }

    /// The records taken whose converts the device has run: it arrived at a
    /// round ordered after theirs.
    pub(super) fn take_converted(&mut self) -> Vec<Listed> {
        let layers = &self.layers;
        let (done, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.taken).into_iter().partition(|taken| {
            let layer = taken.until.layer;
            taken.after.iter().any(|&(sequence, lane)| layers[layer].scratch.requested(sequence, lane))
        });
        self.taken = kept;
        done.into_iter().flat_map(|taken| taken.records).collect()
    }

    /// The device is at `progress`: retire the seeds and tier graces before
    /// it, each seed committed mapped from the first step not yet begun but
    /// a tainted one's (a wait of its step or of an earlier step of its
    /// group ended on its still pulse, `Steps::ending`) (`Directory::retire`).
    pub(super) fn retire(&mut self, progress: Point) {
        let (groups, steps) = (&self.groups, &self.steps);
        self.directory.retire(progress, |group, record| groups[group].commits.load(record.index()), |point| steps.ending(point), steps);
        // A taint is read until every seed of its group has retired, and
        // while the device is not past its group.
        let unpassed = steps.first_unpassed(progress);
        let read = self.directory.pending_from().map_or(unpassed, |group| group.min(unpassed));
        steps.untaint_before(read);
    }

    /// The landing of expert `expert` of `layer` from staging record
    /// `record` of each of its pools into tier record `tier` of its group,
    /// mapped in its tier map (`experts::landing`).
    /// Each group's tier tensors address its host tier's records by
    /// `views` from now (a resize's, each group's record tensors' records
    /// committed after it), pushing the replaced views into `deferred` so they
    /// drop outside `residency` and `NoBlockingAllocationGuard`.
    pub(super) fn address_tier(&mut self, views: Vec<Vec<Records>>, deferred: &mut Vec<Records>) {
        for (group, views) in self.groups.iter_mut().zip(views) {
            let tensors = group.tier.as_mut().expect("a host tier resizes only beside its tensors");
            for (tensor, records) in tensors.iter_mut().zip(views) {
                deferred.push(std::mem::replace(&mut tensor.records, records));
            }
        }
    }

    /// Whether every group's host-writable tier tensors exist (`Group::tier`).
    ///
    /// False on unified banks whose `bank_stores` live in unmapped device-only
    /// memory (`!mapped_bank`), where misses land via GPU `DeviceLanding`.
    pub(super) fn has_tier(&self) -> bool {
        self.groups.iter().all(|group| group.tier.is_some())
    }

    /// Each group's tier tensors' records with `evicted[group]` holes: what
    /// they address once a shrink evicts those, holding no view of a record
    /// whose storage the store releases.
    pub(super) fn tier_views(&self, evicted: &[Vec<u32>]) -> Result<Vec<Vec<Records>>, String> {
        self.groups
            .iter()
            .zip(evicted)
            .map(|(group, evicted)| {
                let tensors = group.tier.as_ref().expect("a host tier resizes only beside its tensors");
                tensors
                    .iter()
                    .map(|tensor| evicted.iter().try_fold(tensor.records.clone(), |records, &record| records.with(u64::from(record), None)))
                    .collect()
            })
            .collect()
    }

    /// The landing `grant` allows (its expert into its tier record) from
    /// staging record `record` of each of its pools with per-tensor `leads`
    /// byte offsets (from `AlignedRange` zero-bounce direct staging), mapped
    /// by the grant (`experts::landing`).
    pub(super) fn landing_with_leads(&self, grant: Grant, record: u32, leads: &[usize]) -> Landing {
        self.landing_from_leads(grant, |pool| (self.table.staging(pool), u64::from(record)), |tensor| leads.get(tensor).copied().unwrap_or(0))
    }

    /// The landing `grant` allows (its expert into its tier record) from
    /// the record `from` names of each of its pools (its records and index:
    /// a staging record, or a prompt group's conveyor record) at lead 0, mapped
    /// by the grant (`experts::landing`).
    pub(super) fn landing_from<'a>(&self, grant: Grant, from: impl Fn(usize) -> (&'a Records, u64)) -> Landing {
        self.landing_from_leads(grant, from, |_| 0)
    }

    fn landing_from_leads<'a>(&self, grant: Grant, from: impl Fn(usize) -> (&'a Records, u64), lead: impl Fn(usize) -> usize) -> Landing {
        let watched = &self.layers[self.stack_rep(grant.staged().0)];
        let tensors = self.groups[watched.group].tier.as_ref().expect("a landing's group has a host tier");
        let landed = grant.record();
        Landing {
            tensors: watched
                .stored
                .iter()
                .zip(tensors)
                .enumerate()
                .map(|(index, (stored, tensor))| {
                    let (records, record) = from(stored.pool);
                    LandingTensor {
                        staging: records.clone(),
                        staged: record,
                        lead: lead(index),
                        bytes: stored.bytes(),
                        tier: tensor.landed(landed),
                    }
                })
                .collect(),
            grant,
        }
    }

    /// The reads that bring expert `expert` of `layer` into conveyor
    /// record `record` (`Conveyor::target`): of each of its pools, or the
    /// base of a slot of its scratch.
    pub(super) fn reads_to(&self, layer: usize, expert: usize, conveyor: &Conveyor, record: u32) -> Vec<Read> {
        match conveyor.slot_of(record) {
            None => self.table.reads_into(layer, expert, |pool| (&conveyor.pools()[pool], u64::from(record))),
            Some(slot) => {
                let slots = self.layers[layer].slots.as_ref().expect("a slot carries an expert only where the host addresses the scratch");
                self.layers[layer]
                    .stored
                    .iter()
                    .zip(slots)
                    .enumerate()
                    .flat_map(|(tensor, (stored, records))| stored.reads(tensor, expert, records, u64::from(slot)))
                    .collect()
            }
        }
    }
}
