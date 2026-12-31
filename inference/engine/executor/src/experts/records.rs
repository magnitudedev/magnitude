//! The bank's records: the one owner of what
//! each bank record holds and of every layer's map entry naming one
//! (`experts::map`), beside a host tier the map's one writer. Every change
//! of either is one of the transitions below, each from the states it may
//! leave, panicking from any other: no caller sets a record, an expert's
//! record or a map entry itself, so none can leave them disagreeing.
//!
//! - `Free → Promoting(Queued)`: [`BankRecords::promote`], the ranking's
//!   promotion into a record no step reads; `Queued → Copying`:
//!   [`BankRecords::copy`]; `Copying → Held`: [`BankRecords::promoted`],
//!   mapped from the map rule's step for its layer, which its caller reads
//!   under the lock every step begins under, and for every step its entry
//!   resolved already ([`BankRecords::map`]); `Promoting → Free`:
//!   [`BankRecords::unpromoted`]. Never into a lent record: those are the
//!   scratch's, so no copy into one can run as a prompt group's lease
//!   takes them.
//!
//! Every expert leaves the bank by its one exit (`Directory::exit`, an
//! [`Exit`] every transition from `Held` takes): written back into the
//! host tier where that pays, its record then releasing until the copy
//! ends, else to the tier's copy or the file, its record taken at once.
//!
//! - `Held → Releasing`: [`BankRecords::release`], for the reserve or a
//!   shrink whose victim's exit writes it back, never of a lent record but
//!   by a lease ([`BankRecords::lease`]), its expert unmapped from the
//!   first step not yet begun (a lease's, from its group's first), and,
//!   where its exit writes it back, copied into the host tier from the
//!   record ([`Back`]: queued, [`BankRecords::back_copy`] posts it,
//!   [`BankRecords::backed`] ends it, written or failed);
//!   `Releasing → Free`: [`BankRecords::drain`], once every step its entry
//!   was mapped for, from its mapping's step to that one, has passed its
//!   layer or ended, and its write-back, if any, has ended: nothing
//!   overwrites the bytes a write-back reads.
//! - `Free | Held → Filling`: [`BankRecords::fill`], a prompt group's seed,
//!   its victim unmapped from the group's first step, never one whose exit
//!   writes it back; never of an expert
//!   the map holds for a step of the group, whose scratch slot no round
//!   filled. `Filling → Held | Free`: [`BankRecords::retire_fills`].
//! - `Free | Held → Lent`: [`BankRecords::lease`], a prompt group's lease
//!   as the conveyor serves it: what it held (a home of a bank imported
//!   whole) unmapped from the group's first step, where its exit writes
//!   it back once released and drained. `Lent → Free`:
//!   [`BankRecords::unlend`].
//! - `Free | Held | Releasing → Absent`: [`BankRecords::evict`], a shrink's,
//!   beside running steps or not: the record's storage leaves the bank, its
//!   expert unmapped from the step its caller names (never one whose exit
//!   writes it back, nor a release whose write-back reads it), and nothing
//!   moves (the records allow holes). `Absent → Free`: [`BankRecords::grow`], a slot
//!   whose storage the bank holds again.
//!
//! Every mapping and unmapping is stored from a step its rule makes
//! ([`MapStep`], [`UnmapStep`]): one from the first step not yet begun takes
//! the steps' `Unbegun` (`Steps::unbegun`, its one maker), so it is stored
//! under the lock every step begins under; an unmapping from a prompt
//! group's first step ([`ScratchGroup`]), a step begun already, needs no
//! lock. Every transition that frees a record or takes one a promotion
//! could use marks the records changed ([`BankRecords::take_changed`]), so
//! the promotions are asked again.

use super::directory::{BankRecord, Exit, HostRecord, Point, Promotion, bank_record};
use super::map::{ALWAYS, MapView, StampedMap};
use super::staging::Staged;
use super::watcher::{MapFrom, MapStep, ScratchGroup, Step, UnmapStep};
use std::collections::HashSet;

/// What a bank record holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Record {
    /// Nothing any step reads.
    Free,
    /// The expert, mapped from its mapping on.
    Held(Staged),
    /// Taken by a promotion of the expert, until its copy completes.
    Promoting(Staged, Moving),
    /// Released for the reserve: its expert of `layer`, mapped from step
    /// `from`, is unmapped from step `until` on, and it is free once every
    /// step of `[from, until)` has passed the layer or ended and its
    /// write-back into the host tier (`back`), if it has one, has ended.
    Releasing { layer: usize, from: Step, until: Step, back: Option<Back> },
    /// Taken by a prompt group's seed of the expert placed at the point,
    /// until its step ends.
    Filling(Staged, Point),
    /// Lent to the prompt group whose first step is `from`: its scratch
    /// slots, which no step reads through the map.
    Lent { from: Step },
    /// Taken by an on-demand decode DMA landing (`DecodeFront -> DMA -> DecodeBack`)
    /// from the unified [`BankPool`](super::pool::BankPool) (`Free -> TailStage`).
    /// While in flight or pinned by joined consumers, excluded from `free()`,
    /// `evictable()`, `seed()`, `promote()`, `fill()`, and `shrink()` by
    /// construction. On completion, transitions O(1) zero-copy to
    /// `Record::Held(staged)` or back to `Record::Free`.
    DemandLanding { staged: Option<Staged> },
    /// Taken by an opportunistic DMA staging copy of `staged` for `target_step`
    /// in parity half `parity` (`0` = even steps, `1` = odd steps). `tier` and
    /// `batch` are `Some` while the DMA batch is in flight and `None` once
    /// landed (held read-only for `target_step` until `Steps::frontier() > target_step`).
    Staging {
        staged: Staged,
        target_step: Step,
        tier: Option<HostRecord>,
        batch: Option<u64>,
        parity: u8,
    },
    /// Backed by storage whose slab-table repoint was queued on the device
    /// compute queue (`moves::submit`) behind already-submitted steps: no step
    /// below `ready_at` may write (prompt seed `routed_copy`) or read
    /// (`LinkMover` promotion) it, because its device table entry still points
    /// at `pool.absent` until `moves::submit` runs. Drains to `Record::Free`
    /// once `Steps::frontier() >= ready_at`, and stays cleanly evictable on a
    /// shrink meanwhile.
    Pending { ready_at: Step },
    /// A hole: the bank holds no storage for it, so nothing is placed in it
    /// until a growth backs it again.
    Absent,
    /// Permanently quarantined after an uncertain/faulted transport transfer:
    /// never `Free`, never `Held`, never evictable, and never listed in
    /// `self.releasing` (so it cannot deadlock `moving()` / `Ask::Place`).
    Quarantined,
}

/// A release's write-back of its expert into the host tier, the reverse
/// of a promotion: tier record `tier`, which a landing of the expert took
/// (`HostRecords::claim`), written from the releasing record by the copy
/// engine's batch `batch` once posted (none while queued). The tier holds
/// the expert alone once it is written, so each expert is held in one
/// place: the bank, the tier, or only the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Back {
    pub staged: Staged,
    pub tier: HostRecord,
    pub batch: Option<u64>,
}

/// Where a promotion is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Moving {
    /// Asked, its copy not yet queued on the copy engine.
    Queued,
    /// Copying from tier record `tier`, which it holds, by the copy
    /// engine's batch `batch`.
    Copying { tier: HostRecord, batch: u64 },
}

/// A group's records, a bit per record set while it is free, the count the
/// bank holds storage for (every one but the holes), and the count lent to
/// a prompt group's lease. Every change of a record goes through
/// [`Self::set`], so the bits and the counts are the free, present and lent
/// records by construction, and a placement finds free records without
/// ranking the group's held ones (that ranking, over 8,880 records,
/// measured 167 µs of each miss's service).
struct Records {
    contents: Vec<Record>,
    free: Vec<u64>,
    present: usize,
    lent: usize,
}

impl Records {
    fn new(count: usize) -> Self {
        let mut records = Self { contents: Vec::new(), free: Vec::new(), present: 0, lent: 0 };
        records.grow(0..count, Record::Free);
        records
    }

    fn free(&self) -> impl Iterator<Item = usize> + '_ {
        self.free.iter().enumerate().flat_map(|(word, &bits)| {
            std::iter::successors((bits != 0).then_some(bits), |&rest| {
                let rest = rest & (rest - 1);
                (rest != 0).then_some(rest)
            })
            .map(move |rest| word * 64 + rest.trailing_zeros() as usize)
        })
    }

    fn set(&mut self, record: usize, content: Record) {
        let (word, bit) = (record / 64, 1u64 << (record % 64));
        match content {
            Record::Free => self.free[word] |= bit,
            _ => self.free[word] &= !bit,
        }
        let old = std::mem::replace(&mut self.contents[record], content);
        self.present = self.present + usize::from(old == Record::Absent) - usize::from(content == Record::Absent);
        let lent = |content: Record| usize::from(matches!(content, Record::Lent { .. }));
        self.lent = self.lent + lent(content) - lent(old);
    }

    /// Back `records`, each a hole or past every record, with `content`
    /// (`Record::Free` or `Record::Pending`). Returns the backed record indices.
    fn grow(&mut self, records: impl IntoIterator<Item = usize>, content: Record) -> Vec<usize> {
        let mut added = Vec::new();
        for record in records {
            if record >= self.contents.len() {
                // Past every record: holes up to it, which `set` then fills.
                self.contents.resize(record + 1, Record::Absent);
                self.free.resize((record + 1).div_ceil(64), 0);
            }
            assert_eq!(self.contents[record], Record::Absent, "a growth backs record {record}, which the bank holds");
            self.set(record, content);
            added.push(record);
        }
        added
    }
}

/// Maximum number of evicted `(layer, expert)` entries buffered between
/// `Prefetch::prune_evicted_prefetches` drains before falling back to a full
/// scan (bounds memory strictly even when no pruner drains it).
const MAX_EVICTED_LOG: usize = 4096;

pub(super) struct BankRecords {
    /// Per group, its records.
    groups: Vec<Records>,
    /// Per layer, its group and the record holding each expert.
    layers: Vec<(usize, Vec<Option<usize>>)>,
    /// Per layer, exact count of experts currently held (`O(1)` `held_count`),
    /// maintained exclusively by [`Self::hold`] and [`Self::unhold`].
    layer_held: Box<[usize]>,
    /// Experts unheld since the last [`Self::take_evicted`] drain (`None` when
    /// more than [`MAX_EVICTED_LOG`] accumulated and the caller must scan).
    evicted_log: Option<Vec<Staged>>,
    /// The experts a promotion or a seed takes a record for: no second
    /// placement takes one, so an expert is in one record at most.
    placing: HashSet<Staged>,
    /// The records promotions, releases, fills, opportunistic staging, and
    /// device-repoint-pending growths take, (group, record), in the order they
    /// were taken.
    promoting: Vec<(usize, usize)>,
    releasing: Vec<(usize, usize)>,
    filling: Vec<(usize, usize)>,
    staging: Vec<(usize, usize)>,
    /// Unpromoted `Record::DemandLanding` slots waiting for joined consumers
    /// in `ExpertTransport` to drop their `ConsumerLease` before returning to
    /// `Record::Free`.
    draining_demand: Vec<(usize, usize)>,
    pending: Vec<(usize, usize)>,
    /// Whether a record was freed, or one a promotion could use was taken,
    /// since the promotions last asked ([`Self::take_changed`]).
    changed: bool,
    /// Beside a host tier, each layer's map, whose one writer this is, and
    /// the lender's bank group and its lent records, `[0, records)`: none
    /// without a device (an offline replay) or where the host places, whose
    /// landings write the one store's.
    tier: Option<(Vec<StampedMap>, (usize, usize))>,
    /// Per-group opportunistic staging concurrency cap (zero static VRAM
    /// carving: staging dynamically claims `Record::Free` slots from the
    /// unified [`BankPool`](super::pool::BankPool) and returns them to
    /// `Record::Free` on retirement).
    stage_limit: Vec<usize>,
    /// Single-owner unified [`BankPool`](super::pool::BankPool) tracking
    /// per-slot `(slot_id, generation, role, leases, quarantine, whole_home)`.
    pool: super::pool::BankPool,
    /// Active prompt group's scratch lease on `0..lent`, recording the exact
    /// bank record indices this group actually acquired into `Record::Lent`.
    /// While `None` (decode), `0..lent` are usable for permanent decode
    /// residency and counted in [`Self::capacity`]; while `Some` (prefill),
    /// `0..lent` are excluded from [`Self::usable`] and [`Self::capacity`] and
    /// held exclusively until [`Self::unlend`] returns the exact acquired
    /// records (never touching slots that stayed pinned in another state).
    active_lease: Option<ActiveLease>,
    /// Bumped as any expert comes to be held or leaves: what each layer
    /// holds changed since a reader last saw it ([`Self::holdings`]).
    holdings: u64,
    /// Last visit layer in execution order for each physical stack (`0..layers.len()`).
    /// Unmap safety (`Steps::served`) checks this visit layer so a record is
    /// never freed while a later visit of the same physical stack may still read it.
    last_visits: Vec<usize>,
}

/// Exact bank records acquired by the active prompt group's scratch lease.
struct ActiveLease {
    group: Step,
    records: Vec<usize>,
}

impl BankRecords {
    /// Groups of `records` records each, every one free, of `layers`,
    /// each (its group, its experts), none held; beside a host tier mapped
    /// through its maps, its lender lending its lent records and each group
    /// reserving its dedicated even/odd staging ring (`tier`).
    pub fn new(
        records: &[usize],
        layers: &[(usize, usize)],
        tier: Option<(Vec<StampedMap>, (usize, usize), Vec<usize>)>,
    ) -> Self {
        let (tier, stage_limit) = match tier {
            Some((maps, (lender, lent), stage_slots)) => {
                assert_eq!(maps.len(), layers.len(), "each layer has its map");
                assert_eq!(stage_slots.len(), records.len(), "each group has its staging concurrency cap");
                assert!(lent <= records[lender], "a group lends {lent} of its {} records", records[lender]);
                for (group, &slots) in stage_slots.iter().enumerate() {
                    assert!(slots % 2 == 0, "group {group} staging cap {slots} must be even");
                }
                (Some((maps, (lender, lent))), stage_slots)
            }
            None => (None, vec![0; records.len()]),
        };
        let groups: Vec<Records> = records.iter().map(|&count| Records::new(count)).collect();
        let pool = super::pool::BankPool::with_uniform_counts(records, 0);
        Self {
            groups,
            layers: layers.iter().map(|&(group, experts)| (group, vec![None; experts])).collect(),
            layer_held: vec![0; layers.len()].into_boxed_slice(),
            evicted_log: Some(Vec::new()),
            placing: HashSet::new(),
            promoting: Vec::new(),
            releasing: Vec::new(),
            filling: Vec::new(),
            staging: Vec::new(),
            draining_demand: Vec::new(),
            pending: Vec::new(),
            changed: false,
            tier,
            stage_limit,
            pool,
            active_lease: None,
            holdings: 0,
            last_visits: (0..layers.len()).collect(),
        }
    }

    /// Set the last visit layer in execution order for each physical stack.
    pub fn with_last_visits(mut self, last_visits: Vec<usize>) -> Self {
        assert_eq!(last_visits.len(), self.layers.len(), "each physical stack has its last visit");
        self.last_visits = last_visits;
        self
    }

    /// Last visit layer in execution order for physical stack `stack`.
    pub fn last_visit(&self, stack: usize) -> usize {
        self.last_visits[stack]
    }

    /// Each layer's map, beside a host tier.
    fn maps(&self) -> Option<&[StampedMap]> {
        self.tier.as_ref().map(|(maps, _)| maps.as_slice())
    }

    /// Whether any layer's bank map is backed by a step-boundary-synced
    /// device-VRAM mirror (`map_dev`), so mid-step unmaps are invisible to
    /// already-begun steps until the next `DeviceTableMirror::sync()`.
    pub fn has_device_mirror(&self) -> bool {
        self.maps().is_some_and(|maps| maps.iter().any(StampedMap::has_device_mirror))
    }

    /// The lender's bank group and its lent records, beside a host tier.
    pub(super) fn lent(&self) -> Option<(usize, usize)> {
        self.tier.as_ref().map(|&(_, lent)| lent)
    }

    /// Whether record `record` of group `group` is currently `Record::Free`.
    pub(super) fn is_free(&self, group: usize, record: usize) -> bool {
        matches!(self.groups[group].contents.get(record), Some(Record::Free))
    }

    /// Whether group `group` currently has any record leased to a prompt group.
    pub(super) fn has_lent(&self, group: usize) -> bool {
        self.groups[group].lent > 0
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    pub fn experts(&self, layer: usize) -> usize {
        self.layers[layer].1.len()
    }

    /// `layer`'s group.
    pub fn group(&self, layer: usize) -> usize {
        self.layers[layer].0
    }

    /// The count of changes to what any layer holds: equal counts, equal
    /// holdings.
    pub fn holdings(&self) -> u64 {
        self.holdings
    }

    /// The record holding `layer`'s `expert`.
    pub fn held(&self, layer: usize, expert: usize) -> Option<usize> {
        self.layers[layer].1[expert]
    }

    /// Number of experts currently held in `layer` (`O(1)`).
    pub fn held_count(&self, layer: usize) -> usize {
        self.layer_held[layer]
    }

    /// Drain the experts unheld since the last drain; returns `None` if the
    /// bounded log overflowed and the caller must rescan.
    pub fn take_evicted(&mut self) -> Option<Vec<Staged>> {
        match &mut self.evicted_log {
            Some(log) => Some(std::mem::take(log)),
            None => {
                self.evicted_log = Some(Vec::new());
                None
            }
        }
    }

    /// Discard any buffered unheld entries without allocating.
    pub fn clear_evicted(&mut self) {
        match &mut self.evicted_log {
            Some(log) => log.clear(),
            None => self.evicted_log = Some(Vec::new()),
        }
    }

    /// Whether a promotion or a seed takes a record for `staged`.
    pub fn placing(&self, staged: Staged) -> bool {
        self.placing.contains(&staged)
    }

    /// Group `group`'s records.
    pub fn records(&self, group: usize) -> &[Record] {
        &self.groups[group].contents
    }

    /// Group `group`'s free records, in record order.
    pub fn free(&self, group: usize) -> impl Iterator<Item = usize> + '_ {
        self.groups[group].free()
    }

    /// The records of each group the bank holds storage for: every one but
    /// the holes.
    pub fn counts(&self) -> Vec<usize> {
        self.groups.iter().map(|records| records.present).collect()
    }

    /// The first record of group `group` a seed may take: past the lent
    /// ones where it is the lender (`ExpertBankPlan::seeded_from`), matching
    /// the GPU `routed_seed_commit` base offset (`lent`). Staging-ring slots
    /// are excluded from `free()`, `evictable()`, `seed()`, `promote()`, and
    /// `shrink()` by construction via `Record::StageIdle` / `Record::Staging`.
    pub fn seeded_from(&self, group: usize) -> usize {
        self.lent().filter(|&(lender, _)| lender == group).map_or(0, |(_, records)| records)
    }

    /// Whether record `record` of group `group` is a lent one.
    pub fn lends(&self, group: usize, record: usize) -> bool {
        self.lent().is_some_and(|(lender, records)| lender == group && record < records)
    }

    /// Read-only access to the single-owner [`BankPool`](super::pool::BankPool).
    pub(crate) fn pool(&self) -> &super::pool::BankPool {
        &self.pool
    }

    /// Monotonic generation of `(group, record)` in [`BankPool`](super::pool::BankPool).
    pub(crate) fn slot_generation(&self, group: usize, record: usize) -> u64 {
        self.pool.generation(super::pool::SlotId { group, slot: record })
    }

    /// The per-parity-half concurrency cap for opportunistic staging in
    /// `group` (`0` when disabled). Zero static VRAM is carved out for staging:
    /// slots are claimed dynamically from unified `Record::Free` slots.
    pub fn stage_ring_half(&self, group: usize) -> usize {
        self.stage_limit.get(group).copied().unwrap_or(0) / 2
    }

    /// Update the dynamic opportunistic staging concurrency cap for `group`
    /// as the bank grows or shrinks past its initial floor.
    pub(in crate::experts) fn set_stage_limit(&mut self, group: usize, slots: usize) {
        assert!(slots.is_multiple_of(2), "group {group} staging cap {slots} must be even");
        if let Some(limit) = self.stage_limit.get_mut(group) {
            *limit = slots;
        }
    }

    /// The record step `step`'s pass reads `layer`'s `expert` in, as the
    /// device resolves the map: none where it reads it from its scratch
    /// slot. It never names a record lent to that step's group: the lend
    /// unmapped what it held from the group's first step, and nothing is
    /// mapped into a lent record.
    pub fn resolve(&self, layer: usize, expert: usize, step: Step) -> Option<BankRecord> {
        let record = self.view(layer).resolve(expert, step)?;
        let group = self.layers[layer].0;
        if let Record::Lent { from } = self.groups[group].contents[record] {
            assert!(step < from, "step {step} resolves expert {expert} of layer {layer} in record {record}, lent from step {from}");
        }
        Some(BankRecord(u32::try_from(record).expect("bank records fit u32")))
    }

    /// `layer`'s map, as its readers read it.
    fn view(&self, layer: usize) -> &MapView {
        self.maps().expect("a bank that resolves steps maps them")[layer].view()
    }

    /// Map `expert` to `record`, which holds it whole, from `from` on, or
    /// from its entry's FROM where that covers an earlier step
    /// (`StampedMap::map_covering`).
    fn map(&self, (layer, expert): Staged, record: usize, from: MapStep) {
        if let Some(maps) = self.maps() {
            maps[layer].map_covering(expert, record, from);
        }
    }

    /// Map `expert` to `record`, strictly from `from` on (`StampedMap::map`),
    /// never pulling `MAP_FROM` back below `from` into already-submitted steps
    /// on boundary-parked backends (Vulkan).
    fn map_strict(&self, (layer, expert): Staged, record: usize, from: MapStep) {
        if let Some(maps) = self.maps() {
            maps[layer].map(expert, record, from);
        }
    }

    fn unmap(&self, (layer, expert): Staged, until: UnmapStep) {
        if let Some(maps) = self.maps() {
            maps[layer].unmap(expert, until);
        }
    }

    fn record_to_pool_role(content: Record, failed_generation: u64) -> super::pool::SlotRole {
        use super::pool::SlotRole;
        match content {
            Record::Free => SlotRole::Free,
            Record::Held(_) => SlotRole::Held { whole_home: false },
            Record::Promoting(_, _) => SlotRole::Promoting,
            Record::Releasing { .. } => SlotRole::Releasing,
            Record::Filling(_, _) => SlotRole::Filling,
            Record::Lent { .. } => SlotRole::PromptWindow,
            Record::DemandLanding { .. } => SlotRole::TailStage,
            Record::Staging { .. } => SlotRole::Stage,
            Record::Pending { .. } => SlotRole::Pending,
            Record::Absent => SlotRole::Absent,
            Record::Quarantined => SlotRole::Quarantined { failed_generation, owner_scope: 0 },
        }
    }

    fn set(&mut self, group: usize, record: usize, content: Record) {
        // Free, releasing, or neither: what a promotion and the reserve see.
        let kind = |content: Record| match content {
            Record::Free => 0,
            Record::Releasing { .. } => 1,
            _ => 2,
        };
        let old = self.groups[group].contents[record];
        self.changed |= kind(old) != kind(content);
        self.groups[group].set(record, content);
        let id = super::pool::SlotId { group, slot: record };
        let gen = self.pool.generation(id);
        let role = Self::record_to_pool_role(content, gen);
        if !self.pool.meta(id).is_quarantined() {
            self.pool.transition(id, role);
        }
    }

    /// Whether a record was freed, or one a promotion could use taken,
    /// since this was last asked.
    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// Whether a record was freed, or one a promotion could use taken,
    /// since [`Self::take_changed`] was last asked.
    pub fn changed(&self) -> bool {
        self.changed
    }

    /// Whether a promotion or a release may take record `record` of group
    /// `group`: any non-staging, non-DMA record, excluding `0..lent` while a
    /// prompt group's lease is active.
    pub fn usable(&self, group: usize, record: usize) -> bool {
        self.usable_when(group, record, false)
    }

    /// [`Self::usable`], also excluding `0..lent` when `lending` is true
    /// (a prompt group has begun under `Steps`'s lock even before `lease()`).
    pub fn usable_when(&self, group: usize, record: usize, lending: bool) -> bool {
        !(self.active_lease.is_some() || lending) || !self.lends(group, record)
    }

    /// Group `group`'s records a promotion may take now or once released:
    /// those free or releasing that are usable now.
    pub fn covering(&self, group: usize) -> usize {
        self.covering_when(group, false)
    }

    /// [`Self::covering`] under `lending` (excluding `0..lent` when a prompt
    /// group has begun or holds its lease).
    pub fn covering_when(&self, group: usize, lending: bool) -> usize {
        let free = self.free(group).filter(|&record| self.usable_when(group, record, lending)).count();
        let releasing = self.releasing.iter().filter(|&&(of, record)| of == group && self.usable_when(group, record, lending)).count();
        free + releasing
    }

    /// Number of usable non-borrowed `Record::DemandLanding` slots currently
    /// in flight in `group`. These slots return to `Record::Free` once the
    /// current layer's `DecodeBack` retires (unless promoted in place), so
    /// `replenish_demand_free` counts them as existing transient supply and
    /// never over-evicts hot `Record::Held` experts while a layer is in flight.
    pub fn demand_landing_usable_count(&self, group: usize, lending: bool) -> usize {
        self.groups[group]
            .contents
            .iter()
            .enumerate()
            .filter(|&(record, content)| {
                matches!(content, Record::DemandLanding { .. })
                    && self.usable_when(group, record, lending)
            })
            .count()
    }

    /// The `StampedMap` `FROM` step currently stored for `(layer, expert)`
    /// (`0` when the bank has no device maps).
    pub fn map_from(&self, layer: usize, expert: usize) -> Step {
        self.maps().map_or(0, |maps| maps[layer].view().from(expert))
    }

    /// The `StampedMap` `UNTIL` step currently stored for `(layer, expert)`
    /// (`0` when the bank has no device maps).
    pub fn map_until(&self, layer: usize, expert: usize) -> Step {
        self.maps().map_or(0, |maps| maps[layer].view().until(expert))
    }

    /// Immediately reclaim an already-served `Record::Held` slot in `group`
    /// (zero D2H write-back, caller verified `steps.served(from, until, v_layer, progress)`
    /// and `can_reuse(record)`) directly into `Record::DemandLanding { staged, borrowed_stage: false }`.
    pub fn reclaim_held_for_demand(
        &mut self,
        group: usize,
        record: usize,
        staged: Option<Staged>,
        until: UnmapStep,
        exit: &Exit,
    ) -> Staged {
        assert!(self.usable(group, record), "reclaim_held_for_demand of unusable record {record}");
        assert_eq!(exit.back(), None, "reclaim_held_for_demand requires zero D2H write-back");
        let victim = self.unhold(group, record, Some(until), exit);
        self.set(group, record, Record::DemandLanding { staged });
        victim
    }

    /// Decode's capacity in group `group`: all records the bank holds storage
    /// for, less (only while a prompt group holds its lease) the lent scratch
    /// records. Zero static VRAM is carved out for staging: `Held`, `Stage`,
    /// `TailStage` (`DemandLanding`), and `PromptWindow` share one unified
    /// [`BankPool`](super::pool::BankPool).
    pub fn capacity(&self, group: usize) -> usize {
        let lent = if self.active_lease.is_some() { self.seeded_from(group) } else { 0 };
        self.groups[group].present - lent
    }

    /// Whether `staged` is currently being placed by a promotion or seed.
    pub fn placing_contains(&self, staged: Staged) -> bool {
        self.placing.contains(&staged)
    }

    /// Claim a `Record::Free` usable slot in `group` for an on-demand decode
    /// DMA landing (`Free -> TailStage` / `Record::DemandLanding { staged }`),
    /// filtered by `can_reuse` (no active consumer leases or fault quarantine).
    pub fn claim_demand_landing(
        &mut self,
        group: usize,
        staged: Option<Staged>,
        lending: bool,
        can_reuse: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        self.claim_demand_landing_preferred(group, staged, None, lending, can_reuse)
    }

    /// Like [`Self::claim_demand_landing`], preferring `preferred` (the expert's
    /// home slot `home(layer) + expert`) when it is free, usable, and reusable
    /// so streamed demand landings naturally land at home.
    pub fn claim_demand_landing_preferred(
        &mut self,
        group: usize,
        staged: Option<Staged>,
        preferred: Option<usize>,
        lending: bool,
        mut can_reuse: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        let record = preferred
            .filter(|&record| {
                record < self.groups[group].present
                    && self.groups[group].contents[record] == Record::Free
                    && !self.lends(group, record)
                    && self.usable_when(group, record, lending)
                    && can_reuse(record)
            })
            .or_else(|| {
                self.free(group)
                    .find(|&record| self.usable_when(group, record, lending) && can_reuse(record))
            })?;
        self.set(group, record, Record::DemandLanding { staged });
        Some(record)
    }

    /// O(1) zero-recopy promotion of a completed `Record::DemandLanding` slot
    /// directly to `Record::Held(staged)` and mapped via `StampedMap::map_covering`
    /// from `from(staged.0)`. Returns `false` (and leaves the slot for release)
    /// if `staged` is already held or being placed elsewhere.
    pub fn promote_demand_landing(
        &mut self,
        group: usize,
        record: usize,
        staged: Staged,
        from: impl Fn(usize) -> super::watcher::MapFrom,
    ) -> bool {
        assert!(
            matches!(self.groups[group].contents[record], Record::DemandLanding { .. }),
            "record {record} of group {group} is not a DemandLanding ({:?})",
            self.groups[group].contents[record]
        );
        assert_eq!(self.layers[staged.0].0, group, "demand landing layer {} belongs to group {}, not {group}", staged.0, self.layers[staged.0].0);
        if self.layers[staged.0].1[staged.1].is_some() || self.placing.contains(&staged) {
            return false;
        }
        let from = from(staged.0);
        self.hold(staged, record);
        if from.is_strict() {
            self.map_strict(staged, record, from.into());
        } else {
            self.map(staged, record, from.into());
        }
        true
    }

    /// Return a `Record::DemandLanding` slot directly to `Record::Free` once
    /// no consumer pins it.
    pub fn release_demand_landing(&mut self, group: usize, record: usize) {
        let Record::DemandLanding { .. } = self.groups[group].contents[record] else {
            panic!(
                "record {record} of group {group} is not a DemandLanding ({:?})",
                self.groups[group].contents[record]
            );
        };
        self.draining_demand.retain(|&taken| taken != (group, record));
        self.set(group, record, Record::Free);
    }

    /// Record an unpromoted `Record::DemandLanding` slot whose joined consumers
    /// still pin it so [`Self::drain_demand_landings`] returns it to `Record::Free`
    /// (or `Record::StageIdle` when borrowed) the instant the last consumer
    /// releases its lease.
    pub fn defer_demand_release(&mut self, group: usize, record: usize) {
        assert!(
            matches!(self.groups[group].contents[record], Record::DemandLanding { .. }),
            "record {record} of group {group} is not a DemandLanding ({:?})",
            self.groups[group].contents[record]
        );
        if !self.draining_demand.contains(&(group, record)) {
            self.draining_demand.push((group, record));
        }
    }

    /// Drain deferred unpromoted `Record::DemandLanding` slots once `can_reuse`
    /// confirms no consumer lease or quarantine pins them.
    pub fn drain_demand_landings(&mut self, mut can_reuse: impl FnMut(usize, usize) -> bool) -> bool {
        self.drain_demand_landings_with_status(|group, record| {
            if can_reuse(group, record) {
                super::transport::SlotReuse::Reusable
            } else {
                super::transport::SlotReuse::Pinned
            }
        })
    }

    /// [`Self::drain_demand_landings`], classifying each deferred demand
    /// landing with [`super::transport::SlotReuse`]:
    /// - `Reusable` -> `Record::Free`
    /// - `Quarantined` -> `Record::Quarantined` (removed from
    ///   `self.draining_demand` so a quarantined slot can never permanently
    ///   block `moving()` or a prompt lease / resize)
    /// - `Pinned` -> stays in `self.draining_demand` until unpinned.
    pub fn drain_demand_landings_with_status(
        &mut self,
        mut slot_reuse: impl FnMut(usize, usize) -> super::transport::SlotReuse,
    ) -> bool {
        if self.draining_demand.is_empty() {
            return false;
        }
        let mut drained_free = Vec::new();
        let mut drained_quarantined = Vec::new();
        let mut kept = Vec::new();
        for (group, record) in std::mem::take(&mut self.draining_demand) {
            if !matches!(self.groups[group].contents[record], Record::DemandLanding { .. }) {
                continue;
            }
            match slot_reuse(group, record) {
                super::transport::SlotReuse::Reusable => drained_free.push((group, record)),
                super::transport::SlotReuse::Quarantined => drained_quarantined.push((group, record)),
                super::transport::SlotReuse::Pinned => kept.push((group, record)),
            }
        }
        self.draining_demand = kept;
        for &(group, record) in &drained_free {
            self.set(group, record, Record::Free);
        }
        for &(group, record) in &drained_quarantined {
            self.set(group, record, Record::Quarantined);
        }
        !drained_free.is_empty() || !drained_quarantined.is_empty()
    }

    /// `staged` held in `record` of its group from now.
    fn hold(&mut self, staged: Staged, record: usize) {
        let held = &mut self.layers[staged.0].1[staged.1];
        assert!(held.is_none(), "expert {staged:?} is held already, in record {held:?}");
        *held = Some(record);
        self.layer_held[staged.0] += 1;
        self.holdings += 1;
        self.set(self.layers[staged.0].0, record, Record::Held(staged));
    }

    /// The expert held record `record` of `group` holds leaves the bank
    /// by `exit`, its one exit's (`Directory::exit`), unmapped from
    /// `until`. Its bytes stay in the record only where its exit writes it
    /// back ([`Self::release_from`]). The expert.
    fn unhold(&mut self, group: usize, record: usize, until: Option<UnmapStep>, exit: &Exit) -> Staged {
        let Record::Held(staged) = self.groups[group].contents[record] else {
            panic!("record {record} of group {group} is left from {:?}", self.groups[group].contents[record]);
        };
        assert_eq!(exit.staged(), staged, "record {record} of group {group} is left by another expert's exit");
        self.layers[staged.0].1[staged.1] = None;
        self.layer_held[staged.0] -= 1;
        if let Some(log) = &mut self.evicted_log {
            if log.len() < MAX_EVICTED_LOG {
                log.push(staged);
            } else {
                self.evicted_log = None;
            }
        }
        self.holdings += 1;
        if let Some(until) = until {
            self.unmap(staged, until);
        }
        staged
    }

    /// Record `record` of group `group` is taken now for another use: the
    /// expert it holds, if any, leaves the bank by `exit`, which writes
    /// nothing back (the record's bytes are overwritten or its storage
    /// leaves), unmapped from `until`. The expert, none where the record
    /// was free.
    fn vacate(&mut self, group: usize, record: usize, until: UnmapStep, exit: Option<Exit>) -> Option<Staged> {
        match (self.groups[group].contents[record], exit) {
            (Record::Free, None) => None,
            (Record::Held(_), Some(exit)) => {
                assert_eq!(exit.back(), None, "record {record} of group {group} is taken while its expert's exit writes it back");
                Some(self.unhold(group, record, Some(until), &exit))
            }
            (content, exit) => panic!("record {record} of group {group} is taken from {content:?} by exit {exit:?}"),
        }
    }

    /// Hold every expert of every layer at `home(layer) + expert` (a bank
    /// imported whole, before any step), mapped for every step.
    pub fn hold_homes(&mut self, home: impl Fn(usize) -> usize) {
        for layer in 0..self.layers.len() {
            for expert in 0..self.layers[layer].1.len() {
                let record = home(layer) + expert;
                assert_eq!(self.groups[self.layers[layer].0].contents[record], Record::Free, "a home of a whole bank is free");
                self.hold((layer, expert), record);
                self.map((layer, expert), record, MapStep::EVERY);
            }
        }
    }

    /// Commit an idle-boundary physical permutation of held experts in `group`
    /// (`(staged, old_record, new_record)` pairs) after `SlabTensor::permute_slots`
    /// has moved their bytes/pointers. Handles arbitrary cycles cleanly in two
    /// passes and refreshes `StampedMap` (`MapStep::EVERY`) for every moved expert.
    pub fn rehome_group(&mut self, group: usize, moved: &[(Staged, usize, usize)]) {
        if moved.is_empty() {
            return;
        }
        for &(staged, old_record, _) in moved {
            assert_eq!(
                self.groups[group].contents[old_record],
                Record::Held(staged),
                "rehome source {old_record} of group {group} does not hold {staged:?}"
            );
            self.layers[staged.0].1[staged.1] = None;
            self.layer_held[staged.0] -= 1;
            self.set(group, old_record, Record::Free);
        }
        for &(staged, _, new_record) in moved {
            assert_eq!(
                self.groups[group].contents[new_record],
                Record::Free,
                "rehome destination {new_record} of group {group} is not free"
            );
            self.hold(staged, new_record);
            self.map(staged, new_record, MapStep::EVERY);
        }
    }

    /// Hold a single newly populated expert directly at its free home `record`
    /// (at idle boundary, mapped for every step).
    pub fn hold_at_home(&mut self, staged: Staged, record: usize) {
        let group = self.layers[staged.0].0;
        assert_eq!(
            self.groups[group].contents[record],
            Record::Free,
            "home record {record} of group {group} for {staged:?} is not free"
        );
        self.hold(staged, record);
        self.map(staged, record, MapStep::EVERY);
    }

    /// Whether every home record in `0..total_experts` is backed and strictly
    /// `Free` or `Held`, and every record in `group` is idle (no in-flight
    /// promotions, releases, leases, pending slabs, or demand landings).
    pub fn group_idle_for_rehome(&self, group: usize, total_experts: usize) -> bool {
        let contents = &self.groups[group].contents;
        if total_experts > contents.len() {
            return false;
        }
        contents[..total_experts]
            .iter()
            .all(|record| matches!(record, Record::Free | Record::Held(_)))
            && contents[total_experts..]
                .iter()
                .all(|record| matches!(record, Record::Free | Record::Held(_) | Record::Absent))
    }

    /// Promotion `promotion` takes its free record, which no step reads,
    /// until its copy has completed. Never a lent record: a lease would
    /// find the copy writing it, and the copy may wait in the driver behind
    /// a step parked on the scratch the lease holds back (`experts::copies`).
    pub fn promote(&mut self, promotion: &Promotion) {
        let Promotion { group, record, layer, expert } = *promotion;
        let record = record.index();
        assert!(self.usable(group, record), "a promotion into lent record {record}");
        assert_eq!(self.groups[group].contents[record], Record::Free, "a promotion takes a free record");
        assert!(self.placing.insert((layer, expert)), "expert {expert} of layer {layer} is placed twice");
        self.set(group, record, Record::Promoting((layer, expert), Moving::Queued));
        self.promoting.push((group, record));
    }

    /// The promotions queued, each (group, record, expert).
    pub fn queued(&self) -> Vec<(usize, BankRecord, Staged)> {
        self.promoting
            .iter()
            .filter_map(|&(group, record)| match self.groups[group].contents[record] {
                Record::Promoting(staged, Moving::Queued) => Some((group, bank_record(record), staged)),
                _ => None,
            })
            .collect()
    }

    /// Release record `record` of group `group`, its expert leaving the
    /// bank by `exit` (`Directory::exit`), unmapped from `until` (the first
    /// step not yet begun, under the steps' lock, for the reserve or a
    /// shrink): written back into the tier record its exit took, if it
    /// took one, it is free once every step its entry was mapped for has
    /// passed its layer or ended and its write-back has ended
    /// ([`Self::drain`]). Never a lent record, whose lease leaves what it
    /// holds instead ([`Self::lease`]). Its expert.
    pub fn release(&mut self, group: usize, BankRecord(record): BankRecord, until: UnmapStep, exit: Exit) -> Staged {
        let record = record as usize;
        assert!(self.usable(group, record), "a release of lent record {record}");
        self.release_from(group, record, until, exit)
    }

    /// [`Self::release`] of any record, a lent one's among them.
    fn release_from(&mut self, group: usize, record: usize, until: UnmapStep, exit: Exit) -> Staged {
        let back = exit.back().map(|tier| Back { staged: exit.staged(), tier, batch: None });
        let mapped = back.is_some() && !self.lends(group, record);
        let staged @ (layer, expert) = self.unhold(group, record, (!mapped).then_some(until), &exit);
        // Its entry's FROM, which the unmapping leaves: no step before it
        // resolves the entry to the record. None mapped without a device.
        let from = self.maps().map_or(0, |maps| maps[layer].view().from(expert));
        let until = if mapped { ALWAYS } else { until.step() };
        self.set(group, record, Record::Releasing { layer, from, until, back });
        self.releasing.push((group, record));
        staged
    }

    /// Every release the device is past at `progress` is free: each step
    /// its entry was mapped for has passed its layer or ended
    /// (`Steps::served`), so no step reads it. Whether any was.
    pub fn drain(&mut self, progress: Point, steps: &super::watcher::Steps) -> bool {
        self.drain_with(progress, steps, |_, _| true)
    }

    /// [`Self::drain`], additionally gating each releasing record on
    /// `can_reuse(group, record)` so slots still pinned by a joined demand
    /// consumer (or quarantined) in `ExpertTransport` do not re-enter `Free`.
    pub fn drain_with(
        &mut self,
        progress: Point,
        steps: &super::watcher::Steps,
        mut can_reuse: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.drain_with_status(progress, steps, |group, record| {
            if can_reuse(group, record) {
                super::transport::SlotReuse::Reusable
            } else {
                super::transport::SlotReuse::Pinned
            }
        })
    }

    /// [`Self::drain`], classifying each served, write-back-free releasing
    /// record with [`super::transport::SlotReuse`]:
    /// - `Reusable` -> `Record::Free`
    /// - `Quarantined` -> `Record::Quarantined` (removed from `self.releasing`
    ///   so a quarantined slot can never permanently block `moving()` or
    ///   `Ask::Place`)
    /// - `Pinned` -> stays in `self.releasing` until unpinned.
    pub fn drain_with_status(
        &mut self,
        progress: Point,
        steps: &super::watcher::Steps,
        mut slot_reuse: impl FnMut(usize, usize) -> super::transport::SlotReuse,
    ) -> bool {
        let mut drained_any = self.drain_pending(steps.frontier());
        let mut drained_free = Vec::new();
        let mut drained_quarantined = Vec::new();
        let mut releasing = Vec::new();
        for (group, record) in std::mem::take(&mut self.releasing) {
            let Record::Releasing { layer, from, until, back } = self.groups[group].contents[record] else {
                panic!("record {record} of group {group} is listed releasing");
            };
            if back.is_none() && steps.served(from, until, self.last_visits[layer], progress) {
                match slot_reuse(group, record) {
                    super::transport::SlotReuse::Reusable => drained_free.push((group, record)),
                    super::transport::SlotReuse::Quarantined => drained_quarantined.push((group, record)),
                    super::transport::SlotReuse::Pinned => releasing.push((group, record)),
                }
            } else {
                releasing.push((group, record));
            }
        }
        self.releasing = releasing;
        for &(group, record) in &drained_free {
            self.set(group, record, Record::Free);
        }
        for &(group, record) in &drained_quarantined {
            self.set(group, record, Record::Quarantined);
        }
        drained_any |= !drained_free.is_empty() || !drained_quarantined.is_empty();
        drained_any
    }

    /// Promote any `Record::Pending` records whose device-ordered slab table
    /// repoint (`ready_at`) is strictly ahead of every remaining running step
    /// (`ready_at <= frontier`) into `Record::Free`.
    pub fn drain_pending(&mut self, frontier: Step) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        let (drained, pending) = std::mem::take(&mut self.pending).into_iter().partition::<Vec<_>, _>(|&(group, record)| {
            let Record::Pending { ready_at } = self.groups[group].contents[record] else {
                panic!("record {record} of group {group} is listed pending");
            };
            ready_at <= frontier
        });
        self.pending = pending;
        for &(group, record) in &drained {
            self.set(group, record, Record::Free);
        }
        !drained.is_empty()
    }

    /// Between flights (when zero steps are running on the device and no
    /// copies/write-backs are in flight), drain any `Record::Pending` records
    /// at or behind `frontier`, any landed `Record::Staging` slots whose
    /// transport hint ownership releases cleanly, and any
    /// `Record::Releasing { back: None, .. }` records so idle-boundary
    /// rehoming sees every backed record as `Free` or `Held`.
    pub fn settle_idle(
        &mut self,
        frontier: Step,
        mut can_release_stage: impl FnMut(usize, usize) -> bool,
    ) {
        self.drain_pending(frontier);
        if !self.staging.is_empty() {
            let (drained, staging) = std::mem::take(&mut self.staging).into_iter().partition::<Vec<_>, _>(|&(group, record)| {
                matches!(self.groups[group].contents[record], Record::Staging { batch: None, tier: None, .. })
                    && can_release_stage(group, record)
            });
            self.staging = staging;
            for &(group, record) in &drained {
                self.set(group, record, Record::Free);
            }
        }
        if !self.releasing.is_empty() {
            let (drained, releasing) = std::mem::take(&mut self.releasing).into_iter().partition::<Vec<_>, _>(|&(group, record)| {
                matches!(self.groups[group].contents[record], Record::Releasing { back: None, .. })
            });
            self.releasing = releasing;
            for &(group, record) in &drained {
                self.set(group, record, Record::Free);
            }
        }
    }

    /// The promotions copying, each (group, record, batch).
    pub fn copying(&self) -> Vec<(usize, BankRecord, u64)> {
        self.promoting
            .iter()
            .filter_map(|&(group, record)| match self.groups[group].contents[record] {
                Record::Promoting(_, Moving::Copying { batch, .. }) => Some((group, bank_record(record), batch)),
                _ => None,
            })
            .collect()
    }

    /// The releases' write-backs queued, each (group, record, expert, the
    /// tier record it writes).
    pub fn backs_queued(&self) -> Vec<(usize, BankRecord, Staged, HostRecord)> {
        self.releasing
            .iter()
            .filter_map(|&(group, record)| match self.groups[group].contents[record] {
                Record::Releasing { back: Some(Back { staged, tier, batch: None }), .. } => Some((group, bank_record(record), staged, tier)),
                _ => None,
            })
            .collect()
    }

    /// The releases' write-backs copying, each (group, record, batch).
    pub fn backing(&self) -> Vec<(usize, BankRecord, u64)> {
        self.releasing
            .iter()
            .filter_map(|&(group, record)| match self.groups[group].contents[record] {
                Record::Releasing { back: Some(Back { batch: Some(batch), .. }), .. } => Some((group, bank_record(record), batch)),
                _ => None,
            })
            .collect()
    }

    /// Queued write-back of releasing `record` of group `group` copies by
    /// batch `batch`.
    pub fn back_copy(&mut self, group: usize, BankRecord(record): BankRecord, batch: u64) {
        let record = record as usize;
        let Record::Releasing { layer, from, until, back: Some(back @ Back { batch: None, .. }) } = self.groups[group].contents[record] else {
            panic!("record {record} of group {group} copies no queued write-back");
        };
        self.set(group, record, Record::Releasing { layer, from, until, back: Some(Back { batch: Some(batch), ..back }) });
    }

    /// The experts group `group`'s releasing records serve every step until
    /// their write-backs end ([`Self::backed`]).
    pub fn serving_out(&self, group: usize) -> impl Iterator<Item = Staged> + '_ {
        self.releasing.iter().filter(move |&&(of, _)| of == group).filter_map(|&(group, record)| match self.groups[group].contents[record] {
            Record::Releasing { until: ALWAYS, back: Some(back), .. } => Some(back.staged),
            _ => None,
        })
    }

    pub fn back(&self, group: usize, BankRecord(record): BankRecord) -> Back {
        match self.groups[group].contents[record as usize] {
            Record::Releasing { back: Some(back), .. } => back,
            other => panic!("record {record} of group {group} writes nothing back, holding {other:?}"),
        }
    }

    /// The write-back of releasing `record` of group `group` ended, written
    /// or failed (a queued one whose copy never began among them): the
    /// record drains as any release from now.
    pub fn backed(&mut self, group: usize, BankRecord(record): BankRecord, at: UnmapStep) {
        let record = record as usize;
        let Record::Releasing { layer, from, until, back: Some(Back { staged: (_, expert), .. }) } = self.groups[group].contents[record] else {
            panic!("record {record} of group {group} ends no write-back");
        };
        let until = if until == ALWAYS {
            if let Some(maps) = self.maps() {
                maps[layer].unmap_record(expert, record, at);
            }
            at.step()
        } else {
            until
        };
        self.set(group, record, Record::Releasing { layer, from, until, back: None });
    }

    /// Whether any promotion is in flight, any release or deferred demand
    /// landing is draining, or any opportunistic staging DMA batch is currently
    /// in flight.
    ///
    /// Landed staging slots (`batch.is_none()`, `tier.is_none()`) hold no copy
    /// batch and no host-tier pin and live in `stage_rings` (excluded from
    /// eviction by construction), so they must NOT mark the bank as moving —
    /// otherwise a resize waiting on `moving()` would deadlock waiting for a
    /// future `target_step` that cannot begin until the resize completes.
    pub fn moving(&self) -> bool {
        !self.promoting.is_empty()
            || !self.releasing.is_empty()
            || self.staging_in_flight()
            || !self.draining_demand.is_empty()
    }

    /// Whether any transfer-queue copy is queued or in flight: a promotion, an
    /// opportunistic staging DMA batch, or a release whose exit writes back to
    /// the host tier (`back.is_some()`). Excludes stamped-unmap-only releases
    /// (`back.is_none()`, e.g. from demand-pool replenishment), which use no
    /// link transfer and drain without `TierCopyCosts`.
    pub fn link_moving(&self) -> bool {
        !self.promoting.is_empty()
            || self.staging_in_flight()
            || self.releasing.iter().any(|&(group, record)| {
                matches!(
                    self.groups[group].contents[record],
                    Record::Releasing { back: Some(_), .. }
                )
            })
    }

    /// The promotions in flight, releases draining, active staging slots, and
    /// deferred demand landings, for the exchange's watchdog.
    pub fn describe(&self) -> String {
        let records = |taken: &[(usize, usize)]| taken.iter().map(|&(group, record)| self.groups[group].contents[record]).collect::<Vec<_>>();
        format!(
            "promotions {:?}, releases {:?}, staging {:?}, draining_demand {:?}",
            records(&self.promoting),
            records(&self.releasing),
            records(&self.staging),
            records(&self.draining_demand),
        )
    }

    /// Find a free (`Record::StageIdle`) slot in `group`'s dedicated parity
    /// half for `target_step` (`range.start..range.start + half` for even
    /// steps, `range.start + half..range.end` for odd steps, where
    /// `half = range.len() / 2`). Every `StageIdle` slot has already been
    /// proven unreferenced by `drain_staging(progress, steps)` via
    /// `Steps::step_served`, and `MAP_STAGE` is step-stamped, so slots
    /// reclaimed after earlier layers of the same step (or prior steps) can be
    /// reused immediately without aliasing.
    pub fn free_stage_slot(&self, group: usize, target_step: Step) -> Option<usize> {
        self.free_stage_slot_with(group, target_step, |_| true)
    }

    /// Find a free (`Record::Free`) usable slot in `group` for opportunistic
    /// staging of `target_step`, respecting the group's per-parity concurrency
    /// cap (`stage_limit / 2`) and `can_reuse(slot)` — zero static VRAM carving.
    pub fn free_stage_slot_with(
        &self,
        group: usize,
        target_step: Step,
        mut can_reuse: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        let half = self.stage_ring_half(group);
        if half == 0 {
            return None;
        }
        let parity = (target_step & 1) as u8;
        let active_in_parity = self
            .staging
            .iter()
            .filter(|&&(g, rec)| {
                g == group
                    && matches!(
                        self.groups[g].contents[rec],
                        Record::Staging { parity: p, .. } if p == parity
                    )
            })
            .count();
        if active_in_parity >= half {
            return None;
        }
        self.free(group)
            .find(|&record| !self.lends(group, record) && self.usable(group, record) && can_reuse(record))
            .or_else(|| self.free(group).find(|&record| self.usable(group, record) && can_reuse(record)))
    }

    /// Claim an unpinned, usable `Record::Free` slot from `group` for
    /// opportunistic staging (`LinkMover` pre-staging over idle PCIe without
    /// expanding any static staging ring or stealing permanent `Record::Held`
    /// VRAM).
    pub fn free_stage_slot_or_free_with(
        &self,
        group: usize,
        target_step: Step,
        lending: bool,
        mut can_reuse: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        if let Some(slot) = self.free_stage_slot_with(group, target_step, &mut can_reuse) {
            return Some(slot);
        }
        self.free(group)
            .find(|&record| self.usable_when(group, record, lending) && can_reuse(record))
    }

    /// Number of active (in-flight or landed) staging slots currently held in
    /// `group` for `target_step`.
    pub fn staged_for_step(&self, group: usize, target_step: Step) -> usize {
        self.staging
            .iter()
            .filter(|&&(g, record)| {
                g == group
                    && matches!(
                        self.groups[g].contents[record],
                        Record::Staging { target_step: step, .. } if step == target_step
                    )
            })
            .count()
    }

    /// Transition `Free -> Staging` (`SlotRole::Stage`) for an opportunistic
    /// DMA staging copy of `staged` into `slot` of `group` for `target_step`
    /// in parity half `parity`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage(
        &mut self,
        group: usize,
        slot: usize,
        staged: Staged,
        target_step: Step,
        tier: HostRecord,
        batch: u64,
        parity: u8,
    ) {
        assert_eq!(self.groups[group].contents[slot], Record::Free, "staging takes a free pool slot");
        self.set(
            group,
            slot,
            Record::Staging { staged, target_step, tier: Some(tier), batch: Some(batch), parity },
        );
        self.staging.push((group, slot));
    }

    /// Mark an in-flight `Record::Staging` DMA copy as landed: clears `tier`
    /// and `batch` so the host-tier hold is released while the VRAM slot
    /// remains `Record::Staging` (read-only for `target_step`) until
    /// `drain_staging(frontier)` observes `frontier > target_step`.
    pub fn staged_landed(&mut self, group: usize, slot: usize) -> (Staged, HostRecord) {
        let Record::Staging { staged, target_step, tier: Some(tier), batch: Some(_), parity } = self.groups[group].contents[slot] else {
            panic!("record {slot} of group {group} has no in-flight staging copy to land");
        };
        self.set(group, slot, Record::Staging { staged, target_step, tier: None, batch: None, parity });
        (staged, tier)
    }

    /// Cancel or fail an in-flight `Record::Staging` copy, returning the slot
    /// immediately to `Record::Free`.
    pub fn unstage(&mut self, group: usize, slot: usize) -> (Staged, Option<HostRecord>) {
        let Record::Staging { staged, tier, .. } = self.groups[group].contents[slot] else {
            panic!("record {slot} of group {group} is not staging");
        };
        self.staging.retain(|&taken| taken != (group, slot));
        self.set(group, slot, Record::Free);
        (staged, tier)
    }

    /// Drain landed `Record::Staging` slots whose `(target_step, layer)` has
    /// been served (`steps.step_served(target_step, layer, progress)` — i.e.,
    /// `target_step` has passed `layer`, ended, or fallen below `frontier`),
    /// returning them to `Record::StageIdle` (or `Record::Free` when borrowed)
    /// immediately so later layers of the same step can reuse them.
    /// Never frees a slot whose DMA batch is still in flight (`batch.is_some()`),
    /// nor a slot staged for a future step that has not yet begun.
    pub fn drain_staging(&mut self, progress: Point, steps: &super::watcher::Steps) -> bool {
        self.drain_staging_with(progress, steps, |_, _| true)
    }

    /// [`Self::drain_staging`], additionally gating each candidate slot on
    /// `can_release(group, slot)` so slots still pinned by a joined demand
    /// consumer (or quarantined) in `ExpertTransport` are never recycled early.
    pub fn drain_staging_with(
        &mut self,
        progress: Point,
        steps: &super::watcher::Steps,
        mut can_release: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let (drained, kept) = std::mem::take(&mut self.staging).into_iter().partition::<Vec<_>, _>(|&(group, record)| {
            let Record::Staging { staged: (layer, _), target_step, batch, .. } = self.groups[group].contents[record] else {
                panic!("record {record} of group {group} is listed staging");
            };
            batch.is_none() && steps.step_served(target_step, layer, progress) && can_release(group, record)
        });
        self.staging = kept;
        for &(group, record) in &drained {
            self.set(group, record, Record::Free);
        }
        !drained.is_empty()
    }

    /// Drain landed (`batch.is_none() && tier.is_none()`) `Record::Staging`
    /// slots lying inside the prompt scratch lent range `0..lent`, gated by
    /// `can_release(group, slot)` (which detaches `ExpertTransport` hint
    /// ownership and confirms zero pending DMA, zero consumers, zero hit pins,
    /// and no quarantine). Returns them to `Record::Free` so the next prompt's
    /// `lease_with` can acquire `0..lent` without deadlocking on speculative
    /// hints staged for a future decode step that cannot run until prefill
    /// completes.
    pub fn drain_lent_staging_with(
        &mut self,
        mut can_release: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let Some((lent_group, records)) = self.lent() else {
            return false;
        };
        let (drained, kept) = std::mem::take(&mut self.staging).into_iter().partition::<Vec<_>, _>(|&(group, record)| {
            if group != lent_group || record >= records {
                return false;
            }
            let Record::Staging { batch, tier, .. } = self.groups[group].contents[record] else {
                panic!("record {record} of group {group} is listed staging");
            };
            batch.is_none() && tier.is_none() && can_release(group, record)
        });
        self.staging = kept;
        for &(group, record) in &drained {
            self.set(group, record, Record::Free);
        }
        !drained.is_empty()
    }

    /// In-flight staging DMA batches: each `(group, slot, batch)`.
    pub fn staging_copying(&self) -> Vec<(usize, usize, u64)> {
        self.staging
            .iter()
            .filter_map(|&(group, record)| match self.groups[group].contents[record] {
                Record::Staging { batch: Some(batch), .. } => Some((group, record, batch)),
                _ => None,
            })
            .collect()
    }

    /// Whether any opportunistic staging DMA batch is currently in flight.
    pub fn staging_in_flight(&self) -> bool {
        self.staging
            .iter()
            .any(|&(group, record)| matches!(self.groups[group].contents[record], Record::Staging { batch: Some(_), .. }))
    }

    /// Active staging entry for `staged` in `group`, if any:
    /// `(slot, target_step, batch)`.
    pub fn staged_entry(&self, group: usize, staged: Staged) -> Option<(usize, Step, Option<u64>)> {
        self.staging.iter().find_map(|&(g, record)| {
            if g != group {
                return None;
            }
            match self.groups[g].contents[record] {
                Record::Staging { staged: s, target_step, batch, .. } if s == staged => Some((record, target_step, batch)),
                _ => None,
            }
        })
    }

    /// Queued promotion `record` of group `group` copies from tier record
    /// `tier`, which it holds, by batch `batch`.
    pub fn copy(&mut self, group: usize, BankRecord(record): BankRecord, tier: HostRecord, batch: u64) {
        let record = record as usize;
        let Record::Promoting(staged, Moving::Queued) = self.groups[group].contents[record] else {
            panic!("record {record} of group {group} copies no queued promotion");
        };
        self.set(group, record, Record::Promoting(staged, Moving::Copying { tier, batch }));
    }

    /// Take promotion `record` of group `group` out of what is promoting:
    /// its expert, and the tier record its copy held.
    fn end_promotion(&mut self, group: usize, record: usize) -> (Staged, Option<HostRecord>) {
        let Record::Promoting(staged, moving) = self.groups[group].contents[record] else {
            panic!("record {record} of group {group} is no promotion's");
        };
        self.promoting.retain(|&taken| taken != (group, record));
        self.placing.remove(&staged);
        match moving {
            Moving::Queued => (staged, None),
            Moving::Copying { tier, .. } => (staged, Some(tier)),
        }
    }

    /// The copies of promotions `completed`, each (group, record), have
    /// completed: each holds its expert, mapped from `from(layer)`, the one
    /// map rule's step for its layer (the caller's, read under the lock
    /// every step begins under): the record was free and holds the expert
    /// whole, so any step from it on that resolves the layer after the
    /// stores reads it there. Each one's expert, its record, and the tier
    /// record its copy held.
    pub fn promoted(&mut self, completed: Vec<(usize, BankRecord)>, from: impl Fn(usize) -> MapFrom) -> Vec<(Staged, BankRecord, HostRecord)> {
        let promoted = completed
            .into_iter()
            .map(|(group, BankRecord(record))| {
                let record = record as usize;
                let (staged, tier) = self.end_promotion(group, record);
                let tier = tier.unwrap_or_else(|| panic!("record {record} of group {group} completed a promotion it never copied"));
                self.hold(staged, record);
                // The caller (`Directory::promoted`) feeds the tier-0 move
                // (`Times::moved(group, Tier::COMPUTE)`) outside the steps' lock.
                (staged, record, tier)
            })
            .collect::<Vec<_>>();
        for &(staged, record, _) in &promoted {
            let from = from(staged.0);
            if from.is_strict() {
                self.map_strict(staged, record, from.into());
            } else {
                self.map(staged, record, from.into());
            }
        }
        promoted.into_iter().map(|(staged, record, tier)| (staged, bank_record(record), tier)).collect()
    }

    /// Promotion `record` of group `group` ended without its expert (its
    /// tier record went before its copy began, or its copy failed): the
    /// record is free, as nothing maps it. Its expert, and the tier record
    /// a copy held.
    pub fn unpromoted(&mut self, group: usize, BankRecord(record): BankRecord) -> (Staged, Option<HostRecord>) {
        let record = record as usize;
        let ended = self.end_promotion(group, record);
        self.set(group, record, Record::Free);
        ended
    }

    /// Scratch group `scratch_group`'s seed of `staged` at `point`, a point of it,
    /// takes `record`, until its step ends ([`Self::retire_fills`]), its
    /// victim unmapped from the group's first step: the group's steps read
    /// none of its records but their hits, which no seed takes. The seed
    /// copies the expert's scratch slot, which a round filled only where
    /// none of the group's steps resolved it held: seeding one the map
    /// holds for any of them (`point.group` to the seeding step) would bank
    /// an unfilled slot. Its victim, if any, leaves the bank by `exit`,
    /// which writes nothing back: the seed overwrites its bytes. The
    /// victim.
    pub fn fill(&mut self, point: Point, scratch_group: ScratchGroup, staged: Staged, BankRecord(record): BankRecord, exit: Option<Exit>) -> Option<Staged> {
        assert_eq!(point.group, scratch_group.first(), "a seed at {point:?} of the scratch group from step {}", scratch_group.first());
        let record = record as usize;
        let group = self.layers[staged.0].0;
        assert!(self.layers[staged.0].1[staged.1].is_none(), "seeded expert {staged:?} is held");
        if self.maps().is_some() {
            let view = self.view(staged.0);
            assert!(
                (point.group..=point.sequence).all(|step| view.resolve(staged.1, step).is_none()),
                "a seed of expert {staged:?}, which the map holds for a step of group {}: its scratch slot no round filled",
                point.group
            );
        }
        assert!(self.placing.insert(staged), "expert {staged:?} is placed twice");
        let victim = self.vacate(group, record, scratch_group.into(), exit);
        self.set(group, record, Record::Filling(staged, point));
        self.filling.push((group, record));
        victim
    }

    /// The fill of record `record` of group `group`: its expert and point.
    fn fill_of(&self, (group, record): (usize, usize)) -> (Staged, Point) {
        match self.groups[group].contents[record] {
            Record::Filling(staged, point) => (staged, point),
            other => panic!("record {record} of group {group} is listed filling, holding {other:?}"),
        }
    }

    /// The first group a pending fill was placed in.
    pub fn pending_from(&self) -> Option<Step> {
        self.filling.iter().map(|&taken| self.fill_of(taken).1.group).min()
    }

    /// Retire every fill placed before `progress` whose step and group
    /// have ended (`ending`, read once a step, before the steps' lock): it holds its
    /// expert where its step ended whole with the device's commit
    /// (`commit(group, record)` holding the step's low word), mapped from
    /// the first step not yet begun, under the steps' lock (`steps`); else
    /// it is free. Each retired, (group, expert, committed).
    pub fn retire_fills(
        &mut self,
        progress: Point,
        commit: impl Fn(usize, BankRecord) -> i32,
        ending: impl FnMut(Point) -> super::directory::Ending,
        steps: &super::watcher::Steps,
    ) -> Vec<(usize, Staged, bool)> {
        let mut filling = std::mem::take(&mut self.filling);
        let retired = super::directory::Settling::new(progress, ending).retire(&mut filling, |&taken| self.fill_of(taken).1, |&(group, record)| commit(group, bank_record(record)));
        self.filling = filling;
        let retiring = retired.into_iter().map(|((group, record), committed)| (group, record, self.fill_of((group, record)).0, committed)).collect::<Vec<_>>();
        let mut mapped = Vec::new();
        for &(group, record, staged, committed) in &retiring {
            self.placing.remove(&staged);
            match committed {
                true => {
                    self.hold(staged, record);
                    mapped.push((staged, record));
                }
                false => self.set(group, record, Record::Free),
            }
        }
        // The maps alone under the steps' lock.
        if !mapped.is_empty() {
            let strict = steps.boundary_parked();
            steps.unbegun(|at| {
                for &(staged, record) in &mapped {
                    if strict {
                        self.map_strict(staged, record, at.into());
                    } else {
                        self.map(staged, record, at.into());
                    }
                }
            });
        }
        retiring.into_iter().map(|(group, _, staged, committed)| (group, staged, committed)).collect()
    }

    /// The lent records holding an expert (a home of a bank imported
    /// whole) a lease has yet to take, each (group, record, expert): those
    /// whose exits ([`Self::lease`]) are decided.
    pub fn lent_held(&self) -> Vec<(usize, usize, Staged)> {
        let Some((group, records)) = self.lent() else {
            return Vec::new();
        };
        (0..records)
            .filter_map(|record| match self.groups[group].contents[record] {
                Record::Held(staged) => Some((group, record, staged)),
                _ => None,
            })
            .collect()
    }

    /// Any `Moving::Queued` promotions currently targeting `0..lent`, each
    /// `(group, BankRecord)`, so `Directory::lease_records` can cancel and
    /// resettle them before granting the prompt group's lease.
    pub fn lent_queued(&self) -> Vec<(usize, BankRecord)> {
        let Some((group, records)) = self.lent() else {
            return Vec::new();
        };
        (0..records)
            .filter_map(|record| match self.groups[group].contents[record] {
                Record::Promoting(_, Moving::Queued) => Some((group, bank_record(record))),
                _ => None,
            })
            .collect()
    }

    /// Grant scratch group `scratch_group` its lease of the lent records as
    /// the conveyor serves it, before it takes any hit: sets `leasing = true`
    /// so no further promotion targets `0..lent`; grants each free record at
    /// once; cancels any queued (unposted) promotion; evicts each held expert
    /// by its exit in `exits` ([`Self::lent_held`]), unmapped from the group's
    /// first step on (at once where its exit writes nothing back, else
    /// released via [`Self::release_from`] and granted on a later call once
    /// drained); and waits for any already-in-flight `Moving::Copying`
    /// promotion to complete before granting it on a later call. Returns the
    /// experts that left the bank.
    #[cfg(test)]
    pub fn lease(&mut self, scratch_group: ScratchGroup, exits: Vec<Exit>) -> Vec<Staged> {
        self.lease_with(scratch_group, exits, |_, _| true).0
    }

    /// Returns `(left, progressed)` where `left` are the experts that left the
    /// bank and `progressed` is true whenever any lent slot changed state
    /// (transitioned to `Record::Lent`, queued a `Record::Releasing` write-back,
    /// cancelled a queued promotion, or reclaimed a landed staging slot).
    pub fn lease_with(
        &mut self,
        scratch_group: ScratchGroup,
        exits: Vec<Exit>,
        mut can_reuse: impl FnMut(usize, usize) -> bool,
    ) -> (Vec<Staged>, bool) {
        let mut left = Vec::new();
        let mut progressed = false;
        let mut exits = exits.into_iter().map(|exit| (exit.staged(), exit)).collect::<std::collections::HashMap<_, _>>();
        let Some((group, records)) = self.lent() else {
            assert!(exits.is_empty(), "exits from lent records where none is lent");
            return (left, false);
        };
        let lease_group = scratch_group.first();
        match &self.active_lease {
            Some(lease) => assert_eq!(lease.group, lease_group, "a second prompt group leased before unlend"),
            None => self.active_lease = Some(ActiveLease { group: lease_group, records: Vec::new() }),
        }
        for record in 0..records {
            if !can_reuse(group, record) {
                continue;
            }
            match self.groups[group].contents[record] {
                Record::Free => {}
                Record::Held(staged) => {
                    let exit = exits.remove(&staged).unwrap_or_else(|| panic!("lent record {record} holds {staged:?}, which has no exit"));
                    if exit.back().is_some() {
                        left.push(self.release_from(group, record, scratch_group.into(), exit));
                        progressed = true;
                        continue;
                    }
                    left.extend(self.vacate(group, record, scratch_group.into(), Some(exit)));
                }
                Record::Promoting(staged, Moving::Queued) => {
                    assert!(self.placing.remove(&staged), "queued promotion of {staged:?} was not placing");
                    self.promoting.retain(|&taken| taken != (group, record));
                }
                // Landed speculative staging slot (`batch: None, tier: None`)
                // targeting a future decode step has no in-flight DMA, no host
                // pin, and no Held map entry: reclaim it immediately into
                // `Record::Lent` so a subsequent prompt's `lease()` never
                // deadlocks waiting for a future decode step that cannot run
                // until prefill finishes.
                Record::Staging { batch: None, tier: None, .. } => {
                    self.staging.retain(|&taken| taken != (group, record));
                }
                // Granted already, its write-back still reads it, an
                // already-issued promotion or staging copy is still in flight,
                // a demand-landing slot is draining, or a newly grown slab's
                // device repoint is pending past the frontier.
                Record::Lent { .. }
                | Record::Releasing { .. }
                | Record::Promoting(_, Moving::Copying { .. })
                | Record::Staging { batch: Some(_), .. }
                | Record::DemandLanding { .. }
                | Record::Pending { .. } => continue,
                other => panic!("lent record {record} leased from {other:?}"),
            }
            self.set(group, record, Record::Lent { from: lease_group });
            self.active_lease
                .as_mut()
                .expect("active_lease initialized above")
                .records
                .push(record);
            progressed = true;
        }
        assert!(exits.is_empty(), "exits of experts no lent record holds: {exits:?}");
        (left, progressed)
    }

    /// Whether the prompt group's lease holds every lent record: true where
    /// nothing is lent.
    pub fn leased(&self) -> bool {
        self.lent().is_none_or(|(group, records)| self.groups[group].lent == records)
    }

    pub fn leasing(&self) -> bool {
        self.active_lease.is_some()
    }

    /// The prompt group the records were leased to is past (or cancelled
    /// while partially granted): return ONLY the exact records this group
    /// actually acquired into `Record::Lent` back to `Record::Free`, leaving
    /// any skipped/transport-pinned slots untouched.
    pub fn unlend(&mut self) {
        let Some(lease) = self.active_lease.take() else {
            return;
        };
        let Some((group, _)) = self.lent() else {
            return;
        };
        for record in lease.records {
            match self.groups[group].contents[record] {
                Record::Lent { from } => {
                    assert_eq!(from, lease.group, "lent record {record} belonged to group {from}, not {}", lease.group);
                    self.set(group, record, Record::Free);
                }
                other => panic!("lent record {record} returns from {other:?}"),
            }
        }
        debug_assert_eq!(self.groups[group].lent, 0, "unlend must release every Record::Lent in group {group}");
    }

    /// The records of group `group` a shrink may evict now, beside running
    /// steps or not: past the lent ones (the floor's, which the conveyor
    /// borrows), and free, releasing with no write-back reading it, or
    /// held, so none a promotion, a write-back, a seed or a prompt group
    /// writes or reads in place. Each with what it holds.
    pub fn evictable(&self, group: usize) -> impl Iterator<Item = (usize, Record)> + '_ {
        let lent = self.seeded_from(group);
        self.groups[group].contents.iter().copied().enumerate().skip(lent).filter(|(_, content)| {
            matches!(
                content,
                Record::Pending { .. } | Record::Free | Record::Releasing { back: None, .. } | Record::Held(_)
            )
        })
    }

    /// Evict `records` of group `group` ([`Self::evictable`] each): holes
    /// from now, nothing moved. A held one's expert leaves, unmapped from
    /// step `until(expert)` on, so the steps before it still read it where
    /// its bytes are until the bank releases its storage behind them, by
    /// its exit (`exits`, each record's, none for one holding no expert),
    /// which writes nothing back; a releasing one's expert left already.
    /// The experts that left.
    pub fn evict(&mut self, group: usize, records: &[usize], until: impl Fn(Staged) -> UnmapStep, exits: Vec<Option<Exit>>) -> Vec<Staged> {
        assert_eq!(records.len(), exits.len(), "each evicted record has its exit");
        let mut evicted = Vec::new();
        for (&record, exit) in records.iter().zip(exits) {
            assert!(!self.lends(group, record), "a shrink evicts lent record {record} of group {group}");
            match self.groups[group].contents[record] {
                Record::Free => assert!(exit.is_none(), "a free record has no exit"),
                Record::Pending { .. } => {
                    assert!(exit.is_none(), "a pending record has no exit");
                    self.pending.retain(|&taken| taken != (group, record));
                }
                Record::Releasing { back: None, .. } => {
                    assert!(exit.is_none(), "a releasing record's expert left already");
                    self.releasing.retain(|&taken| taken != (group, record));
                }
                Record::Staging { batch: None, tier: None, .. } => {
                    assert!(exit.is_none(), "a landed borrowed staging record has no exit");
                    self.staging.retain(|&taken| taken != (group, record));
                }
                Record::Held(staged) => evicted.extend(self.vacate(group, record, until(staged), exit)),
                other => panic!("a shrink evicts record {record} of group {group}, holding {other:?}"),
            }
            self.set(group, record, Record::Absent);
        }
        evicted
    }

    /// Back group `group`'s `records`, holes or past every record: free from
    /// now when `ready_at == 0`, else `Record::Pending { ready_at }` until
    /// `drain_pending(frontier)` observes `frontier >= ready_at`.
    pub fn grow(&mut self, group: usize, records: impl IntoIterator<Item = usize>, ready_at: Step) {
        let content = if ready_at == 0 { Record::Free } else { Record::Pending { ready_at } };
        let pool_role = if ready_at == 0 {
            super::pool::SlotRole::Free
        } else {
            super::pool::SlotRole::Pending
        };
        let added = self.groups[group].grow(records, content);
        for &record in &added {
            self.pool.grow_slot(super::pool::SlotId { group, slot: record }, pool_role);
        }
        if ready_at == 0 {
            self.changed |= !added.is_empty();
        } else {
            for record in added {
                self.pending.push((group, record));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::Words;
    use magnitude_kernels::constants::MAP_WORDS;

    const EXPERTS: usize = 8;

    /// A bank of one group of four records, of one layer of eight experts,
    /// whose first two records the lender lends, mapped through a real map;
    /// and the map's view.
    fn bank() -> (BankRecords, MapView) {
        let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let words = EXPERTS as u64 * MAP_WORDS;
        let tensor = seismic::Tensor::shared(&seismic::Charges::tally(&cpu), seismic::Element::i32(), &[EXPERTS as u64, MAP_WORDS]).unwrap();
        let map = StampedMap::new(Words::new(tensor, words, 0).unwrap());
        let view = map.view().clone();
        (BankRecords::new(&[4], &[(0, EXPERTS)], Some((vec![map], (0, 2), vec![0]))), view)
    }

    fn bank_with_staging(records: usize, lent: usize, stage_slots: usize) -> (BankRecords, MapView) {
        let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let words = EXPERTS as u64 * MAP_WORDS;
        let tensor = seismic::Tensor::shared(&seismic::Charges::tally(&cpu), seismic::Element::i32(), &[EXPERTS as u64, MAP_WORDS]).unwrap();
        let map = StampedMap::new(Words::new(tensor, words, 0).unwrap());
        let view = map.view().clone();
        (BankRecords::new(&[records], &[(0, EXPERTS)], Some((vec![map], (0, lent), vec![stage_slots]))), view)
    }

    fn promotion(record: u32, expert: usize) -> Promotion {
        Promotion { group: 0, record: BankRecord(record), layer: 0, expert }
    }

    /// Hold expert `expert` in free record `record`, mapped from `from`:
    /// its promotion's copy completed.
    fn promoted(bank: &mut BankRecords, record: u32, expert: usize, from: Step) {
        bank.promote(&promotion(record, expert));
        bank.copy(0, BankRecord(record), HostRecord(0), 0);
        bank.promoted(vec![(0, BankRecord(record))], |_| MapFrom::at(from));
    }

    /// Every transition keeps the record, the expert's index and the map
    /// together: a promotion maps its expert from the first step not yet
    /// begun, a release unmaps it from there and frees its record once the
    /// device is past its layer of every step it was mapped for, a seed's
    /// victim leaves from its group's first step, a seed committed is
    /// mapped.
    #[test]
    fn each_transition_moves_a_record_and_its_map_entry_together() {
        let (mut bank, view) = bank();
        let steps = super::super::watcher::Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new());
        steps.begin_through(13);
        promoted(&mut bank, 2, 3, 4);
        assert_eq!((bank.held(0, 3), view.resolve(3, 3), view.resolve(3, 4)), (Some(2), None, Some(2)));
        assert_eq!(bank.release(0, BankRecord(2), UnmapStep::at(9), Exit::to_file((0, 3))), (0, 3));
        assert_eq!((bank.held(0, 3), view.resolve(3, 8), view.resolve(3, 9)), (None, Some(2), None), "the released expert is read until 9");
        assert!(!bank.drain(Point::whole(8, 0, 8), &steps) && !bank.free(0).any(|record| record == 2), "steps below 9 still read it");
        assert!(bank.drain(Point::whole(9, 0, 9), &steps) && bank.free(0).any(|record| record == 2));
        let point = Point::whole(12, 0, 13);
        promoted(&mut bank, 3, 6, 10);
        assert_eq!(bank.fill(point, ScratchGroup::at(12, 2), (0, 7), BankRecord(3), Some(Exit::to_file((0, 6)))), Some((0, 6)));
        assert_eq!((view.resolve(6, 11), view.resolve(6, 12)), (Some(3), None), "a seed's victim leaves from its group's first step");
        let retired = bank.retire_fills(Point::whole(13, usize::MAX, Step::MAX), |_, _| super::super::watcher::low_word(13), |_| super::super::directory::Ending::Ended, &steps);
        assert_eq!(retired, [(0, (0, 7), true)]);
        assert_eq!((bank.held(0, 7), view.resolve(7, 14)), (Some(3), Some(3)));
    }

    /// A release written back into the host tier keeps its bytes until
    /// the write-back ends: it never drains, nor may a shrink take it,
    /// while its copy is queued or in flight, though every step it was
    /// mapped for is past; once the write-back ends it drains as any.
    #[test]
    fn a_release_written_back_holds_its_bytes_until_the_copy_ends() {
        let (mut bank, _) = bank();
        let steps = super::super::watcher::Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new());
        steps.begin_through(13);
        promoted(&mut bank, 2, 3, 4);
        bank.release(0, BankRecord(2), UnmapStep::at(9), Exit::written_back((0, 3), HostRecord(5)));
        assert_eq!(bank.backs_queued(), [(0, BankRecord(2), (0, 3), HostRecord(5))]);
        assert!(!bank.evictable(0).any(|(record, _)| record == 2), "a shrink never takes a record a write-back reads");
        bank.back_copy(0, BankRecord(2), 7);
        assert_eq!((bank.backs_queued(), bank.backing()), (vec![], vec![(0, BankRecord(2), 7)]));
        assert!(!bank.drain(Point::whole(12, 0, 12), &steps), "past every step it was mapped for, its copy still reads it");
        assert_eq!(bank.back(0, BankRecord(2)), Back { staged: (0, 3), tier: HostRecord(5), batch: Some(7) });
        assert_eq!((bank.held(0, 3), bank.resolve(0, 3, 13)), (None, Some(BankRecord(2))), "read from the record until the copy ends");
        bank.backed(0, BankRecord(2), UnmapStep::at(9));
        assert_eq!((bank.resolve(0, 3, 8), bank.resolve(0, 3, 9)), (Some(BankRecord(2)), None));
        assert!(bank.drain(Point::whole(12, 0, 12), &steps) && bank.free(0).any(|record| record == 2));
    }

    /// A regression: the bank let a prompt group's hit go mid-group (then a
    /// promotion's victim, now a release), unmapping it only past the steps
    /// begun, so the group's steps still read it in the bank and no round
    /// filled its scratch slot; the group's last step seeded it, banking
    /// the unfilled slot. Seeding an expert the map holds for any step of
    /// the group is refused.
    #[test]
    #[should_panic(expected = "its scratch slot no round filled")]
    fn a_seed_of_a_hit_released_mid_group_panics() {
        let (mut bank, _) = bank();
        promoted(&mut bank, 2, 5, 1);
        // Group 3's steps 3 and 4 have begun: the release unmaps 5 from 5.
        bank.release(0, BankRecord(2), UnmapStep::at(5), Exit::to_file((0, 5)));
        bank.fill(Point::whole(3, 0, 4), ScratchGroup::at(3, 2), (0, 5), BankRecord(3), None);
    }

    /// A regression: a hit a prompt group's steps planned at their request
    /// was released mid-group and its expert promoted again, whose mapping
    /// from the first step not yet begun overwrote the one entry, so the
    /// group's later passes resolved it absent and read a scratch slot no
    /// round filled. A remap keeps every step the entry resolved.
    #[test]
    fn a_remap_keeps_the_steps_its_entry_resolved() {
        let (mut bank, view) = bank();
        promoted(&mut bank, 2, 5, 1);
        // Group 3's steps 3 and 4 have begun: the release unmaps 5 from 5.
        bank.release(0, BankRecord(2), UnmapStep::at(5), Exit::to_file((0, 5)));
        promoted(&mut bank, 3, 5, 6);
        assert_eq!((view.resolve(5, 0), view.resolve(5, 4), view.resolve(5, 6)), (None, Some(3), Some(3)));
    }

    /// While a prompt group's lease is active (`leasing == true`), no
    /// promotion and no release may take a lent record.
    #[test]
    #[should_panic(expected = "a promotion into lent record 1")]
    fn a_promotion_into_a_lent_record_panics_while_leased() {
        let (mut bank, _) = bank();
        bank.lease(ScratchGroup::at(3, 2), Vec::new());
        bank.promote(&promotion(1, 6));
    }

    #[test]
    #[should_panic(expected = "a release of lent record 1")]
    fn a_release_of_a_lent_record_panics_while_leased() {
        let (mut bank, _) = bank();
        bank.lease(ScratchGroup::at(3, 2), Vec::new());
        bank.release(0, BankRecord(1), UnmapStep::at(7), Exit::to_file((0, 5)));
    }

    /// During decode (`!leasing`), `0..lent` are reclaimed for permanent
    /// decode residency (promotions, releases, and `capacity()`). When a
    /// prompt group calls `lease()`, `capacity()` shrinks by `lent`, held
    /// experts in `0..lent` are evicted, queued promotions are cancelled,
    /// in-flight `Moving::Copying` promotions finish before `leased()` becomes
    /// true, and `unlend()` restores full decode capacity.
    #[test]
    fn decode_reclaims_lent_records_and_lease_evicts_held_and_in_flight_promotions() {
        let (mut bank, view) = bank();
        assert_eq!((bank.covering(0), bank.capacity(0)), (4, 4), "during decode 0..lent are usable");
        // Promote into lent record 0 and complete it; release it and re-promote.
        promoted(&mut bank, 0, 4, 1);
        assert_eq!((bank.held(0, 4), view.resolve(4, 1)), (Some(0), Some(0)));
        assert_eq!(bank.release(0, BankRecord(0), UnmapStep::at(2), Exit::to_file((0, 4))), (0, 4));
        let steps = super::super::watcher::Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new());
        steps.begin_through(5);
        assert!(bank.drain(Point::whole(2, 0, 2), &steps));

        // Put a Queued promotion in lent record 0 and an in-flight Copying promotion in lent record 1.
        bank.promote(&promotion(0, 5));
        bank.promote(&promotion(1, 6));
        bank.copy(0, BankRecord(1), HostRecord(9), 77);
        assert_eq!(bank.lent_queued(), vec![(0, BankRecord(0))]);

        // Lease cancels Queued record 0 immediately, waits for Copying record 1.
        assert!(bank.lease(ScratchGroup::at(3, 2), Vec::new()).is_empty());
        assert!(!bank.leased(), "in-flight copy on record 1 holds back the lease");
        assert_eq!(bank.capacity(0), 2, "capacity drops by lent while leased");
        assert!(!bank.usable(0, 0) && !bank.usable(0, 1));

        // Once the in-flight copy completes, a follow-up lease evicts record 1 and completes the lease.
        bank.promoted(vec![(0, BankRecord(1))], |_| MapFrom::at(2));
        assert_eq!(bank.lent_held(), vec![(0, 1, (0, 6))]);
        assert_eq!(bank.lease(ScratchGroup::at(3, 2), vec![Exit::to_file((0, 6))]), vec![(0, 6)]);
        assert!(bank.leased());
        assert_eq!(bank.resolve(0, 6, 3), None);

        // Returning the lease restores 0..lent to full decode capacity.
        bank.unlend();
        assert!(!bank.leased());
        assert_eq!(bank.capacity(0), 4);
        assert!(bank.usable(0, 0) && bank.usable(0, 1));
    }

    /// Regression test (`mx5stm`): cancelling a partially granted prompt group
    /// when a lent slot was skipped by `can_reuse == false` (transport-pinned)
    /// must NOT panic in `unlend()`, must return ONLY the exact slots this
    /// group actually acquired, and must leave pinned `Held` / `Free` slots
    /// untouched.
    #[test]
    fn unlend_cancelling_partially_granted_prompt_preserves_transport_pinned_slots() {
        // Case 1: lent slot 0 is Held and transport-pinned (`can_reuse == false`),
        // lent slot 1 is Free and granted (`Record::Lent`).
        let (mut bank, view) = bank();
        bank.hold((0, 4), 0);
        bank.map((0, 4), 0, MapStep::EVERY);

        let (left, progressed) = bank.lease_with(ScratchGroup::at(3, 2), Vec::new(), |_group, record| record != 0);
        assert!(left.is_empty(), "pinned Held slot 0 must not be evicted");
        assert!(progressed);
        assert!(!bank.leased(), "partial grant leaves leased() false");
        assert_eq!(bank.records(0)[0], Record::Held((0, 4)));
        assert_eq!(bank.records(0)[1], Record::Lent { from: 3 });

        // Cancel the partially granted prompt group: unlend must return ONLY slot 1.
        bank.unlend();
        assert_eq!(bank.records(0)[0], Record::Held((0, 4)), "pinned Held slot 0 must remain Held");
        assert_eq!(bank.records(0)[1], Record::Free, "acquired Lent slot 1 must return to Free");
        assert_eq!(view.resolve(4, 3), Some(0), "pinned expert map entry must remain intact");
        assert_eq!(bank.capacity(0), 4);
        assert!(bank.usable(0, 0) && bank.usable(0, 1));

        // Case 2: lent slot 1 is Free and transport-pinned (`can_reuse == false`),
        // lent slot 0 is Held and granted (`Record::Lent`).
        let (left2, progressed2) = bank.lease_with(
            ScratchGroup::at(5, 2),
            vec![Exit::to_file((0, 4))],
            |_group, record| record != 1,
        );
        assert_eq!(left2, vec![(0, 4)]);
        assert!(progressed2);
        assert!(!bank.leased());
        assert_eq!(bank.records(0)[0], Record::Lent { from: 5 });
        assert_eq!(bank.records(0)[1], Record::Free);

        bank.unlend();
        assert_eq!(bank.records(0)[0], Record::Free);
        assert_eq!(bank.records(0)[1], Record::Free);
        assert_eq!(bank.capacity(0), 4);
    }

    /// The lease takes every lent record at once, a home one held unmapped for
    /// every step of the group, so no step of it resolves a hit in a lent
    /// record; a second grant takes nothing, and the return frees them back to
    /// permanent decode capacity.
    #[test]
    fn a_lease_is_whole_at_once_and_leaves_no_hit_in_a_lent_record() {
        let (mut bank, view) = bank();
        bank.hold((0, 4), 1);
        bank.map((0, 4), 1, MapStep::EVERY);
        promoted(&mut bank, 2, 5, 1);
        assert_eq!((bank.covering(0), bank.capacity(0)), (2, 4), "during decode, lent records count in capacity and cover wants");
        assert_eq!(bank.lent_held(), [(0, 1, (0, 4))]);
        assert_eq!(bank.lease(ScratchGroup::at(3, 2), vec![Exit::to_file((0, 4))]), [(0, 4)]);
        assert!(bank.leased(), "it took every lent record at once");
        assert_eq!((bank.covering(0), bank.capacity(0)), (1, 2), "while leased, lent records leave decode capacity");
        assert!(bank.lease(ScratchGroup::at(3, 2), Vec::new()).is_empty(), "and a second grant takes nothing");
        assert_eq!((view.resolve(4, 2), view.resolve(4, 3)), (Some(1), None));
        assert_eq!(bank.resolve(0, 4, 3), None);
        assert_eq!(bank.held(0, 5), Some(2), "a record past the lent ones keeps its expert");
        bank.unlend();
        assert!(!bank.leased());
        assert_eq!(bank.free(0).collect::<Vec<_>>(), [0, 1, 3]);
        assert_eq!((bank.covering(0), bank.capacity(0)), (3, 4));
    }

    /// A lent record whose expert's exit writes it back is released into
    /// its write-back, not lent: the lease waits for it, granting the rest,
    /// and a later grant takes it once the copy ended and it drained.
    #[test]
    fn a_lease_waits_for_a_lent_records_write_back() {
        let (mut bank, _) = bank();
        let steps = super::super::watcher::Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new());
        steps.begin_through(13);
        bank.hold((0, 4), 1);
        bank.map((0, 4), 1, MapStep::EVERY);
        assert_eq!(bank.lease(ScratchGroup::at(3, 2), vec![Exit::written_back((0, 4), HostRecord(6))]), [(0, 4)]);
        assert!(!bank.leased(), "its write-back holds the record");
        assert_eq!(bank.covering(0), 2, "a lent release covers no want");
        assert!(bank.lent_held().is_empty() && bank.lease(ScratchGroup::at(3, 2), Vec::new()).is_empty());
        assert!(!bank.leased());
        bank.back_copy(0, BankRecord(1), 7);
        bank.backed(0, BankRecord(1), UnmapStep::at(3));
        assert!(bank.drain(Point::whole(3, 0, 3), &steps));
        assert!(bank.lease(ScratchGroup::at(3, 2), Vec::new()).is_empty());
        assert!(bank.leased(), "granted once the copy ended and it drained");
    }

    /// Nothing seeds or promotes into a lent record: the transition into
    /// one is refused.
    #[test]
    #[should_panic(expected = "is taken from Lent")]
    fn a_seed_into_a_lent_record_panics() {
        let (mut bank, _) = bank();
        bank.lease(ScratchGroup::at(3, 2), Vec::new());
        bank.fill(Point::whole(3, 0, 3), ScratchGroup::at(3, 2), (0, 2), BankRecord(0), None);
    }

    /// A shrink evicts with holes and moves nothing: an evicted held
    /// expert is unmapped from the step its caller names, so the steps
    /// before it still read it where it was, a free record evicts at once,
    /// the lent ones are never evictable, and every kept expert stays in its
    /// record. A growth backs a hole again, free, and one past every record.
    #[test]
    fn a_shrink_evicts_with_holes_and_a_growth_backs_them_again() {
        let (mut bank, view) = bank();
        promoted(&mut bank, 2, 3, 4);
        promoted(&mut bank, 3, 5, 4);
        assert_eq!(bank.evictable(0).map(|(record, _)| record).collect::<Vec<_>>(), [2, 3], "the lent records are the floor's");
        assert_eq!(bank.evict(0, &[2], |_| UnmapStep::at(9), vec![Some(Exit::to_file((0, 3)))]), [(0, 3)]);
        assert_eq!((bank.held(0, 3), view.resolve(3, 8), view.resolve(3, 9)), (None, Some(2), None), "read by the steps before 9 where it was");
        assert_eq!((bank.held(0, 5), view.resolve(5, 9)), (Some(3), Some(3)), "the kept expert stays in its record");
        assert_eq!(bank.counts(), [3]);
        assert!(!bank.free(0).any(|record| record == 2), "a hole is never free");
        bank.grow(0, [2, 5], 0);
        assert_eq!(bank.counts(), [5]);
        assert!(bank.free(0).any(|record| record == 2) && bank.free(0).any(|record| record == 5));
        assert_eq!(bank.records(0)[4], Record::Absent, "a growth past every record leaves the holes below it");
        assert!(bank.evict(0, &[2, 5], |_| UnmapStep::at(9), vec![None, None]).is_empty(), "free records leave nothing");
        assert_eq!(bank.counts(), [3]);
    }

    /// A shrink never evicts a lent record: the floor holds them for the
    /// conveyor.
    #[test]
    #[should_panic(expected = "a shrink evicts lent record 1")]
    fn evicting_a_lent_record_panics() {
        let (mut bank, _) = bank();
        bank.evict(0, &[1], |_| UnmapStep::at(9), vec![None]);
    }

    /// A growth of a record the bank holds is a broken invariant.
    #[test]
    #[should_panic(expected = "which the bank holds")]
    fn growing_a_held_record_panics() {
        let (mut bank, _) = bank();
        bank.grow(0, [3], 0);
    }

    /// Regression test for F-048: bank records grown with a device-ordered
    /// slab-table repoint (`ready_at > 0`) stay `Record::Pending` (counted in
    /// `counts()` and cleanly evictable on shrink, but invisible to `free()`,
    /// seeding, and promotions) until `frontier >= ready_at`, so no step
    /// submitted ahead of `moves::submit` can read or write `pool.absent`.
    #[test]
    fn pending_grown_records_wait_for_frontier_and_evict_cleanly() {
        let (mut bank, _) = bank();
        bank.grow(0, [4, 5], 7);
        assert_eq!(bank.counts(), [6], "pending records count as backed storage");
        assert!(!bank.free(0).any(|r| r == 4 || r == 5), "pending records are never free before ready_at");
        assert!(bank.evictable(0).any(|(r, _)| r == 4), "pending records remain evictable on shrink");
        assert!(!bank.drain_pending(6), "frontier 6 < ready_at 7 must not release pending records");
        // Shrinking one pending record removes it cleanly without panicking.
        assert!(bank.evict(0, &[4], |_| UnmapStep::at(7), vec![None]).is_empty());
        assert_eq!(bank.counts(), [5]);
        assert_eq!(bank.records(0)[4], Record::Absent);
        // Once frontier reaches ready_at, remaining pending records become free.
        assert!(bank.drain_pending(7));
        assert!(bank.free(0).any(|r| r == 5), "record 5 becomes free once frontier reaches ready_at");
        assert!(!bank.drain_pending(8));
    }

    /// `Record::Staging` lives in a dedicated even/odd double-buffered ring in
    /// `BankRecords` completely independent of `lent == 0`, marks `moving()`
    /// ONLY while its DMA batch is in flight (never once landed, preventing
    /// resize deadlocks on future `target_step`s), is protected from shrinks
    /// and promotions, and reclaims slots per layer as `Steps::step_served`
    /// observes `progress` pass `(target_step, layer)` (never draining a future
    /// step that has not begun yet).
    #[test]
    fn record_staging_reclaims_per_layer_and_moving_tracks_in_flight_only() {
        // Dedicated staging ring with `lent == 0`: slots 0 (even) and 1 (odd),
        // permanent bank records 2..4.
        let (mut bank, _) = bank_with_staging(4, 0, 2);
        let steps = super::super::watcher::Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new());
        steps.begin_through(3);
        assert!(!bank.moving());
        assert_eq!(bank.stage_ring_half(0), 1);
        assert_eq!(bank.capacity(0), 4, "unified BankPool carves zero static staging slots from decode capacity");
        assert_eq!(bank.evictable(0).map(|(r, _)| r).collect::<Vec<_>>(), [0, 1, 2, 3], "all unified Free slots start evictable");

        // Step 2 (even), layer 0: takes slot 0 even though lent == 0.
        assert_eq!(bank.free_stage_slot(0, 2), Some(0));
        bank.stage(0, 0, (0, 5), 2, HostRecord(10), 42, 0);
        assert!(bank.moving(), "in-flight staging must mark BankRecords::moving()");
        assert!(bank.staging_in_flight());
        assert_eq!(bank.staging_copying(), vec![(0, 0, 42)]);
        assert_eq!(bank.staged_entry(0, (0, 5)), Some((0, 2, Some(42))));
        // Even half is full; odd half (step 3) takes slot 1 concurrently.
        assert_eq!(bank.free_stage_slot(0, 2), None);
        assert_eq!(bank.free_stage_slot(0, 3), Some(1));
        bank.stage(0, 1, (0, 6), 3, HostRecord(11), 43, 1);

        // Progress passes layer 0 of step 2 while DMA is still in flight -> must NOT drain!
        assert!(!bank.drain_staging(Point::whole(2, 1, 2), &steps));
        assert!(bank.moving());

        // DMA lands for step 2 -> tier hold released; slot stays Staging while
        // progress is still at layer 0 of step 2, then drains immediately once
        // progress enters layer 1 of the SAME step 2 (reusable for later layers!).
        assert_eq!(bank.staged_landed(0, 0), ((0, 5), HostRecord(10)));
        assert_eq!(bank.staged_entry(0, (0, 5)), Some((0, 2, None)));
        assert!(!bank.drain_staging(Point::whole(2, 0, 2), &steps), "same layer must not drain");
        assert!(bank.drain_staging(Point::whole(2, 1, 2), &steps), "layer 0 must drain once step 2 enters layer 1");
        assert_eq!(bank.free_stage_slot(0, 2), Some(0), "slot 0 immediately reusable for later layer of step 2");
        assert!(bank.moving(), "step 3 still has an in-flight DMA batch");

        // Stage for future step 4 (not yet begun > steps.last == 3), land its DMA:
        // must NOT drain before step 4 begins, AND must NOT mark `moving()` once
        // landed (so a resize waiting on `moving()` cannot deadlock!).
        assert_eq!(bank.free_stage_slot(0, 4), Some(0));
        bank.stage(0, 0, (0, 7), 4, HostRecord(12), 44, 0);
        assert_eq!(bank.staged_landed(0, 0), ((0, 7), HostRecord(12)));
        assert!(!bank.drain_staging(Point::whole(3, 10, 3), &steps), "future step 4 must not drain before beginning");

        // Cancel/unstage step 3 frees slot 1 immediately -> no in-flight DMA left,
        // so `moving()` is false even while step 4's landed slot stays reserved.
        assert_eq!(bank.unstage(0, 1), ((0, 6), Some(HostRecord(11))));
        assert!(!bank.staging_in_flight());
        assert!(!bank.moving(), "landed staging slot for future step must not block resize via moving()");

        // Disjoint from prompt scratch `0..lent`: when `lent == 2` and
        // `stage_slots == 2`, staging uses `2..4` and prompt `lease()` takes
        // `0..2` cleanly without colliding with active staging slots.
        let (mut disjoint, _) = bank_with_staging(6, 2, 2);
        assert_eq!(disjoint.free_stage_slot(0, 2), Some(2));
        disjoint.stage(0, 2, (0, 5), 2, HostRecord(10), 99, 0);
        assert!(disjoint.lease(ScratchGroup::at(4, 1), Vec::new()).is_empty());
        assert!(disjoint.leased(), "prompt lease on 0..2 succeeds without colliding with staging ring 2..4");
    }

    #[test]
    fn link_moving_distinguishes_stamped_unmap_releases_from_writeback_releases() {
        let (mut bank, _view) = bank();
        promoted(&mut bank, 2, 3, 4);
        promoted(&mut bank, 3, 5, 4);
        // Stamped-unmap release without write-back (`Exit::to_file`) marks
        // `moving()` (draining a release) but NOT `link_moving()` (no transfer
        // queue copy needed).
        bank.release(0, BankRecord(2), UnmapStep::at(9), Exit::to_file((0, 3)));
        assert!(bank.moving());
        assert!(!bank.link_moving());

        // A release with a host-tier write-back (`Exit::written_back`) DOES
        // mark `link_moving()` until `backed()` clears the write-back.
        bank.release(0, BankRecord(3), UnmapStep::at(9), Exit::written_back((0, 5), HostRecord(3)));
        assert!(bank.link_moving());
        bank.backed(0, BankRecord(3), UnmapStep::at(9));
        assert!(bank.moving());
        assert!(!bank.link_moving());
    }

    #[test]
    fn work_bound_held_count_and_evicted_log_exact_across_1x_and_16x_experts() {
        for experts in [64usize, 1024] {
            let mut bank = BankRecords::new(&[experts], &[(0, experts)], None);
            assert_eq!(bank.held_count(0), 0);
            for e in 0..16 {
                promoted(&mut bank, e as u32, e, 1);
                assert_eq!(bank.held_count(0), e + 1);
            }
            // Release 3 experts and verify `held_count` and `take_evicted` track
            // exact transitions independent of total `experts` (64 vs 1024).
            for e in 0..3 {
                bank.release(0, BankRecord(e as u32), UnmapStep::at(5), Exit::to_file((0, e)));
            }
            assert_eq!(bank.held_count(0), 13);
            let evicted = bank.take_evicted().expect("evicted log did not overflow");
            assert_eq!(evicted, vec![(0, 0), (0, 1), (0, 2)]);
            assert_eq!(bank.take_evicted().expect("empty after drain"), Vec::new());
            // Cross-check O(1) counter against ground-truth per-expert slots.
            let exact = (0..experts).filter(|&e| bank.held(0, e).is_some()).count();
            assert_eq!(bank.held_count(0), exact);
        }
    }

    #[test]
    fn lease_reclaims_landed_staging_slot_in_lent_range_without_deadlock() {
        let (mut bank, _) = bank_with_staging(8, 4, 4);
        // Simulate opportunistic staging of a future decode step (target_step = 99)
        // landing into record 0 (inside the lender group's 0..4 lent range).
        bank.stage(0, 0, (0, 7), 99, HostRecord(1), 42, 1);
        let _ = bank.staged_landed(0, 0);
        // Request 2 prefill calls lease() while target_step 99 has not run:
        // landed staging slot 0 must be reclaimed immediately so leased() == true.
        let left = bank.lease(ScratchGroup::at(10, 2), Vec::new());
        assert!(left.is_empty());
        assert!(bank.leased(), "lease() must reclaim landed Record::Staging slots in 0..lent");
        bank.unlend();
        assert!(!bank.leased());
    }

    /// Issue #696 (Bug 1B): a deferred `Record::DemandLanding` slot in
    /// `draining_demand` must mark `BankRecords::moving() == true` even when
    /// `promoting`, `releasing`, and `staging` are all empty; draining must
    /// keep `Pinned`, classify `Quarantined` into `Record::Quarantined` (clearing
    /// `moving()`), and return `Reusable` to `Record::Free`.
    #[test]
    fn draining_demand_marks_bank_moving_and_classifies_quarantine() {
        use super::super::transport::SlotReuse;

        let (mut bank, _) = bank();
        let slot_a = bank.claim_demand_landing(0, Some((0, 1)), false, |_| true).expect("slot a");
        let slot_b = bank.claim_demand_landing(0, Some((0, 2)), false, |_| true).expect("slot b");
        assert!(!bank.moving(), "active un-deferred demand landings are not yet in draining_demand");

        bank.defer_demand_release(0, slot_a);
        bank.defer_demand_release(0, slot_b);
        assert!(bank.moving(), "draining_demand must mark BankRecords::moving()");
        assert!(bank.describe().contains("draining_demand"));

        // While both are Pinned, nothing drains and moving() stays true.
        assert!(!bank.drain_demand_landings_with_status(|_, _| SlotReuse::Pinned));
        assert!(bank.moving());

        // Quarantine slot_a while keeping slot_b Pinned -> slot_a transitions
        // to Record::Quarantined and leaves draining_demand; slot_b stays moving.
        assert!(bank.drain_demand_landings_with_status(|_, r| {
            if r == slot_a { SlotReuse::Quarantined } else { SlotReuse::Pinned }
        }));
        assert_eq!(bank.records(0)[slot_a], Record::Quarantined);
        assert!(bank.moving(), "slot_b is still pinned in draining_demand");

        // Unpin slot_b -> slot_b returns to Record::Free and moving() clears.
        assert!(bank.drain_demand_landings_with_status(|_, r| {
            assert_eq!(r, slot_b);
            SlotReuse::Reusable
        }));
        assert_eq!(bank.records(0)[slot_b], Record::Free);
        assert!(!bank.moving(), "quarantined + drained slots must clear moving()");
    }

    /// Issue #696 (Bug 1A): `BankRecords::lease_with` must report `progressed == true`
    /// when a previously pinned `0..lent` slot unpins and transitions into
    /// `Record::Releasing { back: Some(_) }` (queued write-back), and `false` when
    /// no lent slot changes state.
    #[test]
    fn lease_with_reports_progress_when_queueing_writeback_after_unpin() {
        let (mut bank, _) = bank();
        // Hold expert (0, 1) in lent slot 0; lent slot 1 is Free.
        promoted(&mut bank, 0, 1, 1);

        // First call with slot 0 pinned: slot 1 acquires Record::Lent -> progressed = true,
        // slot 0 skipped -> !leased().
        let (left, progressed) = bank.lease_with(ScratchGroup::at(5, 1), Vec::new(), |_, r| r != 0);
        assert!(left.is_empty());
        assert!(progressed);
        assert!(!bank.leased());

        // Second call while slot 0 is STILL pinned: nothing changes -> progressed = false.
        let (left, progressed) = bank.lease_with(ScratchGroup::at(5, 1), Vec::new(), |_, r| r != 0);
        assert!(left.is_empty());
        assert!(!progressed);
        assert!(!bank.leased());

        // Third call once slot 0 unpins with Exit::written_back: slot 0 moves into
        // Record::Releasing { back: Some(Back { batch: None }) } -> progressed MUST be true!
        let (left, progressed) = bank.lease_with(
            ScratchGroup::at(5, 1),
            vec![Exit::written_back((0, 1), HostRecord(3))],
            |_, _| true,
        );
        assert_eq!(left, vec![(0, 1)]);
        assert!(progressed, "queueing a write-back release on a newly unpinned lent slot must report progress");
        assert!(!bank.leased());
        assert_eq!(bank.backs_queued().len(), 1);
    }
}
