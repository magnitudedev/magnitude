//! One bank group's host tier records: copies of the group's experts in the
//! bank's own resident form, which the directory owns beside the bank's.
//! Every miss reaches the tier first: the host lands each file miss into a
//! record (`experts::landing`), and a step serves a miss from a record while
//! the layer's tier map names it (`routed.seismic`'s `resolve`); the host
//! promotes the records the ranking keeps into the bank
//! (`watcher::promotions`). A record is mapped only while its bytes are its
//! expert's whole.
//!
//! Each record is in one state ([`Host`]), changed only by
//! [`HostRecords::set`], which keeps every index of them (the ready and
//! graced records, the record keeping each expert, the landings, the
//! lacked experts, the experts held alone) by construction; and every map
//! change of the group's layers is one of its transitions, the records
//! owning the layers' landing maps (`experts::map::LandingMap`). A landing
//! maps its record where it ends, off residency's lock, through the
//! [`Grant`] its claim took: the one map write the claim allows. The states:
//! - kept: it holds an expert whole, mapped, alone (the bank lacks it),
//!   copied (the bank holds it too, from a step on whose predecessors still
//!   read it here) or banked (every step left reads the bank's: a copy a
//!   promotion or a seed left, or a landing that raced one, which the tier
//!   gives up at once, [`HostRecords::surrender`]);
//! - graced: unmapped from the first step not yet begun, `until`, so
//!   layer `l`'s entries of a step from its mapping's on (`from`) and
//!   before `until` may still read it (only layer `l`'s route resolves its
//!   tier map, and only layer `l`'s entries and its CPU site read what it
//!   resolved): it holds nothing once each of those steps is past layer
//!   `l` or ended (`Steps::served`, [`HostRecords::retire`]), or at a park
//!   that no resolution after it names it ([`HostRecords::release`]). That
//!   is the one rule a record frees by: once the device is past the last
//!   resolution that may name it, which the map's [`Resolution`] bounds;
//! - ready: holding nothing any step reads, so a landing takes it at once;
//! - landing: taken for a landing of one expert in flight, until it lands
//!   ([`HostRecords::landed`]) or its read fails ([`HostRecords::unlanded`]);
//! - claimed: the prompt group's lease (the lender's lent records: its
//!   conveyor's, and on unified memory its scratch's too,
//!   `planning::ScratchPlan`), granted record by record
//!   ([`HostRecords::lease`]) and holding nothing a decode step reads,
//!   until the group returns it empty ([`HostRecords::return_lease`]). A
//!   lease is out of the capacity, never in the reserve
//!   ([`HostRecords::capacity`]). A claim takes a record no step that may
//!   still resolve it can name: the prompt group runs after every step
//!   begun before it, a claim unmaps a kept record from the group's first
//!   step on, and the group's own steps read the map only at a pass; every
//!   lent record is claimed before the group takes a hit, so none holds
//!   one. The reserve unmaps a lent record only while no scratch-served
//!   group is begun that the device is not past (`Unbegun::lending`, read
//!   where no group begins), so none is graced past the group it serves
//!   ([`HostRecords::refill`]);
//! - seeding: on the one store, a prompt group's seed of an expert, whose
//!   bytes the device's seed copy writes from the group's scratch slot,
//!   until the seed retires ([`HostRecords::seeded`]); the expert stays
//!   lacked meanwhile, so no step waits on the seed.
//!
//! Every expert of the group's layers is kept, landing, or lacked. The tier
//! starts with every expert lacked, and keeps only what lands by use: a
//! step's miss, a hint, a prompt group's read, which on the one store its
//! last step seeds.
//!
//! The tier and the bank hold disjoint sets (streamed-moe-decode-dynamics
//! §5): each expert is in one place, so the fast tiers hold the most
//! distinct experts. A promotion copies a record into the bank and the
//! record then gives its copy up ([`HostRecords::surrender`]), ready for
//! another expert once no step may still read it; an expert that leaves
//! the bank, by whichever path (a release, a seed's or a lease's victim, a
//! shrink), leaves by its one exit (`Directory::exit`): written back into
//! a record (a landing whose bytes the copy engine writes from the bank)
//! where its expected uses in the tier pay for the copy, else only the
//! file holds it. The host keeps a reserve of ready records ([`HostRecords::refill`]),
//! so a read ahead's landing, which lands off any park, never waits for a
//! grace (a demand reclaims at its park, [`HostRecords::claim_demand`]): it
//! unmaps the kept records first in taking order: the banked copies, whose
//! experts the bank serves, then the experts held alone, each the least
//! reused first wherever its layer, as one pool of the group's layers.
//! Every order is the one ranking's (`Reuse`), which each call that orders
//! is handed (`rank`): the tier keeps no rank of its own, and no layer a
//! share of the records, so none goes stale and the ranking alone splits
//! them across layers. The tier grows and shrinks by whole records
//! (`ExpertBankPlan::host_records`).
//!
//! A kept record a copy reads (a prompt group's pull, or a promotion) is
//! held until the copy ends ([`HostRecords::hold`]): it keeps its expert,
//! mapped, and its place in the taking order, and the reserve never unmaps
//! it while held, so its bytes stay whole for the copy.
//!
//! A decode step cut in before a prompt group's layer (`Park::cut_in`)
//! runs while that group may still resolve its layers from the cut on.
//! Its park unmaps, restamps or reuses no record a step of that group may
//! still resolve (`Park::frees`, by the step each record's entry is mapped
//! from, `from`): that group's request at the layer may have been served,
//! reading in place what its map resolves. Its landings are mapped from
//! its own step on, so no earlier group reads them, and the prompt group
//! copies none ([`HostRecords::serves`]): the cut-ins recycle them among
//! themselves. They land into the ready records the pool sets aside for
//! them ([`HostRecords::set_pool`]), which no other landing takes, so a
//! cut-in never waits on the prompt group it runs inside.

use super::directory::{Park, Point};
use super::map::LandingMap;
use super::staging::Staged;
use super::watcher::{MapStep, ParkFrom, ScratchGroup, Step, Steps, Unbegun, UnmapStep};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The read path's lock-free mirror of where each expert of the bank's
/// layers is, one word an expert: set while a record of its group keeps or
/// lands it, or a read of it is in flight that no record has taken yet (a
/// request's read the request service's look posted, `watcher::decode`).
/// Whoever starts a read of a lacked expert sets it, by one compare and
/// swap ([`Self::claim`]): the look, or a claim of the host records
/// ([`HostRecords::claim`] and its kin), so no two reads of an expert are
/// ever in flight at once. Only the host records clear it, as the expert
/// becomes lacked again ([`HostRecords::set`], [`HostRecords::unposted`]).
pub(in crate::experts) struct InboundTable {
    /// Each layer's first word.
    layers: Vec<usize>,
    words: Box<[AtomicBool]>,
}

impl InboundTable {
    /// Every expert lacked, of layers of `experts` experts each.
    pub fn new(experts: &[usize]) -> Self {
        let layers = experts.iter().scan(0, |next, &count| {
            let first = *next;
            *next += count;
            Some(first)
        });
        let layers = layers.collect::<Vec<_>>();
        let words = (0..experts.iter().sum()).map(|_| AtomicBool::new(false)).collect();
        Self { layers, words }
    }

    fn word(&self, (layer, expert): Staged) -> &AtomicBool {
        &self.words[self.layers[layer] + expert]
    }

    /// Claim lacked `staged` for a read about to start: whether this call
    /// claimed it (none has, nor does a record keep or land it).
    pub fn claim(&self, staged: Staged) -> bool {
        self.word(staged).compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    /// Whether `staged` is kept, landing, or claimed by a read in flight.
    pub fn claimed(&self, staged: Staged) -> bool {
        self.word(staged).load(Ordering::Acquire)
    }

    /// `staged` is lacked again: by its host records alone.
    fn release(&self, staged: Staged) {
        assert!(self.word(staged).swap(false, Ordering::AcqRel), "{staged:?} released, which nothing claimed");
    }
}

/// Whose claim of an expert a demand's claim takes a record for
/// ([`HostRecords::claim_demand`]): a lacked expert's, which the claim
/// makes, or the read the request service's look posted, which made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Demand {
    Lacked,
    Posted,
}

/// What a kept record holds, which orders it for taking: a copy of an
/// expert the bank holds too, which the tier gives up first (it serves
/// nothing the bank does not), one the steps before the named one may still
/// read here, or an expert the tier holds alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kept {
    Banked,
    Copied(Step),
    Alone,
}

impl Kept {
    fn taken(self) -> Self {
        match self {
            Self::Banked => Self::Banked,
            Self::Copied(_) | Self::Alone => Self::Alone,
        }
    }
}

/// How the steps that resolve the records' map see an unmapping, which
/// bounds the last resolution that may name an unmapped record: a plain
/// word (a host tier's map beside a discrete device), which every
/// resolution after the store reads, so none after now names it; or a
/// step-stamped entry (the bank's own map on unified memory,
/// `experts::map`), held for every step before its stamp, so the steps
/// before the stamp may name it, at its layer, however late they resolve,
/// until a park restamps it ([`HostRecords::release`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Resolution {
    AfterStore,
    BeforeStamp,
}

/// Where an expert of the group is: kept whole in a record, landing (a
/// landing of it is in flight, whoever's), or lacked. Every expert is
/// exactly one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Located {
    Kept(u32),
    /// Its record graced ([`Host::Graced`]): whole, unmapped from a step
    /// on, still named for the steps before it that may resolve it. No
    /// landing takes the expert anew, which would map it past them; a
    /// request's demand takes the record back ([`HostRecords::answer`]).
    Graced(u32),
    Landing,
    Lacked,
}

/// The one map write a landing's claim allows: once its bytes are whole,
/// expert `staged` mapped to the record taken for it ([`Grant::map`]), from
/// the first step that has yet to resolve its layer: at a park, the parked
/// step's demand's, exactly that step (`Park::unresolved`), mapped before
/// the park is answered, while no scratch-served group's step has taken its
/// request at the layer (a prompt group runs after every step begun before
/// it, and one the parked step was cut in before lies before that step's
/// group); else, a read ahead's, where the device was known to be as the
/// claim took it, read as it maps (`Unresolved::from`, past every running
/// scratch-served group), so a step begun before the landing ends (a
/// queued pass) hits it. Only a claim makes one ([`HostRecords::claim`]).
pub(in crate::experts) struct Grant {
    map: Option<LandingMap>,
    staged: Staged,
    /// Last visit layer in execution order for `staged.0`'s physical stack.
    last_visit: usize,
    record: u32,
    from: GrantFrom,
    mapped: std::sync::atomic::AtomicBool,
}

/// Where a [`Grant`] maps from.
#[derive(Clone, Copy, Debug)]
enum GrantFrom {
    /// A park's: its first step yet to resolve the layer.
    Parked(ParkFrom),
    /// A read ahead's: the device known at this point.
    Reached(Point),
}

impl Grant {
    /// The expert it lands, (layer, expert).
    pub fn staged(&self) -> Staged {
        self.staged
    }

    /// The tier record it lands into.
    pub fn record(&self) -> u32 {
        self.record
    }

    /// Map its expert to its record, whole now, from the step its claim
    /// names: once.
    pub fn map(&self) {
        self.mapping();
        if let Some(map) = &self.map {
            match self.from {
                GrantFrom::Parked(from) => map.map_from(self.staged.1, self.record, from.into()),
                GrantFrom::Reached(reached) => map.map_reached(self.staged.1, self.record, reached, self.last_visit),
            }
        }
    }

    /// Map its expert to its record from step `from` on: once. A test's
    /// map at a step it names.
    #[cfg(test)]
    fn map_at(&self, from: Step) {
        self.mapping();
        if let Some(map) = &self.map {
            map.map_from(self.staged.1, self.record, MapStep::at(from));
        }
    }

    /// Its one map write begins: a second panics.
    fn mapping(&self) {
        assert!(!self.mapped.swap(true, std::sync::atomic::Ordering::AcqRel), "a landing of {:?} maps its record twice", self.staged);
    }
}

/// What a claim of an expert's landing found ([`HostRecords::claim`]),
/// the one way any landing of an expert takes a record: a record keeps it
/// whole, so nothing lands it; a landing of it is in flight, which lands
/// it; or it was lacked and the claim took a ready record for this
/// landing, with the grant of its map write, or found none it may take.
pub(super) enum Claim {
    Kept(u32),
    Landing,
    Taken(Grant),
    Short,
}

/// Whose record a landing takes ([`HostRecords::claim`]): a hint's read
/// ahead's is the reserve's own (the reserve is a record for each read
/// ahead's staging record, `ExpertBankPlan::tier_reserve`), and stays among
/// the reserve's records until the landing ends, so the reserve replaces it
/// only once it lands and never for one that ends unlanded; every other
/// landing (a seed's, a prompt group's, a demand's, the covering tier's,
/// which need none kept for them) takes its record out of the reserve at
/// once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Taking {
    Ahead,
    Out,
}

/// How the tier is ranked: an expert's rank beside a read the ranking may
/// not have brought yet (`Reuse::rank`), in an order `K` that breaks the
/// reads' ties as the reads before broke them, never by the expert's index.
pub(super) trait Rank<K: Ord + Copy>: Fn(Staged, Option<Step>) -> K {}

impl<K: Ord + Copy, F: Fn(Staged, Option<Step>) -> K> Rank<K> for F {}

/// A claimant's victim test, made inside its claim (design §3.7): the
/// order its taking order ranks kept records by, and whether the claimant
/// displaces the kept record that order takes first with the claimant's
/// own keep. A ready record past the keep is free and admits; short admits
/// none.
pub(super) trait Admit {
    type Key: Ord + Copy;

    /// The taking order's key of a kept expert ([`Rank`]).
    fn rank(&self, staged: Staged, read: Option<Step>) -> Self::Key;

    /// Whether the claimant displaces the victim, kept as `kept` at `key`:
    /// iff its candidate's rank (`Reuse::expected_with`) exceeds the
    /// victim's.
    fn admits(&self, kept: Kept, key: Self::Key) -> bool;
}

/// A taking order's rank and the claimant's admission of the victim it
/// names, paired.
impl<K, R, A> Admit for (R, A)
where
    K: Ord + Copy,
    R: Fn(Staged, Option<Step>) -> K,
    A: Fn(Kept, K) -> bool,
{
    type Key = K;

    fn rank(&self, staged: Staged, read: Option<Step>) -> K {
        (self.0)(staged, read)
    }

    fn admits(&self, kept: Kept, key: K) -> bool {
        (self.1)(kept, key)
    }
}

/// The victim test (design §3.7) on what a claim with its keep would take
/// ([`HostRecords::displaced`]): a ready record past the keep is free and
/// admits; nothing it may take (no record ready, or none kept to unmap)
/// admits none; else the kept record its taking order takes first admits
/// iff `admit` admits it.
pub(super) fn admitted<K>(displaced: Option<Option<(Kept, K)>>, admit: impl FnOnce(Kept, K) -> bool) -> bool {
    match displaced {
        None => true,
        Some(None) => false,
        Some(Some((kept, key))) => admit(kept, key),
    }
}

/// A test admit that displaces no kept record: takes only a ready record
/// past `keep` and the pool.
#[cfg(test)]
pub(super) struct Refuses;

#[cfg(test)]
impl Admit for Refuses {
    type Key = ();

    fn rank(&self, _: Staged, _: Option<Step>) {}

    fn admits(&self, _: Kept, (): ()) -> bool {
        false
    }
}

/// An expert a record keeps whole, mapped: as `kept`, ranked beside
/// `read`, held by `holds` copies reading it, its entry mapped for no step
/// before `from` (a parked step's landing's: none before the first step
/// that had not resolved its layer; a seed's: none before the first step
/// not yet begun as it retired; else none known, every step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Whole {
    staged: Staged,
    kept: Kept,
    read: Option<Step>,
    holds: u32,
    from: MapStep,
    /// Borrowed from the `Ready` reserve for a single rejected `tier_copy_dma`
    /// prefill pass (`claim_transient`, never mapped in `tier_map`): counted
    /// in `reserved()` so `refill_tier()` never evicts hot `Host::Kept`
    /// residents, and returned directly to `Host::Ready` once `holds` drops to
    /// zero.
    transient: bool,
}

/// What a host record holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Host {
    /// Nothing any step reads: a landing takes it at once.
    Ready,
    /// Taken for a landing of the expert in flight, mapped for no step
    /// before `from` once landed ([`Whole`]); where a request's demand took
    /// it, the request at `answer` (its landing launch), which the landing
    /// answers with it; the reserve's while it lands where `taking` is a
    /// read ahead's.
    Landing { staged: Staged, answer: Option<Point>, from: MapStep, taking: Taking, transient: bool },
    /// Its expert whole, mapped.
    Kept(Whole),
    /// Its expert whole, mapped, and the outstanding answer of a request:
    /// the device reads it at the request's point or its latest one,
    /// `past`, until it is past there ([`HostRecords::retire`]). No claim
    /// takes it until then; the reserve may unmap it, graced with its
    /// answer.
    Answering(Whole, Point),
    /// Unmapped from step `until` on, the expert it held whole (`whole`)
    /// still named by the steps from `whole.from` before it that may
    /// resolve it until each is past its layer or ended, and read as the
    /// outstanding answer of the request at `answer`, if it was one, until
    /// the device is past there: no park before frees it. It still holds
    /// its expert ([`Host::present`]): no other record lands it meanwhile,
    /// and a request's demand takes it back as it was.
    Graced { whole: Whole, until: Step, answer: Option<Point> },
    /// A prompt group's, for its life.
    Claimed,
    /// A prompt group's seed of `staged`, whose bytes the device's seed
    /// copy writes, until the seed retires ([`HostRecords::seeded`]). It
    /// holds nothing present: the expert stays lacked meanwhile, so a step
    /// that misses it (a cut-in the group's end waits behind among them)
    /// lands it apart, never waiting on the seed.
    Seeding { staged: Staged },
    /// A bank release's write-back of `staged`, whose bytes the transfer
    /// queue copies from the bank, until it ends ([`HostRecords::written_back`]).
    /// Like [`Self::Seeding`], it holds nothing present: the expert stays
    /// lacked meanwhile, so a parked decode step that misses it reads from
    /// the file rather than waiting on the transfer queue (which CUDA may
    /// hold behind the parked step).
    WritingBack { staged: Staged },
    /// Backed by storage whose slab-table repoint was queued on the device
    /// compute queue (`moves::submit`) behind already-submitted steps: held
    /// out of `ready` until `Steps::frontier() >= ready_at` so no earlier step
    /// reads stale `pool.absent`, while staying counted in `present` and
    /// cleanly evictable on a shrink.
    Pending { ready_at: Step },
    /// A hole: the store holds no storage for it, so nothing lands in it
    /// until a growth backs it again ([`HostRecords::grow`]).
    Absent,
}

impl Host {
    /// The expert it keeps, lands or graces: one no other record keeps,
    /// lands or graces.
    fn present(self) -> Option<Staged> {
        match self {
            Self::Landing { staged, .. } | Self::Kept(Whole { staged, .. }) | Self::Answering(Whole { staged, .. }, _) | Self::Graced { whole: Whole { staged, .. }, .. } => Some(staged),
            _ => None,
        }
    }

    /// What it keeps whole, kept or answering.
    fn whole(self) -> Option<Whole> {
        match self {
            Self::Kept(whole) | Self::Answering(whole, _) => Some(whole),
            _ => None,
        }
    }

    /// It, keeping `whole` instead, kept or answering as it is.
    fn with(self, whole: Whole) -> Self {
        match self {
            Self::Kept(_) => Self::Kept(whole),
            Self::Answering(_, past) => Self::Answering(whole, past),
            other => panic!("a host record holding {other:?} keeps nothing whole"),
        }
    }
}

/// A kept record's place in the taking order at `rank`: what it keeps, its
/// expert's rank beside its landing's `read`, and the expert (where `rank`
/// ties, never by where it lies).
fn taking<K: Ord + Copy>(kept: Kept, staged: Staged, read: Option<Step>, rank: &impl Rank<K>) -> (Kept, K, Staged) {
    (kept.taken(), rank(staged, read), staged)
}

/// Maximum number of evicted `(layer, expert)` entries buffered between
/// `Prefetch::prune_evicted_prefetches` drains before falling back to a full
/// scan.
const MAX_EVICTED_LOG: usize = 4096;

#[cfg(test)]
thread_local! {
    static HOST_DISPLACED_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct HostRecords {
    /// What each record holds, changed only by [`Self::set`].
    records: Vec<Host>,
    /// Per-record position in whichever of `pending`, `graced`, or `answering`
    /// currently lists it (`u32::MAX` when in none). Because `Host` is an enum,
    /// those three states are mutually exclusive by construction, so one dense
    /// array gives `O(1)` push and swap-remove for all three.
    list_pos: Vec<u32>,
    /// The indexes of `records`, each kept by [`Self::set`] alone: the
    /// ready records, in order (a landing takes the lowest past the lent
    /// ones, [`Self::take_lacked`]), the graced ones, the banked ones
    /// ([`Self::surrender`]), the record keeping
    /// each expert, the record each landing in flight takes, the
    /// outstanding answers, the experts of the group's layers no record
    /// keeps or lands, per layer the experts held alone and the experts
    /// kept, answering, landing or seeding, and the records claimed.
    ready: BTreeSet<u32>,
    /// Count of `ready` records with index `>= self.lent` (`O(1)` `ready_count`).
    ready_past_lent: usize,
    pending: Vec<u32>,
    graced: Vec<u32>,
    /// Count of `graced` records with index `>= self.lent` (`O(1)` `reserved_for`).
    graced_past_lent: usize,
    /// `O(1)` lookup of graced record by expert (`Self::graced_record`).
    graced_by_staged: HashMap<Staged, u32>,
    banked: BTreeSet<u32>,
    /// Monotonic counter bumped whenever any record enters `self.banked`,
    /// invalidating cached `Kept::Alone` displaced victims.
    banked_gen: u64,
    copied: BTreeSet<u32>,
    answering: Vec<u32>,
    kept: HashMap<Staged, u32>,
    landing: HashMap<Staged, u32>,
    writing_back: HashMap<Staged, u32>,
    ahead: usize,
    /// Count of active transient prefill slots (`Landing`/`Kept`/`Answering`
    /// with `transient == true`) and subset with `record >= self.lent`,
    /// maintained exclusively by [`Self::set`] so `reserved()` stays invariant
    /// while rejected prefill reads borrow `Ready` slots.
    transient_count: usize,
    transient_past_lent: usize,
    lacking: BTreeSet<Staged>,
    /// Experts that left the tier (`old.present() -> lacking`) since the last
    /// [`Self::take_evicted`] drain (`None` if overflowed past [`MAX_EVICTED_LOG`]).
    evicted_log: Option<Vec<Staged>>,
    /// How many experts the group's layers have: what its records past the
    /// lent ones must hold for it to cover them ([`Self::covers`]).
    experts: usize,
    alone: Vec<usize>,
    holding: Vec<usize>,
    claimed: usize,
    /// The records the store holds storage for: every one but the holes.
    present: u32,
    /// First record index a prompt group's seeds may address (`<= lent`):
    /// equals `lent` when there is no bulk-prefill conveyor extension, or
    /// `base_lent` (`scratch + base_conveyor`) when `[seeded_from, lent)` is
    /// a phase-aware bulk conveyor extension released before seeding.
    seeded_from: u32,
    /// How the steps resolving the records' map see an unmapping.
    resolution: Resolution,
    /// The device is past every point before this ([`Self::passed`]), none
    /// before the first retirement: an answer of a request before it is
    /// consumed, so no record is its outstanding answer.
    progress: Option<Point>,
    /// The lease's extent: the bottom records a prompt group's lease takes
    /// (none but of its lender, `planning::Lender`), which no other claim
    /// takes.
    lent: u32,
    /// The records the reserve keeps holding no expert mapped
    /// (`ExpertBankPlan::tier_reserve`, [`Self::short_of`]), which decode
    /// keeps no expert in ([`Self::capacity`]): the one place the load's
    /// reserve is held.
    reserve: usize,
    /// The ready records set aside for decode steps cut in during a prompt
    /// pass ([`Self::set_pool`]): every other landing leaves them ready.
    pool: usize,
    /// Each layer's landing map, of the group's own layers, whose one
    /// writer these records are; none without a device.
    maps: Vec<Option<LandingMap>>,
    /// Bumped as any layer's count of experts kept alone or writing back
    /// changes ([`Self::holdings`]).
    holdings: u64,
    /// A demand's victims, first in taking order as last prepared
    /// ([`Self::prepare_demand`]), each with the expert it kept then: a
    /// claim takes the first that still keeps it, unheld and not read
    /// ([`Self::claim_prepared`]), so no claim scans the records while a
    /// step waits.
    victims: VecDeque<(u32, Staged)>,
    /// The step the victims were prepared at: the ranking's order until the
    /// step advances, victims run below what a request needs, or the tier
    /// resizes ([`Self::unprepare`]).
    prepared: Option<Step>,
    /// Step-cached coldest refill victims so `Residency::refill_tier` and
    /// `displaced_for_mut` do not rescan all ~16k host records on every landing.
    refill_cache: VecDeque<(u32, Staged)>,
    refill_cache_key: Option<(Option<Step>, bool, u64)>,
    /// True when the last scan at `refill_cache_key` found zero eligible kept
    /// victims, preventing repeated full scans on subsequent claims until a
    /// record becomes kept or unheld.
    refill_cache_exhausted: bool,
    /// The read path's mirror of where every expert is, whose words of the
    /// group's layers these records alone clear.
    inbound: Arc<InboundTable>,
    /// Last visit layer in execution order for each physical stack (`0..maps.len()`).
    last_visits: Vec<usize>,
    /// Per-layer live `POLICY_WHOLE` flags (`Telemetry::whole_flags`), bound on
    /// `Placer::Bank` (the one store): while a layer's flag is set, its kept
    /// home records are never chosen as eviction/refill/demand/seed victims
    /// mid-flight because active steps read them at `home + expert` without
    /// consulting the map.
    protected_layers: Arc<[AtomicBool]>,
    /// Optional per-stack home slot bases (populated on `Placer::Bank` so
    /// landings prefer `home(stack) + expert` when ready; empty on `HostTier`).
    homes: Vec<u32>,
    /// `(layer, expert_count)` pairs for this group's member layers so
    /// [`Self::restrict_owned_experts`] can recompute owned counts and
    /// `lacking` idempotently even after records are kept or landing.
    members: Vec<(usize, usize)>,
    /// Unowned `(layer, expert)` pairs excluded on `P >= 2` static EP ranks
    /// (empty when unsharded so [`Self::owns`] is a fast predicted branch).
    unowned: HashSet<Staged>,
}

impl HostRecords {
    /// `records` records, every one ready, of a group whose layers are
    /// `members`, each (layer, its experts, its landing map), every expert
    /// lacked, of a bank of `layers` streamed layers, whose map steps
    /// resolve by `resolution`, lending its bottom `lent` and keeping a
    /// reserve of `reserve`, mirrored in `inbound`.
    pub fn new(
        records: u32,
        layers: usize,
        members: Vec<(usize, usize, Option<LandingMap>)>,
        resolution: Resolution,
        (lent, reserve): (u32, usize),
        inbound: Arc<InboundTable>,
    ) -> Self {
        let member_counts: Vec<(usize, usize)> = members.iter().map(|&(layer, experts, _)| (layer, experts)).collect();
        let lacking = members.iter().flat_map(|&(layer, experts, _)| (0..experts).map(move |expert| (layer, expert))).collect();
        let experts = members.iter().map(|&(_, experts, _)| experts).sum();
        let mut maps = vec![None; layers];
        for (layer, _, map) in members {
            maps[layer] = map;
        }
        let mut host = Self {
            records: Vec::new(),
            list_pos: Vec::new(),
            ready: BTreeSet::new(),
            ready_past_lent: 0,
            pending: Vec::new(),
            graced: Vec::new(),
            graced_past_lent: 0,
            graced_by_staged: HashMap::new(),
            banked: BTreeSet::new(),
            banked_gen: 0,
            copied: BTreeSet::new(),
            answering: Vec::new(),
            kept: HashMap::new(),
            landing: HashMap::new(),
            writing_back: HashMap::new(),
            ahead: 0,
            transient_count: 0,
            transient_past_lent: 0,
            lacking,
            evicted_log: Some(Vec::new()),
            experts,
            alone: vec![0; layers],
            holding: vec![0; layers],
            claimed: 0,
            present: 0,
            seeded_from: lent,
            pool: 0,
            resolution,
            progress: None,
            lent,
            reserve,
            maps,
            holdings: 0,
            victims: VecDeque::new(),
            prepared: None,
            refill_cache: VecDeque::new(),
            refill_cache_key: None,
            refill_cache_exhausted: false,
            inbound,
            last_visits: (0..layers).collect(),
            protected_layers: Arc::from([]),
            homes: Vec::new(),
            members: member_counts,
            unowned: HashSet::new(),
        };
        assert!(lent <= records, "a tier lends {lent} of its {records} records");
        host.grow(0..records, 0);
        host
    }

    /// Set the last visit layer in execution order for each physical stack.
    pub fn with_last_visits(mut self, last_visits: Vec<usize>) -> Self {
        assert_eq!(last_visits.len(), self.maps.len(), "each physical stack has its last visit");
        self.last_visits = last_visits;
        self
    }

    /// Bind the live per-layer `POLICY_WHOLE` flags (`Telemetry::whole_flags`)
    /// so records belonging to a published whole layer are never evicted
    /// mid-flight on the one store (`Placer::Bank`).
    pub fn bind_protected_layers(&mut self, protected: Arc<[AtomicBool]>) {
        self.protected_layers = protected;
    }

    /// Whether `record` holds a kept expert of a layer whose live
    /// `POLICY_WHOLE` flag is currently set.
    fn layer_protected(&self, record: u32) -> bool {
        self.records[record as usize].whole().is_some_and(|whole| {
            self.protected_layers
                .get(self.last_visits[whole.staged.0])
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        })
    }

    /// Whether `staged` is owned by this rank's host tier (always `true` when
    /// unsharded).
    #[inline]
    pub fn owns(&self, staged: Staged) -> bool {
        self.unowned.is_empty() || !self.unowned.contains(&staged)
    }

    /// Whether every owned expert in `0..experts` of `layer` is currently kept whole.
    pub fn layer_complete(&self, layer: usize, experts: usize) -> bool {
        (0..experts).all(|expert| !self.owns((layer, expert)) || self.kept.contains_key(&(layer, expert)))
    }

    #[inline]
    fn list_push(list: &mut Vec<u32>, list_pos: &mut [u32], record: u32) {
        let idx = list.len() as u32;
        list.push(record);
        list_pos[record as usize] = idx;
    }

    #[inline]
    fn list_remove(list: &mut Vec<u32>, list_pos: &mut [u32], record: u32) {
        let pos = list_pos[record as usize] as usize;
        debug_assert!(pos < list.len() && list[pos] == record, "record {record} not at list_pos {pos}");
        list.swap_remove(pos);
        list_pos[record as usize] = u32::MAX;
        if pos < list.len() {
            let moved = list[pos];
            list_pos[moved as usize] = pos as u32;
        }
    }

    /// Record `record` holds `content` from now: the one change of a
    /// record, which keeps every index by construction. An expert entering
    /// a record leaves the lacked ones, which it must be one of.
    fn set(&mut self, record: u32, content: Host) {
        let old = std::mem::replace(&mut self.records[record as usize], content);
        // A copy held or let go, a read ranked: no index moves.
        if let (Host::Kept(was), Host::Kept(is)) | (Host::Answering(was, _), Host::Answering(is, _)) = (old, content) {
            if (was.staged, was.kept, was.transient) == (is.staged, is.kept, is.transient) {
                if was.holds > 0 && is.holds == 0 {
                    self.refill_cache_exhausted = false;
                }
                return;
            }
        }
        let is_transient = |h: Host| {
            matches!(
                h,
                Host::Landing { transient: true, .. }
                    | Host::Kept(Whole { transient: true, .. })
                    | Host::Answering(Whole { transient: true, .. }, _)
            )
        };
        if is_transient(old) {
            self.transient_count -= 1;
            if record >= self.lent {
                self.transient_past_lent -= 1;
            }
        }
        if is_transient(content) {
            self.transient_count += 1;
            if record >= self.lent {
                self.transient_past_lent += 1;
            }
        }
        match old {
            Host::Ready => {
                assert!(self.ready.remove(&record), "a ready record is listed ready");
                if record >= self.lent {
                    self.ready_past_lent -= 1;
                }
            }
            Host::Landing { staged, taking, .. } => {
                self.landing.remove(&staged);
                self.ahead -= usize::from(taking == Taking::Ahead);
                self.holding[staged.0] -= 1;
            }
            Host::Kept(Whole { staged, kept, .. }) | Host::Answering(Whole { staged, kept, .. }, _) => {
                self.kept.remove(&staged);
                self.holding[staged.0] -= 1;
                match kept {
                    Kept::Alone => {
                        self.alone[staged.0] -= 1;
                        self.holdings += 1;
                    }
                    Kept::Copied(_) => assert!(self.copied.remove(&record), "a copied record is listed copied"),
                    Kept::Banked => assert!(self.banked.remove(&record), "a banked record is listed banked"),
                }
                if matches!(old, Host::Answering(..)) {
                    Self::list_remove(&mut self.answering, &mut self.list_pos, record);
                }
            }
            Host::Graced { whole, .. } => {
                Self::list_remove(&mut self.graced, &mut self.list_pos, record);
                self.graced_by_staged.remove(&whole.staged);
                if record >= self.lent {
                    self.graced_past_lent -= 1;
                }
            }
            Host::Pending { .. } => Self::list_remove(&mut self.pending, &mut self.list_pos, record),
            Host::Claimed => self.claimed -= 1,
            Host::Seeding { staged } => self.holding[staged.0] -= 1,
            Host::WritingBack { staged } => {
                self.writing_back.remove(&staged);
                self.holding[staged.0] -= 1;
                self.holdings += 1;
            }
            Host::Absent => self.present += 1,
        }
        match content {
            Host::Ready => {
                assert!(self.ready.insert(record), "record {record} is listed ready once");
                if record >= self.lent {
                    self.ready_past_lent += 1;
                }
            }
            Host::Landing { staged, taking, .. } => {
                assert!(self.landing.insert(staged, record).is_none(), "{staged:?} lands twice");
                self.ahead += usize::from(taking == Taking::Ahead);
                self.holding[staged.0] += 1;
            }
            Host::Kept(Whole { staged, kept, .. }) | Host::Answering(Whole { staged, kept, .. }, _) => {
                assert!(self.kept.insert(staged, record).is_none(), "{staged:?} kept twice");
                self.holding[staged.0] += 1;
                self.refill_cache_exhausted = false;
                match kept {
                    Kept::Alone => {
                        self.alone[staged.0] += 1;
                        self.holdings += 1;
                    }
                    Kept::Copied(_) => assert!(self.copied.insert(record), "record {record} is listed copied once"),
                    Kept::Banked => {
                        assert!(self.banked.insert(record), "record {record} is listed banked once");
                        self.banked_gen = self.banked_gen.wrapping_add(1);
                    }
                }
                if matches!(content, Host::Answering(..)) {
                    Self::list_push(&mut self.answering, &mut self.list_pos, record);
                }
            }
            Host::Graced { whole, .. } => {
                Self::list_push(&mut self.graced, &mut self.list_pos, record);
                self.graced_by_staged.insert(whole.staged, record);
                if record >= self.lent {
                    self.graced_past_lent += 1;
                }
            }
            Host::Pending { .. } => Self::list_push(&mut self.pending, &mut self.list_pos, record),
            Host::Claimed => self.claimed += 1,
            Host::Seeding { staged } => self.holding[staged.0] += 1,
            Host::WritingBack { staged } => {
                assert!(self.writing_back.insert(staged, record).is_none(), "{staged:?} writes back twice");
                self.holding[staged.0] += 1;
                self.holdings += 1;
            }
            Host::Absent => self.present -= 1,
        }
        match (old.present(), content.present()) {
            (left, entered) if left == entered => {}
            (left, entered) => {
                if let Some(left) = left {
                    if self.owns(left) {
                        self.lacking.insert(left);
                    }
                    self.inbound.release(left);
                    if let Some(log) = &mut self.evicted_log {
                        if log.len() < MAX_EVICTED_LOG {
                            log.push(left);
                        } else {
                            self.evicted_log = None;
                        }
                    }
                }
                // Whoever started its read claimed its word first.
                if let Some(entered) = entered {
                    if self.owns(entered) {
                        assert!(self.lacking.remove(&entered), "{entered:?} is a lacked expert of the group's layers");
                    }
                    assert!(self.inbound.claimed(entered), "{entered:?} enters a record unclaimed");
                }
            }
        }
    }

    /// Drain experts evicted from this host tier since the last drain (`None`
    /// if the bounded log overflowed and the caller must rescan).
    pub fn take_evicted(&mut self) -> Option<Vec<Staged>> {
        match &mut self.evicted_log {
            Some(log) => Some(std::mem::take(log)),
            None => {
                self.evicted_log = Some(Vec::new());
                None
            }
        }
    }

    /// Discard buffered eviction entries without allocating.
    pub fn clear_evicted(&mut self) {
        match &mut self.evicted_log {
            Some(log) => log.clear(),
            None => self.evicted_log = Some(Vec::new()),
        }
    }

    /// Map `staged`'s entry to `record`, or unmap it (none), from the first
    /// step not yet begun (`LandingMap::store`).
    fn store(&self, (layer, expert): Staged, record: Option<u32>) {
        if let Some(map) = &self.maps[layer] {
            map.store(expert, record);
        }
    }

    /// Unmap `staged` from its record `record` from step `from` on where
    /// given, else from the first step not yet begun
    /// (`LandingMap::unmap_from`).
    fn unmap_from(&self, (layer, expert): Staged, record: u32, from: Option<UnmapStep>) {
        if let Some(map) = &self.maps[layer] {
            map.unmap_from(expert, record, from);
        }
    }

    #[cfg(test)]
    pub(crate) fn unmap_from_for_test(&mut self, staged: Staged, record: u32, from: Step) {
        let kept = self.unkeep(record);
        assert_eq!(kept, staged);
        self.unmap_from(staged, record, Some(UnmapStep::at(from)));
        self.set(record, Host::Ready);
    }

    /// Unmap `staged` from its record `record` at `park`, from the first
    /// step yet to resolve its stack's last visit ([`Self::unmap_from`]).
    fn unmap_parked(&self, staged: Staged, record: u32, park: &Park) {
        self.unmap_from(staged, record, Some(park.unresolved(self.last_visits[staged.0]).into()));
    }

    /// The grant of mapping `staged` to `record` once landed, from step
    /// `from` on where given.
    fn grant(&self, staged: Staged, record: u32, from: GrantFrom) -> Grant {
        Grant {
            map: self.maps[staged.0].clone(),
            staged,
            last_visit: self.last_visits[staged.0],
            record,
            from,
            mapped: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The records the store holds storage for: every one but the holes.
    pub fn records(&self) -> u32 {
        self.present
    }

    /// The lent records the prompt group's lease holds claimed now.
    pub fn claimed(&self) -> usize {
        self.claimed
    }

    /// The records the reserve keeps holding no expert mapped.
    pub fn reserve(&self) -> usize {
        self.reserve
    }

    /// Decode's capacity: the records the store backs, less the lease a
    /// prompt group holds claimed ([`Self::lease`]) and the reserve, which
    /// hold no decode expert. The one count of the records decode keeps
    /// experts in, which the ranking's pool of the group, the load's
    /// published capacity and its telemetry all read: it changes only as
    /// the store grows or shrinks and as the lease is granted and returned,
    /// never as a step reads.
    pub fn capacity(&self) -> usize {
        (self.present as usize).saturating_sub(self.claimed + self.reserve)
    }

    /// Whether `record` is currently backed by storage (not `Host::Absent`).
    pub fn is_backed(&self, record: u32) -> bool {
        self.records
            .get(record as usize)
            .is_some_and(|state| !matches!(state, Host::Absent))
    }

    /// The indices of the records the store holds storage for: every one
    /// but the holes.
    #[cfg(test)]
    pub fn backed(&self) -> impl Iterator<Item = u32> + '_ {
        self.records
            .iter()
            .enumerate()
            .filter(|(_, state)| !matches!(state, Host::Absent))
            .map(|(record, _)| record as u32)
    }

    /// One past its last record, a hole or not: the bound of every index.
    fn extent(&self) -> u32 {
        self.records.len() as u32
    }

    /// Its records ready for a landing.
    #[cfg(test)]
    pub fn ready(&self) -> usize {
        self.ready.len()
    }

    /// Its records unmapped and not yet past every resolution that may name
    /// them.
    #[cfg(test)]
    pub fn graced(&self) -> usize {
        self.graced.len()
    }

    /// The record keeping `staged` whole, if one does.
    pub fn kept_record(&self, staged: Staged) -> Option<u32> {
        self.kept.get(&staged).copied()
    }

    /// The owned experts no record a prompt group cannot borrow keeps whole.
    pub fn unkept(&self) -> impl Iterator<Item = Staged> + '_ {
        let lent = self.records[..self.lent as usize].iter().filter_map(|record| record.present());
        self.lacking
            .iter()
            .chain(self.landing.keys())
            .chain(self.graced_by_staged.keys())
            .copied()
            .chain(lent)
            .filter(|&staged| self.owns(staged))
    }

    /// Whether a record keeps `staged` whole, alone or banked.
    pub fn keeps(&self, staged: Staged) -> bool {
        self.kept.contains_key(&staged)
    }

    /// Whether a landing of `staged` is in flight: a record taken for it,
    /// or a posted read no record has taken yet.
    pub fn lands(&self, staged: Staged) -> bool {
        self.located(staged) == Located::Landing
    }

    /// Whether the prompt group whose last step is `last` reads `staged`
    /// from these records (its tier copy, `Directory::hold_for_pass`): kept
    /// or landing in a record whose entry may be mapped for a step through
    /// `last`, or read by a posted read no record has taken yet. A cut-in's
    /// landing is mapped from its own step on (`Park::unresolved`), past
    /// every step of the group it runs inside, which a copy would hold until
    /// that group is past: the group reads it from the file instead, so the
    /// cut-ins recycle it among themselves.
    pub fn serves(&self, staged: Staged, last: Step) -> bool {
        match (self.kept.get(&staged), self.landing.get(&staged)) {
            (Some(&record), _) => self.records[record as usize].whole().is_some_and(|whole| whole.from.step() <= last),
            (None, Some(&record)) => matches!(self.records[record as usize], Host::Landing { from, .. } if from.step() <= last),
            (None, None) if self.inbound.claimed(staged) => self.graced_record(staged).is_none_or(|record| {
                record >= self.lent && matches!(self.records[record as usize], Host::Graced { whole, .. } if whole.from.step() <= last)
            }),
            (None, None) => self.writes_back(staged),
        }
    }

    /// Where `staged` is: kept, graced, landing (a record taken for its
    /// landing, or its word claimed by a posted read, [`InboundTable`]) or
    /// lacked.
    pub fn located(&self, staged: Staged) -> Located {
        match self.kept.get(&staged) {
            Some(&record) => Located::Kept(record),
            // A graced record holds its word too ([`Host::present`]).
            None if self.inbound.claimed(staged) => self.graced_record(staged).map_or(Located::Landing, Located::Graced),
            None => Located::Lacked,
        }
    }

    /// The graced record that holds `staged`, if one does: at most one
    /// ([`Host::present`]), `O(1)`.
    fn graced_record(&self, staged: Staged) -> Option<u32> {
        self.graced_by_staged.get(&staged).copied()
    }

    /// The posted read of `staged` that no record took ended unlanded, or
    /// was never made: lacked again.
    pub fn unposted(&mut self, staged: Staged) {
        assert!(!self.landing.contains_key(&staged) && !self.kept.contains_key(&staged), "{staged:?} unposted, which a record took");
        self.inbound.release(staged);
    }

    /// Whether the tier holds `staged` alone.
    pub fn holds_alone(&self, staged: Staged) -> bool {
        self.kept.get(&staged).is_some_and(|&record| self.records[record as usize].whole().is_some_and(|whole| whole.kept == Kept::Alone))
    }

    /// Per layer, the experts the tier holds alone.
    pub fn alone(&self) -> &[usize] {
        &self.alone
    }

    /// The records lent to the prompt groups, the bottom ones: the conveyor
    /// and the scratch where the tier is the lender's one store.
    pub fn lent(&self) -> u32 {
        self.lent
    }

    /// The experts `layer` holds: kept, answering, landing or seeding.
    pub fn holding(&self, layer: usize) -> usize {
        self.holding[layer]
    }

    /// The count of changes to what its layers keep alone or write back:
    /// equal counts, equal counts of both.
    pub fn holdings(&self) -> u64 {
        self.holdings
    }

    /// Back `records`, each a hole or past every record: ready from now when
    /// `ready_at == 0`, else `Host::Pending { ready_at }` until
    /// [`Self::drain_pending`] observes `frontier >= ready_at`.
    pub fn grow(&mut self, records: impl IntoIterator<Item = u32>, ready_at: Step) {
        let content = if ready_at == 0 { Host::Ready } else { Host::Pending { ready_at } };
        for record in records {
            if record >= self.extent() {
                // Past every record: holes up to it, which `set` fills.
                let new_len = record as usize + 1;
                self.records.resize(new_len, Host::Absent);
                self.list_pos.resize(new_len, u32::MAX);
            }
            assert_eq!(self.records[record as usize], Host::Absent, "a growth backs record {record}, which the store holds");
            self.set(record, content);
        }
    }

    /// Release any `Host::Pending` records whose device-ordered slab table
    /// repoint is ahead of every remaining running step (`ready_at <= frontier`)
    /// into `Host::Ready`.
    pub fn drain_pending(&mut self, frontier: Step) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        let drained: Vec<u32> = self
            .pending
            .iter()
            .copied()
            .filter(|&record| matches!(self.records[record as usize], Host::Pending { ready_at } if ready_at <= frontier))
            .collect();
        for &record in &drained {
            self.set(record, Host::Ready);
        }
        !drained.is_empty()
    }

    /// Between flights (when zero steps are running on the device), drain any
    /// `Host::Pending` records at or behind `frontier`, settle outstanding
    /// `Host::Answering` records back to `Host::Kept`, and free any
    /// `Host::Graced` records whose grace is unconditionally past so
    /// idle-boundary rehoming sees every backed record as `Ready` or `Kept`.
    pub fn settle_idle(&mut self, frontier: Step) {
        self.drain_pending(frontier);
        for record in self.answering.clone() {
            let Host::Answering(whole, _) = self.records[record as usize] else {
                unreachable!("an answering record is listed answering");
            };
            self.set(record, Host::Kept(whole));
        }
        let _ = self.free(|_, _, _, _, _| true);
    }

    /// Kept record `record`'s place in the taking order at `rank`; none for
    /// a record that keeps nothing, or is an outstanding answer: only a
    /// kept record is ever taken.
    fn place<K: Ord + Copy>(&self, record: u32, rank: &impl Rank<K>) -> Option<(Kept, K, Staged)> {
        match self.records[record as usize] {
            Host::Kept(Whole { staged, kept, read, .. }) => Some(taking(kept, staged, read, rank)),
            _ => None,
        }
    }

    /// The records a prompt group's seed of `layer` may take
    /// ([`Self::seed`]), each with its place in the taking order at `rank`,
    /// least first: the ready records past the lent ones beyond the
    /// reserve and the pool set aside for cut-ins
    /// ([`Self::short_of`]: a seed never takes what the reads ahead and the
    /// cut-ins are kept ready for, so the reserve never refills by unmapping
    /// what outranks a seed) (`None`, in record order: they hold nothing,
    /// so which one a seed takes decides nothing later), then the kept
    /// records past the lent ones that no copy holds, of experts `pinned`
    /// does not name, in taking order: the group's least ranked first,
    /// whatever its layer. An outstanding answer, a graced record, a
    /// landing, a seed and a claimed record are never taken.
    pub fn seed_order<K: Ord + Copy>(&self, rank: impl Rank<K>, pinned: impl Fn(Staged) -> bool) -> Vec<(Option<(Kept, K, Staged)>, u32)> {
        let ext_ready = self.ready.range(self.seeded_from..self.lent).copied().map(|record| (None, record));
        let ready = self.ready_past_lent.min(self.reserved().saturating_sub(self.reserve + self.pool));
        let free = self.ready.range(self.lent..).take(ready).map(|&record| (None, record));
        let mut kept = (self.seeded_from..self.extent())
            .filter(|&record| self.unheld(record) && !self.layer_protected(record))
            .filter_map(|record| Some((self.place(record, &rank)?, record)))
            .filter(|&((.., staged), _)| !pinned(staged))
            .collect::<Vec<_>>();
        kept.sort_unstable();
        ext_ready
            .chain(free)
            .chain(kept.into_iter().map(|(place, record)| (Some(place), record)))
            .collect()
    }

    /// Scratch group `scratch_group`'s seed of lacked `staged` takes record `record`
    /// ([`Self::seed_order`]) until the device's seed copy is retired
    /// ([`Self::seeded`]), seeding it ([`Host::Seeding`]). A kept record
    /// gives up its expert, unmapped from the group's first step:
    /// every step before it runs before the device writes the record (the
    /// device runs a group after every step begun before it, and a group
    /// cut in after the group's first step runs after its unmapping), and
    /// none of the group's steps reads it (a seed takes no record of an
    /// expert its layer's merge set routes, and a later layer's hit it
    /// takes is read instead, `Scratch::demote`). The expert it evicts, if
    /// it held one.
    pub fn seed(&mut self, staged: Staged, record: u32, scratch_group: ScratchGroup) -> Option<Staged> {
        assert_eq!(self.located(staged), Located::Lacked, "a seed of {staged:?}, which the records keep or land");
        assert!(record >= self.seeded_from, "a seed of {staged:?} takes permanently lent record {record}");
        let evicted = match self.records[record as usize] {
            Host::Ready => None,
            Host::Kept(_) => {
                let evicted = self.unkeep(record);
                self.unmap_from(evicted, record, Some(scratch_group.into()));
                self.set(record, Host::Ready);
                Some(evicted)
            }
            other => panic!("a seed of {staged:?} takes record {record}, which holds {other:?}"),
        };
        self.set(record, Host::Seeding { staged });
        evicted
    }

    /// The seed of `staged` into `record` ([`Self::seed`]) retired: where
    /// `committed` (its step ended whole with the device's commit) and the
    /// expert is still lacked, and no posted read claimed it, kept, ranked
    /// beside `read`, the step that seeded it, and mapped from `at`'s first
    /// step not yet begun, under the lock every step begins under; else
    /// (uncommitted, or landed apart meanwhile) the record is ready again.
    /// Whether it keeps the seed.
    pub fn seeded(&mut self, record: u32, staged: Staged, read: Step, committed: bool, at: &Unbegun) -> bool {
        assert_eq!(self.records[record as usize], Host::Seeding { staged }, "the seed of {staged:?} retires from the record it took");
        let keeps = committed && self.owns(staged) && self.located(staged) == Located::Lacked && self.inbound.claim(staged);
        if !keeps {
            self.set(record, Host::Ready);
            return false;
        }
        self.set(record, Host::Kept(Whole { staged, kept: Kept::Alone, read: Some(read), holds: 0, from: at.into(), transient: false }));
        if let Some(map) = &self.maps[staged.0] {
            map.store_unbegun(staged.1, Some(record), Some(at));
        }
        true
    }

    /// Whether no copy holds record `record`.
    fn unheld(&self, record: u32) -> bool {
        self.records[record as usize].whole().is_none_or(|whole| whole.holds == 0)
    }

    /// Kept record `record` gives up its expert, whose map entry its caller
    /// changes: the expert. Never an outstanding answer, which the device
    /// still reads, nor one a copy holds.
    fn unkeep(&self, record: u32) -> Staged {
        match self.records[record as usize] {
            Host::Kept(Whole { staged, holds: 0, .. }) => staged,
            other => panic!("host record {record} gives up its expert from {other:?}"),
        }
    }

    /// The kept records `admits`, first in taking order at `rank`, the
    /// outstanding answers among them where `answers`, up to `limit` records
    /// where given.
    fn taking_order<K: Ord + Copy>(&self, rank: &impl Rank<K>, answers: bool, limit: Option<usize>, admits: impl Fn(u32) -> bool) -> Vec<u32> {
        if limit == Some(0) {
            return Vec::new();
        }
        let place = |record: u32| match self.records[record as usize] {
            Host::Answering(Whole { staged, kept, read, .. }, _) if answers => Some(taking(kept, staged, read, rank)),
            _ => self.place(record, rank),
        };
        let candidates = (0..self.extent())
            .filter(|&record| admits(record))
            .filter_map(|record| Some((place(record)?, record)));
        if limit == Some(1) {
            return candidates.min().into_iter().map(|(_, record)| record).collect();
        }
        let mut order = candidates.collect::<Vec<_>>();
        if let Some(take) = limit.filter(|&take| take < order.len()) {
            order.select_nth_unstable(take);
            order.truncate(take);
        }
        order.sort_unstable();
        order.into_iter().map(|(_, record)| record).collect()
    }

    /// Hold the kept record keeping `staged` whole for a copy reading it (a
    /// pull's or a promotion's): the record, none where no record keeps it.
    /// Until every copy holding it ends ([`Self::unhold`]) it keeps what it
    /// keeps, mapped, ranks as it does, and the reserve never unmaps it.
    pub fn hold(&mut self, staged: Staged) -> Option<u32> {
        let &record = self.kept.get(&staged)?;
        let content = self.records[record as usize];
        let whole = content.whole().expect("a record keeping an expert keeps it whole");
        self.set(record, content.with(Whole { holds: whole.holds + 1, ..whole }));
        Some(record)
    }

    /// Hold the record keeping `staged` whole for a copy reading it, reviving a
    /// non-lent [`Host::Graced`] record back into `Kept` / `Answering` (mapped
    /// from its `whole.from`, like [`Self::answer`]) rather than forcing a
    /// redundant NVMe read that [`Self::claim`] would answer `Claim::Kept`.
    pub fn hold_or_revive(&mut self, staged: Staged) -> Option<u32> {
        if let Some(record) = self.hold(staged) {
            return Some(record);
        }
        let record = self.graced_record(staged)?;
        if record < self.lent {
            return None;
        }
        let (whole, answer) = self.regain(record);
        let held = Whole { holds: whole.holds + 1, ..whole };
        self.set(record, self.answering(held, answer));
        Some(record)
    }

    fn regain(&self, record: u32) -> (Whole, Option<Point>) {
        let Host::Graced { whole, answer, .. } = self.records[record as usize] else {
            unreachable!("a graced record is listed graced");
        };
        if let Some(map) = &self.maps[whole.staged.0] {
            map.map_from(whole.staged.1, record, whole.from);
        }
        (whole, answer)
    }

    /// A copy that held `record` ended: once no copy holds it, a transient
    /// prefill record (`whole.transient`, never mapped in `tier_map`) recycles
    /// immediately to `Host::Ready` without evicting any resident; otherwise
    /// the reserve may unmap it again.
    pub fn unhold(&mut self, record: u32) {
        let content = self.records[record as usize];
        let whole = content.whole().unwrap_or_else(|| panic!("host record {record} released, which keeps nothing"));
        let holds = whole.holds.checked_sub(1).expect("a host record released that no copy holds");
        if holds == 0 && whole.transient && matches!(content, Host::Kept(_)) {
            self.set(record, Host::Ready);
        } else {
            self.set(record, content.with(Whole { holds, ..whole }));
        }
    }

    /// Return any unheld transient prefill records (`Host::Kept` with
    /// `transient == true` and `holds == 0`) directly to `Host::Ready` when a
    /// prompt group ends (e.g. from a cancelled pass that never called `hold`).
    pub fn release_idle_transient(&mut self) {
        if self.transient_count == 0 {
            return;
        }
        let idle: Vec<u32> = (0..self.extent())
            .filter(|&record| {
                matches!(
                    self.records[record as usize],
                    Host::Kept(Whole { transient: true, holds: 0, .. })
                )
            })
            .collect();
        for record in idle {
            self.set(record, Host::Ready);
        }
    }

    /// Kept or graced record `record` is the answer of the request at
    /// `past` (its landing launch), published now: an outstanding answer until
    /// the device is past there ([`Self::retire`]), the latest of its
    /// requests'. A graced one is taken back as it was: its entry mapped
    /// again from its `from`, so every step that named it still does and
    /// those after it resolve it too, and no landing reads it anew.
    pub fn answer(&mut self, record: u32, past: Point) {
        let content = self.records[record as usize];
        let (whole, past) = match content {
            Host::Kept(whole) => (whole, past),
            Host::Answering(whole, answering) => (whole, answering.max(past)),
            Host::Graced { .. } => {
                let (whole, answer) = self.regain(record);
                (whole, answer.map_or(past, |answer| answer.max(past)))
            }
            other => panic!("host record {record} answers a request, holding {other:?}"),
        };
        self.set(record, self.answering(whole, Some(past)));
    }

    /// Record content `whole`, the answer of the request at `past` if it
    /// is one: its outstanding answer while the device may still read it,
    /// else kept. The one place a record becomes an outstanding answer, so
    /// none is one of a request the device is known past, whichever is
    /// learned first: the device passing it ([`Self::passed`]) or its
    /// landing ending ([`Self::landed`]). A step whose wait expired ends
    /// past its request while the request's landing is in flight; on an
    /// idle load that landing's end is the last event, so it must not
    /// leave its record in flight, where a shrink would wait on it.
    fn answering(&self, whole: Whole, past: Option<Point>) -> Host {
        match past.filter(|&past| self.progress.is_none_or(|progress| past >= progress)) {
            Some(past) => Host::Answering(whole, past),
            None => Host::Kept(whole),
        }
    }

    /// The group's experts no record keeps and no landing is taken for:
    /// the most a demand could still land at once.
    pub fn lacked(&self) -> usize {
        self.lacking.len()
    }

    /// Restrict this tier's tracked expert set to static EP-owned ranges on
    /// `P >= 2` ranks (or restore all experts when `owns` accepts every pair)
    /// so `lacking`, `experts`, `covers()`, and background cover never track
    /// or read unowned experts. Safe to call after whole-bank `keep_homes()`
    /// or once background cover landings have already started: idle unheld
    /// unprotected unowned records are released immediately, in-flight
    /// landings drain cleanly on completion, and `lacking`/`experts`/`covers()`
    /// stay exact.
    pub fn restrict_owned_experts(&mut self, owns: impl Fn(usize, usize) -> bool) {
        self.unowned.clear();
        let mut total = 0usize;
        for &(layer, count) in &self.members {
            total += count;
            for expert in 0..count {
                let staged = (layer, expert);
                if !owns(layer, expert) {
                    self.unowned.insert(staged);
                }
            }
        }
        self.experts = total - self.unowned.len();

        let unowned_idle: Vec<(u32, Staged)> = (0..self.extent())
            .filter_map(|record| match self.records[record as usize] {
                Host::Kept(Whole { staged, holds: 0, .. })
                    if !self.owns(staged) && !self.layer_protected(record) =>
                {
                    Some((record, staged))
                }
                _ => None,
            })
            .collect();
        for (record, staged) in unowned_idle {
            self.store(staged, None);
            self.set(record, Host::Ready);
        }

        self.lacking.clear();
        for &(layer, count) in &self.members {
            for expert in 0..count {
                let staged = (layer, expert);
                if self.owns(staged)
                    && !self.kept.contains_key(&staged)
                    && !self.landing.contains_key(&staged)
                    && !self.graced_by_staged.contains_key(&staged)
                {
                    self.lacking.insert(staged);
                }
            }
        }
    }

    /// Whether the records past the lent ones are as many as the group's
    /// experts: the tier can hold every one, so there is no choice of which
    /// to keep.
    pub fn covers(&self) -> bool {
        self.records() as usize - self.lent as usize >= self.experts
    }

    /// Total owned experts tracked by this group's host tier.
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Cut-in pool records kept ready below the reserve.
    pub fn pool(&self) -> usize {
        self.pool
    }

    /// Whether a disjoint (`!covers()`) background cover landing can be
    /// admitted right now without ever causing `refill_tier` to evict a
    /// `Kept::Alone` resident: either a free ready slot exists above
    /// `reserve + pool`, or a ready slot exists past `pool` and strictly more
    /// unheld unprotected `Kept::Banked` duplicates remain than the reserve
    /// refill deficit already owed.
    pub fn can_accept_disjoint_cover(&self) -> bool {
        if self.takes_for(self.reserve, Taking::Ahead) {
            return true;
        }
        if !self.beyond(self.ready_count(Taking::Ahead), self.pool) {
            return false;
        }
        let deficit = (self.reserve + self.pool).saturating_sub(self.reserved_for(Taking::Ahead));
        let mut unheld_banked = 0usize;
        for &record in &self.banked {
            if self.unheld_whole(record) && !self.layer_protected(record) {
                unheld_banked += 1;
                if unheld_banked > deficit {
                    return true;
                }
            }
        }
        false
    }

    pub fn writes_back(&self, staged: Staged) -> bool {
        self.writing_back.contains_key(&staged)
    }

    pub fn writing_back(&self) -> impl Iterator<Item = Staged> + '_ {
        self.writing_back.keys().copied()
    }

    /// The experts the tier lacks, but those writing back, that `skip` does
    /// not pass over, in layer and expert order.
    pub fn lacking_unskipped<'a>(&'a self, skip: impl Fn(Staged) -> bool + 'a) -> impl Iterator<Item = Staged> + 'a {
        self.lacking.iter().copied().filter(move |&staged| !self.writes_back(staged) && !skip(staged))
    }

    /// Up to `count` of the experts [`Self::lacking_unskipped`] names,
    /// ordered round-robin across layers so partial-tier and overflow idle
    /// warming distributes coverage evenly across all layers rather than
    /// saturating early layers while leaving later layers cold.
    pub fn lacking_round_robin(&self, count: usize, skip: impl Fn(Staged) -> bool) -> Vec<Staged> {
        if count == 0 || self.lacking.is_empty() {
            return Vec::new();
        }
        let mut by_layer: Vec<std::collections::btree_set::Range<'_, Staged>> = (0..self.maps.len())
            .map(|layer| self.lacking.range((layer, 0)..=(layer, usize::MAX)))
            .collect();
        let mut out = Vec::with_capacity(count.min(self.lacking.len()));
        while out.len() < count {
            let mut progressed = false;
            for iter in &mut by_layer {
                for &staged in iter.by_ref() {
                    if !self.writes_back(staged) && !skip(staged) {
                        out.push(staged);
                        progressed = true;
                        break;
                    }
                }
                if out.len() >= count {
                    break;
                }
            }
            if !progressed {
                break;
            }
        }
        out
    }

    /// Whether every expert of the group is kept, mapped for every step
    /// from now: none lacked, landing, or graced (unmapped from a step on,
    /// though its record holds it). No miss of it reads the file until a
    /// record gives one up.
    pub fn complete(&self) -> bool {
        self.lacking.is_empty() && self.landing.is_empty() && self.graced.is_empty()
    }

    /// Whether every expert of the group is kept where no flight takes it,
    /// so no route mid-flight finds one absent: complete, with no expert
    /// kept in a lent record, which a prompt group's claim unmaps mid-flight
    /// ([`Self::claim_record`]).
    pub fn settled(&self) -> bool {
        self.complete() && self.records[..self.lent as usize].iter().all(|record| record.present().is_none())
    }

    /// Claim a landing of `staged`: where a record keeps it or a landing of
    /// it is in flight, that; else, the tier lacking it, a ready record
    /// taken for this landing where `admit`'s victim test admits it
    /// ([`admitted`] on [`Self::displaced`] with the claimant's `keep`):
    /// one past the reserve's records at least `keep` (none for a read
    /// ahead), the pool beside them ([`Self::takes`]), or the experts still
    /// lacked after it where those are fewer (a landing beyond them could
    /// never be demanded), is free; else one whose landing leaves the
    /// reserve short, so the refill unmaps the kept record its taking order
    /// takes first at `admit`'s rank, where `admit` admits that victim;
    /// else short. The record is taken as `taking` says. Every landing of
    /// an expert, whoever lands it, claims it here, so no two land it at
    /// once, and no place test differs from its claim.
    pub fn claim(&mut self, staged: Staged, keep: usize, taking: Taking, admit: impl Admit) -> Claim {
        match self.located(staged) {
            // Whole in its record already: nothing to land.
            Located::Kept(record) | Located::Graced(record) => Claim::Kept(record),
            Located::Landing => Claim::Landing,
            Located::Lacked if admitted(self.displaced_for_mut(|staged, read| admit.rank(staged, read), keep, taking), |kept, key| admit.admits(kept, key)) => {
                match self.inbound.claim(staged) {
                    true => Claim::Taken(self.take_lacked(staged, None, taking)),
                    // A posted read claimed it since it was located.
                    false => Claim::Landing,
                }
            }
            Located::Lacked => Claim::Short,
        }
    }

    /// Unconditional landing claim (e.g. a covering tier): takes a ready
    /// record beyond `self.pool` directly in `O(1)` without scanning victims
    /// or overwriting `self.refill_cache`.
    pub fn claim_unconditional(&mut self, staged: Staged, taking: Taking) -> Claim {
        match self.located(staged) {
            Located::Kept(record) | Located::Graced(record) => Claim::Kept(record),
            Located::Landing => Claim::Landing,
            Located::Lacked if self.beyond(self.ready_count(taking), self.pool) => {
                match self.inbound.claim(staged) {
                    true => Claim::Taken(self.take_lacked(staged, None, taking)),
                    false => Claim::Landing,
                }
            }
            Located::Lacked => Claim::Short,
        }
    }

    /// Transient `O(1)` landing claim for a cold `tier_copy_dma` prefill read
    /// rejected by `claim_conveyed`: borrows a `Host::Ready` slot beyond
    /// `self.pool` with `map: None` (never mapped in `tier_map`) and
    /// `transient: true` (counted in `reserved()`, so `refill_tier()` evicts
    /// zero hot `Host::Kept` residents, and recycled directly to `Host::Ready`
    /// when `unhold` drops `holds` to zero).
    pub fn claim_transient(&mut self, staged: Staged, taking: Taking) -> Claim {
        assert_ne!(taking, Taking::Ahead, "transient claims use Taking::Out, never Taking::Ahead");
        match self.located(staged) {
            Located::Kept(record) | Located::Graced(record) => Claim::Kept(record),
            Located::Landing => Claim::Landing,
            Located::Lacked if self.beyond(self.ready_count(taking), self.pool) => {
                match self.inbound.claim(staged) {
                    true => Claim::Taken(self.take_lacked_inner(staged, None, taking, true)),
                    false => Claim::Landing,
                }
            }
            Located::Lacked => Claim::Short,
        }
    }

    /// Claim a ready record for a bank release's write-back of `staged`
    /// ([`Host::WritingBack`]), admitted by `admit` with `keep`: like
    /// [`Self::seed`], it leaves `staged` lacked and unclaimed in
    /// [`Self::inbound`] so no parked decode step ever waits on the transfer
    /// queue. None where `staged` is already present, already writing back,
    /// or not admitted.
    /// Number of host records currently keeping a `Kept::Banked` copy of an
    /// expert also held in VRAM. O(1).
    pub fn banked_count(&self) -> usize {
        self.banked.len()
    }

    /// Whether at least one ready record lies past the cut-in pool so
    /// [`Self::claim_back`] could possibly succeed. O(1).
    pub fn can_claim_back(&self) -> bool {
        self.beyond(self.ready_count(Taking::Out), self.pool)
    }

    pub fn claim_back(&mut self, staged: Staged, keep: usize, admit: impl Admit) -> Option<Grant> {
        if self.located(staged) != Located::Lacked || self.writing_back.contains_key(&staged) {
            return None;
        }
        if !admitted(self.displaced_for_mut(|staged, read| admit.rank(staged, read), keep, Taking::Out), |kept, key| admit.admits(kept, key)) {
            return None;
        }
        let record = self.ready.range(self.lent..).next().or_else(|| self.ready.first()).copied().expect("a record taken is ready");
        self.set(record, Host::WritingBack { staged });
        Some(self.grant(staged, record, GrantFrom::Reached(self.progress.unwrap_or(Point::START))))
    }

    /// Atomically unmap `vacating` from its `Host::Kept` slot `record` and
    /// repurpose that exact slot directly into `Host::WritingBack { staged }`
    /// for a paired VRAM↔Host swap (`E_miss` promoted to VRAM, `E_victim`
    /// written back to `E_miss`'s vacated Host slot).
    ///
    /// Returns `Some(Grant)` ONLY when ALL lifetime safety conditions hold:
    /// 1. `staged` is `Located::Lacked` and not already `Host::WritingBack`,
    /// 2. `record` currently holds `Host::Kept(Whole { staged: vacating, holds: 0, from, .. })`
    ///    (never `Host::Answering`, `holds > 0`, or `Host::Graced`),
    /// 3. `!self.layer_protected(record)`,
    /// 4. `!(at.lending() && record < self.lent)`,
    /// 5. Either `immediate` (`tier_copy_dma && at.all_scratch()`, so zero GPU
    ///    kernels read `tier_map`) OR `is_served(from.step(), at.next(), vacating.0, progress)`
    ///    (every step in `[from, at.next())` that could have resolved `vacating`
    ///    in `tier_map` has already passed layer `vacating.0` or ended).
    ///
    /// Unmaps `vacating` from `tier_map` under `at` before transitioning the
    /// slot to `Host::WritingBack { staged }`, leaving `staged` lacked and
    /// unclaimed in `inbound` (identical to [`Self::claim_back`]).
    #[allow(clippy::too_many_arguments)]
    pub fn claim_back_into_slot(
        &mut self,
        staged: Staged,
        vacating: Staged,
        record: u32,
        at: &Unbegun,
        progress: Point,
        is_served: impl FnOnce(Step, Step, usize, Point) -> bool,
        immediate: bool,
    ) -> Option<Grant> {
        if self.located(staged) != Located::Lacked || self.writing_back.contains_key(&staged) {
            return None;
        }
        let Host::Kept(whole) = self.records.get(record as usize).copied()? else {
            return None;
        };
        if whole.staged != vacating
            || whole.holds != 0
            || self.layer_protected(record)
            || (at.lending() && record < self.lent)
        {
            return None;
        }
        if !immediate && !is_served(whole.from.step(), at.next(), self.last_visits[vacating.0], progress) {
            return None;
        }
        if let Some(map) = &self.maps[vacating.0] {
            map.store_unbegun(vacating.1, None, Some(at));
        }
        self.set(record, Host::WritingBack { staged });
        Some(self.grant(staged, record, GrantFrom::Reached(self.progress.unwrap_or(Point::START))))
    }

    /// The write-back of `staged` into `record` ([`Self::claim_back`]) ended:
    /// where `written` and `staged` is still lacked (no demand or read ahead
    /// claimed or landed it meanwhile), kept as `kept` ranked beside `read`;
    /// else (failed, or superseded by a file read) the record returns ready.
    /// Whether the write-back is kept (caller then calls [`Grant::map`]).
    pub fn written_back(&mut self, record: u32, staged: Staged, read: Option<Step>, kept: Kept, written: bool) -> bool {
        assert_eq!(self.records[record as usize], Host::WritingBack { staged }, "the write-back of {staged:?} ends from the record it took");
        let keeps = written && self.owns(staged) && self.located(staged) == Located::Lacked && self.inbound.claim(staged);
        if !keeps {
            self.set(record, Host::Ready);
            return false;
        }
        self.set(record, Host::Kept(Whole { staged, kept, read, holds: 0, from: MapStep::EVERY, transient: false }));
        true
    }

    /// Take a ready record for a landing of `staged`, which the tier lacks
    /// and whose word its caller claimed, answering the request parked at
    /// `park` where a demand takes it: its grant, mapped from the first step
    /// whose resolution of its layer is not before the park, or, of a read
    /// ahead, not before where the device is known to be ([`Self::passed`];
    /// its order's start before the first retirement). A read ahead is for
    /// a step that may have begun already (a queued pass, whose front row
    /// the pass before named it for), so it maps by the park's rule, from
    /// the first step that has yet to resolve the layer, never only from
    /// the first step not yet begun: a step begun before the landing ends
    /// that reaches the layer after it hits it, rather than park on bytes
    /// already landed. Every landing takes its record here, the lowest ready one
    /// past the lent records (a lent one only where none past them is
    /// ready, as a prompt group's claim waits for a landing into it). A
    /// shrink never evicts a landing's record ([`Self::evictable`]).
    fn take_lacked(&mut self, staged: Staged, park: Option<&Park>, taking: Taking) -> Grant {
        self.take_lacked_inner(staged, park, taking, false)
    }

    fn take_lacked_inner(&mut self, staged: Staged, park: Option<&Park>, taking: Taking, transient: bool) -> Grant {
        let preferred = self
            .homes
            .get(staged.0)
            .and_then(|&base| base.checked_add(staged.1 as u32))
            .filter(|&home| {
                self.ready.contains(&home)
                    && (home >= self.lent || (taking == Taking::Out && self.ready_past_lent == 0))
            });
        let record = preferred
            .or_else(|| match taking {
                Taking::Ahead => self.ready.range(self.lent..).next().copied(),
                Taking::Out => self.ready.range(self.lent..).next().or_else(|| self.ready.first()).copied(),
            })
            .expect("a record taken is ready");
        let parked = park.map(|park| park.unresolved(self.last_visits[staged.0]));
        self.set(record, Host::Landing { staged, answer: park.map(|park| park.point), from: parked.map_or(MapStep::EVERY, MapStep::from), taking, transient });
        let from = match parked {
            Some(from) => GrantFrom::Parked(from),
            None => GrantFrom::Reached(self.progress.unwrap_or(Point::START)),
        };
        if transient {
            Grant { map: None, staged, last_visit: self.last_visits[staged.0], record, from, mapped: std::sync::atomic::AtomicBool::new(false) }
        } else {
            self.grant(staged, record, from)
        }
    }

    /// Whether [`Self::claim`] of `keep` with `taking` takes a record now
    /// without displacing a kept one: a ready record available to `taking`
    /// beyond the pool set aside, of `taking`'s reserve records beyond `keep`
    /// and the pool. `Taking::Ahead` excludes lent records (`0..self.lent`)
    /// from both counts so lent scratch capacity never lets speculative
    /// read-ahead consume lent records or bypass victim admission.
    #[cfg(test)]
    fn takes(&self, keep: usize) -> bool {
        self.takes_for(keep, Taking::Out)
    }

    /// Whether a non-evicting ready record is available beyond the reserve and
    /// cut-in pool (a landing takes an already-empty slot without evicting any
    /// kept expert).
    pub fn has_free_slot(&self) -> bool {
        self.takes_for(self.reserve, Taking::Out)
    }

    fn takes_for(&self, keep: usize, taking: Taking) -> bool {
        self.beyond(self.ready_count(taking), self.pool) && self.beyond(self.reserved_for(taking), keep + self.pool)
    }

    /// Ready records available to `taking`: `Taking::Ahead` only considers
    /// non-lent records (`self.lent..`). `O(1)`.
    fn ready_count(&self, taking: Taking) -> usize {
        match taking {
            Taking::Ahead => self.ready_past_lent,
            Taking::Out => self.ready.len(),
        }
    }

    /// Reserve records visible to `taking`: `Taking::Ahead` excludes lent
    /// records (`0..self.lent`). Every `self.ahead` landing is already in
    /// `self.lent..` by construction (`Self::take_lacked`). `O(1)`.
    fn reserved_for(&self, taking: Taking) -> usize {
        match taking {
            Taking::Ahead => self.ready_past_lent + self.graced_past_lent + self.ahead + self.transient_past_lent,
            Taking::Out => self.reserved(),
        }
    }

    /// Whether a record is ready beyond `keep` ([`Self::beyond`]).
    fn ready_beyond(&self, keep: usize) -> bool {
        self.beyond(self.ready.len(), keep)
    }

    /// Whether `count` records exceed `keep`, or the experts still lacked
    /// after a landing where those are fewer (a landing beyond them could
    /// never be demanded).
    fn beyond(&self, count: usize, keep: usize) -> bool {
        self.lacked().checked_sub(1).is_some_and(|after| count > keep.min(after))
    }

    /// The reserve's records, which it keeps ([`Self::short_of`]) and a
    /// claim takes beyond ([`Self::takes`]): the ready, the graced and
    /// those a read ahead's landing in flight took ([`Taking::Ahead`]),
    /// which its end either maps, leaving the reserve, or returns ready.
    /// Never the records a prompt group holds claimed: a lend takes them out
    /// of the capacity ([`Self::capacity`]), not into the reserve, which
    /// refills beside it.
    fn reserved(&self) -> usize {
        self.ready.len() + self.graced.len() + self.ahead + self.transient_count
    }

    /// The ready records a demand at `park` leaves: the pool, but where the
    /// parked step is a cut-in, whose pool it is.
    fn left_by(&self, park: &Park) -> usize {
        if park.cut_in() { 0 } else { self.pool }
    }

    /// Whether a demand at `park` takes a ready record before it reclaims
    /// a kept one: only a ready record beyond what it leaves
    /// ([`Self::left_by`]) where the reserve's records ([`Self::reserved`])
    /// exceed the reserve beside it, a tier not yet full. The reserve is the
    /// reads ahead's: a read ahead lands off any park, so it takes only a
    /// ready record, and the record a landing maps is ready again only
    /// once the device is past every resolution that may name the victim
    /// the refill unmaps for it ([`Self::refill`]); a demand at its park
    /// reclaims a kept record the park frees ready at once
    /// ([`Self::reclaims`]), evicting the same one expert. A demand taking
    /// the reserve's ready records instead leaves the reads ahead none from
    /// each park until the device passes its victims' layers, so the named
    /// reads wait and the drive idles between parks.
    fn spare(&self, park: &Park) -> bool {
        let left = self.left_by(park);
        self.ready_beyond(left) && self.beyond(self.reserved(), self.reserve + left)
    }

    /// Set `records` ready records aside for the decode steps cut in during
    /// a prompt pass from now (none once it ends): every landing but a
    /// cut-in's demand leaves them ready, and the reserve keeps them
    /// ([`Self::short_of`]).
    pub fn set_pool(&mut self, records: u32) {
        self.pool = records as usize;
    }

    /// Landing `record` holds `staged` whole, and its landing mapped it
    /// ([`Grant::map`]): kept as `kept` (a copy of an expert the bank
    /// holds is banked, so the tier never holds alone what the bank holds),
    /// ranked beside `read`, the step whose miss it landed for (none where no
    /// step read it); the outstanding answer of the request whose demand
    /// took it, if one did.
    pub fn landed(&mut self, record: u32, staged: Staged, read: Option<Step>, kept: Kept) {
        let Host::Landing { staged: landing, answer, from, transient, .. } = self.records[record as usize] else {
            panic!("{staged:?} lands into record {record}, which no landing took");
        };
        assert_eq!(landing, staged, "{staged:?} lands into the record taken for it");
        if !self.owns(staged) && answer.is_none() && !self.layer_protected(record) {
            self.store(staged, None);
            self.set(record, Host::Ready);
            return;
        }
        let whole = Whole { staged, kept, read, holds: 0, from, transient };
        self.set(record, self.answering(whole, answer));
    }

    /// Attach per-stack home slot bases (`Placer::Bank`) so landings naturally
    /// prefer `home(stack) + expert` when that slot is ready.
    pub fn with_homes(mut self, homes: Vec<u32>) -> Self {
        self.homes = homes;
        self
    }

    /// Ready records in this group (used to pick a non-destination cycle-breaking
    /// scratch slot during idle-boundary rehoming).
    pub fn ready_records(&self) -> impl Iterator<Item = usize> + '_ {
        self.ready.iter().map(|&r| r as usize)
    }

    /// Whether every home record in `0..total_experts` is backed and strictly
    /// `Ready` or unheld `Kept`, and every record in the group is idle (no
    /// landings, graces, pending slabs, or active copy holds).
    pub fn idle_for_rehome(&self, total_experts: usize) -> bool {
        if total_experts > self.records.len() {
            return false;
        }
        self.records[..total_experts].iter().all(|rec| {
            matches!(rec, Host::Ready | Host::Kept(Whole { holds: 0, .. }))
        }) && self.records[total_experts..].iter().all(|rec| {
            matches!(rec, Host::Ready | Host::Kept(Whole { holds: 0, .. }) | Host::Absent)
        })
    }

    /// Commit an idle-boundary physical permutation of kept experts in this
    /// group (`(staged, old_record, new_record)` pairs) after
    /// `SlabTensor::permute_slots` has moved their bytes/pointers.
    pub fn rehome_kept(&mut self, moved: &[(Staged, u32, u32)]) {
        if moved.is_empty() {
            return;
        }
        let mut extracted: Vec<(Whole, u32)> = Vec::with_capacity(moved.len());
        for &(staged, old_record, new_record) in moved {
            let Host::Kept(whole) = self.records[old_record as usize] else {
                panic!("rehome source {old_record} does not hold Kept({staged:?})");
            };
            assert_eq!(whole.staged, staged, "rehome source {old_record} holds {:?}, not {staged:?}", whole.staged);
            assert_eq!(whole.holds, 0, "rehome source {old_record} has active holds");
            self.set(old_record, Host::Ready);
            extracted.push((whole, new_record));
        }
        for (whole, new_record) in extracted {
            assert_eq!(self.records[new_record as usize], Host::Ready, "rehome destination {new_record} is not Ready");
            assert!(
                self.inbound.claim(whole.staged),
                "rehome expert {:?} should be claimable after vacating old record",
                whole.staged
            );
            self.set(
                new_record,
                Host::Kept(Whole {
                    staged: whole.staged,
                    kept: whole.kept,
                    read: whole.read,
                    holds: 0,
                    from: MapStep::EVERY,
                    transient: false,
                }),
            );
            self.store(whole.staged, Some(new_record));
        }
    }

    /// Keep a single newly populated expert directly at its ready home `record`
    /// (at idle boundary, idempotent against prior warmup/eviction state).
    pub fn keep_at_home(&mut self, record: u32, staged: Staged) {
        assert_eq!(self.records[record as usize], Host::Ready, "a kept home is ready");
        let _ = self.inbound.claim(staged);
        self.set(
            record,
            Host::Kept(Whole {
                staged,
                kept: Kept::Alone,
                read: None,
                holds: 0,
                from: MapStep::EVERY,
                transient: false,
            }),
        );
        self.store(staged, Some(record));
    }

    /// Ready record `record` already holds `staged` whole (a bank imported
    /// whole into the one store, each expert at its home, before any step):
    /// kept, as a landing of it, mapped from the first step not yet begun.
    pub fn keep(&mut self, record: u32, staged: Staged) {
        assert_eq!(self.records[record as usize], Host::Ready, "a kept home is ready");
        assert!(self.inbound.claim(staged), "a home of {staged:?} is kept once, before any read");
        self.set(record, Host::Kept(Whole { staged, kept: Kept::Alone, read: None, holds: 0, from: MapStep::EVERY, transient: false }));
        self.store(staged, Some(record));
    }

    /// Landing `record`'s read failed: it mapped nothing, and is ready
    /// again; its expert is lacked again.
    pub fn unlanded(&mut self, record: u32) {
        assert!(matches!(self.records[record as usize], Host::Landing { .. }), "a landing in flight into record {record}");
        self.set(record, Host::Ready);
    }

    /// The kept records the reserve unmaps now ([`Self::refill`]): of those
    /// not held, first in taking order at `rank`, until the reserve's
    /// records ([`Self::reserved`]) make the reserve, or the experts lacked
    /// where fewer (a tier that keeps every expert keeps no reserve: no
    /// landing can be demanded of it), or none is left; none of the lent
    /// records while `lending` (a scratch-served group's lease was out as
    /// this read, `Steps::lending`), each with the expert it keeps. It
    /// reads the ranking and changes nothing.
    pub fn refill_victims<K: Ord + Copy>(&self, rank: impl Rank<K>, lending: bool) -> Vec<(u32, Staged)> {
        self.refill_victims_for_lacked(rank, lending, self.lacked())
    }

    /// Like [`Self::refill_victims`], bounded by `lacked` (the count of
    /// experts absent from both VRAM and this host tier) rather than raw
    /// `self.lacked()`.
    pub fn refill_victims_for_lacked<K: Ord + Copy>(&self, rank: impl Rank<K>, lending: bool, lacked: usize) -> Vec<(u32, Staged)> {
        if !self.short_of_lacked(0, lacked) {
            return Vec::new();
        }
        let need = (self.reserve + self.pool).min(lacked).saturating_sub(self.reserved());
        let mut order = (0..self.extent())
            .filter(|&record| (!lending || record >= self.lent) && self.unheld(record) && !self.layer_protected(record))
            .filter_map(|record| {
                let (kept, key, staged) = match self.records[record as usize] {
                    Host::Answering(Whole { staged, kept, read, .. }, _) => taking(kept, staged, read, &rank),
                    _ => self.place(record, &rank)?,
                };
                // Prefer evicting from `0..self.lent` when ranks tie so the
                // lent zone naturally stays cold between prefills.
                Some(((kept, key, record >= self.lent, staged), record, staged))
            })
            .collect::<Vec<_>>();
        if need < order.len() {
            order.select_nth_unstable(need);
            order.truncate(need);
        }
        order.sort_unstable();
        order.into_iter().map(|(_, record, staged)| (record, staged)).collect()
    }

    /// Step-cached variant of [`Self::refill_victims_for_lacked`] used by
    /// `Residency::refill_tier`: caches the coldest `max(64, need * 4)`
    /// candidates per `(progress_step, lending)` and validates each popped
    /// record before returning it, avoiding a full ~16k-record host scan on
    /// every single NVMe landing while holding the global `Residency` lock.
    pub fn refill_victims_cached_for_lacked<K: Ord + Copy>(
        &mut self,
        rank: impl Rank<K>,
        is_protected: impl Fn(Staged, Option<Step>) -> bool,
        lending: bool,
        lacked: usize,
    ) -> Vec<(u32, Staged)> {
        if !self.short_of_lacked(0, lacked) {
            return Vec::new();
        }
        let need = (self.reserve + self.pool).min(lacked).saturating_sub(self.reserved());
        if need == 0 {
            return Vec::new();
        }
        let key = (self.progress.map(|p| p.sequence), lending, self.banked_gen);
        if self.refill_cache_key != Some(key) {
            self.refill_cache.clear();
            self.refill_cache_key = Some(key);
            self.refill_cache_exhausted = false;
        }
        let mut chosen = Vec::with_capacity(need);
        while chosen.len() < need {
            let Some((record, staged)) = self.refill_cache.pop_front() else {
                break;
            };
            if (lending && record < self.lent) || !self.unheld(record) || self.layer_protected(record) {
                continue;
            }
            let Some(whole) = self.records[record as usize].whole() else {
                continue;
            };
            if whole.staged != staged || is_protected(staged, whole.read) {
                continue;
            }
            chosen.push((record, staged));
        }
        if chosen.len() >= need {
            return chosen;
        }
        let remaining = need - chosen.len();
        let depth = (remaining * 4).max(64);
        let mut order = (0..self.extent())
            .filter(|&record| {
                (!lending || record >= self.lent)
                    && self.unheld(record)
                    && !self.layer_protected(record)
                    && !chosen.iter().any(|&(c, _)| c == record)
            })
            .filter_map(|record| {
                let (kept, key, staged) = match self.records[record as usize] {
                    Host::Answering(Whole { staged, kept, read, .. }, _) => taking(kept, staged, read, &rank),
                    _ => self.place(record, &rank)?,
                };
                Some(((kept, key, record >= self.lent, staged), record, staged))
            })
            .collect::<Vec<_>>();
        if depth < order.len() {
            order.select_nth_unstable(depth);
            order.truncate(depth);
        }
        order.sort_unstable();
        let mut iter = order.into_iter().map(|(_, record, staged)| (record, staged));
        for item in iter.by_ref().take(remaining) {
            chosen.push(item);
        }
        self.refill_cache.extend(iter);
        chosen
    }

    /// Whether the reserve's records ([`Self::reserved`]), with `unmapped`
    /// more, fall short of the reserve and the pool set aside beside it, or
    /// of the experts lacked where fewer.
    pub fn short_of(&self, unmapped: usize) -> bool {
        self.short_of_lacked(unmapped, self.lacked())
    }

    /// Like [`Self::short_of`], bounded by `lacked` (file-only experts not
    /// held in VRAM or this host tier).
    pub fn short_of_lacked(&self, unmapped: usize, lacked: usize) -> bool {
        self.reserved() + unmapped < (self.reserve + self.pool).min(lacked + unmapped)
    }

    /// Unmap the reserve's `victims` ([`Self::refill_victims`]), under the
    /// lock every step begins under, `at` the first step not yet begun: each
    /// unchanged since it was chosen in this turn of residency (a changed
    /// one is an invariant violation), a lent record only while no
    /// scratch-served group's lease is out (`at`, read under this lock,
    /// else passed over), is unmapped from `at` and graced for the steps
    /// before it its entry may be mapped for, and an outstanding answer
    /// through its request too. A lent record is never graced for a group's
    /// own step, which would hold its lease behind it. The work here is a
    /// check, a map store and a state change a victim.
    pub fn refill(&mut self, victims: Vec<(u32, Staged)>, at: &Unbegun) -> bool {
        self.refill_with(victims, at, false)
    }

    /// Like [`Self::refill`], but when `immediate` is `true` (only valid on
    /// `tier_copy_dma` when `at.all_scratch()` holds so zero GPU kernels read
    /// `tier_map` and every `HostTier` reader holds `whole.holds > 0`), unmaps
    /// each unheld victim under `at` and transitions it directly to
    /// `Host::Ready` instead of `Host::Graced`.
    pub fn refill_with(&mut self, victims: Vec<(u32, Staged)>, at: &Unbegun, immediate: bool) -> bool {
        let mut unmapped = false;
        for (record, chosen) in victims {
            // Chosen in the same turn of residency, nothing between: only
            // the lease may have gone out, as a scratch-served group began.
            let whole = self.records[record as usize].whole();
            assert!(whole.is_some_and(|whole| whole.staged == chosen && whole.holds == 0), "victim record {record} changed since it was chosen: {whole:?}");
            if at.lending() && record < self.lent {
                continue;
            }
            if immediate && matches!(self.records[record as usize], Host::Kept(_) | Host::Answering(_, _)) {
                if let Some(map) = &self.maps[chosen.0] {
                    map.store_unbegun(chosen.1, None, Some(at));
                }
                self.set(record, Host::Ready);
            } else {
                self.grace(record, at);
            }
            unmapped = true;
        }
        unmapped
    }

    /// Whether at least one ready record lies past the cut-in pool so a demand
    /// `claim(_, 0, Taking::Out, _)` can acquire a slot without `Claim::Short`.
    pub fn has_ready_beyond_pool(&self) -> bool {
        self.beyond(self.ready.len(), self.pool)
    }

    /// Immediately release all `Host::Graced` records to `Host::Ready`.
    /// Valid ONLY under `tier_copy_dma && at.all_scratch()` where zero GPU
    /// decode kernels read `tier_map` and every active `HostTier` copy pins its
    /// record with `whole.holds > 0`.
    pub fn retire_immediate(&mut self) -> bool {
        if self.graced.is_empty() {
            return false;
        }
        let freed = self.graced.clone();
        for record in freed {
            self.set(record, Host::Ready);
        }
        true
    }

    /// Select up to `self.reserve.max(1)` coldest unheld records (never lent
    /// records while `lending`) to immediately free for active `tier_copy_dma`
    /// prefill demand when `self.lacked() > 0 && self.ready.len() <= self.pool`,
    /// bypassing `file_lacked` and `graced.len()` reserve gating.
    ///
    /// A complete host tier (`self.lacked() == 0`) can never receive a landing
    /// and may have `POLICY_RESOLVED == 1` published on the device; evicting
    /// from it mid-flight would violate `POLICY_RESOLVED == 1` on the very next
    /// decode step.
    pub fn reclaim_victims_for_scratch_dma<K: Ord + Copy>(&self, rank: impl Rank<K>, lending: bool) -> Vec<(u32, Staged)> {
        if self.lacked() == 0 || self.has_ready_beyond_pool() {
            return Vec::new();
        }
        let need = self.reserve.max(1);
        let mut order = (0..self.extent())
            .filter(|&record| (!lending || record >= self.lent) && self.unheld(record) && !self.layer_protected(record))
            .filter_map(|record| {
                let (kept, key, staged) = match self.records[record as usize] {
                    Host::Answering(Whole { staged, kept, read, .. }, _) => taking(kept, staged, read, &rank),
                    _ => self.place(record, &rank)?,
                };
                Some(((kept, key, record >= self.lent, staged), record, staged))
            })
            .collect::<Vec<_>>();
        if need < order.len() {
            order.select_nth_unstable(need);
            order.truncate(need);
        }
        order.sort_unstable();
        order.into_iter().map(|(_, record, staged)| (record, staged)).collect()
    }

    /// Concise diagnostic snapshot for watchdog / SIGUSR1 reports.
    pub fn describe(&self) -> String {
        format!(
            "ready={}(past={}) graced={} kept={} banked={} ans={} land={} claimed={} ext={} lent={} res={} pool={} lacked={}",
            self.ready.len(),
            self.ready_past_lent,
            self.graced.len(),
            self.kept.len(),
            self.banked.len(),
            self.answering.len(),
            self.landing.len(),
            self.claimed,
            self.extent(),
            self.lent,
            self.reserve,
            self.pool,
            self.lacked(),
        )
    }

    /// Unmap kept record `record`, which no copy holds, from `at`, the
    /// first step not yet begun (under the lock every step begins under),
    /// graced for the steps before it its entry may be mapped for, and an
    /// outstanding answer through its request too.
    fn grace(&mut self, record: u32, at: &Unbegun) {
        let (whole, answer) = match self.records[record as usize] {
            Host::Answering(whole, past) => (whole, Some(past)),
            Host::Kept(whole) => {
                self.unkeep(record);
                (whole, None)
            }
            other => unreachable!("graced record {record} holds {other:?}"),
        };
        assert_eq!(whole.holds, 0, "record {record} graced while a copy reads it");
        if let Some(map) = &self.maps[whole.staged.0] {
            map.store_unbegun(whole.staged.1, None, Some(at));
        }
        self.set(record, Host::Graced { whole, until: at.next(), answer });
    }

    /// Whether a banked record no copy holds waits to be given up
    /// ([`Self::surrender`]).
    pub fn surrenders(&self) -> bool {
        !self.covers() && self.banked.iter().any(|&record| self.unheld_whole(record))
    }

    /// Give up every banked record no copy holds, under the lock every step
    /// begins under, `at` the first step not yet begun: the bank holds its
    /// expert, so the tier holds it no more (the tiers are disjoint),
    /// unmapped from `at` and graced for the steps before it its entry may
    /// be mapped for, ready once they are past ([`Self::retire`]). A
    /// record the bank holds resolves the bank's map first, so no step
    /// from `at` reads the tier's. A lent one waits while a scratch-served
    /// group's lease is out (`at`), as the refill's does. A tier that
    /// covers its experts ([`Self::covers`]) gives up none: no other expert
    /// could take the record, and the cover would read the expert back.
    /// The experts given up, along with their tier record indices.
    pub fn surrender_records(&mut self, at: &Unbegun) -> Vec<(u32, Staged)> {
        if self.covers() {
            return Vec::new();
        }
        let records = self.banked.iter().copied().filter(|&record| self.unheld_whole(record) && !(at.lending() && record < self.lent)).collect::<Vec<_>>();
        records
            .into_iter()
            .map(|record| {
                let staged = self.records[record as usize].whole().expect("a banked record keeps its expert whole").staged;
                self.grace(record, at);
                (record, staged)
            })
            .collect()
    }

    /// The experts given up.
    pub fn surrender(&mut self, at: &Unbegun) -> Vec<Staged> {
        self.surrender_records(at).into_iter().map(|(_, staged)| staged).collect()
    }

    /// Whether `record` keeps an expert whole, kept or answering, and no
    /// copy holds it.
    fn unheld_whole(&self, record: u32) -> bool {
        self.records[record as usize].whole().is_some_and(|whole| whole.holds == 0)
    }

    /// What a landing claimed with `keep` ([`Self::claim`]) would take: none
    /// where a ready record lies beyond `keep` and the pool (free); else,
    /// its landing leaving the reserve short so the refill unmaps a kept
    /// record for it, the place in the taking order at `rank` of the kept
    /// record the refill would unmap first, none where it may take nothing
    /// (no record ready beyond the pool, or none kept to unmap).
    pub fn displaced<K: Ord + Copy>(&self, rank: impl Rank<K>, keep: usize) -> Option<Option<(Kept, K)>> {
        self.displaced_for(rank, keep, Taking::Out)
    }

    fn displaced_for<K: Ord + Copy>(&self, rank: impl Rank<K>, keep: usize, taking: Taking) -> Option<Option<(Kept, K)>> {
        if self.takes_for(keep, taking) {
            return None;
        }
        if !self.beyond(self.ready_count(taking), self.pool) {
            return Some(None);
        }
        // Fast path 1 (`O(1)`): when `refill_cache` was populated for the
        // current `(step, banked_gen)`, its front valid unheld record is
        // already the coldest victim (banked first, then alone).
        let cur_step = self.progress.map(|p| p.sequence);
        if self.refill_cache_key.is_some_and(|(step, _, gen)| step == cur_step && gen == self.banked_gen) {
            for &(record, staged) in &self.refill_cache {
                if !self.unheld(record) || self.layer_protected(record) {
                    continue;
                }
                let Some(whole) = self.records[record as usize].whole() else {
                    continue;
                };
                if whole.staged == staged {
                    let (kept, key, _) = self::taking(whole.kept, whole.staged, whole.read, &rank);
                    return Some(Some((kept, key)));
                }
            }
            if self.refill_cache_exhausted {
                return Some(None);
            }
        }
        // Fast path 2 (100% exact): `Kept::Banked` strictly precedes
        // `Kept::Alone` in `taking_order`, so if any unheld banked record
        // exists, the displaced victim MUST come from `self.banked`.
        if !self.banked.is_empty() {
            let best_banked = self
                .banked
                .iter()
                .copied()
                .filter(|&record| self.unheld(record) && !self.layer_protected(record))
                .filter_map(|record| {
                    let whole = self.records[record as usize].whole()?;
                    let (kept, key, staged) = self::taking(whole.kept, whole.staged, whole.read, &rank);
                    Some(((kept, key, staged), (kept, key)))
                })
                .min_by(|a, b| a.0.cmp(&b.0))
                .map(|(_, pair)| pair);
            if best_banked.is_some() {
                return Some(best_banked);
            }
        }
        #[cfg(test)]
        HOST_DISPLACED_SCANS.with(|c| c.set(c.get() + 1));
        let first = self
            .taking_order(&rank, true, Some(1), |record| self.unheld(record) && !self.layer_protected(record))
            .into_iter()
            .next();
        Some(first.map(|record| {
            let whole = self.records[record as usize].whole().expect("a record in taking order keeps an expert");
            let (kept, key, _) = self::taking(whole.kept, whole.staged, whole.read, &rank);
            (kept, key)
        }))
    }

    /// Mutable variant of [`Self::displaced_for`] used by [`Self::claim`] and
    /// [`Self::claim_back`]: caches the coldest 64 unheld victims (both
    /// `Kept::Banked` and `Kept::Alone`, plus empty-result exhaustion) keyed by
    /// `(step, banked_gen)` so bursts of `Prefetch::derive`,
    /// `prefetch_carryover`, `Scratch::land_conveyed`, and write-back claims
    /// run in `O(1)` amortized without rescanning `self.banked` or all host
    /// records on every candidate.
    fn displaced_for_mut<K: Ord + Copy>(&mut self, rank: impl Rank<K>, keep: usize, taking: Taking) -> Option<Option<(Kept, K)>> {
        if self.takes_for(keep, taking) {
            return None;
        }
        if !self.beyond(self.ready_count(taking), self.pool) {
            return Some(None);
        }
        let cur_step = self.progress.map(|p| p.sequence);
        if self.refill_cache_key.is_some_and(|(step, _, gen)| step == cur_step && gen == self.banked_gen) {
            while let Some(&(record, staged)) = self.refill_cache.front() {
                if !self.unheld(record) || self.layer_protected(record) {
                    self.refill_cache.pop_front();
                    continue;
                }
                let Some(whole) = self.records[record as usize].whole() else {
                    self.refill_cache.pop_front();
                    continue;
                };
                if whole.staged != staged {
                    self.refill_cache.pop_front();
                    continue;
                }
                let (kept, key, _) = self::taking(whole.kept, whole.staged, whole.read, &rank);
                return Some(Some((kept, key)));
            }
            if self.refill_cache_exhausted {
                return Some(None);
            }
        }
        #[cfg(test)]
        HOST_DISPLACED_SCANS.with(|c| c.set(c.get() + 1));
        if !self.banked.is_empty() {
            let mut banked_order: Vec<_> = self
                .banked
                .iter()
                .copied()
                .filter(|&record| self.unheld(record) && !self.layer_protected(record))
                .filter_map(|record| {
                    let whole = self.records[record as usize].whole()?;
                    Some((self::taking(whole.kept, whole.staged, whole.read, &rank), record, whole.staged))
                })
                .collect();
            if !banked_order.is_empty() {
                let take = 64.min(banked_order.len());
                if take < banked_order.len() {
                    banked_order.select_nth_unstable(take);
                    banked_order.truncate(take);
                }
                banked_order.sort_unstable();
                self.refill_cache.clear();
                for &(_, record, staged) in &banked_order {
                    self.refill_cache.push_back((record, staged));
                }
                self.refill_cache_key = Some((cur_step, false, self.banked_gen));
                self.refill_cache_exhausted = false;
                let ((kept, key, _), _, _) = banked_order[0];
                return Some(Some((kept, key)));
            }
        }
        let batch = self.taking_order(&rank, true, Some(64), |record| self.unheld(record) && !self.layer_protected(record));
        self.refill_cache.clear();
        for &record in &batch {
            if let Some(whole) = self.records[record as usize].whole() {
                self.refill_cache.push_back((record, whole.staged));
            }
        }
        self.refill_cache_key = Some((cur_step, false, self.banked_gen));
        self.refill_cache_exhausted = self.refill_cache.is_empty();
        Some(batch.first().map(|&record| {
            let whole = self.records[record as usize].whole().expect("a record in taking order keeps an expert");
            let (kept, key, _) = self::taking(whole.kept, whole.staged, whole.read, &rank);
            (kept, key)
        }))
    }

    /// Prepare a demand's victims ([`Self::victims`]): the first `depth`
    /// kept records no copy holds, in taking order at `rank`: a claim takes
    /// them in that order ([`Self::claim_prepared`]). Run after a request's reads are
    /// submitted, so the scan is off every park's path; the order it leaves
    /// is a few passes old at most when a claim reads it, and each entry is
    /// checked again as it is taken.
    pub fn prepare_demand<K: Ord + Copy>(&mut self, rank: impl Rank<K>, depth: usize, sequence: Step) {
        let mut order = (0..self.extent())
            .filter(|&record| self.unheld(record) && !self.layer_protected(record))
            .filter_map(|record| Some((self.place(record, &rank)?, record)))
            .collect::<Vec<_>>();
        let take = depth.min(order.len());
        if take < order.len() {
            order.select_nth_unstable(take);
            order.truncate(take);
        }
        order.sort_unstable();
        self.victims = order.into_iter().map(|((.., staged), record)| (record, staged)).collect();
        self.prepared = Some(sequence);
    }

    /// The pool the victims were prepared for resized: prepare them again.
    pub fn unprepare(&mut self) {
        self.victims.clear();
        self.prepared = None;
        self.refill_cache.clear();
        self.refill_cache_key = None;
        self.refill_cache_exhausted = false;
    }

    /// Whether the victims want preparing again at step `sequence` for a
    /// request needing up to `needed` victims: never prepared, prepared at an
    /// earlier step (so 1-shot misses from step `t` become eligible as victims
    /// immediately on step `t + 1`), or fewer than `needed` victims remain.
    pub fn unprepared(&self, sequence: Step, needed: usize) -> bool {
        self.prepared != Some(sequence) || self.victims.len() < needed
    }

    /// [`Self::claim_demand`] from the prepared victims alone: the first
    /// that still keeps its expert and the park may take, so the scan's
    /// own choice; every prepared victim gone (since unmapped, landed into,
    /// held, read by the parked step, or one an earlier group's step may
    /// still resolve), a ready record where one is, none where it needs a
    /// scan.
    pub fn claim_prepared(
        &mut self,
        staged: Staged,
        demand: Demand,
        read: impl Fn(u32) -> bool,
        protected: impl Fn(Staged) -> bool,
        park: &Park,
    ) -> Option<Claim> {
        if let Some(claim) = self.demanded(staged, demand) {
            return Some(claim);
        }
        if self.spare(park) {
            return Some(self.take_demanded(staged, demand, park));
        }
        let record = loop {
            let Some((record, kept)) = self.victims.pop_front() else {
                // No victim prepared: a ready record of the reserve's, as
                // a claim that finds none to reclaim takes, rather than a
                // scan while the step waits.
                return self.ready_beyond(self.left_by(park)).then(|| self.take_demanded(staged, demand, park));
            };
            let keeps = self.records[record as usize].present() == Some(kept);
            if keeps && !protected(kept) && self.reclaims(record, &read, park) {
                break record;
            }
        };
        if !self.claims(staged, demand) {
            self.victims.push_front((record, self.records[record as usize].present().expect("a victim keeps its expert")));
            return Some(Claim::Landing);
        }
        Some(self.take_victim(staged, record, park))
    }

    /// Whether a demand at `park` may take kept record `record` now: no
    /// copy holds it, the parked step did not resolve it (`read`), and no
    /// step of a group the parked one was cut in before may still resolve
    /// it ([`Park::frees`]). Never an outstanding answer.
    fn reclaims(&self, record: u32, read: impl Fn(u32) -> bool, park: &Park) -> bool {
        match self.records[record as usize] {
            Host::Kept(Whole { staged, holds: 0, from, .. }) => {
                !self.layer_protected(record) && !read(record) && park.frees(self.last_visits[staged.0], from.step(), Step::MAX)
            }
            _ => false,
        }
    }

    /// What a demand's claim of `staged` finds before it takes a record
    /// ([`Self::claim_demand`]): kept or landing already, that, for a lacked
    /// expert; none where it takes one: the expert lacked, or the posted
    /// read's, which no record has taken (any other state of it is the
    /// read path's broken invariant).
    fn demanded(&self, staged: Staged, demand: Demand) -> Option<Claim> {
        match (demand, self.located(staged)) {
            (Demand::Lacked, Located::Kept(record)) => Some(Claim::Kept(record)),
            (Demand::Lacked, Located::Landing) => Some(Claim::Landing),
            (Demand::Lacked, Located::Lacked) => None,
            (Demand::Lacked, Located::Graced(record)) => panic!("a demand of {staged:?} finds it graced in record {record}: its request is answered from the record first (`Directory::answer`)"),
            (Demand::Posted, Located::Landing) if !self.landing.contains_key(&staged) => None,
            (Demand::Posted, located) => panic!("a posted read of {staged:?} claims a record, located {located:?}"),
        }
    }

    /// Whether `demand` holds `staged`'s word: a posted read's claimed it,
    /// a lacked expert's claims it now (a posted read may have since it was
    /// located).
    fn claims(&self, staged: Staged, demand: Demand) -> bool {
        demand == Demand::Posted || self.inbound.claim(staged)
    }

    /// A ready record for `demand`'s landing of `staged`, answering the
    /// request parked at `park`; landing, where a posted read claimed it
    /// first.
    fn take_demanded(&mut self, staged: Staged, demand: Demand, park: &Park) -> Claim {
        match self.claims(staged, demand) {
            true => Claim::Taken(self.take_lacked(staged, Some(park), Taking::Out)),
            false => Claim::Landing,
        }
    }

    /// Unmap kept record `record` from the first step whose resolution of
    /// its expert's layer is not before `park`, and take it for `staged`,
    /// whose word its caller claimed.
    fn take_victim(&mut self, staged: Staged, record: u32, park: &Park) -> Claim {
        let unmapped = self.unkeep(record);
        self.unmap_parked(unmapped, record, park);
        self.set(record, Host::Ready);
        Claim::Taken(self.take_lacked(staged, Some(park), Taking::Out))
    }

    /// Claim a demand landing of `staged` for `demand` ([`Self::claim`]
    /// leaving no reserve but the pool, which a cut-in's park takes too, or
    /// a record for the read the request service's look posted,
    /// [`Demand`]), the device parked at `park`: where it is lacked and no
    /// ready record lies beyond the reserve ([`Self::spare`]: the reserve is
    /// the reads ahead's), unmap the first kept record, in taking order at
    /// `rank`, that the park may take
    /// ([`Self::reclaims`]: not held, not
    /// `read`, what the parked step resolved at its layer,
    /// `decode::parked_reads`, and none an earlier group's step may still
    /// resolve), from the first step whose resolution of its expert's
    /// layer is not before the park ([`Park::unresolved`]): every
    /// resolution that may name it is then before the park, so it is ready
    /// at once, and taken, its unmapping stored before any landing writes
    /// it. Short where every kept record is held, read, another request's
    /// outstanding answer, or an earlier group's to resolve, and no record
    /// ready. The record taken is the parked request's outstanding answer
    /// once it lands.
    pub fn claim_demand<K: Ord + Copy>(&mut self, staged: Staged, demand: Demand, rank: impl Rank<K>, read: impl Fn(u32) -> bool, park: &Park) -> Claim {
        if let Some(claim) = self.demanded(staged, demand) {
            return claim;
        }
        if self.spare(park) {
            return self.take_demanded(staged, demand, park);
        }
        // The first in taking order: the group's least ranked, wherever its
        // layer.
        let first = (0..self.extent())
            .filter(|&record| self.reclaims(record, &read, park))
            .filter_map(|record| Some((self.place(record, &rank)?, record)))
            .min();
        let Some((_, record)) = first else {
            // None the park may take: a ready record of the reserve's, so
            // no demand waits while one is ready.
            return match self.ready_beyond(self.left_by(park)) {
                true => self.take_demanded(staged, demand, park),
                false => Claim::Short,
            };
        };
        if !self.claims(staged, demand) {
            return Claim::Landing;
        }
        self.take_victim(staged, record, park)
    }

    /// The device parked at `park`, so every resolution before it in the
    /// device's order is done: every graced record the parked step did not
    /// resolve (`read`, what it resolved at its layer,
    /// `decode::parked_reads`), that answers no request at or after the
    /// park (its own, which its entries read after it), and that no step of
    /// a group the parked one was cut in before may still resolve
    /// ([`Park::frees`]: that group's resolutions lie after the park), is
    /// ready. A plain map's unmapping is read by every resolution after its
    /// store, so none after the park names it. A stamped map's names it for
    /// the steps below its stamp that have yet to resolve its layer: its
    /// entry is restamped, where it still names the record, from the first
    /// step whose resolution of that layer is not before the park
    /// ([`Park::unresolved`]), as a demand's reclaim unmaps, before the
    /// record is ready. So a reserve unmapped between parks is ready at the
    /// next park, however many steps have begun behind it, and the read
    /// ahead it is kept for finds it. True when any became ready.
    pub fn release(&mut self, park: &Park, read: impl Fn(u32) -> bool) -> bool {
        self.passed(park.point);
        let resolution = self.resolution;
        self.free(|tier, record, staged, (from, until), answer| {
            if read(record) || answer.is_some_and(|answer| answer >= park.point) || !park.frees(tier.last_visits[staged.0], from, until) {
                return false;
            }
            if resolution == Resolution::BeforeStamp {
                tier.unmap_parked(staged, record, park);
            }
            true
        })
    }

    /// The device is past every point before `progress`: every graced
    /// record ready whose steps that may name it are each past its layer
    /// there or ended (`Steps::served`, read now), and every outstanding
    /// answer of a request before it consumed, kept. True when any became
    /// ready.
    pub fn retire(&mut self, progress: Point, steps: &Steps) -> bool {
        self.passed(progress);
        self.free(|tier, _, staged, (from, until), answer| {
            answer.is_none_or(|answer| answer < progress) && steps.served(from, until, tier.last_visits[staged.0], progress)
        })
    }

    /// The device is past every point before `progress`: every outstanding
    /// answer of a request before it is consumed, kept, and so is every
    /// answer a landing ends with later ([`Self::answering`]).
    /// The latest device point these records know the device has reached or
    /// passed (`Self::release`, `Self::progress`), if any.
    pub fn progress(&self) -> Option<Point> {
        self.progress
    }

    fn passed(&mut self, progress: Point) {
        self.progress = Some(self.progress.map_or(progress, |known| known.max(progress)));
        for record in self.answering.clone() {
            let Host::Answering(whole, past) = self.records[record as usize] else {
                unreachable!("an answering record is listed answering");
            };
            self.set(record, self.answering(whole, Some(past)));
        }
    }

    /// Every graced record `past` its grace (the records, the record, the
    /// expert it held, the steps `[from, until)` that may name it, the
    /// request it answers) ready, in the order graced. True when any became
    /// ready.
    fn free(&mut self, mut past: impl FnMut(&Self, u32, Staged, (Step, Step), Option<Point>) -> bool) -> bool {
        let freed = self
            .graced
            .clone()
            .into_iter()
            .filter(|&record| {
                let Host::Graced { whole: Whole { staged, from, .. }, until, answer } = self.records[record as usize] else {
                    unreachable!("a graced record is listed graced");
                };
                past(self, record, staged, (from.step(), until), answer)
            })
            .collect::<Vec<_>>();
        for &record in &freed {
            self.set(record, Host::Ready);
        }
        !freed.is_empty()
    }

    /// The bank evicted `staged`, last read at `read`: a record keeping a
    /// copy it has yet to give up ([`Self::surrender`]) holds it alone
    /// from now, ranked beside that read; without one only the file holds
    /// it, or the write-back the eviction took a landing for.
    pub fn evicted(&mut self, staged: Staged, read: Option<Step>) {
        let alone = |whole: Whole| Whole { kept: Kept::Alone, read: whole.read.max(read), ..whole };
        if let Some(&record) = self.kept.get(&staged) {
            let content = self.records[record as usize];
            let whole = content.whole().expect("a record keeping an expert keeps it whole");
            self.set(record, content.with(alone(whole)));
        } else if let Some(record) = self.graced_record(staged) {
            let (whole, answer) = self.regain(record);
            self.set(record, self.answering(alone(whole), answer));
        }
    }

    /// The bank holds `staged` now (a promotion or a seed committed it): a
    /// record keeping it holds a banked copy, so the tier never holds alone
    /// what the bank holds, and gives it up ([`Self::surrender`]).
    pub fn banked(&mut self, staged: Staged) {
        self.beside_bank(staged, Kept::Banked);
    }

    pub fn copied(&mut self, staged: Staged, until: Step) {
        self.beside_bank(staged, Kept::Copied(until));
    }

    pub fn copies(&self) -> impl Iterator<Item = (Staged, Step)> + '_ {
        self.copied.iter().map(|&record| match self.records[record as usize].whole() {
            Some(Whole { staged, kept: Kept::Copied(until), .. }) => (staged, until),
            other => unreachable!("record {record} is listed copied, holding {other:?}"),
        })
    }

    fn beside_bank(&mut self, staged: Staged, kept: Kept) {
        let Some(record) = self.kept.get(&staged).copied().or_else(|| self.graced_record(staged)) else {
            return;
        };
        let content = match self.records[record as usize] {
            Host::Graced { whole, until, answer } => Host::Graced { whole: Whole { kept, ..whole }, until, answer },
            content => content.with(Whole { kept, ..content.whole().expect("a record keeping an expert keeps it whole") }),
        };
        self.set(record, content);
    }

    /// Relocate unheld kept record `src` (`< self.lent`) into ready record
    /// `dst` (`>= self.lent`) after its bytes were copied there, claiming
    /// `src` for `scratch_group` without releasing the expert from `inbound`
    /// or `lacking`.
    fn relocate(&mut self, src: u32, dst: u32, scratch_group: ScratchGroup) {
        assert!(src < self.lent, "relocate source {src} lies past the {} lent", self.lent);
        assert!(dst >= self.lent, "relocate destination {dst} lies inside the {} lent", self.lent);
        assert_eq!(self.records[dst as usize], Host::Ready, "relocate destination {dst} is not ready");
        let Host::Kept(whole) = self.records[src as usize] else {
            panic!("relocate source {src} is not an unheld kept record: {:?}", self.records[src as usize]);
        };
        assert_eq!(whole.holds, 0, "relocate source {src} is held by a copy");
        let from = MapStep::from(scratch_group);
        if let Some(map) = &self.maps[whole.staged.0] {
            map.map_covering(whole.staged.1, dst, from);
        }
        assert!(self.ready.remove(&dst), "relocate destination {dst} is listed ready");
        self.ready_past_lent -= 1;
        self.records[src as usize] = Host::Claimed;
        self.claimed += 1;
        self.records[dst as usize] = Host::Kept(Whole { from: whole.from.min(from), ..whole });
        let previous = self.kept.insert(whole.staged, dst);
        assert_eq!(previous, Some(src), "{:?} was kept in {src}", whole.staged);
        match whole.kept {
            Kept::Alone => {}
            Kept::Copied(_) => {
                assert!(self.copied.remove(&src), "copied record {src} is listed copied");
                assert!(self.copied.insert(dst), "relocate destination {dst} is listed copied once");
            }
            Kept::Banked => {
                assert!(self.banked.remove(&src), "banked record {src} is listed banked");
                assert!(self.banked.insert(dst), "relocate destination {dst} is listed banked once");
                self.banked_gen = self.banked_gen.wrapping_add(1);
            }
        }
        self.unprepare();
    }

}

/// Live-reader retirement barrier for [`HostRecords::lease_records`] on
/// `Resolution::BeforeStamp` (`Placer::Bank`, unified memory).
///
/// - `frontier` is the current [`Steps::frontier`]: any `Host::Pending { ready_at }`
///   record with `ready_at <= frontier` drains back to `Host::Ready` before
///   claiming.
/// - `group_ready_at` (when `Some(at)` with `frontier < at`) defers every
///   lent `Host::Kept` record whose mapping covers steps `< at`
///   (`whole.from.step() < at`) into `Host::Pending { ready_at: at }` rather
///   than `Host::Claimed`, preventing conveyor `pread`s or scratch converts
///   from overwriting bytes still mapped to earlier live GPU steps.
/// - `extended` names sorted records added mid-group (after the prompt group
///   began taking hits in unleased `0..seeded_from`): any `Host::Kept` record
///   in `extended` whose mapping covers steps `< extended_ready_at` (when
///   `frontier < extended_ready_at`) is deferred into
///   `Host::Pending { ready_at: extended_ready_at }` instead of `Host::Claimed`.
#[derive(Clone, Copy, Debug)]
pub(in crate::experts) struct LeaseBarrier<'a> {
    pub frontier: Step,
    pub group_ready_at: Option<Step>,
    pub extended: &'a [u32],
    pub extended_ready_at: Option<Step>,
}

impl LeaseBarrier<'_> {
    /// No live GPU readers (idle or discrete `Placer::Tier`).
    pub const NONE: Self = Self {
        frontier: Step::MAX,
        group_ready_at: None,
        extended: &[],
        extended_ready_at: None,
    };

    /// Whether any live-reader barrier is currently active (suppressing CPU
    /// relocation into host-accessible bank records).
    pub fn has_live_readers(&self) -> bool {
        self.group_ready_at.is_some_and(|at| self.frontier < at)
            || (!self.extended.is_empty() && self.extended_ready_at.is_some_and(|at| self.frontier < at))
    }

    /// The `ready_at` step `frontier` must reach before `record` (mapped from
    /// `from`) may transition to `Host::Claimed`, or `None` when no live GPU
    /// step can still read it after unmapping from `scratch_group.first()`.
    pub fn defer_until(&self, record: u32, from: MapStep) -> Option<Step> {
        let mut ready_at = self.group_ready_at.filter(|&at| self.frontier < at && from.step() < at);
        if self.extended.binary_search(&record).is_ok() {
            if let Some(ext_at) = self.extended_ready_at.filter(|&at| self.frontier < at && from.step() < at) {
                ready_at = Some(ready_at.map_or(ext_at, |cur| cur.max(ext_at)));
            }
        }
        ready_at
    }
}

impl HostRecords {
    /// Grant scratch group `scratch_group` its lease, record by record:
    /// claim each lent record it does not yet hold, relocating hot kept
    /// experts out of `0..self.lent` into `self.lent..` (first into ready
    /// records, then—when `may_evict`—evicting strictly colder unheld kept
    /// records at `rank`) whenever `copy` provides host-accessible backing,
    /// before claiming each lent record. Whether it holds the whole lease
    /// ([`Self::leased`]).
    pub fn lease<K: Ord + Copy>(
        &mut self,
        scratch_group: ScratchGroup,
        rank: impl Rank<K>,
        may_evict: bool,
        copy: Option<&mut dyn FnMut(u32, u32) -> bool>,
    ) -> bool {
        self.lease_records(scratch_group, None, rank, may_evict, copy, LeaseBarrier::NONE).0
    }

    /// Grant scratch group `scratch_group` its lease of `target_records` (or
    /// all `0..self.lent` when `None`), relocating hot kept experts out of the
    /// target records into `self.lent..` before claiming them and leaving all
    /// unrequested records in `0..self.lent` resident and untouched.
    ///
    /// On `Resolution::BeforeStamp` (`Placer::Bank`), `barrier` ensures no
    /// record still readable by live GPU steps is CPU-relocated or marked
    /// `Host::Claimed` before those steps retire: instead it is unmapped from
    /// `scratch_group.first()` onward and placed in `Host::Pending { ready_at }`
    /// until `barrier.frontier >= ready_at`.
    ///
    /// Returns `(all_leased, unmapped)` where `unmapped` lists every expert
    /// unmapped without relocation (either evicted as a victim, deferred into
    /// `Host::Pending`, or dropped from a lent record that could not be
    /// relocated).
    pub fn lease_records<K: Ord + Copy>(
        &mut self,
        scratch_group: ScratchGroup,
        target_records: Option<&[u32]>,
        rank: impl Rank<K>,
        may_evict: bool,
        mut copy: Option<&mut dyn FnMut(u32, u32) -> bool>,
        barrier: LeaseBarrier<'_>,
    ) -> (bool, Vec<Staged>) {
        if self.resolution == Resolution::BeforeStamp {
            self.drain_pending(barrier.frontier);
        }
        // At group start (`may_evict`), claim up to `self.lent` (including any
        // bulk-prefill extension `[seeded_from, lent)`). Once tiers are active
        // (`!may_evict`), bound both full and partial leases to the permanently
        // lent core `[0, seeded_from)` so released/seeded extension records are
        // never re-claimed or evicted.
        let cap = if may_evict { self.lent } else { self.seeded_from };
        let records: Vec<u32> = match target_records {
            Some(subset) => subset.iter().copied().filter(|&r| r < cap).collect(),
            None => (0..cap).collect(),
        };
        if records.iter().all(|&r| self.is_claimed(r)) {
            return (self.leased_records(target_records), Vec::new());
        }
        let mut unmapped = Vec::new();
        let mut kept_in_lent = Vec::new();
        for &record in &records {
            match self.records[record as usize] {
                Host::Claimed => {}
                Host::Ready => self.set(record, Host::Claimed),
                Host::Kept(Whole { staged, kept, read, holds: 0, from, .. }) => {
                    if self.resolution == Resolution::BeforeStamp {
                        if let Some(ready_at) = barrier.defer_until(record, from) {
                            let unkept = self.unkeep(record);
                            self.unmap_from(unkept, record, Some(scratch_group.into()));
                            unmapped.push(unkept);
                            self.set(record, Host::Pending { ready_at });
                            continue;
                        }
                    }
                    kept_in_lent.push(((kept, rank(staged, read)), record));
                }
                Host::Kept(_)
                | Host::Answering(..)
                | Host::Graced { .. }
                | Host::Landing { .. }
                | Host::Seeding { .. }
                | Host::WritingBack { .. }
                | Host::Pending { .. } => {}
                Host::Absent => unreachable!("lent record {record} is a hole: the floor holds every lent record"),
            }
        }
        // On `Resolution::BeforeStamp` (`Placer::Bank`), CPU memcpy relocation
        // (`copy_fn` + `map_covering`) is only safe at group start (`may_evict`)
        // when no live GPU readers remain; mid-group (`!may_evict`) or while
        // earlier/live readers remain, suppress relocation by construction.
        let allow_copy = self.resolution != Resolution::BeforeStamp
            || (may_evict && !barrier.has_live_readers());
        if let Some(copy_fn) = copy.as_deref_mut().filter(|_| allow_copy && !kept_in_lent.is_empty()) {
            // Process hottest first so ready slots and coldest victims go to
            // the most valuable experts, with at most one copy per expert.
            kept_in_lent.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut ready: Vec<u32> = self.ready.range(self.lent..).copied().collect();
            let mut relocated = vec![false; kept_in_lent.len()];
            let mut unplaced = Vec::new();
            for (idx, &(hot_rank, src)) in kept_in_lent.iter().enumerate() {
                let mut placed = false;
                for pos in 0..ready.len() {
                    let dst = ready[pos];
                    if copy_fn(src, dst) {
                        ready.remove(pos);
                        self.relocate(src, dst, scratch_group);
                        relocated[idx] = true;
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    unplaced.push((idx, hot_rank, src));
                }
            }
            // Evicting a non-lent victim in `self.lent..` is only safe on a
            // full lease (`target_records.is_none()`): on a demand-derived
            // partial lease (`Some(subset)`), evicting a non-lent expert of
            // another stack can push that stack's miss count above the
            // fixed-point closure computed by `compute_lease_records` and force
            // a mid-group extension into live `Host::Kept` lent records.
            if !unplaced.is_empty() && may_evict && target_records.is_none() {
                let mut victims = (self.lent..self.extent())
                    .filter_map(|dst| match self.records[dst as usize] {
                        Host::Kept(Whole { staged, kept, read, holds: 0, .. }) => {
                            Some(((kept, rank(staged, read)), staged, dst))
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                victims.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mut victim_used = vec![false; victims.len()];
                for (idx, hot_rank, src) in unplaced {
                    for (pos, &(victim_rank, victim_staged, dst)) in victims.iter().enumerate() {
                        if victim_rank >= hot_rank {
                            break;
                        }
                        if victim_used[pos] {
                            continue;
                        }
                        if copy_fn(src, dst) {
                            victim_used[pos] = true;
                            self.unmap_from(victim_staged, dst, Some(scratch_group.into()));
                            unmapped.push(victim_staged);
                            self.set(dst, Host::Ready);
                            self.relocate(src, dst, scratch_group);
                            relocated[idx] = true;
                            break;
                        }
                    }
                }
            }
            for (idx, &(_, record)) in kept_in_lent.iter().enumerate() {
                if !relocated[idx] {
                    let staged = self.unkeep(record);
                    self.unmap_from(staged, record, Some(scratch_group.into()));
                    unmapped.push(staged);
                    self.set(record, Host::Claimed);
                }
            }
        } else {
            for (_, record) in kept_in_lent {
                let staged = self.unkeep(record);
                self.unmap_from(staged, record, Some(scratch_group.into()));
                unmapped.push(staged);
                self.set(record, Host::Claimed);
            }
        }
        (self.leased_records(target_records), unmapped)
    }

    /// Whether the prompt group holds every permanently lent record
    /// (`0..self.seeded_from`) claimed: its required core lease. Equals
    /// `self.claimed == self.lent as usize` when `seeded_from == lent`.
    pub fn leased(&self) -> bool {
        if self.seeded_from == self.lent {
            self.claimed == self.lent as usize
        } else {
            (0..self.seeded_from as usize).all(|r| self.records[r] == Host::Claimed)
        }
    }

    /// Whether every permanently lent core record (`< self.seeded_from`) in
    /// `target_records` (or all `0..self.seeded_from` when `None`) is currently
    /// `Host::Claimed`. Bulk-extension records in `[self.seeded_from, self.lent)`
    /// are opportunistic and may transition to `Host::Seeding` / `Host::Kept`
    /// once released at prompt end without breaking the lease.
    pub fn leased_records(&self, target_records: Option<&[u32]>) -> bool {
        match target_records {
            Some(subset) => subset.iter().all(|&r| r >= self.seeded_from || self.is_claimed(r)),
            None => self.leased(),
        }
    }

    /// The kept expert currently held in `record`, if any (used to compute the
    /// fixed-point closure of a demand-derived partial prompt lease).
    pub fn kept_at(&self, record: u32) -> Option<Staged> {
        match self.records.get(record as usize) {
            Some(Host::Kept(Whole { staged, .. })) => Some(*staged),
            _ => None,
        }
    }

    /// Whether the prompt group's lease holds `record` claimed.
    pub fn is_claimed(&self, record: u32) -> bool {
        self.records[record as usize] == Host::Claimed
    }

    /// Set the first seed-addressable record (`<= self.lent`), matching
    /// `ExpertBankPlan::seeded_from` when `[seeded_from, lent)` is a
    /// phase-aware bulk conveyor extension.
    pub fn set_seeded_from(&mut self, seeded_from: u32) {
        assert!(seeded_from <= self.lent, "seeded_from {seeded_from} exceeds lent {}", self.lent);
        self.seeded_from = seeded_from;
    }

    /// First record index a prompt group's seeds may address (`<= self.lent`).
    pub fn seeded_from(&self) -> u32 {
        self.seeded_from
    }

    /// Release idle bulk-extension records in `[self.seeded_from, self.lent)`
    /// from `Host::Claimed` back to `Host::Ready` so `seed_order` / `seed` can
    /// place prompt-end seeds in them without overlapping active readers.
    pub fn release_claimed_records(&mut self, records: &[u32]) {
        for &record in records {
            assert!(
                record >= self.seeded_from && record < self.lent,
                "release_claimed_records({record}) outside bulk extension [{}..{})",
                self.seeded_from,
                self.lent
            );
            if self.records[record as usize] == Host::Claimed {
                self.set(record, Host::Ready);
            }
        }
    }

    /// Reclaim any remaining unused `Host::Ready` records in the bulk-extension
    /// slice `[self.seeded_from, self.lent)` back to `Host::Claimed` after a
    /// layer's `seed_with`, leaving every `Host::Seeding` / `Host::Kept`
    /// record untouched and permanently excluded from the conveyor.
    pub fn reclaim_ready_extension(&mut self) {
        for record in self.seeded_from..self.lent {
            if self.records[record as usize] == Host::Ready {
                self.set(record, Host::Claimed);
            }
        }
    }

    /// The prompt group returns its lease empty: every lent record it
    /// claimed is ready, back in the capacity ([`Self::capacity`]).
    pub fn return_lease(&mut self) {
        for record in 0..self.lent {
            if self.records[record as usize] == Host::Claimed {
                self.set(record, Host::Ready);
            }
        }
    }

    /// The records a shrink may evict now, beside running steps or not, in
    /// the order it takes them: past the lent ones (the floor's, which the
    /// conveyor borrows), none in flight (a landing or a seed writes it, a
    /// copy reads it, a request's answer is outstanding at it, or a prompt
    /// group holds it); the ready ones first, then the graced, then the
    /// kept and unheld first in taking order at `rank`, so it keeps the
    /// most valuable where their bytes are.
    pub fn evictable<K: Ord + Copy>(&self, rank: impl Rank<K>) -> Vec<u32> {
        self.evictable_filtered(rank, false)
    }

    pub fn evictable_filtered<K: Ord + Copy>(&self, rank: impl Rank<K>, skip_protected: bool) -> Vec<u32> {
        let past_lent = |record: &u32| *record >= self.lent;
        let graced = self
            .graced
            .iter()
            .copied()
            .filter(past_lent)
            .filter(|&record| matches!(self.records[record as usize], Host::Graced { answer: None, .. }));
        let kept = self.taking_order(&rank, false, None, |record| {
            record >= self.lent && self.unheld(record) && !(skip_protected && self.layer_protected(record))
        });
        self.pending
            .iter()
            .copied()
            .filter(past_lent)
            .chain(self.ready.iter().copied().filter(past_lent))
            .chain(graced)
            .chain(kept)
            .collect()
    }

    /// Evict `records` ([`Self::evictable`] each): holes from now, nothing
    /// moved. The expert each keeps or was graced from is unmapped from
    /// step `until(staged)` on where given, else from the first step not
    /// yet begun, where its entry still names that record
    /// ([`LandingMap::unmap_from`]): the first step that may no longer read
    /// it, no later than the first step not yet begun, so the steps before
    /// it still read it where its bytes are until the store releases them
    /// behind them. Each evicted expert is lacked from now, landed again as
    /// any miss is.
    pub fn evict(&mut self, records: &[u32], until: impl Fn(Staged) -> Option<UnmapStep>) {
        for &record in records {
            assert!(record >= self.lent, "a shrink evicts lent record {record}");
            match self.records[record as usize] {
                Host::Ready | Host::Pending { .. } => {}
                Host::Kept(Whole { staged, holds: 0, .. }) | Host::Graced { whole: Whole { staged, .. }, answer: None, .. } => {
                    self.unmap_from(staged, record, until(staged));
                }
                other => panic!("a shrink evicts record {record}, holding {other:?}"),
            }
            self.set(record, Host::Absent);
        }
        // A demand's prepared victims may name an evicted record: none
        // stands, and the next claim prepares again.
        self.unprepare();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test's rank of an expert: the step that last read it, none never.
    type Score = Option<Step>;

    /// The reserve's turn on `tier` ([`HostRecords::refill_victims`] then
    /// [`HostRecords::refill`]) at `at`, a scratch-served group's lease
    /// out: whether it unmapped any.
    fn refill(tier: &mut HostRecords, reserve: usize, rank: impl Rank<Score>, at: &Unbegun) -> bool {
        tier.reserve = reserve;
        let victims = tier.refill_victims(rank, true);
        let unmapped = !victims.is_empty();
        tier.refill(victims, &Unbegun::lending_at(at.next()));
        unmapped
    }

    /// The streamed layers a test's park reads its order at.
    const LAYERS: usize = 4;

    /// Steps 1 to 1,000 begun, each a group of one run whole, none ended:
    /// what a test's device runs.
    fn played() -> Steps {
        let steps = Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new());
        steps.begin_through(1000);
        steps
    }

    /// The device parked at `point`, a step of a group of `steps` steps
    /// from `point.group` run whole, every step before a group of one:
    /// its park.
    fn park(point: Point, steps: u64) -> Park {
        let played = Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new());
        played.begin_through(point.group - 1);
        played.begin_group(steps, None);
        played.park(point, LAYERS)
    }
    use crate::experts::Words;
    use crate::experts::map::{MapView, StampedMap};
    use crate::experts::watcher::Steps;
    use magnitude_kernels::constants::MAP_WORDS;

    /// The experts of a tier's group where more than its records: every
    /// landing below may be demanded.
    const EXPERTS: usize = 64;

    /// A group of one layer of [`EXPERTS`] experts.
    const ONE: &[(usize, usize)] = &[(0, EXPERTS)];

    /// A point of decode step `sequence` at layer 0.
    fn at(sequence: Step) -> Point {
        Point::whole(sequence, 0, sequence)
    }

    /// `records` records of a group of `members` (layer, experts) of
    /// `layers` layers, of no device map.
    fn tier(records: u32, layers: usize, members: &[(usize, usize)], resolution: Resolution) -> HostRecords {
        HostRecords::new(records, layers, members.iter().map(|&(layer, experts)| (layer, experts, None)).collect(), resolution, (0, 0), inbound(layers))
    }

    /// The words of `layers` layers of [`EXPERTS`] experts, every one lacked.
    fn inbound(layers: usize) -> Arc<InboundTable> {
        Arc::new(InboundTable::new(&vec![EXPERTS; layers]))
    }

    /// The maps a tier's records write, as its readers read them: a host
    /// tier's plain words, or the one store's stamped map, its steps begun
    /// through 1,000 so an entry stored keeps the step it is stored from.
    enum Maps {
        Plain(Vec<Words>),
        Stamped(Vec<MapView>),
    }

    impl Maps {
        /// The record `staged`'s entry names for every step from now, none
        /// unmapped.
        fn held(&self, (layer, expert): Staged) -> Option<u32> {
            match self {
                Self::Plain(words) => u32::try_from(words[layer].load(expert)).ok(),
                Self::Stamped(views) => views[layer].held(expert).map(|record| record as u32),
            }
        }

        /// The record step `step` resolves `staged` to, a stamped map's.
        fn resolve(&self, (layer, expert): Staged, step: Step) -> Option<u32> {
            match self {
                Self::Plain(_) => unreachable!("a plain map holds no steps"),
                Self::Stamped(views) => views[layer].resolve(expert, step).map(|record| record as u32),
            }
        }
    }

    /// [`tier`], writing real maps: plain words where `resolution` reads
    /// after the store, else stamped.
    fn mapped(records: u32, layers: usize, members: &[(usize, usize)], resolution: Resolution) -> (HostRecords, Maps) {
        let steps = std::sync::Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(1000);
        mapped_on(steps, records, layers, members, resolution)
    }

    /// [`mapped`], a stamped map's entries stored from the first of
    /// `steps` not yet begun.
    fn mapped_on(steps: Arc<Steps>, records: u32, layers: usize, members: &[(usize, usize)], resolution: Resolution) -> (HostRecords, Maps) {
        let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&cpu);
        let mut maps = vec![None; layers];
        let mut plain = Vec::new();
        let mut stamped = Vec::new();
        for layer in 0..layers {
            match resolution {
                Resolution::AfterStore => {
                    let tensor = seismic::Tensor::shared(&charges, seismic::Element::i32(), &[EXPERTS as u64]).unwrap();
                    let words = Words::new(tensor, EXPERTS as u64, -1).unwrap();
                    plain.push(words.clone());
                    maps[layer] = Some(LandingMap::tier(words, steps.clone()));
                }
                Resolution::BeforeStamp => {
                    let tensor = seismic::Tensor::shared(&charges, seismic::Element::i32(), &[EXPERTS as u64, MAP_WORDS]).unwrap();
                    let map = StampedMap::new(Words::new(tensor, EXPERTS as u64 * MAP_WORDS, 0).unwrap());
                    stamped.push(map.view().clone());
                    maps[layer] = Some(LandingMap::Bank { map: std::sync::Arc::new(map), steps: steps.clone() });
                }
            }
        }
        let members = members.iter().map(|&(layer, experts)| (layer, experts, maps[layer].take())).collect();
        let tier = HostRecords::new(records, layers, members, resolution, (0, 0), inbound(layers));
        let maps = match resolution {
            Resolution::AfterStore => Maps::Plain(plain),
            Resolution::BeforeStamp => Maps::Stamped(stamped),
        };
        (tier, maps)
    }

    impl HostRecords {
        /// A claim of lacked `staged`: its grant, none where short.
        fn grant_of(&mut self, staged: Staged, keep: usize) -> Option<Grant> {
            match self.claim(staged, keep, Taking::Out, Refuses) {
                Claim::Taken(grant) => Some(grant),
                Claim::Short => None,
                Claim::Kept(_) | Claim::Landing => panic!("{staged:?} is not lacked"),
            }
        }

        /// A claim of lacked `staged`: the record taken, none where short.
        fn take(&mut self, staged: Staged, keep: usize) -> Option<u32> {
            self.grant_of(staged, keep).map(|grant| grant.record())
        }

        /// Land `staged`: claimed, its grant's map written, learned landed.
        fn land(&mut self, staged: Staged) -> u32 {
            let grant = self.grant_of(staged, 0).expect("a record for the landing");
            grant.map_at(0);
            self.landed(grant.record(), staged, None, Kept::Alone);
            grant.record()
        }

        /// A demand claim of lacked `staged` parked at `parked` in a group
        /// of `steps` steps, nothing read: the record taken and the expert
        /// whose record it unmapped, if one, none where short.
        fn reclaim(&mut self, staged: Staged, rank: impl Rank<Score>, parked: Point, steps: u64) -> Option<(u32, Option<Staged>)> {
            let kept = self.kept.clone();
            match self.claim_demand(staged, Demand::Lacked, rank, |_| false, &park(parked, steps)) {
                Claim::Taken(grant) => {
                    let unmapped = kept.into_iter().find(|&(_, record)| record == grant.record()).map(|(staged, _)| staged);
                    Some((grant.record(), unmapped))
                }
                Claim::Short => None,
                Claim::Kept(_) | Claim::Landing => panic!("{staged:?} is not lacked"),
            }
        }
    }

    /// A claim finds an expert where it is: kept, its record; landing, in
    /// flight; only a lacked one takes a record, so no two landings of one
    /// expert are ever in flight, and a failed one lacks it again.
    /// A posted read's word makes its expert landing to every other claim
    /// until a demand's claim of it takes a record (none waits while the
    /// tier has none); a posted read given up lacks it again.
    #[test]
    fn a_posted_read_holds_its_expert_until_its_record_is_claimed() {
        let inbound = inbound(1);
        let mut tier = HostRecords::new(1, 1, vec![(0, EXPERTS, None)], Resolution::AfterStore, (0, 0), inbound.clone());
        assert!(inbound.claim((0, 1)), "a lacked expert's word is claimed once");
        assert!(!inbound.claim((0, 1)), "and never twice");
        assert_eq!(tier.located((0, 1)), Located::Landing, "a posted read lands it");
        assert!(matches!(tier.claim((0, 1), 0, Taking::Out, Refuses), Claim::Landing), "a read ahead finds it landing");
        let Claim::Taken(grant) = tier.claim_demand((0, 1), Demand::Posted, reads(&[]), |_| false, &park(at(5), 1)) else { panic!("the one record is ready") };
        tier.landed(grant.record(), (0, 1), Some(5), Kept::Alone);
        assert_eq!(tier.located((0, 1)), Located::Kept(grant.record()));
        assert!(inbound.claim((0, 2)));
        assert!(matches!(tier.claim_demand((0, 2), Demand::Posted, reads(&[]), |_| false, &park(at(5), 1)), Claim::Short), "the kept record is the request's answer");
        tier.unposted((0, 2));
        assert_eq!(tier.located((0, 2)), Located::Lacked, "a posted read given up lacks it again");
        assert!(inbound.claim((0, 2)), "and the next read claims it");
    }

    #[test]
    fn a_claim_takes_a_record_only_for_a_lacked_expert() {
        let mut tier = tier(4, 1, ONE, Resolution::BeforeStamp);
        let record = tier.take((0, 1), 0).unwrap();
        assert!(matches!(tier.claim((0, 1), 0, Taking::Out, Refuses), Claim::Landing), "a second landing of it claims the first");
        assert!(matches!(tier.claim_demand((0, 1), Demand::Lacked, reads(&[]), |_| false, &park(at(1), 1)), Claim::Landing));
        tier.landed(record, (0, 1), None, Kept::Alone);
        assert!(matches!(tier.claim((0, 1), 0, Taking::Out, Refuses), Claim::Kept(kept) if kept == record));
        let other = tier.take((0, 2), 0).unwrap();
        tier.unlanded(other);
        assert_eq!(tier.located((0, 2)), Located::Lacked, "a failed landing lacks it again");
    }

    /// A demand's prepared victims are taken in taking order, each only
    /// while it still keeps the expert it was prepared with, unread by the
    /// parked step: one landed into since is passed over, and once none is
    /// left the claim falls back to the scan.
    #[test]
    fn a_demand_takes_its_prepared_victims_in_order_while_they_hold() {
        let mut records = tier(3, 1, ONE, Resolution::BeforeStamp);
        let [one, two, three] = [1, 2, 3].map(|expert| records.land((0, expert)));
        let ranked = [((0, 1), 5), ((0, 2), 1), ((0, 3), 3)];
        records.prepare_demand(reads(&ranked), 3, 5);
        assert!(!records.unprepared(5, 3), "prepared for current step with enough victims");
        assert!(records.unprepared(6, 1), "next step invalidates prepared victims immediately");
        let taken = |claim: Option<Claim>| match claim {
            Some(Claim::Taken(grant)) => Some(grant.record()),
            Some(_) => panic!("a lacked expert's claim takes a record or none"),
            None => None,
        };
        assert_eq!(taken(records.claim_prepared((0, 4), Demand::Lacked, |_| false, |_| false, &park(at(6), 1))), Some(two), "the least recently read first");
        assert_eq!(taken(records.claim_prepared((0, 5), Demand::Lacked, |record| record == three, |_| false, &park(at(6), 1))), Some(one), "the parked step's read passed over");
        assert_eq!(taken(records.claim_prepared((0, 6), Demand::Lacked, |_| false, |_| false, &park(at(6), 1))), None, "none left: the claim scans");
        let mut stale = tier(3, 1, ONE, Resolution::BeforeStamp);
        for expert in 1..=3 {
            stale.land((0, expert));
        }
        stale.prepare_demand(reads(&ranked), 1, 5);
        let Claim::Taken(grant) = stale.claim_demand((0, 4), Demand::Lacked, reads(&ranked), |_| false, &park(at(6), 1)) else { panic!("a kept record frees") };
        assert_eq!(grant.record(), two, "the scan takes the prepared victim first");
        assert_eq!(taken(stale.claim_prepared((0, 5), Demand::Lacked, |_| false, |_| false, &park(at(6), 1))), None, "a victim taken since is passed over");
    }

    /// A shrink leaves no prepared victim behind: a claim in the same step
    /// prepares again and takes a record the tier still has, never one the
    /// shrink evicted.
    #[test]
    fn a_claim_after_a_shrink_takes_no_victim_prepared_before_it() {
        let mut records = tier(3, 1, ONE, Resolution::BeforeStamp);
        for expert in 1..=3 {
            records.land((0, expert));
        }
        let ranked = [((0, 1), 5), ((0, 2), 1), ((0, 3), 3)];
        records.prepare_demand(reads(&ranked), 3, 5);
        assert!(!records.unprepared(5, 3), "prepared for current step with enough victims");
        assert!(records.unprepared(6, 1), "next step invalidates prepared victims immediately");
        let evicted = records.evictable(reads(&ranked));
        assert_eq!(evicted, [1, 2, 0], "the least ranked first: 2 (step 1), 3 (step 3), then 1 (step 5)");
        records.evict(&evicted[..2], |_| None);
        assert!(records.unprepared(5, 1), "the shrink's records want preparing again");
        assert_eq!(records.claim_prepared((0, 4), Demand::Lacked, |_| false, |_| false, &park(at(5), 1)).map(|_| ()), None, "no victim prepared before the shrink is taken");
        let Claim::Taken(grant) = records.claim_demand((0, 4), Demand::Lacked, reads(&ranked), |_| false, &park(at(5), 1)) else { panic!("the kept record frees") };
        assert_eq!(grant.record(), 0, "the tier's one record");
    }

    /// A demand at its park reclaims a kept record before it takes a ready
    /// one of the reserve's, which is the reads ahead's: a read ahead lands
    /// off any park, so only a ready record serves it, while the park frees
    /// its victim at once. A tier not yet full takes a ready record beyond
    /// the reserve, unmapping nothing; a demand the park leaves nothing to
    /// reclaim takes the reserve's rather than wait.
    #[test]
    fn a_demand_reclaims_at_its_park_and_leaves_the_reserve_to_reads_ahead() {
        let read = [((0, 1), 5), ((0, 2), 1), ((0, 3), 3)];
        let rank = reads(&read);
        let mut tier = tier(5, 1, ONE, Resolution::BeforeStamp);
        tier.reserve = 1;
        for (staged, _) in read {
            tier.land(staged);
        }
        let (_, unmapped) = tier.reclaim((0, 4), &rank, at(6), 1).expect("a ready record beyond the reserve");
        assert_eq!(unmapped, None, "not yet full: a ready record beyond the reserve, no expert unmapped");
        assert_eq!(tier.ready(), 1, "the tier at its reserve");
        let (_, unmapped) = tier.reclaim((0, 5), &rank, at(6), 1).expect("a kept record the park frees");
        assert_eq!(unmapped, Some((0, 2)), "the least read kept record reclaimed");
        assert_eq!(tier.ready(), 1, "the reserve's ready record left");
        let Claim::Taken(ahead) = tier.claim((0, 6), 0, Taking::Ahead, Refuses) else { panic!("a read ahead takes the reserve's ready record") };
        tier.unlanded(ahead.record());
        let Some(Claim::Taken(prepared)) = tier.claim_prepared((0, 7), Demand::Lacked, |_| true, |_| false, &park(at(6), 1)) else {
            panic!("no victim prepared: the reserve's ready record, with no scan")
        };
        assert_eq!(prepared.record(), ahead.record());
        tier.unlanded(prepared.record());
        let Claim::Taken(scanned) = tier.claim_demand((0, 7), Demand::Lacked, &rank, |_| true, &park(at(6), 1)) else {
            panic!("every kept record read by the parked step: the reserve's ready record")
        };
        assert_eq!(scanned.record(), ahead.record());
    }

    /// The ranking of experts last read at `reads`, each (expert, step);
    /// none read never.
    fn reads(reads: &[(Staged, Step)]) -> impl Fn(Staged, Option<Step>) -> Score + '_ {
        move |staged, _| reads.iter().find(|&&(read, _)| read == staged).map(|&(_, step)| step)
    }

    /// A read ahead's landing keeps its record the reserve's until it ends:
    /// the reserve unmaps nothing for it in flight, so one that ends
    /// unlanded (a hint withdrawn unread) leaves the tier at its reserve,
    /// with no record beyond it for a claim to take, and one that lands
    /// takes its record from the reserve, which then unmaps one more.
    #[test]
    fn a_read_aheads_landing_holds_its_record_in_the_reserve_until_it_ends() {
        let read = [((0, 1), 3), ((0, 2), 2), ((0, 3), 1)];
        let rank = reads(&read);
        let (mut tier, _maps) = mapped(4, 1, ONE, Resolution::AfterStore);
        for (staged, _) in read {
            tier.land(staged);
        }
        assert!(!tier.takes(1), "three kept and one ready: the tier is at its reserve of one");
        let Claim::Taken(failing) = tier.claim((0, 4), 0, Taking::Ahead, Refuses) else { panic!("a read ahead takes the ready record") };
        let failing = failing.record();
        assert!(!refill(&mut tier, 1, &rank, &Unbegun::at(2)), "the landing's record is the reserve's");
        tier.unlanded(failing);
        assert!(!tier.takes(1), "a landing that ends unlanded leaves nothing beyond the reserve");
        let Claim::Taken(landing) = tier.claim((0, 5), 0, Taking::Ahead, Refuses) else { panic!("a read ahead takes the ready record") };
        let landing = landing.record();
        tier.landed(landing, (0, 5), Some(2), Kept::Alone);
        assert!(refill(&mut tier, 1, &rank, &Unbegun::at(2)), "the landed record leaves the reserve");
        assert!(tier.retire(at(2), &played()));
        assert_eq!(tier.ready(), 1);
        assert!(!tier.takes(1));
    }

    /// A tier with a record for every expert of its group lands every
    /// expert and keeps no reserve: a claim takes a record while one more
    /// lacked expert than the reserve would remain, the last ones too, and
    /// the reserve unmaps nothing once it lacks none; lacking one again,
    /// one record ready covers it, and a claim may land it there.
    #[test]
    fn a_tier_of_every_expert_lands_each_and_keeps_no_reserve() {
        let rank = reads(&[]);
        let mut tier = tier(3, 1, &[(0, 3)], Resolution::AfterStore);
        for expert in 0..3 {
            let record = tier.take((0, expert), 2).expect("a claim beyond a reserve of two takes the lacked ones' records");
            tier.landed(record, (0, expert), None, Kept::Alone);
        }
        assert!(tier.complete() && tier.lacked() == 0);
        assert!(!tier.takes(0), "no expert lacked");
        assert!(!refill(&mut tier, 2, &rank, &Unbegun::at(1)), "a complete tier keeps no reserve");
        assert!(tier.complete());
        // One dropped and its record grown back: lacking one, the reserve
        // is one record.
        let evicted = tier.evictable(&rank)[0];
        tier.evict(&[evicted], |_| None);
        tier.grow([evicted], 0);
        assert_eq!((tier.lacked(), tier.ready()), (1, 1));
        assert!(!refill(&mut tier, 2, &rank, &Unbegun::at(1)), "one record ready covers the one lacked");
        let lacked = (0..3).map(|expert| (0, expert)).find(|&staged| tier.located(staged) == Located::Lacked).expect("one lacked");
        assert!(tier.take(lacked, 2).is_some(), "a claim of the lacked one itself leaves nothing a demand could need");
        assert!(tier.lands(lacked) && !tier.takes(0), "nothing lacked beyond the landing");
    }

    /// A tier of four records of one group of layers 0 and 2, each of three
    /// experts, two of each landed, read by `resolution`, through its maps.
    fn landed_tier(resolution: Resolution) -> (HostRecords, Maps) {
        let (mut tier, maps) = mapped(4, 3, &[(0, 3), (2, 3)], resolution);
        for staged in [(0, 0), (0, 1), (2, 0), (2, 1)] {
            tier.land(staged);
        }
        (tier, maps)
    }

    /// One rule frees a record: once the device is past the last resolution
    /// that may name it. Parked at layer 1 of step 10, steps 11 and 12 begun
    /// behind it, a record the reserve unmapped while 12 was the latest
    /// begun is graced for every step before 13, so through its layer of
    /// 12. A stamped map holds it for every step before its stamp, so steps
    /// 10..=12 may still name it: unparked, it frees only past that point;
    /// at the park its entry is restamped from the first step that has not
    /// resolved its layer, so no resolution after the park names it and it
    /// frees there, unless the parked step resolved to it. A plain map's
    /// store is read by every later resolution, so it frees at the park
    /// unless the parked step resolved to it, with no restamp.
    #[test]
    fn a_record_frees_once_past_every_resolution_that_may_name_it() {
        let rank = reads(&[]);
        let parked = park(Point::whole(10, 1, 10), 1);
        let graced = |resolution| {
            let (mut tier, maps) = landed_tier(resolution);
            refill(&mut tier, 1, &rank, &Unbegun::at(13));
            let [record] = tier.graced[..] else { panic!("one record graced") };
            let Host::Graced { whole: Whole { staged, from, .. }, until, .. } = tier.records[record as usize] else { panic!("record {record} is graced") };
            assert_eq!((from, until), (MapStep::EVERY, 13), "graced for every step begun");
            (tier, maps, record, staged)
        };
        let (mut stamped, _, _, staged) = graced(Resolution::BeforeStamp);
        assert!(!stamped.retire(Point::whole(12, staged.0, 12), &played()), "step 12 may still name it");
        assert!(stamped.retire(Point::whole(13, 0, 13), &played()), "past step 12");
        let (mut stamped, maps, record, staged) = graced(Resolution::BeforeStamp);
        assert!(!stamped.release(&parked, |of| of == record), "the parked step resolved to it");
        let from = UnmapStep::from(parked.unresolved(staged.0)).step();
        assert_eq!(maps.resolve(staged, from - 1), Some(record), "still named below the restamp");
        assert!(stamped.release(&parked, |_| false));
        assert_eq!((maps.resolve(staged, from - 1), maps.resolve(staged, from)), (Some(record), None), "restamped from the first unresolved step");
        let (mut plain, maps, record, staged) = graced(Resolution::AfterStore);
        assert_eq!(maps.held(staged), None, "a plain unmapping is read by every later resolution");
        assert!(!plain.release(&parked, |of| of == record), "the parked step resolved to it");
        assert!(plain.release(&parked, |_| false), "no later resolution names it");
    }

    /// A reclaim, parked, unmaps from the first step whose resolution of the
    /// record's layer the device has not reached: a later layer of the
    /// parked step's group from the group's first step, its own layer from
    /// the step after it, an earlier layer from the group after; so every
    /// resolution that may name the record is before the park and it is
    /// ready at once.
    #[test]
    fn a_reclaim_unmaps_from_the_first_step_that_has_not_resolved_its_layer() {
        let rank = reads(&[]);
        let parked = Point::whole(10, 1, 10);
        let (mut tier, maps) = landed_tier(Resolution::BeforeStamp);
        let mut froms = std::collections::BTreeSet::new();
        // Each demand of a lacked expert reclaims a kept one, which is then
        // lacked, until every record lands one.
        let mut lacked = vec![(0, 2), (2, 2)];
        while let Some(staged) = lacked.pop() {
            if let Some((record, unmapped)) = tier.reclaim(staged, &rank, parked, 1) {
                assert_eq!(tier.landing.get(&staged), Some(&record), "ready at once, and taken");
                let unmapped = unmapped.expect("no record was ready: one unmapped");
                let from = (0..).find(|&step| maps.resolve(unmapped, step).is_none() && step > 0).expect("an unmapping");
                froms.insert((unmapped.0, from));
                lacked.push(unmapped);
            }
        }
        assert_eq!(froms.into_iter().collect::<Vec<_>>(), [(0, 11), (2, 10)]);
        // A group of steps 20..=23, parked at layer 1 of step 22.
        let wave = park(Point::whole(20, 1, 22), 4);
        assert_eq!([2, 1, 0].map(|layer| UnmapStep::from(wave.unresolved(layer)).step()), [20, 23, 24]);
    }

    /// A record held for a pull keeps its expert, mapped, and the reserve
    /// never unmaps it while held: the next in taking order is; released,
    /// it is unmapped in its place.
    #[test]
    fn a_held_record_is_never_unmapped() {
        let rank = reads(&[((0, 1), 3), ((0, 2), 5)]);
        let mut tier = tier(2, 1, ONE, Resolution::AfterStore);
        let first = tier.take((0, 1), 0).unwrap();
        let second = tier.take((0, 2), 0).unwrap();
        tier.landed(first, (0, 1), None, Kept::Alone);
        tier.landed(second, (0, 2), None, Kept::Alone);
        assert_eq!(tier.hold((0, 9)), None, "no record keeps (0, 9)");
        assert_eq!(tier.hold((0, 1)), Some(first));
        refill(&mut tier, 1, &rank, &Unbegun::at(8));
        assert!(tier.keeps((0, 1)) && !tier.keeps((0, 2)), "the held least recent is passed over");
        tier.retire(at(7), &played());
        refill(&mut tier, 2, &rank, &Unbegun::at(9));
        assert!(tier.keeps((0, 1)), "only the held record is kept, and stays");
        tier.unhold(first);
        refill(&mut tier, 2, &rank, &Unbegun::at(10));
        assert!(!tier.keeps((0, 1)), "released, it is unmapped");
    }

    /// A landing takes a ready record, leaving the demand reserve to a
    /// demand, and keeps its expert alone once landed; its record is mapped
    /// by its grant alone; a failed landing's record is ready again.
    #[test]
    fn a_landing_takes_a_ready_record_beyond_what_it_keeps() {
        let (mut tier, maps) = mapped(3, 1, ONE, Resolution::AfterStore);
        let grant = tier.grant_of((0, 5), 2).expect("one ready beyond a reserve of two");
        assert_eq!(grant.record(), 0, "the lowest ready");
        assert_eq!(tier.take((0, 6), 2), None, "the reserve is the demand's");
        assert_eq!(maps.held((0, 5)), None, "unmapped until its bytes are whole");
        grant.map();
        tier.landed(0, (0, 5), None, Kept::Alone);
        assert_eq!(maps.held((0, 5)), Some(0), "its grant mapped it");
        assert!(tier.keeps((0, 5)) && tier.holds_alone((0, 5)));
        assert_eq!(tier.alone(), [1]);
        let record = tier.take((0, 6), 0).unwrap();
        assert!(tier.lands((0, 6)));
        tier.unlanded(record);
        assert!(!tier.lands((0, 6)));
        assert_eq!(tier.ready(), 2, "a failed landing's record is ready again");
        assert_eq!(maps.held((0, 6)), None, "a failed landing maps nothing");
    }

    /// A grant maps its record once.
    #[test]
    #[should_panic(expected = "maps its record twice")]
    fn a_grant_maps_once() {
        let mut tier = tier(2, 1, ONE, Resolution::AfterStore);
        let grant = tier.grant_of((0, 5), 0).unwrap();
        grant.map();
        grant.map();
    }

    /// The reserve: kept records are unmapped in taking order (banked
    /// copies, which serve nothing the bank does not, then alone least
    /// recently read), each graced through its layer of
    /// the latest step begun, read where no step begins, and ready once the
    /// device is past that layer of that step, never before.
    #[test]
    fn the_reserve_unmaps_in_taking_order_and_grace_ends_past_the_step() {
        let read = [((0, 1), 9), ((0, 2), 4), ((0, 3), 7), ((0, 4), 2)];
        let rank = reads(&read);
        let (mut tier, maps) = mapped(4, 1, ONE, Resolution::AfterStore);
        for (staged, _) in read {
            tier.land(staged);
        }
        tier.banked((0, 4));
        // Two records: the banked (0, 4) first, then the alone read least
        // recently, (0, 2).
        refill(&mut tier, 2, &rank, &Unbegun::at(7));
        assert!(maps.held((0, 4)).is_none() && maps.held((0, 2)).is_none());
        assert!(maps.held((0, 1)).is_some() && maps.held((0, 3)).is_some());
        assert!(!tier.keeps((0, 4)) && !tier.keeps((0, 2)) && tier.keeps((0, 3)));
        assert_eq!(tier.ready(), 0);
        assert!(!refill(&mut tier, 2, &rank, &Unbegun::at(1)), "the graced records make the reserve");
        assert!(!tier.retire(at(6), &played()), "step 6 could still read them");
        assert!(tier.retire(at(7), &played()), "the device past layer 0 of step 6");
        assert_eq!(tier.ready(), 2);
        // Then the next alone, (0, 3), and (0, 1).
        refill(&mut tier, 4, &rank, &Unbegun::at(8));
        assert!(maps.held((0, 3)).is_none() && maps.held((0, 1)).is_none());
    }

    /// The tiers are disjoint: a copy of what the bank holds is given up
    /// once no copy reads it, unmapped from the first step not yet begun
    /// and ready once the device is past it there; one a copy still holds
    /// waits. A tier that covers its experts keeps its copies.
    #[test]
    fn a_tier_gives_up_what_the_bank_holds() {
        let (mut tier, maps) = mapped(3, 1, ONE, Resolution::AfterStore);
        tier.land((0, 1));
        tier.land((0, 2));
        tier.banked((0, 1));
        let held = tier.hold((0, 1)).unwrap();
        assert!(!tier.surrenders(), "a copy reads it");
        assert!(tier.surrender(&Unbegun::at(5)).is_empty());
        tier.unhold(held);
        assert!(tier.surrenders());
        assert_eq!(tier.surrender(&Unbegun::at(5)), [(0, 1)]);
        assert!(!tier.surrenders() && !tier.keeps((0, 1)) && tier.keeps((0, 2)));
        assert_eq!((maps.held((0, 1)), tier.graced()), (None, 1), "unmapped, graced for the steps that resolved it");
        assert!(tier.retire(at(5), &played()), "the device past layer 0 of step 4");
        assert_eq!(tier.ready(), 2);
        // A tier with a record for every expert gives up nothing.
        let mut covering = mapped(2, 1, &[(0, 2)], Resolution::AfterStore).0;
        covering.land((0, 1));
        covering.banked((0, 1));
        assert!(!covering.surrenders() && covering.surrender(&Unbegun::at(5)).is_empty() && covering.keeps((0, 1)));
    }

    #[test]
    fn a_tier_takes_back_a_graced_copy_the_bank_evicts() {
        let (mut tier, maps) = mapped(3, 1, ONE, Resolution::AfterStore);
        let record = tier.land((0, 1));
        tier.banked((0, 1));
        assert_eq!(tier.surrender(&Unbegun::at(5)), [(0, 1)]);
        assert_eq!((maps.held((0, 1)), tier.graced()), (None, 1));
        tier.evicted((0, 1), Some(4));
        assert_eq!((maps.held((0, 1)), tier.graced()), (Some(record), 0));
        assert!(tier.holds_alone((0, 1)));
        assert!(!tier.retire(at(5), &played()), "no grace is left to end");
        assert_eq!((tier.kept_record((0, 1)), tier.ready()), (Some(record), 2));
    }

    #[test]
    fn a_tier_holds_alone_nothing_the_bank_holds() {
        let (mut tier, maps) = mapped(2, 1, ONE, Resolution::AfterStore);
        let record = tier.land((0, 1));
        tier.copied((0, 1), 5);
        assert_eq!((tier.alone(), tier.copies().collect::<Vec<_>>()), (&[0][..], vec![((0, 1), 5)]));
        assert!(!tier.surrenders() && maps.held((0, 1)) == Some(record), "steps before the bank's entry read it");
        assert_eq!(tier.displaced(reads(&[]), 2), Some(Some((Kept::Alone, None))), "taken as one held alone");
        tier.evicted((0, 1), None);
        assert_eq!((tier.alone(), tier.copies().count()), (&[1][..], 0), "the bank gave it up");
        for kept in [Kept::Copied(5), Kept::Banked] {
            refill(&mut tier, 2, reads(&[]), &Unbegun::at(5));
            assert_eq!((tier.graced(), tier.alone()), (1, &[0][..]));
            tier.beside_bank((0, 1), kept);
            tier.answer(record, at(4));
            assert_eq!((maps.held((0, 1)), tier.alone()), (Some(record), &[0][..]), "a request takes back what the bank holds too");
            tier.evicted((0, 1), None);
            assert_eq!(tier.alone(), [1]);
        }
    }

    /// A landing displaces nothing while a ready record lies past the
    /// reserve; past a full one, it displaces the kept record the refill
    /// would unmap first, a banked copy before any held alone.
    #[test]
    fn a_landing_displaces_only_from_a_full_tier() {
        let rank = reads(&[((0, 1), 9), ((0, 2), 4)]);
        let mut tier = tier(4, 1, ONE, Resolution::AfterStore);
        tier.reserve = 1;
        tier.land((0, 1));
        tier.land((0, 2));
        assert_eq!(tier.displaced(&rank, tier.reserve()), None, "a ready record past the reserve");
        tier.land((0, 3));
        assert_eq!(tier.displaced(&rank, tier.reserve()), Some(Some((Kept::Alone, None))), "(0, 3), read never, ranks least");
        tier.banked((0, 1));
        assert_eq!(tier.displaced(&rank, tier.reserve()), Some(Some((Kept::Banked, Some(9)))), "a banked copy first");
    }

    /// The tier map follows what each record keeps whole; an eviction of a
    /// banked copy costs nothing, the tier holding it alone; the reserve
    /// takes what the ranking ranks least at the time it takes.
    #[test]
    fn the_tier_map_follows_what_records_keep() {
        let (mut tier, maps) = mapped(2, 2, &[(0, EXPERTS), (1, EXPERTS)], Resolution::AfterStore);
        let first = tier.land((1, 4));
        let second = tier.land((1, 5));
        tier.banked((1, 4));
        assert!(tier.keeps((1, 4)) && !tier.holds_alone((1, 4)));
        tier.evicted((1, 4), None);
        assert!(tier.holds_alone((1, 4)), "evicting a banked copy costs nothing: the tier holds it alone");
        // (1, 5), read in place at step 9, outranks (1, 4), read at 8.
        refill(&mut tier, 1, reads(&[((1, 4), 8), ((1, 5), 9)]), &Unbegun::at(10));
        assert_eq!((maps.held((1, 4)), maps.held((1, 5))), (None, Some(second)));
        assert_ne!(first, second);
    }

    /// A shrink keeps the most valuable records where they are: it evicts
    /// the empty first, then the kept first in taking order (a banked copy
    /// first of them), each evicted one unmapped and nothing moved, leaving
    /// holes; a
    /// growth backs a hole again, ready.
    #[test]
    fn a_host_tier_evicts_its_least_valuable_records_and_grows_ready() {
        let rank = reads(&[((0, 10), 8), ((0, 11), 2), ((0, 13), 2)]);
        let (mut tier, maps) = mapped(4, 1, ONE, Resolution::AfterStore);
        let grants = [13, 12, 11, 10].map(|expert| tier.grant_of((0, expert), 0).unwrap());
        assert_eq!(grants.each_ref().map(Grant::record), [0, 1, 2, 3], "each the lowest ready");
        for (grant, expert) in grants.iter().zip([13, 12, 11, 10]) {
            if expert != 12 {
                grant.map();
                tier.landed(grant.record(), (0, expert), None, Kept::Alone);
            }
        }
        tier.banked((0, 11));
        tier.unlanded(1);
        // Record 1 (empty), record 2 (banked), record 0 (alone, step 2),
        // then record 3 (alone, step 8).
        let order = tier.evictable(&rank);
        assert_eq!(order, [1, 2, 0, 3]);
        tier.evict(&order[..2], |_| None);
        assert_eq!(tier.records(), 2);
        assert!(tier.keeps((0, 10)) && tier.keeps((0, 13)) && !tier.keeps((0, 11)));
        assert_eq!([10, 11, 13].map(|expert| maps.held((0, expert))), [Some(3), None, Some(0)], "the kept stay where their bytes are");
        assert_eq!(tier.alone(), [2]);
        assert_eq!(tier.take((0, 12), 0), None, "a hole is never ready");
        tier.grow([1], 0);
        assert_eq!(tier.records(), 3);
        assert_eq!(tier.take((0, 12), 0), Some(1), "the grown record is ready");
        // Pending host growth stays out of `ready` until frontier >= ready_at
        // and remains cleanly evictable meanwhile.
        tier.grow([2], 5);
        assert_eq!(tier.records(), 4);
        assert_eq!(tier.take((0, 11), 0), None, "pending record must not be claimed before ready_at");
        assert!(!tier.drain_pending(4));
        assert!(tier.drain_pending(5));
        assert_eq!(tier.take((0, 11), 0), Some(2), "pending record becomes ready once frontier reaches ready_at");
    }

    /// A shrink never evicts a record in flight: a landing's record and one
    /// a copy holds stay where they are, and the rest are evicted around
    /// them; the landing lands where its claim took it, and once nothing is
    /// in flight, every record is evictable.
    #[test]
    fn a_host_tier_evicts_around_its_records_in_flight() {
        let rank = reads(&[((0, 9), 8), ((0, 10), 6)]);
        let (mut tier, maps) = mapped(6, 1, ONE, Resolution::AfterStore);
        let grants = [14, 13, 12, 11, 10, 9].map(|expert| tier.grant_of((0, expert), 0).unwrap());
        assert_eq!(grants.each_ref().map(Grant::record), [0, 1, 2, 3, 4, 5], "each the lowest ready");
        // Expert 14's read into record 0 fails, leaving it empty.
        tier.unlanded(0);
        for (grant, expert) in grants.iter().zip([14, 13, 12, 11, 10, 9]) {
            if expert != 12 && expert != 14 {
                grant.map();
                tier.landed(grant.record(), (0, expert), None, Kept::Alone);
            }
        }
        // Expert 12 lands into record 2, in flight; a copy holds expert
        // 11's record 3.
        assert_eq!(tier.hold((0, 11)), Some(3));
        // Record 0 (empty), record 1 (expert 13, never read), record 4
        // (step 6), record 5 (step 8): never 2 or 3.
        let order = tier.evictable(&rank);
        assert_eq!(order, [0, 1, 4, 5]);
        tier.evict(&order[..2], |_| None);
        assert_eq!([9, 10, 11, 13].map(|expert| maps.held((0, expert))), [Some(5), Some(4), Some(3), None]);
        assert!(tier.lands((0, 12)), "the landing is in flight where it was");
        grants[2].map();
        tier.landed(2, (0, 12), None, Kept::Alone);
        tier.unhold(3);
        assert_eq!(maps.held((0, 12)), Some(2));
        let mut order = tier.evictable(&rank);
        order.sort_unstable();
        assert_eq!(order, [2, 3, 4, 5], "nothing in flight");
    }

    /// A shrink beside running steps evicts what it chooses, moving
    /// nothing: each expert its records kept is lacked from then on and
    /// unmapped where its entry still names that record, from the step
    /// `until` gives it, the running chain's first step (900, steps begun
    /// through 1,000) or, for one the chain routed, the first step not yet
    /// begun. Steps before then still read it; none from then on does, no
    /// landing takes a hole, and a record in flight is never evicted.
    #[test]
    fn an_eviction_beside_running_steps_unmaps_from_the_step_each_expert_needs() {
        let (mut tier, maps) = mapped(6, 1, ONE, Resolution::BeforeStamp);
        let grants = [9, 10, 11, 12, 13, 14].map(|expert| tier.grant_of((0, expert), 0).unwrap());
        assert_eq!(grants.each_ref().map(Grant::record), [0, 1, 2, 3, 4, 5], "each the lowest ready");
        for (grant, expert) in grants.iter().zip([9, 10, 11, 12, 13, 14]) {
            if expert != 11 {
                grant.map_at(0);
                tier.landed(grant.record(), (0, expert), None, Kept::Alone);
            }
        }
        // Expert 11 lands into record 2, in flight: no shrink evicts it.
        assert!(!tier.evictable(reads(&[])).contains(&2), "a landing's record is in flight");
        grants[2].map_at(0);
        tier.landed(2, (0, 11), None, Kept::Alone);
        assert!(tier.evictable(reads(&[])).contains(&2), "nothing in flight");
        // Expert 13 the chain routed; 12 and 14 it did not.
        let (first, unbegun) = (900, 1001);
        tier.evict(&[3, 4, 5], |(_, expert)| (expert != 13).then_some(UnmapStep::at(first)));
        assert_eq!(tier.records(), 3);
        assert_eq!([9, 10, 11].map(|expert| maps.held((0, expert))), [Some(0), Some(1), Some(2)], "the rest kept where they are");
        for (expert, until) in [(12, first), (13, unbegun), (14, first)] {
            assert!(tier.kept_record((0, expert)).is_none(), "{expert} is lacked");
            assert!(maps.resolve((0, expert), until - 1).is_some(), "{expert} is read before step {until}");
            assert_eq!(maps.resolve((0, expert), until), None, "{expert} is read from no record from step {until}");
        }
        assert_eq!(tier.take((0, 12), 0), None, "no hole is ready");
    }

    /// The interleaving of `a_parked_requests_answered_record_is_never_taken_by_its_other_miss`
    /// (one record), played step by step: a request at step 5 misses two
    /// experts; the first's demand takes the one record and lands, its
    /// answer outstanding (the device has not read it yet); the reserve
    /// then unmaps it, and at the park the second miss demands a record.
    /// The answered record is the request's until the device is past it:
    /// unmapped, it is graced with its answer, so the park frees it not;
    /// no claim takes it, so the second miss finds none and waits; once the
    /// device is past the request it is free, which a later demand takes.
    #[test]
    fn a_requests_outstanding_answer_is_never_taken_by_its_other_miss() {
        let rank = reads(&[]);
        let request = at(5);
        let (mut tier, maps) = mapped(1, 1, ONE, Resolution::AfterStore);
        let Claim::Taken(first) = tier.claim_demand((0, 1), Demand::Lacked, &rank, |_| false, &park(request, 1)) else { panic!("the one record is ready") };
        first.map();
        tier.landed(first.record(), (0, 1), Some(5), Kept::Alone);
        assert!(matches!(tier.records[0], Host::Answering(_, past) if past == request), "an outstanding answer");
        assert!(!tier.claim_record_of_lent_free(), "no prompt group's claim takes it");
        refill(&mut tier, 1, &rank, &Unbegun::at(6));
        assert_eq!(maps.held((0, 1)), None, "the reserve unmaps it");
        assert!(matches!(tier.records[0], Host::Graced { answer: Some(answer), .. } if answer == request), "graced with its answer");
        assert!(!tier.release(&park(request, 1), |_| false), "its request's park frees it not");
        assert!(matches!(tier.claim_demand((0, 2), Demand::Lacked, &rank, |_| false, &park(request, 1)), Claim::Short), "the second miss waits");
        assert!(!tier.retire(request, &played()), "the device at the request still reads it");
        assert!(tier.retire(at(6), &played()), "past the request it is free");
        assert!(matches!(tier.claim_demand((0, 2), Demand::Lacked, &rank, |_| false, &park(at(6), 1)), Claim::Taken(_)), "then a later demand takes it");
    }

    /// A demand landing that ends once the device is past its request (its
    /// step ended with its wait expired) answers nothing: kept, not an
    /// outstanding answer, so a shrink may evict it.
    #[test]
    fn a_landing_past_its_request_is_kept_not_answering() {
        let mut tier = tier(2, 1, ONE, Resolution::AfterStore);
        let Claim::Taken(grant) = tier.claim_demand((0, 1), Demand::Lacked, reads(&[]), |_| false, &park(at(5), 1)) else { panic!("ready") };
        assert!(!tier.evictable(reads(&[])).contains(&0), "the landing is in flight");
        tier.retire(at(6), &played());
        tier.landed(grant.record(), (0, 1), Some(5), Kept::Alone);
        assert!(matches!(tier.records[0], Host::Kept(_)), "kept: the device is past its request");
        assert!(tier.evictable(reads(&[])).contains(&0), "nothing in flight");
    }

    /// A tier keeping an expert in a lent record is complete but not
    /// settled: a prompt group's claim of that record unmaps the expert
    /// mid-flight, so a step's route there may find it absent.
    #[test]
    fn a_tier_keeping_an_expert_in_a_lent_record_is_not_settled() {
        let mut tier = HostRecords::new(2, 1, vec![(0, 2, None)], Resolution::AfterStore, (1, 0), inbound(1));
        for expert in 0..2 {
            let Claim::Taken(grant) = tier.claim((0, expert), 0, Taking::Out, Refuses) else { panic!("a record is ready") };
            grant.map();
            tier.landed(grant.record(), (0, expert), None, Kept::Alone);
        }
        assert_eq!(tier.lacked(), 0, "every expert is kept");
        assert!(tier.complete() && !tier.settled(), "one is kept in the lent record");
        assert!(tier.lease(ScratchGroup::at(10, 1), |_, _| 0u64, false, None), "a scratch group's claim takes it");
        assert_eq!(tier.lacked(), 1, "and its expert is absent");
    }

    impl HostRecords {
        /// Whether a claim of record 0, made a lent one for the test, takes
        /// it.
        fn claim_record_of_lent_free(&mut self) -> bool {
            self.lent = 1;
            self.seeded_from = 1;
            let claimed = self.lease(ScratchGroup::at(5, 1), |_, _| 0u64, false, None);
            self.lent = 0;
            self.seeded_from = 0;
            claimed
        }
    }

    /// Giving up an outstanding answer's expert is an invariant violation.
    #[test]
    #[should_panic(expected = "gives up its expert from Answering")]
    fn an_outstanding_answer_never_gives_up_its_expert() {
        let mut tier = tier(1, 1, ONE, Resolution::AfterStore);
        let Claim::Taken(grant) = tier.claim_demand((0, 1), Demand::Lacked, reads(&[]), |_| false, &park(at(5), 1)) else { panic!("ready") };
        tier.landed(grant.record(), (0, 1), None, Kept::Alone);
        tier.unkeep(0);
    }

    /// A chain of steps 1 and 2 begun on `steps`, stopped before its layer
    /// `cut`, and a decode step cut in there: the decode step.
    fn cut_in(steps: &Steps, cut: usize) -> Step {
        assert_eq!(steps.begin_group(2, None), 1);
        steps.begin_group(1, Some((1, cut)))
    }

    /// The park of decode step `step` at `layer` of [`LAYERS`].
    fn parked_at(steps: &Steps, step: Step, layer: usize) -> Park {
        steps.park(steps.at(step, layer, LAYERS).point, LAYERS)
    }

    /// A stamped tier of `records` records of one group of every one of
    /// [`LAYERS`] layers, on `steps`, `kept` landed before any step (mapped
    /// from step 0, so a chain's steps resolve them).
    fn chain_tier(steps: &Arc<Steps>, records: u32, kept: &[Staged]) -> (HostRecords, Maps) {
        let members = (0..LAYERS).map(|layer| (layer, EXPERTS)).collect::<Vec<_>>();
        let (mut tier, maps) = mapped_on(steps.clone(), records, LAYERS, &members, Resolution::BeforeStamp);
        for &staged in kept {
            tier.land(staged);
        }
        (tier, maps)
    }

    /// A decode step cut in before a chain's layer 2 reuses, at the layers
    /// before, the records the chain has passed: the first a demand takes
    /// is the least ranked of them, though a record of layer 2 or 3 ranks
    /// below it. It never reuses, at layers 2 and 3, a record the chain may
    /// still resolve there: once those before are taken its demand is
    /// short, and every one of them still resolves for the chain's steps.
    /// Its landings are mapped from its own step on, so no chain step
    /// resolves them.
    #[test]
    fn a_cut_in_reuses_only_what_the_chain_has_passed() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        let decode = cut_in(&steps, 2);
        let kept = [(0, 1), (1, 1), (2, 1), (3, 1)];
        let (mut tier, maps) = chain_tier(&steps, 4, &kept);
        // The chain's layers rank least: a park that took by rank alone
        // would take them first.
        let rank = reads(&[((0, 1), 9), ((1, 1), 8), ((2, 1), 1), ((3, 1), 2)]);
        let park = parked_at(&steps, decode, 3);
        let mut taken = Vec::new();
        for expert in 10..12 {
            let kept = tier.kept.clone();
            let Claim::Taken(grant) = tier.claim_demand((3, expert), Demand::Lacked, &rank, |_| false, &park) else {
                panic!("a record the chain has passed frees")
            };
            taken.push(kept.into_iter().find(|&(_, record)| record == grant.record()).map(|(staged, _)| staged));
            grant.map();
            tier.landed(grant.record(), (3, expert), Some(decode), Kept::Alone);
            assert_eq!(maps.resolve((3, expert), 2), None, "no chain step resolves the step cut in's landing");
            assert!(maps.resolve((3, expert), decode + 1).is_some(), "the decode steps after it do");
        }
        assert_eq!(taken, [Some((1, 1)), Some((0, 1))], "layer 1's, then layer 0's");
        assert!(matches!(tier.claim_demand((3, 12), Demand::Lacked, &rank, |_| false, &park), Claim::Short), "no record the chain may resolve is taken");
        for staged in [(2, 1), (3, 1)] {
            let record = tier.kept_record(staged).expect("kept");
            assert!((1..=2).all(|step| maps.resolve(staged, step) == Some(record)), "{staged:?} resolves for the chain's steps");
        }
        // Graced by the reserve while the chain runs, its records past the
        // cut free at no park of the step cut in, and only once the
        // chain's passes there are past.
        let records = [(2, 1), (3, 1)].map(|staged| tier.kept_record(staged).expect("kept"));
        let graced = |tier: &HostRecords| records.iter().all(|&record| matches!(tier.records[record as usize], Host::Graced { .. }));
        assert!(steps.unbegun(|at| refill(&mut tier, 4, &rank, at)));
        assert!(graced(&tier));
        tier.release(&park, |_| false);
        assert!(graced(&tier), "the chain may still resolve them");
        assert!((1..=2).all(|step| maps.resolve((2, 1), step) == Some(records[0])), "unrestamped");
        tier.retire(steps.after(decode), &steps);
        assert!(graced(&tier), "the chain's passes at layers 2 and 3 still run");
        assert!(tier.retire(steps.after(1), &steps) && !graced(&tier), "past the chain");
    }

    /// A decode step cut in that demands an expert the reserve graced
    /// while a chain may still resolve it takes the graced record back as
    /// it was, mapped again from its own `from`: the chain's planned hits
    /// on it still resolve, and the decode steps after the cut-in resolve
    /// it too. Landing it anew would map it from the cut-in's park on and
    /// cut those hits off.
    #[test]
    fn a_cut_ins_demand_of_a_graced_expert_keeps_the_chains_planned_hits() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        let decode = cut_in(&steps, 2);
        let graced = (3, 1);
        let (mut tier, maps) = chain_tier(&steps, 6, &[(2, 1), graced]);
        let record = tier.kept_record(graced).expect("kept");
        assert!((1..=2).all(|step| maps.resolve(graced, step) == Some(record)), "the chain plans its hits at layer 3 on it");
        let ranked = [((2, 1), 9), (graced, 1)];
        let rank = reads(&ranked);
        assert!(steps.unbegun(|at| refill(&mut tier, 5, &rank, at)));
        let park = parked_at(&steps, decode, 3);
        let answered = if tier.located(graced) == Located::Lacked {
            let Claim::Taken(grant) = tier.claim_demand(graced, Demand::Lacked, &rank, |_| false, &park) else { panic!("a record for the cut-in's demand") };
            grant.map();
            tier.landed(grant.record(), graced, Some(decode), Kept::Alone);
            grant.record()
        } else {
            let Claim::Kept(kept) = tier.claim(graced, 0, Taking::Out, Refuses) else { panic!("its graced record holds it whole") };
            tier.answer(kept, park.point);
            kept
        };
        assert!((1..=2).all(|step| maps.resolve(graced, step) == Some(record)), "the chain's planned hits at layer 3 still resolve");
        assert_eq!(maps.resolve(graced, decode + 1), Some(answered), "the decode steps after the cut-in resolve it");
    }

    /// A decode step cut in never waits on its own pool: with every record
    /// but the pool's kept for the chain it runs inside, past the cut,
    /// each of a run of decode steps cut in at the cut misses its layer's
    /// choices at every layer, and every demand takes a record: the pool's
    /// or its own earlier landings', recycled. The chain's records stay
    /// mapped for it throughout, and no other landing takes the pool.
    #[test]
    fn a_cut_in_never_waits_on_its_own_pool() {
        const CHOICES: u32 = 2;
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        let first = cut_in(&steps, 1);
        let chain = [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2)];
        let (mut tier, maps) = chain_tier(&steps, chain.len() as u32 + CHOICES, &chain);
        tier.set_pool(CHOICES);
        assert_eq!(tier.take((0, 60), 0), None, "a claim leaves the pool");
        let rank = reads(&[]);
        let mut expert = 10;
        for decode in first..first + 4 {
            if decode > first {
                assert_eq!(steps.begin_group(1, Some((1, 1))), decode);
            }
            for layer in 0..LAYERS {
                let park = parked_at(&steps, decode, layer);
                assert!(park.cut_in());
                tier.release(&park, |_| false);
                for _ in 0..CHOICES {
                    let Claim::Taken(grant) = tier.claim_demand((layer, expert), Demand::Lacked, &rank, |_| false, &park) else {
                        panic!("decode step {decode}'s miss at layer {layer} waited on its pool")
                    };
                    grant.map();
                    tier.landed(grant.record(), (layer, expert), Some(decode), Kept::Alone);
                    expert += 1;
                }
            }
        }
        for staged in chain {
            let record = tier.kept_record(staged).expect("the chain's records are kept");
            assert!((1..=2).all(|step| maps.resolve(staged, step) == Some(record)), "{staged:?} resolves for the chain's steps");
        }
    }

    /// The prompt group's tier copy reads no landing of a decode step cut
    /// in during it: mapped past its every step, the cut-ins recycle it.
    /// It reads a landing no step read.
    #[test]
    fn a_prompt_group_copies_no_cut_ins_landing() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        let decode = cut_in(&steps, 1);
        let (mut tier, _) = chain_tier(&steps, 4, &[(2, 1)]);
        let park = parked_at(&steps, decode, 2);
        let Claim::Taken(grant) = tier.claim_demand((2, 5), Demand::Lacked, reads(&[]), |_| false, &park) else { panic!("ready") };
        assert!(!tier.serves((2, 5), 2), "landing for the step cut in");
        grant.map();
        tier.landed(grant.record(), (2, 5), Some(decode), Kept::Alone);
        assert!(!tier.serves((2, 5), 2) && tier.serves((2, 5), decode + 1), "kept for the decode steps alone");
        assert!(tier.serves((2, 1), 2), "the chain's landing serves it");
    }

    /// A read ahead's landing maps from the first step that has yet to
    /// resolve its layer where the device is known to be, as a park's
    /// landing does, not from the first step not yet begun: a queued pass,
    /// begun before the landing ends, hits it at the layer rather than park
    /// on bytes already landed. Before the device is known anywhere it maps
    /// from the first step begun.
    #[test]
    fn a_read_ahead_maps_from_the_first_step_yet_to_resolve_its_layer() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(10);
        let (mut tier, maps) = mapped_on(steps.clone(), 4, LAYERS, &[(0, EXPERTS), (1, EXPERTS), (2, EXPERTS)], Resolution::BeforeStamp);
        let Maps::Stamped(views) = maps else { unreachable!() };
        tier.grant_of((2, 1), 0).expect("a ready record").map();
        assert_eq!(views[2].from(1), 1, "known nowhere: from the first step begun");
        // The device is at step 7's layer 1: step 7 has yet to resolve
        // layer 2, and steps 8 to 10, begun, every layer.
        tier.retire(Point::whole(7, 1, 7), &steps);
        tier.grant_of((2, 3), 0).expect("a ready record").map();
        assert_eq!(views[2].from(3), 7, "from step 7, not from step 11, the first not yet begun");
        tier.grant_of((0, 3), 0).expect("a ready record").map();
        assert_eq!(views[0].from(3), 8, "step 7 resolved layer 0");
    }

    /// `lease()` relocates a hot expert out of `0..self.lent` into a `Ready`
    /// slot in `self.lent..` instead of evicting it, copying its bytes and
    /// updating its map entry from the scratch group's first step.
    #[test]
    fn lease_relocates_hot_expert_into_ready_slot_past_lent() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(5);
        let group_start = steps.begin_group(2, None);
        let scratch_group = ScratchGroup::at(group_start, 2);
        // 4 records total, bottom 2 lent (`0..2`), 2 past lent (`2..4`).
        let (mut tier, maps) = mapped_on(steps.clone(), 4, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        tier.lent = 2;
        let Maps::Stamped(views) = maps else { unreachable!() };
        // Place expert 7 in lent record 0 (hot, last read at step 5).
        tier.keep(0, (0, 7));
        let mut copied = Vec::new();
        let mut copy_fn = |src: u32, dst: u32| {
            copied.push((src, dst));
            true
        };
        assert!(tier.lease(scratch_group, |_, _| Some(5u64), true, Some(&mut copy_fn)));
        assert_eq!(copied, vec![(0, 2)], "hot expert in lent record 0 copied to ready record 2");
        assert!(tier.is_claimed(0) && tier.is_claimed(1), "both lent records claimed");
        assert_eq!(tier.kept_record((0, 7)), Some(2), "expert 7 kept in record 2");
        assert_eq!(views[0].resolve(7, group_start), Some(2), "map resolves expert 7 to record 2 for the prompt group");
    }

    /// Relocating a kept expert out of `0..self.lent` preserves its existing
    /// `MAP_FROM` coverage for steps begun before `scratch_group.first()`,
    /// including when `dst` is later evicted from `scratch_group.first()`.
    #[test]
    fn lease_relocate_preserves_earlier_map_from_coverage() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(4);
        // 4 records total, bottom 2 lent (`0..2`), 2 past lent (`2..4`).
        let (mut tier, maps) = mapped_on(steps.clone(), 4, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        tier.lent = 2;
        let Maps::Stamped(views) = maps else { unreachable!() };
        // Keep expert 7 in lent record 0 before step 5 (`earlier`) begins.
        tier.keep(0, (0, 7));
        let earlier = steps.begin_group(1, None);
        assert_eq!(views[0].resolve(7, earlier), Some(0));
        let group_start = steps.begin_group(2, None);
        let scratch_group = ScratchGroup::at(group_start, 2);
        let mut copied = Vec::new();
        let mut copy_fn = |src: u32, dst: u32| {
            copied.push((src, dst));
            true
        };
        assert!(tier.lease(scratch_group, |_, _| Some(5u64), true, Some(&mut copy_fn)));
        assert_eq!(copied, vec![(0, 2)]);
        assert!(views[0].from(7) <= earlier, "relocate must not shrink MAP_FROM past earlier steps");
        assert_eq!(views[0].resolve(7, earlier), Some(2), "step before the group still resolves the relocated expert");
        assert_eq!(views[0].resolve(7, group_start), Some(2), "the group resolves the relocated expert");
        // Evicting `dst` from `group_start` must still leave `earlier` able to read it.
        tier.evict(&[2], |_| Some(UnmapStep::from(scratch_group)));
        assert_eq!(views[0].resolve(7, earlier), Some(2), "step before the group still resolves after eviction");
        assert_eq!(views[0].resolve(7, group_start), None, "the group no longer resolves after eviction");
    }

    /// Speculative read-ahead (`Taking::Ahead`) never consumes lent records
    /// (`0..self.lent`), even when lent records are ready and `admit` would
    /// admit any victim.
    #[test]
    fn ahead_claim_never_consumes_lent_records() {
        struct Accepts;
        impl Admit for Accepts {
            type Key = ();
            fn rank(&self, _: Staged, _: Option<Step>) {}
            fn admits(&self, _: Kept, (): ()) -> bool {
                true
            }
        }
        let inbound = Arc::new(InboundTable::new(&[EXPERTS]));
        // 4 records total: 2 lent (`0..2`), 2 non-lent (`2..4`), reserve = 2.
        let mut tier = HostRecords::new(4, 1, vec![(0, EXPERTS, None)], Resolution::AfterStore, (2, 2), inbound);
        tier.keep(2, (0, 0));
        // One non-lent record (`3`) is still ready: Taking::Ahead takes it.
        let Claim::Taken(grant) = tier.claim((0, 1), 0, Taking::Ahead, Accepts) else {
            panic!("Taking::Ahead takes the remaining non-lent ready record");
        };
        assert_eq!(grant.record(), 3, "Taking::Ahead must take a non-lent record");
        // Now `2..4` are occupied and only lent records `0..2` are ready:
        // Taking::Ahead must return Short rather than consuming `0..2`.
        assert!(
            matches!(tier.claim((0, 2), 0, Taking::Ahead, Accepts), Claim::Short),
            "Taking::Ahead must never consume lent records 0..self.lent"
        );
        // Also verify lent records do not inflate `reserved` to bypass victim
        // admission when non-lent ready records <= `keep`.
        let inbound2 = Arc::new(InboundTable::new(&[EXPERTS]));
        let mut tier2 = HostRecords::new(6, 1, vec![(0, EXPERTS, None)], Resolution::AfterStore, (3, 2), inbound2);
        tier2.keep(3, (0, 0));
        tier2.keep(4, (0, 1));
        // Only 1 non-lent record (`5`) is ready (`<= keep = 1`), while 3 lent
        // records (`0..3`) are ready: `Refuses` must NOT be bypassed.
        assert!(
            matches!(tier2.claim((0, 2), 1, Taking::Ahead, Refuses), Claim::Short),
            "lent records must not count toward Taking::Ahead free headroom"
        );
    }

    /// When no `Ready` slot exists past `self.lent`, `lease()` with
    /// `may_evict = true` relocates a hot expert out of `0..self.lent` by
    /// evicting a strictly colder `Host::Kept` slot in `self.lent..`, and
    /// leaves strictly hotter slots in `self.lent..` untouched.
    #[test]
    fn lease_relocates_hot_expert_by_evicting_colder_slot_past_lent() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(20);
        let group_start = steps.begin_group(2, None);
        let scratch_group = ScratchGroup::at(group_start, 2);
        // 4 records total, bottom 2 lent (`0..2`), 2 past lent (`2..4`).
        let (mut tier, maps) = mapped_on(steps.clone(), 4, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        tier.lent = 2;
        let Maps::Stamped(views) = maps else { unreachable!() };
        // Lent zone: record 0 = cold (rank 1), record 1 = very hot (rank 100).
        // Past lent: record 2 = colder (rank 10), record 3 = hotter (rank 50).
        tier.keep(0, (0, 10));
        tier.keep(1, (0, 11));
        tier.keep(2, (0, 12));
        tier.keep(3, (0, 13));
        let rank = |staged: Staged, _: Option<Step>| match staged.1 {
            10 => 1u64,
            11 => 100u64,
            12 => 10u64,
            13 => 50u64,
            _ => 0u64,
        };
        let mut copied = Vec::new();
        let mut copy_fn = |src: u32, dst: u32| {
            copied.push((src, dst));
            true
        };
        assert!(tier.lease(scratch_group, rank, true, Some(&mut copy_fn)));
        // Only record 1 (expert 11, rank 100) relocates, evicting record 2 (expert 12, rank 10).
        // Record 0 (expert 10, rank 1) is colder than record 3 (rank 50), so it is evicted without copy.
        assert_eq!(copied, vec![(1, 2)]);
        assert_eq!(tier.kept_record((0, 11)), Some(2), "hot expert 11 relocated to record 2");
        assert_eq!(tier.kept_record((0, 13)), Some(3), "warm expert 13 preserved in record 3");
        assert_eq!(tier.kept_record((0, 12)), None, "colder expert 12 evicted");
        assert_eq!(tier.kept_record((0, 10)), None, "coldest expert 10 evicted");
        assert_eq!(views[0].resolve(11, group_start), Some(2));
        assert_eq!(views[0].resolve(12, group_start), None);
        assert_eq!(views[0].resolve(10, group_start), None);
        assert!(tier.is_claimed(0) && tier.is_claimed(1));
    }

    /// When `copy` declines a destination (e.g. a slab with an unsettled
    /// `AdoptFence` inside `NoBlockingAllocationGuard`), `lease()` skips that
    /// destination without unmapping a victim, relocates into a settled
    /// destination when available, and evicts cleanly when none is available.
    #[test]
    fn lease_skips_declined_destination_without_unmapping_victim() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(20);
        // 5 records total: bottom 2 lent (`0..2`), 3 past lent (`2..5`).
        let (mut tier, maps) = mapped_on(steps.clone(), 5, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        tier.lent = 2;
        let Maps::Stamped(views) = maps else { unreachable!() };
        // Lent: record 0 = hot (rank 100), record 1 = warm (rank 80).
        // Past lent: record 2 = coldest victim (rank 10, unsettled),
        //            record 3 = next coldest victim (rank 20, settled),
        //            record 4 = ready (unsettled).
        tier.keep(0, (0, 10));
        tier.keep(1, (0, 11));
        tier.keep(2, (0, 12));
        tier.keep(3, (0, 13));
        let group_start = steps.begin_group(2, None);
        let scratch_group = ScratchGroup::at(group_start, 2);
        let rank = |staged: Staged, _: Option<Step>| match staged.1 {
            10 => 100u64,
            11 => 80u64,
            12 => 10u64,
            13 => 20u64,
            _ => 0u64,
        };
        let mut copied = Vec::new();
        let mut copy_fn = |src: u32, dst: u32| {
            // Records 2 and 4 simulate slabs with unsettled AdoptFences.
            if dst == 2 || dst == 4 {
                return false;
            }
            copied.push((src, dst));
            true
        };
        assert!(tier.lease(scratch_group, rank, true, Some(&mut copy_fn)));
        assert_eq!(copied, vec![(0, 3)], "hot expert 10 skips unsettled ready 4 and victim 2, relocates into settled victim 3");
        assert_eq!(tier.kept_record((0, 10)), Some(3), "expert 10 relocated to settled victim 3");
        assert_eq!(tier.kept_record((0, 12)), Some(2), "unsettled victim 2 must NOT be unmapped when copy declines");
        assert_eq!(views[0].resolve(12, group_start), Some(2));
        assert_eq!(tier.kept_record((0, 13)), None, "settled victim 3 evicted to make room for expert 10");
        assert_eq!(tier.kept_record((0, 11)), None, "expert 11 evicted cleanly when no settled destination remained");
        assert!(tier.is_claimed(0) && tier.is_claimed(1));
    }

    /// `refill_victims` breaks ties by preferring records in `0..self.lent` so
    /// the lent zone stays cold between prefills.
    #[test]
    fn refill_victims_prefers_lent_zone_on_tied_ranks() {
        let inbound = Arc::new(InboundTable::new(&[EXPERTS]));
        let mut tier = HostRecords::new(4, 1, vec![(0, EXPERTS, None)], Resolution::AfterStore, (2, 1), inbound);
        // Fill all 4 records with tied rank; expert indices intentionally higher
        // in `0..lent` to prove `record < self.lent` beats `staged` tie-break.
        tier.keep(0, (0, 30));
        tier.keep(1, (0, 31));
        tier.keep(2, (0, 1));
        tier.keep(3, (0, 2));
        let victims = tier.refill_victims(|_, _| 10u64, false);
        assert_eq!(victims.len(), 1);
        assert!(victims[0].0 < 2, "tied victim chosen from 0..lent, got record {}", victims[0].0);
    }

    /// A demand-derived partial lease (`lease_records(Some(&subset))`) claims
    /// ONLY the requested records in `0..self.lent`, leaving all other records
    /// in `0..self.lent` `Host::Kept` and mapped, and `return_lease()` returns
    /// only the claimed subset to `Host::Ready` without disturbing resident
    /// experts in the unrequested lent records.
    #[test]
    fn partial_lease_claims_only_needed_records_and_keeps_rest_resident() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(20);
        let group_start = steps.begin_group(2, None);
        let scratch_group = ScratchGroup::at(group_start, 2);
        // 16 records total, all 16 holding resident mapped experts, bottom 12 lent (`0..12`).
        let (mut tier, maps) = mapped_on(steps.clone(), 16, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        let Maps::Stamped(views) = maps else { unreachable!() };
        for r in 0..16u32 {
            assert_eq!(tier.land((0, r as usize)), r);
        }
        tier.lent = 12;
        tier.seeded_from = 12;
        // Only 2 lent records (`0` and `5`) are needed for the prompt group.
        let subset = [0u32, 5u32];
        assert!(tier.lease_records(scratch_group, Some(&subset), |_, _| 0u64, false, None, LeaseBarrier::NONE).0);
        assert!(tier.leased_records(Some(&subset)), "requested subset is fully leased");
        assert!(!tier.leased(), "full 0..lent lease was not taken");
        assert_eq!(tier.claimed(), 2, "only the 2 requested records are claimed");
        assert!(tier.is_claimed(0) && tier.is_claimed(5));
        assert_eq!(tier.kept_record((0, 0)), None);
        assert_eq!(tier.kept_record((0, 5)), None);
        // All other 10 records in `0..12` remain resident and mapped for the prompt group!
        for r in (0..12u32).filter(|r| !subset.contains(r)) {
            assert!(!tier.is_claimed(r), "unrequested lent record {r} must not be claimed");
            assert_eq!(tier.kept_record((0, r as usize)), Some(r), "expert {r} remains resident in record {r}");
            assert_eq!(views[0].resolve(r as usize, group_start), Some(r as usize), "expert {r} stays mapped for the prompt group");
        }
        // Returning the lease frees only the 2 claimed records and leaves the 10 resident experts intact.
        tier.return_lease();
        assert_eq!(tier.claimed(), 0);
        assert_eq!(tier.ready(), 2);
        for r in (0..12u32).filter(|r| !subset.contains(r)) {
            assert_eq!(tier.kept_record((0, r as usize)), Some(r), "expert {r} still resident after return_lease");
        }
    }

    /// `hold_or_revive` revives a non-lent `Host::Graced` record back into
    /// `Host::Kept` (with `holds == 1` and re-mapped) so `serve_async_dma`
    /// never livelocks re-reading an expert from NVMe while `HostRecords::claim`
    /// answers `Claim::Kept` on the graced record; lent graced records are
    /// never revived.
    #[test]
    fn hold_or_revive_reclaims_non_lent_graced_record_and_skips_lent() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(5);
        let (mut tier, maps) = mapped_on(steps.clone(), 4, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        let Maps::Stamped(views) = maps else { unreachable!() };
        tier.lent = 1;
        // Land expert 10 into lent record 0 and expert 11 into non-lent record 1.
        tier.keep(0, (0, 10));
        tier.keep(1, (0, 11));
        // Grace both records at the next unbegun step (step 6).
        steps.unbegun(|at| {
            tier.refill(vec![(0, (0, 10)), (1, (0, 11))], at);
        });
        assert_eq!(tier.located((0, 10)), Located::Graced(0));
        assert_eq!(tier.located((0, 11)), Located::Graced(1));
        assert!(tier.serves((0, 11), 6) && !tier.serves((0, 10), 6));
        // Plain `hold` returns None while `claim` returns `Claim::Kept` — the
        // exact mismatch that previously livelocked `serve_async_dma`.
        assert_eq!(tier.hold((0, 11)), None);
        assert!(matches!(tier.claim((0, 11), 0, Taking::Out, Refuses), Claim::Kept(1)));
        // `hold_or_revive` revives non-lent record 1, re-maps it, and holds it.
        assert_eq!(tier.hold_or_revive((0, 11)), Some(1));
        assert_eq!(tier.located((0, 11)), Located::Kept(1));
        assert_eq!(views[0].resolve(11, 6), Some(1), "revived record is re-mapped for later steps");
        // Releasing the hold leaves it `Kept` and unheld.
        tier.unhold(1);
        assert_eq!(tier.kept_record((0, 11)), Some(1));
        // Lent graced record 0 is NOT revived.
        assert_eq!(tier.hold_or_revive((0, 10)), None);
        assert_eq!(tier.located((0, 10)), Located::Graced(0));
    }

    #[test]
    fn work_bound_displaced_for_mut_caches_across_1x_and_16x_records() {
        let measure = |n_records: u32, with_banked: bool| -> usize {
            let experts = (n_records as usize) + 256;
            let inbound = Arc::new(InboundTable::new(&[experts]));
            let mut tier = HostRecords::new(
                n_records,
                1,
                vec![(0, experts, None)],
                Resolution::BeforeStamp,
                (0, 1),
                inbound,
            );
            // Fill `n_records - 1` records (leaving 1 ready record for the reserve,
            // so every subsequent claim enters `displaced_for_mut`).
            for r in 0..(n_records - 1) {
                tier.keep(r, (0, r as usize));
                if with_banked && r % 4 == 0 {
                    tier.banked((0, r as usize));
                }
            }
            HOST_DISPLACED_SCANS.with(|c| c.set(0));
            // Simulate a 128-candidate Prefetch::derive / carryover / land_conveyed
            // burst where every candidate queries `displaced_for_mut` (rejected so
            // the reserve stays at 1 and all 128 candidates hit the cache).
            for i in 0..128usize {
                let staged = (0, (n_records as usize) + i);
                let claim = tier.claim(staged, 1, Taking::Ahead, (|s: Staged, _| s.1, |_, _| false));
                assert!(matches!(claim, Claim::Short));
            }
            HOST_DISPLACED_SCANS.with(|c| c.get())
        };

        for with_banked in [false, true] {
            let scans_1x = measure(64, with_banked);
            let scans_16x = measure(1024, with_banked);
            assert_eq!(scans_1x, 1, "expected 1 scan at 1x (banked={with_banked}), got {scans_1x}");
            assert_eq!(scans_16x, 1, "expected 1 scan at 16x (banked={with_banked}), got {scans_16x}");
        }
    }

    #[test]
    fn work_bound_pending_grow_drain_and_evicted_log_exact_across_1x_and_16x() {
        for n in [128u32, 2048] {
            let experts = (n as usize) + 32;
            let inbound = Arc::new(InboundTable::new(&[experts]));
            let mut tier = HostRecords::new(
                1,
                1,
                vec![(0, experts, None)],
                Resolution::BeforeStamp,
                (0, 1),
                inbound,
            );
            tier.grow(1..n, 7);
            assert_eq!(tier.pending.len(), (n - 1) as usize);
            assert!(tier.drain_pending(7));
            assert!(tier.pending.is_empty());
            assert_eq!(tier.ready(), n as usize);
            assert_eq!(tier.ready_past_lent, n as usize);
            // Verify every `list_pos` slot was reset to `u32::MAX` after swap-remove.
            assert!(tier.list_pos.iter().all(|&p| p == u32::MAX));
            // Verify `take_evicted` tracks only evicted experts.
            tier.keep(0, (0, 0));
            tier.keep(1, (0, 1));
            tier.clear_evicted();
            tier.evict(&[1], |_| None);
            assert_eq!(tier.take_evicted().expect("evicted log"), vec![(0, 1)]);
            assert_eq!(tier.take_evicted().expect("empty after drain"), Vec::new());
        }
    }

    /// Phase-aware bulk conveyor extension `[seeded_from, lent)`:
    /// 1. Boundary sentinels (`base_lent - 1` never seeded; `base_lent` excluded
    ///    while `Host::Claimed` and admitted immediately once released).
    /// 2. Delayed completion crossing the cut: a still-busy extension record
    ///    stays `Host::Claimed` (zero overwrite) while idle extension records
    ///    are released and seeded; `reclaim_ready_extension` reclaims only
    ///    unused `Host::Ready` records and leaves seeded slots untouched.
    /// 3. 1-place bypass: leasing `[0, base_lent)` leaves hot experts in
    ///    `[base_lent, wide_lent)` resident and untouched.
    /// 4. Request-2 reuse: retired seeds in `[base_lent, wide_lent)` survive
    ///    `return_lease()` as `Located::Kept` and are cleanly handled on Req 2.
    #[test]
    fn phase_aware_extension_loan_sentinels_boundary_delayed_completion_one_place_bypass_and_req2_reuse() {
        let base_lent: u32 = 2; // [0, 2): scratch + base conveyor
        let wide_lent: u32 = 4; // [2, 4): bulk conveyor extension
        let total: u32 = 6;     // [4, 6): always-unlent records
        let mut host = HostRecords::new(
            total,
            2,
            vec![(0, 8, None), (1, 8, None)],
            Resolution::BeforeStamp,
            (wide_lent, 0),
            inbound(2),
        );
        host.set_seeded_from(base_lent);
        assert_eq!(host.seeded_from(), base_lent);
        assert_eq!(host.lent(), wide_lent);

        let group1 = ScratchGroup::at(10, 2);
        let at = Unbegun::at(20);
        // Full bulk lease claims [0, 4).
        assert!(host.lease(group1, |_, _| 0u64, true, None));
        assert!(host.leased());
        assert!(host.is_claimed(base_lent - 1));
        assert!(host.is_claimed(base_lent));
        assert!(host.is_claimed(base_lent + 1));

        // While extension records [2, 4) are still Claimed, seed_order excludes
        // both boundary sentinel `base_lent - 1` (1) AND claimed `base_lent` (2).
        let order_while_claimed: Vec<u32> = host
            .seed_order(|_, _| 0u64, |_| false)
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        assert!(!order_while_claimed.contains(&(base_lent - 1)));
        assert!(!order_while_claimed.contains(&base_lent));
        assert!(!order_while_claimed.contains(&(base_lent + 1)));

        // Delayed completion crossing the cut: `base_lent` (2) still has an
        // active reader so only idle `base_lent + 1` (3) is released.
        host.release_claimed_records(&[base_lent + 1]);
        assert!(host.is_claimed(base_lent), "busy extension record stays Claimed (zero overwrite)");
        assert!(!host.is_claimed(base_lent + 1), "idle extension record released to Ready");
        let order_partial: Vec<u32> = host
            .seed_order(|_, _| 0u64, |_| false)
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        assert!(!order_partial.contains(&(base_lent - 1)), "sentinel base_lent-1 never seedable");
        assert!(!order_partial.contains(&base_lent), "busy extension slot not seedable");
        assert!(order_partial.contains(&(base_lent + 1)), "released extension slot immediately seedable");

        // Seed expert (0, 5) into released extension slot `base_lent + 1` (3).
        assert!(host.seed((0, 5), base_lent + 1, group1).is_none());
        // Core lease `[0, base_lent)` remains satisfied (`leased() == true`)
        // even after extension slot `base_lent + 1` moved to `Host::Seeding`.
        assert!(host.leased());
        // Delayed reader on `base_lent` (2) now completes and is released,
        // then reclaimed as unused Ready without disturbing seeded slot 3.
        host.release_claimed_records(&[base_lent]);
        host.reclaim_ready_extension();
        assert!(host.is_claimed(base_lent), "unused Ready extension slot reclaimed to Claimed");
        assert!(!host.is_claimed(base_lent + 1), "seeded slot stays protected from conveyor");

        // End prompt group 1 & retire seed into `Host::Kept`.
        host.return_lease();
        assert!(host.seeded(base_lent + 1, (0, 5), 11, true, &at));
        assert_eq!(host.located((0, 5)), Located::Kept(base_lent + 1));

        // 1-place bypass on Request 2: leasing `[0, base_lent)` leaves hot
        // expert (0, 5) in `[base_lent, wide_lent)` resident and untouched!
        let group2 = ScratchGroup::at(30, 1);
        let core_subset: Vec<u32> = (0..base_lent).collect();
        let (ok, unmapped) = host.lease_records(group2, Some(&core_subset), |_, _| 0u64, true, None, LeaseBarrier::NONE);
        assert!(ok);
        assert!(unmapped.is_empty());
        assert_eq!(
            host.located((0, 5)),
            Located::Kept(base_lent + 1),
            "1-place bypass must preserve hot expert in [base_lent, wide_lent)"
        );
        host.return_lease();
        assert_eq!(host.located((0, 5)), Located::Kept(base_lent + 1));
    }

    /// Partial host-record leases (`Some(&subset)`) that include records in the
    /// bulk conveyor extension `[seeded_from, lent)`:
    /// 1. At group start (`may_evict = true`), `lease_records` claims both the
    ///    core (`< seeded_from`) and extension (`[seeded_from, lent)`) records
    ///    in `subset`.
    /// 2. After `release_claimed_records` -> `seed` (`Host::Seeding`) ->
    ///    `reclaim_ready_extension`, `leased_records(Some(&subset))` stays
    ///    `true` (extension records are opportunistic and bounded to
    ///    `seeded_from`, never deadlocking subsequent passes).
    /// 3. Subsequent mid-group `lease_records(..., Some(&subset), ..., may_evict = false, ...)`
    ///    neither blocks on `Host::Seeding` nor evicts a committed `Host::Kept`
    ///    seed in `[seeded_from, lent)`.
    #[test]
    fn partial_lease_with_extension_bounds_leased_check_and_mid_group_reclaim_to_seeded_from() {
        let base_lent: u32 = 2; // [0, 2): permanently lent core
        let wide_lent: u32 = 4; // [2, 4): bulk conveyor extension
        let total: u32 = 6;     // [4, 6): always-unlent records
        let mut host = HostRecords::new(
            total,
            2,
            vec![(0, 8, None), (1, 8, None)],
            Resolution::BeforeStamp,
            (wide_lent, 0),
            inbound(2),
        );
        host.set_seeded_from(base_lent);

        let group1 = ScratchGroup::at(10, 4);
        let at = Unbegun::at(20);
        // Demand-derived partial subset covering core record 0 and extension records 2, 3
        // (leaving core record 1 unrequested).
        let partial_subset = [0u32, base_lent, base_lent + 1];

        // 1. Initial group-start lease (`may_evict = true`) claims core + extension records in subset.
        let (ok, unmapped) =
            host.lease_records(group1, Some(&partial_subset), |_, _| 0u64, true, None, LeaseBarrier::NONE);
        assert!(ok);
        assert!(unmapped.is_empty());
        assert!(host.is_claimed(0));
        assert!(!host.is_claimed(1), "unrequested core record stays unclaimed");
        assert!(host.is_claimed(base_lent));
        assert!(host.is_claimed(base_lent + 1));
        assert!(host.leased_records(Some(&partial_subset)));

        // 2. Prompt-end release + seed into extension record `base_lent + 1` (Host::Seeding)
        //    and reclaim of unused extension record `base_lent` (Host::Ready -> Host::Claimed).
        host.release_claimed_records(&[base_lent, base_lent + 1]);
        assert!(host.seed((0, 5), base_lent + 1, group1).is_none());
        host.reclaim_ready_extension();
        assert!(host.is_claimed(base_lent), "unused Ready extension record reclaimed");
        assert!(!host.is_claimed(base_lent + 1), "seeding extension record stays un-reclaimed");
        assert!(
            host.leased_records(Some(&partial_subset)),
            "partial lease must stay satisfied once extension record moves to Host::Seeding"
        );

        // 3. Mid-group `lease_records(..., may_evict = false)` must not block on Host::Seeding.
        let (ok_seeding, unmapped_seeding) =
            host.lease_records(group1, Some(&partial_subset), |_, _| 0u64, false, None, LeaseBarrier::NONE);
        assert!(ok_seeding, "mid-group partial lease must not block on Host::Seeding in extension");
        assert!(unmapped_seeding.is_empty());
        assert!(!host.is_claimed(base_lent + 1));

        // 4. Even after the seed commits to `Host::Kept` in `[seeded_from, lent)`,
        //    mid-group `lease_records(..., may_evict = false)` must keep it resident and untouched.
        assert!(host.seeded(base_lent + 1, (0, 5), 11, true, &at));
        assert_eq!(host.located((0, 5)), Located::Kept(base_lent + 1));
        assert!(host.leased_records(Some(&partial_subset)));

        let (ok_kept, unmapped_kept) =
            host.lease_records(group1, Some(&partial_subset), |_, _| 0u64, false, None, LeaseBarrier::NONE);
        assert!(ok_kept, "mid-group partial lease must succeed without reclaiming Kept seed");
        assert!(unmapped_kept.is_empty(), "committed extension seed must never be evicted");
        assert_eq!(
            host.located((0, 5)),
            Located::Kept(base_lent + 1),
            "committed extension seed remains Host::Kept"
        );
    }

    #[test]
    fn unkept_names_every_owned_expert_outside_the_unlent_records() {
        let mut host = HostRecords::new(8, 2, vec![(0, 4, None), (1, 4, None)], Resolution::BeforeStamp, (2, 0), inbound(2));
        for (record, staged) in [(0, (0, 0)), (2, (0, 1)), (3, (1, 2))] {
            host.keep(record, staged);
        }
        let unkept = |host: &HostRecords| host.unkept().collect::<Vec<_>>();
        assert_eq!(unkept(&host), [(0, 2), (0, 3), (1, 0), (1, 1), (1, 3), (0, 0)], "a lent record keeps its expert only until a lease");
        host.restrict_owned_experts(|layer, _expert| layer == 0);
        assert_eq!(unkept(&host), [(0, 2), (0, 3), (0, 0)]);
    }

    #[test]
    fn restrict_owned_experts_filters_lacking_and_updates_covers() {
        // Two layers with 8 experts each = 16 total; 10 records with 2 lent -> 8 unlent slots.
        // Without ownership filtering: 8 < 16 -> covers() is false.
        // With EP rank owning experts [4..8) on both layers (8 owned experts): 8 >= 8 -> covers() is true.
        let mut host = HostRecords::new(
            10,
            2,
            vec![(0, 8, None), (1, 8, None)],
            Resolution::BeforeStamp,
            (2, 0),
            inbound(2),
        );
        assert!(!host.covers(), "unfiltered 16 experts do not fit in 8 unlent records");

        host.restrict_owned_experts(|_layer, expert| (4..8).contains(&expert));
        assert!(host.covers(), "8 owned experts fit in 8 unlent records");
        let lacking: Vec<Staged> = host.lacking_unskipped(|_| false).collect();
        assert_eq!(
            lacking,
            vec![(0, 4), (0, 5), (0, 6), (0, 7), (1, 4), (1, 5), (1, 6), (1, 7)],
            "lacking must contain only owned experts"
        );
    }

    #[test]
    fn restrict_owned_experts_handles_kept_and_landing_entries_without_panicking() {
        // Case A: whole-bank load (`keep_homes()` + `POLICY_WHOLE` protected layers)
        // followed by `restrict_owned_experts` (P >= 2 streamed EP load).
        let mut whole = HostRecords::new(
            10,
            2,
            vec![(0, 4, None), (1, 4, None)],
            Resolution::BeforeStamp,
            (2, 0),
            inbound(2),
        );
        whole.bind_protected_layers(Arc::from([AtomicBool::new(true), AtomicBool::new(true)]));
        for layer in 0..2 {
            for expert in 0..4 {
                whole.keep((2 + layer * 4 + expert) as u32, (layer, expert));
            }
        }
        assert!(whole.complete());
        whole.restrict_owned_experts(|_layer, expert| (2..4).contains(&expert));
        assert_eq!(whole.experts(), 4, "whole bank tracks only owned experts after restriction");
        assert_eq!(whole.lacked(), 0, "all owned experts are already kept");
        assert!(whole.complete(), "whole bank stays complete");
        assert!(whole.covers(), "whole bank covers owned experts");

        // Case B: partial bank where unowned and owned experts are already kept or
        // in-flight landing when `restrict_owned_experts` runs.
        let mut partial = HostRecords::new(
            10,
            2,
            vec![(0, 4, None), (1, 4, None)],
            Resolution::BeforeStamp,
            (2, 0),
            inbound(2),
        );
        let Claim::Taken(kept_unowned) = partial.claim_unconditional((0, 0), Taking::Ahead) else {
            panic!("claim unowned kept");
        };
        partial.landed(kept_unowned.record(), (0, 0), None, Kept::Alone);
        let Claim::Taken(kept_owned) = partial.claim_unconditional((0, 2), Taking::Ahead) else {
            panic!("claim owned kept");
        };
        partial.landed(kept_owned.record(), (0, 2), None, Kept::Alone);
        let Claim::Taken(landing_unowned) = partial.claim_unconditional((1, 0), Taking::Ahead) else {
            panic!("claim unowned landing");
        };
        let Claim::Taken(landing_owned) = partial.claim_unconditional((1, 2), Taking::Ahead) else {
            panic!("claim owned landing");
        };

        partial.restrict_owned_experts(|_layer, expert| (2..4).contains(&expert));
        assert_eq!(partial.experts(), 4, "4 owned experts across 2 layers");
        assert!(partial.covers(), "8 unlent records cover 4 owned experts");
        assert_eq!(
            partial.lacking_unskipped(|_| false).collect::<Vec<_>>(),
            vec![(0, 3), (1, 3)],
            "lacking must contain only owned experts not already kept or landing"
        );
        assert_eq!(
            partial.located((0, 0)),
            Located::Lacked,
            "idle unowned kept record must be released immediately"
        );
        assert_eq!(partial.located((0, 2)), Located::Kept(kept_owned.record()));
        assert_eq!(partial.located((1, 0)), Located::Landing);
        assert_eq!(partial.located((1, 2)), Located::Landing);

        // In-flight unowned landing finishing after restriction must release its
        // slot cleanly without re-entering `lacking`.
        partial.landed(landing_unowned.record(), (1, 0), None, Kept::Alone);
        assert_eq!(partial.located((1, 0)), Located::Lacked);
        assert_eq!(partial.lacked(), 2);

        // In-flight owned landing finishing after restriction stays kept.
        partial.landed(landing_owned.record(), (1, 2), None, Kept::Alone);
        assert_eq!(partial.located((1, 2)), Located::Kept(landing_owned.record()));
        assert_eq!(partial.lacked(), 2);

        // Clearing restriction restores all unkept experts to `lacking`.
        partial.restrict_owned_experts(|_, _| true);
        assert_eq!(partial.experts(), 8);
        assert_eq!(partial.lacked(), 6);
    }

    #[test]
    fn reclaim_victims_for_scratch_dma_never_evicts_complete_settled_tier() {
        // 1 layer with 4 experts, 6 records with 2 lent -> 4 unlent records.
        // Once all 4 experts are kept outside `0..2`, the host tier is complete
        // and settled (`POLICY_RESOLVED == 1`). Claiming the 2 lent records
        // leaves `ready == 0 <= pool`, which previously tricked
        // `reclaim_victims_for_scratch_dma` into evicting kept experts mid-flight
        // and tripping the `POLICY_RESOLVED == 0` invariant on the next decode.
        let mut host = HostRecords::new(
            6,
            2,
            vec![(0, 4, None)],
            Resolution::BeforeStamp,
            (2, 0),
            inbound(1),
        );
        for expert in 0..4 {
            let Claim::Taken(grant) = host.claim_unconditional((0, expert), Taking::Ahead) else {
                panic!("expected unconditional claim for expert {expert}");
            };
            host.landed(grant.record(), (0, expert), Some(1), Kept::Alone);
        }
        assert_eq!(host.lacked(), 0);
        assert!(host.settled(), "all experts kept outside 0..lent");
        let (ok, unmapped) = host.lease_records(ScratchGroup::at(2, 1), None, |_, _| 0u64, true, None, LeaseBarrier::NONE);
        assert!(ok && unmapped.is_empty());
        assert!(!host.has_ready_beyond_pool(), "all unlent records hold experts and lent are claimed");
        assert!(
            host.reclaim_victims_for_scratch_dma(|_, _| 0u64, true).is_empty(),
            "complete/settled host tier must never evict kept experts for scratch DMA"
        );
    }

    /// Issue #606: on `Resolution::BeforeStamp` (`Placer::Bank`), when an
    /// earlier step `< scratch_group.first()` is still live (`frontier < first`),
    /// `lease_records` must skip CPU relocation (`copy`) AND transition lent
    /// `Host::Kept` records mapped to earlier steps into `Host::Pending { ready_at }`
    /// rather than `Host::Claimed`, leaving them readable by the earlier step
    /// until `frontier >= scratch_group.first()`.
    #[test]
    fn before_stamp_lease_defers_earlier_live_mapped_records_until_frontier_retires() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(5); // step 5 is live (`frontier == 5` conceptually)
        let group_start = steps.begin_group(1, None);
        assert_eq!(group_start, 6);
        let scratch_group = ScratchGroup::at(group_start, 1);

        let (mut tier, maps) = mapped_on(steps.clone(), 8, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        let Maps::Stamped(views) = maps else { unreachable!() };
        for r in 0..4u32 {
            assert_eq!(tier.land((0, r as usize)), r);
        }
        tier.lent = 4;
        tier.seeded_from = 4;

        let mut copy_calls = 0usize;
        let mut copy_fn = |_src: u32, _dst: u32| {
            copy_calls += 1;
            true
        };
        let earlier_barrier = LeaseBarrier {
            frontier: 5,
            group_ready_at: Some(group_start),
            extended: &[],
            extended_ready_at: None,
        };
        let (ok, unmapped) = tier.lease_records(
            scratch_group,
            None,
            |_, _| 1u64,
            true,
            Some(&mut copy_fn),
            earlier_barrier,
        );
        assert_eq!(copy_calls, 0, "CPU relocation must not run while earlier step < group_start is live");
        assert!(!ok, "lease must not be satisfied while lent records await earlier step retirement");
        assert!(!tier.leased());
        assert_eq!(unmapped.len(), 4);
        for r in 0..4u32 {
            assert!(!tier.is_claimed(r), "lent record {r} must NOT enter Host::Claimed while step 5 is live");
            assert_eq!(
                views[0].resolve(r as usize, 5),
                Some(r as usize),
                "earlier live step 5 must keep resolving lent record {r}"
            );
            assert_eq!(
                views[0].resolve(r as usize, group_start),
                None,
                "prompt step {group_start} must not resolve unmapped lent record {r}"
            );
        }

        // Even if the prompt group cancels/returns its lease before step 5 ends,
        // `Pending` lent records must stay protected (never prematurely `Ready`).
        tier.return_lease();
        assert_eq!(tier.ready(), 4, "only non-lent records 4..8 are Ready while step 5 is live");

        // Once step 5 retires (`frontier >= group_start`), `lease_records` drains
        // `Pending -> Ready -> Claimed` cleanly with zero deadlock.
        let retired_barrier = LeaseBarrier {
            frontier: group_start,
            group_ready_at: None,
            extended: &[],
            extended_ready_at: None,
        };
        let (ok_after, unmapped_after) =
            tier.lease_records(scratch_group, None, |_, _| 1u64, false, None, retired_barrier);
        assert!(ok_after && tier.leased(), "lease must complete cleanly once earlier step retires");
        assert!(unmapped_after.is_empty());
        for r in 0..4u32 {
            assert!(tier.is_claimed(r), "lent record {r} claimed after earlier step retired");
        }
    }

    /// Issue #606: on `Resolution::BeforeStamp` (`Placer::Bank`), a mid-group
    /// lease extension (`!may_evict`) into `extended` records must:
    /// - immediately claim `Host::Ready` records (zero live readers),
    /// - NEVER CPU-relocate (`copy_fn`) or immediately mark `Host::Kept` records
    ///   still mapped to live steps in `scratch_group` as `Host::Claimed`,
    /// - cleanly return deferred `Host::Pending` records to `Host::Ready` once
    ///   `frontier` advances past `scratch_group`.
    #[test]
    fn before_stamp_mid_group_extended_lease_defers_live_kept_records_without_copy() {
        let steps = Arc::new(Steps::new(crate::planning::FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new()));
        steps.begin_through(5);
        let group_start = steps.begin_group(2, None); // steps 6..=7
        let scratch_group = ScratchGroup::at(group_start, 2);
        let group_end = scratch_group.last() + 1; // 8

        let (mut tier, maps) = mapped_on(steps.clone(), 8, 1, &[(0, EXPERTS)], Resolution::BeforeStamp);
        let Maps::Stamped(views) = maps else { unreachable!() };
        // Records 0 and 1 hold resident experts; records 2..8 are Ready.
        assert_eq!(tier.land((0, 0)), 0);
        assert_eq!(tier.land((0, 1)), 1);
        tier.lent = 4;
        tier.seeded_from = 4;

        // Initial group-start partial lease of `[0]` with no earlier live steps (`frontier == 6`).
        let start_barrier = LeaseBarrier {
            frontier: group_start,
            group_ready_at: None,
            extended: &[],
            extended_ready_at: None,
        };
        let (ok_start, _) =
            tier.lease_records(scratch_group, Some(&[0]), |_, _| 0u64, true, None, start_barrier);
        assert!(ok_start && tier.is_claimed(0));
        assert_eq!(views[0].resolve(1, group_start), Some(1), "record 1 stays resident for live group");

        // Mid-group extension adds record 1 (`Host::Kept`, readable by live group 6..=7)
        // and record 2 (`Host::Ready`, zero live readers).
        let mut copy_calls = 0usize;
        let mut copy_fn = |_src: u32, _dst: u32| {
            copy_calls += 1;
            true
        };
        let mid_group_barrier = LeaseBarrier {
            frontier: group_start,
            group_ready_at: None,
            extended: &[1, 2],
            extended_ready_at: Some(group_end),
        };
        let (ok_mid, unmapped_mid) = tier.lease_records(
            scratch_group,
            Some(&[0, 1, 2]),
            |_, _| 1u64,
            false,
            Some(&mut copy_fn),
            mid_group_barrier,
        );
        assert_eq!(copy_calls, 0, "mid-group extension must never CPU-relocate on Placer::Bank");
        assert!(tier.is_claimed(2), "Host::Ready record 2 has zero live readers and claims immediately");
        assert!(
            !tier.is_claimed(1),
            "Host::Kept record 1 still readable by live group 6..=7 must NOT immediately enter Host::Claimed"
        );
        assert!(!ok_mid && !tier.leased_records(Some(&[0, 1, 2])));
        assert_eq!(unmapped_mid, vec![(0, 1)]);

        // Once the group retires (`frontier == group_end`), `drain_pending` returns record 1 to Ready.
        assert!(!tier.drain_pending(group_end - 1));
        assert!(tier.drain_pending(group_end));
        assert!(tier.ready.contains(&1), "deferred record 1 returns cleanly to Ready after group retires");
    }
}
