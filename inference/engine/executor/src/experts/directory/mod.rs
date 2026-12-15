//! Which bank record holds which expert. The
//! host places every expert into the bank and is the one writer of its map
//! (`experts::map`). Every choice of what the bank keeps ranks by the one
//! ranking ([`Reuse`], measured from the completed steps' reads, which its
//! stack `Stack` feeds): a promotion's ([`Directory::promotions`]), which
//! brings the ranking's pool of each group into the bank in place of what
//! lies outside it, a prompt group's seeds' ([`Directory::seed`]) and a
//! shrink's. No layer has a share of its group's records: the ranking alone
//! splits them across the group's layers, a prompt's seeds' among them.
//!
//! It builds the load's one [`Time`] (the token clock and each tier's
//! turnover, `experts::horizon`) and feeds it every move of a record: a
//! landing into a host record ([`Directory::landed`], a write-back's
//! among them) and a promotion's completion ([`Directory::promoted`]);
//! seeds, shrinks' evictions and lends are not moves.
//!
//! The vocabulary is `SlotDirectory`'s (slot, held, free); a record's life
//! spans the device's steps, so it is a directory of its own.
//!
//! It is the one owner of every expert's location: a bank record, a record
//! of its group's host tier ([`HostRecords`]: copies in the bank's own
//! form), or only the model file. Every miss reaches the tier first: the
//! host lands a file miss into a ready tier record ([`Directory::claim_landing`]),
//! the device's steps serve the tier's misses from it, and the host promotes
//! the ones the ranking keeps into the bank in the background, on the copy
//! engine (`watcher::promotions`). The tier and the bank hold disjoint sets:
//! a promotion copies an expert into the bank and the tier surrenders its copy
//! (`HostRecords::surrender`), ready for another expert once no step may still
//! read it; an expert leaving the bank exits by `Directory::exit`, written
//! back into the tier where its expected uses pay for the copy. A
//! prompt group's seeds are the one placement the device copies: they hold
//! their records once the device committed them, which the host learns
//! once the device is past them ([`Directory::retire`]).

#[cfg(any(test, feature = "expert-routing"))]
mod replay;
mod stack;

use super::copies::CopyTicket;
use super::host_records::{admitted, Admit, Claim, Demand, Grant, HostRecords, InboundTable, Kept, Located, Resolution, Taking};
use super::map::{LandingMap, StampedMap};
use super::records::{Back, BankRecords, Record};
use super::horizon::{Horizon, Reader, Tally, Tier, Time, Window};
use super::reuse::{Rank, Ranker, Ranking, Reuse, Unlogged};
pub(in crate::experts) use super::staging::Staged;
use super::watcher::{ParkFrom, ScratchGroup, Step, Steps, Unbegun, UnmapStep};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
pub use stack::{CountedLaunch, LayerCurve, MissCurve, RoutedRead, Stack};
pub(crate) use stack::Ranks;
#[cfg(any(test, feature = "expert-routing"))]
pub use replay::{Recency, replay};
#[cfg(any(test, feature = "expert-routing"))]
use super::exchange;

/// Policy controlling whether prefill seeding ([`Directory::seed_with`]) may
/// evict live `Record::Held` slots or must only place into `Record::Free`
/// slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedMode {
    /// Only seed into `Record::Free` slots (required under async `tier_copy_dma`
    /// where `Copies` runs on the transfer queue without a `Compute ->
    /// Transfer` barrier against other layers' in-flight `Pass` readers).
    FreeOnly,
    /// May also evict unpinned, non-pooled `Record::Held` victims (used by
    /// synchronous fill/compute-queue seeding).
    AllowEvict,
}

/// A piece of the device's order: a run of one group's streamed layers
/// that the device runs whole, between the pieces submitted before and
/// after it. A group begins as one piece, its own. A group cut in before
/// a begun group's layer (`Steps::begin_cut_in`) runs between that
/// group's layers before it and those from it on, which become a piece of
/// their own, ordered after the group cut in: the piece that group's begin
/// opened `behind` it. Pieces order by the group that opened them, then
/// behind it, which is the order they are submitted in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Piece {
    pub opened: Step,
    pub behind: bool,
}

impl Piece {
    /// The piece group `group`'s begin opens: its own.
    pub fn of(group: Step) -> Self {
        Self { opened: group, behind: false }
    }
}

/// A point in the device's order of streamed layers. Steps begin in groups
/// (a chain's launches, a lone step a group of one), named by their first
/// sequence; the device runs pieces ([`Piece`]) in submission order, each
/// layer-major, each layer over its steps in sequence order. So a request
/// at layer `l` of step `q` in a piece (a scratch step's round 0 there)
/// proves the device past layer `l` of the piece's steps before `q`, past
/// every earlier layer of the piece, and past every earlier piece: the
/// order is (piece, layer, sequence). A group run whole is one piece,
/// whose order is (group, layer, sequence). Its group names it for
/// lookups; no two pieces share a (layer, sequence), so the group decides
/// no order. A point the device has not reached may move later as its
/// group is cut (`Steps::begin_cut_in`): one about a resolution yet to
/// come is read from the steps when compared (`Steps::after`,
/// `Steps::point`), never kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Point {
    pub piece: Piece,
    pub layer: usize,
    pub sequence: Step,
    pub group: Step,
}

impl Point {
    /// Before every point: what the device is known past before any
    /// request, and where a group the steps forgot lies (every step of it
    /// ended, so the device runs none of it).
    pub const START: Self = Self::whole(0, 0, 0);

    /// Layer `layer` of step `sequence` of group `group`, run whole: one
    /// piece, its own.
    pub const fn whole(group: Step, layer: usize, sequence: Step) -> Self {
        Self { piece: Piece { opened: group, behind: false }, layer, sequence, group }
    }
}

/// A park read from the steps where it is served (`Steps::park`): the
/// device parked at `point` (a decode request's landing launch), and per layer
/// what its order says of every step's resolution there. Read once a
/// serve, at use: a group cut in after it only moves resolutions later,
/// so what it says stays true.
#[derive(Clone, Debug)]
pub(super) struct Park {
    pub point: Point,
    /// Per layer, the first step of the parked step's group or a later
    /// one whose resolution of the layer lies after the park (the parked
    /// step's own at its layer is done): every step of those groups below
    /// it has resolved the layer.
    pub unresolved: Vec<ParkFrom>,
    /// Per layer, the steps of groups begun before the parked step's that
    /// have yet to resolve the layer, `(first, last)`: a group the parked
    /// one was cut in before, at that group's layers from the cut on.
    /// None while nothing cuts in.
    pub earlier: Vec<Option<(Step, Step)>>,
}

impl Park {
    /// The first step whose resolution of `layer` is not before the park,
    /// of the parked step's group or a later one ([`Self::unresolved`]):
    /// what an unmapping or a landing at the park is stored from.
    pub fn unresolved(&self, layer: usize) -> ParkFrom {
        self.unresolved[layer]
    }

    /// Whether an entry of `layer` mapped for steps `[from, until)` leaves
    /// no step of an earlier group able to resolve it once the park
    /// unmaps it: no step of a group the parked one was cut in before that
    /// has yet to resolve the layer lies in it. Only such an entry may be
    /// unmapped or its record reused at the park: that group's request at
    /// the layer may have been served already, reading in place what the
    /// map resolves for it.
    pub fn frees(&self, layer: usize, from: Step, until: Step) -> bool {
        self.earlier[layer].is_none_or(|(first, last)| until <= first || from > last)
    }

    /// Whether the parked step was cut in before a group it runs inside:
    /// it may land into the records set aside for cut-ins.
    pub fn cut_in(&self) -> bool {
        self.earlier.iter().any(Option::is_some)
    }
}

/// How a seed's step and the earlier steps of its group, whose scratch
/// its seed copy reads, ended, as the seed retires by
/// ([`Directory::retire`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    /// One runs still: whether all end whole is unknown.
    Running,
    /// All ended, no wait of theirs ending on its still pulse.
    Ended,
    /// All ended, a wait of one ending on its still pulse before its
    /// answer.
    Tainted,
}

/// The retirement of the seeds a pass settles, whichever store holds them
/// ([`Directory::retire`]): each seed placed before `progress` ends with
/// its step, read once a step (`ending`), and is committed where its step
/// ended whole with the device's commit holding the step's low word.
pub(super) struct Settling<E: FnMut(Point) -> Ending> {
    progress: Point,
    endings: HashMap<u64, Ending>,
    ending: E,
}

impl<E: FnMut(Point) -> Ending> Settling<E> {
    pub(super) fn new(progress: Point, ending: E) -> Self {
        Self { progress, endings: HashMap::new(), ending }
    }

    /// Retire the seeds of `pending` that have ended, in order: those
    /// still running stay in it; each retired with whether it committed.
    /// `point` is a seed's placing point, `commit` the device's commit of
    /// its record.
    pub(super) fn retire<T>(&mut self, pending: &mut Vec<T>, point: impl Fn(&T) -> Point, commit: impl Fn(&T) -> i32) -> Vec<(T, bool)> {
        let mut retired = Vec::new();
        for seed in std::mem::take(pending) {
            match self.outcome(point(&seed), || commit(&seed)) {
                None => pending.push(seed),
                Some(committed) => retired.push((seed, committed)),
            }
        }
        retired
    }

    /// Whether the seed placed at `point` has not ended (None), else
    /// whether it committed: `commit` is the device's commit of its record.
    fn outcome(&mut self, point: Point, commit: impl FnOnce() -> i32) -> Option<bool> {
        let ending = (point < self.progress).then(|| *self.endings.entry(point.sequence).or_insert_with(|| (self.ending)(point)));
        match ending? {
            Ending::Running => None,
            ending => Some(ending == Ending::Ended && commit() == crate::experts::watcher::low_word(point.sequence)),
        }
    }
}

/// The one seed policy ([`Directory::seed`]), over either store's records
/// (design §3.7): `seeds`, the routed experts a layer lacks, each at its
/// place in the store's taking order, take `records` (those a seed may
/// take, each at its place, `None` for a free one): free records first,
/// then the group's kept records of any layer, least ranked first, the
/// most ranked seed against the least ranked record while `strictly_better`
/// holds (strictly higher expected future uses, never evicting on a recency
/// tie-breaker alone). Capacity is pooled across the group's layers, so no
/// layer has a room of its own. Each seed taken, with its record and the
/// record's place.
fn seeding<P: Ord + Copy, R: Ord + Copy>(
    mut seeds: Vec<P>,
    mut records: Vec<(Option<P>, R)>,
    strictly_better: impl Fn(P, P) -> bool,
) -> Vec<(P, (Option<P>, R))> {
    seeds.sort_unstable_by(|a, b| b.cmp(a));
    records.sort_unstable();
    seeds
        .into_iter()
        .zip(records)
        .take_while(|&(seed, (held, _))| held.is_none_or(|held| strictly_better(held, seed)))
        .collect()
}

/// What a placement's experts took: per expert its record; and the experts
/// evicted from those records, (layer, expert, the step that last read
/// it), whose map entries the host unmaps before the device copies into
/// them.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Placed {
    pub records: Vec<BankRecord>,
    pub evicted: Vec<(usize, usize, Step)>,
}

/// Plan for an idle-boundary rehome and missing-expert fill of one full group
/// (`group_fits_all_experts(group) && !group_at_home(group)`).
#[derive(Debug)]
pub(crate) struct GroupRehomePlan {
    pub group: usize,
    /// Currently held/kept experts displaced from their home slot: `(staged, old_slot, home_slot)`.
    pub moved: Vec<(Staged, usize, usize)>,
    /// Optional free/ready slot in the group for breaking `< lent` copy cycles without allocation.
    pub free_slot: Option<usize>,
    /// Missing experts already cached in `HostTier` (`Placer::Tier` only): `(staged, host_record, home_slot)`.
    pub from_host: Vec<(Staged, u32, usize)>,
    /// Missing experts absent from `HostTier` (or on `Placer::Bank`) to load from disk: `(stack, sorted expert indices)`.
    pub from_disk: Vec<(usize, Vec<u64>)>,
}

/// A promotion the ranking asks ([`Directory::promotions`]): expert
/// `expert` of `layer`, which its group's host tier keeps, into free
/// record `record` of the group, which no step reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Promotion {
    pub group: usize,
    pub record: BankRecord,
    pub layer: usize,
    pub expert: usize,
}

/// A record of group `group` released for the reserve
/// ([`Directory::promotions`]): `record`, whose expert `expert` of `layer`
/// left the bank, to be unmapped from the first step not yet begun and
/// free once every step below it has ended ([`Directory::drain`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Release {
    pub group: usize,
    pub record: BankRecord,
    pub layer: usize,
    pub expert: usize,
}

/// What the ranking wants at once ([`Directory::promotions`]): the
/// promotions into free records, and the records released for the reserve.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Wants {
    pub promotions: Vec<Promotion>,
    pub releases: Vec<Release>,
    /// Host-tier `(group, tier_record)` pairs surrendered during this pass,
    /// whose source generations must be bumped in `ExpertTransport`.
    pub surrendered: Vec<(usize, usize)>,
}

/// Single owner of per-group decode transient VRAM sizing on discrete-GPU
/// tiered banks:
/// - `demand_floor`: minimum `Record::Free` slots reserved for on-demand decode
///   DMA landings (`W_max = min(E, M_max * K)`, sized from the load's actual
///   max decode batch `M_max` and bounded by `cap - members` and `avail - members`).
/// - `promote_headroom`: extra `Free + Releasing` headroom (`K.min(demand_floor)`)
///   so `finish_demand_landing` can promote ranked landings in place without
///   dipping below `demand_floor`.
/// - `stage_slots`: dedicated even/odd double-buffered DMA staging ring size
///   (`LinkMover` opportunistic `MAP_STAGE`), bounded strictly by what fits
///   after `demand_floor + members` without shrinking permanent capacity below
///   `floor_slots + demand_floor` (zero arbitrary `/ 2` or `/ 8` divisors).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::experts) struct DecodeTransientBudget {
    pub demand_floor: usize,
    pub promote_headroom: usize,
    pub stage_slots: usize,
}

impl DecodeTransientBudget {
    /// Compute the per-group decode transient budget from model and group
    /// geometry:
    /// - `m_max`: load's actual max decode batch (`plan.decode_rows()`: `1`
    ///   when non-speculative single-slot, up to `VERIFY_ROWS` when speculative
    ///   verify is active),
    /// - `k`: selected experts per token (`K`),
    /// - `e`: experts per layer (`E`),
    /// - `p_miss`: group VRAM miss fraction (`(1 - present / total_experts).clamp(0, 1)`),
    /// - `cap`: decode capacity of the group,
    /// - `avail`: records past the lent scratch slice (`present - start`),
    /// - `members`: number of member layers in the group,
    /// - `lookahead_layers`: active lookahead layers (`(HINT_LEADS + 1).min(members)`),
    /// - `floor_slots`: minimum permanent resident records the group must keep.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::experts) fn compute(
        m_max: usize,
        k: usize,
        e: usize,
        p_miss: f64,
        cap: usize,
        avail: usize,
        members: usize,
        lookahead_layers: usize,
        floor_slots: usize,
    ) -> Self {
        let p_miss = p_miss.clamp(0.0, 1.0);
        let w_max = e.min(m_max.saturating_mul(k));
        let expected_misses = ((w_max as f64) * p_miss).ceil() as usize;
        // Size `demand_floor` to one active layer's expected misses at the live
        // decode width `m_max` using the group's empirical `p_miss` (falling
        // back to uniform `1 - present / total` before live misses are seen).
        // Keeping `demand_floor >= expected_misses` ensures all simultaneous
        // misses in one active verify layer land directly into `Free` with zero
        // overflow, while live `m_active` (non-monotonic) and empirical `p_miss`
        // prevent compile-time `M_max = 16` or uniform-random `p_miss` from
        // stealing permanent `Held` VRAM.
        let demand_floor = expected_misses
            .max(k.min(w_max))
            .min(cap.saturating_sub(members))
            .min(avail.saturating_sub(members));
        let promote_headroom = k.min(demand_floor);
        // Bound dedicated `MAP_STAGE` ring per group to the actual in-flight
        // even/odd `LinkMover` staging depth (`2 * lookahead_layers` for
        // `M = 1`, `2 * (lookahead_layers + 1)` for `M > 1`) so multi-group
        // banks keep >= 90% of VRAM for permanent `Held` experts.
        let stage_cap = if m_max > 1 {
            2usize.saturating_mul(lookahead_layers.saturating_add(1))
        } else {
            2usize.saturating_mul(lookahead_layers)
        };
        let want_stage = 2usize
            .saturating_mul(lookahead_layers)
            .saturating_mul(expected_misses)
            .min(stage_cap);
        let resident_floor = floor_slots.max(members);
        let max_stage = avail
            .saturating_sub(demand_floor.saturating_add(members))
            .min(cap.saturating_sub(resident_floor.saturating_add(demand_floor)));
        let stage_slots = want_stage.min(max_stage) & !1;
        Self { demand_floor, promote_headroom, stage_slots }
    }
}

/// Outcome of claiming a unified VRAM slot for an on-demand decode DMA landing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum DemandSlotClaim {
    /// Expert is already permanently held in VRAM at `slot` (zero DMA needed).
    AlreadyHeld { staged: Staged, slot: usize },
    /// Claimed a `Record::Free` usable slot and transitioned it to
    /// `Record::DemandLanding(staged)`.
    Allocated { staged: Option<Staged>, slot: usize },
    /// No free usable unpinned slot available right now; caller falls back to
    /// bounded overflow (`-2 - tier_record` SM zero-copy) without blocking.
    Overflow { staged: Option<Staged> },
}

/// Turnover-windowed demand miss tally for one group's empirical VRAM miss
/// fraction (`misses / active`), rolled on the group's tier-0 turnover epoch
/// ([`horizon::Window`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MissTally {
    misses: u64,
    active: u64,
}

impl Tally for MissTally {
    fn is_empty(&self) -> bool {
        self.active == 0
    }
}

pub(super) struct Directory {
    /// The bank's records: what each holds, and the maps naming them.
    bank: BankRecords,
    /// For each physical stack `s`, its last logical visit index in execution
    /// order (for unmap safety, publication, and future-read checks).
    last_visits: Vec<usize>,
    /// Per group, each member layer's map word of its expert 0 and the
    /// layer (`ExpertBankPlan::home`), in map order.
    homes: Vec<Vec<(usize, usize)>>,
    /// Each group's host tier records, where the bank has a tier.
    host: Vec<HostRecords>,
    /// Their read path's mirror of where every expert is.
    inbound: Arc<InboundTable>,
    /// Live per-layer `POLICY_WHOLE` flags (`Telemetry::whole_flags`): while
    /// a layer's flag is set, active steps read its experts at `home + expert`
    /// without consulting the map, so no mid-flight promotion, seed, refill,
    /// demand claim, or shrink may evict its records.
    whole_layers: Arc<[AtomicBool]>,
    /// The running prompt group's reads the ranking has not logged yet:
    /// every expert its steps routed, each at its last step and accumulated
    /// prompt routing count ([`Self::read_pending_count`]), so host-tier
    /// eviction and landings rank experts by their actual prompt routing
    /// frequency rather than a flat `p = 1.0` tie.
    prompt_reads: HashMap<Staged, PromptRead>,
    /// Per-layer `(raw_choices, pe128_weight)` sum of pending prompt routing
    /// in `prompt_reads`, cleared with `prompt_reads` in
    /// [`Self::end_prompt_group`].
    prompt_layer_total: Vec<(u64, f64)>,
    /// High-confidence `Source::Token` predictions (`p >= 0.70`) for the
    /// upcoming drafted/active burst, keyed by `(layer, expert) -> (step, p)`:
    /// protects residents needed by the upcoming drafted tokens from eviction
    /// in `claim_demand`, `prepare_demand`, `claim_ahead`, and `claim_carryover`.
    token_reads: HashMap<Staged, (Step, f64)>,
    /// Who places into the bank: where the host does (the one store), a
    /// prompt group's scratch and seeds are its host records'.
    placer: crate::planning::Placer,
    /// The one ranking, which every choice of what to keep ranks by; its
    /// feed is the stack's (`Stack`). Its pools are each group's decode
    /// capacity ([`Self::capacity`]) less the promotions' reserve.
    ranking: Ranking,
    /// Per layer, what the bank is short of and holds beyond the ranking's
    /// pool (`Reuse::in_top`), kept as either side changes
    /// ([`Self::resettle`]): the experts of the pool the bank lacks and no
    /// placement takes (`wanted`), and those the bank holds outside it
    /// (`unwanted`), the records promotions take.
    wanted: Vec<BTreeSet<usize>>,
    unwanted: Vec<BTreeSet<usize>>,
    /// Whether a promotion may have become possible since promotions were
    /// last taken ([`Self::promotions`]): a want or a victim gained or lost,
    /// a landing into the tier, or a copy's price changed (a record freed or
    /// taken is the bank records' to mark, [`BankRecords::take_changed`]).
    stirred: bool,
    /// The ranking's reads ([`Reuse::reads`]) when promotions last withheld
    /// a want for its copy (`Self::earning`), none where they withheld
    /// none: a read since may earn it, and asks again.
    withheld: Option<u64>,
    /// Per group, the records it keeps free or releasing beyond its wants,
    /// so a promotion takes a record no step reads and copies at once
    /// ([`Self::reserve`]); the ranking's pools are the capacity less it.
    reserve: Vec<usize>,
    /// Per group, the decode transient budget ([`DecodeTransientBudget`]) owned
    /// once per group for discrete-GPU tiered banks (default zeroed when
    /// unconfigured).
    decode_budget: Vec<DecodeTransientBudget>,
    /// Per group, whether any layer currently splits decode through M7 async
    /// DMA (`DecodeFront -> DMA -> DecodeBack`). Groups running `RunStage::Whole`
    /// (e.g. a 16-slot/layer DSpark draft group) keep `demand_floor = 0`.
    group_splits: Vec<bool>,
    /// `(m_active, k, lookahead_layers)` configured via [`Self::configure_decode_budget`]
    /// and updated live via [`Self::set_decode_rows`] so [`Self::resize_pool`]
    /// keeps `decode_budget` coherent across resizes.
    decode_params: Option<(usize, usize, usize)>,
    /// Per group, turnover-windowed live empirical decode miss fraction
    /// (`misses / min(E, rows * K)`) observed in `observe_demand_misses`,
    /// rolled on the group's tier-0 turnover epoch ([`horizon::Window`]). Used
    /// by [`DecodeTransientBudget::compute`] instead of uniform-random
    /// `1 - present / total_experts` once live decode misses are observed.
    observed_p_miss: Vec<Window<MissTally>>,
    /// The reads a promotion must expect beyond what it displaces to earn
    /// its copy, each layer's (`ExpertLines::copy_hits`): none where a hit
    /// saves nothing, so no promotion of the layer earns; zero, a copy
    /// costing nothing, until the lines are priced.
    copy_hits: Vec<Option<f64>>,
    /// The promotions asked since the load ([`Self::asked`]).
    asked: u64,
    /// The load's time: the token clock, and the turnover of each group's
    /// tiers (tier 0 the bank beside a host tier, or the one store; tier 1
    /// the host tier beside a bank), each of its records present
    /// ([`Self::tier_records`]). Built here, shared with the ranking, the
    /// ledger and the steps' clock writers ([`Self::time`]); fed every move
    /// here and only here.
    time: Time,
    /// Each layer's price of writing a released expert back into its host
    /// tier ([`WriteBack`]), none until the passes and the copy line are
    /// measured: no write-back is asked before.
    write_backs: Vec<Option<WriteBack>>,
    /// Each release's write-back in flight, by its bank record (group,
    /// record): the grant of its tier record's landing, which maps it once
    /// written, and the step that last read its expert, which ranks it in
    /// the tier.
    backs: HashMap<(usize, usize), (Grant, Option<Step>)>,
    /// Where the host places (the one store), each prompt group's seed not
    /// yet retired: its group, the host record it took, its expert and the
    /// point of its seeding step ([`Self::seed`], [`Self::retire`]).
    seeding: Vec<(usize, u32, Staged, Point)>,
}

/// What writing a released expert back into the host tier costs and saves,
/// in the decode's terms (`magnitude_cost_model::Terms`, the passes' mean
/// busy seconds a step on each resource, `watcher::passes::Passes::terms`):
/// its copy holds the link `link` seconds once, and each use of it the tier
/// then serves saves the drive one read, `drive` seconds; a use served from
/// the tier costs what one served after its drive landing would, so only
/// the read differs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WriteBack {
    pub terms: magnitude_cost_model::Terms,
    pub drive: f64,
    pub link: f64,
    /// Measured exposed synchronous stall per avoided drive miss
    /// (`parked / misses`, `0.0` when no misses parked).
    pub demand_stall: f64,
}

impl WriteBack {
    /// Whether a write-back of an expert expected `uses` times over a stay
    /// of `stay` steps in the tier shortens the step: with its copy's link
    /// time and the drive reads it saves spread over the stay, either the
    /// slowest overlapped term falls (`T(terms + Δ) < T(terms)`), or when
    /// exposed synchronous drive misses park decode (`demand_stall > 0`),
    /// full-duplex D2H (`LINK_D2H`, independent of H2D `terms.link`) pays
    /// whenever the expected saved critical-path stall (`uses * demand_stall`)
    /// strictly exceeds the D2H transfer time (`self.link`).
    pub fn pays(&self, uses: f64, stay: f64) -> bool {
        assert!(stay > 0. && uses >= 0., "a stay of {stay} steps, {uses} uses");
        let mut after = self.terms;
        after.link += self.link / stay;
        after.drive = (after.drive - uses * self.drive / stay).max(0.);
        let t = self.terms.time();
        if after.time() < t {
            return true;
        }
        if self.demand_stall > 0. && uses > 0. && self.drive > 0. {
            return uses * self.demand_stall > self.link;
        }
        false
    }

    /// Whether any positive expected reuse can make a write-back pay:
    /// either the drive is the sole binding overlapped term (`self.drive > 0`
    /// and `terms.drive` strictly above every other term), or exposed
    /// synchronous drive misses are parking decode (`demand_stall > 0`), where
    /// full-duplex D2H write-back (`LINK_D2H`) saves critical-path NVMe stalls
    /// without blocking H2D (`terms.link`).
    pub fn can_pay(&self) -> bool {
        let t = self.terms.time();
        let drive_binds = self.drive > 0.
            && self.terms.drive >= t
            && self.terms.compute < t
            && self.terms.link < t
            && self.terms.cpu < t
            && self.terms.memory < t;
        let exposed_stall_pays = self.demand_stall > 0. && self.drive > 0.;
        drive_binds || exposed_stall_pays
    }
}

/// Where a banked expert goes as it leaves the bank, as its one exit
/// decides it ([`Exits::leaving`]): back into its host tier, ranked
/// beside its last read (`Some`), where its write-back pays; else
/// (`None`) to the copy its tier has yet to give up, or to the file.
/// Only the decision makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Leaving {
    staged: Staged,
    back: Option<Option<Step>>,
}

impl Leaving {
    /// Whether its write-back pays.
    fn backs(&self) -> bool {
        self.back.is_some()
    }
}

/// A banked expert's exit as its record carries it out: the host tier
/// record its write-back's landing took, none where it writes nothing back
/// (its write-back does not pay, or the tier has no record ready for it).
/// Only [`Directory::exit`] makes one, so every transition of a record
/// that holds an expert (`BankRecords`, which takes one) is the one exit's.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Exit {
    staged: Staged,
    back: Option<HostRecord>,
}

impl Exit {
    pub(super) fn staged(&self) -> Staged {
        self.staged
    }

    pub(super) fn back(&self) -> Option<HostRecord> {
        self.back
    }

    /// An exit that writes nothing back (evicted to file).
    pub(super) fn to_file(staged: Staged) -> Self {
        Self { staged, back: None }
    }

    /// An exit written back into tier record `tier`, where a test plays
    /// the bank.
    #[cfg(test)]
    pub(super) fn written_back(staged: Staged, tier: HostRecord) -> Self {
        Self { staged, back: Some(tier) }
    }
}

/// The one exit of a bank group's experts, by one hold of the ranking
/// ([`Directory::exits`]): what every expert leaving it shares, the host
/// tier's stay and what a write-back's landing would take, taken once.
struct Exits<'a> {
    directory: &'a Directory,
    reuse: &'a Reuse,
    group: usize,
    /// The host tier's move τ (`Reader::Move`: a write-back is a move) in
    /// decode steps, τ_1 / ā: what a write-back's copy is spread over. None
    /// before the first decode step, or without a host tier of records.
    stay: Option<f64>,
    /// What a write-back's landing would take with the reserve's keep, at
    /// τ_1 ([`HostRecords::displaced`]).
    displaced: std::cell::OnceCell<Option<Option<(Kept, Rank)>>>,
}

impl Exits<'_> {
    /// Whether writing `staged` back to its host tier pays on its own layer
    /// (`WriteBack::pays(uses, stay)`), returning its last read step when it
    /// pays. Does not check generic Host-slot admission (`HostRecords::displaced`),
    /// so paired VRAM↔Host swaps can price the vacated destination directly.
    fn pays_read(&self, staged @ (layer, expert): Staged) -> Option<Option<Step>> {
        let Self { directory, reuse, group, .. } = *self;
        let price = directory.write_backs[layer]?;
        if directory.placer != crate::planning::Placer::Tier || directory.host[group].located(staged) != Located::Lacked {
            return None;
        }
        let stay = self.stay?;
        let ranker = reuse.ranker(group, Tier::HOST, Reader::Move);
        let read = beside(&directory.prompt_reads, staged, reuse.last(layer, expert));
        price.pays(ranker.expected(layer, expert, read).uses(), stay).then(|| read.map(|read| read.step))
    }

    /// Whether `staged`, leaving the bank by any path (a release, a seed,
    /// a lease or a shrink), is written back into its host tier. It is
    /// where the placer keeps a host tier beside the bank, the tier lacks
    /// it (no copy it has yet to give up, no landing of it in flight), its
    /// write-back is priced ([`WriteBack`]) and its expected uses within
    /// τ_1 (`Reuse::expected`, beside its reads) make the copy pay over the
    /// stay ([`WriteBack::pays`]), and its landing's claim, with the
    /// reserve as its keep, admits it: the same victim test at τ_1 as every
    /// landing's ([`outranking`], [`admitted`]), which [`Directory::exit`]
    /// then claims by. Before the passes and the copy line are measured,
    /// and before the first decode step, no write-back is priced, so none
    /// pays.
    fn leaving(&self, staged @ (layer, expert): Staged) -> Leaving {
        let Self { directory, reuse, group, .. } = *self;
        let back = (|| {
            let host = &directory.host[group];
            if !host.can_claim_back() {
                return None;
            }
            let read_step = self.pays_read(staged)?;
            let ranker = reuse.ranker(group, Tier::HOST, Reader::Move);
            let read = beside(&directory.prompt_reads, staged, reuse.last(layer, expert));
            let at = host.progress().map(|p| (p.sequence, p.layer));
            let admit = outranking(ranker, &directory.prompt_reads, &directory.prompt_layer_total, &directory.token_reads, &directory.last_visits, at, ranker.rank(layer, expert, read));
            let displaced = *self.displaced.get_or_init(|| host.displaced(|staged, read| admit.rank(staged, read), host.reserve()));
            admitted(displaced, |kept, victim| admit.admits(kept, victim)).then_some(read_step)
        })();
        Leaving { staged, back }
    }
}

/// A record of a bank group's record tensors: what its bank map names, and
/// what a prompt group's pass reads its hits in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BankRecord(pub u32);

/// Bank record `record` of a group's records.
pub(super) fn bank_record(record: usize) -> BankRecord {
    BankRecord(u32::try_from(record).expect("bank records fit u32"))
}

impl BankRecord {
    /// Its index among its group's records.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A record of a group's host records: the one store's, or a host tier's
/// beside a discrete device. A bank record only where the host places
/// ([`Directory::bank_record`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HostRecord(pub u32);

/// Whether a landing recorded for `(last_visit, read_step)` is still a *future*
/// unconsumed read-ahead relative to the device's current logical visit
/// `at = Some((current_step, current_visit))`.
///
/// A demand landing for a physical stack whose final visit is `last_visit` at
/// step `S` is already consumed once the device is at `(S, V)` with
/// `V >= last_visit`, or any later step `S' > S`. Only landings strictly ahead
/// of the device (`read_step > current_step` or
/// `read_step == current_step && last_visit > current_visit`) are unconsumed
/// read-aheads eligible for the `+1.0` [`Unlogged`] override.
#[inline]
fn is_future_read(last_visit: usize, read_step: Step, at: Option<(Step, usize)>) -> bool {
    match at {
        Some((current_step, current_visit)) => {
            read_step > current_step || (read_step == current_step && last_visit > current_visit)
        }
        None => true,
    }
}

/// One expert's pending prompt routing summary while a prompt group is in
/// flight: its latest routing step and `pe128` recency-weighted routing mass.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PromptRead {
    step: Step,
    weight: f64,
}

/// The later of `read`, a read of `staged` at a step the log may not have
/// brought yet (a landing's), and the running prompt group's read of it
/// ([`Directory::read_pending_count`]): what every taking ranks it beside.
fn beside(prompt_reads: &HashMap<Staged, PromptRead>, staged: Staged, read: Option<Step>) -> Option<Unlogged> {
    read.map(Unlogged::at)
        .max(prompt_reads.get(&staged).map(|p| Unlogged::at(p.step)))
}

/// How the host records rank what they keep, by a lock-free `ranker`
/// snapshotted once for the group at its tier's τ for `reader`, scoped at
/// device position `at = Some((current_step, current_visit))`:
/// - For layers with active prompt routing (`prompt_layer_total[layer] > 0`),
///   ranks by the Bayesian prompt frequency blend (`Ranker::prompt_expected`)
///   so prefill keeps the top-`H` most frequent prompt experts instead of
///   tying every prompt expert at `p = 1.0`.
/// - Otherwise, only future unconsumed read-aheads (`is_future_read` using
///   `last_visits[layer]`) and high-confidence `token_reads` receive an
///   override, while `last` preserves recency tie-breaks.
/// Always normalized by the stack's record footprint (`ranker.footprint(layer)`)
/// so candidates and victims are compared in identical hits-per-byte units.
fn store_rank<'a>(
    ranker: Ranker<'a>,
    prompt_reads: &'a HashMap<Staged, PromptRead>,
    prompt_layer_total: &'a [(u64, f64)],
    token_reads: &'a HashMap<Staged, (Step, f64)>,
    last_visits: &'a [usize],
    at: Option<(Step, usize)>,
) -> impl Fn(Staged, Option<Step>) -> Rank + Copy + 'a {
    move |staged @ (layer, expert): Staged, read: Option<Step>| {
        let prompt = prompt_reads.get(&staged).copied();
        let (layer_total, layer_weight) = prompt_layer_total.get(layer).copied().unwrap_or((0, 0.0));
        let last_visit = last_visits[layer];
        let token = token_reads
            .get(&staged)
            .copied()
            .filter(|&(step, _)| is_future_read(last_visit, step, at));
        let expected = if layer_total > 0 {
            let weight = prompt.map_or(0.0, |p| p.weight);
            ranker.prompt_expected(layer, expert, weight, layer_weight, layer_total as f64)
        } else {
            let future_read = read.filter(|&step| is_future_read(last_visit, step, at)).map(Unlogged::at);
            let certain = future_read.map(|u| (u.step, 1.0));
            let override_read = certain.or(token);
            ranker.expected_with_floor(layer, expert, override_read)
        };
        let last = ranker
            .last(layer, expert)
            .max(read)
            .max(prompt.map(|p| p.step))
            .max(token.map(|(step, _)| step));
        Rank::new(expected.normalized(ranker.footprint(layer)), last)
    }
}

/// How kept records are ranked during prompt seeding: uses the same
/// prompt-aware `Expected` scale as [`Reuse::rank_union`] (no future-lead
/// `p = 1.0` override from an in-flight prompt's `prompt_reads`), while
/// preserving `last` from `prompt_reads` and `read` so never-routed records
/// order before routed ones.
fn seed_rank<'a>(
    reuse: &'a Reuse,
    ranker: Ranker<'a>,
    prompt_reads: &'a HashMap<Staged, PromptRead>,
    seed_layer: usize,
    routed: &'a [(usize, u32, Step)],
    routed_total: f64,
    group_first: Step,
) -> impl Fn(Staged, Option<Step>) -> Rank + Copy + 'a {
    move |staged @ (owner, expert): Staged, read: Option<Step>| {
        let last = reuse.last(owner, expert).max(beside(prompt_reads, staged, read).map(|u| u.step));
        reuse.seed_held_rank(ranker, seed_layer, routed, routed_total, group_first, owner, expert, last)
    }
}

/// The victim test of a landing into `tier` whose claimant ranks
/// `candidate` there at its move τ (design §3.7): the taking order's rank
/// ([`store_rank`], `Reader::Move`), and the admission of the victim it
/// names: a banked copy, whose unmapping costs no move (the bank serves its
/// uses), or a kept expert the candidate outranks.
fn outranking<'a>(
    ranker: Ranker<'a>,
    prompt_reads: &'a HashMap<Staged, PromptRead>,
    prompt_layer_total: &'a [(u64, f64)],
    token_reads: &'a HashMap<Staged, (Step, f64)>,
    last_visits: &'a [usize],
    at: Option<(Step, usize)>,
    candidate: Rank,
) -> impl Admit<Key = Rank> + 'a {
    (store_rank(ranker, prompt_reads, prompt_layer_total, token_reads, last_visits, at), move |kept: Kept, victim: Rank| kept == Kept::Banked || victim < candidate)
}

/// A group's wanted experts as their copies price them
/// ([`Directory::promotions`]).
struct Earning {
    earning: Vec<Staged>,
    /// Whether any waits for its reads to earn its copy.
    withheld: bool,
}

/// What a group's promotions may displace ([`Directory::victims`]).
struct Victims {
    /// The records releases take, the least ranked first.
    released: Vec<(Ranked, usize)>,
    /// What a copy displaces over its stay, the least weighed first.
    floor: Vec<f64>,
}

/// An expert's rank, least first, which every choice of what the bank
/// keeps compares: the ranking's own ([`Rank`], beside its reads,
/// [`beside`]), then the (layer, expert) (which decides only between
/// experts the log never read).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Ranked {
    rank: Rank,
    layer: usize,
    expert: usize,
}

/// The most records a group of `records` records and `members` member
/// layers reserves: all but one a member layer, where it has one each, so
/// its pool keeps a record for each layer's read.
pub(super) fn most_reserved(records: usize, members: usize) -> usize {
    records.saturating_sub(members)
}

/// What a bank's host tier starts from: each group's records, every one
/// ready, and each group's bottom records the conveyor's lending reserves
/// (`planning::Lender`: its lender's, none of another group), beside who
/// places the bank's experts and the maps their placements write
/// (`placement`).
pub(in crate::experts) struct HostTier {
    pub records: Vec<u32>,
    pub lent: Vec<u32>,
    /// The records each group's reserve keeps holding no expert mapped
    /// (`ExpertBankPlan::tier_reserve`).
    pub reserve: usize,
    pub placement: Placement,
}

/// Who places the bank's experts, which decides how the steps resolving
/// their maps see an unmapping, and the maps their placements write.
pub(in crate::experts) enum Placement {
    /// The device places from a host tier: the bank's records are each
    /// layer's stamped map's one writer (`bank_maps`), each layer's host
    /// records its plain tier map's (`tier_maps`), the lender's bank
    /// records `lent`, `(group, records)`, are lent to prompt groups, and
    /// `stage_slots` reserves a dedicated even/odd double-buffered DMA staging
    /// ring per group (`lent..lent + stage_slots`), independent of `lent`.
    Tier {
        bank_maps: Vec<StampedMap>,
        tier_maps: Vec<LandingMap>,
        lent: (usize, usize),
        stage_slots: Vec<usize>,
    },
    /// The host places in the bank's own records, the one store: each
    /// layer's host records write its stamped landing map.
    Bank { landing_maps: Vec<LandingMap> },
    /// No device: an offline replay of the bank's ranking, or a test of its
    /// own placements, placing as beside a host tier and writing no map.
    Replay,
}

impl Placement {
    fn placer(&self) -> crate::planning::Placer {
        match self {
            Self::Tier { .. } | Self::Replay => crate::planning::Placer::Tier,
            Self::Bank { .. } => crate::planning::Placer::Bank,
        }
    }
}

impl HostTier {
    /// `records` host records for each group, lending none, of a directory
    /// of no device (`Placement::Replay`), whose reads come one step at a
    /// time (`FlightDepth::SERIAL`).
    pub fn replay(records: Vec<u32>) -> Self {
        Self { lent: vec![0; records.len()], records, reserve: 0, placement: Placement::Replay }
    }

    /// It, each group's reserve `reserve` records.
    #[cfg(test)]
    pub fn reserving(self, reserve: usize) -> Self {
        Self { reserve, ..self }
    }
}

impl Directory {
    /// An empty directory: groups of `records` each, and `layers` in their
    /// groups, of `experts` experts each, beside each group's empty host
    /// tier, ranking by reuse as its reads measure it, placing as `host`'s
    /// placement says.
    pub fn new(records: &[usize], layers: &[usize], experts: &[usize], host: HostTier) -> Self {
        Self::with_decode_depths(records, layers, experts, host, super::DEPTHS)
    }

    /// [`Self::new`] sized to the load's actual maximum decode depth
    /// (`max_depths`, clamped to `1..=DEPTHS`).
    pub fn with_decode_depths(
        records: &[usize],
        layers: &[usize],
        experts: &[usize],
        host: HostTier,
        max_depths: usize,
    ) -> Self {
        let last_visits = (0..layers.len()).collect::<Vec<_>>();
        let footprints = vec![1u64; layers.len()];
        Self::new_with_stacks_and_depths(records, layers, experts, &last_visits, &footprints, host, max_depths)
    }

    /// [`Self::new`] for decoupled physical stacks: `layers` and `experts` are
    /// indexed by `physical_stack` (`0..P-1`), `last_visits[s]` is the last
    /// `visit_layer` in execution order for physical stack `s` (for unmap
    /// safety), and `footprints[s]` is the record byte footprint / granule
    /// count for hits-per-byte normalized eviction ranking.
    pub fn new_with_stacks(
        records: &[usize],
        layers: &[usize],
        experts: &[usize],
        last_visits: &[usize],
        footprints: &[u64],
        host: HostTier,
    ) -> Self {
        Self::new_with_stacks_and_depths(records, layers, experts, last_visits, footprints, host, super::DEPTHS)
    }

    /// [`Self::new_with_stacks`] sized to the load's actual maximum decode
    /// depth (`max_depths`, clamped to `1..=DEPTHS`).
    pub fn new_with_stacks_and_depths(
        records: &[usize],
        layers: &[usize],
        experts: &[usize],
        last_visits: &[usize],
        footprints: &[u64],
        host: HostTier,
        max_depths: usize,
    ) -> Self {
        assert_eq!(host.records.len(), records.len(), "each group has its host tier");
        assert_eq!(host.lent.len(), records.len(), "each group's host tier lends");
        assert_eq!(last_visits.len(), layers.len(), "each physical stack has its last visit");
        assert_eq!(footprints.len(), layers.len(), "each physical stack has its footprint");
        // The plan's homes (`layer_homes`), which the device reads too.
        let mut homes = vec![Vec::<(usize, usize)>::new(); records.len()];
        let placed = crate::planning::layer_homes(layers.iter().zip(experts).map(|(&group, &experts)| (group, experts as u64)));
        for (layer, (&group, home)) in layers.iter().zip(placed).enumerate() {
            homes[group].push((home as usize, layer));
        }
        let placer = host.placement.placer();
        let HostTier { records: host_records, lent: host_lent, reserve: host_reserve, placement } = host;
        // The maps the host records write, one per physical stack, where the
        // placement writes any.
        let (bank_maps, maps) = match placement {
            Placement::Tier { bank_maps, tier_maps, lent, stage_slots } => {
                (Some((bank_maps, lent, stage_slots)), Some(tier_maps))
            }
            Placement::Bank { landing_maps } => (None, Some(landing_maps)),
            Placement::Replay => (None, None),
        };
        if let Some(maps) = &maps {
            assert_eq!(maps.len(), layers.len(), "each physical stack has its map");
        }
        // Each group's members, each physical stack with its map.
        let mut members = (0..records.len()).map(|_| Vec::new()).collect::<Vec<_>>();
        let mut maps = maps.map(Vec::into_iter);
        for (layer, (&group, &experts)) in layers.iter().zip(experts).enumerate() {
            members[group].push((layer, experts, maps.as_mut().map(|maps| maps.next().expect("each physical stack has its map"))));
        }
        let inbound = Arc::new(InboundTable::new(experts));
        let resolution = match placer {
            crate::planning::Placer::Tier => Resolution::AfterStore,
            crate::planning::Placer::Bank => Resolution::BeforeStamp,
        };
        let stack_homes: Vec<u32> = (0..layers.len())
            .map(|stack| {
                let group = layers[stack];
                let home = homes[group]
                    .iter()
                    .find(|&&(_, s)| s == stack)
                    .map(|&(h, _)| h)
                    .unwrap_or(0);
                u32::try_from(home).expect("home slot fits u32")
            })
            .collect();
        let host = host_records
            .iter()
            .zip(members)
            .zip(host_lent)
            .map(|((&count, members), lent)| {
                let hr = HostRecords::new(count, layers.len(), members, resolution, (lent, host_reserve), inbound.clone())
                    .with_last_visits(last_visits.to_vec());
                if placer == crate::planning::Placer::Bank {
                    hr.with_homes(stack_homes.clone())
                } else {
                    hr
                }
            })
            .collect::<Vec<_>>();
        let bank = BankRecords::new(records, &layers.iter().copied().zip(experts.iter().copied()).collect::<Vec<_>>(), bank_maps)
            .with_last_visits(last_visits.to_vec());
        // The ranking's pools: each group's decode capacity
        // ([`Self::capacity`]).
        let kept: Vec<usize> = match placer {
            crate::planning::Placer::Bank => host.iter().map(HostRecords::capacity).collect(),
            crate::planning::Placer::Tier => (0..records.len()).map(|group| bank.capacity(group)).collect(),
        };
        let time = {
            let directory = (&bank, &host[..], placer);
            let tiers = (0..records.len()).map(|group| Self::tiers_of(placer).iter().map(|&tier| Self::records_of(directory, group, tier)).collect::<Vec<_>>()).collect::<Vec<_>>();
            let behind = crate::planning::FlightDepth::PIPELINED.steps(super::DEPTHS as u64) as usize + super::DEPTHS;
            Time::new(&tiers, behind)
        };
        let observed_p_miss = {
            let times = time.lock();
            (0..records.len()).map(|group| Window::new(times.group_epoch(group))).collect()
        };
        let ranking = Reuse::ranking_with_footprints_and_depth(experts, layers, &kept, footprints, time.clone(), max_depths);
        if placer == crate::planning::Placer::Tier {
            let mut reuse = Reuse::of(&ranking);
            for (group, tier) in host.iter().enumerate() {
                reuse.set_host_records(group, tier.records() as usize);
            }
        }
        Self {
            bank,
            last_visits: last_visits.to_vec(),
            homes,
            placer,
            host,
            inbound,
            whole_layers: Arc::from([]),
            prompt_reads: HashMap::new(),
            prompt_layer_total: vec![(0, 0.0); layers.len()],
            token_reads: HashMap::new(),
            ranking,
            wanted: vec![BTreeSet::new(); layers.len()],
            unwanted: vec![BTreeSet::new(); layers.len()],
            stirred: false,
            withheld: None,
            reserve: vec![0; records.len()],
            decode_budget: vec![DecodeTransientBudget::default(); records.len()],
            group_splits: vec![true; records.len()],
            decode_params: None,
            observed_p_miss,
            copy_hits: vec![None; layers.len()],
            asked: 0,
            time,
            write_backs: vec![None; layers.len()],
            backs: HashMap::new(),
            seeding: Vec::new(),
        }
    }

    /// The tiers each group's records form under `placer`, in [`Time`]'s
    /// order: the one store alone (tier 0), or the bank (tier 0) beside its
    /// host tier (tier 1).
    fn tiers_of(placer: crate::planning::Placer) -> &'static [Tier] {
        match placer {
            crate::planning::Placer::Bank => &[Tier::COMPUTE],
            crate::planning::Placer::Tier => &[Tier::COMPUTE, Tier::HOST],
        }
    }

    /// The tier the host records are under `placer`: the one store, tier 0,
    /// or the host tier beside the bank.
    fn host_tier(&self) -> Tier {
        match self.placer {
            crate::planning::Placer::Bank => Tier::COMPUTE,
            crate::planning::Placer::Tier => Tier::HOST,
        }
    }

    /// The records group `group`'s `tier` holds storage for, its turnover's
    /// K (design §3.2): a resize changes it, and nothing else does (a lend
    /// or the promotions' reserve moves no record).
    fn records_of((bank, host, placer): (&BankRecords, &[HostRecords], crate::planning::Placer), group: usize, tier: Tier) -> u64 {
        match (placer, tier) {
            (crate::planning::Placer::Tier, Tier::COMPUTE) => bank.counts()[group] as u64,
            (crate::planning::Placer::Bank, Tier::COMPUTE) | (crate::planning::Placer::Tier, Tier::HOST) => u64::from(host[group].records()),
            (crate::planning::Placer::Bank, Tier::HOST) => unreachable!("the one store has no host tier"),
            (_, other) => unreachable!("directory has no storage for tier {other:?}"),
        }
    }

    /// Group `group`'s `tier` was resized: its turnover closes its epoch and
    /// restarts at the records it holds now (design §3.2).
    fn resized(&mut self, group: usize, tier: Tier) {
        let records = Self::records_of((&self.bank, &self.host, self.placer), group, tier);
        let whole = tier == Tier::COMPUTE && self.group_whole(group);
        self.time.lock().resized_with_whole(group, tier, records, whole);
    }

    /// The load's time ([`Time`]), for the ranking's, the ledger's and the
    /// clock writers' share of it.
    pub(crate) fn time(&self) -> &Time {
        &self.time
    }

    /// Place `layer`'s `expert` in the wanted and unwanted sets by whether
    /// the ranking's pool holds it (`top`), the bank holds it, and a
    /// placement takes a record for it.
    fn settle(&mut self, layer: usize, expert: usize, top: bool) {
        let held = self.bank.held(layer, expert).is_some();
        let placing = self.bank.placing((layer, expert));
        // Whether `set` holds `expert` exactly when `member`: whether it
        // gained it.
        let keep = |set: &mut BTreeSet<usize>, member: bool| match member {
            true => set.insert(expert),
            false => {
                set.remove(&expert);
                false
            }
        };
        let wanted = keep(&mut self.wanted[layer], top && !held && !placing);
        let unwanted = keep(&mut self.unwanted[layer], held && !top);
        self.stirred |= wanted | unwanted;
    }

    /// [`Self::settle`] `layer`'s `expert` after the bank's side of it
    /// changed, by the ranking's pool as it is now.
    fn resettle(&mut self, layer: usize, expert: usize) {
        let top = Reuse::of(&self.ranking).in_top(layer, expert);
        self.settle(layer, expert, top);
    }

    /// The one ranking, for its feed (`Stack`).
    pub fn ranking(&self) -> Ranking {
        self.ranking.clone()
    }

    /// The ranking as it is now.
    pub(in crate::experts) fn reuse_now(&self) -> std::sync::MutexGuard<'_, Reuse> {
        Reuse::of(&self.ranking)
    }

    /// Configure each physical stack's logical visit frequency per decode step
    /// (`>= 1`) in [`Reuse`] so pooled demand weights looped stacks
    /// proportionally to their marginal expected uses per charged byte.
    pub fn set_visit_counts(&mut self, visit_counts: &[usize]) {
        self.reuse_now().set_visit_counts(visit_counts);
        self.stirred = true;
    }

    /// Decode's capacity in group `group`, the one count of the records
    /// that keep the bank's experts: where the host places (the one
    /// store), its host records' ([`HostRecords::capacity`]: present less
    /// the lease and the reserve); beside a host tier, the bank's less its
    /// lent records, the scratch's ([`BankRecords::capacity`]).
    pub fn capacity(&self, group: usize) -> usize {
        match self.placer {
            crate::planning::Placer::Bank => self.host[group].capacity(),
            crate::planning::Placer::Tier => self.bank.capacity(group),
        }
    }

    /// Each group's decode capacity ([`Self::capacity`]), in group order:
    /// what the load publishes as the records its experts are held in.
    pub fn capacities(&self) -> Vec<usize> {
        (0..self.homes.len()).map(|group| self.capacity(group)).collect()
    }

    /// Single owner computing group `group`'s [`DecodeTransientBudget`] from
    /// live `m_active`, live empirical `observed_p_miss[group]` (falling back
    /// to uniform `1 - present / total_experts` before live misses are
    /// observed), and currently outstanding unretired `DemandLanding` leases.
    fn compute_group_decode_budget(
        &self,
        group: usize,
        m_active: usize,
        k: usize,
        lookahead_layers: usize,
    ) -> DecodeTransientBudget {
        let cap = self.capacity(group);
        let members = self.homes[group].len();
        let present = self.bank.counts()[group];
        let lent = self.bank.seeded_from(group);
        let avail = present.saturating_sub(lent);
        let max_floor = cap.saturating_sub(members).min(avail.saturating_sub(members));
        let outstanding_demand = self
            .bank
            .records(group)
            .iter()
            .filter(|record| matches!(record, crate::experts::records::Record::DemandLanding { .. }))
            .count()
            .min(max_floor);
        let total_experts: usize = self.homes[group]
            .iter()
            .map(|&(_, layer)| self.bank.experts(layer))
            .sum();
        if !self.group_splits[group] || present >= total_experts {
            return DecodeTransientBudget {
                demand_floor: outstanding_demand,
                promote_headroom: 0,
                stage_slots: 0,
            };
        }
        let e = self.homes[group]
            .iter()
            .map(|&(_, layer)| self.bank.experts(layer))
            .max()
            .unwrap_or(0);
        let uniform_p_miss = (1.0 - (present as f64 / total_experts.max(1) as f64)).clamp(0.0, 1.0);
        let p_miss = self.group_observed_p_miss(group).unwrap_or(uniform_p_miss);
        let mut budget = DecodeTransientBudget::compute(
            m_active,
            k,
            e,
            p_miss,
            cap,
            avail,
            members,
            lookahead_layers.min(members),
            members,
        );
        budget.demand_floor = budget.demand_floor.max(outstanding_demand).min(max_floor);
        budget
    }

    /// Group `group`'s pool is its capacity as it is now ([`Self::capacity`])
    /// less the promotions' reserve, that within the most a group reserves
    /// ([`most_reserved`]): taken again as a store grows or shrinks, a
    /// prompt group's lease is granted and returned, or the reserve
    /// changes, the only events that change it.
    fn resize_pool(&mut self, group: usize) {
        let capacity = self.capacity(group);
        let members = (0..self.bank.layers()).filter(|&layer| self.bank.group(layer) == group).count();
        if let Some((m_active, k, lookahead_layers)) = self.decode_params {
            let budget = self.compute_group_decode_budget(group, m_active, k, lookahead_layers);
            self.bank.set_stage_limit(group, budget.stage_slots);
            self.decode_budget[group] = budget;
            self.reserve[group] = budget.demand_floor;
        }
        self.reserve[group] = self.reserve[group].min(most_reserved(capacity, members));
        {
            let mut reuse = Reuse::of(&self.ranking);
            if self.placer == crate::planning::Placer::Tier {
                reuse.set_host_records(group, self.host[group].records() as usize);
            }
            reuse.resize(group, capacity - self.reserve[group]);
        }
        // The group's victims were prepared for the pool before.
        self.host[group].unprepare();
    }

    /// Configure the single-owner [`DecodeTransientBudget`] for every group on
    /// a discrete-GPU tiered bank and wire `Directory::reserve(group, demand_floor)`
    /// so `demand_free_floor() == demand_floor` and
    /// `demand_replenish_target() == demand_floor + promote_headroom`.
    pub(in crate::experts) fn configure_decode_budget(
        &mut self,
        m_active: usize,
        k: usize,
        lookahead_layers: usize,
    ) {
        assert!(self.placer == crate::planning::Placer::Tier, "the one store has no tiered decode transient budget");
        self.decode_params = Some((m_active, k, lookahead_layers));
        let groups = self.homes.len();
        for group in 0..groups {
            let budget = self.compute_group_decode_budget(group, m_active, k, lookahead_layers);
            self.bank.set_stage_limit(group, budget.stage_slots);
            self.decode_budget[group] = budget;
            self.reserve(group, budget.demand_floor);
        }
    }

    /// Whether `group`'s current backed bank record count is large enough to
    /// hold every expert of all its member stacks (`present >= total_experts`).
    /// When true, `free >= unheld` holds by pigeonhole principle so no static
    /// `demand_floor` reserve is needed.
    pub(in crate::experts) fn group_fits_all_experts(&self, group: usize) -> bool {
        let total_experts: usize = self.homes[group]
            .iter()
            .map(|&(_, layer)| self.bank.experts(layer))
            .sum();
        let present = match self.placer {
            crate::planning::Placer::Tier => self.bank.counts()[group],
            crate::planning::Placer::Bank => self.host[group].records() as usize,
        };
        present >= total_experts
    }

    /// Member layer indices belonging to `group`.
    pub(in crate::experts) fn group_layers(&self, group: usize) -> impl Iterator<Item = usize> + '_ {
        self.homes[group].iter().map(|&(_, layer)| layer)
    }

    /// Update whether `group` splits decode through M7 async DMA. Groups that
    /// run `RunStage::Whole` (such as a 16-slot/layer DSpark draft group) keep
    /// `demand_floor = 0` (`vram_reserve = 0`) even when target decode runs at
    /// `M > 1`.
    pub(in crate::experts) fn set_group_splitting(&mut self, group: usize, splits: bool) {
        if self.group_splits[group] == splits {
            return;
        }
        self.group_splits[group] = splits;
        if let Some((m_active, k, lookahead_layers)) = self.decode_params {
            self.configure_decode_budget(m_active, k, lookahead_layers);
        }
    }

    /// Live active decode batch width `m_active` (`1` before configured).
    pub(in crate::experts) fn decode_rows(&self) -> usize {
        self.decode_params.map_or(1, |(m_active, _, _)| m_active.max(1))
    }

    /// Track the live current decode batch width `m_active` (from `Told::Began`
    /// and `claim_demand_slots`) so `demand_floor` covers the current step's
    /// single-layer verify burst (`overflow == 0`) without permanently locking
    /// to an occasional `M_max = 16` spike.
    pub(in crate::experts) fn set_decode_rows(&mut self, m_active: usize) {
        let m_active = m_active.max(1);
        if let Some((current_m, k, lookahead_layers)) = self.decode_params {
            if m_active != current_m {
                self.configure_decode_budget(m_active, k, lookahead_layers);
            }
        }
    }

    /// Group `group`'s turnover-windowed empirical miss fraction, if observed.
    fn group_observed_p_miss(&self, group: usize) -> Option<f64> {
        let epoch = self.time.lock().group_epoch(group);
        let (prev, curr) = self.observed_p_miss[group].snapshot(epoch)?;
        let misses = prev.misses + curr.map_or(0, |c| c.misses);
        let active = prev.active + curr.map_or(0, |c| c.active);
        (active > 0).then(|| (misses as f64 / active as f64).clamp(0.0, 1.0))
    }

    /// Record one deduplicated single-layer demand miss count (`misses` out of
    /// `min(E, rows * K)`) for `group`, updating the group's turnover-windowed
    /// empirical `p_miss` (`horizon::Window` on `group_epoch`) and refreshing
    /// `demand_floor` without resizing unless the integer floor changes.
    ///
    /// Must be called strictly once per `(step, layer)` (including true all-hit
    /// `0`, excluding maintenance replenish calls, and aggregated across Phase A
    /// + all Phase B chunks for that layer).
    pub(in crate::experts) fn observe_demand_misses(&mut self, group: usize, misses: usize, rows: usize) {
        let Some((m_active, k, lookahead_layers)) = self.decode_params else {
            return;
        };
        let rows = rows.max(1);
        let e = self.homes[group]
            .iter()
            .map(|&(_, layer)| self.bank.experts(layer))
            .max()
            .unwrap_or(0);
        let w_active = e.min(rows.saturating_mul(k));
        if w_active == 0 {
            return;
        }
        let epoch = self.time.lock().group_epoch(group);
        let tally = self.observed_p_miss[group].count(epoch);
        tally.misses = tally.misses.saturating_add(misses.min(w_active) as u64);
        tally.active = tally.active.saturating_add(w_active as u64);
        let next = self.group_observed_p_miss(group).unwrap_or(0.0);
        // Compute steady-state budget without letting transient in-flight
        // `outstanding_demand` bounce `self.reserve[group]` (which triggers
        // `Reuse::resize` + `HostRecords::unprepare`) on every layer.
        let prev_floor = self.decode_budget[group].demand_floor;
        let mut budget = self.compute_group_decode_budget(group, m_active, k, lookahead_layers);
        let cap = self.capacity(group);
        let members = self.homes[group].len();
        let present = self.bank.counts()[group];
        let lent = self.bank.seeded_from(group);
        let avail = present.saturating_sub(lent);
        let steady_floor = if self.group_splits[group] && !self.group_fits_all_experts(group) {
            DecodeTransientBudget::compute(
                m_active,
                k,
                e,
                next,
                cap,
                avail,
                members,
                lookahead_layers.min(members),
                members,
            )
            .demand_floor
        } else {
            0
        };
        budget.demand_floor = steady_floor;
        self.decode_budget[group] = budget;
        if steady_floor != prev_floor {
            self.reserve(group, steady_floor);
        }
    }

    /// Group `group`'s turnover-windowed empirical miss fraction, if observed.
    #[cfg(test)]
    pub(in crate::experts) fn observed_p_miss(&self, group: usize) -> Option<f64> {
        self.group_observed_p_miss(group)
    }

    /// Group `group`'s configured [`DecodeTransientBudget`].
    #[cfg(test)]
    pub(in crate::experts) fn decode_budget(&self, group: usize) -> DecodeTransientBudget {
        self.decode_budget[group]
    }

    /// Number of currently `Record::Free` slots in `group`.
    #[cfg(test)]
    pub fn bank_free_count(&self, group: usize) -> usize {
        self.bank.free(group).count()
    }

    /// Group `group` keeps `records` of its records free or releasing from
    /// now, beyond what its wants take: the ranking's pool is its capacity
    /// less them. Only where promotions place from a host tier.
    pub fn reserve(&mut self, group: usize, records: usize) {
        assert!(self.placer == crate::planning::Placer::Tier, "the one store promotes nothing");
        let members = self.layer_groups().iter().filter(|&&of| of == group).count();
        let capacity = self.capacity(group);
        let most = most_reserved(capacity, members);
        assert!(records <= most, "a reserve of {records} of group {group}'s capacity of {capacity}, beyond {most}");
        if std::mem::replace(&mut self.reserve[group], records) != records {
            self.resize_pool(group);
            self.stirred = true;
        }
    }

    /// Group `group`'s reserve ([`Self::reserve`]).
    pub fn reserved(&self, group: usize) -> usize {
        self.reserve[group]
    }

    /// Each layer's experts.
    pub fn layer_experts(&self) -> Vec<usize> {
        (0..self.bank.layers()).map(|layer| self.bank.experts(layer)).collect()
    }

    /// Each layer's group.
    pub fn layer_groups(&self) -> Vec<usize> {
        (0..self.bank.layers()).map(|layer| self.bank.group(layer)).collect()
    }

    /// The read path's mirror of where every expert is
    /// ([`InboundTable`]), which a posted read claims beside residency.
    pub fn inbound(&self) -> Arc<InboundTable> {
        self.inbound.clone()
    }

    /// Group `group`'s host records.
    pub fn host(&self, group: usize) -> &HostRecords {
        &self.host[group]
    }

    /// Every group's host records, in group order.
    pub fn hosts(&self) -> &[HostRecords] {
        &self.host
    }

    /// The host records of `layer`'s group.
    fn tier(&mut self, layer: usize) -> &mut HostRecords {
        let group = self.bank.group(layer);
        &mut self.host[group]
    }

    /// Claim a landing of `layer`'s `expert` in its group's host tier,
    /// leaving `keep` of the reserve's records or the experts still lacked
    /// where fewer, the record taken as `taking` says, where `admit`'s
    /// victim test admits it ([`HostRecords::claim`]). Every landing of an
    /// expert, whoever lands it, claims it here, so no place test differs
    /// from its claim. Short without a tier.
    pub fn claim_landing(&mut self, layer: usize, expert: usize, keep: usize, taking: Taking, admit: impl Admit) -> Claim {
        self.tier(layer).claim((layer, expert), keep, taking, admit)
    }

    /// Unconditional `O(1)` landing claim into `layer`'s group host tier
    /// without scanning victims or touching `HostRecords::refill_cache`.
    pub fn claim_landing_unconditional(&mut self, layer: usize, expert: usize, taking: Taking) -> Claim {
        self.tier(layer).claim_unconditional((layer, expert), taking)
    }

    /// Transient `O(1)` landing claim into `layer`'s group host tier for a
    /// rejected `tier_copy_dma` prefill read: never mapped in `tier_map`,
    /// counted in `reserved()` so `refill_tier()` never evicts hotter
    /// `Host::Kept` residents, and recycled directly to `Host::Ready` once its
    /// `PrefillFill` copy unholds it.
    pub fn claim_landing_transient(&mut self, layer: usize, expert: usize, taking: Taking) -> Claim {
        self.tier(layer).claim_transient((layer, expert), taking)
    }

    /// Whether `(layer, expert)` is held in or being placed into the bank
    /// (`VRAM`, including `0..lent` decode slots) on `Placer::Tier`, so a
    /// non-covering host tier must not duplicate it (`VRAM ∩ HostTier = ∅`).
    pub(crate) fn in_bank(&self, layer: usize, expert: usize) -> bool {
        self.placer == crate::planning::Placer::Tier
            && (self.bank.held(layer, expert).is_some() || self.bank.placing((layer, expert)))
    }

    /// Claim a read-ahead landing of `layer`'s `expert` named for `step`
    /// with the ledger's probability `p` (design §3.7): [`Self::claim_landing`]
    /// with the candidate's rank from `Reuse::expected_with` (replacing
    /// `step`'s lead term by `p`, never mixing) tested against the victim
    /// at the host records' move τ ([`outranking`]).
    ///
    /// When `path_cost_uses > 0.0` (unhidden wire cost plus expected
    /// replacement miss cost `1 - p`), evicting a non-banked resident requires
    /// `candidate.expected().uses() > victim.expected().uses() + path_cost_uses / footprint`,
    /// preventing low-probability speculative guesses from churning warm
    /// residents on a full tier.
    #[allow(clippy::too_many_arguments)]
    pub fn claim_ahead(
        &mut self,
        layer: usize,
        expert: usize,
        keep: usize,
        taking: Taking,
        step: Step,
        p: f64,
        path_cost_uses: f64,
    ) -> Claim {
        let (group, tier) = (self.bank.group(layer), self.host_tier());
        if !self.host[group].covers() && self.in_bank(layer, expert) {
            return Claim::Short;
        }
        let reuse = Reuse::of(&self.ranking);
        let candidate = reuse.rank_of(layer, expert, reuse.expected_with(layer, expert, tier, step, p));
        let ranker = reuse.ranker(group, tier, Reader::Move);
        let at = self.host[group].progress().map(|p| (p.sequence, p.layer));
        let path_cost = if path_cost_uses.is_finite() && path_cost_uses > 0.0 {
            path_cost_uses / ranker.footprint(layer) as f64
        } else {
            0.0
        };
        if path_cost > 0.0 {
            let cand_uses = candidate.expected().uses();
            let admit = (store_rank(ranker, &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at), move |kept: Kept, victim: Rank| {
                kept == Kept::Banked || cand_uses > victim.expected().uses() + path_cost
            });
            self.host[group].claim((layer, expert), keep, taking, admit)
        } else {
            self.host[group].claim((layer, expert), keep, taking, outranking(ranker, &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at, candidate))
        }
    }

    /// Claim a carryover prefetch landing of `layer`'s `expert` in its group's
    /// host tier, leaving `keep` reserve records, admitted iff `net_benefit_uses > 0`
    /// and (when the tier is full and evicting a non-banked resident)
    /// online-calibrated expected turnover uses (`cand_uses * cal_factor`)
    /// strictly exceed the victim's expected turnover uses plus unhidden path
    /// and expected replacement miss cost (`victim_uses + path_cost_uses / footprint`).
    #[allow(clippy::too_many_arguments)]
    pub fn claim_carryover(
        &mut self,
        layer: usize,
        expert: usize,
        keep: usize,
        taking: Taking,
        net_benefit_uses: f64,
        cal_factor: f64,
        path_cost_uses: f64,
    ) -> Claim {
        if !(net_benefit_uses.is_finite() && net_benefit_uses > 0.0) {
            return Claim::Short;
        }
        let (group, tier) = (self.bank.group(layer), self.host_tier());
        if !self.host[group].covers() && self.in_bank(layer, expert) {
            return Claim::Short;
        }
        let reuse = Reuse::of(&self.ranking);
        let ranker = reuse.ranker(group, tier, Reader::Move);
        let at = self.host[group].progress().map(|p| (p.sequence, p.layer));
        let candidate = store_rank(ranker, &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at)((layer, expert), None);
        let cal = if cal_factor.is_finite() { cal_factor.clamp(0.0, 1.0) } else { 0.0 };
        let path_cost = if path_cost_uses.is_finite() && path_cost_uses > 0.0 {
            path_cost_uses / ranker.footprint(layer) as f64
        } else {
            0.0
        };
        let cand_uses = candidate.expected().uses() * cal;
        let admit = (store_rank(ranker, &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at), move |kept: Kept, victim: Rank| {
            let victim_uses = match kept {
                Kept::Banked => 0.0,
                Kept::Alone => victim.expected().uses(),
            };
            cand_uses > victim_uses + path_cost
        });
        self.host[group].claim((layer, expert), keep, taking, admit)
    }

    /// Replace the active `Source::Token` predicted-use set (`p > 0.0`) for
    /// the upcoming drafted/active burst, invalidating any stale prepared
    /// demand victims if the set changed. Each prediction's probability `p` is
    /// priced directly into the expert's expected future uses in [`store_rank`]
    /// (`Ranker::expected_with_override`) against every victim's reuse rank.
    pub fn set_token_reads(&mut self, reads: impl IntoIterator<Item = (Staged, Step, f64)>) {
        let mut next = HashMap::new();
        for (staged, step, p) in reads {
            if p.is_finite() && p > 0.0 {
                let p = p.min(1.0);
                next.entry(staged)
                    .and_modify(|entry: &mut (Step, f64)| {
                        if step < entry.0 || (step == entry.0 && p > entry.1) {
                            *entry = (step, p);
                        }
                    })
                    .or_insert((step, p));
            }
        }
        if self.token_reads != next {
            self.token_reads = next;
            for host in &mut self.host {
                host.unprepare();
            }
        }
    }

    /// Clear all `Source::Token` eviction-protection entries (e.g. when a
    /// request closes).
    pub fn clear_token_reads(&mut self) {
        if !self.token_reads.is_empty() {
            self.token_reads.clear();
            for host in &mut self.host {
                host.unprepare();
            }
        }
    }

    /// Whether `layer`'s group host tier has an empty ready record beyond its
    /// reserve and cut-in pool (so a landing takes a free slot with zero eviction).
    pub fn host_has_free_slot(&self, layer: usize) -> bool {
        self.host(self.bank.group(layer)).has_free_slot()
    }

    /// Claim a background host-tier landing for a cold expert read into the
    /// conveyor (`Scratch::land_conveyed`): admitted whenever the tier covers
    /// every expert (`HostRecords::covers`); otherwise skips experts already
    /// held or placing in non-lent VRAM (`VRAM ⊥ HostTier`) and takes a free
    /// ready record or displaces a kept record only when the expert outranks
    /// its victim in the reuse ranking (beside `read` and pending prompt reads).
    pub fn claim_conveyed(&mut self, layer: usize, expert: usize, read: Option<Step>) -> Claim {
        let group = self.bank.group(layer);
        if self.host[group].covers() {
            return self.host[group].claim_unconditional((layer, expert), Taking::Out);
        }
        if self.in_bank(layer, expert) {
            return Claim::Short;
        }
        let tier = self.host_tier();
        let reuse = Reuse::of(&self.ranking);
        let ranker = reuse.ranker(group, tier, Reader::Move);
        let at = self.host[group].progress().map(|p| (p.sequence, p.layer));
        let candidate = store_rank(ranker, &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at)((layer, expert), read);
        self.host[group].claim((layer, expert), 0, Taking::Out, outranking(ranker, &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at, candidate))
    }

    /// Where `layer`'s `expert` is in its group's host tier: lacked
    /// without a tier.
    pub fn located(&self, layer: usize, expert: usize) -> Located {
        self.host(self.bank.group(layer)).located((layer, expert))
    }

    /// Whether a landing of `layer`'s `expert` into its group's host tier is
    /// in flight: whoever lands it, nothing else reads it.
    pub fn lands(&self, layer: usize, expert: usize) -> bool {
        self.host(self.bank.group(layer)).lands((layer, expert))
    }

    /// Whether background covering of 100%-resident groups is enabled.
    ///
    /// On `Placer::Tier` (discrete GPU + host tier), the host tier's backing
    /// is separate from VRAM slots and is always covered. On `Placer::Bank`
    /// (unified memory), macOS Metal `MTLBuffer`s are demand-paged into
    /// `phys_footprint` only on write: eagerly faulting never-routed experts
    /// of a 100%-resident group (e.g. a draft group) while another group in
    /// the same bank is partial increases `phys_footprint` and steals hot
    /// target slots from the partial group. Cover on `Placer::Bank` when the
    /// OS commits bank backing upfront (Linux) or when every group fits whole.
    fn should_cover(&self) -> bool {
        self.placer == crate::planning::Placer::Tier
            || !cfg!(target_os = "macos")
            || (0..self.homes.len()).all(|group| self.group_fits_all_experts(group))
    }

    /// Claim a background cover landing of `(layer, expert)` in its group's
    /// host tier:
    /// - When the host tier alone covers all experts (`HostRecords::covers`),
    ///   takes a free ready slot (`keep`, never evicting).
    /// - When VRAM + host tier cover all experts disjointly (`!covers()` on
    ///   `Placer::Tier`), skips experts already in VRAM (`in_bank`), preserves
    ///   `host.reserve()`, and admits only when a free ready slot exists above
    ///   `reserve + pool` or strictly enough unheld `Kept::Banked` duplicates
    ///   exist so `refill_tier` never evicts a `Kept::Alone` resident.
    pub fn claim_cover(&mut self, layer: usize, expert: usize, keep: usize, taking: Taking) -> Claim {
        let group = self.bank.group(layer);
        if self.host[group].covers() {
            return self.host[group].claim((layer, expert), keep, taking, (|_, _| (), |_, _| false));
        }
        if self.in_bank(layer, expert) || !self.host[group].can_accept_disjoint_cover() {
            return Claim::Short;
        }
        let reserve = self.host[group].reserve();
        self.host[group].claim(
            (layer, expert),
            reserve,
            taking,
            (|_, _| (), |kept, _| kept == Kept::Banked),
        )
    }

    /// Whether `group` is on `Placer::Tier`, its host tier alone does not
    /// cover all experts (`!host.covers()`), and its currently held VRAM
    /// experts plus unlent host tier records past `reserve + pool` cover every
    /// expert of `group` disjointly (leaving zero choice of which remaining
    /// non-VRAM experts to keep in RAM).
    fn group_disjoint_covers(&self, group: usize) -> bool {
        if self.placer != crate::planning::Placer::Tier || self.host[group].covers() {
            return false;
        }
        let host = &self.host[group];
        let host_usable = (host.records() as usize)
            .saturating_sub(host.lent() as usize)
            .saturating_sub(host.reserve() + host.pool());
        if host_usable == 0 {
            return false;
        }
        let bank_held: usize = self.homes[group]
            .iter()
            .map(|&(_, layer)| self.bank.held_count(layer))
            .sum();
        bank_held.saturating_add(host_usable) >= host.experts()
    }

    /// The experts the tier's cover reads next, at most `count`: of each
    /// group whose store covers its experts outside lent records
    /// ([`HostRecords::covers`]), or whose combined unlent VRAM + host tier
    /// covers every expert disjointly (`Placer::Tier`), those it lacks (and
    /// for disjoint cover, that are not already in VRAM) that `skip` does not
    /// pass over (another read carries them), round-robin across layers so
    /// early requests benefit across every layer even while cover is in
    /// progress. None where covering is disabled or no group covers its
    /// experts.
    pub fn cover_order(&self, count: usize, skip: impl Fn(Staged) -> bool) -> Vec<Staged> {
        if !self.should_cover() || count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        for (group, tier) in self.host.iter().enumerate() {
            let need = count.saturating_sub(out.len());
            if need == 0 {
                break;
            }
            if tier.covers() {
                out.extend(tier.lacking_round_robin(need, &skip));
            } else if self.group_disjoint_covers(group) && tier.can_accept_disjoint_cover() {
                out.extend(tier.lacking_round_robin(need, |staged| {
                    self.in_bank(staged.0, staged.1) || skip(staged)
                }));
            }
        }
        out
    }

    /// Idle background warmup candidates for the pageable `HostOverflow` cache
    /// on partial `Placer::Tier` groups: returns `(group, staged)` pairs for
    /// experts absent from VRAM, pinned `HostTier`, `HostOverflow`, and `skip`,
    /// bounded by `overflow_free(group)` and ordered round-robin across layers.
    ///
    /// Warming strictly into `HostOverflow` (never filling pinned `HostTier`'s
    /// empty slots with unrouted experts) preserves full empty-slot prefill
    /// seeding and prefetch admission on `HostTier` while still populating
    /// unused pageable RAM beyond the driver's pinned aperture (#460, #377).
    pub fn overflow_idle_warm_order(
        &self,
        count: usize,
        overflow_free: impl Fn(usize) -> usize,
        skip: impl Fn(Staged) -> bool,
    ) -> Vec<(usize, Staged)> {
        if self.placer != crate::planning::Placer::Tier || count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        for (group, tier) in self.host.iter().enumerate() {
            if tier.covers() {
                continue;
            }
            let free = overflow_free(group);
            let need = count.saturating_sub(out.len()).min(free);
            if need == 0 {
                continue;
            }
            for staged in tier.lacking_round_robin(need, |staged| {
                self.in_bank(staged.0, staged.1) || skip(staged)
            }) {
                out.push((group, staged));
            }
        }
        out
    }

    /// Whether a group whose store covers its experts outside lent records
    /// (or disjointly across VRAM + host tier with free/banked cover room
    /// available right now) lacks one, which the cover reads ([`Self::cover_order`]).
    pub fn cover_pending(&self) -> bool {
        self.should_cover()
            && self.host.iter().enumerate().any(|(group, tier)| {
                if tier.covers() {
                    tier.lacked() > 0
                } else {
                    self.group_disjoint_covers(group)
                        && tier.can_accept_disjoint_cover()
                        && tier
                            .lacking_unskipped(|staged| self.in_bank(staged.0, staged.1))
                            .next()
                            .is_some()
                }
            })
    }

    /// The lender's bank group and its lent records `[0, count)`, beside a host
    /// tier (`None` on unified memory / offline replay).
    pub fn lender(&self) -> Option<(usize, usize)> {
        self.bank.lent()
    }

    /// Whether bank record `record` of group `group` is currently `Record::Free`.
    pub fn bank_record_free(&self, group: usize, record: usize) -> bool {
        self.bank.is_free(group, record)
    }

    /// Total number of bank record slots in `group`.
    pub fn bank_record_count(&self, group: usize) -> usize {
        self.bank.records(group).len()
    }

    /// The `(layer, expert)` currently held in `Record::Held` at `(group, record)`,
    /// if any.
    pub fn bank_held_at(&self, group: usize, record: usize) -> Option<Staged> {
        match self.bank.records(group).get(record).copied() {
            Some(Record::Held(staged)) => Some(staged),
            _ => None,
        }
    }

    /// The `StampedMap` `FROM` step currently stored for `(layer, expert)`.
    pub fn bank_map_from(&self, layer: usize, expert: usize) -> Step {
        self.bank.map_from(layer, expert)
    }

    /// Inspect bank record `record` of group `group`.
    pub(in crate::experts) fn bank_record(&self, group: usize, record: usize) -> Option<crate::experts::records::Record> {
        self.bank.records(group).get(record).copied()
    }

    /// Whether group `group` currently has any bank record leased to a prompt group.
    pub fn group_has_lent(&self, group: usize) -> bool {
        self.bank.has_lent(group)
    }

    /// Whether every group's host tier keeps every expert of its layers,
    /// none without a tier: no decode miss reads the file.
    pub fn tier_complete(&self) -> bool {
        self.host.iter().all(HostRecords::complete)
    }

    /// Bind the live per-layer `POLICY_WHOLE` flags (`Telemetry::whole_flags`)
    /// so mid-flight victim selection never evicts a published whole layer.
    pub fn bind_whole_layers(&mut self, whole: Arc<[AtomicBool]>) {
        if self.placer == crate::planning::Placer::Bank {
            for host in &mut self.host {
                host.bind_protected_layers(Arc::clone(&whole));
            }
        }
        self.whole_layers = whole;
    }

    /// Whether physical stack `layer` currently has `POLICY_WHOLE` published on the device.
    fn is_layer_whole_published(&self, layer: usize) -> bool {
        self.whole_layers
            .get(self.bank.last_visit(layer))
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// Whether group `group`'s host tier keeps every expert of its layers
    /// where no flight takes it ([`HostRecords::settled`]); false where the
    /// bank has no tier.
    pub fn group_tier_settled(&self, group: usize) -> bool {
        self.host[group].settled()
    }

    /// Restrict every group's host tier to static EP-owned expert ranges
    /// (`owns(stack, expert)`), called once at load before any landings run.
    pub fn restrict_owned_experts(&mut self, owns: impl Fn(usize, usize) -> bool) {
        for tier in &mut self.host {
            tier.restrict_owned_experts(&owns);
        }
    }

    /// Whether every group's layers are whole in Tier 0 (no expert of any
    /// group can miss Tier 0). On unified memory this equals `tier_complete()`;
    /// on discrete GPUs it is true only when every expert is held in VRAM.
    pub fn all_groups_whole(&self) -> bool {
        (0..self.host.len()).all(|group| self.group_whole(group))
    }

    /// Whether no expert of `layer` can miss Tier 0: every expert `0..E` is
    /// held in the bank (`Placer::Tier`) or kept in the one store (`Placer::Bank`).
    pub fn layer_whole(&self, layer: usize) -> bool {
        let group = self.bank.group(layer);
        let experts = self.bank.experts(layer);
        match self.placer {
            crate::planning::Placer::Tier => (0..experts).all(|expert| self.bank.held(layer, expert).is_some()),
            crate::planning::Placer::Bank => self.host[group].layer_complete(layer, experts),
        }
    }

    /// Whether no expert of group `group`'s layers can miss, every one
    /// mapped where a pass reads it in place: beside a host tier, held in
    /// the bank; where the host places, kept in the one store, whose
    /// records are the bank's, its lent records among them.
    pub fn group_whole(&self, group: usize) -> bool {
        match self.placer {
            crate::planning::Placer::Tier => (0..self.bank.layers())
                .filter(|&layer| self.bank.group(layer) == group)
                .all(|layer| self.layer_whole(layer)),
            crate::planning::Placer::Bank => self.host[group].complete(),
        }
    }

    /// Whether every expert `0..E` of `layer` is currently kept at its home
    /// record (`home(layer) + expert`), so every slab in `[home .. home + E)`
    /// is backed and holds its expert weight.
    pub fn layer_at_home(&self, layer: usize) -> bool {
        let group = self.bank.group(layer);
        let home = self.home(layer);
        (0..self.bank.experts(layer)).all(|expert| match self.placer {
            crate::planning::Placer::Tier => self.bank.held(layer, expert) == Some(home + expert),
            crate::planning::Placer::Bank => {
                self.host[group].kept_record((layer, expert)).is_some_and(|record| record as usize == home + expert)
            }
        })
    }

    /// Whether every expert of group `group`'s layers is at its home record
    /// ([`Self::home`]), which a route then sources without the map.
    pub fn group_at_home(&self, group: usize) -> bool {
        (0..self.bank.layers())
            .filter(|&layer| self.bank.group(layer) == group)
            .all(|layer| self.layer_at_home(layer))
    }

    /// Whether every expert of every group is currently at its home record.
    pub fn all_groups_at_home(&self) -> bool {
        (0..self.homes.len()).all(|group| self.group_at_home(group))
    }

    /// Whether any group currently has enough backed records to hold all of
    /// its experts (`group_fits_all_experts`) while not yet settled at home.
    pub fn any_group_needs_rehome(&self) -> bool {
        (0..self.homes.len()).any(|group| self.group_fits_all_experts(group) && !self.group_at_home(group))
    }

    /// Between flights (when zero steps are running and no copies or reads are
    /// in flight), settle pending/staging/releasing/answering/graced records
    /// across every group so idle-boundary rehoming sees every backed record idle.
    pub(in crate::experts) fn settle_idle_for_rehome(
        &mut self,
        frontier: Step,
        can_release_stage: impl FnMut(usize, usize) -> bool,
    ) {
        self.bank.settle_idle(frontier, can_release_stage);
        for host in &mut self.host {
            host.settle_idle(frontier);
        }
    }

    /// Plan an idle-boundary rehome and missing-expert fill for `group` when
    /// `group_fits_all_experts(group) && !group_at_home(group)`. Returns `None`
    /// if the group is already at home, does not fit all experts, or is not
    /// completely idle (`group_idle_for_rehome` / `idle_for_rehome`).
    pub(crate) fn plan_group_rehome(&self, group: usize) -> Option<GroupRehomePlan> {
        if !self.group_fits_all_experts(group) || self.group_at_home(group) {
            return None;
        }
        let total_experts: usize = self.homes[group]
            .iter()
            .map(|&(_, stack)| self.bank.experts(stack))
            .sum();
        let idle = match self.placer {
            crate::planning::Placer::Tier => self.bank.group_idle_for_rehome(group, total_experts),
            crate::planning::Placer::Bank => self.host[group].idle_for_rehome(total_experts),
        };
        if !idle {
            return None;
        }
        let mut moved: Vec<(Staged, usize, usize)> = Vec::new();
        let mut from_host: Vec<(Staged, u32, usize)> = Vec::new();
        let mut from_disk: Vec<(usize, Vec<u64>)> = Vec::new();
        for &(home, stack) in &self.homes[group] {
            let experts = self.bank.experts(stack);
            let mut disk_experts: Vec<u64> = Vec::new();
            for expert in 0..experts {
                let target = home + expert;
                let current = match self.placer {
                    crate::planning::Placer::Tier => self.bank.held(stack, expert),
                    crate::planning::Placer::Bank => {
                        self.host[group].kept_record((stack, expert)).map(|r| r as usize)
                    }
                };
                match current {
                    Some(cur) if cur == target => {}
                    Some(cur) => moved.push(((stack, expert), cur, target)),
                    None => {
                        if self.placer == crate::planning::Placer::Tier {
                            if let Some(host_rec) = self.host[group].kept_record((stack, expert)) {
                                from_host.push(((stack, expert), host_rec, target));
                                continue;
                            }
                        }
                        disk_experts.push(expert as u64);
                    }
                }
            }
            if !disk_experts.is_empty() {
                from_disk.push((stack, disk_experts));
            }
        }
        let free_slot = match self.placer {
            crate::planning::Placer::Tier => self.bank.free(group).next(),
            crate::planning::Placer::Bank => self.host[group].first_ready(),
        };
        Some(GroupRehomePlan { group, moved, free_slot, from_host, from_disk })
    }

    /// Commit the moved experts of `group` after `SlabTensor::permute_slots`
    /// succeeded at idle boundary.
    pub(crate) fn commit_group_rehome(&mut self, group: usize, moved: &[(Staged, usize, usize)]) {
        match self.placer {
            crate::planning::Placer::Tier => {
                self.bank.rehome_group(group, moved);
                for &(staged, _, _) in moved {
                    self.resettle(staged.0, staged.1);
                }
            }
            crate::planning::Placer::Bank => {
                let host_moved: Vec<(Staged, u32, u32)> = moved
                    .iter()
                    .map(|&(staged, old, new)| {
                        (
                            staged,
                            u32::try_from(old).expect("bank record fits u32"),
                            u32::try_from(new).expect("bank record fits u32"),
                        )
                    })
                    .collect();
                self.host[group].rehome_kept(&host_moved);
            }
        }
    }

    /// Commit newly loaded missing experts directly at their free home slots in
    /// `group` after H2D copy or bounded disk import succeeded at idle boundary.
    pub(crate) fn commit_group_home_experts(&mut self, group: usize, loaded: &[(Staged, usize)]) {
        match self.placer {
            crate::planning::Placer::Tier => {
                for &(staged, record) in loaded {
                    self.bank.hold_at_home(staged, record);
                    self.host[group].banked(staged);
                    self.resettle(staged.0, staged.1);
                }
            }
            crate::planning::Placer::Bank => {
                for &(staged, record) in loaded {
                    let rec = u32::try_from(record).expect("bank record fits u32");
                    self.host[group].keep_at_home(rec, staged);
                }
            }
        }
    }

    /// Claim a demand landing of `layer`'s `expert` while the device is
    /// parked at `park`, leaving no reserve but the records set aside for
    /// cut-ins, which a cut-in's park takes too ([`Self::set_pool`]): where
    /// none is ready, one a kept record's unmapping frees at once, any the
    /// parked step's route did not resolve there (`read`) and no earlier
    /// group's step may still resolve ([`HostRecords::claim_demand`]), its
    /// unmapping stored before the claim returns, so before the landing
    /// writes the record. Short without a tier.
    pub fn claim_demand(&mut self, (layer, expert): Staged, demand: Demand, read: &[(usize, u32)], park: &Park) -> Claim {
        let group = self.bank.group(layer);
        let read = |record| read.contains(&(group, record));
        let at = Some((park.point.sequence, park.point.layer));
        if let Some(claim) = self.host[group].claim_prepared((layer, expert), demand, read, |_| false, park) {
            return claim;
        }
        let reuse = Reuse::of(&self.ranking);
        let rank = store_rank(reuse.ranker(group, self.host_tier(), Reader::Move), &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at);
        self.host[group].claim_demand((layer, expert), demand, rank, read, park)
    }

    /// The posted read of `layer`'s `expert`, which no record took, ended
    /// unlanded or was never made ([`HostRecords::unposted`]).
    pub fn unposted(&mut self, layer: usize, expert: usize) {
        self.tier(layer).unposted((layer, expert));
    }

    /// Prepare `layer`'s group's demand victims, `depth` of them
    /// ([`HostRecords::prepare_demand`]), at the ranking as it is now, at
    /// step `sequence`: where a claim took any, or they were prepared at an
    /// earlier step (the ranking moves by steps).
    pub fn prepare_demand(&mut self, layer: usize, needed: usize, sequence: Step) {
        let group = self.bank.group(layer);
        if !self.host[group].unprepared(sequence, needed) {
            return;
        }
        // Prepare enough victims for every layer of this group in the step
        // (capped at the group's extent), so a multi-layer decode step scans
        // the group's records once rather than once per layer.
        let layers = self.layer_groups().iter().filter(|&&of| of == group).count().max(1);
        let depth = (needed * layers).min(self.host[group].records() as usize);
        let reuse = Reuse::of(&self.ranking);
        let at = self.host[group]
            .progress()
            .filter(|p| p.sequence >= sequence)
            .map(|p| (p.sequence, p.layer))
            .or(Some((sequence, self.last_visits[layer])));
        let rank = store_rank(reuse.ranker(group, self.host_tier(), Reader::Move), &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at);
        self.host[group].prepare_demand(rank, depth, sequence);
    }

    /// `layer`'s `expert` landed whole into tier record `record`, read at
    /// step `read`, and its landing mapped it ([`HostRecords::landed`]),
    /// ranked by its reuse beside that read (none where no step read it). A
    /// copy of an expert the bank holds (a landing a promotion or seed
    /// committed during) is banked: the tier holds alone only what the bank
    /// lacks. The one move of the host records' tier (design §3.2: a landing
    /// fills the record its claim took), a written write-back's among them
    /// ([`Self::written_back`]).
    pub fn landed(&mut self, layer: usize, record: HostRecord, expert: usize, read: Option<Step>) {
        self.landed_inner(layer, record, expert, read, true);
    }

    /// Like [`Self::landed`], for prompt-group conveyor landings: does not
    /// count a decode turnover move on [`Time`] because prompt chunks do not
    /// advance the decode token clock (counting thousands of zero-token
    /// prefill landings would collapse `τ_1` and zero out `p_∞`).
    pub fn landed_prompt(&mut self, layer: usize, record: HostRecord, expert: usize, read: Option<Step>) {
        self.landed_inner(layer, record, expert, read, false);
    }

    fn landed_inner(&mut self, layer: usize, HostRecord(record): HostRecord, expert: usize, read: Option<Step>, count_move: bool) {
        let kept = if self.in_bank(layer, expert) {
            Kept::Banked
        } else {
            Kept::Alone
        };
        self.tier(layer).landed(record, (layer, expert), read, kept);
        if count_move {
            let (group, tier) = (self.bank.group(layer), self.host_tier());
            self.time.lock().moved(group, tier);
        }
        // A want its tier lacked is promotable from now.
        self.stirred |= self.wanted[layer].contains(&expert);
    }

    /// The landing into tier record `record` of `layer`'s group failed: the
    /// record is ready again ([`HostRecords::unlanded`]).
    pub fn unlanded(&mut self, layer: usize, HostRecord(record): HostRecord) {
        self.tier(layer).unlanded(record);
    }

    /// Count of experts in `group` currently held in the device bank (`VRAM`)
    /// that are lacked in `HostTier` (so they cannot demand a host-tier
    /// landing from the file).
    fn vram_lacked_in_group(&self, group: usize) -> usize {
        if self.placer != crate::planning::Placer::Tier {
            return 0;
        }
        let host = &self.host[group];
        self.bank
            .records(group)
            .iter()
            .filter(|record| matches!(**record, Record::Held(staged) if host.located(staged) == Located::Lacked))
            .count()
    }

    /// Whether any group's host tier falls short of its reserve
    /// ([`HostRecords::short_of_lacked`]), bounded by file-only lacked experts
    /// outside VRAM: whether a refill may unmap anything.
    pub fn refill_short(&self) -> bool {
        self.host.iter().enumerate().any(|(group, records)| {
            let lacked = records.lacked();
            if lacked == 0 || !records.short_of_lacked(0, lacked) {
                return false;
            }
            let file_lacked = lacked.saturating_sub(self.vram_lacked_in_group(group));
            records.short_of_lacked(0, file_lacked)
        })
    }

    /// Each group's records its reserve unmaps now
    /// ([`HostRecords::refill_victims_for_lacked`]), none of the lent records
    /// while `lending`: read from the ranking, changing nothing.
    pub fn refill_victims(&self, lending: bool) -> Vec<Vec<(u32, Staged)>> {
        let reuse = self.reuse_now();
        let tier = self.host_tier();
        self.host
            .iter()
            .enumerate()
            .map(|(group, records)| {
                let at = records.progress().map(|p| (p.sequence, p.layer));
                let rank = store_rank(reuse.ranker(group, tier, Reader::Move), &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at);
                // Protect strictly future unconsumed read-aheads from immediate
                // eviction before their step/layer runs; already-served demand
                // landings at or behind `at` are not protected, and `token_reads`
                // are priced continuously via `store_rank` (`expected_with_floor`).
                let protected = |staged @ (layer, _): Staged, read: Option<Step>| {
                    let last_visit = self.last_visits[layer];
                    let unconsumed = read.is_some_and(|step| is_future_read(last_visit, step, at) && reuse.lead_of(layer, step).is_some());
                    (unconsumed, rank(staged, read))
                };
                let file_lacked = records.lacked().saturating_sub(self.vram_lacked_in_group(group));
                records.refill_victims_for_lacked(protected, lending, file_lacked)
            })
            .collect()
    }

    /// Step-cached variant of [`Self::refill_victims`] for
    /// `Residency::refill_tier`: reuses each group's cached coldest host
    /// victims within a decode step instead of scanning all ~16k host records
    /// on every NVMe landing.
    pub fn refill_victims_cached(&mut self, lending: bool) -> Vec<Vec<(u32, Staged)>> {
        let tier = self.host_tier();
        let reuse = Reuse::of(&self.ranking);
        let prompt_reads = &self.prompt_reads;
        let prompt_layer_total = &self.prompt_layer_total;
        let token_reads = &self.token_reads;
        let last_visits = &self.last_visits;
        let placer = self.placer;
        let bank = &self.bank;
        self.host
            .iter_mut()
            .enumerate()
            .map(|(group, records)| {
                let at = records.progress().map(|p| (p.sequence, p.layer));
                let rank = store_rank(reuse.ranker(group, tier, Reader::Move), prompt_reads, prompt_layer_total, token_reads, last_visits, at);
                let is_protected = |(layer, _): Staged, read: Option<Step>| {
                    let last_visit = last_visits[layer];
                    read.is_some_and(|step| is_future_read(last_visit, step, at) && reuse.lead_of(layer, step).is_some())
                };
                let protected = |staged: Staged, read: Option<Step>| (is_protected(staged, read), rank(staged, read));
                let lacked = records.lacked();
                let vram_lacked = if lacked == 0 || placer != crate::planning::Placer::Tier {
                    0
                } else {
                    bank.records(group)
                        .iter()
                        .filter(|record| matches!(**record, Record::Held(staged) if records.located(staged) == Located::Lacked))
                        .count()
                };
                let file_lacked = lacked.saturating_sub(vram_lacked);
                records.refill_victims_cached_for_lacked(protected, is_protected, lending, file_lacked)
            })
            .collect()
    }

    /// Unmap each group's `victims` ([`HostRecords::refill`]), under the
    /// lock every step begins under, `at` the first step not yet begun, the
    /// lent records only while no scratch-served group's lease is out.
    pub fn refill(&mut self, victims: Vec<Vec<(u32, Staged)>>, at: &Unbegun) -> bool {
        self.refill_with(victims, at, false)
    }

    pub fn refill_with(&mut self, victims: Vec<Vec<(u32, Staged)>>, at: &Unbegun, immediate: bool) -> bool {
        self.host
            .iter_mut()
            .zip(victims)
            .fold(false, |unmapped, (records, victims)| unmapped | records.refill_with(victims, at, immediate))
    }

    /// Whether any host tier lacks a ready record beyond its cut-in pool for an
    /// active `tier_copy_dma` prefill demand landing.
    pub fn needs_scratch_dma_reclaim(&self) -> bool {
        self.host.iter().any(|records| !records.has_ready_beyond_pool())
    }

    /// Immediately release all `Host::Graced` records across every host tier
    /// (valid strictly under `tier_copy_dma && at.all_scratch()`).
    pub fn retire_graces_immediate(&mut self) -> bool {
        self.host.iter_mut().fold(false, |freed, records| freed | records.retire_immediate())
    }

    /// Victims to evict immediately into `Host::Ready` for active
    /// `tier_copy_dma` prefill demand that is blocked on `ready.len() <= pool`.
    pub fn scratch_dma_victims(&self, lending: bool) -> Vec<Vec<(u32, Staged)>> {
        let reuse = self.reuse_now();
        let tier = self.host_tier();
        self.host
            .iter()
            .enumerate()
            .map(|(group, records)| {
                let at = records.progress().map(|p| (p.sequence, p.layer));
                let rank = store_rank(reuse.ranker(group, tier, Reader::Move), &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at);
                records.reclaim_victims_for_scratch_dma(rank, lending)
            })
            .collect()
    }

    /// Concise per-group host-tier state for watchdog / SIGUSR1 reports.
    pub fn describe_host(&self) -> Vec<String> {
        self.host.iter().map(HostRecords::describe).collect()
    }

    /// Group `group`'s host tier sets `records` ready records aside for
    /// the decode steps cut in during a prompt pass from now, none once
    /// the pass ends ([`HostRecords::set_pool`]): one decode step's
    /// expected misses of the group's layers (`misses`), and never fewer
    /// than a cut-in step's choices at one layer (`choices`), which it may
    /// hold answering at one park: so a cut-in never waits on its own
    /// pool.
    pub fn set_pool(&mut self, group: usize, misses: u32, choices: u32) {
        self.host[group].set_pool(if misses == 0 { 0 } else { misses.max(choices) });
    }

    /// The tier record keeping `layer`'s `expert` whole, if one does.
    pub fn tier_record(&self, layer: usize, expert: usize) -> Option<HostRecord> {
        self.host(self.bank.group(layer)).kept_record((layer, expert)).map(HostRecord)
    }

    /// Whether `layer`'s `expert` lives in its group's host tier: a miss of
    /// it the device serves in place, with no read.
    pub fn in_tier(&self, layer: usize, expert: usize) -> bool {
        self.host(self.bank.group(layer)).keeps((layer, expert))
    }

    /// Whether the prompt group whose last step is `last` reads `layer`'s
    /// `expert` from its group's host tier, kept or landing there
    /// ([`HostRecords::serves`]): none a cut-in landed, which the cut-ins
    /// recycle.
    pub fn tier_serves(&self, layer: usize, expert: usize, last: Step) -> bool {
        self.host(self.bank.group(layer)).serves((layer, expert), last)
    }

    /// Hold the tier record keeping `layer`'s `expert` whole for the copy
    /// of the prompt group whose last step is `last`
    /// ([`Self::tier_serves`]), which holds it until the group is past:
    /// the record, none where the tier keeps no copy that group reads.
    pub fn hold_for_pass(&mut self, layer: usize, expert: usize, last: Step) -> Option<HostRecord> {
        let tier = self.tier(layer);
        tier.serves((layer, expert), last).then(|| tier.hold((layer, expert))).flatten().map(HostRecord)
    }

    /// Hold the tier record keeping `layer`'s `expert` whole for a pull
    /// reading it ([`HostRecords::hold`]): the record, none where the tier
    /// keeps no copy of it.
    pub fn hold_tier(&mut self, layer: usize, expert: usize) -> Option<HostRecord> {
        self.tier(layer).hold((layer, expert)).map(HostRecord)
    }

    /// Like [`Self::hold_tier`], additionally reviving a non-lent `Host::Graced`
    /// record whose bytes are still whole in host RAM ([`HostRecords::hold_or_revive`]).
    pub fn hold_tier_or_revive(&mut self, layer: usize, expert: usize) -> Option<HostRecord> {
        self.tier(layer).hold_or_revive((layer, expert)).map(HostRecord)
    }

    /// `layer`'s tier record `record`, which keeps its expert whole, answers
    /// the request at `past` from now: nothing takes it until the device is
    /// past there ([`HostRecords::answer`]).
    pub fn answer(&mut self, layer: usize, HostRecord(record): HostRecord, past: Point) {
        self.tier(layer).answer(record, past);
    }

    /// The pull from `layer`'s tier record `record` ended
    /// ([`HostRecords::unhold`]).
    pub fn unhold_tier(&mut self, layer: usize, HostRecord(record): HostRecord) {
        self.tier(layer).unhold(record);
    }

    /// The rank of `layer`'s `expert` in the bank (tier 0) by a lock-free
    /// `ranker`, beside a read at step `read` the log may not have brought
    /// yet ([`beside`]).
    fn ranked(&self, ranker: Ranker<'_>, layer: usize, expert: usize, read: Option<Step>) -> Ranked {
        Ranked { rank: ranker.rank(layer, expert, beside(&self.prompt_reads, (layer, expert), read)), layer, expert }
    }

    /// Each record of group `group`, the step that last read the expert it
    /// holds as `reuse` logged it (`Reuse::last`), 0 for none: what its
    /// held records rank by ([`Self::least_of`]).
    fn record_reads(&self, reuse: &Reuse, group: usize) -> Vec<Step> {
        self.bank
            .records(group)
            .iter()
            .map(|content| match *content {
                Record::Held((layer, expert)) => reuse.last(layer, expert).unwrap_or(0),
                _ => 0,
            })
            .collect()
    }

    /// Settle the ranking's changes of its pools (`Reuse::take_changes`):
    /// whether a promotion or a release may have become possible since they
    /// were last asked (a want or a victim gained or lost, [`Self::stirred`],
    /// a record freed or taken, [`BankRecords::take_changed`], or a read
    /// logged since a want was withheld, [`Self::withheld`]), so
    /// [`Self::promotions`] may ask any.
    pub fn settle_changes(&mut self) -> bool {
        let changes = {
            let mut reuse = Reuse::of(&self.ranking);
            let changes = reuse.take_changes();
            changes.into_iter().map(|(layer, expert)| (layer, expert, reuse.in_top(layer, expert))).collect::<Vec<_>>()
        };
        for (layer, expert, top) in changes {
            self.settle(layer, expert, top);
        }
        self.stirred || self.bank.changed() || self.read_since_withheld() || self.has_surrenders()
    }

    /// Whether `group` keeps VRAM and HostTier disjoint by eagerly
    /// surrendering `Kept::Banked` RAM copies during decode: true by default
    /// (before write-backs are priced) and whenever D2H write-back can pay for
    /// at least one layer of `group`; false once every layer's priced
    /// write-back cannot pay (Link/HostMemory/Compute/Cpu binds), retaining
    /// `Kept::Banked` RAM copies as lowest-priority eviction victims so VRAM
    /// eviction flips them back to `Kept::Alone` at zero D2H cost.
    fn group_surrenders_banked(&self, group: usize) -> bool {
        self.homes[group]
            .iter()
            .any(|&(_, layer)| self.write_backs[layer].is_none_or(|wb| wb.can_pay()))
    }

    /// Whether `group` may issue a D2H write-back transfer
    /// (`Exit { back: Some(_) }`): requires at least one layer of `group` to
    /// have a priced [`WriteBack`] (only installed once `shared.copy` holds
    /// measured `TierCopyCosts`) that can pay. Never true while `write_backs`
    /// are unpriced (`None`), preserving `!link_moving()` whenever
    /// `shared.copy` is `None` by construction.
    fn group_write_back_pays(&self, group: usize) -> bool {
        self.homes[group]
            .iter()
            .any(|&(_, layer)| self.write_backs[layer].is_some_and(|wb| wb.can_pay()))
    }

    /// Whether any host tier has copies to eagerly surrender (`HostRecords::surrenders`
    /// on a group where VRAM and HostTier stay disjoint).
    pub fn has_surrenders(&self) -> bool {
        self.host
            .iter()
            .enumerate()
            .any(|(group, host)| self.group_surrenders_banked(group) && host.surrenders())
    }

    /// Whether the ranking logged a read since promotions last withheld a
    /// want ([`Self::withheld`]).
    fn read_since_withheld(&self) -> bool {
        self.withheld.is_some_and(|reads| self.reuse_now().reads() != reads)
    }

    /// What the ranking asks now, in time proportional to what changed,
    /// capped to `budget` copy-engine slots:
    /// the ranking's changes of its pools (`Reuse::take_changes`) are
    /// settled first, and only where a want, a victim or a free record was
    /// gained or lost since ([`Self::stirred`]) is anything asked. In each
    /// group, each expert the ranking's pool of it holds, the bank lacks and
    /// its host tier keeps (`wanted`) takes a free record (up to the
    /// remaining `budget`), which no step
    /// reads, so its copy begins at once: the bank then holds the group's
    /// pool, as the ranking does (`Reuse`). Each record is
    /// its promotion's from now until its copy has completed
    /// ([`Self::promoted`]) or failed ([`Self::unpromoted`]). Then, while the
    /// group's free and releasing records fall short of its reserve plus the
    /// wants left without a record that fit within the remaining `budget`,
    /// the record of its least reused expert outside the pool (`unwanted`) is
    /// released ([`Self::left_bank`]): free once every step that may read it
    /// has ended ([`Self::drain`]), and written back into the host tier first
    /// where that pays (its exit, [`Self::exit`]). Held experts beyond the
    /// copy-engine budget stay mapped and serving hits until the copy engine
    /// is ready to copy their replacements. Before anything, each host
    /// tier gives up the copies of what the bank holds now
    /// ([`HostRecords::surrender`]): the tiers are disjoint. So a promotion never waits for a record to
    /// drain while the reserve covers what the ranking asks meanwhile; only
    /// the records a promotion may take cover a want
    /// ([`BankRecords::covering`]). Neither ever takes a lent record, the
    /// scratch's ([`BankRecords::usable`]).
    /// Surrender unheld `Kept::Banked` host-tier records across groups where
    /// D2H write-back can pay (`HostRecords::surrender_records`), returning
    /// the `(group, tier_record)` pairs whose source generations must be bumped
    /// in `ExpertTransport`. Groups where write-back cannot pay retain their
    /// `Kept::Banked` RAM copies as lowest-priority eviction victims so VRAM
    /// eviction flips them back to `Kept::Alone` at zero D2H cost.
    pub fn surrender_banked(&mut self, at: &Unbegun) -> Vec<(usize, usize)> {
        let mut surrendered = Vec::new();
        for group in 0..self.host.len() {
            if !self.group_surrenders_banked(group) {
                continue;
            }
            for (record, _) in self.host[group].surrender_records(at) {
                surrendered.push((group, record as usize));
            }
        }
        surrendered
    }

    pub fn promotions(&mut self, at: &Unbegun, budget: usize) -> Wants {
        self.promotions_with(at, budget, |_, _| true)
    }

    /// [`Self::promotions`], additionally gating candidate `Record::Free`
    /// destination slots on `can_reuse(group, record)` so slots still pinned
    /// by a joined demand consumer (or quarantined) in `ExpertTransport` are
    /// never handed to a new promotion.
    pub fn promotions_with(
        &mut self,
        at: &Unbegun,
        budget: usize,
        mut can_reuse: impl FnMut(usize, usize) -> bool,
    ) -> Wants {
        // The tier gives up what the bank holds now: its records ready for
        // other experts once no step may still read them.
        let mut asked = Wants {
            surrendered: self.surrender_banked(at),
            ..Wants::default()
        };
        self.settle_changes();
        // Promotion runs only for decode steps (design §3.2): before the
        // first, no τ exists. What stirred stays stirred until then.
        if self.time.lock().clock.through_latest() == super::horizon::Tokens::ZERO {
            return asked;
        }
        let stirred = std::mem::take(&mut self.stirred) | self.bank.take_changed() | self.read_since_withheld();
        if !stirred {
            return asked;
        }
        let lending = at.lending();
        let mut budget_left = budget;
        let mut capped = false;
        let mut withheld = false;
        for group in 0..self.homes.len() {
            let members = self.homes[group].iter().map(|&(_, layer)| layer).collect::<Vec<_>>();
            // Earning weighs a holding displaced for each want, and releases
            // take at most a want's each and the reserve's: all ranked and
            // weighed by one hold of the ranking, at τ_0. When no prompt reads
            // override the ranking, `Reuse::top_order(group)` is already sorted
            // ascending by `Rank`, so selecting the top wants and bottom
            // victims in O(budget) avoids recomputing `expected_for` over tens
            // of thousands of queued experts on every turn.
            let (victims, priced, truncated) = {
                let reuse = Reuse::of(&self.ranking);
                let order = reuse.top_order(group);
                let need = budget_left.saturating_add(self.reserve[group]);
                let want_limit = need.max(64).saturating_mul(4).min(order.len());
                let (wanted, truncated) = if self.prompt_reads.is_empty() {
                    let mut wanted = Vec::with_capacity(want_limit);
                    let mut more = false;
                    for &(_, layer, expert) in order.iter().rev() {
                        if self.wanted[layer].contains(&expert) && self.in_tier(layer, expert) {
                            if wanted.len() < want_limit {
                                wanted.push((layer, expert));
                            } else {
                                more = true;
                                break;
                            }
                        }
                    }
                    (wanted, more)
                } else {
                    let wanted = members
                        .iter()
                        .flat_map(|&layer| self.wanted[layer].iter().map(move |&expert| (layer, expert)))
                        .filter(|&(layer, expert)| self.in_tier(layer, expert))
                        .collect::<Vec<_>>();
                    (wanted, false)
                };
                let victim_most = wanted.len().min(budget_left).saturating_add(self.reserve[group]);
                let victims = self.victims(&reuse, group, &members, victim_most, lending);
                let priced = self.earning(&reuse, group, wanted, &victims.floor, lending);
                (victims.released, priced, truncated)
            };
            withheld |= priced.withheld || (truncated && priced.earning.len() <= budget_left);
            let wanted = priced.earning;
            let take = wanted.len().min(budget_left);
            capped |= wanted.len() > budget_left || truncated;
            // Prefer permanent records past `0..lent` first so the hottest
            // experts survive across prompt groups untouched, then fill
            // `0..lent` during decode when `!lending`.
            let non_lent_free: Vec<usize> = self
                .bank
                .free(group)
                .filter(|&record| self.bank.usable_when(group, record, true) && can_reuse(group, record))
                .collect();
            let lent_free: Vec<usize> = self
                .bank
                .free(group)
                .filter(|&record| !lending && self.bank.lends(group, record) && self.bank.usable_when(group, record, false) && can_reuse(group, record))
                .collect();
            let total_free = non_lent_free.len() + lent_free.len();
            let demand_reserve = self.demand_replenish_target(group);
            let available = total_free.saturating_sub(demand_reserve);
            let count = take.min(available);
            // Match each wanted expert to its own free NON-LENT home record first
            // (never stealing a lent record while permanent non-lent records exist),
            // then pair remaining experts with remaining non-lent records, then lent.
            let mut non_lent_set: std::collections::HashSet<usize> = non_lent_free.iter().copied().collect();
            let mut assigned: Vec<((usize, usize), usize)> = Vec::with_capacity(count);
            let mut unmatched: Vec<(usize, usize)> = Vec::new();
            for &(layer, expert) in wanted.iter().take(count) {
                let home = self.home(layer) + expert;
                if non_lent_set.remove(&home) {
                    assigned.push(((layer, expert), home));
                } else {
                    unmatched.push((layer, expert));
                }
            }
            let remaining_free = non_lent_free
                .into_iter()
                .filter(|r| non_lent_set.contains(r))
                .chain(lent_free);
            for (staged, record) in unmatched.into_iter().zip(remaining_free) {
                assigned.push((staged, record));
            }
            let promoted = assigned.len();
            budget_left -= promoted;
            let short = wanted.len() - promoted;
            for ((layer, expert), record) in assigned {
                let promotion = Promotion { group, record: bank_record(record), layer, expert };
                self.bank.promote(&promotion);
                self.asked += 1;
                self.resettle(layer, expert);
                asked.promotions.push(promotion);
            }
            // A want left without a record releases one now, capped to the
            // remaining copy-engine budget so held experts stay mapped and
            // serving hits until the copy engine is ready for their
            // replacements.
            let covering = self.bank.covering_when(group, lending);
            let want_releases = short.min(budget_left);
            capped |= short > budget_left;
            let releases = (self.reserve[group] + want_releases).saturating_sub(covering);
            if releases == 0 {
                continue;
            }
            let to_release: Vec<(usize, Leaving)> = {
                let reuse = Reuse::of(&self.ranking);
                let exits = self.exits(&reuse, group);
                victims
                    .into_iter()
                    .take(releases)
                    .map(|(Ranked { layer, expert, .. }, record)| (record, exits.leaving((layer, expert))))
                    .collect()
            };
            for (record, leaving) in to_release {
                let (layer, expert) = leaving.staged;
                let exit = self.exit(group, record, leaving);
                if exit.back.is_some() {
                    budget_left = budget_left.saturating_sub(1);
                }
                let record = bank_record(record);
                self.bank.release(group, record, at.into(), exit);
                self.left_bank(layer, expert, None);
                asked.releases.push(Release { group, record, layer, expert });
            }
        }
        // What it took is asked for: only what changes after asks again,
        // unless copy-engine budget capped remaining wants AND this pass
        // actually made progress (otherwise nothing can change until a
        // release drains or the ranking updates).
        self.bank.take_changed();
        let progressed = !asked.promotions.is_empty() || !asked.releases.is_empty();
        self.stirred |= capped && (progressed || budget == 0);
        self.withheld = withheld.then(|| self.reuse_now().reads());
        asked
    }

    /// What group `group`'s promotions may displace, of each held expert
    /// outside the pool (`unwanted`) whose record is usable, by `reuse` at
    /// τ_0 (`Reader::Move`: a promotion is a move): the `most` least ranked,
    /// in the order releases take them (`released`), and the `most` least
    /// expected uses within τ_0, least first (`floor`, `Reuse::expected`
    /// beside their reads, [`beside`]), each selected before it is sorted.
    /// A release chooses which record leaves now, by the order the ranking
    /// keeps; a copy takes a record for its whole stay, and what the bank
    /// gives up for it is the least any unwanted holding is worth within
    /// τ_0, whichever the ranking releases first.
    fn victims(&self, reuse: &Reuse, group: usize, members: &[usize], most: usize, lending: bool) -> Victims {
        let held: Vec<(Staged, usize)> = if self.prompt_reads.is_empty() && most < usize::MAX {
            let order = reuse.top_order(group);
            let mut held = Vec::with_capacity(most.min(order.len()));
            for &(_, layer, expert) in order {
                if held.len() >= most {
                    break;
                }
                if !self.is_layer_whole_published(layer) && self.unwanted[layer].contains(&expert) {
                    let record = self.bank.held(layer, expert).expect("an unwanted expert is held");
                    if self.bank.usable_when(group, record, lending) {
                        held.push(((layer, expert), record));
                    }
                }
            }
            held
        } else {
            members
                .iter()
                .filter(|&&layer| !self.is_layer_whole_published(layer))
                .flat_map(|&layer| self.unwanted[layer].iter().map(move |&expert| (layer, expert)))
                .map(|staged @ (layer, expert)| (staged, self.bank.held(layer, expert).expect("an unwanted expert is held")))
                .filter(|&(_, record)| self.bank.usable_when(group, record, lending))
                .collect::<Vec<_>>()
        };
        let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Move);
        let mut released = held.iter().map(|&((layer, expert), record)| (self.ranked(ranker, layer, expert, None), record)).collect::<Vec<_>>();
        let mut floor = held.iter().map(|&(staged, _)| self.uses(ranker, staged) / ranker.footprint(staged.0) as f64).collect::<Vec<_>>();
        if held.len() > most {
            released.select_nth_unstable(most);
            released.truncate(most);
            floor.select_nth_unstable_by(most, f64::total_cmp);
            floor.truncate(most);
        }
        released.sort_unstable();
        floor.sort_unstable_by(f64::total_cmp);
        Victims { released, floor }
    }

    /// `staged`'s expected uses within τ_0 by a lock-free `ranker`, beside
    /// its reads ([`beside`]): N at the bank's move τ (`Expected::uses`),
    /// finite.
    fn uses(&self, ranker: Ranker<'_>, staged @ (layer, expert): Staged) -> f64 {
        ranker.expected(layer, expert, beside(&self.prompt_reads, staged, None)).uses()
    }

    /// Of group `group`'s `wanted`, those whose copy pays within τ_0
    /// (`Self::price_copies`): the most used beyond its layer's price
    /// first. Usable free records past the reserve displace nothing and
    /// replace a 0-hit empty slot, so any priced `in_top` want with positive
    /// expected uses enters immediately without being starved by cold-start
    /// `τ_0` collapse; once free records past the reserve are exhausted, each
    /// further want is weighed against the unwanted holdings' uses least first
    /// (`floor`, `Self::victims`), all by one measure ([`Self::uses`]), and a
    /// want left with nothing to displace earns nothing. What a copy costs and
    /// a hit saves are the cost function's (`ExpertLines::copy_hits`).
    fn earning(&self, reuse: &Reuse, group: usize, wanted: Vec<Staged>, floor: &[f64], lending: bool) -> Earning {
        // A layer whose hit saves nothing earns no promotion at any read:
        // its wants wait for no read, so none is withheld; its lines'
        // repricing asks them again (`Self::price_copies`).
        let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Move);
        let mut ranked = wanted
            .into_iter()
            .filter_map(|staged| {
                self.copy_hits[staged.0].map(|hits| {
                    let inv = 1.0 / ranker.footprint(staged.0) as f64;
                    let uses = self.uses(ranker, staged);
                    ((uses - hits) * inv, uses * inv, staged)
                })
            })
            .collect::<Vec<_>>();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
        // The records past the reserve displace nothing; a promotion into
        // the reserve is paid for by the release that refills it.
        let free = self.bank.free(group).filter(|&record| self.bank.usable_when(group, record, lending)).count();
        let mut free_left = free.saturating_sub(self.reserve[group]);
        let count = ranked.len();
        let mut earning = Vec::new();
        let mut floor_iter = floor.iter().copied();
        for (surplus, uses, staged) in ranked {
            if free_left > 0 {
                if uses > 0.0 {
                    free_left -= 1;
                    earning.push(staged);
                }
            } else {
                let Some(displaced) = floor_iter.next() else {
                    break;
                };
                if surplus - displaced >= 0.0 {
                    earning.push(staged);
                } else {
                    break;
                }
            }
        }
        Earning { withheld: earning.len() < count, earning }
    }

    /// The one exit of group `group`'s banked experts, by `reuse`
    /// ([`Exits::leaving`]): the host tier's move τ, read once, in decode
    /// steps (τ_1 / ā).
    fn exits<'a>(&'a self, reuse: &'a Reuse, group: usize) -> Exits<'a> {
        let stay = (self.placer == crate::planning::Placer::Tier && self.host[group].records() > 0)
            .then(|| {
                let times = self.time.lock();
                let tau = match times.horizon(group, Tier::HOST, Reader::Move)? {
                    Horizon::Tokens(tau) => tau.get(),
                    Horizon::Unbounded => unreachable!("a move's τ is finite once a decode step has begun"),
                };
                Some(tau / times.tokens_per_step(group).expect("ā exists wherever τ does"))
            })
            .flatten();
        Exits { directory: self, reuse, group, stay, displaced: std::cell::OnceCell::new() }
    }

    /// Carry `leaving` out of bank record `record` of group `group`: where
    /// its write-back pays, it reserves a tier record in [`Host::WritingBack`]
    /// until the copy ends ([`Self::written_back`]), leaving the expert lacked
    /// so no parked decode step ever waits on the transfer queue. Short of a
    /// ready record, or where another landing already holds it, it writes
    /// nothing back.
    fn exit(&mut self, group: usize, record: usize, leaving: Leaving) -> Exit {
        let Leaving { staged, back } = leaving;
        let Some(read) = back else {
            return Exit { staged, back: None };
        };
        let back = {
            let reuse = Reuse::of(&self.ranking);
            let ranker = reuse.ranker(group, Tier::HOST, Reader::Move);
            let candidate = ranker.rank(staged.0, staged.1, beside(&self.prompt_reads, staged, read));
            let keep = self.host[group].reserve();
            let at = self.host[group].progress().map(|p| (p.sequence, p.layer));
            match self.host[group].claim_back(staged, keep, outranking(ranker, &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at, candidate)) {
                Some(grant) => {
                    let tier = HostRecord(grant.record());
                    self.backs.insert((group, record), (grant, read));
                    Some(tier)
                }
                None => None,
            }
        };
        Exit { staged, back }
    }

    /// `staged` leaves bank record `record` of group `group` by its exit,
    /// decided by the ranking now ([`Exits::leaving`]) and carried out
    /// ([`Self::exit`]).
    fn exit_now(&mut self, group: usize, record: usize, staged: Staged) -> Exit {
        let leaving = self.exits(&self.reuse_now(), group).leaving(staged);
        self.exit(group, record, leaving)
    }

    /// Carry `victim` out of bank record `victim_record` of `group` during a
    /// paired VRAM↔Host swap where `vacating` (`E_miss`) is being promoted into
    /// VRAM:
    /// - If `victim` is already kept in Host (`Located::Kept(_)`), returns
    ///   `Exit { staged: victim, back: None }` at zero D2H cost.
    /// - If `victim` is `Located::Lacked` (VRAM-only), checks `victim`'s actual
    ///   layer `WriteBack::pays(uses, stay)` ([`Exits::pays_read`]):
    ///   1. First tries immediate paired slot swap into `vacating`'s Host slot
    ///      `A` ([`HostRecords::claim_back_into_slot`]), which succeeds ONLY
    ///      when `A` is unheld `Host::Kept(vacating)` with proven zero active
    ///      readers (`immediate` or `is_served`). Returns `(exit, Some(slot_a))`
    ///      so the caller bumps `transport.bump_source_generation(group, slot_a)`.
    ///   2. Otherwise falls back to generic [`Self::exit`] (claiming a
    ///      `Host::Ready` slot while preserving `host.reserve()` and
    ///      `outranking` admission), returning `(exit, None)`.
    #[allow(clippy::too_many_arguments)]
    fn exit_into_slot(
        &mut self,
        group: usize,
        victim_record: usize,
        victim: Staged,
        vacating: Staged,
        at: &Unbegun,
        progress: Point,
        is_served: impl FnOnce(Step, Step, usize, Point) -> bool,
        immediate: bool,
    ) -> (Exit, Option<u32>) {
        if self.host[group].located(victim) != Located::Lacked || !self.group_write_back_pays(group) {
            return (Exit { staged: victim, back: None }, None);
        }
        let (pays_read, fallback_read) = {
            let reuse = self.reuse_now();
            (self.exits(&reuse, group).pays_read(victim), reuse.last(victim.0, victim.1))
        };
        // In a 3-tier exclusive bank (`group_write_back_pays`), always preserve a
        // VRAM-only victim into `vacating`'s freed HostTier slot (`slot_a`) via
        // full-duplex `LINK_D2H` (zero extra HostTier capacity, zero NVMe drop),
        // even when `pays_read` is `None` (e.g. a shared `req 1` expert during
        // `req 2`'s prompt blend). Only fall back to a `Host::Ready` slot when
        // `pays_read` is `Some`.
        if let Some(slot_a) = self.host[group].kept_record(vacating) {
            if let Some(grant) = self.host[group].claim_back_into_slot(
                victim, vacating, slot_a, at, progress, is_served, immediate,
            ) {
                let tier = HostRecord(grant.record());
                self.backs.insert((group, victim_record), (grant, pays_read.unwrap_or(fallback_read)));
                return (Exit { staged: victim, back: Some(tier) }, Some(slot_a));
            }
        }
        let Some(_read) = pays_read else {
            return (Exit { staged: victim, back: None }, None);
        };
        let leaving = {
            let reuse = self.reuse_now();
            self.exits(&reuse, group).leaving(victim)
        };
        (self.exit(group, victim_record, leaving), None)
    }

    /// The releases' write-backs queued ([`BankRecords::backs_queued`]).
    pub fn backs_queued(&self) -> Vec<(usize, BankRecord, Staged, HostRecord)> {
        self.bank.backs_queued()
    }

    /// The releases' write-backs copying, each (group, record, batch).
    pub fn backing(&self) -> Vec<(usize, BankRecord, CopyTicket)> {
        self.bank.backing()
    }

    /// Queued write-back of releasing `record` of group `group` copies by
    /// batch `batch`.
    pub fn back_copy(&mut self, group: usize, record: BankRecord, batch: CopyTicket) {
        self.bank.back_copy(group, record, batch);
    }

    /// The write-back of releasing `record` of group `group` ended,
    /// `written` or not: written, its tier record is mapped and keeps the
    /// expert alone ([`Self::landed`], ranked beside its last read, which
    /// feeds the host tier's tier-1 move); else the landing ends unlanded
    /// and only the file holds it. The release drains as any from now.
    pub fn written_back(&mut self, group: usize, record: BankRecord, written: bool) {
        let Back { staged: (layer, expert), tier: HostRecord(tier), .. } = self.bank.backed(group, record);
        let (grant, read) = self.backs.remove(&(group, record.index())).expect("a write-back holds its landing's grant");
        let kept = if self.in_bank(layer, expert) {
            Kept::Banked
        } else {
            Kept::Alone
        };
        if self.tier(layer).written_back(tier, (layer, expert), read, kept, written) {
            grant.map();
            let (group, tier) = (self.bank.group(layer), self.host_tier());
            self.time.lock().moved(group, tier);
            // A want its tier lacked is promotable from now.
            self.stirred |= self.wanted[layer].contains(&expert);
        }
    }

    /// Layer `layer`'s write-backs are priced at `price` from now, none
    /// before the passes and the copy line are measured.
    pub fn price_write_backs(&mut self, layer: usize, price: Option<WriteBack>) {
        self.write_backs[layer] = price;
    }

    /// The promotions every group has asked since the load.
    pub fn asked(&self) -> u64 {
        self.asked
    }

    /// Layer `layer`'s promotions earn their copies at `hits` reads from
    /// now, none where a hit saves nothing; what they withheld are asked
    /// again.
    pub fn price_copies(&mut self, layer: usize, hits: Option<f64>) {
        if std::mem::replace(&mut self.copy_hits[layer], hits) != hits {
            self.stirred = true;
        }
    }

    /// Every release the device is past at `progress` is free
    /// ([`BankRecords::drain`]): whether any was.
    pub fn drain(&mut self, progress: Point, steps: &Steps) -> bool {
        self.bank.drain(progress, steps)
    }

    /// [`Self::drain`], gating each releasing record on `can_reuse(group, record)`
    /// ([`BankRecords::drain_with`]).
    pub fn drain_with(
        &mut self,
        progress: Point,
        steps: &Steps,
        can_reuse: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.bank.drain_with(progress, steps, can_reuse)
    }

    /// [`Self::drain`], classifying each served releasing record with
    /// [`crate::experts::transport::SlotReuse`] so quarantined slots
    /// transition to `Record::Quarantined` instead of blocking `moving()`.
    pub fn drain_with_status(
        &mut self,
        progress: Point,
        steps: &Steps,
        slot_reuse: impl FnMut(usize, usize) -> crate::experts::transport::SlotReuse,
    ) -> bool {
        self.bank.drain_with_status(progress, steps, slot_reuse)
    }

    /// The promotions queued, which copy now ([`BankRecords::queued`]).
    pub fn queued(&self) -> Vec<(usize, BankRecord, Staged)> {
        self.bank.queued()
    }

    /// The promotions copying, each (group, record, batch).
    pub fn copying(&self) -> Vec<(usize, BankRecord, CopyTicket)> {
        self.bank.copying()
    }

    /// Whether any promotion is in flight, any release draining, or any
    /// opportunistic staging slot active, and what each is doing.
    pub fn moving(&self) -> bool {
        self.bank.moving()
    }

    /// Whether any link transfer (promotion, staging DMA, or write-back
    /// release) is queued or in flight ([`BankRecords::link_moving`]).
    pub fn link_moving(&self) -> bool {
        self.bank.link_moving()
    }

    /// Find a free parity-half staging slot in `group`'s dedicated staging ring
    /// for `target_step` ([`BankRecords::free_stage_slot`]).
    pub fn free_stage_slot(&self, group: usize, target_step: Step) -> Option<usize> {
        self.bank.free_stage_slot(group, target_step)
    }

    /// [`Self::free_stage_slot`], skipping slots rejected by `can_reuse(slot)`
    /// ([`BankRecords::free_stage_slot_with`]).
    pub fn free_stage_slot_with(
        &self,
        group: usize,
        target_step: Step,
        can_reuse: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        self.bank.free_stage_slot_with(group, target_step, can_reuse)
    }

    /// [`Self::free_stage_slot_with`], falling back to borrowing an unpinned,
    /// usable `Record::Free` slot from `group` so active-step NVMe-wait
    /// staging scales to the full idle PCIe window at zero `Held` VRAM cost.
    pub fn free_stage_slot_or_free_with(
        &self,
        group: usize,
        target_step: Step,
        can_reuse: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        let lending = self.bank.lent().is_some();
        self.bank
            .free_stage_slot_or_free_with(group, target_step, lending, can_reuse)
    }

    /// Number of currently `Record::Free` slots in `group`.
    pub fn has_free_records(&self, group: usize, count: usize) -> bool {
        self.bank.free(group).take(count).count() == count
    }

    pub fn free_count(&self, group: usize) -> usize {
        self.bank.free(group).count()
    }

    /// Read-only access to the single-owner [`BankPool`](super::pool::BankPool).
    pub(crate) fn pool(&self) -> &super::pool::BankPool {
        self.bank.pool()
    }

    /// Monotonic generation of `(group, record)` in [`BankPool`](super::pool::BankPool).
    pub(crate) fn slot_generation(&self, group: usize, record: usize) -> u64 {
        self.bank.slot_generation(group, record)
    }

    /// Per-parity-half opportunistic staging concurrency cap in `group`
    /// (zero static VRAM carved out; slots claim dynamically from unified
    /// `Record::Free` slots in [`BankPool`](super::pool::BankPool)).
    pub fn stage_ring_half(&self, group: usize) -> usize {
        self.bank.stage_ring_half(group)
    }

    /// Record an opportunistic DMA staging copy into `slot` of `group`
    /// ([`BankRecords::stage`]).
    #[allow(clippy::too_many_arguments)]
    pub fn stage(&mut self, group: usize, slot: usize, staged: Staged, target_step: Step, tier: HostRecord, batch: CopyTicket, parity: u8) {
        self.bank.stage(group, slot, staged, target_step, tier, batch, parity);
    }

    /// Mark an in-flight opportunistic staging copy as landed, releasing its
    /// host-tier hold while keeping the VRAM slot reserved until `frontier > target_step`.
    pub fn staged_landed(&mut self, group: usize, slot: usize) -> Staged {
        let (staged @ (layer, _), tier) = self.bank.staged_landed(group, slot);
        self.unhold_tier(layer, tier);
        staged
    }

    /// Cancel or fail an in-flight opportunistic staging copy, releasing its
    /// host-tier hold and returning the VRAM slot to `Record::Free`.
    pub fn unstage(&mut self, group: usize, slot: usize) -> Staged {
        let (staged @ (layer, _), tier) = self.bank.unstage(group, slot);
        if let Some(tier) = tier {
            self.unhold_tier(layer, tier);
        }
        staged
    }

    /// Drain landed staging slots whose `(target_step, layer)` has been served
    /// ([`BankRecords::drain_staging`]).
    #[allow(dead_code)]
    pub fn drain_staging(&mut self, progress: Point, steps: &super::watcher::Steps) -> bool {
        self.bank.drain_staging(progress, steps)
    }

    /// Drain landed staging slots whose `(target_step, layer)` has been served
    /// and that `can_release(group, slot)` confirms are unpinned in `ExpertTransport`.
    pub fn drain_staging_with(
        &mut self,
        progress: Point,
        steps: &super::watcher::Steps,
        can_release: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.bank.drain_staging_with(progress, steps, can_release)
    }

    /// Drain landed speculative staging slots inside the bank's lent scratch
    /// range `0..lent`, detaching `ExpertTransport` hint ownership via
    /// `can_release(group, slot)` before `lease_bank_records` snapshots
    /// `with_slot_reuse`.
    pub fn drain_lent_staging_with(
        &mut self,
        can_release: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.bank.drain_lent_staging_with(can_release)
    }

    /// Number of active staging slots currently held in `group` for `target_step`.
    pub fn staged_for_step(&self, group: usize, target_step: Step) -> usize {
        self.bank.staged_for_step(group, target_step)
    }

    /// In-flight opportunistic staging DMA batches: `(group, slot, batch)`.
    pub fn staging_copying(&self) -> Vec<(usize, usize, CopyTicket)> {
        self.bank.staging_copying()
    }

    /// Active staging entry for `staged` in `group`, if any:
    /// `(slot, target_step, batch)`.
    pub fn staged_entry(&self, group: usize, staged: Staged) -> Option<(usize, Step, Option<CopyTicket>)> {
        self.bank.staged_entry(group, staged)
    }

    /// Whether `staged` is currently being placed into the permanent bank by a
    /// promotion or prompt seed (`BankRecords::placing`).
    pub fn placing(&self, staged: Staged) -> bool {
        self.bank.placing(staged)
    }

    pub fn describe_promotions(&self) -> String {
        self.bank.describe()
    }

    /// Queued promotion `record` of group `group` copies from tier record
    /// `tier`, held, by batch `batch` ([`BankRecords::copy`]).
    pub fn copy(&mut self, group: usize, record: BankRecord, tier: HostRecord, batch: CopyTicket) {
        self.bank.copy(group, record, tier, batch);
    }

    /// The copies of promotions `completed`, each (group, record), have
    /// completed: each holds its expert from the map rule's step for its
    /// layer with the device known at `progress` (`Unresolved::from`, read
    /// under the steps' lock, [`BankRecords::promoted`]), banking the copy
    /// its host tier keeps, whose tier record the copy no longer holds. Each
    /// one's expert and the record it holds it in.
    pub fn promoted(&mut self, completed: Vec<(usize, BankRecord)>, progress: Point, steps: &Steps) -> Vec<(Staged, BankRecord)> {
        // Only the records' change and its mapping under the steps' lock;
        // what the tier and the ranking learn of it after, outside it.
        let bank = &mut self.bank;
        let last_visits = &self.last_visits;
        let promoted = steps.unresolved(progress, |unresolved| bank.promoted(completed, |stack| unresolved.from(last_visits[stack])));
        promoted
            .into_iter()
            .map(|((layer, expert), record, tier)| {
                let group = self.bank.group(layer);
                self.time.lock().moved(group, Tier::COMPUTE);
                self.tier(layer).banked((layer, expert));
                self.tier(layer).unhold(tier.0);
                self.resettle(layer, expert);
                ((layer, expert), record)
            })
            .collect()
    }

    /// Promotion `record` of group `group` ended without its expert (its
    /// tier record was taken before its copy began, or its copy failed):
    /// the record is free, as nothing maps it.
    pub fn unpromoted(&mut self, group: usize, record: BankRecord) {
        let ((layer, expert), tier) = self.bank.unpromoted(group, record);
        if let Some(tier) = tier {
            self.tier(layer).unhold(tier.0);
        }
        self.resettle(layer, expert);
    }

    /// Claim a unified VRAM slot in `group` for an on-demand decode DMA
    /// landing of host-tier record `tier_record`: resolves `(layer, expert)`
    /// via `HostRecords::kept_at`, returns `AlreadyHeld` if already in VRAM,
    /// allocates a `Record::Free` usable unpinned slot (`Record::DemandLanding`),
    /// or returns `Overflow` without blocking.
    pub fn claim_demand_landing(
        &mut self,
        group: usize,
        tier_record: u32,
        lending: bool,
        can_reuse: impl FnMut(usize) -> bool,
    ) -> DemandSlotClaim {
        let staged = self.host[group].kept_at(tier_record);
        if let Some((layer, expert)) = staged {
            if let Some(slot) = self.bank.held(layer, expert) {
                return DemandSlotClaim::AlreadyHeld { staged: (layer, expert), slot };
            }
        }
        let preferred = staged.map(|(layer, expert)| self.home(layer) + expert);
        match self.bank.claim_demand_landing_preferred(group, staged, preferred, lending, can_reuse) {
            Some(slot) => DemandSlotClaim::Allocated { staged, slot },
            None => DemandSlotClaim::Overflow { staged },
        }
    }

    /// A demand copy may claim only a reusable free destination. Other
    /// placements and speculative DMA retain ownership of their records.
    pub(in crate::experts) fn claim_tier_copy(
        &mut self,
        group: usize,
        staged: Staged,
        record: HostRecord,
        lending: bool,
        can_reuse: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        if self.placing(staged) || self.staged_entry(group, staged).is_some() {
            return None;
        }
        let DemandSlotClaim::Allocated { staged: actual, slot } =
            self.claim_demand_landing(group, record.0, lending, can_reuse)
        else {
            return None;
        };
        assert_eq!(actual, Some(staged), "the pinned host record identifies the selected expert");
        self.bank.reserve_tier_copy(group, slot, staged);
        self.resettle(staged.0, staged.1);
        Some(slot)
    }

    /// Number of routed layers tracked by this directory.
    pub fn layers(&self) -> usize {
        self.bank.layers()
    }

    /// Immediately reclaim up to `overflows.len()` non-active `Record::Held`
    /// slots in `group` directly into `Record::DemandLanding { staged, borrowed_stage: false }`
    /// when `Free + StageIdle` are exhausted during a wide verify burst.
    ///
    /// A `Record::Held((v_layer, v_expert))` victim is eligible ONLY when ALL of:
    /// 1. `!is_layer_whole_published(v_layer)` (never evicts whole-resident layers),
    /// 2. `bank.usable_when(group, record, lending)` (never takes lent or stage slots),
    /// 3. `can_reuse(record)` (zero active transport leases or quarantine),
    /// 4. `matches!(host[group].located((v_layer, v_expert)), Located::Kept(_))`
    ///    (host RAM still holds a copy so evicting with `back: None` flips it back
    ///    to `Kept::Alone` at zero D2H / NVMe cost; VRAM-only `Located::Lacked`
    ///    experts are NEVER dropped to NVMe for a transient demand landing — excess
    ///    misses overflow cleanly to SM zero-copy instead),
    /// 5. `park.frees(v_layer, from, until.step())` (no earlier cut-in group has
    ///    `v_layer` unresolved in `[from, until)`),
    /// 6. `is_served(from, unmap_until.step(), v_layer, progress)` where
    ///    `unmap_until = UnmapStep::from(park.unresolved(v_layer))` (every step
    ///    in `[from, unmap_until)` has already passed `v_layer` or ended; steps
    ///    `>= unmap_until` have not yet resolved `v_layer` and will miss once
    ///    unmapped at `unmap_until`).
    ///
    /// Selects eligible victims in 2 priority tiers:
    /// 1. lowest-ranked `unwanted` with a Host-RAM copy (`Located::Kept(_)`),
    /// 2. lowest-ranked `wanted` with a Host-RAM copy (`Located::Kept(_)`).
    pub fn reclaim_served_demand_landings(
        &mut self,
        group: usize,
        overflows: &[(usize, Option<Staged>)],
        at: &Unbegun,
        park: &Park,
        progress: Point,
        is_served: impl Fn(Step, Step, usize, Point) -> bool,
        mut can_reuse: impl FnMut(usize) -> bool,
    ) -> Vec<(usize, Option<Staged>, usize)> {
        if overflows.is_empty() {
            return Vec::new();
        }
        let lending = at.lending();
        let until: UnmapStep = at.into();
        // When `map_dev` is synced only at step boundaries, mid-step unmaps are
        // invisible to already-begun steps `< at`: reclaiming a held slot is
        // safe only once every step `< at` has passed `v_last_visit`.
        let mirrored = self.bank.has_device_mirror();
        let want = overflows.len();
        let victims: Vec<(Staged, usize, UnmapStep)> = if self.prompt_reads.is_empty() {
            let reuse = self.reuse_now();
            // 2 priority buckets: unwanted (0), wanted (1)
            let mut buckets: [Vec<(Staged, usize, UnmapStep)>; 2] = Default::default();
            buckets[0].reserve(want);
            for &(_, v_layer, v_expert) in reuse.top_order(group) {
                if self.is_layer_whole_published(v_layer) {
                    continue;
                }
                let Some(record) = self.bank.held(v_layer, v_expert) else {
                    continue;
                };
                if !self.bank.usable_when(group, record, lending)
                    || !can_reuse(record)
                    || !matches!(self.host[group].located((v_layer, v_expert)), Located::Kept(_))
                {
                    continue;
                }
                let from = self.bank.map_from(v_layer, v_expert);
                let v_last_visit = self.last_visits[v_layer];
                let unmap_until = if mirrored {
                    until
                } else {
                    UnmapStep::from(park.unresolved(v_last_visit))
                };
                if !park.frees(v_last_visit, from, until.step())
                    || !is_served(from, unmap_until.step(), v_last_visit, progress)
                {
                    continue;
                }
                let tier = usize::from(!self.unwanted[v_layer].contains(&v_expert));
                if buckets[tier].len() < want {
                    buckets[tier].push(((v_layer, v_expert), record, unmap_until));
                    if tier == 0 && buckets[0].len() >= want {
                        break;
                    }
                }
            }
            buckets.into_iter().flatten().take(want).collect()
        } else {
            let members = self.homes[group].iter().map(|&(_, l)| l).collect::<Vec<_>>();
            let reuse = self.reuse_now();
            let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Move);
            let mut candidates: Vec<(bool, _, Staged, usize, UnmapStep)> = Vec::new();
            for &v_layer in &members {
                if self.is_layer_whole_published(v_layer) {
                    continue;
                }
                let v_last_visit = self.last_visits[v_layer];
                let unmap_until = if mirrored {
                    until
                } else {
                    UnmapStep::from(park.unresolved(v_last_visit))
                };
                for v_expert in 0..self.bank.experts(v_layer) {
                    let Some(record) = self.bank.held(v_layer, v_expert) else {
                        continue;
                    };
                    if !self.bank.usable_when(group, record, lending)
                        || !can_reuse(record)
                        || !matches!(self.host[group].located((v_layer, v_expert)), Located::Kept(_))
                    {
                        continue;
                    }
                    let from = self.bank.map_from(v_layer, v_expert);
                    if !park.frees(v_last_visit, from, until.step())
                        || !is_served(from, unmap_until.step(), v_last_visit, progress)
                    {
                        continue;
                    }
                    let is_wanted = !self.unwanted[v_layer].contains(&v_expert);
                    candidates.push((
                        is_wanted,
                        self.ranked(ranker, v_layer, v_expert, None),
                        (v_layer, v_expert),
                        record,
                        unmap_until,
                    ));
                }
            }
            candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            candidates
                .into_iter()
                .take(want)
                .map(|(_, _, staged, record, unmap_until)| (staged, record, unmap_until))
                .collect()
        };
        let mut reclaimed = Vec::with_capacity(victims.len());
        for (&(claim_idx, staged), (victim @ (v_layer, v_expert), record, unmap_until)) in
            overflows.iter().zip(victims)
        {
            let exit = Exit { staged: victim, back: None };
            self.bank.reclaim_held_for_demand(group, record, staged, unmap_until, &exit);
            self.left_bank(v_layer, v_expert, None);
            reclaimed.push((claim_idx, staged, record));
        }
        reclaimed
    }

    /// Minimum number of `Record::Free` slots kept available in `group` for
    /// immediate `claim_demand_landing` without stamped-unmap delay
    /// (`DecodeTransientBudget::demand_floor`).
    pub(in crate::experts) fn demand_free_floor(&self, group: usize) -> usize {
        self.decode_budget[group].demand_floor
    }

    /// Target `Free + Releasing` headroom maintained by
    /// [`Self::replenish_demand_free`]: `demand_floor + promote_headroom` so
    /// [`Self::finish_demand_landing`] can promote ranked landings in place
    /// without ever dipping below `demand_free_floor`.
    pub(in crate::experts) fn demand_replenish_target(&self, group: usize) -> usize {
        self.decode_budget[group].demand_floor + self.decode_budget[group].promote_headroom
    }

    /// Asynchronously release up to `want_free` lowest-ranked unpinned
    /// `Record::Held` victims in `group` (with `!is_layer_whole_published` and
    /// `can_reuse(slot)`) into `Record::Releasing` (stamped unmap via
    /// `BankRecords::release`) when `Free + Releasing + DemandLanding` usable
    /// headroom falls below `want_free`. Non-blocking: subsequent layers/steps
    /// find `Record::Free` slots as soon as `drain_with()` runs.
    pub fn replenish_demand_free(
        &mut self,
        group: usize,
        want_free: usize,
        at: &Unbegun,
        mut can_reuse: impl FnMut(usize) -> bool,
    ) -> usize {
        let lending = at.lending();
        let members = self.homes[group].len();
        let max_free = most_reserved(self.capacity(group), members);
        let want_free = want_free.max(self.demand_replenish_target(group)).min(max_free);
        let supply = self.bank.covering_when(group, lending)
            + self.bank.demand_landing_usable_count(group, lending);
        let short = want_free.saturating_sub(supply);
        if short == 0 {
            return 0;
        }
        let tier_complete = self.host[group].complete();
        let has_banked = tier_complete || self.host[group].banked_count() > 0;
        let can_write_back = !tier_complete && self.host[group].can_claim_back();
        if !has_banked && !can_write_back {
            return 0;
        }
        let mut released = 0usize;
        if self.prompt_reads.is_empty() {
            // Single O(short) pass with ONE shared `Exits` (so `host.displaced`
            // runs at most once, never per candidate): `top_order(group)` is
            // already ascending by rank across every expert in `group`.
            // Prioritize Host-RAM-backed victims (`kept_in_host`, zero D2H
            // cost) over write-backable VRAM-only victims, and `unwanted` over
            // `wanted`. When `has_unwanted` is false (all held experts are
            // `in_top`), every held expert lies in the top `capacity(group)`
            // slice of `top_order(group)` and we stop as soon as the highest
            // non-empty priority bucket reaches `short`.
            let has_unwanted = self.homes[group].iter().any(|&(_, l)| !self.unwanted[l].is_empty());
            let stop_bucket = (usize::from(!has_banked) << 1) | usize::from(!has_unwanted);
            let reuse = self.reuse_now();
            let exits = can_write_back.then(|| self.exits(&reuse, group));
            let order = reuse.top_order(group);
            let scan_slice = if has_unwanted {
                order
            } else {
                &order[order.len().saturating_sub(self.bank.capacity(group))..]
            };
            let mut buckets: [Vec<(usize, bool, Leaving)>; 4] = Default::default();
            buckets[stop_bucket].reserve(short.min(64));
            let mut wb_checked = 0usize;
            for &(_, layer, expert) in scan_slice {
                if self.is_layer_whole_published(layer) {
                    continue;
                }
                let Some(record) = self.bank.held(layer, expert) else {
                    continue;
                };
                if !self.bank.usable_when(group, record, lending) || !can_reuse(record) {
                    continue;
                }
                let staged = (layer, expert);
                let kept_in_host = tier_complete
                    || (has_banked && matches!(self.host[group].located(staged), Located::Kept(_)));
                let is_wanted = !has_unwanted || !self.unwanted[layer].contains(&expert);
                let bucket = (usize::from(!kept_in_host) << 1) | usize::from(is_wanted);
                if buckets[bucket].len() >= short {
                    continue;
                }
                let leaving = if kept_in_host {
                    Leaving { staged, back: None }
                } else {
                    wb_checked += 1;
                    if wb_checked > 32 {
                        if !has_banked {
                            break;
                        }
                        continue;
                    }
                    let Some(leaving) = exits.as_ref().map(|e| e.leaving(staged)) else {
                        continue;
                    };
                    if leaving.back.is_none() {
                        // Never drop a VRAM-only expert straight to NVMe just
                        // to replenish transient demand-DMA free slots.
                        continue;
                    }
                    leaving
                };
                buckets[bucket].push((record, kept_in_host, leaving));
                if bucket == stop_bucket && buckets[stop_bucket].len() >= short {
                    break;
                }
            }
            drop(reuse);
            for (record, kept_in_host, leaving) in buckets.into_iter().flatten() {
                if released >= short {
                    break;
                }
                let (layer, expert) = leaving.staged;
                let exit = self.exit(group, record, leaving);
                if !kept_in_host && exit.back().is_none() {
                    continue;
                }
                self.bank.release(group, BankRecord(record as u32), at.into(), exit);
                self.left_bank(layer, expert, None);
                released += 1;
            }
            return released;
        }
        let members = self.homes[group].iter().map(|&(_, layer)| layer).collect::<Vec<_>>();
        let reuse = self.reuse_now();
        let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Move);
        let exits = can_write_back.then(|| self.exits(&reuse, group));
        // Prefer Host-RAM-backed victims first, then unwanted over wanted.
        let mut candidates: Vec<(bool, bool, _, usize, bool, Leaving)> = Vec::new();
        for &layer in &members {
            if self.is_layer_whole_published(layer) {
                continue;
            }
            for expert in 0..self.bank.experts(layer) {
                let Some(record) = self.bank.held(layer, expert) else {
                    continue;
                };
                if !self.bank.usable_when(group, record, lending) || !can_reuse(record) {
                    continue;
                }
                let staged = (layer, expert);
                let kept_in_host = tier_complete
                    || matches!(self.host[group].located(staged), Located::Kept(_));
                let leaving = if kept_in_host {
                    Leaving { staged, back: None }
                } else {
                    let Some(leaving) = exits.as_ref().map(|e| e.leaving(staged)) else {
                        continue;
                    };
                    if leaving.back.is_none() {
                        continue;
                    }
                    leaving
                };
                let is_wanted = !self.unwanted[layer].contains(&expert);
                candidates.push((
                    !kept_in_host,
                    is_wanted,
                    self.ranked(ranker, layer, expert, None),
                    record,
                    kept_in_host,
                    leaving,
                ));
            }
        }
        drop(reuse);
        candidates.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for (_, _, _, record, kept_in_host, leaving) in candidates {
            if released >= short {
                break;
            }
            let (layer, expert) = leaving.staged;
            let exit = self.exit(group, record, leaving);
            if !kept_in_host && exit.back().is_none() {
                continue;
            }
            self.bank.release(group, BankRecord(record as u32), at.into(), exit);
            self.left_bank(layer, expert, None);
            released += 1;
        }
        released
    }

    /// Zero-recopy O(1) completion of a `Record::DemandLanding` slot:
    /// since the expert's bytes are ALREADY in VRAM (`copy_hits = 0.0`), if
    /// `Reuse` ranks `(layer, expert)` in `in_top` or at/above the pool's
    /// minimum held `uses`, transition `Record::DemandLanding -> Record::Held`
    /// in place and publish via `StampedMap::map_covering` under
    /// `steps.unresolved(progress, ...)`, then `tier.banked` + `resettle`.
    /// Otherwise return to `Record::Free` (or defer via `defer_demand_release`
    /// if a joined consumer still pins the slot). Promotion only proceeds while
    /// `free_now >= free_floor` so remaining layers in the current step never
    /// starve of immediate `Record::Free` slots; [`Self::replenish_demand_free`]
    /// maintains `demand_replenish_target` (`2 * free_floor`) so ranked landings
    /// promote in place each step while preserving the floor.
    pub fn finish_demand_landing(
        &mut self,
        group: usize,
        record: usize,
        staged: Option<Staged>,
        progress: Point,
        steps: &Steps,
        can_reuse: bool,
    ) -> bool {
        self.finish_demand_landings_batch(&[(group, record, staged, can_reuse)], progress, steps)
    }

    /// Batched version of [`Self::finish_demand_landing`]: captures
    /// `self.reuse_now()` **once** for the entire batch instead of once per
    /// slot, then promotes qualifying `DemandLanding -> Held` slots and returns
    /// unpromoted reusable slots to `Free`.
    pub fn finish_demand_landings_batch(
        &mut self,
        batch: &[(usize, usize, Option<Staged>, bool)],
        progress: Point,
        steps: &Steps,
    ) -> bool {
        let mut reclaimed_host_slots = Vec::new();
        self.finish_demand_landings_batch_with_reuse(
            batch,
            progress,
            steps,
            false,
            &mut reclaimed_host_slots,
            |_, _| true,
        )
    }

    /// Batched completion of `Record::DemandLanding` slots with per-victim
    /// transport reuse predicate `can_reuse_victim(group, slot)`:
    /// - When `free_now >= free_floor` and `held_total + replenish_target < cap`,
    ///   qualifying landings promote in place (`DemandLanding -> Held`).
    /// - When `free_now < free_floor` or `held_total + replenish_target >= cap`,
    ///   a landing that outranks the coldest evictable `Record::Held` victim in
    ///   its group **swaps** in place: promotes the landing and releases the
    ///   victim (`Held -> Releasing`), leaving `Held` and `Free` unchanged.
    ///   On disjoint 3-tier (`!tier_complete`) groups, VRAM-only (`Located::Lacked`)
    ///   victims are eligible whenever their layer's `WriteBack::pays` holds,
    ///   writing back asynchronously (`TransferPriority::WriteBack`) into the
    ///   promoted expert's vacated Host slot (when proven reader-free) or a
    ///   `Host::Ready` slot, and never dropping a VRAM-only victim to NVMe.
    pub fn finish_demand_landings_batch_with_reuse(
        &mut self,
        batch: &[(usize, usize, Option<Staged>, bool)],
        progress: Point,
        steps: &Steps,
        tier_copy_dma: bool,
        reclaimed_host_slots: &mut Vec<(usize, usize)>,
        mut can_reuse_victim: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        if batch.is_empty() {
            return false;
        }
        enum Decision {
            Release,
            PromoteOnly,
            PromoteAndEvict { victim: Staged, victim_record: usize },
        }
        let lending = steps.lending();
        // Phase 1: decide promotion / swap eligibility for all slots under a
        // single `reuse_now()` lock acquisition, scanning each group's victims
        // at most once across the entire batch.
        let batch_len = batch.len();
        let decisions: Vec<Decision> = {
            let reuse = self.reuse_now();
            #[allow(clippy::type_complexity)]
            let mut group_state: Option<(
                usize,
                usize,
                usize,
                Option<std::collections::VecDeque<(Staged, usize, f64, bool)>>,
            )> = None;
            batch
                .iter()
                .map(|&(group, record, staged, _can_reuse)| {
                    let Some(staged @ (layer, expert)) = staged else {
                        return Decision::Release;
                    };
                    if self.bank.held(layer, expert).is_some()
                        || self.bank.placing(staged)
                    {
                        return Decision::Release;
                    }
                    let free_floor = self.demand_free_floor(group);
                    let replenish_target = self.demand_replenish_target(group);
                    let cap = self.bank.capacity(group);
                    if !matches!(group_state, Some((g, ..)) if g == group) {
                        let free_now = self.bank.free(group).count();
                        let held_total: usize = self.homes[group]
                            .iter()
                            .map(|&(_, l)| self.bank.held_count(l))
                            .sum();
                        group_state = Some((group, free_now, held_total, None));
                    }
                    let (_, free_now, held_total, cached_victims) = group_state.as_mut().unwrap();
                    let tier_complete = self.host[group].complete();
                    let in_top = reuse.in_top(layer, expert);
                    let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Move);
                    let staged_uses = self.uses(ranker, staged) / ranker.footprint(layer) as f64;

                    if *free_now >= free_floor && *held_total + replenish_target < cap {
                        // On 3-tier (`!tier_complete`) groups, only promote
                        // demand landings that actually belong in the VRAM pool
                        // (`in_top`), never cold 1-hit misses that would force
                        // subsequent evictions.
                        if in_top || (tier_complete && staged_uses >= 0.0) {
                            *held_total += 1;
                            return Decision::PromoteOnly;
                        }
                        return Decision::Release;
                    }

                    if !tier_complete && !in_top {
                        return Decision::Release;
                    }

                    // Either `free_now < free_floor` or the group is at its
                    // permanent `Held` target: find the coldest evictable
                    // `Record::Held` victim in this group and swap if `staged`
                    // outranks it (preserving `Held` and `Free` counts).
                    // Collect up to `batch_len` coldest victims ONCE per group
                    // instead of rescanning `top_order(group)` for every slot.
                    let victims = cached_victims.get_or_insert_with(|| {
                        let group_wb_pays = self.group_write_back_pays(group);
                        if self.prompt_reads.is_empty() {
                            // 1. Check `self.unwanted` directly (typically 0..20
                            //    experts, NOT all 24,576 entries of `top_order`).
                            let mut unwanted = Vec::new();
                            for &(_, v_layer) in &self.homes[group] {
                                if self.is_layer_whole_published(v_layer) || self.unwanted[v_layer].is_empty() {
                                    continue;
                                }
                                for &v_expert in &self.unwanted[v_layer] {
                                    let Some(v_record) = self.bank.held(v_layer, v_expert) else {
                                        continue;
                                    };
                                    if !self.bank.usable_when(group, v_record, lending)
                                        || !can_reuse_victim(group, v_record)
                                    {
                                        continue;
                                    }
                                    let v_evictable = tier_complete
                                        || matches!(self.host[group].located((v_layer, v_expert)), Located::Kept(_))
                                        || group_wb_pays;
                                    if !v_evictable {
                                        continue;
                                    }
                                    let v_uses = self.uses(ranker, (v_layer, v_expert)) / ranker.footprint(v_layer) as f64;
                                    unwanted.push(((v_layer, v_expert), v_record, v_uses, true));
                                }
                            }
                            if unwanted.len() > 1 {
                                unwanted.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
                            }
                            unwanted.truncate(batch_len);
                            let mut wanted = Vec::new();
                            let need_wanted = batch_len.saturating_sub(unwanted.len());
                            if need_wanted > 0 {
                                // 2. All `wanted` (`in_top`) held experts sit in
                                //    the top `capacity(group)` slice of
                                //    `top_order(group)` sorted ascending by
                                //    `expected.uses()`. Stop the instant
                                //    `v_rank.expected.uses() >= max_staged_uses`
                                //    (no subsequent entry can satisfy
                                //    `staged_uses > victim_uses`) or once we
                                //    collect `need_wanted` coldest victims.
                                let max_staged_uses = batch
                                    .iter()
                                    .filter_map(|&(g, _, st, _)| {
                                        (g == group)
                                            .then_some(st)
                                            .flatten()
                                            .map(|s| self.uses(ranker, s) / ranker.footprint(s.0) as f64)
                                    })
                                    .fold(f64::NEG_INFINITY, f64::max);
                                let order = reuse.top_order(group);
                                let start = order.len().saturating_sub(self.bank.capacity(group));
                                let mut held_checked = 0usize;
                                for &(v_rank, v_layer, v_expert) in &order[start..] {
                                    let v_uses = v_rank.expected().uses();
                                    if v_uses >= max_staged_uses {
                                        break;
                                    }
                                    if self.is_layer_whole_published(v_layer)
                                        || self.unwanted[v_layer].contains(&v_expert)
                                    {
                                        continue;
                                    }
                                    let Some(v_record) = self.bank.held(v_layer, v_expert) else {
                                        continue;
                                    };
                                    held_checked += 1;
                                    if held_checked > 32 {
                                        break;
                                    }
                                    if !self.bank.usable_when(group, v_record, lending)
                                        || !can_reuse_victim(group, v_record)
                                    {
                                        continue;
                                    }
                                    let v_evictable = tier_complete
                                        || matches!(self.host[group].located((v_layer, v_expert)), Located::Kept(_))
                                        || group_wb_pays;
                                    if !v_evictable {
                                        continue;
                                    }
                                    wanted.push(((v_layer, v_expert), v_record, v_uses, false));
                                    if wanted.len() >= need_wanted {
                                        break;
                                    }
                                }
                            }
                            unwanted.into_iter().chain(wanted).collect()
                        } else {
                            let mut all: Vec<(bool, f64, Staged, usize)> = Vec::new();
                            for &(_, v_layer) in &self.homes[group] {
                                if self.is_layer_whole_published(v_layer) {
                                    continue;
                                }
                                for v_expert in 0..self.bank.experts(v_layer) {
                                    let Some(v_record) = self.bank.held(v_layer, v_expert) else {
                                        continue;
                                    };
                                    if !self.bank.usable_when(group, v_record, lending)
                                        || !can_reuse_victim(group, v_record)
                                    {
                                        continue;
                                    }
                                    let v_evictable = tier_complete
                                        || matches!(self.host[group].located((v_layer, v_expert)), Located::Kept(_))
                                        || group_wb_pays;
                                    if !v_evictable {
                                        continue;
                                    }
                                    let v_uses = self.uses(ranker, (v_layer, v_expert)) / ranker.footprint(v_layer) as f64;
                                    let v_wanted = !self.unwanted[v_layer].contains(&v_expert);
                                    all.push((v_wanted, v_uses, (v_layer, v_expert), v_record));
                                }
                            }
                            all.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                            all.truncate(batch_len);
                            all.into_iter()
                                .map(|(v_wanted, v_uses, staged, v_record)| (staged, v_record, v_uses, !v_wanted))
                                .collect()
                        }
                    });

                    if let Some(&(victim, victim_record, victim_uses, victim_unwanted)) = victims.front() {
                        let beats_victim = (in_top && victim_unwanted)
                            || staged_uses > victim_uses
                            || (staged_uses >= victim_uses && victim_unwanted);
                        if beats_victim {
                            victims.pop_front();
                            return Decision::PromoteAndEvict { victim, victim_record };
                        }
                    } else if *free_now >= free_floor && in_top {
                        *held_total += 1;
                        return Decision::PromoteOnly;
                    }
                    Decision::Release
                })
                .collect()
        };

        // Phase 2: apply promotions, victim swaps, and releases outside `reuse_now()`.
        let mut promoted_any = false;
        for (&(group, record, staged, can_reuse), decision) in batch.iter().zip(decisions) {
            match decision {
                Decision::PromoteOnly => {
                    let staged @ (layer, expert) = staged.expect("PromoteOnly implies Some(staged)");
                    // Re-check duplicate promotion within the same batch.
                    if self.bank.held(layer, expert).is_none() && !self.bank.placing(staged) {
                        let bank = &mut self.bank;
                        let last_visits = &self.last_visits;
                        let promoted = steps.unresolved(progress, |unresolved| {
                            bank.promote_demand_landing(group, record, staged, |stack| unresolved.from(last_visits[stack]))
                        });
                        if promoted {
                            self.time.lock().moved(group, Tier::COMPUTE);
                            self.tier(layer).banked(staged);
                            self.resettle(layer, expert);
                            promoted_any = true;
                            continue;
                        }
                    }
                    self.release_demand_landing(group, record, can_reuse);
                }
                Decision::PromoteAndEvict { victim, victim_record } => {
                    let staged @ (layer, expert) = staged.expect("PromoteAndEvict implies Some(staged)");
                    if self.bank.held(layer, expert).is_none()
                        && !self.bank.placing(staged)
                        && self.bank.held(victim.0, victim.1) == Some(victim_record)
                    {
                        let victim_lacked = !self.host[group].complete()
                            && self.host[group].located(victim) == Located::Lacked;
                        let write_back_pays = self.group_write_back_pays(group);
                        if victim_lacked && write_back_pays {
                            // 3-record lifetime-safe exclusive swap: acquire a Host
                            // write-back slot (paired into `staged`'s reader-free Host
                            // slot `A` — even for cold/unseen-in-prompt victims so
                            // `VRAM ∪ HostTier = V + H` never drops shared experts to
                            // NVMe — or fallback `Host::Ready` when `pays_read` holds)
                            // and release `C` with `back: Some(..)` BEFORE promoting `B`.
                            let total_visits = self.last_visits.iter().copied().max().map_or(self.bank.layers(), |v| v + 1);
                            let swapped = steps.unbegun_with_served(progress, total_visits, |at, _park, is_served| {
                                let immediate = tier_copy_dma && at.all_scratch();
                                let (exit, reclaimed_slot) = self.exit_into_slot(
                                    group,
                                    victim_record,
                                    victim,
                                    staged,
                                    at,
                                    progress,
                                    is_served,
                                    immediate,
                                );
                                if exit.back().is_some() {
                                    self.bank.release(group, BankRecord(victim_record as u32), at.into(), exit);
                                    Some(reclaimed_slot)
                                } else {
                                    None
                                }
                            });
                            if let Some(reclaimed_slot) = swapped {
                                let bank = &mut self.bank;
                                let last_visits = &self.last_visits;
                                let promoted = steps.unresolved(progress, |unresolved| {
                                    bank.promote_demand_landing(group, record, staged, |stack| unresolved.from(last_visits[stack]))
                                });
                                assert!(promoted, "pre-validated demand landing promotion must succeed");
                                self.left_bank(victim.0, victim.1, None);
                                self.time.lock().moved(group, Tier::COMPUTE);
                                self.tier(layer).banked(staged);
                                self.resettle(layer, expert);
                                if let Some(slot_a) = reclaimed_slot {
                                    reclaimed_host_slots.push((group, slot_a as usize));
                                }
                                promoted_any = true;
                                continue;
                            }
                            // If `staged` came from NVMe (not in HostTier), `V + H + 1`
                            // experts compete for `V + H` slots. When `exit_into_slot`
                            // could not place `victim` in HostTier, `victim` is the
                            // coldest of the `V + H + 1` experts: evict it directly so
                            // hot NVMe misses can still enter VRAM. When `staged` IS in
                            // HostTier (its `slot_a` was temporarily reader-busy), abort
                            // cleanly so `V + H` never loses an expert to NVMe.
                            if self.host[group].kept_record(staged).is_none() {
                                let bank = &mut self.bank;
                                let promoted = steps.unresolved(progress, |unresolved| {
                                    bank.promote_demand_landing(group, record, staged, |l| unresolved.from(l))
                                });
                                if promoted {
                                    let exit = Exit { staged: victim, back: None };
                                    steps.unbegun(|at| {
                                        self.bank.release(group, BankRecord(victim_record as u32), at.into(), exit);
                                    });
                                    self.left_bank(victim.0, victim.1, None);
                                    self.time.lock().moved(group, Tier::COMPUTE);
                                    self.tier(layer).banked(staged);
                                    self.resettle(layer, expert);
                                    promoted_any = true;
                                    continue;
                                }
                            }
                        } else {
                            let bank = &mut self.bank;
                            let last_visits = &self.last_visits;
                            let promoted = steps.unresolved(progress, |unresolved| {
                                bank.promote_demand_landing(group, record, staged, |stack| unresolved.from(last_visits[stack]))
                            });
                            if promoted {
                                let exit = self.exit_now(group, victim_record, victim);
                                steps.unbegun(|at| {
                                    self.bank.release(group, BankRecord(victim_record as u32), at.into(), exit);
                                });
                                self.left_bank(victim.0, victim.1, None);
                                self.time.lock().moved(group, Tier::COMPUTE);
                                self.tier(layer).banked(staged);
                                self.resettle(layer, expert);
                                promoted_any = true;
                                continue;
                            }
                        }
                    }
                    self.release_demand_landing(group, record, can_reuse);
                }
                Decision::Release => {
                    self.release_demand_landing(group, record, can_reuse);
                }
            }
        }
        promoted_any
    }

}

/// One route resolved under residency. Existing hits need only a reader
/// lease. Exclusive claims alone drive file reads, ready signals and
/// publication, in the physical store selected at load time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileLandingPlan {
    pub held_hits: Vec<(usize, usize)>,
    pub new_claims: Vec<(usize, usize, Staged)>,
}

impl Directory {
    /// Current physical bank slot for a resident expert on either topology.
    pub fn bank_slot_of(&self, layer: usize, expert: usize) -> Option<usize> {
        match self.placer {
            crate::planning::Placer::Bank => self.host[self.bank.group(layer)].file_hit((layer, expert)),
            crate::planning::Placer::Tier => self.bank.held(layer, expert),
        }
    }

    /// Resolve all hits before choosing any victims. The physical store
    /// owns both the claims and the mappings published after completion.
    pub fn claim_file_landing_slots(
        &mut self,
        group: usize,
        layer: usize,
        missed_experts: &[usize],
        live_hit_slots: &[usize],
        unmap_until: UnmapStep,
        lending: bool,
        mut can_reuse: impl FnMut(usize) -> bool,
    ) -> Result<FileLandingPlan, String> {
        assert_eq!(self.bank.group(layer), group, "file landing in the layer's group");
        let mut protected: Vec<usize> = live_hit_slots.to_vec();
        let mut held_hits: Vec<(usize, usize)> = Vec::new();
        let mut to_land: Vec<usize> = Vec::with_capacity(missed_experts.len());

        // Pass 1: resolve ALL existing `Record::Held` hits first and add their
        // slots to `protected` before any eviction decision runs. Regardless of
        // route order (`[A, B]` vs `[B, A]`), a `Held` expert in this step can
        // never be evicted or rewritten by another miss in the same step.
        for &expert in missed_experts {
            if to_land.contains(&expert) || held_hits.iter().any(|&(held, _)| held == expert) {
                continue;
            }
            let hit = match self.placer {
                crate::planning::Placer::Bank => self.host[group].resolve_file_hit((layer, expert)),
                crate::planning::Placer::Tier => self.bank.held(layer, expert),
            };
            if let Some(slot) = hit {
                held_hits.push((expert, slot));
                if !protected.contains(&slot) {
                    protected.push(slot);
                }
            } else {
                to_land.push(expert);
            }
        }

        if self.placer == crate::planning::Placer::Bank {
            let slots = self.host[group].claim_file_landings(
                layer, &to_land, unmap_until, lending,
                |s| !protected.contains(&s) && can_reuse(s),
            )?;
            let new_claims = slots.into_iter().zip(to_land)
                .map(|(slot, expert)| (group, slot as usize, (layer, expert)))
                .collect();
            return Ok(FileLandingPlan { held_hits, new_claims });
        }

        let cap = self.bank.records(group).len();
        // Pass 2: allocate exclusive `Record::DemandLanding` slots strictly for
        // experts not already `Held`, never touching any `protected` or
        // reader-pinned (`!can_reuse`) slot.
        let mut new_claims: Vec<(usize, usize, Staged)> = Vec::with_capacity(to_land.len());
        for expert in to_land {
            let staged = (layer, expert);
            let preferred = Some(self.home(layer) + expert);
            let slot = if let Some(free_slot) = self.bank.claim_demand_landing_preferred(
                group,
                Some(staged),
                preferred,
                lending,
                |s| !protected.contains(&s) && can_reuse(s),
            ) {
                free_slot
            } else {
                let victim_slot = (0..cap).find(|&s| {
                    if protected.contains(&s) || !can_reuse(s) {
                        return false;
                    }
                    let super::records::Record::Held((v_layer, _)) = self.bank.records(group)[s]
                    else {
                        return false;
                    };
                    !self.is_layer_whole_published(v_layer)
                });
                let Some(v_slot) = victim_slot else {
                    for (g, s, _) in new_claims.drain(..) {
                        self.bank.release_demand_landing(g, s);
                    }
                    return Err(format!(
                        "FileLanding: no evictable unpinned bank slot in group {group} (cap={cap})"
                    ));
                };
                let victim = self
                    .bank
                    .evict_held_for_demand_landing(group, v_slot, staged, unmap_until);
                self.left_bank(victim.0, victim.1, None);
                v_slot
            };
            if !protected.contains(&slot) {
                protected.push(slot);
            }
            new_claims.push((group, slot, staged));
        }

        Ok(FileLandingPlan {
            held_hits,
            new_claims,
        })
    }

    /// Make completed writes visible from the first unresolved visit.
    pub fn commit_file_landing_slots(
        &mut self,
        claimed: &[(usize, usize, Staged)],
        from: impl Fn(usize) -> super::watcher::MapFrom,
    ) {
        for &(group, slot, staged) in claimed {
            if self.placer == crate::planning::Placer::Bank {
                let record = u32::try_from(slot).expect("unified bank records fit u32");
                self.host[group].publish_file_landing(record, staged, from(staged.0).into());
                self.landed(staged.0, HostRecord(record), staged.1, None);
            } else {
                // Read-through DMA cannot spend the next layer's reserved
                // demand capacity. The pinned host copy remains available.
                let transient = self.bank.placing_at(staged, slot)
                    && !self.has_free_records(group, self.demand_replenish_target(group));
                if transient || !self.bank.promote_demand_landing(group, slot, staged, &from) {
                    self.bank.release_demand_landing(group, slot);
                } else {
                    self.time.lock().moved(group, Tier::COMPUTE);
                    self.tier(staged.0).banked(staged);
                }
                self.resettle(staged.0, staged.1);
            }
        }
    }

    /// Return slots only if no ready signal was published or completion
    /// is proven. A delayed writer requires quarantine instead.
    pub fn abort_file_landing_slots(&mut self, claimed: &[(usize, usize, Staged)]) {
        for &(group, slot, staged) in claimed {
            match self.placer {
                crate::planning::Placer::Bank => self.host[group].abort_file_landing(slot as u32, staged),
                crate::planning::Placer::Tier => {
                    self.bank.release_demand_landing(group, slot);
                    self.resettle(staged.0, staged.1);
                }
            }
        }
    }

    /// Leave destinations inaccessible while a delayed writer may exist.
    pub fn defer_file_landing_slots(&mut self, claimed: &[(usize, usize, Staged)]) {
        // Unified destinations stay in Host::Landing. Neither a new read
        // nor eviction can recycle that record while completion is unknown.
        if self.placer == crate::planning::Placer::Tier {
            for &(group, slot, _) in claimed {
                self.bank.defer_demand_release(group, slot);
            }
        }
    }

    /// Reserve space for a completely cold launch without ever invalidating
    /// a slot already advertised to another layer in this step. A held slot
    /// omitted from the placement is still in the directory. A later miss
    /// can therefore resolve it as a hit without a second file read.
    pub fn snapshot_for_routes(
        &self,
        routes: &[(usize, usize)],
        tiered: bool,
    ) -> (BankPlacementSnapshot, Vec<(usize, usize)>, bool) {
        let (mut snapshot, mut pins) = self.snapshot_held_placements();
        let mut needed = vec![0; self.homes.len()];
        let mut has_miss = vec![false; self.homes.len()];
        for &(stack, choices) in routes {
            let group = self.bank.group(stack);
            let slots = &snapshot.held_slots[stack];
            let tier = &snapshot.tier_slots[stack];
            // Once a slot is hidden, even a fully cached layer may miss.
            needed[group] = needed[group].max(choices.min(slots.len()));
            has_miss[group] |= slots.iter().zip(tier).any(|(s, t)| s.is_none() && !(tiered && t.is_some()));
        }
        for (group, count) in needed.iter_mut().enumerate() {
            *count = if has_miss[group] {
                let free = match self.placer {
                    crate::planning::Placer::Bank => self.host[group].file_ready(),
                    crate::planning::Placer::Tier => self.bank.free(group).take(*count).count(),
                };
                count.saturating_sub(free)
            } else {
                0
            };
        }
        // Prefer keeping direct hits whenever possible. The snapshot and
        // its pin list are changed together before either leaves residency.
        for prefer_tier in [true, false] {
            if needed.iter().all(|&n| n == 0) { break; }
            pins.retain(|&(group, slot)| {
                if needed[group] == 0 { return true; }
                let (stack, expert) = match self.placer {
                    crate::planning::Placer::Bank => {
                        // Older readers may still hold the slot. Do not repin
                        // it here: the actual claim waits for their release.
                        let Some(victim) = self.host[group].kept_at(slot as u32) else {
                            return true;
                        };
                        victim
                    }
                    crate::planning::Placer::Tier => {
                        let Record::Held(staged) = self.bank.records(group)[slot] else {
                            unreachable!("snapshot pins name held slots")
                        };
                        staged
                    }
                };
                if self.is_layer_whole_published(stack)
                    || (prefer_tier && !(tiered && snapshot.tier_slots[stack][expert].is_some())) {
                    return true;
                }
                snapshot.held_slots[stack][expert] = None;
                needed[group] -= 1;
                false
            });
        }
        (snapshot, pins, has_miss.into_iter().any(|missing| missing))
    }

    #[cfg(test)]
    fn all_held_slots(&self) -> Vec<(usize, usize)> {
        self.snapshot_held_placements().1
    }

    /// Project each resident once, returning a pin for every bank slot
    /// advertised. Callers must acquire those pins and any host holds
    /// before releasing residency.
    pub fn snapshot_held_placements(&self) -> (BankPlacementSnapshot, Vec<(usize, usize)>) {
        let mut held_group_slots = Vec::new();
        let mut held_slots = Vec::with_capacity(self.bank.layers());
        let mut tier_slots = Vec::with_capacity(self.bank.layers());
        for layer in 0..self.bank.layers() {
            let experts = self.bank.experts(layer);
            let group = self.bank.group(layer);
            let mut held_row = Vec::with_capacity(experts);
            let mut tier_row = Vec::with_capacity(experts);
            for expert in 0..experts {
                let held = self.bank_slot_of(layer, expert);
                if let Some(slot) = held {
                    held_group_slots.push((group, slot));
                }
                held_row.push(held);
                tier_row.push(match self.placer {
                    crate::planning::Placer::Tier => self.host[group].file_hit((layer, expert))
                        .map(|record| record as u32),
                    crate::planning::Placer::Bank => None,
                });
            }
            held_slots.push(held_row);
            tier_slots.push(tier_row);
        }
        (
            BankPlacementSnapshot {
                held_slots,
                tier_slots,
            },
            held_group_slots,
        )
    }
}

/// Immutable per-layer bank `Held` and host-tier placement snapshot captured
/// atomically under the residency lock alongside its [`super::transport::StepSnapshotPin`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankPlacementSnapshot {
    /// Bank slots advertised to this step and pinned by its StepSnapshotPin.
    /// On unified memory these are records in the single host store.
    pub held_slots: Vec<Vec<Option<usize>>>,
    /// Persistent host copies on a tiered device, absent on unified memory.
    pub tier_slots: Vec<Vec<Option<u32>>>,
}

impl BankPlacementSnapshot {
    /// Project one pinned layer into the computation's compact ExpertSlot
    /// encoding. A hit takes precedence over the same expert's tier copy.
    pub(crate) fn encode_layer(
        &self,
        layer: usize,
        experts: u64,
        bank_slots: u64,
        tier_limit: Option<u64>,
    ) -> Result<Vec<i32>, String> {
        let (Some(held), Some(tier)) = (self.held_slots.get(layer), self.tier_slots.get(layer)) else {
            return Err(format!("missing bank snapshot for layer {layer}"));
        };
        if held.len() as u64 != experts || tier.len() != held.len() {
            return Err(format!(
                "bank snapshot layer {layer} experts ({}/{}) != expected {experts}",
                held.len(), tier.len()
            ));
        }
        held.iter().zip(tier).map(|(&slot, &record)| {
            if let Some(slot) = slot {
                if slot as u64 >= bank_slots {
                    return Err(format!("bank slot {slot} exceeds extent {bank_slots}"));
                }
                return i32::try_from(slot).map_err(|_| format!("bank slot {slot} exceeds ExpertSlot"));
            }
            if let Some(record) = record {
                if u64::from(record) >= tier_limit.unwrap_or(0) {
                    return Err(format!("tier record {record} exceeds extent {tier_limit:?}"));
                }
                return i32::try_from(-2 - i64::from(record))
                    .map_err(|_| format!("tier record {record} exceeds ExpertSlot"));
            }
            Ok(-1)
        }).collect()
    }
}

impl Directory {

    /// Release an unpromoted or aborted `Record::DemandLanding` slot: returns
    /// it to `Record::Free` immediately when `can_reuse` is `true`, or defers
    /// release via [`BankRecords::defer_demand_release`] when a joined consumer
    /// still pins the destination slot.
    pub fn release_demand_landing(&mut self, group: usize, record: usize, can_reuse: bool) {
        if can_reuse {
            self.bank.release_demand_landing(group, record);
        } else {
            self.bank.defer_demand_release(group, record);
        }
    }

    /// Drain deferred unpromoted `Record::DemandLanding` slots once
    /// `can_reuse(group, slot)` confirms no consumer lease pins them.
    pub fn drain_demand_landings(&mut self, can_reuse: impl FnMut(usize, usize) -> bool) -> bool {
        self.bank.drain_demand_landings(can_reuse)
    }

    /// The map word of `layer`'s expert 0 in its group's map: the word the
    /// device reads it at (`policy[POLICY_HOME]`, `Residency::publish_policy`).
    pub fn home(&self, layer: usize) -> usize {
        let group = self.bank.group(layer);
        self.homes[group].iter().find(|&&(_, member)| member == layer).expect("a layer is its group's").0
    }

    /// Per layer, the experts its group's host tier holds alone; none
    /// without a tier.
    pub fn alone(&self, layer: usize) -> usize {
        self.host(self.bank.group(layer)).alone()[layer]
    }

    /// Back group `group`'s host `records`, holes or past every record:
    /// ready from now, the ranking's pool too where the tier is the one
    /// store.
    pub fn grow_host(&mut self, group: usize, records: Vec<u32>, ready_at: Step) {
        let before = self.host[group].records();
        self.host[group].grow(records, ready_at);
        self.resize_pool(group);
        if self.host[group].records() != before {
            self.resized(group, self.host_tier());
        }
    }

    /// The host records group `group` evicts to hold `target` records
    /// ([`HostRecords::evictable`]), changing nothing yet: the most valuable
    /// kept where their bytes are, by the store's observer rank (design
    /// §3.2, §4: `Reader::Observe`). None where it holds no more than
    /// `target`, and fewer than it lacks where too few are evictable.
    pub fn host_evictions(&self, group: usize, target: u32) -> Vec<u32> {
        self.host_evictions_filtered(group, target, false)
    }

    pub fn host_evictions_filtered(&self, group: usize, target: u32, skip_protected: bool) -> Vec<u32> {
        let excess = self.host[group].records().saturating_sub(target) as usize;
        let reuse = Reuse::of(&self.ranking);
        let at = self.host[group].progress().map(|p| (p.sequence, p.layer));
        let rank = store_rank(reuse.ranker(group, self.host_tier(), Reader::Observe), &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at);
        let mut evicted = self.host[group].evictable_filtered(rank, skip_protected);
        evicted.truncate(excess);
        evicted
    }

    /// Evict group `group`'s host `records` ([`Self::host_evictions`],
    /// nothing changed since), beside running steps or not: holes from now,
    /// nothing moved, each kept expert unmapped from `until(expert)` on
    /// where given, else from the first step not yet begun
    /// ([`HostRecords::evict`]). The ranking's pool shrinks too where the
    /// tier is the one store.
    pub fn evict_host(&mut self, group: usize, records: &[u32], until: impl Fn(Staged) -> Option<UnmapStep>) {
        let before = self.host[group].records();
        self.host[group].evict(records, until);
        self.resize_pool(group);
        if self.host[group].records() != before {
            self.resized(group, self.host_tier());
        }
    }

    /// The bank no longer holds `layer`'s `expert`, last read at `read`,
    /// gone by its exit ([`Self::exit`]): its host tier holds it alone where
    /// a record keeps its copy, ranked beside that read; where its exit
    /// writes it back, the tier holds it once the copy ends
    /// ([`Self::written_back`]); otherwise only the file holds it.
    fn left_bank(&mut self, layer: usize, expert: usize, read: Option<Step>) {
        self.tier(layer).evicted((layer, expert), read);
        self.resettle(layer, expert);
    }

    /// Hold every expert of every layer at its home record
    /// ([`Self::home`]): a bank imported whole, every record committed.
    pub fn hold_homes(&mut self) {
        let homes = (0..self.bank.layers()).map(|layer| self.home(layer)).collect::<Vec<_>>();
        self.bank.hold_homes(|layer| homes[layer]);
        for layer in 0..self.bank.layers() {
            for expert in 0..self.bank.experts(layer) {
                self.resettle(layer, expert);
            }
        }
    }

    /// Where the host places (the one store), a bank imported whole: every
    /// expert kept in its group's records at its home ([`Self::home`]), as
    /// its slot maps name them, ranked as unread.
    pub fn keep_homes(&mut self) {
        for layer in 0..self.bank.layers() {
            let home = self.home(layer);
            for expert in 0..self.bank.experts(layer) {
                let record = u32::try_from(home + expert).expect("bank records fit u32");
                self.tier(layer).keep(record, (layer, expert));
            }
        }
    }

    /// The record holding expert `expert` of `layer`.
    pub fn held(&self, layer: usize, expert: usize) -> Option<usize> {
        self.bank.held(layer, expert)
    }

    /// Whether bank record `record` of group `group` is lent to a prompt
    /// group.
    #[cfg(test)]
    pub fn lent(&self, group: usize, record: usize) -> bool {
        matches!(self.bank.records(group)[record], Record::Lent { .. })
    }

    /// The bank record step `step`'s pass reads `layer`'s `expert` in, as
    /// the device resolves its map ([`BankRecords::resolve`]): beside a host
    /// tier, a prompt group's hits.
    pub fn resolve(&self, layer: usize, expert: usize, step: Step) -> Option<BankRecord> {
        self.bank.resolve(layer, expert, step)
    }

    /// The count of changes to what any layer holds, in the bank or its
    /// host tier alone ([`Self::held_count`], [`Self::alone`]): equal
    /// counts, equal holdings.
    pub fn holdings(&self) -> u64 {
        self.bank.holdings() + self.host.iter().map(HostRecords::holdings).sum::<u64>()
    }

    /// The experts `layer` holds (`O(1)`).
    pub fn held_count(&self, layer: usize) -> usize {
        self.bank.held_count(layer)
    }

    /// The experts `layer` holds in tier 0 (`O(1)`): the host store on unified
    /// memory (`Placer::Bank`), the bank beside a host tier (`Placer::Tier`).
    pub fn tier0_held_count(&self, layer: usize) -> usize {
        match self.placer {
            crate::planning::Placer::Bank => self.alone(layer),
            crate::planning::Placer::Tier => self.bank.held_count(layer),
        }
    }

    /// Drain experts evicted from the bank or any host tier since the last
    /// drain (`None` when a bounded eviction log overflowed and the caller
    /// should fall back to a full scan).
    pub fn take_evicted(&mut self) -> Option<Vec<Staged>> {
        let mut overflow = false;
        let mut out = match self.bank.take_evicted() {
            Some(v) => v,
            None => {
                overflow = true;
                Vec::new()
            }
        };
        for host in &mut self.host {
            match host.take_evicted() {
                Some(v) => {
                    if !overflow {
                        out.extend(v);
                    }
                }
                None => overflow = true,
            }
        }
        if overflow { None } else { Some(out) }
    }

    /// Discard buffered eviction logs without allocating.
    pub fn clear_evicted(&mut self) {
        self.bank.clear_evicted();
        for host in &mut self.host {
            host.clear_evicted();
        }
    }

    /// Grant scratch group `scratch_group` its lease of group `lender`'s
    /// lent records: its host records' (the conveyor's, and on the one
    /// store the scratch's, [`HostRecords::lease`]), record by record, each
    /// kept one's expert unmapped from the group's first step on before
    /// any read lands in it, a record waiting while a copy reads it or a
    /// landing or grace holds it, so each call claims what it can and the
    /// transitions that free them grant the rest; and beside a host tier
    /// the bank's, the scratch's, at once ([`BankRecords::lease`]), each
    /// held one's expert leaving the bank. The pool shrinks by the host
    /// records claimed now ([`Self::resize_pool`]). Whether the group holds
    /// the records its scratch lies in ([`Self::leased`]).
    #[cfg(test)]
    pub fn lease(&mut self, lender: usize, scratch_group: ScratchGroup, may_evict: bool, copy: Option<&mut dyn FnMut(u32, u32) -> bool>) -> bool {
        self.lease_records(lender, scratch_group, None, may_evict, copy, |_, _| true)
    }

    /// Grant scratch group `scratch_group` its lease of `target_records` (or
    /// all `0..lent` when `None`) of group `lender`'s host records, optionally
    /// copying kept experts out of the lent zone via `copy`. Runs outside any
    /// transport registry lock so host-record memcpy never contends on it.
    /// Returns every expert unmapped without relocation during this lease step.
    pub fn lease_host_records(
        &mut self,
        lender: usize,
        scratch_group: ScratchGroup,
        target_records: Option<&[u32]>,
        may_evict: bool,
        copy: Option<&mut dyn FnMut(u32, u32) -> bool>,
    ) -> Vec<Staged> {
        let before = self.host[lender].claimed();
        let unmapped = if may_evict || !self.host[lender].leased_records(target_records) {
            let tier = self.host_tier();
            if copy.is_some() && self.host[lender].capacity() > 0 {
                let reuse = Reuse::of(&self.ranking);
                let at = self.host[lender].progress().map(|p| (p.sequence, p.layer));
                let rank = store_rank(reuse.ranker(lender, tier, Reader::Move), &self.prompt_reads, &self.prompt_layer_total, &self.token_reads, &self.last_visits, at);
                self.host[lender].lease_records(scratch_group, target_records, rank, may_evict, copy).1
            } else {
                self.host[lender].lease_records(scratch_group, target_records, |_, _| 0u64, may_evict, None).1
            }
        } else {
            Vec::new()
        };
        if self.host[lender].claimed() != before {
            self.resize_pool(lender);
        }
        unmapped
    }

    /// The `(group, lent_records)` range of the bank's lent scratch slice, if
    /// any, so callers can snapshot transport slot-reuse eligibility in
    /// `O(lent)` under a narrow registry guard before calling
    /// [`Self::lease_bank_records`].
    pub fn bank_lent_range(&self) -> Option<(usize, usize)> {
        self.bank.lent()
    }

    /// Grant scratch group `scratch_group` its lease of the bank's lent
    /// records using a pre-snapshotted `reusable[record]` mask (`O(1)` lookup
    /// per record, zero transport lock held during exit/unmap/eviction work).
    pub fn lease_bank_records(
        &mut self,
        lender: usize,
        scratch_group: ScratchGroup,
        reusable: &[bool],
    ) {
        let Some((lent_group, records)) = self.bank.lent() else {
            return;
        };
        assert_eq!(reusable.len(), records, "reusable mask length must match bank lent range");
        let bank_before = self.bank.capacity(lender);
        for (group, record) in self.bank.lent_queued() {
            debug_assert_eq!(group, lent_group);
            if reusable[record.index()] {
                self.unpromoted(group, record);
            }
        }
        // Each decided after the exits before it took their tier records.
        let exits = self
            .bank
            .lent_held()
            .into_iter()
            .filter(|&(group, record, _)| {
                debug_assert_eq!(group, lent_group);
                reusable[record]
            })
            .map(|(group, record, staged)| self.exit_now(group, record, staged))
            .collect();
        for (layer, expert) in self.bank.lease_with(scratch_group, exits, |group, record| {
            debug_assert_eq!(group, lent_group);
            reusable[record]
        }) {
            self.left_bank(layer, expert, None);
        }
        if self.bank.capacity(lender) != bank_before {
            self.resize_pool(lender);
        }
    }

    /// Grant scratch group `scratch_group` its lease of `target_records` (or
    /// all `0..lent` when `None`) of group `lender`, withholding any lent bank
    /// record where `can_reuse(group, record)` is `false` (e.g. still pinned by
    /// a joined demand consumer or quarantined in `ExpertTransport`).
    pub fn lease_records(
        &mut self,
        lender: usize,
        scratch_group: ScratchGroup,
        target_records: Option<&[u32]>,
        may_evict: bool,
        copy: Option<&mut dyn FnMut(u32, u32) -> bool>,
        mut can_reuse: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.lease_host_records(lender, scratch_group, target_records, may_evict, copy);
        if let Some((group, records)) = self.bank.lent() {
            let reusable: Vec<bool> = (0..records).map(|record| can_reuse(group, record)).collect();
            self.lease_bank_records(lender, scratch_group, &reusable);
        }
        self.leased_records(lender, target_records)
    }

    /// Whether bank record `record` of `group` lies in the prompt scratch
    /// lent slice `0..lent`.
    pub fn bank_lends(&self, group: usize, record: usize) -> bool {
        self.bank.lends(group, record)
    }

    /// Whether the prompt group holds the lent records of group `lender`
    /// its scratch lies in: on the one store its host records'
    /// ([`HostRecords::leased`]), beside a host tier the bank's
    /// ([`BankRecords::leased`]).
    pub fn leased(&self, lender: usize) -> bool {
        self.leased_records(lender, None)
    }

    /// Whether the prompt group holds `target_records` (or all `0..lent` when
    /// `None`) claimed for `lender`.
    pub fn leased_records(&self, lender: usize, target_records: Option<&[u32]>) -> bool {
        match self.placer {
            crate::planning::Placer::Bank => self.host[lender].leased_records(target_records),
            crate::planning::Placer::Tier => self.bank.leased(),
        }
    }

    /// The kept expert currently held in host record `record` of `group`, if any.
    pub fn host_kept_at(&self, group: usize, record: u32) -> Option<Staged> {
        self.host[group].kept_at(record)
    }

    /// Number of lent host records `[0, lent)` in group `group`.
    pub fn host_lent(&self, group: usize) -> u32 {
        self.host[group].lent()
    }

    /// First seed-addressable host record (`<= host_lent`) in group `group`:
    /// bounds the permanently lent core `[0, host_seeded_from)` when
    /// `[host_seeded_from, host_lent)` is a phase-aware bulk conveyor extension.
    pub fn host_seeded_from(&self, group: usize) -> u32 {
        self.host[group].seeded_from()
    }

    /// Whether the prompt group's lease holds conveyor record `record` of
    /// group `group`'s host records claimed.
    pub fn lent_claimed(&self, group: usize, HostRecord(record): HostRecord) -> bool {
        self.host(group).is_claimed(record)
    }

    /// The prompt group past (the device past it, and its conveyor quiet)
    /// returns its lease empty: every host record of group `lender` it
    /// claimed ([`HostRecords::return_lease`]), its pool back to the whole
    /// decode capacity, and every bank record lent to it free
    /// ([`BankRecords::unlend`]). Its pending reads
    /// ([`Self::read_pending`]) are forgotten: the ranking logs the group's
    /// reads once its steps end, which may come after this, so until then
    /// they rank as the ranking last logged them.
    pub fn end_prompt_group(&mut self, lender: usize) {
        self.host[lender].return_lease();
        self.bank.unlend();
        self.resize_pool(lender);
        if self.bank.lent().is_some() {
            self.stirred = true;
        }
        self.prompt_reads.clear();
        self.prompt_layer_total.fill((0, 0.0));
        for host in &mut self.host {
            host.release_idle_transient();
            host.unprepare();
        }
    }

    /// Member layers of `group` from `layer` onwards (including `layer`), at
    /// least 1: free records during a prompt pass are divided across these so
    /// an earlier layer's unretired seeds do not starve later layers of the
    /// same group before they run.
    fn remaining_layers(&self, group: usize, layer: usize) -> usize {
        self.homes[group].iter().filter(|&&(_, member)| member >= layer).count().max(1)
    }

    /// Seed `layer` at `point`, a point of scratch group `scratch_group`,
    /// with what the group routed there: `routed`, each expert with its
    /// count in the group's union and the step that last routed it. Every
    /// placer seeds so, by the device's seed copy out of the expert's
    /// scratch slot, which its rounds converted into whether it was read
    /// into a conveyor record or a slot, and by the one seed policy
    /// ([`seeding`], design §3.7): each routed expert the layer lacks whose
    /// scratch slot the group filled (`filled`), ranked by the prompt table
    /// with prior = its count share (`Reuse::rank_union`), takes free
    /// records first (divided across the group's remaining layers so an
    /// earlier layer's unretired seeds do not starve later layers), then the
    /// group's kept records of any layer, least ranked first, while it
    /// outranks them. Capacity is pooled across the group's layers. The
    /// layer's `pinned` experts (those its merge set's pass reads in place
    /// after the seeding) are never taken. Where the host places (the one
    /// store), into its host records past those it keeps ready for its
    /// `reserve` ([`Self::seed_store`]); else into the bank's records,
    /// taking no record whose expert lies inside the ranking's pool
    /// (`Reuse::in_top`, as a release's), placed as fills its seed copy and
    /// commit commit. The seeds with their records, and the experts evicted,
    /// (layer, expert).
    /// Whether [`Self::seed`] may evict `Record::Held` victims or must seed
    /// strictly into `Record::Free` slots.
    ///
    /// Under async `tier_copy_dma`, `Copies` issues `ScratchRing -> Bank` D2D
    /// seed copies on the transfer queue without a `Compute -> Transfer`
    /// barrier: evicting a `Record::Held` slot belonging to another layer in
    /// the same bank group would overwrite weights an in-flight `Compute` pass
    /// is still reading. `FreeOnly` eliminates that hazard by construction.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_with(
        &mut self,
        point: Point,
        scratch_group: ScratchGroup,
        layer: usize,
        routed: &[(usize, u32, Step)],
        pinned: &[usize],
        filled: impl Fn(usize) -> bool,
        mode: SeedMode,
        mut can_reuse: impl FnMut(usize, usize) -> bool,
    ) -> (Vec<(usize, BankRecord)>, Vec<(usize, usize)>) {
        if self.placer == crate::planning::Placer::Bank {
            return self.seed_store(point, scratch_group, layer, routed, pinned, filled, mode, can_reuse);
        }
        let group = self.bank.group(layer);
        let remaining = self.remaining_layers(group, layer);
        let taken = {
            let reuse = self.reuse_now();
            let ranks = reuse.rank_union(layer, routed);
            let mut reads = self.record_reads(&reuse, group);
            for &(expert, _, recency) in routed {
                if let Some(record) = self.bank.held(layer, expert) {
                    reads[record] = reads[record].max(recency);
                }
            }
            let absent = routed
                .iter()
                .zip(ranks)
                .filter(|(&(expert, _, _), _)| self.bank.held(layer, expert).is_none() && !self.bank.placing((layer, expert)) && filled(expert))
                .map(|(&(expert, _, _), rank)| Ranked { rank, layer, expert })
                .collect::<Vec<_>>();
            let pinned = pinned.iter().filter_map(|&expert| self.bank.held(layer, expert)).collect::<Vec<_>>();
            let contents = self.bank.records(group);
            let transport_reusable: Vec<bool> = (0..contents.len())
                .map(|record| can_reuse(group, record))
                .collect();
            // Protect `in_top` records that belong to the *current* request's
            // prefill (`!has_stale_decode_pool(owner)`) so multi-chunk prefills
            // never thrash VRAM-only experts from earlier chunks back to SSD;
            // allow evicting `in_top` records that are stale from a previous
            // request's decode (`has_stale_decode_pool(owner)`).
            let pooled = contents
                .iter()
                .map(|content| {
                    matches!(
                        *content,
                        Record::Held((owner, expert)) if !reuse.has_stale_decode_pool(owner) && reuse.in_top(owner, expert)
                    )
                })
                .collect::<Vec<_>>();
            let backs = self.kept_by_exit(&reuse, group);
            // A stale same-layer expert from a previous request (`has_stale_decode_pool`)
            // that is not in `pinned` was never routed once in the current prompt:
            // allow replacing it directly during prefill seeding without requiring
            // a D2H write-back so `request 2+` starts decode with warm VRAM.
            let stale_unrouted_same_layer = |record: usize| {
                matches!(
                    contents[record],
                    Record::Held((owner, _)) if owner == layer && reuse.has_stale_decode_pool(owner)
                ) && !pinned.contains(&record)
            };
            let kept = |record: usize| {
                !transport_reusable[record]
                    || pinned.contains(&record)
                    || pooled[record]
                    || (backs[record] && !stale_unrouted_same_layer(record))
                    || matches!(contents[record], Record::Held((layer, _)) if self.is_layer_whole_published(layer))
            };
            let free_limit = self.bank.free(group).filter(|&record| !kept(record)).count().div_ceil(remaining);
            let mut order = self
                .bank
                .free(group)
                .filter(|&record| !kept(record))
                .take(absent.len().min(free_limit))
                .map(|record| (None, bank_record(record)))
                .collect::<Vec<_>>();
            if mode == SeedMode::AllowEvict && order.len() < absent.len() {
                let routed_total: f64 = routed.iter().map(|&(_, count, _)| f64::from(count)).sum();
                let rank = seed_rank(
                    &reuse,
                    reuse.ranker(group, Tier::COMPUTE, Reader::Move),
                    &self.prompt_reads,
                    layer,
                    routed,
                    routed_total,
                    scratch_group.first(),
                );
                let mut held = self
                    .bank
                    .records(group)
                    .iter()
                    .enumerate()
                    .filter_map(|(record, content)| match *content {
                        Record::Held((owner, expert)) if !kept(record) => {
                            let step = (reads[record] != 0).then_some(reads[record]);
                            Some((Some(Ranked { rank: rank((owner, expert), step), layer: owner, expert }), bank_record(record)))
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                // Cap per-layer evictions across `remaining` layers just like
                // `free_limit` so early layers' unretired `Record::Placing`
                // seeds never starve later layers during a full-bank prefill.
                let evict_limit = held.len().div_ceil(remaining);
                let short = (absent.len() - order.len()).min(evict_limit);
                if short < held.len() {
                    held.select_nth_unstable(short);
                    held.truncate(short);
                }
                held.sort_unstable();
                order.extend(held);
            }
            let (seeded, records): (Vec<_>, Vec<_>) = seeding(absent, order, |held, seed| {
                (held.rank.expected(), held.rank.last().is_some()) < (seed.rank.expected(), seed.rank.last().is_some())
            })
            .into_iter()
            .map(|(seed, record)| (seed.expert, record))
            .unzip();
            let leaving = records
                .into_iter()
                .map(|(held, record)| {
                    let leaving = held.map(|held| {
                        let staged = (held.layer, held.expert);
                        if stale_unrouted_same_layer(record.index()) {
                            (held, Leaving { staged, back: None })
                        } else {
                            (held, self.exits(&reuse, group).leaving(staged))
                        }
                    });
                    (leaving, record)
                })
                .collect();
            (seeded, leaving)
        };
        let (seeded, records) = taken;
        let placed = self.place_into(point, scratch_group, layer, &seeded, records);
        let evicted = placed.evicted.iter().map(|&(layer, expert, _)| (layer, expert)).collect();
        (seeded.into_iter().zip(placed.records).collect(), evicted)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn seed(
        &mut self,
        point: Point,
        scratch_group: ScratchGroup,
        layer: usize,
        routed: &[(usize, u32, Step)],
        pinned: &[usize],
        filled: impl Fn(usize) -> bool,
    ) -> (Vec<(usize, BankRecord)>, Vec<(usize, usize)>) {
        self.seed_with(point, scratch_group, layer, routed, pinned, filled, SeedMode::AllowEvict, |_, _| true)
    }

    /// [`Self::seed_with`] where the host places, into the one store: seeds rank
    /// by the prompt table (`Reuse::rank_union`), and the store's taking
    /// order ([`HostRecords::seed_order`]) offers free records first (divided
    /// across the group's remaining layers), then kept records of any layer
    /// in the group (unless `mode == SeedMode::FreeOnly`). Records rejected by
    /// `can_reuse(group, record)` are never taken.
    #[allow(clippy::too_many_arguments)]
    fn seed_store(
        &mut self,
        point: Point,
        scratch_group: ScratchGroup,
        layer: usize,
        routed: &[(usize, u32, Step)],
        pinned: &[usize],
        filled: impl Fn(usize) -> bool,
        mode: SeedMode,
        mut can_reuse: impl FnMut(usize, usize) -> bool,
    ) -> (Vec<(usize, BankRecord)>, Vec<(usize, usize)>) {
        assert_eq!(point.group, scratch_group.first(), "a seed at {point:?} of the scratch group from step {}", scratch_group.first());
        let group = self.bank.group(layer);
        let remaining = self.remaining_layers(group, layer);
        let taken = {
            let reuse = self.reuse_now();
            let ranks = reuse.rank_union(layer, routed);
            let routed_total: f64 = routed.iter().map(|&(_, count, _)| f64::from(count)).sum();
            let rank = seed_rank(
                &reuse,
                reuse.ranker(group, Tier::COMPUTE, Reader::Move),
                &self.prompt_reads,
                layer,
                routed,
                routed_total,
                scratch_group.first(),
            );
            let host = &self.host[group];
            let absent = routed
                .iter()
                .zip(ranks)
                .filter(|(&(expert, _, _), _)| host.located((layer, expert)) == Located::Lacked && filled(expert))
                .map(|(&(expert, _, _), rank)| (Kept::Alone, rank, (layer, expert)))
                .collect::<Vec<_>>();
            let pinned = |(of, expert): Staged| of == layer && pinned.contains(&expert);
            let mut order = host.seed_order(rank, pinned);
            order.retain(|&(ref held, record)| {
                can_reuse(group, record as usize) && (mode == SeedMode::AllowEvict || held.is_none())
            });
            let free = order.iter().take_while(|(held, _)| held.is_none()).count();
            let free_limit = free.div_ceil(remaining);
            if free_limit < free {
                order.drain(free_limit..free);
            }
            seeding(absent, order, |(held_kept, held_rank, _), (seed_kept, seed_rank, _)| {
                (held_kept, held_rank.expected(), held_rank.last().is_some()) < (seed_kept, seed_rank.expected(), seed_rank.last().is_some())
            })
        };
        let mut seeds = Vec::with_capacity(taken.len());
        let mut evicted = Vec::new();
        for ((.., staged), (_, record)) in taken {
            evicted.extend(self.host[group].seed(staged, record, scratch_group));
            self.seeding.push((group, record, staged, point));
            seeds.push((staged.1, BankRecord(record)));
        }
        (seeds, evicted)
    }

    /// A prompt group in flight routes `layer`'s `expert` at step `read`,
    /// which the ranking logs when the group ends.
    pub fn read_pending(&mut self, layer: usize, expert: usize, read: Step) {
        self.read_pending_count(layer, expert, read, 1);
    }

    /// Decay previously accumulated prompt-end recency weights at `layer` by
    /// `decay` (`2^{-chunk_tokens / 128}`) before recording a subsequent chunk
    /// of the same prompt group, keeping `prompt_layer_total[layer].0`
    /// (unweighted total choices) intact for Bayesian sample sizing.
    pub fn decay_prompt_layer(&mut self, layer: usize, decay: f64) {
        if !(decay.is_finite() && (0.0..1.0).contains(&decay)) {
            return;
        }
        if let Some((_, weight)) = self.prompt_layer_total.get_mut(layer) {
            *weight *= decay;
        }
        for (&(l, _), pending) in &mut self.prompt_reads {
            if l == layer {
                pending.weight *= decay;
            }
        }
        self.tier(layer).unprepare();
    }

    /// A prompt group in flight routes `layer`'s `expert` `count` times at
    /// step `read`, which the ranking logs when the group ends: until then
    /// every host-tier ranking uses the `pe128`-decayed per-layer prompt
    /// routing distribution (`Ranker::prompt_expected`).
    pub fn read_pending_count(&mut self, layer: usize, expert: usize, read: Step, count: u32) {
        if count == 0 {
            return;
        }
        let pending = self
            .prompt_reads
            .entry((layer, expert))
            .or_insert(PromptRead { step: read, weight: 0.0 });
        pending.step = pending.step.max(read);
        pending.weight += f64::from(count);
        let (raw, weight) = &mut self.prompt_layer_total[layer];
        *raw = raw.saturating_add(u64::from(count));
        *weight += f64::from(count);
        self.tier(layer).unprepare();
    }

    /// The device is at `progress`: every seed placed before it whose step
    /// and group have ended (`ending`, of its point) is retired, each placed
    /// by a step that ended whole holding its expert where the device
    /// committed it (`commit(group, record)` holds the step's low word),
    /// banking any copy its host tier keeps; any other leaves its record
    /// free: a tainted one's (a wait of its step or an earlier step of its
    /// group ended on its still pulse, so its seed copy may have read a
    /// slot whose round was never answered) whatever the device committed.
    /// A seed of a group still running stays pending, though the device is
    /// past its layer: its taint is known only once it ends. Every tier
    /// record graced for steps the device is past at the record's layer
    /// is ready. The seeds committed, (layer, expert, record), which the
    /// host maps.
    pub fn retire(&mut self, progress: Point, commit: impl Fn(usize, BankRecord) -> i32, ending: impl Fn(Point) -> Ending, steps: &Steps) {
        // Only the records' change and its mapping under the steps' lock;
        // what the tier and the ranking learn of it after.
        let retired = match self.placer {
            crate::planning::Placer::Bank => self.retire_seeds(progress, commit, ending, steps),
            crate::planning::Placer::Tier => self.bank.retire_fills(progress, commit, ending, steps),
        };
        for (group, (layer, expert), committed) in retired {
            if self.placer == crate::planning::Placer::Tier {
                if committed {
                    if self.bank.held(layer, expert).is_some() {
                        self.host[group].banked((layer, expert));
                    }
                } else {
                    self.host[group].evicted((layer, expert), None);
                }
            }
            self.resettle(layer, expert);
        }
        self.retire_graces(progress, steps);
    }

    /// [`Self::retire`]'s seeds where the host places, into the one store
    /// ([`Self::seed_store`]): each retired from its host record
    /// ([`HostRecords::seeded`]), ranked beside its step. Each retired,
    /// (group, expert, whether the store keeps it).
    fn retire_seeds(&mut self, progress: Point, commit: impl Fn(usize, BankRecord) -> i32, ending: impl Fn(Point) -> Ending, steps: &Steps) -> Vec<(usize, Staged, bool)> {
        let mut retiring = Settling::new(progress, ending).retire(&mut self.seeding, |&(.., point)| point, |&(group, record, ..)| commit(group, BankRecord(record)));
        if !retiring.is_empty() {
            let host = &mut self.host;
            steps.unbegun(|at| {
                for ((group, record, staged, point), committed) in &mut retiring {
                    *committed = host[*group].seeded(*record, *staged, point.sequence, *committed, at);
                }
            });
        }
        retiring.into_iter().map(|((group, _, staged, _), kept)| (group, staged, kept)).collect()
    }

    /// The first group a pending seed was placed in: the taints of its steps
    /// and every later one are still to be read ([`Self::retire`]).
    pub fn pending_from(&self) -> Option<Step> {
        let store = self.seeding.iter().map(|&(.., point)| point.group).min();
        store.into_iter().chain(self.bank.pending_from()).min()
    }

    /// The device is parked at `park`, a decode request (its landing launch),
    /// so every resolution before it in the device's order is done: every
    /// graced record ready but those the parked step resolved there
    /// (`read`, (group, record), `decode::parked_reads`) and those a step
    /// of a group the parked one was cut in before may still resolve, each
    /// one a stamped map may still name first restamped
    /// ([`HostRecords::release`]).
    pub fn release(&mut self, park: &Park, read: &[(usize, u32)]) {
        for (group, records) in self.host.iter_mut().enumerate() {
            records.release(park, |record| read.contains(&(group, record)));
        }
    }

    /// The device is at `progress`: every host tier record graced for
    /// steps each past the record's layer there, or ended, is ready
    /// ([`HostRecords::retire`]).
    pub fn retire_graces(&mut self, progress: Point, steps: &Steps) -> bool {
        self.host
            .iter_mut()
            .fold(false, |freed, records| freed | records.retire(progress, steps))
    }

    /// Place `absent` experts of `layer` at `point`, a point of scratch group
    /// `scratch_group`, keeping the records of its `held` experts, in the eviction
    /// order of [`Self::least`], each held record ranked beside
    /// `read(record)`: a prompt group's seeds, which its seed commit
    /// commits (and the miss replay's model of a bank whose every miss is
    /// placed). The tier learns each evicted expert ([`Self::left_bank`]).
    /// `None` when the group has fewer such records than `absent` (beside
    /// those promotions take).
    pub fn place(
        &mut self,
        point: Point,
        scratch_group: ScratchGroup,
        layer: usize,
        held: &[usize],
        absent: &[usize],
        read: impl Fn(usize) -> Step,
    ) -> Option<Placed> {
        let candidates = {
            let reuse = self.reuse_now();
            let candidates = self.least(&reuse, layer, held, absent.len(), &read);
            self.leaving_of(&reuse, layer, candidates)
        };
        (candidates.len() == absent.len()).then(|| self.place_into(point, scratch_group, layer, absent, candidates))
    }

    /// Place `absent` experts of `layer` at `point`, keeping the records of
    /// its `held` experts, evicting free records first and then held records
    /// ordered by `key(record)` alone (least first, never reading `Reuse` or
    /// the clock): used by offline replay's `Recency::NextRead` bound.
    #[cfg(any(test, feature = "expert-routing"))]
    pub(super) fn place_by<K: Ord + Copy>(
        &mut self,
        point: Point,
        scratch_group: ScratchGroup,
        layer: usize,
        held: &[usize],
        absent: &[usize],
        key: impl Fn(usize) -> K,
    ) -> Option<Placed> {
        let group = self.bank.group(layer);
        let kept: Vec<usize> = held.iter().filter_map(|&expert| self.bank.held(layer, expert)).collect();
        let count = absent.len();
        let mut chosen: Vec<(Option<(usize, usize)>, usize)> = self
            .bank
            .free(group)
            .filter(|record| !kept.contains(record))
            .take(count)
            .map(|record| (None, record))
            .collect();
        let short = count - chosen.len();
        if short > 0 {
            let mut order: Vec<((K, usize, usize), usize)> = self
                .bank
                .records(group)
                .iter()
                .enumerate()
                .filter_map(|(record, content)| match *content {
                    Record::Held((owner, expert)) if !kept.contains(&record) => Some(((key(record), owner, expert), record)),
                    _ => None,
                })
                .collect();
            if short < order.len() {
                order.select_nth_unstable(short);
                order.truncate(short);
            }
            order.sort_unstable();
            chosen.extend(order.into_iter().map(|((_, owner, expert), record)| (Some((owner, expert)), record)));
        }
        if chosen.len() < count {
            return None;
        }
        let mut evicted = Vec::new();
        let mut records = Vec::with_capacity(count);
        for (&expert, (victim, record)) in absent.iter().zip(chosen) {
            let record = bank_record(record);
            let exit = victim.map(|staged| Exit { staged, back: None });
            let got = self.bank.fill(point, scratch_group, (layer, expert), record, exit);
            assert_eq!(got, victim, "a placement evicts what its record holds");
            self.record_eviction(&mut evicted, victim.map(|staged| (staged, None)));
            self.resettle(layer, expert);
            records.push(record);
        }
        Some(Placed { records, evicted })
    }

    /// Place `absent` experts of `layer` at `point`, a point of scratch group
    /// `scratch_group`, into `candidates`, one each, as [`Self::least`] ranks them:
    /// each held one's expert evicted.
    fn place_into(&mut self, point: Point, scratch_group: ScratchGroup, layer: usize, absent: &[usize], candidates: Vec<(Option<(Ranked, Leaving)>, BankRecord)>) -> Placed {
        let mut evicted = Vec::new();
        let mut records = Vec::with_capacity(absent.len());
        let group = self.bank.group(layer);
        for (&expert, (held, record)) in absent.iter().zip(candidates) {
            // A seed overwrites its victim's bytes: no record whose victim's
            // write-back pays is a candidate ([`Self::kept_by_exit`]), so
            // its exit writes nothing back.
            let exit = held.map(|(_, leaving)| self.exit(group, record.index(), leaving));
            let held = held.map(|(held, _)| held);
            let victim = self.bank.fill(point, scratch_group, (layer, expert), record, exit);
            assert_eq!(victim, held.map(|held| (held.layer, held.expert)), "a seed evicts what its record holds");
            if self.placer == crate::planning::Placer::Tier {
                self.host[group].banked((layer, expert));
            }
            self.record_eviction(&mut evicted, held.map(|Ranked { rank, layer, expert }| ((layer, expert), rank.last())));
            self.resettle(layer, expert);
            records.push(record);
        }
        Placed { records, evicted }
    }

    /// Record an expert a placement evicted from the bank (if any), with its
    /// last logged read step (`0` in `evicted` where unlogged), and notify the
    /// host tier ([`Self::left_bank`]).
    fn record_eviction(&mut self, evicted: &mut Vec<(usize, usize, Step)>, victim: Option<(Staged, Option<Step>)>) {
        if let Some(((owner, expert), read)) = victim {
            evicted.push((owner, expert, read.unwrap_or(0)));
            self.left_bank(owner, expert, read);
        }
    }

    /// The `count` records of `layer`'s group a placement takes first (fewer
    /// when the group has fewer), keeping those of its `kept` experts, each
    /// with its eviction rank, least first: free records first (`None`), in
    /// record order (they hold nothing, so which one a fill takes decides
    /// nothing later), then held ones by their expert's rank beside
    /// `read(record)`, the step that last read it ([`Ranked`]), all by
    /// `reuse`. The order is a function of
    /// what the records hold and when they were read, never of where they
    /// lie. None the conveyor claimed ([`Self::claim`]). The held records
    /// are ranked only when the free ones fall short.
    fn least(
        &self,
        reuse: &Reuse,
        layer: usize,
        kept: &[usize],
        count: usize,
        read: impl Fn(usize) -> Step,
    ) -> Vec<(Option<Ranked>, BankRecord)> {
        // A kept expert's record holds it, so no free record is kept.
        let kept = kept
            .iter()
            .filter_map(|&expert| self.bank.held(layer, expert))
            .collect::<Vec<_>>();
        let group = self.bank.group(layer);
        let backs = self.kept_by_exit(reuse, group);
        self.least_of(reuse, group, count, read, |record| kept.contains(&record) || backs[record])
    }

    /// Which of group `group`'s records hold an expert whose exit writes it
    /// back ([`Exits::leaving`]): what a seed never takes, as it overwrites
    /// the record's bytes at once. Such an expert leaves by a release
    /// instead, which keeps them until its write-back ends.
    fn kept_by_exit(&self, reuse: &Reuse, group: usize) -> Vec<bool> {
        let exits = self.exits(reuse, group);
        self.bank.records(group).iter().map(|content| matches!(*content, Record::Held(staged) if exits.leaving(staged).backs())).collect()
    }

    /// Each of `layer`'s group's `candidates` with its held expert's exit,
    /// decided by `reuse`, the ranking that chose them.
    fn leaving_of(&self, reuse: &Reuse, layer: usize, candidates: Vec<(Option<Ranked>, BankRecord)>) -> Vec<(Option<(Ranked, Leaving)>, BankRecord)> {
        let exits = self.exits(reuse, self.bank.group(layer));
        candidates.into_iter().map(|(held, record)| (held.map(|held| (held, exits.leaving((held.layer, held.expert)))), record)).collect()
    }

    /// The one ranking of group `group`'s records, least first, that every
    /// choice of a record to take ranks by (a placement's, [`Self::least`],
    /// and a promotion's, [`Self::promotions`]): its `count` first (fewer
    /// when the group has fewer), free records first (`None`) in record
    /// order, then held ones by [`Ranked`] (their expert's rank by `reuse`
    /// beside `read(record)`); none
    /// claimed, filling or promoting, and none `excluded` names. The held
    /// records are ranked only when the free ones fall short.
    fn least_of(
        &self,
        reuse: &Reuse,
        group: usize,
        count: usize,
        read: impl Fn(usize) -> Step,
        excluded: impl Fn(usize) -> bool,
    ) -> Vec<(Option<Ranked>, BankRecord)> {
        let typed = |least: Vec<(Option<Ranked>, usize)>| least.into_iter().map(|(rank, record)| (rank, BankRecord(u32::try_from(record).expect("bank records fit u32")))).collect();
        let mut least = self.bank.free(group).filter(|&record| !excluded(record)).take(count).map(|record| (None, record)).collect::<Vec<_>>();
        let short = count - least.len();
        if short == 0 {
            return typed(least);
        }
        let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Move);
        let mut held = self
            .bank
            .records(group)
            .iter()
            .enumerate()
            .filter_map(|(record, content)| match *content {
                Record::Held((layer, expert)) if !excluded(record) => {
                    let step = match read(record) {
                        0 => None,
                        step => Some(step),
                    };
                    Some((Some(self.ranked(ranker, layer, expert, step)), record))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if short < held.len() {
            held.select_nth_unstable(short);
            held.truncate(short);
        }
        held.sort_unstable();
        least.extend(held);
        typed(least)
    }

    /// Each group's records the bank holds storage for: every one but the
    /// holes.
    pub fn records(&self) -> Vec<usize> {
        self.bank.counts()
    }

    /// The records group `group` evicts to hold `target` records
    /// ([`BankRecords::evictable`]), changing nothing yet: its free ones
    /// first, then those releasing, then the held ones least ranked first
    /// ([`Ranked`]) beside `last_read(layer, expert)` (the step that last
    /// read it, none before any: least recent), so it keeps its most reused
    /// experts where their bytes are. None where it holds no more than
    /// `target`, and fewer than it lacks where too few are evictable.
    pub fn evictions(&self, group: usize, target: usize, last_read: impl Fn(usize, usize) -> Option<Step>) -> Vec<usize> {
        self.evictions_filtered(group, target, last_read, false)
    }

    pub fn evictions_filtered(
        &self,
        group: usize,
        target: usize,
        last_read: impl Fn(usize, usize) -> Option<Step>,
        skip_protected: bool,
    ) -> Vec<usize> {
        self.evictions_filtered_with(group, target, last_read, skip_protected, |_| true)
    }

    /// [`Self::evictions_filtered`], additionally excluding any slot where
    /// `can_reuse(record)` is `false` (e.g. pinned by an active `ConsumerLease`
    /// or in-flight/quarantined transfer in `ExpertTransport`).
    pub fn evictions_filtered_with(
        &self,
        group: usize,
        target: usize,
        last_read: impl Fn(usize, usize) -> Option<Step>,
        skip_protected: bool,
        mut can_reuse: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        let excess = self.bank.counts()[group].saturating_sub(target);
        let (mut idle, mut held) = (Vec::new(), Vec::new());
        for (record, content) in self.bank.evictable(group) {
            if !can_reuse(record) {
                continue;
            }
            match content {
                Record::Pending { .. } | Record::Free => idle.push((0, record)),
                Record::Releasing { .. } => idle.push((1, record)),
                Record::Held((layer, expert)) => {
                    if !(skip_protected && self.is_layer_whole_published(layer)) {
                        held.push((layer, expert, last_read(layer, expert), record));
                    }
                }
                _ => unreachable!("an evictable record is pending, free, releasing or held"),
            }
        }
        idle.sort_unstable();
        let mut evicted = idle.into_iter().map(|(_, record)| record).take(excess).collect::<Vec<_>>();
        if evicted.len() < excess {
            // Ranked by one hold of the ranking, after `last_read` (which
            // may hold it) has answered.
            let mut held = {
                let reuse = self.reuse_now();
                let ranker = reuse.ranker(group, Tier::COMPUTE, Reader::Observe);
                held.into_iter().map(|(layer, expert, read, record)| (self.ranked(ranker, layer, expert, read), record)).collect::<Vec<_>>()
            };
            held.sort_unstable();
            evicted.extend(held.into_iter().map(|(_, record)| record).take(excess - evicted.len()));
        }
        evicted
    }

    /// Evict each group's `records` (`records[group]`, [`Self::evictions`],
    /// nothing changed since), under the steps' lock (`at`): holes from
    /// now, nothing moved, each held expert leaving by its exit
    /// ([`Exits::leaving`] at the first step not yet begun), unmapped from
    /// `until(expert)` on ([`BankRecords::evict`]), and the host tier
    /// learning each, ranked by `last_read`. A shrink takes the storage of
    /// what it evicts, so no exit of one may write back: where any held
    /// expert's would, the shrink evicts nothing and waits a boundary,
    /// each such expert released into its write-back now
    /// ([`BankRecords::release`]), whose record it then evicts first,
    /// idle. While any write-back of a group it evicts is in flight, it
    /// waits on it, releasing nothing more. Whether it evicted.
    pub fn evict(&mut self, records: &[Vec<usize>], last_read: impl Fn(usize, usize) -> Option<Step>, until: impl Fn(Staged) -> UnmapStep, at: &Unbegun) -> bool {
        let backing = self.bank.backs_queued().into_iter().map(|(group, ..)| group).chain(self.bank.backing().into_iter().map(|(group, ..)| group)).collect::<BTreeSet<_>>();
        if records.iter().enumerate().any(|(group, records)| !records.is_empty() && backing.contains(&group)) {
            return false;
        }
        // Each decided after the exits before it took their tier records.
        let mut exits = records
            .iter()
            .enumerate()
            .map(|(group, records)| {
                records
                    .iter()
                    .map(|&record| match self.bank.records(group)[record] {
                        Record::Held(staged) => Some(self.exit_now(group, record, staged)),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let backs = exits.iter().flatten().flatten().any(|exit| exit.back().is_some());
        if backs {
            for (group, (exits, records)) in exits.iter_mut().zip(records).enumerate() {
                for (exit, &record) in exits.iter_mut().zip(records) {
                    if exit.as_ref().is_some_and(|exit| exit.back().is_some()) {
                        let (layer, expert) = self.bank.release(group, bank_record(record), at.into(), exit.take().expect("an exit that writes back"));
                        self.left_bank(layer, expert, None);
                    }
                }
            }
            return false;
        }
        for (group, (exits, records)) in exits.into_iter().zip(records).enumerate() {
            let before = self.bank.counts()[group];
            for (layer, expert) in self.bank.evict(group, records, &until, exits) {
                self.left_bank(layer, expert, last_read(layer, expert));
            }
            self.resize_pool(group);
            if self.bank.counts()[group] != before {
                self.resized(group, Tier::COMPUTE);
            }
        }
        true
    }

    /// Set the first seed-addressable record for `group` (`<= host_lent`),
    /// matching `ExpertBankPlan::seeded_from` on widened unified-memory banks.
    pub fn set_host_seeded_from(&mut self, group: usize, seeded_from: u32) {
        self.host[group].set_seeded_from(seeded_from);
    }

    /// Release drained bulk-extension records in `[seeded_from, lent)` back to
    /// `Host::Ready` before `seed_with` runs.
    pub fn release_extension_records(&mut self, lender: usize, records: &[u32]) {
        self.host[lender].release_claimed_records(records);
    }

    /// Reclaim unused `Host::Ready` bulk-extension records after `seed_with`,
    /// leaving seeded (`Host::Seeding` / `Host::Kept`) records protected.
    pub fn reclaim_ready_extension(&mut self, lender: usize) {
        self.host[lender].reclaim_ready_extension();
    }

    /// The first record of group `group` a seed may take: what a seed list
    /// names its records from, past the permanently lent ones (the scratch and
    /// baseline conveyor, [`HostRecords::seeded_from`]) where the host places,
    /// else [`BankRecords::seeded_from`].
    pub fn seeded_from(&self, group: usize) -> usize {
        match self.placer {
            crate::planning::Placer::Bank => self.host[group].seeded_from() as usize,
            crate::planning::Placer::Tier => self.bank.seeded_from(group),
        }
    }

    /// Back group `group`'s `records`, holes or past every record: free from
    /// now when `ready_at == 0`, else `Record::Pending { ready_at }` until
    /// `drain_pending(frontier)` observes `frontier >= ready_at`.
    pub fn grow(&mut self, group: usize, records: Vec<usize>, ready_at: Step) {
        let before = self.bank.counts()[group];
        self.bank.grow(group, records, ready_at);
        self.resize_pool(group);
        if self.bank.counts()[group] != before {
            self.resized(group, Tier::COMPUTE);
        }
    }

    /// Release any bank or host records whose device-ordered slab table repoint
    /// is ahead of every remaining running step (`ready_at <= frontier`).
    pub fn drain_pending(&mut self, frontier: Step) -> bool {
        let mut drained = self.bank.drain_pending(frontier);
        for host in &mut self.host {
            drained |= host.drain_pending(frontier);
        }
        drained
    }
}

#[cfg(test)]
mod tests;
