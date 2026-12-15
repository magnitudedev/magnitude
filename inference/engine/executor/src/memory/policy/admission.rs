//! Pure ML admission eligibility, protection, victim ranking, preemption
//! ordering, relief planning, and [`ReliefOffer`] construction over borrowed
//! [`seismic::memory::ledger::StoreSnapshot`] / [`StoreEstimate`] values.
//!
//! Zero ledger locks live here: every decision operates purely on immutable
//! snapshots captured outside store mutexes.

use std::collections::{BTreeMap, BTreeSet};

use seismic::memory::ledger::{
    EntryClass, EntryId, GuaranteeId, OwnerId, ReclaimClass, ReliefOffer, StoreEstimate,
    StoreSnapshot, Value,
};
use seismic::StoreIdentity;

use crate::operation::RequestId;

use super::vocabulary::{CacheKind, CommittedKind, PoolClass};

/// Coarse holding classification used by [`free_for`] to determine how much
/// free room a holding may take before cache yields to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldingKind {
    Committed(CommittedKind),
    Cache(CacheKind),
    Pool(PoolClass),
}

/// What a relief frees room for, deciding how much a preempted request frees
/// ([`preemptible_by_value`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frees {
    /// A request's state, which draws on the load's request slot first.
    RequestState,
    /// Anything else: room beside the slot.
    Room,
}

/// What a relief may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relief<'a> {
    /// Cache only, in rank order: a pressure event's.
    CacheOnly,
    /// Cache only, excluding kinds required by the operation being relieved
    /// (for example `CacheKind::Drafter`, and `CacheKind::Vision` for an image
    /// request, when opening a request that keeps those components).
    CacheExcluding(&'a [CacheKind]),
    /// Cache, then the reservations of those requests its holder can evict now
    /// (lowest value first, never the earliest admitted).
    CacheAndRequests(&'a BTreeSet<RequestId>),
    /// Like [`Self::CacheAndRequests`], while skipping cache kinds required by
    /// the operation being relieved (e.g. a mandatory 1-place `GraphSlots`
    /// arena or an active `Drafter`).
    CacheAndRequestsExcluding {
        requests: &'a BTreeSet<RequestId>,
        excluded: &'a [CacheKind],
    },
}

impl<'a> Relief<'a> {
    /// Cache kinds excluded from reclamation by this relief policy.
    pub const fn excluded_kinds(&self) -> &'a [CacheKind] {
        match self {
            Self::CacheExcluding(kinds) | Self::CacheAndRequestsExcluding { excluded: kinds, .. } => {
                kinds
            }
            Self::CacheOnly | Self::CacheAndRequests(_) => &[],
        }
    }

    /// Excluded cache kinds mapped to generic [`ReclaimClass`]es for
    /// `seismic::memory::ledger::AdmitIntent::exclude_classes` /
    /// `ReliefTransaction::plan`.
    pub fn excluded_reclaim_classes(&self) -> BTreeSet<ReclaimClass> {
        self.excluded_kinds()
            .iter()
            .map(|kind| kind.reclaim_class())
            .collect()
    }

    /// Requests eligible for preemption under this relief policy, if any.
    pub const fn evictable_requests(&self) -> Option<&'a BTreeSet<RequestId>> {
        match self {
            Self::CacheAndRequests(requests)
            | Self::CacheAndRequestsExcluding { requests, .. } => Some(requests),
            Self::CacheOnly | Self::CacheExcluding(_) => None,
        }
    }
}

/// Free room at `estimate` that `holding` may take for `bytes` before cache
/// yields to it:
/// - `0` when `bytes == 0`;
/// - optional elastic caches (`Prefix`, `Bank`, `Table`) on immediate-supply
///   stores (wired Metal / unwired UMA) draw only from
///   `estimate.elastic_immediate_free()`;
/// - a pool's own block slack (`HoldingKind::Pool(_)`) takes all of `free`;
/// - every other holding leaves `estimate.guarantee()` (others' rise) intact
///   until cache has yielded.
pub fn free_for(estimate: &StoreEstimate, holding: HoldingKind, bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    let free = match holding {
        HoldingKind::Cache(CacheKind::Prefix | CacheKind::Bank | CacheKind::Table)
            if estimate.is_elastic_immediate_store() =>
        {
            estimate.elastic_immediate_free()
        }
        _ => estimate.free(),
    };
    match holding {
        HoldingKind::Pool(_) => free,
        _ => free.saturating_sub(estimate.guarantee()),
    }
}

/// One eligible cache or pool victim ranked by `(Value, CacheKind, EntryId)`:
/// lowest per-byte value first; of equal value, [`CacheKind`] declaration order
/// (`Spare < GraphSlots < Table < Bank < Prefix < Drafter < Vision`); then
/// oldest `EntryId` first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankedVictim {
    pub value: Value,
    pub kind: CacheKind,
    pub entry_id: EntryId,
    pub owner: OwnerId,
    pub bytes: u64,
    pub has_backed_reclaimer: bool,
}

/// Collect and rank all eligible cache/pool victims from a borrowed
/// [`StoreSnapshot`] in exact `(Value, CacheKind, EntryId)` eviction order,
/// strictly scoped to `caller`'s own entries plus any peer entries explicitly
/// authorized by `offers` (snapshot visibility != authorization), honoring
/// `allow`'s excluded kinds and skipping `exhausted` entries.
pub fn rank_cache_victims(
    snapshot: &StoreSnapshot,
    caller: OwnerId,
    allow: Relief<'_>,
    offers: &[ReliefOffer],
    exhausted: &BTreeSet<EntryId>,
) -> Vec<RankedVictim> {
    let excluded = allow.excluded_kinds();
    let mut victims: Vec<RankedVictim> = snapshot
        .entries
        .iter()
        .filter(|entry| entry.bytes > 0 && !exhausted.contains(&entry.id))
        .filter_map(|entry| {
            let (kind, owner, rc) = match entry.class {
                EntryClass::Cache(tag, rc) => {
                    let kind = CacheKind::from_reclaim_class(rc)?;
                    (kind, tag.owner, rc)
                }
                EntryClass::Pool(pool_id) => {
                    (CacheKind::Spare, pool_id.owner, ReclaimClass::SPARE)
                }
                EntryClass::Committed(_) => return None,
            };
            if owner != caller
                && !offers
                    .iter()
                    .any(|offer| offer.owner == owner && offer.allows_cache_class(rc))
            {
                return None;
            }
            if excluded.contains(&kind) {
                return None;
            }
            let releasable = snapshot.releasable_bytes(|e| e.id == entry.id);
            if releasable == 0 {
                return None;
            }
            Some(RankedVictim {
                value: entry.value,
                kind,
                entry_id: entry.id,
                owner,
                bytes: releasable,
                has_backed_reclaimer: entry.has_backed_reclaimer,
            })
        })
        .collect();
    victims.sort_by_key(|v| (v.value, v.kind, v.entry_id));
    victims
}

/// The requests of `owner` in `snapshot` that a relief may preempt — never the
/// earliest admitted (it always progresses) — each paired with the bytes its
/// preemption frees for `frees`:
/// - `Frees::RequestState`: all bytes held by the request (which draws on the
///   request slot first).
/// - `Frees::Room`: bytes held beyond `drawn_from_slot(sequence)` (since slot
///   bytes return to the request slot rather than becoming general room).
///
/// Ordered lowest [`Value`] first; of equal value, latest admitted `RequestId`
/// first. Requests that would free `0` bytes are omitted.
pub fn preemptible_by_value(
    snapshot: &StoreSnapshot,
    owner: OwnerId,
    frees: Frees,
    drawn_from_slot: impl Fn(RequestId) -> u64,
) -> Vec<(RequestId, u64)> {
    let mut state_of: BTreeMap<RequestId, (u64, Value)> = BTreeMap::new();
    for entry in &snapshot.entries {
        if entry.bytes == 0 {
            continue;
        }
        let EntryClass::Committed(tag) = entry.class else {
            continue;
        };
        if tag.owner != owner {
            continue;
        }
        let Some(CommittedKind::Request(seq)) = CommittedKind::from_owner_tag(tag) else {
            continue;
        };
        state_of
            .entry(seq)
            .and_modify(|(bytes, val)| {
                *bytes = bytes.saturating_add(entry.bytes);
                *val = (*val).min(entry.value);
            })
            .or_insert((entry.bytes, entry.value));
    }

    let mut sequences: Vec<(Value, RequestId, u64)> = state_of
        .into_iter()
        .skip(1)
        .filter_map(|(sequence, (bytes, value))| {
            let freed = match frees {
                Frees::RequestState => bytes,
                Frees::Room => bytes.saturating_sub(drawn_from_slot(sequence)),
            };
            (freed > 0).then_some((value, sequence, freed))
        })
        .collect();
    sequences.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    sequences
        .into_iter()
        .map(|(_, sequence, bytes)| (sequence, bytes))
        .collect()
}

/// Pure ML relief plan built over a borrowed [`StoreSnapshot`] outside ledger
/// locks: whole or not at all (`plan.covers >= need`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct PolicyReliefPlan {
    pub store: StoreIdentity,
    pub yields: Vec<(EntryId, u64)>,
    pub preempt: Vec<RequestId>,
    pub covers: u64,
}

/// Build a complete ML relief plan covering `need` bytes from a borrowed
/// [`StoreSnapshot`], strictly scoped to `owner`'s own entries plus explicitly
/// authorized `offers`, returning `None` if eligible cache + evictable
/// requests cannot cover `need`.
#[allow(clippy::too_many_arguments)]
pub fn plan_relief(
    snapshot: &StoreSnapshot,
    owner: OwnerId,
    need: u64,
    allow: Relief<'_>,
    frees: Frees,
    offers: &[ReliefOffer],
    exhausted: &BTreeSet<EntryId>,
    drawn_from_slot: impl Fn(RequestId) -> u64,
) -> Option<PolicyReliefPlan> {
    let mut plan = PolicyReliefPlan {
        store: snapshot.identity.clone(),
        yields: Vec::new(),
        preempt: Vec::new(),
        covers: 0,
    };

    for victim in rank_cache_victims(snapshot, owner, allow, offers, exhausted) {
        if plan.covers >= need {
            break;
        }
        let take = victim.bytes.min(need - plan.covers);
        plan.yields.push((victim.entry_id, take));
        plan.covers = plan.covers.saturating_add(take);
    }

    if let Some(evictable) = allow.evictable_requests() {
        for (sequence, bytes) in preemptible_by_value(snapshot, owner, frees, drawn_from_slot)
            .into_iter()
            .filter(|(seq, _)| evictable.contains(seq))
        {
            if plan.covers >= need {
                break;
            }
            plan.preempt.push(sequence);
            plan.covers = plan.covers.saturating_add(bytes);
        }
    }

    (plan.covers >= need).then_some(plan)
}

/// Build a [`ReliefOffer`] for `owner` authorizing reclamation of every
/// [`CacheKind`] permitted by `allow`, plus any explicitly offered `guarantees`.
pub fn relief_offer_for_owner(
    owner: OwnerId,
    allow: Relief<'_>,
    guarantees: impl IntoIterator<Item = GuaranteeId>,
) -> ReliefOffer {
    let excluded = allow.excluded_kinds();
    let allowed_classes = if excluded.is_empty() {
        None
    } else {
        Some(
            CacheKind::ALL
                .into_iter()
                .filter(|kind| !excluded.contains(kind))
                .map(CacheKind::reclaim_class)
                .collect(),
        )
    };
    ReliefOffer {
        owner,
        allowed_classes,
        allowed_guarantees: guarantees.into_iter().collect(),
    }
}

/// Build [`ReliefOffer`]s from a borrowed [`StoreSnapshot`] for every peer
/// owner in `peer_owners` (excluding `caller`) that holds eligible cache/pool
/// entries or offered guarantees in `snapshot`.
pub fn relief_offers_from_snapshot(
    snapshot: &StoreSnapshot,
    caller: OwnerId,
    allow: Relief<'_>,
    peer_owners: &BTreeSet<OwnerId>,
    offered_guarantees: &BTreeSet<GuaranteeId>,
) -> Vec<ReliefOffer> {
    let excluded = allow.excluded_kinds();
    let mut owners_with_cache: BTreeSet<OwnerId> = BTreeSet::new();
    for entry in &snapshot.entries {
        if entry.bytes == 0 {
            continue;
        }
        let (owner, kind) = match entry.class {
            EntryClass::Cache(tag, rc) => match CacheKind::from_reclaim_class(rc) {
                Some(kind) => (tag.owner, kind),
                None => continue,
            },
            EntryClass::Pool(pool_id) => (pool_id.owner, CacheKind::Spare),
            EntryClass::Committed(_) => continue,
        };
        if owner != caller && peer_owners.contains(&owner) && !excluded.contains(&kind) {
            owners_with_cache.insert(owner);
        }
    }

    let mut guarantees_by_owner: BTreeMap<OwnerId, Vec<GuaranteeId>> = BTreeMap::new();
    for (gid, (owner, _)) in &snapshot.guarantees {
        if *owner != caller
            && peer_owners.contains(owner)
            && offered_guarantees.contains(gid)
        {
            guarantees_by_owner
                .entry(*owner)
                .or_default()
                .push(gid.clone());
        }
    }

    let mut all_owners = owners_with_cache.clone();
    all_owners.extend(guarantees_by_owner.keys().copied());

    all_owners
        .into_iter()
        .map(|owner| {
            let guarantees = guarantees_by_owner.remove(&owner).unwrap_or_default();
            if owners_with_cache.contains(&owner) {
                relief_offer_for_owner(owner, allow, guarantees)
            } else {
                ReliefOffer::guarantees(owner, guarantees)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_memory::ledger::Ledgers;
    use std::num::NonZeroU64;
    use std::time::{Duration, Instant};

    use seismic::memory::ledger::{
        AdmitIntent, AdmitOutcome, Reading, Reclaim, StoreRequirement,
    };
    use seismic::{ColdPages, Counted, HostSample, Lag, Supply};
    use seismic::{PhysicalIdentity, StoreIdentity};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn host_sample_with_cold(now: Instant, total: u64, free: u64, cold: u64) -> HostSample {
        HostSample {
            at: now,
            page_bytes: 4096,
            total,
            supply: Supply {
                free_beyond_target: free as i64,
                clean_cache: 0,
                cold_reclaimable: cold,
            },
            reclaim_band: 0,
            counted: Counted {
                at: now,
                lag: Duration::ZERO,
            },
            cold: ColdPages::default(),
            evicted_anon: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            lag: Lag {
                release: Duration::ZERO,
                growth: Duration::ZERO,
            },
            user_reserve: 0,
            user_cap: None,
        }
    }

    #[test]
    fn free_for_respects_guarantee_and_pool_slack() {
        let now = Instant::now();
        let ledgers = Ledgers::scripted(move || now);
        let ledger = ledgers.ledger(StoreIdentity::HostRam);

        // Two readings where others rise by 1 GiB so `guarantee() == 1 GiB`.
        let s1 = host_sample_with_cold(now, 16 * GIB, 8 * GIB, 0);
        ledger.read(ledger.sampled(now), Reading::host(&s1));
        let t2 = now + Duration::from_secs(1);
        let s2 = host_sample_with_cold(t2, 16 * GIB, 7 * GIB, 0);
        let est = ledger.read(ledger.sampled(t2), Reading::host(&s2));

        assert_eq!(est.free(), 7 * GIB);
        assert_eq!(est.guarantee(), 1 * GIB);

        // Zero bytes asked always yields 0.
        assert_eq!(free_for(&est, HoldingKind::Committed(CommittedKind::Load), 0), 0);
        // Normal committed & cache holdings leave `guarantee` (1 GiB) intact.
        assert_eq!(
            free_for(&est, HoldingKind::Committed(CommittedKind::Load), 1 * GIB),
            6 * GIB
        );
        assert_eq!(
            free_for(&est, HoldingKind::Cache(CacheKind::Bank), 1 * GIB),
            6 * GIB
        );
        // Pool slack takes all of `free` without subtracting `guarantee`.
        assert_eq!(
            free_for(&est, HoldingKind::Pool(PoolClass::HistoryState), 1 * GIB),
            7 * GIB
        );
    }

    #[test]
    fn victim_ranking_evicts_idle_graph_slots_before_prefixes_and_protects_active_drafter() {
        let now = Instant::now();
        let ledgers = Ledgers::scripted(move || now);
        let owner = ledgers.mint_owner();
        let store = StoreIdentity::DeviceMemory(PhysicalIdentity::Registry(2));
        let ledger = ledgers.ledger(store);
        ledger.read(
            ledger.sampled(now),
            Reading::device(
                16 * GIB,
                16 * GIB,
                Lag {
                    release: Duration::ZERO,
                    growth: Duration::ZERO,
                },
            ),
        );

        // Insert Prefix first (older EntryId), then idle GraphSlots (newer EntryId),
        // both with Value::NONE, plus an active Drafter with Value::NONE.
        let prefix = ledger
            .cache(
                CacheKind::Prefix.owner_tag(owner),
                CacheKind::Prefix.reclaim_class(),
                512 * MIB,
                &[],
                Value::NONE,
                Reclaim::Unbacked,
            )
            .expect("prefix fits");
        let graph_slots = ledger
            .cache(
                CacheKind::GraphSlots.owner_tag(owner),
                CacheKind::GraphSlots.reclaim_class(),
                256 * MIB,
                &[],
                Value::NONE,
                Reclaim::Unbacked,
            )
            .expect("graph slots fit");
        let drafter = ledger
            .cache(
                CacheKind::Drafter.owner_tag(owner),
                CacheKind::Drafter.reclaim_class(),
                1 * GIB,
                &[],
                Value::NONE,
                Reclaim::Unbacked,
            )
            .expect("drafter fits");

        let snap = ledger.snapshot();

        // With no exclusions: GraphSlots < Prefix < Drafter even though Prefix has an older EntryId.
        let all = rank_cache_victims(&snap, owner, Relief::CacheOnly, &[], &BTreeSet::new());
        let kinds: Vec<CacheKind> = all.iter().map(|v| v.kind).collect();
        assert_eq!(
            kinds,
            vec![CacheKind::GraphSlots, CacheKind::Prefix, CacheKind::Drafter]
        );

        // Protecting an active Drafter excludes it from both victim ranking and relief offers.
        let protected = [CacheKind::Drafter];
        let allow = Relief::CacheExcluding(&protected);
        let ranked = rank_cache_victims(&snap, owner, allow, &[], &BTreeSet::new());
        let protected_kinds: Vec<CacheKind> = ranked.iter().map(|v| v.kind).collect();
        assert_eq!(protected_kinds, vec![CacheKind::GraphSlots, CacheKind::Prefix]);

        let offer = relief_offer_for_owner(owner, allow, []);
        assert!(offer.allows_cache_class(CacheKind::GraphSlots.reclaim_class()));
        assert!(offer.allows_cache_class(CacheKind::Prefix.reclaim_class()));
        assert!(!offer.allows_cache_class(CacheKind::Drafter.reclaim_class()));

        // Relief plan needing 1 GiB cannot succeed when Drafter is protected (256 + 512 < 1024 MiB).
        assert!(plan_relief(
            &snap,
            owner,
            1 * GIB,
            allow,
            Frees::Room,
            &[],
            &BTreeSet::new(),
            |_| 0,
        )
        .is_none());
        // Relief plan needing 512 MiB takes all 256 MiB GraphSlots first, then 256 MiB Prefix.
        let plan = plan_relief(
            &snap,
            owner,
            512 * MIB,
            allow,
            Frees::Room,
            &[],
            &BTreeSet::new(),
            |_| 0,
        )
        .expect("512 MiB covered by GraphSlots + Prefix");
        assert_eq!(plan.covers, 512 * MIB);
        assert_eq!(plan.yields.len(), 2);
        assert_eq!(plan.yields[0], (graph_slots.id(), 256 * MIB));
        assert_eq!(plan.yields[1], (prefix.id(), 256 * MIB));

        drop((prefix, graph_slots, drafter));
    }

    #[test]
    fn preemptible_by_value_protects_earliest_sorts_by_value_and_respects_frees() {
        let now = Instant::now();
        let ledgers = Ledgers::scripted(move || now);
        let owner = ledgers.mint_owner();
        let store = StoreIdentity::HostRam;
        let ledger = ledgers.ledger(store.clone());
        let s = host_sample_with_cold(now, 16 * GIB, 12 * GIB, 0);
        ledger.read(ledger.sampled(now), Reading::host(&s));

        let group = ledgers.group([store.clone()]);
        let admit_req = |seq: u64, bytes: u64| {
            let req = StoreRequirement::committed(
                store.clone(),
                CommittedKind::Request(RequestId(seq)).owner_tag(owner),
                bytes,
            );
            match ledger.change(|k| group.admit(&k.claims(), AdmitIntent::new(owner, vec![req]))) {
                AdmitOutcome::Admitted(c) => c,
                _ => panic!("request {seq} must admit"),
            }
        };

        // Seq 1: earliest admitted (even with lowest value, must NEVER be preempted).
        let _r1 = admit_req(1, 512 * MIB);
        // Seq 2: higher value (10s / 512 MiB).
        let _r2 = admit_req(2, 512 * MIB);
        // Seq 3: equal lower value (2s / 512 MiB), earlier admitted than Seq 4.
        let _r3 = admit_req(3, 512 * MIB);
        // Seq 4: equal lower value (2s / 512 MiB), later admitted than Seq 3 -> preempted first!
        let _r4 = admit_req(4, 512 * MIB);

        let mut snap = ledger.snapshot();
        for entry in &mut snap.entries {
            if let EntryClass::Committed(tag) = entry.class {
                let seconds = match CommittedKind::from_owner_tag(tag) {
                    Some(CommittedKind::Request(RequestId(1))) => 0.0,
                    Some(CommittedKind::Request(RequestId(2))) => 10.0,
                    Some(CommittedKind::Request(RequestId(3 | 4))) => 2.0,
                    _ => continue,
                };
                entry.value = Value::per_byte(seconds, NonZeroU64::new(entry.bytes).unwrap());
            }
        }

        // For `Frees::RequestState`: full bytes are freed; order is Seq 4, Seq 3, Seq 2 (Seq 1 protected).
        let for_state = preemptible_by_value(&snap, owner, Frees::RequestState, |_| 256 * MIB);
        assert_eq!(
            for_state,
            vec![
                (RequestId(4), 512 * MIB),
                (RequestId(3), 512 * MIB),
                (RequestId(2), 512 * MIB),
            ]
        );

        // For `Frees::Room`: bytes drawn from RequestSlot return to the slot.
        // If Seq 4 drew all 512 MiB from the slot, it frees 0 general room and is omitted.
        let for_room = preemptible_by_value(&snap, owner, Frees::Room, |seq| match seq {
            RequestId(4) => 512 * MIB,
            RequestId(3) => 128 * MIB,
            _ => 0,
        });
        assert_eq!(
            for_room,
            vec![(RequestId(3), 384 * MIB), (RequestId(2), 512 * MIB)]
        );
    }

    /// Astra `m3q8ug` witness: two rank-0 owners with identical `CacheKind` /
    /// `PoolClass` numbers sharing `HostRam`, peer pool pinned, no peer offer
    /// -> peer entries are NEVER counted in `BankEconomics`, NEVER ranked as
    /// victims, NEVER planned for relief, and NEVER auto-offered.
    #[test]
    fn two_rank0_owners_never_rank_offer_or_count_unoffered_peer_entries() {
        use crate::memory::policy::BankEconomics;
        use seismic::memory::Wiring;

        let now = Instant::now();
        let ledgers = Ledgers::scripted(move || now);
        let owner_a = ledgers.mint_owner();
        let owner_b = ledgers.mint_owner();
        let ledger = ledgers.ledger(StoreIdentity::HostRam);
        let s = host_sample_with_cold(now, 16 * GIB, 12 * GIB, 0);
        ledger.read(ledger.sampled(now), Reading::host(&s));

        // Both owners open rank-0 `PoolClass::Records(0)` and hold `CacheKind::Bank`
        // + `CacheKind::Prefix`, with peer B's pool physically backed and pinned.
        let pool_a = PoolClass::Records(0).pool_id(owner_a);
        let pool_b = PoolClass::Records(0).pool_id(owner_b);
        let block = NonZeroU64::new(256 * MIB).unwrap();
        let (blocks_b, _absent_b) = ledger.open_pool_entries(
            pool_b,
            CommittedKind::Absent(PoolClass::Records(0)).owner_tag(owner_b),
            block,
        );
        let ch = blocks_b.change();
        blocks_b.took(&ch, 512 * MIB, Wiring::Pageable);
        drop(ch);

        let _peer_bank = ledger
            .cache(
                CacheKind::Bank.owner_tag(owner_b),
                CacheKind::Bank.reclaim_class(),
                256 * MIB,
                &[seismic::memory::ledger::PoolDraw::new(pool_b, 256 * MIB)],
                Value::NONE,
                Reclaim::Unbacked,
            )
            .expect("peer bank");
        let _peer_prefix = ledger
            .cache(
                CacheKind::Prefix.owner_tag(owner_b),
                CacheKind::Prefix.reclaim_class(),
                512 * MIB,
                &[],
                Value::NONE,
                Reclaim::Unbacked,
            )
            .expect("peer prefix");

        let (blocks_a, _absent_a) = ledger.open_pool_entries(
            pool_a,
            CommittedKind::Absent(PoolClass::Records(0)).owner_tag(owner_a),
            block,
        );
        let ch = blocks_a.change();
        blocks_a.took(&ch, 256 * MIB, Wiring::Pageable);
        drop(ch);
        let own_bank = ledger
            .cache(
                CacheKind::Bank.owner_tag(owner_a),
                CacheKind::Bank.reclaim_class(),
                256 * MIB,
                &[seismic::memory::ledger::PoolDraw::new(pool_a, 256 * MIB)],
                Value::NONE,
                Reclaim::Unbacked,
            )
            .expect("own bank");

        let snap = ledger.snapshot();

        // 1. BankEconomics for owner_a sees ONLY owner_a's cache/pool entries.
        let econ_a = BankEconomics::from_snapshot(&snap, owner_a, 0).expect("reading");
        assert_eq!(econ_a.cache_of(CacheKind::Bank), 256 * MIB);
        assert_eq!(econ_a.cache_of(CacheKind::Prefix), 0);
        assert_eq!(econ_a.cache_of(CacheKind::Spare), 0);

        // 2. Without peer offers, rank_cache_victims returns ONLY owner_a's entries.
        let victims = rank_cache_victims(&snap, owner_a, Relief::CacheOnly, &[], &BTreeSet::new());
        assert!(
            victims.iter().all(|v| v.owner == owner_a),
            "unoffered peer entries must never be ranked: {victims:?}"
        );
        assert!(
            victims.iter().all(|v| v.entry_id == own_bank.id() || v.owner == owner_a),
            "only own entries appear"
        );

        // 3. plan_relief for owner_a needing 512 MiB fails (owner_a only has 256 MiB;
        //    owner_b's 768 MiB is NOT offered).
        assert!(plan_relief(
            &snap,
            owner_a,
            512 * MIB,
            Relief::CacheOnly,
            Frees::Room,
            &[],
            &BTreeSet::new(),
            |_| 0,
        )
        .is_none());

        // 4. relief_offers_from_snapshot with empty peer_owners produces zero offers.
        let offers = relief_offers_from_snapshot(
            &snap,
            owner_a,
            Relief::CacheOnly,
            &BTreeSet::new(),
            &BTreeSet::new(),
        );
        assert!(offers.is_empty());
    }
}
