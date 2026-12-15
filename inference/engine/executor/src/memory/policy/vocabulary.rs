//! ML memory vocabulary: entry kinds, per-byte value, granule pool classes,
//! need sizing, and bijective mappings to/from `seismic::memory::ledger`
//! identifiers (`OwnerTag`, `PoolId`, `GuaranteeId`, `ReclaimClass`,
//! `OwnerReport`).

use seismic::memory::ledger::{
    EntryBehavior, EntryClass, GuaranteeId, OwnerId, OwnerTag, OwnerReport, PoolId, PoolSummary,
    ReclaimClass, StoreSnapshot,
};

pub use seismic::memory::ledger::Value;

use crate::operation::RequestId;
use crate::planning::BankTier;

/// Extension methods on [`Value`] for ML serving semantics.
pub trait ValueExt {
    /// Seconds of serving saved per byte held.
    fn seconds_per_byte(self) -> f64;
}

impl ValueExt for Value {
    fn seconds_per_byte(self) -> f64 {
        self.raw()
    }
}

/// Tag namespace discriminants encoded in the top byte (`tag >> 56`) of
/// [`OwnerTag::tag`] so every ML entry kind maps bijectively without collision.
const TAG_SHIFT: u32 = 56;
const TAG_NS_FIXED: u64 = 0x00 << TAG_SHIFT;
const TAG_NS_BACKING: u64 = 0x01 << TAG_SHIFT;
const TAG_NS_ABSENT: u64 = 0x02 << TAG_SHIFT;
const TAG_NS_CACHE: u64 = 0x03 << TAG_SHIFT;
const TAG_REQUEST_BIT: u64 = 1u64 << 63;

const POOL_HISTORY_CODE: u64 = 0;
const POOL_RECURRENT_CODE: u64 = 1;
const POOL_RECORDS_BASE: u64 = 2;

/// What committed ML memory is held for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommittedKind {
    /// A request's state: the rows it is about to write, reserved as it opens
    /// and extended ahead of its steps.
    Request(RequestId),
    /// One request's opening reservation, held for the domain's life so the
    /// bank never imports into it.
    RequestSlot,
    /// A streamed tier's landing rows.
    Landing,
    /// An optional component's memory (a draft head, a vision encoder).
    Component,
    /// A program set's qualification fixtures, held while its preparation runs.
    Qualification,
    /// A measurement job's memory in this process.
    Measurement,
    /// An import's upload window, staged through host RAM where that is a
    /// store apart.
    Upload,
    /// Retained launch outputs' slots, held while their pool keeps them.
    Outputs,
    /// The arena at load: workspace, pass buffers, graph slots, group classes.
    Arena,
    /// The expert bank's floor: one step's routed experts per layer.
    BankFloor,
    /// Room a process's own growth draws on beside the load.
    Grant(GrantRole),
    /// A prompt group's scratch beyond the decode set the floor holds.
    Scratch,
    /// A prompt group's class beyond one place.
    GroupClass,
    /// What a load allocated as it started, until holdings carve it out.
    Load,
    /// An allocation backed after it begins in its class's pool.
    Backing(PoolClass),
    /// A granule pool's absent granule, of its class.
    Absent(PoolClass),
    /// The state stores' address tables, bound through the pool's granules.
    StateTables,
    /// What a device holds of its own in the store: staging, contexts, streams.
    Device,
}

/// Largest valid 63-bit [`RequestId`] payload for [`OwnerTag`], reserved for
/// load-time warm-up forwards so they never collide with monotonic serving IDs
/// (`0, 1, 2, ...`) and always satisfy `seq.0 < TAG_REQUEST_BIT`.
pub const WARMUP_REQUEST_ID: RequestId = RequestId(TAG_REQUEST_BIT - 1);

/// Issue the next monotonic serving [`RequestId`] strictly below
/// [`WARMUP_REQUEST_ID`], returning `None` upon exhaustion so serving IDs can
/// never wrap onto or collide with the reserved warm-up sentinel or overflow
/// the 63-bit [`OwnerTag`] payload.
pub fn next_serving_request_id(counter: &mut u64) -> Option<RequestId> {
    let id = *counter;
    if id >= WARMUP_REQUEST_ID.0 {
        return None;
    }
    *counter = id + 1;
    Some(RequestId(id))
}

impl CommittedKind {
    /// Whether this committed kind's granules are allocated by a granule pool
    /// entry rather than charged directly to this entry.
    pub const fn is_pooled(self) -> bool {
        matches!(
            self,
            Self::Request(_)
                | Self::RequestSlot
                | Self::Landing
                | Self::BankFloor
                | Self::Backing(_)
        )
    }

    /// Default [`PoolClass`] for pooled committed kinds (for `rank`).
    pub const fn default_pool_class(self, rank: u32) -> Option<PoolClass> {
        match self {
            Self::Request(_) | Self::RequestSlot => Some(PoolClass::HistoryState),
            Self::Landing | Self::BankFloor => Some(PoolClass::Records(rank)),
            Self::Backing(class) => Some(class),
            _ => None,
        }
    }

    /// Single authoritative [`EntryBehavior`] for this committed kind so the
    /// core ledger honors ML pool-pinning and reusable-peak semantics without
    /// knowing ML kinds.
    pub const fn behavior(self) -> EntryBehavior {
        if matches!(self, Self::Device) {
            return EntryBehavior::device_own();
        }
        let mut b = EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(
            OwnerId::DEVICE,
            0,
        )));
        if matches!(self, Self::RequestSlot) {
            b.pins_pool_blocks = false;
        }
        if matches!(
            self,
            Self::Qualification | Self::Upload | Self::Measurement | Self::Scratch
        ) {
            b.reusable_peak = true;
        }
        b
    }

    /// Encode this committed kind into an owner-scoped [`OwnerTag`].
    ///
    /// # Panics
    /// If `CommittedKind::Request(seq)` has `seq.0 >= (1 << 63)`.
    pub const fn owner_tag(self, owner: OwnerId) -> OwnerTag {
        let tag = match self {
            Self::Device => TAG_NS_FIXED | 0,
            Self::RequestSlot => TAG_NS_FIXED | 1,
            Self::Landing => TAG_NS_FIXED | 2,
            Self::Component => TAG_NS_FIXED | 3,
            Self::Qualification => TAG_NS_FIXED | 4,
            Self::Measurement => TAG_NS_FIXED | 5,
            Self::Upload => TAG_NS_FIXED | 6,
            Self::Outputs => TAG_NS_FIXED | 7,
            Self::Arena => TAG_NS_FIXED | 8,
            Self::BankFloor => TAG_NS_FIXED | 9,
            Self::Grant(GrantRole::Measurement) => TAG_NS_FIXED | 10,
            Self::Grant(GrantRole::Tuning) => TAG_NS_FIXED | 11,
            Self::Scratch => TAG_NS_FIXED | 12,
            Self::GroupClass => TAG_NS_FIXED | 13,
            Self::Load => TAG_NS_FIXED | 14,
            Self::StateTables => TAG_NS_FIXED | 15,
            Self::Backing(class) => TAG_NS_BACKING | class.encode_id(),
            Self::Absent(class) => TAG_NS_ABSENT | class.encode_id(),
            Self::Request(seq) => {
                assert!(
                    seq.0 < TAG_REQUEST_BIT,
                    "invariant violated: RequestId exceeds 63-bit OwnerTag payload"
                );
                TAG_REQUEST_BIT | seq.0
            }
        };
        OwnerTag::new(owner, tag)
    }

    /// Decode a [`CommittedKind`] from an [`OwnerTag`], returning `None` if the
    /// tag belongs to a cache entry or another consumer's namespace.
    pub const fn from_owner_tag(tag: OwnerTag) -> Option<Self> {
        let raw = tag.tag;
        if (raw & TAG_REQUEST_BIT) != 0 {
            return Some(Self::Request(RequestId(raw & !TAG_REQUEST_BIT)));
        }
        let ns = raw & (0xFF << TAG_SHIFT);
        let payload = raw & !(0xFF << TAG_SHIFT);
        match ns {
            TAG_NS_FIXED => match payload {
                0 => Some(Self::Device),
                1 => Some(Self::RequestSlot),
                2 => Some(Self::Landing),
                3 => Some(Self::Component),
                4 => Some(Self::Qualification),
                5 => Some(Self::Measurement),
                6 => Some(Self::Upload),
                7 => Some(Self::Outputs),
                8 => Some(Self::Arena),
                9 => Some(Self::BankFloor),
                10 => Some(Self::Grant(GrantRole::Measurement)),
                11 => Some(Self::Grant(GrantRole::Tuning)),
                12 => Some(Self::Scratch),
                13 => Some(Self::GroupClass),
                14 => Some(Self::Load),
                15 => Some(Self::StateTables),
                _ => None,
            },
            TAG_NS_BACKING => match PoolClass::decode_id(payload) {
                Some(class) => Some(Self::Backing(class)),
                None => None,
            },
            TAG_NS_ABSENT => match PoolClass::decode_id(payload) {
                Some(class) => Some(Self::Absent(class)),
                None => None,
            },
            _ => None,
        }
    }

    /// Default pool class for this committed kind when owned by mesh `rank`.
    pub const fn pool_class_for_rank(self, rank: u32) -> Option<PoolClass> {
        match self {
            Self::Request(_) | Self::RequestSlot => Some(PoolClass::HistoryState),
            Self::BankFloor | Self::Landing => Some(PoolClass::Records(rank)),
            Self::Backing(class) => Some(class),
            _ => None,
        }
    }
}

/// Whose growth a [`CommittedKind::Grant`] holds room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GrantRole {
    /// The service's measurement job, in a process of its own.
    Measurement,
    /// A search in this process.
    Tuning,
}

/// What cache memory is held for. Cache fills room no committed claim holds,
/// and yields to committed claims and shortages the entry worth least per byte
/// first ([`Value`]); of equal worth, in this declaration order, then oldest
/// first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheKind {
    /// Free granules of blocks the granule pool holds.
    Spare,
    /// Idle graph slots beyond the floor's, a closed prompt group's class
    /// until its pools release them.
    GraphSlots,
    /// Auxiliary stored tables (e.g. N-gram / speculative tables) above their
    /// floor: cheaper to drop and rebuild than resident routed experts.
    Table,
    /// Expert bank slots above the floor.
    Bank,
    /// Retained prefixes.
    Prefix,
    /// An idle drafter.
    Drafter,
    /// An idle vision encoder.
    Vision,
}

impl CacheKind {
    /// In declaration order, which [`Self::index`] and [`Self::reclaim_class`]
    /// preserve identically.
    pub const ALL: [Self; 7] = [
        Self::Spare,
        Self::GraphSlots,
        Self::Table,
        Self::Bank,
        Self::Prefix,
        Self::Drafter,
        Self::Vision,
    ];

    /// Whether its holder measures what it is worth ([`Value`]): spare
    /// granules are worth nothing.
    pub const fn valued(self) -> bool {
        !matches!(self, Self::Spare)
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Whether this cache kind's granules are allocated by a granule pool entry.
    pub const fn is_pooled(self) -> bool {
        matches!(self, Self::Spare | Self::Bank | Self::Table | Self::Prefix)
    }

    /// Default [`PoolClass`] for pooled cache kinds (for `rank`).
    pub const fn default_pool_class(self, rank: u32) -> Option<PoolClass> {
        match self {
            Self::Bank | Self::Table => Some(PoolClass::Records(rank)),
            Self::Prefix => Some(PoolClass::HistoryState),
            _ => None,
        }
    }

    /// Map to the generic [`ReclaimClass`] preserving eviction tie-break order.
    pub const fn reclaim_class(self) -> ReclaimClass {
        ReclaimClass(self as u32)
    }

    /// Decode a [`CacheKind`] from a generic [`ReclaimClass`].
    pub const fn from_reclaim_class(class: ReclaimClass) -> Option<Self> {
        match class.0 {
            0 => Some(Self::Spare),
            1 => Some(Self::GraphSlots),
            2 => Some(Self::Table),
            3 => Some(Self::Bank),
            4 => Some(Self::Prefix),
            5 => Some(Self::Drafter),
            6 => Some(Self::Vision),
            _ => None,
        }
    }

    /// Encode this cache kind into an owner-scoped [`OwnerTag`].
    pub const fn owner_tag(self, owner: OwnerId) -> OwnerTag {
        OwnerTag::new(owner, TAG_NS_CACHE | (self as u64))
    }

    /// Decode a [`CacheKind`] from an [`OwnerTag`].
    pub const fn from_owner_tag(tag: OwnerTag) -> Option<Self> {
        let raw = tag.tag;
        if (raw & TAG_REQUEST_BIT) != 0 {
            return None;
        }
        if (raw & (0xFF << TAG_SHIFT)) != TAG_NS_CACHE {
            return None;
        }
        let payload = raw & !(0xFF << TAG_SHIFT);
        if payload > u32::MAX as u64 {
            return None;
        }
        Self::from_reclaim_class(ReclaimClass(payload as u32))
    }

    /// Default pool class for this cache kind when owned by mesh `rank`.
    pub const fn pool_class_for_rank(self, rank: u32) -> Option<PoolClass> {
        match self {
            Self::Spare | Self::Prefix => Some(PoolClass::HistoryState),
            Self::Bank | Self::Table => Some(PoolClass::Records(rank)),
            Self::GraphSlots | Self::Drafter | Self::Vision => None,
        }
    }

    /// Map this cache kind to its [`EntryClass`] under `owner`.
    pub const fn entry_class(self, owner: OwnerId) -> EntryClass {
        EntryClass::Cache(self.owner_tag(owner), self.reclaim_class())
    }
}

/// The class of a store's granule pool, each pooled at its own granule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PoolClass {
    HistoryState,
    RecurrentState,
    /// Expert-bank records pool owned by mesh `rank` (`0` for single-device loads).
    Records(u32),
}

impl PoolClass {
    /// Records pool class for single-device loads and mesh rank 0.
    pub const PRIMARY_RECORDS: Self = Self::Records(0);

    pub const fn is_state(self) -> bool {
        matches!(self, Self::HistoryState | Self::RecurrentState)
    }

    pub const fn is_records(self) -> bool {
        matches!(self, Self::Records(_))
    }

    pub const fn encode_id(self) -> u64 {
        match self {
            Self::HistoryState => POOL_HISTORY_CODE,
            Self::RecurrentState => POOL_RECURRENT_CODE,
            Self::Records(rank) => POOL_RECORDS_BASE + rank as u64,
        }
    }

    pub const fn decode_id(id: u64) -> Option<Self> {
        match id {
            POOL_HISTORY_CODE => Some(Self::HistoryState),
            POOL_RECURRENT_CODE => Some(Self::RecurrentState),
            other => {
                let rank = other - POOL_RECORDS_BASE;
                if rank <= u32::MAX as u64 {
                    Some(Self::Records(rank as u32))
                } else {
                    None
                }
            }
        }
    }

    /// Map this pool class to its owner-scoped [`PoolId`].
    pub const fn pool_id(self, owner: OwnerId) -> PoolId {
        PoolId::new(owner, self.encode_id())
    }

    /// Decode a [`PoolClass`] from a [`PoolId`].
    pub const fn from_pool_id(pool: PoolId) -> Option<Self> {
        Self::decode_id(pool.id)
    }
}

/// ML query helpers over [`seismic::memory::ledger::OwnerReport`].
pub trait OwnerReportExt {
    fn committed_of(&self, kind: CommittedKind) -> u64;
    fn cache_of(&self, kind: CacheKind) -> u64;
    fn pool_summary(&self, class: PoolClass) -> Option<&PoolSummary>;
    fn spare_of(&self, class: PoolClass) -> u64;
}

impl OwnerReportExt for OwnerReport {
    fn committed_of(&self, kind: CommittedKind) -> u64 {
        self.by_tag
            .get(&kind.owner_tag(self.owner))
            .map_or(0, |b| b.committed)
    }

    fn cache_of(&self, kind: CacheKind) -> u64 {
        self.by_reclaim_class
            .get(&kind.reclaim_class())
            .copied()
            .unwrap_or(0)
    }

    fn pool_summary(&self, class: PoolClass) -> Option<&PoolSummary> {
        self.pools.get(&class.pool_id(self.owner))
    }

    fn spare_of(&self, class: PoolClass) -> u64 {
        self.pool_summary(class).map_or(0, |p| p.spare)
    }
}

/// Locate the [`GuaranteeId`] of `owner`'s live [`CommittedKind::RequestSlot`]
/// entry in a borrowed [`StoreSnapshot`], if present.
pub fn request_slot_guarantee(snapshot: &StoreSnapshot, owner: OwnerId) -> Option<GuaranteeId> {
    let slot_tag = CommittedKind::RequestSlot.owner_tag(owner);
    snapshot.guarantees.iter().find_map(|(gid, (g_owner, _))| {
        if *g_owner != owner {
            return None;
        }
        snapshot
            .entries
            .iter()
            .find(|e| e.id == gid.entry() && e.class == EntryClass::Committed(slot_tag))
            .map(|_| gid.clone())
    })
}

// ---------------------------------------------------------------------------
// Needs, and the formulas that size them.
// ---------------------------------------------------------------------------

/// What committed memory is needed for, with the inputs its formula sizes it
/// from, or its bytes where its caller holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Need {
    /// The state `sequence`'s history of `rows` rows takes
    /// ([`LoadShape::state_bytes`]).
    Request { sequence: RequestId, rows: u64 },
    /// A streamed tier's landing rows, at load, of `slot_bytes` each.
    LandingRows {
        tier: BankTier,
        rows: u64,
        slot_bytes: u64,
    },
    /// A bank holding's floor, at load.
    BankFloor { bytes: u64 },
    /// One request's opening reservation, at load.
    RequestSlot { bytes: u64 },
    /// Room for a process's growth beside the load.
    Grant { role: GrantRole, bytes: u64 },
}

impl Need {
    /// The kind a claim for this need holds.
    pub const fn kind(&self) -> CommittedKind {
        match self {
            Self::Request { sequence, .. } => CommittedKind::Request(*sequence),
            Self::LandingRows { .. } => CommittedKind::Landing,
            Self::BankFloor { .. } => CommittedKind::BankFloor,
            Self::RequestSlot { .. } => CommittedKind::RequestSlot,
            Self::Grant { role, .. } => CommittedKind::Grant(*role),
        }
    }
}

/// The header-derived inputs a load's needs are sized from: each of its state
/// stores' shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadShape {
    pub stores: Vec<StoreShape>,
}

/// One state store's history domains and recurrent bank shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreShape {
    pub domains: Vec<magnitude_state::HistoryDomainLayout>,
    pub context: usize,
    pub max_advance: usize,
    pub granule: u64,
    pub recurrent_bank_granule: u64,
    pub recurrent_banks_per_slab: u32,
    pub separate_recurrent_pool: bool,
    pub startup_recurrent_slot_bytes: u64,
}

impl StoreShape {
    /// The shape of the state store `state` plans.
    pub fn of(state: &crate::StateStorePlan) -> Self {
        let has_recurrent = !state.recurrent_components.is_empty();
        let recurrent_bank_granule = if has_recurrent {
            state.recurrent_granule.unwrap_or(state.granule)
        } else {
            0
        };
        let recurrent_banks_per_slab = if has_recurrent {
            state.bank_slab_banks().unwrap_or(1)
        } else {
            0
        };
        let separate_recurrent_pool = state.recurrent_granule.is_some();
        let startup_recurrent_slot_bytes = if separate_recurrent_pool {
            state
                .startup_bank_slab_bytes()
                .and_then(|slabs| state.recurrent_slab_charge(slabs))
                .unwrap_or(0)
        } else {
            0
        };
        Self {
            domains: state.history.iter().map(|domain| domain.layout.clone()).collect(),
            context: state.context_rows,
            max_advance: state.max_advance,
            granule: state.granule,
            recurrent_bank_granule,
            recurrent_banks_per_slab,
            separate_recurrent_pool,
            startup_recurrent_slot_bytes,
        }
    }

    /// A test's store of `domains` backed a page a granule.
    #[cfg(test)]
    pub(crate) fn paged(
        domains: Vec<magnitude_state::HistoryDomainLayout>,
        context: usize,
        max_advance: usize,
    ) -> Self {
        let pages = domains[0]
            .pages(&domains, context, max_advance)
            .expect("the pages");
        let granule = (pages.page_rows as u64) * domains[0].row_bytes().expect("a row's bytes");
        Self {
            domains,
            context,
            max_advance,
            granule,
            recurrent_bank_granule: 0,
            recurrent_banks_per_slab: 0,
            separate_recurrent_pool: false,
            startup_recurrent_slot_bytes: 0,
        }
    }

    pub fn history_state_bytes(
        &self,
        sequences: u64,
        depth: u64,
    ) -> Result<u64, magnitude_state::Error> {
        magnitude_state::state_bytes(
            &self.domains,
            self.context,
            self.max_advance,
            self.granule,
            sequences,
            depth,
        )
    }

    pub fn recurrent_state_bytes(&self, sequences: u64, depth: u64) -> u64 {
        if sequences == 0 || depth == 0 || self.recurrent_bank_granule == 0 {
            return 0;
        }
        let per_slab = u64::from(self.recurrent_banks_per_slab.max(1));
        let slabs = if per_slab == 1 {
            sequences
        } else {
            sequences.div_ceil(per_slab)
        };
        slabs
            .checked_mul(self.recurrent_bank_granule)
            .expect("a store's recurrent state bytes fit u64")
    }

    pub fn state_bytes(&self, sequences: u64, depth: u64) -> Result<u64, magnitude_state::Error> {
        let history = self.history_state_bytes(sequences, depth)?;
        let recurrent = self.recurrent_state_bytes(sequences, depth);
        Ok(history
            .checked_add(recurrent)
            .expect("a store's state bytes fit u64"))
    }
}

impl LoadShape {
    pub fn of(plan: &crate::planning::ExecutionPlan) -> Self {
        Self::of_states(plan.resources().target_state(), plan.resources().head_state())
    }

    pub fn of_states(target: &crate::StateStorePlan, head: Option<&crate::StateStorePlan>) -> Self {
        Self {
            stores: std::iter::once(target)
                .chain(head)
                .map(StoreShape::of)
                .collect(),
        }
    }

    pub fn history_state_bytes(&self, rows: u64) -> u64 {
        self.stores
            .iter()
            .try_fold(0u64, |total, store| {
                let bytes = store
                    .history_state_bytes(1, rows)
                    .expect("a load's history domains size every history it admits");
                total.checked_add(bytes)
            })
            .expect("a load's history state bytes fit u64")
    }

    pub fn recurrent_state_bytes(&self, rows: u64) -> u64 {
        self.stores
            .iter()
            .try_fold(0u64, |total, store| {
                total.checked_add(store.recurrent_state_bytes(1, rows))
            })
            .expect("a load's recurrent state bytes fit u64")
    }

    pub fn separate_recurrent_state_bytes(&self, rows: u64) -> u64 {
        self.stores
            .iter()
            .filter(|store| store.separate_recurrent_pool)
            .try_fold(0u64, |total, store| {
                total.checked_add(store.recurrent_state_bytes(1, rows))
            })
            .expect("a load's separate recurrent state bytes fit u64")
    }

    pub fn startup_recurrent_slot_bytes(&self) -> u64 {
        self.stores
            .iter()
            .filter(|store| store.separate_recurrent_pool)
            .try_fold(0u64, |total, store| {
                total.checked_add(store.startup_recurrent_slot_bytes)
            })
            .expect("a load's startup recurrent slot bytes fit u64")
    }

    pub fn has_separate_recurrent_pool(&self) -> bool {
        self.stores.iter().any(|store| store.separate_recurrent_pool)
    }

    pub fn state_bytes(&self, rows: u64) -> u64 {
        self.history_state_bytes(rows)
            .checked_add(self.recurrent_state_bytes(rows))
            .expect("a load's state bytes fit u64")
    }
}

/// The rows a request's reservation holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestRows {
    window: u64,
    method: crate::PlannedMethod,
    limit: u64,
}

impl RequestRows {
    pub fn of(plan: &crate::planning::ExecutionPlan) -> Self {
        Self::from_plan_parts(
            plan.resources().target_state().context_rows,
            plan.policy().limits().max_launch_rows,
            plan.policy().method(),
        )
    }

    pub fn from_plan_parts(
        context_rows: usize,
        max_launch_rows: usize,
        method: crate::PlannedMethod,
    ) -> Self {
        Self {
            window: max_launch_rows as u64,
            method,
            limit: crate::domain::claimed_through(0, context_rows, method),
        }
    }

    pub fn opening(self, rows: u64) -> u64 {
        self.reach(crate::domain::claimed_through(
            0,
            usize::try_from(rows).expect("a request's rows fit usize"),
            self.method,
        ))
    }

    pub fn reach(self, through: u64) -> u64 {
        assert!(
            through <= self.limit,
            "invariant violated: a step reaches row {through}, past a request's {} rows",
            self.limit
        );
        through.saturating_add(self.window).min(self.limit)
    }
}

/// The bytes `need` takes: the single owner sizing any ML [`Need`].
pub fn size(shape: &LoadShape, need: &Need) -> u64 {
    match need {
        Need::Request { rows, .. } => shape.state_bytes(*rows),
        Need::LandingRows {
            rows, slot_bytes, ..
        } => rows
            .checked_mul(*slot_bytes)
            .expect("landing rows' bytes fit u64"),
        Need::BankFloor { bytes } | Need::RequestSlot { bytes } | Need::Grant { bytes, .. } => {
            *bytes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_memory::ledger::Ledgers;

    #[test]
    fn owner_tag_and_pool_id_round_trip_bijectively() {
        let ledgers = Ledgers::new();
        let owner = ledgers.mint_owner();

        let committed_cases = [
            CommittedKind::Device,
            CommittedKind::RequestSlot,
            CommittedKind::Landing,
            CommittedKind::Component,
            CommittedKind::Qualification,
            CommittedKind::Measurement,
            CommittedKind::Upload,
            CommittedKind::Outputs,
            CommittedKind::Arena,
            CommittedKind::BankFloor,
            CommittedKind::Grant(GrantRole::Measurement),
            CommittedKind::Grant(GrantRole::Tuning),
            CommittedKind::Scratch,
            CommittedKind::GroupClass,
            CommittedKind::Load,
            CommittedKind::StateTables,
            CommittedKind::Backing(PoolClass::HistoryState),
            CommittedKind::Backing(PoolClass::RecurrentState),
            CommittedKind::Backing(PoolClass::Records(0)),
            CommittedKind::Backing(PoolClass::Records(7)),
            CommittedKind::Absent(PoolClass::HistoryState),
            CommittedKind::Absent(PoolClass::Records(3)),
            CommittedKind::Request(RequestId(0)),
            CommittedKind::Request(RequestId(42)),
            CommittedKind::Request(RequestId((1u64 << 62) + 99)),
        ];
        for kind in committed_cases {
            let tag = kind.owner_tag(owner);
            assert_eq!(CommittedKind::from_owner_tag(tag), Some(kind));
            assert_eq!(CacheKind::from_owner_tag(tag), None);
        }

        for kind in CacheKind::ALL {
            let tag = kind.owner_tag(owner);
            assert_eq!(CacheKind::from_owner_tag(tag), Some(kind));
            assert_eq!(CommittedKind::from_owner_tag(tag), None);
            assert_eq!(CacheKind::from_reclaim_class(kind.reclaim_class()), Some(kind));
        }

        for pool in [
            PoolClass::HistoryState,
            PoolClass::RecurrentState,
            PoolClass::Records(0),
            PoolClass::Records(15),
        ] {
            let pid = pool.pool_id(owner);
            assert_eq!(PoolClass::from_pool_id(pid), Some(pool));
        }
    }
}
