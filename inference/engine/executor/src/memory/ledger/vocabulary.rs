//! What an entry is: its kinds, value and holding, and the needs a claim is
//! sized from.

use std::num::NonZeroU64;

use crate::operation::RequestId;
use crate::planning::BankTier;

/// What committed memory is held for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommittedKind {
    /// A request's state ([`Ledger::reserve`]): the rows it is about to
    /// write, reserved as it opens and extended ahead of its steps
    /// ([`Ledger::extend`]), so its rows draw within it and never wait on
    /// memory mid-launch.
    Request(RequestId),
    /// One request's opening reservation, held for the domain's life
    /// (`domain::request_slot_bytes`): what admission needs for one request
    /// to make progress, committed beside the weights so the bank never
    /// imports into it. Reservations draw on what it holds first and give
    /// it back as they drop; the load's first state slabs are granules
    /// within it.
    RequestSlot,
    /// A streamed tier's landing rows.
    Landing,
    /// An optional component's memory (a draft head, a vision encoder):
    /// its weights, imported after the load started, and what binding it
    /// and its pools hold, for as long as it is resident.
    Component,
    /// A program set's qualification fixtures, held while its preparation
    /// runs.
    Qualification,
    /// A measurement job's memory in this process (a tool's, a test's):
    /// its points' operands, backings and kernels, grown as it allocates
    /// them and held while its charges live
    /// ([`super::DeviceLedgers::measurement`]). A job in a process of its
    /// own is held room by its grant ([`GrantRole::Measurement`]).
    Measurement,
    /// An import's upload window, staged through host RAM where that is a
    /// store apart: held while the import runs.
    Upload,
    /// Retained launch outputs' slots, held while their pool keeps them.
    Outputs,
    /// The arena at load: workspace, pass buffers, graph slots, group
    /// classes.
    Arena,
    /// The expert bank's floor: one step's routed experts per layer.
    BankFloor,
    /// Room a process's own growth draws on beside the load: a measurement
    /// job's, in another process, or a search's heap in this one. Its
    /// process's footprint is credited against it at each reading, so its
    /// growth is never read as others' ([`GrantRole`]).
    Grant(GrantRole),
    /// A prompt group's scratch beyond the decode set the floor holds, from
    /// its open to its close: optional, taken only from what yields at once
    /// ([`Ledger::claim_units`]).
    Scratch,
    /// A prompt group's class beyond one place, from its open to its
    /// close: optional, as [`Self::Scratch`].
    GroupClass,
    /// What a load allocated as it started ([`Recorded`]), until the
    /// holdings that name it carve it out.
    Load,
    /// An allocation backed after it begins in its class's pool, allocated
    /// as its memory is backed and cache once it ends ([`Ledger::backing`]):
    /// a bank holding's growth or a host tier's backing to its load-time
    /// slots (records), a state store's slabs' growth (state).
    Backing(PoolClass),
    /// A granule pool's absent granule, of its class: zero, held by no slab,
    /// the one every free slot of the pool's stores names. Allocated as the
    /// pool opens, outside its blocks, and held for the pool's life
    /// ([`super::Ledger::pool_block`]): never a spare granule, as no claim
    /// can take it.
    Absent(PoolClass),
    /// The state stores' address tables, which the pool's granules are
    /// bound through: allocated as the stores are made, outside the pool,
    /// and held for the domain's life.
    StateTables,
    /// What a device holds of its own in the store: staging, contexts,
    /// streams ([`seismic::memory::Store::own`]).
    Device,
}

/// Whose growth a [`CommittedKind::Grant`] holds room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GrantRole {
    /// The service's measurement job, in a process of its own: its whole
    /// footprint is credited.
    Measurement,
    /// A search in this process: its footprint's growth since the grant's
    /// process was named is credited.
    Tuning,
}

/// What cache memory is held for. Cache fills all room no committed claim
/// holds, and yields to one, and to a real shortage
/// ([`Ledger::execute`]), the entry worth least per byte first
/// ([`Value`]); of equal worth, in this order, then the oldest first.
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

/// What a cache entry is worth per byte: the seconds of serving it saves
/// for each byte held. A prefix, the drafter or vision: the recompute
/// seconds the entry saves, times its uses since it was retained; the bank:
/// the read seconds its miss curve says its slots saved. No time decay.
/// Spare granules and idle graph slots are worth nothing. Finite and never
/// negative by construction, so it orders totally.
#[derive(Clone, Copy, Debug, Default)]
pub struct Value(f64);

impl Value {
    /// Nothing is lost when it goes.
    pub const NONE: Self = Self(0.0);

    /// `seconds` saved by holding `bytes`.
    ///
    /// # Panics
    /// Where `seconds` is negative or not finite.
    pub fn per_byte(seconds: f64, bytes: NonZeroU64) -> Self {
        assert!(seconds.is_finite() && seconds >= 0.0, "invariant violated: a cache holding saves {seconds} seconds");
        Self(seconds / bytes.get() as f64)
    }

    /// An entry of `bytes` whose recompute takes `seconds`, used `uses`
    /// times since it was retained.
    pub fn recompute(seconds: f64, uses: u64, bytes: NonZeroU64) -> Self {
        Self::per_byte(seconds * uses as f64, bytes)
    }

    /// Seconds saved per byte held.
    pub fn seconds_per_byte(self) -> f64 {
        self.0
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Value {}

impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Value {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// An entry's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holding {
    Committed(CommittedKind),
    Cache(CacheKind),
    /// One of the store's granule pools (§4.7), of its class: every block
    /// the backend allocates for it is charged here, once, and only here.
    /// Its `bytes` are the granules no holding of its class holds, which
    /// are spare cache ([`CacheKind::Spare`]); bank slots and KV slabs are
    /// holdings over the granules of their class's pool
    /// ([`Self::pool_class`]), allocated by it and never by their own
    /// entries.
    Pool(PoolClass),
}

/// The class of a store's granule pool, each pooled at its own granule
/// (§4.7): sequences' KV history slabs at the history page slab
/// (`HistoryState`), recurrent-state bank slabs at the recurrent bank granule
/// (`RecurrentState`), and each mesh rank's expert bank records at its record
/// slab (`Records(rank)`, with `rank == 0` for single-device loads). A store
/// holds at most one pool per `(class, rank)` slot.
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

    pub(super) fn is_state(self) -> bool {
        matches!(self, Self::HistoryState | Self::RecurrentState)
    }

    pub(super) fn is_records(self) -> bool {
        matches!(self, Self::Records(_))
    }
}

impl Holding {
    /// The default pool whose granules the holding lies in for rank 0: KV
    /// slabs (a request's reservation, the request slot, retained prefixes,
    /// spare state slabs) in `HistoryState` (entries in a dedicated recurrent
    /// pool carry a per-entry `PoolClass::RecurrentState` assignment in
    /// `State`), bank slots (the floor, landing rows, a growth's backing,
    /// slots above the floor) in `Records(0)`; a pool's own entry in itself.
    /// The pool's entry allocates them; moving one between holdings of one
    /// class moves only what is held.
    pub(super) fn pool_class(self) -> Option<PoolClass> {
        self.pool_class_for_rank(0)
    }

    /// The pool whose granules the holding lies in when owned by mesh `rank`.
    pub(super) fn pool_class_for_rank(self, rank: u32) -> Option<PoolClass> {
        match self {
            Self::Committed(CommittedKind::Request(_) | CommittedKind::RequestSlot) => Some(PoolClass::HistoryState),
            Self::Committed(CommittedKind::BankFloor | CommittedKind::Landing) => Some(PoolClass::Records(rank)),
            Self::Committed(CommittedKind::Backing(class)) => Some(class),
            Self::Committed(_) => None,
            Self::Cache(CacheKind::Spare | CacheKind::Prefix) => Some(PoolClass::HistoryState),
            Self::Cache(CacheKind::Bank | CacheKind::Table) => Some(PoolClass::Records(rank)),
            Self::Cache(_) => None,
            Self::Pool(class) => Some(class),
        }
    }

    /// Whether the holding lies in granules of one of its store's pools,
    /// other than a pool's own entry ([`Self::pool_class`]).
    pub(super) fn pooled(self) -> bool {
        !matches!(self, Self::Pool(_)) && self.pool_class().is_some()
    }
}

/// One holding of the process in one store: `bytes` held, `allocated` of
/// them allocated by Seismic through its entry ([`seismic::memory::Entry`]).
/// `allocated ≤ bytes` always, but for the pool's entry, which allocates
/// the granules every pooled holding holds; a pooled holding allocates
/// none of its own ([`Holding::Pool`] of its class). `releasing` is memory a cache
/// holding yielded that Seismic has not freed yet: allocated still, held
/// no more (for pooled cache, the pool's). A cache entry's `value` ranks
/// it ([`Value`]); a request's reservation is valued by its holder
/// ([`Reservation::value`]); any other committed entry's is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub holding: Holding,
    pub bytes: u64,
    pub allocated: u64,
    /// Of `allocated` and `releasing`, what the OS wires while the process
    /// holds it (`seismic::memory::Wiring::Wired`).
    pub wired: u64,
    pub releasing: u64,
    /// Of `releasing`, what claims took in process (`State::yields` with
    /// `taken == true`): tracked per-entry so freeing or reconciling one
    /// entry's `releasing` never disturbs another entry's `taken` vs `shed`
    /// accounting (`self.taken == sum(entry.releasing_taken)`).
    pub(super) releasing_taken: u64,
    /// Of what pooled cache yielded, what claims of the process took in
    /// process (`State::yields`): bytes they
    /// allocate only once the holder's granules free them, not yet read by
    /// the holder (`Cached::take_claimed`). A shortage's yield is none of it.
    pub claimed: u64,
    /// Non-shrinking reservation floor set by [`Claim::fit_allocated_with_reserve`]:
    /// `entry_freed` never shrinks `bytes` below `reserved_floor` while this
    /// committed claim lives, preventing reusable runtime-scratch reserves from
    /// evaporating across temporary frees and being stolen by background cache
    /// growth. Released whole when the claim drops. Always `<= bytes`, and `0`
    /// for unreserved claims and cache entries.
    pub reserved_floor: u64,
    pub value: Value,
}

// ---------------------------------------------------------------------------
// Needs, and the formulas that size them.
// ---------------------------------------------------------------------------

/// What committed memory is needed for, with the inputs its formula sizes
/// it from, or its bytes where its caller holds them. The one input to
/// [`Ledger::claim`], [`Ledger::reserve`] and [`Ledger::grant`]. The arena
/// is carved from what the load recorded allocating
/// ([`Recorded::claim_arena`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Need {
    /// The state `sequence`'s history of `rows` rows takes
    /// ([`LoadShape::state_bytes`]): what its reservation holds
    /// ([`RequestRows`]).
    Request { sequence: RequestId, rows: u64 },
    /// A streamed tier's landing rows, at load, of `slot_bytes` each.
    LandingRows { tier: BankTier, rows: u64, slot_bytes: u64 },
    /// A bank holding's floor, at load: the bank plan's charge at it, which
    /// plan and assessment size the bank by too.
    BankFloor { bytes: u64 },
    /// One request's opening reservation, at load
    /// ([`CommittedKind::RequestSlot`]).
    RequestSlot { bytes: u64 },
    /// Room for a process's growth beside the load, as its holder declares it
    /// ([`CommittedKind::Grant`]).
    Grant { role: GrantRole, bytes: u64 },
}

impl Need {
    /// The kind a claim for this need holds.
    pub fn kind(&self) -> CommittedKind {
        match self {
            Self::Request { sequence, .. } => CommittedKind::Request(*sequence),
            Self::LandingRows { .. } => CommittedKind::Landing,
            Self::BankFloor { .. } => CommittedKind::BankFloor,
            Self::RequestSlot { .. } => CommittedKind::RequestSlot,
            Self::Grant { role, .. } => CommittedKind::Grant(*role),
        }
    }
}

/// The header-derived inputs a load's needs are sized from: each of its
/// state stores' shape. Never planner objects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadShape {
    pub stores: Vec<StoreShape>,
}

/// One state store's history domains and recurrent bank shape, the context and
/// largest advance the store lays their pages out at, and the granule(s) it
/// backs them in, a slab a granule
/// ([`magnitude_state::HistoryDomainLayout::geometry`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreShape {
    pub domains: Vec<magnitude_state::HistoryDomainLayout>,
    pub context: usize,
    pub max_advance: usize,
    pub granule: u64,
    /// Granule size (bytes) of the pool backing recurrent state banks, or `0`
    /// when this store has no recurrent components.
    pub recurrent_bank_granule: u64,
    /// Number of recurrent banks packed per slab (`0` when this store has no
    /// recurrent components).
    pub recurrent_banks_per_slab: u32,
    /// Whether recurrent bank slabs live in their own
    /// [`PoolClass::RecurrentState`] pool (`state.recurrent_granule.is_some()`).
    pub separate_recurrent_pool: bool,
    /// Startup recurrent bank slab charge (whole recurrent pool blocks when
    /// `separate_recurrent_pool` is true, else `0`): the recurrent portion of
    /// [`CommittedKind::RequestSlot`].
    pub startup_recurrent_slot_bytes: u64,
}

impl StoreShape {
    /// The shape of the state store `state` plans. The one way a store's
    /// shape is built.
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

    /// A test's store of `domains` backed a page a granule, so its slabs
    /// are its pages.
    #[cfg(test)]
    pub(crate) fn paged(domains: Vec<magnitude_state::HistoryDomainLayout>, context: usize, max_advance: usize) -> Self {
        let pages = domains[0].pages(&domains, context, max_advance).expect("the pages");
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

    /// The history slabs `sequences` histories of `depth` rows take in this
    /// store ([`magnitude_state::state_bytes`]), excluding recurrent banks.
    pub fn history_state_bytes(&self, sequences: u64, depth: u64) -> Result<u64, magnitude_state::Error> {
        magnitude_state::state_bytes(&self.domains, self.context, self.max_advance, self.granule, sequences, depth)
    }

    /// The recurrent bank slabs `sequences` live sequences at `depth` rows
    /// occupy in this store (`0` when `sequences == 0`, `depth == 0`, or the
    /// store has no recurrent components).
    pub fn recurrent_state_bytes(&self, sequences: u64, depth: u64) -> u64 {
        if sequences == 0 || depth == 0 || self.recurrent_bank_granule == 0 {
            return 0;
        }
        let per_slab = u64::from(self.recurrent_banks_per_slab.max(1));
        let slabs = if per_slab == 1 {
            // Bank 0 (`ZERO_SEED_BANK`) is unbacked; each active sequence
            // occupies one writable recurrent bank slab.
            sequences
        } else {
            sequences.div_ceil(per_slab)
        };
        slabs
            .checked_mul(self.recurrent_bank_granule)
            .expect("a store's recurrent state bytes fit u64")
    }

    /// The total state (`history_state_bytes + recurrent_state_bytes`)
    /// `sequences` histories of `depth` rows take in this store, in its slabs.
    pub fn state_bytes(&self, sequences: u64, depth: u64) -> Result<u64, magnitude_state::Error> {
        let history = self.history_state_bytes(sequences, depth)?;
        let recurrent = self.recurrent_state_bytes(sequences, depth);
        Ok(history.checked_add(recurrent).expect("a store's state bytes fit u64"))
    }
}

impl LoadShape {
    /// The shape of the load `plan` places ([`Self::of_states`]). The one
    /// way a load's shape is built.
    pub fn of(plan: &crate::planning::ExecutionPlan) -> Self {
        Self::of_states(plan.resources().target_state(), plan.resources().head_state())
    }

    /// The history domains and recurrent bank shape of every state store a load
    /// holds: the target's, and its drafter's own where it keeps one (an MTP or
    /// draft head of its own history). A sequence's rows advance both, so its
    /// state claim holds both; state no claim holds is memory the ledger
    /// cannot see.
    pub fn of_states(target: &crate::StateStorePlan, head: Option<&crate::StateStorePlan>) -> Self {
        Self { stores: std::iter::once(target).chain(head).map(StoreShape::of).collect() }
    }

    /// The history slabs one sequence of `rows` rows occupies across the load's
    /// stores ([`StoreShape::history_state_bytes`]), excluding recurrent banks.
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

    /// The recurrent bank slabs one sequence of `rows` rows occupies across the
    /// load's stores ([`StoreShape::recurrent_state_bytes`]).
    pub fn recurrent_state_bytes(&self, rows: u64) -> u64 {
        self.stores
            .iter()
            .try_fold(0u64, |total, store| total.checked_add(store.recurrent_state_bytes(1, rows)))
            .expect("a load's recurrent state bytes fit u64")
    }

    /// The recurrent bank slabs backed by a dedicated
    /// [`PoolClass::RecurrentState`] pool for one sequence of `rows` rows.
    pub fn separate_recurrent_state_bytes(&self, rows: u64) -> u64 {
        self.stores
            .iter()
            .filter(|store| store.separate_recurrent_pool)
            .try_fold(0u64, |total, store| total.checked_add(store.recurrent_state_bytes(1, rows)))
            .expect("a load's separate recurrent state bytes fit u64")
    }

    /// Startup recurrent bank slab charge (whole recurrent pool blocks) across
    /// stores with a dedicated [`PoolClass::RecurrentState`] pool.
    pub fn startup_recurrent_slot_bytes(&self) -> u64 {
        self.stores
            .iter()
            .filter(|store| store.separate_recurrent_pool)
            .try_fold(0u64, |total, store| total.checked_add(store.startup_recurrent_slot_bytes))
            .expect("a load's startup recurrent slot bytes fit u64")
    }

    /// Whether any state store of this load opens a dedicated
    /// [`PoolClass::RecurrentState`] pool.
    pub fn has_separate_recurrent_pool(&self) -> bool {
        self.stores.iter().any(|store| store.separate_recurrent_pool)
    }

    /// The total state (KV history slabs + recurrent bank slabs) one sequence
    /// of `rows` rows occupies across the load's stores, in the slabs each
    /// store backs it in: the target's, and its drafter's own where it keeps
    /// one. What a request's reservation holds is then what backing its rows
    /// and recurrent state allocates, never less.
    ///
    /// # Panics
    /// Where a store's history domains do not size it: a load's domains
    /// size every history it admits.
    pub fn state_bytes(&self, rows: u64) -> u64 {
        self.history_state_bytes(rows)
            .checked_add(self.recurrent_state_bytes(rows))
            .expect("a load's state bytes fit u64")
    }
}

/// The rows a request's reservation holds, the one rule for them: a
/// launch's rows ahead of what it writes (`window`, the plan's
/// `max_launch_rows`), within its served context and the most speculative
/// rows its drafter adds past it (`limit`). Their bytes are
/// [`LoadShape::state_bytes`]'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestRows {
    window: u64,
    method: crate::PlannedMethod,
    limit: u64,
}

impl RequestRows {
    /// The rule of the load `plan` places.
    pub fn of(plan: &crate::planning::ExecutionPlan) -> Self {
        Self::from_plan_parts(
            plan.resources().target_state().context_rows,
            plan.policy().limits().max_launch_rows,
            plan.policy().method(),
        )
    }

    /// The rule from a plan's context limit, maximum launch rows, and method:
    /// the single owner shared by [`crate::planning::StateResourcePlan::request_slot_bytes`]
    /// and runtime [`Self::of`].
    pub fn from_plan_parts(context_rows: usize, max_launch_rows: usize, method: crate::PlannedMethod) -> Self {
        Self {
            window: max_launch_rows as u64,
            method,
            limit: crate::domain::claimed_through(0, context_rows, method),
        }
    }

    /// What a request about to write `rows` rows opens holding: those, its
    /// drafter's rows past them ([`crate::domain::claimed_through`]) and a
    /// launch's rows ahead.
    pub fn opening(self, rows: u64) -> u64 {
        self.reach(crate::domain::claimed_through(0, usize::try_from(rows).expect("a request's rows fit usize"), self.method))
    }

    /// What a request whose step reaches row `through`
    /// ([`crate::domain::claimed_through`]) holds once it is extended: a
    /// launch's rows ahead, within its limit.
    ///
    /// # Panics
    /// Where `through` is past the limit: no step writes past the context.
    pub fn reach(self, through: u64) -> u64 {
        assert!(through <= self.limit, "invariant violated: a step reaches row {through}, past a request's {} rows", self.limit);
        through.saturating_add(self.window).min(self.limit)
    }
}

/// The bytes `need` takes: the one place any need's bytes come from. State
/// rows by the slabs they are backed in ([`LoadShape::state_bytes`]); the rest as
/// their callers hold them.
pub(super) fn size(shape: &LoadShape, need: &Need) -> u64 {
    match need {
        Need::Request { rows, .. } => shape.state_bytes(*rows),
        Need::LandingRows { rows, slot_bytes, .. } => rows.checked_mul(*slot_bytes).expect("landing rows' bytes fit u64"),
        Need::BankFloor { bytes } | Need::RequestSlot { bytes } | Need::Grant { bytes, .. } => *bytes,
    }
}

impl CacheKind {
    /// In declaration order, which [`Self::index`] counts.
    pub(super) const ALL: [Self; 7] = [Self::Spare, Self::GraphSlots, Self::Table, Self::Bank, Self::Prefix, Self::Drafter, Self::Vision];

    /// Whether its holder measures what it is worth ([`Value`]): spare
    /// granules are worth nothing.
    pub(super) fn valued(self) -> bool {
        self != Self::Spare
    }

    pub(super) const fn index(self) -> usize {
        self as usize
    }
}
