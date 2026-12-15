//! Multi-store + multi-constraint admission, ONE shared pure evaluator for
//! [`preview`] and [`StoreGroupLedgers::admit`], [`LocalReclaimer`], and
//! synchronous out-of-lock reclaim orchestration.
//!
//! Core invariants:
//! - ONE pure evaluator ([`evaluate_intent`]) tracks residual balances per
//!   store, per constraint, per pool spare, per guarantee, and per reclaim
//!   candidate — shared by both out-of-lock [`preview`] and lock-held
//!   [`StoreGroupLedgers::admit`] / [`Ledger::admit`].
//! - Mandatory [`ConstraintId`] membership is derived centrally from each
//!   requirement's path/allocation constraints + store identity, and enforced
//!   against the ONE owning [`Ledgers`] authority (even for single-store
//!   admissions and grants).
//! - All verdicts are 100% order-independent (accumulating residual balances
//!   per store, per pool, per guarantee, and per constraint before checking
//!   feasibility).
//! - Backed [`CacheReclaimer`] callbacks are NEVER invoked under store locks,
//!   actual freed bytes are reconciled strictly from real `Entry`/`State`
//!   transitions, and zero-progress reclaimers are immediately marked
//!   exhausted (never spinning).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use seismic_topology::{ConstraintId, StoreIdentity};

use super::changes::Claiming;
use super::charges::{Holder, Ledger};
use super::claims::{Claim, GroupedClaim, PoolDraw};
use super::estimate::StoreEstimate;
use super::registry::{ConstraintSnapshot, LedgersInner, StoreGroupLedgers};
use super::relief::{cache_entry_allowed, guarantee_allowed, ReliefOffer, WakeToken};
use super::state::{
    CacheReclaimer, EntryBehavior, EntryClass, EntryId, GuaranteeId, Locked, OwnerId, OwnerTag,
    PoolId, Reclaim, ReclaimClass, ReclaimError, ReclaimOutcome, ReliefBoundary, State, Store,
    Value,
};
use super::view::StoreSnapshot;

type LocalReclaimFn = Rc<dyn Fn(u64, ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError>>;

static NEXT_LOCAL_RECLAIMER: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static LOCAL_RECLAIMERS: RefCell<HashMap<u64, LocalReclaimFn>> = RefCell::new(HashMap::new());
}

/// A `Send + Sync` handle to an owner-thread-affine synchronous
/// [`CacheReclaimer`] (zero `unsafe`).
pub struct LocalReclaimer {
    token: u64,
    owner_thread: std::thread::ThreadId,
}

impl LocalReclaimer {
    pub fn new(
        reclaim: impl Fn(u64, ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> + 'static,
    ) -> Arc<Self> {
        let token = NEXT_LOCAL_RECLAIMER.fetch_add(1, Ordering::Relaxed);
        let owner_thread = std::thread::current().id();
        let func: LocalReclaimFn = Rc::new(reclaim);
        LOCAL_RECLAIMERS.with(|map| {
            map.borrow_mut().insert(token, func);
        });
        Arc::new(Self {
            token,
            owner_thread,
        })
    }

    pub fn revoke(&self) {
        if std::thread::current().id() == self.owner_thread {
            let _ = LOCAL_RECLAIMERS.try_with(|map| {
                map.borrow_mut().remove(&self.token);
            });
        }
    }
}

impl Drop for LocalReclaimer {
    fn drop(&mut self) {
        self.revoke();
    }
}

impl CacheReclaimer for LocalReclaimer {
    fn reclaim(
        &self,
        need: u64,
        boundary: ReliefBoundary,
    ) -> Result<ReclaimOutcome, ReclaimError> {
        if boundary == ReliefBoundary::InFlight
            || std::thread::current().id() != self.owner_thread
        {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let func = LOCAL_RECLAIMERS.with(|map| map.borrow().get(&self.token).cloned());
        let Some(func) = func else {
            return Ok(ReclaimOutcome::AtFloor);
        };
        func(need, boundary)
    }
}

/// A claim refused outright: `store` (and optionally shared `constraint`) is
/// `over` bytes short of `required`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Short {
    pub store: StoreIdentity,
    pub constraint: Option<ConstraintId>,
    pub required: u64,
    pub over: u64,
}

impl Short {
    pub fn available(&self) -> u64 {
        self.required.saturating_sub(self.over)
    }
}

/// Which store budget ceiling an admission requirement enforces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AdmitBudget {
    /// Full store budget (`StoreEstimate::budget()`).
    #[default]
    Store,
    /// Elastic cache ceiling (`StoreEstimate::elastic_budget()`).
    Elastic,
    /// Immediate non-swapping ceiling on elastic-immediate stores
    /// (`StoreEstimate::immediate_budget()`), or full store budget elsewhere.
    Immediate,
    /// Pinned host ceiling (`StoreEstimate::pinned_budget()`).
    Pinned,
}

/// One store's requirement inside an [`AdmitIntent`].
#[derive(Clone, Debug)]
pub struct StoreRequirement {
    pub store: StoreIdentity,
    pub tag: OwnerTag,
    pub bytes: u64,
    pub pool_draws: Vec<PoolDraw>,
    /// Applicable [`ConstraintId`]s for this allocation's access path and
    /// wiring/commit kind (e.g. `DiscreteHostAperture(phys)` for a GPU host
    /// aperture, `ProcessCommit` for WDDM VRAM). `ConstraintId::HostRam` is
    /// always derived centrally whenever `store == StoreIdentity::HostRam`.
    pub constraints: BTreeSet<ConstraintId>,
    pub behavior: EntryBehavior,
    pub budget: AdmitBudget,
    pub within_boundary: bool,
    pub allow_guarantee: bool,
    pub exact_alloc: Option<u64>,
    /// Optional coverage lent from existing guarantees `(guarantee, pool, bytes)`.
    /// Supports borrowing across multiple pools (e.g. `HistoryState` + `RecurrentState`)
    /// under one grouped transaction. Cross-owner guarantees strictly require a
    /// matching [`ReliefOffer`].
    pub lend_from: Vec<(GuaranteeId, PoolId, u64)>,
}

impl StoreRequirement {
    /// Convenience constructor for a standard non-pooled committed claim.
    pub fn committed(store: StoreIdentity, tag: OwnerTag, bytes: u64) -> Self {
        Self {
            store,
            tag,
            bytes,
            pool_draws: Vec::new(),
            constraints: BTreeSet::new(),
            behavior: EntryBehavior::for_class(EntryClass::Committed(tag)),
            budget: AdmitBudget::Store,
            within_boundary: false,
            allow_guarantee: true,
            exact_alloc: None,
            lend_from: Vec::new(),
        }
    }

    /// Attach path/allocation-kind constraints to this requirement.
    pub fn with_constraints(
        mut self,
        constraints: impl IntoIterator<Item = ConstraintId>,
    ) -> Self {
        self.constraints.extend(constraints);
        self
    }

    /// Derive the mandatory constraint set for this requirement centrally:
    /// always includes `ConstraintId::HostRam` for `StoreIdentity::HostRam`,
    /// combined with the requirement's explicit path/allocation constraints.
    pub fn effective_constraints(&self) -> BTreeSet<ConstraintId> {
        let mut set = self.constraints.clone();
        if self.store == StoreIdentity::HostRam {
            set.insert(ConstraintId::HostRam);
        }
        set
    }
}

/// Complete multi-store, multi-constraint admission intent.
#[derive(Clone, Debug)]
pub struct AdmitIntent {
    pub caller: OwnerId,
    pub requirements: Vec<StoreRequirement>,
    pub boundary: ReliefBoundary,
    pub offers: Vec<ReliefOffer>,
    pub exclude_classes: BTreeSet<ReclaimClass>,
    pub exclude_entries: BTreeSet<EntryId>,
    /// Optional preview-only pinned store estimates (used exclusively by pure
    /// out-of-lock [`preview`]). Commit ([`StoreGroupLedgers::admit`] /
    /// [`Ledger::admit`]) ALWAYS revalidates against each store's **live**
    /// folded reading and live shared constraint limits so a stale positive
    /// preview can never authorize commit after a tighter reading arrives.
    pub at: BTreeMap<StoreIdentity, StoreEstimate>,
}

impl AdmitIntent {
    pub fn new(caller: OwnerId, requirements: Vec<StoreRequirement>) -> Self {
        Self {
            caller,
            requirements,
            boundary: ReliefBoundary::Idle,
            offers: Vec::new(),
            exclude_classes: BTreeSet::new(),
            exclude_entries: BTreeSet::new(),
            at: BTreeMap::new(),
        }
    }
}

/// Outcome of [`StoreGroupLedgers::admit`] or [`Ledger::admit`].
pub enum AdmitOutcome {
    /// All store and constraint requirements were admitted atomically.
    Admitted(GroupedClaim),
    /// Admission cannot be satisfied even after all eligible relief; nothing
    /// was committed.
    Short(Short),
    /// Synchronous reclaim encountered fenced retirement still in flight;
    /// nothing was committed and caller may wait on [`WakeToken`] before
    /// retrying.
    Pending(WakeToken),
}

/// Pure out-of-lock admission preview outcome from [`preview`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreviewOutcome {
    /// Intent is feasible; `reclaim_needed` gives per-store bytes that must be
    /// reclaimed, and `planned_candidates` lists candidate entries in eviction
    /// order `(Value, ReclaimClass, EntryId)`.
    Fits {
        reclaim_needed: BTreeMap<StoreIdentity, u64>,
        planned_candidates: BTreeMap<StoreIdentity, Vec<(EntryId, u64)>>,
    },
    /// Intent cannot be satisfied on the given snapshots.
    Short(Short),
}

// ---------------------------------------------------------------------------
// ONE unified pure evaluator shared by `preview` and `admit`
// ---------------------------------------------------------------------------

struct EvalCandidate {
    value: Value,
    class: ReclaimClass,
    id: EntryId,
    remaining_bytes: u64,
    remaining_releasing: u64,
    constraints: BTreeSet<ConstraintId>,
    is_backed: bool,
}

struct EvalStore {
    budget_store: u64,
    budget_elastic: u64,
    budget_immediate: u64,
    budget_pinned: u64,
    held_now: u64,
    allocated: u64,
    credited: u64,
    shed: u64,
    guarantee: u64,
    cap: Option<u64>,
    reclaimed: u64,
    spare_by_pool: BTreeMap<PoolId, u64>,
    guarantees: BTreeMap<(GuaranteeId, PoolId), (OwnerId, u64)>,
    candidates: Vec<EvalCandidate>,
}

impl EvalStore {
    fn budget_for(&self, kind: AdmitBudget) -> u64 {
        match kind {
            AdmitBudget::Store => self.budget_store,
            AdmitBudget::Elastic => self.budget_elastic,
            AdmitBudget::Immediate => self.budget_immediate,
            AdmitBudget::Pinned => self.budget_pinned,
        }
    }
}

struct EvalConstraint {
    limit: Option<u64>,
    held: u64,
}

struct EvalView {
    stores: BTreeMap<StoreIdentity, EvalStore>,
    constraints: BTreeMap<ConstraintId, EvalConstraint>,
}

struct BackedReclaimRequest {
    store_id: StoreIdentity,
    entry_id: EntryId,
    need: u64,
}

enum EvalVerdict {
    Fits {
        reclaim_needed: BTreeMap<StoreIdentity, u64>,
        planned_candidates: BTreeMap<StoreIdentity, Vec<(EntryId, u64)>>,
        unbacked_yields: BTreeMap<StoreIdentity, Vec<(EntryId, u64)>>,
    },
    NeedsBacked {
        first: BackedReclaimRequest,
        reclaim_needed: BTreeMap<StoreIdentity, u64>,
        planned_candidates: BTreeMap<StoreIdentity, Vec<(EntryId, u64)>>,
    },
    Short(Short),
}

/// ONE pure, order-independent evaluator shared by [`preview`] and
/// [`StoreGroupLedgers::admit`].
///
/// Accumulates residual balances per store, per constraint, per pool spare,
/// per guarantee, and per reclaim candidate so multiple requirements against
/// the same store/pool/guarantee/constraint never double-spend and produce the
/// exact same verdict regardless of requirement order.
fn evaluate_intent(view: &mut EvalView, intent: &AdmitIntent) -> EvalVerdict {
    // 1. Validate & accumulate all guarantee lends (order-independent).
    let mut lent_totals: BTreeMap<(GuaranteeId, PoolId), (u64, u64)> = BTreeMap::new();
    for req in &intent.requirements {
        if !view.stores.contains_key(&req.store) {
            return EvalVerdict::Short(Short {
                store: req.store.clone(),
                constraint: None,
                required: req.bytes,
                over: req.bytes,
            });
        }
        // Validate `pool_draws` sum == `req.bytes` (when non-empty) and
        // `lend_from ⊆ pool_draws` (and total lent <= req.bytes) before commit
        // so `State::insert_with_constraints` / `State::lend_from` never panic
        // mid-commit on malformed requirements.
        let mut draws_by_pool: BTreeMap<PoolId, u64> = BTreeMap::new();
        if !req.pool_draws.is_empty() {
            let mut draw_sum = 0u64;
            for draw in &req.pool_draws {
                let Some(next) = draw_sum.checked_add(draw.bytes) else {
                    return EvalVerdict::Short(Short {
                        store: req.store.clone(),
                        constraint: None,
                        required: req.bytes,
                        over: req.bytes,
                    });
                };
                draw_sum = next;
                let entry = draws_by_pool.entry(draw.pool).or_default();
                *entry = entry.saturating_add(draw.bytes);
            }
            if draw_sum != req.bytes {
                return EvalVerdict::Short(Short {
                    store: req.store.clone(),
                    constraint: None,
                    required: req.bytes,
                    over: req.bytes.abs_diff(draw_sum).max(1),
                });
            }
        }
        let mut req_lent_total = 0u64;
        let mut req_lent_by_pool: BTreeMap<PoolId, u64> = BTreeMap::new();
        for &(ref guarantee, pool_id, amount) in &req.lend_from {
            if amount == 0 {
                continue;
            }
            if guarantee.store() != &req.store {
                return EvalVerdict::Short(Short {
                    store: req.store.clone(),
                    constraint: None,
                    required: req.bytes,
                    over: amount,
                });
            }
            let Some(next_total) = req_lent_total.checked_add(amount) else {
                return EvalVerdict::Short(Short {
                    store: req.store.clone(),
                    constraint: None,
                    required: req.bytes,
                    over: amount,
                });
            };
            req_lent_total = next_total;
            let pool_lent = req_lent_by_pool.entry(pool_id).or_default();
            *pool_lent = pool_lent.saturating_add(amount);
            let entry = lent_totals
                .entry((guarantee.clone(), pool_id))
                .or_insert((0, 0));
            entry.0 = entry.0.saturating_add(amount);
            entry.1 = entry.1.saturating_add(req.bytes);
        }
        if req_lent_total > req.bytes {
            return EvalVerdict::Short(Short {
                store: req.store.clone(),
                constraint: None,
                required: req.bytes,
                over: req_lent_total - req.bytes,
            });
        }
        for (pool_id, lent_amt) in &req_lent_by_pool {
            let drawn = draws_by_pool.get(pool_id).copied().unwrap_or(0);
            if *lent_amt > drawn {
                return EvalVerdict::Short(Short {
                    store: req.store.clone(),
                    constraint: None,
                    required: req.bytes,
                    over: *lent_amt - drawn,
                });
            }
        }
    }
    for ((guarantee, pool_id), (total_draw, total_req)) in &lent_totals {
        let store_id = guarantee.store();
        let store = &mut view.stores.get_mut(store_id).expect("checked above");
        let Some((g_owner, g_avail)) = store.guarantees.get_mut(&(guarantee.clone(), *pool_id))
        else {
            return EvalVerdict::Short(Short {
                store: store_id.clone(),
                constraint: None,
                required: *total_req,
                over: *total_draw,
            });
        };
        if !guarantee_allowed(intent.caller, *g_owner, guarantee, &intent.offers) {
            return EvalVerdict::Short(Short {
                store: store_id.clone(),
                constraint: None,
                required: *total_req,
                over: *total_draw,
            });
        }
        if *g_avail < *total_draw {
            return EvalVerdict::Short(Short {
                store: store_id.clone(),
                constraint: None,
                required: *total_req,
                over: *total_draw - *g_avail,
            });
        }
        *g_avail -= *total_draw;
    }

    // 2. Accumulate per-store demand & per-constraint demand (deducting pool
    //    spare monotonically without double-spending).
    struct StoreDemand {
        total_required: u64,
        external: u64,
        alloc_needed: u64,
        has_exact_alloc: bool,
        within_boundary: bool,
        allow_guarantee: bool,
        strictest_budget: u64,
    }
    let mut store_demands: BTreeMap<StoreIdentity, StoreDemand> = BTreeMap::new();
    let mut constraint_added: BTreeMap<ConstraintId, (u64, StoreIdentity)> = BTreeMap::new();

    // Sort requirement indices by canonical (store, tag, bytes) so pool spare
    // deduction and constraint accumulation are 100% order-independent.
    let mut req_indices: Vec<usize> = (0..intent.requirements.len()).collect();
    req_indices.sort_by(|&a, &b| {
        let ra = &intent.requirements[a];
        let rb = &intent.requirements[b];
        ra.store
            .cmp(&rb.store)
            .then_with(|| ra.tag.cmp(&rb.tag))
            .then_with(|| ra.bytes.cmp(&rb.bytes))
    });

    for idx in req_indices {
        let req = &intent.requirements[idx];
        let store = view.stores.get_mut(&req.store).expect("checked above");
        let lent: u64 = req
            .lend_from
            .iter()
            .fold(0u64, |acc, (_, _, amt)| acc.saturating_add(*amt));
        let net_new = req.bytes.saturating_sub(lent);

        // Logical draws always consume existing spare first. An exact
        // allocation is checked independently against physical room below.
        let spare_cover: u64 = {
            let mut covered = 0u64;
            let mut lent_by_pool: BTreeMap<PoolId, u64> = BTreeMap::new();
            for &(_, p, amt) in &req.lend_from {
                *lent_by_pool.entry(p).or_default() += amt;
            }
            for draw in &req.pool_draws {
                let mut draw_bytes = draw.bytes;
                if let Some(rem) = lent_by_pool.get_mut(&draw.pool) {
                    let sub = draw_bytes.min(*rem);
                    draw_bytes -= sub;
                    *rem -= sub;
                }
                if draw_bytes == 0 {
                    continue;
                }
                if let Some(spare) = store.spare_by_pool.get_mut(&draw.pool) {
                    let take = (*spare).min(draw_bytes);
                    *spare -= take;
                    covered = covered.saturating_add(take);
                }
            }
            covered
        };
        let external = net_new.saturating_sub(spare_cover);
        let req_budget = store.budget_for(req.budget);

        let entry = store_demands
            .entry(req.store.clone())
            .or_insert_with(|| StoreDemand {
                total_required: 0,
                external: 0,
                alloc_needed: 0,
                has_exact_alloc: false,
                within_boundary: false,
                allow_guarantee: true,
                strictest_budget: req_budget,
            });
        entry.total_required = entry.total_required.saturating_add(req.bytes);
        entry.external = entry.external.saturating_add(external);
        entry.alloc_needed = entry
            .alloc_needed
            .saturating_add(req.exact_alloc.unwrap_or(external));
        entry.has_exact_alloc |= req.exact_alloc.is_some();
        entry.within_boundary |= req.within_boundary;
        entry.allow_guarantee &= req.allow_guarantee;
        entry.strictest_budget = entry.strictest_budget.min(req_budget);

        for cid in req.effective_constraints() {
            let c = constraint_added
                .entry(cid)
                .or_insert_with(|| (0, req.store.clone()));
            c.0 = c.0.saturating_add(external);
        }
    }

    // 3. Evaluate per-store feasibility in canonical StoreIdentity order.
    let mut reclaim_needed: BTreeMap<StoreIdentity, u64> = BTreeMap::new();
    let mut planned_candidates: BTreeMap<StoreIdentity, Vec<(EntryId, u64)>> = BTreeMap::new();
    let mut unbacked_yields: BTreeMap<StoreIdentity, Vec<(EntryId, u64)>> = BTreeMap::new();
    let mut first_backed: Option<BackedReclaimRequest> = None;

    for (store_id, demand) in &store_demands {
        if demand.external == 0 && !demand.has_exact_alloc {
            continue;
        }
        let store = view.stores.get_mut(store_id).expect("checked above");
        let budget = demand.strictest_budget;
        let held_now = store.held_now;
        let free = budget.saturating_sub(held_now);
        let beside = {
            let raw = free
                .saturating_sub(store.guarantee)
                .saturating_add(store.reclaimed)
                .min(free);
            if demand.within_boundary {
                store
                    .cap
                    .map_or(raw, |cap| raw.min(cap.saturating_sub(held_now)))
            } else {
                raw
            }
        };
        let need_alloc = store
            .allocated
            .saturating_add(store.credited)
            .saturating_add(demand.alloc_needed)
            .saturating_sub(budget);
        let need_budget_ext = held_now
            .saturating_add(demand.external)
            .saturating_sub(budget);
        let need_budget_alloc = if demand.has_exact_alloc {
            need_budget_ext
        } else {
            held_now
                .saturating_add(demand.alloc_needed)
                .saturating_sub(budget)
        };
        let need_cap = if demand.within_boundary {
            store.cap.map_or(0, |cap| {
                held_now.saturating_add(demand.external).saturating_sub(cap)
            })
        } else {
            0
        };

        let reclaimable_room: u64 = store.candidates.iter().map(|c| c.remaining_bytes).sum();
        let reclaimable_shed: u64 = store
            .candidates
            .iter()
            .map(|c| c.remaining_releasing)
            .sum::<u64>()
            .min(store.shed);
        let max_reclaimable = reclaimable_room.saturating_add(reclaimable_shed);
        let min_need_held = if demand.allow_guarantee {
            need_budget_ext
        } else {
            demand.external.saturating_sub(beside).max(need_budget_ext)
        }
        .max(need_cap);

        if min_need_held > max_reclaimable {
            return EvalVerdict::Short(Short {
                store: store_id.clone(),
                constraint: None,
                required: demand.total_required,
                over: min_need_held - max_reclaimable,
            });
        }

        let need_room = demand
            .external
            .saturating_sub(beside)
            .max(need_budget_alloc)
            .max(need_cap);
        let need_reclaim = need_room.max(need_alloc);

        if need_reclaim > 0 {
            // Physical allocation pressure (`need_alloc`) can only be relieved
            // by backed reclaimers; verify total backed capacity up front.
            let backed_avail: u64 = store
                .candidates
                .iter()
                .filter(|c| c.is_backed)
                .fold(0u64, |acc, c| {
                    acc.saturating_add(c.remaining_bytes)
                        .saturating_add(c.remaining_releasing)
                });
            if need_alloc > backed_avail {
                return EvalVerdict::Short(Short {
                    store: store_id.clone(),
                    constraint: None,
                    required: demand.total_required,
                    over: need_alloc - backed_avail,
                });
            }

            reclaim_needed.insert(store_id.clone(), need_reclaim);
            let planned = planned_candidates.entry(store_id.clone()).or_default();
            let yields = unbacked_yields.entry(store_id.clone()).or_default();
            let mut rem_room = need_room;
            let mut rem_alloc = need_alloc;

            // Walk candidates strictly in `(Value, ReclaimClass, EntryId)` order.
            for cand in &mut store.candidates {
                if rem_room == 0 && rem_alloc == 0 {
                    break;
                }
                if cand.is_backed {
                    let avail_total = cand
                        .remaining_bytes
                        .saturating_add(cand.remaining_releasing);
                    if avail_total == 0 {
                        continue;
                    }
                    let need_here = rem_room.max(rem_alloc);
                    if first_backed.is_none() {
                        first_backed = Some(BackedReclaimRequest {
                            store_id: store_id.clone(),
                            entry_id: cand.id,
                            need: need_here,
                        });
                    }
                    let take_bytes = cand.remaining_bytes.min(need_here);
                    if take_bytes > 0 {
                        cand.remaining_bytes -= take_bytes;
                        store.held_now = store.held_now.saturating_sub(take_bytes);
                        for cid in &cand.constraints {
                            if let Some(cs) = view.constraints.get_mut(cid) {
                                cs.held = cs.held.saturating_sub(take_bytes);
                            }
                        }
                        rem_room = rem_room.saturating_sub(take_bytes);
                    }
                    let take_releasing = cand
                        .remaining_releasing
                        .min(need_here.saturating_sub(take_bytes));
                    if take_releasing > 0 {
                        cand.remaining_releasing -= take_releasing;
                    }
                    let total_taken = take_bytes.saturating_add(take_releasing);
                    rem_alloc = rem_alloc.saturating_sub(total_taken);
                    if total_taken > 0 {
                        planned.push((cand.id, total_taken));
                    }
                } else {
                    if rem_room == 0 || cand.remaining_bytes == 0 {
                        continue;
                    }
                    let take = cand.remaining_bytes.min(rem_room);
                    cand.remaining_bytes -= take;
                    store.held_now = store.held_now.saturating_sub(take);
                    for cid in &cand.constraints {
                        if let Some(cs) = view.constraints.get_mut(cid) {
                            cs.held = cs.held.saturating_sub(take);
                        }
                    }
                    planned.push((cand.id, take));
                    yields.push((cand.id, take));
                    rem_room -= take;
                }
            }
            if rem_alloc > 0 {
                return EvalVerdict::Short(Short {
                    store: store_id.clone(),
                    constraint: None,
                    required: demand.total_required,
                    over: rem_alloc,
                });
            }
            let short = if demand.allow_guarantee {
                rem_room.saturating_sub(free - beside)
            } else {
                rem_room
            };
            if short > 0 {
                return EvalVerdict::Short(Short {
                    store: store_id.clone(),
                    constraint: None,
                    required: demand.total_required,
                    over: short,
                });
            }
        }
    }

    // 4. Evaluate ALL touched shared constraints in canonical ConstraintId order.
    for (cid, (added, first_store)) in &constraint_added {
        let Some(cstate) = view.constraints.get(cid) else {
            continue;
        };
        let Some(limit) = cstate.limit else {
            continue;
        };
        let over = cstate.held.saturating_add(*added).saturating_sub(limit);
        if over == 0 {
            continue;
        }
        // Gather remaining candidates across ALL stores in view that carry `cid`.
        let mut eligible: Vec<(Value, ReclaimClass, StoreIdentity, usize)> = Vec::new();
        let mut total_avail = 0u64;
        for (sid, store) in &view.stores {
            for (cidx, cand) in store.candidates.iter().enumerate() {
                if cand.remaining_bytes > 0 && cand.constraints.contains(cid) {
                    total_avail = total_avail.saturating_add(cand.remaining_bytes);
                    eligible.push((cand.value, cand.class, sid.clone(), cidx));
                }
            }
        }
        if over > total_avail {
            return EvalVerdict::Short(Short {
                store: first_store.clone(),
                constraint: Some(cid.clone()),
                required: *added,
                over: over - total_avail,
            });
        }
        eligible.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut rem = over;
        for (_, _, sid, cidx) in eligible {
            if rem == 0 {
                break;
            }
            let store = view.stores.get_mut(&sid).expect("store exists");
            let cand = &mut store.candidates[cidx];
            if cand.remaining_bytes == 0 {
                continue;
            }
            let take = cand.remaining_bytes.min(rem);
            if cand.is_backed {
                if first_backed.is_none() {
                    first_backed = Some(BackedReclaimRequest {
                        store_id: sid.clone(),
                        entry_id: cand.id,
                        need: rem,
                    });
                }
            } else {
                unbacked_yields
                    .entry(sid.clone())
                    .or_default()
                    .push((cand.id, take));
            }
            cand.remaining_bytes -= take;
            store.held_now = store.held_now.saturating_sub(take);
            for cc in &cand.constraints {
                if let Some(cs) = view.constraints.get_mut(cc) {
                    cs.held = cs.held.saturating_sub(take);
                }
            }
            planned_candidates
                .entry(sid.clone())
                .or_default()
                .push((cand.id, take));
            *reclaim_needed.entry(sid).or_default() += take;
            rem -= take;
        }
    }

    if let Some(first) = first_backed {
        EvalVerdict::NeedsBacked {
            first,
            reclaim_needed,
            planned_candidates,
        }
    } else {
        EvalVerdict::Fits {
            reclaim_needed,
            planned_candidates,
            unbacked_yields,
        }
    }
}

/// Build an [`EvalView`] from immutable [`StoreSnapshot`]s and
/// [`ConstraintSnapshot`]s (completely outside ledger locks).
fn eval_view_from_snapshots(
    snapshots: &BTreeMap<StoreIdentity, StoreSnapshot>,
    constraints: &BTreeMap<ConstraintId, ConstraintSnapshot>,
    intent: &AdmitIntent,
) -> Result<EvalView, Short> {
    let mut stores = BTreeMap::new();
    for (sid, snap) in snapshots {
        let estimate = match intent.at.get(sid).or(snap.estimate()) {
            Some(e) => e,
            None => continue,
        };
        let spare_by_pool: BTreeMap<PoolId, u64> = snap
            .pools
            .iter()
            .map(|(&pid, p)| (pid, p.spare))
            .collect();
        let mut guarantees = BTreeMap::new();
        for (gid, (owner, draws)) in &snap.guarantees {
            for &(pid, bytes) in draws {
                guarantees.insert((gid.clone(), pid), (*owner, bytes));
            }
        }
        let mut candidates: Vec<EvalCandidate> = snap
            .entries
            .iter()
            .filter(|e| e.bytes > 0 && !intent.exclude_entries.contains(&e.id))
            .filter_map(|e| {
                let (owner, class) = match e.class {
                    EntryClass::Cache(tag, class) => (tag.owner, class),
                    EntryClass::Pool(pid) => (pid.owner, ReclaimClass::SPARE),
                    EntryClass::Committed(_) => return None,
                };
                if intent.exclude_classes.contains(&class) {
                    return None;
                }
                if !cache_entry_allowed(intent.caller, owner, class, &intent.offers) {
                    return None;
                }
                if intent.boundary == ReliefBoundary::InFlight && e.has_backed_reclaimer {
                    return None;
                }
                Some(EvalCandidate {
                    value: e.value,
                    class,
                    id: e.id,
                    remaining_bytes: e.bytes,
                    remaining_releasing: e.releasing,
                    constraints: e.constraints.clone(),
                    is_backed: e.has_backed_reclaimer,
                })
            })
            .collect();
        candidates.sort_by_key(|c| (c.value, c.class, c.id));
        stores.insert(
            sid.clone(),
            EvalStore {
                budget_store: estimate.budget(),
                budget_elastic: estimate.elastic_budget(),
                budget_immediate: if estimate.is_elastic_immediate_store() {
                    estimate.immediate_budget()
                } else {
                    estimate.budget()
                },
                budget_pinned: estimate.pinned_budget(),
                held_now: estimate.held_now(),
                allocated: estimate.allocated(),
                credited: estimate.credited(),
                shed: estimate.shed(),
                guarantee: estimate.guarantee(),
                cap: estimate.cap(),
                reclaimed: 0,
                spare_by_pool,
                guarantees,
                candidates,
            },
        );
    }

    let mut eval_constraints = BTreeMap::new();
    for (cid, csnap) in constraints {
        eval_constraints.insert(
            cid.clone(),
            EvalConstraint {
                limit: csnap.limit,
                held: csnap.held,
            },
        );
    }
    Ok(EvalView {
        stores,
        constraints: eval_constraints,
    })
}

/// Pure admission preview operating **exclusively** on borrowed
/// [`StoreSnapshot`]s and [`ConstraintSnapshot`]s outside all ledger locks.
pub fn preview(
    snapshots: &BTreeMap<StoreIdentity, StoreSnapshot>,
    constraints: &BTreeMap<ConstraintId, ConstraintSnapshot>,
    intent: &AdmitIntent,
) -> PreviewOutcome {
    let mut view = match eval_view_from_snapshots(snapshots, constraints, intent) {
        Ok(v) => v,
        Err(short) => return PreviewOutcome::Short(short),
    };
    match evaluate_intent(&mut view, intent) {
        EvalVerdict::Fits {
            reclaim_needed,
            planned_candidates,
            ..
        } => PreviewOutcome::Fits {
            reclaim_needed,
            planned_candidates,
        },
        EvalVerdict::NeedsBacked {
            reclaim_needed,
            planned_candidates,
            ..
        } => PreviewOutcome::Fits {
            reclaim_needed,
            planned_candidates,
        },
        EvalVerdict::Short(short) => PreviewOutcome::Short(short),
    }
}

fn collect_live_candidates(
    state: &State,
    caller: OwnerId,
    own_pools: &BTreeSet<PoolId>,
    offers: &[ReliefOffer],
    exclude_classes: &BTreeSet<ReclaimClass>,
    exclude_entries: &BTreeSet<EntryId>,
    exhausted: &BTreeSet<EntryId>,
    boundary: ReliefBoundary,
) -> (Vec<EvalCandidate>, HashMap<EntryId, Arc<dyn CacheReclaimer>>) {
    let mut reclaimers = HashMap::new();
    let mut out: Vec<EvalCandidate> = state
        .held
        .iter()
        .filter(|(id, _)| !exclude_entries.contains(id))
        .filter_map(|(&id, entry)| {
            let (owner, class, bytes, releasing) = match entry.class {
                EntryClass::Cache(tag, class) if entry.bytes > 0 => {
                    (tag.owner, class, entry.bytes, 0)
                }
                EntryClass::Pool(pool_id) => {
                    if !own_pools.contains(&pool_id) && (entry.bytes > 0 || entry.releasing > 0) {
                        (
                            pool_id.owner,
                            ReclaimClass::SPARE,
                            entry.bytes,
                            entry.releasing,
                        )
                    } else if own_pools.contains(&pool_id) && entry.releasing > 0 {
                        (pool_id.owner, ReclaimClass::SPARE, 0, entry.releasing)
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            if exclude_classes.contains(&class) {
                return None;
            }
            if !cache_entry_allowed(caller, owner, class, offers) {
                return None;
            }
            let is_backed = match state.reclaim.get(&id) {
                Some(Reclaim::Backed(weak)) => {
                    if boundary == ReliefBoundary::InFlight || exhausted.contains(&id) {
                        return None;
                    }
                    let live = weak.upgrade()?;
                    reclaimers.insert(id, live);
                    true
                }
                Some(Reclaim::Unbacked) | None => {
                    if matches!(entry.class, EntryClass::Pool(_)) {
                        return None;
                    }
                    false
                }
            };
            let constraints = state
                .entry_constraints(id)
                .cloned()
                .unwrap_or_default();
            Some(EvalCandidate {
                value: entry.value,
                class,
                id,
                remaining_bytes: bytes,
                remaining_releasing: releasing,
                constraints,
                is_backed,
            })
        })
        .collect();
    out.sort_by_key(|c| (c.value, c.class, c.id));
    (out, reclaimers)
}

struct PendingReclaim {
    store_id: StoreIdentity,
    store: Arc<Store>,
    entry_id: EntryId,
    reclaimer: Arc<dyn CacheReclaimer>,
    need: u64,
    before_alloc: u64,
    before_held: u64,
}

impl Ledger {
    /// Admit a single-store [`AdmitIntent`] through the owning [`Ledgers`]
    /// authority, enforcing all shared process-level constraints coherently.
    pub fn admit(&self, claiming: &Claiming, intent: AdmitIntent) -> AdmitOutcome {
        let mut stores = BTreeMap::new();
        stores.insert(self.store.identity.clone(), self.clone());
        admit_in_registry(&self.registry, &stores, claiming, intent)
    }
}

impl StoreGroupLedgers {
    /// Pure out-of-lock admission preview against this group's snapshots and
    /// the owning registry's shared constraints.
    pub fn preview(&self, intent: &AdmitIntent) -> PreviewOutcome {
        let snaps = self.snapshots();
        let csnaps = self.constraint_snapshots();
        preview(&snaps, &csnaps, intent)
    }

    /// Admit `intent` across all affected stores and shared process-level
    /// constraints in canonical lock order, all-or-none.
    pub fn admit(&self, claiming: &Claiming, intent: AdmitIntent) -> AdmitOutcome {
        admit_in_registry(&self.registry, &self.stores, claiming, intent)
    }
}

fn admit_in_registry(
    registry: &Arc<LedgersInner>,
    group_stores: &BTreeMap<StoreIdentity, Ledger>,
    claiming: &Claiming,
    intent: AdmitIntent,
) -> AdmitOutcome {
    claiming.of_scope(&registry.changes);

    // Verify every required store is in this view.
    for req in &intent.requirements {
        if !group_stores.contains_key(&req.store) {
            return AdmitOutcome::Short(Short {
                store: req.store.clone(),
                constraint: None,
                required: req.bytes,
                over: req.bytes,
            });
        }
    }

    // Collect touched constraints centrally from all requirements.
    let mut touched_constraints: BTreeSet<ConstraintId> = BTreeSet::new();
    let mut own_pools_by_store: BTreeMap<StoreIdentity, BTreeSet<PoolId>> = BTreeMap::new();
    for req in &intent.requirements {
        touched_constraints.extend(req.effective_constraints());
        own_pools_by_store
            .entry(req.store.clone())
            .or_default()
            .extend(req.pool_draws.iter().map(|d| d.pool));
    }

    let mut exhausted: BTreeMap<StoreIdentity, BTreeSet<EntryId>> = BTreeMap::new();
    let mut reclaimed_by_store: BTreeMap<StoreIdentity, u64> = BTreeMap::new();
    let mut pending_stores: BTreeMap<StoreIdentity, (Arc<Store>, u64)> = BTreeMap::new();

    loop {
        enum Step {
            Commit(GroupedClaim),
            Reclaim(PendingReclaim),
            Short(Short),
        }

        let step = {
            // Lock ALL live stores in the owning registry that are either
            // required OR may hold entries under a touched shared constraint,
            // strictly in canonical `StoreIdentity` order (deadlock-free!).
            let mut lock_targets: BTreeMap<StoreIdentity, Arc<Store>> = BTreeMap::new();
            for req in &intent.requirements {
                lock_targets.insert(req.store.clone(), group_stores[&req.store].store.clone());
            }
            if !touched_constraints.is_empty() {
                for (sid, arc) in registry.live_stores() {
                    lock_targets.entry(sid).or_insert(arc);
                }
            }

            let mut guards: BTreeMap<StoreIdentity, Locked<'_>> = BTreeMap::new();
            for (sid, arc) in &lock_targets {
                guards.insert(sid.clone(), arc.lock());
            }

            // Build the unified EvalView directly from the locked stores +
            // authoritative registry constraints.
            let cstates = registry.constraint_states();
            let mut eval_constraints: BTreeMap<ConstraintId, EvalConstraint> = BTreeMap::new();
            for cid in &touched_constraints {
                let limit = cstates.get(cid).and_then(|c| c.limit);
                let mut held = 0u64;
                for st in guards.values() {
                    held = held.saturating_add(st.constraint_held(cid));
                }
                eval_constraints.insert(cid.clone(), EvalConstraint { limit, held });
            }

            let mut eval_stores = BTreeMap::new();
            let mut all_reclaimers: BTreeMap<StoreIdentity, HashMap<EntryId, Arc<dyn CacheReclaimer>>> =
                BTreeMap::new();

            for (sid, st) in &guards {
                let is_required = intent.requirements.iter().any(|r| &r.store == sid);
                // Commit authority ALWAYS uses each store's LIVE folded reading
                // (never stale `intent.at` from an earlier preview), including
                // on every retry after out-of-lock reclaim callbacks.
                let estimate = if is_required {
                    let read = st.reading(sid, None);
                    st.estimate_at(read)
                } else if let Some(est) = st.estimate() {
                    est
                } else {
                    continue;
                };
                let spare_by_pool: BTreeMap<PoolId, u64> = st
                    .pools
                    .iter()
                    .filter_map(|(&pid, slot)| {
                        slot.pool.as_ref().map(|p| (pid, st.held[&p.entry].bytes))
                    })
                    .collect();
                let mut guarantees = BTreeMap::new();
                for (&id, entry) in &st.held {
                    if matches!(entry.class, EntryClass::Committed(_))
                        && !entry.behavior.pins_pool_blocks
                    {
                        for &(pid, bytes) in st.entry_pool_draws(id) {
                            guarantees.insert(
                                (GuaranteeId::new(sid.clone(), id), pid),
                                (entry.class.owner(), bytes),
                            );
                        }
                    }
                }
                let own_pools = own_pools_by_store.get(sid).cloned().unwrap_or_default();
                let store_ex = exhausted.entry(sid.clone()).or_default();
                let (candidates, reclaimers) = collect_live_candidates(
                    st,
                    intent.caller,
                    &own_pools,
                    &intent.offers,
                    &intent.exclude_classes,
                    &intent.exclude_entries,
                    store_ex,
                    intent.boundary,
                );
                all_reclaimers.insert(sid.clone(), reclaimers);
                eval_stores.insert(
                    sid.clone(),
                    EvalStore {
                        budget_store: estimate.budget(),
                        budget_elastic: estimate.elastic_budget(),
                        budget_immediate: if estimate.is_elastic_immediate_store() {
                            estimate.immediate_budget()
                        } else {
                            estimate.budget()
                        },
                        budget_pinned: estimate.pinned_budget(),
                        held_now: estimate.held_now(),
                        allocated: estimate.allocated(),
                        credited: estimate.credited(),
                        shed: estimate.shed(),
                        guarantee: estimate.guarantee(),
                        cap: estimate.cap(),
                        reclaimed: reclaimed_by_store.get(sid).copied().unwrap_or(0),
                        spare_by_pool,
                        guarantees,
                        candidates,
                    },
                );
            }

            let mut view = EvalView {
                stores: eval_stores,
                constraints: eval_constraints,
            };

            match evaluate_intent(&mut view, &intent) {
                EvalVerdict::Short(short) => {
                    if let Some(st) = guards.get_mut(&short.store) {
                        st.waiting = true;
                    }
                    Step::Short(short)
                }
                EvalVerdict::NeedsBacked { first: req, .. } => {
                    let reclaimer = all_reclaimers
                        .get(&req.store_id)
                        .and_then(|m| m.get(&req.entry_id))
                        .cloned()
                        .expect("backed candidate has live reclaimer");
                    let st = &guards[&req.store_id];
                    Step::Reclaim(PendingReclaim {
                        store_id: req.store_id.clone(),
                        store: lock_targets[&req.store_id].clone(),
                        entry_id: req.entry_id,
                        reclaimer,
                        need: req.need,
                        before_alloc: st.allocated,
                        before_held: st.held_now(),
                    })
                }
                EvalVerdict::Fits {
                    unbacked_yields, ..
                } => {
                    // Apply planned unbacked yields first.
                    for (sid, yields) in unbacked_yields {
                        let own_pools = own_pools_by_store.get(&sid).cloned().unwrap_or_default();
                        let st = guards.get_mut(&sid).expect("store locked");
                        for (id, take) in yields {
                            let entry_pools: Vec<PoolId> = st
                                .entry_pool_draws(id)
                                .iter()
                                .map(|&(p, _)| p)
                                .collect();
                            let within = !entry_pools.is_empty()
                                && entry_pools.iter().all(|p| own_pools.contains(p));
                            st.yields(id, take, within, true);
                        }
                    }

                    // Commit ALL requirements atomically under canonical locks.
                    let mut claims = Vec::with_capacity(intent.requirements.len());
                    for req in &intent.requirements {
                        let st = guards.get_mut(&req.store).expect("store locked");
                        let class = EntryClass::Committed(req.tag);
                        let eff_constraints = req.effective_constraints();
                        let total_lent: u64 = req
                            .lend_from
                            .iter()
                            .fold(0u64, |acc, (_, _, amt)| acc.saturating_add(*amt));
                        let id = if total_lent > 0 {
                            let rem = req.bytes.saturating_sub(total_lent);
                            let mut rem_draws: Vec<(PoolId, u64)> =
                                req.pool_draws.iter().map(|d| (d.pool, d.bytes)).collect();
                            for &(_, pool_id, amount) in &req.lend_from {
                                let mut to_sub = amount;
                                for (p, b) in &mut rem_draws {
                                    if *p == pool_id && to_sub > 0 {
                                        let take = (*b).min(to_sub);
                                        *b -= take;
                                        to_sub -= take;
                                    }
                                }
                            }
                            rem_draws.retain(|&(_, b)| b > 0);
                            let id = st.insert_with_constraints(
                                class,
                                rem,
                                &rem_draws,
                                eff_constraints,
                                req.behavior,
                            );
                            for &(ref guarantee, pool_id, amount) in &req.lend_from {
                                if amount > 0 {
                                    st.lend_from(id, guarantee.clone(), pool_id, amount);
                                }
                            }
                            id
                        } else {
                            let draws: Vec<(PoolId, u64)> =
                                req.pool_draws.iter().map(|d| (d.pool, d.bytes)).collect();
                            st.insert_with_constraints(
                                class,
                                req.bytes,
                                &draws,
                                eff_constraints,
                                req.behavior,
                            )
                        };
                        claims.push(Claim::new(
                            Holder::new(lock_targets[&req.store].clone(), id),
                            req.tag,
                        ));
                    }
                    Step::Commit(GroupedClaim::new(claims))
                }
            }
        }; // ALL store locks are dropped here!

        match step {
            Step::Commit(group) => return AdmitOutcome::Admitted(group),
            Step::Short(short) => {
                if !pending_stores.is_empty() {
                    let token = WakeToken::capture(pending_stores.into_values().collect());
                    return AdmitOutcome::Pending(token);
                }
                return AdmitOutcome::Short(short);
            }
            Step::Reclaim(rec) => {
                if intent.boundary == ReliefBoundary::InFlight {
                    exhausted
                        .entry(rec.store_id)
                        .or_default()
                        .insert(rec.entry_id);
                    continue;
                }
                let epoch_before = rec.store.retire_epoch();
                match rec.reclaimer.reclaim(rec.need, intent.boundary) {
                    Ok(ReclaimOutcome::AtFloor) => {
                        exhausted
                            .entry(rec.store_id)
                            .or_default()
                            .insert(rec.entry_id);
                    }
                    Ok(ReclaimOutcome::Pending) => {
                        pending_stores
                            .entry(rec.store_id.clone())
                            .or_insert_with(|| (rec.store.clone(), epoch_before));
                        exhausted
                            .entry(rec.store_id)
                            .or_default()
                            .insert(rec.entry_id);
                    }
                    Ok(ReclaimOutcome::Reclaimed(_reported)) => {
                        let actual = {
                            let state = rec.store.lock();
                            let alloc_delta = rec.before_alloc.saturating_sub(state.allocated);
                            let held_delta = rec.before_held.saturating_sub(state.held_now());
                            alloc_delta.max(held_delta)
                        };
                        if actual == 0 {
                            exhausted
                                .entry(rec.store_id)
                                .or_default()
                                .insert(rec.entry_id);
                        } else {
                            let entry = reclaimed_by_store.entry(rec.store_id).or_default();
                            *entry = entry.saturating_add(actual);
                        }
                    }
                    Err(ReclaimError(reason)) => {
                        panic!(
                            "invariant violated: cache reclaim failed for entry {} in {:?} (need {} bytes): {reason}",
                            rec.entry_id, rec.store_id, rec.need
                        );
                    }
                }
            }
        }
    }
}

/// Admit a reclaimable cache entry through the ONE shared [`evaluate_intent`]
/// evaluator, enforcing live store budget, monotonic pool-spare deduction (no
/// double-counting across duplicate draws), and all live process-level
/// [`ConstraintId`] limits in canonical lock order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_cache_in_registry(
    ledger: &Ledger,
    tag: OwnerTag,
    reclaim_class: ReclaimClass,
    bytes: u64,
    pool_draws: &[PoolDraw],
    constraints: BTreeSet<ConstraintId>,
    budget: AdmitBudget,
    value: Value,
    reclaim: Reclaim,
) -> Result<super::claims::Cached, Short> {
    let req = StoreRequirement {
        store: ledger.store.identity.clone(),
        tag,
        bytes,
        pool_draws: pool_draws.to_vec(),
        constraints,
        behavior: EntryBehavior::for_class(EntryClass::Cache(tag, reclaim_class)),
        budget,
        within_boundary: false,
        allow_guarantee: false,
        exact_alloc: None,
        lend_from: Vec::new(),
    };
    let eff_constraints = req.effective_constraints();
    let intent = AdmitIntent::new(tag.owner, vec![req]);

    // Lock target store + all live stores in canonical order so shared
    // process-level constraints are checked atomically against live totals.
    let mut lock_targets: BTreeMap<StoreIdentity, Arc<Store>> = BTreeMap::new();
    lock_targets.insert(ledger.store.identity.clone(), ledger.store.clone());
    if !eff_constraints.is_empty() {
        for (sid, arc) in ledger.registry.live_stores() {
            lock_targets.entry(sid).or_insert(arc);
        }
    }
    let mut guards: BTreeMap<StoreIdentity, Locked<'_>> = BTreeMap::new();
    for (sid, arc) in &lock_targets {
        guards.insert(sid.clone(), arc.lock());
    }

    let cstates = ledger.registry.constraint_states();
    let mut eval_constraints = BTreeMap::new();
    for cid in &eff_constraints {
        let limit = cstates.get(cid).and_then(|c| c.limit);
        let mut held = 0u64;
        for st in guards.values() {
            held = held.saturating_add(st.constraint_held(cid));
        }
        eval_constraints.insert(cid.clone(), EvalConstraint { limit, held });
    }

    let target_st = &guards[&ledger.store.identity];
    let read = target_st.reading(&ledger.store.identity, None);
    let estimate = target_st.estimate_at(read);
    let spare_by_pool: BTreeMap<PoolId, u64> = target_st
        .pools
        .iter()
        .filter_map(|(&pid, slot)| {
            slot.pool
                .as_ref()
                .map(|p| (pid, target_st.held[&p.entry].bytes))
        })
        .collect();

    // Cache admission takes only genuine free room + own-pool spare without
    // evicting other cache entries, so `candidates` is empty.
    let mut eval_stores = BTreeMap::new();
    eval_stores.insert(
        ledger.store.identity.clone(),
        EvalStore {
            budget_store: estimate.budget(),
            budget_elastic: estimate.elastic_budget(),
            budget_immediate: if estimate.is_elastic_immediate_store() {
                estimate.immediate_budget()
            } else {
                estimate.budget()
            },
            budget_pinned: estimate.pinned_budget(),
            held_now: estimate.held_now(),
            allocated: estimate.allocated(),
            credited: estimate.credited(),
            shed: estimate.shed(),
            guarantee: estimate.guarantee(),
            cap: estimate.cap(),
            reclaimed: 0,
            spare_by_pool,
            guarantees: BTreeMap::new(),
            candidates: Vec::new(),
        },
    );

    let mut view = EvalView {
        stores: eval_stores,
        constraints: eval_constraints,
    };

    match evaluate_intent(&mut view, &intent) {
        EvalVerdict::Fits { .. } => {
            let draws: Vec<(PoolId, u64)> = pool_draws.iter().map(|d| (d.pool, d.bytes)).collect();
            let class = EntryClass::Cache(tag, reclaim_class);
            let st = guards
                .get_mut(&ledger.store.identity)
                .expect("target store locked");
            let id = st.insert_with_constraints(
                class,
                bytes,
                &draws,
                eff_constraints,
                EntryBehavior::for_class(class),
            );
            st.entry(id).value = value;
            st.reclaim.insert(id, reclaim);
            drop(guards);
            Ok(super::claims::Cached::new(
                Holder::new(ledger.store.clone(), id),
                tag,
                reclaim_class,
            ))
        }
        EvalVerdict::Short(short) => Err(short),
        EvalVerdict::NeedsBacked { .. } => {
            unreachable!("cache admission has empty candidates and never requests backed reclaim")
        }
    }
}
