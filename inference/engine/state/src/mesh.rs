//! Unified `P >= 1` multi-device state backing under one logical owner.
//!
//! [`MeshStateStore`] owns the slab-binding rights ([`StoreBindings`]) of one
//! or more per-rank [`StateStore`]s. Every rank holds a [`StateStore`] built
//! from its sharded `HistoryDomainPlan` (e.g. `kv_heads_p`, `value_heads_p`),
//! sharing identical `context_capacity`, logical domain layout (`kind`,
//! `page_rows`, reserved `capacity`), and recurrent presence across all ranks.
//!
//! At construction, [`MeshStateStore`] seals one immutable [`MeshPlacement`]
//! binding exact rank order and per-rank KV geometry (`row_bytes`, `slab_rows`,
//! `has_recurrent`). Every [`MeshSequenceState`], [`MeshCheckpoint`], and
//! tentative advance carries an `Rc<MeshPlacement>` from reservation through
//! commit so ranks cannot drift, swap, or reorder across a submission boundary.
//!
//! When `P == 1`, every type stores its single rank inline (`PerRank::Single`)
//! and delegates directly to [`StateStore`] with zero extra heap allocations
//! and zero synchronization overhead. When `P > 1`, every fallible mutation
//! (`provision_with_growth`, `prepare_advance`, `commit`, `relocate`,
//! `attach`, etc.) either succeeds across all `P` ranks or unwinds every
//! already-mutated rank `0..p` back to its exact pre-call state so no rank
//! can ever drift out of lockstep.

#![allow(clippy::result_large_err)]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MESH_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

fn next_mesh_request_id() -> u64 {
    NEXT_MESH_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
}

struct RequestLifecycleHooks {
    on_close: Box<dyn Fn(u64)>,
    on_merge: Box<dyn Fn(u64, u64)>,
}

/// Single-owner RAII lease for one logical request ID on a [`MeshStateStore`].
///
/// Dropping the last live sequence / advance handle owning this lease invokes
/// `hooks.on_close(id)` exactly once, unless disarmed by
/// [`MeshTransaction::commit`] right after `hooks.on_merge(from, into)` merges
/// an ephemeral transactional working fork into its bound caller.
struct RequestLease {
    id: u64,
    disarmed: Cell<bool>,
    hooks: Option<Rc<RequestLifecycleHooks>>,
}

impl RequestLease {
    fn new(hooks: Option<Rc<RequestLifecycleHooks>>) -> Rc<Self> {
        Rc::new(Self {
            id: next_mesh_request_id(),
            disarmed: Cell::new(false),
            hooks,
        })
    }

    fn disarm(&self) {
        self.disarmed.set(true);
    }
}

impl Drop for RequestLease {
    fn drop(&mut self) {
        if !self.disarmed.get() {
            if let Some(hooks) = &self.hooks {
                (hooks.on_close)(self.id);
            }
        }
    }
}

use super::{
    BankHandle, Error, GrowthChoice, HistoryDomainId, HistoryDomainKind, LayoutError, NextSteps,
    OwnedAdvanceBindings, OwnedAdvanceResolution, OwnedChainAdvance, OwnedChainedAdvance,
    OwnedStateAdvance, OwnedSuccessorAdvance, OwnedTailRelocation, RowDemand, SequenceState,
    ShrinkRelease, StateCheckpoint, StateGrowthClaim, StateStore, StoreBindings, StoreCopy,
};

/// Logical geometry shared identically by all ranks for one stored history
/// domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshDomainGeometry {
    pub domain: HistoryDomainId,
    pub kind: HistoryDomainKind,
    pub page_rows: usize,
    pub capacity: usize,
}

/// Per-rank physical KV geometry bound into a [`MeshPlacement`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankPlacement {
    pub rank: usize,
    pub domain_row_bytes: Vec<u64>,
    pub domain_slab_rows: Vec<usize>,
    pub has_recurrent: bool,
}

/// Immutable ranked placement binding rank order and per-rank KV geometry from
/// store construction and reservation through commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshPlacement {
    context_capacity: usize,
    domains: Vec<MeshDomainGeometry>,
    ranks: Vec<RankPlacement>,
}

impl MeshPlacement {
    fn from_ranks(ranks: &[StoreBindings]) -> Self {
        let r0 = &ranks[0];
        let domains = r0
            .domains
            .iter()
            .enumerate()
            .map(|(index, domain)| MeshDomainGeometry {
                domain: HistoryDomainId(index),
                kind: domain.kind,
                page_rows: domain.page_rows,
                capacity: domain.capacity,
            })
            .collect();
        let rank_placements = ranks
            .iter()
            .enumerate()
            .map(|(rank, bindings)| RankPlacement {
                rank,
                domain_row_bytes: bindings.domains.iter().map(|d| d.row_bytes).collect(),
                domain_slab_rows: bindings.domains.iter().map(|d| d.slab_rows).collect(),
                has_recurrent: bindings.has_recurrent_components(),
            })
            .collect();
        Self {
            context_capacity: r0.context_capacity,
            domains,
            ranks: rank_placements,
        }
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn context_capacity(&self) -> usize {
        self.context_capacity
    }

    pub fn domains(&self) -> &[MeshDomainGeometry] {
        &self.domains
    }

    pub fn ranks(&self) -> &[RankPlacement] {
        &self.ranks
    }

    pub fn rank(&self, rank: usize) -> Option<&RankPlacement> {
        self.ranks.get(rank)
    }

    fn verify_store_order(&self, stores: &[&Rc<StateStore>]) -> bool {
        stores.len() == self.ranks.len()
            && stores
                .iter()
                .zip(&self.ranks)
                .all(|(store, expected)| {
                    store.context_capacity == self.context_capacity
                        && store.has_recurrent_components() == expected.has_recurrent
                        && store.domains.len() == self.domains.len()
                        && store
                            .domains
                            .iter()
                            .enumerate()
                            .all(|(d, domain)| {
                                domain.kind == self.domains[d].kind
                                    && domain.page_rows == self.domains[d].page_rows
                                    && domain.capacity == self.domains[d].capacity
                                    && domain.row_bytes == expected.domain_row_bytes[d]
                                    && domain.slab_rows == expected.domain_slab_rows[d]
                            })
                })
    }
}

/// Non-empty per-rank storage that avoids heap allocation for the `P == 1`
/// single-device degenerate case.
enum PerRank<T> {
    Single(T),
    Multi(Vec<T>),
}

impl<T> PerRank<T> {
    fn from_vec(mut items: Vec<T>) -> Result<Self, Error> {
        match items.len() {
            0 => Err(Error::Request(
                "mesh state store requires at least one rank".into(),
            )),
            1 => Ok(Self::Single(items.pop().expect("len == 1"))),
            _ => Ok(Self::Multi(items)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multi(items) => items.len(),
        }
    }

    fn first(&self) -> &T {
        match self {
            Self::Single(item) => item,
            Self::Multi(items) => &items[0],
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Single(item) => std::slice::from_ref(item),
            Self::Multi(items) => items.as_slice(),
        }
    }

    fn get(&self, rank: usize) -> Option<&T> {
        self.as_slice().get(rank)
    }

    fn map<U>(self, mut f: impl FnMut(T) -> U) -> PerRank<U> {
        match self {
            Self::Single(item) => PerRank::Single(f(item)),
            Self::Multi(items) => PerRank::Multi(items.into_iter().map(f).collect()),
        }
    }

    fn map_ref<U>(&self, mut f: impl FnMut(&T) -> U) -> PerRank<U> {
        match self {
            Self::Single(item) => PerRank::Single(f(item)),
            Self::Multi(items) => PerRank::Multi(items.iter().map(f).collect()),
        }
    }

    fn try_map_ref<U, E>(&self, mut f: impl FnMut(&T) -> Result<U, E>) -> Result<PerRank<U>, E> {
        match self {
            Self::Single(item) => Ok(PerRank::Single(f(item)?)),
            Self::Multi(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(f(item)?);
                }
                Ok(PerRank::Multi(out))
            }
        }
    }
}

/// One logical state store backed by `P >= 1` per-rank [`StateStore`]s.
///
/// Owns every rank's [`StoreBindings`] so no rank's slabs can be grown or
/// shrunk independently. At construction, verifies that all ranks agree on
/// `context_capacity`, logical stored domain count, each domain's
/// [`HistoryDomainKind`], `page_rows`, reserved `capacity`, and whether
/// recurrent components are present, and binds an immutable [`MeshPlacement`]
/// that travels from reservation through commit.
pub struct MeshStateStore {
    ranks: PerRank<StoreBindings>,
    placement: Rc<MeshPlacement>,
    request_hooks: Option<Rc<RequestLifecycleHooks>>,
}

impl MeshStateStore {
    /// Wrap `P == 1` [`StoreBindings`] with zero per-step allocation or
    /// validation overhead.
    pub fn single(bindings: StoreBindings) -> Self {
        let placement = Rc::new(MeshPlacement::from_ranks(std::slice::from_ref(&bindings)));
        Self {
            ranks: PerRank::Single(bindings),
            placement,
            request_hooks: None,
        }
    }

    /// Wrap `P >= 1` per-rank [`StoreBindings`] under one logical owner.
    ///
    /// Returns [`Error::Request`] if `ranks` is empty or if any rank disagrees
    /// with rank 0 on `context_capacity`, logical stored domain count, domain
    /// kind, `page_rows`, reserved row `capacity`, or recurrent presence.
    pub fn new(ranks: Vec<StoreBindings>) -> Result<Self, Error> {
        let ranks = PerRank::from_vec(ranks)?;
        if let PerRank::Multi(items) = &ranks {
            let r0 = &items[0];
            for (rank_index, rank) in items.iter().enumerate().skip(1) {
                if rank.context_capacity != r0.context_capacity {
                    return Err(Error::Request(format!(
                        "mesh rank {rank_index} context_capacity {} disagrees with rank 0 ({})",
                        rank.context_capacity, r0.context_capacity
                    )));
                }
                if rank.domains.len() != r0.domains.len() {
                    return Err(Error::Request(format!(
                        "mesh rank {rank_index} has {} history domains where rank 0 has {}",
                        rank.domains.len(),
                        r0.domains.len()
                    )));
                }
                if rank.has_recurrent_components() != r0.has_recurrent_components() {
                    return Err(Error::Request(format!(
                        "mesh rank {rank_index} recurrent component presence disagrees with rank 0"
                    )));
                }
                for (domain_index, (d0, dp)) in
                    r0.domains.iter().zip(&rank.domains).enumerate()
                {
                    if dp.kind != d0.kind {
                        return Err(Error::Request(format!(
                            "mesh rank {rank_index} domain {domain_index} kind {:?} disagrees with rank 0 ({:?})",
                            dp.kind, d0.kind
                        )));
                    }
                    if dp.page_rows != d0.page_rows {
                        return Err(Error::Request(format!(
                            "mesh rank {rank_index} domain {domain_index} page_rows {} disagrees with rank 0 ({})",
                            dp.page_rows, d0.page_rows
                        )));
                    }
                    if dp.capacity != d0.capacity {
                        return Err(Error::Request(format!(
                            "mesh rank {rank_index} domain {domain_index} logical capacity {} disagrees with rank 0 ({})",
                            dp.capacity, d0.capacity
                        )));
                    }
                }
            }
        }
        let placement = Rc::new(MeshPlacement::from_ranks(ranks.as_slice()));
        Ok(Self {
            ranks,
            placement,
            request_hooks: None,
        })
    }

    /// Install paired request-lifecycle hooks (`on_close(id)` and
    /// `on_merge(from, into)`) owned jointly by [`RequestLease`] and
    /// [`MeshTransaction`].
    pub fn set_request_lifecycle_hooks(
        &mut self,
        on_close: impl Fn(u64) + 'static,
        on_merge: impl Fn(u64, u64) + 'static,
    ) {
        self.request_hooks = Some(Rc::new(RequestLifecycleHooks {
            on_close: Box::new(on_close),
            on_merge: Box::new(on_merge),
        }));
    }

    /// The immutable ranked placement bound by this store.
    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn is_single(&self) -> bool {
        matches!(self.ranks, PerRank::Single(_))
    }

    /// Rank 0's [`StateStore`].
    pub fn primary(&self) -> &Rc<StateStore> {
        self.ranks.first()
    }

    /// Rank `rank`'s [`StateStore`], or `None` if out of range.
    pub fn rank(&self, rank: usize) -> Option<&Rc<StateStore>> {
        self.ranks.get(rank).map(|bindings| &bindings.store)
    }

    /// All ranks' [`StoreBindings`], in rank order.
    pub fn ranks(&self) -> &[StoreBindings] {
        self.ranks.as_slice()
    }

    pub fn context_capacity(&self) -> usize {
        self.ranks.first().context_capacity
    }

    pub fn history_domains(&self) -> impl Iterator<Item = HistoryDomainId> {
        self.ranks.first().history_domains()
    }

    pub fn sole_history_domain(&self) -> Result<HistoryDomainId, Error> {
        self.ranks.first().sole_history_domain()
    }

    pub fn history_domain_kind(&self, domain: HistoryDomainId) -> HistoryDomainKind {
        self.ranks.first().history_domain_kind(domain)
    }

    pub fn history_page_rows(&self, domain: HistoryDomainId) -> usize {
        self.ranks.first().history_page_rows(domain)
    }

    pub fn history_capacity(&self, domain: HistoryDomainId) -> usize {
        self.ranks.first().history_capacity(domain)
    }

    pub fn has_recurrent_components(&self) -> bool {
        self.ranks.first().has_recurrent_components()
    }

    pub fn max_span_limit(&self) -> usize {
        match &self.ranks {
            PerRank::Single(rank) => rank.max_span_limit(),
            PerRank::Multi(ranks) => ranks
                .iter()
                .map(|rank| rank.max_span_limit())
                .max()
                .unwrap_or(1),
        }
    }

    pub fn occupied_rows(&self, domain: HistoryDomainId) -> usize {
        self.ranks.first().occupied_rows(domain)
    }

    /// Minimum free rows available across all ranks for `domain` (the bound
    /// that every rank can satisfy without growth).
    pub fn free_rows(&self, domain: HistoryDomainId) -> usize {
        match &self.ranks {
            PerRank::Single(rank) => rank.free_rows(domain),
            PerRank::Multi(ranks) => ranks
                .iter()
                .map(|rank| rank.free_rows(domain))
                .min()
                .unwrap_or(0),
        }
    }

    /// Minimum available recurrent banks across all ranks.
    pub fn available_banks(&self) -> usize {
        match &self.ranks {
            PerRank::Single(rank) => rank.available_banks(),
            PerRank::Multi(ranks) => ranks
                .iter()
                .map(|rank| rank.available_banks())
                .min()
                .unwrap_or(0),
        }
    }

    pub fn committed_bytes(&self) -> u64 {
        match &self.ranks {
            PerRank::Single(rank) => rank.committed_bytes(),
            PerRank::Multi(ranks) => ranks.iter().map(|rank| rank.committed_bytes()).sum(),
        }
    }

    pub fn backed_slab_bytes(&self) -> u64 {
        match &self.ranks {
            PerRank::Single(rank) => rank.backed_slab_bytes(),
            PerRank::Multi(ranks) => ranks.iter().map(|rank| rank.backed_slab_bytes()).sum(),
        }
    }

    pub fn referenced_bytes(&self) -> u64 {
        match &self.ranks {
            PerRank::Single(rank) => rank.referenced_bytes(),
            PerRank::Multi(ranks) => ranks.iter().map(|rank| rank.referenced_bytes()).sum(),
        }
    }

    pub fn occupied_bytes(&self) -> u64 {
        match &self.ranks {
            PerRank::Single(rank) => rank.occupied_bytes(),
            PerRank::Multi(ranks) => ranks.iter().map(|rank| rank.occupied_bytes()).sum(),
        }
    }

    /// Summed growth claim across all ranks.
    pub fn growth_claim(
        &self,
        demands: &[RowDemand],
        queued: &[RowDemand],
        banks: usize,
    ) -> Result<StateGrowthClaim, Error> {
        match &self.ranks {
            PerRank::Single(rank) => rank.growth_claim(demands, queued, banks),
            PerRank::Multi(ranks) => {
                let mut minimum_bytes = 0u64;
                let mut preferred_bytes = 0u64;
                for rank in ranks {
                    let claim = rank.growth_claim(demands, queued, banks)?;
                    minimum_bytes = minimum_bytes
                        .checked_add(claim.minimum_bytes)
                        .ok_or_else(|| Error::Request("mesh growth claim overflows".into()))?;
                    preferred_bytes = preferred_bytes
                        .checked_add(claim.preferred_bytes)
                        .ok_or_else(|| Error::Request("mesh growth claim overflows".into()))?;
                }
                Ok(StateGrowthClaim {
                    minimum_bytes,
                    preferred_bytes,
                })
            }
        }
    }

    /// Provision backing slabs across all ranks for one step's `demands` and
    /// `banks` free recurrent banks. Atomic: if any rank fails, all previously
    /// provisioned ranks unwind to their exact pre-call state.
    pub fn provision(&mut self, demands: &[RowDemand], banks: usize) -> Result<(), Error> {
        self.provision_with_growth(demands, &[], banks, GrowthChoice::Preferred)
    }

    /// Provision backing slabs across all ranks for one step's `demands`,
    /// `queued` reserve rows, and `banks` free recurrent banks.
    ///
    /// For `P == 1`, delegates directly to `ranks[0]` with zero extra
    /// allocations. For `P > 1`, if rank `p` fails (e.g. [`Error::Capacity`],
    /// [`Error::BanksExhausted`], or [`Error::Tensor`]), every newly backed or
    /// admitted slab on ranks `0..=p` is unwound and returned to its pool
    /// before returning `Err`.
    pub fn provision_with_growth(
        &mut self,
        demands: &[RowDemand],
        queued: &[RowDemand],
        banks: usize,
        choice: GrowthChoice,
    ) -> Result<(), Error> {
        match &mut self.ranks {
            PerRank::Single(rank) => rank.provision_with_growth(demands, queued, banks, choice),
            PerRank::Multi(ranks) => {
                let mut snapshots = Vec::with_capacity(ranks.len());
                for index in 0..ranks.len() {
                    let snapshot = ranks[index].store.provision_snapshot();
                    if let Err(error) =
                        ranks[index].provision_with_growth(demands, queued, banks, choice)
                    {
                        // Unwind rank `index` (in case it partially mutated) and all
                        // earlier ranks `0..index` in reverse order.
                        ranks[index].store.rollback_provision(snapshot)?;
                        for (prev, prev_snapshot) in ranks[..index].iter().zip(snapshots).rev() {
                            prev.store.rollback_provision(prev_snapshot)?;
                        }
                        return Err(error);
                    }
                    snapshots.push(snapshot);
                }
                Ok(())
            }
        }
    }

    /// Release surplus slabs across all ranks, returning total freed bytes.
    pub fn shrink(&mut self, next: &NextSteps) -> Result<u64, Error> {
        self.shrink_by_pool(next).map(ShrinkRelease::total)
    }

    /// Release surplus slabs across all ranks, returning summed history and
    /// recurrent freed bytes.
    pub fn shrink_by_pool(&mut self, next: &NextSteps) -> Result<ShrinkRelease, Error> {
        match &mut self.ranks {
            PerRank::Single(rank) => rank.shrink_by_pool(next),
            PerRank::Multi(ranks) => {
                validate_next_steps(ranks[0].domains.len(), next)?;
                let mut total = ShrinkRelease::default();
                for rank in ranks.iter_mut() {
                    let released = rank.shrink_by_pool(next)?;
                    total.history += released.history;
                    total.recurrent += released.recurrent;
                }
                Ok(total)
            }
        }
    }

    /// Release surplus slabs across all ranks, returning per-rank
    /// [`ShrinkRelease`] so callers with per-device pools can call
    /// `Pool::return_freed` on each rank's pool(s).
    pub fn shrink_by_rank(&mut self, next: &NextSteps) -> Result<Vec<ShrinkRelease>, Error> {
        match &mut self.ranks {
            PerRank::Single(rank) => Ok(vec![rank.shrink_by_pool(next)?]),
            PerRank::Multi(ranks) => {
                validate_next_steps(ranks[0].domains.len(), next)?;
                let mut releases = Vec::with_capacity(ranks.len());
                for rank in ranks.iter_mut() {
                    releases.push(rank.shrink_by_pool(next)?);
                }
                Ok(releases)
            }
        }
    }

    /// Create a fresh logical sequence across all `P` ranks, bound to this
    /// store's [`MeshPlacement`].
    pub fn create(&self) -> Result<MeshSequenceState, Error> {
        Ok(MeshSequenceState {
            ranks: self.ranks.try_map_ref(|rank| rank.create())?,
            placement: self.placement.clone(),
            committed_tokens: Vec::new(),
            request_id: RequestLease::new(self.request_hooks.clone()),
        })
    }

    /// Prepare an advance of `count` committed rows across all `P` ranks.
    /// If any rank fails, all earlier ranks abort atomically and the unchanged
    /// [`MeshSequenceState`] is returned alongside the error.
    pub fn prepare_advance(
        &self,
        state: MeshSequenceState,
        count: usize,
    ) -> Result<MeshOwnedAdvance, (MeshSequenceState, Error)> {
        self.prepare_advance_rows(state, count, 0, 0)
    }

    /// Prepare an advance of `(committed, acceptable, front)` rows across all
    /// `P` ranks. Atomic across ranks: failure on rank `p` aborts ranks `0..p`
    /// before returning `Err`.
    pub fn prepare_advance_rows(
        &self,
        state: MeshSequenceState,
        committed: usize,
        acceptable: usize,
        front: usize,
    ) -> Result<MeshOwnedAdvance, (MeshSequenceState, Error)> {
        if !state.belongs_to(self) {
            return Err((
                state,
                Error::Request("sequence state does not belong to this mesh state store".into()),
            ));
        }
        MeshOwnedAdvance::begin_rows(state, committed, acceptable, front)
    }

    /// Commit `accepted` rows of `advance` across all `P` ranks atomically.
    pub fn commit(
        &self,
        advance: MeshOwnedAdvance,
        accepted: usize,
    ) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        if !advance.belongs_to(self) {
            return Err((
                advance.abort(),
                Error::Request("advance does not belong to this mesh state store".into()),
            ));
        }
        advance.commit(accepted)
    }

    /// Commit every row of `advance` across all `P` ranks atomically.
    pub fn commit_all(
        &self,
        advance: MeshOwnedAdvance,
    ) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        if !advance.belongs_to(self) {
            return Err((
                advance.abort(),
                Error::Request("advance does not belong to this mesh state store".into()),
            ));
        }
        advance.commit_all()
    }

    /// Abort `advance` across all `P` ranks, releasing every tentative claim
    /// and recovering the unchanged source [`MeshSequenceState`].
    pub fn abort(&self, advance: MeshOwnedAdvance) -> MeshSequenceState {
        advance.abort()
    }

    /// Capture a frozen checkpoint across all `P` ranks without copying data.
    pub fn checkpoint(&self, state: &MeshSequenceState) -> MeshCheckpoint {
        state.checkpoint()
    }

    /// Fork a live sequence from `checkpoint` across all `P` ranks.
    pub fn fork(&self, checkpoint: &MeshCheckpoint) -> MeshSequenceState {
        checkpoint.fork()
    }

    /// Fork a live sequence from `checkpoint` at `position` across all `P`
    /// ranks.
    pub fn fork_at(
        &self,
        checkpoint: &MeshCheckpoint,
        position: usize,
    ) -> Result<MeshSequenceState, String> {
        checkpoint.fork_at(position)
    }

    /// Close a sequence, releasing its claims across all `P` ranks.
    pub fn close(&self, state: MeshSequenceState) {
        state.close();
    }

    /// Acquire one free recurrent bank across all `P` ranks (distinct from the
    /// zero seed bank and from every live sequence's `previous_bank` and
    /// `following_bank`). Atomic: if any rank fails, all previously acquired
    /// banks are released on drop.
    pub fn acquire_scratch_bank(&self) -> Result<MeshScratchBank, Error> {
        Ok(MeshScratchBank {
            ranks: self.ranks.try_map_ref(|rank| rank.store.successor_bank())?,
        })
    }
}

/// RAII lease of one free recurrent bank across all `P` ranks.
///
/// Dropping this handle returns the leased banks to each rank's free list.
/// Callers that cannot prove GPU quiescence must `std::mem::forget` it so
/// unquiesced GPU work can never touch a recycled bank.
pub struct MeshScratchBank {
    ranks: PerRank<BankHandle>,
}

impl MeshScratchBank {
    /// Physical recurrent bank index leased on `rank`.
    pub fn bank_index(&self, rank: usize) -> Option<usize> {
        self.ranks.get(rank).map(BankHandle::index)
    }
}

/// Validate `NextSteps` row sums before shrinking any rank so an overflow
/// cannot leave earlier ranks shrunk while a later rank errors.
fn validate_next_steps(domain_count: usize, next: &NextSteps) -> Result<(), Error> {
    for index in 0..domain_count {
        let id = HistoryDomainId(index);
        next.rows
            .iter()
            .filter(|demand| demand.domain == id)
            .try_fold(0usize, |total, demand| total.checked_add(demand.rows))
            .ok_or(LayoutError::ArithmeticOverflow("shrink row demand"))?;
    }
    Ok(())
}

/// One logical sequence state spanning all `P >= 1` ranks of a
/// [`MeshStateStore`], carrying its bound [`MeshPlacement`].
pub struct MeshSequenceState {
    ranks: PerRank<SequenceState>,
    placement: Rc<MeshPlacement>,
    /// Full committed token history for exact `Operator::NGramInput`
    /// (`NGramHash::rows`) recovery across continuations and interior forks.
    /// Owned per-sequence and updated strictly on commit (never before commit
    /// or shared across sequences).
    committed_tokens: Vec<u64>,
    /// Stable logical request identity lease for per-request expert-watcher
    /// isolation (distinct on `create` / `fork` / `fork_at`, preserved across
    /// advances, aborts, relocations, and transactional commits; automatically
    /// fires the store's retirement hook when the last live owner drops).
    request_id: Rc<RequestLease>,
}

impl MeshSequenceState {
    /// Stable logical request ID owned by this sequence.
    pub fn request_id(&self) -> u64 {
        self.request_id.id
    }

    /// Begin a transactional multi-step update bound to `self`: freezes a
    /// checkpoint of `self` and returns `(transaction, working_fork)`.
    ///
    /// - Calling [`MeshTransaction::commit`] with `working_fork` (after all
    ///   chunks succeed) atomically runs the store's `on_merge(work_id, caller_id)`
    ///   hook, disarms `working_fork`'s ephemeral lease, transfers `self`'s
    ///   live lease onto `working_fork`, and drops `self`'s superseded state.
    /// - Calling [`MeshTransaction::abort`] (or dropping `working_fork` + `tx`)
    ///   fires `on_close(work_id)` and returns `self` untouched.
    pub fn begin_transaction(self) -> (MeshTransaction, MeshSequenceState) {
        let checkpoint = self.checkpoint();
        let work = checkpoint.fork();
        let work_lease = Rc::clone(&work.request_id);
        (
            MeshTransaction {
                caller: self,
                _checkpoint: checkpoint,
                work_lease,
            },
            work,
        )
    }

    /// Full committed token history owned by this sequence.
    pub fn committed_tokens(&self) -> &[u64] {
        &self.committed_tokens
    }

    /// Trailing up to `max_context` committed tokens for `Operator::NGramInput`
    /// (`NGramHash::rows`).
    pub fn recent_ngram_tokens(&self, max_context: usize) -> &[u64] {
        let start = self.committed_tokens.len().saturating_sub(max_context);
        &self.committed_tokens[start..]
    }

    /// Record committed tokens into this sequence's history (call strictly
    /// after `commit_all` / `commit` succeeds).
    pub fn record_committed_tokens(&mut self, tokens: &[i32]) {
        self.committed_tokens
            .extend(tokens.iter().map(|&t| t as u64));
    }

    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> Option<&SequenceState> {
        self.ranks.get(rank)
    }

    pub fn ranks(&self) -> &[SequenceState] {
        self.ranks.as_slice()
    }

    pub fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(&self.placement, &store.placement) {
            return false;
        }
        let states = self.ranks.as_slice();
        let stores = store.ranks.as_slice();
        states.len() == stores.len()
            && states
                .iter()
                .zip(stores)
                .all(|(state, bindings)| state.belongs_to(&bindings.store))
    }

    pub fn position(&self) -> usize {
        self.ranks.first().position()
    }

    pub fn expected_end(&self) -> usize {
        self.ranks.first().expected_end()
    }

    pub fn tape_rows(&self) -> usize {
        self.ranks.first().tape_rows()
    }

    pub fn history_start(&self, domain: HistoryDomainId) -> usize {
        self.ranks.first().history_start(domain)
    }

    pub fn anticipate(&mut self, position: usize) -> Result<(), String> {
        match &mut self.ranks {
            PerRank::Single(state) => state.anticipate(position),
            PerRank::Multi(states) => {
                if position > self.placement.context_capacity {
                    return Err("anticipated position exceeds context capacity".into());
                }
                for state in states {
                    state.anticipate(position)?;
                }
                Ok(())
            }
        }
    }

    pub fn trim_history(&mut self, before: usize) -> Result<(), String> {
        match &mut self.ranks {
            PerRank::Single(state) => state.trim_history(before),
            PerRank::Multi(states) => {
                let first = &states[0];
                if before < first.snapshot.history_start || before > first.snapshot.position {
                    return Err("history trim must lie within accepted logical positions".into());
                }
                for state in states {
                    state.trim_history(before)?;
                }
                Ok(())
            }
        }
    }

    /// Page-rounded row demands for appending `rows` across all ranks
    /// (elementwise maximum so provisioning satisfies every rank).
    pub fn demands(&self, rows: usize) -> Vec<RowDemand> {
        match &self.ranks {
            PerRank::Single(state) => state.demands(rows),
            PerRank::Multi(states) => merge_demands(states.iter().map(|s| s.demands(rows))),
        }
    }

    pub fn queued_demands(&self, rows: usize, queued: usize) -> Vec<RowDemand> {
        match &self.ranks {
            PerRank::Single(state) => state.queued_demands(rows, queued),
            PerRank::Multi(states) => {
                merge_demands(states.iter().map(|s| s.queued_demands(rows, queued)))
            }
        }
    }

    pub fn reservation_demands(&self, rows: usize) -> Vec<RowDemand> {
        match &self.ranks {
            PerRank::Single(state) => state.reservation_demands(rows),
            PerRank::Multi(states) => {
                merge_demands(states.iter().map(|s| s.reservation_demands(rows)))
            }
        }
    }

    pub fn blocked_tails(&self) -> Vec<HistoryDomainId> {
        match &self.ranks {
            PerRank::Single(state) => state.blocked_tails(),
            PerRank::Multi(states) => {
                let mut blocked = Vec::new();
                for state in states {
                    for domain in state.blocked_tails() {
                        if !blocked.contains(&domain) {
                            blocked.push(domain);
                        }
                    }
                }
                blocked.sort_unstable();
                blocked
            }
        }
    }

    pub fn relocation_demands(&self) -> Vec<RowDemand> {
        let first = self.ranks.first();
        self.blocked_tails()
            .into_iter()
            .map(|domain| RowDemand {
                domain,
                rows: first.snapshot.store.history_page_rows(domain),
            })
            .collect()
    }

    pub fn checkpoint(&self) -> MeshCheckpoint {
        MeshCheckpoint {
            ranks: self.ranks.map_ref(SequenceState::checkpoint),
            placement: self.placement.clone(),
            committed_tokens: self.committed_tokens.clone(),
            request_hooks: self.request_id.hooks.clone(),
        }
    }

    /// Close this sequence, releasing every rank's row and bank claims.
    pub fn close(self) {
        drop(self);
    }
}

/// Bound transactional update handle created by
/// [`MeshSequenceState::begin_transaction`].
///
/// Enforces by construction that only the exact working fork created for this
/// transaction can commit onto its bound caller, and owns the paired
/// `on_merge` + ephemeral-lease disarm atomically.
pub struct MeshTransaction {
    caller: MeshSequenceState,
    _checkpoint: MeshCheckpoint,
    work_lease: Rc<RequestLease>,
}

impl MeshTransaction {
    /// Atomically merge `work`'s ephemeral request history into the bound
    /// caller's logical request ID, disarm `work`'s ephemeral lease, transfer
    /// the caller's live lease onto `work`, drop the superseded caller state,
    /// and return `work` owning the caller's logical request ID.
    pub fn commit(mut self, mut work: MeshSequenceState) -> MeshSequenceState {
        assert!(
            Rc::ptr_eq(&self.work_lease, &work.request_id),
            "MeshTransaction::commit requires the exact working sequence created by begin_transaction"
        );
        if let Some(hooks) = &work.request_id.hooks {
            (hooks.on_merge)(work.request_id.id, self.caller.request_id.id);
        }
        work.request_id.disarm();
        std::mem::swap(&mut self.caller.request_id, &mut work.request_id);
        drop(self);
        work
    }

    /// Abort the transaction, retiring `failed_work`'s ephemeral request lease
    /// and returning the bound caller sequence 100% untouched.
    pub fn abort(self, failed_work: MeshSequenceState) -> MeshSequenceState {
        assert!(
            Rc::ptr_eq(&self.work_lease, &failed_work.request_id),
            "MeshTransaction::abort requires the exact working sequence created by begin_transaction"
        );
        let Self {
            caller,
            _checkpoint,
            work_lease,
        } = self;
        drop(failed_work);
        drop(work_lease);
        drop(_checkpoint);
        caller
    }
}

fn merge_demands(mut iter: impl Iterator<Item = Vec<RowDemand>>) -> Vec<RowDemand> {
    let Some(mut merged) = iter.next() else {
        return Vec::new();
    };
    for demands in iter {
        for (acc, demand) in merged.iter_mut().zip(demands) {
            debug_assert_eq!(acc.domain, demand.domain);
            acc.rows = acc.rows.max(demand.rows);
        }
    }
    merged
}

/// One logical frozen checkpoint spanning all `P >= 1` ranks.
pub struct MeshCheckpoint {
    ranks: PerRank<StateCheckpoint>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_hooks: Option<Rc<RequestLifecycleHooks>>,
}

impl MeshCheckpoint {
    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> Option<&StateCheckpoint> {
        self.ranks.get(rank)
    }

    pub fn ranks(&self) -> &[StateCheckpoint] {
        self.ranks.as_slice()
    }

    pub fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(&self.placement, &store.placement) {
            return false;
        }
        let checkpoints = self.ranks.as_slice();
        let stores = store.ranks.as_slice();
        checkpoints.len() == stores.len()
            && checkpoints
                .iter()
                .zip(stores)
                .all(|(checkpoint, bindings)| checkpoint.belongs_to(&bindings.store))
    }

    pub fn position(&self) -> usize {
        self.ranks.first().position()
    }

    pub fn tape_rows(&self) -> usize {
        self.ranks.first().tape_rows()
    }

    pub fn history_start(&self, domain: HistoryDomainId) -> usize {
        self.ranks.first().history_start(domain)
    }

    pub fn fork(&self) -> MeshSequenceState {
        MeshSequenceState {
            ranks: self.ranks.map_ref(StateCheckpoint::fork),
            placement: self.placement.clone(),
            committed_tokens: self.committed_tokens.clone(),
            request_id: RequestLease::new(self.request_hooks.clone()),
        }
    }

    pub fn can_fork_interior_at(&self, position: usize) -> bool {
        self.ranks
            .as_slice()
            .iter()
            .all(|checkpoint| checkpoint.can_fork_interior_at(position))
    }

    pub fn fork_at(&self, position: usize) -> Result<MeshSequenceState, String> {
        let prefix_len = position.min(self.committed_tokens.len());
        let committed_tokens = self.committed_tokens[..prefix_len].to_vec();
        match &self.ranks {
            PerRank::Single(checkpoint) => Ok(MeshSequenceState {
                ranks: PerRank::Single(checkpoint.fork_at(position)?),
                placement: self.placement.clone(),
                committed_tokens,
                request_id: RequestLease::new(self.request_hooks.clone()),
            }),
            PerRank::Multi(checkpoints) => {
                if position != checkpoints[0].position() && !self.can_fork_interior_at(position) {
                    return Err(format!(
                        "checkpoint at position {} cannot fork at interior position {position}",
                        checkpoints[0].position()
                    ));
                }
                let mut forked = Vec::with_capacity(checkpoints.len());
                for checkpoint in checkpoints {
                    forked.push(checkpoint.fork_at(position)?);
                }
                Ok(MeshSequenceState {
                    ranks: PerRank::Multi(forked),
                    placement: self.placement.clone(),
                    committed_tokens,
                    request_id: RequestLease::new(self.request_hooks.clone()),
                })
            }
        }
    }
}

/// Resolution of committing a [`MeshOwnedAdvance`] across all `P >= 1` ranks.
pub enum MeshAdvanceResolution {
    Aborted(MeshSequenceState),
    Committed(MeshSequenceState),
}

/// One logical tentative advance spanning all `P >= 1` ranks, carrying the
/// bound [`MeshPlacement`] from reservation through commit.
pub struct MeshOwnedAdvance {
    ranks: PerRank<OwnedStateAdvance>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_id: Rc<RequestLease>,
}

impl MeshOwnedAdvance {
    /// Stable logical request ID carried by this tentative advance.
    pub fn request_id(&self) -> u64 {
        self.request_id.id
    }

    /// Prepare an advance whose `count` rows all commit. Atomic across all
    /// ranks: failure on rank `p` aborts ranks `0..p` before returning `Err`.
    pub fn begin(
        state: MeshSequenceState,
        count: usize,
    ) -> Result<Self, (MeshSequenceState, Error)> {
        Self::begin_rows(state, count, 0, 0)
    }

    /// Prepare an advance of `(committed, acceptable, front)` rows across all
    /// ranks. Atomic across ranks: failure on rank `p` aborts ranks `0..p`
    /// before returning `Err` with the original unchanged [`MeshSequenceState`].
    pub fn begin_rows(
        state: MeshSequenceState,
        committed: usize,
        acceptable: usize,
        front: usize,
    ) -> Result<Self, (MeshSequenceState, Error)> {
        let MeshSequenceState {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = state;
        match ranks {
            PerRank::Single(single) => {
                match OwnedStateAdvance::begin_rows(single, committed, acceptable, front) {
                    Ok(advance) => Ok(Self {
                        ranks: PerRank::Single(advance),
                        placement,
                        committed_tokens,
                        request_id,
                    }),
                    Err((single, error)) => Err((
                        MeshSequenceState {
                            ranks: PerRank::Single(single),
                            placement,
                            committed_tokens,
                            request_id,
                        },
                        error,
                    )),
                }
            }
            PerRank::Multi(states) => {
                let total = states.len();
                debug_assert_eq!(total, placement.rank_count());
                let mut prepared = Vec::with_capacity(total);
                let mut iter = states.into_iter();
                while let Some(rank_state) = iter.next() {
                    match OwnedStateAdvance::begin_rows(rank_state, committed, acceptable, front) {
                        Ok(advance) => prepared.push(advance),
                        Err((failed_state, error)) => {
                            let mut recovered = Vec::with_capacity(total);
                            for advance in prepared {
                                recovered.push(advance.abort());
                            }
                            recovered.push(failed_state);
                            recovered.extend(iter);
                            return Err((
                                MeshSequenceState {
                                    ranks: PerRank::Multi(recovered),
                                    placement,
                                    committed_tokens,
                                    request_id,
                                },
                                error,
                            ));
                        }
                    }
                }
                Ok(Self {
                    ranks: PerRank::Multi(prepared),
                    placement,
                    committed_tokens,
                    request_id,
                })
            }
        }
    }

    /// Trailing up to `max_context` committed tokens for `Operator::NGramInput`
    /// prior to this tentative advance.
    pub fn recent_ngram_tokens(&self, max_context: usize) -> &[u64] {
        let start = self.committed_tokens.len().saturating_sub(max_context);
        &self.committed_tokens[start..]
    }

    /// The immutable ranked placement bound at reservation and carried through
    /// commit.
    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> Option<&OwnedStateAdvance> {
        self.ranks.get(rank)
    }

    pub fn ranks(&self) -> &[OwnedStateAdvance] {
        self.ranks.as_slice()
    }

    pub fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(&self.placement, &store.placement) {
            return false;
        }
        let advances = self.ranks.as_slice();
        let stores = store.ranks.as_slice();
        advances.len() == stores.len()
            && advances
                .iter()
                .zip(stores)
                .all(|(advance, bindings)| advance.belongs_to(&bindings.store))
    }

    pub fn position(&self) -> usize {
        self.ranks.first().position()
    }

    pub fn rows(&self) -> usize {
        self.ranks.first().rows()
    }

    pub fn bindings(&self, rank: usize) -> OwnedAdvanceBindings<'_> {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .bindings()
    }

    /// Abort across all `P` ranks, releasing every tentative claim and
    /// returning the unchanged [`MeshSequenceState`].
    pub fn abort(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedStateAdvance::abort),
            placement,
            committed_tokens,
            request_id,
        }
    }

    pub fn commit_all(self) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        let rows = self.rows();
        self.commit(rows)
    }

    /// Atomically commit `accepted` rows across all `P` ranks.
    ///
    /// If `accepted == 0`, all ranks abort cleanly. If `accepted` is invalid
    /// (exceeds rows, includes a front row, or ends before published recurrent
    /// state), validation fails before any rank commits and all ranks abort
    /// back to their unchanged source state.
    pub fn commit(
        self,
        accepted: usize,
    ) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        match ranks {
            PerRank::Single(advance) => match advance.commit(accepted) {
                Ok(OwnedAdvanceResolution::Aborted(state)) => {
                    Ok(MeshAdvanceResolution::Aborted(MeshSequenceState {
                        ranks: PerRank::Single(state),
                        placement,
                        committed_tokens,
                        request_id,
                    }))
                }
                Ok(OwnedAdvanceResolution::Committed(state)) => {
                    Ok(MeshAdvanceResolution::Committed(MeshSequenceState {
                        ranks: PerRank::Single(state),
                        placement,
                        committed_tokens,
                        request_id,
                    }))
                }
                Err((state, error)) => Err((
                    MeshSequenceState {
                        ranks: PerRank::Single(state),
                        placement,
                        committed_tokens,
                        request_id,
                    },
                    error,
                )),
            },
            PerRank::Multi(mut advances) => {
                debug_assert_eq!(advances.len(), placement.rank_count());
                if accepted == 0 {
                    let states = advances
                        .into_iter()
                        .map(OwnedStateAdvance::abort)
                        .collect();
                    return Ok(MeshAdvanceResolution::Aborted(MeshSequenceState {
                        ranks: PerRank::Multi(states),
                        placement,
                        committed_tokens,
                        request_id,
                    }));
                }
                // Commit rank 0 first: because every rank shares identical
                // `count`, `committed`, `acceptable`, and
                // `has_recurrent_components`, any invalid `accepted` fails on
                // rank 0 before any rank mutates, allowing clean abort of
                // ranks `1..P`.
                let mut iter = advances.drain(..);
                let first = iter.next().expect("Multi has >= 2 ranks");
                let first_state = match first.commit(accepted) {
                    Ok(OwnedAdvanceResolution::Committed(state)) => state,
                    Ok(OwnedAdvanceResolution::Aborted(_)) => {
                        unreachable!("accepted > 0 never resolves to Aborted")
                    }
                    Err((state, error)) => {
                        let mut recovered = Vec::with_capacity(1 + iter.len());
                        recovered.push(state);
                        for remaining in iter {
                            recovered.push(remaining.abort());
                        }
                        return Err((
                            MeshSequenceState {
                                ranks: PerRank::Multi(recovered),
                                placement,
                                committed_tokens,
                                request_id,
                            },
                            error,
                        ));
                    }
                };
                let mut committed = Vec::with_capacity(1 + iter.len());
                committed.push(first_state);
                for advance in iter {
                    match advance.commit(accepted) {
                        Ok(OwnedAdvanceResolution::Committed(state)) => committed.push(state),
                        Ok(OwnedAdvanceResolution::Aborted(_)) => {
                            unreachable!("accepted > 0 never resolves to Aborted")
                        }
                        Err((_, error)) => {
                            panic!(
                                "invariant violated: rank commit disagreed with rank 0 after mesh validation: {error}"
                            );
                        }
                    }
                }
                debug_assert!({
                    let stores: Vec<&Rc<StateStore>> =
                        committed.iter().map(|s| &s.snapshot.store).collect();
                    placement.verify_store_order(&stores)
                });
                Ok(MeshAdvanceResolution::Committed(MeshSequenceState {
                    ranks: PerRank::Multi(committed),
                    placement,
                    committed_tokens,
                    request_id,
                }))
            }
        }
    }

    pub fn successor(&self, count: usize) -> Result<MeshOwnedSuccessorAdvance, Error> {
        Ok(MeshOwnedSuccessorAdvance {
            ranks: self
                .ranks
                .try_map_ref(|advance| advance.successor(count))?,
            placement: self.placement.clone(),
        })
    }

    pub fn chained(&self, count: usize) -> Result<MeshOwnedChainedAdvance, Error> {
        Ok(MeshOwnedChainedAdvance {
            ranks: self.ranks.try_map_ref(|advance| advance.chained(count))?,
            placement: self.placement.clone(),
        })
    }
}

/// One logical queued successor advance spanning all `P >= 1` ranks.
pub struct MeshOwnedSuccessorAdvance {
    ranks: PerRank<OwnedSuccessorAdvance>,
    placement: Rc<MeshPlacement>,
}

impl MeshOwnedSuccessorAdvance {
    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> Option<&OwnedSuccessorAdvance> {
        self.ranks.get(rank)
    }

    pub fn ranks(&self) -> &[OwnedSuccessorAdvance] {
        self.ranks.as_slice()
    }

    pub fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(&self.placement, &store.placement) {
            return false;
        }
        let advances = self.ranks.as_slice();
        let stores = store.ranks.as_slice();
        advances.len() == stores.len()
            && advances
                .iter()
                .zip(stores)
                .all(|(advance, bindings)| advance.belongs_to(&bindings.store))
    }

    pub fn position(&self) -> usize {
        self.ranks.first().position()
    }

    pub fn rows(&self) -> usize {
        self.ranks.first().rows()
    }

    pub fn bindings(&self, rank: usize) -> OwnedAdvanceBindings<'_> {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .bindings()
    }

    pub fn successor(&self, count: usize) -> Result<Self, Error> {
        Ok(Self {
            ranks: self
                .ranks
                .try_map_ref(|advance| advance.successor(count))?,
            placement: self.placement.clone(),
        })
    }

    /// Join the predecessor's committed [`MeshSequenceState`] across all ranks
    /// atomically. If placement mismatches or any rank fails, every rank's
    /// original [`SequenceState`] is recovered unchanged.
    pub fn attach(
        self,
        state: MeshSequenceState,
    ) -> Result<MeshOwnedAdvance, (MeshSequenceState, Error)> {
        if !Rc::ptr_eq(&self.placement, &state.placement) {
            return Err((
                state,
                Error::Request("successor placement does not match sequence placement".into()),
            ));
        }
        let Self {
            ranks: succ_ranks,
            placement,
        } = self;
        let MeshSequenceState {
            ranks: state_ranks,
            placement: state_placement,
            committed_tokens,
            request_id,
        } = state;
        match (succ_ranks, state_ranks) {
            (PerRank::Single(succ), PerRank::Single(single)) => match succ.attach(single) {
                Ok(advance) => Ok(MeshOwnedAdvance {
                    ranks: PerRank::Single(advance),
                    placement,
                    committed_tokens,
                    request_id,
                }),
                Err((single, error)) => Err((
                    MeshSequenceState {
                        ranks: PerRank::Single(single),
                        placement,
                        committed_tokens,
                        request_id,
                    },
                    error,
                )),
            },
            (PerRank::Multi(succs), PerRank::Multi(states)) if succs.len() == states.len() => {
                let total = states.len();
                let mut attached = Vec::with_capacity(total);
                let mut succ_iter = succs.into_iter();
                let mut state_iter = states.into_iter();
                while let (Some(succ), Some(rank_state)) = (succ_iter.next(), state_iter.next()) {
                    match succ.attach(rank_state) {
                        Ok(advance) => attached.push(advance),
                        Err((failed_state, error)) => {
                            let mut recovered = Vec::with_capacity(total);
                            for advance in attached {
                                recovered.push(advance.abort());
                            }
                            recovered.push(failed_state);
                            recovered.extend(state_iter);
                            drop(succ_iter);
                            return Err((
                                MeshSequenceState {
                                    ranks: PerRank::Multi(recovered),
                                    placement,
                                    committed_tokens,
                                    request_id,
                                },
                                error,
                            ));
                        }
                    }
                }
                Ok(MeshOwnedAdvance {
                    ranks: PerRank::Multi(attached),
                    placement,
                    committed_tokens,
                    request_id,
                })
            }
            (_, state_ranks) => Err((
                MeshSequenceState {
                    ranks: state_ranks,
                    placement: state_placement,
                    committed_tokens,
                    request_id,
                },
                Error::Request("successor rank count does not match sequence rank count".into()),
            )),
        }
    }
}

/// One logical chained chunk spanning all `P >= 1` ranks.
pub struct MeshOwnedChainedAdvance {
    ranks: PerRank<OwnedChainedAdvance>,
    placement: Rc<MeshPlacement>,
}

impl MeshOwnedChainedAdvance {
    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> Option<&OwnedChainedAdvance> {
        self.ranks.get(rank)
    }

    pub fn ranks(&self) -> &[OwnedChainedAdvance] {
        self.ranks.as_slice()
    }

    pub fn chained(&self, count: usize) -> Result<Self, Error> {
        Ok(Self {
            ranks: self.ranks.try_map_ref(|chunk| chunk.chained(count))?,
            placement: self.placement.clone(),
        })
    }
}

/// One logical prompt chain spanning all `P >= 1` ranks.
pub struct MeshOwnedChainAdvance {
    ranks: PerRank<OwnedChainAdvance>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_id: Rc<RequestLease>,
}

impl MeshOwnedChainAdvance {
    pub fn begin(first: MeshOwnedAdvance) -> Result<Self, (MeshOwnedAdvance, Error)> {
        let MeshOwnedAdvance {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = first;
        match ranks {
            PerRank::Single(advance) => match OwnedChainAdvance::begin(advance) {
                Ok(chain) => Ok(Self {
                    ranks: PerRank::Single(chain),
                    placement,
                    committed_tokens,
                    request_id,
                }),
                Err((advance, error)) => Err((
                    MeshOwnedAdvance {
                        ranks: PerRank::Single(advance),
                        placement,
                        committed_tokens,
                        request_id,
                    },
                    error,
                )),
            },
            PerRank::Multi(advances) => {
                let mut iter = advances.into_iter();
                let first_rank = iter.next().expect("Multi has >= 2 ranks");
                let first_chain = match OwnedChainAdvance::begin(first_rank) {
                    Ok(chain) => chain,
                    Err((advance, error)) => {
                        let mut recovered = Vec::with_capacity(1 + iter.len());
                        recovered.push(advance);
                        recovered.extend(iter);
                        return Err((
                            MeshOwnedAdvance {
                                ranks: PerRank::Multi(recovered),
                                placement,
                                committed_tokens,
                                request_id,
                            },
                            error,
                        ));
                    }
                };
                let mut chains = Vec::with_capacity(1 + iter.len());
                chains.push(first_chain);
                for advance in iter {
                    match OwnedChainAdvance::begin(advance) {
                        Ok(chain) => chains.push(chain),
                        Err((_, error)) => {
                            panic!(
                                "invariant violated: rank chain begin disagreed with rank 0: {error}"
                            );
                        }
                    }
                }
                Ok(Self {
                    ranks: PerRank::Multi(chains),
                    placement,
                    committed_tokens,
                    request_id,
                })
            }
        }
    }

    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn end(&self) -> usize {
        self.ranks.first().end()
    }

    pub fn join(
        &mut self,
        chunk: MeshOwnedChainedAdvance,
    ) -> Result<(), (MeshOwnedChainedAdvance, Error)> {
        if !Rc::ptr_eq(&self.placement, &chunk.placement) {
            return Err((
                chunk,
                Error::Request("chained chunk placement does not match chain placement".into()),
            ));
        }
        let MeshOwnedChainedAdvance {
            ranks: chunk_ranks,
            placement: chunk_placement,
        } = chunk;
        match (&mut self.ranks, chunk_ranks) {
            (PerRank::Single(chain), PerRank::Single(chunk)) => {
                chain.join(chunk).map_err(|(chunk, error)| {
                    (
                        MeshOwnedChainedAdvance {
                            ranks: PerRank::Single(chunk),
                            placement: chunk_placement,
                        },
                        error,
                    )
                })
            }
            (PerRank::Multi(chains), PerRank::Multi(chunks)) if chains.len() == chunks.len() => {
                let mut chunk_iter = chunks.into_iter();
                let first_chunk = chunk_iter.next().expect("Multi has >= 2 ranks");
                if let Err((first_chunk, error)) = chains[0].join(first_chunk) {
                    let mut recovered = Vec::with_capacity(1 + chunk_iter.len());
                    recovered.push(first_chunk);
                    recovered.extend(chunk_iter);
                    return Err((
                        MeshOwnedChainedAdvance {
                            ranks: PerRank::Multi(recovered),
                            placement: chunk_placement,
                        },
                        error,
                    ));
                }
                for (chain, rank_chunk) in chains[1..].iter_mut().zip(chunk_iter) {
                    if let Err((_, error)) = chain.join(rank_chunk) {
                        panic!(
                            "invariant violated: rank chain join disagreed with rank 0: {error}"
                        );
                    }
                }
                Ok(())
            }
            (_, chunk_ranks) => Err((
                MeshOwnedChainedAdvance {
                    ranks: chunk_ranks,
                    placement: chunk_placement,
                },
                Error::Request("chained chunk rank count does not match chain rank count".into()),
            )),
        }
    }

    pub fn commit(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedChainAdvance::commit),
            placement,
            committed_tokens,
            request_id,
        }
    }

    pub fn abort(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedChainAdvance::abort),
            placement,
            committed_tokens,
            request_id,
        }
    }
}

/// One logical tail-page relocation spanning all `P >= 1` ranks.
pub struct MeshOwnedTailRelocation {
    ranks: PerRank<OwnedTailRelocation>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_id: Rc<RequestLease>,
}

impl MeshOwnedTailRelocation {
    /// Prepare tail relocation of `domain` across all `P` ranks atomically.
    /// If rank `p` fails (e.g. no free page), ranks `0..p` abort and the
    /// unchanged [`MeshSequenceState`] is returned.
    pub fn prepare(
        state: MeshSequenceState,
        domain: HistoryDomainId,
    ) -> Result<Self, (MeshSequenceState, Error)> {
        let MeshSequenceState {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = state;
        match ranks {
            PerRank::Single(single) => match OwnedTailRelocation::prepare(single, domain) {
                Ok(relocation) => Ok(Self {
                    ranks: PerRank::Single(relocation),
                    placement,
                    committed_tokens,
                    request_id,
                }),
                Err((single, error)) => Err((
                    MeshSequenceState {
                        ranks: PerRank::Single(single),
                        placement,
                        committed_tokens,
                        request_id,
                    },
                    error,
                )),
            },
            PerRank::Multi(states) => {
                let total = states.len();
                let mut prepared = Vec::with_capacity(total);
                let mut iter = states.into_iter();
                while let Some(rank_state) = iter.next() {
                    match OwnedTailRelocation::prepare(rank_state, domain) {
                        Ok(relocation) => prepared.push(relocation),
                        Err((failed_state, error)) => {
                            let mut recovered = Vec::with_capacity(total);
                            for relocation in prepared {
                                recovered.push(relocation.abort());
                            }
                            recovered.push(failed_state);
                            recovered.extend(iter);
                            return Err((
                                MeshSequenceState {
                                    ranks: PerRank::Multi(recovered),
                                    placement,
                                    committed_tokens,
                                    request_id,
                                },
                                error,
                            ));
                        }
                    }
                }
                Ok(Self {
                    ranks: PerRank::Multi(prepared),
                    placement,
                    committed_tokens,
                    request_id,
                })
            }
        }
    }

    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn domain(&self) -> HistoryDomainId {
        self.ranks.first().domain()
    }

    pub fn rank(&self, rank: usize) -> Option<&OwnedTailRelocation> {
        self.ranks.get(rank)
    }

    pub fn ranks(&self) -> &[OwnedTailRelocation] {
        self.ranks.as_slice()
    }

    pub fn copy(&self, rank: usize) -> &StoreCopy {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .copy()
    }

    pub fn commit(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedTailRelocation::commit),
            placement,
            committed_tokens,
            request_id,
        }
    }

    pub fn abort(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedTailRelocation::abort),
            placement,
            committed_tokens,
            request_id,
        }
    }
}

/// The tentative rows of one multi-device launch slot: an advance of accepted
/// state, a successor of an advance still in flight, or a chunk chained behind
/// one.
pub enum MeshTentativeAdvance {
    Accepted(MeshOwnedAdvance),
    Successor(MeshOwnedSuccessorAdvance),
    Chained(MeshOwnedChainedAdvance),
}

impl MeshTentativeAdvance {
    fn placement_rc(&self) -> &Rc<MeshPlacement> {
        match self {
            Self::Accepted(advance) => &advance.placement,
            Self::Successor(advance) => &advance.placement,
            Self::Chained(chunk) => &chunk.placement,
        }
    }

    pub fn placement(&self) -> &MeshPlacement {
        self.placement_rc()
    }

    pub fn rank_count(&self) -> usize {
        match self {
            Self::Accepted(advance) => advance.rank_count(),
            Self::Successor(advance) => advance.rank_count(),
            Self::Chained(chunk) => chunk.rank_count(),
        }
    }

    pub fn position(&self) -> usize {
        match self {
            Self::Accepted(advance) => advance.position(),
            Self::Successor(advance) => advance.position(),
            Self::Chained(chunk) => chunk.ranks.first().advance.position(),
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Accepted(advance) => advance.rows(),
            Self::Successor(advance) => advance.rows(),
            Self::Chained(chunk) => chunk.ranks.first().advance.rows(),
        }
    }

    pub fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(self.placement_rc(), &store.placement) {
            return false;
        }
        match self {
            Self::Accepted(advance) => advance.belongs_to(store),
            Self::Successor(advance) => advance.belongs_to(store),
            Self::Chained(chunk) => {
                let chunks = chunk.ranks.as_slice();
                let stores = store.ranks.as_slice();
                chunks.len() == stores.len()
                    && chunks
                        .iter()
                        .zip(stores)
                        .all(|(c, bindings)| c.advance.belongs_to(&bindings.store))
            }
        }
    }

    pub fn bindings(&self, rank: usize) -> OwnedAdvanceBindings<'_> {
        match self {
            Self::Accepted(advance) => advance.bindings(rank),
            Self::Successor(advance) => advance.bindings(rank),
            Self::Chained(chunk) => chunk
                .rank(rank)
                .expect("rank index within mesh rank count")
                .advance
                .bindings(),
        }
    }

    pub fn successor(&self, count: usize) -> Result<MeshOwnedSuccessorAdvance, Error> {
        match self {
            Self::Accepted(advance) => advance.successor(count),
            Self::Successor(advance) => advance.successor(count),
            Self::Chained(_) => Err(Error::from("only its chain follows a chained chunk")),
        }
    }

    /// Build queued successors for a batch of slots spanning the same
    /// [`MeshPlacement`]. Atomic across ranks: if rank `p` fails, ranks `0..p`
    /// drop and release their rows, banks, and admitted slabs automatically.
    pub fn successors<'a>(
        slots: impl IntoIterator<Item = (&'a MeshTentativeAdvance, usize, usize)>,
    ) -> Result<Vec<MeshOwnedSuccessorAdvance>, Error> {
        let slots: Vec<_> = slots.into_iter().collect();
        let Some((first, ..)) = slots.first() else {
            return Ok(Vec::new());
        };
        let placement = first.placement_rc().clone();
        if slots
            .iter()
            .any(|(advance, ..)| !Rc::ptr_eq(advance.placement_rc(), &placement))
        {
            return Err(Error::from(
                "one step's successors must share the same mesh placement",
            ));
        }
        let rank_count = placement.rank_count();
        if rank_count == 1 {
            let per_rank = follow_rank_slots(&slots, 0)?;
            return Ok(per_rank
                .into_iter()
                .map(|advance| MeshOwnedSuccessorAdvance {
                    ranks: PerRank::Single(advance),
                    placement: placement.clone(),
                })
                .collect());
        }
        let mut by_rank: Vec<Vec<OwnedSuccessorAdvance>> = Vec::with_capacity(rank_count);
        for rank in 0..rank_count {
            by_rank.push(follow_rank_slots(&slots, rank)?);
        }
        let slot_count = slots.len();
        let mut per_slot: Vec<Vec<OwnedSuccessorAdvance>> = (0..slot_count)
            .map(|_| Vec::with_capacity(rank_count))
            .collect();
        for rank_slots in by_rank {
            for (slot_idx, advance) in rank_slots.into_iter().enumerate() {
                per_slot[slot_idx].push(advance);
            }
        }
        Ok(per_slot
            .into_iter()
            .map(|ranks| MeshOwnedSuccessorAdvance {
                ranks: PerRank::Multi(ranks),
                placement: placement.clone(),
            })
            .collect())
    }
}

fn follow_rank_slots(
    slots: &[(&MeshTentativeAdvance, usize, usize)],
    rank: usize,
) -> Result<Vec<OwnedSuccessorAdvance>, Error> {
    let mut rank_slots = Vec::with_capacity(slots.len());
    for &(advance, committed, front) in slots {
        let predecessor = match advance {
            MeshTentativeAdvance::Accepted(adv) => adv
                .rank(rank)
                .expect("rank index within mesh rank count")
                .predecessor()?,
            MeshTentativeAdvance::Successor(adv) => adv
                .rank(rank)
                .expect("rank index within mesh rank count")
                .predecessor(),
            MeshTentativeAdvance::Chained(_) => {
                return Err(Error::from("only its chain follows a chained chunk"));
            }
        };
        rank_slots.push((predecessor, committed, front, None));
    }
    super::advance::follow(rank_slots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BankCapacity, CodecSpec, ComponentDescriptor, ComponentSpec, HistoryDomainLayout,
        HistoryDomainPlan, LayerRef, OwnDevice,
    };
    use seismic::{Contract, DType, Pool, PoolCharges};
    use std::sync::Arc;

    const TOKEN: HistoryDomainId = HistoryDomainId(0);

    fn make_rank_store(
        device: &OwnDevice,
        context: usize,
        rows: usize,
        kv_heads: usize,
        head_dim: usize,
        specs: Vec<ComponentSpec>,
        banks: BankCapacity,
    ) -> Result<StoreBindings, Error> {
        let width = kv_heads * head_dim;
        let component = ComponentDescriptor::new(
            LayerRef::Target(0),
            CodecSpec::dense(DType::F16, width, width),
            1,
        )?;
        device
            .store(
                context,
                context,
                vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: vec![component],
                    },
                    logical_rows: rows,
                }],
                specs,
                banks,
            )
            .map(|(_, bindings)| bindings)
    }

    fn open_bounded_device(granule: u64, limit_bytes: u64) -> OwnDevice {
        let catalog = seismic::Devices::discover(&[]).expect("devices discovered");
        let (device, _unbounded_tally) = seismic::testing::open_backend_tallied(
            &catalog,
            seismic::BackendName::Cpu,
            Default::default(),
        )
        .expect("CPU backend opens");
        let identity = seismic::memory::Store::identity(&_unbounded_tally).clone();
        let tally = seismic::memory::Tally::limited(identity, limit_bytes);
        let entry: Arc<dyn seismic::memory::Entry> = Arc::new(tally.clone());
        let charges = PoolCharges::one(&device.charges_in(Contract::DeviceOnly, entry));
        let pool = Pool::open(&charges, Contract::DeviceOnly, granule, granule)
            .expect("bounded pool opens");
        OwnDevice {
            device: Rc::new(device),
            tally,
            pool,
        }
    }

    #[test]
    fn p1_single_rank_delegates_identically_with_zero_overhead() {
        let device = OwnDevice::cpu();
        let bindings = make_rank_store(
            &device,
            16,
            256,
            4,
            64,
            vec![ComponentSpec {
                shape: vec![4, 16],
                dtype: DType::F32,
            }],
            BankCapacity {
                active: 2,
                in_flight: 2,
                retained: 1,
            },
        )
        .unwrap();
        let mut mesh = MeshStateStore::single(bindings);
        assert_eq!(mesh.rank_count(), 1);
        assert!(mesh.is_single());
        assert_eq!(mesh.placement().rank_count(), 1);
        assert_eq!(mesh.context_capacity(), 16);
        assert_eq!(mesh.sole_history_domain().unwrap(), TOKEN);
        assert_eq!(
            mesh.history_page_rows(TOKEN),
            mesh.primary().history_page_rows(TOKEN)
        );
        assert!(mesh.has_recurrent_components());

        let state = mesh.create().unwrap();
        assert!(state.belongs_to(&mesh));
        assert_eq!(state.placement(), mesh.placement());
        assert_eq!(state.position(), 0);
        assert_eq!(state.rank_count(), 1);

        mesh.provision(&state.demands(4), 1).unwrap();
        let adv = mesh.prepare_advance(state, 4).ok().unwrap();
        assert!(adv.belongs_to(&mesh));
        assert_eq!(adv.placement(), mesh.placement());
        assert_eq!(adv.rows(), 4);
        assert_eq!(adv.bindings(0).destinations[0].len(), 4);
        assert_eq!(mesh.occupied_rows(TOKEN), 4);

        let MeshAdvanceResolution::Committed(state) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("commit_all must commit");
        };
        assert_eq!(state.position(), 4);
        assert_eq!(mesh.occupied_rows(TOKEN), 4);

        let ckpt = mesh.checkpoint(&state);
        assert!(ckpt.belongs_to(&mesh));
        assert_eq!(ckpt.position(), 4);
        let forked = mesh.fork(&ckpt);
        assert_eq!(forked.position(), 4);
        // Sibling fork shares the partial last page; closing it unblocks in-place growth.
        assert_eq!(state.blocked_tails(), [TOKEN]);
        mesh.close(forked);
        assert!(state.blocked_tails().is_empty());

        // Abort recovers state cleanly.
        let adv = mesh.prepare_advance(state, 2).ok().unwrap();
        assert_eq!(mesh.occupied_rows(TOKEN), 6);
        let state = mesh.abort(adv);
        assert_eq!(state.position(), 4);
        assert_eq!(mesh.occupied_rows(TOKEN), 4);

        mesh.close(state);
        drop(ckpt);
        assert_eq!(mesh.occupied_rows(TOKEN), 0);
        assert_eq!(mesh.referenced_bytes(), 0);
        assert_eq!(mesh.shrink(&NextSteps::default()).unwrap(), crate::TEST_GRANULE);
        assert_eq!(mesh.shrink(&NextSteps::default()).unwrap(), 0);
    }

    #[test]
    fn construction_validates_non_empty_and_cross_rank_invariants() {
        assert!(matches!(
            MeshStateStore::new(vec![]),
            Err(Error::Request(ref msg)) if msg.contains("at least one rank")
        ));

        let dev0 = OwnDevice::cpu();
        let dev1 = OwnDevice::cpu();
        let banks = BankCapacity {
            active: 1,
            in_flight: 1,
            retained: 0,
        };

        // Mismatched context_capacity / page_rows rejected.
        let r0 = make_rank_store(&dev0, 256, 256, 3, 64, vec![], banks).unwrap();
        let r1 = make_rank_store(&dev1, 65536, 65536, 5, 64, vec![], banks).unwrap();
        assert_ne!(r0.history_page_rows(TOKEN), r1.history_page_rows(TOKEN));
        assert!(matches!(
            MeshStateStore::new(vec![r0, r1]),
            Err(Error::Request(_))
        ));

        // Same context_capacity, mismatched domain kind (Window vs Token).
        let r0 = dev0
            .store(
                512,
                512,
                vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: vec![ComponentDescriptor::new(
                            LayerRef::Target(0),
                            CodecSpec::dense(DType::F16, 192, 192),
                            1,
                        )
                        .unwrap()],
                    },
                    logical_rows: 512,
                }],
                vec![],
                banks,
            )
            .unwrap()
            .1;
        let r1 = dev1
            .store(
                512,
                512,
                vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Window {
                        rows: 128,
                        components: vec![ComponentDescriptor::new(
                            LayerRef::Target(0),
                            CodecSpec::dense(DType::F16, 320, 320),
                            1,
                        )
                        .unwrap()],
                    },
                    logical_rows: 512,
                }],
                vec![],
                banks,
            )
            .unwrap()
            .1;
        assert!(matches!(
            MeshStateStore::new(vec![r0, r1]),
            Err(Error::Request(ref msg)) if msg.contains("kind")
        ));

        // Mismatched domain count rejected.
        let r0 = make_rank_store(&dev0, 512, 512, 3, 64, vec![], banks).unwrap();
        let r1 = dev1
            .store(
                512,
                512,
                vec![
                    HistoryDomainPlan {
                        layout: HistoryDomainLayout::Token {
                            components: vec![ComponentDescriptor::new(
                                LayerRef::Target(0),
                                CodecSpec::dense(DType::F16, 320, 320),
                                1,
                            )
                            .unwrap()],
                        },
                        logical_rows: 512,
                    },
                    HistoryDomainPlan {
                        layout: HistoryDomainLayout::Window {
                            rows: 64,
                            components: vec![ComponentDescriptor::new(
                                LayerRef::Target(1),
                                CodecSpec::dense(DType::F16, 320, 320),
                                1,
                            )
                            .unwrap()],
                        },
                        logical_rows: 512,
                    },
                ],
                vec![],
                banks,
            )
            .unwrap()
            .1;
        assert!(matches!(
            MeshStateStore::new(vec![r0, r1]),
            Err(Error::Request(ref msg)) if msg.contains("history domains")
        ));
    }

    #[test]
    fn p2_asymmetric_heads_lockstep_lifecycle_and_bound_ranked_placement() {
        // Rank 0: 3 KV heads; Rank 1: 5 KV heads (head_dim = 64, F16).
        let dev0 = OwnDevice::cpu();
        let dev1 = OwnDevice::cpu();
        let banks = BankCapacity {
            active: 2,
            in_flight: 3,
            retained: 1,
        };
        let r0 = make_rank_store(
            &dev0,
            1024,
            1024,
            3,
            64,
            vec![ComponentSpec {
                shape: vec![3, 16, 16],
                dtype: DType::F32,
            }],
            banks,
        )
        .unwrap();
        let r1 = make_rank_store(
            &dev1,
            1024,
            1024,
            5,
            64,
            vec![ComponentSpec {
                shape: vec![5, 16, 16],
                dtype: DType::F32,
            }],
            banks,
        )
        .unwrap();
        assert_eq!(r0.history_page_rows(TOKEN), r1.history_page_rows(TOKEN));
        assert_ne!(r0.history_row_bytes(TOKEN), r1.history_row_bytes(TOKEN));

        let mut mesh = MeshStateStore::new(vec![r0, r1]).unwrap();
        assert_eq!(mesh.rank_count(), 2);
        assert!(!mesh.is_single());
        // Ranked placement binds exact rank order + per-rank KV geometry.
        assert_eq!(mesh.placement().rank(0).unwrap().rank, 0);
        assert_eq!(mesh.placement().rank(1).unwrap().rank, 1);
        assert_eq!(
            mesh.placement().rank(0).unwrap().domain_row_bytes[0],
            mesh.rank(0).unwrap().history_row_bytes(TOKEN)
        );
        assert_eq!(
            mesh.placement().rank(1).unwrap().domain_row_bytes[0],
            mesh.rank(1).unwrap().history_row_bytes(TOKEN)
        );
        assert_ne!(
            mesh.placement().rank(0).unwrap().domain_row_bytes,
            mesh.placement().rank(1).unwrap().domain_row_bytes
        );

        let state = mesh.create().unwrap();
        assert!(state.belongs_to(&mesh));

        // Provision and commit 4 rows across both asymmetric ranks.
        mesh.provision(&state.demands(4), 1).unwrap();
        let adv = mesh.prepare_advance(state, 4).ok().unwrap();
        assert_eq!(adv.placement(), mesh.placement());
        assert_eq!(
            adv.bindings(0).destinations[0],
            adv.bindings(1).destinations[0]
        );
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 4);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 4);

        let MeshAdvanceResolution::Committed(state) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("commit_all must commit on both ranks");
        };
        assert_eq!(state.position(), 4);
        assert_eq!(state.rank(0).unwrap().position(), 4);
        assert_eq!(state.rank(1).unwrap().position(), 4);

        // Speculative advance + partial commit publishes matching tape versions on both ranks.
        mesh.provision(&state.demands(4), 1).unwrap();
        let adv = mesh.prepare_advance_rows(state, 1, 3, 0).ok().unwrap();
        let MeshAdvanceResolution::Committed(state) = mesh.commit(adv, 3).ok().unwrap() else {
            panic!("partial speculative prefix must commit on both ranks");
        };
        assert_eq!((state.position(), state.tape_rows()), (7, 2));
        assert_eq!(
            (
                state.rank(0).unwrap().position(),
                state.rank(0).unwrap().tape_rows()
            ),
            (7, 2)
        );
        assert_eq!(
            (
                state.rank(1).unwrap().position(),
                state.rank(1).unwrap().tape_rows()
            ),
            (7, 2)
        );

        // Checkpoint & fork share rows across both ranks.
        let ckpt = mesh.checkpoint(&state);
        assert!(ckpt.belongs_to(&mesh));
        let forked = mesh.fork(&ckpt);
        assert_eq!((forked.position(), forked.tape_rows()), (7, 2));
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 7);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 7);

        // Sibling fork blocks both ranks' partial last page; relocate across both ranks.
        assert_eq!(state.blocked_tails(), [TOKEN]);
        mesh.provision(&state.relocation_demands(), 0).unwrap();
        let relocation = MeshOwnedTailRelocation::prepare(state, TOKEN).ok().unwrap();
        assert_eq!(relocation.domain(), TOKEN);
        assert_eq!(relocation.copy(0).rows(), 7);
        assert_eq!(relocation.copy(1).rows(), 7);
        let state = relocation.commit();
        assert!(state.blocked_tails().is_empty());
        // Relocated state holds its own copy of the 7 rows while forked + ckpt share the original 7.
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 14);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 14);

        // Invalid commit prefix fails atomically on BOTH ranks with zero mutation.
        mesh.provision(&state.demands(3), 1).unwrap();
        let adv = mesh.prepare_advance_rows(state, 2, 1, 0).ok().unwrap();
        let (state, err) = mesh.commit(adv, 1).err().unwrap();
        assert!(matches!(err, Error::Request(_)));
        assert_eq!(state.position(), 7);
        assert_eq!(state.rank(0).unwrap().position(), 7);
        assert_eq!(state.rank(1).unwrap().position(), 7);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 14);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 14);

        // Abort recovers both ranks.
        let adv = mesh.prepare_advance(state, 2).ok().unwrap();
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 16);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 16);
        let state = mesh.abort(adv);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 14);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 14);

        // Close all live states and drop checkpoint: both ranks return to 0 occupied rows.
        mesh.close(forked);
        mesh.close(state);
        drop(ckpt);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 0);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 0);
        assert_eq!(mesh.referenced_bytes(), 0);
    }

    #[test]
    fn partial_failure_on_rank1_provision_unwinds_rank0_with_zero_leak_or_drift() {
        // 1 MiB granule:
        // Rank 0 (3 KV heads, head_dim=64, F16): 5 pages/slab (1280 rows/slab).
        // Rank 1 (5 KV heads, head_dim=64, F16): 3 pages/slab (768 rows/slab).
        let granule = 1 << 20;
        let dev0 = OwnDevice::cpu_of(granule);
        let dev1 = open_bounded_device(granule, 2 * granule + 256 * 1024);

        let banks = BankCapacity {
            active: 2,
            in_flight: 2,
            retained: 0,
        };
        let r0 = make_rank_store(&dev0, 4096, 4096, 3, 64, vec![], banks).unwrap();
        let r1 = make_rank_store(&dev1, 4096, 4096, 5, 64, vec![], banks).unwrap();
        assert_eq!(r0.history_page_rows(TOKEN), 256);
        assert_eq!(r1.history_page_rows(TOKEN), 256);

        let mut mesh = MeshStateStore::new(vec![r0, r1]).unwrap();

        let r0_committed_before = mesh.rank(0).unwrap().committed_bytes();
        let r0_backed_before = mesh.rank(0).unwrap().backed_slab_bytes();
        let r0_free_before = mesh.rank(0).unwrap().free_rows(TOKEN);
        let r0_pool_held_before = dev0.pool.held_bytes();
        let r1_committed_before = mesh.rank(1).unwrap().committed_bytes();
        let r1_free_before = mesh.rank(1).unwrap().free_rows(TOKEN);

        let err = mesh
            .provision_with_growth(
                &[RowDemand {
                    domain: TOKEN,
                    rows: 2048,
                }],
                &[],
                0,
                GrowthChoice::Preferred,
            )
            .expect_err("rank 1 must fail allocation");
        assert!(
            matches!(err, Error::Tensor(_) | Error::Capacity { .. }),
            "unexpected error: {err:?}"
        );

        // Rank 0 MUST be completely unwound back to its exact pre-provision state.
        assert_eq!(mesh.rank(0).unwrap().committed_bytes(), r0_committed_before);
        assert_eq!(mesh.rank(0).unwrap().backed_slab_bytes(), r0_backed_before);
        assert_eq!(mesh.rank(0).unwrap().free_rows(TOKEN), r0_free_before);
        let release_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while dev0.pool.releasing() && std::time::Instant::now() < release_deadline {
            std::thread::yield_now();
        }
        assert_eq!(dev0.pool.held_bytes(), r0_pool_held_before);
        assert_eq!(mesh.rank(1).unwrap().committed_bytes(), r1_committed_before);
        assert_eq!(mesh.rank(1).unwrap().free_rows(TOKEN), r1_free_before);
    }

    #[test]
    fn rank1_capacity_refusal_after_rank0_reserves_unwinds_and_allows_clean_retry() {
        // Rank 0 (3 KV heads) has 5 pages = 1280 rows in its startup 1 MiB slab.
        // Rank 1 (5 KV heads) has 3 pages = 768 rows in its startup 1 MiB slab.
        let granule = 1 << 20;
        let dev0 = OwnDevice::cpu_of(granule);
        let dev1 = OwnDevice::cpu_of(granule);
        let banks = BankCapacity {
            active: 2,
            in_flight: 2,
            retained: 0,
        };
        let r0 = make_rank_store(&dev0, 4096, 4096, 3, 64, vec![], banks).unwrap();
        let r1 = make_rank_store(&dev1, 4096, 4096, 5, 64, vec![], banks).unwrap();

        let mut mesh = MeshStateStore::new(vec![r0, r1]).unwrap();
        let state = mesh.create().unwrap();

        // Commit an initial logical prefix of 256 rows across both ranks.
        let adv = mesh.prepare_advance(state, 256).ok().unwrap();
        let MeshAdvanceResolution::Committed(state) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("initial prefix must commit");
        };
        assert_eq!(state.position(), 256);
        let prefix_r0 = state.rank(0).unwrap().history_ranges(TOKEN);
        let prefix_r1 = state.rank(1).unwrap().history_ranges(TOKEN);
        let r0_free_before = mesh.rank(0).unwrap().free_rows(TOKEN);
        let r0_banks_before = mesh.rank(0).unwrap().available_banks();
        let r0_ref_before = mesh.rank(0).unwrap().referenced_bytes();

        // Now request 768 more rows without provisioning:
        // Rank 0 has 1024 free rows (768 <= 1024 -> succeeds & reserves!);
        // Rank 1 has 512 free rows (768 > 512 -> refuses with Error::Capacity!).
        assert!(mesh.rank(0).unwrap().free_rows(TOKEN) >= 768);
        assert!(mesh.rank(1).unwrap().free_rows(TOKEN) < 768);

        let (state, err) = mesh
            .prepare_advance(state, 768)
            .err()
            .expect("rank 1 must refuse capacity after rank 0 reserves");
        assert!(
            matches!(err, Error::Capacity { .. }),
            "expected Error::Capacity, got {err:?}"
        );

        // Atomic unwind: zero partial sequence published, zero leak on rank 0.
        assert_eq!(state.position(), 256);
        assert_eq!(state.rank(0).unwrap().position(), 256);
        assert_eq!(state.rank(1).unwrap().position(), 256);
        assert_eq!(state.rank(0).unwrap().history_ranges(TOKEN), prefix_r0);
        assert_eq!(state.rank(1).unwrap().history_ranges(TOKEN), prefix_r1);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 256);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 256);
        assert_eq!(mesh.rank(0).unwrap().free_rows(TOKEN), r0_free_before);
        assert_eq!(mesh.rank(0).unwrap().available_banks(), r0_banks_before);
        assert_eq!(mesh.rank(0).unwrap().referenced_bytes(), r0_ref_before);

        // Provision the needed rows and retry cleanly from the exact same logical prefix!
        mesh.provision(&state.demands(768), 1).unwrap();
        let adv = mesh.prepare_advance(state, 768).ok().unwrap();
        let MeshAdvanceResolution::Committed(state) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("retry after provisioning must commit");
        };
        assert_eq!(state.position(), 1024);
        assert_eq!(state.rank(0).unwrap().position(), 1024);
        assert_eq!(state.rank(1).unwrap().position(), 1024);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 1024);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 1024);
        mesh.close(state);
    }

    #[test]
    fn cancellation_after_submission_pins_buffers_through_completion_and_retries_cleanly() {
        let dev0 = OwnDevice::cpu();
        let dev1 = OwnDevice::cpu();
        let banks = BankCapacity {
            active: 2,
            in_flight: 2,
            retained: 0,
        };
        let r0 = make_rank_store(
            &dev0,
            1024,
            1024,
            3,
            64,
            vec![ComponentSpec {
                shape: vec![3, 8, 8],
                dtype: DType::F32,
            }],
            banks,
        )
        .unwrap();
        let r1 = make_rank_store(
            &dev1,
            1024,
            1024,
            5,
            64,
            vec![ComponentSpec {
                shape: vec![5, 8, 8],
                dtype: DType::F32,
            }],
            banks,
        )
        .unwrap();

        let mut mesh = MeshStateStore::new(vec![r0, r1]).unwrap();
        let state = mesh.create().unwrap();

        // Establish a committed logical prefix of 16 rows.
        mesh.provision(&state.demands(16), 1).unwrap();
        let adv = mesh.prepare_advance(state, 16).ok().unwrap();
        let MeshAdvanceResolution::Committed(state) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("prefix must commit");
        };
        let prefix_pos = state.position();
        let prefix_r0 = state.rank(0).unwrap().history_ranges(TOKEN);
        let prefix_r1 = state.rank(1).unwrap().history_ranges(TOKEN);
        let prefix_bank_r0 = state.rank(0).unwrap().bank_index();
        let prefix_bank_r1 = state.rank(1).unwrap().bank_index();

        // Submit an in-flight advance of 8 rows across both ranks.
        mesh.provision(&state.demands(8), 1).unwrap();
        let in_flight = mesh.prepare_advance(state, 8).ok().unwrap();
        let backed_while_in_flight = mesh.backed_slab_bytes();
        // Bindings pin the per-rank history plane buffers and recurrent arenas.
        assert!(!in_flight.bindings(0).history.is_empty());
        assert!(!in_flight.bindings(1).history.is_empty());
        assert!(!in_flight.bindings(0).recurrent.is_empty());
        assert!(!in_flight.bindings(1).recurrent.is_empty());
        assert_eq!(in_flight.bindings(0).destinations[0].len(), 8);
        assert_eq!(in_flight.bindings(1).destinations[0].len(), 8);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 24);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 24);

        // Even if a shrink runs while the submission is in flight (cancelled
        // before completion), slabs holding the pinned tentative rows & banks
        // stay retained until physical completion and abort.
        let _ = mesh.shrink(&NextSteps::default()).unwrap();
        assert_eq!(mesh.backed_slab_bytes(), backed_while_in_flight);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 24);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 24);

        // Physical completion observed -> cancel/abort the in-flight advance.
        let state = mesh.abort(in_flight);

        // Zero partial sequence published; exact logical prefix preserved on both ranks.
        assert_eq!(state.position(), prefix_pos);
        assert_eq!(state.rank(0).unwrap().position(), prefix_pos);
        assert_eq!(state.rank(1).unwrap().position(), prefix_pos);
        assert_eq!(state.rank(0).unwrap().history_ranges(TOKEN), prefix_r0);
        assert_eq!(state.rank(1).unwrap().history_ranges(TOKEN), prefix_r1);
        assert_eq!(state.rank(0).unwrap().bank_index(), prefix_bank_r0);
        assert_eq!(state.rank(1).unwrap().bank_index(), prefix_bank_r1);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 16);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 16);

        // Clean retry from the exact same logical prefix succeeds on both ranks.
        let retry = mesh.prepare_advance(state, 8).ok().unwrap();
        let MeshAdvanceResolution::Committed(state) = mesh.commit_all(retry).ok().unwrap() else {
            panic!("retry after cancellation must commit");
        };
        assert_eq!(state.position(), 24);
        assert_eq!(state.rank(0).unwrap().position(), 24);
        assert_eq!(state.rank(1).unwrap().position(), 24);
        assert_eq!(mesh.rank(0).unwrap().occupied_rows(TOKEN), 24);
        assert_eq!(mesh.rank(1).unwrap().occupied_rows(TOKEN), 24);
        mesh.close(state);
    }

    #[test]
    fn partial_failure_on_rank1_bank_provision_unwinds_rank0_bank_slabs() {
        let dev0 = OwnDevice::cpu();
        let dev1 = OwnDevice::cpu();
        let r0 = make_rank_store(
            &dev0,
            256,
            256,
            3,
            64,
            vec![ComponentSpec {
                shape: vec![3, 16, 16],
                dtype: DType::F32,
            }],
            BankCapacity {
                active: 2,
                in_flight: 4,
                retained: 0,
            },
        )
        .unwrap();
        let r1 = make_rank_store(
            &dev1,
            256,
            256,
            5,
            64,
            vec![ComponentSpec {
                shape: vec![5, 16, 16],
                dtype: DType::F32,
            }],
            BankCapacity {
                active: 1,
                in_flight: 1,
                retained: 0,
            },
        )
        .unwrap();

        let mut mesh = MeshStateStore::new(vec![r0, r1]).unwrap();
        let r0_banks_before = mesh.rank(0).unwrap().available_banks();
        let r0_committed_before = mesh.rank(0).unwrap().committed_bytes();

        let err = mesh
            .provision(&[], 5)
            .expect_err("rank 1 must fail BanksExhausted");
        assert!(matches!(err, Error::BanksExhausted { .. }));
        assert_eq!(mesh.rank(0).unwrap().available_banks(), r0_banks_before);
        assert_eq!(mesh.rank(0).unwrap().committed_bytes(), r0_committed_before);
    }

    /// Astra `mdmrpf`: saturating the NGram window and forking to an interior
    /// legal prefix `prefix_len > 0` must preserve 100% exact recoverable NGram
    /// context matching an independently committed `prefix_len` sequence.
    #[test]
    fn interior_fork_preserves_exact_ngram_context_after_window_saturation() {
        let dev0 = OwnDevice::cpu();
        let dev1 = OwnDevice::cpu();
        let bank_cap = BankCapacity {
            active: 2,
            in_flight: 2,
            retained: 0,
        };
        let r0 = make_rank_store(&dev0, 64, 1024, 1, 16, vec![], bank_cap).unwrap();
        let r1 = make_rank_store(&dev1, 64, 1024, 1, 16, vec![], bank_cap).unwrap();
        let mut mesh = MeshStateStore::new(vec![r0, r1]).unwrap();

        let full_tokens: Vec<i32> = (0..40).map(|i| 100 + i * 7).collect();
        let prefix_len = 8usize;
        let max_context = 4usize;

        // 1. Commit all 40 tokens (far beyond `max_context = 4`), checkpoint,
        //    and fork at interior legal prefix `prefix_len = 8`.
        let seq = mesh.create().unwrap();
        mesh.provision(&seq.demands(full_tokens.len()), 0).unwrap();
        let adv = mesh.prepare_advance(seq, full_tokens.len()).ok().unwrap();
        let MeshAdvanceResolution::Committed(mut seq) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("expected committed");
        };
        seq.record_committed_tokens(&full_tokens);
        assert_eq!(seq.position(), full_tokens.len());

        let ckpt = mesh.checkpoint(&seq);
        assert!(ckpt.can_fork_interior_at(prefix_len));
        let forked = mesh.fork_at(&ckpt, prefix_len).unwrap();
        assert_eq!(forked.position(), prefix_len);

        // 2. Independently commit only the first `prefix_len` tokens.
        let iso = mesh.create().unwrap();
        mesh.provision(&iso.demands(prefix_len), 0).unwrap();
        let iso_adv = mesh
            .prepare_advance(iso, prefix_len)
            .unwrap_or_else(|(_, e)| panic!("prepare_advance(iso) failed: {e}"));
        let MeshAdvanceResolution::Committed(mut iso) = mesh
            .commit_all(iso_adv)
            .unwrap_or_else(|(_, e)| panic!("commit_all(iso) failed: {e}"))
        else {
            panic!("expected committed");
        };
        iso.record_committed_tokens(&full_tokens[..prefix_len]);

        // 3. Verify exact bit-for-bit equality of both the recent NGram context
        //    slice and the resulting `MeshOwnedAdvance::recent_ngram_tokens`.
        assert_eq!(
            forked.recent_ngram_tokens(max_context),
            iso.recent_ngram_tokens(max_context),
            "interior fork after window saturation must preserve exact NGram context"
        );
        assert_eq!(
            forked.recent_ngram_tokens(max_context),
            &[128u64, 135, 142, 149],
            "expected exact trailing 4 tokens of prefix [0..8]"
        );

        // Interior fork shares `seq`'s tail page; relocate before growing
        // (also proving `MeshOwnedTailRelocation` preserves `committed_tokens`).
        mesh.provision(&forked.relocation_demands(), 0).unwrap();
        let forked = MeshOwnedTailRelocation::prepare(forked, TOKEN)
            .ok()
            .unwrap()
            .commit();

        mesh.provision(&forked.demands(1), 0).unwrap();
        let forked_next = mesh
            .prepare_advance(forked, 1)
            .unwrap_or_else(|(_, e)| panic!("prepare_advance(forked) failed: {e}"));
        mesh.provision(&iso.demands(1), 0).unwrap();
        let iso_next = mesh
            .prepare_advance(iso, 1)
            .unwrap_or_else(|(_, e)| panic!("prepare_advance(iso, 1) failed: {e}"));
        assert_eq!(
            forked_next.recent_ngram_tokens(max_context),
            iso_next.recent_ngram_tokens(max_context),
        );
        let forked = mesh.abort(forked_next);
        let iso = mesh.abort(iso_next);
        assert_eq!(
            forked.recent_ngram_tokens(max_context),
            iso.recent_ngram_tokens(max_context),
        );
        mesh.close(forked);
        mesh.close(iso);
        mesh.close(seq);
    }

    #[test]
    fn mesh_sequence_request_id_lifecycle_drop_and_transactional_commit() {
        let dev0 = OwnDevice::cpu();
        let dev1 = OwnDevice::cpu();
        let banks = BankCapacity {
            active: 1,
            in_flight: 1,
            retained: 0,
        };
        let r0 = make_rank_store(&dev0, 64, 64, 4, 32, vec![], banks).unwrap();
        let r1 = make_rank_store(&dev1, 64, 64, 4, 32, vec![], banks).unwrap();
        let mut mesh = MeshStateStore::new(vec![r0, r1]).unwrap();
        let closed = Rc::new(std::cell::RefCell::new(Vec::<u64>::new()));
        let merged = Rc::new(std::cell::RefCell::new(Vec::<(u64, u64)>::new()));
        {
            let closed = Rc::clone(&closed);
            let merged = Rc::clone(&merged);
            mesh.set_request_lifecycle_hooks(
                move |id| closed.borrow_mut().push(id),
                move |from, into| merged.borrow_mut().push((from, into)),
            );
        }

        let seq_a = mesh.create().unwrap();
        let seq_b = mesh.create().unwrap();
        let orig_a_id = seq_a.request_id();
        let orig_b_id = seq_b.request_id();
        assert_ne!(orig_a_id, orig_b_id);

        // Advance + commit preserves request_id without firing close hook.
        mesh.provision(&seq_a.demands(4), 0).unwrap();
        let adv = mesh
            .prepare_advance(seq_a, 4)
            .unwrap_or_else(|(_, e)| panic!("prepare_advance failed: {e}"));
        assert_eq!(adv.request_id(), orig_a_id);
        let MeshAdvanceResolution::Committed(seq_a) = mesh
            .commit_all(adv)
            .unwrap_or_else(|(_, e)| panic!("commit_all failed: {e}"))
        else {
            panic!("expected commit");
        };
        assert_eq!(seq_a.request_id(), orig_a_id);
        assert!(closed.borrow().is_empty());

        // User fork gets a fresh distinct request_id and fires close hook on implicit Drop.
        let cp = seq_a.checkpoint();
        let forked = mesh.fork(&cp);
        let forked_id = forked.request_id();
        assert_ne!(forked_id, orig_a_id);
        assert_ne!(forked_id, orig_b_id);
        drop(cp);
        drop(forked);
        assert_eq!(*closed.borrow(), vec![forked_id]);

        // Bound transaction abort: fires close hook for tx_abort_id, does not merge,
        // and returns seq_a untouched.
        let (tx, tx_abort) = seq_a.begin_transaction();
        let tx_abort_id = tx_abort.request_id();
        assert_ne!(tx_abort_id, orig_a_id);
        let seq_a = tx.abort(tx_abort);
        assert_eq!(seq_a.request_id(), orig_a_id);
        assert_eq!(*closed.borrow(), vec![forked_id, tx_abort_id]);
        assert!(merged.borrow().is_empty());

        // Bound transaction commit: atomically fires on_merge(tx_commit_id, orig_a_id),
        // disarms tx_commit_id (no spurious on_close), and keeps orig_a_id live.
        let (tx, tx_commit) = seq_a.begin_transaction();
        let tx_commit_id = tx_commit.request_id();
        assert_ne!(tx_commit_id, orig_a_id);
        let seq_a = tx.commit(tx_commit);
        assert_eq!(seq_a.request_id(), orig_a_id);
        assert_eq!(*merged.borrow(), vec![(tx_commit_id, orig_a_id)]);
        assert_eq!(
            *closed.borrow(),
            vec![forked_id, tx_abort_id],
            "MeshTransaction::commit must disarm ephemeral tx lease and keep caller lease live"
        );

        // Abort preserves request_id without firing close hook.
        mesh.provision(&seq_a.demands(1), 0).unwrap();
        let adv2 = mesh
            .prepare_advance(seq_a, 1)
            .unwrap_or_else(|(_, e)| panic!("prepare_advance failed: {e}"));
        let seq_a = mesh.abort(adv2);
        assert_eq!(seq_a.request_id(), orig_a_id);
        assert_eq!(*closed.borrow(), vec![forked_id, tx_abort_id]);

        // Explicit close() and implicit drop() both retire the logical request ID.
        seq_b.close();
        drop(seq_a);
        assert_eq!(
            *closed.borrow(),
            vec![forked_id, tx_abort_id, orig_b_id, orig_a_id]
        );
    }
}
