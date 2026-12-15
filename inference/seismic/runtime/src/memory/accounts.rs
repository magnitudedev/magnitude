//! A load's rights to the stores reached by its device.

use super::{DeviceInner, Entry, Store};
use seismic_memory::ledger::*;
use seismic_topology::{ConstraintId, Contract, GrantKind, StoreIdentity};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone)]
pub struct MemoryScope(Ledgers);

impl MemoryScope {
    pub fn process() -> Self {
        Self(super::process_ledgers().clone())
    }

    pub fn isolated() -> Self {
        Self(Ledgers::new())
    }

    pub fn changes(&self) -> &Arc<Changes> {
        self.0.changes()
    }

    pub fn stores(&self, stores: Vec<StoreIdentity>) -> Vec<Arc<dyn Store>> {
        self.0.stores(stores)
    }

    pub fn open(&self, device: &DeviceInner) -> ScopedGroup {
        ScopedGroup::open(device, &self.0)
    }

    #[cfg(feature = "fixtures")]
    pub fn scripted(clock: impl Fn() -> std::time::Instant + Send + Sync + 'static) -> Self {
        Self(Ledgers::scripted(clock))
    }

    #[cfg(feature = "fixtures")]
    pub fn footprinted(footprints: Arc<dyn Footprints>) -> Self {
        Self(Ledgers::footprinted(footprints))
    }

    #[cfg(feature = "fixtures")]
    pub fn fixture_registry(&self) -> &Ledgers {
        &self.0
    }
}

#[derive(Clone)]
pub struct ScopedGroup {
    stores: Arc<StoreGroupLedgers>,
    owner: OwnerId,
    constraints: Arc<BTreeMap<StoreIdentity, BTreeSet<ConstraintId>>>,
}

impl ScopedGroup {
    #[cfg(any(test, feature = "fixtures"))]
    pub fn isolated(scope: &Ledgers, stores: impl IntoIterator<Item = StoreIdentity>) -> Self {
        assert!(!Arc::ptr_eq(scope.changes(), Ledgers::process().changes()));
        Self {
            stores: Arc::new(scope.group(stores)),
            owner: scope.mint_owner(),
            constraints: Arc::default(),
        }
    }

    pub fn open(device: &DeviceInner, scope: &Ledgers) -> Self {
        let own = device.placed_store(Contract::DeviceOnly);
        if own != device.placed_store(Contract::Shared) {
            let path = device.info().paths(Contract::DeviceOnly)[0];
            let grant = device
                .topology()
                .access_path(path)
                .expect("opened placement")
                .grant();
            assert!(
                matches!(
                    grant.map(|g| g.kind),
                    Some(GrantKind::DeviceOpened | GrantKind::DeviceUnopened)
                ),
                "device without a grant for its own memory"
            );
        }
        let mut constraints = BTreeMap::<_, BTreeSet<_>>::new();
        for contract in [Contract::DeviceOnly, Contract::Shared] {
            let ids = crate::execution::constraints_for_contract(
                device.topology(),
                device.info(),
                contract,
            )
            .expect("opened placement has resolved constraints");
            constraints
                .entry(device.placed_store(contract))
                .or_default()
                .extend(ids);
        }
        constraints
            .entry(StoreIdentity::HostRam)
            .or_default()
            .insert(ConstraintId::HostRam);
        Self {
            stores: Arc::new(scope.group(constraints.keys().cloned())),
            owner: scope.mint_owner(),
            constraints: Arc::new(constraints),
        }
    }

    pub fn owner(&self) -> OwnerId {
        self.owner
    }
    pub fn changes(&self) -> &Arc<Changes> {
        self.stores.changes()
    }

    pub fn account(&self, store: &StoreIdentity) -> StoreAccount {
        StoreAccount {
            ledger: self
                .stores
                .ledger(store)
                .expect("store in opened group")
                .clone(),
            constraints: self.constraints.get(store).cloned().unwrap_or_default(),
            owner: self.owner,
        }
    }

    /// Selected layouts already carry their exact per-slice constraints.
    /// A store-wide union here would charge a plain host slice to an aperture
    /// used by a different buffer in the same physical store.
    pub(crate) fn admit_layout(&self, claiming: &Claiming, intent: AdmitIntent) -> AdmitOutcome {
        assert_eq!(intent.caller, self.owner, "foreign admission owner");
        for request in &intent.requirements {
            check_owner(request, self.owner);
        }
        self.stores.admit(claiming, intent)
    }

    #[cfg(feature = "fixtures")]
    pub fn with_fixture_store(&self, store: StoreIdentity) -> Self {
        let (first, _) = self
            .stores
            .ledgers()
            .first_key_value()
            .expect("fixture has a store");
        let mut ids: Vec<_> = self.stores.ledgers().keys().cloned().collect();
        ids.push(store);
        let stores = self.stores.ledger(first).unwrap().group(ids);
        Self {
            stores: Arc::new(stores),
            owner: self.owner,
            constraints: self.constraints.clone(),
        }
    }

    pub fn admit(&self, claiming: &Claiming, mut intent: AdmitIntent) -> AdmitOutcome {
        for request in &mut intent.requirements {
            if let Some(ids) = self.constraints.get(&request.store) {
                request.constraints.extend(ids.iter().cloned());
            }
        }
        self.admit_layout(claiming, intent)
    }
}

fn check_owner(request: &StoreRequirement, owner: OwnerId) {
    assert_eq!(request.tag.owner, owner);
    assert!(
        request
            .pool_draws
            .iter()
            .all(|draw| draw.pool.owner == owner)
    );
}

#[derive(Clone)]
pub struct StoreAccount {
    pub(super) ledger: Ledger,
    owner: OwnerId,
    constraints: BTreeSet<ConstraintId>,
}

/// Planned cache relief stays attached to the account that selected the entries.
pub struct ScopedRelief<'a> {
    account: &'a StoreAccount,
    plan: ReliefPlan,
}

impl ScopedRelief<'_> {
    pub fn execute(self, claiming: &Claiming, boundary: ReliefBoundary) -> Owed {
        ReliefTransaction::execute(&self.account.ledger, claiming, self.plan, boundary)
    }
}

impl StoreAccount {
    pub fn owner(&self) -> OwnerId {
        self.owner
    }
    pub fn changes(&self) -> &Arc<Changes> {
        self.ledger.changes()
    }
    pub fn store_identity(&self) -> &StoreIdentity {
        self.ledger.store_identity()
    }
    pub fn same_store(&self, other: &Self) -> bool {
        self.ledger.same_store(&other.ledger)
    }

    pub fn admit(&self, claiming: &Claiming, intent: AdmitIntent) -> AdmitOutcome {
        self.ledger.admit(claiming, self.scoped(intent))
    }

    pub fn preview(&self, intent: AdmitIntent) -> PreviewOutcome {
        self.ledger.preview(&self.scoped(intent))
    }

    fn scoped(&self, mut intent: AdmitIntent) -> AdmitIntent {
        assert_eq!(intent.caller, self.owner, "foreign admission owner");
        for req in &mut intent.requirements {
            check_owner(req, self.owner);
            req.constraints.extend(self.constraints.iter().cloned());
        }
        intent
    }

    pub fn relief(
        &self,
        need: u64,
        exclude: &BTreeSet<ReclaimClass>,
        exhausted: &BTreeSet<EntryId>,
        boundary: ReliefBoundary,
    ) -> Option<ScopedRelief<'_>> {
        ReliefTransaction::plan(
            &self.ledger,
            self.owner,
            need,
            &[],
            exclude,
            &BTreeSet::new(),
            exhausted,
            boundary,
        )
        .map(|plan| ScopedRelief {
            account: self,
            plan,
        })
    }

    fn pool(&self, pool: PoolId) -> PoolId {
        assert_eq!(pool.owner, self.owner);
        pool
    }

    pub fn register_pool_reclaimer(&self, pool: PoolId, reclaimer: Arc<dyn CacheReclaimer>) {
        self.ledger
            .register_pool_reclaimer(self.pool(pool), reclaimer)
    }
    pub fn pool_releasing(&self, pool: PoolId) -> u64 {
        self.ledger.pool_releasing(self.pool(pool))
    }
    pub fn reconcile_pool_releasing(&self, pool: PoolId) -> u64 {
        self.ledger.reconcile_pool_releasing(self.pool(pool))
    }
    pub fn pool_growth_hold(&self, pool: PoolId, bytes: u64) -> u64 {
        self.ledger.pool_growth_hold(self.pool(pool), bytes)
    }

    pub fn open_pool(
        &self,
        pool: PoolId,
        block: NonZeroU64,
        tag: OwnerTag,
        absent: Option<Claim>,
    ) -> (Arc<dyn Entry>, Arc<dyn Entry>) {
        assert_eq!(tag.owner, self.owner);
        match absent {
            Some(claim) => {
                assert_eq!(claim.tag(), tag);
                assert!(Arc::ptr_eq(claim.changes(), self.changes()));
                self.ledger
                    .open_pool_with_absent(self.pool(pool), block, claim)
            }
            None => self.ledger.open_pool_entries(self.pool(pool), tag, block),
        }
    }

    pub fn grant(
        &self,
        claiming: &Claiming,
        tag: OwnerTag,
        bytes: u64,
        mode: GrantMode,
    ) -> Result<Grant, Short> {
        assert_eq!(tag.owner, self.owner);
        self.ledger.grant(claiming, tag, bytes, mode)
    }

    pub fn cache(
        &self,
        tag: OwnerTag,
        class: ReclaimClass,
        bytes: u64,
        draws: &[PoolDraw],
        budget: AdmitBudget,
        reclaim: Reclaim,
    ) -> Result<Cached, Short> {
        assert_eq!(tag.owner, self.owner);
        assert!(draws.iter().all(|d| d.pool.owner == self.owner));
        self.ledger.cache_with_constraints(
            tag,
            class,
            bytes,
            draws,
            self.constraints.clone(),
            budget,
            Value::NONE,
            reclaim,
        )
    }

    pub fn growing_entry(&self, tag: OwnerTag, behavior: EntryBehavior) -> Arc<dyn Entry> {
        assert_eq!(tag.owner, self.owner);
        self.ledger
            .growing_entry(tag, self.constraints.clone(), behavior)
    }

    pub fn empty_claim(&self, tag: OwnerTag, behavior: EntryBehavior) -> Claim {
        assert_eq!(tag.owner, self.owner);
        self.ledger.insert_committed(tag, 0, &[], behavior)
    }

    pub fn carve<'a>(
        &self,
        claims: impl Iterator<Item = &'a mut Claim>,
        tag: OwnerTag,
        bytes: u64,
        draws: &[PoolDraw],
        behavior: EntryBehavior,
    ) -> Claim {
        assert_eq!(tag.owner, self.owner);
        assert!(draws.iter().all(|d| d.pool.owner == self.owner));
        let mut left = bytes;
        for claim in claims {
            assert_eq!(claim.owner(), self.owner);
            assert_eq!(claim.store(), self.store_identity());
            assert!(Arc::ptr_eq(claim.changes(), self.changes()));
            left -= claim.shrink_unallocated(left);
            if left == 0 {
                break;
            }
        }
        assert_eq!(left, 0, "claim exceeds unallocated coverage");
        self.ledger.insert_committed(tag, bytes, draws, behavior)
    }

    pub fn snapshot(&self) -> StoreSnapshot {
        self.ledger.snapshot()
    }
    pub fn estimate(&self) -> StoreEstimate {
        self.ledger.estimate()
    }
    pub fn room_after(&self, held: &StoreEstimate) -> StoreEstimate {
        self.ledger.room_after(held)
    }
    pub fn check_covers(&self, held: Option<&StoreEstimate>, bytes: u64) -> Result<(), Short> {
        self.ledger.check_covers(held, bytes)
    }
    pub fn standing(&self) -> Option<Standing> {
        self.ledger.standing()
    }
    pub fn others_interval(&self) -> Option<Duration> {
        self.ledger.others_interval()
    }
    pub fn watch_pressure(&self, wake: Arc<dyn Fn() + Send + Sync>) -> Option<PressureWatch> {
        self.ledger.watch_pressure(wake)
    }
    pub fn observe_shortage_persistence(&self, at: Sampled, active: bool) -> Option<Sampled> {
        self.ledger.observe_shortage_persistence(at, active)
    }
    pub fn poll_shortage_reading(
        &self,
    ) -> Option<(
        StoreEstimate,
        Option<u64>,
        Option<seismic_memory::PressureLevel>,
        Option<Sampled>,
    )> {
        self.ledger.poll_shortage_reading()
    }
    pub fn generation(&self) -> u64 {
        self.ledger.generation()
    }
    pub fn holdings_generation(&self) -> u64 {
        self.ledger.holdings_generation()
    }
    pub fn byte_holdings_generation(&self) -> u64 {
        self.ledger.byte_holdings_generation()
    }
    pub fn readings(&self) -> u64 {
        self.ledger.readings()
    }
    pub fn pressure_lost(&self) -> u64 {
        self.ledger.pressure_lost()
    }
    pub fn allocated(&self) -> u64 {
        self.ledger.allocated()
    }
    pub fn wired(&self) -> u64 {
        self.ledger.wired()
    }
    #[cfg(feature = "fixtures")]
    pub fn sampled(&self, at: std::time::Instant) -> Sampled {
        self.ledger.sampled(at)
    }
    #[cfg(feature = "fixtures")]
    pub fn pressure_event(&self) {
        self.ledger.pressure_event()
    }
    #[cfg(feature = "fixtures")]
    pub fn read_after(&self, at: Sampled, reading: Reading, after_idle: bool) -> StoreEstimate {
        self.ledger.read_after(at, reading, after_idle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_group_uses_only_its_opened_store_and_owner() {
        let scope = Ledgers::new();
        let store = StoreIdentity::HostRam;
        let group = ScopedGroup::isolated(&scope, [store.clone()]);
        let same = group.clone().account(&store);
        let other = ScopedGroup::isolated(&Ledgers::new(), [store.clone()]).account(&store);
        assert!(same.same_store(&group.account(&store)));
        assert!(!same.same_store(&other));
        assert!(Arc::ptr_eq(group.changes(), same.changes()));
        assert!(!Arc::ptr_eq(group.changes(), other.changes()));
        assert_eq!(same.owner(), group.owner());
    }

    #[test]
    #[should_panic(expected = "foreign admission owner")]
    fn scoped_group_refuses_foreign_owner_before_claiming() {
        let scope = Ledgers::new();
        let group = ScopedGroup::isolated(&scope, [StoreIdentity::HostRam]);
        let foreign = scope.mint_owner();
        let intent = AdmitIntent::new(foreign, Vec::new());
        let _owner = scope.changes().own();
        group.changes().change(|keeping| {
            group.admit(&keeping.claims(), intent);
        });
    }
}
