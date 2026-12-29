//! Where a store's ledger is found and what a load allocated in it: the
//! scope's ledgers ([`Ledgers`]), a device's view of its stores
//! ([`DeviceLedgers`]), and the Seismic allocations a load holds
//! ([`Held`], [`Recorded`]).

use super::*;
use std::num::NonZeroU64;

/// Where ledgers are found: one store ledger per store identity, shared by
/// every load in the scope. The product uses the process's
/// ([`Self::process`]); a test may use one of its own ([`Self::new`]),
/// sharing nothing with other tests. A store has one ledger in a scope by
/// construction: there is no other way to make one.
pub struct Ledgers {
    pub(super) stores: Mutex<HashMap<seismic::StoreIdentity, Weak<Store>>>,
    pub(super) changes: Arc<Changes>,
    /// Where its stores read the footprints of grants' processes.
    pub(super) footprints: Arc<dyn Footprints>,
}

impl Ledgers {
    fn of(changes: Changes, footprints: Arc<dyn Footprints>) -> Self {
        Self { stores: Mutex::default(), changes: Arc::new(changes), footprints }
    }

    /// A test's scope of its own, no OS behind its stores: a record its
    /// test makes outside a change is a change of its own. Every process's
    /// footprint is unobserved.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn new() -> Self {
        Self::footprinted(Arc::new(Unobserved))
    }

    /// [`Self::new`], its grants' processes' footprints read from
    /// `footprints`: a test's script.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn footprinted(footprints: Arc<dyn Footprints>) -> Self {
        Self::of(Changes { alone: std::sync::atomic::AtomicBool::new(true), ..Changes::default() }, footprints)
    }

    /// A test's scope of its own under the process's rule: a record
    /// outside a change panics.
    #[cfg(test)]
    pub(crate) fn strict() -> Self {
        Self::of(Changes::default(), Arc::new(Unobserved))
    }

    /// The changes of this scope's stores ([`Changes`]).
    pub fn changes(&self) -> &Arc<Changes> {
        &self.changes
    }

    /// The process's scope.
    pub fn process() -> &'static Self {
        static PROCESS: OnceLock<Ledgers> = OnceLock::new();
        PROCESS.get_or_init(|| Ledgers::of(Changes::default(), Arc::new(SystemFootprints)))
    }

    /// The ledger in this scope of each of `stores`, as Seismic charges
    /// it: what a device opens charging, the stores it reaches
    /// ([`seismic::Devices::reached_stores`], [`seismic::Devices::open_in`]).
    /// Through it Seismic charges only its device's own entries
    /// ([`seismic::memory::Store::own`]), which opening allocates before any
    /// reading of the store; every claim is a [`DeviceLedgers`]', which
    /// exists only once its stores are read ([`UnreadLedgers::read`]).
    pub fn stores(&self, stores: Vec<seismic::StoreIdentity>) -> Vec<Arc<dyn seismic::memory::Store>> {
        let shape = Arc::new(LoadShape { stores: Vec::new() });
        stores.into_iter().map(|identity| Arc::new(self.view(identity, shape.clone())) as Arc<dyn seismic::memory::Store>).collect()
    }

    /// `store`'s one ledger in this scope, as a load of `shape` sees it:
    /// a test's, which reads it before it claims in it.
    #[cfg(test)]
    pub(crate) fn ledger(&self, store: seismic::StoreIdentity, shape: Arc<LoadShape>) -> Ledger {
        self.view(store, shape)
    }

    /// `store`'s one ledger in this scope, as a load of `shape` sees it,
    /// read or not: given out only as Seismic's charging view
    /// ([`Self::stores`]) or inside ledgers not yet read
    /// ([`UnreadLedgers`]).
    fn view(&self, store: seismic::StoreIdentity, shape: Arc<LoadShape>) -> Ledger {
        self.view_rank(store, shape, 0)
    }

    /// Like [`Self::view`], tagging the returned view with mesh `rank` so its
    /// records pool uses `PoolClass::Records(rank)` on a shared `HostRam`
    /// store while sharing aggregate accounting, budget, and cross-rank
    /// reclaim with every other rank in `self`.
    fn view_rank(&self, store: seismic::StoreIdentity, shape: Arc<LoadShape>, rank: u32) -> Ledger {
        let mut stores = self.stores.lock().expect("ledger scope lock poisoned");
        let found = stores.get(&store).and_then(Weak::upgrade);
        let store = found.unwrap_or_else(|| {
            let made = Arc::new(Store {
                identity: store.clone(),
                state: Mutex::new(State::default()),
                changes: self.changes.clone(),
                pressure: Arc::default(),
                footprints: self.footprints.clone(),
            });
            stores.insert(store, Arc::downgrade(&made));
            made
        });
        Ledger { store, shape, rank }
    }
}

/// A test scope's footprints: none observed.
#[cfg(any(test, feature = "fixtures"))]
pub(super) struct Unobserved;

#[cfg(any(test, feature = "fixtures"))]
impl Footprints for Unobserved {
    fn footprint(&self, _: seismic::ProcessId, _: &seismic::StoreIdentity) -> seismic::ProcessFootprint {
        seismic::ProcessFootprint::Unobserved
    }
}

/// The ledgers of the stores one opened device reaches before their first
/// reading ([`DeviceLedgers::open`]). A store's grant is read through its
/// opened device, so a device's own memory is charged as it opens, before
/// any reading of its stores ([`Ledgers::stores`]); a judgment needs a
/// reading. These hold no claim and judge nothing: their one use is the
/// first reading ([`Self::read`]), which gives the [`DeviceLedgers`] every
/// claim is made in. So no claim of a load is judged in a store never read.
#[must_use = "a device's ledgers claim only once read"]
pub struct UnreadLedgers(DeviceLedgers);

impl UnreadLedgers {
    /// The changes of the scope these ledgers are in, which the first
    /// sample is taken beside ([`Sample::settled`]).
    pub fn changes(&self) -> &Arc<Changes> {
        self.0.changes()
    }

    /// The ledgers read from `sample`, one instant's ([`DeviceLedgers::read`]),
    /// and the reading: the first a load holds. Returns `Err` when the driver
    /// fails to read the device's own memory grant (for example under transient
    /// memory pressure).
    pub fn try_read(
        self,
        device: &seismic::Device,
        sample: &Sample,
    ) -> Result<(DeviceLedgers, DeviceReading), seismic::ObservationError> {
        let grant = try_device_grant(device.topology(), device.info(), sample)?;
        let mut reading = self.0.read_granted_after(sample, grant, false);
        reading.host_aperture_room = device.host_tier_headroom().map(|room| room.available);
        Ok((self.0, reading))
    }

    /// The ledgers read from `sample`, one instant's ([`DeviceLedgers::read`]),
    /// and the reading: the first a load holds.
    pub fn read(self, device: &seismic::Device, sample: &Sample) -> (DeviceLedgers, DeviceReading) {
        let selector = device.info().selector().to_owned();
        self.try_read(device, sample).unwrap_or_else(|error| {
            panic!("invariant violated: {selector} read no initial grant of its own memory: {error}")
        })
    }

    /// [`Self::read`] where the device's grant is `grant`
    /// ([`DeviceLedgers::read_granted`]): a test's, with no device opened.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn read_granted(self, sample: &Sample, grant: DeviceGrant) -> (DeviceLedgers, DeviceReading) {
        let reading = self.0.read_granted(sample, grant);
        (self.0, reading)
    }

    /// The ledgers read now, each store at `reading`, a test's scripted
    /// figures ([`Ledger::read`]), and the reading.
    #[cfg(test)]
    pub(crate) fn read_scripted(self, reading: Reading) -> (DeviceLedgers, DeviceReading) {
        let at = self.0.device.sampled(std::time::Instant::now());
        let device = self.0.device.read(at, reading);
        let host = (!Arc::ptr_eq(&self.0.device.store, &self.0.host.store)).then(|| self.0.host.read(at, reading));
        (self.0, DeviceReading { device, host, host_aperture_room: None })
    }
}

/// The ledgers of the stores one opened device reaches, built when the
/// device opens and passed down its load: its own memory's (device
/// allocations) and host RAM's (shared and host-tier allocations). On
/// unified memory both are the one store, so both are one ledger.
#[derive(Clone)]
pub struct DeviceLedgers {
    pub(super) device: Ledger,
    pub(super) host: Ledger,
    /// Host RAM ledger when a unified device's primary placement store is a
    /// DXGI-dedicated `DeviceMemory` store (Windows iGPUs), so `reached_stores`
    /// contains both `DeviceMemory` and `HostRam`. Kept so `keeping()`,
    /// `holding()`, and `Held::allocate()` can mint `HostRam` entries for
    /// `device.charges()`.
    pub(super) reached_host: Option<Ledger>,
}

impl DeviceLedgers {
    /// The ledgers `device` reaches in the process's scope, as a load of
    /// `shape` sees them, before their first reading.
    pub fn open(device: &seismic::Device, shape: Arc<LoadShape>) -> UnreadLedgers {
        Self::open_for_rank(device, shape, 0)
    }

    /// The ledgers `device` reaches in the process's scope for mesh `rank`,
    /// sharing the process-wide `HostRam` store and `Changes` coordinator
    /// across all ranks while isolating each rank's `PoolClass::Records(rank)`.
    pub fn open_for_rank(device: &seismic::Device, shape: Arc<LoadShape>, rank: u32) -> UnreadLedgers {
        Self::open_in_rank(Ledgers::process(), device, shape, rank)
    }

    /// The ledgers `device` reaches in `scope`: a test's own, so tests
    /// running together share no store.
    ///
    /// # Panics
    /// Where `device`'s own memory is a store apart from host RAM and its
    /// access path carries no device grant ([`seismic::GrantKind`]).
    pub fn open_in(scope: &Ledgers, device: &seismic::Device, shape: Arc<LoadShape>) -> UnreadLedgers {
        Self::open_in_rank(scope, device, shape, 0)
    }

    /// The ledgers `device` reaches in `scope` for mesh `rank`, sharing
    /// `scope`'s `HostRam` store and `Changes` coordinator across all ranks
    /// while assigning this rank's records pool to `PoolClass::Records(rank)`.
    ///
    /// # Panics
    /// Where `device`'s own memory is a store apart from host RAM and its
    /// access path carries no device grant ([`seismic::GrantKind`]).
    pub fn open_in_rank(scope: &Ledgers, device: &seismic::Device, shape: Arc<LoadShape>, rank: u32) -> UnreadLedgers {
        let view = |contract, shape| scope.view_rank(placed_store(device.topology(), device.info(), contract), shape, rank);
        let device_ledger = view(seismic::Contract::DeviceOnly, shape.clone());
        let host_ledger = view(seismic::Contract::Shared, shape.clone());
        let reached_host = (Arc::ptr_eq(&device_ledger.store, &host_ledger.store)
            && device_ledger.store.identity != seismic::StoreIdentity::HostRam)
            .then(|| scope.view_rank(seismic::StoreIdentity::HostRam, shape, rank));
        let ledgers = Self { device: device_ledger, host: host_ledger, reached_host };
        if !Arc::ptr_eq(&ledgers.device.store, &ledgers.host.store) {
            let path = device
                .info()
                .paths(seismic::Contract::DeviceOnly)
                .first()
                .and_then(|path| device.topology().access_path(*path))
                .expect("an opened device places device storage");
            assert!(
                matches!(
                    path.grant().map(|grant| grant.kind),
                    Some(seismic::GrantKind::DeviceUnopened | seismic::GrantKind::DeviceOpened)
                ),
                "invariant violated: {} has memory of its own without a device grant",
                device.info().selector()
            );
        }
        UnreadLedgers(ledgers)
    }

    /// These ledgers as a load of `shape` sees them: the same stores, read
    /// as these are.
    pub fn shaped(&self, shape: Arc<LoadShape>) -> Self {
        let view = |ledger: &Ledger| Ledger { store: ledger.store.clone(), shape: shape.clone(), rank: ledger.rank };
        Self {
            device: view(&self.device),
            host: view(&self.host),
            reached_host: self.reached_host.as_ref().map(view),
        }
    }

    /// Clone these ledgers with a distinct synthetic host store sharing the
    /// same `Changes` coordinator so unit tests can exercise split-store
    /// discrete-GPU paths (such as host-parking an evicted idle drafter) on
    /// any host without needing physical discrete VRAM.
    #[cfg(test)]
    pub(crate) fn with_split_host_store(&self, total: u64, free: u64) -> (Self, Ledger) {
        let host = Ledger {
            store: Arc::new(Store {
                identity: seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0xD5; 16])),
                state: Mutex::new(State::default()),
                changes: self.device.store.changes.clone(),
                pressure: Arc::default(),
                footprints: self.device.store.footprints.clone(),
            }),
            shape: self.host.shape.clone(),
            rank: self.host.rank,
        };
        let at = std::time::Instant::now();
        host.read(
            host.sampled(at),
            Reading::device(
                total,
                free,
                seismic::Lag { release: std::time::Duration::ZERO, growth: std::time::Duration::ZERO },
            ),
        );
        (
            Self {
                device: self.device.clone(),
                host: host.clone(),
                reached_host: self.reached_host.clone(),
            },
            host,
        )
    }

    /// Whether the stores `device` reaches hold `demand` beside every
    /// committed claim, at `reading`'s OS figures with every holding since
    /// counted: [`Self::claim_at`]'s check, holding nothing.
    fn fits(&self, reading: &DeviceReading, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<(), Short> {
        let (on_device, on_host) = self.placed(device, demand);
        for ((ledger, held), bytes) in self.judged(Some(reading)).into_iter().zip([on_device, on_host]) {
            if bytes > 0 {
                ledger.covers(held, bytes)?;
            }
        }
        Ok(())
    }

    /// Each store's ledger and the reading a decision there is judged at:
    /// `reading`'s, which a load holds, or the latest where none.
    fn judged<'a>(&'a self, reading: Option<&'a DeviceReading>) -> [(&'a Ledger, Option<&'a Estimate>); 2] {
        let host = reading.map(|reading| reading.host.as_ref().unwrap_or(&reading.device));
        [(&self.device, reading.map(|reading| &reading.device)), (&self.host, host)]
    }

    /// Claim `demand`, an allocation of `kind` about to be made, in the
    /// stores `device` reaches ([`Self::placed`]), in `claiming`, a
    /// change's claim phase, each claim admitted by comparing its new bytes
    /// against its store's free room, cache yielding to it, by the store's
    /// latest reading: a domain's claim as it serves. A load claims at the reading it holds ([`Self::claim_at`]).
    /// Seismic charges the allocation's exact bytes to each claim's entry as
    /// it makes it ([`Held::allocate`]), and frees them as it frees it.
    /// Refused, nothing is held.
    ///
    /// # Panics
    /// For a sequence's state, which is claimed by its rows alone, or a
    /// pooled kind, whose granules its pool's entry allocates (the request
    /// slot is claimed by [`Self::claim_request_slot`]).
    pub fn claim(&self, claiming: &Claiming, device: &seismic::Device, kind: CommittedKind, demand: crate::memory::ClaimDemand) -> Result<Held, Short> {
        self.claim_judged(claiming, None, device, kind, demand)
    }

    /// [`Self::claim`] at `reading`, the one a load holds from its start
    /// ([`Self::read`]): its OS figures fixed, every holding since in the
    /// scope's stores counted now, so a load's claims read one reading and
    /// no concurrent reading, resize or pressure event moves what it was
    /// planned against (design §5).
    pub fn claim_at(&self, claiming: &Claiming, reading: &DeviceReading, device: &seismic::Device, kind: CommittedKind, demand: crate::memory::ClaimDemand) -> Result<Held, Short> {
        self.claim_judged(claiming, Some(reading), device, kind, demand)
    }

    /// `claims`, each of `kind` and taken in a store of these ledgers apart
    /// ([`Ledger::claim_units`]), as one holding over every store the
    /// device reaches: a store none of them claims in opened at none as the
    /// holding allocates ([`Held::allocate`]), kept only where an
    /// allocation lands there.
    ///
    /// # Panics
    /// For a claim of another kind, a pooled one, one of a store these do
    /// not reach, or two of one store.
    pub fn holding(&self, kind: CommittedKind, claims: Vec<Claim>) -> Held {
        assert!(!Holding::Committed(kind).pooled(), "invariant violated: a pooled {kind:?} holding allocates through its pool's entry");
        let ledgers = if Arc::ptr_eq(&self.device.store, &self.host.store) { vec![&self.device] } else { vec![&self.device, &self.host] };
        for claim in &claims {
            assert_eq!(claim.kind(), kind, "invariant violated: a {:?} claim in a {kind:?} holding", claim.kind());
            assert!(ledgers.iter().any(|ledger| Arc::ptr_eq(&claim.ledger().store, &ledger.store)), "invariant violated: a holding's claim in a store its device does not reach");
        }
        assert!(
            ledgers.iter().all(|ledger| claims.iter().filter(|claim| Arc::ptr_eq(&claim.ledger().store, &ledger.store)).count() <= 1),
            "invariant violated: a holding of two claims in one store"
        );
        let mut unclaimed: Vec<_> = ledgers
            .into_iter()
            .filter(|ledger| !claims.iter().any(|claim| Arc::ptr_eq(&claim.ledger().store, &ledger.store)))
            .map(|ledger| (ledger.clone(), kind))
            .collect();
        if let Some(extra) = &self.reached_host {
            if !claims.iter().any(|claim| Arc::ptr_eq(&claim.ledger().store, &extra.store)) {
                unclaimed.push((extra.clone(), kind));
            }
        }
        Held { claims, unclaimed, changes: self.device.store.changes.clone() }
    }

    /// The load's request slot ([`CommittedKind::RequestSlot`]) of
    /// `demand`, claimed in the one store the load's state lies in: a
    /// pooled holding, whose granules the state pool's entry allocates, so
    /// never a [`Held`].
    ///
    /// # Panics
    /// Where `demand` places bytes in other than one store.
    pub fn claim_request_slot(&self, claiming: &Claiming, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<Claim, Short> {
        self.claim_request_slot_judged(claiming, None, device, demand)
    }

    /// [`Self::claim_request_slot`] at `reading`, the load's
    /// ([`Self::claim_at`]).
    pub fn claim_request_slot_at(&self, claiming: &Claiming, reading: &DeviceReading, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<Claim, Short> {
        self.claim_request_slot_judged(claiming, Some(reading), device, demand)
    }

    fn claim_request_slot_judged(&self, claiming: &Claiming, reading: Option<&DeviceReading>, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> Result<Claim, Short> {
        let (on_device, on_host) = self.placed(device, demand);
        let mut placed = self.judged(reading).into_iter().zip([on_device, on_host]).filter(|(_, bytes)| *bytes > 0);
        let (Some(((ledger, held), bytes)), None) = (placed.next(), placed.next()) else {
            panic!("invariant violated: a request slot is claimed in other than one store");
        };
        ledger.claim_at(claiming, held, CommittedKind::RequestSlot, bytes)
    }

    fn claim_judged(&self, claiming: &Claiming, reading: Option<&DeviceReading>, device: &seismic::Device, kind: CommittedKind, demand: crate::memory::ClaimDemand) -> Result<Held, Short> {
        assert!(!matches!(kind, CommittedKind::Request(_) | CommittedKind::Grant(_)), "a {kind:?} claim is taken by its own path");
        assert!(!Holding::Committed(kind).pooled(), "invariant violated: a pooled {kind:?} holding is claimed by its own path; its pool's entry allocates its granules");
        let (on_device, on_host) = self.placed(device, demand);
        let unified = Arc::ptr_eq(&self.device.store, &self.host.store);
        let mut claims = Vec::new();
        let mut unclaimed = Vec::new();
        for (index, ((ledger, held), bytes)) in self.judged(reading).into_iter().zip([on_device, on_host]).enumerate() {
            if bytes > 0 {
                claims.push(ledger.claim_at(claiming, held, kind, bytes)?);
            } else if !(unified && index == 1) {
                unclaimed.push((ledger.clone(), kind));
            }
        }
        if let Some(extra) = &self.reached_host {
            unclaimed.push((extra.clone(), kind));
        }
        Ok(Held { claims, unclaimed, changes: self.device.store.changes.clone() })
    }

    /// The bytes `demand` places in the device's own memory's store and in
    /// host RAM's where it is a store apart: each contract's bytes in the
    /// store its storage lies in, a host tier's backing in host RAM, and
    /// the bytes the backend stages through host RAM there too. On unified
    /// memory every byte is the device's.
    pub fn placed(&self, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> (u64, u64) {
        let (mut on_device, mut on_host) = (0u64, 0u64);
        let mut place = |contract, bytes: u64| {
            if bytes == 0 {
                return;
            }
            let into = match Arc::ptr_eq(&self.of_contract(device, contract).store, &self.device.store) {
                true => &mut on_device,
                false => &mut on_host,
            };
            *into = into.checked_add(bytes).expect("a load's demand fits u64");
        };
        place(seismic::Contract::DeviceOnly, demand.device);
        place(seismic::Contract::Upload, demand.upload);
        place(seismic::Contract::Shared, demand.shared.checked_add(demand.host).expect("a load's demand fits u64"));
        if !Arc::ptr_eq(&self.device.store, &self.host.store) {
            on_host = on_host.checked_add(demand.staged).expect("a load's demand fits u64");
        }
        (on_device, on_host)
    }

    /// The bytes `demand` places in the store `tier` lies in
    /// ([`Self::placed`]).
    pub fn placed_in(&self, device: &seismic::Device, demand: crate::memory::ClaimDemand, tier: BankTier) -> u64 {
        let (on_device, on_host) = self.placed(device, demand);
        match Arc::ptr_eq(&self.of(tier).store, &self.device.store) {
            true => on_device,
            false => on_host,
        }
    }

    fn fit_most<E>(
        &self,
        reading: &DeviceReading,
        device: &seismic::Device,
        least: u64,
        most: u64,
        demand: &impl Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<u64, Short>, E> {
        assert!(least <= most, "invariant violated: an admission's least count exceeds its most");
        if self.fits(reading, device, demand(most)?).is_ok() {
            return Ok(Ok(most));
        }
        if let Err(short) = self.fits(reading, device, demand(least)?) {
            return Ok(Err(short));
        }
        // `fitting` fits, `over` does not.
        let (mut fitting, mut over) = (least, most);
        while over - fitting > 1 {
            let middle = fitting + (over - fitting) / 2;
            match self.fits(reading, device, demand(middle)?) {
                Ok(()) => fitting = middle,
                Err(_) => over = middle,
            }
        }
        Ok(Ok(fitting))
    }

    /// The most of `least..=most` whose `demand` fits, by halving at
    /// `reading`, the one the load holds, claimed as `kind` there in
    /// `claiming` ([`Self::claim_at`]), nothing allocated: `demand` never
    /// demands less of a larger count, and an error of it ends the search
    /// as it is.
    /// Short as `least` is where not even it fits.
    pub fn admit_most<E>(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        kind: CommittedKind,
        least: u64,
        most: u64,
        demand: impl Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<(u64, Held), Short>, E> {
        let fitting = match self.fit_most(reading, device, least, most, &demand)? {
            Ok(fitting) => fitting,
            Err(short) => return Ok(Err(short)),
        };
        Ok(self.claim_at(claiming, reading, device, kind, demand(fitting)?).map(|held| (fitting, held)))
    }

    /// Size two independent slot ceilings `(least_a..=most_a)` (e.g. GPU bank
    /// slots) and `(least_b..=most_b)` (e.g. host tier slots down to 0) against
    /// `reading` and claim the fitting pair in one `claim_at`.
    pub fn admit_most_pair<E>(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        kind: CommittedKind,
        (least_a, most_a): (u64, u64),
        (least_b, most_b): (u64, u64),
        demand: impl Fn(u64, u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<(u64, u64, Held), Short>, E> {
        let fitting_a = match self.fit_most(reading, device, least_a, most_a, &|a| demand(a, least_b))? {
            Ok(fitting) => fitting,
            Err(short) => return Ok(Err(short)),
        };
        match self.admit_most(claiming, reading, device, kind, least_b, most_b, |b| demand(fitting_a, b))? {
            Ok((fitting_b, held)) => Ok(Ok((fitting_a, fitting_b, held))),
            Err(short) => Ok(Err(short)),
        }
    }

    /// Read every store `device` reaches from `sample`, one instant's, and
    /// return each store's estimate as the reading leaves it
    /// ([`Ledger::read`]), the value a load prices against: the
    /// driver's own memory brought up to date in it before it was stamped
    /// ([`Sample::try_now`]): host RAM by the
    /// host's figures, on unified memory bounded by the device's working
    /// set under the wired ceiling (Metal's
    /// `recommendedMaxWorkingSetSize`, its grant); the device's own memory,
    /// where it is a store of its own, by what its grant leaves of the
    /// store's capacity, read in step with what the ledger counts.
    ///
    /// When the driver transiently fails to report the device's own memory
    /// grant (for example `cuMemGetInfo` returning `CUDA_ERROR_OUT_OF_MEMORY`
    /// under WDDM/commit pressure, Issue #714), this keeps the previous
    /// device estimate (which already accounts for every in-process change
    /// since) while still refreshing the separate host ledger from
    /// `sample.host()`. Call [`Self::try_read_after`] when the caller needs to
    /// distinguish a degraded reading (for example to defer device growth and
    /// schedule a prompt re-read).
    ///
    /// # Panics
    /// Where a device whose memory is its own reports no grant source at all
    /// (a topology/backend construction invariant violation).
    pub fn read(&self, device: &seismic::Device, sample: &Sample) -> DeviceReading {
        self.read_after(device, sample, false)
    }

    /// [`Self::read`], `after_idle` marking the first unpressured reading
    /// after an unmonitored idle sleep.
    pub fn read_after(&self, device: &seismic::Device, sample: &Sample, after_idle: bool) -> DeviceReading {
        self.try_read_after(device, sample, after_idle).reading
    }

    /// Like [`Self::read_after`], returning [`DeviceReadOutcome`] so callers
    /// can observe whether the driver transiently failed to read the device's
    /// own memory grant (`ObservationError`). On failure, the separate host
    /// ledger (if any) is still refreshed from `sample.host()` so host memory
    /// pressure is observed immediately, while the device store retains its
    /// truthful prior estimate instead of panicking or fabricating free VRAM.
    pub fn try_read_after(
        &self,
        device: &seismic::Device,
        sample: &Sample,
        after_idle: bool,
    ) -> DeviceReadOutcome {
        let host_aperture_room = device.host_tier_headroom().map(|room| room.available);
        self.try_read_resolved_after(
            device.topology(),
            device.info(),
            sample,
            host_aperture_room,
            after_idle,
        )
    }

    pub(crate) fn try_read_resolved_after(
        &self,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
        sample: &Sample,
        host_aperture_room: Option<u64>,
        after_idle: bool,
    ) -> DeviceReadOutcome {
        match try_device_grant(topology, executor, sample) {
            Ok(grant) => {
                let mut reading = self.read_granted_after(sample, grant, after_idle);
                reading.host_aperture_room = host_aperture_room;
                DeviceReadOutcome { reading, device_error: None }
            }
            Err(error) => {
                tracing::warn!(
                    device = %executor.selector(),
                    error = %error,
                    "device memory grant observation failed transiently; keeping previous device estimate"
                );
                let at = sample.at();
                let host = (!Arc::ptr_eq(&self.device.store, &self.host.store))
                    .then(|| self.host.read_after(at, Reading::host(sample.host()), after_idle));
                let reading = DeviceReading {
                    device: self.device.estimate(),
                    host,
                    host_aperture_room,
                };
                DeviceReadOutcome { reading, device_error: Some(error) }
            }
        }
    }

    /// [`Self::read`] of `sample` where the device's grant is `grant`: each
    /// store's reading folded into its ledger. A first reading is
    /// [`UnreadLedgers::read_granted`]'s.
    ///
    /// # Panics
    /// Where `grant` is of the other kind of store than these ledgers keep:
    /// unified grants for one store, a store's own for two.
    pub(crate) fn read_granted(&self, sample: &Sample, grant: DeviceGrant) -> DeviceReading {
        self.read_granted_after(sample, grant, false)
    }

    pub(crate) fn read_granted_after(&self, sample: &Sample, grant: DeviceGrant, after_idle: bool) -> DeviceReading {
        let at = sample.at();
        match (Arc::ptr_eq(&self.device.store, &self.host.store), grant) {
            (true, DeviceGrant::Host) => {
                DeviceReading {
                    device: self.host.read_after(at, Reading::host(sample.host()), after_idle),
                    host: None,
                    host_aperture_room: None,
                }
            }
            (true, DeviceGrant::Wired { working_set, left }) => {
                DeviceReading {
                    device: self.host.read_after(at, Reading::unified_with_left(sample.host(), working_set, left), after_idle),
                    host: None,
                    host_aperture_room: None,
                }
            }
            (true, DeviceGrant::HostLimit { limit, dedicated }) => {
                DeviceReading {
                    device: self.host.read_after(at, Reading::host_limit(sample.host(), limit).with_dedicated(dedicated), after_idle),
                    host: None,
                    host_aperture_room: None,
                }
            }
            (true, DeviceGrant::HostBudget { capacity, left, dedicated, dedicated_left, max_block_left }) => {
                DeviceReading {
                    device: self.host.read_after(
                        at,
                        Reading::host_budget(sample.host(), capacity, left)
                            .with_dedicated_free(dedicated, dedicated_left)
                            .with_max_block_left(max_block_left),
                        after_idle,
                    ),
                    host: None,
                    host_aperture_room: None,
                }
            }
            (false, DeviceGrant::Own { capacity, free, cache_reserve, reserve_policy }) => {
                let host = self.host.read_after(at, Reading::host(sample.host()), after_idle);
                let lag = own_lag(&self.device.store.identity, sample.host());
                let user_limit = match &self.device.store.identity {
                    seismic::StoreIdentity::DeviceMemory(phys) => sample
                        .status()
                        .sample
                        .memory_limits
                        .devices
                        .get(phys)
                        .copied()
                        .filter(|l| !l.is_empty())
                        .unwrap_or(sample.status().sample.memory_limits.vram),
                    _ => seismic::StoreMemoryLimit::default(),
                };
                let reading = Reading::device_with_limits(capacity, free, lag, user_limit)
                    .with_cache_reserve(cache_reserve)
                    .with_reserve_policy(reserve_policy);
                let device = self.device.read_after(at, reading, after_idle);
                DeviceReading { device, host: Some(host), host_aperture_room: None }
            }
            #[cfg(test)]
            (false, DeviceGrant::Host)
                if self.host.store.identity
                    == seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0xD5; 16])) =>
            {
                let device = self.device.read_after(at, Reading::host(sample.host()), after_idle);
                let host = self.host.estimate();
                DeviceReading { device, host: Some(host), host_aperture_room: None }
            }
            (unified, grant) => {
                let stores = if unified { "one store" } else { "two stores" };
                panic!("invariant violated: a device grant {grant:?} read into ledgers of {stores}")
            }
        }
    }

    /// The ledgers of host RAM's store in `scope`, as a unified device
    /// reaches it (both views one ledger), for a load of `shape`: a test's,
    /// read from a recorded sample ([`Sample::scripted`],
    /// [`UnreadLedgers::read_granted`]) with no device opened.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn unified_in(scope: &Ledgers, shape: Arc<LoadShape>) -> UnreadLedgers {
        let host = scope.view(seismic::StoreIdentity::HostRam, shape);
        UnreadLedgers(Self { device: host.clone(), host, reached_host: None })
    }

    /// The ledgers of a discrete device's own memory and host RAM in `scope`,
    /// for a load of `shape`: a test's, read with [`DeviceGrant::Own`] without
    /// opening a hardware device.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn discrete_in(scope: &Ledgers, shape: Arc<LoadShape>) -> UnreadLedgers {
        Self::discrete_in_rank(scope, shape, 0)
    }

    /// Like [`Self::discrete_in`], opening a distinct discrete device store
    /// per `rank` while sharing `scope`'s single `HostRam` store and `Changes`
    /// coordinator across ranks.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn discrete_in_rank(scope: &Ledgers, shape: Arc<LoadShape>, rank: u32) -> UnreadLedgers {
        let mut uuid = [0u8; 16];
        uuid[0..4].copy_from_slice(&rank.to_le_bytes());
        let device = scope.view_rank(
            seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid(uuid)),
            shape.clone(),
            rank,
        );
        let host = scope.view_rank(seismic::StoreIdentity::HostRam, shape, rank);
        UnreadLedgers(Self { device, host, reached_host: None })
    }

    /// The changes of the scope these ledgers are in, which a sample paired
    /// with them is taken beside ([`Sample::try_now`]).
    pub fn changes(&self) -> &Arc<Changes> {
        &self.device.store.changes
    }

    /// The device's own memory's ledger: host RAM's on unified memory.
    pub fn device(&self) -> &Ledger {
        &self.device
    }

    /// Host RAM's ledger.
    pub fn host(&self) -> &Ledger {
        &self.host
    }

    /// Whether the device's own memory and host RAM are distinct stores
    /// (discrete GPU rather than unified memory).
    pub fn has_separate_host(&self) -> bool {
        !Arc::ptr_eq(&self.device.store, &self.host.store)
    }

    /// The granule pool of `class` of the store `device` places `contract`
    /// in, opened at `granule`: its blocks whole granules the backend's
    /// allocations waste least on ([`seismic::block_bytes`],
    /// [`seismic::Device::native_allocations`]), each charged once to that
    /// pool's entry, what the backend allocates for it
    /// ([`seismic::BlockSize::held`], [`Ledger::pool_block`]), and its absent
    /// granule claimed first as [`CommittedKind::Absent`]. A load opens each
    /// store's pool of a class once.
    pub fn open_pool(&self, device: &seismic::Device, contract: seismic::Contract, class: PoolClass, granule: u64) -> Result<seismic::Pool, String> {
        self.open_pool_at(None, device, contract, class, granule).map_err(|error| error.to_string())
    }

    /// Like [`Self::open_pool`], claiming the pool's absent granule at
    /// `reading` (the load's reading when provided, else the store's latest)
    /// and returning [`OpenPoolError::Short`] if the store lacks room for it.
    pub fn open_pool_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granule: u64,
    ) -> Result<seismic::Pool, OpenPoolError> {
        let mut pools = self.open_pools_at(reading, device, contract, class, &[granule], device.native_allocations())?;
        Ok(pools.pop().expect("one granule opens one pool"))
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_pool_with_allocations(
        &self,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granule: u64,
        allocations: seismic::NativeAllocations,
    ) -> Result<seismic::Pool, String> {
        let mut pools = self
            .open_pools_at(None, device, contract, class, &[granule], allocations)
            .map_err(|error| error.to_string())?;
        Ok(pools.pop().expect("one granule opens one pool"))
    }

    /// Open the load's state granule pool(s): `history_pool` under
    /// [`PoolClass::HistoryState`] at `history_granule` for KV history slabs
    /// and, when the model has a dedicated recurrent pool
    /// (`recurrent_granule.is_some()`), `recurrent_pool` under
    /// [`PoolClass::RecurrentState`] at `recurrent_granule` for recurrent-state
    /// bank slabs. Each pool owns its own `PoolClass` ledger entry,
    /// `CommittedKind::Absent` granule, spare accounting, and reclaimer.
    pub fn open_state_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        history_granule: u64,
        recurrent_granule: Option<u64>,
    ) -> Result<(seismic::Pool, Option<seismic::Pool>), OpenPoolError> {
        let allocations = device.native_allocations();
        let mut history_pools = self.open_pools_at(
            reading,
            device,
            contract,
            PoolClass::HistoryState,
            &[history_granule],
            allocations,
        )?;
        let history = history_pools.pop().expect("history pool");
        let recurrent = match recurrent_granule {
            Some(granule) => {
                let mut recurrent_pools = self.open_pools_at(
                    reading,
                    device,
                    contract,
                    PoolClass::RecurrentState,
                    &[granule],
                    allocations,
                )?;
                Some(recurrent_pools.pop().expect("recurrent pool"))
            }
            None => None,
        };
        Ok((history, recurrent))
    }

    /// Open the load's expert-bank records granule pool(s) under
    /// [`PoolClass::Records`]: one pool per distinct group granule in
    /// `granules` (1 for uniform models), sized with `device.native_allocations()`
    /// (matching both VRAM allocation granularity and Linux 2 MiB large-page
    /// host registration granularity so linked host tiers pack multiple
    /// records per `cuMemHostRegister` block). All pools share the one
    /// `PoolClass::Records` ledger entry and composite reclaimer, while each
    /// claims its own `CommittedKind::Absent(PoolClass::Records)` granule.
    pub fn open_records_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        granules: &[u64],
    ) -> Result<Vec<seismic::Pool>, OpenPoolError> {
        let class = self.of_contract(device, contract).records_class();
        self.open_pools_at(reading, device, contract, class, granules, device.native_allocations())
    }

    /// Open one or more granule pools of `class` in the store `device` places
    /// `contract` in, one per granule in `granules`, sized with `allocations`:
    /// all pools share one `PoolClass` ledger entry and one composite
    /// [`PoolReclaimer`], while each claims its own
    /// `CommittedKind::Absent(class)` granule.
    fn open_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granules: &[u64],
        allocations: seismic::NativeAllocations,
    ) -> Result<Vec<seismic::Pool>, OpenPoolError> {
        assert!(!granules.is_empty(), "invariant violated: open_pools_at called with no granules");
        let blocks = granules
            .iter()
            .map(|&granule| {
                seismic::block_bytes(seismic::BlockSizing { granule, allocations })
                    .map_err(|error| OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool blocks: {error:?}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ledger = self.of_contract(device, contract);
        let held = self
            .judged(reading)
            .into_iter()
            .find_map(|(candidate, estimate)| Arc::ptr_eq(&candidate.store, &ledger.store).then_some(estimate))
            .flatten();
        let mut absents = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let absent = self
                .changes()
                .change(|keeping| ledger.claim_at(&keeping.claims(), held, CommittedKind::Absent(class), block.absent))
                .map_err(|short| OpenPoolError::Short {
                    purpose: format!("the {contract:?} store's {class:?} pool"),
                    short,
                })?;
            absents.push(absent);
        }
        let largest_block = blocks.iter().map(|block| block.held).max().expect("non-empty blocks");
        let mut absents_iter = absents.into_iter();
        let first_absent = absents_iter.next().expect("non-empty absents");
        let first_entries = ledger.pool_block_with_absent(
            class,
            NonZeroU64::new(largest_block).expect("a block holds a granule"),
            first_absent,
        );
        let shared_blocks = first_entries.blocks.clone();
        let mut pools = Vec::with_capacity(granules.len());
        let first_pool = seismic::Pool::open(&first_entries.charges(device, contract), contract, granules[0], blocks[0].bytes)
            .map_err(|error| OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool: {error}")))?;
        pools.push(first_pool);
        for ((&granule, block), absent) in granules[1..].iter().zip(&blocks[1..]).zip(absents_iter) {
            let entries = PoolEntries { blocks: shared_blocks.clone(), absent: absent.entry() };
            let pool = seismic::Pool::open(&entries.charges(device, contract), contract, granule, block.bytes)
                .map_err(|error| OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool: {error}")))?;
            pools.push(pool);
        }
        let mut order: Vec<usize> = (0..pools.len()).collect();
        order.sort_by(|&a, &b| blocks[b].held.cmp(&blocks[a].held).then_with(|| b.cmp(&a)));
        let reclaim_pools = order.into_iter().map(|i| pools[i].downgrade()).collect();
        ledger.register_pool_reclaimer(class, Arc::new(PoolReclaimer(reclaim_pools)));
        Ok(pools)
    }

    /// The ledger of the store `device` places `contract`'s fixed storage
    /// in: one of these, by construction of the device's ledgers.
    pub fn of_contract(&self, device: &seismic::Device, contract: seismic::Contract) -> &Ledger {
        let store = placed_store(device.topology(), device.info(), contract);
        self.keeping(&store)
            .unwrap_or_else(|| panic!("invariant violated: {contract:?} storage lies in a store the device's ledgers do not keep"))
    }

    /// The ledger of `store`, where these keep one.
    pub fn keeping(&self, store: &seismic::StoreIdentity) -> Option<&Ledger> {
        [Some(&self.device), Some(&self.host), self.reached_host.as_ref()]
            .into_iter()
            .flatten()
            .find(|ledger| ledger.store.identity == *store)
    }

    /// Pre-claimed [`CommittedKind::Measurement`] room for an in-process
    /// measurement on `device` (a tiered load's transfer-queue line, or a
    /// harness ceiling walk beside a loaded domain): claims `demand` via
    /// [`Self::claim`] (synchronously reclaiming backed cache such as bank
    /// slots outside both ledger and backend locks before admitting), and
    /// pairs those claims with the [`seismic::Charges`] that allocate through
    /// them. Any store `demand` places 0 bytes in opens at none. Dropping the
    /// returned [`MeasurementCharges`] releases the peak reservation whole.
    ///
    /// # Panics
    /// Where `device` reaches a store these do not keep: only another
    /// device's would.
    pub fn claim_measurement(
        &self,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
    ) -> Result<MeasurementCharges, Short> {
        let held = self.changes().back(|claiming| self.claim(&claiming, device, CommittedKind::Measurement, demand))?;
        let charges = device.charges(|store| {
            if let Some(claim) = held.claims.iter().find(|claim| claim.ledger().store.identity == *store) {
                claim.entry()
            } else {
                let ledger = self
                    .keeping(store)
                    .unwrap_or_else(|| panic!("invariant violated: a measurement job's device reaches {store:?}, a store its ledgers do not keep"));
                Arc::new(ledger.growing(CommittedKind::Measurement))
            }
        });
        Ok(MeasurementCharges { charges, _held: held })
    }

    /// Open a growing committed entry of `kind` in each store `device` reaches
    /// and wrap them in [`seismic::Charges`]. Allocations made through the
    /// returned charges are tracked on the store's ledger (including `--vram-max`
    /// enforcement) and released automatically as allocations drop.
    ///
    /// # Panics
    /// Where `device` reaches a store these ledgers do not keep.
    pub fn growing_charges(
        &self,
        device: &seismic::Device,
        kind: CommittedKind,
    ) -> seismic::Charges {
        device.charges(|store| {
            let ledger = self.keeping(store).unwrap_or_else(|| {
                panic!(
                    "invariant violated: device reaches {store:?}, a store its ledgers do not keep"
                )
            });
            Arc::new(ledger.growing(kind))
        })
    }

    /// Mint temporary non-yielding [`seismic::Charges`] for bounded transient
    /// allocations (such as idle-boundary rehome wave-copy scratch or
    /// `<= 16 MiB` disk import upload buffers) whose backing tensors drop
    /// before `f` returns. Draws strictly from genuinely unclaimed room
    /// ([`Ledger::growing_unclaimed`]) so background rehome never silently
    /// yields live cache (`Bank`, `Prefix`, `Drafter`, etc.).
    pub fn with_transient_charges<T>(
        &self,
        device: &seismic::Device,
        kind: CommittedKind,
        f: impl FnOnce(&seismic::Charges) -> T,
    ) -> T {
        let mut holders = Vec::new();
        let charges = device.charges(|store| {
            let ledger = self
                .keeping(store)
                .unwrap_or_else(|| panic!("invariant violated: device reaches {store:?}, a store its ledgers do not keep"));
            let holder = ledger.growing_unclaimed(kind);
            let entry = holder.entry();
            holders.push(holder);
            entry
        });
        let result = f(&charges);
        drop(charges);
        drop(holders);
        result
    }

    /// The ledger of the store `tier` lies in.
    pub fn of(&self, tier: BankTier) -> &Ledger {
        match tier {
            BankTier::Bank => &self.device,
            BankTier::Host => &self.host,
        }
    }

    /// The claim `load`'s host tier backs its load-time slots in, split from
    /// the load's `weights` ([`Held::split_backing`]): exactly where `load`
    /// holds host slots, as its bank opens with them (`BankCache::opened`),
    /// of the tier's bytes above its floor
    /// ([`crate::planning::ModelLoadPlan::host_tier_bytes`]). Those may be
    /// none: a tier is charged at least its landing reserve, in whole
    /// granules, so its first slots may cost nothing more.
    pub fn host_backing(&self, weights: &mut Held, load: &crate::planning::ModelLoadPlan) -> Result<Option<Claim>, String> {
        if load.expert_bank().is_none_or(|bank| bank.host_slots == 0) {
            return Ok(None);
        }
        Ok(Some(weights.split_backing(&self.host, load.host_tier_bytes()?)))
    }

    /// Split the load-time pooled records of `load`'s expert bank and banked
    /// stored tables out of `weights` as [`CommittedKind::Backing`] claims
    /// before `weights` allocates its non-pooled tensors: the pool's entry
    /// allocates their granules (`Holding::Pool`), so non-pooled buffer
    /// rounding and temporary import workspaces never consume the bank's
    /// unallocated record reserve before `ServedBank::new` carves it.
    pub fn split_records(&self, weights: &mut Held, load: &crate::planning::ModelLoadPlan) -> Result<(), String> {
        let Some(bank) = load.expert_bank() else {
            return Ok(());
        };
        let initial_slots = if bank.whole() { bank.slots } else { bank.floor() };
        let on_bank = bank
            .resident_charge(initial_slots)?
            .checked_add(bank.tables_charge()?)
            .ok_or_else(|| "bank record charge overflows".to_owned())?;
        if on_bank > 0 {
            let backing = weights.split_backing(self.of(BankTier::Bank), on_bank);
            weights.claims.push(backing);
        }
        let on_host = bank.host_charge(0)?;
        if on_host > 0 {
            let backing = weights.split_backing(self.of(BankTier::Host), on_host);
            weights.claims.push(backing);
        }
        Ok(())
    }

    /// Split the pooled records of `load`'s expert bank above its floor out of
    /// `growth` as a [`CommittedKind::Backing`] claim so `ServedBank::new`
    /// carves them cleanly from `Recorded`.
    pub fn split_bank_growth_records(&self, growth: &mut Held, load: &crate::planning::ModelLoadPlan) -> Result<(), String> {
        let Some(bank) = load.expert_bank() else {
            return Ok(());
        };
        let initial_slots = if bank.whole() { bank.slots } else { bank.floor() };
        let above = bank
            .resident_charge(initial_slots)?
            .checked_sub(bank.resident_charge(bank.floor())?)
            .ok_or_else(|| "bank growth record charge underflows floor".to_owned())?;
        if above > 0 {
            let backing = growth.split_backing(self.of(BankTier::Bank), above);
            growth.claims.push(backing);
        }
        Ok(())
    }
}

/// Synchronous reclaimer for a granule pool's spare/releasing blocks, held
/// weakly so it never extends the pool's lifetime.
struct PoolReclaimer(Vec<seismic::WeakPool>);

impl CacheReclaimer for PoolReclaimer {
    fn reclaim(&self, need: u64, boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
        if boundary == ReliefBoundary::InFlight {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let mut freed_total = 0u64;
        let mut any_releasing = false;
        for weak in &self.0 {
            let remaining = need.saturating_sub(freed_total);
            if remaining == 0 {
                break;
            }
            let Some(pool) = weak.upgrade() else {
                continue;
            };
            let freed = pool
                .return_freed_sync(remaining)
                .map_err(|error| ReclaimError::Invariant(error.to_string()))?;
            freed_total = freed_total.saturating_add(freed);
            any_releasing |= pool.releasing();
        }
        if freed_total > 0 {
            Ok(ReclaimOutcome::Reclaimed(freed_total))
        } else if any_releasing {
            Ok(ReclaimOutcome::Pending)
        } else {
            Ok(ReclaimOutcome::AtFloor)
        }
    }
}

/// Why opening a store's granule pool failed ([`DeviceLedgers::open_pool_at`]).
#[derive(Debug)]
pub enum OpenPoolError {
    /// The pool's store had no room for its absent granule.
    Short { purpose: String, short: Short },
    /// Sizing or backend error while opening the pool.
    Internal(String),
}

impl std::fmt::Display for OpenPoolError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Short { purpose, short } => {
                let available = short.required.saturating_sub(short.over);
                write!(formatter, "{purpose}: allocation requires {} bytes; {available} bytes available", short.required)
            }
            Self::Internal(reason) => formatter.write_str(reason),
        }
    }
}

/// A store's granule pool's two entries of its ledger ([`Ledger::pool_block`]):
/// its blocks', whose granules its slabs claim and release, and its absent
/// granule's, which no claim takes.
pub struct PoolEntries {
    pub blocks: Arc<dyn seismic::memory::Entry>,
    pub absent: Arc<dyn seismic::memory::Entry>,
}

impl PoolEntries {
    /// The charges a pool of the store `device` places `contract` in is
    /// made through: its blocks to the blocks' entry, its absent granule
    /// to the absent granule's ([`seismic::PoolCharges::apart`]), each
    /// minted for that store alone ([`seismic::Device::charges_in`]).
    ///
    /// # Panics
    /// Where `contract`'s storage lies in another store than these
    /// entries'.
    pub fn charges(self, device: &seismic::Device, contract: seismic::Contract) -> seismic::PoolCharges {
        seismic::PoolCharges::apart(&device.charges_in(contract, self.blocks), &device.charges_in(contract, self.absent))
    }
}

/// What a device's own memory's store grants at a sample, beside host
/// RAM's figures ([`DeviceLedgers::read`]).
#[derive(Clone, Copy, Debug)]
pub enum DeviceGrant {
    /// Host RAM with no separate device ceiling (CPU).
    Host,
    /// macOS unified Metal: host RAM bounded by the kernel wired ceiling,
    /// where the host has one, and `recommendedMaxWorkingSetSize`, optionally
    /// paired with live unallocated working-set headroom (`left`) from
    /// `MTLDevice.currentAllocatedSize` ([`Reading::unified_with_left`]).
    Wired { working_set: u64, left: Option<u64> },
    /// Unified host RAM bounded by a static device ceiling (unified CUDA's
    /// total or usable memory on Linux or Windows), plus any OS-unmanaged
    /// DXGI-dedicated carve-out bytes spanned by the placement.
    HostLimit { limit: u64, dedicated: u64 },
    /// Unified host RAM bounded by a Vulkan heap budget (`left` left of
    /// `capacity` beyond current heap usage), plus any OS-unmanaged
    /// DXGI-dedicated carve-out bytes (`dedicated`) spanned by the placement
    /// and their live unused portion (`dedicated_left`).
    HostBudget { capacity: u64, left: u64, dedicated: u64, dedicated_left: u64, max_block_left: Option<u64> },
    /// A store of the device's own: `free` of its `capacity` that its grant
    /// leaves, read in step with what the ledger counts, plus an elastic-cache
    /// reserve kept free for external contexts (e.g. CUDA primary context
    /// creation) without reducing `budget()` or resident admission.
    Own {
        capacity: u64,
        free: u64,
        cache_reserve: u64,
        reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy,
    },
}

/// Each store's estimate as one reading of a device's stores left it
/// ([`DeviceLedgers::read`]): a value its holder keeps, so pricing it needs
/// no later state of the ledgers.
#[derive(Clone, Debug)]
pub struct DeviceReading {
    /// The device's own memory's store: host RAM's on unified memory.
    pub(super) device: Estimate,
    /// Host RAM's, where it is a store apart from the device's.
    pub(super) host: Option<Estimate>,
    /// Live driver-reported discrete host-tier aperture headroom from
    /// `Device::host_tier_headroom()` (e.g. Windows WDDM `NON_LOCAL` budget
    /// minus reserve and usage, or Vulkan non-device-local heap room), when
    /// observed on an opened discrete device.
    pub(super) host_aperture_room: Option<u64>,
}

/// The outcome of reading a device's stores from a [`Sample`]
/// ([`DeviceLedgers::try_read_after`]).
#[derive(Clone, Debug)]
pub struct DeviceReadOutcome {
    /// The resulting device and host estimates. When [`Self::device_error`] is
    /// `Some`, `reading.device` preserves the last known device estimate while
    /// `reading.host` (on discrete devices) is still freshly updated.
    pub reading: DeviceReading,
    /// Present when the driver transiently failed to read the device's own
    /// memory grant (`ObservationError`).
    pub device_error: Option<seismic::ObservationError>,
}

impl DeviceReading {
    /// A reading of the two stores' estimates, as a test or fixture sets
    /// them from scripted readings.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn of(device: Estimate, host: Option<Estimate>) -> Self {
        Self { device, host, host_aperture_room: None }
    }

    /// Live discrete host-tier aperture headroom observed at this reading, if any.
    pub fn host_aperture_room(&self) -> Option<u64> {
        self.host_aperture_room
    }

    /// Attach a synthetic live discrete host-tier aperture room for unit tests.
    #[cfg(test)]
    pub fn with_host_aperture_room(mut self, room: u64) -> Self {
        self.host_aperture_room = Some(room);
        self
    }

    /// The estimates a load prices at this reading once `ledgers` hold
    /// what they hold now ([`Ledger::room_after`] in each store): the
    /// reading's OS figures fixed, and every holding since it, the load's
    /// own claims and other loads' alike, counted. With nothing held
    /// since, each [`Estimate::room`] is the reading's own: the room the
    /// load's plan settles into (`PlanningRoom`), its search and its claims
    /// read, the one authority on room (design §5). Reads no OS figure.
    pub fn room_after(&self, ledgers: &DeviceLedgers) -> LoadEstimate {
        let device = ledgers.device.room_after(&self.device);
        let host = self.host.as_ref().map(|host| ledgers.host.room_after(host));
        LoadEstimate { device, host }
    }
}

impl LoadEstimate {
    /// The estimate of the store `tier` lies in: the device's own memory's
    /// for the bank, host RAM's for a host tier (the device's on unified
    /// memory, where they are one store).
    pub fn of(&self, tier: BankTier) -> &Estimate {
        match tier {
            BankTier::Bank => &self.device,
            BankTier::Host => self.host.as_ref().unwrap_or(&self.device),
        }
    }
}

/// The estimates a load's room is read from, one per store its device
/// reaches ([`DeviceReading::room_after`]).
#[derive(Clone, Debug)]
pub struct LoadEstimate {
    /// The device's own memory's store, where its state and bank lie: host
    /// RAM's on unified memory.
    pub device: Estimate,
    /// Host RAM's, where it is a store apart from the device's (a discrete
    /// device: its host tier, staging and shared storage); none on unified
    /// memory, where the two are one store and `device` is it.
    pub host: Option<Estimate>,
}

/// Pre-claimed [`CommittedKind::Measurement`] room paired with the
/// [`seismic::Charges`] that allocate through its claims
/// ([`DeviceLedgers::claim_measurement`]). Field order drops `charges` before
/// `_held` releases the peak reservation back to the ledger.
#[must_use]
pub struct MeasurementCharges {
    charges: seismic::Charges,
    _held: Held,
}

impl MeasurementCharges {
    /// Charges allocating through the pre-claimed measurement room.
    pub fn charges(&self) -> &seismic::Charges {
        &self.charges
    }
}

/// The committed claims of one allocation across the stores a device
/// reaches ([`DeviceLedgers::claim`]): every store once, either claimed in
/// (`claims`) or not yet (`unclaimed`), and never of a pooled kind, whose
/// granules its pool's entry allocates. Kept for the life of the
/// allocation; dropped, its bytes are free.
#[must_use]
pub struct Held {
    claims: Vec<Claim>,
    /// Stores the device reaches where this claim initially placed 0 bytes:
    /// opened on demand inside [`Self::allocate`] if an allocation lands there
    /// (such as a discrete GPU's `Contract::Shared` / `Contract::Words` buffer
    /// during program preparation, qualification, or resource allocation).
    unclaimed: Vec<(Ledger, CommittedKind)>,
    /// The changes of the scope its device's ledgers are in: every
    /// allocation through it, and its record, is one of them.
    changes: Arc<Changes>,
}

impl Held {
    #[cfg(test)]
    pub(super) fn from_claim(claim: Claim) -> Self {
        let changes = claim.ledger().store.changes.clone();
        Self {
            claims: vec![claim],
            unclaimed: Vec::new(),
            changes,
        }
    }

    /// `make`, the allocation on the owner's thread, as one change
    /// ([`Changes::change`]) in its claim phase (an allocation past its
    /// claim takes cache as a claim does): handed the charges `device`'s
    /// ledger mints from this holding ([`seismic::Device::charges`]), every
    /// allocation it makes in a store the device reaches is charged to this
    /// holding's non-pooled claim there, at its exact bytes, as Seismic
    /// makes it.
    ///
    /// This is the only way an allocation is charged to a holding: the
    /// charges name a claim in every store the device reaches, those this
    /// holding placed no bytes in included (opened at none, kept only
    /// where an allocation landed), so no allocation it makes goes
    /// uncharged. `make` is lent them, which are not `Clone`, for the
    /// change alone: nothing it returns holds them, so nothing allocates
    /// through them after the change ends (what allocates later is handed
    /// its charges at that call).
    ///
    /// # Panics
    /// Where `device` reaches a store its ledgers do not keep: a holding
    /// covers every store of the device its ledgers were opened for
    /// ([`DeviceLedgers::claim`]), so only another device's would.
    pub fn allocate<T>(&mut self, device: &seismic::Device, make: impl FnOnce(&seismic::Charges) -> T) -> T {
        let changes = self.changes.clone();
        changes.change(|keeping| {
            let _claiming = keeping.claims();
            let mut extra: Vec<Claim> = self
                .unclaimed
                .iter()
                .map(|(ledger, kind)| {
                    let id = ledger.state().insert(Holding::Committed(*kind), 0);
                    Claim::held(ledger.clone(), id, *kind)
                })
                .collect();
            let charges = device.charges(|store| {
                self.claims
                    .iter()
                    .chain(extra.iter())
                    .find(|claim| claim.ledger().store.identity == *store)
                    .unwrap_or_else(|| panic!("invariant violated: a holding names no claim in {store:?}, a store its device reaches"))
                    .entry()
            });
            let outcome = make(&charges);
            drop(charges);
            let mut retained = Vec::new();
            for (claim, slot) in extra.drain(..).zip(std::mem::take(&mut self.unclaimed)) {
                if claim.allocated_bytes() > 0 || claim.bytes() > 0 {
                    self.claims.push(claim);
                } else {
                    drop(claim);
                    retained.push(slot);
                }
            }
            self.unclaimed = retained;
            outcome
        })
    }

    /// The claims, one per store.
    pub fn claims(&self) -> &[Claim] {
        &self.claims
    }

    /// The claims, to keep for the life of the allocation.
    pub fn into_claims(self) -> Vec<Claim> {
        self.claims
    }

    /// The bytes claimed in `store`.
    pub fn bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.claims.iter().filter(|claim| claim.ledger().store.identity == *store).map(Claim::bytes).sum()
    }

    /// Split off `bytes` claimed in `ledger`'s store, before any is
    /// allocated, as a [`CommittedKind::Backing`] claim: memory the
    /// allocation backs after the rest is made (a host tier backed to its
    /// load-time slots, which its bank allocates as each slot backs). An
    /// allocation claiming nothing there claims no bytes there, and splits
    /// off a backing of none.
    ///
    /// # Panics
    /// Where it claimed fewer unallocated bytes there.
    pub fn split_backing(&mut self, ledger: &Ledger, bytes: u64) -> Claim {
        match self.claims.iter_mut().find(|claim| Arc::ptr_eq(&claim.ledger().store, &ledger.store)) {
            Some(claim) => claim.split_backing(bytes),
            None => {
                assert_eq!(bytes, 0, "invariant violated: a backing split from an allocation claiming nothing in {:?}", ledger.store.identity);
                let kind = CommittedKind::Backing(ledger.records_class());
                let id = ledger.state().insert_for_rank(Holding::Committed(kind), 0, ledger.rank);
                Claim::held(ledger.clone(), id, kind)
            }
        }
    }
}

/// `free`, on the owner's thread, the free of what `claims` hold, and their
/// release, as one change ([`Changes::change`]); with no claims there is no
/// record to make.
pub fn free<R>(claims: Vec<Claim>, free: impl FnOnce() -> R) -> R {
    let Some(changes) = claims.first().map(|claim| claim.ledger().store.changes.clone()) else {
        return free();
    };
    changes.change(|_| {
        let freed = free();
        drop(claims);
        freed
    })
}

/// What a load allocated as it started: each allocation's claim, its exact
/// bytes charged to it by Seismic as it was made ([`Held::allocate`]), held
/// for the domain's life. The arena's allocations are claimed as
/// [`CommittedKind::Arena`] and gathered into its claim
/// ([`Self::claim_arena`]); the pooled holdings the load's granules back are
/// carved from the load's headroom ([`Self::carve`]), their granules the
/// pool entry's allocation. Nothing is recorded at first.
struct RecordedClaim {
    claim: Claim,
    reserve: u64,
}

#[derive(Default)]
pub struct Recorded {
    claims: Vec<RecordedClaim>,
}

impl Recorded {
    /// `held`, an allocation the load made as it started, joins the record.
    ///
    /// # Panics
    /// Where it is not a load's, the arena's or the state tables'
    /// allocation.
    pub fn record(&mut self, held: Held) {
        self.record_inner(held, None, 0);
    }

    /// Like [`Self::record`], attaching a runtime-scratch `reserve` (bytes) to
    /// the [`CommittedKind::Arena`] claim of `held` in `store`, so
    /// [`Self::claim_arena`] preserves `reserve` exclusively on the claim whose
    /// `entry()` backs those deferred allocations rather than letting earlier
    /// arena claims (such as graph scratch) steal it.
    ///
    /// # Panics
    /// Where `reserve > 0` and `held` contains no [`CommittedKind::Arena`]
    /// claim in `store`, or where `held` contains an unsupported claim kind.
    pub fn record_with_reserve(&mut self, held: Held, store: &seismic::StoreIdentity, reserve: u64) {
        self.record_inner(held, Some(store), reserve);
    }

    fn record_inner(&mut self, held: Held, reserve_store: Option<&seismic::StoreIdentity>, mut reserve: u64) {
        for claim in held.claims {
            assert!(
                matches!(
                    claim.kind(),
                    CommittedKind::Load
                        | CommittedKind::Arena
                        | CommittedKind::StateTables
                        | CommittedKind::Backing(PoolClass::Records(_))
                ),
                "invariant violated: a load records only its own, its arena's, its state tables' and its record backings' allocations, not {:?}",
                claim.kind()
            );
            let claim_reserve = if reserve > 0
                && claim.kind() == CommittedKind::Arena
                && reserve_store.is_some_and(|store| claim.ledger().store.identity == *store)
            {
                std::mem::take(&mut reserve)
            } else {
                0
            };
            self.claims.push(RecordedClaim {
                claim,
                reserve: claim_reserve,
            });
        }
        assert_eq!(
            reserve, 0,
            "invariant violated: recorded reserve of {reserve} bytes matched no Arena claim in {reserve_store:?}"
        );
    }

    /// `bytes` of the load's claims in `store` as a pooled holding of
    /// `kind`: bytes the load was admitted for that its claims never
    /// allocated, which the store's pool backs as granules of its own
    /// allocation. Never admitted again.
    ///
    /// # Panics
    /// For a kind the pool does not back, whose bytes are charged where they
    /// are allocated; or where the load's claims there leave fewer bytes
    /// unallocated.
    pub fn carve(&mut self, store: &seismic::StoreIdentity, kind: CommittedKind, bytes: u64) -> Claim {
        assert!(Holding::Committed(kind).pooled(), "invariant violated: {kind:?} is charged where it is allocated, never carved");
        let mut left = bytes;
        let mut ledger = self
            .claims
            .iter()
            .find(|recorded| recorded.claim.ledger().store.identity == *store)
            .map(|recorded| recorded.claim.ledger().clone());
        for is_backing in [true, false] {
            for recorded in self.claims.iter().filter(|recorded| {
                let kind_matches = if is_backing {
                    matches!(recorded.claim.kind(), CommittedKind::Backing(PoolClass::Records(_)))
                } else {
                    recorded.claim.kind() == CommittedKind::Load
                };
                kind_matches && recorded.claim.ledger().store.identity == *store
            }) {
                let claim = &recorded.claim;
                let mut state = claim.ledger().state();
                let entry = *state.entry(claim.id());
                let taken = left.min(entry.bytes - entry.allocated);
                state.resize(claim.id(), entry.bytes - taken);
                left -= taken;
                ledger.get_or_insert_with(|| claim.ledger().clone());
            }
        }
        assert_eq!(left, 0, "invariant violated: a holding carves {bytes} bytes of a load's unallocated bytes in {store:?}");
        self.claims
            .retain(|recorded| !(matches!(recorded.claim.kind(), CommittedKind::Backing(PoolClass::Records(_))) && recorded.claim.bytes() == 0));
        let ledger = ledger.unwrap_or_else(|| panic!("invariant violated: a load records nothing in {store:?}"));
        let id = ledger.state().insert_for_rank(Holding::Committed(kind), bytes, ledger.rank);
        Claim::held(ledger, id, kind)
    }

    /// The arena's claim: the [`CommittedKind::Arena`] allocations the load
    /// recorded in `ledger`'s store, its graph scratch and bound constants,
    /// each holding what its allocations charged plus any reserve explicitly
    /// attached to that claim via [`Self::record_with_reserve`]
    /// ([`Claim::fit_allocated_with_reserve`]). A group's class beyond one
    /// place is claimed as the group opens, never here.
    pub fn claim_arena(&mut self, ledger: &Ledger) -> ArenaClaim {
        let store = ledger.store();
        let (arena, rest): (Vec<RecordedClaim>, Vec<RecordedClaim>) = std::mem::take(&mut self.claims)
            .into_iter()
            .partition(|recorded| recorded.claim.kind() == CommittedKind::Arena && recorded.claim.ledger().store.identity == store);
        self.claims = rest;
        let claims = arena
            .into_iter()
            .map(|mut recorded| {
                recorded.claim.fit_allocated_with_reserve(recorded.reserve);
                recorded.claim
            })
            .collect();
        ArenaClaim::of(claims)
    }

    /// The record's claims, held for the domain's life.
    pub fn into_claims(self) -> Vec<Claim> {
        self.claims.into_iter().map(|recorded| recorded.claim).collect()
    }
}

/// Resolve the [`DeviceGrant`] for `executor`'s `DeviceOnly` placement at
/// `sample`.
///
/// Unified devices on Windows with DXGI-reported dedicated memory (e.g. Intel
/// Arc 140V reporting a 128 MiB compatibility carve-out, or AMD Strix Halo
/// reporting a 96 GB BIOS carve-out) place `DeviceOnly` across two paths:
/// `[DeviceMemory(dedicated), HostRam(total - dedicated)]`, both carrying the
/// same unified [`seismic::GrantKind`]. Summing grants across every path in the
/// placement gives the full unified grant capacity rather than only Path 0's
/// dedicated carve-out, and records the OS-unmanaged `dedicated` carve-out so
/// [`Reading::with_dedicated`] restores it alongside `GlobalMemoryStatusEx`.
pub(crate) fn try_device_grant(
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    sample: &Sample,
) -> Result<DeviceGrant, seismic::ObservationError> {
    let path_ids = executor.paths(seismic::Contract::DeviceOnly);
    let first = path_ids
        .first()
        .and_then(|path| topology.access_path(*path))
        .expect("an opened device places device storage");
    let grant_from_status = || -> Result<u64, seismic::ObservationError> {
        match sample.status().grant_left(first) {
            Some(Ok(left)) => Ok(left.value),
            Some(Err(error)) => Err(error.clone()),
            None => panic!("invariant violated: an opened device whose memory is its own reports no grant"),
        }
    };
    let unified_totals = |expected: seismic::GrantKind| -> (u64, u64) {
        let mut total = 0u64;
        let mut dedicated = 0u64;
        for id in path_ids {
            let path = topology
                .access_path(*id)
                .expect("a placement's path belongs to its topology");
            let grant = path
                .grant()
                .expect("invariant violated: a unified placement mixes granted and ungranted paths");
            assert_eq!(
                grant.kind, expected,
                "invariant violated: a unified placement mixes grant kinds ({expected:?} vs {:?})",
                grant.kind
            );
            total = total.saturating_add(grant.bytes.value);
            if matches!(
                topology.store(path.store()).expect("a path's store is of its revision").kind(),
                seismic::StoreKind::DeviceMemory(_)
            ) {
                dedicated = dedicated.saturating_add(grant.bytes.value);
            }
        }
        (total, dedicated)
    };
    let store_capacity = |store_id| {
        topology
            .store(store_id)
            .expect("a path's store is of its revision")
            .capacity()
            .value
    };
    match first.grant() {
        None => Ok(DeviceGrant::Host),
        Some(grant) => match grant.kind {
            seismic::GrantKind::Wired => {
                let (working_set, _) = unified_totals(seismic::GrantKind::Wired);
                let left = path_ids
                    .iter()
                    .map(|id| {
                        let path = topology.access_path(*id).expect("a placement's path belongs to its topology");
                        sample.status().grant_left(path).and_then(Result::ok).map(|reported| reported.value)
                    })
                    .try_fold(0u64, |acc, left| left.map(|bytes| acc.saturating_add(bytes)));
                Ok(DeviceGrant::Wired { working_set, left })
            }
            seismic::GrantKind::HostLimit => {
                let (limit, dedicated) = unified_totals(seismic::GrantKind::HostLimit);
                if dedicated > 0 {
                    if let Some(grant) = sample.grant {
                        let left = grant.left.min(limit);
                        let dedicated_left = grant.device_local_left.unwrap_or(left).min(dedicated);
                        let max_block_left = grant.max_block_left.map(|m| m.min(left));
                        return Ok(DeviceGrant::HostBudget {
                            capacity: limit,
                            left,
                            dedicated,
                            dedicated_left,
                            max_block_left,
                        });
                    }
                }
                Ok(DeviceGrant::HostLimit { limit, dedicated })
            }
            seismic::GrantKind::HostBudget => {
                let (capacity, dedicated) = unified_totals(seismic::GrantKind::HostBudget);
                let grant = sample
                    .grant
                    .unwrap_or_else(|| panic!("invariant violated: {} read no grant with its usage", executor.selector()));
                let left = grant.left.min(capacity);
                let dedicated_left = grant.device_local_left.unwrap_or(left).min(dedicated);
                let max_block_left = grant.max_block_left.map(|m| m.min(left));
                Ok(DeviceGrant::HostBudget { capacity, left, dedicated, dedicated_left, max_block_left })
            }
            seismic::GrantKind::DeviceUnopened => {
                let store_id = first.store();
                let capacity = store_capacity(store_id);
                let free = match sample.grant {
                    Some(grant) => grant.left,
                    None => grant_from_status()?,
                }
                .min(capacity);
                let used = capacity.saturating_sub(free);
                let reserve_bytes = sample
                    .status()
                    .sample
                    .memory_limits
                    .for_store(topology, store_id)
                    .reserve_bytes
                    .unwrap_or(0);
                let (cache_reserve, reserve_policy) =
                    discrete_own_cache_reserve(executor, capacity, used, reserve_bytes);
                Ok(DeviceGrant::Own { capacity, free, cache_reserve, reserve_policy })
            }
            seismic::GrantKind::DeviceOpened => {
                let store_id = first.store();
                let capacity = store_capacity(store_id);
                let free = grant_from_status()?.min(capacity);
                let used = capacity.saturating_sub(free);
                let reserve_bytes = sample
                    .status()
                    .sample
                    .memory_limits
                    .for_store(topology, store_id)
                    .reserve_bytes
                    .unwrap_or(0);
                let (cache_reserve, reserve_policy) =
                    discrete_own_cache_reserve(executor, capacity, used, reserve_bytes);
                Ok(DeviceGrant::Own { capacity, free, cache_reserve, reserve_policy })
            }
            seismic::GrantKind::DiscreteHostAperture => {
                panic!(
                    "invariant violated: {} DeviceOnly placement carries DiscreteHostAperture",
                    executor.selector()
                )
            }
        },
    }
}

/// Single-owner elastic cache reserve policy for discrete device stores
/// (`DeviceGrant::Own`).
///
/// - Windows WDDM discrete CUDA and Vulkan (`DiscreteCacheReservePolicy::WddmLocal`)
///   keep [`wddm_local_cache_reserve`] below `process_budget` without
///   double-counting `others` already deducted from `DXGI.Budget`.
/// - Non-WDDM discrete Vulkan (`DiscreteCacheReservePolicy::TtmSpill`, Linux
///   AMDGPU/RADV TTM) enables the smooth projected-occupancy reserve around the
///   75% TTM spill point (`discrete_device_cache_reserve` /
///   `discrete_device_safe_occupancy`).
/// - Non-WDDM discrete CUDA (`DiscreteCacheReservePolicy::Fixed`, Linux /
///   Windows TCC) retains full VRAM utilization, reserving only the bounded
///   capacity-derived elastic cushion (`discrete_cuda_elastic_headroom`),
///   structurally immune to external-process VRAM contention and stale global
///   state (Issue #431).
fn discrete_own_cache_reserve(
    executor: &seismic::Executor,
    capacity: u64,
    used: u64,
    reserve_bytes: u64,
) -> (u64, crate::memory::supply::DiscreteCacheReservePolicy) {
    use crate::memory::supply::DiscreteCacheReservePolicy;
    let policy = DiscreteCacheReservePolicy::for_discrete_executor(executor);
    let reserve = policy.own_cache_reserve(executor, capacity, used, reserve_bytes);
    (reserve, policy)
}

#[cfg(test)]
fn discrete_own_cache_reserve_for_test(
    executor: &seismic::Executor,
    capacity: u64,
    free: u64,
) -> DeviceGrant {
    let used = capacity.saturating_sub(free);
    let (cache_reserve, reserve_policy) =
        discrete_own_cache_reserve(executor, capacity, used, 0);
    DeviceGrant::Own {
        capacity,
        free,
        cache_reserve,
        reserve_policy,
    }
}

/// Whether `device`'s own memory and host RAM are one store: unified memory,
/// where the device's room and host RAM share one ceiling. A discrete
/// device's memory is apart from host RAM's. The one rule a search's room
/// states it by ([`crate::RoomNow::host_shared`]).
pub(crate) fn shares_host(device: &seismic::Device) -> bool {
    executor_shares_host(device.topology(), device.info())
}

/// [`shares_host`] of `executor` of `topology`, opened or not.
fn executor_shares_host(topology: &seismic::DeviceTopology, executor: &seismic::Executor) -> bool {
    placed_store(topology, executor, seismic::Contract::DeviceOnly) == placed_store(topology, executor, seismic::Contract::Shared)
}

/// The store `device` places `contract`'s fixed storage in.
fn placed_store(topology: &seismic::DeviceTopology, executor: &seismic::Executor, contract: seismic::Contract) -> seismic::StoreIdentity {
    executor
        .paths(contract)
        .first()
        .and_then(|path| topology.access_path(*path))
        .and_then(|path| topology.store_identity(path.store()))
        .expect("an opened device places device, upload and shared storage")
}

/// The lag of a device store's grant behind what the ledger counts of it: none.
const IN_STEP: seismic::Lag = seismic::Lag {
    release: std::time::Duration::ZERO,
    growth: std::time::Duration::ZERO,
};

/// How late a change of the process's shows in a reading of `store`, one
/// a device's ledgers keep, the lag [`DeviceLedgers::read`] reads it at:
/// host RAM's (unified memory's included) by the host's own mechanisms,
/// `host`'s lag ([`Reading::host`]); a device store whose memory is its own
/// in the next reading, its grant read in step with the change
/// (`IN_STEP`). A change made at `t` shows in a reading taken at or past
/// `t + λ` of its direction (`memory::journal`).
///
/// # Panics
/// For a volume: no ledger keeps one.
pub fn own_lag(store: &seismic::StoreIdentity, host: &seismic::HostSample) -> seismic::Lag {
    match store {
        seismic::StoreIdentity::HostRam => host.lag,
        seismic::StoreIdentity::DeviceMemory(_) => IN_STEP,
        seismic::StoreIdentity::Volume(_) => panic!("invariant violated: a volume's changes are read into no ledger"),
    }
}

#[cfg(test)]
mod tests {
    use super::{try_device_grant, executor_shares_host, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
    use seismic::fixtures::{
        recorded, LUNAR_LAKE_WINDOWS_DEDICATED, LUNAR_LAKE_WINDOWS_HEAP, LUNAR_LAKE_WINDOWS_HOST,
        STRIX_HALO_WINDOWS_DEDICATED, STRIX_HALO_WINDOWS_HEAPS, STRIX_HALO_WINDOWS_HOST,
    };
    use seismic::{Availability, BackendName, Contract, GrantKind};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn windows_host_sample(total: u64, free: u64) -> seismic::HostSample {
        let at = Instant::now();
        seismic::HostSample {
            at,
            page_bytes: 4_096,
            total,
            supply: seismic::Supply {
                free_beyond_target: i64::try_from(free).expect("bytes fit i64"),
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 128 << 20,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        }
    }

    /// Windows 11 Intel Arc 140V (Lunar Lake iGPU, #275): DXGI reports a 128 MiB
    /// compatibility dedicated carve-out while Vulkan exposes a ~18 GiB unified
    /// heap. `device_grant` must sum both placement paths (`DeviceMemory` +
    /// `HostRam`) instead of clamping `HostBudget` to Path 0's 128 MiB.
    #[test]
    fn windows_lunar_lake_igpu_reads_full_shared_heap_grant_not_128mb_dedicated() {
        let topology = recorded::lunar_lake_windows();
        let vulkan = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Vulkan)
            .expect("Lunar Lake Windows Vulkan executor");
        assert!(executor_shares_host(&topology, vulkan));
        assert_eq!(vulkan.paths(Contract::DeviceOnly).len(), 2);

        let scope = Ledgers::new();
        let mut sample = Sample::scripted(
            scope.changes(),
            windows_host_sample(LUNAR_LAKE_WINDOWS_HOST, 24 * seismic::fixtures::GB),
        );
        let live_left = 16 * seismic::fixtures::GB;
        sample.grant = Some(seismic::memory::Grant::of(live_left));

        let grant = try_device_grant(&topology, vulkan, &sample).expect("discrete/unified Vulkan grant");
        match grant {
            DeviceGrant::HostBudget { capacity, left, dedicated, dedicated_left, .. } => {
                assert_eq!(capacity, LUNAR_LAKE_WINDOWS_HEAP);
                assert_eq!(left, live_left);
                assert_eq!(dedicated, LUNAR_LAKE_WINDOWS_DEDICATED);
                assert_eq!(dedicated_left, LUNAR_LAKE_WINDOWS_DEDICATED);
            }
            other => panic!("expected HostBudget, got {other:?}"),
        }

        let (_, reading) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, grant);
        assert_eq!(reading.device.capacity(), LUNAR_LAKE_WINDOWS_HEAP);
        assert_eq!(reading.device.budget(), live_left);
    }

    /// Windows 11 AMD Strix Halo (96 GB BIOS carve-out + 32 GB Windows RAM,
    /// 110 GB Vulkan heaps): `device_grant` sums both paths (`96 GB + 14 GB`)
    /// and restores the 96 GB OS-unmanaged carve-out via `with_dedicated`, so
    /// capacity is 110 GB rather than being capped at 32 GB `WindowsTotalPhys`
    /// or 96 GB Path 0.
    #[test]
    fn windows_strix_halo_reads_full_dedicated_plus_shared_grant() {
        let topology = recorded::strix_halo_windows();
        let vulkan = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Vulkan)
            .expect("Strix Halo Windows Vulkan executor");
        assert!(executor_shares_host(&topology, vulkan));

        let expected_total: u64 = STRIX_HALO_WINDOWS_HEAPS.iter().sum();
        let scope = Ledgers::new();
        let mut sample = Sample::scripted(
            scope.changes(),
            windows_host_sample(STRIX_HALO_WINDOWS_HOST, 20 * seismic::fixtures::GB),
        );
        let live_left = 100 * seismic::fixtures::GB;
        sample.grant = Some(seismic::memory::Grant::of(live_left));

        let grant = try_device_grant(&topology, vulkan, &sample).expect("discrete/unified Vulkan grant");
        match grant {
            DeviceGrant::HostBudget { capacity, left, dedicated, dedicated_left, .. } => {
                assert_eq!(capacity, expected_total);
                assert_eq!(left, live_left);
                assert_eq!(dedicated, STRIX_HALO_WINDOWS_DEDICATED);
                assert_eq!(dedicated_left, STRIX_HALO_WINDOWS_DEDICATED);
            }
            other => panic!("expected HostBudget, got {other:?}"),
        }

        let (_, reading) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, grant);
        assert_eq!(reading.device.capacity(), expected_total);
        assert_eq!(reading.device.budget(), live_left);
    }

    /// Regression for #630: Windows 11 ARM64 RTX Spark N1X (`sm_121`, 30.5 GiB
    /// Windows host RAM + 96 GiB DXGI GPU carve-out):
    /// 1. When live carve-out headroom (`sample.grant`) is reported, `device_grant`
    ///    upgrades `GrantKind::HostLimit` to `DeviceGrant::HostBudget` with exact
    ///    `dedicated_left` so allocated GPU carve-out memory is never double-counted
    ///    as phantom free host supply and bank growth stops cleanly before draining
    ///    Windows host RAM.
    /// 2. Setting `--ram-max 24GiB` (`user_cap = 24 GiB`) clamps `capacity()`,
    ///    `budget()`, `bank_budget()`, and `live_uma_bank_headroom_with_grant()` to
    ///    `<= 24 GiB` (NEVER `24 + 96 = 120 GiB`).
    #[test]
    fn windows_rtx_spark_n1x_tracks_live_carveout_and_enforces_ram_max_cap() {
        const GIB: u64 = 1 << 30;
        let topology = recorded::rtx_spark_n1x_windows();
        let cuda = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Cuda)
            .expect("RTX Spark N1X Windows CUDA executor");
        assert!(executor_shares_host(&topology, cuda));

        let scope = Ledgers::new();
        let host = windows_host_sample(
            seismic::fixtures::RTX_SPARK_N1X_WINDOWS_HOST,
            20 * GIB,
        );
        let mut sample = Sample::scripted(scope.changes(), host);
        let live_left = 88 * GIB;
        let live_ded_left = 72 * GIB;
        sample.grant = Some(seismic::memory::Grant {
            left: live_left,
            device_local_left: Some(live_ded_left),
            max_block_left: None,
        });

        let grant = try_device_grant(&topology, cuda, &sample).expect("RTX Spark N1X grant");
        match grant {
            DeviceGrant::HostBudget { capacity, left, dedicated, dedicated_left, .. } => {
                assert_eq!(capacity, seismic::fixtures::RTX_SPARK_N1X_WINDOWS_CUDA_TOTAL);
                assert_eq!(left, live_left);
                assert_eq!(dedicated, seismic::fixtures::RTX_SPARK_N1X_WINDOWS_DEDICATED);
                assert_eq!(dedicated_left, live_ded_left);
            }
            other => panic!("expected HostBudget for live split-carveout CUDA, got {other:?}"),
        }

        let (ledgers, reading) =
            DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
                .read_granted(&sample, grant);
        assert_eq!(
            reading.device.capacity(),
            seismic::fixtures::RTX_SPARK_N1X_WINDOWS_CUDA_TOTAL
        );
        assert_eq!(reading.device.budget(), live_left);

        // When the 96 GiB carve-out is full (`device_local_left = 0`) and host RAM is tight
        // (1 GiB free, below `cache_reserve`), `live_uma_bank_headroom_with_grant` MUST drop to 0
        // instead of adding a phantom 96 GiB carve-out and exhausting Windows host RAM.
        let tight_host = windows_host_sample(
            seismic::fixtures::RTX_SPARK_N1X_WINDOWS_HOST,
            GIB,
        );
        let exhausted_carveout = seismic::memory::Grant {
            left: 16 * GIB,
            device_local_left: Some(0),
            max_block_left: None,
        };
        let headroom = reading.device.live_uma_bank_headroom_with_grant(
            &tight_host,
            Some(exhausted_carveout),
            0,
            0,
            0,
        );
        assert_eq!(
            headroom, 0,
            "exhausted carve-out with tight Windows host RAM must yield 0 bank growth headroom"
        );

        // Bug 2 (#630): `--ram-max 24GiB` on 30.5 GiB + 96 GiB unified pool MUST clamp
        // capacity, budget, elastic bank budget, and live incremental headroom to <= 24 GiB.
        let mut capped_host = host;
        capped_host.user_cap = Some(24 * GIB);
        let mut capped_sample = Sample::scripted(scope.changes(), capped_host);
        capped_sample.grant = sample.grant;
        let capped_grant = try_device_grant(&topology, cuda, &capped_sample).expect("capped RTX Spark N1X grant");
        let capped_reading = ledgers.read_granted(&capped_sample, capped_grant);
        assert_eq!(capped_reading.device.capacity(), 24 * GIB);
        assert_eq!(capped_reading.device.budget(), 24 * GIB);
        assert!(capped_reading.device.bank_budget() <= 24 * GIB);
        assert!(
            capped_reading.device.live_uma_bank_headroom_with_grant(
                &capped_host,
                capped_sample.grant,
                0,
                0,
                0,
            ) <= 24 * GIB
        );
    }

    /// Every available executor of every recorded machine whose ledgers
    /// open (it places device and shared storage: the A10-8Q's Vulkan
    /// places no shared storage), with its device storage in a store apart
    /// from its shared storage (memory of its own: discrete CUDA and
    /// Vulkan, and a discrete Metal GPU), has a device grant kind its
    /// ledgers open and read by; a discrete Metal GPU's device path names
    /// the working set it reads.
    #[test]
    fn every_device_with_memory_of_its_own_reads_its_grant() {
        let machines = [
            recorded::m4_pro(),
            recorded::m4_pro_without_unified_memory(),
            recorded::m4_pro_with_metal_refused(),
            recorded::rtx3090(),
            recorded::gb10(),
            recorded::strix_halo_linux(),
            recorded::strix_halo_windows(),
            recorded::lunar_lake(),
            recorded::lunar_lake_windows(),
            recorded::ryzen_igpu_and_rtx4070(),
            recorded::a10_8q(),
        ];
        let mut own = Vec::new();
        for topology in &machines {
            let opens = |executor: &&seismic::Executor| {
                *executor.availability() == Availability::Available
                    && [Contract::DeviceOnly, Contract::Shared].iter().all(|contract| !executor.paths(*contract).is_empty())
            };
            for executor in topology.executors().iter().filter(opens) {
                if executor_shares_host(topology, executor) {
                    continue;
                }
                let device = executor.paths(Contract::DeviceOnly)[0];
                let kind = topology.access_path(device).unwrap().grant().expect("own memory has a grant").kind;
                assert!(
                    matches!(kind, GrantKind::DeviceUnopened | GrantKind::DeviceOpened),
                    "{:?} has own memory with grant kind {kind:?}",
                    executor.selector()
                );
                own.push((executor.backend(), kind));
                if executor.backend() == seismic::BackendName::Metal {
                    assert!(
                        topology.grant_sources().any(|(path, _, _)| path.id() == device),
                        "a discrete Metal GPU's device path reads its working set"
                    );
                }
            }
        }
        assert!(own.contains(&(seismic::BackendName::Metal, GrantKind::DeviceUnopened)), "{own:?}");
    }

    #[test]
    fn vulkan_discrete_device_grant_applies_monotone_cache_reserve() {
        let topology = recorded::rtx3090();
        let vulkan = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Vulkan && !executor_shares_host(&topology, exec))
            .expect("RTX 3090 discrete Vulkan executor");
        let device_path = vulkan.paths(Contract::DeviceOnly)[0];
        let first = topology.access_path(device_path).expect("device path");
        let store_id = first.store();
        let capacity = topology.store(store_id).expect("device store").capacity().value;

        let scope = Ledgers::new();
        let host = windows_host_sample(32 * seismic::fixtures::GB, 16 * seismic::fixtures::GB);
        let mut sample = Sample::scripted(scope.changes(), host);
        let low_free = capacity - capacity / 4;
        sample.grant = Some(seismic::memory::Grant::of(low_free));
        let DeviceGrant::Own { cache_reserve, reserve_policy, .. } =
            try_device_grant(&topology, vulkan, &sample).expect("discrete Vulkan grant")
        else {
            panic!("expected Own grant for discrete Vulkan");
        };
        assert_eq!(
            reserve_policy,
            crate::memory::supply::DiscreteCacheReservePolicy::TtmSpill,
            "Linux discrete Vulkan grant must select TtmSpill reserve policy",
        );
        assert_eq!(
            cache_reserve,
            crate::memory::supply::discrete_device_cache_reserve(capacity, capacity - low_free),
        );
    }

    /// Issues #375 & #377: Windows WDDM discrete CUDA (e.g. 8 GiB RTX 4070 /
    /// 5070 Laptop GPU with ~7.2 GiB DXGI local budget) must apply the
    /// projected-occupancy discrete elastic-cache reserve
    /// (`discrete_device_cache_reserve` / `discrete_device_safe_occupancy`) so
    /// `settle_bank_after_startup` and elastic bank growth leave safe VidMm
    /// residency, page-table, and submission headroom without shrinking
    /// resident admission (`budget()` / `room()`). Non-WDDM Linux CUDA retains
    /// full VRAM utilization (`pressure_cache_reserve = false`).
    #[test]
    fn windows_wddm_discrete_cuda_applies_elastic_cache_reserve_while_linux_cuda_does_not() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let luid = [0x40, 0x70, 0x50, 0x70, 0, 0, 0, 0];
        let dxgi_budget = 6_000 * MIB;

        // Build an 8 GiB Windows WDDM discrete CUDA topology (like an RTX 4070/5070 Laptop).
        let mut reports = seismic::fixtures::a10_8q();
        reports.vulkan.clear();
        reports.cuda[0].luid = Some(luid);
        reports.cuda[0].total = 8 * GIB;
        reports.cuda[0].max_allocation = 8 * GIB;
        let mut adapter = seismic::fixtures::lunar_lake_windows().adapters.remove(0);
        adapter.luid = luid;
        adapter.dedicated = 8 * GIB;
        reports.adapters.push(adapter);
        let wddm_topology = seismic::fixtures::topology(&reports);
        let wddm_cuda = wddm_topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Cuda && !executor_shares_host(&wddm_topology, exec))
            .expect("Windows WDDM discrete CUDA executor");
        assert!(wddm_cuda.is_wddm(), "CUDA device with adapter LUID must report is_wddm()");

        let wddm_path = wddm_topology.access_path(wddm_cuda.paths(Contract::DeviceOnly)[0]).unwrap();
        let wddm_cap = wddm_topology.store(wddm_path.store()).unwrap().capacity().value;
        assert_eq!(
            wddm_cap,
            8 * GIB,
            "physical store capacity must keep physical VRAM and never freeze a discovery-time DXGI dip"
        );
        assert_eq!(
            wddm_path.grant().expect("discrete CUDA carries a device grant").bytes.value,
            seismic::fixtures::A10_8Q_CUDA_USABLE,
            "static CUDA grant must keep physical usable VRAM while live DXGI budget is read via GrantSource"
        );

        // Verify `device_grant` selects `WddmLocal` with bounded WDDM local
        // reserve (`wddm_local_cache_reserve`) on Windows WDDM discrete CUDA,
        // and recovers dynamically when live DXGI budget rises after a low startup.
        let scope = Ledgers::new();
        let host = windows_host_sample(32 * GIB, 16 * GIB);
        let mut sample = Sample::scripted(scope.changes(), host);
        sample.grant = Some(seismic::memory::Grant::of(dxgi_budget));
        let DeviceGrant::Own {
            capacity,
            free,
            cache_reserve,
            reserve_policy,
        } = super::discrete_own_cache_reserve_for_test(wddm_cuda, wddm_cap, dxgi_budget)
        else {
            panic!("expected Own grant");
        };
        assert_eq!(capacity, 8 * GIB);
        assert_eq!(free, dxgi_budget);
        assert_eq!(
            reserve_policy,
            crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal,
            "Windows WDDM discrete CUDA must select WddmLocal reserve policy"
        );
        assert_eq!(
            cache_reserve,
            crate::memory::supply::wddm_local_cache_reserve(capacity),
        );
        assert!(
            cache_reserve >= 512 * MIB,
            "8 GiB WDDM laptop GPU must have a >= 512 MiB WDDM local elastic reserve (got {cache_reserve})"
        );

        // Feed the WDDM grant into a real `DeviceLedgers` and verify resident
        // admission (`budget`, `room`) equals live `dxgi_budget` while elastic
        // bank sizing (`import_room`, `hold_room`) stops at
        // `WddmLocal::safe_occupancy`, keeping 512 MiB VidMm headroom below
        // `dxgi_budget`.
        let (ledgers, reading) = DeviceLedgers::discrete_in(
            &scope,
            Arc::new(LoadShape { stores: Vec::new() }),
        )
        .read_granted(
            &sample,
            DeviceGrant::Own {
                capacity,
                free,
                cache_reserve,
                reserve_policy,
            },
        );
        assert_eq!(reading.device.budget(), dxgi_budget, "resident budget must equal live DXGI budget");
        assert!(reading.device.is_wddm_local(), "WDDM local estimate must report is_wddm_local()");
        let committed = 2 * GIB;
        let _claim = ledgers
            .device()
            .change(|keeping| ledgers.device().claim_at(&keeping.claims(), None, super::CommittedKind::Load, committed))
            .expect("resident load fits");
        let est = ledgers.device().estimate();
        assert_eq!(est.budget(), dxgi_budget, "resident admission budget unaffected");
        assert_eq!(est.room(), dxgi_budget - committed, "resident admission room unaffected");
        let safe_ceiling = reserve_policy.safe_occupancy(capacity, capacity - dxgi_budget, dxgi_budget, cache_reserve);
        assert_eq!(est.import_room(), safe_ceiling - committed);
        assert_eq!(est.hold_room(), safe_ceiling - committed);
        assert_eq!(
            dxgi_budget - safe_ceiling,
            1024 * MIB,
            "8 GiB WDDM CUDA elastic ceiling ({safe_ceiling}) must leave 1024 MiB VidMm headroom below {dxgi_budget}"
        );

        // Issue #382: when the competing GPU app exits and live DXGI local
        // budget recovers from 6_000 MiB to 7_200 MiB, `budget()` and
        // `bank_budget()` must recover dynamically instead of staying capped at
        // the low startup figure.
        let recovered_dxgi = 7_200 * MIB;
        let t1 = host.at + Duration::from_secs(1);
        ledgers.device().read(
            ledgers.device().sampled(t1),
            crate::memory::supply::Reading::device(capacity, recovered_dxgi, super::IN_STEP)
                .with_cache_reserve(cache_reserve)
                .with_reserve_policy(reserve_policy),
        );
        let recovered_est = ledgers.device().estimate();
        assert_eq!(recovered_est.budget(), recovered_dxgi, "live DXGI budget must recover above startup dip");
        assert_eq!(
            recovered_est.bank_budget(),
            reserve_policy.safe_occupancy(capacity, capacity - recovered_dxgi, recovered_dxgi, cache_reserve),
            "elastic bank budget must recover dynamically with live DXGI budget"
        );
        let dropped_dxgi = 4_500 * MIB;
        let t2 = host.at + Duration::from_secs(2);
        ledgers.device().read(
            ledgers.device().sampled(t2),
            crate::memory::supply::Reading::device(capacity, dropped_dxgi, super::IN_STEP)
                .with_cache_reserve(cache_reserve)
                .with_reserve_policy(reserve_policy),
        );
        assert_eq!(ledgers.device().estimate().budget(), dropped_dxgi, "later DXGI budget drop must be observed dynamically");

        // Contrast with Linux discrete CUDA (RTX 3090, `!is_wddm()`): retains
        // full VRAM utilization with `DiscreteCacheReservePolicy::Fixed` and
        // only primary-context reserve.
        let linux_topology = recorded::rtx3090();
        let linux_cuda = linux_topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Cuda && !executor_shares_host(&linux_topology, exec))
            .expect("Linux RTX 3090 discrete CUDA executor");
        assert!(!linux_cuda.is_wddm(), "Linux CUDA must not report is_wddm()");
        let linux_path = linux_topology.access_path(linux_cuda.paths(Contract::DeviceOnly)[0]).unwrap();
        let linux_cap = linux_topology.store(linux_path.store()).unwrap().capacity().value;
        let DeviceGrant::Own {
            cache_reserve: linux_reserve,
            reserve_policy: linux_policy,
            ..
        } = super::discrete_own_cache_reserve_for_test(linux_cuda, linux_cap, linux_cap)
        else {
            panic!("expected Own grant");
        };
        assert_eq!(
            linux_policy,
            crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
            "Linux discrete CUDA must keep DiscreteCacheReservePolicy::Fixed for full VRAM utilization"
        );
        assert_eq!(
            linux_reserve,
            crate::memory::supply::discrete_cuda_elastic_headroom(linux_cap),
            "Linux discrete CUDA must use capacity-derived elastic headroom"
        );
    }

    /// Issue #714 reproduction: on Windows WDDM discrete CUDA, when
    /// `cuMemGetInfo` fails with `CUDA_ERROR_OUT_OF_MEMORY` ("the driver
    /// refused a device operation due to memory pressure: its memory could not
    /// be read") while DXGI local budget succeeds, `device_grant` must fall
    /// back to the healthy DXGI reading instead of panicking at store.rs.
    #[test]
    fn wddm_cuda_cu_mem_get_info_oom_falls_back_to_dxgi_without_panicking() {
        const GIB: u64 = 1 << 30;
        let luid = [0x30, 0x60, 0, 0, 0, 0, 0, 0];
        let mut reports = seismic::fixtures::a10_8q();
        reports.vulkan.clear();
        reports.cuda[0].luid = Some(luid);
        reports.cuda[0].total = 12 * GIB;
        reports.cuda[0].max_allocation = 12 * GIB;
        let mut adapter = seismic::fixtures::lunar_lake_windows().adapters.remove(0);
        adapter.luid = luid;
        adapter.dedicated = 12 * GIB;
        reports.adapters.push(adapter);
        let topology = seismic::fixtures::topology(&reports);
        let cuda = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Cuda && !executor_shares_host(&topology, exec))
            .expect("Windows WDDM discrete CUDA executor");
        let dev_path = cuda.paths(Contract::DeviceOnly)[0];

        let scope = Ledgers::new();
        let host = windows_host_sample(64 * GIB, 8 * GIB);
        let dxgi_left = 4 * GIB;
        let cuda_oom = seismic::ObservationError::Failed(
            "the driver refused a device operation due to memory pressure: its memory could not be read".into(),
        );
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host,
                volumes: Vec::new(),
                executors: vec![cuda.id()],
                grants: vec![(
                    dev_path,
                    Ok(seismic::Reported::new(dxgi_left, seismic::ReportedBy::DxgiLocalBudget)),
                )],
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus {
                grants: vec![(dev_path, Err(cuda_oom))],
            },
        };
        let sample = Sample::with_status(scope.changes(), status);
        let grant = try_device_grant(&topology, cuda, &sample)
            .expect("healthy DXGI local budget must satisfy grant when cuMemGetInfo fails");
        match grant {
            DeviceGrant::Own { free, .. } => assert_eq!(free, dxgi_left),
            other => panic!("expected Own grant from DXGI fallback, got {other:?}"),
        }
    }

    /// Issue #714 wider structural regression: when EVERY device grant query
    /// fails transiently under memory pressure (for example non-WDDM CUDA with
    /// no DXGI fallback, or WDDM when both `cuMemGetInfo` and DXGI fail),
    /// `DeviceLedgers::try_read_resolved_after` must NEVER panic. Instead it:
    /// 1. Returns `Err((degraded, error))` carrying the exact `ObservationError`,
    /// 2. Preserves the device store's truthful prior estimate (including any
    ///    in-process claims made since the last successful device reading), and
    /// 3. Still refreshes the separate `HostRam` ledger (shared across all
    ///    multi-GPU ranks) with the fresh pressured `HostSample`.
    #[test]
    fn discrete_cuda_observation_failure_preserves_device_estimate_and_refreshes_host_ledger() {
        const GIB: u64 = 1 << 30;
        let topology = recorded::rtx3090();
        let cuda = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Cuda && !executor_shares_host(&topology, exec))
            .expect("discrete CUDA executor");
        let dev_path = cuda.paths(Contract::DeviceOnly)[0];
        let dev_cap = topology
            .store(topology.access_path(dev_path).unwrap().store())
            .unwrap()
            .capacity()
            .value;

        let scope = Ledgers::new();
        let t0 = Instant::now();
        let mut initial_host = windows_host_sample(64 * GIB, 28 * GIB);
        initial_host.at = t0;
        initial_host.counted.at = t0;
        let initial_sample = Sample::scripted(scope.changes(), initial_host);
        let initial_free = 10 * GIB;
        let initial_grant = DeviceGrant::Own {
            capacity: dev_cap,
            free: initial_free,
            cache_reserve: 0,
            reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
        };

        // Two discrete ranks sharing one HostRam store (matching P=2 mesh).
        let (rank0, _) = DeviceLedgers::discrete_in_rank(
            &scope,
            Arc::new(LoadShape { stores: Vec::new() }),
            0,
        )
        .read_granted(&initial_sample, initial_grant);
        let (rank1, _) = DeviceLedgers::discrete_in_rank(
            &scope,
            Arc::new(LoadShape { stores: Vec::new() }),
            1,
        )
        .read_granted(&initial_sample, initial_grant);

        // Claim 2 GiB on rank 1 VRAM after its initial reading.
        let vram_claim_bytes = 2 * GIB;
        let _vram_claim = rank1
            .device()
            .change(|keeping| {
                rank1.device().claim_at(
                    &keeping.claims(),
                    None,
                    super::CommittedKind::Load,
                    vram_claim_bytes,
                )
            })
            .expect("rank 1 VRAM claim fits");
        assert_eq!(rank1.device().estimate().room(), initial_free - vram_claim_bytes);

        // Now host RAM drops sharply to 2 GiB free (e.g. after rank 0's host
        // tier hit DeviceRefused), and rank 1's cuMemGetInfo fails with OOM
        // while no DXGI fallback is available.
        let t1 = t0 + Duration::from_secs(1);
        let mut pressured_host = windows_host_sample(64 * GIB, 2 * GIB);
        pressured_host.at = t1;
        pressured_host.counted.at = t1;
        let cuda_oom = seismic::ObservationError::Failed(
            "the driver refused a device operation due to memory pressure: its memory could not be read".into(),
        );
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: pressured_host,
                volumes: Vec::new(),
                executors: vec![cuda.id()],
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: seismic::RuntimeStatus {
                grants: vec![(dev_path, Err(cuda_oom.clone()))],
            },
        };
        let failed_sample = Sample::with_status(scope.changes(), status);

        let outcome = rank1.try_read_resolved_after(&topology, cuda, &failed_sample, None, false);
        assert_eq!(
            outcome.device_error,
            Some(cuda_oom),
            "all-source observation failure must surface device_error without panicking"
        );
        let degraded = outcome.reading;
        // Rank 1 device estimate preserved truthfully (with 2 GiB claim still counted).
        assert_eq!(degraded.device.budget(), initial_free);
        assert_eq!(degraded.device.room(), initial_free - vram_claim_bytes);
        // Shared HostRam ledger was STILL refreshed to the pressured 2 GiB reading
        // (and its budget dropped from 28 GiB to 2 GiB, immediately visible to
        // both rank 1 and rank 0, with guarantee absorbing the sudden 26 GiB drop).
        let host_est = degraded.host.expect("discrete ledgers carry separate host reading");
        assert_eq!(host_est.budget(), 2 * GIB);
        assert_eq!(rank0.host().estimate().budget(), 2 * GIB);
        assert_eq!(host_est.room(), 0);
    }

    /// Regression for GitHub Issue #982:
    /// On Linux discrete CUDA (`DiscreteCacheReservePolicy::Fixed`), setting
    /// `--vram-reserve` (e.g. `1500M` or `3G` on a 12 GiB RTX 3060) shifts both
    /// `total` and `free_beyond_target` in `Reading::device_with_limits`, so
    /// `budget()` already excludes `reserve_bytes`. `try_device_grant` must
    /// NOT subtract `reserve_bytes` a second time from `cache_reserve`: doing so
    /// collapses `bank_budget() == budget()` with 0 bytes of elastic cushion,
    /// causing any first-prefill ~98 MiB CUDA driver/module/stack spike to trip
    /// `FloorShort` and unload the model.
    #[test]
    fn issue_982_discrete_cuda_vram_reserve_preserves_elastic_headroom_below_budget() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const VRAM_12G: u64 = 12 * GIB;
        const EXPECTED_384M: u64 = 384 * MIB;

        // Build a 12 GiB Linux non-WDDM discrete CUDA topology (RTX 3060 shape).
        let mut reports = seismic::fixtures::rtx3090();
        reports.vulkan.clear();
        reports.cuda[0].luid = None;
        reports.cuda[0].total = VRAM_12G;
        reports.cuda[0].max_allocation = VRAM_12G;
        reports.cuda[0].memory = seismic::fixtures::CudaMemory::Own { usable: Ok(VRAM_12G) };
        let topology = seismic::fixtures::topology(&reports);
        let cuda = topology
            .executors()
            .iter()
            .find(|exec| exec.backend() == BackendName::Cuda && !executor_shares_host(&topology, exec))
            .expect("Linux 12 GiB discrete CUDA executor");
        assert!(!cuda.is_wddm());
        let dev_path = cuda.paths(Contract::DeviceOnly)[0];
        let dev_store = topology.access_path(dev_path).unwrap().store();
        assert_eq!(topology.store(dev_store).unwrap().capacity().value, VRAM_12G);

        let make_sample = |scope: &Ledgers, at: Instant, raw_free: u64, reserve_bytes: u64| {
            let mut host = windows_host_sample(32 * GIB, 16 * GIB);
            host.at = at;
            host.counted.at = at;
            let mut memory_limits = seismic::MemoryLimits::default();
            memory_limits.vram.reserve_bytes = Some(reserve_bytes);
            let status = seismic::Status {
                sample: seismic::Sample {
                    taken: std::time::SystemTime::now(),
                    host,
                    volumes: Vec::new(),
                    executors: vec![cuda.id()],
                    grants: Vec::new(),
                    memory_limits,
                },
                runtime: seismic::RuntimeStatus {
                    grants: vec![(
                        dev_path,
                        Ok(seismic::Reported::new(raw_free, seismic::ReportedBy::CudaFree)),
                    )],
                },
            };
            Sample::with_status(scope.changes(), status)
        };

        // 1. `--vram-reserve 1500M` and `--vram-reserve 3G` must BOTH preserve
        //    the full 384 MiB elastic cushion below `budget()`.
        for reserve_bytes in [1500 * MIB, 3 * GIB] {
            let scope = Ledgers::new();
            let t0 = Instant::now();
            let s0 = make_sample(&scope, t0, VRAM_12G, reserve_bytes);
            let grant = super::try_device_grant(&topology, cuda, &s0).expect("grant succeeds");
            let DeviceGrant::Own {
                capacity,
                free,
                cache_reserve,
                reserve_policy,
            } = grant
            else {
                panic!("expected DeviceGrant::Own");
            };
            assert_eq!(capacity, VRAM_12G);
            assert_eq!(free, VRAM_12G);
            assert_eq!(reserve_policy, crate::memory::supply::DiscreteCacheReservePolicy::Fixed);
            assert_eq!(
                cache_reserve,
                EXPECTED_384M,
                "12 GiB Linux CUDA with --vram-reserve={} MiB must keep full 384 MiB elastic cushion",
                reserve_bytes / MIB
            );

            let (ledgers, initial) = DeviceLedgers::discrete_in(
                &scope,
                Arc::new(LoadShape { stores: Vec::new() }),
            )
            .read_granted(&s0, grant);
            let expected_budget = VRAM_12G - reserve_bytes;
            assert_eq!(initial.device.budget(), expected_budget);
            assert_eq!(initial.device.bank_budget(), expected_budget - EXPECTED_384M);
            assert_eq!(initial.device.bank_hold_ceiling(), expected_budget - EXPECTED_384M);

            // Fill VRAM right up to `bank_budget()` (committed + elastic bank),
            // leaving the 384 MiB cushion intact, then simulate a 98 MiB
            // untracked first-prefill CUDA driver/module/stack spike.
            let committed = 6 * GIB;
            let bank_bytes = initial.device.bank_budget() - committed;
            let _load_claim = ledgers
                .device()
                .change(|keeping| {
                    ledgers
                        .device()
                        .claim_at(&keeping.claims(), None, super::CommittedKind::Load, committed)
                })
                .expect("load claim fits");
            ledgers
                .device()
                .change(|_| {
                    _load_claim.entry().take(
                        &_load_claim.entry().change(),
                        committed,
                        seismic::memory::Wiring::Pageable,
                    )
                })
                .expect("load alloc fits");
            let _pool = ledgers.device().pool_block(
                super::PoolClass::PRIMARY_RECORDS,
                std::num::NonZeroU64::new(64 * MIB).unwrap(),
            );
            let _bank_entry = ledgers
                .device()
                .cached(super::CacheKind::Bank, bank_bytes)
                .expect("bank fits up to bank_budget");

            let spike = 98 * MIB;
            let allocated = committed + bank_bytes;
            let raw_free_after_spike = VRAM_12G - allocated - spike;
            let s1 = make_sample(&scope, t0 + Duration::from_secs(1), raw_free_after_spike, reserve_bytes);
            let grant1 = super::try_device_grant(&topology, cuda, &s1).expect("grant1 succeeds");
            let reading1 = ledgers.read_granted(&s1, grant1);
            assert_eq!(reading1.device.budget(), expected_budget - spike);
            assert_eq!(
                reading1.device.free(),
                EXPECTED_384M - spike,
                "98 MiB first-prefill CUDA driver spike must stay absorbed inside the 384 MiB cushion"
            );
        }

        // 2. Extreme `--vram-reserve 11.5G` (512 MiB usable): cushion bounds at
        //    `usable / 4 == 128 MiB` (matching `--vram-max 512M`).
        let scope = Ledgers::new();
        let s_tight = make_sample(&scope, Instant::now(), VRAM_12G, VRAM_12G - 512 * MIB);
        let DeviceGrant::Own { cache_reserve, .. } =
            super::try_device_grant(&topology, cuda, &s_tight).expect("tight grant succeeds")
        else {
            panic!("expected DeviceGrant::Own");
        };
        assert_eq!(cache_reserve, 128 * MIB);
    }
}
